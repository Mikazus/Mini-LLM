mod agent;
mod config;
mod llm;
mod metrics;
mod protocol;
mod server;
mod tools;

use crate::agent::{ChatMessage, format_chatml, run_agent};
use crate::config::{AppConfig, detect_gpu, discover_gguf_models, plan_vram};
use crate::llm::{EngineConfig, LlmHandle};
use crate::tools::Workspace;
use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use std::io::{self, BufRead, Write};
use std::net::SocketAddr;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "mini-llm",
    version,
    about = "VRAM-aware local Rust LLM coding agent"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect GPU VRAM, CUDA visibility, and local .gguf models
    Doctor,
    /// Save default model path and auto-tuned settings into config.json
    Init {
        #[arg(long)]
        model: PathBuf,
    },
    /// Interactive streaming chat with live prefix-cache telemetry
    Chat {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        n_ctx: Option<u32>,
    },
    /// Autonomous sandboxed coding agent using GBNF-constrained tool calls
    Agent {
        #[arg(long)]
        task: String,
        #[arg(long, default_value = ".")]
        workspace: PathBuf,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        auto_approve: bool,
        #[arg(long)]
        max_steps: Option<usize>,
    },
    /// Expose OpenAI-compatible localhost HTTP/SSE API
    Serve {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: SocketAddr,
    },
    /// Benchmark cold prefill vs cached-prefix prefill and emit Markdown/JSONL
    Bench {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value_t = 3)]
        runs: usize,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

fn resolve_engine_cfg(
    model_opt: Option<PathBuf>,
    ctx_opt: Option<u32>,
) -> Result<(EngineConfig, AppConfig)> {
    let cfg = AppConfig::load();
    let model_path = model_opt
        .or_else(|| cfg.model_path.clone())
        .or_else(|| discover_gguf_models().into_iter().next())
        .ok_or_else(|| {
            anyhow::anyhow!("No model provided. Run `mini-llm init --model <path.gguf>`.")
        })?;

    let gpu = detect_gpu();
    let plan = plan_vram(&model_path, gpu.as_ref())?;
    let engine = EngineConfig {
        model_path,
        n_ctx: ctx_opt.unwrap_or(plan.recommended_ctx),
        n_batch: plan.recommended_batch,
        use_q8_kv: plan.use_q8_kv,
        temperature: cfg.temperature,
    };
    Ok((engine, cfg))
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::Doctor => {
            println!("mini-llm v{}", env!("CARGO_PKG_VERSION"));
            match detect_gpu() {
                Some(g) => println!(
                    "GPU: {} ({} MiB total, {} MiB free)",
                    g.name, g.total_mib, g.free_mib
                ),
                None => println!("GPU: none detected (nvidia-smi unavailable)"),
            }
            let models = discover_gguf_models();
            if models.is_empty() {
                println!("Models: none found in standard folders (~/.lmstudio/models, ~/models).");
            } else {
                println!("Models detected ({}):", models.len());
                let gpu = detect_gpu();
                for m in &models {
                    if let Ok(plan) = plan_vram(m, gpu.as_ref()) {
                        println!(
                            "  - {} ({} MiB) -> ctx={}, Q8_KV={}, headroom={} MiB",
                            m.display(),
                            plan.model_file_mib,
                            plan.recommended_ctx,
                            plan.use_q8_kv,
                            plan.headroom_mib
                        );
                    }
                }
            }
            println!("Config path: {}", config::default_config_path().display());
        }
        Commands::Init { model } => {
            let gpu = detect_gpu();
            let plan = plan_vram(&model, gpu.as_ref())?;
            let cfg = AppConfig {
                model_path: Some(model),
                n_ctx: plan.recommended_ctx,
                n_batch: plan.recommended_batch,
                use_q8_kv: plan.use_q8_kv,
                ..AppConfig::default()
            };
            let saved = cfg.save()?;
            println!("Saved config to {}\n{}", saved.display(), plan.note);
        }
        Commands::Chat { model, n_ctx } => {
            let (engine, _) = resolve_engine_cfg(model, n_ctx)?;
            let llm = LlmHandle::spawn(engine);
            let mut history = vec![ChatMessage {
                role: "system",
                content: "You are a concise, accurate software engineering assistant.".into(),
            }];
            let stdin = io::stdin();
            println!("Type a prompt (empty line or Ctrl+C to quit).");
            loop {
                print!("\n> ");
                io::stdout().flush()?;
                let mut line = String::new();
                if stdin.lock().read_line(&mut line)? == 0 || line.trim().is_empty() {
                    break;
                }
                history.push(ChatMessage {
                    role: "user",
                    content: line.trim().into(),
                });
                let prompt = format_chatml(&history);
                let (mut rx, done_rx) = llm.generate(prompt, 512, None).await?;
                let mut reply = String::new();
                while let Some(tok) = rx.recv().await {
                    print!("{tok}");
                    io::stdout().flush()?;
                    reply.push_str(&tok);
                }
                let stats = done_rx.await??;
                println!("\n{}", stats.summary_line());
                history.push(ChatMessage {
                    role: "assistant",
                    content: reply,
                });
            }
        }
        Commands::Agent {
            task,
            workspace,
            model,
            auto_approve,
            max_steps,
        } => {
            let (engine, cfg) = resolve_engine_cfg(model, None)?;
            let ws = Workspace::new(workspace, auto_approve)?;
            let n_ctx = engine.n_ctx;
            let llm = LlmHandle::spawn(engine);
            run_agent(&llm, &ws, &task, max_steps.unwrap_or(cfg.max_steps), n_ctx).await?;
        }
        Commands::Serve { model, bind } => {
            let (engine, _) = resolve_engine_cfg(model, None)?;
            let llm = LlmHandle::spawn(engine);
            server::serve(llm, bind).await?;
        }
        Commands::Bench {
            model,
            runs,
            output,
        } => {
            if runs == 0 {
                bail!("--runs must be >= 1");
            }
            let (engine, _) = resolve_engine_cfg(model, None)?;
            let llm = LlmHandle::spawn(engine);
            let shared_prefix = format_chatml(&[
                ChatMessage {
                    role: "system",
                    content: protocol::TOOL_SYSTEM_PROMPT.into(),
                },
                ChatMessage {
                    role: "user",
                    content: "Summarize how KV prefix caching reduces TTFT in 2 sentences.".into(),
                },
            ]);
            println!("| Run | Type | Prompt Tok | Reused | TTFT (ms) | Gen Tok | Decode (tok/s) |");
            println!("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |");
            for i in 1..=runs {
                let label = if i == 1 { "cold" } else { "warm" };
                let (mut rx, done_rx) = llm.generate(shared_prefix.clone(), 128, None).await?;
                while rx.recv().await.is_some() {}
                let stats = done_rx.await??;
                println!(
                    "| {i} | {label} | {} | {} | {:.1} | {} | {:.2} |",
                    stats.prompt_tokens,
                    stats.reused_tokens,
                    stats.ttft_ms,
                    stats.generated_tokens,
                    stats.decode_tps
                );
                if let Some(ref p) = output {
                    stats.append_jsonl(p, label)?;
                }
            }
        }
    }
    Ok(())
}
