mod agent;
mod config;
mod gguf_meta;
mod llm;
mod metrics;
mod protocol;
mod server;
mod tools;

use crate::agent::{ChatMessage, format_chatml, run_agent};
use crate::config::{AppConfig, detect_gpu, discover_gguf_models_in, plan_vram};
use crate::gguf_meta::scan_model_dirs;
use crate::llm::{EngineConfig, LlmHandle, SpecMode};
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
    /// Scan configured model directories and show GGUF header metadata
    Models,
    /// Save default model path and auto-tuned settings into config.json
    Init {
        #[arg(long)]
        model: PathBuf,
    },
    /// Interactive streaming chat with live prefix-cache telemetry and slash commands
    Chat {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        n_ctx: Option<u32>,
    },
    /// Autonomous sandboxed coding agent using unconstrained-first + GBNF retry tool calls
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
    /// Expose OpenAI-compatible localhost HTTP/SSE API + /api/models hot-swap routes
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
    let dirs = cfg.effective_model_dirs();
    let model_path = model_opt
        .or_else(|| cfg.model_path.clone())
        .or_else(|| discover_gguf_models_in(&dirs).into_iter().next())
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

fn print_models_table(dirs: &[PathBuf]) {
    let models = scan_model_dirs(dirs);
    if models.is_empty() {
        println!("No .gguf models found in:");
        for d in dirs {
            println!("  - {}", d.display());
        }
        return;
    }
    println!("| # | Model | Arch | Quant | Size | Ctx | 6GB Fit |");
    println!("| ---: | :--- | :--- | :--- | ---: | ---: | :--- |");
    for (idx, m) in models.iter().enumerate() {
        println!(
            "| {} | {} | {} | {} | {:.2} GiB | {} | {} |",
            idx + 1,
            m.id,
            m.architecture.as_deref().unwrap_or("?"),
            m.quant.as_deref().unwrap_or("?"),
            m.size_gib(),
            m.context_length
                .map(|c| c.to_string())
                .unwrap_or_else(|| "?".to_string()),
            if m.fits_6gb_vram { "yes" } else { "tight" },
        );
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::Doctor => {
            let cfg = AppConfig::load();
            let dirs = cfg.effective_model_dirs();
            println!("mini-llm v{}", env!("CARGO_PKG_VERSION"));
            match detect_gpu() {
                Some(g) => println!(
                    "GPU: {} ({} MiB total, {} MiB free)",
                    g.name, g.total_mib, g.free_mib
                ),
                None => println!("GPU: none detected (nvidia-smi unavailable)"),
            }
            let models = discover_gguf_models_in(&dirs);
            if models.is_empty() {
                println!("Models: none found in configured folders.");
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
        Commands::Models => {
            let cfg = AppConfig::load();
            print_models_table(&cfg.effective_model_dirs());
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
            let (engine, cfg) = resolve_engine_cfg(model, n_ctx)?;
            let model_dirs = cfg.effective_model_dirs();
            let llm = LlmHandle::spawn(engine);
            let mut history = vec![ChatMessage {
                role: "system",
                content: "You are a concise, accurate software engineering assistant.".into(),
            }];
            let stdin = io::stdin();
            println!(
                "Loaded: {} (type /help for commands, empty line or Ctrl+C to quit).",
                llm.model_name()
            );
            loop {
                print!("\n> ");
                io::stdout().flush()?;
                let mut line = String::new();
                if stdin.lock().read_line(&mut line)? == 0 || line.trim().is_empty() {
                    break;
                }
                let input = line.trim();

                if input.starts_with('/') {
                    match input {
                        "/help" => {
                            println!(
                                "Commands: /models, /load <#|path>, /unload, /clear, /spec on|off"
                            );
                        }
                        "/models" => {
                            print_models_table(&model_dirs);
                        }
                        "/clear" => {
                            llm.clear_cache().await?;
                            history.truncate(1);
                            println!("Cleared KV cache and chat history.");
                        }
                        "/unload" => {
                            llm.unload_model().await?;
                            println!("Unloaded active model and freed VRAM.");
                        }
                        "/spec on" => {
                            llm.set_spec_mode(SpecMode::default()).await?;
                            println!(
                                "Speculative decoding enabled (N-gram min_match=3, max_draft=5)."
                            );
                        }
                        "/spec off" => {
                            llm.set_spec_mode(SpecMode::Off).await?;
                            println!("Speculative decoding disabled.");
                        }
                        _ if input.starts_with("/load ") => {
                            let target = input.trim_start_matches("/load ").trim();
                            let path = if let Ok(idx) = target.parse::<usize>() {
                                let models = scan_model_dirs(&model_dirs);
                                idx.checked_sub(1)
                                    .and_then(|i| models.get(i))
                                    .map(|m| m.path.clone())
                            } else {
                                Some(PathBuf::from(target))
                            };
                            match path {
                                Some(p) => {
                                    let gpu = detect_gpu();
                                    match plan_vram(&p, gpu.as_ref()) {
                                        Ok(plan) => {
                                            let next_cfg = EngineConfig {
                                                model_path: p,
                                                n_ctx: n_ctx.unwrap_or(plan.recommended_ctx),
                                                n_batch: plan.recommended_batch,
                                                use_q8_kv: plan.use_q8_kv,
                                                temperature: cfg.temperature,
                                            };
                                            match llm.load_model(next_cfg).await {
                                                Ok(info) => {
                                                    history.truncate(1);
                                                    println!(
                                                        "Hot-swapped to {} (n_ctx={}, Q8_KV={}).",
                                                        info.model_name, info.n_ctx, info.use_q8_kv
                                                    );
                                                }
                                                Err(e) => println!("Load failed: {e}"),
                                            }
                                        }
                                        Err(e) => println!("VRAM plan failed: {e}"),
                                    }
                                }
                                None => println!("Model index out of range. Run /models first."),
                            }
                        }
                        _ => println!("Unknown command. Type /help."),
                    }
                    continue;
                }

                history.push(ChatMessage {
                    role: "user",
                    content: input.into(),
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
            let (engine, cfg) = resolve_engine_cfg(model, None)?;
            let llm = LlmHandle::spawn(engine);
            server::serve_with_dirs(llm, bind, cfg.effective_model_dirs()).await?;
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
