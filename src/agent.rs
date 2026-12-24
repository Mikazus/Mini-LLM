use crate::llm::LlmHandle;
use crate::metrics::GenStats;
use crate::protocol::{AgentAction, AGENT_ACTION_GBNF, TOOL_SYSTEM_PROMPT};
use crate::tools::Workspace;
use anyhow::Result;

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: &'static str,
    pub content: String,
}

pub fn format_chatml(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str("<|im_start|>");
        out.push_str(m.role);
        out.push('\n');
        out.push_str(&m.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// Compact middle tool outputs in a single batch instead of every turn,
/// preserving the pinned system prefix (index 0) and task (index 1) for KV cache reuse.
fn compact_history_if_needed(messages: &mut [ChatMessage], max_chars: usize) {
    let total: usize = messages.iter().map(|m| m.content.len()).sum();
    if total <= max_chars || messages.len() <= 8 {
        return;
    }
    let keep_tail = 6;
    let end = messages.len().saturating_sub(keep_tail);
    for m in messages.iter_mut().take(end).skip(2) {
        if m.role == "user" && m.content.len() > 240 {
            m.content = "[tool result compacted after subsequent turns]".into();
        }
    }
}

pub async fn run_agent(
    llm: &LlmHandle,
    ws: &Workspace,
    task: &str,
    max_steps: usize,
    n_ctx: u32,
) -> Result<Vec<GenStats>> {
    // System message stays strictly constant at index 0 for max KV prefix hits.
    let mut messages = vec![
        ChatMessage {
            role: "system",
            content: TOOL_SYSTEM_PROMPT.into(),
        },
        ChatMessage {
            role: "user",
            content: format!("Workspace: {}\nTask: {task}", ws.root().display()),
        },
    ];

    let max_prompt_chars = (n_ctx as usize) * 3;
    let mut history_stats = Vec::new();

    for step in 1..=max_steps {
        compact_history_if_needed(&mut messages, max_prompt_chars);
        let prompt = format_chatml(&messages);

        let (mut stream_rx, done_rx) = llm
            .generate(prompt, 768, Some(AGENT_ACTION_GBNF.into()))
            .await?;

        let mut raw = String::new();
        while let Some(chunk) = stream_rx.recv().await {
            raw.push_str(&chunk);
        }
        let stats = done_rx.await??;
        eprintln!("[step {step}/{max_steps}] {}", stats.summary_line());
        history_stats.push(stats);

        let action: AgentAction = match serde_json::from_str(raw.trim()) {
            Ok(a) => a,
            Err(e) => {
                messages.push(ChatMessage {
                    role: "assistant",
                    content: raw,
                });
                messages.push(ChatMessage {
                    role: "user",
                    content: format!("Invalid JSON tool call ({e}). Emit one valid JSON action."),
                });
                continue;
            }
        };

        messages.push(ChatMessage {
            role: "assistant",
            content: serde_json::to_string(&action)?,
        });

        let observation = match action {
            AgentAction::ListFiles { path } => ws.list_files(path.as_deref()),
            AgentAction::Search { query, path } => ws.search(&query, path.as_deref()),
            AgentAction::ReadLines { path, start, end } => ws.read_lines(&path, start, end),
            AgentAction::PatchFile {
                path,
                target,
                replacement,
            } => ws.patch_file(&path, &target, &replacement),
            AgentAction::RunCmd { cmd } => ws.run_cmd(&cmd).await,
            AgentAction::Final { message } => {
                println!("\n{message}");
                return Ok(history_stats);
            }
        };

        let obs_text = match observation {
            Ok(s) => format!("Tool result:\n{s}"),
            Err(e) => format!("Tool error: {e}"),
        };
        messages.push(ChatMessage {
            role: "user",
            content: obs_text,
        });
    }

    println!("\nReached max_steps ({max_steps}) without a final answer.");
    Ok(history_stats)
}
