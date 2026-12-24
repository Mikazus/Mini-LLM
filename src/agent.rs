use crate::llm::LlmHandle;
use crate::metrics::GenStats;
use crate::protocol::{AGENT_ACTION_GBNF, AgentAction, TOOL_SYSTEM_PROMPT};
use crate::tools::Workspace;
use anyhow::Result;

const MAX_ACTION_TOKENS: usize = 768;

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

/// Parses an `AgentAction` from raw model output, tolerating optional markdown
/// code fences or surrounding prose when running without a GBNF grammar.
fn parse_agent_action(raw: &str) -> std::result::Result<AgentAction, serde_json::Error> {
    let trimmed = raw.trim();
    let first_err = match serde_json::from_str::<AgentAction>(trimmed) {
        Ok(action) => return Ok(action),
        Err(err) => err,
    };

    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```JSON"))
        .or_else(|| trimmed.strip_prefix("```"))
        .and_then(|s| s.trim_start().strip_suffix("```"))
        .map(str::trim);

    if let Some(inner) = stripped
        && let Ok(action) = serde_json::from_str::<AgentAction>(inner)
    {
        return Ok(action);
    }

    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}'))
        && start < end
        && let Ok(action) = serde_json::from_str::<AgentAction>(&trimmed[start..=end])
    {
        return Ok(action);
    }

    Err(first_err)
}

async fn generate_once(
    llm: &LlmHandle,
    prompt: String,
    grammar: Option<String>,
) -> Result<(String, GenStats)> {
    let (mut stream_rx, done_rx) = llm.generate(prompt, MAX_ACTION_TOKENS, grammar).await?;
    let mut raw = String::new();
    while let Some(chunk) = stream_rx.recv().await {
        raw.push_str(&chunk);
    }
    let stats = done_rx.await??;
    Ok((raw, stats))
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

        // Fast path: unconstrained generation avoids CPU GBNF filtering on every token.
        let (mut raw, stats) = generate_once(llm, prompt.clone(), None).await?;
        eprintln!("[step {step}/{max_steps}] {}", stats.summary_line());
        history_stats.push(stats);

        let action = match parse_agent_action(&raw) {
            Ok(a) => a,
            Err(_) => {
                // Retry the same prompt with strict GBNF; KV prefix is already cached.
                let (retry_raw, retry_stats) =
                    generate_once(llm, prompt, Some(AGENT_ACTION_GBNF.into())).await?;
                eprintln!(
                    "[step {step}/{max_steps}] [gbnf-retry] {}",
                    retry_stats.summary_line()
                );
                history_stats.push(retry_stats);

                raw = retry_raw;
                match parse_agent_action(&raw) {
                    Ok(a) => a,
                    Err(e) => {
                        messages.push(ChatMessage {
                            role: "assistant",
                            content: raw,
                        });
                        messages.push(ChatMessage {
                            role: "user",
                            content: format!(
                                "Invalid JSON tool call ({e}). Emit one valid JSON action."
                            ),
                        });
                        continue;
                    }
                }
            }
        };

        // Keep exact `raw` output instead of re-serializing via serde_json so
        // `cached_tokens` matches token-for-token on the next turn.
        eprintln!("[tool] {}", raw.trim().replace('\n', " "));
        messages.push(ChatMessage {
            role: "assistant",
            content: raw,
        });

        let observation = match &action {
            AgentAction::ListFiles { path } => ws.list_files(path.as_deref()),
            AgentAction::Search { query, path } => ws.search(query, path.as_deref()),
            AgentAction::ReadLines { path, start, end } => ws.read_lines(path, *start, *end),
            AgentAction::PatchFile {
                path,
                target,
                replacement,
            } => ws.patch_file(path, target, replacement),
            AgentAction::RunCmd { cmd } => ws.run_cmd(cmd).await,
            AgentAction::Final { message } => {
                println!("\n{message}");
                return Ok(history_stats);
            }
        };

        let mut obs_text = match observation {
            Ok(s) => match &action {
                AgentAction::ReadLines { path, start, end } => {
                    format!("Tool result (file `{path}`, lines {start}-{end}):\n{s}")
                }
                _ => format!("Tool result:\n{s}"),
            },
            Err(e) => format!("Tool error: {e}"),
        };

        if let AgentAction::Search { query, path } = &action
            && obs_text.contains("No matches found.")
        {
            let needle = query
                .replace("\\.", ".")
                .replace('\\', "")
                .to_ascii_lowercase();
            let matching_files: Vec<String> = ws
                .list_files(path.as_deref())
                .unwrap_or_default()
                .lines()
                .map(str::trim)
                .filter(|line| {
                    !needle.is_empty()
                        && !line.ends_with('/')
                        && !line.starts_with("...")
                        && line.to_ascii_lowercase().contains(&needle)
                })
                .map(str::to_string)
                .collect();

            obs_text = if !matching_files.is_empty() {
                format!(
                    "Tool result: Existing file(s) match `{needle}`: {}\n(`search` returned 0 text hits inside file contents. Call `read_lines` on a path above for unread lines, or call `final` to summarize what you already read.)",
                    matching_files.join(", ")
                )
            } else {
                format!(
                    "Tool result: 0 text occurrences of `{query}` inside file contents. (`search` checks file text only, never filenames.)"
                )
            };
        }

        let preview: String = obs_text.chars().take(160).collect();
        eprintln!("[obs]  {}", preview.replace('\n', " "));
        messages.push(ChatMessage {
            role: "user",
            content: obs_text,
        });
    }

    println!("\nReached max_steps ({max_steps}) without a final answer.");
    Ok(history_stats)
}

#[cfg(test)]
mod tests {
    use super::parse_agent_action;
    use crate::protocol::AgentAction;

    #[test]
    fn parses_plain_fenced_and_prose_wrapped_json() {
        let plain = r#"{"tool":"final","args":{"message":"ok"}}"#;
        let fenced = "```json\n{\"tool\":\"final\",\"args\":{\"message\":\"ok\"}}\n```";
        let prose = "Sure!\n{\"tool\":\"final\",\"args\":{\"message\":\"ok\"}}\nDone.";

        for input in [plain, fenced, prose] {
            match parse_agent_action(input).expect("expected valid AgentAction") {
                AgentAction::Final { message } => assert_eq!(message, "ok"),
                _ => panic!("expected AgentAction::Final"),
            }
        }
    }

    #[test]
    fn rejects_invalid_json() {
        assert!(parse_agent_action("not json at all").is_err());
        assert!(parse_agent_action(r#"{"tool":"final","args":{}}"#).is_err());
    }
}
