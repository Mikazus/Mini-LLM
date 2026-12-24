use anyhow::{Context, Result, bail};
use ignore::WalkBuilder;
use regex::Regex;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;

const MAX_LIST_ENTRIES: usize = 200;
const MAX_SEARCH_HITS: usize = 50;
const MAX_READ_LINES: usize = 200;
const MAX_SEARCH_FILE_BYTES: u64 = 512 * 1024;
const MAX_CMD_OUTPUT_CHARS: usize = 6000;

#[derive(Debug, Clone)]
pub struct Workspace {
    root: PathBuf,
    auto_approve: bool,
}

impl Workspace {
    pub fn new(root: impl Into<PathBuf>, auto_approve: bool) -> Result<Self> {
        let p = root.into();
        let canonical = fs::canonicalize(&p)
            .with_context(|| format!("workspace root not found: {}", p.display()))?;
        Ok(Self {
            root: canonical,
            auto_approve,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn resolve_safe_path(&self, rel: &str) -> Result<PathBuf> {
        let candidate_rel = Path::new(rel);
        if candidate_rel.is_absolute() {
            bail!("absolute paths are blocked outside workspace: {rel}");
        }
        let joined = self.root.join(candidate_rel);
        let canonical = fs::canonicalize(&joined)
            .with_context(|| format!("path does not exist inside workspace: {rel}"))?;
        if !canonical.starts_with(&self.root) {
            bail!("path escapes workspace root: {rel}");
        }
        Ok(canonical)
    }

    pub fn list_files(&self, rel: Option<&str>) -> Result<String> {
        let base = match rel.filter(|s| !s.is_empty()) {
            Some(r) => self.resolve_safe_path(r)?,
            None => self.root.clone(),
        };
        let mut lines = Vec::new();
        for entry in WalkBuilder::new(&base).hidden(false).build().flatten() {
            let p = entry.path();
            if p == self.root {
                continue;
            }
            let s = p.to_string_lossy();
            if s.contains("\\.git\\")
                || s.contains("/.git/")
                || s.contains("\\target\\")
                || s.contains("/target/")
            {
                continue;
            }
            if let Ok(short) = p.strip_prefix(&self.root) {
                let kind = if p.is_dir() { "/" } else { "" };
                let rel_path = short.to_string_lossy().replace('\\', "/");
                lines.push(format!("{rel_path}{kind}"));
                if lines.len() >= MAX_LIST_ENTRIES {
                    lines.push(format!("... (truncated at {} entries)", MAX_LIST_ENTRIES));
                    break;
                }
            }
        }
        Ok(lines.join("\n"))
    }

    pub fn search(&self, query: &str, rel: Option<&str>) -> Result<String> {
        let re = Regex::new(query).with_context(|| format!("invalid regex: {query}"))?;
        let base = match rel.filter(|s| !s.is_empty()) {
            Some(r) => self.resolve_safe_path(r)?,
            None => self.root.clone(),
        };
        let mut hits = Vec::new();
        for entry in WalkBuilder::new(&base).build().flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            if entry
                .metadata()
                .map(|m| m.len() > MAX_SEARCH_FILE_BYTES)
                .unwrap_or(true)
            {
                continue;
            }
            let Ok(text) = fs::read_to_string(p) else {
                continue;
            };
            let short = p.strip_prefix(&self.root).unwrap_or(p);
            for (idx, line) in text.lines().enumerate() {
                if re.is_match(line) {
                    let snippet = truncate_chars(line.trim(), 160);
                    hits.push(format!("{}:{}: {}", short.display(), idx + 1, snippet));
                    if hits.len() >= MAX_SEARCH_HITS {
                        hits.push(format!("... (truncated at {} hits)", MAX_SEARCH_HITS));
                        return Ok(hits.join("\n"));
                    }
                }
            }
        }
        if hits.is_empty() {
            Ok("No matches found.".into())
        } else {
            Ok(hits.join("\n"))
        }
    }

    pub fn read_lines(&self, rel: &str, start: usize, end: usize) -> Result<String> {
        let path = self.resolve_safe_path(rel)?;
        let content = fs::read_to_string(&path)?;
        let s = start.max(1);
        let e = end.max(s).min(s + MAX_READ_LINES - 1);
        let mut out = Vec::new();
        for (idx, line) in content.lines().enumerate() {
            let line_no = idx + 1;
            if line_no >= s && line_no <= e {
                out.push(format!("{line_no:>4} | {line}"));
            }
            if line_no > e {
                break;
            }
        }
        if out.is_empty() {
            Ok(format!("No lines in range {s}..={e} for {rel}."))
        } else {
            Ok(out.join("\n"))
        }
    }

    pub fn patch_file(&self, rel: &str, target: &str, replacement: &str) -> Result<String> {
        if target.is_empty() {
            bail!("target text must not be empty");
        }
        let path = self.resolve_safe_path(rel)?;
        let original = fs::read_to_string(&path)?;
        let uses_crlf = original.contains("\r\n");

        let norm = original.replace("\r\n", "\n");
        let target_n = target.replace("\r\n", "\n");
        let repl_n = replacement.replace("\r\n", "\n");

        let count = norm.matches(&target_n).count();
        match count {
            0 => bail!("patch target not found in {rel}; call read_lines and match exact text"),
            1 => {
                let updated_n = norm.replacen(&target_n, &repl_n, 1);
                let final_text = if uses_crlf {
                    updated_n.replace('\n', "\r\n")
                } else {
                    updated_n
                };
                fs::write(&path, final_text)?;
                let removed = target_n.lines().count();
                let added = repl_n.lines().count();
                Ok(format!("Patched {rel}: -{removed}/+{added} lines."))
            }
            n => bail!("patch target matched {n} places in {rel}; include more surrounding lines"),
        }
    }

    pub async fn run_cmd(&self, cmd: &str) -> Result<String> {
        if !self.auto_approve && !confirm_command(cmd).await? {
            return Ok("Command declined by user.".into());
        }

        let mut command = if cfg!(windows) {
            let mut c = Command::new("cmd");
            c.args(["/C", cmd]);
            c
        } else {
            let mut c = Command::new("sh");
            c.args(["-c", cmd]);
            c
        };

        command
            .current_dir(&self.root)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let output = tokio::time::timeout(Duration::from_secs(60), command.output())
            .await
            .context("command timed out after 60s")??;

        let ansi = Regex::new(r"\x1b\[[0-9;]*[A-Za-z]")?;
        let combined = format!(
            "exit={}\n{}\n{}",
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        let clean = ansi.replace_all(&combined, "");
        Ok(truncate_head_tail(clean.trim(), MAX_CMD_OUTPUT_CHARS))
    }
}

async fn confirm_command(cmd: &str) -> Result<bool> {
    let cmd_owned = cmd.to_string();
    tokio::task::spawn_blocking(move || {
        eprint!("[confirm] run command `{cmd_owned}`? [y/N]: ");
        io::stderr().flush()?;
        let mut buf = String::new();
        io::stdin().read_line(&mut buf)?;
        Ok(matches!(
            buf.trim().to_ascii_lowercase().as_str(),
            "y" | "yes"
        ))
    })
    .await?
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

pub fn truncate_head_tail(s: &str, max_chars: usize) -> String {
    let total = s.chars().count();
    if total <= max_chars {
        return s.to_string();
    }
    let head_len = max_chars / 2;
    let tail_len = max_chars - head_len;
    let head: String = s.chars().take(head_len).collect();
    let tail: String = s.chars().skip(total - tail_len).collect();
    format!(
        "{head}\n... [truncated {} chars] ...\n{tail}",
        total - max_chars
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_workspace(name: &str) -> (PathBuf, Workspace) {
        let dir = std::env::temp_dir().join(format!("mini_llm_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let ws = Workspace::new(&dir, true).unwrap();
        (dir, ws)
    }

    #[test]
    fn blocks_path_traversal() {
        let (dir, ws) = temp_workspace("traversal");
        assert!(ws.resolve_safe_path("../outside.txt").is_err());
        assert!(
            ws.resolve_safe_path("C:\\Windows\\System32\\cmd.exe")
                .is_err()
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn patches_unique_crlf_and_rejects_duplicate() {
        let (dir, ws) = temp_workspace("patch");
        let file = dir.join("sample.rs");
        fs::write(&file, "fn a() {}\r\nfn b() {}\r\n").unwrap();

        let msg = ws
            .patch_file("sample.rs", "fn b() {}", "fn b() -> u32 { 42 }")
            .unwrap();
        assert!(msg.contains("Patched"));
        let after = fs::read_to_string(&file).unwrap();
        assert_eq!(after, "fn a() {}\r\nfn b() -> u32 { 42 }\r\n");

        fs::write(&file, "dup\ndup\n").unwrap();
        assert!(ws.patch_file("sample.rs", "dup", "one").is_err());
        let _ = fs::remove_dir_all(dir);
    }
}
