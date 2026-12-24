use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub ttft_ms: f64,
    pub decode_ms: f64,
    pub decode_tps: f64,
}

impl GenStats {
    pub fn cache_hit_ratio(&self) -> f64 {
        if self.prompt_tokens == 0 {
            0.0
        } else {
            self.reused_tokens as f64 / self.prompt_tokens as f64
        }
    }

    pub fn summary_line(&self) -> String {
        format!(
            "[stats] prompt={} (reused={}, {:.0}% hit) | ttft={:.0} ms | gen={} tok | {:.2} tok/s",
            self.prompt_tokens,
            self.reused_tokens,
            self.cache_hit_ratio() * 100.0,
            self.ttft_ms,
            self.generated_tokens,
            self.decode_tps,
        )
    }

    pub fn append_jsonl(&self, path: &Path, label: &str) -> Result<()> {
        let mut file = OpenOptions::new().create(true).append(true).open(path)?;
        let row = serde_json::json!({
            "label": label,
            "stats": self,
        });
        writeln!(file, "{}", serde_json::to_string(&row)?)?;
        Ok(())
    }
}
