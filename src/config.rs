use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub total_mib: u64,
    pub free_mib: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VramPlan {
    pub model_file_mib: u64,
    pub est_gpu_weights_mib: u64,
    pub est_kv_per_tok_kib: f64,
    pub use_q8_kv: bool,
    pub recommended_ctx: u32,
    pub recommended_batch: u32,
    pub headroom_mib: i64,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub model_path: Option<PathBuf>,
    #[serde(default)]
    pub model_dirs: Vec<PathBuf>,
    pub n_ctx: u32,
    pub n_batch: u32,
    pub use_q8_kv: bool,
    pub max_steps: usize,
    pub temperature: f32,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            model_path: None,
            model_dirs: default_model_dirs(),
            n_ctx: 8192,
            n_batch: 512,
            use_q8_kv: true,
            max_steps: 12,
            temperature: 0.1,
        }
    }
}

pub fn default_model_dirs() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(profile) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        let p = PathBuf::from(profile);
        roots.push(p.join(".lmstudio").join("models"));
        roots.push(p.join("models"));
    }
    roots
}

pub fn default_config_path() -> PathBuf {
    if let Some(appdata) = std::env::var_os("APPDATA") {
        PathBuf::from(appdata).join("mini-llm").join("config.json")
    } else if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home)
            .join(".config")
            .join("mini-llm")
            .join("config.json")
    } else {
        PathBuf::from("mini-llm.json")
    }
}

impl AppConfig {
    pub fn load() -> Self {
        let path = default_config_path();
        fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) -> Result<PathBuf> {
        let path = default_config_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let body = serde_json::to_string_pretty(self)?;
        fs::write(&path, body).with_context(|| format!("failed writing {}", path.display()))?;
        Ok(path)
    }

    /// Returns user-configured `model_dirs` merged with standard defaults (deduplicated).
    pub fn effective_model_dirs(&self) -> Vec<PathBuf> {
        let mut dirs = self.model_dirs.clone();
        for d in default_model_dirs() {
            if !dirs.contains(&d) {
                dirs.push(d);
            }
        }
        dirs
    }
}

pub fn detect_gpu() -> Option<GpuInfo> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()?
        .trim()
        .to_string();
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 3 {
        return None;
    }
    Some(GpuInfo {
        name: parts[0].to_string(),
        total_mib: parts[1].parse().ok()?,
        free_mib: parts[2].parse().ok()?,
    })
}

/// Calibrated for 7B GQA models (e.g., Qwen2.5-Coder-7B: ~56 KiB/tok F16, ~30 KiB/tok Q8_0).
pub fn plan_vram(model_path: &Path, gpu: Option<&GpuInfo>) -> Result<VramPlan> {
    let file_bytes = fs::metadata(model_path)
        .with_context(|| format!("model file not found: {}", model_path.display()))?
        .len();
    let model_file_mib = file_bytes / (1024 * 1024);

    // Reserve ~292 MiB for CPU_Mapped token_embd on Qwen-style vocabularies.
    let est_gpu_weights_mib = model_file_mib.saturating_sub(290);
    let est_compute_mib: i64 = 350;
    let windows_reserve_mib: i64 = 900;

    let Some(g) = gpu else {
        return Ok(VramPlan {
            model_file_mib,
            est_gpu_weights_mib: 0,
            est_kv_per_tok_kib: 56.0,
            use_q8_kv: false,
            recommended_ctx: 4096,
            recommended_batch: 512,
            headroom_mib: 0,
            note: "No NVIDIA GPU detected; defaulting to CPU profile.".into(),
        });
    };

    let available_mib =
        (g.total_mib as i64) - windows_reserve_mib - (est_gpu_weights_mib as i64) - est_compute_mib;
    let use_q8_kv = g.total_mib <= 8192;
    let kv_kib_per_tok = if use_q8_kv { 30.0 } else { 56.0 };

    let candidates: &[(u32, u32)] = &[(16384, 512), (8192, 512), (4096, 512), (2048, 256)];
    let mut chosen = (2048u32, 256u32);
    let mut best_headroom = available_mib - ((2048.0 * kv_kib_per_tok) / 1024.0) as i64;

    for &(ctx, batch) in candidates {
        let kv_mib = ((ctx as f64 * kv_kib_per_tok) / 1024.0) as i64;
        let rem = available_mib - kv_mib;
        if rem >= 200 {
            chosen = (ctx, batch);
            best_headroom = rem;
            break;
        }
    }

    let note = if best_headroom >= 200 {
        format!(
            "Safe on {} ({} MiB total). Q8_0 KV={} keeps weights+buffers inside VRAM.",
            g.name, g.total_mib, use_q8_kv
        )
    } else {
        format!(
            "Tight VRAM on {} ({} MiB). Consider a smaller 3B-4B Q4 GGUF or partial GPU offload.",
            g.name, g.total_mib
        )
    };

    Ok(VramPlan {
        model_file_mib,
        est_gpu_weights_mib,
        est_kv_per_tok_kib: kv_kib_per_tok,
        use_q8_kv,
        recommended_ctx: chosen.0,
        recommended_batch: chosen.1,
        headroom_mib: best_headroom,
        note,
    })
}

pub fn discover_gguf_models() -> Vec<PathBuf> {
    discover_gguf_models_in(&default_model_dirs())
}

pub fn discover_gguf_models_in(roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for root in roots {
        if !root.exists() {
            continue;
        }
        for entry in ignore::WalkBuilder::new(root)
            .hidden(false)
            .build()
            .flatten()
        {
            let path = entry.path();
            if path.is_file()
                && path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            {
                found.push(path.to_path_buf());
            }
        }
    }
    found.sort();
    found.dedup();
    found
}
