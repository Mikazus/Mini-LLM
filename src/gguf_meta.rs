use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

/// Extra roots scanned automatically when the GUI launches (in addition to `config.model_dirs`).
pub fn extra_autoscan_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(profile) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        let p = PathBuf::from(profile);
        roots.push(p.join(".lmstudio").join("models"));
        roots.push(p.join("models"));
        roots.push(p.join("Downloads"));
        roots.push(p.join(".cache").join("huggingface").join("hub"));
    }
    roots.sort();
    roots.dedup();
    roots
}

/// Runs `scan_model_dirs` on a background thread so the GUI stays at 60 FPS while scanning.
pub fn scan_models_async(dirs: Vec<PathBuf>) -> mpsc::Receiver<Vec<ModelEntry>> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut all_dirs = dirs;
        for d in extra_autoscan_roots() {
            if !all_dirs.contains(&d) {
                all_dirs.push(d);
            }
        }
        let models = scan_model_dirs(&all_dirs);
        let _ = tx.send(models);
    });
    rx
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub architecture: Option<String>,
    pub context_length: Option<u32>,
    pub block_count: Option<u32>,
    pub tensor_count: Option<i64>,
    pub quant: Option<String>,
    /// Rough estimate of whether weights fit inside a 6 GiB GPU alongside KV cache.
    pub fits_6gb_vram: bool,
}

impl ModelEntry {
    pub fn size_gib(&self) -> f64 {
        self.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }
}

/// Infer common GGUF quantization tag from the filename (e.g. `Q4_K_S`, `Q4_K_M`, `Q8_0`).
pub fn infer_quant_from_name(name: &str) -> Option<String> {
    let upper = name.to_ascii_uppercase();
    for tag in [
        "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ4_XS", "IQ4_NL", "Q2_K_S",
        "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_S", "Q4_K_M", "Q4_0", "Q4_1", "Q5_K_S",
        "Q5_K_M", "Q5_0", "Q5_1", "Q6_K", "Q8_0", "F16", "BF16", "F32",
    ] {
        if upper.contains(tag) {
            return Some(tag.to_string());
        }
    }
    None
}

/// Scan one `.gguf` file header without loading tensor weights.
pub fn inspect_gguf(path: &Path) -> Option<ModelEntry> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let id = path.file_name()?.to_string_lossy().to_string();
    let size_bytes = meta.len();
    let quant = infer_quant_from_name(&id);
    // Conservative headroom for KV cache + compute buffer on a 6 GiB RTX 3050.
    let fits_6gb_vram = size_bytes <= 4_800_000_000;

    #[cfg(not(feature = "mock"))]
    let (architecture, context_length, block_count, tensor_count) = {
        use llama_cpp_2::gguf::GgufContext;
        if let Some(ctx) = GgufContext::from_file(path) {
            let arch_idx = ctx.find_key("general.architecture");
            let arch = (arch_idx >= 0)
                .then(|| ctx.val_str(arch_idx))
                .flatten()
                .map(str::to_string);

            let (context_length, block_count) = if let Some(ref a) = arch {
                let ctx_key = format!("{a}.context_length");
                let blk_key = format!("{a}.block_count");
                let ctx_idx = ctx.find_key(&ctx_key);
                let blk_idx = ctx.find_key(&blk_key);
                (
                    (ctx_idx >= 0).then(|| ctx.val_u32(ctx_idx)),
                    (blk_idx >= 0).then(|| ctx.val_u32(blk_idx)),
                )
            } else {
                (None, None)
            };

            let tensors = ctx.n_tensors();
            (arch, context_length, block_count, Some(tensors))
        } else {
            (None, None, None, None)
        }
    };

    #[cfg(feature = "mock")]
    let (architecture, context_length, block_count, tensor_count) =
        (Some("mock".to_string()), Some(16384), Some(28), Some(0));

    Some(ModelEntry {
        id,
        path: path.to_path_buf(),
        size_bytes,
        architecture,
        context_length,
        block_count,
        tensor_count,
        quant,
        fits_6gb_vram,
    })
}

/// Recursively scan multiple directories for `.gguf` files, sorted by size ascending.
pub fn scan_model_dirs(dirs: &[PathBuf]) -> Vec<ModelEntry> {
    let mut found = Vec::new();
    let mut stack = dirs.to_vec();

    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                && let Some(model) = inspect_gguf(&path)
            {
                found.push(model);
            }
        }
    }

    found.sort_by_key(|m| (m.size_bytes, m.id.clone()));
    found.dedup_by(|a, b| a.path == b.path);
    found
}
