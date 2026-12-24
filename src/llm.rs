use crate::metrics::GenStats;
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use tokio::sync::{mpsc, oneshot};

#[derive(Debug, Clone)]
#[cfg_attr(feature = "mock", allow(dead_code))]
pub struct EngineConfig {
    pub model_path: PathBuf,
    pub n_ctx: u32,
    pub n_batch: u32,
    pub use_q8_kv: bool,
    pub temperature: f32,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecMode {
    Off,
    Ngram { min_match: usize, max_draft: usize },
}

impl Default for SpecMode {
    fn default() -> Self {
        Self::Ngram {
            min_match: 3,
            max_draft: 5,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpecStats {
    pub verify_batches: usize,
    pub drafted_tokens: usize,
    pub accepted_tokens: usize,
}

impl SpecStats {
    #[allow(dead_code)]
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted_tokens == 0 {
            0.0
        } else {
            (self.accepted_tokens as f64) / (self.drafted_tokens as f64)
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub model_name: String,
    pub model_path: PathBuf,
    pub n_ctx: u32,
    pub n_batch: u32,
    pub use_q8_kv: bool,
}

#[cfg_attr(feature = "mock", allow(dead_code))]
pub struct GenerateRequest {
    pub prompt: String,
    pub max_tokens: usize,
    pub grammar: Option<String>,
    pub stream_tx: mpsc::Sender<String>,
    pub done_tx: oneshot::Sender<Result<GenStats>>,
}

#[allow(dead_code)]
enum LlmCommand {
    Generate {
        req: GenerateRequest,
        cancel_epoch: u64,
    },
    LoadModel {
        cfg: EngineConfig,
        reply: oneshot::Sender<Result<ModelInfo>>,
    },
    UnloadModel(oneshot::Sender<()>),
    ClearCache,
    SetSpecMode(SpecMode),
}

struct SharedState {
    model_info: Mutex<Option<ModelInfo>>,
    spec_stats: Mutex<SpecStats>,
    cancel_epoch: AtomicU64,
}

impl SharedState {
    fn new(initial_info: Option<ModelInfo>) -> Self {
        Self {
            model_info: Mutex::new(initial_info),
            spec_stats: Mutex::new(SpecStats::default()),
            cancel_epoch: AtomicU64::new(0),
        }
    }

    fn set_model_info(&self, info: Option<ModelInfo>) {
        let mut guard = self
            .model_info
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *guard = info;
    }

    fn get_model_info(&self) -> Option<ModelInfo> {
        self.model_info
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn set_spec_stats(&self, stats: SpecStats) {
        let mut guard = self
            .spec_stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *guard = stats;
    }

    fn get_spec_stats(&self) -> SpecStats {
        *self
            .spec_stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn current_cancel_epoch(&self) -> u64 {
        self.cancel_epoch.load(Ordering::Acquire)
    }

    fn is_cancelled(&self, req_epoch: u64) -> bool {
        self.cancel_epoch.load(Ordering::Acquire) != req_epoch
    }
}

#[derive(Clone)]
pub struct LlmHandle {
    tx: mpsc::Sender<LlmCommand>,
    shared: Arc<SharedState>,
}

impl LlmHandle {
    pub fn spawn(cfg: EngineConfig) -> Self {
        let initial_info = ModelInfo {
            model_name: file_name_or_default(&cfg.model_path),
            model_path: cfg.model_path.clone(),
            n_ctx: cfg.n_ctx,
            n_batch: cfg.n_batch,
            use_q8_kv: cfg.use_q8_kv,
        };
        let shared = Arc::new(SharedState::new(Some(initial_info)));
        Self::spawn_inner(Some(cfg), shared)
    }

    #[allow(dead_code)]
    pub fn spawn_unloaded() -> Self {
        let shared = Arc::new(SharedState::new(None));
        Self::spawn_inner(None, shared)
    }

    fn spawn_inner(initial_cfg: Option<EngineConfig>, shared: Arc<SharedState>) -> Self {
        let (tx, rx) = mpsc::channel::<LlmCommand>(8);
        let worker_shared = Arc::clone(&shared);

        thread::spawn(move || {
            #[cfg(feature = "mock")]
            mock::run_worker(initial_cfg, rx, &worker_shared);

            #[cfg(not(feature = "mock"))]
            local::run_worker(initial_cfg, rx, &worker_shared);
        });

        Self { tx, shared }
    }

    pub fn model_name(&self) -> String {
        self.shared
            .get_model_info()
            .map(|i| i.model_name)
            .unwrap_or_else(|| "unloaded".to_string())
    }

    #[allow(dead_code)]
    pub fn model_info(&self) -> Option<ModelInfo> {
        self.shared.get_model_info()
    }

    #[allow(dead_code)]
    pub fn last_spec_stats(&self) -> SpecStats {
        self.shared.get_spec_stats()
    }

    #[allow(dead_code)]
    pub fn cancel(&self) {
        self.shared.cancel_epoch.fetch_add(1, Ordering::Release);
    }

    #[allow(dead_code)]
    pub async fn load_model(&self, cfg: EngineConfig) -> Result<ModelInfo> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(LlmCommand::LoadModel {
                cfg,
                reply: reply_tx,
            })
            .await?;
        reply_rx.await?
    }

    #[allow(dead_code)]
    pub async fn unload_model(&self) -> Result<()> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx.send(LlmCommand::UnloadModel(reply_tx)).await?;
        reply_rx.await?;
        Ok(())
    }

    #[allow(dead_code)]
    pub async fn clear_cache(&self) -> Result<()> {
        self.tx.send(LlmCommand::ClearCache).await?;
        Ok(())
    }

    #[allow(dead_code)]
    pub async fn set_spec_mode(&self, mode: SpecMode) -> Result<()> {
        self.tx.send(LlmCommand::SetSpecMode(mode)).await?;
        Ok(())
    }

    pub async fn generate(
        &self,
        prompt: String,
        max_tokens: usize,
        grammar: Option<String>,
    ) -> Result<(mpsc::Receiver<String>, oneshot::Receiver<Result<GenStats>>)> {
        let (stream_tx, stream_rx) = mpsc::channel(64);
        let (done_tx, done_rx) = oneshot::channel();
        let cancel_epoch = self.shared.current_cancel_epoch();
        self.tx
            .send(LlmCommand::Generate {
                req: GenerateRequest {
                    prompt,
                    max_tokens,
                    grammar,
                    stream_tx,
                    done_tx,
                },
                cancel_epoch,
            })
            .await?;
        Ok((stream_rx, done_rx))
    }
}

fn file_name_or_default(path: &Path) -> String {
    path.file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("local-model")
        .to_string()
}

/// Shared longest-common-prefix helper.
/// Backs off by 1 token when the prompt matches the cache 100% so the final token produces logits.
#[cfg_attr(feature = "mock", allow(dead_code))]
pub fn compute_lcp<T: PartialEq>(cached: &[T], next: &[T]) -> usize {
    let mut lcp = cached.iter().zip(next).take_while(|(a, b)| a == b).count();
    if lcp == next.len() && lcp > 0 {
        lcp -= 1;
    }
    lcp
}

/// Zero-VRAM, allocation-free prompt/history lookup drafter for speculative decoding.
/// Searches backward over the recent window, preferring longer and fresher matches.
#[cfg_attr(feature = "mock", allow(dead_code))]
pub fn propose_ngram_draft_into<T: Copy + PartialEq>(
    cached: &[T],
    last: T,
    min_match: usize,
    max_draft: usize,
    lookback: usize,
    out: &mut Vec<T>,
) {
    out.clear();
    if min_match == 0 || max_draft == 0 || cached.len() < min_match {
        return;
    }
    let total = cached.len() + 1;
    let earliest = total.saturating_sub(lookback);

    for m in [min_match + 1, min_match] {
        if total < m + 2 || cached.len() < m - 1 {
            continue;
        }
        // Require start + m <= total - 2 so at least 2 continuation tokens exist
        // (keeping the full matched n-gram strictly inside `cached`).
        let latest = total - m - 2;
        if latest < earliest {
            continue;
        }
        let prefix_len = m - 1;
        let tail_prefix = &cached[cached.len() - prefix_len..];

        for start in (earliest..=latest).rev() {
            // Fast-reject on the newest token before comparing the prefix slice.
            if cached[start + prefix_len] == last
                && &cached[start..start + prefix_len] == tail_prefix
            {
                let copy_start = start + m;
                let copy_end = (copy_start + max_draft).min(total);
                let cached_end = copy_end.min(cached.len());
                out.extend_from_slice(&cached[copy_start..cached_end]);
                if copy_end == total {
                    out.push(last);
                }
                return;
            }
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn propose_ngram_draft<T: Copy + PartialEq>(
    cached: &[T],
    last: T,
    min_match: usize,
    max_draft: usize,
    lookback: usize,
) -> Vec<T> {
    let mut out = Vec::with_capacity(max_draft);
    propose_ngram_draft_into(cached, last, min_match, max_draft, lookback, &mut out);
    out
}

#[cfg(feature = "mock")]
mod mock {
    use super::{
        EngineConfig, GenerateRequest, LlmCommand, ModelInfo, SharedState, SpecMode, SpecStats,
        file_name_or_default,
    };
    use crate::metrics::GenStats;
    use anyhow::{Result, anyhow};
    use std::time::Instant;
    use tokio::sync::mpsc;

    pub(super) fn run_worker(
        initial_cfg: Option<EngineConfig>,
        mut rx: mpsc::Receiver<LlmCommand>,
        shared: &SharedState,
    ) {
        let mut loaded = initial_cfg.is_some();
        let mut _spec_mode = SpecMode::default();

        while let Some(cmd) = rx.blocking_recv() {
            match cmd {
                LlmCommand::LoadModel { cfg, reply } => {
                    let info = ModelInfo {
                        model_name: file_name_or_default(&cfg.model_path),
                        model_path: cfg.model_path,
                        n_ctx: cfg.n_ctx,
                        n_batch: cfg.n_batch,
                        use_q8_kv: cfg.use_q8_kv,
                    };
                    shared.set_model_info(Some(info.clone()));
                    loaded = true;
                    let _ = reply.send(Ok(info));
                }
                LlmCommand::UnloadModel(reply) => {
                    loaded = false;
                    shared.set_model_info(None);
                    shared.set_spec_stats(SpecStats::default());
                    let _ = reply.send(());
                }
                LlmCommand::ClearCache => {}
                LlmCommand::SetSpecMode(mode) => {
                    _spec_mode = mode;
                }
                LlmCommand::Generate { req, cancel_epoch } => {
                    let res = if !loaded {
                        Err(anyhow!("no model loaded"))
                    } else if shared.is_cancelled(cancel_epoch) {
                        Ok(GenStats {
                            prompt_tokens: req.prompt.len() / 4,
                            reused_tokens: 0,
                            generated_tokens: 0,
                            prefill_ms: 0.0,
                            ttft_ms: 0.0,
                            decode_ms: 0.0,
                            decode_tps: 0.0,
                        })
                    } else {
                        generate(&req)
                    };
                    let _ = req.done_tx.send(res);
                }
            }
        }
    }

    fn generate(req: &GenerateRequest) -> Result<GenStats> {
        let start = Instant::now();
        let reply = r#"{"tool":"final","args":{"message":"mock response ok"}}"#;
        let _ = req.stream_tx.blocking_send(reply.to_string());
        Ok(GenStats {
            prompt_tokens: req.prompt.len() / 4,
            reused_tokens: 0,
            generated_tokens: 12,
            prefill_ms: 1.0,
            ttft_ms: start.elapsed().as_secs_f64() * 1000.0,
            decode_ms: 5.0,
            decode_tps: 240.0,
        })
    }
}

#[cfg(not(feature = "mock"))]
mod local {
    use super::{
        EngineConfig, GenerateRequest, LlmCommand, ModelInfo, SharedState, SpecMode, SpecStats,
        compute_lcp, file_name_or_default, propose_ngram_draft_into,
    };
    use crate::metrics::GenStats;
    use anyhow::{Context, Result, anyhow, bail};
    use llama_cpp_2::context::LlamaContext;
    use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams};
    use llama_cpp_2::llama_backend::LlamaBackend;
    use llama_cpp_2::llama_batch::LlamaBatch;
    use llama_cpp_2::model::LlamaModel;
    use llama_cpp_2::model::params::LlamaModelParams;
    use llama_cpp_2::sampling::LlamaSampler;
    use llama_cpp_2::token::LlamaToken;
    use llama_cpp_2::vocab::LlamaVocab;
    use std::num::NonZeroU32;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};
    use tokio::sync::{mpsc, oneshot};

    const NGRAM_LOOKBACK: usize = 4096;
    const SPEC_MISS_STREAK_LIMIT: usize = 2;
    const SPEC_COOLDOWN_STEPS: usize = 8;

    enum SessionExit {
        Reload(EngineConfig, oneshot::Sender<Result<ModelInfo>>),
        Unload(oneshot::Sender<()>),
        Idle,
        Shutdown,
    }

    struct RunEnv<'a> {
        shared: &'a SharedState,
        spec_mode: SpecMode,
        cancel_epoch: u64,
    }

    #[derive(Default)]
    struct DecodeProfile {
        grammar_init_ms: f64,
        first_sample_ms: f64,
        gpu_decode_ms: f64,
        cpu_sample_ms: f64,
        rollback_ms: f64,
        decode_calls: usize,
        sample_calls: usize,
        rollbacks: usize,
    }

    impl DecodeProfile {
        fn sample_timed(
            &mut self,
            sampler: &mut LlamaSampler,
            ctx: &LlamaContext<'_>,
            idx: i32,
        ) -> LlamaToken {
            let t = Instant::now();
            let tok = sampler.sample(ctx, idx);
            self.cpu_sample_ms += t.elapsed().as_secs_f64() * 1000.0;
            self.sample_calls += 1;
            tok
        }

        fn log(&self, has_grammar: bool, decode_ms: f64) {
            let avg_gpu = if self.decode_calls > 0 {
                self.gpu_decode_ms / self.decode_calls as f64
            } else {
                0.0
            };
            let avg_sample = if self.sample_calls > 0 {
                self.cpu_sample_ms / self.sample_calls as f64
            } else {
                0.0
            };
            let other_ms =
                (decode_ms - self.gpu_decode_ms - self.cpu_sample_ms - self.rollback_ms).max(0.0);
            let grammar_label = if has_grammar { "on" } else { "off" };
            eprintln!(
                "[prof] grammar={grammar_label} (init={:.1}ms, tok1={:.1}ms) | gpu={:.1}ms ({}x, avg={avg_gpu:.1}ms) | sample={:.1}ms ({}x, avg={avg_sample:.1}ms) | rollback={:.1}ms ({}x) | other={other_ms:.1}ms | total={decode_ms:.1}ms",
                self.grammar_init_ms,
                self.first_sample_ms,
                self.gpu_decode_ms,
                self.decode_calls,
                self.cpu_sample_ms,
                self.sample_calls,
                self.rollback_ms,
                self.rollbacks,
            );
        }
    }

    pub(super) fn run_worker(
        initial_cfg: Option<EngineConfig>,
        mut rx: mpsc::Receiver<LlmCommand>,
        shared: &SharedState,
    ) {
        let backend = match LlamaBackend::init() {
            Ok(b) => b,
            Err(e) => {
                shared.set_model_info(None);
                drain_fatal(&mut rx, &format!("failed to initialize llama backend: {e}"));
                return;
            }
        };

        let mut pending: Option<(EngineConfig, Option<oneshot::Sender<Result<ModelInfo>>>)> =
            initial_cfg.map(|cfg| (cfg, None));
        let mut spec_mode = SpecMode::default();

        loop {
            let (cfg, reply_tx) = match pending.take() {
                Some(pair) => pair,
                None => match rx.blocking_recv() {
                    Some(LlmCommand::LoadModel { cfg, reply }) => (cfg, Some(reply)),
                    Some(LlmCommand::UnloadModel(reply)) => {
                        let _ = reply.send(());
                        continue;
                    }
                    Some(LlmCommand::ClearCache) => continue,
                    Some(LlmCommand::SetSpecMode(mode)) => {
                        spec_mode = mode;
                        continue;
                    }
                    Some(LlmCommand::Generate { req, .. }) => {
                        let _ = req.done_tx.send(Err(anyhow!("no model loaded")));
                        continue;
                    }
                    None => return,
                },
            };

            let exit =
                run_loaded_session(&backend, &cfg, &mut rx, shared, &mut spec_mode, reply_tx);
            // `ctx` and `model` have now been completely dropped before any reload or unload reply.
            match exit {
                SessionExit::Reload(next_cfg, next_reply) => {
                    pending = Some((next_cfg, Some(next_reply)));
                }
                SessionExit::Unload(reply) => {
                    shared.set_model_info(None);
                    shared.set_spec_stats(SpecStats::default());
                    let _ = reply.send(());
                }
                SessionExit::Idle => {}
                SessionExit::Shutdown => return,
            }
        }
    }

    fn handle_load_failure(
        msg: String,
        rx: &mut mpsc::Receiver<LlmCommand>,
        shared: &SharedState,
        spec_mode: &mut SpecMode,
        reply_tx: Option<oneshot::Sender<Result<ModelInfo>>>,
    ) -> SessionExit {
        eprintln!("[error] {msg}");
        shared.set_model_info(None);
        match reply_tx {
            Some(tx) => {
                let _ = tx.send(Err(anyhow!(msg)));
                SessionExit::Idle
            }
            None => drain_error_until_command(rx, spec_mode, &msg),
        }
    }

    fn run_loaded_session(
        backend: &LlamaBackend,
        cfg: &EngineConfig,
        rx: &mut mpsc::Receiver<LlmCommand>,
        shared: &SharedState,
        spec_mode: &mut SpecMode,
        reply_tx: Option<oneshot::Sender<Result<ModelInfo>>>,
    ) -> SessionExit {
        let Some(n_ctx) = NonZeroU32::new(cfg.n_ctx) else {
            return handle_load_failure(
                "invalid EngineConfig: n_ctx must be greater than 0".to_string(),
                rx,
                shared,
                spec_mode,
                reply_tx,
            );
        };

        let model_params = LlamaModelParams::default().with_n_gpu_layers(999);
        eprintln!("[info] Loading model: {}", cfg.model_path.display());

        let model = match LlamaModel::load_from_file(backend, &cfg.model_path, &model_params) {
            Ok(m) => m,
            Err(e) => {
                let msg = format!("failed to load model '{}': {e}", cfg.model_path.display());
                return handle_load_failure(msg, rx, shared, spec_mode, reply_tx);
            }
        };

        let n_batch = cfg.n_batch.max(1);
        let kv_type = if cfg.use_q8_kv {
            KvCacheType::Q8_0
        } else {
            KvCacheType::F16
        };

        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(Some(n_ctx))
            .with_n_batch(n_batch)
            .with_n_ubatch(n_batch.min(512))
            .with_type_k(kv_type)
            .with_type_v(kv_type);

        let mut ctx = match model.new_context(backend, ctx_params) {
            Ok(c) => c,
            Err(e) => {
                let msg = format!("failed to create llama context: {e}");
                return handle_load_failure(msg, rx, shared, spec_mode, reply_tx);
            }
        };

        let info = ModelInfo {
            model_name: file_name_or_default(&cfg.model_path),
            model_path: cfg.model_path.clone(),
            n_ctx: cfg.n_ctx,
            n_batch,
            use_q8_kv: cfg.use_q8_kv,
        };
        shared.set_model_info(Some(info.clone()));
        shared.set_spec_stats(SpecStats::default());
        if let Some(tx) = reply_tx {
            let _ = tx.send(Ok(info));
        }

        let mut batch = LlamaBatch::new(n_batch as usize, 1);
        let mut cached_tokens: Vec<LlamaToken> = Vec::new();
        let kv_label = if cfg.use_q8_kv { "Q8_0" } else { "F16" };
        eprintln!(
            "[info] Model ready (n_ctx={}, n_batch={}, kv={kv_label}, spec={spec_mode:?}).",
            cfg.n_ctx, n_batch
        );

        while let Some(cmd) = rx.blocking_recv() {
            match cmd {
                LlmCommand::Generate { req, cancel_epoch } => {
                    let env = RunEnv {
                        shared,
                        spec_mode: *spec_mode,
                        cancel_epoch,
                    };
                    let res = run_generation(
                        &model,
                        &mut ctx,
                        &mut batch,
                        &mut cached_tokens,
                        cfg,
                        &req,
                        &env,
                    );
                    let _ = req.done_tx.send(res);
                }
                LlmCommand::ClearCache => {
                    reset_cache(&mut ctx, &mut cached_tokens);
                }
                LlmCommand::SetSpecMode(mode) => {
                    *spec_mode = mode;
                    eprintln!("[info] Speculative mode set to {mode:?}");
                }
                LlmCommand::LoadModel {
                    cfg: next_cfg,
                    reply,
                } => {
                    return SessionExit::Reload(next_cfg, reply);
                }
                LlmCommand::UnloadModel(reply) => {
                    return SessionExit::Unload(reply);
                }
            }
        }
        SessionExit::Shutdown
    }

    fn drain_fatal(rx: &mut mpsc::Receiver<LlmCommand>, err_msg: &str) {
        eprintln!("[error] {err_msg}");
        while let Some(cmd) = rx.blocking_recv() {
            match cmd {
                LlmCommand::Generate { req, .. } => {
                    let _ = req.done_tx.send(Err(anyhow!("{err_msg}")));
                }
                LlmCommand::LoadModel { reply, .. } => {
                    let _ = reply.send(Err(anyhow!("{err_msg}")));
                }
                LlmCommand::UnloadModel(reply) => {
                    let _ = reply.send(());
                }
                LlmCommand::ClearCache | LlmCommand::SetSpecMode(_) => {}
            }
        }
    }

    fn drain_error_until_command(
        rx: &mut mpsc::Receiver<LlmCommand>,
        spec_mode: &mut SpecMode,
        err_msg: &str,
    ) -> SessionExit {
        while let Some(cmd) = rx.blocking_recv() {
            match cmd {
                LlmCommand::Generate { req, .. } => {
                    let _ = req.done_tx.send(Err(anyhow!("{err_msg}")));
                }
                LlmCommand::LoadModel { cfg, reply } => {
                    return SessionExit::Reload(cfg, reply);
                }
                LlmCommand::UnloadModel(reply) => {
                    return SessionExit::Unload(reply);
                }
                LlmCommand::ClearCache => {}
                LlmCommand::SetSpecMode(mode) => {
                    *spec_mode = mode;
                }
            }
        }
        SessionExit::Shutdown
    }

    fn reset_cache(ctx: &mut LlamaContext<'_>, cached_tokens: &mut Vec<LlamaToken>) {
        ctx.clear_kv_cache();
        cached_tokens.clear();
    }

    fn align_kv_cache(
        ctx: &mut LlamaContext<'_>,
        cached_tokens: &mut Vec<LlamaToken>,
        new_tokens: &[LlamaToken],
    ) -> usize {
        let lcp = compute_lcp(cached_tokens, new_tokens);
        if lcp == 0 {
            reset_cache(ctx, cached_tokens);
            return 0;
        }
        if lcp == cached_tokens.len() {
            return lcp;
        }
        match ctx.clear_kv_cache_seq(Some(0), Some(lcp as u32), None) {
            Ok(true) => {
                cached_tokens.truncate(lcp);
                lcp
            }
            Ok(false) | Err(_) => {
                reset_cache(ctx, cached_tokens);
                0
            }
        }
    }

    fn build_sampler(
        model: &LlamaModel,
        cfg: &EngineConfig,
        grammar: Option<&str>,
    ) -> Result<(LlamaSampler, f64)> {
        let mut samplers = Vec::with_capacity(3);
        let mut grammar_init_ms = 0.0;
        if let Some(g) = grammar {
            let t = Instant::now();
            samplers.push(
                LlamaSampler::grammar(model, g, "root")
                    .context("failed to compile GBNF grammar")?,
            );
            grammar_init_ms = t.elapsed().as_secs_f64() * 1000.0;
        }
        if cfg.temperature <= 0.01 {
            samplers.push(LlamaSampler::greedy());
        } else {
            samplers.push(LlamaSampler::temp(cfg.temperature));
            samplers.push(LlamaSampler::dist(next_seed()));
        }
        Ok((LlamaSampler::chain_simple(samplers), grammar_init_ms))
    }

    fn next_seed() -> u32 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.subsec_nanos() ^ (d.as_secs() as u32))
            .unwrap_or(1234)
    }

    fn decode_piece(decoder: &mut encoding_rs::Decoder, bytes: &[u8], last: bool) -> String {
        if bytes.is_empty() && !last {
            return String::new();
        }
        let mut out = String::with_capacity(bytes.len() + 4);
        let mut read = 0usize;
        loop {
            let (result, consumed, _) = decoder.decode_to_string(&bytes[read..], &mut out, last);
            read += consumed;
            match result {
                encoding_rs::CoderResult::InputEmpty => break,
                encoding_rs::CoderResult::OutputFull => {
                    out.reserve(bytes.len().saturating_sub(read).max(16));
                }
            }
        }
        out
    }

    fn send_token_piece(
        vocab: &LlamaVocab<'_>,
        decoder: &mut encoding_rs::Decoder,
        token: LlamaToken,
        stream_tx: &mpsc::Sender<String>,
    ) -> bool {
        let bytes = vocab.token_to_piece(token, false, None);
        let piece = decode_piece(decoder, &bytes, false);
        piece.is_empty() || stream_tx.blocking_send(piece).is_ok()
    }

    fn cancelled_stats(prompt_tokens: usize, reused_tokens: usize, elapsed: Instant) -> GenStats {
        let ms = elapsed.elapsed().as_secs_f64() * 1000.0;
        GenStats {
            prompt_tokens,
            reused_tokens,
            generated_tokens: 0,
            prefill_ms: ms,
            ttft_ms: ms,
            decode_ms: 0.0,
            decode_tps: 0.0,
        }
    }

    fn run_generation(
        model: &LlamaModel,
        ctx: &mut LlamaContext<'_>,
        batch: &mut LlamaBatch<'_>,
        cached_tokens: &mut Vec<LlamaToken>,
        cfg: &EngineConfig,
        req: &GenerateRequest,
        env: &RunEnv<'_>,
    ) -> Result<GenStats> {
        let vocab = model.vocab();
        let new_tokens = vocab.tokenize(req.prompt.as_bytes(), false, true);

        if new_tokens.is_empty() {
            bail!("prompt tokenized to 0 tokens");
        }

        let ctx_limit = cfg.n_ctx as usize;
        if new_tokens.len() >= ctx_limit {
            bail!(
                "prompt ({} tokens) exceeds context window n_ctx={ctx_limit}",
                new_tokens.len()
            );
        }

        let max_gen = req.max_tokens.min(ctx_limit - new_tokens.len());
        let batch_cap = cfg.n_batch.max(1) as usize;
        let reused_tokens = align_kv_cache(ctx, cached_tokens, &new_tokens);
        let mut spec_stats = SpecStats::default();
        env.shared.set_spec_stats(spec_stats);

        // 1. Prefill uncached prompt suffix.
        let t_prefill = Instant::now();
        let mut last_logits_idx = 0i32;
        let mut pos = reused_tokens;

        for chunk in new_tokens[reused_tokens..].chunks(batch_cap) {
            if env.shared.is_cancelled(env.cancel_epoch) {
                return Ok(cancelled_stats(new_tokens.len(), reused_tokens, t_prefill));
            }
            batch.clear();
            for (i, &tok) in chunk.iter().enumerate() {
                let is_last = pos + i + 1 == new_tokens.len();
                batch
                    .add(tok, (pos + i) as i32, &[0], is_last)
                    .context("failed to append prompt token to batch")?;
                if is_last {
                    last_logits_idx = i as i32;
                }
            }
            if let Err(e) = ctx.decode(batch) {
                reset_cache(ctx, cached_tokens);
                return Err(anyhow!("prefill decode failed: {e}"));
            }
            cached_tokens.extend_from_slice(chunk);
            pos += chunk.len();
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        if max_gen == 0 || env.shared.is_cancelled(env.cancel_epoch) {
            return Ok(GenStats {
                prompt_tokens: new_tokens.len(),
                reused_tokens,
                generated_tokens: 0,
                prefill_ms,
                ttft_ms: t_prefill.elapsed().as_secs_f64() * 1000.0,
                decode_ms: 0.0,
                decode_tps: 0.0,
            });
        }

        // 2. Compile sampler/GBNF and sample token 1 directly from prefill logits (included in TTFT).
        let (mut sampler, grammar_init_ms) = build_sampler(model, cfg, req.grammar.as_deref())?;
        let mut decoder = encoding_rs::UTF_8.new_decoder();
        let mut prof = DecodeProfile {
            grammar_init_ms,
            ..DecodeProfile::default()
        };

        let t_first = Instant::now();
        let mut token = sampler.sample(ctx, last_logits_idx);
        prof.first_sample_ms = t_first.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut generated_tokens = 0usize;
        let mut decode_ms = 0.0;

        if !vocab.is_eog(token) && send_token_piece(&vocab, &mut decoder, token, &req.stream_tx) {
            generated_tokens = 1;

            // 3. Decode loop (1-token CUDA Graph path when no draft matches, batched verify otherwise).
            let t_decode = Instant::now();
            let mut client_gone = false;
            let mut spec_cooldown = 0usize;
            let mut miss_streak = 0usize;
            let mut drafts: Vec<LlamaToken> = Vec::with_capacity(8);

            while generated_tokens < max_gen
                && cached_tokens.len() < ctx_limit
                && !client_gone
                && !env.shared.is_cancelled(env.cancel_epoch)
            {
                let n_cur = cached_tokens.len();
                let max_extra = (max_gen - generated_tokens).saturating_sub(1);
                let max_ctx_draft = (ctx_limit - n_cur).saturating_sub(1);
                let max_batch_draft = batch_cap.saturating_sub(1);

                drafts.clear();
                if spec_cooldown > 0 {
                    spec_cooldown -= 1;
                } else if let SpecMode::Ngram {
                    min_match,
                    max_draft,
                } = env.spec_mode
                {
                    let cap = max_draft
                        .min(max_extra)
                        .min(max_ctx_draft)
                        .min(max_batch_draft);
                    if cap > 0 {
                        propose_ngram_draft_into(
                            cached_tokens,
                            token,
                            min_match,
                            cap,
                            NGRAM_LOOKBACK,
                            &mut drafts,
                        );
                    }
                }

                batch.clear();
                batch
                    .add(token, n_cur as i32, &[0], true)
                    .context("failed to append decode token to batch")?;
                for (i, &d) in drafts.iter().enumerate() {
                    batch
                        .add(d, (n_cur + 1 + i) as i32, &[0], true)
                        .context("failed to append speculative draft token to batch")?;
                }

                let t_gpu = Instant::now();
                if let Err(e) = ctx.decode(batch) {
                    reset_cache(ctx, cached_tokens);
                    return Err(anyhow!("decode step failed at pos {n_cur}: {e}"));
                }
                prof.gpu_decode_ms += t_gpu.elapsed().as_secs_f64() * 1000.0;
                prof.decode_calls += 1;

                if drafts.is_empty() {
                    cached_tokens.push(token);
                    let next_tok = prof.sample_timed(&mut sampler, ctx, 0);
                    if vocab.is_eog(next_tok) {
                        break;
                    }
                    if !send_token_piece(&vocab, &mut decoder, next_tok, &req.stream_tx) {
                        client_gone = true;
                        break;
                    }
                    generated_tokens += 1;
                    token = next_tok;
                } else {
                    spec_stats.verify_batches += 1;
                    spec_stats.drafted_tokens += drafts.len();

                    let mut accepted_here = 0usize;
                    let mut mismatched_tok: Option<LlamaToken> = None;
                    let mut stop_now = false;

                    for (j, &draft_tok) in drafts.iter().enumerate() {
                        let sampled = prof.sample_timed(&mut sampler, ctx, j as i32);
                        if sampled == draft_tok {
                            accepted_here += 1;
                            if vocab.is_eog(sampled) {
                                stop_now = true;
                                break;
                            }
                            if !send_token_piece(&vocab, &mut decoder, sampled, &req.stream_tx) {
                                client_gone = true;
                                stop_now = true;
                                break;
                            }
                            generated_tokens += 1;
                            if generated_tokens >= max_gen
                                || env.shared.is_cancelled(env.cancel_epoch)
                            {
                                stop_now = true;
                                break;
                            }
                        } else {
                            mismatched_tok = Some(sampled);
                            break;
                        }
                    }
                    spec_stats.accepted_tokens += accepted_here;

                    // Pause drafting briefly only after consecutive low-yield batches (<33% accepted).
                    if accepted_here * 3 < drafts.len() {
                        miss_streak += 1;
                        if miss_streak >= SPEC_MISS_STREAK_LIMIT {
                            spec_cooldown = SPEC_COOLDOWN_STEPS;
                            miss_streak = 0;
                        }
                    } else {
                        miss_streak = 0;
                    }

                    if accepted_here < drafts.len() {
                        let evict_from = (n_cur + 1 + accepted_here) as u32;
                        let t_rb = Instant::now();
                        let rb = ctx.clear_kv_cache_seq(Some(0), Some(evict_from), None);
                        prof.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
                        prof.rollbacks += 1;
                        match rb {
                            Ok(true) => {}
                            Ok(false) | Err(_) => {
                                reset_cache(ctx, cached_tokens);
                                return Err(anyhow!(
                                    "failed to roll back speculative KV cache from pos {evict_from}"
                                ));
                            }
                        }
                    }

                    cached_tokens.push(token);
                    cached_tokens.extend_from_slice(&drafts[..accepted_here]);

                    if stop_now {
                        break;
                    }

                    let next_tok = match mismatched_tok {
                        Some(tok) => tok,
                        None => prof.sample_timed(&mut sampler, ctx, drafts.len() as i32),
                    };
                    if vocab.is_eog(next_tok) {
                        break;
                    }
                    if !send_token_piece(&vocab, &mut decoder, next_tok, &req.stream_tx) {
                        client_gone = true;
                        break;
                    }
                    generated_tokens += 1;
                    token = next_tok;
                }
            }

            if !client_gone {
                let tail = decode_piece(&mut decoder, &[], true);
                if !tail.is_empty() {
                    let _ = req.stream_tx.blocking_send(tail);
                }
            }
            decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        }

        env.shared.set_spec_stats(spec_stats);
        if spec_stats.drafted_tokens > 0 {
            eprintln!(
                "[spec] drafted={} accepted={} ({:.1}%) batches={}",
                spec_stats.drafted_tokens,
                spec_stats.accepted_tokens,
                spec_stats.acceptance_rate() * 100.0,
                spec_stats.verify_batches
            );
        }
        prof.log(req.grammar.is_some(), decode_ms);

        let decode_steps = generated_tokens.saturating_sub(1);
        let decode_tps = if decode_steps > 0 && decode_ms > 0.0 {
            decode_steps as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };

        Ok(GenStats {
            prompt_tokens: new_tokens.len(),
            reused_tokens,
            generated_tokens,
            prefill_ms,
            ttft_ms,
            decode_ms,
            decode_tps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{compute_lcp, propose_ngram_draft};

    #[test]
    fn lcp_handles_partial_disjoint_and_exact_matches() {
        assert_eq!(compute_lcp(&[1, 2, 3], &[4, 5]), 0);
        assert_eq!(compute_lcp(&[1, 2, 3, 4], &[1, 2, 9, 8]), 2);
        assert_eq!(compute_lcp(&[1, 2, 3], &[1, 2, 3]), 2);
        assert_eq!(compute_lcp(&[1, 2, 3], &[1, 2]), 1);
        assert_eq!(compute_lcp(&[1], &[1]), 0);
        assert_eq!(compute_lcp::<i32>(&[], &[1, 2]), 0);
        assert_eq!(compute_lcp(&[1, 2], &[]), 0);
    }

    #[test]
    fn ngram_drafts_matching_continuation_and_prefers_recent() {
        let cached = [1, 2, 3, 10, 20, 30, 1, 2, 3, 77, 88, 99, 1, 2];
        assert_eq!(
            propose_ngram_draft(&cached, 3, 3, 4, 64),
            vec![77, 88, 99, 1]
        );
        assert_eq!(
            propose_ngram_draft(&[1, 2, 3], 4, 3, 4, 64),
            Vec::<i32>::new()
        );
        assert_eq!(propose_ngram_draft(&[1, 2, 1, 2], 1, 3, 4, 64), vec![2, 1]);
        assert_eq!(propose_ngram_draft(&cached, 3, 3, 4, 0), Vec::<i32>::new());
    }

    #[cfg(feature = "mock")]
    #[tokio::test]
    async fn mock_handle_supports_unload_reload_and_cancel() {
        use super::{EngineConfig, GenerateRequest, LlmCommand, LlmHandle};
        use std::path::PathBuf;
        use tokio::sync::{mpsc, oneshot};

        let handle = LlmHandle::spawn_unloaded();
        assert_eq!(handle.model_name(), "unloaded");

        let cfg = EngineConfig {
            model_path: PathBuf::from("mock-a.gguf"),
            n_ctx: 2048,
            n_batch: 512,
            use_q8_kv: true,
            temperature: 0.1,
        };
        let info = handle.load_model(cfg).await.unwrap();
        assert_eq!(info.model_name, "mock-a.gguf");
        assert_eq!(handle.model_name(), "mock-a.gguf");

        let (mut rx, done) = handle.generate("hello".into(), 64, None).await.unwrap();
        let mut out = String::new();
        while let Some(chunk) = rx.recv().await {
            out.push_str(&chunk);
        }
        let stats = done.await.unwrap().unwrap();
        assert!(out.contains(r#""tool":"final""#));
        assert_eq!(stats.generated_tokens, 12);

        // Guarantee a stale cancel_epoch so the test cannot lose the race to the mock worker.
        let stale_epoch = handle.shared.current_cancel_epoch();
        handle.cancel();
        let (stream_tx, _stream_rx) = mpsc::channel(64);
        let (done_tx, done_cancelled) = oneshot::channel();
        handle
            .tx
            .send(LlmCommand::Generate {
                req: GenerateRequest {
                    prompt: "cancel me".into(),
                    max_tokens: 64,
                    grammar: None,
                    stream_tx,
                    done_tx,
                },
                cancel_epoch: stale_epoch,
            })
            .await
            .unwrap();
        let cancelled_stats = done_cancelled.await.unwrap().unwrap();
        assert_eq!(cancelled_stats.generated_tokens, 0);
    }
}
