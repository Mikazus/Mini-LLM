use crate::metrics::GenStats;
use anyhow::Result;
use std::path::PathBuf;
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

#[cfg_attr(feature = "mock", allow(dead_code))]
pub struct GenerateRequest {
    pub prompt: String,
    pub max_tokens: usize,
    pub grammar: Option<String>,
    pub stream_tx: mpsc::Sender<String>,
    pub done_tx: oneshot::Sender<Result<GenStats>>,
}

#[derive(Clone)]
pub struct LlmHandle {
    tx: mpsc::Sender<GenerateRequest>,
    model_name: String,
}

impl LlmHandle {
    pub fn spawn(cfg: EngineConfig) -> Self {
        let model_name = cfg
            .model_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("local-model")
            .to_string();

        let (tx, rx) = mpsc::channel::<GenerateRequest>(8);

        thread::spawn(move || {
            #[cfg(feature = "mock")]
            mock::run_worker(rx);

            #[cfg(not(feature = "mock"))]
            local::run_worker(cfg, rx);
        });

        Self { tx, model_name }
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub async fn generate(
        &self,
        prompt: String,
        max_tokens: usize,
        grammar: Option<String>,
    ) -> Result<(mpsc::Receiver<String>, oneshot::Receiver<Result<GenStats>>)> {
        let (stream_tx, stream_rx) = mpsc::channel(64);
        let (done_tx, done_rx) = oneshot::channel();
        self.tx
            .send(GenerateRequest {
                prompt,
                max_tokens,
                grammar,
                stream_tx,
                done_tx,
            })
            .await?;
        Ok((stream_rx, done_rx))
    }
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

#[cfg(feature = "mock")]
mod mock {
    use super::GenerateRequest;
    use crate::metrics::GenStats;
    use anyhow::Result;
    use std::time::Instant;
    use tokio::sync::mpsc;

    pub(super) fn run_worker(mut rx: mpsc::Receiver<GenerateRequest>) {
        while let Some(req) = rx.blocking_recv() {
            let res = generate(&req);
            let _ = req.done_tx.send(res);
        }
    }

    fn generate(req: &GenerateRequest) -> Result<GenStats> {
        let start = Instant::now();
        let reply = r#"{"tool":"final","args":{"message":"real response ok"}}"#;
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
    use super::{EngineConfig, GenerateRequest, compute_lcp};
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
    use std::num::NonZeroU32;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};
    use tokio::sync::mpsc;

    pub(super) fn run_worker(cfg: EngineConfig, mut rx: mpsc::Receiver<GenerateRequest>) {
        let backend = match LlamaBackend::init() {
            Ok(b) => b,
            Err(e) => {
                drain_with_error(&mut rx, &format!("failed to initialize llama backend: {e}"));
                return;
            }
        };

        // Use 999 (safe across signed/unsigned casts) to offload all layers onto CUDA.
        let model_params = LlamaModelParams::default().with_n_gpu_layers(999);
        eprintln!("[info] Loading model: {}", cfg.model_path.display());

        let model = match LlamaModel::load_from_file(&backend, &cfg.model_path, &model_params) {
            Ok(m) => m,
            Err(e) => {
                drain_with_error(
                    &mut rx,
                    &format!("failed to load model '{}': {e}", cfg.model_path.display()),
                );
                return;
            }
        };

        let n_batch = cfg.n_batch.max(1);
        let kv_type = || {
            if cfg.use_q8_kv {
                KvCacheType::Q8_0
            } else {
                KvCacheType::F16
            }
        };

        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(cfg.n_ctx))
            .with_n_batch(n_batch)
            .with_n_ubatch(n_batch.min(512))
            .with_type_k(kv_type())
            .with_type_v(kv_type());
        // Optional: once verified in llama-cpp-2 0.1.161 context/params.rs, enable Flash Attention here.

        let mut ctx = match model.new_context(&backend, ctx_params) {
            Ok(c) => c,
            Err(e) => {
                drain_with_error(&mut rx, &format!("failed to create llama context: {e}"));
                return;
            }
        };

        let mut batch = LlamaBatch::new(n_batch as usize, 1);
        let mut cached_tokens: Vec<LlamaToken> = Vec::new();
        let kv_label = if cfg.use_q8_kv { "Q8_0" } else { "F16" };
        eprintln!(
            "[info] Model ready (n_ctx={}, n_batch={}, kv={kv_label}).",
            cfg.n_ctx, n_batch
        );

        while let Some(req) = rx.blocking_recv() {
            let res = run_generation(&model, &mut ctx, &mut batch, &mut cached_tokens, &cfg, &req);
            let _ = req.done_tx.send(res);
        }
    }

    fn drain_with_error(rx: &mut mpsc::Receiver<GenerateRequest>, err_msg: &str) {
        eprintln!("[error] {err_msg}");
        while let Some(req) = rx.blocking_recv() {
            let _ = req.done_tx.send(Err(anyhow!("{err_msg}")));
        }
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
        // Pure append: every cached token is still valid, no eviction needed.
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
    ) -> Result<LlamaSampler> {
        let mut samplers = Vec::new();
        if let Some(g) = grammar {
            samplers.push(
                LlamaSampler::grammar(model, g, "root")
                    .context("failed to compile GBNF grammar")?,
            );
        }
        if cfg.temperature <= 0.01 {
            samplers.push(LlamaSampler::greedy());
        } else {
            samplers.push(LlamaSampler::temp(cfg.temperature));
            samplers.push(LlamaSampler::dist(next_seed()));
        }
        Ok(LlamaSampler::chain_simple(samplers))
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

    fn run_generation(
        model: &LlamaModel,
        ctx: &mut LlamaContext<'_>,
        batch: &mut LlamaBatch<'_>,
        cached_tokens: &mut Vec<LlamaToken>,
        cfg: &EngineConfig,
        req: &GenerateRequest,
    ) -> Result<GenStats> {
        // AddBos::Never avoids forcing an unwanted BOS token on ChatML templates;
        // special tokens like <|im_start|> and <|im_end|> are still parsed by str_to_token.
        let vocab = model.vocab();
        // add_special=false avoids inserting an unwanted BOS token on ChatML;
        // parse_special=true parses <|im_start|> and <|im_end|> as special tokens.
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

        // 1. Prompt evaluation (prefill) for uncached suffix only.
        let t_prefill = Instant::now();
        let mut last_logits_idx = 0i32;
        let mut pos = reused_tokens;

        for chunk in new_tokens[reused_tokens..].chunks(batch_cap) {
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

        if max_gen == 0 {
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

        // 2. Sample token 1 directly from prefill logits (included in TTFT).
        let mut sampler = build_sampler(model, cfg, req.grammar.as_deref())?;
        let mut decoder = encoding_rs::UTF_8.new_decoder();

        // llama_sampler_sample accepts the sampled token internally; do not call accept() again.
        let mut token = sampler.sample(ctx, last_logits_idx);
        let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut generated_tokens = 0usize;
        let mut decode_steps = 0usize;
        let mut decode_ms = 0.0;

        if !vocab.is_eog(token) {
            let bytes = vocab.token_to_piece(token, false, None);
            let piece = decode_piece(&mut decoder, &bytes, false);
            if piece.is_empty() || req.stream_tx.blocking_send(piece).is_ok() {
                generated_tokens = 1;

                // 3. Single-token decode loop.
                // `token` enters the KV cache only when decoded here, keeping `cached_tokens` exact.
                let t_decode = Instant::now();
                let mut n_cur = cached_tokens.len();
                let mut client_gone = false;

                while generated_tokens < max_gen && n_cur < ctx_limit {
                    batch.clear();
                    batch
                        .add(token, n_cur as i32, &[0], true)
                        .context("failed to append decode token to batch")?;
                    if let Err(e) = ctx.decode(batch) {
                        reset_cache(ctx, cached_tokens);
                        return Err(anyhow!("decode step failed at pos {n_cur}: {e}"));
                    }
                    cached_tokens.push(token);
                    n_cur += 1;
                    decode_steps += 1;

                    token = sampler.sample(ctx, 0);
                    if vocab.is_eog(token) {
                        break;
                    }

                    let bytes = vocab.token_to_piece(token, false, None);
                    let piece = decode_piece(&mut decoder, &bytes, false);
                    if !piece.is_empty() && req.stream_tx.blocking_send(piece).is_err() {
                        client_gone = true;
                        break; // Caller disconnected or user pressed Ctrl+C.
                    }
                    generated_tokens += 1;
                }
                if !client_gone {
                    let tail = decode_piece(&mut decoder, &[], true);
                    if !tail.is_empty() {
                        let _ = req.stream_tx.blocking_send(tail);
                    }
                }
                decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
            }
        }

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
    use super::compute_lcp;

    #[test]
    fn lcp_handles_partial_disjoint_and_exact_matches() {
        assert_eq!(compute_lcp(&[1, 2, 3], &[4, 5]), 0);
        assert_eq!(compute_lcp(&[1, 2, 3, 4], &[1, 2, 9, 8]), 2);
        // Full matches back off by 1 token so the final token produces logits.
        assert_eq!(compute_lcp(&[1, 2, 3], &[1, 2, 3]), 2);
        assert_eq!(compute_lcp(&[1, 2, 3], &[1, 2]), 1);
        assert_eq!(compute_lcp(&[1], &[1]), 0);
        assert_eq!(compute_lcp::<i32>(&[], &[1, 2]), 0);
        assert_eq!(compute_lcp(&[1, 2], &[]), 0);
    }

    #[cfg(feature = "mock")]
    #[tokio::test]
    async fn mock_handle_streams_valid_final_action() {
        use super::{EngineConfig, LlmHandle};
        use std::path::PathBuf;

        let handle = LlmHandle::spawn(EngineConfig {
            model_path: PathBuf::from("mock.gguf"),
            n_ctx: 2048,
            n_batch: 512,
            use_q8_kv: true,
            temperature: 0.1,
        });

        let (mut rx, done) = handle.generate("hello".into(), 64, None).await.unwrap();
        let mut out = String::new();
        while let Some(chunk) = rx.recv().await {
            out.push_str(&chunk);
        }
        let stats = done.await.unwrap().unwrap();
        assert!(out.contains(r#""tool":"final""#));
        assert_eq!(stats.generated_tokens, 12);
    }
}
