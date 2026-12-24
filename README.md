# mini-llm

![Rust](https://img.shields.io/badge/Rust-stable-orange?logo=rust)
![llama-cpp-2](https://img.shields.io/badge/llama--cpp--2-0.1.161-blue)
![CUDA](https://img.shields.io/badge/CUDA-13.5-76B900?logo=nvidia)
![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6?logo=windows)
![VRAM](https://img.shields.io/badge/Target%20VRAM-4%E2%80%938%20GB-success)

**A VRAM-aware, single-binary local LLM coding agent written in Rust — engineered to run 7B coding models fast, safely, and deterministically on 4–8 GB laptop GPUs.**

Most local agent wrappers treat VRAM as infinite: they leave KV caches in F16, re-prefill whole system prompts on every turn, feed raw 3,000-token files into context, and burn seconds retrying malformed JSON tool calls. On a 6 GB laptop GPU under Windows, one spillover into shared system RAM collapses throughput.

**mini-llm** fixes the bottlenecks where they actually hurt — pairing `llama-cpp-2` + CUDA with automatic VRAM budgeting, longest-common-prefix KV cache reuse, per-tool strict GBNF grammars, and token-lean native Rust tools.

---

## Highlights

- **VRAM Guard (`doctor` & `init`)** — Queries `nvidia-smi`, reserves headroom for Windows desktop overhead, selects safe `n_ctx` / `n_batch` values, enables `Q8_0` KV caching for GPUs with ≤ 8 GiB VRAM, and keeps quantized embedding lookups in `CPU_Mapped` RAM instead of wasting VRAM.
- **KV-Cache Prefix Reuse (`compute_lcp`)** — Pins static system instructions at index 0, skips eviction on pure-append turns, evicts only diverging suffixes via `clear_kv_cache_seq`, compacts stale middle tool outputs in batches, and prints live `reused_tokens`, `TTFT`, and `decode tok/s` telemetry every turn.
- **First-Pass Strict Tool Calling (GBNF)** — Constrains sampling per tool branch (`list_files`, `search`, `read_lines`, `patch_file`, `run_cmd`, `final`) before decoding, eliminating retry loops on compact 7B models.
- **Token-Lean Native Rust Toolbelt** — Workspace-sandboxed `.gitignore`-aware regex search, bounded line-range reads, CRLF-preserving unique-match patching, ANSI-stripped command output with head/tail truncation, and interactive shell confirmation.
- **Dedicated Inference Thread + Instant Cancel** — Isolates `LlamaBackend`, `LlamaModel`, and `LlamaContext` on a single OS thread (zero `unsafe` self-referential lifetimes) communicating with `tokio` via bounded channels, so `Ctrl+C` or HTTP client disconnects halt GPU work immediately.
- **One Binary, Six Modes** — `doctor`, `init`, `chat`, `agent`, `serve` (OpenAI-compatible HTTP/SSE), and `bench`.
- **GPU-Less CI Ready** — Ships with a `--features mock` backend so formatting, `clippy`, and unit tests run on standard CI runners with no NVIDIA GPU.

---

## Measured Benchmarks (RTX 3050 6GB Laptop GPU)

All numbers below were measured directly on stock laptop hardware running **`Qwen2.5.1-Coder-7B-Instruct-Q4_K_S.gguf`** (`4,251 MiB` on disk) via `llama-cpp-2 = "=0.1.161"` with CUDA 13.5.

### Hardware & VRAM Profile (`mini-llm doctor` + CUDA load logs)

| Metric | Measured Value | Notes |
| :--- | :--- | :--- |
| GPU | NVIDIA GeForce RTX 3050 6GB Laptop GPU | `6,144 MiB` total (`6,001 MiB` free at check time) |
| Recommended profile | `n_ctx=16384`, `n_batch=512`, `Q8_KV=true` | `453 MiB` headroom after `900 MiB` Windows reserve |
| Layers offloaded | `29 / 29` to `CUDA0` | Output layer + 27 repeating layers |
| `CUDA0` model weights | `3,953.22 MiB` | Full transformer weights in VRAM |
| `CPU_Mapped` embeddings | `292.36 MiB` | `token_embd.weight` (`q4_K`) kept in system RAM |
| `CUDA0` compute buffer | `329.02 – 341.09 MiB` | Scratch workspace matched predicted allocation |
| `CUDA_Host` compute buffer | `32.02 – 44.10 MiB` | Pinned host staging buffer |

### Inference & Prefix-Cache Telemetry

| Workload | Prompt Tok | Reused | Cache Hit | TTFT | Output | Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-prompt CUDA baseline | — | — | — | — | `412` tok in `11.50 s` | **`35.83 tok/s`** |
| `bench` Run 3 (warm, CUDA Graph reused) | `207` | `206` | **`99.5%`** | **`31.6 ms`** | `51` tok | **`32.72 tok/s`** |

> Re-run `mini-llm bench --runs 3 --output bench.jsonl` on your own GPU to record cold-vs-warm prefill deltas side by side (and check `bench.jsonl` to add your Run 1 cold baseline above).

---

## Architecture

```text
  CLI (clap) / OpenAI-Compatible HTTP/SSE (axum)
        │
        ▼
  agent.rs (Bounded ReAct loop + batched compaction) ──► tools.rs (sandboxed native Rust)
        │
        │  tokio mpsc (streaming chunks) + oneshot (GenStats)
        ▼
  llm.rs (Dedicated OS thread owning LlamaModel + LlamaContext)
        ├── compute_lcp() prefix reuse + Q8_0 KV cache
        ├── LlamaSampler::grammar() strict per-tool GBNF
        └── encoding_rs streaming UTF-8 decoder ──► CUDA0 (RTX GPU)
```

| Module | Responsibility |
| :--- | :--- |
| `src/main.rs` | `clap` CLI wiring `doctor`, `init`, `chat`, `agent`, `serve`, and `bench` |
| `src/config.rs` | `nvidia-smi` detection, VRAM Guard sizing, `.gguf` discovery, `%APPDATA%\mini-llm\config.json` |
| `src/metrics.rs` | `GenStats` (`reused_tokens`, `cache_hit_ratio`, `ttft_ms`, `decode_tps`) & JSONL export |
| `src/protocol.rs` | Flat `AgentAction` serde contract, per-tool `AGENT_ACTION_GBNF`, pinned system prompt |
| `src/tools.rs` | Sandboxed `list_files`, `search`, `read_lines`, `patch_file`, and `run_cmd` + unit tests |
| `src/agent.rs` | ChatML formatting, bounded step loop, batched history compaction |
| `src/llm.rs` | Resident worker thread, prefix-cache eviction, GBNF sampling, mock backend |
| `src/server.rs` | Local `axum` server (`/health`, `/v1/models`, `/v1/chat/completions` with SSE) |

---

## Quickstart (Windows)

### 1. Install
Download and run `mini-llm-setup-v0.1.0-win64-cuda.exe` from the **Releases** page (keep **Add mini-llm to User PATH** checked), or extract `mini-llm-v0.1.0-win64-cuda-portable.zip`. Verify checksums against `SHA256SUMS.txt`.

> No `.gguf` weights are bundled inside the installer. `mini-llm doctor` automatically discovers local models in `~/.lmstudio/models` and `~/models`.

### 2. Inspect Hardware & Save Default Config
Open a fresh PowerShell window:

```powershell
mini-llm doctor
mini-llm init --model "C:\path\to\Qwen2.5.1-Coder-7B-Instruct-Q4_K_S.gguf"
```

Config is saved to `%APPDATA%\mini-llm\config.json` with auto-tuned `n_ctx`, `n_batch`, and `use_q8_kv`.

### 3. Run the Coding Agent, Chat, Server, or Benchmark

```powershell
# Autonomous coding agent (prompts before running shell commands unless --auto-approve is passed)
mini-llm agent --workspace . --task "List the files in src and summarize what llm.rs does." --max-steps 6

# Interactive streaming chat with live KV-cache stats
mini-llm chat

# Cold vs warm prefix-cache benchmark (+ JSONL export)
mini-llm bench --runs 3 --output bench.jsonl

# Local OpenAI-compatible HTTP/SSE server
mini-llm serve --bind 127.0.0.1:8080
```

Test the local server from another terminal:

```powershell
Invoke-RestMethod [http://127.0.0.1:8080/health](http://127.0.0.1:8080/health)
```

```powershell
curl.exe -N [http://127.0.0.1:8080/v1/chat/completions](http://127.0.0.1:8080/v1/chat/completions) `
  -H "Content-Type: application/json" `
  -d '{"stream":true,"messages":[{"role":"user","content":"Explain KV prefix caching in one sentence."}]}'
```

---

## Tool Safety & Context Caps

Every agent action is validated with `serde_json` after GBNF-constrained sampling and executed inside strict guardrails:

- **Path canonicalization** — Absolute paths and `..` traversals outside `--workspace` are rejected.
- **Interactive shell confirmation** — `run_cmd` asks `[y/N]` unless `--auto-approve` is explicitly passed, runs with a **60-second timeout**, and terminates the child process if dropped.
- **Token-lean hard limits** — `list_files` caps at 200 entries, `search` caps at 50 hits (skipping files > 512 KiB), `read_lines` caps at 200 lines, and `run_cmd` strips ANSI codes and head/tail truncates output to 6,000 characters.
- **CRLF-safe unique patches** — `patch_file` normalizes line endings for matching, preserves the file's original CRLF/LF style on write, and refuses ambiguous (duplicate or missing) targets.

---

## Build From Source & Package Installer

### Prerequisites
- Rust stable (`rustup`)
- CMake + Visual Studio Build Tools (MSVC)
- NVIDIA CUDA Toolkit (tested with **CUDA 13.5** for real GPU builds)
- [Inno Setup 6](https://jrsoftware.org/isinfo.php) (for compiling the `.exe` installer)

### GPU-Less Development & CI Checks

```powershell
cargo fmt --all -- --check
cargo clippy --no-default-features --features mock --all-targets -- -D warnings
cargo test --no-default-features --features mock
```

*(Ensure `Cargo.toml` marks `llama-cpp-2` optional under `cuda = ["dep:llama-cpp-2"]` with `default = ["cuda"]` so mock builds skip CUDA compilation.)*

### Release Build & Windows Installer

```powershell
# Stages mini-llm.exe, docs, and CUDA runtime DLLs, builds portable ZIP + Inno Setup .exe + SHA256SUMS.txt
powershell -ExecutionPolicy Bypass -File .\scripts\build-installer.ps1 -Version "0.1.0"

# Optional: binary-only build for users who already have the CUDA runtime installed
powershell -ExecutionPolicy Bypass -File .\scripts\build-installer.ps1 -Version "0.1.0" -NoCudaDlls
```

> **Redistribution note:** Review NVIDIA's CUDA Toolkit EULA before publicly redistributing bundled `cudart64_*.dll`, `cublas64_*.dll`, or `cublasLt64_*.dll` binaries.

---

## Roadmap

- [ ] Enable and benchmark Flash Attention flag in `llama-cpp-2` `LlamaContextParams`
- [ ] Add `tree-sitter` AST skeleton outlining so large source files consume a fraction of context
- [ ] Snapshot pre-warmed system-prompt KV prefixes to disk (`SeqState`) for near-zero cold starts
- [ ] Add local semantic code search using bundled embedding `.gguf` models
- [ ] Expose the sandboxed toolbelt over MCP (`rmcp`)
- [ ] Add Linux/WSL2 build targets and release archives

---

## Contributing & License

Issues and pull requests are welcome! Contributors without an NVIDIA GPU can run the full formatter, linter, and unit test suite using `--no-default-features --features mock`.

See `LICENSE` for license terms.