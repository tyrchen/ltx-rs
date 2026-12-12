# ltx-rs (`ltfx`)

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> ·
  <a href="https://tyrchen.github.io/ltx-rs/">Website & Benchmarks</a> ·
  <a href="https://github.com/tyrchen/ltx-rs/releases">macOS Releases</a>
</p>

A **Zero-Python, Zero-MLX, pure-Rust native Apple Silicon Metal 3 / Metal 4 NAX** inference engine and embedded Cinema Web Video Studio for **Lightricks LTX-2.5 (8-bit `INT8-ConvRot`)** joint audio-video generation.

`ltx-rs` compiles into a **single 11 MB signed macOS executable** (`4.3 MB` compressed release archive) with AOT-compiled **Metal 3.1 + Metal 4.0 NAX** shaders statically embedded (`193 KiB` portable Metal 3 + `258 KiB` M5+ Metal 4 NAX) — **no Python, no PyTorch, no ComfyUI, no C++ MLX runtime, and no external `.metallib` files**. On an Apple M5 Pro (64 GB), it drives up to **30.63 TFLOPS** mixed-precision `BF16 × INT8` matrix math and generates a **768×512 two-stage video with synchronized 48 kHz stereo audio in 14.3 s** (warm Web Studio cache) or **22.8 s** (strict `<= 22 GiB` cold CLI run).

Included out of the box:
- **6 modular Rust crates** (`ltfx-core`, `ltfx-metal-runtime`, `ltfx-gemma`, `ltfx-dit`, `ltfx-vae`, `ltfx-pipeline`), with **100% safe Rust (`#![forbid(unsafe_code)]`)** everywhere outside the thin Metal FFI boundary
- **Unified CLI (`ltfx`)** with `info`, `download`, `generate`, `serve`, `bench`, and `inspect` subcommands
- **Embedded Cinema Web Video Studio (`ltfx serve`)** bundled directly inside the binary via `rust-embed`, complete with live SSE stage telemetry, GPU VRAM cache eviction, model downloader, and history gallery
- **Adaptive Unified Memory management** — strict three-stage load-and-drop (`<= 22 GiB` peak) for CLI runs, or automatic hot-caching (`ResidencyPolicy::Auto`) with a 15-minute idle eviction watchdog for Web Studio

---

## Why `ltx-rs` vs. Python / ComfyUI / MLX?

Running Lightricks LTX-2.5 (12B Gemma 4 + 22B DiT + Video/Audio VAE + Upscaler) locally on Apple Silicon with Python typically requires multi-gigabyte PyTorch/ComfyUI environments, manual custom-node wiring for `INT8-ConvRot` (`comfy-kitchen`), and heavy memory overhead from Python allocators. `ltx-rs` replaces the entire Python/C++ stack with hand-written native Apple Metal compute kernels and deterministic unified-memory scheduling.

| Dimension | `ltx-rs` (`ltfx`, Rust + Native Metal 3/4 NAX) | Python / ComfyUI (PyTorch MPS) | Python MLX Pipelines |
| --- | --- | --- | --- |
| **Runtime Dependencies** | **Single 11 MB binary** + system `ffmpeg` (VideoToolbox H.264) | Python 3.11+ + PyTorch + ComfyUI + `comfy-kitchen` (~6+ GB env) | Python + C++ MLX runtime + external `mlx.metallib` |
| **Distribution Size** | **4.3 MB** `.tar.gz` (**11 MB** binary, embedded AOT `.metallib`) | Multi-GB virtualenv & custom nodes | Hundreds of MB + 180–226 MB external `mlx.metallib` |
| **Metal 4 NAX Hardware Matmul** | **Native `mpp::tensor_ops::matmul2d` (`BF16 × INT8`, up to 30.63 TFLOPS)** | Not exposed on PyTorch MPS | Partial / graph-scheduled |
| **INT8-ConvRot (`H4^⊗4`) Support** | **Native Regular Hadamard + fused GELU+FWHT GPU kernels** | Requires `comfy-kitchen` CUDA/CPU fallbacks | Requires custom conversion / re-quantization |
| **768×512 17f Two-Stage + 48 kHz Audio** | **14.3 s** (warm Studio) / **22.8 s** (cold CLI, M5 Pro) | Minutes / frequent MPS OOM or CPU fallback | Higher Python dispatch & lazy-graph overhead |
| **Peak Unified Memory Control** | **`<= 22 GiB`** (CLI strict 3-stage) or **`~37.4 GiB`** (64 GB Studio hot cache + 15m auto-evict) | High fragmentation (PyTorch MPS allocator) | Manual cache clearing |
| **Video VAE Decode (768×512 17f)** | **1.7–1.9 s** (Channels-Last NHWC BF16 + chunked im2col + NAX, **21.8×** faster) | Slow 3D Conv on MPS (often tiled on CPU) | Standard NCHW/NHWC graph |
| **Built-in Web Studio & API** | **Embedded Cinema Web Studio + REST/SSE API** (`ltfx serve`) | External browser + Node/Python ComfyUI server | CLI / Python scripts |

---

## Core Features

- **Native Official `Lightricks/LTX-2.5` 8-bit `INT8-ConvRot` Weights**: Direct `pread` zero-copy loading of all 5 official `.safetensors` checkpoints (~37.0 GiB / 39.7 GB total) with native `.comfy_quant` metadata parsing — no format conversion required.
- **Three-Stage Memory-Isolated & Adaptive Caching Pipeline**:
  1. **Stage A — Gemma 4 12B Text Encoder (`ltfx-gemma`)**: Prefix-trimmed execution runs only real prompt tokens before right-padding (**3.1 s → 0.2 s**, 15.5× faster), with hybrid sliding/full attention and `FeatureExtractorV2`.
  2. **Stage B — 22B Asymmetric Dual-Stream AV DiT (`ltfx-dit`)**: 48-layer Audio-Video Transformer with 8-layer `Embeddings1DConnector`, `f64` 3D/1D Split-RoPE, zero-sync dual-arena block pipelining, x2 `SpatialLatentUpsampler`, and optional 2-step official TDP Stage-2 refinement.
  3. **Stage C — Streaming Video/Audio VAE & Hardware Mux (`ltfx-vae` + `ltfx-pipeline`)**: Channels-Last NHWC BF16 `ConvVideoDecoder` (21.8× faster via chunked im2col + NAX GEMM), 2D Causal `AudioVaeDecoder` + BigVGAN v2 **48 kHz stereo vocoder**, and temporal-overlap streaming directly into Apple Silicon **`h264_videotoolbox`** MP4 (`+faststart`).
- **3 Built-in Speed / Quality Presets**:
  - `draft` — Fast 1-stage preview (`384×256`, 256 text tokens, 8 steps)
  - `balanced` — Daily HD output (`768×512` via x2 upscaler + 2-step TDP Stage 2, 256 text tokens)
  - `cinema` — Full cinema quality (`1536×1024` via x2 upscaler + 3-step Stage 2, 1024 text tokens)
- **Embedded Cinema Web Video Studio (`ltfx serve`)**: Zero-build dark cinema UI served at `http://127.0.0.1:8787` with real-time SSE progress & VRAM gauges, one-click `Evict VRAM`, resumable model downloads, prompt presets, and a persistent MP4 history gallery.

---

## Architecture

### System Architecture

![ltx-rs System Architecture](docs/diagrams/architecture.svg)

<p align="center">
  <em>Editable source: <a href="docs/diagrams/architecture.excalidraw">architecture.excalidraw</a></em>
</p>

### Three-Stage Pipeline & Unified Memory Layout

![LTX-2.5 Three-Stage Pipeline & Unified Memory Layout](docs/diagrams/pipeline-memory.svg)

<p align="center">
  <em>Editable source: <a href="docs/diagrams/pipeline-memory.excalidraw">pipeline-memory.excalidraw</a></em>
</p>

### Engineering Highlights

1. **Dual-Tier AOT Metal 3.1 / Metal 4.0 NAX Runtime (`ltfx-metal-runtime`)**
   - `build.rs` AOT-compiles hand-written MSL shaders via `xcrun metal` with explicit `-mmacos-version-min` targets into two statically embedded `.metallib` archives inside a single Apple Silicon executable:
     - **Metal 4.0 NAX** (`macOS 26.0+`, M5+): direct-device mixed-precision `mpp::tensor_ops::matmul2d` (`tensor<device bfloat> × tensor<device int8_t> → float`, full K-dimension hardware scheduling), achieving **30.63 TFLOPS** (matching dense BF16 at 30.95 TFLOPS) without sacrificing activation precision to W8A8.
     - **Metal 3.1 Portable** (`macOS 14.0+`, M1–M5): native hardware `bfloat` + SIMD compute fallback, automatically selected on M1–M4 Macs or older macOS versions.
2. **Zero-Sync Dual-Arena DiT Pipelining & Register-Resident FlashAttention**
   - Eliminates inter-layer GPU/CPU synchronization stalls across all 48 DiT blocks via alternating dual scratch arenas, single-buffer modulation packing, cross-step RoPE workspace caching, fused GELU+FWHT FFN kernels, and register-resident `BQ=32 / BK=32` FlashSDPA (**2.73×** faster).
3. **Strict Safety Boundary (`#![forbid(unsafe_code)]`)**
   - All `unsafe` `objc2-metal` FFI is isolated solely inside `crates/metal-runtime`. All six higher-level crates (`ltfx-core`, `ltfx-gemma`, `ltfx-dit`, `ltfx-vae`, `ltfx-pipeline`, and `ltfx`) compile with `#![forbid(unsafe_code)]`.
4. **Adaptive GPU Residency Policies (`ResidencyPolicy`)**
   - CLI runs default to `ResidencyPolicy::None` (load → run → drop per stage, keeping peak GPU memory `<= 22 GiB`). `ltfx serve` uses `ResidencyPolicy::Auto` (`All` on `>= 48 GiB` working set, `DitAndVae` on `>= 32 GiB`, `None` below) with a 15-minute idle watchdog and instant `POST /api/cache/evict`.

### Workspace Crates

| Crate | Type | Responsibility |
| --- | --- | --- |
| [`crates/core`](crates/core) (`ltfx-core`) | Library | Latent geometry, patchifiers, distilled Stage-1/Stage-2/TDP sigma schedules, FP32 Ancestral Euler SDE, `f64` 3D/1D Split-RoPE, and `QualityPreset` (`#![forbid(unsafe_code)]`) |
| [`crates/metal-runtime`](crates/metal-runtime) (`ltfx-metal-runtime`) | Library | Isolated `objc2-metal` FFI, dual-tier AOT `.metallib` (Metal 3.1 + Metal 4.0 NAX), `MTLResidencySet`, `ScratchArena`, direct-`pread` `SafetensorsReader`, Regular Hadamard H4, NAX GEMM, FlashSDPA, and VAE kernels |
| [`crates/gemma`](crates/gemma) (`ltfx-gemma`) | Library | Pure-Metal Gemma 4 12B INT8-ConvRot text encoder with prefix trimming, embedded tokenizer, and `FeatureExtractorV2` (`#![forbid(unsafe_code)]`) |
| [`crates/dit`](crates/dit) (`ltfx-dit`) | Library | Pure-Metal 22B 48-layer asymmetric dual-stream AV DiT, 8-layer Video/Audio `Embeddings1DConnector`, gated attention, and AdaLN (`#![forbid(unsafe_code)]`) |
| [`crates/vae`](crates/vae) (`ltfx-vae`) | Library | Channels-Last NHWC BF16 `ConvVideoDecoder`, x2 `SpatialLatentUpsampler`, 2D Causal `AudioVaeDecoder`, and BigVGAN v2 48 kHz stereo vocoder (`#![forbid(unsafe_code)]`) |
| [`crates/pipeline`](crates/pipeline) (`ltfx-pipeline`) | Library | Three-stage orchestrator, adaptive residency cache, resumable HF `ModelRegistry`, and streaming VideoToolbox/FFmpeg MP4 muxer (`#![forbid(unsafe_code)]`) |
| [`apps/cli`](apps/cli) (`ltfx`) + [`apps/studio`](apps/studio) | Binary | Unified CLI (`info`, `download`, `generate`, `serve`, `bench`, `inspect`) + `rust-embed` Cinema Web Video Studio & Axum HTTP/SSE server (`#![forbid(unsafe_code)]`) |

---

## Measured Benchmarks (Apple M5 Pro 64 GB)

### End-to-End Generation (`768×512, 17 frames`, Two-Stage + 48 kHz Stereo Audio)

| Stage / Configuration | Gemma 4 | DiT Stage 1 (8x) | Upscaler | DiT Stage 2 | Video VAE | Audio + Mux | Total | Speedup vs. v0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial implementation (cold, `ctx=1024`, 3-step S2) | 3.1 s | 24.4 s | 1.9 s | 17.0 s | 128.3 s | 0.9 s | **175.6 s** | 1.0× |
| Pre-optimization baseline (cold, `ctx=1024`, 3-step S2) | 3.1 s | 24.4 s | 1.9 s | 17.0 s | 41.5 s | 0.9 s | **87.9 s** | 2.0× |
| After P0 (NHWC VAE + Gemma prefix trim + zero-sync DiT) | 0.2 s | 22.9 s | 1.7 s | 16.5 s | 1.9 s | 0.9 s | **51.6 s** | 3.4× |
| After P0 + P1 (Direct NAX GEMM + Register FlashSDPA) | 0.2 s | 8.3 s | 1.7 s | 6.8 s | 1.9 s | 0.9 s | **27.5 s** | 6.4× |
| **CLI Cold (`Balanced` preset, `ctx=256`, 2-step TDP S2)** | 0.3 s | 6.6 s | 1.8 s | 4.2 s | 2.0 s *(incl. mux)* | 0.7 s | **22.8 s** | **7.7×** |
| **Web Studio Warm (`ResidencyPolicy::All`, zero reload)** | **0.2 s** | **6.6 s** | **1.4 s** | **3.8 s** | **1.7 s** *(incl. mux)* | **0.6 s** | **14.3 s** | **12.3×** |
| CLI Cold (`Draft` preset, `384×256` 1-stage, `ctx=256`) | 0.2 s | 6.7 s | — | — | 0.9 s *(incl. mux)* | 0.7 s | **15.6 s** | — |

### Metal 4 NAX vs. Metal 3 SIMD Microbenchmarks (`ltfx bench`, Apple M5 Pro)

| Kernel | Metal 4.0 NAX (`mpp::tensor_ops::matmul2d`) | Metal 3.1 Portable SIMD | Hardware Speedup |
| --- | ---: | ---: | ---: |
| `Linear [2048×4096 → 4096]` INT8-ConvRot | **2.87–3.22 ms (21.4–23.9 TFLOPS)** | 19.91 ms (3.45 TFLOPS) | **6.2–6.9×** |
| `Linear [2048×4096 → 4096]` INT8-shared | **2.41–2.52 ms (27.3–28.5 TFLOPS)** | 19.90 ms (3.45 TFLOPS) | **7.9–8.3×** |
| `Linear [2048×4096 → 16384]` INT8-ConvRot | **9.20–9.64 ms (28.5–29.9 TFLOPS)** | 76.93 ms (3.57 TFLOPS) | **8.0–8.4×** |
| `Linear [2048×4096 → 16384]` INT8-shared | **8.97–9.17 ms (30.0–30.6 TFLOPS)** | 76.96 ms (3.57 TFLOPS) | **8.4–8.6×** |
| `Linear [2048×4096 → 16384]` BF16 | **8.88–9.28 ms (29.6–31.0 TFLOPS)** | 89.01 ms (3.09 TFLOPS) | **9.6–10.0×** |
| `FlashSDPA [L=2048, H=32, D=128]` | **22.98–23.22 ms (2.96–2.99 TFLOPS)** | 346.50 ms (0.20 TFLOPS) | **14.9–15.1×** |
| `FlashSDPA [L=4096, H=32, D=128]` | **92.52–93.21 ms (2.95–2.97 TFLOPS)** | 1463.31 ms (0.19 TFLOPS) | **15.7–15.8×** |

---

## Quick Start

> **Requirements**:
> - **Hardware & OS**: Apple Silicon Mac (M1 / M2 / M3 / M4 / M5), **macOS 14.0+ (Sonoma through Tahoe/26+)**. Recommended **32 GB+ Unified Memory** (64 GB+ unlocks zero-reload `ResidencyPolicy::All` in Web Studio).
> - **MP4 Muxer**: `ffmpeg` in `PATH` (`brew install ffmpeg`) for hardware `h264_videotoolbox` MP4 encoding.
> - **Model Weights**: Accept the license on [`Lightricks/LTX-2.5`](https://huggingface.co/Lightricks/LTX-2.5) and set `HF_TOKEN` (or sign in via `huggingface-cli login`). Total download is ~37.0 GiB (5 safetensors files), cached under `~/.cache/ltfx/models/LTX-2.5`.

### Option 1: One-Line Installer (Recommended)

Installs the latest signed Apple Silicon binary (auto-verifies SHA-256 checksum & Apple Developer ID code signature):

```bash
curl -fsSL https://tyrchen.github.io/ltx-rs/install.sh | sh

# Probe Apple Silicon GPU, Metal 4 NAX status, working set, and model readiness
ltfx info
```

Optional environment variables: `LTFX_VERSION=v0.1.0` (pin a release tag), `LTFX_INSTALL_DIR=~/.local/bin` (custom install path). You can also download archives directly from [GitHub Releases](https://github.com/tyrchen/ltx-rs/releases) or browse the [Release Showcase](https://tyrchen.github.io/ltx-rs/#releases).

### Option 2: Build from Source with Cargo

```bash
git clone https://github.com/tyrchen/ltx-rs.git
cd ltx-rs
cargo install --path apps/cli --locked
```

### Download Official LTX-2.5 8-bit Weights

```bash
export HF_TOKEN="hf_..."
ltfx download   # Resumable HTTP Range downloader (~37.0 GiB total)
```

### Launch Embedded Cinema Web Studio

```bash
ltfx serve      # Starts Web Studio & REST/SSE API at http://127.0.0.1:8787
```

Open `http://127.0.0.1:8787` to generate synchronized audio-video clips, monitor live GPU VRAM & stage telemetry, toggle `Draft` / `Balanced` / `Cinema` presets, evict VRAM cache on demand, and browse your MP4 gallery.

### CLI Usage

```bash
# 1. Fast 1-stage preview (384x256, 256 text tokens)
ltfx generate \
  --preset draft --frames 25 \
  --prompt "A misty bamboo forest at sunrise with golden sunbeams and gentle wind rustling leaves" \
  --output bamboo_draft.mp4

# 2. Balanced HD two-stage output (768x512, x2 upscaler, 2-step TDP Stage 2 + 48 kHz stereo audio)
ltfx generate \
  --preset balanced --frames 49 \
  --prompt "A cinematic tracking shot through a rain-soaked Tokyo neon alley at midnight, soft jazz drifting from an open doorway, steady rain pattering on umbrellas" \
  --output tokyo_rain.mp4

# 3. Full Cinema quality (1536x1024, 3-step Stage 2, 1024 text tokens)
ltfx generate \
  --preset cinema --frames 49 --seed 42 \
  --prompt "Ocean waves crashing against a rocky lighthouse at sunset, seagulls calling over the surf" \
  --output lighthouse_cinema.mp4

# 4. Run Metal 4 NAX & Metal 3 SIMD microbenchmarks
ltfx bench
ltfx bench --metal3

# 5. Inspect any .safetensors checkpoint (.comfy_quant layers & dtype breakdown)
ltfx inspect ~/.cache/ltfx/models/LTX-2.5/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors
```

### Embedding as a Rust Library (`ltfx-pipeline`)

```rust
use std::{path::Path, sync::Arc};
use ltfx_core::QualityPreset;
use ltfx_metal_runtime::MetalContext;
use ltfx_pipeline::{LtxPipeline, ModelRegistry, ResidencyPolicy, default_models_dir};

fn main() -> anyhow::Result<()> {
    let ctx = Arc::new(MetalContext::new()?);
    let registry = ModelRegistry::new(default_models_dir());
    let pipeline = LtxPipeline::with_residency_policy(ctx, registry, ResidencyPolicy::Auto)?;

    let cfg = QualityPreset::Balanced.to_config(42, 49, 24.0, true);
    let meta = pipeline.generate(
        "A misty bamboo forest at sunrise with golden sunbeams and gentle wind",
        &cfg,
        Path::new("bamboo.mp4"),
        |ev| println!("[{:>5.1}% | GPU {} MiB] {}", ev.progress_pct, ev.gpu_allocated_mib, ev.message),
    )?;
    println!("Saved {} ({}x{}, {:.1}s)", meta.filename, meta.width, meta.height, meta.generation_secs);
    Ok(())
}
```

---

## HTTP & SSE API Reference (`ltfx serve`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Embedded Cinema Web Video Studio |
| `GET` | `/api/info` | GPU device, Metal 4 NAX & `MTLResidencySet` support, embedded `.metallib` size, VRAM & cache status |
| `POST` | `/api/cache/evict` | Immediately free cached GPU model weights (`409` if generation is active) |
| `GET` | `/api/models` | Download readiness & byte counts for all 5 `Lightricks/LTX-2.5` weight files |
| `POST` | `/api/models/download` | Trigger background HTTP Range resumable download of missing weights |
| `POST` | `/api/generate` | Queue a synchronized audio-video generation job (`prompt`, `stage1_height`, `stage1_width`, `num_frames`, `two_stage`, `fast_stage2`, `text_context_len`, `enable_audio`, `seed`) |
| `GET` | `/api/jobs/{id}/events` | Server-Sent Events (SSE) stream emitting `progress`, `complete`, and `job_error` events |
| `GET` | `/api/outputs` | List generated MP4 clips and sidecar metadata sorted newest-first |
| `DELETE` | `/api/outputs/{filename}` | Delete a generated MP4 and its metadata JSON |
| `GET` | `/media/{filename}` | Serve generated MP4 video files directly |

---

## Development & Release Automation

```bash
make build-release    # Build workspace release binaries
make lint             # cargo fmt --check + clippy -D warnings
make test             # cargo test --workspace (includes Metal 3/4 kernel tests)
make doc              # RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
make ci               # lint + test + doc
make package-macos    # Build (minos=14.0), Developer ID sign & package dist/ltfx-v<ver>-aarch64-apple-darwin.tar.gz + .sha256
make publish-release  # Package macOS release, tag, publish GitHub Release & refresh docs/releases.json
```

## License

MIT — see [LICENSE.md](LICENSE.md).
