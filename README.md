# ltfx-rs

Zero-Python, zero-MLX, pure-Rust native Apple Metal 3/4 NAX inference engine and embedded Web Video Studio for **Lightricks LTX-2.5 (8-bit `INT8-ConvRot`)** joint audio-video generation on Apple Silicon.

## Architecture & Design Documents

- RFC: `clade:RFC-89`
- System Design: `clade:DES-419`
- Implementation Plan: `clade:PLAN-93`

## Workspace Layout

- `crates/core` (`ltfx-core`): Video/Audio latent geometry, patchifiers, distilled sigma schedules, FP32 Ancestral Euler SDE, and `f64` 3D/1D Split-RoPE frequency grids (`#![forbid(unsafe_code)]`).
- `crates/metal-runtime` (`ltfx-metal-runtime`): Isolated `objc2-metal` FFI boundary, dual-standard AOT embedded `.metallib` (Metal 3.1/3.2 + Metal 4.0 NAX `mpp::tensor_ops::matmul2d`), `MTLResidencySet`, `ScratchArena`, direct-`pread` `SafetensorsReader` with `.comfy_quant` support, Block-FWHT, INT8-ConvRot NAX GEMM, Tiled FlashAttention-2, and FP32 3D/2D/1D VAE/Vocoder shaders.
- `crates/gemma` (`ltfx-gemma`): Pure-Metal Gemma 4 12B INT8-ConvRot text encoder with embedded tokenizer, hybrid sliding/full attention (`attention_k_eq_v`, `layer_scalar`, proportional RoPE), and `FeatureExtractorV2`.
- `crates/dit` (`ltfx-dit`): Pure-Metal 22B 48-layer asymmetric dual-stream Audio-Video DiT with 8-layer Video/Audio `Embeddings1DConnector`, 3D/1D Split-RoPE, gated attention, and AdaLN modulation.
- `crates/vae` (`ltfx-vae`): Pure-Metal FP32 `SpatialLatentUpsampler` (x2), `ConvVideoDecoder` (with spatial tiling & feathering), 2D Causal `AudioVaeDecoder`, and BigVGAN v2 48 kHz stereo vocoder.
- `crates/pipeline` (`ltfx-pipeline`): Three-stage memory-isolated orchestrator (Stage A Gemma 4 → Drop → Stage B 22B DiT → Drop → Stage C VAE + Apple Silicon VideoToolbox MP4 muxer) and resumable Hugging Face model downloader.
- `apps/studio`: Zero-build HTML5/JS/CSS cinema-grade Web Video Studio embedded directly into the `ltfx` binary via `rust-embed`.
- `apps/cli` (`ltfx`): Unified CLI and Axum HTTP/SSE Studio server.

## Quick Start

```bash
# Install locally
cargo install --path apps/cli

# Check GPU (Apple M5 Pro Metal 4 NAX), Working Set, and 8-bit model readiness
ltfx info

# Download Lightricks/LTX-2.5 official 8-bit INT8-ConvRot weights (~39.7 GiB total)
ltfx download

# Launch the embedded Web Video Studio (http://127.0.0.1:8787)
ltfx serve

# Or generate directly from CLI
ltfx generate \
  --prompt "A misty bamboo forest at sunrise with golden sunbeams and gentle wind rustling leaves" \
  --height 512 --width 768 --frames 49 \
  --output bamboo.mp4

# Run Apple Silicon Metal 4 NAX vs Metal 3 SIMD microbenchmarks
ltfx bench
```
