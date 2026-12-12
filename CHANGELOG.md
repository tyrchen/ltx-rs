# Changelog

All notable changes to `ltx-rs` (`ltfx`) will be documented in this file.

## [0.1.0] - 2026-12-12

### Features

- **Native Apple Metal 3.1 + Metal 4.0 NAX Runtime (`ltfx-metal-runtime`)**:
  - Dual-tier AOT `.metallib` statically embedded inside a single universal Apple Silicon binary (`-mmacos-version-min=14.0` for portable Metal 3.1 SIMD across M1–M5, `-mmacos-version-min=26.0` for M5+ Metal 4.0 NAX `mpp::tensor_ops::matmul2d`).
  - Direct-device mixed-precision `BF16 × INT8` NAX GEMM achieving up to **30.63 TFLOPS** on Apple M5 Pro, paired with Regular Hadamard (`H4^kron4 / sqrt(G)`) ConvRot rotation, fused GELU+FWHT FFN kernels, and register-resident `BQ=32 / BK=32` FlashAttention-2.
  - Direct-`pread` `SafetensorsReader` with `.comfy_quant` support, `MTLResidencySet` (macOS 15+), and bump-reset `ScratchArena`.
- **Full Lightricks LTX-2.5 (8-bit `INT8-ConvRot`) Joint Audio-Video Pipeline**:
  - `ltfx-core`: Latent geometry, patchifiers, distilled Stage-1/Stage-2/TDP sigma schedules, FP32 Ancestral Euler SDE, `f64` 3D/1D Split-RoPE, and `Draft` / `Balanced` / `Cinema` presets (`#![forbid(unsafe_code)]`).
  - `ltfx-gemma`: Pure-Metal Gemma 4 12B INT8-ConvRot text encoder with prefix-trimmed execution, embedded tokenizer, and `FeatureExtractorV2`.
  - `ltfx-dit`: Pure-Metal 22B 48-layer asymmetric dual-stream Audio-Video DiT with zero-sync dual-arena block pipelining and 8-layer Video/Audio `Embeddings1DConnector`.
  - `ltfx-vae`: Channels-Last NHWC BF16 `ConvVideoDecoder` (21.8× faster via chunked im2col + Metal 4 NAX GEMM), x2 `SpatialLatentUpsampler`, 2D Causal `AudioVaeDecoder`, and BigVGAN v2 48 kHz stereo vocoder.
  - `ltfx-pipeline`: Three-stage memory-isolated orchestrator (`Stage A Gemma → Stage B 22B DiT → Stage C VAE + streaming h264_videotoolbox MP4 muxer`), adaptive GPU model residency cache (`ResidencyPolicy::Auto/All/DitAndVae/None`) with 15-minute idle eviction, and resumable Hugging Face downloader.
- **Unified CLI & Embedded Cinema Web Studio (`ltfx`)**:
  - Zero-build HTML5/JS/CSS Web Video Studio embedded via `rust-embed` (`ltfx serve` at `http://127.0.0.1:8787`), with real-time SSE telemetry, GPU memory & cache eviction controls, quality presets, model manager, and output gallery.
  - CLI subcommands: `info`, `download`, `generate`, `serve`, `bench`, `inspect`.
- **Distribution & Docs**:
  - Signed macOS Apple Silicon standalone binary (`aarch64-apple-darwin`) with SHA-256 checksum and one-line installer (`install.sh`).
  - Bilingual English & Simplified Chinese documentation and GitHub Pages showcase.
