# ltfx-rs

Zero-Python, zero-MLX, pure-Rust native Apple Metal 3/4 NAX inference engine for **Lightricks LTX-2.5 (8-bit `INT8-ConvRot`)** joint audio-video generation on Apple Silicon.

## Architecture & Design Documents

- RFC: `clade:RFC-89`
- System Design: `clade:DES-419`
- Implementation Plan: `clade:PLAN-93`

## Workspace Layout

- `crates/core` (`ltfx-core`): Latent geometry, patchifiers, distilled/dev sigma schedules, Ancestral Euler SDE, and 3D/1D Split-RoPE frequency grids (`#![forbid(unsafe_code)]`).
- `crates/metal-runtime` (`ltfx-metal-runtime`): Isolated `objc2-metal` FFI boundary, dual-standard AOT embedded `.metallib` (Metal 3.1/3.2 + Metal 4.0 NAX), `MTLResidencySet`, `ScratchArena`, direct-`pread` `SafetensorsReader` with `.comfy_quant` support, Block-FWHT, INT8-ConvRot NAX GEMM, and Tiled FlashAttention.
- `apps/cli` (`ltfx`): Hardware inspection, M5 NAX microbenchmarks, and safetensors checkpoint inspector.

## Quick Start

```bash
cargo test --workspace
cargo run --release --bin ltfx -- info
cargo run --release --bin ltfx -- bench
```
