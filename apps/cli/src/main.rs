//! CLI entry point for `ltfx-rs` (`info`, `bench`, `inspect`).
#![allow(clippy::print_stdout, clippy::cast_precision_loss)]

use std::{path::PathBuf, sync::Arc, time::Instant};

use anyhow::Result;
use clap::{Parser, Subcommand};
use half::bf16;
use ltfx_metal_runtime::{LinearWeight, MetalContext, MetalOps, SafetensorsReader, ScratchArena};

#[derive(Debug, Parser)]
#[command(
    name = "ltfx",
    version,
    about = "Native Apple Metal 3/4 NAX inference engine for Lightricks LTX-2.5 (8-bit INT8-ConvRot)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Display Apple Silicon GPU, Metal 4 NAX, ResidencySet, and memory budget information.
    Info,
    /// Run real Apple Silicon GPU microbenchmarks for LTX-2.5 INT8-ConvRot GEMM, BF16 GEMM,
    /// Block-FWHT, and FlashAttention workloads.
    Bench {
        /// Force portable Metal 3 shader library instead of Metal 4 NAX.
        #[arg(long)]
        metal3: bool,
        /// Number of timed iterations per kernel.
        #[arg(long, default_value_t = 10)]
        iters: usize,
    },
    /// Inspect one or more local `.safetensors` checkpoints (dtypes, `.comfy_quant`, footprint).
    Inspect {
        /// Paths to `.safetensors` files.
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Info => cmd_info(),
        Command::Bench { metal3, iters } => cmd_bench(metal3, iters),
        Command::Inspect { files, json } => cmd_inspect(&files, json),
    }
}

fn cmd_info() -> Result<()> {
    let ctx = MetalContext::new()?;
    let m3 = MetalContext::new_metal3()?;

    println!("ltfx-rs Metal Runtime Probe");
    println!("  GPU Device            : {}", ctx.device_name());
    println!(
        "  Metal 4 NAX Active    : {}",
        if ctx.supports_nax() {
            "YES (mpp::tensor_ops::matmul2d)"
        } else {
            "NO (Metal 3 fallback)"
        }
    );
    println!(
        "  MTLResidencySet       : {}",
        if ctx.supports_residency_sets() {
            "YES (macOS 15+)"
        } else {
            "NO (graceful fallback)"
        }
    );
    println!(
        "  Embedded .metallib    : {} KiB (active) / {} KiB (Metal 3 portable)",
        ctx.aot_metallib_kb(),
        m3.aot_metallib_kb()
    );
    println!(
        "  Max Working Set       : {} MiB ({:.1} GiB)",
        ctx.recommended_max_working_set_mib(),
        ctx.recommended_max_working_set_mib() as f64 / 1024.0
    );
    println!(
        "  LTX-2.5 8-bit Budget  : Stage A Gemma4 ~15.4 GiB -> Stage B DiT ~21.5 GiB -> Stage C VAE ~3.1 GiB"
    );
    Ok(())
}

fn cmd_bench(force_metal3: bool, iters: usize) -> Result<()> {
    let ctx = Arc::new(if force_metal3 {
        MetalContext::new_metal3()?
    } else {
        MetalContext::new()?
    });
    let ops = MetalOps::new(ctx.clone())?;
    let arena = ScratchArena::new(&ctx, 512 * 1024 * 1024)?;

    println!(
        "Benchmarking on {} (backend: {}, iters={iters})",
        ctx.device_name(),
        if ctx.supports_nax() {
            "Metal 4 NAX"
        } else {
            "Metal 3 SIMD"
        }
    );

    // 1. LTX-2.5 Video DiT linear layers (M=2048 tokens, 4096->4096 and 4096->16384)
    for &(m, k, n) in &[(2048usize, 4096usize, 4096usize), (2048, 4096, 16384)] {
        let x = ctx.alloc_buffer(m * k * 2)?;
        let y = ctx.alloc_buffer(m * n * 2)?;
        let w_i8 = LinearWeight::Int8 {
            weight: ctx.alloc_buffer(n * k)?,
            scale: ctx.buffer_from_slice(&vec![0.01_f32; n])?,
            bias: None,
            in_features: k,
            out_features: n,
            convrot_group_size: Some(256),
        };
        let w_bf16 = LinearWeight::Bf16 {
            weight: ctx.alloc_buffer(n * k * 2)?,
            bias: None,
            in_features: k,
            out_features: n,
        };

        // Warmup
        arena.reset();
        let b = ctx.begin_batch()?;
        ops.linear(&b, &arena, x.as_slice(), &w_i8, y.as_slice(), m)?;
        b.commit_and_wait()?;

        // Timed INT8-ConvRot (including online Block-FWHT)
        let t0 = Instant::now();
        for _ in 0..iters {
            arena.reset();
            let b = ctx.begin_batch()?;
            ops.linear(&b, &arena, x.as_slice(), &w_i8, y.as_slice(), m)?;
            b.commit_and_wait()?;
        }
        let dt_i8 = t0.elapsed().as_secs_f64() / iters as f64;
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
        let tflops_i8 = flops / dt_i8 / 1e12;
        let bw_i8 = ((m * k * 2 + n * k + m * n * 2) as f64) / dt_i8 / 1e9;

        // Timed INT8 pre-rotated (Q/K/V reuse path)
        let t0 = Instant::now();
        for _ in 0..iters {
            let b = ctx.begin_batch()?;
            ops.linear_pre_rotated(&b, x.as_slice(), &w_i8, y.as_slice(), m)?;
            b.commit_and_wait()?;
        }
        let dt_i8_pre = t0.elapsed().as_secs_f64() / iters as f64;
        let tflops_i8_pre = flops / dt_i8_pre / 1e12;

        // Timed BF16 dense
        let b = ctx.begin_batch()?;
        ops.linear(&b, &arena, x.as_slice(), &w_bf16, y.as_slice(), m)?;
        b.commit_and_wait()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            let b = ctx.begin_batch()?;
            ops.linear(&b, &arena, x.as_slice(), &w_bf16, y.as_slice(), m)?;
            b.commit_and_wait()?;
        }
        let dt_bf16 = t0.elapsed().as_secs_f64() / iters as f64;
        let tflops_bf16 = flops / dt_bf16 / 1e12;

        println!(
            "  Linear [{m}x{k} -> {n}]: INT8-ConvRot {:.2} ms ({:.2} TFLOPS, {:.1} GB/s) | \
             INT8-shared {:.2} ms ({:.2} TFLOPS) | BF16 {:.2} ms ({:.2} TFLOPS)",
            dt_i8 * 1e3,
            tflops_i8,
            bw_i8,
            dt_i8_pre * 1e3,
            tflops_i8_pre,
            dt_bf16 * 1e3,
            tflops_bf16
        );
    }

    // 2. LTX-2.5 Video Self-Attention (H=32, D=128, L=2048 & 4096)
    for &seq in &[2048usize, 4096usize] {
        let heads = 32usize;
        let head_dim = 128usize;
        let elems = seq * heads * head_dim;
        let q = ctx.buffer_from_slice(&vec![bf16::from_f32(0.05); elems])?;
        let k = ctx.buffer_from_slice(&vec![bf16::from_f32(0.05); elems])?;
        let v = ctx.buffer_from_slice(&vec![bf16::from_f32(0.05); elems])?;
        let o = ctx.alloc_buffer(elems * 2)?;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let b = ctx.begin_batch()?;
        ops.flash_sdpa(
            &b,
            q.as_slice(),
            k.as_slice(),
            v.as_slice(),
            o.as_slice(),
            seq,
            seq,
            heads,
            heads,
            head_dim,
            scale,
            false,
        )?;
        b.commit_and_wait()?;

        let t0 = Instant::now();
        for _ in 0..iters {
            let b = ctx.begin_batch()?;
            ops.flash_sdpa(
                &b,
                q.as_slice(),
                k.as_slice(),
                v.as_slice(),
                o.as_slice(),
                seq,
                seq,
                heads,
                heads,
                head_dim,
                scale,
                false,
            )?;
            b.commit_and_wait()?;
        }
        let dt = t0.elapsed().as_secs_f64() / iters as f64;
        let flops = 4.0 * (heads as f64) * (seq as f64) * (seq as f64) * (head_dim as f64);
        println!(
            "  FlashSDPA [L={seq}, H={heads}, D={head_dim}]: {:.2} ms ({:.2} TFLOPS)",
            dt * 1e3,
            flops / dt / 1e12
        );
    }

    Ok(())
}

fn cmd_inspect(files: &[PathBuf], as_json: bool) -> Result<()> {
    let reader = SafetensorsReader::open_files(files)?;
    let summary = reader.inspect_summary()?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
        return Ok(());
    }
    println!(
        "Checkpoint Summary ({} tensors, {:.2} GiB payload)",
        summary.total_tensors,
        summary.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!("  DTypes:");
    for (dt, (cnt, bytes)) in &summary.dtype_breakdown {
        println!(
            "    {dt:<8} : {cnt:>5} tensors ({:.2} GiB)",
            *bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    println!("  .comfy_quant layers: {}", summary.comfy_quant_layers);
    for (fmt, cnt) in &summary.quant_formats {
        println!("    {fmt} : {cnt} layers");
    }
    if !summary.metadata_keys.is_empty() {
        println!(
            "  __metadata__ keys  : {}",
            summary.metadata_keys.join(", ")
        );
    }
    Ok(())
}
