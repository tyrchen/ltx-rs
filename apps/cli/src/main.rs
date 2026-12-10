//! CLI and embedded Web Studio entry point for `ltfx-rs` (`clade:RFC-89`, `clade:DES-419`).
#![allow(clippy::print_stdout, clippy::cast_precision_loss)]

mod server;

use std::{
    collections::HashMap,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use half::bf16;
use ltfx_core::{GenerationConfig, QualityPreset};
use ltfx_metal_runtime::{LinearWeight, MetalContext, MetalOps, SafetensorsReader, ScratchArena};
use ltfx_pipeline::{LtxPipeline, ModelRegistry, default_models_dir, default_outputs_dir};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliPreset {
    /// Fast 1-stage preview (384x256, 256 text tokens).
    Draft,
    /// Balanced HD output (768x512, 2-step Stage 2, 256 text tokens).
    Balanced,
    /// Full cinema quality (1536x1024, 3-step Stage 2, 1024 text tokens).
    Cinema,
}

impl From<CliPreset> for QualityPreset {
    fn from(value: CliPreset) -> Self {
        match value {
            CliPreset::Draft => Self::Draft,
            CliPreset::Balanced => Self::Balanced,
            CliPreset::Cinema => Self::Cinema,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "ltfx",
    version,
    about = "Native Apple Metal 3/4 NAX inference engine & Web Studio for Lightricks LTX-2.5 (8-bit INT8-ConvRot)"
)]
struct Cli {
    /// Directory storing LTX-2.5 8-bit safetensors weights.
    #[arg(long, env = "LTFX_MODELS_DIR")]
    models_dir: Option<PathBuf>,

    #[command(subcommand)]
    cmd: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Display Apple Silicon GPU, Metal 4 NAX, ResidencySet, and local model status.
    Info,
    /// Download missing Lightricks/LTX-2.5 8-bit weights from Hugging Face (with HTTP resume).
    Download,
    /// Generate a synchronized audio-video MP4 locally via the Three-Stage Metal 4 NAX pipeline.
    Generate {
        /// Text prompt describing visuals and synchronized audio.
        #[arg(short, long)]
        prompt: String,
        /// Output MP4 path.
        #[arg(short, long, default_value = "output.mp4")]
        output: PathBuf,
        /// Speed/quality preset (`draft`, `balanced`, `cinema`); individual flags override it.
        #[arg(long, value_enum)]
        preset: Option<CliPreset>,
        /// Stage-1 height in pixels (default 512, or set by `--preset`; Stage-2 doubles it).
        #[arg(long)]
        height: Option<usize>,
        /// Stage-1 width in pixels (default 768, or set by `--preset`; Stage-2 doubles it).
        #[arg(long)]
        width: Option<usize>,
        /// Frame count (must satisfy `(frames - 1) % 8 == 0`, e.g. 17, 25, 49, 97, 121).
        #[arg(long, default_value_t = 49)]
        frames: usize,
        /// Video frame rate (Hz).
        #[arg(long, default_value_t = 24.0)]
        fps: f32,
        /// Random seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Skip Stage-2 x2 spatial refinement (faster preview).
        #[arg(long)]
        one_stage: bool,
        /// Use official 2-step Stage-2 refinement schedule (`[0.625, 0.4, 0.0]`, ~33% faster Stage 2).
        #[arg(long)]
        fast_stage2: bool,
        /// Text context length passed to DiT cross-attention (multiple of 128; e.g. 256, 512, 1024).
        #[arg(long)]
        text_context_len: Option<usize>,
        /// Disable synchronized audio generation.
        #[arg(long)]
        no_audio: bool,
    },
    /// Launch the embedded LTFX Web Video Studio HTTP/SSE server.
    Serve {
        /// Host address to bind.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port to listen on.
        #[arg(short, long, default_value_t = 8787)]
        port: u16,
        /// Directory where Studio stores generated videos & metadata.
        #[arg(long, env = "LTFX_OUTPUTS_DIR")]
        outputs_dir: Option<PathBuf>,
    },
    /// Run Apple Silicon GPU microbenchmarks for LTX-2.5 INT8-ConvRot GEMM & FlashAttention.
    Bench {
        /// Force portable Metal 3 shader library instead of Metal 4 NAX.
        #[arg(long)]
        metal3: bool,
        /// Number of timed iterations per kernel.
        #[arg(long, default_value_t = 10)]
        iters: usize,
    },
    /// Inspect local `.safetensors` checkpoints (dtypes, `.comfy_quant`, footprint).
    Inspect {
        /// Paths to `.safetensors` files.
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let models_dir = cli.models_dir.unwrap_or_else(default_models_dir);
    let registry = ModelRegistry::new(models_dir);

    match cli.cmd {
        Command::Info => cmd_info(&registry),
        Command::Download => cmd_download(&registry).await,
        Command::Generate {
            prompt,
            output,
            preset,
            height,
            width,
            frames,
            fps,
            seed,
            one_stage,
            fast_stage2,
            text_context_len,
            no_audio,
        } => {
            let mut cfg = if let Some(p) = preset {
                QualityPreset::from(p).to_config(seed, frames, fps, !no_audio)
            } else {
                GenerationConfig {
                    seed,
                    stage1_height: 512,
                    stage1_width: 768,
                    num_frames: frames,
                    frame_rate: fps,
                    two_stage: true,
                    enable_audio: !no_audio,
                    text_context_len: 1024,
                    fast_stage2: false,
                }
            };
            if let Some(h) = height {
                cfg.stage1_height = h;
            }
            if let Some(w) = width {
                cfg.stage1_width = w;
            }
            if one_stage {
                cfg.two_stage = false;
            }
            if fast_stage2 {
                cfg.fast_stage2 = true;
            }
            if let Some(ctx_len) = text_context_len {
                cfg.text_context_len = ctx_len;
            }
            cmd_generate(&registry, &prompt, &output, cfg)
        }
        Command::Serve {
            host,
            port,
            outputs_dir,
        } => {
            let ctx = Arc::new(MetalContext::new()?);
            let out_dir = outputs_dir.unwrap_or_else(default_outputs_dir);
            let addr: SocketAddr = format!("{host}:{port}").parse()?;
            println!("LTFX Video Studio running at http://{addr}");
            println!(
                "  GPU     : {} ({})",
                ctx.device_name(),
                if ctx.supports_nax() {
                    "Metal 4 NAX"
                } else {
                    "Metal 3 SIMD"
                }
            );
            println!("  Models  : {}", registry.root().display());
            println!("  Outputs : {}", out_dir.display());
            server::run_server(ctx, registry, out_dir, addr).await
        }
        Command::Bench { metal3, iters } => cmd_bench(metal3, iters),
        Command::Inspect { files, json } => cmd_inspect(&files, json),
    }
}

fn cmd_info(registry: &ModelRegistry) -> Result<()> {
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
    println!("  Models Directory      : {}", registry.root().display());
    for m in registry.status() {
        let status = if m.ready { "READY" } else { "MISSING" };
        println!(
            "    [{status:<7}] {:<42} ({:.2} / {:.2} GiB)",
            m.label,
            m.actual_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            m.expected_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    Ok(())
}

async fn cmd_download(registry: &ModelRegistry) -> Result<()> {
    println!(
        "Downloading missing Lightricks/LTX-2.5 8-bit weights into {}...",
        registry.root().display()
    );
    let mut last_pct: HashMap<String, u64> = HashMap::new();
    registry
        .download_missing(|id, got, total| {
            let pct = (got.saturating_mul(100)).checked_div(total).unwrap_or(100);
            let prev = last_pct.get(id).copied().unwrap_or(999);
            if pct != prev && (pct % 5 == 0 || pct == 100) {
                last_pct.insert(id.to_owned(), pct);
                println!(
                    "  [{id}] {pct:>3}% ({:.2} / {:.2} GiB)",
                    got as f64 / (1024.0 * 1024.0 * 1024.0),
                    total as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
        })
        .await?;
    println!("All LTX-2.5 8-bit weights are ready.");
    Ok(())
}

fn cmd_generate(
    registry: &ModelRegistry,
    prompt: &str,
    output: &Path,
    cfg: GenerationConfig,
) -> Result<()> {
    let ctx = Arc::new(MetalContext::new()?);
    let pipe = LtxPipeline::new(ctx, registry.clone())?;
    let meta = pipe.generate(prompt, &cfg, output, |ev| {
        println!(
            "[{:>5.1}% | {:>5.1}s | GPU {:>5} MiB] {}",
            ev.progress_pct, ev.elapsed_secs, ev.gpu_allocated_mib, ev.message
        );
    })?;
    println!(
        "Saved {} ({}x{}, {} frames, {:.1}s)",
        output.display(),
        meta.width,
        meta.height,
        meta.num_frames,
        meta.generation_secs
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

        arena.reset();
        let b = ctx.begin_batch()?;
        ops.linear(&b, &arena, x.as_slice(), &w_i8, y.as_slice(), m)?;
        b.commit_and_wait()?;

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

        let t0 = Instant::now();
        for _ in 0..iters {
            let b = ctx.begin_batch()?;
            ops.linear_pre_rotated(&b, x.as_slice(), &w_i8, y.as_slice(), m)?;
            b.commit_and_wait()?;
        }
        let dt_i8_pre = t0.elapsed().as_secs_f64() / iters as f64;
        let tflops_i8_pre = flops / dt_i8_pre / 1e12;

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
