# ltx-rs (`ltfx`)

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> ·
  <a href="https://tyrchen.github.io/ltx-rs/">项目官网与基准对比</a> ·
  <a href="https://github.com/tyrchen/ltx-rs/releases">macOS 预编译发行版</a>
</p>

纯 Rust 编写的 **零 Python、零 MLX、原生 Apple Silicon Metal 3 / Metal 4 NAX** 版 **Lightricks LTX-2.5（8-bit `INT8-ConvRot`）** 音视频联合生成引擎与内置电影级 Web Video Studio。

整个程序编译为**单个 11 MB 已签名原生 macOS 可执行文件**（发行压缩包仅 **`4.3 MB`**），编译期 AOT 生成并静态内嵌 **Metal 3.1 + Metal 4.0 NAX** 双档着色器库（`193 KiB` 通用 Metal 3 + `258 KiB` M5+ Metal 4 NAX）——**无需 Python、无需 PyTorch、无需 ComfyUI、无需 C++ MLX 运行时、零外部 `.metallib` 文件**。在 Apple M5 Pro（64 GB）上，原生混合精度 `BF16 × INT8` 矩阵算力高达 **30.63 TFLOPS**，生成一条 **768×512 双阶段高清视频 + 48 kHz 立体声同步音频**在 Web Studio 热缓存下仅需 **14.3 秒**，CLI 严格内存隔离冷启动仅需 **22.8 秒**（峰值显存 `<= 22 GiB`）。

一体化包含：
- **6 个模块化 Rust 核心 crate**（`ltfx-core` / `ltfx-metal-runtime` / `ltfx-gemma` / `ltfx-dit` / `ltfx-vae` / `ltfx-pipeline`），除薄底层 Metal FFI 外全程 **100% 安全 Rust（`#![forbid(unsafe_code)]`）**
- **统一命令行工具（`ltfx`）**：内置 `info`、`download`、`generate`、`serve`、`bench`、`inspect` 子命令
- **内置电影级 Web Video Studio（`ltfx serve`）**：通过 `rust-embed` 直接嵌入单文件二进制，提供实时 SSE 阶段进度与显存遥测、一键释放显存、模型断点下载与历史作品画廊
- **自适应统一内存管理**：CLI 默认严格三阶段加载/释放（峰值 `<= 22 GiB`），Web Studio 自动根据机器内存启用热缓存（`ResidencyPolicy::Auto`）并带 15 分钟空闲自动回收看门狗

---

## 为什么选择 `ltx-rs`？（对比 Python / ComfyUI / MLX）

在 Apple Silicon Mac 上用 Python 运行完整的 Lightricks LTX-2.5（12B Gemma 4 + 22B DiT + Video/Audio VAE + Upscaler）通常需要维护数 GB 的 PyTorch / ComfyUI 虚拟环境、折腾 `comfy-kitchen` 自定义节点以支持 `INT8-ConvRot`，同时还要忍受 PyTorch MPS 内存碎片与 CPU 回退。`ltx-rs` 彻底去掉 Python 与 C++ 运行时栈，手写原生 Apple Metal 计算内核并精细编排统一内存生命周期。

| 对比维度 | `ltx-rs`（`ltfx`，Rust + 原生 Metal 3/4 NAX） | Python / ComfyUI（PyTorch MPS） | Python MLX 管线 |
| --- | --- | --- | --- |
| **运行时依赖** | **单个 11 MB 可执行文件** + 系统 `ffmpeg`（VideoToolbox H.264） | Python 3.11+ + PyTorch + ComfyUI + `comfy-kitchen`（约 6+ GB 环境） | Python + C++ MLX 运行时 + 外部 `mlx.metallib` |
| **分发体积** | **`4.3 MB`** 压缩包（**11 MB** 单二进制，内嵌 AOT `.metallib`） | 数 GB 虚拟环境与自定义节点 | 数百 MB 环境 + 180–226 MB 外部 `mlx.metallib` |
| **Metal 4 NAX 硬件矩阵乘** | **直调 `mpp::tensor_ops::matmul2d`（`BF16 × INT8`，最高 30.63 TFLOPS）** | PyTorch MPS 未开放 | 依赖图编译调度 |
| **INT8-ConvRot（`H4^⊗4`）支持** | **原生正规 Hadamard + 融合 GELU+FWHT GPU 核函数** | 依赖 `comfy-kitchen` CUDA/CPU 回退 | 需重新量化或转换权重格式 |
| **768×512 17f 双阶段 + 48 kHz 音频** | **14.3 秒**（Studio 热缓存）/ **22.8 秒**（CLI 冷启动，M5 Pro） | 分钟级 / 易触发 MPS OOM 或 CPU 回退 | 存在 Python 调度与惰性建图开销 |
| **峰值统一内存控制** | **`<= 22 GiB`**（CLI 严控三阶段）或 **`~37.4 GiB`**（64 GB 热缓存 + 15 分钟自动释放） | 显存池碎片较多 | 需手动清缓存 |
| **Video VAE 解码（768×512 17f）** | **1.7–1.9 秒**（Channels-Last NHWC BF16 + 分块 im2col + NAX，提速 **21.8×**） | MPS 3D 卷积较慢（常需 CPU 分块） | 常规卷积图执行 |
| **交互式工作台与 API** | **内置 Cinema Web Studio + REST/SSE API**（`ltfx serve`） | 外部浏览器 + Node/Python ComfyUI 服务 | CLI / Python 脚本 |

---

## 核心特性

- **原汁原味加载 `Lightricks/LTX-2.5` 官方 8-bit `INT8-ConvRot` 权重**：直接 `pread` 零拷贝载入官方全部 5 份 `.safetensors`（总计约 37.0 GiB / 39.7 GB），原生解析 `.comfy_quant` 量化元数据，**无需任何格式转换**。
- **三阶段内存隔离 + 自适应热缓存推理管线**：
  1. **Stage A — Gemma 4 12B 文本编码器（`ltfx-gemma`）**：前缀裁剪仅对真实 Prompt Token 执行计算后再右侧填充（**3.1 秒 → 0.2 秒**，提速 15.5×），完整支持混合滑动/全注意力与 `FeatureExtractorV2`。
  2. **Stage B — 22B 非对称双流音视频 DiT（`ltfx-dit`）**：48 层音视频双流 Transformer、8 层 `Embeddings1DConnector`、`f64` 3D/1D Split-RoPE、零同步双 Arena 块级流水线、x2 `SpatialLatentUpsampler`，并支持官方 2 步 TDP Stage-2 快速细化。
  3. **Stage C — 流式音视频 VAE 与硬件封装（`ltfx-vae` + `ltfx-pipeline`）**：Channels-Last NHWC BF16 `ConvVideoDecoder`（通过分块 im2col + NAX GEMM 提速 **21.8×**）、2D 因果 `AudioVaeDecoder` + BigVGAN v2 **48 kHz 立体声声码器**，并将时间窗口流式边解码边管道送入 Apple Silicon **`h264_videotoolbox`** 封装 `+faststart` MP4。
- **内置 3 档速度 / 画质预设**：
  - `draft` — 极速单阶段预览（`384×256`，256 文本 Token，8 步）
  - `balanced` — 日常高清均衡（`768×512`，经 x2 超分 + 2 步 TDP Stage-2，256 文本 Token）
  - `cinema` — 完整电影画质（`1536×1024`，经 x2 超分 + 3 步 Stage-2，1024 文本 Token）
- **内置电影级 Web Video Studio（`ltfx serve`）**：零前端构建，运行后访问 `http://127.0.0.1:8787`，内置实时 SSE 阶段进度与 VRAM 监控、一键 `Evict VRAM` 释放显存、模型状态与断点下载、5 组电影提示词模板以及历史作品画廊。

---

## 架构原理

### 系统总架构

![ltx-rs 系统总架构](docs/diagrams/architecture.svg)

<p align="center">
  <em>可编辑源文件：<a href="docs/diagrams/architecture.excalidraw">architecture.excalidraw</a></em>
</p>

### 三阶段推理流与统一内存驻留布局

![LTX-2.5 三阶段推理流与统一内存驻留布局](docs/diagrams/pipeline-memory.svg)

<p align="center">
  <em>可编辑源文件：<a href="docs/diagrams/pipeline-memory.excalidraw">pipeline-memory.excalidraw</a></em>
</p>

### 关键工程实践

1. **双档 AOT Metal 3.1 / Metal 4.0 NAX 统一引擎（`ltfx-metal-runtime`）**
   - `build.rs` 在编译期调用 Xcode `xcrun metal` 并显式标注 `-mmacos-version-min` 部署目标，将两档 `.metallib` 静态内嵌进**单个通用 Apple Silicon 二进制**：
     - **Metal 4.0 NAX**（`macOS 26.0+`，M5+）：直调设备端混合精度 `mpp::tensor_ops::matmul2d`（`tensor<device bfloat> × tensor<device int8_t> → float` 全 K 维硬件调度），INT8-ConvRot 实测达 **30.63 TFLOPS**（逼近稠密 BF16 的 30.95 TFLOPS），无需为了提速牺牲精度做 W8A8 激活量化。
     - **Metal 3.1 通用档**（`macOS 14.0+`，M1–M5）：原生硬件 `bfloat` + SIMD 通用回退路径，在 M1–M4 或旧版 macOS 上自动启用。
2. **零同步双 Arena DiT 流水线与寄存器级 FlashAttention**
   - 48 层 DiT 通过双 ScratchArena 交替复用、单缓冲 Modulation 打包、跨步 RoPE 缓存、融合 GELU+FWHT FFN 内核以及寄存器驻留 `BQ=32 / BK=32` FlashSDPA（提速 **2.73×**），消除层间 GPU/CPU 同步停顿。
3. **严格安全边界（`#![forbid(unsafe_code)]`）**
   - 全部 `objc2-metal` `unsafe` FFI 严格隔离在 `crates/metal-runtime` 单个底层 crate 内；其余 6 个 crate（`ltfx-core`、`ltfx-gemma`、`ltfx-dit`、`ltfx-vae`、`ltfx-pipeline`、`ltfx`）全程 **100% 安全 Rust**。
4. **自适应 GPU 权重驻留策略（`ResidencyPolicy`）**
   - CLI 默认采用 `ResidencyPolicy::None`（每阶段用完即 Drop，峰值显存严格 `<= 22 GiB`）；`ltfx serve` 自动按机器显存启用 `ResidencyPolicy::Auto`（`>= 48 GiB` 全常驻 `All`、`>= 32 GiB` 常驻 `DitAndVae`、其余 `None`），并带 15 分钟空闲自动回收看门狗与即时 `POST /api/cache/evict`。

### Workspace 模块划分

| Crate | 类型 | 职责 |
| --- | --- | --- |
| [`crates/core`](crates/core) (`ltfx-core`) | Library | 音视频潜空间几何、Patchifier、蒸馏 Stage-1/Stage-2/TDP Sigma 调度、FP32 Ancestral Euler SDE、`f64` 3D/1D Split-RoPE 与 `QualityPreset`（`#![forbid(unsafe_code)]`） |
| [`crates/metal-runtime`](crates/metal-runtime) (`ltfx-metal-runtime`) | Library | 隔离的 `objc2-metal` FFI、双档 AOT `.metallib`（Metal 3.1 + Metal 4.0 NAX）、`MTLResidencySet`、`ScratchArena`、直读 `pread` `SafetensorsReader`、正规 Hadamard H4、NAX GEMM、FlashSDPA 与 VAE 核函数 |
| [`crates/gemma`](crates/gemma) (`ltfx-gemma`) | Library | 纯 Metal Gemma 4 12B INT8-ConvRot 文本编码器，支持前缀裁剪、内嵌分词器与 `FeatureExtractorV2`（`#![forbid(unsafe_code)]`） |
| [`crates/dit`](crates/dit) (`ltfx-dit`) | Library | 纯 Metal 22B 48 层非对称双流音视频 DiT、8 层音视频 `Embeddings1DConnector`、门控注意力与 AdaLN（`#![forbid(unsafe_code)]`） |
| [`crates/vae`](crates/vae) (`ltfx-vae`) | Library | Channels-Last NHWC BF16 `ConvVideoDecoder`、x2 `SpatialLatentUpsampler`、2D 因果 `AudioVaeDecoder` 与 BigVGAN v2 48 kHz 立体声声码器（`#![forbid(unsafe_code)]`） |
| [`crates/pipeline`](crates/pipeline) (`ltfx-pipeline`) | Library | 三阶段编排器、自适应驻留缓存、断点续传 HF `ModelRegistry` 与流式 VideoToolbox/FFmpeg MP4 封装器（`#![forbid(unsafe_code)]`） |
| [`apps/cli`](apps/cli) (`ltfx`) + [`apps/studio`](apps/studio) | Binary | 统一 CLI（`info` / `download` / `generate` / `serve` / `bench` / `inspect`）+ `rust-embed` 嵌入式 Cinema Web Studio 与 Axum HTTP/SSE 服务（`#![forbid(unsafe_code)]`） |

---

## 实测性能（Apple M5 Pro 64 GB）

### 端到端生成耗时（`768×512, 17 帧`，双阶段 + 48 kHz 立体声）

| 阶段 / 配置 | Gemma 4 | DiT Stage 1 (8 步) | Upscaler | DiT Stage 2 | Video VAE | 音频 + 封装 | 总耗时 | 相对初版提速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 初版验证（冷启动，`ctx=1024`，3 步 S2） | 3.1 s | 24.4 s | 1.9 s | 17.0 s | 128.3 s | 0.9 s | **175.6 s** | 1.0× |
| 优化前基线（冷启动，`ctx=1024`，3 步 S2） | 3.1 s | 24.4 s | 1.9 s | 17.0 s | 41.5 s | 0.9 s | **87.9 s** | 2.0× |
| P0 完成后（NHWC VAE + 裁剪 Gemma + 零同步 DiT） | 0.2 s | 22.9 s | 1.7 s | 16.5 s | 1.9 s | 0.9 s | **51.6 s** | 3.4× |
| P0 + P1 完成后（直读 NAX GEMM + 寄存器 FlashSDPA） | 0.2 s | 8.3 s | 1.7 s | 6.8 s | 1.9 s | 0.9 s | **27.5 s** | 6.4× |
| **CLI 冷启动（`Balanced` 预设，`ctx=256`，2 步 TDP S2）** | 0.3 s | 6.6 s | 1.8 s | 4.2 s | 2.0 s *(含封装)* | 0.7 s | **22.8 s** | **7.7×** |
| **Web Studio 热缓存（`ResidencyPolicy::All`，零重载）** | **0.2 s** | **6.6 s** | **1.4 s** | **3.8 s** | **1.7 s** *(含封装)* | **0.6 s** | **14.3 s** | **12.3×** |
| CLI 冷启动（`Draft` 预设，`384×256` 单阶段，`ctx=256`） | 0.2 s | 6.7 s | — | — | 0.9 s *(含封装)* | 0.7 s | **15.6 s** | — |

### Metal 4 NAX vs. Metal 3 SIMD 微基准实测（`ltfx bench`，Apple M5 Pro）

| Kernel | Metal 4.0 NAX（`mpp::tensor_ops::matmul2d`） | Metal 3.1 通用 SIMD | 硬件加速比 |
| --- | ---: | ---: | ---: |
| `Linear [2048×4096 → 4096]` INT8-ConvRot | **2.87–3.22 ms（21.4–23.9 TFLOPS）** | 19.91 ms（3.45 TFLOPS） | **6.2–6.9×** |
| `Linear [2048×4096 → 4096]` INT8-shared | **2.41–2.52 ms（27.3–28.5 TFLOPS）** | 19.90 ms（3.45 TFLOPS） | **7.9–8.3×** |
| `Linear [2048×4096 → 16384]` INT8-ConvRot | **9.20–9.64 ms（28.5–29.9 TFLOPS）** | 76.93 ms（3.57 TFLOPS） | **8.0–8.4×** |
| `Linear [2048×4096 → 16384]` INT8-shared | **8.97–9.17 ms（30.0–30.6 TFLOPS）** | 76.96 ms（3.57 TFLOPS） | **8.4–8.6×** |
| `Linear [2048×4096 → 16384]` BF16 | **8.88–9.28 ms（29.6–31.0 TFLOPS）** | 89.01 ms（3.09 TFLOPS） | **9.6–10.0×** |
| `FlashSDPA [L=2048, H=32, D=128]` | **22.98–23.22 ms（2.96–2.99 TFLOPS）** | 346.50 ms（0.20 TFLOPS） | **14.9–15.1×** |
| `FlashSDPA [L=4096, H=32, D=128]` | **92.52–93.21 ms（2.95–2.97 TFLOPS）** | 1463.31 ms（0.19 TFLOPS） | **15.7–15.8×** |

---

## 快速开始

> **运行要求**：
> - **硬件与系统**：Apple Silicon Mac（M1 / M2 / M3 / M4 / M5），**macOS 14.0+（Sonoma 至 Tahoe/26+）**。推荐 **32 GB+ 统一内存**（64 GB+ 可在 Web Studio 自动解锁 `ResidencyPolicy::All` 零重载热缓存）。
> - **MP4 硬件封装**：需在 `PATH` 中安装 `ffmpeg`（`brew install ffmpeg`），用于调用 Apple Silicon `h264_videotoolbox`。
> - **模型权重**：需在 Hugging Face 的 [`Lightricks/LTX-2.5`](https://huggingface.co/Lightricks/LTX-2.5) 页面同意许可协议，并配置 `HF_TOKEN`（或通过 `huggingface-cli login` 登录）。全套 5 份 8-bit 权重共约 37.0 GiB，默认缓存在 `~/.cache/ltfx/models/LTX-2.5`。

### 方式一：一行命令安装（推荐）

自动拉取最新已签名的 macOS Apple Silicon 通用二进制，并校验 SHA-256 与 Apple Developer ID 签名：

```bash
curl -fsSL https://tyrchen.github.io/ltx-rs/install.sh | sh

# 检查 Apple Silicon GPU、Metal 4 NAX 启用状态、最大工作集与模型就绪情况
ltfx info
```

支持环境变量：`LTFX_VERSION=v0.1.0`（指定版本）、`LTFX_INSTALL_DIR=~/.local/bin`（自定义安装路径）。也可前往 [GitHub Releases](https://github.com/tyrchen/ltx-rs/releases) 或 [项目官网 Releases 专区](https://tyrchen.github.io/ltx-rs/#releases) 手动下载。

### 方式二：源码 Cargo 安装

```bash
git clone https://github.com/tyrchen/ltx-rs.git
cd ltx-rs
cargo install --path apps/cli --locked
```

### 下载官方 LTX-2.5 8-bit 权重

```bash
export HF_TOKEN="hf_..."
ltfx download   # 支持 HTTP Range 断点续传（全套约 37.0 GiB）
```

### 启动内置 Cinema Web Studio

```bash
ltfx serve      # 启动 Web Video Studio 与 REST/SSE API：http://127.0.0.1:8787
```

浏览器打开 `http://127.0.0.1:8787`，即可交互式生成同步音视频、实时查看各阶段进度与 VRAM 占用、切换 `Draft` / `Balanced` / `Cinema` 预设、一键释放显存并浏览历史作品画廊。

### 命令行使用示例

```bash
# 1. Draft 极速单阶段预览（384×256，256 文本 Token）
ltfx generate \
  --preset draft --frames 25 \
  --prompt "A misty bamboo forest at sunrise with golden sunbeams and gentle wind rustling leaves" \
  --output bamboo_draft.mp4

# 2. Balanced 日常高清双阶段（768×512，x2 超分 + 2 步 TDP Stage-2 + 48 kHz 立体声）
ltfx generate \
  --preset balanced --frames 49 \
  --prompt "A cinematic tracking shot through a rain-soaked Tokyo neon alley at midnight, soft jazz drifting from an open doorway, steady rain pattering on umbrellas" \
  --output tokyo_rain.mp4

# 3. Cinema 完整电影画质（1536×1024，3 步 Stage-2，1024 文本 Token）
ltfx generate \
  --preset cinema --frames 49 --seed 42 \
  --prompt "Ocean waves crashing against a rocky lighthouse at sunset, seagulls calling over the surf" \
  --output lighthouse_cinema.mp4

# 4. 运行 Metal 4 NAX 与 Metal 3 SIMD 核函数微基准
ltfx bench
ltfx bench --metal3

# 5. 检查本地 .safetensors 权重结构（.comfy_quant 量化层与 dtype 分布）
ltfx inspect ~/.cache/ltfx/models/LTX-2.5/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors
```

### 第三方 Rust 项目嵌入（`ltfx-pipeline`）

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

## HTTP 与 SSE API 速查（`ltfx serve`）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | 内置 Cinema Web Video Studio |
| `GET` | `/api/info` | GPU 型号、Metal 4 NAX 与 `MTLResidencySet` 支持、内嵌 `.metallib` 大小、显存与缓存状态 |
| `POST` | `/api/cache/evict` | 立即释放常驻 GPU 模型权重（生成进行中返回 `409`） |
| `GET` | `/api/models` | 全部 5 份 `Lightricks/LTX-2.5` 权重的本地就绪状态与字节大小 |
| `POST` | `/api/models/download` | 后台异步触发缺失权重的 HTTP Range 断点续传下载 |
| `POST` | `/api/generate` | 提交同步音视频生成任务（支持分辨率、帧数、双阶段、2 步 TDP、`text_context_len`、音频开关、种子） |
| `GET` | `/api/jobs/{id}/events` | SSE 实时流，推送 `progress`、`complete` 与 `job_error` 事件 |
| `GET` | `/api/outputs` | 按时间倒序列出已生成的 MP4 作品与元数据 |
| `DELETE` | `/api/outputs/{filename}` | 删除指定生成的 MP4 及元数据 JSON |
| `GET` | `/media/{filename}` | 直接流式播放/下载生成的 MP4 文件 |

---

## 开发与发行自动化

```bash
make build-release    # 构建全工作区 release 二进制
make lint             # cargo fmt --check + clippy -D warnings
make test             # cargo test --workspace（含 Metal 3/4 双后端核函数单测）
make doc              # RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
make ci               # lint + test + doc
make package-macos    # 以 minos=14.0 编译、Developer ID 签名并打包 dist/ltfx-v<ver>-aarch64-apple-darwin.tar.gz + .sha256
make publish-release  # 打包 macOS 发行版、打 tag、发布 GitHub Release 并刷新 docs/releases.json
```

## License

MIT — 详见 [LICENSE.md](LICENSE.md)。
