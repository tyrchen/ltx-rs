//! End-to-end Three-Stage Apple Silicon LTX-2.5 8-bit generation pipeline, model registry,
//! and VideoToolbox/FFmpeg MP4 muxer (`clade:DES-419`, Phase 6 of `clade:PLAN-93`).

pub mod models;
pub mod muxer;
pub mod pipeline;

use thiserror::Error;

pub use models::{
    ModelComponentStatus, ModelPaths, ModelRegistry, default_models_dir, default_outputs_dir,
};
pub use muxer::{StreamingMp4Muxer, mux_mp4, write_wav_stereo_16bit};
pub use pipeline::{CacheStatus, GenerationMetadata, LtxPipeline, ProgressEvent, ResidencyPolicy};

/// Errors raised by `ltfx-pipeline`.
#[derive(Debug, Error)]
pub enum PipelineError {
    /// Core validation error.
    #[error("core error: {0}")]
    Core(#[from] ltfx_core::LtfxError),

    /// Metal runtime error.
    #[error("metal error: {0}")]
    Metal(#[from] ltfx_metal_runtime::MetalError),

    /// Gemma 4 text encoder error.
    #[error("gemma error: {0}")]
    Gemma(#[from] ltfx_gemma::GemmaError),

    /// Dual-stream DiT error.
    #[error("dit error: {0}")]
    Dit(#[from] ltfx_dit::DitError),

    /// Video/Audio VAE or upscaler error.
    #[error("vae error: {0}")]
    Vae(#[from] ltfx_vae::VaeError),

    /// Missing model weight file.
    #[error("missing model file: {0}")]
    MissingModel(String),

    /// HTTP / download error.
    #[error("download error: {0}")]
    Download(String),

    /// VideoToolbox / FFmpeg muxing error.
    #[error("muxer error: {0}")]
    Muxer(String),

    /// Filesystem I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}
