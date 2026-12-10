//! Error types for `ltfx-metal-runtime`.

use thiserror::Error;

/// Errors returned by Apple Metal device setup, buffer allocation, safetensors loading,
/// and GPU kernel dispatch.
#[derive(Debug, Error)]
pub enum MetalError {
    /// No Metal GPU device available on this host.
    #[error("no Metal GPU device available")]
    NoDevice,

    /// Metal device, queue, library, or pipeline initialization failure.
    #[error("metal init error: {0}")]
    Init(String),

    /// Requested shader kernel function was not found in the embedded `.metallib`.
    #[error("missing Metal kernel function: {0}")]
    MissingKernel(String),

    /// Command buffer execution failed on the GPU.
    #[error("metal execution error: {0}")]
    Execution(String),

    /// Invalid tensor dimensions, alignment, or buffer slice bounds.
    #[error("metal shape/bounds error: {0}")]
    Shape(String),

    /// Malformed or incompatible `.safetensors` / `.comfy_quant` checkpoint.
    #[error("safetensors error: {0}")]
    Safetensors(String),

    /// Underlying filesystem I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}
