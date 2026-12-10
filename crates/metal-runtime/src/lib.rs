//! Zero-MLX native Apple Metal 3/4 NAX runtime, unified-memory residency/arena management,
//! direct-`pread` safetensors loader (`.comfy_quant` INT8-ConvRot + BF16), and LTX-2.5
//! compute kernels (`clade:DES-419`).

pub mod context;
pub mod error;
pub mod loader;
pub mod ops;
pub mod vae_ops;

pub use context::{
    BufferSlice, CommandBatch, InflightBatch, MetalBuffer, MetalContext, MetalResidencySet,
    PodElement, ScratchArena,
};
pub use error::MetalError;
pub use loader::{
    CheckpointSummary, ComfyQuantConfig, LinearWeight, SafetensorsReader, TensorInfo,
};
pub use ops::MetalOps;
pub use vae_ops::VaeMetalOps;

/// Always-embedded portable Metal 3.1/3.2 AOT shader library.
pub(crate) const EMBEDDED_METALLIB_METAL3: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ltfx_metal3.metallib"));

/// Optionally embedded Metal 4.0 NAX AOT shader library (compiled when host SDK supports `-std=metal4.0`).
#[cfg(has_metal4_metallib)]
pub(crate) const EMBEDDED_METALLIB_METAL4: Option<&[u8]> = Some(include_bytes!(concat!(
    env!("OUT_DIR"),
    "/ltfx_metal4.metallib"
)));

#[cfg(not(has_metal4_metallib))]
pub(crate) const EMBEDDED_METALLIB_METAL4: Option<&[u8]> = None;
