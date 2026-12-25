#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

mod msl;
mod plan1d;
mod plan2d;
mod rfft;
mod scalar;
mod workspace;

pub use gemmstone_metal::{
    METAL_PAGE_ALIGN, MetalContext, MetalError, SharedMetalBuffer, ds_to_f64, f64_to_ds,
    metal_disabled_by_env,
};

pub use plan1d::MetalFftPlan;
pub use plan2d::{MetalFftPlan2D, MetalRfftPlan2D};
pub use rfft::MetalRfftPlan;
pub use scalar::MetalScalar;
pub use workspace::MetalWorkspace;

/// Errors produced by `furrier-metal` GPU FFT plans.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MetalFftError {
    /// Underlying Metal device, compilation, allocation, or dispatch error.
    #[error(transparent)]
    Metal(#[from] MetalError),

    /// Core FFT plan or shape error.
    #[error(transparent)]
    Fft(#[from] furrier_core::FftError),

    /// Requested transform dimensions exceed 32-bit GPU kernel indexing limits.
    #[error("Metal FFT dimensions exceed u32 GPU index range")]
    ExceedsGpuLimit,
}
