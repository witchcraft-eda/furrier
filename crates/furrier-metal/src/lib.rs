#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

mod apft;
mod bf16;
mod channelizer;
mod conv;
mod conv2d;
mod conv3d;
mod czt;
mod dct;
mod fp16;
mod fp16_nd;
mod graph;
mod msl;
mod nufft;
mod plan1d;
mod plan2d;
mod plan3d;
mod rfft;
mod scalar;
mod spectral;
mod torus;
mod workspace;

pub use cauldrun_metal::{
    METAL_PAGE_ALIGN, MetalContext, MetalDispatchReceipt, MetalError, MetalFlight,
    SharedMetalBuffer, ds_to_f64, f64_to_ds, metal_disabled_by_env,
};

pub use apft::MetalApftPlan;
pub use bf16::{
    METAL_BF16_MAX_SRAM_FFT_LEN, MetalBf16FftPlan, download_bf16_shared, upload_bf16_shared,
};
pub use channelizer::MetalChannelizer;
pub use conv::MetalConvolver;
pub use conv2d::{MetalConvolve2DMode, MetalConvolver2D};
pub use conv3d::{MetalConvolve3DMode, MetalConvolver3D};
pub use czt::MetalCztPlan;
pub use dct::{MetalDctPlan, MetalDctPlan2D, MetalDstPlan, MetalDstPlan2D};
pub use fp16::{
    ComplexF16, METAL_FP16_MAX_FFT_LEN, METAL_FP16_MAX_RFFT_LEN, MetalFftPlanF16, MetalRfftPlanF16,
    f16_bits_to_f32, f32_to_f16_bits,
};
pub use fp16_nd::{MetalFftPlan2dF16, MetalFftPlan3dF16};
pub use graph::{
    GraphBuffer, GraphScratch, MetalFftGraph, PreparedMetalGraph, TransientAllocation,
    TransientBuffer, TransientMemoryPlan,
};
pub use nufft::{
    MetalNufftPlan1D, MetalNufftPlan2D, MetalNufftPlan3D, metal_nufft1d3,
    metal_nufft1d3_with_options, metal_nufft2d3, metal_nufft2d3_with_options, metal_nufft3d3,
    metal_nufft3d3_with_options,
};
pub use plan1d::MetalFftPlan;
pub use plan2d::{MetalFftPlan2D, MetalRfftPlan2D};
pub use plan3d::{MetalFftPlan3D, MetalRfftPlan3D};
pub use rfft::MetalRfftPlan;
pub use scalar::{
    MetalScalar, download_complex_shared, download_real_shared, upload_complex_shared,
    upload_real_shared,
};
pub use spectral::{MetalStftPlan, MetalWelchPlan};
pub use torus::{MetalTorusPlan, MetalTorusPlanNd, MetalTorusTruncation};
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

    /// Requested transform variant is not implemented on the Metal GPU backend.
    #[error("unsupported Metal transform: {message}")]
    UnsupportedTransform {
        /// Human-readable description of the unsupported transform variant.
        message: String,
    },
}
