#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

//! AMD HIP/ROCm GPU FFT and spectral DSP plans atop Layer-0 [`cauldrun_hip`] (zero `gemmstone*`
//! dependencies and zero build-time `hipcc` / ROCm C++ SDK dependencies).

mod apft;
mod channelizer;
mod conv_nd;
mod convolve;
mod czt;
mod dct;
mod f16;
mod f16_nd;
mod graph;
mod hip_src;
mod kernels;
mod nufft;
mod plan1d;
mod plan2d;
mod plan3d;
mod rfft;
mod scalar;
mod stft;
mod tcfft;
mod torus;
mod welch;
mod workspace;

pub use cauldrun_hip::{
    HIP_BUFFER_ALIGN, HipArena, HipArenaStats, HipBuffer, HipBufferLease, HipContext,
    HipDeviceInfo, HipError, HipEvent, HipFlight, HipFp64Preference, HipGraph, HipGraphExec,
    HipPipelineTelemetry, HipTripleBufferedPipeline, PinnedBufferLease, PinnedHostBuffer,
    c64_to_dsc, ds_to_f64, dsc_to_c64, f64_to_ds, hip_disabled_by_env,
};

pub use apft::HipApftPlan;
pub use channelizer::HipChannelizer;
pub use conv_nd::{HipConvolver2D, HipConvolver3D};
pub use convolve::HipConvolver;
pub use czt::HipCztPlan;
pub use dct::{HipDctPlan, HipDctPlan2D, HipDstPlan, HipDstPlan2D};
pub use f16::HipFftPlanF16;
pub use f16_nd::{HipFftPlan2dF16, HipFftPlan3dF16, HipRfftPlanF16};
pub use graph::{
    HipCapturedPlan, HipFftGraph, HipGraphBuffer, HipGraphScratch, HipTransientAllocation,
    HipTransientBuffer, HipTransientMemoryPlan, PreparedHipGraph,
};
pub use nufft::{
    HipNufftPlan1D, HipNufftPlan2D, HipNufftPlan3D, hip_nufft1d3, hip_nufft1d3_with_precision,
    hip_nufft2d3, hip_nufft2d3_with_precision, hip_nufft3d3, hip_nufft3d3_with_precision,
};
pub use plan1d::HipFftPlan;
pub use plan2d::{HipFftPlan2D, HipRfftPlan2D};
pub use plan3d::{HipFftPlan3D, HipRfftPlan3D};
pub use rfft::HipRfftPlan;
pub use scalar::{
    HipFftPrecision, HipScalar, complex32_to_f16_bits, download_complex_device,
    download_real_device, f16_bits_to_complex32, f16_bits_to_f32, f32_to_f16_bits,
    upload_complex_device, upload_f64_coords_and_scratch, upload_real_device,
};
pub use stft::HipStftPlan;
pub use tcfft::{
    HipTcFftPlanBf16, HipTcFftPlanF16, TCFFT_SUPPORTED_LENS, TcFftDispatchGeometry,
    tcfft_dispatch_geometry, tcfft_pack_dft16_bf16, tcfft_pack_dft16_f16, tcfft_pack_twiddles_256,
    tcfft_pack_twiddles_4096,
};
pub use torus::{HipTorusPlan, HipTorusPlanNd};
pub use welch::HipWelchPlan;
pub use workspace::HipWorkspace;

/// Errors produced by `furrier-hip` GPU FFT and spectral DSP plans.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum HipFftError {
    /// Underlying HIP runtime, hiprtc compilation, allocation, or dispatch error.
    #[error(transparent)]
    Hip(#[from] HipError),

    /// Core FFT plan or shape error.
    #[error(transparent)]
    Fft(#[from] furrier_core::FftError),

    /// Spectral analysis option or shape error.
    #[error(transparent)]
    Spectral(#[from] furrier_spectral::SpectralError),

    /// Requested transform dimensions exceed 32-bit GPU kernel indexing limits.
    #[error("HIP FFT dimensions exceed u32 GPU index range")]
    ExceedsGpuLimit,
}
