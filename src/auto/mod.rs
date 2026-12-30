//! Unified backend-neutral GPU/CPU spectral execution facade (`furrier::auto`, `#![forbid(unsafe_code)]`).
//!
//! Eliminates duplicate `#[cfg(feature = "metal")]` vs. `#[cfg(feature = "hip")]` vs. CPU
//! branching in downstream solvers (`ginger-rf`, Witchcraft Studio, `thaum-series`) by exposing
//! one coherent family of plans ([`AutoFftPlan`], [`AutoRfftPlan`], [`AutoNufftPlan1D`],
//! [`AutoTorusPlan`], [`AutoApftPlan`], [`AutoWelchPlan`]) driven by [`SpectralEngine`].
//!
//! Automatically chooses between Apple Silicon Metal (`metal`), AMD ROCm HIP (`hip`), multi-core
//! CPU (`parallel`), and single-threaded SIMD CPU (`core`) based on workload size,
//! `CAULDRUN_DISABLE_{METAL,HIP}=1`, and `HardwareArbiter` interactive/GPU-yield policy, and
//! supports zero-copy resident GPU buffer execution via [`AutoDeviceBuffer`].

extern crate std;

use std::fmt;

use crate::core::{FftError, Float};

#[cfg(feature = "spectral")]
use crate::spectral::SpectralError;

#[cfg(feature = "parallel")]
use crate::parallel::ParallelFftError;

#[cfg(feature = "metal")]
use crate::metal::{MetalFftError, MetalScalar};

#[cfg(feature = "hip")]
use crate::hip::{HipFftError, HipScalar};

mod bf16;
#[cfg(feature = "spectral")]
mod channelizer;
#[cfg(feature = "spectral")]
mod convolve;
mod czt;
mod engine;
mod fp16;
mod nufft;
mod plan1d;
mod plan2d;
mod plan3d;
mod rfft;
#[cfg(feature = "spectral")]
mod spectral;
#[cfg(feature = "spectral")]
mod torus;
mod workspace;

pub use self::bf16::AutoBf16FftPlan;
#[cfg(feature = "spectral")]
pub use self::channelizer::AutoChannelizer;
#[cfg(feature = "spectral")]
pub use self::convolve::{AutoConvolver, AutoConvolver2D, AutoConvolver3D};
pub use self::czt::AutoCztPlan;
pub use self::engine::SpectralEngine;
pub use self::fp16::{AutoFftPlan2dF16, AutoFftPlan3dF16, AutoFftPlanF16, AutoRfftPlanF16};
pub use self::nufft::AutoNufftPlan1D;
pub use self::plan1d::AutoFftPlan;
pub use self::plan2d::AutoFftPlan2D;
pub use self::plan3d::AutoFftPlan3D;
pub use self::rfft::{AutoRfftPlan, AutoRfftPlan2D};
#[cfg(feature = "spectral")]
pub use self::spectral::{AutoApftPlan, AutoWelchPlan};
#[cfg(feature = "spectral")]
pub use self::torus::AutoTorusPlan;
pub use self::workspace::{AutoDeviceBuffer, AutoWorkspace};

// ============================================================================
// Sealed scalar trait bridging core, Metal, and HIP precision bounds
// ============================================================================

mod sealed {
    use crate::core::Complex;
    use std::borrow::Cow;

    pub trait Sealed: Sized + Copy {
        fn read_real_le(bytes: &[u8], dst: &mut [Self]);
        fn write_real_le(src: &[Self], bytes: &mut [u8]);
        fn read_complex_le(bytes: &[u8], dst: &mut [Complex<Self>]);
        fn write_complex_le(src: &[Complex<Self>], bytes: &mut [u8]);
        fn to_f64_cow(slice: &[Self]) -> Cow<'_, [f64]>;
    }

    impl Sealed for f32 {
        fn read_real_le(bytes: &[u8], dst: &mut [Self]) {
            let (chunks, _) = bytes.as_chunks::<4>();
            for (slot, &chunk) in dst.iter_mut().zip(chunks) {
                *slot = f32::from_le_bytes(chunk);
            }
        }

        fn write_real_le(src: &[Self], bytes: &mut [u8]) {
            let (chunks, _) = bytes.as_chunks_mut::<4>();
            for (&val, chunk) in src.iter().zip(chunks) {
                *chunk = val.to_le_bytes();
            }
        }

        fn read_complex_le(bytes: &[u8], dst: &mut [Complex<Self>]) {
            let (chunks, _) = bytes.as_chunks::<8>();
            for (slot, chunk) in dst.iter_mut().zip(chunks) {
                let re = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let im = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                *slot = Complex::new(re, im);
            }
        }

        fn write_complex_le(src: &[Complex<Self>], bytes: &mut [u8]) {
            let (chunks, _) = bytes.as_chunks_mut::<8>();
            for (&val, chunk) in src.iter().zip(chunks) {
                chunk[..4].copy_from_slice(&val.re.to_le_bytes());
                chunk[4..8].copy_from_slice(&val.im.to_le_bytes());
            }
        }

        fn to_f64_cow(slice: &[Self]) -> Cow<'_, [f64]> {
            Cow::Owned(slice.iter().map(|&v| f64::from(v)).collect())
        }
    }

    impl Sealed for f64 {
        fn read_real_le(bytes: &[u8], dst: &mut [Self]) {
            let (chunks, _) = bytes.as_chunks::<8>();
            for (slot, &chunk) in dst.iter_mut().zip(chunks) {
                *slot = f64::from_le_bytes(chunk);
            }
        }

        fn write_real_le(src: &[Self], bytes: &mut [u8]) {
            let (chunks, _) = bytes.as_chunks_mut::<8>();
            for (&val, chunk) in src.iter().zip(chunks) {
                *chunk = val.to_le_bytes();
            }
        }

        fn read_complex_le(bytes: &[u8], dst: &mut [Complex<Self>]) {
            let (chunks, _) = bytes.as_chunks::<16>();
            for (slot, chunk) in dst.iter_mut().zip(chunks) {
                let re = f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                let im = f64::from_le_bytes([
                    chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                    chunk[15],
                ]);
                *slot = Complex::new(re, im);
            }
        }

        fn write_complex_le(src: &[Complex<Self>], bytes: &mut [u8]) {
            let (chunks, _) = bytes.as_chunks_mut::<16>();
            for (&val, chunk) in src.iter().zip(chunks) {
                chunk[..8].copy_from_slice(&val.re.to_le_bytes());
                chunk[8..16].copy_from_slice(&val.im.to_le_bytes());
            }
        }

        fn to_f64_cow(slice: &[Self]) -> Cow<'_, [f64]> {
            Cow::Borrowed(slice)
        }
    }
}

/// Scalar floating-point type supported across all enabled `furrier::auto` CPU and GPU backends
/// (`f32` and `f64`).
#[cfg(all(feature = "metal", feature = "hip"))]
pub trait AutoScalar: Float + MetalScalar + HipScalar + sealed::Sealed + 'static {}

/// Scalar floating-point type supported across all enabled `furrier::auto` CPU and GPU backends
/// (`f32` and `f64`).
#[cfg(all(feature = "metal", not(feature = "hip")))]
pub trait AutoScalar: Float + MetalScalar + sealed::Sealed + 'static {}

/// Scalar floating-point type supported across all enabled `furrier::auto` CPU and GPU backends
/// (`f32` and `f64`).
#[cfg(all(not(feature = "metal"), feature = "hip"))]
pub trait AutoScalar: Float + HipScalar + sealed::Sealed + 'static {}

/// Scalar floating-point type supported across all enabled `furrier::auto` CPU and GPU backends
/// (`f32` and `f64`).
#[cfg(all(not(feature = "metal"), not(feature = "hip")))]
pub trait AutoScalar: Float + sealed::Sealed + 'static {}

impl AutoScalar for f32 {}
impl AutoScalar for f64 {}

// ============================================================================
// Backend selection types & unified error
// ============================================================================

/// Execution backend selected by [`SpectralEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AutoBackend {
    /// Single-threaded SIMD CPU execution (`furrier-core` / `furrier-spectral`).
    Cpu,
    /// Multi-threaded CPU execution via `cauldrun-scheduler` (`furrier-parallel`).
    Parallel,
    /// Apple Silicon Unified-Memory Metal GPU execution (`furrier-metal`).
    Metal,
    /// AMD ROCm HIP GPU execution (`furrier-hip`).
    Hip,
}

impl AutoBackend {
    /// Returns `true` if this backend executes on a GPU (`Metal` or `Hip`).
    #[must_use]
    #[inline]
    pub const fn is_gpu(self) -> bool {
        matches!(self, Self::Metal | Self::Hip)
    }
}

/// Backend routing policy for [`SpectralEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AutoPolicy {
    /// Select GPU (`Metal` or `HIP`) above `gpu_min_elements`, multi-core CPU above
    /// `parallel_min_elements`, and single-threaded SIMD CPU below (respecting
    /// `CAULDRUN_DISABLE_{METAL,HIP}=1` and `HardwareArbiter` GPU-yield hints).
    #[default]
    Automatic,
    /// Prefer any available GPU (`Metal` or `HIP`) regardless of workload size, falling back
    /// cleanly to `Parallel` or `Cpu` if no GPU is available.
    PreferGpu,
    /// Always execute on single-threaded SIMD CPU (`furrier-core`).
    ForceCpu,
    /// Require multi-threaded CPU (`furrier-parallel`), returning an error if disabled.
    ForceParallel,
    /// Require Apple Silicon Metal GPU (`furrier-metal`), returning an error if unavailable.
    ForceMetal,
    /// Require AMD ROCm HIP GPU (`furrier-hip`), returning an error if unavailable.
    ForceHip,
}

/// Unified error type returned by `furrier::auto` plans and [`SpectralEngine`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AutoError {
    /// Core FFT plan or shape error.
    Fft(FftError),
    /// Spectral analysis error.
    #[cfg(feature = "spectral")]
    Spectral(SpectralError),
    /// Parallel scheduler or cancellation error.
    #[cfg(feature = "parallel")]
    Parallel(ParallelFftError),
    /// Apple Metal GPU runtime or plan error.
    #[cfg(feature = "metal")]
    Metal(MetalFftError),
    /// AMD HIP GPU runtime or plan error.
    #[cfg(feature = "hip")]
    Hip(HipFftError),
    /// Requested backend or device-buffer interop combination is unavailable or incompatible.
    UnsupportedBackend {
        /// Description of the unavailable backend or mismatch.
        message: std::string::String,
    },
}

impl fmt::Display for AutoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fft(e) => write!(f, "{e}"),
            #[cfg(feature = "spectral")]
            Self::Spectral(e) => write!(f, "{e}"),
            #[cfg(feature = "parallel")]
            Self::Parallel(e) => write!(f, "{e}"),
            #[cfg(feature = "metal")]
            Self::Metal(e) => write!(f, "{e}"),
            #[cfg(feature = "hip")]
            Self::Hip(e) => write!(f, "{e}"),
            Self::UnsupportedBackend { message } => {
                write!(f, "unsupported auto backend: {message}")
            }
        }
    }
}

impl std::error::Error for AutoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Fft(e) => Some(e),
            #[cfg(feature = "spectral")]
            Self::Spectral(e) => Some(e),
            #[cfg(feature = "parallel")]
            Self::Parallel(e) => Some(e),
            #[cfg(feature = "metal")]
            Self::Metal(e) => Some(e),
            #[cfg(feature = "hip")]
            Self::Hip(e) => Some(e),
            Self::UnsupportedBackend { .. } => None,
        }
    }
}

impl From<FftError> for AutoError {
    fn from(err: FftError) -> Self {
        Self::Fft(err)
    }
}

#[cfg(feature = "spectral")]
impl From<SpectralError> for AutoError {
    fn from(err: SpectralError) -> Self {
        Self::Spectral(err)
    }
}

#[cfg(feature = "parallel")]
impl From<ParallelFftError> for AutoError {
    fn from(err: ParallelFftError) -> Self {
        Self::Parallel(err)
    }
}

#[cfg(feature = "metal")]
impl From<MetalFftError> for AutoError {
    fn from(err: MetalFftError) -> Self {
        Self::Metal(err)
    }
}

#[cfg(feature = "hip")]
impl From<HipFftError> for AutoError {
    fn from(err: HipFftError) -> Self {
        Self::Hip(err)
    }
}
