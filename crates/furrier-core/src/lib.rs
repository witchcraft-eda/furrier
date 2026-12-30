#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

extern crate alloc;

use alloc::string::String;

mod bf16;
mod czt;
mod dct;
#[cfg(feature = "double-double")]
mod dd_fft;
mod fixed_fft;
mod fp16;
#[cfg(feature = "interval")]
mod interval_fft;
mod kernels;
mod nufft;
mod plan1d;
mod plan2d;
mod plan3d;
mod plan_nd;
mod planner;
mod pruned;
mod rfft;
mod rfft_odd;
mod shift;
mod twiddle;
mod wisdom;
mod workspace;

pub use broomstick_complex::{Complex, Complex32, Complex64};
#[cfg(feature = "double-double")]
pub use broomstick_core::DoubleDouble;
pub use broomstick_core::Float;
#[cfg(feature = "interval")]
pub use broomstick_interval::{EnclosureError, Interval};
pub use broomstick_views::{MatrixView, MatrixViewMut, ShapeError};
pub use dyn_stack::{MemBuffer, MemStack, StackReq};

pub use bf16::{
    Bf16, Bf16FftPlan, ComplexBf16, bf16_bits_to_complex32, bf16_bits_to_f32,
    complex32_to_bf16_bits, f32_to_bf16_bits,
};
pub use czt::{CztPlan, zoom_fft_freqs};
pub use dct::{
    DctNorm, DctPlan, DctPlan2D, DctPlanNd, DctType, DstPlan, DstPlan2D, DstPlanNd, DstType,
};
#[cfg(feature = "double-double")]
pub use dd_fft::{ComplexDd, DoubleDoubleFftPlan};
pub use fixed_fft::{
    FIXED_FFT_LENS, MAX_FIXED_FFT_LEN, fft_fixed_inplace, fft_fixed_slice_inplace,
    ifft_fixed_normalized_inplace, irfft_fixed_normalized, irfft_fixed_normalized_slice,
    is_supported_fixed_fft_len, rfft_fixed, rfft_fixed_slice,
};
pub use fp16::{complex32_to_f16_bits, f16_bits_to_complex32, f16_bits_to_f32, f32_to_f16_bits};
#[cfg(feature = "interval")]
pub use interval_fft::{IntervalComplex, IntervalFftPlan, IntervalScalar};
pub use nufft::{
    NufftOptions, NufftPlan1D, NufftPlan2D, NufftPlan3D, nufft_mode_indices, nufft1d1, nufft1d2,
    nufft1d3, nufft1d3_with_options, nufft2d1, nufft2d2, nufft2d3, nufft2d3_with_options, nufft3d1,
    nufft3d2, nufft3d3, nufft3d3_with_options,
};
pub use plan_nd::{FftPlanNd, RfftPlanNd};
pub use plan1d::FftPlan;
pub use plan2d::{FftPlan2D, RfftPlan2D, transpose_tiled};
pub use plan3d::{FftPlan3D, RfftPlan3D};
#[cfg(feature = "std")]
pub use planner::{Planner, PlannerBuilder};

pub use kernels::sme2::{sme2_available, sme2_f64_available, sme2_svl_bytes};
pub use planner::{
    czt, dct, dst, fft, fftfreq, fftfreq_hz, ifft, ifft_normalized, irfft, irfft_normalized,
    next_fast_len, rfft, rfftfreq, rfftfreq_hz, zoom_fft, zoom_fft_real,
};
pub use pruned::PrunedFftPlan;
pub use rfft::RfftPlan;
pub use shift::{
    fftshift, fftshift_2d, fftshift_2d_view, fftshift_3d, ifftshift, ifftshift_2d,
    ifftshift_2d_view, ifftshift_3d,
};
pub use wisdom::{
    FftWisdom, GpuCrossoverHint, PlanEffort, PlanStrategy, WisdomEntry, WisdomPrecision,
};
pub use workspace::FftWorkspace;

#[doc(hidden)]
pub mod __internal {
    pub use crate::kernels::sme2::{
        bench_fmopa_batch, bench_fmopa_fft256_f32, bench_transpose_complex_f32,
        bench_transpose_complex_f64,
    };
    pub use crate::kernels::{cmul_slice_dir, dif_split_radix4, dif_split_radix8, scale_slice};
    pub use crate::plan1d::{BluesteinView, DifSplitView, FourStepView, dif_padded_stride};
    pub use crate::plan2d::{padded_trans_stride, transpose_strided_raw_dispatch};
}

/// Direction of a discrete Fourier transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Direction {
    /// Forward DFT using `exp(-i * 2*pi * k * n / N)` (unnormalized).
    Forward,

    /// Inverse DFT using `exp(+i * 2*pi * k * n / N)` (unnormalized).
    Inverse,
}

/// Scaling convention for discrete Fourier transforms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Normalization {
    /// Unnormalized transform (matches FFTW3 default).
    #[default]
    Unnormalized,

    /// Divide inverse output by the total transform size (`1 / N`, `1 / (rows * cols)`, etc.).
    Normalized,

    /// Unitary / orthonormal scaling: divide both forward and inverse outputs by `1 / sqrt(N)`
    /// (preserving Parseval energy `||X||_2 == ||x||_2`, matching SciPy/NumPy `norm="ortho"`).
    Ortho,
}

impl Normalization {
    /// Return the multiplicative scaling factor for a transform of total element count `len` in
    /// `direction`, or `None` when no post-scaling (`1.0`) is required.
    #[must_use]
    #[inline]
    pub fn scale_factor(self, direction: Direction, len: usize) -> Option<f64> {
        if len <= 1 {
            return None;
        }

        match (direction, self) {
            (_, Self::Unnormalized) | (Direction::Forward, Self::Normalized) => None,
            (Direction::Inverse, Self::Normalized) => Some(1.0 / (len as f64)),
            (_, Self::Ortho) => Some(1.0 / broomstick_core::Elementary::sqrt(len as f64)),
        }
    }
}

/// Errors produced during FFT plan construction or execution.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FftError {
    /// Transform length or dimension was zero.
    #[error("FFT transform length must be at least 1")]
    ZeroLength,

    /// Transform length was smaller than the algorithm's minimum (e.g. DCT-I requires N >= 2).
    #[error("transform length must be at least {min}, got {actual}")]
    LengthTooSmall {
        /// Minimum supported length.
        min: usize,
        /// Actual length provided.
        actual: usize,
    },

    /// Element stride was zero.
    #[error("strided transform element stride must be at least 1")]
    ZeroStride,

    /// Internal transform dimensions overflowed `usize`.
    #[error("FFT transform size overflows usize")]
    SizeOverflow,

    /// Slice length did not match the plan's expected length.
    #[error("expected buffer of length {expected}, got {actual}")]
    LengthMismatch {
        /// Expected number of elements.
        expected: usize,
        /// Actual number of elements provided.
        actual: usize,
    },

    /// Batched buffer length was not an integer multiple of the transform length.
    #[error("batch buffer length {actual} is not a multiple of transform length {stride}")]
    BatchLengthMismatch {
        /// Transform length of each slice in the batch.
        stride: usize,
        /// Total number of elements provided.
        actual: usize,
    },

    /// 2D matrix view shape did not match the plan dimensions.
    #[error("expected 2D shape {expected:?}, got {actual:?}")]
    ShapeMismatch {
        /// Expected `(rows, cols)`.
        expected: (usize, usize),
        /// Actual `(rows, cols)`.
        actual: (usize, usize),
    },

    /// Caller-supplied `MemStack` had insufficient space for the plan's scratch requirement.
    #[error("insufficient FFT scratch memory: need {required_bytes} bytes, got {available_bytes}")]
    ScratchTooSmall {
        /// Minimum scratch bytes required (including alignment).
        required_bytes: usize,
        /// Available scratch bytes in the provided stack.
        available_bytes: usize,
    },

    /// Caller supplied an invalid parameter (such as non-positive or non-finite sample spacing).
    #[error("invalid FFT parameter: {message}")]
    InvalidParameter {
        /// Description of the violated precondition.
        message: String,
    },
}
