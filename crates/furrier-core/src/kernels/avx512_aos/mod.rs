//! Native runtime-detected AVX-512F interleaved-complex (`AoS`) FFT kernels for Zen 5 / x86_64.
//!
//! Uses 512-bit ZMM interleaved complex arithmetic (`4 x Complex<f64>` and `8 x Complex<f32>` per
//! register) backed by:
//! - `_mm512_fmaddsub_pd` / `_mm512_fmsubadd_pd` and `_mm512_fmaddsub_ps` / `_mm512_fmsubadd_ps`
//!   for zero-deinterleave complex multiplications and radix-4/5/7/8/16 butterflies (bit-identical
//!   to [`super::portable`] on all Stockham stages and RFFT pack/unpack).
//! - `_mm512_permutex2var_pd` / `_mm512_permutex2var_ps` and `_mm512_shuffle_f64x2` for
//!   in-register strided deinterleaving (`q == 1` final stages) and 4x4 / 8x8 transposes.
//! - Zero-scratch in-register small-N codelets (`N = 16, 32, 64, 128` C2C and `N = 16..=256`
//!   RFFT/IRFFT) plus direct transpose-free 2D column FFTs (`rows in {2, 4, 8, 16, 32, 64}`).

#![deny(unsafe_op_in_unsafe_fn)]

#[macro_use]
mod backend_butterflies;
#[macro_use]
mod backend_stages;
#[macro_use]
mod backend_ops;
mod codelets;
mod codelets_ext;
mod dct;
mod direct_cols;
mod dispatch;
mod rfft_fuse;
mod vec;

use vec::{Avx512C32x8, Avx512C64x4, Avx512ComplexVec};

pub(crate) use codelets::{
    fft_16_f32_raw, fft_16_f64_raw, fft_32_f32_raw, fft_32_f64_raw, fft_64_f32_raw, fft_64_f64_raw,
    fft_128_f32_raw, fft_128_f64_raw,
};
pub(crate) use codelets_ext::{
    fft_9_f32_raw, fft_9_f64_raw, fft_12_f32_raw, fft_12_f64_raw, fft_15_f32_raw, fft_15_f64_raw,
    fft_256_f32_raw, fft_256_f64_raw, fft_prime_batch_f32_raw, fft_prime_batch_f64_raw,
};
pub(crate) use dct::{try_dct2_post, try_dct2_reorder};
pub(crate) use direct_cols::{supports_direct_cols, try_fft_cols_direct};
pub(crate) use dispatch::{
    try_fft_9, try_fft_12, try_fft_15, try_fft_16, try_fft_32, try_fft_64, try_fft_128,
    try_fft_256, try_fft_odd_batch, try_irfft_inverse_32, try_irfft_inverse_64,
    try_irfft_inverse_128, try_irfft_inverse_256, try_rfft_forward_32, try_rfft_forward_64,
    try_rfft_forward_128, try_rfft_forward_256,
};
pub(crate) use rfft_fuse::try_dif_split_interleave_rfft_unpack;
pub(crate) use vec::{transpose_4x4_c64, transpose_8x8_c32};

macro_rules! define_avx512_aos_backend {
    ($mod_name:ident, $vec:ident, $scalar:ty) => {
        pub(super) mod $mod_name {
            use core::mem::MaybeUninit;

            use broomstick_complex::Complex;
            use broomstick_core::{Float, One, Zero};

            use super::super::portable::{
                self, cmul_dir, radix7_butterfly, radix8_butterfly, radix16_butterfly,
            };
            use super::Avx512ComplexVec;
            use super::$vec as V;

            type S = $scalar;

            define_avx512_aos_butterflies!();
            define_avx512_aos_stages!();
            define_avx512_aos_ops!();
        }
    };
}

define_avx512_aos_backend!(backend_aos_f64, Avx512C64x4, f64);
define_avx512_aos_backend!(backend_aos_f32, Avx512C32x8, f32);
