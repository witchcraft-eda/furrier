//! Macro-instantiated Stockham, RFFT, four-step, and NUFFT SIMD kernel backends.

#[macro_use]
mod butterflies;
#[macro_use]
mod stages;
#[macro_use]
mod ops;
#[macro_use]
mod four_step;

macro_rules! define_simd_backend {
    ($mod_name:ident, $vec:ident, $scalar:ty $(, #[target_feature(enable = $feat:literal)])?) => {
        #[cfg_attr(target_arch = "x86_64", allow(dead_code))]
        mod $mod_name {
            use core::mem::MaybeUninit;

            use broomstick_complex::Complex;
            use broomstick_core::{Float, One, Zero};

            use super::{
                SimdVec, cmul_dir, portable, radix7_butterfly, radix8_butterfly, radix16_butterfly,
            };
            use super::$vec as V;

            type S = $scalar;

            define_simd_butterflies!($(#[target_feature(enable = $feat)])?);
            define_simd_stages!($(#[target_feature(enable = $feat)])?);
            define_simd_ops!($(#[target_feature(enable = $feat)])?);
            define_simd_four_step!($(#[target_feature(enable = $feat)])?);
        }
    };
}
