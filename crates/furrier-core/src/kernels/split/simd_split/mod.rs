//! Unified `SimdVec` Split-Complex (SoA) Stockham and pointwise kernels.

#[macro_use]
mod butterflies;
#[macro_use]
mod stages_low;
#[macro_use]
mod stages_high;
#[macro_use]
mod ops;

use core::any::TypeId;
use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::super::portable::radix16_butterfly;
use super::super::simd::{SimdVec, simd_available};
use super::{
    bfly4_soa, cmul_dir, radix3_bfly, radix5_butterfly, radix7_butterfly, radix8_butterfly,
};

macro_rules! define_split_backend {
    ($mod_name:ident, $vec:ident, $scalar:ty $(, #[target_feature(enable = $feat:literal)])?) => {
        mod $mod_name {
            use core::mem::MaybeUninit;

            use broomstick_complex::Complex;
            use broomstick_core::{Float, Zero};

            use super::{
                SimdVec, bfly4_soa, cmul_dir, radix3_bfly, radix5_butterfly, radix7_butterfly,
                radix8_butterfly, radix16_butterfly,
            };
            use super::$vec as V;

            type S = $scalar;

            define_split_butterflies!($(#[target_feature(enable = $feat)])?);
            define_split_stages_low!($(#[target_feature(enable = $feat)])?);
            define_split_stages_high!($(#[target_feature(enable = $feat)])?);
            define_split_ops!($(#[target_feature(enable = $feat)])?);
        }
    };
}

#[cfg(target_arch = "aarch64")]
use super::super::simd::{NeonF32x4, NeonF64x2};
#[cfg(target_arch = "aarch64")]
define_split_backend!(backend_f64, NeonF64x2, f64);
#[cfg(target_arch = "aarch64")]
define_split_backend!(backend_f32, NeonF32x4, f32);

#[cfg(target_arch = "x86_64")]
use super::super::simd::{Avx2F32x8, Avx2F64x4, Avx512F32x16, Avx512F64x8, avx512f_available};
#[cfg(target_arch = "x86_64")]
define_split_backend!(backend_f64, Avx2F64x4, f64, #[target_feature(enable = "avx2,fma")]);
#[cfg(target_arch = "x86_64")]
define_split_backend!(backend_f32, Avx2F32x8, f32, #[target_feature(enable = "avx2,fma")]);
#[cfg(target_arch = "x86_64")]
define_split_backend!(backend_avx512_f64, Avx512F64x8, f64, #[target_feature(enable = "avx512f")]);
#[cfg(target_arch = "x86_64")]
define_split_backend!(backend_avx512_f32, Avx512F32x16, f32, #[target_feature(enable = "avx512f")]);

macro_rules! call_split_f64 {
    ($fn_name:ident ( $($arg:expr),* $(,)? )) => {{
        #[cfg(target_arch = "x86_64")]
        {
            if avx512f_available() {
                backend_avx512_f64::$fn_name($($arg),*)
            } else {
                backend_f64::$fn_name($($arg),*)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            backend_f64::$fn_name($($arg),*)
        }
    }};
}

macro_rules! call_split_f32 {
    ($fn_name:ident ( $($arg:expr),* $(,)? )) => {{
        #[cfg(target_arch = "x86_64")]
        {
            if avx512f_available() {
                backend_avx512_f32::$fn_name($($arg),*)
            } else {
                backend_f32::$fn_name($($arg),*)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            backend_f32::$fn_name($($arg),*)
        }
    }};
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use super::super::simd::{WasmF32x4, WasmF64x2};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
define_split_backend!(backend_f64, WasmF64x2, f64);
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
define_split_backend!(backend_f32, WasmF32x4, f32);

macro_rules! dispatch_backend_stage {
    ($try_name:ident, $backend_fn:ident) => {
        #[allow(clippy::too_many_arguments)]
        #[inline]
        pub(super) fn $try_name<F: Float>(
            src_re: &[F],
            src_im: &[F],
            dst_re: &mut [MaybeUninit<F>],
            dst_im: &mut [MaybeUninit<F>],
            m: usize,
            q: usize,
            twiddles: &[Complex<F>],
            inverse: bool,
        ) -> bool {
            if !simd_available() {
                return false;
            }

            if TypeId::of::<F>() == TypeId::of::<f64>() {
                // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
                unsafe {
                    let sr =
                        core::slice::from_raw_parts(src_re.as_ptr().cast::<f64>(), src_re.len());
                    let si =
                        core::slice::from_raw_parts(src_im.as_ptr().cast::<f64>(), src_im.len());
                    let dr = core::slice::from_raw_parts_mut(
                        dst_re.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                        dst_re.len(),
                    );
                    let di = core::slice::from_raw_parts_mut(
                        dst_im.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                        dst_im.len(),
                    );
                    let tw = core::slice::from_raw_parts(
                        twiddles.as_ptr().cast::<Complex<f64>>(),
                        twiddles.len(),
                    );

                    call_split_f64!($backend_fn(sr, si, dr, di, m, q, tw, inverse));
                }
                return true;
            }

            if TypeId::of::<F>() == TypeId::of::<f32>() {
                // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
                unsafe {
                    let sr =
                        core::slice::from_raw_parts(src_re.as_ptr().cast::<f32>(), src_re.len());
                    let si =
                        core::slice::from_raw_parts(src_im.as_ptr().cast::<f32>(), src_im.len());
                    let dr = core::slice::from_raw_parts_mut(
                        dst_re.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                        dst_re.len(),
                    );
                    let di = core::slice::from_raw_parts_mut(
                        dst_im.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                        dst_im.len(),
                    );
                    let tw = core::slice::from_raw_parts(
                        twiddles.as_ptr().cast::<Complex<f32>>(),
                        twiddles.len(),
                    );

                    call_split_f32!($backend_fn(sr, si, dr, di, m, q, tw, inverse));
                }
                return true;
            }

            false
        }
    };
}

dispatch_backend_stage!(try_stage_radix2, stage_radix2);
dispatch_backend_stage!(try_stage_radix3, stage_radix3);
dispatch_backend_stage!(try_stage_radix4, stage_radix4);
dispatch_backend_stage!(try_stage_radix5, stage_radix5);
dispatch_backend_stage!(try_stage_radix7, stage_radix7);
dispatch_backend_stage!(try_stage_radix8, stage_radix8);
dispatch_backend_stage!(try_stage_radix16, stage_radix16);
dispatch_backend_stage!(try_dif_split_radix4, dif_split_radix4);
dispatch_backend_stage!(try_dif_split_radix8, dif_split_radix8);

pub(super) unsafe fn try_dif_interleave_split<F: Float>(
    src_re: &[MaybeUninit<F>],
    src_im: &[MaybeUninit<F>],
    dst_re: &mut [F],
    dst_im: &mut [F],
    radix: usize,
    m: usize,
    stride: usize,
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`; caller guarantees initialization and bounds.
        unsafe {
            let sr = core::slice::from_raw_parts(
                src_re.as_ptr().cast::<MaybeUninit<f64>>(),
                src_re.len(),
            );
            let si = core::slice::from_raw_parts(
                src_im.as_ptr().cast::<MaybeUninit<f64>>(),
                src_im.len(),
            );
            let dr =
                core::slice::from_raw_parts_mut(dst_re.as_mut_ptr().cast::<f64>(), dst_re.len());
            let di =
                core::slice::from_raw_parts_mut(dst_im.as_mut_ptr().cast::<f64>(), dst_im.len());

            call_split_f64!(dif_interleave_split(sr, si, dr, di, radix, m, stride));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`; caller guarantees initialization and bounds.
        unsafe {
            let sr = core::slice::from_raw_parts(
                src_re.as_ptr().cast::<MaybeUninit<f32>>(),
                src_re.len(),
            );
            let si = core::slice::from_raw_parts(
                src_im.as_ptr().cast::<MaybeUninit<f32>>(),
                src_im.len(),
            );
            let dr =
                core::slice::from_raw_parts_mut(dst_re.as_mut_ptr().cast::<f32>(), dst_re.len());
            let di =
                core::slice::from_raw_parts_mut(dst_im.as_mut_ptr().cast::<f32>(), dst_im.len());

            call_split_f32!(dif_interleave_split(sr, si, dr, di, radix, m, stride));
        }
        return true;
    }

    false
}

#[inline]
pub(super) fn try_cmul_split_by_complex_dir<F: Float>(
    re: &mut [F],
    im: &mut [F],
    twiddles: &[Complex<F>],
    inverse: bool,
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), re.len());
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), im.len());
            let tw = core::slice::from_raw_parts(
                twiddles.as_ptr().cast::<Complex<f64>>(),
                twiddles.len(),
            );

            call_split_f64!(cmul_split_by_complex_dir(r, i, tw, inverse));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), re.len());
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), im.len());
            let tw = core::slice::from_raw_parts(
                twiddles.as_ptr().cast::<Complex<f32>>(),
                twiddles.len(),
            );

            call_split_f32!(cmul_split_by_complex_dir(r, i, tw, inverse));
        }
        return true;
    }

    false
}

#[inline]
pub(super) fn try_scale_slice<F: Float>(re: &mut [F], im: &mut [F], scale: F) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), re.len());
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), im.len());
            call_split_f64!(scale_slice(r, i, scale.to_f64()));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), re.len());
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), im.len());
            call_split_f32!(scale_slice(r, i, scale.to_f64() as f32));
        }
        return true;
    }

    false
}

#[inline]
pub(super) fn try_pack_split_to_complex<F: Float>(
    re: &[F],
    im: &[F],
    dst: &mut [MaybeUninit<Complex<F>>],
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let r = core::slice::from_raw_parts(re.as_ptr().cast::<f64>(), re.len());
            let i = core::slice::from_raw_parts(im.as_ptr().cast::<f64>(), im.len());
            let d = core::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>(),
                dst.len(),
            );
            call_split_f64!(pack_split_to_complex(r, i, d));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let r = core::slice::from_raw_parts(re.as_ptr().cast::<f32>(), re.len());
            let i = core::slice::from_raw_parts(im.as_ptr().cast::<f32>(), im.len());
            let d = core::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>(),
                dst.len(),
            );
            call_split_f32!(pack_split_to_complex(r, i, d));
        }
        return true;
    }

    false
}

#[inline]
pub(super) fn try_unpack_complex_to_split<F: Float>(
    src: &[Complex<F>],
    re: &mut [F],
    im: &mut [F],
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let s = core::slice::from_raw_parts(src.as_ptr().cast::<Complex<f64>>(), src.len());
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), re.len());
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), im.len());
            call_split_f64!(unpack_complex_to_split(s, r, i));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let s = core::slice::from_raw_parts(src.as_ptr().cast::<Complex<f32>>(), src.len());
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), re.len());
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), im.len());
            call_split_f32!(unpack_complex_to_split(s, r, i));
        }
        return true;
    }

    false
}
