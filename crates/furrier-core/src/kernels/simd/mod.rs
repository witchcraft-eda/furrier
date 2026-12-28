//! Unified SIMD Stockham mixed-radix `(2, 3, 4, 5, 7, 8, 16)`, split-complex SoA,
//! and RFFT kernels backed by a zero-cost [`SimdVec`] abstraction.
//!
//! - `aarch64`: mandatory NEON (`f64x2`, `f32x4`), bit-identical to [`super::portable`].
//! - `x86_64`: runtime-dispatched AVX-512F (`f64x8`, `f32x16`) and AVX2 + FMA (`f64x4`, `f32x8`),
//!   bit-identical to [`super::portable`].
//! - `wasm32` (`+simd128`): 128-bit WebAssembly SIMD (`f64x2`, `f32x4`).

#![deny(unsafe_op_in_unsafe_fn)]

use core::any::TypeId;
use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::portable::{self, cmul_dir, radix7_butterfly, radix8_butterfly, radix16_butterfly};

/// Low-level SIMD real vector supporting both interleaved AoS and split-complex SoA arithmetic.
pub(crate) trait SimdVec: Copy {
    type Scalar: Float;
    const LANES: usize;

    unsafe fn splat(v: Self::Scalar) -> Self;
    unsafe fn add(self, rhs: Self) -> Self;
    unsafe fn sub(self, rhs: Self) -> Self;
    unsafe fn mul(self, rhs: Self) -> Self;
    unsafe fn neg(self) -> Self;

    /// Fused multiply-add: `self * b + c`.
    unsafe fn fmadd(self, b: Self, c: Self) -> Self;

    /// Fused multiply-subtract: `self * b - c`.
    unsafe fn fmsub(self, b: Self, c: Self) -> Self;

    /// Fused negative multiply-add: `c - self * b`.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    unsafe fn fnmadd(self, b: Self, c: Self) -> Self;

    /// Load `LANES` contiguous real scalars.
    unsafe fn load_real(ptr: *const Self::Scalar) -> Self;

    /// Store `LANES` contiguous real scalars into `MaybeUninit`.
    unsafe fn store_real(ptr: *mut MaybeUninit<Self::Scalar>, v: Self);

    /// Deinterleave `2 * LANES` contiguous real scalars (`[a0,b0,a1,b1,...]`) into 2 vectors.
    unsafe fn load_strided2(ptr: *const Self::Scalar) -> [Self; 2];

    /// Deinterleave `3 * LANES` contiguous real scalars into 3 vectors.
    unsafe fn load_strided3(ptr: *const Self::Scalar) -> [Self; 3];

    /// Deinterleave `4 * LANES` contiguous real scalars into 4 vectors.
    unsafe fn load_strided4(ptr: *const Self::Scalar) -> [Self; 4];

    /// Deinterleave `8 * LANES` contiguous real scalars into 8 vectors.
    unsafe fn load_strided8(ptr: *const Self::Scalar) -> [Self; 8];

    /// Deinterleave `16 * LANES` contiguous real scalars into 16 vectors.
    unsafe fn load_strided16(ptr: *const Self::Scalar) -> [Self; 16];

    /// Gather `LANES` real scalars spaced by `STRIDE` elements.
    unsafe fn gather_real<const STRIDE: usize>(ptr: *const Self::Scalar) -> Self;

    /// Interleave 4 real vectors (`LANES` elements each) into `4 * LANES` contiguous scalars.
    unsafe fn store_interleaved4(dst: *mut Self::Scalar, v: [Self; 4]);

    /// Interleave 8 real vectors (`LANES` elements each) into `8 * LANES` contiguous scalars.
    unsafe fn store_interleaved8(dst: *mut Self::Scalar, v: [Self; 8]);

    /// Load a `LANES x LANES` real tile from `base` (row stride `row_stride`) transposed into `out[..LANES]`.
    unsafe fn load_transposed_real_block(
        base: *const Self::Scalar,
        row_stride: usize,
        out: &mut [Self],
    );

    /// Load `LANES` contiguous `Complex<Scalar>` into `(re, im)`.
    unsafe fn load_complex(ptr: *const Complex<Self::Scalar>) -> (Self, Self);

    /// Store `(re, im)` into `LANES` contiguous `MaybeUninit<Complex<Scalar>>`.
    unsafe fn store_complex(ptr: *mut MaybeUninit<Complex<Self::Scalar>>, re: Self, im: Self);

    /// Load `LANES` contiguous `Complex<Scalar>` in reversed lane order `[LANES - 1 .. 0]`.
    unsafe fn load_complex_rev(ptr: *const Complex<Self::Scalar>) -> (Self, Self);

    /// Store `(re, im)` in reversed lane order `[LANES - 1 .. 0]`.
    unsafe fn store_complex_rev(ptr: *mut MaybeUninit<Complex<Self::Scalar>>, re: Self, im: Self);

    /// Gather `LANES` `Complex<Scalar>` spaced by `STRIDE` complex elements.
    unsafe fn gather_complex<const STRIDE: usize>(
        ptr: *const Complex<Self::Scalar>,
    ) -> (Self, Self);

    /// Evaluate the Exponential-of-Semicircle kernel `exp(beta * (sqrt(1 - z^2) - 1))`
    /// where `1 - z^2 > 0`, returning `0` outside the support `|z| >= 1`.
    unsafe fn es_kernel_vec(z: Self, beta: Self) -> Self;

    /// Horizontal sum of all `LANES` scalar lanes.
    unsafe fn hsum(self) -> Self::Scalar;
}

// ============================================================================
// Architecture Backends: aarch64 NEON & x86_64 AVX2+FMA
// ============================================================================

#[cfg(target_arch = "aarch64")]
mod arch_neon;

#[cfg(target_arch = "x86_64")]
mod arch_avx2;

#[cfg(target_arch = "x86_64")]
pub(crate) mod arch_avx512;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod arch_wasm;

#[macro_use]
mod backend_macro;

#[cfg(target_arch = "aarch64")]
pub(super) use arch_neon::{NeonF32x4, NeonF64x2};
#[cfg(target_arch = "aarch64")]
define_simd_backend!(backend_f64, NeonF64x2, f64);
#[cfg(target_arch = "aarch64")]
define_simd_backend!(backend_f32, NeonF32x4, f32);

#[cfg(target_arch = "x86_64")]
pub(super) use arch_avx2::{Avx2F32x8, Avx2F64x4};
#[cfg(target_arch = "x86_64")]
pub(super) use arch_avx512::{Avx512F32x16, Avx512F64x8};
#[cfg(target_arch = "x86_64")]
define_simd_backend!(backend_f64, Avx2F64x4, f64, #[target_feature(enable = "avx2,fma")]);
#[cfg(target_arch = "x86_64")]
define_simd_backend!(backend_f32, Avx2F32x8, f32, #[target_feature(enable = "avx2,fma")]);
#[cfg(target_arch = "x86_64")]
define_simd_backend!(backend_avx512_f64, Avx512F64x8, f64, #[target_feature(enable = "avx512f")]);
#[cfg(target_arch = "x86_64")]
define_simd_backend!(backend_avx512_f32, Avx512F32x16, f32, #[target_feature(enable = "avx512f")]);

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use arch_wasm::{WasmF32x4, WasmF64x2};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
define_simd_backend!(backend_f64, WasmF64x2, f64);
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
define_simd_backend!(backend_f32, WasmF32x4, f32);

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn avx512f_available() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }

    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx512f")
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn avx512vl_available() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }

    #[cfg(not(feature = "std"))]
    {
        cfg!(all(target_feature = "avx512f", target_feature = "avx512vl"))
    }
}

#[inline(always)]
pub(super) fn simd_available() -> bool {
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    {
        true
    }

    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        avx512f_available()
            || (std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma"))
    }

    #[cfg(all(target_arch = "x86_64", not(feature = "std")))]
    {
        avx512f_available() || cfg!(all(target_feature = "avx2", target_feature = "fma"))
    }
}

macro_rules! call_backend_f64 {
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

macro_rules! call_backend_f32 {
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

macro_rules! call_backend_aos_f64 {
    ($fn_name:ident ( $($arg:expr),* $(,)? )) => {{
        #[cfg(target_arch = "x86_64")]
        {
            if avx512f_available() {
                crate::kernels::avx512_aos::backend_aos_f64::$fn_name($($arg),*)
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

macro_rules! call_backend_aos_f32 {
    ($fn_name:ident ( $($arg:expr),* $(,)? )) => {{
        #[cfg(target_arch = "x86_64")]
        {
            if avx512f_available() {
                crate::kernels::avx512_aos::backend_aos_f32::$fn_name($($arg),*)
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

macro_rules! dispatch_stage {
    ($fn_name:ident, $backend_fn:ident) => {
        #[inline]
        pub(crate) fn $fn_name<F: Float>(
            src: &[Complex<F>],
            dst: &mut [MaybeUninit<Complex<F>>],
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
                    let src =
                        core::slice::from_raw_parts(src.as_ptr().cast::<Complex<f64>>(), src.len());
                    let dst = core::slice::from_raw_parts_mut(
                        dst.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>(),
                        dst.len(),
                    );
                    let tw = core::slice::from_raw_parts(
                        twiddles.as_ptr().cast::<Complex<f64>>(),
                        twiddles.len(),
                    );

                    call_backend_aos_f64!($backend_fn(src, dst, m, q, tw, inverse));
                }
                return true;
            }

            if TypeId::of::<F>() == TypeId::of::<f32>() {
                // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
                unsafe {
                    let src =
                        core::slice::from_raw_parts(src.as_ptr().cast::<Complex<f32>>(), src.len());
                    let dst = core::slice::from_raw_parts_mut(
                        dst.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>(),
                        dst.len(),
                    );
                    let tw = core::slice::from_raw_parts(
                        twiddles.as_ptr().cast::<Complex<f32>>(),
                        twiddles.len(),
                    );

                    call_backend_aos_f32!($backend_fn(src, dst, m, q, tw, inverse));
                }
                return true;
            }

            false
        }
    };
}

dispatch_stage!(try_stage_radix2, stage_radix2);
dispatch_stage!(try_stage_radix3, stage_radix3);
dispatch_stage!(try_stage_radix4, stage_radix4);
dispatch_stage!(try_stage_radix5, stage_radix5);
dispatch_stage!(try_stage_radix7, stage_radix7);
dispatch_stage!(try_stage_radix8, stage_radix8);
dispatch_stage!(try_stage_radix16, stage_radix16);

#[inline]
pub(crate) fn try_dif_split_radix4<F: Float>(
    src: &[Complex<F>],
    dst: &mut [MaybeUninit<Complex<F>>],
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
            let src = core::slice::from_raw_parts(src.as_ptr().cast::<Complex<f64>>(), src.len());
            let dst = core::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>(),
                dst.len(),
            );
            let tw = core::slice::from_raw_parts(
                twiddles.as_ptr().cast::<Complex<f64>>(),
                twiddles.len(),
            );

            #[cfg(target_arch = "aarch64")]
            if m >= 8 {
                crate::kernels::codelets::neon_codelets::dif_split_radix4_f64(
                    src, dst, m, q, tw, inverse,
                );
                return true;
            }

            call_backend_aos_f64!(dif_split_radix4(src, dst, m, q, tw, inverse));
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let src = core::slice::from_raw_parts(src.as_ptr().cast::<Complex<f32>>(), src.len());
            let dst = core::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>(),
                dst.len(),
            );
            let tw = core::slice::from_raw_parts(
                twiddles.as_ptr().cast::<Complex<f32>>(),
                twiddles.len(),
            );

            call_backend_aos_f32!(dif_split_radix4(src, dst, m, q, tw, inverse));
        }

        return true;
    }

    false
}

#[inline]
pub(crate) fn try_dif_split_radix8<F: Float>(
    src: &[Complex<F>],
    dst: &mut [MaybeUninit<Complex<F>>],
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
            let src = core::slice::from_raw_parts(src.as_ptr().cast::<Complex<f64>>(), src.len());
            let dst = core::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>(),
                dst.len(),
            );
            let tw = core::slice::from_raw_parts(
                twiddles.as_ptr().cast::<Complex<f64>>(),
                twiddles.len(),
            );

            #[cfg(target_arch = "aarch64")]
            if m >= 8 {
                crate::kernels::codelets::neon_codelets::dif_split_radix8_f64(
                    src, dst, m, q, tw, inverse,
                );
                return true;
            }

            call_backend_aos_f64!(dif_split_radix8(src, dst, m, q, tw, inverse));
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let src = core::slice::from_raw_parts(src.as_ptr().cast::<Complex<f32>>(), src.len());
            let dst = core::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>(),
                dst.len(),
            );
            let tw = core::slice::from_raw_parts(
                twiddles.as_ptr().cast::<Complex<f32>>(),
                twiddles.len(),
            );

            call_backend_aos_f32!(dif_split_radix8(src, dst, m, q, tw, inverse));
        }

        return true;
    }

    false
}

#[inline]
pub(crate) fn try_rfft_unpack_even_in_place<F: Float>(
    data: &mut [Complex<F>],
    twiddles_fwd: &[Complex<F>],
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let d = core::slice::from_raw_parts_mut(
                data.as_mut_ptr().cast::<Complex<f64>>(),
                data.len(),
            );
            let tw = core::slice::from_raw_parts(
                twiddles_fwd.as_ptr().cast::<Complex<f64>>(),
                twiddles_fwd.len(),
            );

            call_backend_aos_f64!(rfft_unpack_even_in_place(d, tw));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let d = core::slice::from_raw_parts_mut(
                data.as_mut_ptr().cast::<Complex<f32>>(),
                data.len(),
            );
            let tw = core::slice::from_raw_parts(
                twiddles_fwd.as_ptr().cast::<Complex<f32>>(),
                twiddles_fwd.len(),
            );

            call_backend_aos_f32!(rfft_unpack_even_in_place(d, tw));
        }
        return true;
    }

    false
}

#[inline]
pub(crate) fn try_rfft_pack_even<F: Float>(
    spectrum: &[Complex<F>],
    twiddles_fwd: &[Complex<F>],
    buf: &mut [MaybeUninit<Complex<F>>],
    scale: Option<F>,
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let s = core::slice::from_raw_parts(
                spectrum.as_ptr().cast::<Complex<f64>>(),
                spectrum.len(),
            );
            let tw = core::slice::from_raw_parts(
                twiddles_fwd.as_ptr().cast::<Complex<f64>>(),
                twiddles_fwd.len(),
            );
            let b = core::slice::from_raw_parts_mut(
                buf.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>(),
                buf.len(),
            );

            call_backend_aos_f64!(rfft_pack_even(s, tw, b, scale.map(Float::to_f64)));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let s = core::slice::from_raw_parts(
                spectrum.as_ptr().cast::<Complex<f32>>(),
                spectrum.len(),
            );
            let tw = core::slice::from_raw_parts(
                twiddles_fwd.as_ptr().cast::<Complex<f32>>(),
                twiddles_fwd.len(),
            );
            let b = core::slice::from_raw_parts_mut(
                buf.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>(),
                buf.len(),
            );

            call_backend_aos_f32!(rfft_pack_even(s, tw, b, scale.map(|v| v.to_f64() as f32)));
        }
        return true;
    }

    false
}

#[inline]
pub(crate) fn try_cmul_slice_dir<F: Float>(
    data: &mut [Complex<F>],
    twiddles: &[Complex<F>],
    inverse: bool,
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let d = core::slice::from_raw_parts_mut(
                data.as_mut_ptr().cast::<Complex<f64>>(),
                data.len(),
            );
            let tw = core::slice::from_raw_parts(
                twiddles.as_ptr().cast::<Complex<f64>>(),
                twiddles.len(),
            );

            call_backend_aos_f64!(cmul_slice_dir(d, tw, inverse));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let d = core::slice::from_raw_parts_mut(
                data.as_mut_ptr().cast::<Complex<f32>>(),
                data.len(),
            );
            let tw = core::slice::from_raw_parts(
                twiddles.as_ptr().cast::<Complex<f32>>(),
                twiddles.len(),
            );

            call_backend_aos_f32!(cmul_slice_dir(d, tw, inverse));
        }
        return true;
    }

    false
}

#[inline]
pub(crate) fn try_scale_slice<F: Float>(data: &mut [Complex<F>], scale: F) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let d = core::slice::from_raw_parts_mut(
                data.as_mut_ptr().cast::<Complex<f64>>(),
                data.len(),
            );

            call_backend_aos_f64!(scale_slice(d, scale.to_f64()));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let d = core::slice::from_raw_parts_mut(
                data.as_mut_ptr().cast::<Complex<f32>>(),
                data.len(),
            );

            call_backend_aos_f32!(scale_slice(d, scale.to_f64() as f32));
        }
        return true;
    }

    false
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn try_vertical_four_step_aos_in_place<F: Float>(
    buf: &mut [Complex<F>],
    scr_re: &mut [MaybeUninit<F>],
    scr_im: &mut [MaybeUninit<F>],
    n1: usize,
    n2: usize,
    s_stride: usize,
    tw1: &[Complex<F>],
    tw2: &[Complex<F>],
    tw_inter_re: &[F],
    tw_inter_im: &[F],
    inverse: bool,
    scale: Option<F>,
) -> bool {
    if !simd_available() {
        return false;
    }

    assert!(buf.len() >= n1 * n2);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`; Pass A reads `buf` into scratch before Pass B writes `buf`.
        unsafe {
            let bp = buf.as_mut_ptr().cast::<Complex<f64>>();
            let sr = core::slice::from_raw_parts_mut(
                scr_re.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                scr_re.len(),
            );
            let si = core::slice::from_raw_parts_mut(
                scr_im.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                scr_im.len(),
            );
            let t1 = core::slice::from_raw_parts(tw1.as_ptr().cast::<Complex<f64>>(), tw1.len());
            let t2 = core::slice::from_raw_parts(tw2.as_ptr().cast::<Complex<f64>>(), tw2.len());
            let tir =
                core::slice::from_raw_parts(tw_inter_re.as_ptr().cast::<f64>(), tw_inter_re.len());
            let tii =
                core::slice::from_raw_parts(tw_inter_im.as_ptr().cast::<f64>(), tw_inter_im.len());

            #[cfg(target_arch = "aarch64")]
            if n1 == 16 && n2 == 16 {
                crate::kernels::codelets::neon_codelets::v4s_aos_16x16_f64(
                    bp,
                    bp,
                    sr,
                    si,
                    s_stride,
                    tir,
                    tii,
                    inverse,
                    scale.map(Float::to_f64),
                );
                return true;
            }

            #[cfg(target_arch = "aarch64")]
            if n1 == 32 && n2 == 32 {
                crate::kernels::codelets::neon_codelets::v4s_aos_32x32_f64(
                    bp,
                    bp,
                    sr,
                    si,
                    s_stride,
                    tir,
                    tii,
                    inverse,
                    scale.map(Float::to_f64),
                );
                return true;
            }

            #[cfg(target_arch = "aarch64")]
            if n1 == 64 && n2 == 64 {
                crate::kernels::codelets::neon_codelets::v4s_aos_64x64_f64(
                    bp,
                    bp,
                    sr,
                    si,
                    s_stride,
                    t1,
                    tir,
                    tii,
                    inverse,
                    scale.map(Float::to_f64),
                );
                return true;
            }

            call_backend_f64!(vertical_four_step_aos(
                bp,
                bp,
                sr,
                si,
                n1,
                n2,
                s_stride,
                t1,
                t2,
                tir,
                tii,
                inverse,
                scale.map(Float::to_f64),
            ));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`; Pass A reads `buf` into scratch before Pass B writes `buf`.
        unsafe {
            let bp = buf.as_mut_ptr().cast::<Complex<f32>>();
            let sr = core::slice::from_raw_parts_mut(
                scr_re.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                scr_re.len(),
            );
            let si = core::slice::from_raw_parts_mut(
                scr_im.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                scr_im.len(),
            );
            let t1 = core::slice::from_raw_parts(tw1.as_ptr().cast::<Complex<f32>>(), tw1.len());
            let t2 = core::slice::from_raw_parts(tw2.as_ptr().cast::<Complex<f32>>(), tw2.len());
            let tir =
                core::slice::from_raw_parts(tw_inter_re.as_ptr().cast::<f32>(), tw_inter_re.len());
            let tii =
                core::slice::from_raw_parts(tw_inter_im.as_ptr().cast::<f32>(), tw_inter_im.len());

            #[cfg(target_arch = "aarch64")]
            if n1 == 16 && n2 == 16 {
                crate::kernels::codelets::neon_codelets::v4s_aos_16x16_f32(
                    bp,
                    bp,
                    sr,
                    si,
                    s_stride,
                    tir,
                    tii,
                    inverse,
                    scale.map(|v| v.to_f64() as f32),
                );
                return true;
            }

            call_backend_f32!(vertical_four_step_aos(
                bp,
                bp,
                sr,
                si,
                n1,
                n2,
                s_stride,
                t1,
                t2,
                tir,
                tii,
                inverse,
                scale.map(|v| v.to_f64() as f32),
            ));
        }
        return true;
    }

    false
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn try_vertical_four_step_aos_out_of_place<F: Float>(
    input: &[Complex<F>],
    output: &mut [Complex<F>],
    scr_re: &mut [MaybeUninit<F>],
    scr_im: &mut [MaybeUninit<F>],
    n1: usize,
    n2: usize,
    s_stride: usize,
    tw1: &[Complex<F>],
    tw2: &[Complex<F>],
    tw_inter_re: &[F],
    tw_inter_im: &[F],
    inverse: bool,
    scale: Option<F>,
) -> bool {
    if !simd_available() {
        return false;
    }

    assert!(input.len() >= n1 * n2 && output.len() >= n1 * n2);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let ip = input.as_ptr().cast::<Complex<f64>>();
            let op = output.as_mut_ptr().cast::<Complex<f64>>();
            let sr = core::slice::from_raw_parts_mut(
                scr_re.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                scr_re.len(),
            );
            let si = core::slice::from_raw_parts_mut(
                scr_im.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                scr_im.len(),
            );
            let t1 = core::slice::from_raw_parts(tw1.as_ptr().cast::<Complex<f64>>(), tw1.len());
            let t2 = core::slice::from_raw_parts(tw2.as_ptr().cast::<Complex<f64>>(), tw2.len());
            let tir =
                core::slice::from_raw_parts(tw_inter_re.as_ptr().cast::<f64>(), tw_inter_re.len());
            let tii =
                core::slice::from_raw_parts(tw_inter_im.as_ptr().cast::<f64>(), tw_inter_im.len());

            #[cfg(target_arch = "aarch64")]
            if n1 == 16 && n2 == 16 {
                crate::kernels::codelets::neon_codelets::v4s_aos_16x16_f64(
                    ip,
                    op,
                    sr,
                    si,
                    s_stride,
                    tir,
                    tii,
                    inverse,
                    scale.map(Float::to_f64),
                );
                return true;
            }

            #[cfg(target_arch = "aarch64")]
            if n1 == 32 && n2 == 32 {
                crate::kernels::codelets::neon_codelets::v4s_aos_32x32_f64(
                    ip,
                    op,
                    sr,
                    si,
                    s_stride,
                    tir,
                    tii,
                    inverse,
                    scale.map(Float::to_f64),
                );
                return true;
            }

            #[cfg(target_arch = "aarch64")]
            if n1 == 64 && n2 == 64 {
                crate::kernels::codelets::neon_codelets::v4s_aos_64x64_f64(
                    ip,
                    op,
                    sr,
                    si,
                    s_stride,
                    t1,
                    tir,
                    tii,
                    inverse,
                    scale.map(Float::to_f64),
                );
                return true;
            }

            call_backend_f64!(vertical_four_step_aos(
                ip,
                op,
                sr,
                si,
                n1,
                n2,
                s_stride,
                t1,
                t2,
                tir,
                tii,
                inverse,
                scale.map(Float::to_f64),
            ));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let ip = input.as_ptr().cast::<Complex<f32>>();
            let op = output.as_mut_ptr().cast::<Complex<f32>>();
            let sr = core::slice::from_raw_parts_mut(
                scr_re.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                scr_re.len(),
            );
            let si = core::slice::from_raw_parts_mut(
                scr_im.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                scr_im.len(),
            );
            let t1 = core::slice::from_raw_parts(tw1.as_ptr().cast::<Complex<f32>>(), tw1.len());
            let t2 = core::slice::from_raw_parts(tw2.as_ptr().cast::<Complex<f32>>(), tw2.len());
            let tir =
                core::slice::from_raw_parts(tw_inter_re.as_ptr().cast::<f32>(), tw_inter_re.len());
            let tii =
                core::slice::from_raw_parts(tw_inter_im.as_ptr().cast::<f32>(), tw_inter_im.len());

            #[cfg(target_arch = "aarch64")]
            if n1 == 16 && n2 == 16 {
                crate::kernels::codelets::neon_codelets::v4s_aos_16x16_f32(
                    ip,
                    op,
                    sr,
                    si,
                    s_stride,
                    tir,
                    tii,
                    inverse,
                    scale.map(|v| v.to_f64() as f32),
                );
                return true;
            }

            call_backend_f32!(vertical_four_step_aos(
                ip,
                op,
                sr,
                si,
                n1,
                n2,
                s_stride,
                t1,
                t2,
                tir,
                tii,
                inverse,
                scale.map(|v| v.to_f64() as f32),
            ));
        }
        return true;
    }

    false
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn try_vertical_four_step_split_in_place<F: Float>(
    re: &mut [F],
    im: &mut [F],
    scr_re: &mut [MaybeUninit<F>],
    scr_im: &mut [MaybeUninit<F>],
    n1: usize,
    n2: usize,
    s_stride: usize,
    tw1: &[Complex<F>],
    tw2: &[Complex<F>],
    tw_inter_re: &[F],
    tw_inter_im: &[F],
    inverse: bool,
    scale: Option<F>,
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), re.len());
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), im.len());
            let sr = core::slice::from_raw_parts_mut(
                scr_re.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                scr_re.len(),
            );
            let si = core::slice::from_raw_parts_mut(
                scr_im.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                scr_im.len(),
            );
            let t1 = core::slice::from_raw_parts(tw1.as_ptr().cast::<Complex<f64>>(), tw1.len());
            let t2 = core::slice::from_raw_parts(tw2.as_ptr().cast::<Complex<f64>>(), tw2.len());
            let tir =
                core::slice::from_raw_parts(tw_inter_re.as_ptr().cast::<f64>(), tw_inter_re.len());
            let tii =
                core::slice::from_raw_parts(tw_inter_im.as_ptr().cast::<f64>(), tw_inter_im.len());

            #[cfg(target_arch = "aarch64")]
            if n1 == 16 && n2 == 16 {
                crate::kernels::codelets::neon_codelets::v4s_split_16x16_f64(
                    r,
                    i,
                    sr,
                    si,
                    s_stride,
                    tir,
                    tii,
                    inverse,
                    scale.map(Float::to_f64),
                );
                return true;
            }

            #[cfg(target_arch = "aarch64")]
            if n1 == 32 && n2 == 32 {
                crate::kernels::codelets::neon_codelets::v4s_split_32x32_f64(
                    r,
                    i,
                    sr,
                    si,
                    s_stride,
                    tir,
                    tii,
                    inverse,
                    scale.map(Float::to_f64),
                );
                return true;
            }

            #[cfg(target_arch = "aarch64")]
            if n1 == 64 && n2 == 64 {
                crate::kernels::codelets::neon_codelets::v4s_split_64x64_f64(
                    r,
                    i,
                    sr,
                    si,
                    s_stride,
                    t1,
                    tir,
                    tii,
                    inverse,
                    scale.map(Float::to_f64),
                );
                return true;
            }

            call_backend_f64!(vertical_four_step_split(
                r,
                i,
                sr,
                si,
                n1,
                n2,
                s_stride,
                t1,
                t2,
                tir,
                tii,
                inverse,
                scale.map(Float::to_f64),
            ));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), re.len());
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), im.len());
            let sr = core::slice::from_raw_parts_mut(
                scr_re.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                scr_re.len(),
            );
            let si = core::slice::from_raw_parts_mut(
                scr_im.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                scr_im.len(),
            );
            let t1 = core::slice::from_raw_parts(tw1.as_ptr().cast::<Complex<f32>>(), tw1.len());
            let t2 = core::slice::from_raw_parts(tw2.as_ptr().cast::<Complex<f32>>(), tw2.len());
            let tir =
                core::slice::from_raw_parts(tw_inter_re.as_ptr().cast::<f32>(), tw_inter_re.len());
            let tii =
                core::slice::from_raw_parts(tw_inter_im.as_ptr().cast::<f32>(), tw_inter_im.len());

            #[cfg(target_arch = "aarch64")]
            if n1 == 16 && n2 == 16 {
                crate::kernels::codelets::neon_codelets::v4s_split_16x16_f32(
                    r,
                    i,
                    sr,
                    si,
                    s_stride,
                    tir,
                    tii,
                    inverse,
                    scale.map(|v| v.to_f64() as f32),
                );
                return true;
            }

            call_backend_f32!(vertical_four_step_split(
                r,
                i,
                sr,
                si,
                n1,
                n2,
                s_stride,
                t1,
                t2,
                tir,
                tii,
                inverse,
                scale.map(|v| v.to_f64() as f32),
            ));
        }
        return true;
    }

    false
}

#[inline]
pub(crate) fn try_eval_es_weights<F: Float>(
    s0: f64,
    inv_half_w: f64,
    beta: f64,
    w: usize,
    out: &mut [F; 24],
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let out_f64 = &mut *out.as_mut_ptr().cast::<[f64; 24]>();
            call_backend_f64!(eval_es_weights(s0, inv_half_w, beta, w, out_f64));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let out_f32 = &mut *out.as_mut_ptr().cast::<[f32; 24]>();
            call_backend_f32!(eval_es_weights(
                s0 as f32,
                inv_half_w as f32,
                beta as f32,
                w,
                out_f32,
            ));
        }
        return true;
    }

    false
}

#[inline]
pub(crate) fn try_eval_es_poly_weights<F: Float>(
    x_loc: f64,
    coeffs: &[F],
    degree: usize,
    stride: usize,
    w: usize,
    out: &mut [F; 24],
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let cp = core::slice::from_raw_parts(coeffs.as_ptr().cast::<f64>(), coeffs.len());
            let out_f64 = &mut *out.as_mut_ptr().cast::<[f64; 24]>();
            call_backend_f64!(eval_es_poly_weights(x_loc, cp, degree, stride, w, out_f64));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let cp = core::slice::from_raw_parts(coeffs.as_ptr().cast::<f32>(), coeffs.len());
            let out_f32 = &mut *out.as_mut_ptr().cast::<[f32; 24]>();
            call_backend_f32!(eval_es_poly_weights(
                x_loc as f32,
                cp,
                degree,
                stride,
                w,
                out_f32
            ));
        }
        return true;
    }

    false
}

#[inline]
pub(crate) fn try_spread_complex_row<F: Float>(
    dst: &mut [Complex<F>],
    c: Complex<F>,
    weights: &[F],
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let d =
                core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<Complex<f64>>(), dst.len());
            let w = core::slice::from_raw_parts(weights.as_ptr().cast::<f64>(), weights.len());
            let c64 = *(&raw const c).cast::<Complex<f64>>();

            call_backend_f64!(spread_complex_row(d, c64, w));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let d =
                core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<Complex<f32>>(), dst.len());
            let w = core::slice::from_raw_parts(weights.as_ptr().cast::<f32>(), weights.len());
            let c32 = *(&raw const c).cast::<Complex<f32>>();

            call_backend_f32!(spread_complex_row(d, c32, w));
        }
        return true;
    }

    false
}

#[inline]
pub(crate) fn try_interp_complex_row<F: Float>(
    src: &[Complex<F>],
    weights: &[F],
) -> Option<Complex<F>> {
    if !simd_available() {
        return None;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        let z = unsafe {
            let s = core::slice::from_raw_parts(src.as_ptr().cast::<Complex<f64>>(), src.len());
            let w = core::slice::from_raw_parts(weights.as_ptr().cast::<f64>(), weights.len());

            call_backend_f64!(interp_complex_row(s, w))
        };

        // SAFETY: `TypeId` proves `Complex<f64>` has identical type and layout to `Complex<F>`.
        return Some(unsafe { *(&raw const z).cast::<Complex<F>>() });
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        let z = unsafe {
            let s = core::slice::from_raw_parts(src.as_ptr().cast::<Complex<f32>>(), src.len());
            let w = core::slice::from_raw_parts(weights.as_ptr().cast::<f32>(), weights.len());

            call_backend_f32!(interp_complex_row(s, w))
        };

        // SAFETY: `TypeId` proves `Complex<f32>` has identical type and layout to `Complex<F>`.
        return Some(unsafe { *(&raw const z).cast::<Complex<F>>() });
    }

    None
}

#[cfg(test)]
mod tests;
