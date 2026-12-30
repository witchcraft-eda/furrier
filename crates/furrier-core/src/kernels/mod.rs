//! Butterfly stage dispatch (portable baseline + unified NEON / AVX2 / WASM SIMD kernels).

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod avx512_aos;
pub(crate) mod codelets;
pub(crate) mod generated;
pub(crate) mod portable;
pub(crate) mod sme2;
pub(crate) mod split;

#[cfg(all(
    feature = "simd",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128"),
    )
))]
pub(crate) mod simd;

use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::{Elementary, Float};

/// Maximum padded buffer length for SIMD Exponential-of-Semicircle kernel weight evaluation
/// (divisible by 2, 4, and 8 and strictly greater than the maximum kernel width 20).
pub(crate) const MAX_ES_WIDTH: usize = 24;

/// Stride per polynomial degree for SIMD Horner ES kernel tables (divisible by 2, 4, 8, and 16).
pub(crate) const ES_POLY_STRIDE: usize = 32;

/// View an initialized `Copy` slice as `&mut [MaybeUninit<T>]`.
///
/// # Safety
/// The caller must never write uninitialized bytes into the returned slice.
#[inline]
pub(crate) unsafe fn as_uninit_slice_mut<T: Copy>(slice: &mut [T]) -> &mut [MaybeUninit<T>] {
    // SAFETY: `MaybeUninit<T>` has identical size and alignment to `T`.
    unsafe {
        core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<MaybeUninit<T>>(), slice.len())
    }
}

/// Convert a fully-initialized `&mut [MaybeUninit<T>]` into `&mut [T]`.
///
/// # Safety
/// Every element of `slice` must have been initialized before calling this function.
#[inline]
pub(crate) unsafe fn assume_init_slice_mut<T>(slice: &mut [MaybeUninit<T>]) -> &mut [T] {
    // SAFETY: caller guarantees every element is initialized and layout matches `T`.
    unsafe { core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<T>(), slice.len()) }
}

macro_rules! forward_stage_dispatch {
    ($fn_name:ident, $try_simd:ident) => {
        #[inline]
        pub(crate) fn $fn_name<F: Float>(
            src: &[Complex<F>],
            dst: &mut [MaybeUninit<Complex<F>>],
            m: usize,
            q: usize,
            twiddles: &[Complex<F>],
            inverse: bool,
        ) {
            #[cfg(all(
                feature = "simd",
                any(
                    target_arch = "aarch64",
                    target_arch = "x86_64",
                    all(target_arch = "wasm32", target_feature = "simd128"),
                )
            ))]
            {
                if simd::$try_simd(src, dst, m, q, twiddles, inverse) {
                    return;
                }
            }

            portable::$fn_name(src, dst, m, q, twiddles, inverse);
        }
    };
}

forward_stage_dispatch!(stage_radix2, try_stage_radix2);
forward_stage_dispatch!(stage_radix3, try_stage_radix3);
forward_stage_dispatch!(stage_radix4, try_stage_radix4);
forward_stage_dispatch!(stage_radix5, try_stage_radix5);
forward_stage_dispatch!(stage_radix7, try_stage_radix7);
forward_stage_dispatch!(stage_radix8, try_stage_radix8);
forward_stage_dispatch!(stage_radix16, try_stage_radix16);

#[doc(hidden)]
#[inline]
pub fn dif_split_radix4<F: Float>(
    src: &[Complex<F>],
    dst: &mut [MaybeUninit<Complex<F>>],
    m: usize,
    stride: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd::try_dif_split_radix4(src, dst, m, stride, twiddles, inverse) {
            return;
        }
    }

    portable::dif_split_radix4(src, dst, m, stride, twiddles, inverse);
}

#[doc(hidden)]
#[inline]
pub fn dif_split_radix8<F: Float>(
    src: &[Complex<F>],
    dst: &mut [MaybeUninit<Complex<F>>],
    m: usize,
    stride: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd::try_dif_split_radix8(src, dst, m, stride, twiddles, inverse) {
            return;
        }
    }

    portable::dif_split_radix8(src, dst, m, stride, twiddles, inverse);
}

#[inline]
pub(crate) fn rfft_unpack_even_in_place<F: Float>(
    data: &mut [Complex<F>],
    twiddles_fwd: &[Complex<F>],
) {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd::try_rfft_unpack_even_in_place(data, twiddles_fwd) {
            return;
        }
    }

    portable::rfft_unpack_even_in_place(data, twiddles_fwd);
}

/// Fused `DifSplit` radix-interleave transpose + even-length RFFT unpack directly from
/// padded `DifSplit` scratch into `output[0..=radix * m]`.
///
/// # Safety
/// `src[p * stride + q]` must be initialized for all `p in 0..radix`, `q in 0..m`.
#[inline]
pub(crate) unsafe fn try_dif_split_interleave_rfft_unpack<F: Float>(
    src: &[MaybeUninit<Complex<F>>],
    stride: usize,
    radix: usize,
    m: usize,
    twiddles_fwd: &[Complex<F>],
    output: &mut [Complex<F>],
) -> bool {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        // SAFETY: caller guarantees `src[0..radix, 0..m]` is initialized.
        unsafe {
            codelets::neon_codelets::try_dif_split_interleave_rfft_unpack(
                src,
                stride,
                radix,
                m,
                twiddles_fwd,
                output,
            )
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        // SAFETY: caller guarantees `src[0..radix, 0..m]` is initialized.
        unsafe {
            avx512_aos::try_dif_split_interleave_rfft_unpack(
                src,
                stride,
                radix,
                m,
                twiddles_fwd,
                output,
            )
        }
    }

    #[cfg(not(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64"))))]
    {
        let _ = (src, stride, radix, m, twiddles_fwd, output);
        false
    }
}

#[inline]
pub(crate) fn rfft_pack_even<'a, F: Float>(
    spectrum: &[Complex<F>],
    twiddles_fwd: &[Complex<F>],
    buf: &'a mut [MaybeUninit<Complex<F>>],
    scale: Option<F>,
) -> &'a mut [Complex<F>] {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd::try_rfft_pack_even(spectrum, twiddles_fwd, buf, scale) {
            // SAFETY: `rfft_pack_even` initializes every element `0..buf.len()`.
            return unsafe { assume_init_slice_mut(buf) };
        }
    }

    portable::rfft_pack_even(spectrum, twiddles_fwd, buf, scale);

    // SAFETY: `rfft_pack_even` initializes every element `0..buf.len()`.
    unsafe { assume_init_slice_mut(buf) }
}

/// Multiply `data[i]` by `twiddles[i]` (conjugated when `inverse` is `true`) using SIMD when available.
#[inline]
pub fn cmul_slice_dir<F: Float>(data: &mut [Complex<F>], twiddles: &[Complex<F>], inverse: bool) {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd::try_cmul_slice_dir(data, twiddles, inverse) {
            return;
        }
    }

    portable::cmul_slice_dir(data, twiddles, inverse);
}

/// Scale every element of `data` by `scale` using SIMD when available.
#[inline]
pub fn scale_slice<F: Float>(data: &mut [Complex<F>], scale: F) {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd::try_scale_slice(data, scale) {
            return;
        }
    }

    portable::scale_slice(data, scale);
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
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        simd::try_vertical_four_step_aos_in_place(
            buf,
            scr_re,
            scr_im,
            n1,
            n2,
            s_stride,
            tw1,
            tw2,
            tw_inter_re,
            tw_inter_im,
            inverse,
            scale,
        )
    }

    #[cfg(not(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    )))]
    {
        let _ = (
            buf,
            scr_re,
            scr_im,
            n1,
            n2,
            s_stride,
            tw1,
            tw2,
            tw_inter_re,
            tw_inter_im,
            inverse,
            scale,
        );
        false
    }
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
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        simd::try_vertical_four_step_aos_out_of_place(
            input,
            output,
            scr_re,
            scr_im,
            n1,
            n2,
            s_stride,
            tw1,
            tw2,
            tw_inter_re,
            tw_inter_im,
            inverse,
            scale,
        )
    }

    #[cfg(not(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    )))]
    {
        let _ = (
            input,
            output,
            scr_re,
            scr_im,
            n1,
            n2,
            s_stride,
            tw1,
            tw2,
            tw_inter_re,
            tw_inter_im,
            inverse,
            scale,
        );
        false
    }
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
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        simd::try_vertical_four_step_split_in_place(
            re,
            im,
            scr_re,
            scr_im,
            n1,
            n2,
            s_stride,
            tw1,
            tw2,
            tw_inter_re,
            tw_inter_im,
            inverse,
            scale,
        )
    }

    #[cfg(not(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    )))]
    {
        let _ = (
            re,
            im,
            scr_re,
            scr_im,
            n1,
            n2,
            s_stride,
            tw1,
            tw2,
            tw_inter_re,
            tw_inter_im,
            inverse,
            scale,
        );
        false
    }
}

/// Evaluate `w <= MAX_ES_WIDTH` Exponential-of-Semicircle kernel weights into `out[..w]`.
#[inline]
pub(crate) fn eval_es_weights<F: Float>(
    s0: f64,
    inv_half_w: f64,
    beta: f64,
    w: usize,
    out: &mut [F; MAX_ES_WIDTH],
) {
    debug_assert!(w <= MAX_ES_WIDTH);

    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd::try_eval_es_weights(s0, inv_half_w, beta, w, out) {
            return;
        }
    }

    for (m, slot) in out[..w].iter_mut().enumerate() {
        let z = (s0 + (m as f64)) * inv_half_w;
        let one_minus_z2 = 1.0 - z * z;
        let val = if one_minus_z2 > 0.0 {
            Elementary::exp(beta * (Elementary::sqrt(one_minus_z2) - 1.0))
        } else {
            0.0
        };
        *slot = F::from_f64(val);
    }
}

/// Evaluate `w` ES kernel weights at local cell coordinate `x_loc ∈ [-1, 1]` using precomputed
/// degree-major Horner polynomial coefficients `coeffs` (stride `stride >= w`, length `(degree + 1) * stride`).
#[inline]
pub(crate) fn eval_es_poly_weights<F: Float>(
    x_loc: f64,
    coeffs: &[F],
    degree: usize,
    stride: usize,
    w: usize,
    out: &mut [F; MAX_ES_WIDTH],
) {
    debug_assert!(w <= MAX_ES_WIDTH);
    debug_assert!(coeffs.len() >= (degree + 1) * stride);

    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd::try_eval_es_poly_weights(x_loc, coeffs, degree, stride, w, out) {
            return;
        }
    }

    let x = F::from_f64(x_loc);

    for (m, slot) in out[..w].iter_mut().enumerate() {
        let mut acc = coeffs[degree * stride + m];

        for d in (0..degree).rev() {
            acc = x.mul_add(acc, coeffs[d * stride + m]);
        }

        *slot = acc;
    }
}

/// Accumulate `dst[i] += c * weights[i]` across a contiguous slice using SIMD when available.
#[inline]
pub(crate) fn spread_complex_row<F: Float>(dst: &mut [Complex<F>], c: Complex<F>, weights: &[F]) {
    debug_assert_eq!(dst.len(), weights.len());

    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd::try_spread_complex_row(dst, c, weights) {
            return;
        }
    }

    for (slot, &w) in dst.iter_mut().zip(weights.iter()) {
        slot.re += c.re * w;
        slot.im += c.im * w;
    }
}

/// Compute `sum_i src[i] * weights[i]` across a contiguous slice using SIMD when available.
#[inline]
pub(crate) fn interp_complex_row<F: Float>(src: &[Complex<F>], weights: &[F]) -> Complex<F> {
    debug_assert_eq!(src.len(), weights.len());

    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if let Some(val) = simd::try_interp_complex_row(src, weights) {
            return val;
        }
    }

    let mut acc_re = F::ZERO;
    let mut acc_im = F::ZERO;

    for (&val, &w) in src.iter().zip(weights.iter()) {
        acc_re += val.re * w;
        acc_im += val.im * w;
    }

    Complex::new(acc_re, acc_im)
}

#[cfg(test)]
mod miri_audit {
    use alloc::vec;
    use alloc::vec::Vec;

    use broomstick_complex::{Complex32, Complex64};
    use dyn_stack::{MemBuffer, MemStack, StackReq};

    use super::{as_uninit_slice_mut, assume_init_slice_mut};
    use crate::{
        CztPlan, DctNorm, DctPlan, DctType, Direction, DstPlan, DstType, FftError, FftPlan,
        FftPlan2D, FftPlan3D, FftPlanNd, NufftOptions, NufftPlan1D, NufftPlan2D, RfftPlan,
    };

    #[test]
    fn miri_strict_provenance_unsafe_helpers_and_edge_lengths() {
        // 1. `as_uninit_slice_mut` / `assume_init_slice_mut` on empty, singleton, and odd-offset slices.
        let mut empty: [u64; 0] = [];
        // SAFETY: no uninitialized bytes are written into the empty view.
        let empty_u = unsafe { as_uninit_slice_mut(&mut empty) };
        // SAFETY: empty slice is vacuously initialized.
        let empty_back = unsafe { assume_init_slice_mut(empty_u) };
        assert!(empty_back.is_empty());

        let mut arr = [10u64, 20, 30, 40, 50];
        // SAFETY: every element is overwritten with initialized values.
        let sub_u = unsafe { as_uninit_slice_mut(&mut arr[1..4]) };
        for (i, slot) in sub_u.iter_mut().enumerate() {
            slot.write((i as u64) + 100);
        }
        // SAFETY: all 3 elements were written above.
        let sub_back = unsafe { assume_init_slice_mut(sub_u) };
        assert_eq!(sub_back, &[100, 101, 102]);
        assert_eq!(arr, [10, 100, 101, 102, 50]);

        // 2. FftPlan AoS & Split-Complex SoA across edge lengths (1, 2, 3, 5, 7, 11, 16, 17, 48, 64, 127)
        //    plus `ZeroLength`, `LengthMismatch`, and `ScratchTooSmall` early-error paths.
        assert_eq!(FftPlan::<f64>::new(0).unwrap_err(), FftError::ZeroLength);

        for &n in &[1usize, 2, 3, 5, 7, 11, 16, 17, 48, 64, 127] {
            let plan = FftPlan::<f64>::new(n).unwrap();

            // Verify `ScratchTooSmall` returns cleanly without UB when scratch is undersized.
            if plan.scratch_req().size_bytes() > 0 {
                let mut tiny = MemBuffer::new(StackReq::EMPTY);
                let mut buf = vec![Complex64::ONE; n];
                assert!(matches!(
                    plan.forward_with_stack(&mut buf, MemStack::new(&mut tiny)),
                    Err(FftError::ScratchTooSmall { .. })
                ));
            }

            let input: Vec<Complex64> = (0..n)
                .map(|i| Complex64::new((i as f64) * 0.25 - 1.0, -(i as f64) * 0.125))
                .collect();

            let mut aos = input.clone();
            plan.forward_in_place(&mut aos).unwrap();

            let mut re: Vec<f64> = input.iter().map(|z| z.re).collect();
            let mut im: Vec<f64> = input.iter().map(|z| z.im).collect();
            plan.forward_split_in_place(&mut re, &mut im).unwrap();

            for i in 0..n {
                assert!((aos[i].re - re[i]).abs() < 1e-11);
                assert!((aos[i].im - im[i]).abs() < 1e-11);
            }

            plan.inverse_normalized_in_place(&mut aos).unwrap();
            for i in 0..n {
                assert!((aos[i] - input[i]).norm() < 1e-11);
            }
        }

        // Also test f32 AoS + SoA on unaligned sub-slice offsets (`&mut buf[1..]`).
        let plan32 = FftPlan::<f32>::new(16).unwrap();
        let mut padded_aos = [Complex32::new(0.5, -0.25); 18];
        plan32.forward_in_place(&mut padded_aos[1..17]).unwrap();

        let mut padded_re = [0.5_f32; 18];
        let mut padded_im = [-0.25_f32; 18];
        plan32
            .forward_split_in_place(&mut padded_re[1..17], &mut padded_im[1..17])
            .unwrap();
        assert!((padded_aos[1].re - padded_re[1]).abs() < 1e-5);

        // 3. RfftPlan on odd-offset sub-slices (`as_complex_slice` / `as_complex_slice_mut` alignment!)
        for &n in &[1usize, 2, 3, 4, 7, 16, 17, 32] {
            let rplan = RfftPlan::<f64>::new(n).unwrap();
            let mut raw = vec![0.0_f64; n + 3];
            for i in 0..n {
                raw[i + 1] = ((i as f64) * 0.37).sin();
            }

            let spec = rplan.forward(&raw[1..1 + n]).unwrap();
            let mut out_pad = vec![0.0_f64; n + 3];
            let mut mem = MemBuffer::new(rplan.inverse_scratch_req());
            rplan
                .inverse_normalized_with_stack(
                    &spec,
                    &mut out_pad[1..1 + n],
                    MemStack::new(&mut mem),
                )
                .unwrap();

            for i in 0..n {
                assert!((out_pad[i + 1] - raw[i + 1]).abs() < 1e-11);
            }
        }

        // 4. 2D / 3D / ND plans (including 1x7, 7x1, 5x7, 8x8), DCT/DST I-IV, CZT, and NUFFT 1D/2D.
        for &(r, c) in &[(1usize, 1usize), (1, 7), (7, 1), (5, 7), (8, 8)] {
            let p2 = FftPlan2D::<f64>::new(r, c).unwrap();
            let mut buf: Vec<Complex64> = (0..r * c)
                .map(|i| Complex64::new(i as f64, -(i as f64) * 0.5))
                .collect();
            let orig = buf.clone();
            p2.forward_in_place(&mut buf).unwrap();
            p2.inverse_normalized_in_place(&mut buf).unwrap();
            for (a, b) in buf.iter().zip(&orig) {
                assert!((*a - *b).norm() < 1e-11);
            }
        }

        let p3 = FftPlan3D::<f64>::new(2, 3, 4).unwrap();
        let mut b3 = vec![Complex64::new(1.0, -0.5); 24];
        p3.forward_in_place(&mut b3).unwrap();
        p3.inverse_normalized_in_place(&mut b3).unwrap();
        assert!((b3[0] - Complex64::new(1.0, -0.5)).norm() < 1e-11);

        let pnd = FftPlanNd::<f64>::new(&[2, 3, 2]).unwrap();
        let mut bnd = vec![Complex64::new(-0.5, 0.75); 12];
        pnd.forward_in_place(&mut bnd).unwrap();
        pnd.inverse_normalized_in_place(&mut bnd).unwrap();
        assert!((bnd[0] - Complex64::new(-0.5, 0.75)).norm() < 1e-11);

        let x_real = [1.0_f64, -0.5, 0.25, 0.75, -1.25];
        for ty in [
            DctType::Type1,
            DctType::Type2,
            DctType::Type3,
            DctType::Type4,
        ] {
            let y = DctPlan::<f64>::new(5, ty, DctNorm::Ortho)
                .unwrap()
                .process(&x_real)
                .unwrap();
            assert_eq!(y.len(), 5);
        }
        for ty in [
            DstType::Type1,
            DstType::Type2,
            DstType::Type3,
            DstType::Type4,
        ] {
            let y = DstPlan::<f64>::new(5, ty, DctNorm::Ortho)
                .unwrap()
                .process(&x_real)
                .unwrap();
            assert_eq!(y.len(), 5);
        }

        let czt_out =
            CztPlan::<f64>::new(7, 5, Complex64::new(0.95, -0.2), Complex64::new(1.02, 0.1))
                .unwrap()
                .process(&[Complex64::ONE; 7])
                .unwrap();
        assert_eq!(czt_out.len(), 5);

        let nu1 = NufftPlan1D::<f64>::new(8, NufftOptions::new(1e-6)).unwrap();
        let f1 = nu1
            .type1(&[0.1, 1.2, -0.7], &[Complex64::ONE; 3], Direction::Forward)
            .unwrap();
        assert_eq!(f1.len(), 8);

        let nu2 = NufftPlan2D::<f64>::new(4, 4, NufftOptions::new(1e-6)).unwrap();
        let f2 = nu2
            .type1(
                &[0.1, -0.5],
                &[0.3, 1.1],
                &[Complex64::ONE; 2],
                Direction::Forward,
            )
            .unwrap();
        assert_eq!(f2.len(), 16);
    }
}
