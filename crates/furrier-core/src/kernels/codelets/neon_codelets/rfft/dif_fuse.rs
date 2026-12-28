//! Fused AArch64 NEON `DifSplit(radix=4|8)` interleave + even-length RFFT unpack kernels.
//!
//! Eliminates the full-spectrum intermediate write/read pass between `DifSplit`'s final
//! radix-interleave transpose and `rfft_unpack_even_in_place` by reading mirrored columns
//! `(q, m - 1 - q)` directly from the padded `DifSplit` scratch buffer, unpacking Hermitian
//! pairs in NEON registers, and writing directly into `output[0..=half]`.

#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::aarch64::{vcombine_f32, vld1_f32};

use super::*;

#[inline(always)]
unsafe fn unpack_2_from_ptrs_f64(
    pa: [*const f64; 2],
    pb: [*const f64; 2],
    tw_ptr: *const f64,
    out_fwd: *mut f64,
    out_bwd: *mut f64,
    half_v: float64x2_t,
) {
    unsafe {
        let a0 = vld1q_f64(pa[0]);
        let a1 = vld1q_f64(pa[1]);
        let b0 = vld1q_f64(pb[0]);
        let b1 = vld1q_f64(pb[1]);

        let ar = vtrn1q_f64(a0, a1);
        let ai = vtrn2q_f64(a0, a1);
        let br = vtrn1q_f64(b0, b1);
        let bi = vtrn2q_f64(b0, b1);

        let w = vld2q_f64(tw_ptr);
        let (kr, ki, mkr, mki) = rfft_unpack_pair_f64x2(ar, ai, br, bi, w.0, w.1, half_v);

        vst1q_f64(out_fwd, vtrn1q_f64(kr, ki));
        vst1q_f64(out_fwd.add(2), vtrn2q_f64(kr, ki));
        vst1q_f64(out_bwd, vtrn2q_f64(mkr, mki));
        vst1q_f64(out_bwd.add(2), vtrn1q_f64(mkr, mki));
    }
}

#[inline(always)]
unsafe fn load_4_ptrs_f32(p: [*const f32; 4]) -> (float32x4_t, float32x4_t) {
    unsafe {
        let lo = vcombine_f32(vld1_f32(p[0]), vld1_f32(p[1]));
        let hi = vcombine_f32(vld1_f32(p[2]), vld1_f32(p[3]));

        (vuzp1q_f32(lo, hi), vuzp2q_f32(lo, hi))
    }
}

#[inline(always)]
unsafe fn unpack_4_from_ptrs_f32(
    pa: [*const f32; 4],
    pb: [*const f32; 4],
    tw_ptr: *const f32,
    out_fwd: *mut f32,
    out_bwd: *mut f32,
    half_v: float32x4_t,
) {
    unsafe {
        let (ar, ai) = load_4_ptrs_f32(pa);
        let (br, bi) = load_4_ptrs_f32(pb);
        let w = vld2q_f32(tw_ptr);

        let (kr, ki, mkr, mki) = rfft_unpack_pair_f32x4(ar, ai, br, bi, w.0, w.1, half_v);

        vst2q_f32(out_fwd, float32x4x2_t(kr, ki));
        vst2q_f32(out_bwd, float32x4x2_t(rev_f32x4(mkr), rev_f32x4(mki)));
    }
}

#[inline(always)]
fn unpack_scalar_pair_f64(
    a: Complex<f64>,
    b: Complex<f64>,
    w: Complex<f64>,
) -> (Complex<f64>, Complex<f64>) {
    let even_re = f64::midpoint(a.re, b.re);
    let even_im = (a.im - b.im) * 0.5;
    let odd_re = f64::midpoint(a.im, b.im);
    let odd_im = (b.re - a.re) * 0.5;

    let tw_re = odd_re.mul_add(w.re, -(odd_im * w.im));
    let tw_im = odd_re.mul_add(w.im, odd_im * w.re);

    (
        Complex::new(even_re + tw_re, even_im + tw_im),
        Complex::new(even_re - tw_re, tw_im - even_im),
    )
}

#[inline(always)]
fn unpack_scalar_pair_f32(
    a: Complex<f32>,
    b: Complex<f32>,
    w: Complex<f32>,
) -> (Complex<f32>, Complex<f32>) {
    let even_re = f32::midpoint(a.re, b.re);
    let even_im = (a.im - b.im) * 0.5;
    let odd_re = f32::midpoint(a.im, b.im);
    let odd_im = (b.re - a.re) * 0.5;

    let tw_re = odd_re.mul_add(w.re, -(odd_im * w.im));
    let tw_im = odd_re.mul_add(w.im, odd_im * w.re);

    (
        Complex::new(even_re + tw_re, even_im + tw_im),
        Complex::new(even_re - tw_re, tw_im - even_im),
    )
}

/// Fused `DifSplit(radix=8)` interleave + RFFT unpack for `f64`.
///
/// # Safety
/// - `src[p * stride + q]` must be initialized for all `p in 0..8`, `q in 0..m`.
/// - `output.len() == 8 * m + 1` and `twiddles_fwd.len() >= 8 * m`.
unsafe fn dif_split_r8_rfft_unpack_f64(
    src: *const MaybeUninit<Complex<f64>>,
    stride: usize,
    m: usize,
    twiddles_fwd: &[Complex<f64>],
    output: &mut [Complex<f64>],
) {
    let half = 8 * m;
    let mid = half / 2;

    let src_f = src.cast::<f64>();
    let sf = 2 * stride;
    let tp = twiddles_fwd.as_ptr().cast::<f64>();
    let op = output.as_mut_ptr().cast::<f64>();

    // SAFETY: caller guarantees `src[0..8, 0..m]` is initialized and slice bounds match.
    unsafe {
        let z0 = (*src).assume_init();
        output[0] = Complex::new(z0.re + z0.im, 0.0);
        output[half] = Complex::new(z0.re - z0.im, 0.0);

        let mid_p = mid & 7;
        let mid_q = mid >> 3;
        let z_mid = (*src.add(mid_p * stride + mid_q)).assume_init();
        output[mid] = Complex::new(z_mid.re, -z_mid.im);

        let s0 = src_f;
        let s1 = src_f.add(sf);
        let s2 = src_f.add(2 * sf);
        let s3 = src_f.add(3 * sf);
        let s4 = src_f.add(4 * sf);
        let s5 = src_f.add(5 * sf);
        let s6 = src_f.add(6 * sf);
        let s7 = src_f.add(7 * sf);

        let half_v = vdupq_n_f64(0.5);
        let q_end = if m.is_multiple_of(2) {
            (m / 2).saturating_sub(1)
        } else {
            m / 2
        };

        for q in 0..q_end {
            let qm = m - 1 - q;
            let q2 = 2 * q;
            let qm2 = 2 * qm;
            let k_base = 8 * q + 1;
            let b_base = 8 * qm;

            unpack_2_from_ptrs_f64(
                [s1.add(q2), s2.add(q2)],
                [s7.add(qm2), s6.add(qm2)],
                tp.add(2 * k_base),
                op.add(2 * k_base),
                op.add(2 * (b_base + 6)),
                half_v,
            );
            unpack_2_from_ptrs_f64(
                [s3.add(q2), s4.add(q2)],
                [s5.add(qm2), s4.add(qm2)],
                tp.add(2 * (k_base + 2)),
                op.add(2 * (k_base + 2)),
                op.add(2 * (b_base + 4)),
                half_v,
            );
            unpack_2_from_ptrs_f64(
                [s5.add(q2), s6.add(q2)],
                [s3.add(qm2), s2.add(qm2)],
                tp.add(2 * (k_base + 4)),
                op.add(2 * (k_base + 4)),
                op.add(2 * (b_base + 2)),
                half_v,
            );
            unpack_2_from_ptrs_f64(
                [s7.add(q2), s0.add(q2 + 2)],
                [s1.add(qm2), s0.add(qm2)],
                tp.add(2 * (k_base + 6)),
                op.add(2 * (k_base + 6)),
                op.add(2 * b_base),
                half_v,
            );
        }

        for k in (8 * q_end + 1)..mid {
            let mk = half - k;
            let a = (*src.add((k & 7) * stride + (k >> 3))).assume_init();
            let b = (*src.add((mk & 7) * stride + (mk >> 3))).assume_init();
            let (out_k, out_mk) = unpack_scalar_pair_f64(a, b, twiddles_fwd[k]);
            output[k] = out_k;
            output[mk] = out_mk;
        }
    }
}

/// Fused `DifSplit(radix=4)` interleave + RFFT unpack for `f64`.
///
/// # Safety
/// - `src[p * stride + q]` must be initialized for all `p in 0..4`, `q in 0..m`.
/// - `output.len() == 4 * m + 1` and `twiddles_fwd.len() >= 4 * m`.
unsafe fn dif_split_r4_rfft_unpack_f64(
    src: *const MaybeUninit<Complex<f64>>,
    stride: usize,
    m: usize,
    twiddles_fwd: &[Complex<f64>],
    output: &mut [Complex<f64>],
) {
    let half = 4 * m;
    let mid = half / 2;

    let src_f = src.cast::<f64>();
    let sf = 2 * stride;
    let tp = twiddles_fwd.as_ptr().cast::<f64>();
    let op = output.as_mut_ptr().cast::<f64>();

    // SAFETY: caller guarantees `src[0..4, 0..m]` is initialized and slice bounds match.
    unsafe {
        let z0 = (*src).assume_init();
        output[0] = Complex::new(z0.re + z0.im, 0.0);
        output[half] = Complex::new(z0.re - z0.im, 0.0);

        let mid_p = mid & 3;
        let mid_q = mid >> 2;
        let z_mid = (*src.add(mid_p * stride + mid_q)).assume_init();
        output[mid] = Complex::new(z_mid.re, -z_mid.im);

        let s0 = src_f;
        let s1 = src_f.add(sf);
        let s2 = src_f.add(2 * sf);
        let s3 = src_f.add(3 * sf);

        let half_v = vdupq_n_f64(0.5);
        let q_end = if m.is_multiple_of(2) {
            (m / 2).saturating_sub(1)
        } else {
            m / 2
        };

        for q in 0..q_end {
            let qm = m - 1 - q;
            let q2 = 2 * q;
            let qm2 = 2 * qm;
            let k_base = 4 * q + 1;
            let b_base = 4 * qm;

            unpack_2_from_ptrs_f64(
                [s1.add(q2), s2.add(q2)],
                [s3.add(qm2), s2.add(qm2)],
                tp.add(2 * k_base),
                op.add(2 * k_base),
                op.add(2 * (b_base + 2)),
                half_v,
            );
            unpack_2_from_ptrs_f64(
                [s3.add(q2), s0.add(q2 + 2)],
                [s1.add(qm2), s0.add(qm2)],
                tp.add(2 * (k_base + 2)),
                op.add(2 * (k_base + 2)),
                op.add(2 * b_base),
                half_v,
            );
        }

        for k in (4 * q_end + 1)..mid {
            let mk = half - k;
            let a = (*src.add((k & 3) * stride + (k >> 2))).assume_init();
            let b = (*src.add((mk & 3) * stride + (mk >> 2))).assume_init();
            let (out_k, out_mk) = unpack_scalar_pair_f64(a, b, twiddles_fwd[k]);
            output[k] = out_k;
            output[mk] = out_mk;
        }
    }
}

/// Fused `DifSplit(radix=8)` interleave + RFFT unpack for `f32`.
///
/// # Safety
/// - `src[p * stride + q]` must be initialized for all `p in 0..8`, `q in 0..m`.
/// - `output.len() == 8 * m + 1` and `twiddles_fwd.len() >= 8 * m`.
unsafe fn dif_split_r8_rfft_unpack_f32(
    src: *const MaybeUninit<Complex<f32>>,
    stride: usize,
    m: usize,
    twiddles_fwd: &[Complex<f32>],
    output: &mut [Complex<f32>],
) {
    let half = 8 * m;
    let mid = half / 2;

    let src_f = src.cast::<f32>();
    let sf = 2 * stride;
    let tp = twiddles_fwd.as_ptr().cast::<f32>();
    let op = output.as_mut_ptr().cast::<f32>();

    // SAFETY: caller guarantees `src[0..8, 0..m]` is initialized and slice bounds match.
    unsafe {
        let z0 = (*src).assume_init();
        output[0] = Complex::new(z0.re + z0.im, 0.0);
        output[half] = Complex::new(z0.re - z0.im, 0.0);

        let mid_p = mid & 7;
        let mid_q = mid >> 3;
        let z_mid = (*src.add(mid_p * stride + mid_q)).assume_init();
        output[mid] = Complex::new(z_mid.re, -z_mid.im);

        let s0 = src_f;
        let s1 = src_f.add(sf);
        let s2 = src_f.add(2 * sf);
        let s3 = src_f.add(3 * sf);
        let s4 = src_f.add(4 * sf);
        let s5 = src_f.add(5 * sf);
        let s6 = src_f.add(6 * sf);
        let s7 = src_f.add(7 * sf);

        let half_v = vdupq_n_f32(0.5);
        let q_end = if m.is_multiple_of(2) {
            (m / 2).saturating_sub(1)
        } else {
            m / 2
        };

        for q in 0..q_end {
            let qm = m - 1 - q;
            let q2 = 2 * q;
            let qm2 = 2 * qm;
            let k_base = 8 * q + 1;
            let b_base = 8 * qm;

            unpack_4_from_ptrs_f32(
                [s1.add(q2), s2.add(q2), s3.add(q2), s4.add(q2)],
                [s7.add(qm2), s6.add(qm2), s5.add(qm2), s4.add(qm2)],
                tp.add(2 * k_base),
                op.add(2 * k_base),
                op.add(2 * (b_base + 4)),
                half_v,
            );
            unpack_4_from_ptrs_f32(
                [s5.add(q2), s6.add(q2), s7.add(q2), s0.add(q2 + 2)],
                [s3.add(qm2), s2.add(qm2), s1.add(qm2), s0.add(qm2)],
                tp.add(2 * (k_base + 4)),
                op.add(2 * (k_base + 4)),
                op.add(2 * b_base),
                half_v,
            );
        }

        for k in (8 * q_end + 1)..mid {
            let mk = half - k;
            let a = (*src.add((k & 7) * stride + (k >> 3))).assume_init();
            let b = (*src.add((mk & 7) * stride + (mk >> 3))).assume_init();
            let (out_k, out_mk) = unpack_scalar_pair_f32(a, b, twiddles_fwd[k]);
            output[k] = out_k;
            output[mk] = out_mk;
        }
    }
}

/// Fused `DifSplit(radix=4)` interleave + RFFT unpack for `f32`.
///
/// # Safety
/// - `src[p * stride + q]` must be initialized for all `p in 0..4`, `q in 0..m`.
/// - `output.len() == 4 * m + 1` and `twiddles_fwd.len() >= 4 * m`.
unsafe fn dif_split_r4_rfft_unpack_f32(
    src: *const MaybeUninit<Complex<f32>>,
    stride: usize,
    m: usize,
    twiddles_fwd: &[Complex<f32>],
    output: &mut [Complex<f32>],
) {
    let half = 4 * m;
    let mid = half / 2;

    let src_f = src.cast::<f32>();
    let sf = 2 * stride;
    let tp = twiddles_fwd.as_ptr().cast::<f32>();
    let op = output.as_mut_ptr().cast::<f32>();

    // SAFETY: caller guarantees `src[0..4, 0..m]` is initialized and slice bounds match.
    unsafe {
        let z0 = (*src).assume_init();
        output[0] = Complex::new(z0.re + z0.im, 0.0);
        output[half] = Complex::new(z0.re - z0.im, 0.0);

        let mid_p = mid & 3;
        let mid_q = mid >> 2;
        let z_mid = (*src.add(mid_p * stride + mid_q)).assume_init();
        output[mid] = Complex::new(z_mid.re, -z_mid.im);

        let s0 = src_f;
        let s1 = src_f.add(sf);
        let s2 = src_f.add(2 * sf);
        let s3 = src_f.add(3 * sf);

        let half_v = vdupq_n_f32(0.5);
        let q_end = if m.is_multiple_of(2) {
            (m / 2).saturating_sub(1)
        } else {
            m / 2
        };

        for q in 0..q_end {
            let qm = m - 1 - q;
            let q2 = 2 * q;
            let qm2 = 2 * qm;
            let k_base = 4 * q + 1;
            let b_base = 4 * qm;

            unpack_4_from_ptrs_f32(
                [s1.add(q2), s2.add(q2), s3.add(q2), s0.add(q2 + 2)],
                [s3.add(qm2), s2.add(qm2), s1.add(qm2), s0.add(qm2)],
                tp.add(2 * k_base),
                op.add(2 * k_base),
                op.add(2 * b_base),
                half_v,
            );
        }

        for k in (4 * q_end + 1)..mid {
            let mk = half - k;
            let a = (*src.add((k & 3) * stride + (k >> 2))).assume_init();
            let b = (*src.add((mk & 3) * stride + (mk >> 2))).assume_init();
            let (out_k, out_mk) = unpack_scalar_pair_f32(a, b, twiddles_fwd[k]);
            output[k] = out_k;
            output[mk] = out_mk;
        }
    }
}

/// Dispatch fused NEON `DifSplit` interleave + RFFT unpack for `f64` and `f32`.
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
    if (radix != 4 && radix != 8) || m < 2 {
        return false;
    }

    let half = radix * m;
    assert!(src.len() >= (radix - 1) * stride + m);
    assert!(twiddles_fwd.len() >= half && output.len() == half + 1);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`; caller guarantees initialized `src[0..radix, 0..m]`.
        unsafe {
            let sp = src.as_ptr().cast::<MaybeUninit<Complex<f64>>>();
            let tw = core::slice::from_raw_parts(
                twiddles_fwd.as_ptr().cast::<Complex<f64>>(),
                twiddles_fwd.len(),
            );
            let out = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<Complex<f64>>(),
                output.len(),
            );

            match radix {
                8 => dif_split_r8_rfft_unpack_f64(sp, stride, m, tw, out),
                4 => dif_split_r4_rfft_unpack_f64(sp, stride, m, tw, out),
                _ => unreachable!(),
            }
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`; caller guarantees initialized `src[0..radix, 0..m]`.
        unsafe {
            let sp = src.as_ptr().cast::<MaybeUninit<Complex<f32>>>();
            let tw = core::slice::from_raw_parts(
                twiddles_fwd.as_ptr().cast::<Complex<f32>>(),
                twiddles_fwd.len(),
            );
            let out = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<Complex<f32>>(),
                output.len(),
            );

            match radix {
                8 => dif_split_r8_rfft_unpack_f32(sp, stride, m, tw, out),
                4 => dif_split_r4_rfft_unpack_f32(sp, stride, m, tw, out),
                _ => unreachable!(),
            }
        }

        return true;
    }

    false
}
