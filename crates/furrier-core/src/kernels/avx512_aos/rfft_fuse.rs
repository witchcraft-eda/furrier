//! Single-pass fused AVX-512F RFFT forward unpack and `DifSplit(radix=4|8)` interleave + unpack.
//!
//! Matches NEON's fused RFFT unpack path by keeping half-length complex FFT outputs in ZMM
//! registers for small sizes (`N = 32, 64, 128, 256`) and reading mirrored columns directly from
//! `DifSplit` scratch for large sizes, eliminating the intermediate store+reload memory pass.

#![deny(unsafe_op_in_unsafe_fn)]

use core::any::TypeId;
use core::arch::x86_64::{
    __m512i, _mm_cvtsd_f64, _mm_cvtss_f32, _mm_shuffle_ps, _mm_unpackhi_pd, _mm512_castpd_ps,
    _mm512_castpd512_pd128, _mm512_castps_pd, _mm512_castps512_ps128, _mm512_loadu_pd,
    _mm512_loadu_ps, _mm512_permutex2var_pd, _mm512_permutexvar_pd, _mm512_set1_pd, _mm512_set1_ps,
    _mm512_setr_epi64, _mm512_shuffle_f64x2,
};
use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::super::simd::avx512f_available;
use super::codelets::{
    fft_16_f32_regs, fft_16_f64_regs, fft_32_f32_regs, fft_32_f64_regs, fft_64_f32_regs,
    fft_64_f64_regs, fft_128_f32_regs, fft_128_f64_regs,
};
use super::vec::{
    Avx512C32x8, Avx512C64x4, Avx512ComplexVec, transpose_4x4_c64, transpose_8x8_c32,
};
use super::{backend_aos_f32, backend_aos_f64};

/// Single-pass in-register AVX-512 `f64` RFFT unpack from `M` ZMM registers (`half = 4 * M`, `M` even)
/// straight into `output[0..=half]`.
///
/// # Safety
/// - `output.len() >= 4 * M + 1` and `twiddles_fwd.len() >= 4 * M`.
/// - Must be called only when `avx512f` is available.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn unpack_regs_f64<const M: usize>(
    z: [Avx512C64x4; M],
    twiddles_fwd: &[Complex<f64>],
    output: &mut [Complex<f64>],
) {
    const {
        assert!(M >= 2 && M.is_multiple_of(2));
    }

    let half = 4 * M;
    debug_assert!(output.len() > half && twiddles_fwd.len() >= half);

    let tp = twiddles_fwd.as_ptr();
    let op = output.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>();

    // SAFETY: `avx512f` enabled on function; slice lengths asserted above.
    unsafe {
        let z0_128 = _mm512_castpd512_pd128(z[0].0);
        let z0_re = _mm_cvtsd_f64(z0_128);
        let z0_im = _mm_cvtsd_f64(_mm_unpackhi_pd(z0_128, z0_128));
        output[0] = Complex::new(z0_re + z0_im, 0.0);
        output[half] = Complex::new(z0_re - z0_im, 0.0);

        let c = UnpackConstsF64 {
            half: Avx512C64x4(_mm512_set1_pd(0.5)),
            one: Avx512C64x4(_mm512_set1_pd(1.0)),
            sign_alt: Avx512C64x4::splat_pair(1.0, -1.0),
        };
        let shift1_idx = _mm512_setr_epi64(2, 3, 4, 5, 6, 7, 8, 9);

        for p in 0..(M / 2) {
            let k = 4 * p + 1;
            let mk_lo = 4 * (M - 1 - p);
            let a = Avx512C64x4(_mm512_permutex2var_pd(z[p].0, shift1_idx, z[p + 1].0));

            unpack_vec_pair_f64(a, z[M - 1 - p], tp.add(k), op.add(k), op.add(mk_lo), c);
        }
    }
}

/// Single-pass in-register AVX-512 `f32` RFFT unpack from `M` ZMM registers (`half = 8 * M`, `M` even)
/// straight into `output[0..=half]`.
///
/// # Safety
/// - `output.len() >= 8 * M + 1` and `twiddles_fwd.len() >= 8 * M`.
/// - Must be called only when `avx512f` is available.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn unpack_regs_f32<const M: usize>(
    z: [Avx512C32x8; M],
    twiddles_fwd: &[Complex<f32>],
    output: &mut [Complex<f32>],
) {
    const {
        assert!(M >= 2 && M.is_multiple_of(2));
    }

    let half = 8 * M;
    debug_assert!(output.len() > half && twiddles_fwd.len() >= half);

    let tp = twiddles_fwd.as_ptr();
    let op = output.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>();

    // SAFETY: `avx512f` enabled on function; slice lengths asserted above.
    unsafe {
        let z0_128 = _mm512_castps512_ps128(z[0].0);
        let z0_re = _mm_cvtss_f32(z0_128);
        let z0_im = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(z0_128, z0_128));
        output[0] = Complex::new(z0_re + z0_im, 0.0);
        output[half] = Complex::new(z0_re - z0_im, 0.0);

        let c = UnpackConstsF32 {
            half: Avx512C32x8(_mm512_set1_ps(0.5)),
            one: Avx512C32x8(_mm512_set1_ps(1.0)),
            sign_alt: Avx512C32x8::splat_pair(1.0, -1.0),
            rev_idx: _mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0),
        };
        let shift1_idx = _mm512_setr_epi64(1, 2, 3, 4, 5, 6, 7, 8);

        for p in 0..(M / 2) {
            let k = 8 * p + 1;
            let mk_lo = 8 * (M - 1 - p);
            let a = Avx512C32x8(_mm512_castpd_ps(_mm512_permutex2var_pd(
                _mm512_castps_pd(z[p].0),
                shift1_idx,
                _mm512_castps_pd(z[p + 1].0),
            )));

            unpack_vec_pair_f32(a, z[M - 1 - p], tp.add(k), op.add(k), op.add(mk_lo), c);
        }
    }
}

/// Fused single-pass 32-point `f64` RFFT (16-pt FFT + in-register unpack).
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn rfft_forward_32_f64_fused(
    src: *const Complex<f64>,
    output: &mut [Complex<f64>],
    twiddles_fwd: &[Complex<f64>],
) {
    // SAFETY: caller guarantees `src` spans 16 `Complex<f64>`, `output.len() >= 17`, `twiddles_fwd.len() >= 16`.
    unsafe {
        let z = fft_16_f64_regs(src, false);
        unpack_regs_f64::<4>(z, twiddles_fwd, output);
    }
}

/// Fused single-pass 32-point `f32` RFFT (16-pt FFT + in-register unpack).
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn rfft_forward_32_f32_fused(
    src: *const Complex<f32>,
    output: &mut [Complex<f32>],
    twiddles_fwd: &[Complex<f32>],
) {
    // SAFETY: caller guarantees `src` spans 16 `Complex<f32>`, `output.len() >= 17`, `twiddles_fwd.len() >= 16`.
    unsafe {
        let z = fft_16_f32_regs(src, false);
        unpack_regs_f32::<2>(z, twiddles_fwd, output);
    }
}

/// Fused single-pass 64-point `f64` RFFT (32-pt FFT + in-register unpack).
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn rfft_forward_64_f64_fused(
    src: *const Complex<f64>,
    output: &mut [Complex<f64>],
    tw32: &[Complex<f64>; 24],
    twiddles_fwd: &[Complex<f64>],
) {
    // SAFETY: caller guarantees `src` spans 32 `Complex<f64>`, `output.len() >= 33`, `twiddles_fwd.len() >= 32`.
    unsafe {
        let z = fft_32_f64_regs(src, tw32, false);
        unpack_regs_f64::<8>(z, twiddles_fwd, output);
    }
}

/// Fused single-pass 64-point `f32` RFFT (32-pt FFT + in-register unpack).
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn rfft_forward_64_f32_fused(
    src: *const Complex<f32>,
    output: &mut [Complex<f32>],
    tw32: &[Complex<f32>; 24],
    twiddles_fwd: &[Complex<f32>],
) {
    // SAFETY: caller guarantees `src` spans 32 `Complex<f32>`, `output.len() >= 33`, `twiddles_fwd.len() >= 32`.
    unsafe {
        let z = fft_32_f32_regs(src, tw32, false);
        unpack_regs_f32::<4>(z, twiddles_fwd, output);
    }
}

/// Fused single-pass 128-point `f64` RFFT (64-pt FFT + in-register unpack).
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn rfft_forward_128_f64_fused(
    src: *const Complex<f64>,
    output: &mut [Complex<f64>],
    tw64: &[Complex<f64>; 56],
    twiddles_fwd: &[Complex<f64>],
) {
    // SAFETY: caller guarantees `src` spans 64 `Complex<f64>`, `output.len() >= 65`, `twiddles_fwd.len() >= 64`.
    unsafe {
        let z = fft_64_f64_regs(src, tw64, false);
        unpack_regs_f64::<16>(z, twiddles_fwd, output);
    }
}

/// Fused single-pass 128-point `f32` RFFT (64-pt FFT + in-register unpack).
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn rfft_forward_128_f32_fused(
    src: *const Complex<f32>,
    output: &mut [Complex<f32>],
    tw64: &[Complex<f32>; 56],
    twiddles_fwd: &[Complex<f32>],
) {
    // SAFETY: caller guarantees `src` spans 64 `Complex<f32>`, `output.len() >= 65`, `twiddles_fwd.len() >= 64`.
    unsafe {
        let z = fft_64_f32_regs(src, tw64, false);
        unpack_regs_f32::<8>(z, twiddles_fwd, output);
    }
}

/// Fused single-pass 256-point `f64` RFFT (128-pt FFT + single-pass unpack).
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn rfft_forward_256_f64_fused(
    src: *const Complex<f64>,
    output: &mut [Complex<f64>],
    tw128: &[Complex<f64>; 112],
    twiddles_fwd: &[Complex<f64>],
) {
    // SAFETY: caller guarantees `src` spans 128 `Complex<f64>`, `output.len() >= 129`, `twiddles_fwd.len() >= 128`.
    unsafe {
        let z = fft_128_f64_regs(src, tw128, false);
        unpack_regs_f64::<32>(z, twiddles_fwd, output);
    }
}

/// Fused single-pass 256-point `f32` RFFT (128-pt FFT + in-register unpack).
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn rfft_forward_256_f32_fused(
    src: *const Complex<f32>,
    output: &mut [Complex<f32>],
    tw128: &[Complex<f32>; 112],
    twiddles_fwd: &[Complex<f32>],
) {
    // SAFETY: caller guarantees `src` spans 128 `Complex<f32>`, `output.len() >= 129`, `twiddles_fwd.len() >= 128`.
    unsafe {
        let z = fft_128_f32_regs(src, tw128, false);
        unpack_regs_f32::<16>(z, twiddles_fwd, output);
    }
}

// ============================================================================
// Single-Pass Fused AVX-512 DifSplit(radix=4|8) Interleave + RFFT Unpack
// ============================================================================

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

#[derive(Clone, Copy)]
struct UnpackConstsF64 {
    half: Avx512C64x4,
    one: Avx512C64x4,
    sign_alt: Avx512C64x4,
}

#[derive(Clone, Copy)]
struct UnpackConstsF32 {
    half: Avx512C32x8,
    one: Avx512C32x8,
    sign_alt: Avx512C32x8,
    rev_idx: __m512i,
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn unpack_vec_pair_f64(
    a: Avx512C64x4,
    b_unrev: Avx512C64x4,
    tw_ptr: *const Complex<f64>,
    out_fwd: *mut MaybeUninit<Complex<f64>>,
    out_bwd: *mut MaybeUninit<Complex<f64>>,
    c: UnpackConstsF64,
) {
    // SAFETY: caller guarantees valid pointers and `avx512f` enabled.
    unsafe {
        let b = Avx512C64x4(_mm512_shuffle_f64x2::<0x1B>(b_unrev.0, b_unrev.0));
        let w = Avx512C64x4::load(tw_ptr);
        let even = a.fmsubadd(c.one, b).mul(c.half);
        let odd = b.swap_re_im().fmsubadd(c.one, a.swap_re_im()).mul(c.half);
        let tw_odd = backend_aos_f64::cmul_c(odd, w, false);

        Avx512C64x4::store(out_fwd, even.add(tw_odd));
        Avx512C64x4::store_rev(out_bwd, even.fmaddsub(c.sign_alt, tw_odd));
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn unpack_vec_pair_f32(
    a: Avx512C32x8,
    b_unrev: Avx512C32x8,
    tw_ptr: *const Complex<f32>,
    out_fwd: *mut MaybeUninit<Complex<f32>>,
    out_bwd: *mut MaybeUninit<Complex<f32>>,
    c: UnpackConstsF32,
) {
    // SAFETY: caller guarantees valid pointers and `avx512f` enabled.
    unsafe {
        let b = Avx512C32x8(_mm512_castpd_ps(_mm512_permutexvar_pd(
            c.rev_idx,
            _mm512_castps_pd(b_unrev.0),
        )));
        let w = Avx512C32x8::load(tw_ptr);
        let even = a.fmsubadd(c.one, b).mul(c.half);
        let odd = b.swap_re_im().fmsubadd(c.one, a.swap_re_im()).mul(c.half);
        let tw_odd = backend_aos_f32::cmul_c(odd, w, false);

        Avx512C32x8::store(out_fwd, even.add(tw_odd));
        Avx512C32x8::store_rev(out_bwd, even.fmaddsub(c.sign_alt, tw_odd));
    }
}

/// Fused AVX-512 `DifSplit(radix=4)` interleave + RFFT unpack for `f64`.
#[target_feature(enable = "avx512f")]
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
    let tp = twiddles_fwd.as_ptr();
    let op = output.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>();

    // SAFETY: caller guarantees `src[0..4, 0..m]` is initialized and slice bounds match.
    unsafe {
        let z0 = (*src).assume_init();
        output[0] = Complex::new(z0.re + z0.im, 0.0);
        output[half] = Complex::new(z0.re - z0.im, 0.0);

        let z_mid = (*src.add((mid & 3) * stride + (mid >> 2))).assume_init();
        output[mid] = Complex::new(z_mid.re, -z_mid.im);

        let s0 = src_f;
        let s1 = src_f.add(sf);
        let s2 = src_f.add(2 * sf);
        let s3 = src_f.add(3 * sf);

        let c = UnpackConstsF64 {
            half: Avx512C64x4(_mm512_set1_pd(0.5)),
            one: Avx512C64x4(_mm512_set1_pd(1.0)),
            sign_alt: Avx512C64x4::splat_pair(1.0, -1.0),
        };
        let shift1_idx = _mm512_setr_epi64(2, 3, 4, 5, 6, 7, 8, 9);
        let q_limit = if m.is_multiple_of(2) {
            (m / 2).saturating_sub(1)
        } else {
            m / 2
        };

        let mut q = 0usize;
        while q + 4 <= q_limit {
            let qm_lo = m - 4 - q;
            let q2 = 2 * q;
            let qm2 = 2 * qm_lo;

            let ta = transpose_4x4_c64([
                _mm512_loadu_pd(s0.add(q2)),
                _mm512_loadu_pd(s1.add(q2)),
                _mm512_loadu_pd(s2.add(q2)),
                _mm512_loadu_pd(s3.add(q2)),
            ]);
            let tb = transpose_4x4_c64([
                _mm512_loadu_pd(s0.add(qm2)),
                _mm512_loadu_pd(s1.add(qm2)),
                _mm512_loadu_pd(s2.add(qm2)),
                _mm512_loadu_pd(s3.add(qm2)),
            ]);
            let next_z = Avx512C64x4::load_masked(
                src.add(q + 4).cast::<Complex<f64>>(),
                Avx512C64x4::tail_mask(1),
            );

            for r in 0..4usize {
                let k = 4 * (q + r) + 1;
                let mk_lo = 4 * (qm_lo + 3 - r);
                let next_reg = if r < 3 { ta[r + 1] } else { next_z.0 };
                let a = Avx512C64x4(_mm512_permutex2var_pd(ta[r], shift1_idx, next_reg));

                unpack_vec_pair_f64(
                    a,
                    Avx512C64x4(tb[3 - r]),
                    tp.add(k),
                    op.add(k),
                    op.add(mk_lo),
                    c,
                );
            }

            q += 4;
        }

        for k in (4 * q + 1)..mid {
            let mk = half - k;
            let a = (*src.add((k & 3) * stride + (k >> 2))).assume_init();
            let b = (*src.add((mk & 3) * stride + (mk >> 2))).assume_init();
            let (out_k, out_mk) = unpack_scalar_pair_f64(a, b, twiddles_fwd[k]);
            output[k] = out_k;
            output[mk] = out_mk;
        }
    }
}

/// Fused AVX-512 `DifSplit(radix=8)` interleave + RFFT unpack for `f64`.
#[target_feature(enable = "avx512f")]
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
    let tp = twiddles_fwd.as_ptr();
    let op = output.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>();

    // SAFETY: caller guarantees `src[0..8, 0..m]` is initialized and slice bounds match.
    unsafe {
        let z0 = (*src).assume_init();
        output[0] = Complex::new(z0.re + z0.im, 0.0);
        output[half] = Complex::new(z0.re - z0.im, 0.0);

        let z_mid = (*src.add((mid & 7) * stride + (mid >> 3))).assume_init();
        output[mid] = Complex::new(z_mid.re, -z_mid.im);

        let s0 = src_f;
        let s1 = src_f.add(sf);
        let s2 = src_f.add(2 * sf);
        let s3 = src_f.add(3 * sf);
        let s4 = src_f.add(4 * sf);
        let s5 = src_f.add(5 * sf);
        let s6 = src_f.add(6 * sf);
        let s7 = src_f.add(7 * sf);

        let c = UnpackConstsF64 {
            half: Avx512C64x4(_mm512_set1_pd(0.5)),
            one: Avx512C64x4(_mm512_set1_pd(1.0)),
            sign_alt: Avx512C64x4::splat_pair(1.0, -1.0),
        };
        let shift1_idx = _mm512_setr_epi64(2, 3, 4, 5, 6, 7, 8, 9);
        let q_limit = if m.is_multiple_of(2) {
            (m / 2).saturating_sub(1)
        } else {
            m / 2
        };

        let mut q = 0usize;
        while q + 4 <= q_limit {
            let qm_lo = m - 4 - q;
            let q2 = 2 * q;
            let qm2 = 2 * qm_lo;

            let ta_lo = transpose_4x4_c64([
                _mm512_loadu_pd(s0.add(q2)),
                _mm512_loadu_pd(s1.add(q2)),
                _mm512_loadu_pd(s2.add(q2)),
                _mm512_loadu_pd(s3.add(q2)),
            ]);
            let ta_hi = transpose_4x4_c64([
                _mm512_loadu_pd(s4.add(q2)),
                _mm512_loadu_pd(s5.add(q2)),
                _mm512_loadu_pd(s6.add(q2)),
                _mm512_loadu_pd(s7.add(q2)),
            ]);
            let tb_lo = transpose_4x4_c64([
                _mm512_loadu_pd(s0.add(qm2)),
                _mm512_loadu_pd(s1.add(qm2)),
                _mm512_loadu_pd(s2.add(qm2)),
                _mm512_loadu_pd(s3.add(qm2)),
            ]);
            let tb_hi = transpose_4x4_c64([
                _mm512_loadu_pd(s4.add(qm2)),
                _mm512_loadu_pd(s5.add(qm2)),
                _mm512_loadu_pd(s6.add(qm2)),
                _mm512_loadu_pd(s7.add(qm2)),
            ]);
            let next_z = Avx512C64x4::load_masked(
                src.add(q + 4).cast::<Complex<f64>>(),
                Avx512C64x4::tail_mask(1),
            );

            for r in 0..4usize {
                let k_base = 8 * (q + r) + 1;
                let b_base = 8 * (qm_lo + 3 - r);
                let next_reg = if r < 3 { ta_lo[r + 1] } else { next_z.0 };

                let a0 = Avx512C64x4(_mm512_permutex2var_pd(ta_lo[r], shift1_idx, ta_hi[r]));
                let a1 = Avx512C64x4(_mm512_permutex2var_pd(ta_hi[r], shift1_idx, next_reg));

                unpack_vec_pair_f64(
                    a0,
                    Avx512C64x4(tb_hi[3 - r]),
                    tp.add(k_base),
                    op.add(k_base),
                    op.add(b_base + 4),
                    c,
                );
                unpack_vec_pair_f64(
                    a1,
                    Avx512C64x4(tb_lo[3 - r]),
                    tp.add(k_base + 4),
                    op.add(k_base + 4),
                    op.add(b_base),
                    c,
                );
            }

            q += 4;
        }

        for k in (8 * q + 1)..mid {
            let mk = half - k;
            let a = (*src.add((k & 7) * stride + (k >> 3))).assume_init();
            let b = (*src.add((mk & 7) * stride + (mk >> 3))).assume_init();
            let (out_k, out_mk) = unpack_scalar_pair_f64(a, b, twiddles_fwd[k]);
            output[k] = out_k;
            output[mk] = out_mk;
        }
    }
}

/// Fused AVX-512 `DifSplit(radix=8)` interleave + RFFT unpack for `f32`.
#[target_feature(enable = "avx512f")]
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
    let tp = twiddles_fwd.as_ptr();
    let op = output.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>();

    // SAFETY: caller guarantees `src[0..8, 0..m]` is initialized and slice bounds match.
    unsafe {
        let z0 = (*src).assume_init();
        output[0] = Complex::new(z0.re + z0.im, 0.0);
        output[half] = Complex::new(z0.re - z0.im, 0.0);

        let z_mid = (*src.add((mid & 7) * stride + (mid >> 3))).assume_init();
        output[mid] = Complex::new(z_mid.re, -z_mid.im);

        let s0 = src_f;
        let s1 = src_f.add(sf);
        let s2 = src_f.add(2 * sf);
        let s3 = src_f.add(3 * sf);
        let s4 = src_f.add(4 * sf);
        let s5 = src_f.add(5 * sf);
        let s6 = src_f.add(6 * sf);
        let s7 = src_f.add(7 * sf);

        let c = UnpackConstsF32 {
            half: Avx512C32x8(_mm512_set1_ps(0.5)),
            one: Avx512C32x8(_mm512_set1_ps(1.0)),
            sign_alt: Avx512C32x8::splat_pair(1.0, -1.0),
            rev_idx: _mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0),
        };
        let shift1_idx = _mm512_setr_epi64(1, 2, 3, 4, 5, 6, 7, 8);
        let q_limit = if m.is_multiple_of(2) {
            (m / 2).saturating_sub(1)
        } else {
            m / 2
        };

        let mut q = 0usize;
        while q + 8 <= q_limit {
            let qm_lo = m - 8 - q;
            let q2 = 2 * q;
            let qm2 = 2 * qm_lo;

            let ta = transpose_8x8_c32([
                _mm512_loadu_ps(s0.add(q2)),
                _mm512_loadu_ps(s1.add(q2)),
                _mm512_loadu_ps(s2.add(q2)),
                _mm512_loadu_ps(s3.add(q2)),
                _mm512_loadu_ps(s4.add(q2)),
                _mm512_loadu_ps(s5.add(q2)),
                _mm512_loadu_ps(s6.add(q2)),
                _mm512_loadu_ps(s7.add(q2)),
            ]);
            let tb = transpose_8x8_c32([
                _mm512_loadu_ps(s0.add(qm2)),
                _mm512_loadu_ps(s1.add(qm2)),
                _mm512_loadu_ps(s2.add(qm2)),
                _mm512_loadu_ps(s3.add(qm2)),
                _mm512_loadu_ps(s4.add(qm2)),
                _mm512_loadu_ps(s5.add(qm2)),
                _mm512_loadu_ps(s6.add(qm2)),
                _mm512_loadu_ps(s7.add(qm2)),
            ]);
            let next_z = Avx512C32x8::load_masked(
                src.add(q + 8).cast::<Complex<f32>>(),
                Avx512C32x8::tail_mask(1),
            );

            for r in 0..8usize {
                let k = 8 * (q + r) + 1;
                let mk_lo = 8 * (qm_lo + 7 - r);
                let next_reg = if r < 7 { ta[r + 1] } else { next_z.0 };
                let a = Avx512C32x8(_mm512_castpd_ps(_mm512_permutex2var_pd(
                    _mm512_castps_pd(ta[r]),
                    shift1_idx,
                    _mm512_castps_pd(next_reg),
                )));

                unpack_vec_pair_f32(
                    a,
                    Avx512C32x8(tb[7 - r]),
                    tp.add(k),
                    op.add(k),
                    op.add(mk_lo),
                    c,
                );
            }

            q += 8;
        }

        for k in (8 * q + 1)..mid {
            let mk = half - k;
            let a = (*src.add((k & 7) * stride + (k >> 3))).assume_init();
            let b = (*src.add((mk & 7) * stride + (mk >> 3))).assume_init();
            let (out_k, out_mk) = unpack_scalar_pair_f32(a, b, twiddles_fwd[k]);
            output[k] = out_k;
            output[mk] = out_mk;
        }
    }
}

/// Interleave 4 ZMMs holding `s0[q..q+8], s1[q..q+8], s2[q..q+8], s3[q..q+8]` into
/// 4 ZMMs holding `[Z[4q..4q+8], Z[4q+8..4q+16], Z[4q+16..4q+24], Z[4q+24..4q+32]]`.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn interleave_4x8_c32(
    r0: core::arch::x86_64::__m512,
    r1: core::arch::x86_64::__m512,
    r2: core::arch::x86_64::__m512,
    r3: core::arch::x86_64::__m512,
) -> [core::arch::x86_64::__m512; 4] {
    let d0 = _mm512_castps_pd(r0);
    let d1 = _mm512_castps_pd(r1);
    let d2 = _mm512_castps_pd(r2);
    let d3 = _mm512_castps_pd(r3);

    // Pair (r0, r1) -> lo01 = [s0[0],s1[0],s0[1],s1[1],s0[2],s1[2],s0[3],s1[3]], hi01 = [4..8]
    let idx_lo_pair = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
    let idx_hi_pair = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
    let lo01 = _mm512_permutex2var_pd(d0, idx_lo_pair, d1);
    let hi01 = _mm512_permutex2var_pd(d0, idx_hi_pair, d1);
    let lo23 = _mm512_permutex2var_pd(d2, idx_lo_pair, d3);
    let hi23 = _mm512_permutex2var_pd(d2, idx_hi_pair, d3);

    // Interleave pairs of 2: [0,1, 8,9, 2,3, 10,11] and [4,5, 12,13, 6,7, 14,15]
    let idx_lo_quad = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    let idx_hi_quad = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);

    [
        _mm512_castpd_ps(_mm512_permutex2var_pd(lo01, idx_lo_quad, lo23)),
        _mm512_castpd_ps(_mm512_permutex2var_pd(lo01, idx_hi_quad, lo23)),
        _mm512_castpd_ps(_mm512_permutex2var_pd(hi01, idx_lo_quad, hi23)),
        _mm512_castpd_ps(_mm512_permutex2var_pd(hi01, idx_hi_quad, hi23)),
    ]
}

/// Fused AVX-512 `DifSplit(radix=4)` interleave + RFFT unpack for `f32`.
#[target_feature(enable = "avx512f")]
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
    let tp = twiddles_fwd.as_ptr();
    let op = output.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>();

    // SAFETY: caller guarantees `src[0..4, 0..m]` is initialized and slice bounds match.
    unsafe {
        let z0 = (*src).assume_init();
        output[0] = Complex::new(z0.re + z0.im, 0.0);
        output[half] = Complex::new(z0.re - z0.im, 0.0);

        let z_mid = (*src.add((mid & 3) * stride + (mid >> 2))).assume_init();
        output[mid] = Complex::new(z_mid.re, -z_mid.im);

        let s0 = src_f;
        let s1 = src_f.add(sf);
        let s2 = src_f.add(2 * sf);
        let s3 = src_f.add(3 * sf);

        let c = UnpackConstsF32 {
            half: Avx512C32x8(_mm512_set1_ps(0.5)),
            one: Avx512C32x8(_mm512_set1_ps(1.0)),
            sign_alt: Avx512C32x8::splat_pair(1.0, -1.0),
            rev_idx: _mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0),
        };
        let shift1_idx = _mm512_setr_epi64(1, 2, 3, 4, 5, 6, 7, 8);
        let q_limit = if m.is_multiple_of(2) {
            (m / 2).saturating_sub(1)
        } else {
            m / 2
        };

        let mut q = 0usize;
        while q + 8 <= q_limit {
            let qm_lo = m - 8 - q;
            let q2 = 2 * q;
            let qm2 = 2 * qm_lo;

            let ta = interleave_4x8_c32(
                _mm512_loadu_ps(s0.add(q2)),
                _mm512_loadu_ps(s1.add(q2)),
                _mm512_loadu_ps(s2.add(q2)),
                _mm512_loadu_ps(s3.add(q2)),
            );
            let tb = interleave_4x8_c32(
                _mm512_loadu_ps(s0.add(qm2)),
                _mm512_loadu_ps(s1.add(qm2)),
                _mm512_loadu_ps(s2.add(qm2)),
                _mm512_loadu_ps(s3.add(qm2)),
            );
            let next_z = Avx512C32x8::load_masked(
                src.add(q + 8).cast::<Complex<f32>>(),
                Avx512C32x8::tail_mask(1),
            );

            for r in 0..4usize {
                let k = 4 * q + 8 * r + 1;
                let mk_lo = 4 * qm_lo + 8 * (3 - r);
                let next_reg = if r < 3 { ta[r + 1] } else { next_z.0 };
                let a = Avx512C32x8(_mm512_castpd_ps(_mm512_permutex2var_pd(
                    _mm512_castps_pd(ta[r]),
                    shift1_idx,
                    _mm512_castps_pd(next_reg),
                )));

                unpack_vec_pair_f32(
                    a,
                    Avx512C32x8(tb[3 - r]),
                    tp.add(k),
                    op.add(k),
                    op.add(mk_lo),
                    c,
                );
            }

            q += 8;
        }

        for k in (4 * q + 1)..mid {
            let mk = half - k;
            let a = (*src.add((k & 3) * stride + (k >> 2))).assume_init();
            let b = (*src.add((mk & 3) * stride + (mk >> 2))).assume_init();
            let (out_k, out_mk) = unpack_scalar_pair_f32(a, b, twiddles_fwd[k]);
            output[k] = out_k;
            output[mk] = out_mk;
        }
    }
}

/// Dispatch fused AVX-512 `DifSplit` interleave + RFFT unpack for `f64` and `f32`.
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
    if !avx512f_available() || (radix != 4 && radix != 8) || m < 2 {
        return false;
    }

    let half = radix * m;
    assert!(src.len() >= (radix - 1) * stride + m);
    assert!(twiddles_fwd.len() >= half && output.len() == half + 1);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`; `avx512f` verified; caller guarantees initialized `src`.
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
        // SAFETY: `TypeId` proves `F == f32`; `avx512f` verified; caller guarantees initialized `src`.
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
