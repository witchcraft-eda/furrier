//! Zen 5 AVX-512F / AVX-512VL DCT-II reorder and post-twiddle kernels.

use core::any::TypeId;
use core::arch::x86_64::{
    __mmask8, __mmask16, _mm256_mask_storeu_pd, _mm256_mask_storeu_ps, _mm256_set1_pd,
    _mm256_set1_ps, _mm256_storeu_pd, _mm256_storeu_ps, _mm256_xor_pd, _mm256_xor_ps,
    _mm512_castpd512_pd256, _mm512_castps512_ps256, _mm512_extractf32x8_ps, _mm512_extractf64x4_pd,
    _mm512_fmaddsub_pd, _mm512_fmaddsub_ps, _mm512_loadu_pd, _mm512_loadu_ps,
    _mm512_maskz_loadu_pd, _mm512_maskz_loadu_ps, _mm512_movedup_pd, _mm512_movehdup_ps,
    _mm512_moveldup_ps, _mm512_mul_pd, _mm512_mul_ps, _mm512_permute_pd, _mm512_permute_ps,
    _mm512_permutexvar_pd, _mm512_permutexvar_ps, _mm512_setr_epi32, _mm512_setr_epi64,
};
use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::super::simd::{avx512f_available, avx512vl_available};

#[target_feature(enable = "avx512f")]
unsafe fn dct2_reorder_f64_avx512(input: &[f64], out: &mut [MaybeUninit<f64>]) {
    let n = input.len();
    let half = n / 2;
    let inp = input.as_ptr();
    let outp = out.as_mut_ptr().cast::<f64>();
    let idx = _mm512_setr_epi64(0, 2, 4, 6, 7, 5, 3, 1);

    let mut m = 0usize;
    while m + 4 <= half {
        // SAFETY: `2 * m + 8 <= 2 * half <= n`, `m + 4 <= half`, `n - m - 4 >= half`.
        unsafe {
            let v = _mm512_loadu_pd(inp.add(2 * m));
            let p = _mm512_permutexvar_pd(idx, v);
            _mm256_storeu_pd(outp.add(m), _mm512_castpd512_pd256(p));
            _mm256_storeu_pd(outp.add(n - m - 4), _mm512_extractf64x4_pd::<1>(p));
        }
        m += 4;
    }
    while m < half {
        // SAFETY: `2 * m + 1 < n`, `m < half`, `n - 1 - m >= half`.
        unsafe {
            outp.add(m).write(*inp.add(2 * m));
            outp.add(n - 1 - m).write(*inp.add(2 * m + 1));
        }
        m += 1;
    }
    if !n.is_multiple_of(2) {
        // SAFETY: `n` is odd, so `half == (n - 1) / 2` and `2 * half == n - 1`.
        unsafe {
            outp.add(half).write(*inp.add(n - 1));
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn dct2_reorder_f32_avx512(input: &[f32], out: &mut [MaybeUninit<f32>]) {
    let n = input.len();
    let half = n / 2;
    let inp = input.as_ptr();
    let outp = out.as_mut_ptr().cast::<f32>();
    let idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 15, 13, 11, 9, 7, 5, 3, 1);

    let mut m = 0usize;
    while m + 8 <= half {
        // SAFETY: `2 * m + 16 <= 2 * half <= n`, `m + 8 <= half`, `n - m - 8 >= half`.
        unsafe {
            let v = _mm512_loadu_ps(inp.add(2 * m));
            let p = _mm512_permutexvar_ps(idx, v);
            _mm256_storeu_ps(outp.add(m), _mm512_castps512_ps256(p));
            _mm256_storeu_ps(outp.add(n - m - 8), _mm512_extractf32x8_ps::<1>(p));
        }
        m += 8;
    }
    while m < half {
        // SAFETY: `2 * m + 1 < n`, `m < half`, `n - 1 - m >= half`.
        unsafe {
            outp.add(m).write(*inp.add(2 * m));
            outp.add(n - 1 - m).write(*inp.add(2 * m + 1));
        }
        m += 1;
    }
    if !n.is_multiple_of(2) {
        // SAFETY: `n` is odd, so `half == (n - 1) / 2` and `2 * half == n - 1`.
        unsafe {
            outp.add(half).write(*inp.add(n - 1));
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn dct2_post_f64_avx512(
    spec: &[Complex<f64>],
    twiddles_scaled: &[Complex<f64>],
    output: &mut [f64],
    scale0: f64,
) {
    let n = output.len();
    let pairs = (n - 1) / 2;
    let sp = spec.as_ptr().cast::<f64>();
    let tp = twiddles_scaled.as_ptr().cast::<f64>();
    let op = output.as_mut_ptr();

    // SAFETY: `n >= 2` so `spec[0]` and `output[0]` are valid.
    unsafe {
        *op = scale0 * (*sp);
    }

    let deint = _mm512_setr_epi64(0, 2, 4, 6, 7, 5, 3, 1);
    let sign_mask = _mm256_set1_pd(-0.0_f64);

    let mut k = 1usize;
    while k + 3 <= pairs {
        // SAFETY: `k + 3 <= pairs <= spec.len() - 1`, `n - k - 3 >= n - pairs >= pairs + 1`.
        unsafe {
            let s = _mm512_loadu_pd(sp.add(2 * k));
            let t = _mm512_loadu_pd(tp.add(2 * k));
            let t_re = _mm512_movedup_pd(t);
            let t_im = _mm512_permute_pd::<0xFF>(t);
            let s_sw = _mm512_permute_pd::<0x55>(s);
            let prod = _mm512_fmaddsub_pd(s, t_re, _mm512_mul_pd(s_sw, t_im));
            let p = _mm512_permutexvar_pd(deint, prod);
            let re = _mm512_castpd512_pd256(p);
            let neg_im_rev = _mm256_xor_pd(_mm512_extractf64x4_pd::<1>(p), sign_mask);
            _mm256_storeu_pd(op.add(k), re);
            _mm256_storeu_pd(op.add(n - k - 3), neg_im_rev);
        }
        k += 4;
    }

    while k <= pairs {
        // SAFETY: `k <= pairs < spec.len()`, `n - k < n`.
        unsafe {
            let z = *spec.get_unchecked(k);
            let w = *twiddles_scaled.get_unchecked(k);
            let re = z.re.mul_add(w.re, -(z.im * w.im));
            let im = z.re.mul_add(w.im, z.im * w.re);
            *op.add(k) = re;
            *op.add(n - k) = -im;
        }
        k += 1;
    }

    if n.is_multiple_of(2) {
        let mid = n / 2;
        // SAFETY: `mid == n / 2 < spec.len()` and `mid < n`.
        unsafe {
            let z = *spec.get_unchecked(mid);
            let w = *twiddles_scaled.get_unchecked(mid);
            *op.add(mid) = z.re.mul_add(w.re, -(z.im * w.im));
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn dct2_post_f32_avx512(
    spec: &[Complex<f32>],
    twiddles_scaled: &[Complex<f32>],
    output: &mut [f32],
    scale0: f32,
) {
    let n = output.len();
    let pairs = (n - 1) / 2;
    let sp = spec.as_ptr().cast::<f32>();
    let tp = twiddles_scaled.as_ptr().cast::<f32>();
    let op = output.as_mut_ptr();

    // SAFETY: `n >= 2` so `spec[0]` and `output[0]` are valid.
    unsafe {
        *op = scale0 * (*sp);
    }

    let deint = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 15, 13, 11, 9, 7, 5, 3, 1);
    let sign_mask = _mm256_set1_ps(-0.0_f32);

    let mut k = 1usize;
    while k + 7 <= pairs {
        // SAFETY: `k + 7 <= pairs <= spec.len() - 1`, `n - k - 7 >= pairs + 1`.
        unsafe {
            let s = _mm512_loadu_ps(sp.add(2 * k));
            let t = _mm512_loadu_ps(tp.add(2 * k));
            let t_re = _mm512_moveldup_ps(t);
            let t_im = _mm512_movehdup_ps(t);
            let s_sw = _mm512_permute_ps::<0xB1>(s);
            let prod = _mm512_fmaddsub_ps(s, t_re, _mm512_mul_ps(s_sw, t_im));
            let p = _mm512_permutexvar_ps(deint, prod);
            let re = _mm512_castps512_ps256(p);
            let neg_im_rev = _mm256_xor_ps(_mm512_extractf32x8_ps::<1>(p), sign_mask);
            _mm256_storeu_ps(op.add(k), re);
            _mm256_storeu_ps(op.add(n - k - 7), neg_im_rev);
        }
        k += 8;
    }

    while k <= pairs {
        // SAFETY: `k <= pairs < spec.len()`, `n - k < n`.
        unsafe {
            let z = *spec.get_unchecked(k);
            let w = *twiddles_scaled.get_unchecked(k);
            let re = z.re.mul_add(w.re, -(z.im * w.im));
            let im = z.re.mul_add(w.im, z.im * w.re);
            *op.add(k) = re;
            *op.add(n - k) = -im;
        }
        k += 1;
    }

    if n.is_multiple_of(2) {
        let mid = n / 2;
        // SAFETY: `mid == n / 2 < spec.len()` and `mid < n`.
        unsafe {
            let z = *spec.get_unchecked(mid);
            let w = *twiddles_scaled.get_unchecked(mid);
            *op.add(mid) = z.re.mul_add(w.re, -(z.im * w.im));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn dct2_reorder_f64_avx512vl(input: &[f64], out: &mut [MaybeUninit<f64>]) {
    let n = input.len();
    let half = n / 2;
    let inp = input.as_ptr();
    let outp = out.as_mut_ptr().cast::<f64>();
    let idx = _mm512_setr_epi64(0, 2, 4, 6, 7, 5, 3, 1);

    let mut m = 0usize;
    while m + 4 <= half {
        // SAFETY: `2 * m + 8 <= 2 * half <= n`, `m + 4 <= half`, `n - m - 4 >= half`.
        unsafe {
            let v = _mm512_loadu_pd(inp.add(2 * m));
            let p = _mm512_permutexvar_pd(idx, v);
            _mm256_storeu_pd(outp.add(m), _mm512_castpd512_pd256(p));
            _mm256_storeu_pd(outp.add(n - m - 4), _mm512_extractf64x4_pd::<1>(p));
        }
        m += 4;
    }
    if m < half && n >= m + 4 {
        let rem = half - m;
        let load_mask = ((1u16 << (2 * rem)) - 1) as __mmask8;
        let lo_mask = ((1u16 << rem) - 1) as __mmask8;
        let hi_mask = ((0x0Fu16 << (4 - rem)) & 0x0F) as __mmask8;
        // SAFETY: `2 * m + 2 * rem == 2 * half <= n`, `m + rem == half`, `n - m >= 4`, and
        // `hi_mask` only enables lanes `(4 - rem)..4` mapping to `(n - m - rem)..(n - m)`.
        unsafe {
            let v = _mm512_maskz_loadu_pd(load_mask, inp.add(2 * m));
            let p = _mm512_permutexvar_pd(idx, v);
            _mm256_mask_storeu_pd(outp.add(m), lo_mask, _mm512_castpd512_pd256(p));
            _mm256_mask_storeu_pd(outp.add(n - m - 4), hi_mask, _mm512_extractf64x4_pd::<1>(p));
        }
        m = half;
    }
    while m < half {
        // SAFETY: `2 * m + 1 < n`, `m < half`, `n - 1 - m >= half`.
        unsafe {
            outp.add(m).write(*inp.add(2 * m));
            outp.add(n - 1 - m).write(*inp.add(2 * m + 1));
        }
        m += 1;
    }
    if !n.is_multiple_of(2) {
        // SAFETY: `n` is odd, so `half == (n - 1) / 2` and `2 * half == n - 1`.
        unsafe {
            outp.add(half).write(*inp.add(n - 1));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn dct2_reorder_f32_avx512vl(input: &[f32], out: &mut [MaybeUninit<f32>]) {
    let n = input.len();
    let half = n / 2;
    let inp = input.as_ptr();
    let outp = out.as_mut_ptr().cast::<f32>();
    let idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 15, 13, 11, 9, 7, 5, 3, 1);

    let mut m = 0usize;
    while m + 8 <= half {
        // SAFETY: `2 * m + 16 <= 2 * half <= n`, `m + 8 <= half`, `n - m - 8 >= half`.
        unsafe {
            let v = _mm512_loadu_ps(inp.add(2 * m));
            let p = _mm512_permutexvar_ps(idx, v);
            _mm256_storeu_ps(outp.add(m), _mm512_castps512_ps256(p));
            _mm256_storeu_ps(outp.add(n - m - 8), _mm512_extractf32x8_ps::<1>(p));
        }
        m += 8;
    }
    if m < half && n >= m + 8 {
        let rem = half - m;
        let load_mask = ((1u32 << (2 * rem)) - 1) as __mmask16;
        let lo_mask = ((1u16 << rem) - 1) as __mmask8;
        let hi_mask = ((0xFFu16 << (8 - rem)) & 0xFF) as __mmask8;
        // SAFETY: `2 * m + 2 * rem == 2 * half <= n`, `m + rem == half`, `n - m >= 8`, and
        // `hi_mask` only enables lanes `(8 - rem)..8` mapping to `(n - m - rem)..(n - m)`.
        unsafe {
            let v = _mm512_maskz_loadu_ps(load_mask, inp.add(2 * m));
            let p = _mm512_permutexvar_ps(idx, v);
            _mm256_mask_storeu_ps(outp.add(m), lo_mask, _mm512_castps512_ps256(p));
            _mm256_mask_storeu_ps(outp.add(n - m - 8), hi_mask, _mm512_extractf32x8_ps::<1>(p));
        }
        m = half;
    }
    while m < half {
        // SAFETY: `2 * m + 1 < n`, `m < half`, `n - 1 - m >= half`.
        unsafe {
            outp.add(m).write(*inp.add(2 * m));
            outp.add(n - 1 - m).write(*inp.add(2 * m + 1));
        }
        m += 1;
    }
    if !n.is_multiple_of(2) {
        // SAFETY: `n` is odd, so `half == (n - 1) / 2` and `2 * half == n - 1`.
        unsafe {
            outp.add(half).write(*inp.add(n - 1));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn dct2_post_f64_avx512vl(
    spec: &[Complex<f64>],
    twiddles_scaled: &[Complex<f64>],
    output: &mut [f64],
    scale0: f64,
) {
    let n = output.len();
    let pairs = (n - 1) / 2;
    let sp = spec.as_ptr().cast::<f64>();
    let tp = twiddles_scaled.as_ptr().cast::<f64>();
    let op = output.as_mut_ptr();

    // SAFETY: `n >= 2` so `spec[0]` and `output[0]` are valid.
    unsafe {
        *op = scale0 * (*sp);
    }

    let deint = _mm512_setr_epi64(0, 2, 4, 6, 7, 5, 3, 1);
    let sign_mask = _mm256_set1_pd(-0.0_f64);

    let mut k = 1usize;
    while k + 3 <= pairs {
        // SAFETY: `k + 3 <= pairs <= spec.len() - 1`, `n - k - 3 >= n - pairs >= pairs + 1`.
        unsafe {
            let s = _mm512_loadu_pd(sp.add(2 * k));
            let t = _mm512_loadu_pd(tp.add(2 * k));
            let t_re = _mm512_movedup_pd(t);
            let t_im = _mm512_permute_pd::<0xFF>(t);
            let s_sw = _mm512_permute_pd::<0x55>(s);
            let prod = _mm512_fmaddsub_pd(s, t_re, _mm512_mul_pd(s_sw, t_im));
            let p = _mm512_permutexvar_pd(deint, prod);
            let re = _mm512_castpd512_pd256(p);
            let neg_im_rev = _mm256_xor_pd(_mm512_extractf64x4_pd::<1>(p), sign_mask);
            _mm256_storeu_pd(op.add(k), re);
            _mm256_storeu_pd(op.add(n - k - 3), neg_im_rev);
        }
        k += 4;
    }

    if k <= pairs && n >= k + 3 {
        let rem = pairs - k + 1;
        let load_mask = ((1u16 << (2 * rem)) - 1) as __mmask8;
        let lo_mask = ((1u16 << rem) - 1) as __mmask8;
        let hi_mask = ((0x0Fu16 << (4 - rem)) & 0x0F) as __mmask8;
        // SAFETY: `k + rem - 1 == pairs < spec.len()`, `n - k >= 3`, and `hi_mask` writes
        // exclusively into `(n - k - rem + 1)..=(n - k)`.
        unsafe {
            let s = _mm512_maskz_loadu_pd(load_mask, sp.add(2 * k));
            let t = _mm512_maskz_loadu_pd(load_mask, tp.add(2 * k));
            let t_re = _mm512_movedup_pd(t);
            let t_im = _mm512_permute_pd::<0xFF>(t);
            let s_sw = _mm512_permute_pd::<0x55>(s);
            let prod = _mm512_fmaddsub_pd(s, t_re, _mm512_mul_pd(s_sw, t_im));
            let p = _mm512_permutexvar_pd(deint, prod);
            let re = _mm512_castpd512_pd256(p);
            let neg_im_rev = _mm256_xor_pd(_mm512_extractf64x4_pd::<1>(p), sign_mask);
            _mm256_mask_storeu_pd(op.add(k), lo_mask, re);
            _mm256_mask_storeu_pd(op.add(n - k - 3), hi_mask, neg_im_rev);
        }
        k = pairs + 1;
    }

    while k <= pairs {
        // SAFETY: `k <= pairs < spec.len()`, `n - k < n`.
        unsafe {
            let z = *spec.get_unchecked(k);
            let w = *twiddles_scaled.get_unchecked(k);
            let re = z.re.mul_add(w.re, -(z.im * w.im));
            let im = z.re.mul_add(w.im, z.im * w.re);
            *op.add(k) = re;
            *op.add(n - k) = -im;
        }
        k += 1;
    }

    if n.is_multiple_of(2) {
        let mid = n / 2;
        // SAFETY: `mid == n / 2 < spec.len()` and `mid < n`.
        unsafe {
            let z = *spec.get_unchecked(mid);
            let w = *twiddles_scaled.get_unchecked(mid);
            *op.add(mid) = z.re.mul_add(w.re, -(z.im * w.im));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn dct2_post_f32_avx512vl(
    spec: &[Complex<f32>],
    twiddles_scaled: &[Complex<f32>],
    output: &mut [f32],
    scale0: f32,
) {
    let n = output.len();
    let pairs = (n - 1) / 2;
    let sp = spec.as_ptr().cast::<f32>();
    let tp = twiddles_scaled.as_ptr().cast::<f32>();
    let op = output.as_mut_ptr();

    // SAFETY: `n >= 2` so `spec[0]` and `output[0]` are valid.
    unsafe {
        *op = scale0 * (*sp);
    }

    let deint = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 15, 13, 11, 9, 7, 5, 3, 1);
    let sign_mask = _mm256_set1_ps(-0.0_f32);

    let mut k = 1usize;
    while k + 7 <= pairs {
        // SAFETY: `k + 7 <= pairs <= spec.len() - 1`, `n - k - 7 >= pairs + 1`.
        unsafe {
            let s = _mm512_loadu_ps(sp.add(2 * k));
            let t = _mm512_loadu_ps(tp.add(2 * k));
            let t_re = _mm512_moveldup_ps(t);
            let t_im = _mm512_movehdup_ps(t);
            let s_sw = _mm512_permute_ps::<0xB1>(s);
            let prod = _mm512_fmaddsub_ps(s, t_re, _mm512_mul_ps(s_sw, t_im));
            let p = _mm512_permutexvar_ps(deint, prod);
            let re = _mm512_castps512_ps256(p);
            let neg_im_rev = _mm256_xor_ps(_mm512_extractf32x8_ps::<1>(p), sign_mask);
            _mm256_storeu_ps(op.add(k), re);
            _mm256_storeu_ps(op.add(n - k - 7), neg_im_rev);
        }
        k += 8;
    }

    if k <= pairs && n >= k + 7 {
        let rem = pairs - k + 1;
        let load_mask = ((1u32 << (2 * rem)) - 1) as __mmask16;
        let lo_mask = ((1u16 << rem) - 1) as __mmask8;
        let hi_mask = ((0xFFu16 << (8 - rem)) & 0xFF) as __mmask8;
        // SAFETY: `k + rem - 1 == pairs < spec.len()`, `n - k >= 7`, and `hi_mask` writes
        // exclusively into `(n - k - rem + 1)..=(n - k)`.
        unsafe {
            let s = _mm512_maskz_loadu_ps(load_mask, sp.add(2 * k));
            let t = _mm512_maskz_loadu_ps(load_mask, tp.add(2 * k));
            let t_re = _mm512_moveldup_ps(t);
            let t_im = _mm512_movehdup_ps(t);
            let s_sw = _mm512_permute_ps::<0xB1>(s);
            let prod = _mm512_fmaddsub_ps(s, t_re, _mm512_mul_ps(s_sw, t_im));
            let p = _mm512_permutexvar_ps(deint, prod);
            let re = _mm512_castps512_ps256(p);
            let neg_im_rev = _mm256_xor_ps(_mm512_extractf32x8_ps::<1>(p), sign_mask);
            _mm256_mask_storeu_ps(op.add(k), lo_mask, re);
            _mm256_mask_storeu_ps(op.add(n - k - 7), hi_mask, neg_im_rev);
        }
        k = pairs + 1;
    }

    while k <= pairs {
        // SAFETY: `k <= pairs < spec.len()`, `n - k < n`.
        unsafe {
            let z = *spec.get_unchecked(k);
            let w = *twiddles_scaled.get_unchecked(k);
            let re = z.re.mul_add(w.re, -(z.im * w.im));
            let im = z.re.mul_add(w.im, z.im * w.re);
            *op.add(k) = re;
            *op.add(n - k) = -im;
        }
        k += 1;
    }

    if n.is_multiple_of(2) {
        let mid = n / 2;
        // SAFETY: `mid == n / 2 < spec.len()` and `mid < n`.
        unsafe {
            let z = *spec.get_unchecked(mid);
            let w = *twiddles_scaled.get_unchecked(mid);
            *op.add(mid) = z.re.mul_add(w.re, -(z.im * w.im));
        }
    }
}

#[inline]
pub(crate) fn try_dct2_reorder<F: Float>(input: &[F], out: &mut [MaybeUninit<F>]) -> bool {
    if !avx512f_available() {
        return false;
    }

    assert_eq!(input.len(), out.len());
    let use_vl = avx512vl_available();

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` (and `avx512vl` when `use_vl`) verified, lengths match.
        unsafe {
            let inp = core::slice::from_raw_parts(input.as_ptr().cast::<f64>(), input.len());
            let outp = core::slice::from_raw_parts_mut(
                out.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                out.len(),
            );

            if use_vl {
                dct2_reorder_f64_avx512vl(inp, outp);
            } else {
                dct2_reorder_f64_avx512(inp, outp);
            }
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` (and `avx512vl` when `use_vl`) verified, lengths match.
        unsafe {
            let inp = core::slice::from_raw_parts(input.as_ptr().cast::<f32>(), input.len());
            let outp = core::slice::from_raw_parts_mut(
                out.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                out.len(),
            );

            if use_vl {
                dct2_reorder_f32_avx512vl(inp, outp);
            } else {
                dct2_reorder_f32_avx512(inp, outp);
            }
        }

        return true;
    }

    false
}

#[inline]
pub(crate) fn try_dct2_post<F: Float>(
    spec: &[Complex<F>],
    twiddles_scaled: &[Complex<F>],
    output: &mut [F],
    scale0: F,
) -> bool {
    if !avx512f_available() || output.len() < 2 {
        return false;
    }

    let spec_len = output.len() / 2 + 1;
    assert!(spec.len() >= spec_len && twiddles_scaled.len() >= spec_len);
    let use_vl = avx512vl_available();

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` (and `avx512vl` when `use_vl`) verified, lengths asserted above.
        unsafe {
            let sp = core::slice::from_raw_parts(spec.as_ptr().cast::<Complex<f64>>(), spec_len);
            let tp = core::slice::from_raw_parts(
                twiddles_scaled.as_ptr().cast::<Complex<f64>>(),
                spec_len,
            );
            let op =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<f64>(), output.len());

            if use_vl {
                dct2_post_f64_avx512vl(sp, tp, op, scale0.to_f64());
            } else {
                dct2_post_f64_avx512(sp, tp, op, scale0.to_f64());
            }
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` (and `avx512vl` when `use_vl`) verified, lengths asserted above.
        unsafe {
            let sp = core::slice::from_raw_parts(spec.as_ptr().cast::<Complex<f32>>(), spec_len);
            let tp = core::slice::from_raw_parts(
                twiddles_scaled.as_ptr().cast::<Complex<f32>>(),
                spec_len,
            );
            let op =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<f32>(), output.len());

            if use_vl {
                dct2_post_f32_avx512vl(sp, tp, op, scale0.to_f64() as f32);
            } else {
                dct2_post_f32_avx512(sp, tp, op, scale0.to_f64() as f32);
            }
        }

        return true;
    }

    false
}
