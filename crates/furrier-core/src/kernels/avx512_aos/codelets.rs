//! Zero-scratch in-register AVX-512F small codelets (`N = 16, 32, 64, 128`).

use core::arch::x86_64::{
    __m256, _mm256_add_ps, _mm256_castpd_ps, _mm256_castps_pd, _mm256_fmaddsub_ps,
    _mm256_fmsubadd_ps, _mm256_loadu_ps, _mm256_movehdup_ps, _mm256_moveldup_ps, _mm256_mul_ps,
    _mm256_permute_ps, _mm256_permute2f128_pd, _mm256_set1_ps, _mm256_setr_ps, _mm256_sub_ps,
    _mm256_unpackhi_pd, _mm256_unpacklo_pd, _mm512_castps_pd, _mm512_castps256_ps512,
    _mm512_castps512_ps256, _mm512_extractf64x4_pd, _mm512_insertf32x8, _mm512_loadu_pd,
    _mm512_loadu_ps, _mm512_set1_pd, _mm512_set1_ps, _mm512_setr_pd, _mm512_storeu_pd,
    _mm512_storeu_ps,
};

use broomstick_complex::Complex;

use super::vec::{
    Avx512C32x8, Avx512C64x4, Avx512ComplexVec, transpose_4x4_c64, transpose_8x8_c32,
};
use super::{backend_aos_f32, backend_aos_f64};

/// In-register 4x4 transpose of 64-bit (`Complex<f32>`) lanes across 4 YMM registers.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_4x4_c32_ymm(r: [__m256; 4]) -> [__m256; 4] {
    let d0 = _mm256_castps_pd(r[0]);
    let d1 = _mm256_castps_pd(r[1]);
    let d2 = _mm256_castps_pd(r[2]);
    let d3 = _mm256_castps_pd(r[3]);

    let t0 = _mm256_unpacklo_pd(d0, d1);
    let t1 = _mm256_unpackhi_pd(d0, d1);
    let t2 = _mm256_unpacklo_pd(d2, d3);
    let t3 = _mm256_unpackhi_pd(d2, d3);

    [
        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x20>(t0, t2)),
        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x20>(t1, t3)),
        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x31>(t0, t2)),
        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x31>(t1, t3)),
    ]
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn cmul_c32_ymm(a: __m256, w: __m256, inverse: bool) -> __m256 {
    if inverse {
        let wr = _mm256_moveldup_ps(w);
        let wi = _mm256_movehdup_ps(w);
        let a_s = _mm256_permute_ps::<0xB1>(a);
        _mm256_fmsubadd_ps(a, wr, _mm256_mul_ps(a_s, wi))
    } else {
        let ar = _mm256_moveldup_ps(a);
        let ai = _mm256_movehdup_ps(a);
        let w_s = _mm256_permute_ps::<0xB1>(w);
        _mm256_fmaddsub_ps(ar, w, _mm256_mul_ps(ai, w_s))
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn bfly4_c32_ymm(
    v0: __m256,
    v1: __m256,
    v2: __m256,
    v3: __m256,
    one: __m256,
    inverse: bool,
) -> [__m256; 4] {
    let t0 = _mm256_add_ps(v0, v2);
    let t1 = _mm256_sub_ps(v0, v2);
    let t2 = _mm256_add_ps(v1, v3);
    let t3 = _mm256_sub_ps(v1, v3);
    let t3s = _mm256_permute_ps::<0xB1>(t3);

    let y0 = _mm256_add_ps(t0, t2);
    let y2 = _mm256_sub_ps(t0, t2);
    let (y1, y3) = if inverse {
        (
            _mm256_fmaddsub_ps(t1, one, t3s),
            _mm256_fmsubadd_ps(t1, one, t3s),
        )
    } else {
        (
            _mm256_fmsubadd_ps(t1, one, t3s),
            _mm256_fmaddsub_ps(t1, one, t3s),
        )
    };
    [y0, y1, y2, y3]
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn bfly8_c32_ymm(v: [__m256; 8], one: __m256, inverse: bool) -> [__m256; 8] {
    // SAFETY: `avx512f` is enabled on this function.
    let (e, o) = unsafe {
        (
            bfly4_c32_ymm(v[0], v[2], v[4], v[6], one, inverse),
            bfly4_c32_ymm(v[1], v[3], v[5], v[7], one, inverse),
        )
    };

    let c_s = core::f64::consts::FRAC_1_SQRT_2 as f32;
    let c = _mm256_set1_ps(c_s);
    let o1s = _mm256_permute_ps::<0xB1>(o[1]);
    let o2s = _mm256_permute_ps::<0xB1>(o[2]);
    let o3s = _mm256_permute_ps::<0xB1>(o[3]);

    if inverse {
        let c_alt = _mm256_setr_ps(-c_s, c_s, -c_s, c_s, -c_s, c_s, -c_s, c_s);
        let u1 = _mm256_mul_ps(c, _mm256_fmaddsub_ps(o[1], one, o1s));
        let u3 = _mm256_mul_ps(c_alt, _mm256_fmsubadd_ps(o3s, one, o[3]));
        [
            _mm256_add_ps(e[0], o[0]),
            _mm256_add_ps(e[1], u1),
            _mm256_fmaddsub_ps(e[2], one, o2s),
            _mm256_add_ps(e[3], u3),
            _mm256_sub_ps(e[0], o[0]),
            _mm256_sub_ps(e[1], u1),
            _mm256_fmsubadd_ps(e[2], one, o2s),
            _mm256_sub_ps(e[3], u3),
        ]
    } else {
        let c_alt = _mm256_setr_ps(c_s, -c_s, c_s, -c_s, c_s, -c_s, c_s, -c_s);
        let u1 = _mm256_mul_ps(c, _mm256_fmsubadd_ps(o[1], one, o1s));
        let u3 = _mm256_mul_ps(c_alt, _mm256_fmaddsub_ps(o3s, one, o[3]));
        [
            _mm256_add_ps(e[0], o[0]),
            _mm256_add_ps(e[1], u1),
            _mm256_fmsubadd_ps(e[2], one, o2s),
            _mm256_add_ps(e[3], u3),
            _mm256_sub_ps(e[0], o[0]),
            _mm256_sub_ps(e[1], u1),
            _mm256_fmaddsub_ps(e[2], one, o2s),
            _mm256_sub_ps(e[3], u3),
        ]
    }
}

/// Compute 16-point `f64` FFT into 4 ZMM registers (`[Z[0..4], Z[4..8], Z[8..12], Z[12..16]]`).
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn fft_16_f64_regs(src: *const Complex<f64>, inverse: bool) -> [Avx512C64x4; 4] {
    let sp = src.cast::<f64>();
    let c8 = 0.923_879_532_511_286_7_f64;
    let s8 = 0.382_683_432_365_089_8_f64;
    let sq = core::f64::consts::FRAC_1_SQRT_2;

    // SAFETY: caller guarantees `src` spans at least 16 `Complex<f64>`.
    unsafe {
        let one = Avx512C64x4(_mm512_set1_pd(1.0));
        let y = backend_aos_f64::bfly4_c(
            Avx512C64x4(_mm512_loadu_pd(sp)),
            Avx512C64x4(_mm512_loadu_pd(sp.add(8))),
            Avx512C64x4(_mm512_loadu_pd(sp.add(16))),
            Avx512C64x4(_mm512_loadu_pd(sp.add(24))),
            one,
            inverse,
        );

        let w1 = Avx512C64x4(_mm512_setr_pd(1.0, 0.0, c8, -s8, sq, -sq, s8, -c8));
        let w2 = Avx512C64x4(_mm512_setr_pd(1.0, 0.0, sq, -sq, 0.0, -1.0, -sq, -sq));
        let w3 = Avx512C64x4(_mm512_setr_pd(1.0, 0.0, s8, -c8, -sq, -sq, -c8, s8));

        let m1 = backend_aos_f64::cmul_c(y[1], w1, inverse);
        let m2 = backend_aos_f64::cmul_c(y[2], w2, inverse);
        let m3 = backend_aos_f64::cmul_c(y[3], w3, inverse);

        let t = transpose_4x4_c64([y[0].0, m1.0, m2.0, m3.0]);
        backend_aos_f64::bfly4_c(
            Avx512C64x4(t[0]),
            Avx512C64x4(t[1]),
            Avx512C64x4(t[2]),
            Avx512C64x4(t[3]),
            one,
            inverse,
        )
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 16-point `f64` FFT in 4 ZMM registers.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_16_f64_raw(
    src: *const Complex<f64>,
    dst: *mut Complex<f64>,
    inverse: bool,
) {
    let dp = dst.cast::<f64>();

    // SAFETY: caller guarantees `src` and `dst` each span at least 16 `Complex<f64>`.
    unsafe {
        let out = fft_16_f64_regs(src, inverse);
        _mm512_storeu_pd(dp, out[0].0);
        _mm512_storeu_pd(dp.add(8), out[1].0);
        _mm512_storeu_pd(dp.add(16), out[2].0);
        _mm512_storeu_pd(dp.add(24), out[3].0);
    }
}

/// Compute 16-point `f32` FFT into 2 ZMM registers (`[Z[0..8], Z[8..16]]`).
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn fft_16_f32_regs(src: *const Complex<f32>, inverse: bool) -> [Avx512C32x8; 2] {
    let sp = src.cast::<f32>();
    let c8 = 0.923_879_532_511_286_7_f64 as f32;
    let s8 = 0.382_683_432_365_089_8_f64 as f32;
    let sq = core::f64::consts::FRAC_1_SQRT_2 as f32;

    // SAFETY: caller guarantees `src` spans at least 16 `Complex<f32>`.
    unsafe {
        let one = _mm256_set1_ps(1.0);
        let y = bfly4_c32_ymm(
            _mm256_loadu_ps(sp),
            _mm256_loadu_ps(sp.add(8)),
            _mm256_loadu_ps(sp.add(16)),
            _mm256_loadu_ps(sp.add(24)),
            one,
            inverse,
        );

        let w1 = _mm256_setr_ps(1.0, 0.0, c8, -s8, sq, -sq, s8, -c8);
        let w2 = _mm256_setr_ps(1.0, 0.0, sq, -sq, 0.0, -1.0, -sq, -sq);
        let w3 = _mm256_setr_ps(1.0, 0.0, s8, -c8, -sq, -sq, -c8, s8);

        let m1 = cmul_c32_ymm(y[1], w1, inverse);
        let m2 = cmul_c32_ymm(y[2], w2, inverse);
        let m3 = cmul_c32_ymm(y[3], w3, inverse);

        let t = transpose_4x4_c32_ymm([y[0], m1, m2, m3]);
        let out = bfly4_c32_ymm(t[0], t[1], t[2], t[3], one, inverse);

        let z0 = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(out[0]), out[1]);
        let z1 = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(out[2]), out[3]);
        [Avx512C32x8(z0), Avx512C32x8(z1)]
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 16-point `f32` FFT in 4 YMM registers.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_16_f32_raw(
    src: *const Complex<f32>,
    dst: *mut Complex<f32>,
    inverse: bool,
) {
    let dp = dst.cast::<f32>();

    // SAFETY: caller guarantees `src` and `dst` each span at least 16 `Complex<f32>`.
    unsafe {
        let out = fft_16_f32_regs(src, inverse);
        _mm512_storeu_ps(dp, out[0].0);
        _mm512_storeu_ps(dp.add(16), out[1].0);
    }
}

/// Compute 32-point `f64` FFT into 8 ZMM registers (`Z[0..32]`).
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn fft_32_f64_regs(
    src: *const Complex<f64>,
    twiddles: &[Complex<f64>; 24],
    inverse: bool,
) -> [Avx512C64x4; 8] {
    let sp = src.cast::<f64>();
    let tp = twiddles.as_ptr().cast::<f64>();
    let c_s = core::f64::consts::FRAC_1_SQRT_2;

    // SAFETY: caller guarantees `src` spans at least 32 `Complex<f64>`.
    unsafe {
        let one = Avx512C64x4(_mm512_set1_pd(1.0));
        let cv = Avx512C64x4(_mm512_set1_pd(c_s));
        let c_alt = if inverse {
            Avx512C64x4::splat_pair(-c_s, c_s)
        } else {
            Avx512C64x4::splat_pair(c_s, -c_s)
        };

        // Pass 1a: cols 0..4
        let ya = backend_aos_f64::bfly4_c(
            Avx512C64x4(_mm512_loadu_pd(sp)),
            Avx512C64x4(_mm512_loadu_pd(sp.add(16))),
            Avx512C64x4(_mm512_loadu_pd(sp.add(32))),
            Avx512C64x4(_mm512_loadu_pd(sp.add(48))),
            one,
            inverse,
        );
        let ma1 = backend_aos_f64::cmul_c(ya[1], Avx512C64x4(_mm512_loadu_pd(tp)), inverse);
        let ma2 = backend_aos_f64::cmul_c(ya[2], Avx512C64x4(_mm512_loadu_pd(tp.add(16))), inverse);
        let ma3 = backend_aos_f64::cmul_c(ya[3], Avx512C64x4(_mm512_loadu_pd(tp.add(32))), inverse);
        let ta = transpose_4x4_c64([ya[0].0, ma1.0, ma2.0, ma3.0]);

        // Pass 1b: cols 4..8
        let yb = backend_aos_f64::bfly4_c(
            Avx512C64x4(_mm512_loadu_pd(sp.add(8))),
            Avx512C64x4(_mm512_loadu_pd(sp.add(24))),
            Avx512C64x4(_mm512_loadu_pd(sp.add(40))),
            Avx512C64x4(_mm512_loadu_pd(sp.add(56))),
            one,
            inverse,
        );
        let mb1 = backend_aos_f64::cmul_c(yb[1], Avx512C64x4(_mm512_loadu_pd(tp.add(8))), inverse);
        let mb2 = backend_aos_f64::cmul_c(yb[2], Avx512C64x4(_mm512_loadu_pd(tp.add(24))), inverse);
        let mb3 = backend_aos_f64::cmul_c(yb[3], Avx512C64x4(_mm512_loadu_pd(tp.add(40))), inverse);
        let tb = transpose_4x4_c64([yb[0].0, mb1.0, mb2.0, mb3.0]);

        backend_aos_f64::bfly8_c(
            [
                Avx512C64x4(ta[0]),
                Avx512C64x4(ta[1]),
                Avx512C64x4(ta[2]),
                Avx512C64x4(ta[3]),
                Avx512C64x4(tb[0]),
                Avx512C64x4(tb[1]),
                Avx512C64x4(tb[2]),
                Avx512C64x4(tb[3]),
            ],
            cv,
            c_alt,
            one,
            inverse,
        )
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 32-point `f64` FFT in 8 ZMM registers (zero stack).
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_32_f64_raw(
    src: *const Complex<f64>,
    dst: *mut Complex<f64>,
    twiddles: &[Complex<f64>; 24],
    inverse: bool,
) {
    let dp = dst.cast::<f64>();

    // SAFETY: caller guarantees `src` and `dst` each span at least 32 `Complex<f64>`.
    unsafe {
        let out = fft_32_f64_regs(src, twiddles, inverse);
        for (k2, &v) in out.iter().enumerate() {
            _mm512_storeu_pd(dp.add(8 * k2), v.0);
        }
    }
}

/// Compute 32-point `f32` FFT into 4 ZMM registers (`Z[0..32]`).
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn fft_32_f32_regs(
    src: *const Complex<f32>,
    twiddles: &[Complex<f32>; 24],
    inverse: bool,
) -> [Avx512C32x8; 4] {
    let sp = src.cast::<f32>();
    let tp = twiddles.as_ptr().cast::<f32>();

    // SAFETY: caller guarantees `src` spans at least 32 `Complex<f32>`.
    unsafe {
        let one512 = Avx512C32x8(_mm512_set1_ps(1.0));
        let y = backend_aos_f32::bfly4_c(
            Avx512C32x8(_mm512_loadu_ps(sp)),
            Avx512C32x8(_mm512_loadu_ps(sp.add(16))),
            Avx512C32x8(_mm512_loadu_ps(sp.add(32))),
            Avx512C32x8(_mm512_loadu_ps(sp.add(48))),
            one512,
            inverse,
        );

        let m1 = backend_aos_f32::cmul_c(y[1], Avx512C32x8(_mm512_loadu_ps(tp)), inverse);
        let m2 = backend_aos_f32::cmul_c(y[2], Avx512C32x8(_mm512_loadu_ps(tp.add(16))), inverse);
        let m3 = backend_aos_f32::cmul_c(y[3], Avx512C32x8(_mm512_loadu_ps(tp.add(32))), inverse);

        let ta = transpose_4x4_c32_ymm([
            _mm512_castps512_ps256(y[0].0),
            _mm512_castps512_ps256(m1.0),
            _mm512_castps512_ps256(m2.0),
            _mm512_castps512_ps256(m3.0),
        ]);
        let tb = transpose_4x4_c32_ymm([
            _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(y[0].0))),
            _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(m1.0))),
            _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(m2.0))),
            _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(m3.0))),
        ]);

        let one256 = _mm256_set1_ps(1.0);
        let out = bfly8_c32_ymm(
            [ta[0], ta[1], ta[2], ta[3], tb[0], tb[1], tb[2], tb[3]],
            one256,
            inverse,
        );

        [
            Avx512C32x8(_mm512_insertf32x8::<1>(
                _mm512_castps256_ps512(out[0]),
                out[1],
            )),
            Avx512C32x8(_mm512_insertf32x8::<1>(
                _mm512_castps256_ps512(out[2]),
                out[3],
            )),
            Avx512C32x8(_mm512_insertf32x8::<1>(
                _mm512_castps256_ps512(out[4]),
                out[5],
            )),
            Avx512C32x8(_mm512_insertf32x8::<1>(
                _mm512_castps256_ps512(out[6]),
                out[7],
            )),
        ]
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 32-point `f32` FFT in 4 ZMM / 8 YMM registers.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_32_f32_raw(
    src: *const Complex<f32>,
    dst: *mut Complex<f32>,
    twiddles: &[Complex<f32>; 24],
    inverse: bool,
) {
    let dp = dst.cast::<f32>();

    // SAFETY: caller guarantees `src` and `dst` each span at least 32 `Complex<f32>`.
    unsafe {
        let out = fft_32_f32_regs(src, twiddles, inverse);
        for (i, &v) in out.iter().enumerate() {
            _mm512_storeu_ps(dp.add(16 * i), v.0);
        }
    }
}

/// Compute 64-point `f64` FFT into 16 ZMM registers (`Z[0..64]`).
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn fft_64_f64_regs(
    src: *const Complex<f64>,
    twiddles: &[Complex<f64>; 56],
    inverse: bool,
) -> [Avx512C64x4; 16] {
    let sp = src.cast::<f64>();
    let tp = twiddles.as_ptr().cast::<f64>();
    let c_s = core::f64::consts::FRAC_1_SQRT_2;

    // SAFETY: caller guarantees `src` spans at least 64 `Complex<f64>`.
    unsafe {
        let one = Avx512C64x4(_mm512_set1_pd(1.0));
        let cv = Avx512C64x4(_mm512_set1_pd(c_s));
        let c_alt = if inverse {
            Avx512C64x4::splat_pair(-c_s, c_s)
        } else {
            Avx512C64x4::splat_pair(c_s, -c_s)
        };

        let mut ya = backend_aos_f64::bfly8_c(
            [
                Avx512C64x4(_mm512_loadu_pd(sp)),
                Avx512C64x4(_mm512_loadu_pd(sp.add(16))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(32))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(48))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(64))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(80))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(96))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(112))),
            ],
            cv,
            c_alt,
            one,
            inverse,
        );
        for (k1, slot) in ya.iter_mut().enumerate().skip(1) {
            let w = Avx512C64x4(_mm512_loadu_pd(tp.add(16 * (k1 - 1))));
            *slot = backend_aos_f64::cmul_c(*slot, w, inverse);
        }
        let t_a_lo = transpose_4x4_c64([ya[0].0, ya[1].0, ya[2].0, ya[3].0]);
        let t_a_hi = transpose_4x4_c64([ya[4].0, ya[5].0, ya[6].0, ya[7].0]);

        let mut yb = backend_aos_f64::bfly8_c(
            [
                Avx512C64x4(_mm512_loadu_pd(sp.add(8))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(24))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(40))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(56))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(72))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(88))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(104))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(120))),
            ],
            cv,
            c_alt,
            one,
            inverse,
        );
        for (k1, slot) in yb.iter_mut().enumerate().skip(1) {
            let w = Avx512C64x4(_mm512_loadu_pd(tp.add(16 * (k1 - 1) + 8)));
            *slot = backend_aos_f64::cmul_c(*slot, w, inverse);
        }
        let t_b_lo = transpose_4x4_c64([yb[0].0, yb[1].0, yb[2].0, yb[3].0]);
        let t_b_hi = transpose_4x4_c64([yb[4].0, yb[5].0, yb[6].0, yb[7].0]);

        let out_lo = backend_aos_f64::bfly8_c(
            [
                Avx512C64x4(t_a_lo[0]),
                Avx512C64x4(t_a_lo[1]),
                Avx512C64x4(t_a_lo[2]),
                Avx512C64x4(t_a_lo[3]),
                Avx512C64x4(t_b_lo[0]),
                Avx512C64x4(t_b_lo[1]),
                Avx512C64x4(t_b_lo[2]),
                Avx512C64x4(t_b_lo[3]),
            ],
            cv,
            c_alt,
            one,
            inverse,
        );
        let out_hi = backend_aos_f64::bfly8_c(
            [
                Avx512C64x4(t_a_hi[0]),
                Avx512C64x4(t_a_hi[1]),
                Avx512C64x4(t_a_hi[2]),
                Avx512C64x4(t_a_hi[3]),
                Avx512C64x4(t_b_hi[0]),
                Avx512C64x4(t_b_hi[1]),
                Avx512C64x4(t_b_hi[2]),
                Avx512C64x4(t_b_hi[3]),
            ],
            cv,
            c_alt,
            one,
            inverse,
        );

        [
            out_lo[0], out_hi[0], out_lo[1], out_hi[1], out_lo[2], out_hi[2], out_lo[3], out_hi[3],
            out_lo[4], out_hi[4], out_lo[5], out_hi[5], out_lo[6], out_hi[6], out_lo[7], out_hi[7],
        ]
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 64-point `f64` FFT in 16 ZMM registers (zero stack).
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_64_f64_raw(
    src: *const Complex<f64>,
    dst: *mut Complex<f64>,
    twiddles: &[Complex<f64>; 56],
    inverse: bool,
) {
    let dp = dst.cast::<f64>();

    // SAFETY: caller guarantees `src` and `dst` each span at least 64 `Complex<f64>`.
    unsafe {
        let out = fft_64_f64_regs(src, twiddles, inverse);
        for (i, &v) in out.iter().enumerate() {
            _mm512_storeu_pd(dp.add(8 * i), v.0);
        }
    }
}

/// Compute 64-point `f32` FFT into 8 ZMM registers (`Z[0..64]`).
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn fft_64_f32_regs(
    src: *const Complex<f32>,
    twiddles: &[Complex<f32>; 56],
    inverse: bool,
) -> [Avx512C32x8; 8] {
    let sp = src.cast::<f32>();
    let tp = twiddles.as_ptr().cast::<f32>();
    let c_s = core::f64::consts::FRAC_1_SQRT_2 as f32;

    // SAFETY: caller guarantees `src` spans at least 64 `Complex<f32>`.
    unsafe {
        let one = Avx512C32x8(_mm512_set1_ps(1.0));
        let cv = Avx512C32x8(_mm512_set1_ps(c_s));
        let c_alt = if inverse {
            Avx512C32x8::splat_pair(-c_s, c_s)
        } else {
            Avx512C32x8::splat_pair(c_s, -c_s)
        };

        let mut y = backend_aos_f32::bfly8_c(
            [
                Avx512C32x8(_mm512_loadu_ps(sp)),
                Avx512C32x8(_mm512_loadu_ps(sp.add(16))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(32))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(48))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(64))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(80))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(96))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(112))),
            ],
            cv,
            c_alt,
            one,
            inverse,
        );
        for (k1, slot) in y.iter_mut().enumerate().skip(1) {
            let w = Avx512C32x8(_mm512_loadu_ps(tp.add(16 * (k1 - 1))));
            *slot = backend_aos_f32::cmul_c(*slot, w, inverse);
        }

        let t = transpose_8x8_c32([
            y[0].0, y[1].0, y[2].0, y[3].0, y[4].0, y[5].0, y[6].0, y[7].0,
        ]);
        backend_aos_f32::bfly8_c(
            [
                Avx512C32x8(t[0]),
                Avx512C32x8(t[1]),
                Avx512C32x8(t[2]),
                Avx512C32x8(t[3]),
                Avx512C32x8(t[4]),
                Avx512C32x8(t[5]),
                Avx512C32x8(t[6]),
                Avx512C32x8(t[7]),
            ],
            cv,
            c_alt,
            one,
            inverse,
        )
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 64-point `f32` FFT in 8 ZMM registers (zero stack).
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_64_f32_raw(
    src: *const Complex<f32>,
    dst: *mut Complex<f32>,
    twiddles: &[Complex<f32>; 56],
    inverse: bool,
) {
    let dp = dst.cast::<f32>();

    // SAFETY: caller guarantees `src` and `dst` each span at least 64 `Complex<f32>`.
    unsafe {
        let out = fft_64_f32_regs(src, twiddles, inverse);
        for (k2, &v) in out.iter().enumerate() {
            _mm512_storeu_ps(dp.add(16 * k2), v.0);
        }
    }
}

/// Compute 128-point `f64` FFT into 32 ZMM registers (`Z[0..128]`).
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn fft_128_f64_regs(
    src: *const Complex<f64>,
    twiddles: &[Complex<f64>; 112],
    inverse: bool,
) -> [Avx512C64x4; 32] {
    let sp = src.cast::<f64>();
    let tp = twiddles.as_ptr().cast::<f64>();
    let c_s = core::f64::consts::FRAC_1_SQRT_2;

    // SAFETY: caller guarantees `src` spans at least 128 `Complex<f64>`.
    unsafe {
        let one = Avx512C64x4(_mm512_set1_pd(1.0));
        let cv = Avx512C64x4(_mm512_set1_pd(c_s));
        let c_alt = if inverse {
            Avx512C64x4::splat_pair(-c_s, c_s)
        } else {
            Avx512C64x4::splat_pair(c_s, -c_s)
        };
        let zero = Avx512C64x4(_mm512_set1_pd(0.0));
        let mut tmp_lo = [zero; 16];
        let mut tmp_hi = [zero; 16];

        for q in 0..4usize {
            let col = 4 * q;
            let mut y = backend_aos_f64::bfly8_c(
                [
                    Avx512C64x4(_mm512_loadu_pd(sp.add(2 * col))),
                    Avx512C64x4(_mm512_loadu_pd(sp.add(2 * (16 + col)))),
                    Avx512C64x4(_mm512_loadu_pd(sp.add(2 * (32 + col)))),
                    Avx512C64x4(_mm512_loadu_pd(sp.add(2 * (48 + col)))),
                    Avx512C64x4(_mm512_loadu_pd(sp.add(2 * (64 + col)))),
                    Avx512C64x4(_mm512_loadu_pd(sp.add(2 * (80 + col)))),
                    Avx512C64x4(_mm512_loadu_pd(sp.add(2 * (96 + col)))),
                    Avx512C64x4(_mm512_loadu_pd(sp.add(2 * (112 + col)))),
                ],
                cv,
                c_alt,
                one,
                inverse,
            );
            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = Avx512C64x4(_mm512_loadu_pd(tp.add(2 * ((k1 - 1) * 16 + col))));
                *slot = backend_aos_f64::cmul_c(*slot, w, inverse);
            }

            let t_lo = transpose_4x4_c64([y[0].0, y[1].0, y[2].0, y[3].0]);
            let t_hi = transpose_4x4_c64([y[4].0, y[5].0, y[6].0, y[7].0]);
            for r in 0..4usize {
                tmp_lo[col + r] = Avx512C64x4(t_lo[r]);
                tmp_hi[col + r] = Avx512C64x4(t_hi[r]);
            }
        }

        let out_lo = backend_aos_f64::bfly16_c(tmp_lo, one, inverse);
        let out_hi = backend_aos_f64::bfly16_c(tmp_hi, one, inverse);

        let mut z = [zero; 32];
        for k2 in 0..16usize {
            z[2 * k2] = out_lo[k2];
            z[2 * k2 + 1] = out_hi[k2];
        }
        z
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 128-point `f64` FFT (`8x16` Cooley–Tukey).
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_128_f64_raw(
    src: *const Complex<f64>,
    dst: *mut Complex<f64>,
    twiddles: &[Complex<f64>; 112],
    inverse: bool,
) {
    let dp = dst.cast::<f64>();

    // SAFETY: caller guarantees `src` and `dst` each span at least 128 `Complex<f64>`.
    unsafe {
        let out = fft_128_f64_regs(src, twiddles, inverse);
        for (i, &v) in out.iter().enumerate() {
            _mm512_storeu_pd(dp.add(8 * i), v.0);
        }
    }
}

/// Compute 128-point `f32` FFT into 16 ZMM registers (`Z[0..128]`).
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn fft_128_f32_regs(
    src: *const Complex<f32>,
    twiddles: &[Complex<f32>; 112],
    inverse: bool,
) -> [Avx512C32x8; 16] {
    let sp = src.cast::<f32>();
    let tp = twiddles.as_ptr().cast::<f32>();
    let c_s = core::f64::consts::FRAC_1_SQRT_2 as f32;

    // SAFETY: caller guarantees `src` spans at least 128 `Complex<f32>`.
    unsafe {
        let one = Avx512C32x8(_mm512_set1_ps(1.0));
        let cv = Avx512C32x8(_mm512_set1_ps(c_s));
        let c_alt = if inverse {
            Avx512C32x8::splat_pair(-c_s, c_s)
        } else {
            Avx512C32x8::splat_pair(c_s, -c_s)
        };

        let mut ya = backend_aos_f32::bfly8_c(
            [
                Avx512C32x8(_mm512_loadu_ps(sp)),
                Avx512C32x8(_mm512_loadu_ps(sp.add(32))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(64))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(96))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(128))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(160))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(192))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(224))),
            ],
            cv,
            c_alt,
            one,
            inverse,
        );
        for (k1, slot) in ya.iter_mut().enumerate().skip(1) {
            let w = Avx512C32x8(_mm512_loadu_ps(tp.add(32 * (k1 - 1))));
            *slot = backend_aos_f32::cmul_c(*slot, w, inverse);
        }
        let ta = transpose_8x8_c32([
            ya[0].0, ya[1].0, ya[2].0, ya[3].0, ya[4].0, ya[5].0, ya[6].0, ya[7].0,
        ]);

        let mut yb = backend_aos_f32::bfly8_c(
            [
                Avx512C32x8(_mm512_loadu_ps(sp.add(16))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(48))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(80))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(112))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(144))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(176))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(208))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(240))),
            ],
            cv,
            c_alt,
            one,
            inverse,
        );
        for (k1, slot) in yb.iter_mut().enumerate().skip(1) {
            let w = Avx512C32x8(_mm512_loadu_ps(tp.add(32 * (k1 - 1) + 16)));
            *slot = backend_aos_f32::cmul_c(*slot, w, inverse);
        }
        let tb = transpose_8x8_c32([
            yb[0].0, yb[1].0, yb[2].0, yb[3].0, yb[4].0, yb[5].0, yb[6].0, yb[7].0,
        ]);

        backend_aos_f32::bfly16_c(
            [
                Avx512C32x8(ta[0]),
                Avx512C32x8(ta[1]),
                Avx512C32x8(ta[2]),
                Avx512C32x8(ta[3]),
                Avx512C32x8(ta[4]),
                Avx512C32x8(ta[5]),
                Avx512C32x8(ta[6]),
                Avx512C32x8(ta[7]),
                Avx512C32x8(tb[0]),
                Avx512C32x8(tb[1]),
                Avx512C32x8(tb[2]),
                Avx512C32x8(tb[3]),
                Avx512C32x8(tb[4]),
                Avx512C32x8(tb[5]),
                Avx512C32x8(tb[6]),
                Avx512C32x8(tb[7]),
            ],
            one,
            inverse,
        )
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 128-point `f32` FFT in 16 ZMM registers (zero stack).
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_128_f32_raw(
    src: *const Complex<f32>,
    dst: *mut Complex<f32>,
    twiddles: &[Complex<f32>; 112],
    inverse: bool,
) {
    let dp = dst.cast::<f32>();

    // SAFETY: caller guarantees `src` and `dst` each span at least 128 `Complex<f32>`.
    unsafe {
        let out = fft_128_f32_regs(src, twiddles, inverse);
        for (k2, &v) in out.iter().enumerate() {
            _mm512_storeu_ps(dp.add(16 * k2), v.0);
        }
    }
}
