//! Extended AVX-512F ZMM codelets: two-stage radix-16x16 `N = 256` and odd-radix
//! (`N = 3, 5, 7, 9, 12, 15`) single and batched (`4x f64` / `8x f32`) in-register kernels.

#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::{
    __m512, __m512d, _mm512_loadu_pd, _mm512_loadu_ps, _mm512_mask_storeu_pd,
    _mm512_mask_storeu_ps, _mm512_maskz_loadu_pd, _mm512_maskz_loadu_ps, _mm512_set1_pd,
    _mm512_set1_ps, _mm512_setr_pd, _mm512_setr_ps, _mm512_storeu_pd, _mm512_storeu_ps,
};

use broomstick_complex::Complex;

use super::super::codelets::ext_tables::{
    PFA12_IN, PFA12_OUT, PFA15_IN, PFA15_OUT, W9_C1, W9_C2, W9_C4, W9_S1, W9_S2, W9_S4,
};
use super::vec::{
    Avx512C32x8, Avx512C64x4, Avx512ComplexVec, transpose_4x4_c64, transpose_8x8_c32,
};
use super::{backend_aos_f32, backend_aos_f64};

// ============================================================================
// N = 256: Two-stage radix-16x16 Cooley-Tukey in ZMM registers (zero MemStack)
// ============================================================================

/// Interleave 4 complex `f64` twiddles from separate `(re[0..4], im[0..4])` slices into a ZMM.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load_tw4_c64(re: *const f64, im: *const f64) -> Avx512C64x4 {
    // SAFETY: caller guarantees `re` and `im` each span at least 4 `f64` values.
    unsafe {
        Avx512C64x4(_mm512_setr_pd(
            *re,
            *im,
            *re.add(1),
            *im.add(1),
            *re.add(2),
            *im.add(2),
            *re.add(3),
            *im.add(3),
        ))
    }
}

/// Interleave 8 complex `f32` twiddles from separate `(re[0..8], im[0..8])` slices into a ZMM.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load_tw8_c32(re: *const f32, im: *const f32) -> Avx512C32x8 {
    // SAFETY: caller guarantees `re` and `im` each span at least 8 `f32` values.
    unsafe {
        Avx512C32x8(_mm512_setr_ps(
            *re,
            *im,
            *re.add(1),
            *im.add(1),
            *re.add(2),
            *im.add(2),
            *re.add(3),
            *im.add(3),
            *re.add(4),
            *im.add(4),
            *re.add(5),
            *im.add(5),
            *re.add(6),
            *im.add(6),
            *re.add(7),
            *im.add(7),
        ))
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 256-point `f64` FFT (`16x16` radix-16
/// Cooley-Tukey in ZMM registers, zero `MemStack` scratch).
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_256_f64_raw(
    src: *const Complex<f64>,
    dst: *mut Complex<f64>,
    tw_re: *const f64,
    tw_im: *const f64,
    inverse: bool,
    scale: Option<f64>,
) {
    let sp = src.cast::<f64>();
    let dp = dst.cast::<f64>();

    // SAFETY: caller guarantees `src`, `dst`, `tw_re`, and `tw_im` each span 256 elements.
    unsafe {
        let one = Avx512C64x4(_mm512_set1_pd(1.0));
        let zero = Avx512C64x4(_mm512_set1_pd(0.0));
        let sv = scale.map(|s| Avx512C64x4(_mm512_set1_pd(s)));

        // Four row-groups (`g = 0..4` covering `k1 = 4*g .. 4*g + 4`), 16 columns each.
        let mut mid = [[zero; 16]; 4];

        for q in 0..4usize {
            let col = 4 * q;
            let mut x = [zero; 16];

            for (n1, slot) in x.iter_mut().enumerate() {
                *slot = Avx512C64x4(_mm512_loadu_pd(sp.add(2 * (16 * n1 + col))));
            }

            let mut y = backend_aos_f64::bfly16_c(x, one, inverse);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let off = 16 * k1 + col;
                let w = load_tw4_c64(tw_re.add(off), tw_im.add(off));
                *slot = backend_aos_f64::cmul_c(*slot, w, inverse);
            }

            for (g, group) in mid.iter_mut().enumerate() {
                let b = 4 * g;
                let t = transpose_4x4_c64([y[b].0, y[b + 1].0, y[b + 2].0, y[b + 3].0]);

                for r in 0..4usize {
                    group[col + r] = Avx512C64x4(t[r]);
                }
            }
        }

        for (g, group) in mid.iter().enumerate() {
            let out = backend_aos_f64::bfly16_c(*group, one, inverse);
            let k1_off = 2 * (4 * g);

            if let Some(s) = sv {
                for (k2, &v) in out.iter().enumerate() {
                    let scaled = v.mul(s);
                    _mm512_storeu_pd(dp.add(32 * k2 + k1_off), scaled.0);
                }
            } else {
                for (k2, &v) in out.iter().enumerate() {
                    _mm512_storeu_pd(dp.add(32 * k2 + k1_off), v.0);
                }
            }
        }
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 256-point `f32` FFT (`16x16` radix-16
/// Cooley-Tukey in ZMM registers, zero `MemStack` scratch).
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_256_f32_raw(
    src: *const Complex<f32>,
    dst: *mut Complex<f32>,
    tw_re: *const f32,
    tw_im: *const f32,
    inverse: bool,
    scale: Option<f32>,
) {
    let sp = src.cast::<f32>();
    let dp = dst.cast::<f32>();

    // SAFETY: caller guarantees `src`, `dst`, `tw_re`, and `tw_im` each span 256 elements.
    unsafe {
        let one = Avx512C32x8(_mm512_set1_ps(1.0));
        let zero = Avx512C32x8(_mm512_set1_ps(0.0));
        let sv = scale.map(|s| Avx512C32x8(_mm512_set1_ps(s)));

        let mut mid_lo = [zero; 16];
        let mut mid_hi = [zero; 16];

        for q in 0..2usize {
            let col = 8 * q;
            let mut x = [zero; 16];

            for (n1, slot) in x.iter_mut().enumerate() {
                *slot = Avx512C32x8(_mm512_loadu_ps(sp.add(2 * (16 * n1 + col))));
            }

            let mut y = backend_aos_f32::bfly16_c(x, one, inverse);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let off = 16 * k1 + col;
                let w = load_tw8_c32(tw_re.add(off), tw_im.add(off));
                *slot = backend_aos_f32::cmul_c(*slot, w, inverse);
            }

            let t_lo = transpose_8x8_c32([
                y[0].0, y[1].0, y[2].0, y[3].0, y[4].0, y[5].0, y[6].0, y[7].0,
            ]);
            let t_hi = transpose_8x8_c32([
                y[8].0, y[9].0, y[10].0, y[11].0, y[12].0, y[13].0, y[14].0, y[15].0,
            ]);

            for r in 0..8usize {
                mid_lo[col + r] = Avx512C32x8(t_lo[r]);
                mid_hi[col + r] = Avx512C32x8(t_hi[r]);
            }
        }

        let out_lo = backend_aos_f32::bfly16_c(mid_lo, one, inverse);
        let out_hi = backend_aos_f32::bfly16_c(mid_hi, one, inverse);

        if let Some(s) = sv {
            for k2 in 0..16usize {
                let base = 32 * k2;
                _mm512_storeu_ps(dp.add(base), out_lo[k2].mul(s).0);
                _mm512_storeu_ps(dp.add(base + 16), out_hi[k2].mul(s).0);
            }
        } else {
            for k2 in 0..16usize {
                let base = 32 * k2;
                _mm512_storeu_ps(dp.add(base), out_lo[k2].0);
                _mm512_storeu_ps(dp.add(base + 16), out_hi[k2].0);
            }
        }
    }
}

// ============================================================================
// Odd-Radix & Small Composite ZMM Codelets: N = 3, 5, 7, 9, 12, 15
// ============================================================================

/// Helper constructing AVX-512 radix-3 constants `(neg_half, s_alt)` for `f64`.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn r3_consts_f64(inverse: bool) -> (Avx512C64x4, Avx512C64x4) {
    let sq3 = 0.866_025_403_784_438_6_f64;
    let s = if inverse { sq3 } else { -sq3 };

    // SAFETY: `avx512f` is enabled on this function.
    unsafe {
        (
            Avx512C64x4::splat_real(-0.5),
            Avx512C64x4::splat_pair(-s, s),
        )
    }
}

/// Helper constructing AVX-512 radix-3 constants `(neg_half, s_alt)` for `f32`.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn r3_consts_f32(inverse: bool) -> (Avx512C32x8, Avx512C32x8) {
    let sq3 = 0.866_025_403_784_438_6_f64 as f32;
    let s = if inverse { sq3 } else { -sq3 };

    // SAFETY: `avx512f` is enabled on this function.
    unsafe {
        (
            Avx512C32x8::splat_real(-0.5),
            Avx512C32x8::splat_pair(-s, s),
        )
    }
}

/// Helper constructing AVX-512 radix-5 constants `(c1, c2, s1, s2, neg_s1, one)` for `f64`.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn r5_consts_f64(
    inverse: bool,
) -> (
    Avx512C64x4,
    Avx512C64x4,
    Avx512C64x4,
    Avx512C64x4,
    Avx512C64x4,
    Avx512C64x4,
) {
    let s1 = if inverse {
        0.951_056_516_295_153_5_f64
    } else {
        -0.951_056_516_295_153_5_f64
    };
    let s2 = if inverse {
        0.587_785_252_292_473_1_f64
    } else {
        -0.587_785_252_292_473_1_f64
    };

    // SAFETY: `avx512f` is enabled on this function.
    unsafe {
        (
            Avx512C64x4::splat_real(0.309_016_994_374_947_45),
            Avx512C64x4::splat_real(-0.809_016_994_374_947_5),
            Avx512C64x4::splat_real(s1),
            Avx512C64x4::splat_real(s2),
            Avx512C64x4::splat_real(-s1),
            Avx512C64x4::splat_real(1.0),
        )
    }
}

/// Helper constructing AVX-512 radix-5 constants `(c1, c2, s1, s2, neg_s1, one)` for `f32`.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn r5_consts_f32(
    inverse: bool,
) -> (
    Avx512C32x8,
    Avx512C32x8,
    Avx512C32x8,
    Avx512C32x8,
    Avx512C32x8,
    Avx512C32x8,
) {
    let s1 = if inverse {
        0.951_056_516_295_153_5_f64 as f32
    } else {
        -(0.951_056_516_295_153_5_f64 as f32)
    };
    let s2 = if inverse {
        0.587_785_252_292_473_1_f64 as f32
    } else {
        -(0.587_785_252_292_473_1_f64 as f32)
    };

    // SAFETY: `avx512f` is enabled on this function.
    unsafe {
        (
            Avx512C32x8::splat_real(0.309_016_994_374_947_45_f64 as f32),
            Avx512C32x8::splat_real(-0.809_016_994_374_947_5_f64 as f32),
            Avx512C32x8::splat_real(s1),
            Avx512C32x8::splat_real(s2),
            Avx512C32x8::splat_real(-s1),
            Avx512C32x8::splat_real(1.0),
        )
    }
}

/// Helper constructing AVX-512 radix-7 constants for `f64`.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn r7_consts_f64(inverse: bool) -> [Avx512C64x4; 9] {
    let s1 = if inverse {
        7.818_314_824_680_298e-1_f64
    } else {
        -7.818_314_824_680_298e-1_f64
    };
    let s2 = if inverse {
        9.749_279_121_818_236e-1_f64
    } else {
        -9.749_279_121_818_236e-1_f64
    };
    let s3 = if inverse {
        4.338_837_391_175_582_3e-1_f64
    } else {
        -4.338_837_391_175_582_3e-1_f64
    };

    // SAFETY: `avx512f` is enabled on this function.
    unsafe {
        [
            Avx512C64x4::splat_real(6.234_898_018_587_336e-1),
            Avx512C64x4::splat_real(-2.225_209_339_563_143_4e-1),
            Avx512C64x4::splat_real(-9.009_688_679_024_19e-1),
            Avx512C64x4::splat_real(s1),
            Avx512C64x4::splat_real(s2),
            Avx512C64x4::splat_real(s3),
            Avx512C64x4::splat_real(-s1),
            Avx512C64x4::splat_real(-s3),
            Avx512C64x4::splat_real(1.0),
        ]
    }
}

/// Helper constructing AVX-512 radix-7 constants for `f32`.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn r7_consts_f32(inverse: bool) -> [Avx512C32x8; 9] {
    let s1 = if inverse {
        7.818_314_824_680_298e-1_f64 as f32
    } else {
        -(7.818_314_824_680_298e-1_f64 as f32)
    };
    let s2 = if inverse {
        9.749_279_121_818_236e-1_f64 as f32
    } else {
        -(9.749_279_121_818_236e-1_f64 as f32)
    };
    let s3 = if inverse {
        4.338_837_391_175_582_3e-1_f64 as f32
    } else {
        -(4.338_837_391_175_582_3e-1_f64 as f32)
    };

    // SAFETY: `avx512f` is enabled on this function.
    unsafe {
        [
            Avx512C32x8::splat_real(6.234_898_018_587_336e-1_f64 as f32),
            Avx512C32x8::splat_real(-2.225_209_339_563_143_4e-1_f64 as f32),
            Avx512C32x8::splat_real(-9.009_688_679_024_19e-1_f64 as f32),
            Avx512C32x8::splat_real(s1),
            Avx512C32x8::splat_real(s2),
            Avx512C32x8::splat_real(s3),
            Avx512C32x8::splat_real(-s1),
            Avx512C32x8::splat_real(-s3),
            Avx512C32x8::splat_real(1.0),
        ]
    }
}

/// Zero-scratch in-register AVX-512F `N = 9` (`3x3` Cooley-Tukey) `f64` codelet.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_9_f64_raw(data: *mut Complex<f64>, inverse: bool) {
    let p = data.cast::<f64>();
    let mask3 = Avx512C64x4::tail_mask(3);

    // SAFETY: caller guarantees `data` spans at least 9 `Complex<f64>`.
    unsafe {
        let (neg_half, s_alt) = r3_consts_f64(inverse);
        let r0 = Avx512C64x4(_mm512_maskz_loadu_pd(mask3, p));
        let r1 = Avx512C64x4(_mm512_maskz_loadu_pd(mask3, p.add(6)));
        let r2 = Avx512C64x4(_mm512_maskz_loadu_pd(mask3, p.add(12)));

        let y = backend_aos_f64::bfly3_c(r0, r1, r2, neg_half, s_alt);

        let w1 = Avx512C64x4(_mm512_setr_pd(
            1.0, 0.0, W9_C1, -W9_S1, W9_C2, -W9_S2, 1.0, 0.0,
        ));
        let w2 = Avx512C64x4(_mm512_setr_pd(
            1.0, 0.0, W9_C2, -W9_S2, W9_C4, -W9_S4, 1.0, 0.0,
        ));
        let m1 = backend_aos_f64::cmul_c(y[1], w1, inverse);
        let m2 = backend_aos_f64::cmul_c(y[2], w2, inverse);

        let zero = _mm512_set1_pd(0.0);
        let t = transpose_4x4_c64([y[0].0, m1.0, m2.0, zero]);
        let out = backend_aos_f64::bfly3_c(
            Avx512C64x4(t[0]),
            Avx512C64x4(t[1]),
            Avx512C64x4(t[2]),
            neg_half,
            s_alt,
        );

        _mm512_mask_storeu_pd(p, mask3, out[0].0);
        _mm512_mask_storeu_pd(p.add(6), mask3, out[1].0);
        _mm512_mask_storeu_pd(p.add(12), mask3, out[2].0);
    }
}

/// Zero-scratch in-register AVX-512F `N = 9` (`3x3` Cooley-Tukey) `f32` codelet.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_9_f32_raw(data: *mut Complex<f32>, inverse: bool) {
    let p = data.cast::<f32>();
    let mask3 = Avx512C32x8::tail_mask(3);

    // SAFETY: caller guarantees `data` spans at least 9 `Complex<f32>`.
    unsafe {
        let (neg_half, s_alt) = r3_consts_f32(inverse);
        let r0 = Avx512C32x8(_mm512_maskz_loadu_ps(mask3, p));
        let r1 = Avx512C32x8(_mm512_maskz_loadu_ps(mask3, p.add(6)));
        let r2 = Avx512C32x8(_mm512_maskz_loadu_ps(mask3, p.add(12)));

        let y = backend_aos_f32::bfly3_c(r0, r1, r2, neg_half, s_alt);

        let w1 = Avx512C32x8(_mm512_setr_ps(
            1.0,
            0.0,
            W9_C1 as f32,
            -(W9_S1 as f32),
            W9_C2 as f32,
            -(W9_S2 as f32),
            1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
        ));
        let w2 = Avx512C32x8(_mm512_setr_ps(
            1.0,
            0.0,
            W9_C2 as f32,
            -(W9_S2 as f32),
            W9_C4 as f32,
            -(W9_S4 as f32),
            1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
        ));
        let m1 = backend_aos_f32::cmul_c(y[1], w1, inverse);
        let m2 = backend_aos_f32::cmul_c(y[2], w2, inverse);

        let z = _mm512_set1_ps(0.0);
        let t = transpose_8x8_c32([y[0].0, m1.0, m2.0, z, z, z, z, z]);
        let out = backend_aos_f32::bfly3_c(
            Avx512C32x8(t[0]),
            Avx512C32x8(t[1]),
            Avx512C32x8(t[2]),
            neg_half,
            s_alt,
        );

        _mm512_mask_storeu_ps(p, mask3, out[0].0);
        _mm512_mask_storeu_ps(p.add(6), mask3, out[1].0);
        _mm512_mask_storeu_ps(p.add(12), mask3, out[2].0);
    }
}

/// Zero-twiddle AVX-512F `N = 12` (`3x4` Good-Thomas PFA) `f64` codelet in 4 ZMM registers.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_12_f64_raw(data: *mut Complex<f64>, inverse: bool) {
    // SAFETY: caller guarantees `data` spans at least 12 `Complex<f64>`.
    unsafe {
        let mut rows = [Avx512C64x4(_mm512_set1_pd(0.0)); 3];

        for r in 0..3usize {
            let idx = PFA12_IN[r];
            let a = *data.add(idx[0]);
            let b = *data.add(idx[1]);
            let c = *data.add(idx[2]);
            let d = *data.add(idx[3]);
            rows[r] = Avx512C64x4(_mm512_setr_pd(
                a.re, a.im, b.re, b.im, c.re, c.im, d.re, d.im,
            ));
        }

        let (neg_half, s_alt) = r3_consts_f64(inverse);
        let one = Avx512C64x4(_mm512_set1_pd(1.0));
        let y = backend_aos_f64::bfly3_c(rows[0], rows[1], rows[2], neg_half, s_alt);

        let t = transpose_4x4_c64([y[0].0, y[1].0, y[2].0, _mm512_set1_pd(0.0)]);
        let out = backend_aos_f64::bfly4_c(
            Avx512C64x4(t[0]),
            Avx512C64x4(t[1]),
            Avx512C64x4(t[2]),
            Avx512C64x4(t[3]),
            one,
            inverse,
        );

        let mut tmp = [[Complex::new(0.0_f64, 0.0_f64); 4]; 4];

        for k2 in 0..4usize {
            _mm512_storeu_pd(tmp[k2].as_mut_ptr().cast::<f64>(), out[k2].0);
        }

        for k1 in 0..3usize {
            for k2 in 0..4usize {
                *data.add(PFA12_OUT[k1][k2]) = tmp[k2][k1];
            }
        }
    }
}

/// Zero-twiddle AVX-512F `N = 12` (`3x4` Good-Thomas PFA) `f32` codelet in ZMM registers.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_12_f32_raw(data: *mut Complex<f32>, inverse: bool) {
    // SAFETY: caller guarantees `data` spans at least 12 `Complex<f32>`.
    unsafe {
        let mut rows = [Avx512C32x8(_mm512_set1_ps(0.0)); 3];

        for r in 0..3usize {
            let idx = PFA12_IN[r];
            let a = *data.add(idx[0]);
            let b = *data.add(idx[1]);
            let c = *data.add(idx[2]);
            let d = *data.add(idx[3]);
            rows[r] = Avx512C32x8(_mm512_setr_ps(
                a.re, a.im, b.re, b.im, c.re, c.im, d.re, d.im, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0,
            ));
        }

        let (neg_half, s_alt) = r3_consts_f32(inverse);
        let one = Avx512C32x8(_mm512_set1_ps(1.0));
        let y = backend_aos_f32::bfly3_c(rows[0], rows[1], rows[2], neg_half, s_alt);

        let z = _mm512_set1_ps(0.0);
        let t = transpose_8x8_c32([y[0].0, y[1].0, y[2].0, z, z, z, z, z]);
        let out = backend_aos_f32::bfly4_c(
            Avx512C32x8(t[0]),
            Avx512C32x8(t[1]),
            Avx512C32x8(t[2]),
            Avx512C32x8(t[3]),
            one,
            inverse,
        );

        let mut tmp = [[Complex::new(0.0_f32, 0.0_f32); 8]; 4];

        for k2 in 0..4usize {
            _mm512_storeu_ps(tmp[k2].as_mut_ptr().cast::<f32>(), out[k2].0);
        }

        for k1 in 0..3usize {
            for k2 in 0..4usize {
                *data.add(PFA12_OUT[k1][k2]) = tmp[k2][k1];
            }
        }
    }
}

/// Zero-twiddle AVX-512F `N = 15` (`3x5` Good-Thomas PFA) `f64` codelet in ZMM registers.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_15_f64_raw(data: *mut Complex<f64>, inverse: bool) {
    // SAFETY: caller guarantees `data` spans at least 15 `Complex<f64>`.
    unsafe {
        let mut lo = [Avx512C64x4(_mm512_set1_pd(0.0)); 3];
        let mut hi = [Avx512C64x4(_mm512_set1_pd(0.0)); 3];

        for r in 0..3usize {
            let idx = PFA15_IN[r];
            let a = *data.add(idx[0]);
            let b = *data.add(idx[1]);
            let c = *data.add(idx[2]);
            let d = *data.add(idx[3]);
            let e = *data.add(idx[4]);
            lo[r] = Avx512C64x4(_mm512_setr_pd(
                a.re, a.im, b.re, b.im, c.re, c.im, d.re, d.im,
            ));
            hi[r] = Avx512C64x4(_mm512_setr_pd(e.re, e.im, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
        }

        let (neg_half, s_alt) = r3_consts_f64(inverse);
        let y_lo = backend_aos_f64::bfly3_c(lo[0], lo[1], lo[2], neg_half, s_alt);
        let y_hi = backend_aos_f64::bfly3_c(hi[0], hi[1], hi[2], neg_half, s_alt);

        let zero = _mm512_set1_pd(0.0);
        let t_lo = transpose_4x4_c64([y_lo[0].0, y_lo[1].0, y_lo[2].0, zero]);
        let t_hi = transpose_4x4_c64([y_hi[0].0, y_hi[1].0, y_hi[2].0, zero]);

        let (c1, c2, s1, s2, neg_s1, one) = r5_consts_f64(inverse);
        let out = backend_aos_f64::bfly5_c(
            [
                Avx512C64x4(t_lo[0]),
                Avx512C64x4(t_lo[1]),
                Avx512C64x4(t_lo[2]),
                Avx512C64x4(t_lo[3]),
                Avx512C64x4(t_hi[0]),
            ],
            c1,
            c2,
            s1,
            s2,
            neg_s1,
            one,
        );

        let mut tmp = [[Complex::new(0.0_f64, 0.0_f64); 4]; 5];

        for k2 in 0..5usize {
            _mm512_storeu_pd(tmp[k2].as_mut_ptr().cast::<f64>(), out[k2].0);
        }

        for k1 in 0..3usize {
            for k2 in 0..5usize {
                *data.add(PFA15_OUT[k1][k2]) = tmp[k2][k1];
            }
        }
    }
}

/// Zero-twiddle AVX-512F `N = 15` (`3x5` Good-Thomas PFA) `f32` codelet in ZMM registers.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_15_f32_raw(data: *mut Complex<f32>, inverse: bool) {
    // SAFETY: caller guarantees `data` spans at least 15 `Complex<f32>`.
    unsafe {
        let mut rows = [Avx512C32x8(_mm512_set1_ps(0.0)); 3];

        for r in 0..3usize {
            let idx = PFA15_IN[r];
            let a = *data.add(idx[0]);
            let b = *data.add(idx[1]);
            let c = *data.add(idx[2]);
            let d = *data.add(idx[3]);
            let e = *data.add(idx[4]);
            rows[r] = Avx512C32x8(_mm512_setr_ps(
                a.re, a.im, b.re, b.im, c.re, c.im, d.re, d.im, e.re, e.im, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0,
            ));
        }

        let (neg_half, s_alt) = r3_consts_f32(inverse);
        let y = backend_aos_f32::bfly3_c(rows[0], rows[1], rows[2], neg_half, s_alt);

        let z = _mm512_set1_ps(0.0);
        let t = transpose_8x8_c32([y[0].0, y[1].0, y[2].0, z, z, z, z, z]);

        let (c1, c2, s1, s2, neg_s1, one) = r5_consts_f32(inverse);
        let out = backend_aos_f32::bfly5_c(
            [
                Avx512C32x8(t[0]),
                Avx512C32x8(t[1]),
                Avx512C32x8(t[2]),
                Avx512C32x8(t[3]),
                Avx512C32x8(t[4]),
            ],
            c1,
            c2,
            s1,
            s2,
            neg_s1,
            one,
        );

        let mut tmp = [[Complex::new(0.0_f32, 0.0_f32); 8]; 5];

        for k2 in 0..5usize {
            _mm512_storeu_ps(tmp[k2].as_mut_ptr().cast::<f32>(), out[k2].0);
        }

        for k1 in 0..3usize {
            for k2 in 0..5usize {
                *data.add(PFA15_OUT[k1][k2]) = tmp[k2][k1];
            }
        }
    }
}

/// Vectorized 4-wide `f64` ZMM batched radix-`{3, 5, 7}` kernel processing `4` contiguous
/// length-`N` transforms simultaneously via `load_deinterleaved{3,5,7}` + ZMM `bfly{3,5,7}_c`.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_prime_batch_f64_raw(
    data: *mut Complex<f64>,
    len: usize,
    batch: usize,
    inverse: bool,
    scale: Option<f64>,
) -> usize {
    let groups = batch / 4;
    if groups == 0 {
        return 0;
    }

    // SAFETY: caller guarantees `data` spans `batch * len` `Complex<f64>` elements.
    unsafe {
        let sv = scale.map(|s| Avx512C64x4(_mm512_set1_pd(s)));

        match len {
            3 => {
                let (neg_half, s_alt) = r3_consts_f64(inverse);

                for g in 0..groups {
                    let ptr = data.add(g * 4 * 3);
                    let v = Avx512C64x4::load_deinterleaved3(ptr);
                    let mut y = backend_aos_f64::bfly3_c(v[0], v[1], v[2], neg_half, s_alt);

                    if let Some(s) = sv {
                        for slot in &mut y {
                            *slot = slot.mul(s);
                        }
                    }

                    store_interleaved_f64::<3>(ptr, &y);
                }
            }
            5 => {
                let (c1, c2, s1, s2, neg_s1, one) = r5_consts_f64(inverse);

                for g in 0..groups {
                    let ptr = data.add(g * 4 * 5);
                    let v = Avx512C64x4::load_deinterleaved5(ptr);
                    let mut y = backend_aos_f64::bfly5_c(v, c1, c2, s1, s2, neg_s1, one);

                    if let Some(s) = sv {
                        for slot in &mut y {
                            *slot = slot.mul(s);
                        }
                    }

                    store_interleaved_f64::<5>(ptr, &y);
                }
            }
            7 => {
                let [c1, c2, c3, s1, s2, s3, neg_s1, neg_s3, one] = r7_consts_f64(inverse);

                for g in 0..groups {
                    let ptr = data.add(g * 4 * 7);
                    let v = Avx512C64x4::load_deinterleaved7(ptr);
                    let mut y =
                        backend_aos_f64::bfly7_c(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3, one);

                    if let Some(s) = sv {
                        for slot in &mut y {
                            *slot = slot.mul(s);
                        }
                    }

                    store_interleaved_f64::<7>(ptr, &y);
                }
            }
            _ => return 0,
        }
    }

    groups * 4
}

/// Vectorized 8-wide `f32` ZMM batched radix-`{3, 5, 7}` kernel processing `8` contiguous
/// length-`N` transforms simultaneously via `load_deinterleaved{3,5,7}` + ZMM `bfly{3,5,7}_c`.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_prime_batch_f32_raw(
    data: *mut Complex<f32>,
    len: usize,
    batch: usize,
    inverse: bool,
    scale: Option<f32>,
) -> usize {
    let groups = batch / 8;
    if groups == 0 {
        return 0;
    }

    // SAFETY: caller guarantees `data` spans `batch * len` `Complex<f32>` elements.
    unsafe {
        let sv = scale.map(|s| Avx512C32x8(_mm512_set1_ps(s)));

        match len {
            3 => {
                let (neg_half, s_alt) = r3_consts_f32(inverse);

                for g in 0..groups {
                    let ptr = data.add(g * 8 * 3);
                    let v = Avx512C32x8::load_deinterleaved3(ptr);
                    let mut y = backend_aos_f32::bfly3_c(v[0], v[1], v[2], neg_half, s_alt);

                    if let Some(s) = sv {
                        for slot in &mut y {
                            *slot = slot.mul(s);
                        }
                    }

                    store_interleaved_f32::<3>(ptr, &y);
                }
            }
            5 => {
                let (c1, c2, s1, s2, neg_s1, one) = r5_consts_f32(inverse);

                for g in 0..groups {
                    let ptr = data.add(g * 8 * 5);
                    let v = Avx512C32x8::load_deinterleaved5(ptr);
                    let mut y = backend_aos_f32::bfly5_c(v, c1, c2, s1, s2, neg_s1, one);

                    if let Some(s) = sv {
                        for slot in &mut y {
                            *slot = slot.mul(s);
                        }
                    }

                    store_interleaved_f32::<5>(ptr, &y);
                }
            }
            7 => {
                let [c1, c2, c3, s1, s2, s3, neg_s1, neg_s3, one] = r7_consts_f32(inverse);

                for g in 0..groups {
                    let ptr = data.add(g * 8 * 7);
                    let v = Avx512C32x8::load_deinterleaved7(ptr);
                    let mut y =
                        backend_aos_f32::bfly7_c(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3, one);

                    if let Some(s) = sv {
                        for slot in &mut y {
                            *slot = slot.mul(s);
                        }
                    }

                    store_interleaved_f32::<7>(ptr, &y);
                }
            }
            _ => return 0,
        }
    }

    groups * 8
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn store_interleaved_f64<const R: usize>(dst: *mut Complex<f64>, regs: &[Avx512C64x4; R]) {
    let mut tmp = [[Complex::new(0.0_f64, 0.0_f64); 4]; R];

    // SAFETY: caller guarantees `dst` spans `4 * R` `Complex<f64>` elements.
    unsafe {
        for r in 0..R {
            _mm512_storeu_pd(tmp[r].as_mut_ptr().cast::<f64>(), regs[r].0);
        }

        for lane in 0..4usize {
            let base = lane * R;

            for (r, row) in tmp.iter().enumerate() {
                *dst.add(base + r) = row[lane];
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn store_interleaved_f32<const R: usize>(dst: *mut Complex<f32>, regs: &[Avx512C32x8; R]) {
    let mut tmp = [[Complex::new(0.0_f32, 0.0_f32); 8]; R];

    // SAFETY: caller guarantees `dst` spans `8 * R` `Complex<f32>` elements.
    unsafe {
        for r in 0..R {
            _mm512_storeu_ps(tmp[r].as_mut_ptr().cast::<f32>(), regs[r].0);
        }

        for lane in 0..8usize {
            let base = lane * R;

            for (r, row) in tmp.iter().enumerate() {
                *dst.add(base + r) = row[lane];
            }
        }
    }
}

/// Suppress unused type alias warnings if `_mm512` helpers are refactored.
const _: () = {
    let _ = core::mem::size_of::<__m512>();
    let _ = core::mem::size_of::<__m512d>();
};
