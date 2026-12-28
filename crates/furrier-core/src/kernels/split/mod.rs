//! Split-complex (SoA) 1D FFT kernels operating natively on separate `(re, im)` slices.
//!
//! Backed by [`super::simd::SimdVec`] across `aarch64` NEON, `x86_64` AVX-512F / AVX2+FMA, and
//! `wasm32` `simd128`, with a portable fallback when `feature = "simd"` is disabled.

#![deny(unsafe_op_in_unsafe_fn)]

use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::assume_init_slice_mut;
use super::portable::{cmul, cmul_dir, radix5_butterfly, radix7_butterfly, radix8_butterfly};

// ============================================================================
// Small Zero-Scratch SoA Codelets (N = 2, 3, 4, 5, 7, 8, 16, 32, 64, 128)
// ============================================================================

#[inline(always)]
pub(crate) fn fft_2<F: Float>(re: &mut [F], im: &mut [F]) {
    let ar = re[0];
    let ai = im[0];
    let br = re[1];
    let bi = im[1];

    re[0] = ar + br;
    im[0] = ai + bi;
    re[1] = ar - br;
    im[1] = ai - bi;
}

#[inline(always)]
pub(crate) fn fft_3<F: Float>(re: &mut [F], im: &mut [F], inverse: bool) {
    let neg_half = F::from_f64(-0.5);
    let sqrt3_2 = F::from_f64(0.866_025_403_784_438_6);
    let s = if inverse { sqrt3_2 } else { -sqrt3_2 };

    let v0r = re[0];
    let v0i = im[0];
    let v1r = re[1];
    let v1i = im[1];
    let v2r = re[2];
    let v2i = im[2];

    let t1r = v1r + v2r;
    let t1i = v1i + v2i;
    let t2r = v1r - v2r;
    let t2i = v1i - v2i;

    let m1r = neg_half.mul_add(t1r, v0r);
    let m1i = neg_half.mul_add(t1i, v0i);
    let m2r = (-s) * t2i;
    let m2i = s * t2r;

    re[0] = v0r + t1r;
    im[0] = v0i + t1i;
    re[1] = m1r + m2r;
    im[1] = m1i + m2i;
    re[2] = m1r - m2r;
    im[2] = m1i - m2i;
}

#[inline(always)]
fn bfly4_soa<F: Float>(
    v0: Complex<F>,
    v1: Complex<F>,
    v2: Complex<F>,
    v3: Complex<F>,
    inverse: bool,
) -> [Complex<F>; 4] {
    let t0 = v0 + v2;
    let t1 = v0 - v2;
    let t2 = v1 + v3;
    let t3 = v1 - v3;

    let rot = if inverse {
        Complex::new(-t3.im, t3.re)
    } else {
        Complex::new(t3.im, -t3.re)
    };

    [t0 + t2, t1 + rot, t0 - t2, t1 - rot]
}

#[inline(always)]
pub(crate) fn fft_4<F: Float>(re: &mut [F], im: &mut [F], inverse: bool) {
    let y = bfly4_soa(
        Complex::new(re[0], im[0]),
        Complex::new(re[1], im[1]),
        Complex::new(re[2], im[2]),
        Complex::new(re[3], im[3]),
        inverse,
    );

    for (i, &val) in y.iter().enumerate() {
        re[i] = val.re;
        im[i] = val.im;
    }
}

#[inline(always)]
pub(crate) fn fft_5<F: Float>(re: &mut [F], im: &mut [F], inverse: bool) {
    let c1 = F::from_f64(0.309_016_994_374_947_45);
    let c2 = F::from_f64(-0.809_016_994_374_947_5);
    let s1_abs = F::from_f64(0.951_056_516_295_153_5);
    let s2_abs = F::from_f64(0.587_785_252_292_473_1);
    let (s1, s2) = if inverse {
        (s1_abs, s2_abs)
    } else {
        (-s1_abs, -s2_abs)
    };

    let y = radix5_butterfly(
        Complex::new(re[0], im[0]),
        Complex::new(re[1], im[1]),
        Complex::new(re[2], im[2]),
        Complex::new(re[3], im[3]),
        Complex::new(re[4], im[4]),
        c1,
        c2,
        s1,
        s2,
    );

    for (i, &val) in y.iter().enumerate() {
        re[i] = val.re;
        im[i] = val.im;
    }
}

#[inline(always)]
pub(crate) fn fft_7<F: Float>(re: &mut [F], im: &mut [F], inverse: bool) {
    let c1 = F::from_f64(6.234_898_018_587_336e-1);
    let c2 = F::from_f64(-2.225_209_339_563_143_4e-1);
    let c3 = F::from_f64(-9.009_688_679_024_19e-1);
    let s1_abs = F::from_f64(7.818_314_824_680_298e-1);
    let s2_abs = F::from_f64(9.749_279_121_818_236e-1);
    let s3_abs = F::from_f64(4.338_837_391_175_582_3e-1);
    let (s1, s2, s3) = if inverse {
        (s1_abs, s2_abs, s3_abs)
    } else {
        (-s1_abs, -s2_abs, -s3_abs)
    };

    let y = radix7_butterfly(
        Complex::new(re[0], im[0]),
        Complex::new(re[1], im[1]),
        Complex::new(re[2], im[2]),
        Complex::new(re[3], im[3]),
        Complex::new(re[4], im[4]),
        Complex::new(re[5], im[5]),
        Complex::new(re[6], im[6]),
        c1,
        c2,
        c3,
        s1,
        s2,
        s3,
    );

    for (i, &val) in y.iter().enumerate() {
        re[i] = val.re;
        im[i] = val.im;
    }
}

#[inline(always)]
pub(crate) fn fft_8<F: Float>(re: &mut [F], im: &mut [F], inverse: bool) {
    let c = F::from_f64(core::f64::consts::FRAC_1_SQRT_2);
    let y = radix8_butterfly(
        Complex::new(re[0], im[0]),
        Complex::new(re[1], im[1]),
        Complex::new(re[2], im[2]),
        Complex::new(re[3], im[3]),
        Complex::new(re[4], im[4]),
        Complex::new(re[5], im[5]),
        Complex::new(re[6], im[6]),
        Complex::new(re[7], im[7]),
        c,
        -c,
        inverse,
    );

    for (i, &val) in y.iter().enumerate() {
        re[i] = val.re;
        im[i] = val.im;
    }
}

#[inline]
pub(crate) fn fft_16<F: Float>(re: &mut [F], im: &mut [F], inverse: bool) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_small::try_fft_16(re, im, inverse) {
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_small::try_fft_16(re, im, inverse) {
            return;
        }
    }

    fft_16_portable(re, im, inverse);
}

fn fft_16_portable<F: Float>(re: &mut [F], im: &mut [F], inverse: bool) {
    let c8 = F::from_f64(0.923_879_532_511_286_7);
    let s8 = F::from_f64(0.382_683_432_365_089_8);
    let sq = F::from_f64(core::f64::consts::FRAC_1_SQRT_2);

    let (w1, w2, w3, w6, w9) = if inverse {
        (
            Complex::new(c8, s8),
            Complex::new(sq, sq),
            Complex::new(s8, c8),
            Complex::new(-sq, sq),
            Complex::new(-c8, -s8),
        )
    } else {
        (
            Complex::new(c8, -s8),
            Complex::new(sq, -sq),
            Complex::new(s8, -c8),
            Complex::new(-sq, -sq),
            Complex::new(-c8, s8),
        )
    };

    let c0 = bfly4_soa(
        Complex::new(re[0], im[0]),
        Complex::new(re[4], im[4]),
        Complex::new(re[8], im[8]),
        Complex::new(re[12], im[12]),
        inverse,
    );
    let c1 = bfly4_soa(
        Complex::new(re[1], im[1]),
        Complex::new(re[5], im[5]),
        Complex::new(re[9], im[9]),
        Complex::new(re[13], im[13]),
        inverse,
    );
    let c2 = bfly4_soa(
        Complex::new(re[2], im[2]),
        Complex::new(re[6], im[6]),
        Complex::new(re[10], im[10]),
        Complex::new(re[14], im[14]),
        inverse,
    );
    let c3 = bfly4_soa(
        Complex::new(re[3], im[3]),
        Complex::new(re[7], im[7]),
        Complex::new(re[11], im[11]),
        Complex::new(re[15], im[15]),
        inverse,
    );

    let r0 = bfly4_soa(c0[0], c1[0], c2[0], c3[0], inverse);
    let r1 = bfly4_soa(
        c0[1],
        cmul(c1[1], w1),
        cmul(c2[1], w2),
        cmul(c3[1], w3),
        inverse,
    );
    let r2 = bfly4_soa(
        c0[2],
        cmul(c1[2], w2),
        if inverse {
            Complex::new(-c2[2].im, c2[2].re)
        } else {
            Complex::new(c2[2].im, -c2[2].re)
        },
        cmul(c3[2], w6),
        inverse,
    );
    let r3 = bfly4_soa(
        c0[3],
        cmul(c1[3], w3),
        cmul(c2[3], w6),
        cmul(c3[3], w9),
        inverse,
    );

    let rows = [r0, r1, r2, r3];
    for k2 in 0..4usize {
        for (k1, row) in rows.iter().enumerate() {
            let v = row[k2];
            re[k1 + 4 * k2] = v.re;
            im[k1 + 4 * k2] = v.im;
        }
    }
}

#[inline]
pub(crate) fn fft_32<F: Float>(
    re: &mut [F],
    im: &mut [F],
    twiddles: &[Complex<F>; 24],
    inverse: bool,
) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_small::try_fft_32(re, im, twiddles, inverse) {
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_small::try_fft_32(re, im, twiddles, inverse) {
            return;
        }
    }

    fft_32_portable(re, im, twiddles, inverse);
}

fn fft_32_portable<F: Float>(
    re: &mut [F],
    im: &mut [F],
    twiddles: &[Complex<F>; 24],
    inverse: bool,
) {
    let mut rows_re = [[F::ZERO; 8]; 4];
    let mut rows_im = [[F::ZERO; 8]; 4];

    for n2 in 0..8usize {
        let [y0, y1, y2, y3] = bfly4_soa(
            Complex::new(re[n2], im[n2]),
            Complex::new(re[8 + n2], im[8 + n2]),
            Complex::new(re[16 + n2], im[16 + n2]),
            Complex::new(re[24 + n2], im[24 + n2]),
            inverse,
        );

        rows_re[0][n2] = y0.re;
        rows_im[0][n2] = y0.im;

        let z1 = if n2 == 0 {
            y1
        } else {
            cmul_dir(y1, twiddles[n2], inverse)
        };
        let z2 = if n2 == 0 {
            y2
        } else {
            cmul_dir(y2, twiddles[8 + n2], inverse)
        };
        let z3 = if n2 == 0 {
            y3
        } else {
            cmul_dir(y3, twiddles[16 + n2], inverse)
        };

        rows_re[1][n2] = z1.re;
        rows_im[1][n2] = z1.im;
        rows_re[2][n2] = z2.re;
        rows_im[2][n2] = z2.im;
        rows_re[3][n2] = z3.re;
        rows_im[3][n2] = z3.im;
    }

    for k1 in 0..4usize {
        fft_8(&mut rows_re[k1], &mut rows_im[k1], inverse);

        for k2 in 0..8usize {
            re[k1 + 4 * k2] = rows_re[k1][k2];
            im[k1 + 4 * k2] = rows_im[k1][k2];
        }
    }
}

#[inline]
pub(crate) fn fft_64<F: Float>(
    re: &mut [F],
    im: &mut [F],
    twiddles: &[Complex<F>; 56],
    inverse: bool,
) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_small::try_fft_64(re, im, twiddles, inverse) {
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_small::try_fft_64(re, im, twiddles, inverse) {
            return;
        }
    }

    fft_64_portable(re, im, twiddles, inverse);
}

fn fft_64_portable<F: Float>(
    re: &mut [F],
    im: &mut [F],
    twiddles: &[Complex<F>; 56],
    inverse: bool,
) {
    let c = F::from_f64(core::f64::consts::FRAC_1_SQRT_2);
    let mut rows_re = [[F::ZERO; 8]; 8];
    let mut rows_im = [[F::ZERO; 8]; 8];

    for n2 in 0..8usize {
        let y = radix8_butterfly(
            Complex::new(re[n2], im[n2]),
            Complex::new(re[8 + n2], im[8 + n2]),
            Complex::new(re[16 + n2], im[16 + n2]),
            Complex::new(re[24 + n2], im[24 + n2]),
            Complex::new(re[32 + n2], im[32 + n2]),
            Complex::new(re[40 + n2], im[40 + n2]),
            Complex::new(re[48 + n2], im[48 + n2]),
            Complex::new(re[56 + n2], im[56 + n2]),
            c,
            -c,
            inverse,
        );

        rows_re[0][n2] = y[0].re;
        rows_im[0][n2] = y[0].im;

        for k1 in 1..8usize {
            let z = if n2 == 0 {
                y[k1]
            } else {
                cmul_dir(y[k1], twiddles[(k1 - 1) * 8 + n2], inverse)
            };

            rows_re[k1][n2] = z.re;
            rows_im[k1][n2] = z.im;
        }
    }

    for k1 in 0..8usize {
        fft_8(&mut rows_re[k1], &mut rows_im[k1], inverse);

        for k2 in 0..8usize {
            re[k1 + 8 * k2] = rows_re[k1][k2];
            im[k1 + 8 * k2] = rows_im[k1][k2];
        }
    }
}

#[inline]
pub(crate) fn fft_128<F: Float>(
    re: &mut [F],
    im: &mut [F],
    twiddles: &[Complex<F>; 112],
    inverse: bool,
) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_small::try_fft_128(re, im, twiddles, inverse) {
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_small::try_fft_128(re, im, twiddles, inverse) {
            return;
        }
    }

    fft_128_portable(re, im, twiddles, inverse);
}

fn fft_128_portable<F: Float>(
    re: &mut [F],
    im: &mut [F],
    twiddles: &[Complex<F>; 112],
    inverse: bool,
) {
    let c = F::from_f64(core::f64::consts::FRAC_1_SQRT_2);
    let mut rows_re = [[F::ZERO; 16]; 8];
    let mut rows_im = [[F::ZERO; 16]; 8];

    for n2 in 0..16usize {
        let y = radix8_butterfly(
            Complex::new(re[n2], im[n2]),
            Complex::new(re[16 + n2], im[16 + n2]),
            Complex::new(re[32 + n2], im[32 + n2]),
            Complex::new(re[48 + n2], im[48 + n2]),
            Complex::new(re[64 + n2], im[64 + n2]),
            Complex::new(re[80 + n2], im[80 + n2]),
            Complex::new(re[96 + n2], im[96 + n2]),
            Complex::new(re[112 + n2], im[112 + n2]),
            c,
            -c,
            inverse,
        );

        rows_re[0][n2] = y[0].re;
        rows_im[0][n2] = y[0].im;

        for k1 in 1..8usize {
            let z = if n2 == 0 {
                y[k1]
            } else {
                cmul_dir(y[k1], twiddles[(k1 - 1) * 16 + n2], inverse)
            };

            rows_re[k1][n2] = z.re;
            rows_im[k1][n2] = z.im;
        }
    }

    for k1 in 0..8usize {
        fft_16_portable(&mut rows_re[k1], &mut rows_im[k1], inverse);

        for k2 in 0..16usize {
            re[k1 + 8 * k2] = rows_re[k1][k2];
            im[k1 + 8 * k2] = rows_im[k1][k2];
        }
    }
}

mod portable_stages;
use portable_stages::*;
pub(crate) use portable_stages::{SplitDstUninit, SplitSrc, SplitStageParams};

// ============================================================================
// Public(crate) Dispatchers (Unified NEON / AVX2+FMA / WASM simd128 + Portable)
// ============================================================================

macro_rules! dispatch_split_stage {
    ($fn_name:ident, $try_simd:ident, $portable:ident) => {
        #[inline]
        pub(crate) fn $fn_name<F: Float>(
            src: SplitSrc<'_, F>,
            dst: SplitDstUninit<'_, F>,
            params: SplitStageParams<'_, F>,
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
                if simd_split::$try_simd(
                    src.re,
                    src.im,
                    dst.re,
                    dst.im,
                    params.m,
                    params.stride,
                    params.twiddles,
                    params.inverse,
                ) {
                    return;
                }
            }

            $portable(src, dst, params);
        }
    };
}

dispatch_split_stage!(stage_radix2, try_stage_radix2, stage_radix2_portable);
dispatch_split_stage!(stage_radix3, try_stage_radix3, stage_radix3_portable);
dispatch_split_stage!(stage_radix4, try_stage_radix4, stage_radix4_portable);
dispatch_split_stage!(stage_radix5, try_stage_radix5, stage_radix5_portable);
dispatch_split_stage!(stage_radix7, try_stage_radix7, stage_radix7_portable);
dispatch_split_stage!(stage_radix8, try_stage_radix8, stage_radix8_portable);
dispatch_split_stage!(stage_radix16, try_stage_radix16, stage_radix16_portable);
dispatch_split_stage!(
    dif_split_radix4,
    try_dif_split_radix4,
    dif_split_radix4_portable
);
dispatch_split_stage!(
    dif_split_radix8,
    try_dif_split_radix8,
    dif_split_radix8_portable
);

/// Interleave `radix` initialized SoA rows (`src_re[p * stride + q]`) into `dst[radix * q + p]`.
///
/// # Safety
/// Every element `src_re[p * stride + q]` and `src_im[p * stride + q]` for `p in 0..radix`,
/// `q in 0..m` must be initialized.
pub(crate) unsafe fn dif_interleave_split<F: Float>(
    src_re: &[MaybeUninit<F>],
    src_im: &[MaybeUninit<F>],
    dst_re: &mut [F],
    dst_im: &mut [F],
    radix: usize,
    m: usize,
    stride: usize,
) {
    assert!(radix == 4 || radix == 8);
    assert!(src_re.len() >= (radix - 1) * stride + m && src_im.len() >= (radix - 1) * stride + m);
    assert!(dst_re.len() >= radix * m && dst_im.len() >= radix * m);

    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        // SAFETY: bounds checked above and caller guarantees `0..radix` x `0..m` initialized.
        if unsafe {
            simd_split::try_dif_interleave_split(src_re, src_im, dst_re, dst_im, radix, m, stride)
        } {
            return;
        }
    }

    let sr = src_re.as_ptr().cast::<F>();
    let si = src_im.as_ptr().cast::<F>();

    match radix {
        4 => {
            for q in 0..m {
                let base = 4 * q;
                // SAFETY: caller guarantees `p * stride + q` is initialized for `p in 0..4, q < m`.
                unsafe {
                    dst_re[base] = *sr.add(q);
                    dst_re[base + 1] = *sr.add(stride + q);
                    dst_re[base + 2] = *sr.add(2 * stride + q);
                    dst_re[base + 3] = *sr.add(3 * stride + q);

                    dst_im[base] = *si.add(q);
                    dst_im[base + 1] = *si.add(stride + q);
                    dst_im[base + 2] = *si.add(2 * stride + q);
                    dst_im[base + 3] = *si.add(3 * stride + q);
                }
            }
        }
        8 => {
            for q in 0..m {
                let base = 8 * q;
                // SAFETY: caller guarantees `p * stride + q` is initialized for `p in 0..8, q < m`.
                unsafe {
                    for p in 0..8usize {
                        dst_re[base + p] = *sr.add(p * stride + q);
                        dst_im[base + p] = *si.add(p * stride + q);
                    }
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Multiply split `(re[i], im[i])` by `twiddles[i]` (conjugated when `inverse` is `true`).
#[inline]
pub(crate) fn cmul_split_by_complex_dir<F: Float>(
    re: &mut [F],
    im: &mut [F],
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    let n = re.len().min(im.len()).min(twiddles.len());

    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd_split::try_cmul_split_by_complex_dir(
            &mut re[..n],
            &mut im[..n],
            &twiddles[..n],
            inverse,
        ) {
            return;
        }
    }

    for i in 0..n {
        let z = cmul_dir(Complex::new(re[i], im[i]), twiddles[i], inverse);
        re[i] = z.re;
        im[i] = z.im;
    }
}

/// Scale split `(re, im)` slices in place by `scale` using contiguous SIMD when available.
#[inline]
pub(crate) fn scale_slice<F: Float>(re: &mut [F], im: &mut [F], scale: F) {
    debug_assert_eq!(re.len(), im.len());

    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd_split::try_scale_slice(re, im, scale) {
            return;
        }
    }

    for v in re.iter_mut() {
        *v *= scale;
    }

    for v in im.iter_mut() {
        *v *= scale;
    }
}

/// Pack split `(re, im)` slices into interleaved `dst`, returning the initialized slice.
#[inline]
pub(crate) fn pack_split_to_complex<'a, F: Float>(
    re: &[F],
    im: &[F],
    dst: &'a mut [MaybeUninit<Complex<F>>],
) -> &'a mut [Complex<F>] {
    let n = re.len();
    assert!(im.len() == n && dst.len() == n);

    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd_split::try_pack_split_to_complex(re, im, dst) {
            // SAFETY: `try_pack_split_to_complex` initializes all `n` elements.
            return unsafe { assume_init_slice_mut(dst) };
        }
    }

    for ((d, &r), &i) in dst.iter_mut().zip(re.iter()).zip(im.iter()) {
        d.write(Complex::new(r, i));
    }

    // SAFETY: all `n` elements of `dst` were initialized above.
    unsafe { assume_init_slice_mut(dst) }
}

/// Unpack interleaved `src` back into split `(re, im)` slices.
#[inline]
pub(crate) fn unpack_complex_to_split<F: Float>(src: &[Complex<F>], re: &mut [F], im: &mut [F]) {
    let n = src.len();
    assert!(re.len() == n && im.len() == n);

    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd_split::try_unpack_complex_to_split(src, re, im) {
            return;
        }
    }

    for ((&z, r), i) in src.iter().zip(re.iter_mut()).zip(im.iter_mut()) {
        *r = z.re;
        *i = z.im;
    }
}

// ============================================================================
// Unified SimdVec Split-Complex Backend (NEON, AVX2+FMA, WASM simd128)
// ============================================================================

#[cfg(all(
    feature = "simd",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128"),
    )
))]
mod simd_split;

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod neon_small;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_small;
