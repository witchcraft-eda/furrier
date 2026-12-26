//! Split-complex (SoA) 1D FFT kernels operating natively on separate `(re, im)` slices.
//!
//! Backed by [`super::simd::SimdVec`] across `aarch64` NEON, `x86_64` AVX-512F / AVX2+FMA, and
//! `wasm32`
//! `simd128`, with a portable fallback when `feature = "simd"` is disabled.

#![deny(unsafe_op_in_unsafe_fn)]

use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::assume_init_slice_mut;
use super::portable::{
    cmul, cmul_dir, radix5_butterfly, radix7_butterfly, radix8_butterfly, radix16_butterfly,
};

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

// ============================================================================
// Portable SoA Stockham Stages, DIF Split, and Utilities
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn stage_radix2_portable<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [MaybeUninit<F>],
    dst_im: &mut [MaybeUninit<F>],
    m: usize,
    q: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    let stride_src = 2 * q;
    let half_dst = m * q;

    if m == 1 {
        for p in 0..q {
            let ar = src_re[p];
            let ai = src_im[p];
            let br = src_re[q + p];
            let bi = src_im[q + p];

            dst_re[p].write(ar + br);
            dst_im[p].write(ai + bi);
            dst_re[q + p].write(ar - br);
            dst_im[q + p].write(ai - bi);
        }
        return;
    }

    if q == 1 {
        for (j, &w1) in twiddles.iter().enumerate().take(m) {
            let a = Complex::new(src_re[2 * j], src_im[2 * j]);
            let b = cmul_dir(
                Complex::new(src_re[2 * j + 1], src_im[2 * j + 1]),
                w1,
                inverse,
            );

            dst_re[j].write(a.re + b.re);
            dst_im[j].write(a.im + b.im);
            dst_re[j + m].write(a.re - b.re);
            dst_im[j + m].write(a.im - b.im);
        }
        return;
    }

    for (j, &w1) in twiddles.iter().enumerate().take(m) {
        let sb = j * stride_src;
        let d0 = j * q;
        let d1 = half_dst + d0;

        for p in 0..q {
            let a = Complex::new(src_re[sb + p], src_im[sb + p]);
            let b = cmul_dir(
                Complex::new(src_re[sb + q + p], src_im[sb + q + p]),
                w1,
                inverse,
            );

            dst_re[d0 + p].write(a.re + b.re);
            dst_im[d0 + p].write(a.im + b.im);
            dst_re[d1 + p].write(a.re - b.re);
            dst_im[d1 + p].write(a.im - b.im);
        }
    }
}

#[inline(always)]
fn radix3_bfly<F: Float>(
    v0: Complex<F>,
    v1: Complex<F>,
    v2: Complex<F>,
    neg_half: F,
    s: F,
) -> [Complex<F>; 3] {
    let t1 = v1 + v2;
    let t2 = v1 - v2;

    let m1 = Complex::new(
        neg_half.mul_add(t1.re, v0.re),
        neg_half.mul_add(t1.im, v0.im),
    );
    let m2 = Complex::new((-s) * t2.im, s * t2.re);

    [v0 + t1, m1 + m2, m1 - m2]
}

#[allow(clippy::too_many_arguments)]
fn stage_radix3_portable<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [MaybeUninit<F>],
    dst_im: &mut [MaybeUninit<F>],
    m: usize,
    q: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    let neg_half = F::from_f64(-0.5);
    let sqrt3_2 = F::from_f64(0.866_025_403_784_438_6);
    let s = if inverse { sqrt3_2 } else { -sqrt3_2 };
    let stride_src = 3 * q;
    let qm = m * q;

    if m == 1 {
        for p in 0..q {
            let y = radix3_bfly(
                Complex::new(src_re[p], src_im[p]),
                Complex::new(src_re[q + p], src_im[q + p]),
                Complex::new(src_re[2 * q + p], src_im[2 * q + p]),
                neg_half,
                s,
            );

            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * q + p].write(yt.re);
                dst_im[t * q + p].write(yt.im);
            }
        }
        return;
    }

    if q == 1 {
        for j in 0..m {
            let b = 3 * j;
            let y = radix3_bfly(
                Complex::new(src_re[b], src_im[b]),
                cmul_dir(
                    Complex::new(src_re[b + 1], src_im[b + 1]),
                    twiddles[j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 2], src_im[b + 2]),
                    twiddles[m + j],
                    inverse,
                ),
                neg_half,
                s,
            );

            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * m + j].write(yt.re);
                dst_im[t * m + j].write(yt.im);
            }
        }
        return;
    }

    for j in 0..m {
        let w1 = twiddles[2 * j];
        let w2 = twiddles[2 * j + 1];
        let sb = j * stride_src;
        let d0 = j * q;

        for p in 0..q {
            let y = radix3_bfly(
                Complex::new(src_re[sb + p], src_im[sb + p]),
                cmul_dir(
                    Complex::new(src_re[sb + q + p], src_im[sb + q + p]),
                    w1,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 2 * q + p], src_im[sb + 2 * q + p]),
                    w2,
                    inverse,
                ),
                neg_half,
                s,
            );

            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * qm + d0 + p].write(yt.re);
                dst_im[t * qm + d0 + p].write(yt.im);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_radix4_portable<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [MaybeUninit<F>],
    dst_im: &mut [MaybeUninit<F>],
    m: usize,
    q: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    let stride_src = 4 * q;
    let qm = m * q;

    if m == 1 {
        for p in 0..q {
            let y = bfly4_soa(
                Complex::new(src_re[p], src_im[p]),
                Complex::new(src_re[q + p], src_im[q + p]),
                Complex::new(src_re[2 * q + p], src_im[2 * q + p]),
                Complex::new(src_re[3 * q + p], src_im[3 * q + p]),
                inverse,
            );

            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * q + p].write(yt.re);
                dst_im[t * q + p].write(yt.im);
            }
        }
        return;
    }

    if q == 1 {
        for j in 0..m {
            let b = 4 * j;
            let y = bfly4_soa(
                Complex::new(src_re[b], src_im[b]),
                cmul_dir(
                    Complex::new(src_re[b + 1], src_im[b + 1]),
                    twiddles[j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 2], src_im[b + 2]),
                    twiddles[m + j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 3], src_im[b + 3]),
                    twiddles[2 * m + j],
                    inverse,
                ),
                inverse,
            );

            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * m + j].write(yt.re);
                dst_im[t * m + j].write(yt.im);
            }
        }
        return;
    }

    for j in 0..m {
        let tb = 3 * j;
        let w1 = twiddles[tb];
        let w2 = twiddles[tb + 1];
        let w3 = twiddles[tb + 2];
        let sb = j * stride_src;
        let d0 = j * q;

        for p in 0..q {
            let y = bfly4_soa(
                Complex::new(src_re[sb + p], src_im[sb + p]),
                cmul_dir(
                    Complex::new(src_re[sb + q + p], src_im[sb + q + p]),
                    w1,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 2 * q + p], src_im[sb + 2 * q + p]),
                    w2,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 3 * q + p], src_im[sb + 3 * q + p]),
                    w3,
                    inverse,
                ),
                inverse,
            );

            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * qm + d0 + p].write(yt.re);
                dst_im[t * qm + d0 + p].write(yt.im);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_radix5_portable<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [MaybeUninit<F>],
    dst_im: &mut [MaybeUninit<F>],
    m: usize,
    q: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    let c1 = F::from_f64(0.309_016_994_374_947_45);
    let c2 = F::from_f64(-0.809_016_994_374_947_5);
    let s1_abs = F::from_f64(0.951_056_516_295_153_5);
    let s2_abs = F::from_f64(0.587_785_252_292_473_1);
    let (s1, s2) = if inverse {
        (s1_abs, s2_abs)
    } else {
        (-s1_abs, -s2_abs)
    };
    let stride_src = 5 * q;
    let qm = m * q;

    if m == 1 {
        for p in 0..q {
            let y = radix5_butterfly(
                Complex::new(src_re[p], src_im[p]),
                Complex::new(src_re[q + p], src_im[q + p]),
                Complex::new(src_re[2 * q + p], src_im[2 * q + p]),
                Complex::new(src_re[3 * q + p], src_im[3 * q + p]),
                Complex::new(src_re[4 * q + p], src_im[4 * q + p]),
                c1,
                c2,
                s1,
                s2,
            );

            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * q + p].write(yt.re);
                dst_im[t * q + p].write(yt.im);
            }
        }
        return;
    }

    if q == 1 {
        for j in 0..m {
            let b = 5 * j;
            let y = radix5_butterfly(
                Complex::new(src_re[b], src_im[b]),
                cmul_dir(
                    Complex::new(src_re[b + 1], src_im[b + 1]),
                    twiddles[j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 2], src_im[b + 2]),
                    twiddles[m + j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 3], src_im[b + 3]),
                    twiddles[2 * m + j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 4], src_im[b + 4]),
                    twiddles[3 * m + j],
                    inverse,
                ),
                c1,
                c2,
                s1,
                s2,
            );

            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * m + j].write(yt.re);
                dst_im[t * m + j].write(yt.im);
            }
        }
        return;
    }

    for j in 0..m {
        let tb = 4 * j;
        let w1 = twiddles[tb];
        let w2 = twiddles[tb + 1];
        let w3 = twiddles[tb + 2];
        let w4 = twiddles[tb + 3];
        let sb = j * stride_src;
        let d0 = j * q;

        for p in 0..q {
            let y = radix5_butterfly(
                Complex::new(src_re[sb + p], src_im[sb + p]),
                cmul_dir(
                    Complex::new(src_re[sb + q + p], src_im[sb + q + p]),
                    w1,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 2 * q + p], src_im[sb + 2 * q + p]),
                    w2,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 3 * q + p], src_im[sb + 3 * q + p]),
                    w3,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 4 * q + p], src_im[sb + 4 * q + p]),
                    w4,
                    inverse,
                ),
                c1,
                c2,
                s1,
                s2,
            );

            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * qm + d0 + p].write(yt.re);
                dst_im[t * qm + d0 + p].write(yt.im);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_radix7_portable<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [MaybeUninit<F>],
    dst_im: &mut [MaybeUninit<F>],
    m: usize,
    q: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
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
    let stride_src = 7 * q;
    let qm = m * q;

    if m == 1 {
        for p in 0..q {
            let y = radix7_butterfly(
                Complex::new(src_re[p], src_im[p]),
                Complex::new(src_re[q + p], src_im[q + p]),
                Complex::new(src_re[2 * q + p], src_im[2 * q + p]),
                Complex::new(src_re[3 * q + p], src_im[3 * q + p]),
                Complex::new(src_re[4 * q + p], src_im[4 * q + p]),
                Complex::new(src_re[5 * q + p], src_im[5 * q + p]),
                Complex::new(src_re[6 * q + p], src_im[6 * q + p]),
                c1,
                c2,
                c3,
                s1,
                s2,
                s3,
            );

            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * q + p].write(yt.re);
                dst_im[t * q + p].write(yt.im);
            }
        }
        return;
    }

    if q == 1 {
        for j in 0..m {
            let b = 7 * j;
            let y = radix7_butterfly(
                Complex::new(src_re[b], src_im[b]),
                cmul_dir(
                    Complex::new(src_re[b + 1], src_im[b + 1]),
                    twiddles[j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 2], src_im[b + 2]),
                    twiddles[m + j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 3], src_im[b + 3]),
                    twiddles[2 * m + j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 4], src_im[b + 4]),
                    twiddles[3 * m + j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 5], src_im[b + 5]),
                    twiddles[4 * m + j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 6], src_im[b + 6]),
                    twiddles[5 * m + j],
                    inverse,
                ),
                c1,
                c2,
                c3,
                s1,
                s2,
                s3,
            );

            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * m + j].write(yt.re);
                dst_im[t * m + j].write(yt.im);
            }
        }
        return;
    }

    for j in 0..m {
        let tb = 6 * j;
        let w1 = twiddles[tb];
        let w2 = twiddles[tb + 1];
        let w3 = twiddles[tb + 2];
        let w4 = twiddles[tb + 3];
        let w5 = twiddles[tb + 4];
        let w6 = twiddles[tb + 5];
        let sb = j * stride_src;
        let d0 = j * q;

        for p in 0..q {
            let y = radix7_butterfly(
                Complex::new(src_re[sb + p], src_im[sb + p]),
                cmul_dir(
                    Complex::new(src_re[sb + q + p], src_im[sb + q + p]),
                    w1,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 2 * q + p], src_im[sb + 2 * q + p]),
                    w2,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 3 * q + p], src_im[sb + 3 * q + p]),
                    w3,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 4 * q + p], src_im[sb + 4 * q + p]),
                    w4,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 5 * q + p], src_im[sb + 5 * q + p]),
                    w5,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 6 * q + p], src_im[sb + 6 * q + p]),
                    w6,
                    inverse,
                ),
                c1,
                c2,
                c3,
                s1,
                s2,
                s3,
            );

            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * qm + d0 + p].write(yt.re);
                dst_im[t * qm + d0 + p].write(yt.im);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_radix8_portable<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [MaybeUninit<F>],
    dst_im: &mut [MaybeUninit<F>],
    m: usize,
    q: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    let c = F::from_f64(core::f64::consts::FRAC_1_SQRT_2);
    let neg_c = -c;
    let stride_src = 8 * q;
    let qm = m * q;

    if m == 1 {
        for p in 0..q {
            let y = radix8_butterfly(
                Complex::new(src_re[p], src_im[p]),
                Complex::new(src_re[q + p], src_im[q + p]),
                Complex::new(src_re[2 * q + p], src_im[2 * q + p]),
                Complex::new(src_re[3 * q + p], src_im[3 * q + p]),
                Complex::new(src_re[4 * q + p], src_im[4 * q + p]),
                Complex::new(src_re[5 * q + p], src_im[5 * q + p]),
                Complex::new(src_re[6 * q + p], src_im[6 * q + p]),
                Complex::new(src_re[7 * q + p], src_im[7 * q + p]),
                c,
                neg_c,
                inverse,
            );

            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * q + p].write(yt.re);
                dst_im[t * q + p].write(yt.im);
            }
        }
        return;
    }

    if q == 1 {
        for j in 0..m {
            let b = 8 * j;
            let y = radix8_butterfly(
                Complex::new(src_re[b], src_im[b]),
                cmul_dir(
                    Complex::new(src_re[b + 1], src_im[b + 1]),
                    twiddles[j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 2], src_im[b + 2]),
                    twiddles[m + j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 3], src_im[b + 3]),
                    twiddles[2 * m + j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 4], src_im[b + 4]),
                    twiddles[3 * m + j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 5], src_im[b + 5]),
                    twiddles[4 * m + j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 6], src_im[b + 6]),
                    twiddles[5 * m + j],
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[b + 7], src_im[b + 7]),
                    twiddles[6 * m + j],
                    inverse,
                ),
                c,
                neg_c,
                inverse,
            );

            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * m + j].write(yt.re);
                dst_im[t * m + j].write(yt.im);
            }
        }
        return;
    }

    for j in 0..m {
        let tb = 7 * j;
        let w1 = twiddles[tb];
        let w2 = twiddles[tb + 1];
        let w3 = twiddles[tb + 2];
        let w4 = twiddles[tb + 3];
        let w5 = twiddles[tb + 4];
        let w6 = twiddles[tb + 5];
        let w7 = twiddles[tb + 6];
        let sb = j * stride_src;
        let d0 = j * q;

        for p in 0..q {
            let y = radix8_butterfly(
                Complex::new(src_re[sb + p], src_im[sb + p]),
                cmul_dir(
                    Complex::new(src_re[sb + q + p], src_im[sb + q + p]),
                    w1,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 2 * q + p], src_im[sb + 2 * q + p]),
                    w2,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 3 * q + p], src_im[sb + 3 * q + p]),
                    w3,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 4 * q + p], src_im[sb + 4 * q + p]),
                    w4,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 5 * q + p], src_im[sb + 5 * q + p]),
                    w5,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 6 * q + p], src_im[sb + 6 * q + p]),
                    w6,
                    inverse,
                ),
                cmul_dir(
                    Complex::new(src_re[sb + 7 * q + p], src_im[sb + 7 * q + p]),
                    w7,
                    inverse,
                ),
                c,
                neg_c,
                inverse,
            );

            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * qm + d0 + p].write(yt.re);
                dst_im[t * qm + d0 + p].write(yt.im);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_radix16_portable<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [MaybeUninit<F>],
    dst_im: &mut [MaybeUninit<F>],
    m: usize,
    q: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    let stride_src = 16 * q;
    let qm = m * q;

    if m == 1 {
        for p in 0..q {
            let mut v = [Complex::new(F::ZERO, F::ZERO); 16];
            for (t, slot) in v.iter_mut().enumerate() {
                *slot = Complex::new(src_re[t * q + p], src_im[t * q + p]);
            }

            let y = radix16_butterfly(v, inverse);
            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * q + p].write(yt.re);
                dst_im[t * q + p].write(yt.im);
            }
        }
        return;
    }

    if q == 1 {
        for j in 0..m {
            let b = 16 * j;
            let mut v = [Complex::new(F::ZERO, F::ZERO); 16];
            v[0] = Complex::new(src_re[b], src_im[b]);

            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                *slot = cmul_dir(
                    Complex::new(src_re[b + t], src_im[b + t]),
                    twiddles[(t - 1) * m + j],
                    inverse,
                );
            }

            let y = radix16_butterfly(v, inverse);
            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * m + j].write(yt.re);
                dst_im[t * m + j].write(yt.im);
            }
        }
        return;
    }

    for j in 0..m {
        let tb = 15 * j;
        let sb = j * stride_src;
        let d0 = j * q;

        for p in 0..q {
            let mut v = [Complex::new(F::ZERO, F::ZERO); 16];
            v[0] = Complex::new(src_re[sb + p], src_im[sb + p]);

            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                *slot = cmul_dir(
                    Complex::new(src_re[sb + t * q + p], src_im[sb + t * q + p]),
                    twiddles[tb + t - 1],
                    inverse,
                );
            }

            let y = radix16_butterfly(v, inverse);
            for (t, &yt) in y.iter().enumerate() {
                dst_re[t * qm + d0 + p].write(yt.re);
                dst_im[t * qm + d0 + p].write(yt.im);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dif_split_radix4_portable<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [MaybeUninit<F>],
    dst_im: &mut [MaybeUninit<F>],
    m: usize,
    dst_stride: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    for j in 0..m {
        let y = bfly4_soa(
            Complex::new(src_re[j], src_im[j]),
            Complex::new(src_re[m + j], src_im[m + j]),
            Complex::new(src_re[2 * m + j], src_im[2 * m + j]),
            Complex::new(src_re[3 * m + j], src_im[3 * m + j]),
            inverse,
        );

        dst_re[j].write(y[0].re);
        dst_im[j].write(y[0].im);

        let z1 = cmul_dir(y[1], twiddles[j], inverse);
        let z2 = cmul_dir(y[2], twiddles[m + j], inverse);
        let z3 = cmul_dir(y[3], twiddles[2 * m + j], inverse);

        dst_re[dst_stride + j].write(z1.re);
        dst_im[dst_stride + j].write(z1.im);
        dst_re[2 * dst_stride + j].write(z2.re);
        dst_im[2 * dst_stride + j].write(z2.im);
        dst_re[3 * dst_stride + j].write(z3.re);
        dst_im[3 * dst_stride + j].write(z3.im);
    }
}

#[allow(clippy::too_many_arguments)]
fn dif_split_radix8_portable<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [MaybeUninit<F>],
    dst_im: &mut [MaybeUninit<F>],
    m: usize,
    dst_stride: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    let c = F::from_f64(core::f64::consts::FRAC_1_SQRT_2);
    let neg_c = -c;

    for j in 0..m {
        let y = radix8_butterfly(
            Complex::new(src_re[j], src_im[j]),
            Complex::new(src_re[m + j], src_im[m + j]),
            Complex::new(src_re[2 * m + j], src_im[2 * m + j]),
            Complex::new(src_re[3 * m + j], src_im[3 * m + j]),
            Complex::new(src_re[4 * m + j], src_im[4 * m + j]),
            Complex::new(src_re[5 * m + j], src_im[5 * m + j]),
            Complex::new(src_re[6 * m + j], src_im[6 * m + j]),
            Complex::new(src_re[7 * m + j], src_im[7 * m + j]),
            c,
            neg_c,
            inverse,
        );

        dst_re[j].write(y[0].re);
        dst_im[j].write(y[0].im);

        for (p, &yp) in y.iter().enumerate().skip(1) {
            let z = cmul_dir(yp, twiddles[(p - 1) * m + j], inverse);
            dst_re[p * dst_stride + j].write(z.re);
            dst_im[p * dst_stride + j].write(z.im);
        }
    }
}

// ============================================================================
// Public(crate) Dispatchers (Unified NEON / AVX2+FMA / WASM simd128 + Portable)
// ============================================================================

macro_rules! dispatch_split_stage {
    ($fn_name:ident, $try_simd:ident, $portable:ident) => {
        #[allow(clippy::too_many_arguments)]
        #[inline]
        pub(crate) fn $fn_name<F: Float>(
            src_re: &[F],
            src_im: &[F],
            dst_re: &mut [MaybeUninit<F>],
            dst_im: &mut [MaybeUninit<F>],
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
                if simd_split::$try_simd(src_re, src_im, dst_re, dst_im, m, q, twiddles, inverse) {
                    return;
                }
            }

            $portable(src_re, src_im, dst_re, dst_im, m, q, twiddles, inverse);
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
mod simd_split {
    use core::any::TypeId;
    use core::mem::MaybeUninit;

    use broomstick_complex::Complex;
    use broomstick_core::Float;

    use super::super::simd::{SimdVec, simd_available};
    use super::{
        bfly4_soa, cmul_dir, radix3_bfly, radix5_butterfly, radix7_butterfly, radix8_butterfly,
        radix16_butterfly,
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

                #[inline]
                $(#[target_feature(enable = $feat)])?
                unsafe fn cmul_v(ar: V, ai: V, br: V, bi: V, inverse: bool) -> (V, V) {
                    unsafe {
                        if inverse {
                            (ar.fmadd(br, ai.mul(bi)), ai.fmsub(br, ar.mul(bi)))
                        } else {
                            (ar.fmsub(br, ai.mul(bi)), ar.fmadd(bi, ai.mul(br)))
                        }
                    }
                }

                #[allow(clippy::too_many_arguments)]
                #[inline]
                $(#[target_feature(enable = $feat)])?
                unsafe fn bfly3_v(
                    v0r: V,
                    v0i: V,
                    v1r: V,
                    v1i: V,
                    v2r: V,
                    v2i: V,
                    neg_half: V,
                    s: V,
                    neg_s: V,
                ) -> [(V, V); 3] {
                    unsafe {
                        let t1r = v1r.add(v2r);
                        let t1i = v1i.add(v2i);
                        let t2r = v1r.sub(v2r);
                        let t2i = v1i.sub(v2i);

                        let m1r = neg_half.fmadd(t1r, v0r);
                        let m1i = neg_half.fmadd(t1i, v0i);
                        let m2r = neg_s.mul(t2i);
                        let m2i = s.mul(t2r);

                        [
                            (v0r.add(t1r), v0i.add(t1i)),
                            (m1r.add(m2r), m1i.add(m2i)),
                            (m1r.sub(m2r), m1i.sub(m2i)),
                        ]
                    }
                }

                #[allow(clippy::too_many_arguments)]
                #[inline]
                $(#[target_feature(enable = $feat)])?
                unsafe fn bfly4_v(
                    v0r: V,
                    v0i: V,
                    v1r: V,
                    v1i: V,
                    v2r: V,
                    v2i: V,
                    v3r: V,
                    v3i: V,
                    inverse: bool,
                ) -> [(V, V); 4] {
                    unsafe {
                        let t0r = v0r.add(v2r);
                        let t0i = v0i.add(v2i);
                        let t1r = v0r.sub(v2r);
                        let t1i = v0i.sub(v2i);
                        let t2r = v1r.add(v3r);
                        let t2i = v1i.add(v3i);
                        let t3r = v1r.sub(v3r);
                        let t3i = v1i.sub(v3i);

                        if inverse {
                            [
                                (t0r.add(t2r), t0i.add(t2i)),
                                (t1r.sub(t3i), t1i.add(t3r)),
                                (t0r.sub(t2r), t0i.sub(t2i)),
                                (t1r.add(t3i), t1i.sub(t3r)),
                            ]
                        } else {
                            [
                                (t0r.add(t2r), t0i.add(t2i)),
                                (t1r.add(t3i), t1i.sub(t3r)),
                                (t0r.sub(t2r), t0i.sub(t2i)),
                                (t1r.sub(t3i), t1i.add(t3r)),
                            ]
                        }
                    }
                }

                #[allow(clippy::too_many_arguments)]
                #[inline]
                $(#[target_feature(enable = $feat)])?
                unsafe fn bfly5_v(
                    v: [(V, V); 5],
                    c1: V,
                    c2: V,
                    s1: V,
                    s2: V,
                    neg_s1: V,
                ) -> [(V, V); 5] {
                    unsafe {
                        let t1r = v[1].0.add(v[4].0);
                        let t1i = v[1].1.add(v[4].1);
                        let t2r = v[2].0.add(v[3].0);
                        let t2i = v[2].1.add(v[3].1);
                        let t3r = v[1].0.sub(v[4].0);
                        let t3i = v[1].1.sub(v[4].1);
                        let t4r = v[2].0.sub(v[3].0);
                        let t4i = v[2].1.sub(v[3].1);

                        let r1r = c2.fmadd(t2r, c1.fmadd(t1r, v[0].0));
                        let r1i = c2.fmadd(t2i, c1.fmadd(t1i, v[0].1));
                        let r2r = c1.fmadd(t2r, c2.fmadd(t1r, v[0].0));
                        let r2i = c1.fmadd(t2i, c2.fmadd(t1i, v[0].1));

                        let u1r = s2.fmadd(t4r, s1.mul(t3r));
                        let u1i = s2.fmadd(t4i, s1.mul(t3i));

                        let u2r = neg_s1.fmadd(t4r, s2.mul(t3r));
                        let u2i = neg_s1.fmadd(t4i, s2.mul(t3i));

                        [
                            (v[0].0.add(t1r.add(t2r)), v[0].1.add(t1i.add(t2i))),
                            (r1r.sub(u1i), r1i.add(u1r)),
                            (r2r.sub(u2i), r2i.add(u2r)),
                            (r2r.add(u2i), r2i.sub(u2r)),
                            (r1r.add(u1i), r1i.sub(u1r)),
                        ]
                    }
                }

                #[allow(clippy::too_many_arguments)]
                #[inline]
                $(#[target_feature(enable = $feat)])?
                unsafe fn bfly7_v(
                    v: [(V, V); 7],
                    c1: V,
                    c2: V,
                    c3: V,
                    s1: V,
                    s2: V,
                    s3: V,
                    neg_s1: V,
                    neg_s3: V,
                ) -> [(V, V); 7] {
                    unsafe {
                        let t1r = v[1].0.add(v[6].0);
                        let t1i = v[1].1.add(v[6].1);
                        let t2r = v[2].0.add(v[5].0);
                        let t2i = v[2].1.add(v[5].1);
                        let t3r = v[3].0.add(v[4].0);
                        let t3i = v[3].1.add(v[4].1);

                        let d1r = v[1].0.sub(v[6].0);
                        let d1i = v[1].1.sub(v[6].1);
                        let d2r = v[2].0.sub(v[5].0);
                        let d2i = v[2].1.sub(v[5].1);
                        let d3r = v[3].0.sub(v[4].0);
                        let d3i = v[3].1.sub(v[4].1);

                        let r1r = c3.fmadd(t3r, c2.fmadd(t2r, c1.fmadd(t1r, v[0].0)));
                        let r1i = c3.fmadd(t3i, c2.fmadd(t2i, c1.fmadd(t1i, v[0].1)));
                        let r2r = c1.fmadd(t3r, c3.fmadd(t2r, c2.fmadd(t1r, v[0].0)));
                        let r2i = c1.fmadd(t3i, c3.fmadd(t2i, c2.fmadd(t1i, v[0].1)));
                        let r3r = c2.fmadd(t3r, c1.fmadd(t2r, c3.fmadd(t1r, v[0].0)));
                        let r3i = c2.fmadd(t3i, c1.fmadd(t2i, c3.fmadd(t1i, v[0].1)));

                        let u1r = s3.fmadd(d3r, s2.fmadd(d2r, s1.mul(d1r)));
                        let u1i = s3.fmadd(d3i, s2.fmadd(d2i, s1.mul(d1i)));

                        let u2r = neg_s1.fmadd(d3r, neg_s3.fmadd(d2r, s2.mul(d1r)));
                        let u2i = neg_s1.fmadd(d3i, neg_s3.fmadd(d2i, s2.mul(d1i)));

                        let u3r = s2.fmadd(d3r, neg_s1.fmadd(d2r, s3.mul(d1r)));
                        let u3i = s2.fmadd(d3i, neg_s1.fmadd(d2i, s3.mul(d1i)));

                        [
                            (
                                v[0].0.add(t1r.add(t2r).add(t3r)),
                                v[0].1.add(t1i.add(t2i).add(t3i)),
                            ),
                            (r1r.sub(u1i), r1i.add(u1r)),
                            (r2r.sub(u2i), r2i.add(u2r)),
                            (r3r.sub(u3i), r3i.add(u3r)),
                            (r3r.add(u3i), r3i.sub(u3r)),
                            (r2r.add(u2i), r2i.sub(u2r)),
                            (r1r.add(u1i), r1i.sub(u1r)),
                        ]
                    }
                }

                #[inline]
                $(#[target_feature(enable = $feat)])?
                unsafe fn bfly8_v(v: [(V, V); 8], c: V, neg_c: V, inverse: bool) -> [(V, V); 8] {
                    unsafe {
                        let e = bfly4_v(
                            v[0].0, v[0].1, v[2].0, v[2].1, v[4].0, v[4].1, v[6].0, v[6].1, inverse,
                        );
                        let o = bfly4_v(
                            v[1].0, v[1].1, v[3].0, v[3].1, v[5].0, v[5].1, v[7].0, v[7].1, inverse,
                        );

                        if inverse {
                            let u1 = (c.mul(o[1].0.sub(o[1].1)), c.mul(o[1].1.add(o[1].0)));
                            let u3 = (neg_c.mul(o[3].0.add(o[3].1)), c.mul(o[3].0.sub(o[3].1)));
                            [
                                (e[0].0.add(o[0].0), e[0].1.add(o[0].1)),
                                (e[1].0.add(u1.0), e[1].1.add(u1.1)),
                                (e[2].0.sub(o[2].1), e[2].1.add(o[2].0)),
                                (e[3].0.add(u3.0), e[3].1.add(u3.1)),
                                (e[0].0.sub(o[0].0), e[0].1.sub(o[0].1)),
                                (e[1].0.sub(u1.0), e[1].1.sub(u1.1)),
                                (e[2].0.add(o[2].1), e[2].1.sub(o[2].0)),
                                (e[3].0.sub(u3.0), e[3].1.sub(u3.1)),
                            ]
                        } else {
                            let u1 = (c.mul(o[1].0.add(o[1].1)), c.mul(o[1].1.sub(o[1].0)));
                            let u3 = (c.mul(o[3].1.sub(o[3].0)), neg_c.mul(o[3].0.add(o[3].1)));
                            [
                                (e[0].0.add(o[0].0), e[0].1.add(o[0].1)),
                                (e[1].0.add(u1.0), e[1].1.add(u1.1)),
                                (e[2].0.add(o[2].1), e[2].1.sub(o[2].0)),
                                (e[3].0.add(u3.0), e[3].1.add(u3.1)),
                                (e[0].0.sub(o[0].0), e[0].1.sub(o[0].1)),
                                (e[1].0.sub(u1.0), e[1].1.sub(u1.1)),
                                (e[2].0.sub(o[2].1), e[2].1.add(o[2].0)),
                                (e[3].0.sub(u3.0), e[3].1.sub(u3.1)),
                            ]
                        }
                    }
                }

                #[inline]
                $(#[target_feature(enable = $feat)])?
                unsafe fn bfly16_v(v: [(V, V); 16], inverse: bool) -> [(V, V); 16] {
                    unsafe {
                        let c8 = V::splat(S::from_f64(0.923_879_532_511_286_7));
                        let s8 = V::splat(S::from_f64(0.382_683_432_365_089_8));
                        let sq = V::splat(S::from_f64(core::f64::consts::FRAC_1_SQRT_2));

                        let c0 = bfly4_v(
                            v[0].0, v[0].1, v[4].0, v[4].1, v[8].0, v[8].1, v[12].0, v[12].1,
                            inverse,
                        );
                        let c1 = bfly4_v(
                            v[1].0, v[1].1, v[5].0, v[5].1, v[9].0, v[9].1, v[13].0, v[13].1,
                            inverse,
                        );
                        let c2 = bfly4_v(
                            v[2].0, v[2].1, v[6].0, v[6].1, v[10].0, v[10].1, v[14].0, v[14].1,
                            inverse,
                        );
                        let c3 = bfly4_v(
                            v[3].0, v[3].1, v[7].0, v[7].1, v[11].0, v[11].1, v[15].0, v[15].1,
                            inverse,
                        );

                        let (w1i, w2i, w3i, w6i, w9i) = if inverse {
                            (s8, sq, c8, sq, s8.neg())
                        } else {
                            (s8.neg(), sq.neg(), c8.neg(), sq.neg(), s8)
                        };
                        let neg_sq = sq.neg();
                        let neg_c8 = c8.neg();

                        let m11 = cmul_v(c1[1].0, c1[1].1, c8, w1i, false);
                        let m21 = cmul_v(c2[1].0, c2[1].1, sq, w2i, false);
                        let m31 = cmul_v(c3[1].0, c3[1].1, s8, w3i, false);

                        let m12 = cmul_v(c1[2].0, c1[2].1, sq, w2i, false);
                        let m22 = if inverse {
                            (c2[2].1.neg(), c2[2].0)
                        } else {
                            (c2[2].1, c2[2].0.neg())
                        };
                        let m32 = cmul_v(c3[2].0, c3[2].1, neg_sq, w6i, false);

                        let m13 = cmul_v(c1[3].0, c1[3].1, s8, w3i, false);
                        let m23 = cmul_v(c2[3].0, c2[3].1, neg_sq, w6i, false);
                        let m33 = cmul_v(c3[3].0, c3[3].1, neg_c8, w9i, false);

                        let r0 = bfly4_v(
                            c0[0].0, c0[0].1, c1[0].0, c1[0].1, c2[0].0, c2[0].1, c3[0].0, c3[0].1,
                            inverse,
                        );
                        let r1 = bfly4_v(
                            c0[1].0, c0[1].1, m11.0, m11.1, m21.0, m21.1, m31.0, m31.1, inverse,
                        );
                        let r2 = bfly4_v(
                            c0[2].0, c0[2].1, m12.0, m12.1, m22.0, m22.1, m32.0, m32.1, inverse,
                        );
                        let r3 = bfly4_v(
                            c0[3].0, c0[3].1, m13.0, m13.1, m23.0, m23.1, m33.0, m33.1, inverse,
                        );

                        [
                            r0[0], r1[0], r2[0], r3[0], r0[1], r1[1], r2[1], r3[1], r0[2], r1[2],
                            r2[2], r3[2], r0[3], r1[3], r2[3], r3[3],
                        ]
                    }
                }

                #[allow(clippy::too_many_arguments)]
                $(#[target_feature(enable = $feat)])?
                pub(super) unsafe fn stage_radix2(
                    src_re: &[S],
                    src_im: &[S],
                    dst_re: &mut [MaybeUninit<S>],
                    dst_im: &mut [MaybeUninit<S>],
                    m: usize,
                    q: usize,
                    twiddles: &[Complex<S>],
                    inverse: bool,
                ) {
                    let n = 2 * m * q;
                    assert!(
                        src_re.len() >= n
                            && src_im.len() >= n
                            && dst_re.len() >= n
                            && dst_im.len() >= n
                            && twiddles.len() >= m
                    );

                    let l = V::LANES;
                    let sr = src_re.as_ptr();
                    let si = src_im.as_ptr();
                    let dr = dst_re.as_mut_ptr();
                    let di = dst_im.as_mut_ptr();
                    let tp = twiddles.as_ptr();

                    unsafe {
                        if m == 1 {
                            let mut p = 0;
                            while p + l <= q {
                                let ar = V::load_real(sr.add(p));
                                let ai = V::load_real(si.add(p));
                                let br = V::load_real(sr.add(q + p));
                                let bi = V::load_real(si.add(q + p));

                                V::store_real(dr.add(p), ar.add(br));
                                V::store_real(di.add(p), ai.add(bi));
                                V::store_real(dr.add(q + p), ar.sub(br));
                                V::store_real(di.add(q + p), ai.sub(bi));
                                p += l;
                            }

                            while p < q {
                                dst_re[p].write(src_re[p] + src_re[q + p]);
                                dst_im[p].write(src_im[p] + src_im[q + p]);
                                dst_re[q + p].write(src_re[p] - src_re[q + p]);
                                dst_im[q + p].write(src_im[p] - src_im[q + p]);
                                p += 1;
                            }
                            return;
                        }

                        if q == 1 {
                            let mut j = 0;
                            while j + l <= m {
                                let [ar, br_raw] = V::load_strided2(sr.add(2 * j));
                                let [ai, bi_raw] = V::load_strided2(si.add(2 * j));
                                let (wr, wi) = V::load_complex(tp.add(j));
                                let (br, bi) = cmul_v(br_raw, bi_raw, wr, wi, inverse);

                                V::store_real(dr.add(j), ar.add(br));
                                V::store_real(di.add(j), ai.add(bi));
                                V::store_real(dr.add(m + j), ar.sub(br));
                                V::store_real(di.add(m + j), ai.sub(bi));
                                j += l;
                            }

                            while j < m {
                                let a = Complex::new(src_re[2 * j], src_im[2 * j]);
                                let b = cmul_dir(
                                    Complex::new(src_re[2 * j + 1], src_im[2 * j + 1]),
                                    twiddles[j],
                                    inverse,
                                );
                                dst_re[j].write(a.re + b.re);
                                dst_im[j].write(a.im + b.im);
                                dst_re[m + j].write(a.re - b.re);
                                dst_im[m + j].write(a.im - b.im);
                                j += 1;
                            }
                            return;
                        }

                        let qm = m * q;
                        let stride = 2 * q;

                        for (j, &w) in twiddles.iter().enumerate().take(m) {
                            let wr = V::splat(w.re);
                            let wi = V::splat(w.im);
                            let sb = j * stride;
                            let d0 = j * q;
                            let d1 = qm + d0;
                            let mut p = 0;

                            while p + l <= q {
                                let ar = V::load_real(sr.add(sb + p));
                                let ai = V::load_real(si.add(sb + p));
                                let xr = V::load_real(sr.add(sb + q + p));
                                let xi = V::load_real(si.add(sb + q + p));
                                let (br, bi) = cmul_v(xr, xi, wr, wi, inverse);

                                V::store_real(dr.add(d0 + p), ar.add(br));
                                V::store_real(di.add(d0 + p), ai.add(bi));
                                V::store_real(dr.add(d1 + p), ar.sub(br));
                                V::store_real(di.add(d1 + p), ai.sub(bi));
                                p += l;
                            }

                            while p < q {
                                let a = Complex::new(src_re[sb + p], src_im[sb + p]);
                                let b = cmul_dir(
                                    Complex::new(src_re[sb + q + p], src_im[sb + q + p]),
                                    w,
                                    inverse,
                                );
                                dst_re[d0 + p].write(a.re + b.re);
                                dst_im[d0 + p].write(a.im + b.im);
                                dst_re[d1 + p].write(a.re - b.re);
                                dst_im[d1 + p].write(a.im - b.im);
                                p += 1;
                            }
                        }
                    }
                }

                #[allow(clippy::too_many_arguments)]
                $(#[target_feature(enable = $feat)])?
                pub(super) unsafe fn stage_radix3(
                    src_re: &[S],
                    src_im: &[S],
                    dst_re: &mut [MaybeUninit<S>],
                    dst_im: &mut [MaybeUninit<S>],
                    m: usize,
                    q: usize,
                    twiddles: &[Complex<S>],
                    inverse: bool,
                ) {
                    let n = 3 * m * q;
                    assert!(
                        src_re.len() >= n
                            && src_im.len() >= n
                            && dst_re.len() >= n
                            && dst_im.len() >= n
                            && twiddles.len() >= 2 * m
                    );

                    let l = V::LANES;
                    let sr = src_re.as_ptr();
                    let si = src_im.as_ptr();
                    let dr = dst_re.as_mut_ptr();
                    let di = dst_im.as_mut_ptr();
                    let tp = twiddles.as_ptr();

                    let neg_half_s = S::from_f64(-0.5);
                    let sqrt3_2 = S::from_f64(0.866_025_403_784_438_6);
                    let s_s = if inverse { sqrt3_2 } else { -sqrt3_2 };

                    unsafe {
                        let neg_half = V::splat(neg_half_s);
                        let s = V::splat(s_s);
                        let neg_s = V::splat(-s_s);

                        if m == 1 {
                            let mut p = 0;
                            while p + l <= q {
                                let y = bfly3_v(
                                    V::load_real(sr.add(p)),
                                    V::load_real(si.add(p)),
                                    V::load_real(sr.add(q + p)),
                                    V::load_real(si.add(q + p)),
                                    V::load_real(sr.add(2 * q + p)),
                                    V::load_real(si.add(2 * q + p)),
                                    neg_half,
                                    s,
                                    neg_s,
                                );

                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * q + p), yr);
                                    V::store_real(di.add(t * q + p), yi);
                                }
                                p += l;
                            }

                            while p < q {
                                let y = radix3_bfly(
                                    Complex::new(src_re[p], src_im[p]),
                                    Complex::new(src_re[q + p], src_im[q + p]),
                                    Complex::new(src_re[2 * q + p], src_im[2 * q + p]),
                                    neg_half_s,
                                    s_s,
                                );
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * q + p].write(yt.re);
                                    dst_im[t * q + p].write(yt.im);
                                }
                                p += 1;
                            }
                            return;
                        }

                        if q == 1 {
                            let mut j = 0;
                            while j + l <= m {
                                let vr = V::load_strided3(sr.add(3 * j));
                                let vi = V::load_strided3(si.add(3 * j));
                                let (w1r, w1i) = V::load_complex(tp.add(j));
                                let (w2r, w2i) = V::load_complex(tp.add(m + j));
                                let (v1r, v1i) = cmul_v(vr[1], vi[1], w1r, w1i, inverse);
                                let (v2r, v2i) = cmul_v(vr[2], vi[2], w2r, w2i, inverse);

                                let y =
                                    bfly3_v(vr[0], vi[0], v1r, v1i, v2r, v2i, neg_half, s, neg_s);

                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * m + j), yr);
                                    V::store_real(di.add(t * m + j), yi);
                                }
                                j += l;
                            }

                            while j < m {
                                let b = 3 * j;
                                let y = radix3_bfly(
                                    Complex::new(src_re[b], src_im[b]),
                                    cmul_dir(
                                        Complex::new(src_re[b + 1], src_im[b + 1]),
                                        twiddles[j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 2], src_im[b + 2]),
                                        twiddles[m + j],
                                        inverse,
                                    ),
                                    neg_half_s,
                                    s_s,
                                );
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * m + j].write(yt.re);
                                    dst_im[t * m + j].write(yt.im);
                                }
                                j += 1;
                            }
                            return;
                        }

                        let qm = m * q;
                        let stride = 3 * q;

                        for j in 0..m {
                            let w1 = twiddles[2 * j];
                            let w2 = twiddles[2 * j + 1];
                            let (w1r, w1i) = (V::splat(w1.re), V::splat(w1.im));
                            let (w2r, w2i) = (V::splat(w2.re), V::splat(w2.im));
                            let sb = j * stride;
                            let d0 = j * q;
                            let mut p = 0;

                            while p + l <= q {
                                let v0r = V::load_real(sr.add(sb + p));
                                let v0i = V::load_real(si.add(sb + p));
                                let (v1r, v1i) = cmul_v(
                                    V::load_real(sr.add(sb + q + p)),
                                    V::load_real(si.add(sb + q + p)),
                                    w1r,
                                    w1i,
                                    inverse,
                                );
                                let (v2r, v2i) = cmul_v(
                                    V::load_real(sr.add(sb + 2 * q + p)),
                                    V::load_real(si.add(sb + 2 * q + p)),
                                    w2r,
                                    w2i,
                                    inverse,
                                );

                                let y =
                                    bfly3_v(v0r, v0i, v1r, v1i, v2r, v2i, neg_half, s, neg_s);

                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * qm + d0 + p), yr);
                                    V::store_real(di.add(t * qm + d0 + p), yi);
                                }
                                p += l;
                            }

                            while p < q {
                                let y = radix3_bfly(
                                    Complex::new(src_re[sb + p], src_im[sb + p]),
                                    cmul_dir(
                                        Complex::new(src_re[sb + q + p], src_im[sb + q + p]),
                                        w1,
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 2 * q + p], src_im[sb + 2 * q + p]),
                                        w2,
                                        inverse,
                                    ),
                                    neg_half_s,
                                    s_s,
                                );
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * qm + d0 + p].write(yt.re);
                                    dst_im[t * qm + d0 + p].write(yt.im);
                                }
                                p += 1;
                            }
                        }
                    }
                }

                #[allow(clippy::too_many_arguments)]
                $(#[target_feature(enable = $feat)])?
                pub(super) unsafe fn stage_radix4(
                    src_re: &[S],
                    src_im: &[S],
                    dst_re: &mut [MaybeUninit<S>],
                    dst_im: &mut [MaybeUninit<S>],
                    m: usize,
                    q: usize,
                    twiddles: &[Complex<S>],
                    inverse: bool,
                ) {
                    let n = 4 * m * q;
                    assert!(
                        src_re.len() >= n
                            && src_im.len() >= n
                            && dst_re.len() >= n
                            && dst_im.len() >= n
                            && twiddles.len() >= 3 * m
                    );

                    let l = V::LANES;
                    let sr = src_re.as_ptr();
                    let si = src_im.as_ptr();
                    let dr = dst_re.as_mut_ptr();
                    let di = dst_im.as_mut_ptr();
                    let tp = twiddles.as_ptr();

                    unsafe {
                        if m == 1 {
                            let mut p = 0;
                            while p + l <= q {
                                let y = bfly4_v(
                                    V::load_real(sr.add(p)),
                                    V::load_real(si.add(p)),
                                    V::load_real(sr.add(q + p)),
                                    V::load_real(si.add(q + p)),
                                    V::load_real(sr.add(2 * q + p)),
                                    V::load_real(si.add(2 * q + p)),
                                    V::load_real(sr.add(3 * q + p)),
                                    V::load_real(si.add(3 * q + p)),
                                    inverse,
                                );

                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * q + p), yr);
                                    V::store_real(di.add(t * q + p), yi);
                                }
                                p += l;
                            }

                            while p < q {
                                let y = bfly4_soa(
                                    Complex::new(src_re[p], src_im[p]),
                                    Complex::new(src_re[q + p], src_im[q + p]),
                                    Complex::new(src_re[2 * q + p], src_im[2 * q + p]),
                                    Complex::new(src_re[3 * q + p], src_im[3 * q + p]),
                                    inverse,
                                );
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * q + p].write(yt.re);
                                    dst_im[t * q + p].write(yt.im);
                                }
                                p += 1;
                            }
                            return;
                        }

                        if q == 1 {
                            let mut j = 0;
                            while j + l <= m {
                                let vr = V::load_strided4(sr.add(4 * j));
                                let vi = V::load_strided4(si.add(4 * j));
                                let (w1r, w1i) = V::load_complex(tp.add(j));
                                let (w2r, w2i) = V::load_complex(tp.add(m + j));
                                let (w3r, w3i) = V::load_complex(tp.add(2 * m + j));

                                let (v1r, v1i) = cmul_v(vr[1], vi[1], w1r, w1i, inverse);
                                let (v2r, v2i) = cmul_v(vr[2], vi[2], w2r, w2i, inverse);
                                let (v3r, v3i) = cmul_v(vr[3], vi[3], w3r, w3i, inverse);

                                let y =
                                    bfly4_v(vr[0], vi[0], v1r, v1i, v2r, v2i, v3r, v3i, inverse);

                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * m + j), yr);
                                    V::store_real(di.add(t * m + j), yi);
                                }
                                j += l;
                            }

                            while j < m {
                                let b = 4 * j;
                                let y = bfly4_soa(
                                    Complex::new(src_re[b], src_im[b]),
                                    cmul_dir(
                                        Complex::new(src_re[b + 1], src_im[b + 1]),
                                        twiddles[j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 2], src_im[b + 2]),
                                        twiddles[m + j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 3], src_im[b + 3]),
                                        twiddles[2 * m + j],
                                        inverse,
                                    ),
                                    inverse,
                                );
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * m + j].write(yt.re);
                                    dst_im[t * m + j].write(yt.im);
                                }
                                j += 1;
                            }
                            return;
                        }

                        let qm = m * q;
                        let stride = 4 * q;

                        for j in 0..m {
                            let tb = 3 * j;
                            let (w1, w2, w3) = (twiddles[tb], twiddles[tb + 1], twiddles[tb + 2]);
                            let (w1r, w1i) = (V::splat(w1.re), V::splat(w1.im));
                            let (w2r, w2i) = (V::splat(w2.re), V::splat(w2.im));
                            let (w3r, w3i) = (V::splat(w3.re), V::splat(w3.im));
                            let sb = j * stride;
                            let d0 = j * q;
                            let mut p = 0;

                            while p + l <= q {
                                let v0r = V::load_real(sr.add(sb + p));
                                let v0i = V::load_real(si.add(sb + p));
                                let (v1r, v1i) = cmul_v(
                                    V::load_real(sr.add(sb + q + p)),
                                    V::load_real(si.add(sb + q + p)),
                                    w1r,
                                    w1i,
                                    inverse,
                                );
                                let (v2r, v2i) = cmul_v(
                                    V::load_real(sr.add(sb + 2 * q + p)),
                                    V::load_real(si.add(sb + 2 * q + p)),
                                    w2r,
                                    w2i,
                                    inverse,
                                );
                                let (v3r, v3i) = cmul_v(
                                    V::load_real(sr.add(sb + 3 * q + p)),
                                    V::load_real(si.add(sb + 3 * q + p)),
                                    w3r,
                                    w3i,
                                    inverse,
                                );

                                let y = bfly4_v(v0r, v0i, v1r, v1i, v2r, v2i, v3r, v3i, inverse);

                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * qm + d0 + p), yr);
                                    V::store_real(di.add(t * qm + d0 + p), yi);
                                }
                                p += l;
                            }

                            while p < q {
                                let y = bfly4_soa(
                                    Complex::new(src_re[sb + p], src_im[sb + p]),
                                    cmul_dir(
                                        Complex::new(src_re[sb + q + p], src_im[sb + q + p]),
                                        w1,
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 2 * q + p], src_im[sb + 2 * q + p]),
                                        w2,
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 3 * q + p], src_im[sb + 3 * q + p]),
                                        w3,
                                        inverse,
                                    ),
                                    inverse,
                                );
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * qm + d0 + p].write(yt.re);
                                    dst_im[t * qm + d0 + p].write(yt.im);
                                }
                                p += 1;
                            }
                        }
                    }
                }

                #[allow(clippy::too_many_arguments)]
                $(#[target_feature(enable = $feat)])?
                pub(super) unsafe fn stage_radix5(
                    src_re: &[S],
                    src_im: &[S],
                    dst_re: &mut [MaybeUninit<S>],
                    dst_im: &mut [MaybeUninit<S>],
                    m: usize,
                    q: usize,
                    twiddles: &[Complex<S>],
                    inverse: bool,
                ) {
                    let n = 5 * m * q;
                    assert!(
                        src_re.len() >= n
                            && src_im.len() >= n
                            && dst_re.len() >= n
                            && dst_im.len() >= n
                            && twiddles.len() >= 4 * m
                    );

                    let l = V::LANES;
                    let sr = src_re.as_ptr();
                    let si = src_im.as_ptr();
                    let dr = dst_re.as_mut_ptr();
                    let di = dst_im.as_mut_ptr();
                    let tp = twiddles.as_ptr();

                    let c1_s = S::from_f64(0.309_016_994_374_947_45);
                    let c2_s = S::from_f64(-0.809_016_994_374_947_5);
                    let s1_abs = S::from_f64(0.951_056_516_295_153_5);
                    let s2_abs = S::from_f64(0.587_785_252_292_473_1);
                    let (s1_s, s2_s) = if inverse {
                        (s1_abs, s2_abs)
                    } else {
                        (-s1_abs, -s2_abs)
                    };

                    unsafe {
                        let (c1, c2, s1, s2, neg_s1) = (
                            V::splat(c1_s),
                            V::splat(c2_s),
                            V::splat(s1_s),
                            V::splat(s2_s),
                            V::splat(-s1_s),
                        );

                        if m == 1 {
                            let mut p = 0;
                            while p + l <= q {
                                let v = [
                                    (V::load_real(sr.add(p)), V::load_real(si.add(p))),
                                    (V::load_real(sr.add(q + p)), V::load_real(si.add(q + p))),
                                    (
                                        V::load_real(sr.add(2 * q + p)),
                                        V::load_real(si.add(2 * q + p)),
                                    ),
                                    (
                                        V::load_real(sr.add(3 * q + p)),
                                        V::load_real(si.add(3 * q + p)),
                                    ),
                                    (
                                        V::load_real(sr.add(4 * q + p)),
                                        V::load_real(si.add(4 * q + p)),
                                    ),
                                ];

                                let y = bfly5_v(v, c1, c2, s1, s2, neg_s1);
                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * q + p), yr);
                                    V::store_real(di.add(t * q + p), yi);
                                }
                                p += l;
                            }

                            while p < q {
                                let y = radix5_butterfly(
                                    Complex::new(src_re[p], src_im[p]),
                                    Complex::new(src_re[q + p], src_im[q + p]),
                                    Complex::new(src_re[2 * q + p], src_im[2 * q + p]),
                                    Complex::new(src_re[3 * q + p], src_im[3 * q + p]),
                                    Complex::new(src_re[4 * q + p], src_im[4 * q + p]),
                                    c1_s,
                                    c2_s,
                                    s1_s,
                                    s2_s,
                                );
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * q + p].write(yt.re);
                                    dst_im[t * q + p].write(yt.im);
                                }
                                p += 1;
                            }
                            return;
                        }

                        if q == 1 {
                            let mut j = 0;
                            while j + l <= m {
                                let v0 = (
                                    V::gather_real::<5>(sr.add(5 * j)),
                                    V::gather_real::<5>(si.add(5 * j)),
                                );
                                let mut v = [v0; 5];

                                for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                    let xr = V::gather_real::<5>(sr.add(5 * j + t));
                                    let xi = V::gather_real::<5>(si.add(5 * j + t));
                                    let (wr, wi) = V::load_complex(tp.add((t - 1) * m + j));
                                    *slot = cmul_v(xr, xi, wr, wi, inverse);
                                }

                                let y = bfly5_v(v, c1, c2, s1, s2, neg_s1);
                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * m + j), yr);
                                    V::store_real(di.add(t * m + j), yi);
                                }
                                j += l;
                            }

                            while j < m {
                                let b = 5 * j;
                                let y = radix5_butterfly(
                                    Complex::new(src_re[b], src_im[b]),
                                    cmul_dir(
                                        Complex::new(src_re[b + 1], src_im[b + 1]),
                                        twiddles[j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 2], src_im[b + 2]),
                                        twiddles[m + j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 3], src_im[b + 3]),
                                        twiddles[2 * m + j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 4], src_im[b + 4]),
                                        twiddles[3 * m + j],
                                        inverse,
                                    ),
                                    c1_s,
                                    c2_s,
                                    s1_s,
                                    s2_s,
                                );
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * m + j].write(yt.re);
                                    dst_im[t * m + j].write(yt.im);
                                }
                                j += 1;
                            }
                            return;
                        }

                        let qm = m * q;
                        let stride = 5 * q;

                        for j in 0..m {
                            let tb = 4 * j;
                            let ws = [
                                twiddles[tb],
                                twiddles[tb + 1],
                                twiddles[tb + 2],
                                twiddles[tb + 3],
                            ];
                            let wv = [
                                (V::splat(ws[0].re), V::splat(ws[0].im)),
                                (V::splat(ws[1].re), V::splat(ws[1].im)),
                                (V::splat(ws[2].re), V::splat(ws[2].im)),
                                (V::splat(ws[3].re), V::splat(ws[3].im)),
                            ];
                            let sb = j * stride;
                            let d0 = j * q;
                            let mut p = 0;

                            while p + l <= q {
                                let v0 = (
                                    V::load_real(sr.add(sb + p)),
                                    V::load_real(si.add(sb + p)),
                                );
                                let mut v = [v0; 5];

                                for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                    let xr = V::load_real(sr.add(sb + t * q + p));
                                    let xi = V::load_real(si.add(sb + t * q + p));
                                    *slot = cmul_v(xr, xi, wv[t - 1].0, wv[t - 1].1, inverse);
                                }

                                let y = bfly5_v(v, c1, c2, s1, s2, neg_s1);
                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * qm + d0 + p), yr);
                                    V::store_real(di.add(t * qm + d0 + p), yi);
                                }
                                p += l;
                            }

                            while p < q {
                                let y = radix5_butterfly(
                                    Complex::new(src_re[sb + p], src_im[sb + p]),
                                    cmul_dir(
                                        Complex::new(src_re[sb + q + p], src_im[sb + q + p]),
                                        ws[0],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 2 * q + p], src_im[sb + 2 * q + p]),
                                        ws[1],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 3 * q + p], src_im[sb + 3 * q + p]),
                                        ws[2],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 4 * q + p], src_im[sb + 4 * q + p]),
                                        ws[3],
                                        inverse,
                                    ),
                                    c1_s,
                                    c2_s,
                                    s1_s,
                                    s2_s,
                                );
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * qm + d0 + p].write(yt.re);
                                    dst_im[t * qm + d0 + p].write(yt.im);
                                }
                                p += 1;
                            }
                        }
                    }
                }

                #[allow(clippy::too_many_arguments)]
                $(#[target_feature(enable = $feat)])?
                pub(super) unsafe fn stage_radix7(
                    src_re: &[S],
                    src_im: &[S],
                    dst_re: &mut [MaybeUninit<S>],
                    dst_im: &mut [MaybeUninit<S>],
                    m: usize,
                    q: usize,
                    twiddles: &[Complex<S>],
                    inverse: bool,
                ) {
                    let n = 7 * m * q;
                    assert!(
                        src_re.len() >= n
                            && src_im.len() >= n
                            && dst_re.len() >= n
                            && dst_im.len() >= n
                            && twiddles.len() >= 6 * m
                    );

                    let l = V::LANES;
                    let sr = src_re.as_ptr();
                    let si = src_im.as_ptr();
                    let dr = dst_re.as_mut_ptr();
                    let di = dst_im.as_mut_ptr();
                    let tp = twiddles.as_ptr();

                    let c1_s = S::from_f64(6.234_898_018_587_336e-1);
                    let c2_s = S::from_f64(-2.225_209_339_563_143_4e-1);
                    let c3_s = S::from_f64(-9.009_688_679_024_19e-1);
                    let s1_abs = S::from_f64(7.818_314_824_680_298e-1);
                    let s2_abs = S::from_f64(9.749_279_121_818_236e-1);
                    let s3_abs = S::from_f64(4.338_837_391_175_582_3e-1);
                    let (s1_s, s2_s, s3_s) = if inverse {
                        (s1_abs, s2_abs, s3_abs)
                    } else {
                        (-s1_abs, -s2_abs, -s3_abs)
                    };

                    unsafe {
                        let (c1, c2, c3) = (V::splat(c1_s), V::splat(c2_s), V::splat(c3_s));
                        let (s1, s2, s3) = (V::splat(s1_s), V::splat(s2_s), V::splat(s3_s));
                        let (neg_s1, neg_s3) = (V::splat(-s1_s), V::splat(-s3_s));

                        if m == 1 {
                            let mut p = 0;
                            while p + l <= q {
                                let v0 = (V::load_real(sr.add(p)), V::load_real(si.add(p)));
                                let mut v = [v0; 7];
                                for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                    *slot = (
                                        V::load_real(sr.add(t * q + p)),
                                        V::load_real(si.add(t * q + p)),
                                    );
                                }

                                let y = bfly7_v(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3);
                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * q + p), yr);
                                    V::store_real(di.add(t * q + p), yi);
                                }
                                p += l;
                            }

                            while p < q {
                                let y = radix7_butterfly(
                                    Complex::new(src_re[p], src_im[p]),
                                    Complex::new(src_re[q + p], src_im[q + p]),
                                    Complex::new(src_re[2 * q + p], src_im[2 * q + p]),
                                    Complex::new(src_re[3 * q + p], src_im[3 * q + p]),
                                    Complex::new(src_re[4 * q + p], src_im[4 * q + p]),
                                    Complex::new(src_re[5 * q + p], src_im[5 * q + p]),
                                    Complex::new(src_re[6 * q + p], src_im[6 * q + p]),
                                    c1_s,
                                    c2_s,
                                    c3_s,
                                    s1_s,
                                    s2_s,
                                    s3_s,
                                );
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * q + p].write(yt.re);
                                    dst_im[t * q + p].write(yt.im);
                                }
                                p += 1;
                            }
                            return;
                        }

                        if q == 1 {
                            let mut j = 0;
                            while j + l <= m {
                                let v0 = (
                                    V::gather_real::<7>(sr.add(7 * j)),
                                    V::gather_real::<7>(si.add(7 * j)),
                                );
                                let mut v = [v0; 7];

                                for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                    let xr = V::gather_real::<7>(sr.add(7 * j + t));
                                    let xi = V::gather_real::<7>(si.add(7 * j + t));
                                    let (wr, wi) = V::load_complex(tp.add((t - 1) * m + j));
                                    *slot = cmul_v(xr, xi, wr, wi, inverse);
                                }

                                let y = bfly7_v(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3);
                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * m + j), yr);
                                    V::store_real(di.add(t * m + j), yi);
                                }
                                j += l;
                            }

                            while j < m {
                                let b = 7 * j;
                                let y = radix7_butterfly(
                                    Complex::new(src_re[b], src_im[b]),
                                    cmul_dir(
                                        Complex::new(src_re[b + 1], src_im[b + 1]),
                                        twiddles[j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 2], src_im[b + 2]),
                                        twiddles[m + j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 3], src_im[b + 3]),
                                        twiddles[2 * m + j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 4], src_im[b + 4]),
                                        twiddles[3 * m + j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 5], src_im[b + 5]),
                                        twiddles[4 * m + j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 6], src_im[b + 6]),
                                        twiddles[5 * m + j],
                                        inverse,
                                    ),
                                    c1_s,
                                    c2_s,
                                    c3_s,
                                    s1_s,
                                    s2_s,
                                    s3_s,
                                );
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * m + j].write(yt.re);
                                    dst_im[t * m + j].write(yt.im);
                                }
                                j += 1;
                            }
                            return;
                        }

                        let qm = m * q;
                        let stride = 7 * q;

                        for j in 0..m {
                            let tb = 6 * j;
                            let ws = [
                                twiddles[tb],
                                twiddles[tb + 1],
                                twiddles[tb + 2],
                                twiddles[tb + 3],
                                twiddles[tb + 4],
                                twiddles[tb + 5],
                            ];
                            let wv = [
                                (V::splat(ws[0].re), V::splat(ws[0].im)),
                                (V::splat(ws[1].re), V::splat(ws[1].im)),
                                (V::splat(ws[2].re), V::splat(ws[2].im)),
                                (V::splat(ws[3].re), V::splat(ws[3].im)),
                                (V::splat(ws[4].re), V::splat(ws[4].im)),
                                (V::splat(ws[5].re), V::splat(ws[5].im)),
                            ];
                            let sb = j * stride;
                            let d0 = j * q;
                            let mut p = 0;

                            while p + l <= q {
                                let v0 = (
                                    V::load_real(sr.add(sb + p)),
                                    V::load_real(si.add(sb + p)),
                                );
                                let mut v = [v0; 7];

                                for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                    let xr = V::load_real(sr.add(sb + t * q + p));
                                    let xi = V::load_real(si.add(sb + t * q + p));
                                    *slot = cmul_v(xr, xi, wv[t - 1].0, wv[t - 1].1, inverse);
                                }

                                let y = bfly7_v(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3);
                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * qm + d0 + p), yr);
                                    V::store_real(di.add(t * qm + d0 + p), yi);
                                }
                                p += l;
                            }

                            while p < q {
                                let y = radix7_butterfly(
                                    Complex::new(src_re[sb + p], src_im[sb + p]),
                                    cmul_dir(
                                        Complex::new(src_re[sb + q + p], src_im[sb + q + p]),
                                        ws[0],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 2 * q + p], src_im[sb + 2 * q + p]),
                                        ws[1],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 3 * q + p], src_im[sb + 3 * q + p]),
                                        ws[2],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 4 * q + p], src_im[sb + 4 * q + p]),
                                        ws[3],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 5 * q + p], src_im[sb + 5 * q + p]),
                                        ws[4],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 6 * q + p], src_im[sb + 6 * q + p]),
                                        ws[5],
                                        inverse,
                                    ),
                                    c1_s,
                                    c2_s,
                                    c3_s,
                                    s1_s,
                                    s2_s,
                                    s3_s,
                                );
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * qm + d0 + p].write(yt.re);
                                    dst_im[t * qm + d0 + p].write(yt.im);
                                }
                                p += 1;
                            }
                        }
                    }
                }

                #[allow(clippy::too_many_arguments)]
                $(#[target_feature(enable = $feat)])?
                pub(super) unsafe fn stage_radix8(
                    src_re: &[S],
                    src_im: &[S],
                    dst_re: &mut [MaybeUninit<S>],
                    dst_im: &mut [MaybeUninit<S>],
                    m: usize,
                    q: usize,
                    twiddles: &[Complex<S>],
                    inverse: bool,
                ) {
                    let n = 8 * m * q;
                    assert!(
                        src_re.len() >= n
                            && src_im.len() >= n
                            && dst_re.len() >= n
                            && dst_im.len() >= n
                            && twiddles.len() >= 7 * m
                    );

                    let l = V::LANES;
                    let sr = src_re.as_ptr();
                    let si = src_im.as_ptr();
                    let dr = dst_re.as_mut_ptr();
                    let di = dst_im.as_mut_ptr();
                    let tp = twiddles.as_ptr();

                    let c_s = S::from_f64(core::f64::consts::FRAC_1_SQRT_2);
                    let neg_c_s = -c_s;

                    unsafe {
                        let (cv, neg_cv) = (V::splat(c_s), V::splat(neg_c_s));

                        if m == 1 {
                            let mut p = 0;
                            while p + l <= q {
                                let v0 = (V::load_real(sr.add(p)), V::load_real(si.add(p)));
                                let mut v = [v0; 8];
                                for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                    *slot = (
                                        V::load_real(sr.add(t * q + p)),
                                        V::load_real(si.add(t * q + p)),
                                    );
                                }

                                let y = bfly8_v(v, cv, neg_cv, inverse);
                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * q + p), yr);
                                    V::store_real(di.add(t * q + p), yi);
                                }
                                p += l;
                            }

                            while p < q {
                                let y = radix8_butterfly(
                                    Complex::new(src_re[p], src_im[p]),
                                    Complex::new(src_re[q + p], src_im[q + p]),
                                    Complex::new(src_re[2 * q + p], src_im[2 * q + p]),
                                    Complex::new(src_re[3 * q + p], src_im[3 * q + p]),
                                    Complex::new(src_re[4 * q + p], src_im[4 * q + p]),
                                    Complex::new(src_re[5 * q + p], src_im[5 * q + p]),
                                    Complex::new(src_re[6 * q + p], src_im[6 * q + p]),
                                    Complex::new(src_re[7 * q + p], src_im[7 * q + p]),
                                    c_s,
                                    neg_c_s,
                                    inverse,
                                );
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * q + p].write(yt.re);
                                    dst_im[t * q + p].write(yt.im);
                                }
                                p += 1;
                            }
                            return;
                        }

                        if q == 1 {
                            let mut j = 0;
                            while j + l <= m {
                                let vr = V::load_strided8(sr.add(8 * j));
                                let vi = V::load_strided8(si.add(8 * j));
                                let mut v = [(vr[0], vi[0]); 8];

                                for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                    let (wr, wi) = V::load_complex(tp.add((t - 1) * m + j));
                                    *slot = cmul_v(vr[t], vi[t], wr, wi, inverse);
                                }

                                let y = bfly8_v(v, cv, neg_cv, inverse);
                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * m + j), yr);
                                    V::store_real(di.add(t * m + j), yi);
                                }
                                j += l;
                            }

                            while j < m {
                                let b = 8 * j;
                                let y = radix8_butterfly(
                                    Complex::new(src_re[b], src_im[b]),
                                    cmul_dir(
                                        Complex::new(src_re[b + 1], src_im[b + 1]),
                                        twiddles[j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 2], src_im[b + 2]),
                                        twiddles[m + j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 3], src_im[b + 3]),
                                        twiddles[2 * m + j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 4], src_im[b + 4]),
                                        twiddles[3 * m + j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 5], src_im[b + 5]),
                                        twiddles[4 * m + j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 6], src_im[b + 6]),
                                        twiddles[5 * m + j],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[b + 7], src_im[b + 7]),
                                        twiddles[6 * m + j],
                                        inverse,
                                    ),
                                    c_s,
                                    neg_c_s,
                                    inverse,
                                );
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * m + j].write(yt.re);
                                    dst_im[t * m + j].write(yt.im);
                                }
                                j += 1;
                            }
                            return;
                        }

                        let qm = m * q;
                        let stride = 8 * q;

                        for j in 0..m {
                            let tb = 7 * j;
                            let ws = [
                                twiddles[tb],
                                twiddles[tb + 1],
                                twiddles[tb + 2],
                                twiddles[tb + 3],
                                twiddles[tb + 4],
                                twiddles[tb + 5],
                                twiddles[tb + 6],
                            ];
                            let wv = [
                                (V::splat(ws[0].re), V::splat(ws[0].im)),
                                (V::splat(ws[1].re), V::splat(ws[1].im)),
                                (V::splat(ws[2].re), V::splat(ws[2].im)),
                                (V::splat(ws[3].re), V::splat(ws[3].im)),
                                (V::splat(ws[4].re), V::splat(ws[4].im)),
                                (V::splat(ws[5].re), V::splat(ws[5].im)),
                                (V::splat(ws[6].re), V::splat(ws[6].im)),
                            ];
                            let sb = j * stride;
                            let d0 = j * q;
                            let mut p = 0;

                            while p + l <= q {
                                let v0 = (
                                    V::load_real(sr.add(sb + p)),
                                    V::load_real(si.add(sb + p)),
                                );
                                let mut v = [v0; 8];

                                for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                    let xr = V::load_real(sr.add(sb + t * q + p));
                                    let xi = V::load_real(si.add(sb + t * q + p));
                                    *slot = cmul_v(xr, xi, wv[t - 1].0, wv[t - 1].1, inverse);
                                }

                                let y = bfly8_v(v, cv, neg_cv, inverse);
                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * qm + d0 + p), yr);
                                    V::store_real(di.add(t * qm + d0 + p), yi);
                                }
                                p += l;
                            }

                            while p < q {
                                let y = radix8_butterfly(
                                    Complex::new(src_re[sb + p], src_im[sb + p]),
                                    cmul_dir(
                                        Complex::new(src_re[sb + q + p], src_im[sb + q + p]),
                                        ws[0],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 2 * q + p], src_im[sb + 2 * q + p]),
                                        ws[1],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 3 * q + p], src_im[sb + 3 * q + p]),
                                        ws[2],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 4 * q + p], src_im[sb + 4 * q + p]),
                                        ws[3],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 5 * q + p], src_im[sb + 5 * q + p]),
                                        ws[4],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 6 * q + p], src_im[sb + 6 * q + p]),
                                        ws[5],
                                        inverse,
                                    ),
                                    cmul_dir(
                                        Complex::new(src_re[sb + 7 * q + p], src_im[sb + 7 * q + p]),
                                        ws[6],
                                        inverse,
                                    ),
                                    c_s,
                                    neg_c_s,
                                    inverse,
                                );
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * qm + d0 + p].write(yt.re);
                                    dst_im[t * qm + d0 + p].write(yt.im);
                                }
                                p += 1;
                            }
                        }
                    }
                }

                #[allow(clippy::too_many_arguments)]
                $(#[target_feature(enable = $feat)])?
                pub(super) unsafe fn stage_radix16(
                    src_re: &[S],
                    src_im: &[S],
                    dst_re: &mut [MaybeUninit<S>],
                    dst_im: &mut [MaybeUninit<S>],
                    m: usize,
                    q: usize,
                    twiddles: &[Complex<S>],
                    inverse: bool,
                ) {
                    let n = 16 * m * q;
                    assert!(
                        src_re.len() >= n
                            && src_im.len() >= n
                            && dst_re.len() >= n
                            && dst_im.len() >= n
                            && twiddles.len() >= 15 * m
                    );

                    let l = V::LANES;
                    let sr = src_re.as_ptr();
                    let si = src_im.as_ptr();
                    let dr = dst_re.as_mut_ptr();
                    let di = dst_im.as_mut_ptr();
                    let tp = twiddles.as_ptr();

                    unsafe {
                        if m == 1 {
                            let mut p = 0;
                            while p + l <= q {
                                let v0 = (V::load_real(sr.add(p)), V::load_real(si.add(p)));
                                let mut v = [v0; 16];
                                for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                    *slot = (
                                        V::load_real(sr.add(t * q + p)),
                                        V::load_real(si.add(t * q + p)),
                                    );
                                }

                                let y = bfly16_v(v, inverse);
                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * q + p), yr);
                                    V::store_real(di.add(t * q + p), yi);
                                }
                                p += l;
                            }

                            while p < q {
                                let mut v = [Complex::new(S::ZERO, S::ZERO); 16];
                                for (t, slot) in v.iter_mut().enumerate() {
                                    *slot = Complex::new(src_re[t * q + p], src_im[t * q + p]);
                                }

                                let y = radix16_butterfly(v, inverse);
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * q + p].write(yt.re);
                                    dst_im[t * q + p].write(yt.im);
                                }
                                p += 1;
                            }
                            return;
                        }

                        if q == 1 {
                            let mut j = 0;
                            while j + l <= m {
                                let vr = V::load_strided16(sr.add(16 * j));
                                let vi = V::load_strided16(si.add(16 * j));
                                let mut v = [(vr[0], vi[0]); 16];

                                for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                    let (wr, wi) = V::load_complex(tp.add((t - 1) * m + j));
                                    *slot = cmul_v(vr[t], vi[t], wr, wi, inverse);
                                }

                                let y = bfly16_v(v, inverse);
                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * m + j), yr);
                                    V::store_real(di.add(t * m + j), yi);
                                }
                                j += l;
                            }

                            while j < m {
                                let b = 16 * j;
                                let mut v = [Complex::new(S::ZERO, S::ZERO); 16];
                                v[0] = Complex::new(src_re[b], src_im[b]);

                                for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                    *slot = cmul_dir(
                                        Complex::new(src_re[b + t], src_im[b + t]),
                                        twiddles[(t - 1) * m + j],
                                        inverse,
                                    );
                                }

                                let y = radix16_butterfly(v, inverse);
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * m + j].write(yt.re);
                                    dst_im[t * m + j].write(yt.im);
                                }
                                j += 1;
                            }
                            return;
                        }

                        let qm = m * q;
                        let stride = 16 * q;

                        for j in 0..m {
                            let tb = 15 * j;
                            let mut wv = [(V::splat(S::ZERO), V::splat(S::ZERO)); 15];
                            for (t, slot) in wv.iter_mut().enumerate() {
                                let w = twiddles[tb + t];
                                *slot = (V::splat(w.re), V::splat(w.im));
                            }

                            let sb = j * stride;
                            let d0 = j * q;
                            let mut p = 0;

                            while p + l <= q {
                                let v0 = (
                                    V::load_real(sr.add(sb + p)),
                                    V::load_real(si.add(sb + p)),
                                );
                                let mut v = [v0; 16];

                                for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                    let xr = V::load_real(sr.add(sb + t * q + p));
                                    let xi = V::load_real(si.add(sb + t * q + p));
                                    *slot = cmul_v(xr, xi, wv[t - 1].0, wv[t - 1].1, inverse);
                                }

                                let y = bfly16_v(v, inverse);
                                for (t, &(yr, yi)) in y.iter().enumerate() {
                                    V::store_real(dr.add(t * qm + d0 + p), yr);
                                    V::store_real(di.add(t * qm + d0 + p), yi);
                                }
                                p += l;
                            }

                            while p < q {
                                let mut v = [Complex::new(S::ZERO, S::ZERO); 16];
                                v[0] = Complex::new(src_re[sb + p], src_im[sb + p]);

                                for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                    *slot = cmul_dir(
                                        Complex::new(src_re[sb + t * q + p], src_im[sb + t * q + p]),
                                        twiddles[tb + t - 1],
                                        inverse,
                                    );
                                }

                                let y = radix16_butterfly(v, inverse);
                                for (t, &yt) in y.iter().enumerate() {
                                    dst_re[t * qm + d0 + p].write(yt.re);
                                    dst_im[t * qm + d0 + p].write(yt.im);
                                }
                                p += 1;
                            }
                        }
                    }
                }

                #[allow(clippy::too_many_arguments)]
                $(#[target_feature(enable = $feat)])?
                pub(super) unsafe fn dif_split_radix4(
                    src_re: &[S],
                    src_im: &[S],
                    dst_re: &mut [MaybeUninit<S>],
                    dst_im: &mut [MaybeUninit<S>],
                    m: usize,
                    dst_stride: usize,
                    twiddles: &[Complex<S>],
                    inverse: bool,
                ) {
                    assert!(
                        src_re.len() >= 4 * m
                            && src_im.len() >= 4 * m
                            && dst_re.len() >= 3 * dst_stride + m
                            && dst_im.len() >= 3 * dst_stride + m
                            && twiddles.len() >= 3 * m
                    );

                    let l = V::LANES;
                    let sr = src_re.as_ptr();
                    let si = src_im.as_ptr();
                    let dr = dst_re.as_mut_ptr();
                    let di = dst_im.as_mut_ptr();
                    let tp = twiddles.as_ptr();

                    unsafe {
                        let mut j = 0;

                        while j + l <= m {
                            let y = bfly4_v(
                                V::load_real(sr.add(j)),
                                V::load_real(si.add(j)),
                                V::load_real(sr.add(m + j)),
                                V::load_real(si.add(m + j)),
                                V::load_real(sr.add(2 * m + j)),
                                V::load_real(si.add(2 * m + j)),
                                V::load_real(sr.add(3 * m + j)),
                                V::load_real(si.add(3 * m + j)),
                                inverse,
                            );

                            let (w1r, w1i) = V::load_complex(tp.add(j));
                            let (w2r, w2i) = V::load_complex(tp.add(m + j));
                            let (w3r, w3i) = V::load_complex(tp.add(2 * m + j));

                            let (z1r, z1i) = cmul_v(y[1].0, y[1].1, w1r, w1i, inverse);
                            let (z2r, z2i) = cmul_v(y[2].0, y[2].1, w2r, w2i, inverse);
                            let (z3r, z3i) = cmul_v(y[3].0, y[3].1, w3r, w3i, inverse);

                            V::store_real(dr.add(j), y[0].0);
                            V::store_real(di.add(j), y[0].1);
                            V::store_real(dr.add(dst_stride + j), z1r);
                            V::store_real(di.add(dst_stride + j), z1i);
                            V::store_real(dr.add(2 * dst_stride + j), z2r);
                            V::store_real(di.add(2 * dst_stride + j), z2i);
                            V::store_real(dr.add(3 * dst_stride + j), z3r);
                            V::store_real(di.add(3 * dst_stride + j), z3i);

                            j += l;
                        }

                        while j < m {
                            let y = bfly4_soa(
                                Complex::new(src_re[j], src_im[j]),
                                Complex::new(src_re[m + j], src_im[m + j]),
                                Complex::new(src_re[2 * m + j], src_im[2 * m + j]),
                                Complex::new(src_re[3 * m + j], src_im[3 * m + j]),
                                inverse,
                            );

                            dst_re[j].write(y[0].re);
                            dst_im[j].write(y[0].im);

                            let z1 = cmul_dir(y[1], twiddles[j], inverse);
                            let z2 = cmul_dir(y[2], twiddles[m + j], inverse);
                            let z3 = cmul_dir(y[3], twiddles[2 * m + j], inverse);

                            dst_re[dst_stride + j].write(z1.re);
                            dst_im[dst_stride + j].write(z1.im);
                            dst_re[2 * dst_stride + j].write(z2.re);
                            dst_im[2 * dst_stride + j].write(z2.im);
                            dst_re[3 * dst_stride + j].write(z3.re);
                            dst_im[3 * dst_stride + j].write(z3.im);

                            j += 1;
                        }
                    }
                }

                #[allow(clippy::too_many_arguments)]
                $(#[target_feature(enable = $feat)])?
                pub(super) unsafe fn dif_split_radix8(
                    src_re: &[S],
                    src_im: &[S],
                    dst_re: &mut [MaybeUninit<S>],
                    dst_im: &mut [MaybeUninit<S>],
                    m: usize,
                    dst_stride: usize,
                    twiddles: &[Complex<S>],
                    inverse: bool,
                ) {
                    assert!(
                        src_re.len() >= 8 * m
                            && src_im.len() >= 8 * m
                            && dst_re.len() >= 7 * dst_stride + m
                            && dst_im.len() >= 7 * dst_stride + m
                            && twiddles.len() >= 7 * m
                    );

                    let c_s = S::from_f64(core::f64::consts::FRAC_1_SQRT_2);
                    let neg_c_s = -c_s;
                    let l = V::LANES;
                    let sr = src_re.as_ptr();
                    let si = src_im.as_ptr();
                    let dr = dst_re.as_mut_ptr();
                    let di = dst_im.as_mut_ptr();
                    let tp = twiddles.as_ptr();

                    unsafe {
                        let cv = V::splat(c_s);
                        let neg_cv = V::splat(neg_c_s);
                        let mut j = 0;

                        while j + l <= m {
                            let v = [
                                (V::load_real(sr.add(j)), V::load_real(si.add(j))),
                                (V::load_real(sr.add(m + j)), V::load_real(si.add(m + j))),
                                (
                                    V::load_real(sr.add(2 * m + j)),
                                    V::load_real(si.add(2 * m + j)),
                                ),
                                (
                                    V::load_real(sr.add(3 * m + j)),
                                    V::load_real(si.add(3 * m + j)),
                                ),
                                (
                                    V::load_real(sr.add(4 * m + j)),
                                    V::load_real(si.add(4 * m + j)),
                                ),
                                (
                                    V::load_real(sr.add(5 * m + j)),
                                    V::load_real(si.add(5 * m + j)),
                                ),
                                (
                                    V::load_real(sr.add(6 * m + j)),
                                    V::load_real(si.add(6 * m + j)),
                                ),
                                (
                                    V::load_real(sr.add(7 * m + j)),
                                    V::load_real(si.add(7 * m + j)),
                                ),
                            ];

                            let y = bfly8_v(v, cv, neg_cv, inverse);

                            V::store_real(dr.add(j), y[0].0);
                            V::store_real(di.add(j), y[0].1);

                            for (p, &(yr, yi)) in y.iter().enumerate().skip(1) {
                                let (wr, wi) = V::load_complex(tp.add((p - 1) * m + j));
                                let (zr, zi) = cmul_v(yr, yi, wr, wi, inverse);
                                V::store_real(dr.add(p * dst_stride + j), zr);
                                V::store_real(di.add(p * dst_stride + j), zi);
                            }

                            j += l;
                        }

                        while j < m {
                            let y = radix8_butterfly(
                                Complex::new(src_re[j], src_im[j]),
                                Complex::new(src_re[m + j], src_im[m + j]),
                                Complex::new(src_re[2 * m + j], src_im[2 * m + j]),
                                Complex::new(src_re[3 * m + j], src_im[3 * m + j]),
                                Complex::new(src_re[4 * m + j], src_im[4 * m + j]),
                                Complex::new(src_re[5 * m + j], src_im[5 * m + j]),
                                Complex::new(src_re[6 * m + j], src_im[6 * m + j]),
                                Complex::new(src_re[7 * m + j], src_im[7 * m + j]),
                                c_s,
                                neg_c_s,
                                inverse,
                            );

                            dst_re[j].write(y[0].re);
                            dst_im[j].write(y[0].im);

                            for (p, &yp) in y.iter().enumerate().skip(1) {
                                let z = cmul_dir(yp, twiddles[(p - 1) * m + j], inverse);
                                dst_re[p * dst_stride + j].write(z.re);
                                dst_im[p * dst_stride + j].write(z.im);
                            }

                            j += 1;
                        }
                    }
                }

                $(#[target_feature(enable = $feat)])?
                unsafe fn interleave_plane(
                    src: *const S,
                    dst: *mut S,
                    radix: usize,
                    m: usize,
                    stride: usize,
                ) {
                    let l = V::LANES;

                    unsafe {
                        let mut q = 0usize;

                        if radix == 4 {
                            while q + l <= m {
                                let rows = [
                                    V::load_real(src.add(q)),
                                    V::load_real(src.add(stride + q)),
                                    V::load_real(src.add(2 * stride + q)),
                                    V::load_real(src.add(3 * stride + q)),
                                ];
                                V::store_interleaved4(dst.add(4 * q), rows);
                                q += l;
                            }

                            while q < m {
                                let d = dst.add(4 * q);
                                *d = *src.add(q);
                                *d.add(1) = *src.add(stride + q);
                                *d.add(2) = *src.add(2 * stride + q);
                                *d.add(3) = *src.add(3 * stride + q);
                                q += 1;
                            }
                        } else {
                            while q + l <= m {
                                let rows = [
                                    V::load_real(src.add(q)),
                                    V::load_real(src.add(stride + q)),
                                    V::load_real(src.add(2 * stride + q)),
                                    V::load_real(src.add(3 * stride + q)),
                                    V::load_real(src.add(4 * stride + q)),
                                    V::load_real(src.add(5 * stride + q)),
                                    V::load_real(src.add(6 * stride + q)),
                                    V::load_real(src.add(7 * stride + q)),
                                ];
                                V::store_interleaved8(dst.add(8 * q), rows);
                                q += l;
                            }

                            while q < m {
                                let d = dst.add(8 * q);
                                for p in 0..8usize {
                                    *d.add(p) = *src.add(p * stride + q);
                                }
                                q += 1;
                            }
                        }
                    }
                }

                $(#[target_feature(enable = $feat)])?
                pub(super) unsafe fn dif_interleave_split(
                    src_re: &[MaybeUninit<S>],
                    src_im: &[MaybeUninit<S>],
                    dst_re: &mut [S],
                    dst_im: &mut [S],
                    radix: usize,
                    m: usize,
                    stride: usize,
                ) {
                    unsafe {
                        interleave_plane(
                            src_re.as_ptr().cast::<S>(),
                            dst_re.as_mut_ptr(),
                            radix,
                            m,
                            stride,
                        );
                        interleave_plane(
                            src_im.as_ptr().cast::<S>(),
                            dst_im.as_mut_ptr(),
                            radix,
                            m,
                            stride,
                        );
                    }
                }

                $(#[target_feature(enable = $feat)])?
                pub(super) unsafe fn cmul_split_by_complex_dir(
                    re: &mut [S],
                    im: &mut [S],
                    twiddles: &[Complex<S>],
                    inverse: bool,
                ) {
                    let n = re.len().min(im.len()).min(twiddles.len());
                    let l = V::LANES;
                    let rp = re.as_mut_ptr();
                    let ip = im.as_mut_ptr();
                    let tp = twiddles.as_ptr();

                    unsafe {
                        let mut i = 0;
                        while i + l <= n {
                            let ar = V::load_real(rp.add(i));
                            let ai = V::load_real(ip.add(i));
                            let (wr, wi) = V::load_complex(tp.add(i));
                            let (rr, ri) = cmul_v(ar, ai, wr, wi, inverse);

                            V::store_real(rp.add(i).cast::<MaybeUninit<S>>(), rr);
                            V::store_real(ip.add(i).cast::<MaybeUninit<S>>(), ri);
                            i += l;
                        }

                        while i < n {
                            let z = cmul_dir(Complex::new(re[i], im[i]), twiddles[i], inverse);
                            re[i] = z.re;
                            im[i] = z.im;
                            i += 1;
                        }
                    }
                }

                $(#[target_feature(enable = $feat)])?
                pub(super) unsafe fn scale_slice(re: &mut [S], im: &mut [S], scale: S) {
                    let n = re.len();
                    let l = V::LANES;
                    let rp = re.as_mut_ptr();
                    let ip = im.as_mut_ptr();

                    unsafe {
                        let sv = V::splat(scale);
                        let mut i = 0;

                        while i + l <= n {
                            let r = V::load_real(rp.add(i)).mul(sv);
                            let im_v = V::load_real(ip.add(i)).mul(sv);
                            V::store_real(rp.add(i).cast::<MaybeUninit<S>>(), r);
                            V::store_real(ip.add(i).cast::<MaybeUninit<S>>(), im_v);
                            i += l;
                        }

                        while i < n {
                            re[i] *= scale;
                            im[i] *= scale;
                            i += 1;
                        }
                    }
                }

                $(#[target_feature(enable = $feat)])?
                pub(super) unsafe fn pack_split_to_complex(
                    re: &[S],
                    im: &[S],
                    dst: &mut [MaybeUninit<Complex<S>>],
                ) {
                    let n = re.len();
                    let l = V::LANES;
                    let rp = re.as_ptr();
                    let ip = im.as_ptr();
                    let dp = dst.as_mut_ptr();

                    unsafe {
                        let mut i = 0;

                        while i + l <= n {
                            let r = V::load_real(rp.add(i));
                            let im_v = V::load_real(ip.add(i));
                            V::store_complex(dp.add(i), r, im_v);
                            i += l;
                        }

                        while i < n {
                            dst[i].write(Complex::new(re[i], im[i]));
                            i += 1;
                        }
                    }
                }

                $(#[target_feature(enable = $feat)])?
                pub(super) unsafe fn unpack_complex_to_split(
                    src: &[Complex<S>],
                    re: &mut [S],
                    im: &mut [S],
                ) {
                    let n = src.len();
                    let l = V::LANES;
                    let sp = src.as_ptr();
                    let rp = re.as_mut_ptr();
                    let ip = im.as_mut_ptr();

                    unsafe {
                        let mut i = 0;

                        while i + l <= n {
                            let (r, im_v) = V::load_complex(sp.add(i));
                            V::store_real(rp.add(i).cast::<MaybeUninit<S>>(), r);
                            V::store_real(ip.add(i).cast::<MaybeUninit<S>>(), im_v);
                            i += l;
                        }

                        while i < n {
                            re[i] = src[i].re;
                            im[i] = src[i].im;
                            i += 1;
                        }
                    }
                }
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
                        let sr = core::slice::from_raw_parts(
                            src_re.as_ptr().cast::<f64>(),
                            src_re.len(),
                        );
                        let si = core::slice::from_raw_parts(
                            src_im.as_ptr().cast::<f64>(),
                            src_im.len(),
                        );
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
                        let sr = core::slice::from_raw_parts(
                            src_re.as_ptr().cast::<f32>(),
                            src_re.len(),
                        );
                        let si = core::slice::from_raw_parts(
                            src_im.as_ptr().cast::<f32>(),
                            src_im.len(),
                        );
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
                let dr = core::slice::from_raw_parts_mut(
                    dst_re.as_mut_ptr().cast::<f64>(),
                    dst_re.len(),
                );
                let di = core::slice::from_raw_parts_mut(
                    dst_im.as_mut_ptr().cast::<f64>(),
                    dst_im.len(),
                );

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
                let dr = core::slice::from_raw_parts_mut(
                    dst_re.as_mut_ptr().cast::<f32>(),
                    dst_re.len(),
                );
                let di = core::slice::from_raw_parts_mut(
                    dst_im.as_mut_ptr().cast::<f32>(),
                    dst_im.len(),
                );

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
}

// ============================================================================
// AArch64 NEON In-Register Small SoA Codelets (N = 16, 32, 64, 128)
// ============================================================================

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod neon_small {
    use core::any::TypeId;
    use core::arch::aarch64::{
        float32x4_t, vdupq_n_f32, vdupq_n_f64, vld1q_f32, vld1q_f64, vld2q_f32, vld2q_f64,
        vreinterpretq_f32_f64, vreinterpretq_f64_f32, vst1q_f32, vst1q_f64, vtrn1q_f32, vtrn1q_f64,
        vtrn2q_f32, vtrn2q_f64, vzip1q_f64, vzip2q_f64,
    };
    use core::mem::MaybeUninit;

    use broomstick_complex::Complex;
    use broomstick_core::Float;

    use super::super::simd::{NeonF32x4, NeonF64x2, SimdVec};

    #[inline(always)]
    unsafe fn cmul_v<V: SimdVec>(ar: V, ai: V, br: V, bi: V, inverse: bool) -> (V, V) {
        unsafe {
            if inverse {
                (ar.fmadd(br, ai.mul(bi)), ai.fmadd(br, ar.mul(bi).neg()))
            } else {
                (ar.fmadd(br, ai.mul(bi).neg()), ar.fmadd(bi, ai.mul(br)))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn bfly4_v<V: SimdVec>(
        v0r: V,
        v0i: V,
        v1r: V,
        v1i: V,
        v2r: V,
        v2i: V,
        v3r: V,
        v3i: V,
        inverse: bool,
    ) -> [(V, V); 4] {
        unsafe {
            let t0r = v0r.add(v2r);
            let t0i = v0i.add(v2i);
            let t1r = v0r.sub(v2r);
            let t1i = v0i.sub(v2i);
            let t2r = v1r.add(v3r);
            let t2i = v1i.add(v3i);
            let t3r = v1r.sub(v3r);
            let t3i = v1i.sub(v3i);

            let (rot_r, rot_i) = if inverse {
                (t3i.neg(), t3r)
            } else {
                (t3i, t3r.neg())
            };

            [
                (t0r.add(t2r), t0i.add(t2i)),
                (t1r.add(rot_r), t1i.add(rot_i)),
                (t0r.sub(t2r), t0i.sub(t2i)),
                (t1r.sub(rot_r), t1i.sub(rot_i)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn bfly8_v<V: SimdVec>(v: [(V, V); 8], c: V, neg_c: V, inverse: bool) -> [(V, V); 8] {
        unsafe {
            let e = bfly4_v(
                v[0].0, v[0].1, v[2].0, v[2].1, v[4].0, v[4].1, v[6].0, v[6].1, inverse,
            );
            let o = bfly4_v(
                v[1].0, v[1].1, v[3].0, v[3].1, v[5].0, v[5].1, v[7].0, v[7].1, inverse,
            );

            let (u1, u2, u3) = if inverse {
                (
                    (c.mul(o[1].0.sub(o[1].1)), c.mul(o[1].1.add(o[1].0))),
                    (o[2].1.neg(), o[2].0),
                    (neg_c.mul(o[3].0.add(o[3].1)), c.mul(o[3].0.sub(o[3].1))),
                )
            } else {
                (
                    (c.mul(o[1].0.add(o[1].1)), c.mul(o[1].1.sub(o[1].0))),
                    (o[2].1, o[2].0.neg()),
                    (c.mul(o[3].1.sub(o[3].0)), neg_c.mul(o[3].0.add(o[3].1))),
                )
            };

            [
                (e[0].0.add(o[0].0), e[0].1.add(o[0].1)),
                (e[1].0.add(u1.0), e[1].1.add(u1.1)),
                (e[2].0.add(u2.0), e[2].1.add(u2.1)),
                (e[3].0.add(u3.0), e[3].1.add(u3.1)),
                (e[0].0.sub(o[0].0), e[0].1.sub(o[0].1)),
                (e[1].0.sub(u1.0), e[1].1.sub(u1.1)),
                (e[2].0.sub(u2.0), e[2].1.sub(u2.1)),
                (e[3].0.sub(u3.0), e[3].1.sub(u3.1)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn bfly16_v<V: SimdVec>(v: [(V, V); 16], inverse: bool) -> [(V, V); 16] {
        unsafe {
            let c8 = V::splat(V::Scalar::from_f64(0.923_879_532_511_286_7));
            let s8 = V::splat(V::Scalar::from_f64(0.382_683_432_365_089_8));
            let sq = V::splat(V::Scalar::from_f64(core::f64::consts::FRAC_1_SQRT_2));

            let c0 = bfly4_v(
                v[0].0, v[0].1, v[4].0, v[4].1, v[8].0, v[8].1, v[12].0, v[12].1, inverse,
            );
            let c1 = bfly4_v(
                v[1].0, v[1].1, v[5].0, v[5].1, v[9].0, v[9].1, v[13].0, v[13].1, inverse,
            );
            let c2 = bfly4_v(
                v[2].0, v[2].1, v[6].0, v[6].1, v[10].0, v[10].1, v[14].0, v[14].1, inverse,
            );
            let c3 = bfly4_v(
                v[3].0, v[3].1, v[7].0, v[7].1, v[11].0, v[11].1, v[15].0, v[15].1, inverse,
            );

            let (w1i, w2i, w3i, w6i, w9i) = if inverse {
                (s8, sq, c8, sq, s8.neg())
            } else {
                (s8.neg(), sq.neg(), c8.neg(), sq.neg(), s8)
            };
            let neg_sq = sq.neg();
            let neg_c8 = c8.neg();

            let m11 = cmul_v(c1[1].0, c1[1].1, c8, w1i, false);
            let m21 = cmul_v(c2[1].0, c2[1].1, sq, w2i, false);
            let m31 = cmul_v(c3[1].0, c3[1].1, s8, w3i, false);

            let m12 = cmul_v(c1[2].0, c1[2].1, sq, w2i, false);
            let m22 = if inverse {
                (c2[2].1.neg(), c2[2].0)
            } else {
                (c2[2].1, c2[2].0.neg())
            };
            let m32 = cmul_v(c3[2].0, c3[2].1, neg_sq, w6i, false);

            let m13 = cmul_v(c1[3].0, c1[3].1, s8, w3i, false);
            let m23 = cmul_v(c2[3].0, c2[3].1, neg_sq, w6i, false);
            let m33 = cmul_v(c3[3].0, c3[3].1, neg_c8, w9i, false);

            let r0 = bfly4_v(
                c0[0].0, c0[0].1, c1[0].0, c1[0].1, c2[0].0, c2[0].1, c3[0].0, c3[0].1, inverse,
            );
            let r1 = bfly4_v(
                c0[1].0, c0[1].1, m11.0, m11.1, m21.0, m21.1, m31.0, m31.1, inverse,
            );
            let r2 = bfly4_v(
                c0[2].0, c0[2].1, m12.0, m12.1, m22.0, m22.1, m32.0, m32.1, inverse,
            );
            let r3 = bfly4_v(
                c0[3].0, c0[3].1, m13.0, m13.1, m23.0, m23.1, m33.0, m33.1, inverse,
            );

            [
                r0[0], r1[0], r2[0], r3[0], r0[1], r1[1], r2[1], r3[1], r0[2], r1[2], r2[2], r3[2],
                r0[3], r1[3], r2[3], r3[3],
            ]
        }
    }

    #[inline(always)]
    unsafe fn transpose_4x4_f32(
        r0: float32x4_t,
        r1: float32x4_t,
        r2: float32x4_t,
        r3: float32x4_t,
    ) -> [float32x4_t; 4] {
        unsafe {
            let t0 = vreinterpretq_f64_f32(vtrn1q_f32(r0, r1));
            let t1 = vreinterpretq_f64_f32(vtrn2q_f32(r0, r1));
            let t2 = vreinterpretq_f64_f32(vtrn1q_f32(r2, r3));
            let t3 = vreinterpretq_f64_f32(vtrn2q_f32(r2, r3));

            [
                vreinterpretq_f32_f64(vzip1q_f64(t0, t2)),
                vreinterpretq_f32_f64(vzip1q_f64(t1, t3)),
                vreinterpretq_f32_f64(vzip2q_f64(t0, t2)),
                vreinterpretq_f32_f64(vzip2q_f64(t1, t3)),
            ]
        }
    }

    #[inline]
    pub(super) fn try_fft_16<F: Float>(re: &mut [F], im: &mut [F], inverse: bool) -> bool {
        assert!(re.len() >= 16 && im.len() >= 16);

        if TypeId::of::<F>() == TypeId::of::<f64>() {
            unsafe {
                let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), 16);
                let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), 16);
                fft_16_f64(r, i, inverse);
            }
            return true;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            unsafe {
                let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), 16);
                let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), 16);
                fft_16_f32(r, i, inverse);
            }
            return true;
        }

        false
    }

    fn fft_16_f64(re: &mut [f64], im: &mut [f64], inverse: bool) {
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let c8 = 0.923_879_532_511_286_7_f64;
        let s8 = 0.382_683_432_365_089_8_f64;
        let sq = core::f64::consts::FRAC_1_SQRT_2;
        let sgn = if inverse { 1.0_f64 } else { -1.0_f64 };

        unsafe {
            let mut ya = bfly4_v(
                NeonF64x2(vld1q_f64(rp)),
                NeonF64x2(vld1q_f64(ip)),
                NeonF64x2(vld1q_f64(rp.add(4))),
                NeonF64x2(vld1q_f64(ip.add(4))),
                NeonF64x2(vld1q_f64(rp.add(8))),
                NeonF64x2(vld1q_f64(ip.add(8))),
                NeonF64x2(vld1q_f64(rp.add(12))),
                NeonF64x2(vld1q_f64(ip.add(12))),
                inverse,
            );
            let mut yb = bfly4_v(
                NeonF64x2(vld1q_f64(rp.add(2))),
                NeonF64x2(vld1q_f64(ip.add(2))),
                NeonF64x2(vld1q_f64(rp.add(6))),
                NeonF64x2(vld1q_f64(ip.add(6))),
                NeonF64x2(vld1q_f64(rp.add(10))),
                NeonF64x2(vld1q_f64(ip.add(10))),
                NeonF64x2(vld1q_f64(rp.add(14))),
                NeonF64x2(vld1q_f64(ip.add(14))),
                inverse,
            );

            let w1a_r = [1.0, c8];
            let w1a_i = [0.0, sgn * s8];
            let w1b_r = [sq, s8];
            let w1b_i = [sgn * sq, sgn * c8];

            let w2a_r = [1.0, sq];
            let w2a_i = [0.0, sgn * sq];
            let w2b_r = [0.0, -sq];
            let w2b_i = [sgn, sgn * sq];

            let w3a_r = [1.0, s8];
            let w3a_i = [0.0, sgn * c8];
            let w3b_r = [-sq, -c8];
            let w3b_i = [sgn * sq, -sgn * s8];

            ya[1] = cmul_v(
                ya[1].0,
                ya[1].1,
                NeonF64x2(vld1q_f64(w1a_r.as_ptr())),
                NeonF64x2(vld1q_f64(w1a_i.as_ptr())),
                false,
            );
            yb[1] = cmul_v(
                yb[1].0,
                yb[1].1,
                NeonF64x2(vld1q_f64(w1b_r.as_ptr())),
                NeonF64x2(vld1q_f64(w1b_i.as_ptr())),
                false,
            );
            ya[2] = cmul_v(
                ya[2].0,
                ya[2].1,
                NeonF64x2(vld1q_f64(w2a_r.as_ptr())),
                NeonF64x2(vld1q_f64(w2a_i.as_ptr())),
                false,
            );
            yb[2] = cmul_v(
                yb[2].0,
                yb[2].1,
                NeonF64x2(vld1q_f64(w2b_r.as_ptr())),
                NeonF64x2(vld1q_f64(w2b_i.as_ptr())),
                false,
            );
            ya[3] = cmul_v(
                ya[3].0,
                ya[3].1,
                NeonF64x2(vld1q_f64(w3a_r.as_ptr())),
                NeonF64x2(vld1q_f64(w3a_i.as_ptr())),
                false,
            );
            yb[3] = cmul_v(
                yb[3].0,
                yb[3].1,
                NeonF64x2(vld1q_f64(w3b_r.as_ptr())),
                NeonF64x2(vld1q_f64(w3b_i.as_ptr())),
                false,
            );

            let oa = bfly4_v(
                NeonF64x2(vtrn1q_f64(ya[0].0.0, ya[1].0.0)),
                NeonF64x2(vtrn1q_f64(ya[0].1.0, ya[1].1.0)),
                NeonF64x2(vtrn2q_f64(ya[0].0.0, ya[1].0.0)),
                NeonF64x2(vtrn2q_f64(ya[0].1.0, ya[1].1.0)),
                NeonF64x2(vtrn1q_f64(yb[0].0.0, yb[1].0.0)),
                NeonF64x2(vtrn1q_f64(yb[0].1.0, yb[1].1.0)),
                NeonF64x2(vtrn2q_f64(yb[0].0.0, yb[1].0.0)),
                NeonF64x2(vtrn2q_f64(yb[0].1.0, yb[1].1.0)),
                inverse,
            );
            let ob = bfly4_v(
                NeonF64x2(vtrn1q_f64(ya[2].0.0, ya[3].0.0)),
                NeonF64x2(vtrn1q_f64(ya[2].1.0, ya[3].1.0)),
                NeonF64x2(vtrn2q_f64(ya[2].0.0, ya[3].0.0)),
                NeonF64x2(vtrn2q_f64(ya[2].1.0, ya[3].1.0)),
                NeonF64x2(vtrn1q_f64(yb[2].0.0, yb[3].0.0)),
                NeonF64x2(vtrn1q_f64(yb[2].1.0, yb[3].1.0)),
                NeonF64x2(vtrn2q_f64(yb[2].0.0, yb[3].0.0)),
                NeonF64x2(vtrn2q_f64(yb[2].1.0, yb[3].1.0)),
                inverse,
            );

            for k2 in 0..4usize {
                vst1q_f64(rp.add(4 * k2), oa[k2].0.0);
                vst1q_f64(ip.add(4 * k2), oa[k2].1.0);
                vst1q_f64(rp.add(4 * k2 + 2), ob[k2].0.0);
                vst1q_f64(ip.add(4 * k2 + 2), ob[k2].1.0);
            }
        }
    }

    fn fft_16_f32(re: &mut [f32], im: &mut [f32], inverse: bool) {
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let c8 = 0.923_879_532_511_286_7_f64 as f32;
        let s8 = 0.382_683_432_365_089_8_f64 as f32;
        let sq = core::f64::consts::FRAC_1_SQRT_2 as f32;
        let sgn = if inverse { 1.0_f32 } else { -1.0_f32 };

        unsafe {
            let mut y = bfly4_v(
                NeonF32x4(vld1q_f32(rp)),
                NeonF32x4(vld1q_f32(ip)),
                NeonF32x4(vld1q_f32(rp.add(4))),
                NeonF32x4(vld1q_f32(ip.add(4))),
                NeonF32x4(vld1q_f32(rp.add(8))),
                NeonF32x4(vld1q_f32(ip.add(8))),
                NeonF32x4(vld1q_f32(rp.add(12))),
                NeonF32x4(vld1q_f32(ip.add(12))),
                inverse,
            );

            let w1r = [1.0_f32, c8, sq, s8];
            let w1i = [0.0_f32, sgn * s8, sgn * sq, sgn * c8];
            let w2r = [1.0_f32, sq, 0.0, -sq];
            let w2i = [0.0_f32, sgn * sq, sgn, sgn * sq];
            let w3r = [1.0_f32, s8, -sq, -c8];
            let w3i = [0.0_f32, sgn * c8, sgn * sq, -sgn * s8];

            y[1] = cmul_v(
                y[1].0,
                y[1].1,
                NeonF32x4(vld1q_f32(w1r.as_ptr())),
                NeonF32x4(vld1q_f32(w1i.as_ptr())),
                false,
            );
            y[2] = cmul_v(
                y[2].0,
                y[2].1,
                NeonF32x4(vld1q_f32(w2r.as_ptr())),
                NeonF32x4(vld1q_f32(w2i.as_ptr())),
                false,
            );
            y[3] = cmul_v(
                y[3].0,
                y[3].1,
                NeonF32x4(vld1q_f32(w3r.as_ptr())),
                NeonF32x4(vld1q_f32(w3i.as_ptr())),
                false,
            );

            let tr = transpose_4x4_f32(y[0].0.0, y[1].0.0, y[2].0.0, y[3].0.0);
            let ti = transpose_4x4_f32(y[0].1.0, y[1].1.0, y[2].1.0, y[3].1.0);

            let out = bfly4_v(
                NeonF32x4(tr[0]),
                NeonF32x4(ti[0]),
                NeonF32x4(tr[1]),
                NeonF32x4(ti[1]),
                NeonF32x4(tr[2]),
                NeonF32x4(ti[2]),
                NeonF32x4(tr[3]),
                NeonF32x4(ti[3]),
                inverse,
            );

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst1q_f32(rp.add(4 * k2), or.0);
                vst1q_f32(ip.add(4 * k2), oi.0);
            }
        }
    }

    #[inline]
    pub(super) fn try_fft_32<F: Float>(
        re: &mut [F],
        im: &mut [F],
        twiddles: &[Complex<F>; 24],
        inverse: bool,
    ) -> bool {
        assert!(re.len() >= 32 && im.len() >= 32);

        if TypeId::of::<F>() == TypeId::of::<f64>() {
            unsafe {
                let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), 32);
                let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), 32);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 24]>());
                fft_32_f64(r, i, tw, inverse);
            }
            return true;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            unsafe {
                let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), 32);
                let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), 32);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 24]>());
                fft_32_f32(r, i, tw, inverse);
            }
            return true;
        }

        false
    }

    fn fft_32_f64(re: &mut [f64], im: &mut [f64], twiddles: &[Complex<f64>; 24], inverse: bool) {
        let mut tmp_re = [MaybeUninit::<f64>::uninit(); 32];
        let mut tmp_im = [MaybeUninit::<f64>::uninit(); 32];
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let tw_ptr = twiddles.as_ptr().cast::<f64>();
        let tr = tmp_re.as_mut_ptr().cast::<f64>();
        let ti = tmp_im.as_mut_ptr().cast::<f64>();

        unsafe {
            for c_pair in 0..4usize {
                let col = 2 * c_pair;
                let mut y = bfly4_v(
                    NeonF64x2(vld1q_f64(rp.add(col))),
                    NeonF64x2(vld1q_f64(ip.add(col))),
                    NeonF64x2(vld1q_f64(rp.add(8 + col))),
                    NeonF64x2(vld1q_f64(ip.add(8 + col))),
                    NeonF64x2(vld1q_f64(rp.add(16 + col))),
                    NeonF64x2(vld1q_f64(ip.add(16 + col))),
                    NeonF64x2(vld1q_f64(rp.add(24 + col))),
                    NeonF64x2(vld1q_f64(ip.add(24 + col))),
                    inverse,
                );

                let w1 = vld2q_f64(tw_ptr.add(2 * col));
                let w2 = vld2q_f64(tw_ptr.add(2 * (8 + col)));
                let w3 = vld2q_f64(tw_ptr.add(2 * (16 + col)));
                y[1] = cmul_v(y[1].0, y[1].1, NeonF64x2(w1.0), NeonF64x2(w1.1), inverse);
                y[2] = cmul_v(y[2].0, y[2].1, NeonF64x2(w2.0), NeonF64x2(w2.1), inverse);
                y[3] = cmul_v(y[3].0, y[3].1, NeonF64x2(w3.0), NeonF64x2(w3.1), inverse);

                let off0 = 4 * col;
                let off1 = 4 * (col + 1);
                vst1q_f64(tr.add(off0), vtrn1q_f64(y[0].0.0, y[1].0.0));
                vst1q_f64(ti.add(off0), vtrn1q_f64(y[0].1.0, y[1].1.0));
                vst1q_f64(tr.add(off0 + 2), vtrn1q_f64(y[2].0.0, y[3].0.0));
                vst1q_f64(ti.add(off0 + 2), vtrn1q_f64(y[2].1.0, y[3].1.0));

                vst1q_f64(tr.add(off1), vtrn2q_f64(y[0].0.0, y[1].0.0));
                vst1q_f64(ti.add(off1), vtrn2q_f64(y[0].1.0, y[1].1.0));
                vst1q_f64(tr.add(off1 + 2), vtrn2q_f64(y[2].0.0, y[3].0.0));
                vst1q_f64(ti.add(off1 + 2), vtrn2q_f64(y[2].1.0, y[3].1.0));
            }

            let c = NeonF64x2(vdupq_n_f64(core::f64::consts::FRAC_1_SQRT_2));
            let neg_c = NeonF64x2(vdupq_n_f64(-core::f64::consts::FRAC_1_SQRT_2));
            let zero = NeonF64x2(vdupq_n_f64(0.0));

            for k_pair in 0..2usize {
                let k_off = 2 * k_pair;
                let mut x = [(zero, zero); 8];

                for (n2, slot) in x.iter_mut().enumerate() {
                    let off = 4 * n2 + k_off;
                    *slot = (
                        NeonF64x2(vld1q_f64(tr.add(off))),
                        NeonF64x2(vld1q_f64(ti.add(off))),
                    );
                }

                let out = bfly8_v(x, c, neg_c, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    vst1q_f64(rp.add(4 * k2 + k_off), or.0);
                    vst1q_f64(ip.add(4 * k2 + k_off), oi.0);
                }
            }
        }
    }

    fn fft_32_f32(re: &mut [f32], im: &mut [f32], twiddles: &[Complex<f32>; 24], inverse: bool) {
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let tw_ptr = twiddles.as_ptr().cast::<f32>();

        unsafe {
            let mut ya = bfly4_v(
                NeonF32x4(vld1q_f32(rp)),
                NeonF32x4(vld1q_f32(ip)),
                NeonF32x4(vld1q_f32(rp.add(8))),
                NeonF32x4(vld1q_f32(ip.add(8))),
                NeonF32x4(vld1q_f32(rp.add(16))),
                NeonF32x4(vld1q_f32(ip.add(16))),
                NeonF32x4(vld1q_f32(rp.add(24))),
                NeonF32x4(vld1q_f32(ip.add(24))),
                inverse,
            );
            let wa1 = vld2q_f32(tw_ptr);
            let wa2 = vld2q_f32(tw_ptr.add(16));
            let wa3 = vld2q_f32(tw_ptr.add(32));
            ya[1] = cmul_v(
                ya[1].0,
                ya[1].1,
                NeonF32x4(wa1.0),
                NeonF32x4(wa1.1),
                inverse,
            );
            ya[2] = cmul_v(
                ya[2].0,
                ya[2].1,
                NeonF32x4(wa2.0),
                NeonF32x4(wa2.1),
                inverse,
            );
            ya[3] = cmul_v(
                ya[3].0,
                ya[3].1,
                NeonF32x4(wa3.0),
                NeonF32x4(wa3.1),
                inverse,
            );
            let tra = transpose_4x4_f32(ya[0].0.0, ya[1].0.0, ya[2].0.0, ya[3].0.0);
            let tia = transpose_4x4_f32(ya[0].1.0, ya[1].1.0, ya[2].1.0, ya[3].1.0);

            let mut yb = bfly4_v(
                NeonF32x4(vld1q_f32(rp.add(4))),
                NeonF32x4(vld1q_f32(ip.add(4))),
                NeonF32x4(vld1q_f32(rp.add(12))),
                NeonF32x4(vld1q_f32(ip.add(12))),
                NeonF32x4(vld1q_f32(rp.add(20))),
                NeonF32x4(vld1q_f32(ip.add(20))),
                NeonF32x4(vld1q_f32(rp.add(28))),
                NeonF32x4(vld1q_f32(ip.add(28))),
                inverse,
            );
            let wb1 = vld2q_f32(tw_ptr.add(8));
            let wb2 = vld2q_f32(tw_ptr.add(24));
            let wb3 = vld2q_f32(tw_ptr.add(40));
            yb[1] = cmul_v(
                yb[1].0,
                yb[1].1,
                NeonF32x4(wb1.0),
                NeonF32x4(wb1.1),
                inverse,
            );
            yb[2] = cmul_v(
                yb[2].0,
                yb[2].1,
                NeonF32x4(wb2.0),
                NeonF32x4(wb2.1),
                inverse,
            );
            yb[3] = cmul_v(
                yb[3].0,
                yb[3].1,
                NeonF32x4(wb3.0),
                NeonF32x4(wb3.1),
                inverse,
            );
            let trb = transpose_4x4_f32(yb[0].0.0, yb[1].0.0, yb[2].0.0, yb[3].0.0);
            let tib = transpose_4x4_f32(yb[0].1.0, yb[1].1.0, yb[2].1.0, yb[3].1.0);

            let c = NeonF32x4(vdupq_n_f32(core::f64::consts::FRAC_1_SQRT_2 as f32));
            let neg_c = NeonF32x4(vdupq_n_f32(-(core::f64::consts::FRAC_1_SQRT_2 as f32)));
            let out = bfly8_v(
                [
                    (NeonF32x4(tra[0]), NeonF32x4(tia[0])),
                    (NeonF32x4(tra[1]), NeonF32x4(tia[1])),
                    (NeonF32x4(tra[2]), NeonF32x4(tia[2])),
                    (NeonF32x4(tra[3]), NeonF32x4(tia[3])),
                    (NeonF32x4(trb[0]), NeonF32x4(tib[0])),
                    (NeonF32x4(trb[1]), NeonF32x4(tib[1])),
                    (NeonF32x4(trb[2]), NeonF32x4(tib[2])),
                    (NeonF32x4(trb[3]), NeonF32x4(tib[3])),
                ],
                c,
                neg_c,
                inverse,
            );

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst1q_f32(rp.add(4 * k2), or.0);
                vst1q_f32(ip.add(4 * k2), oi.0);
            }
        }
    }

    #[inline]
    pub(super) fn try_fft_64<F: Float>(
        re: &mut [F],
        im: &mut [F],
        twiddles: &[Complex<F>; 56],
        inverse: bool,
    ) -> bool {
        assert!(re.len() >= 64 && im.len() >= 64);

        if TypeId::of::<F>() == TypeId::of::<f64>() {
            unsafe {
                let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), 64);
                let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), 64);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 56]>());
                fft_64_f64(r, i, tw, inverse);
            }
            return true;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            unsafe {
                let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), 64);
                let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), 64);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 56]>());
                fft_64_f32(r, i, tw, inverse);
            }
            return true;
        }

        false
    }

    fn fft_64_f64(re: &mut [f64], im: &mut [f64], twiddles: &[Complex<f64>; 56], inverse: bool) {
        let mut tmp_re = [MaybeUninit::<f64>::uninit(); 64];
        let mut tmp_im = [MaybeUninit::<f64>::uninit(); 64];
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let tw_ptr = twiddles.as_ptr().cast::<f64>();
        let tr = tmp_re.as_mut_ptr().cast::<f64>();
        let ti = tmp_im.as_mut_ptr().cast::<f64>();

        unsafe {
            let c = NeonF64x2(vdupq_n_f64(core::f64::consts::FRAC_1_SQRT_2));
            let neg_c = NeonF64x2(vdupq_n_f64(-core::f64::consts::FRAC_1_SQRT_2));
            let zero = NeonF64x2(vdupq_n_f64(0.0));

            for c_pair in 0..4usize {
                let col = 2 * c_pair;
                let mut x = [(zero, zero); 8];

                for (n1, slot) in x.iter_mut().enumerate() {
                    let off = 8 * n1 + col;
                    *slot = (
                        NeonF64x2(vld1q_f64(rp.add(off))),
                        NeonF64x2(vld1q_f64(ip.add(off))),
                    );
                }

                let mut y = bfly8_v(x, c, neg_c, inverse);

                for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                    let w = vld2q_f64(tw_ptr.add(2 * ((k1 - 1) * 8 + col)));
                    *slot = cmul_v(slot.0, slot.1, NeonF64x2(w.0), NeonF64x2(w.1), inverse);
                }

                for k_pair in 0..4usize {
                    let k0 = 2 * k_pair;
                    vst1q_f64(tr.add(8 * col + k0), vtrn1q_f64(y[k0].0.0, y[k0 + 1].0.0));
                    vst1q_f64(ti.add(8 * col + k0), vtrn1q_f64(y[k0].1.0, y[k0 + 1].1.0));
                    vst1q_f64(
                        tr.add(8 * (col + 1) + k0),
                        vtrn2q_f64(y[k0].0.0, y[k0 + 1].0.0),
                    );
                    vst1q_f64(
                        ti.add(8 * (col + 1) + k0),
                        vtrn2q_f64(y[k0].1.0, y[k0 + 1].1.0),
                    );
                }
            }

            for k_pair in 0..4usize {
                let k_off = 2 * k_pair;
                let mut x = [(zero, zero); 8];

                for (n2, slot) in x.iter_mut().enumerate() {
                    let off = 8 * n2 + k_off;
                    *slot = (
                        NeonF64x2(vld1q_f64(tr.add(off))),
                        NeonF64x2(vld1q_f64(ti.add(off))),
                    );
                }

                let out = bfly8_v(x, c, neg_c, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    vst1q_f64(rp.add(8 * k2 + k_off), or.0);
                    vst1q_f64(ip.add(8 * k2 + k_off), oi.0);
                }
            }
        }
    }

    fn fft_64_f32(re: &mut [f32], im: &mut [f32], twiddles: &[Complex<f32>; 56], inverse: bool) {
        let mut tmp_re = [MaybeUninit::<f32>::uninit(); 64];
        let mut tmp_im = [MaybeUninit::<f32>::uninit(); 64];
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let tw_ptr = twiddles.as_ptr().cast::<f32>();
        let tr = tmp_re.as_mut_ptr().cast::<f32>();
        let ti = tmp_im.as_mut_ptr().cast::<f32>();

        unsafe {
            let c = NeonF32x4(vdupq_n_f32(core::f64::consts::FRAC_1_SQRT_2 as f32));
            let neg_c = NeonF32x4(vdupq_n_f32(-(core::f64::consts::FRAC_1_SQRT_2 as f32)));
            let zero = NeonF32x4(vdupq_n_f32(0.0));

            for half in 0..2usize {
                let col = 4 * half;
                let mut x = [(zero, zero); 8];

                for (n1, slot) in x.iter_mut().enumerate() {
                    let off = 8 * n1 + col;
                    *slot = (
                        NeonF32x4(vld1q_f32(rp.add(off))),
                        NeonF32x4(vld1q_f32(ip.add(off))),
                    );
                }

                let mut y = bfly8_v(x, c, neg_c, inverse);

                for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                    let w = vld2q_f32(tw_ptr.add(2 * ((k1 - 1) * 8 + col)));
                    *slot = cmul_v(slot.0, slot.1, NeonF32x4(w.0), NeonF32x4(w.1), inverse);
                }

                let tr0 = transpose_4x4_f32(y[0].0.0, y[1].0.0, y[2].0.0, y[3].0.0);
                let ti0 = transpose_4x4_f32(y[0].1.0, y[1].1.0, y[2].1.0, y[3].1.0);
                let tr1 = transpose_4x4_f32(y[4].0.0, y[5].0.0, y[6].0.0, y[7].0.0);
                let ti1 = transpose_4x4_f32(y[4].1.0, y[5].1.0, y[6].1.0, y[7].1.0);

                for r in 0..4 {
                    vst1q_f32(tr.add(8 * (col + r)), tr0[r]);
                    vst1q_f32(ti.add(8 * (col + r)), ti0[r]);
                    vst1q_f32(tr.add(8 * (col + r) + 4), tr1[r]);
                    vst1q_f32(ti.add(8 * (col + r) + 4), ti1[r]);
                }
            }

            for half in 0..2usize {
                let k_off = 4 * half;
                let mut x = [(zero, zero); 8];

                for (n2, slot) in x.iter_mut().enumerate() {
                    let off = 8 * n2 + k_off;
                    *slot = (
                        NeonF32x4(vld1q_f32(tr.add(off))),
                        NeonF32x4(vld1q_f32(ti.add(off))),
                    );
                }

                let out = bfly8_v(x, c, neg_c, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    vst1q_f32(rp.add(8 * k2 + k_off), or.0);
                    vst1q_f32(ip.add(8 * k2 + k_off), oi.0);
                }
            }
        }
    }

    #[inline]
    pub(super) fn try_fft_128<F: Float>(
        re: &mut [F],
        im: &mut [F],
        twiddles: &[Complex<F>; 112],
        inverse: bool,
    ) -> bool {
        assert!(re.len() >= 128 && im.len() >= 128);

        if TypeId::of::<F>() == TypeId::of::<f64>() {
            unsafe {
                let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), 128);
                let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), 128);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 112]>());
                fft_128_f64(r, i, tw, inverse);
            }
            return true;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            unsafe {
                let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), 128);
                let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), 128);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 112]>());
                fft_128_f32(r, i, tw, inverse);
            }
            return true;
        }

        false
    }

    fn fft_128_f64(re: &mut [f64], im: &mut [f64], twiddles: &[Complex<f64>; 112], inverse: bool) {
        let mut tmp_re = [MaybeUninit::<f64>::uninit(); 128];
        let mut tmp_im = [MaybeUninit::<f64>::uninit(); 128];
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let tw_ptr = twiddles.as_ptr().cast::<f64>();
        let tr = tmp_re.as_mut_ptr().cast::<f64>();
        let ti = tmp_im.as_mut_ptr().cast::<f64>();

        unsafe {
            let c = NeonF64x2(vdupq_n_f64(core::f64::consts::FRAC_1_SQRT_2));
            let neg_c = NeonF64x2(vdupq_n_f64(-core::f64::consts::FRAC_1_SQRT_2));
            let zero = NeonF64x2(vdupq_n_f64(0.0));

            for c_pair in 0..8usize {
                let col = 2 * c_pair;
                let mut x = [(zero, zero); 8];

                for (n1, slot) in x.iter_mut().enumerate() {
                    let off = 16 * n1 + col;
                    *slot = (
                        NeonF64x2(vld1q_f64(rp.add(off))),
                        NeonF64x2(vld1q_f64(ip.add(off))),
                    );
                }

                let mut y = bfly8_v(x, c, neg_c, inverse);

                for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                    let w = vld2q_f64(tw_ptr.add(2 * ((k1 - 1) * 16 + col)));
                    *slot = cmul_v(slot.0, slot.1, NeonF64x2(w.0), NeonF64x2(w.1), inverse);
                }

                for k_pair in 0..4usize {
                    let k0 = 2 * k_pair;
                    vst1q_f64(tr.add(8 * col + k0), vtrn1q_f64(y[k0].0.0, y[k0 + 1].0.0));
                    vst1q_f64(ti.add(8 * col + k0), vtrn1q_f64(y[k0].1.0, y[k0 + 1].1.0));
                    vst1q_f64(
                        tr.add(8 * (col + 1) + k0),
                        vtrn2q_f64(y[k0].0.0, y[k0 + 1].0.0),
                    );
                    vst1q_f64(
                        ti.add(8 * (col + 1) + k0),
                        vtrn2q_f64(y[k0].1.0, y[k0 + 1].1.0),
                    );
                }
            }

            for k_pair in 0..4usize {
                let k_off = 2 * k_pair;
                let mut x = [(zero, zero); 16];

                for (n2, slot) in x.iter_mut().enumerate() {
                    let off = 8 * n2 + k_off;
                    *slot = (
                        NeonF64x2(vld1q_f64(tr.add(off))),
                        NeonF64x2(vld1q_f64(ti.add(off))),
                    );
                }

                let out = bfly16_v(x, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    vst1q_f64(rp.add(8 * k2 + k_off), or.0);
                    vst1q_f64(ip.add(8 * k2 + k_off), oi.0);
                }
            }
        }
    }

    fn fft_128_f32(re: &mut [f32], im: &mut [f32], twiddles: &[Complex<f32>; 112], inverse: bool) {
        let mut tmp_re = [MaybeUninit::<f32>::uninit(); 128];
        let mut tmp_im = [MaybeUninit::<f32>::uninit(); 128];
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let tw_ptr = twiddles.as_ptr().cast::<f32>();
        let tr = tmp_re.as_mut_ptr().cast::<f32>();
        let ti = tmp_im.as_mut_ptr().cast::<f32>();

        unsafe {
            let c = NeonF32x4(vdupq_n_f32(core::f64::consts::FRAC_1_SQRT_2 as f32));
            let neg_c = NeonF32x4(vdupq_n_f32(-(core::f64::consts::FRAC_1_SQRT_2 as f32)));
            let zero = NeonF32x4(vdupq_n_f32(0.0));

            for quarter in 0..4usize {
                let col = 4 * quarter;
                let mut x = [(zero, zero); 8];

                for (n1, slot) in x.iter_mut().enumerate() {
                    let off = 16 * n1 + col;
                    *slot = (
                        NeonF32x4(vld1q_f32(rp.add(off))),
                        NeonF32x4(vld1q_f32(ip.add(off))),
                    );
                }

                let mut y = bfly8_v(x, c, neg_c, inverse);

                for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                    let w = vld2q_f32(tw_ptr.add(2 * ((k1 - 1) * 16 + col)));
                    *slot = cmul_v(slot.0, slot.1, NeonF32x4(w.0), NeonF32x4(w.1), inverse);
                }

                let tr0 = transpose_4x4_f32(y[0].0.0, y[1].0.0, y[2].0.0, y[3].0.0);
                let ti0 = transpose_4x4_f32(y[0].1.0, y[1].1.0, y[2].1.0, y[3].1.0);
                let tr1 = transpose_4x4_f32(y[4].0.0, y[5].0.0, y[6].0.0, y[7].0.0);
                let ti1 = transpose_4x4_f32(y[4].1.0, y[5].1.0, y[6].1.0, y[7].1.0);

                for r in 0..4 {
                    vst1q_f32(tr.add(8 * (col + r)), tr0[r]);
                    vst1q_f32(ti.add(8 * (col + r)), ti0[r]);
                    vst1q_f32(tr.add(8 * (col + r) + 4), tr1[r]);
                    vst1q_f32(ti.add(8 * (col + r) + 4), ti1[r]);
                }
            }

            for half in 0..2usize {
                let k_off = 4 * half;
                let mut x = [(zero, zero); 16];

                for (n2, slot) in x.iter_mut().enumerate() {
                    let off = 8 * n2 + k_off;
                    *slot = (
                        NeonF32x4(vld1q_f32(tr.add(off))),
                        NeonF32x4(vld1q_f32(ti.add(off))),
                    );
                }

                let out = bfly16_v(x, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    vst1q_f32(rp.add(8 * k2 + k_off), or.0);
                    vst1q_f32(ip.add(8 * k2 + k_off), oi.0);
                }
            }
        }
    }
}

// ============================================================================
// x86_64 AVX-512F / AVX2+FMA In-Register Small SoA Codelets (N = 16..128)
// ============================================================================

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_small {
    use core::any::TypeId;
    use core::arch::x86_64::{
        __m128, __m256, __m256d, _mm_add_ps, _mm_fmadd_ps, _mm_fmsub_ps, _mm_loadu_ps,
        _mm_movehl_ps, _mm_movelh_ps, _mm_mul_ps, _mm_set1_ps, _mm_storeu_ps, _mm_sub_ps,
        _mm_unpackhi_ps, _mm_unpacklo_ps, _mm256_castpd_ps, _mm256_castps_pd,
        _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_permute2f128_pd,
        _mm256_permute2f128_ps, _mm256_shuffle_ps, _mm256_unpackhi_pd, _mm256_unpackhi_ps,
        _mm256_unpacklo_pd, _mm256_unpacklo_ps, _mm512_castpd_ps, _mm512_castpd256_pd512,
        _mm512_castpd512_pd256, _mm512_castps_pd, _mm512_castps512_ps256, _mm512_extractf64x4_pd,
        _mm512_insertf64x4, _mm512_loadu_pd, _mm512_loadu_ps, _mm512_setr_ps, _mm512_storeu_pd,
        _mm512_storeu_ps,
    };

    use broomstick_complex::Complex;
    use broomstick_core::Float;

    use super::super::simd::arch_avx512::transpose_8x8_f64;
    use super::super::simd::{
        Avx2F32x8, Avx2F64x4, Avx512F32x16, Avx512F64x8, SimdVec, avx512f_available, simd_available,
    };

    // ---- 128-bit f32 helpers (4 lanes, zero stack spills for N = 16/32 f32) ----

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn cmul_m128(ar: __m128, ai: __m128, br: __m128, bi: __m128) -> (__m128, __m128) {
        (
            _mm_fmsub_ps(ar, br, _mm_mul_ps(ai, bi)),
            _mm_fmadd_ps(ar, bi, _mm_mul_ps(ai, br)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn bfly4_m128(
        v0r: __m128,
        v0i: __m128,
        v1r: __m128,
        v1i: __m128,
        v2r: __m128,
        v2i: __m128,
        v3r: __m128,
        v3i: __m128,
        inverse: bool,
    ) -> [(__m128, __m128); 4] {
        let t0r = _mm_add_ps(v0r, v2r);
        let t0i = _mm_add_ps(v0i, v2i);
        let t1r = _mm_sub_ps(v0r, v2r);
        let t1i = _mm_sub_ps(v0i, v2i);
        let t2r = _mm_add_ps(v1r, v3r);
        let t2i = _mm_add_ps(v1i, v3i);
        let t3r = _mm_sub_ps(v1r, v3r);
        let t3i = _mm_sub_ps(v1i, v3i);

        if inverse {
            [
                (_mm_add_ps(t0r, t2r), _mm_add_ps(t0i, t2i)),
                (_mm_sub_ps(t1r, t3i), _mm_add_ps(t1i, t3r)),
                (_mm_sub_ps(t0r, t2r), _mm_sub_ps(t0i, t2i)),
                (_mm_add_ps(t1r, t3i), _mm_sub_ps(t1i, t3r)),
            ]
        } else {
            [
                (_mm_add_ps(t0r, t2r), _mm_add_ps(t0i, t2i)),
                (_mm_add_ps(t1r, t3i), _mm_sub_ps(t1i, t3r)),
                (_mm_sub_ps(t0r, t2r), _mm_sub_ps(t0i, t2i)),
                (_mm_sub_ps(t1r, t3i), _mm_add_ps(t1i, t3r)),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn bfly8_m128(v: [(__m128, __m128); 8], inverse: bool) -> [(__m128, __m128); 8] {
        let c = _mm_set1_ps(core::f64::consts::FRAC_1_SQRT_2 as f32);
        let neg_c = _mm_set1_ps(-(core::f64::consts::FRAC_1_SQRT_2 as f32));
        // SAFETY: `avx2,fma` enabled on caller.
        let (e, o) = unsafe {
            (
                bfly4_m128(
                    v[0].0, v[0].1, v[2].0, v[2].1, v[4].0, v[4].1, v[6].0, v[6].1, inverse,
                ),
                bfly4_m128(
                    v[1].0, v[1].1, v[3].0, v[3].1, v[5].0, v[5].1, v[7].0, v[7].1, inverse,
                ),
            )
        };

        if inverse {
            let u1 = (
                _mm_mul_ps(c, _mm_sub_ps(o[1].0, o[1].1)),
                _mm_mul_ps(c, _mm_add_ps(o[1].1, o[1].0)),
            );
            let u3 = (
                _mm_mul_ps(neg_c, _mm_add_ps(o[3].0, o[3].1)),
                _mm_mul_ps(c, _mm_sub_ps(o[3].0, o[3].1)),
            );
            [
                (_mm_add_ps(e[0].0, o[0].0), _mm_add_ps(e[0].1, o[0].1)),
                (_mm_add_ps(e[1].0, u1.0), _mm_add_ps(e[1].1, u1.1)),
                (_mm_sub_ps(e[2].0, o[2].1), _mm_add_ps(e[2].1, o[2].0)),
                (_mm_add_ps(e[3].0, u3.0), _mm_add_ps(e[3].1, u3.1)),
                (_mm_sub_ps(e[0].0, o[0].0), _mm_sub_ps(e[0].1, o[0].1)),
                (_mm_sub_ps(e[1].0, u1.0), _mm_sub_ps(e[1].1, u1.1)),
                (_mm_add_ps(e[2].0, o[2].1), _mm_sub_ps(e[2].1, o[2].0)),
                (_mm_sub_ps(e[3].0, u3.0), _mm_sub_ps(e[3].1, u3.1)),
            ]
        } else {
            let u1 = (
                _mm_mul_ps(c, _mm_add_ps(o[1].0, o[1].1)),
                _mm_mul_ps(c, _mm_sub_ps(o[1].1, o[1].0)),
            );
            let u3 = (
                _mm_mul_ps(c, _mm_sub_ps(o[3].1, o[3].0)),
                _mm_mul_ps(neg_c, _mm_add_ps(o[3].0, o[3].1)),
            );
            [
                (_mm_add_ps(e[0].0, o[0].0), _mm_add_ps(e[0].1, o[0].1)),
                (_mm_add_ps(e[1].0, u1.0), _mm_add_ps(e[1].1, u1.1)),
                (_mm_add_ps(e[2].0, o[2].1), _mm_sub_ps(e[2].1, o[2].0)),
                (_mm_add_ps(e[3].0, u3.0), _mm_add_ps(e[3].1, u3.1)),
                (_mm_sub_ps(e[0].0, o[0].0), _mm_sub_ps(e[0].1, o[0].1)),
                (_mm_sub_ps(e[1].0, u1.0), _mm_sub_ps(e[1].1, u1.1)),
                (_mm_sub_ps(e[2].0, o[2].1), _mm_add_ps(e[2].1, o[2].0)),
                (_mm_sub_ps(e[3].0, u3.0), _mm_sub_ps(e[3].1, u3.1)),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn transpose_4x4_f32(r0: __m128, r1: __m128, r2: __m128, r3: __m128) -> [__m128; 4] {
        let t0 = _mm_unpacklo_ps(r0, r1);
        let t1 = _mm_unpackhi_ps(r0, r1);
        let t2 = _mm_unpacklo_ps(r2, r3);
        let t3 = _mm_unpackhi_ps(r2, r3);
        [
            _mm_movelh_ps(t0, t2),
            _mm_movehl_ps(t2, t0),
            _mm_movelh_ps(t1, t3),
            _mm_movehl_ps(t3, t1),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn transpose_4x4_f64(
        r0: __m256d,
        r1: __m256d,
        r2: __m256d,
        r3: __m256d,
    ) -> [__m256d; 4] {
        let t0 = _mm256_unpacklo_pd(r0, r1);
        let t1 = _mm256_unpackhi_pd(r0, r1);
        let t2 = _mm256_unpacklo_pd(r2, r3);
        let t3 = _mm256_unpackhi_pd(r2, r3);
        [
            _mm256_permute2f128_pd::<0x20>(t0, t2),
            _mm256_permute2f128_pd::<0x20>(t1, t3),
            _mm256_permute2f128_pd::<0x31>(t0, t2),
            _mm256_permute2f128_pd::<0x31>(t1, t3),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn transpose_8x8_f32(r: [__m256; 8]) -> [__m256; 8] {
        let t0 = _mm256_unpacklo_ps(r[0], r[1]);
        let t1 = _mm256_unpackhi_ps(r[0], r[1]);
        let t2 = _mm256_unpacklo_ps(r[2], r[3]);
        let t3 = _mm256_unpackhi_ps(r[2], r[3]);
        let t4 = _mm256_unpacklo_ps(r[4], r[5]);
        let t5 = _mm256_unpackhi_ps(r[4], r[5]);
        let t6 = _mm256_unpacklo_ps(r[6], r[7]);
        let t7 = _mm256_unpackhi_ps(r[6], r[7]);

        let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

        [
            _mm256_permute2f128_ps::<0x20>(u0, u4),
            _mm256_permute2f128_ps::<0x20>(u1, u5),
            _mm256_permute2f128_ps::<0x20>(u2, u6),
            _mm256_permute2f128_ps::<0x20>(u3, u7),
            _mm256_permute2f128_ps::<0x31>(u0, u4),
            _mm256_permute2f128_ps::<0x31>(u1, u5),
            _mm256_permute2f128_ps::<0x31>(u2, u6),
            _mm256_permute2f128_ps::<0x31>(u3, u7),
        ]
    }

    // ---- Generic SimdVec butterfly helpers (specialized via #[inline(always)]) ----

    #[inline(always)]
    unsafe fn cmul_v<V: SimdVec>(ar: V, ai: V, br: V, bi: V, inverse: bool) -> (V, V) {
        // SAFETY: caller guarantees target features for `V`.
        unsafe {
            if inverse {
                (ar.fmadd(br, ai.mul(bi)), ai.fmsub(br, ar.mul(bi)))
            } else {
                (ar.fmsub(br, ai.mul(bi)), ar.fmadd(bi, ai.mul(br)))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn bfly4_v<V: SimdVec>(
        v0r: V,
        v0i: V,
        v1r: V,
        v1i: V,
        v2r: V,
        v2i: V,
        v3r: V,
        v3i: V,
        inverse: bool,
    ) -> [(V, V); 4] {
        // SAFETY: caller guarantees target features for `V`.
        unsafe {
            let t0r = v0r.add(v2r);
            let t0i = v0i.add(v2i);
            let t1r = v0r.sub(v2r);
            let t1i = v0i.sub(v2i);
            let t2r = v1r.add(v3r);
            let t2i = v1i.add(v3i);
            let t3r = v1r.sub(v3r);
            let t3i = v1i.sub(v3i);

            if inverse {
                [
                    (t0r.add(t2r), t0i.add(t2i)),
                    (t1r.sub(t3i), t1i.add(t3r)),
                    (t0r.sub(t2r), t0i.sub(t2i)),
                    (t1r.add(t3i), t1i.sub(t3r)),
                ]
            } else {
                [
                    (t0r.add(t2r), t0i.add(t2i)),
                    (t1r.add(t3i), t1i.sub(t3r)),
                    (t0r.sub(t2r), t0i.sub(t2i)),
                    (t1r.sub(t3i), t1i.add(t3r)),
                ]
            }
        }
    }

    #[inline(always)]
    unsafe fn bfly8_v<V: SimdVec>(v: [(V, V); 8], c: V, neg_c: V, inverse: bool) -> [(V, V); 8] {
        // SAFETY: caller guarantees target features for `V`.
        unsafe {
            let e = bfly4_v(
                v[0].0, v[0].1, v[2].0, v[2].1, v[4].0, v[4].1, v[6].0, v[6].1, inverse,
            );
            let o = bfly4_v(
                v[1].0, v[1].1, v[3].0, v[3].1, v[5].0, v[5].1, v[7].0, v[7].1, inverse,
            );

            if inverse {
                let u1 = (c.mul(o[1].0.sub(o[1].1)), c.mul(o[1].1.add(o[1].0)));
                let u3 = (neg_c.mul(o[3].0.add(o[3].1)), c.mul(o[3].0.sub(o[3].1)));
                [
                    (e[0].0.add(o[0].0), e[0].1.add(o[0].1)),
                    (e[1].0.add(u1.0), e[1].1.add(u1.1)),
                    (e[2].0.sub(o[2].1), e[2].1.add(o[2].0)),
                    (e[3].0.add(u3.0), e[3].1.add(u3.1)),
                    (e[0].0.sub(o[0].0), e[0].1.sub(o[0].1)),
                    (e[1].0.sub(u1.0), e[1].1.sub(u1.1)),
                    (e[2].0.add(o[2].1), e[2].1.sub(o[2].0)),
                    (e[3].0.sub(u3.0), e[3].1.sub(u3.1)),
                ]
            } else {
                let u1 = (c.mul(o[1].0.add(o[1].1)), c.mul(o[1].1.sub(o[1].0)));
                let u3 = (c.mul(o[3].1.sub(o[3].0)), neg_c.mul(o[3].0.add(o[3].1)));
                [
                    (e[0].0.add(o[0].0), e[0].1.add(o[0].1)),
                    (e[1].0.add(u1.0), e[1].1.add(u1.1)),
                    (e[2].0.add(o[2].1), e[2].1.sub(o[2].0)),
                    (e[3].0.add(u3.0), e[3].1.add(u3.1)),
                    (e[0].0.sub(o[0].0), e[0].1.sub(o[0].1)),
                    (e[1].0.sub(u1.0), e[1].1.sub(u1.1)),
                    (e[2].0.sub(o[2].1), e[2].1.add(o[2].0)),
                    (e[3].0.sub(u3.0), e[3].1.sub(u3.1)),
                ]
            }
        }
    }

    #[inline(always)]
    unsafe fn bfly16_v<V: SimdVec>(v: [(V, V); 16], inverse: bool) -> [(V, V); 16] {
        // SAFETY: caller guarantees target features for `V`.
        unsafe {
            let c8 = V::splat(V::Scalar::from_f64(0.923_879_532_511_286_7));
            let s8 = V::splat(V::Scalar::from_f64(0.382_683_432_365_089_8));
            let sq = V::splat(V::Scalar::from_f64(core::f64::consts::FRAC_1_SQRT_2));

            let c0 = bfly4_v(
                v[0].0, v[0].1, v[4].0, v[4].1, v[8].0, v[8].1, v[12].0, v[12].1, inverse,
            );
            let c1 = bfly4_v(
                v[1].0, v[1].1, v[5].0, v[5].1, v[9].0, v[9].1, v[13].0, v[13].1, inverse,
            );
            let c2 = bfly4_v(
                v[2].0, v[2].1, v[6].0, v[6].1, v[10].0, v[10].1, v[14].0, v[14].1, inverse,
            );
            let c3 = bfly4_v(
                v[3].0, v[3].1, v[7].0, v[7].1, v[11].0, v[11].1, v[15].0, v[15].1, inverse,
            );

            let (w1i, w2i, w3i, w6i, w9i) = if inverse {
                (s8, sq, c8, sq, s8.neg())
            } else {
                (s8.neg(), sq.neg(), c8.neg(), sq.neg(), s8)
            };
            let neg_sq = sq.neg();
            let neg_c8 = c8.neg();

            let m11 = cmul_v(c1[1].0, c1[1].1, c8, w1i, false);
            let m21 = cmul_v(c2[1].0, c2[1].1, sq, w2i, false);
            let m31 = cmul_v(c3[1].0, c3[1].1, s8, w3i, false);

            let m12 = cmul_v(c1[2].0, c1[2].1, sq, w2i, false);
            let m22 = if inverse {
                (c2[2].1.neg(), c2[2].0)
            } else {
                (c2[2].1, c2[2].0.neg())
            };
            let m32 = cmul_v(c3[2].0, c3[2].1, neg_sq, w6i, false);

            let m13 = cmul_v(c1[3].0, c1[3].1, s8, w3i, false);
            let m23 = cmul_v(c2[3].0, c2[3].1, neg_sq, w6i, false);
            let m33 = cmul_v(c3[3].0, c3[3].1, neg_c8, w9i, false);

            let r0 = bfly4_v(
                c0[0].0, c0[0].1, c1[0].0, c1[0].1, c2[0].0, c2[0].1, c3[0].0, c3[0].1, inverse,
            );
            let r1 = bfly4_v(
                c0[1].0, c0[1].1, m11.0, m11.1, m21.0, m21.1, m31.0, m31.1, inverse,
            );
            let r2 = bfly4_v(
                c0[2].0, c0[2].1, m12.0, m12.1, m22.0, m22.1, m32.0, m32.1, inverse,
            );
            let r3 = bfly4_v(
                c0[3].0, c0[3].1, m13.0, m13.1, m23.0, m23.1, m33.0, m33.1, inverse,
            );

            [
                r0[0], r1[0], r2[0], r3[0], r0[1], r1[1], r2[1], r3[1], r0[2], r1[2], r2[2], r3[2],
                r0[3], r1[3], r2[3], r3[3],
            ]
        }
    }

    // ---- N = 16 (4x4 in-register, zero stack scratch) ----

    #[inline]
    pub(super) fn try_fft_16<F: Float>(re: &mut [F], im: &mut [F], inverse: bool) -> bool {
        if !simd_available() {
            return false;
        }
        assert!(re.len() >= 16 && im.len() >= 16);

        if TypeId::of::<F>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `F == f64`, `avx2+fma` verified, bounds >= 16.
            unsafe {
                let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), 16);
                let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), 16);
                fft_16_f64(r, i, inverse);
            }
            return true;
        }
        if TypeId::of::<F>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `F == f32`, `avx2+fma` verified, bounds >= 16.
            unsafe {
                let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), 16);
                let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), 16);
                fft_16_f32(r, i, inverse);
            }
            return true;
        }
        false
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn fft_16_f64(re: &mut [f64], im: &mut [f64], inverse: bool) {
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let c8 = 0.923_879_532_511_286_7_f64;
        let s8 = 0.382_683_432_365_089_8_f64;
        let sq = core::f64::consts::FRAC_1_SQRT_2;
        let sgn = if inverse { 1.0_f64 } else { -1.0_f64 };

        // SAFETY: `re.len() >= 16`, `im.len() >= 16`, `avx2+fma` enabled.
        unsafe {
            let mut y = bfly4_v(
                Avx2F64x4::load_real(rp),
                Avx2F64x4::load_real(ip),
                Avx2F64x4::load_real(rp.add(4)),
                Avx2F64x4::load_real(ip.add(4)),
                Avx2F64x4::load_real(rp.add(8)),
                Avx2F64x4::load_real(ip.add(8)),
                Avx2F64x4::load_real(rp.add(12)),
                Avx2F64x4::load_real(ip.add(12)),
                inverse,
            );

            let w1r = [1.0, c8, sq, s8];
            let w1i = [0.0, sgn * s8, sgn * sq, sgn * c8];
            let w2r = [1.0, sq, 0.0, -sq];
            let w2i = [0.0, sgn * sq, sgn, sgn * sq];
            let w3r = [1.0, s8, -sq, -c8];
            let w3i = [0.0, sgn * c8, sgn * sq, -sgn * s8];

            y[1] = cmul_v(
                y[1].0,
                y[1].1,
                Avx2F64x4::load_real(w1r.as_ptr()),
                Avx2F64x4::load_real(w1i.as_ptr()),
                false,
            );
            y[2] = cmul_v(
                y[2].0,
                y[2].1,
                Avx2F64x4::load_real(w2r.as_ptr()),
                Avx2F64x4::load_real(w2i.as_ptr()),
                false,
            );
            y[3] = cmul_v(
                y[3].0,
                y[3].1,
                Avx2F64x4::load_real(w3r.as_ptr()),
                Avx2F64x4::load_real(w3i.as_ptr()),
                false,
            );

            let tr = transpose_4x4_f64(y[0].0.0, y[1].0.0, y[2].0.0, y[3].0.0);
            let ti = transpose_4x4_f64(y[0].1.0, y[1].1.0, y[2].1.0, y[3].1.0);

            let out = bfly4_v(
                Avx2F64x4(tr[0]),
                Avx2F64x4(ti[0]),
                Avx2F64x4(tr[1]),
                Avx2F64x4(ti[1]),
                Avx2F64x4(tr[2]),
                Avx2F64x4(ti[2]),
                Avx2F64x4(tr[3]),
                Avx2F64x4(ti[3]),
                inverse,
            );

            for (k2, &(or, oi)) in out.iter().enumerate() {
                Avx2F64x4::store_real(rp.add(4 * k2).cast(), or);
                Avx2F64x4::store_real(ip.add(4 * k2).cast(), oi);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn fft_16_f32(re: &mut [f32], im: &mut [f32], inverse: bool) {
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let c8 = 0.923_879_532_511_286_7_f64 as f32;
        let s8 = 0.382_683_432_365_089_8_f64 as f32;
        let sq = core::f64::consts::FRAC_1_SQRT_2 as f32;
        let sgn = if inverse { 1.0_f32 } else { -1.0_f32 };

        // SAFETY: `re.len() >= 16`, `im.len() >= 16`, `avx2+fma` enabled.
        unsafe {
            let mut y = bfly4_m128(
                _mm_loadu_ps(rp),
                _mm_loadu_ps(ip),
                _mm_loadu_ps(rp.add(4)),
                _mm_loadu_ps(ip.add(4)),
                _mm_loadu_ps(rp.add(8)),
                _mm_loadu_ps(ip.add(8)),
                _mm_loadu_ps(rp.add(12)),
                _mm_loadu_ps(ip.add(12)),
                inverse,
            );

            let w1r = [1.0_f32, c8, sq, s8];
            let w1i = [0.0_f32, sgn * s8, sgn * sq, sgn * c8];
            let w2r = [1.0_f32, sq, 0.0, -sq];
            let w2i = [0.0_f32, sgn * sq, sgn, sgn * sq];
            let w3r = [1.0_f32, s8, -sq, -c8];
            let w3i = [0.0_f32, sgn * c8, sgn * sq, -sgn * s8];

            y[1] = cmul_m128(
                y[1].0,
                y[1].1,
                _mm_loadu_ps(w1r.as_ptr()),
                _mm_loadu_ps(w1i.as_ptr()),
            );
            y[2] = cmul_m128(
                y[2].0,
                y[2].1,
                _mm_loadu_ps(w2r.as_ptr()),
                _mm_loadu_ps(w2i.as_ptr()),
            );
            y[3] = cmul_m128(
                y[3].0,
                y[3].1,
                _mm_loadu_ps(w3r.as_ptr()),
                _mm_loadu_ps(w3i.as_ptr()),
            );

            let tr = transpose_4x4_f32(y[0].0, y[1].0, y[2].0, y[3].0);
            let ti = transpose_4x4_f32(y[0].1, y[1].1, y[2].1, y[3].1);

            let out = bfly4_m128(
                tr[0], ti[0], tr[1], ti[1], tr[2], ti[2], tr[3], ti[3], inverse,
            );

            for (k2, &(or, oi)) in out.iter().enumerate() {
                _mm_storeu_ps(rp.add(4 * k2), or);
                _mm_storeu_ps(ip.add(4 * k2), oi);
            }
        }
    }

    // ---- N = 32 (4x8 in-register) ----

    #[inline]
    pub(super) fn try_fft_32<F: Float>(
        re: &mut [F],
        im: &mut [F],
        twiddles: &[Complex<F>; 24],
        inverse: bool,
    ) -> bool {
        if !simd_available() {
            return false;
        }
        assert!(re.len() >= 32 && im.len() >= 32);

        if TypeId::of::<F>() == TypeId::of::<f64>() {
            if !avx512f_available() {
                return false;
            }
            // SAFETY: `TypeId` proves `F == f64`, `avx512f+avx2+fma` verified, bounds >= 32.
            unsafe {
                let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), 32);
                let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), 32);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 24]>());
                fft_32_f64_avx512(r, i, tw, inverse);
            }
            return true;
        }
        if TypeId::of::<F>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `F == f32`, `avx2+fma` verified, bounds >= 32.
            unsafe {
                let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), 32);
                let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), 32);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 24]>());
                fft_32_f32_avx2(r, i, tw, inverse);
            }
            return true;
        }
        false
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    unsafe fn fft_32_f64_avx512(
        re: &mut [f64],
        im: &mut [f64],
        twiddles: &[Complex<f64>; 24],
        inverse: bool,
    ) {
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let tp = twiddles.as_ptr();

        // SAFETY: `re.len() >= 32`, `im.len() >= 32`, `twiddles.len() == 24`, `avx512f+avx2+fma`.
        unsafe {
            let mut y = bfly4_v(
                Avx512F64x8(_mm512_loadu_pd(rp)),
                Avx512F64x8(_mm512_loadu_pd(ip)),
                Avx512F64x8(_mm512_loadu_pd(rp.add(8))),
                Avx512F64x8(_mm512_loadu_pd(ip.add(8))),
                Avx512F64x8(_mm512_loadu_pd(rp.add(16))),
                Avx512F64x8(_mm512_loadu_pd(ip.add(16))),
                Avx512F64x8(_mm512_loadu_pd(rp.add(24))),
                Avx512F64x8(_mm512_loadu_pd(ip.add(24))),
                inverse,
            );

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let (wr, wi) = Avx512F64x8::load_complex(tp.add((k1 - 1) * 8));
                *slot = cmul_v(slot.0, slot.1, wr, wi, inverse);
            }

            let tr_lo = transpose_4x4_f64(
                _mm512_castpd512_pd256(y[0].0.0),
                _mm512_castpd512_pd256(y[1].0.0),
                _mm512_castpd512_pd256(y[2].0.0),
                _mm512_castpd512_pd256(y[3].0.0),
            );
            let ti_lo = transpose_4x4_f64(
                _mm512_castpd512_pd256(y[0].1.0),
                _mm512_castpd512_pd256(y[1].1.0),
                _mm512_castpd512_pd256(y[2].1.0),
                _mm512_castpd512_pd256(y[3].1.0),
            );
            let tr_hi = transpose_4x4_f64(
                _mm512_extractf64x4_pd::<1>(y[0].0.0),
                _mm512_extractf64x4_pd::<1>(y[1].0.0),
                _mm512_extractf64x4_pd::<1>(y[2].0.0),
                _mm512_extractf64x4_pd::<1>(y[3].0.0),
            );
            let ti_hi = transpose_4x4_f64(
                _mm512_extractf64x4_pd::<1>(y[0].1.0),
                _mm512_extractf64x4_pd::<1>(y[1].1.0),
                _mm512_extractf64x4_pd::<1>(y[2].1.0),
                _mm512_extractf64x4_pd::<1>(y[3].1.0),
            );

            let c = Avx2F64x4::splat(core::f64::consts::FRAC_1_SQRT_2);
            let neg_c = Avx2F64x4::splat(-core::f64::consts::FRAC_1_SQRT_2);
            let x = [
                (Avx2F64x4(tr_lo[0]), Avx2F64x4(ti_lo[0])),
                (Avx2F64x4(tr_lo[1]), Avx2F64x4(ti_lo[1])),
                (Avx2F64x4(tr_lo[2]), Avx2F64x4(ti_lo[2])),
                (Avx2F64x4(tr_lo[3]), Avx2F64x4(ti_lo[3])),
                (Avx2F64x4(tr_hi[0]), Avx2F64x4(ti_hi[0])),
                (Avx2F64x4(tr_hi[1]), Avx2F64x4(ti_hi[1])),
                (Avx2F64x4(tr_hi[2]), Avx2F64x4(ti_hi[2])),
                (Avx2F64x4(tr_hi[3]), Avx2F64x4(ti_hi[3])),
            ];
            let out = bfly8_v(x, c, neg_c, inverse);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                Avx2F64x4::store_real(rp.add(4 * k2).cast(), or);
                Avx2F64x4::store_real(ip.add(4 * k2).cast(), oi);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn fft_32_f32_avx2(
        re: &mut [f32],
        im: &mut [f32],
        twiddles: &[Complex<f32>; 24],
        inverse: bool,
    ) {
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let tp = twiddles.as_ptr();

        // SAFETY: `re.len() >= 32`, `im.len() >= 32`, `twiddles.len() == 24`, `avx2+fma`.
        unsafe {
            let mut y = bfly4_v(
                Avx2F32x8::load_real(rp),
                Avx2F32x8::load_real(ip),
                Avx2F32x8::load_real(rp.add(8)),
                Avx2F32x8::load_real(ip.add(8)),
                Avx2F32x8::load_real(rp.add(16)),
                Avx2F32x8::load_real(ip.add(16)),
                Avx2F32x8::load_real(rp.add(24)),
                Avx2F32x8::load_real(ip.add(24)),
                inverse,
            );

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let (wr, wi) = Avx2F32x8::load_complex(tp.add((k1 - 1) * 8));
                *slot = cmul_v(slot.0, slot.1, wr, wi, inverse);
            }

            let tr_lo = transpose_4x4_f32(
                _mm256_castps256_ps128(y[0].0.0),
                _mm256_castps256_ps128(y[1].0.0),
                _mm256_castps256_ps128(y[2].0.0),
                _mm256_castps256_ps128(y[3].0.0),
            );
            let ti_lo = transpose_4x4_f32(
                _mm256_castps256_ps128(y[0].1.0),
                _mm256_castps256_ps128(y[1].1.0),
                _mm256_castps256_ps128(y[2].1.0),
                _mm256_castps256_ps128(y[3].1.0),
            );
            let tr_hi = transpose_4x4_f32(
                _mm256_extractf128_ps::<1>(y[0].0.0),
                _mm256_extractf128_ps::<1>(y[1].0.0),
                _mm256_extractf128_ps::<1>(y[2].0.0),
                _mm256_extractf128_ps::<1>(y[3].0.0),
            );
            let ti_hi = transpose_4x4_f32(
                _mm256_extractf128_ps::<1>(y[0].1.0),
                _mm256_extractf128_ps::<1>(y[1].1.0),
                _mm256_extractf128_ps::<1>(y[2].1.0),
                _mm256_extractf128_ps::<1>(y[3].1.0),
            );

            let out = bfly8_m128(
                [
                    (tr_lo[0], ti_lo[0]),
                    (tr_lo[1], ti_lo[1]),
                    (tr_lo[2], ti_lo[2]),
                    (tr_lo[3], ti_lo[3]),
                    (tr_hi[0], ti_hi[0]),
                    (tr_hi[1], ti_hi[1]),
                    (tr_hi[2], ti_hi[2]),
                    (tr_hi[3], ti_hi[3]),
                ],
                inverse,
            );

            for (k2, &(or, oi)) in out.iter().enumerate() {
                _mm_storeu_ps(rp.add(4 * k2), or);
                _mm_storeu_ps(ip.add(4 * k2), oi);
            }
        }
    }

    // ---- N = 64 (8x8 fully in-register in 512-bit ZMM for f64, 256-bit YMM for f32) ----

    #[inline]
    pub(super) fn try_fft_64<F: Float>(
        re: &mut [F],
        im: &mut [F],
        twiddles: &[Complex<F>; 56],
        inverse: bool,
    ) -> bool {
        if !simd_available() {
            return false;
        }
        assert!(re.len() >= 64 && im.len() >= 64);

        if TypeId::of::<F>() == TypeId::of::<f64>() {
            if !avx512f_available() {
                return false;
            }
            // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, bounds >= 64.
            unsafe {
                let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), 64);
                let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), 64);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 56]>());
                fft_64_f64_avx512(r, i, tw, inverse);
            }
            return true;
        }
        if TypeId::of::<F>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `F == f32`, `avx2+fma` verified, bounds >= 64.
            unsafe {
                let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), 64);
                let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), 64);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 56]>());
                fft_64_f32_avx2(r, i, tw, inverse);
            }
            return true;
        }
        false
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn fft_64_f64_avx512(
        re: &mut [f64],
        im: &mut [f64],
        twiddles: &[Complex<f64>; 56],
        inverse: bool,
    ) {
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let tp = twiddles.as_ptr();

        // SAFETY: `re.len() >= 64`, `im.len() >= 64`, `twiddles.len() == 56`, `avx512f`.
        unsafe {
            let c = Avx512F64x8::splat(core::f64::consts::FRAC_1_SQRT_2);
            let neg_c = Avx512F64x8::splat(-core::f64::consts::FRAC_1_SQRT_2);

            let x = [
                (
                    Avx512F64x8(_mm512_loadu_pd(rp)),
                    Avx512F64x8(_mm512_loadu_pd(ip)),
                ),
                (
                    Avx512F64x8(_mm512_loadu_pd(rp.add(8))),
                    Avx512F64x8(_mm512_loadu_pd(ip.add(8))),
                ),
                (
                    Avx512F64x8(_mm512_loadu_pd(rp.add(16))),
                    Avx512F64x8(_mm512_loadu_pd(ip.add(16))),
                ),
                (
                    Avx512F64x8(_mm512_loadu_pd(rp.add(24))),
                    Avx512F64x8(_mm512_loadu_pd(ip.add(24))),
                ),
                (
                    Avx512F64x8(_mm512_loadu_pd(rp.add(32))),
                    Avx512F64x8(_mm512_loadu_pd(ip.add(32))),
                ),
                (
                    Avx512F64x8(_mm512_loadu_pd(rp.add(40))),
                    Avx512F64x8(_mm512_loadu_pd(ip.add(40))),
                ),
                (
                    Avx512F64x8(_mm512_loadu_pd(rp.add(48))),
                    Avx512F64x8(_mm512_loadu_pd(ip.add(48))),
                ),
                (
                    Avx512F64x8(_mm512_loadu_pd(rp.add(56))),
                    Avx512F64x8(_mm512_loadu_pd(ip.add(56))),
                ),
            ];

            let mut y = bfly8_v(x, c, neg_c, inverse);
            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let (wr, wi) = Avx512F64x8::load_complex(tp.add((k1 - 1) * 8));
                *slot = cmul_v(slot.0, slot.1, wr, wi, inverse);
            }

            let tr = transpose_8x8_f64([
                y[0].0.0, y[1].0.0, y[2].0.0, y[3].0.0, y[4].0.0, y[5].0.0, y[6].0.0, y[7].0.0,
            ]);
            let ti = transpose_8x8_f64([
                y[0].1.0, y[1].1.0, y[2].1.0, y[3].1.0, y[4].1.0, y[5].1.0, y[6].1.0, y[7].1.0,
            ]);

            let out = bfly8_v(
                [
                    (Avx512F64x8(tr[0]), Avx512F64x8(ti[0])),
                    (Avx512F64x8(tr[1]), Avx512F64x8(ti[1])),
                    (Avx512F64x8(tr[2]), Avx512F64x8(ti[2])),
                    (Avx512F64x8(tr[3]), Avx512F64x8(ti[3])),
                    (Avx512F64x8(tr[4]), Avx512F64x8(ti[4])),
                    (Avx512F64x8(tr[5]), Avx512F64x8(ti[5])),
                    (Avx512F64x8(tr[6]), Avx512F64x8(ti[6])),
                    (Avx512F64x8(tr[7]), Avx512F64x8(ti[7])),
                ],
                c,
                neg_c,
                inverse,
            );

            for (k2, &(or, oi)) in out.iter().enumerate() {
                _mm512_storeu_pd(rp.add(8 * k2), or.0);
                _mm512_storeu_pd(ip.add(8 * k2), oi.0);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn fft_64_f32_avx2(
        re: &mut [f32],
        im: &mut [f32],
        twiddles: &[Complex<f32>; 56],
        inverse: bool,
    ) {
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let tp = twiddles.as_ptr();

        // SAFETY: `re.len() >= 64`, `im.len() >= 64`, `twiddles.len() == 56`, `avx2+fma`.
        unsafe {
            let c = Avx2F32x8::splat(core::f64::consts::FRAC_1_SQRT_2 as f32);
            let neg_c = Avx2F32x8::splat(-(core::f64::consts::FRAC_1_SQRT_2 as f32));

            let x = [
                (Avx2F32x8::load_real(rp), Avx2F32x8::load_real(ip)),
                (
                    Avx2F32x8::load_real(rp.add(8)),
                    Avx2F32x8::load_real(ip.add(8)),
                ),
                (
                    Avx2F32x8::load_real(rp.add(16)),
                    Avx2F32x8::load_real(ip.add(16)),
                ),
                (
                    Avx2F32x8::load_real(rp.add(24)),
                    Avx2F32x8::load_real(ip.add(24)),
                ),
                (
                    Avx2F32x8::load_real(rp.add(32)),
                    Avx2F32x8::load_real(ip.add(32)),
                ),
                (
                    Avx2F32x8::load_real(rp.add(40)),
                    Avx2F32x8::load_real(ip.add(40)),
                ),
                (
                    Avx2F32x8::load_real(rp.add(48)),
                    Avx2F32x8::load_real(ip.add(48)),
                ),
                (
                    Avx2F32x8::load_real(rp.add(56)),
                    Avx2F32x8::load_real(ip.add(56)),
                ),
            ];

            let mut y = bfly8_v(x, c, neg_c, inverse);
            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let (wr, wi) = Avx2F32x8::load_complex(tp.add((k1 - 1) * 8));
                *slot = cmul_v(slot.0, slot.1, wr, wi, inverse);
            }

            let tr = transpose_8x8_f32([
                y[0].0.0, y[1].0.0, y[2].0.0, y[3].0.0, y[4].0.0, y[5].0.0, y[6].0.0, y[7].0.0,
            ]);
            let ti = transpose_8x8_f32([
                y[0].1.0, y[1].1.0, y[2].1.0, y[3].1.0, y[4].1.0, y[5].1.0, y[6].1.0, y[7].1.0,
            ]);

            let out = bfly8_v(
                [
                    (Avx2F32x8(tr[0]), Avx2F32x8(ti[0])),
                    (Avx2F32x8(tr[1]), Avx2F32x8(ti[1])),
                    (Avx2F32x8(tr[2]), Avx2F32x8(ti[2])),
                    (Avx2F32x8(tr[3]), Avx2F32x8(ti[3])),
                    (Avx2F32x8(tr[4]), Avx2F32x8(ti[4])),
                    (Avx2F32x8(tr[5]), Avx2F32x8(ti[5])),
                    (Avx2F32x8(tr[6]), Avx2F32x8(ti[6])),
                    (Avx2F32x8(tr[7]), Avx2F32x8(ti[7])),
                ],
                c,
                neg_c,
                inverse,
            );

            for (k2, &(or, oi)) in out.iter().enumerate() {
                Avx2F32x8::store_real(rp.add(8 * k2).cast(), or);
                Avx2F32x8::store_real(ip.add(8 * k2).cast(), oi);
            }
        }
    }

    // ---- N = 128 (8x16 full 512-bit ZMM for f64 and 512-bit/256-bit for f32) ----

    #[inline]
    pub(super) fn try_fft_128<F: Float>(
        re: &mut [F],
        im: &mut [F],
        twiddles: &[Complex<F>; 112],
        inverse: bool,
    ) -> bool {
        if !(avx512f_available() && simd_available()) {
            return false;
        }
        assert!(re.len() >= 128 && im.len() >= 128);

        if TypeId::of::<F>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, bounds >= 128.
            unsafe {
                let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), 128);
                let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), 128);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 112]>());
                fft_128_f64_avx512(r, i, tw, inverse);
            }
            return true;
        }
        if TypeId::of::<F>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `F == f32`, `avx512f+avx2+fma` verified, bounds >= 128.
            unsafe {
                let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), 128);
                let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), 128);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 112]>());
                fft_128_f32_avx512(r, i, tw, inverse);
            }
            return true;
        }
        false
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn fft_128_f64_avx512(
        re: &mut [f64],
        im: &mut [f64],
        twiddles: &[Complex<f64>; 112],
        inverse: bool,
    ) {
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let tp = twiddles.as_ptr();

        // SAFETY: `re.len() >= 128`, `im.len() >= 128`, `twiddles.len() == 112`, `avx512f`.
        unsafe {
            let c = Avx512F64x8::splat(core::f64::consts::FRAC_1_SQRT_2);
            let neg_c = Avx512F64x8::splat(-core::f64::consts::FRAC_1_SQRT_2);
            let zero = Avx512F64x8::splat(0.0);
            let mut mid = [(zero, zero); 16];

            for half in 0..2usize {
                let col = 8 * half;
                let x = [
                    (
                        Avx512F64x8(_mm512_loadu_pd(rp.add(col))),
                        Avx512F64x8(_mm512_loadu_pd(ip.add(col))),
                    ),
                    (
                        Avx512F64x8(_mm512_loadu_pd(rp.add(16 + col))),
                        Avx512F64x8(_mm512_loadu_pd(ip.add(16 + col))),
                    ),
                    (
                        Avx512F64x8(_mm512_loadu_pd(rp.add(32 + col))),
                        Avx512F64x8(_mm512_loadu_pd(ip.add(32 + col))),
                    ),
                    (
                        Avx512F64x8(_mm512_loadu_pd(rp.add(48 + col))),
                        Avx512F64x8(_mm512_loadu_pd(ip.add(48 + col))),
                    ),
                    (
                        Avx512F64x8(_mm512_loadu_pd(rp.add(64 + col))),
                        Avx512F64x8(_mm512_loadu_pd(ip.add(64 + col))),
                    ),
                    (
                        Avx512F64x8(_mm512_loadu_pd(rp.add(80 + col))),
                        Avx512F64x8(_mm512_loadu_pd(ip.add(80 + col))),
                    ),
                    (
                        Avx512F64x8(_mm512_loadu_pd(rp.add(96 + col))),
                        Avx512F64x8(_mm512_loadu_pd(ip.add(96 + col))),
                    ),
                    (
                        Avx512F64x8(_mm512_loadu_pd(rp.add(112 + col))),
                        Avx512F64x8(_mm512_loadu_pd(ip.add(112 + col))),
                    ),
                ];

                let mut y = bfly8_v(x, c, neg_c, inverse);
                for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                    let (wr, wi) = Avx512F64x8::load_complex(tp.add((k1 - 1) * 16 + col));
                    *slot = cmul_v(slot.0, slot.1, wr, wi, inverse);
                }

                let tr = transpose_8x8_f64([
                    y[0].0.0, y[1].0.0, y[2].0.0, y[3].0.0, y[4].0.0, y[5].0.0, y[6].0.0, y[7].0.0,
                ]);
                let ti = transpose_8x8_f64([
                    y[0].1.0, y[1].1.0, y[2].1.0, y[3].1.0, y[4].1.0, y[5].1.0, y[6].1.0, y[7].1.0,
                ]);

                for r in 0..8usize {
                    mid[col + r] = (Avx512F64x8(tr[r]), Avx512F64x8(ti[r]));
                }
            }

            let out = bfly16_v(mid, inverse);
            for (k2, &(or, oi)) in out.iter().enumerate() {
                _mm512_storeu_pd(rp.add(8 * k2), or.0);
                _mm512_storeu_pd(ip.add(8 * k2), oi.0);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn pack_m256_to_m512(lo: __m256, hi: __m256) -> Avx512F32x16 {
        Avx512F32x16(_mm512_castpd_ps(_mm512_insertf64x4::<1>(
            _mm512_castpd256_pd512(_mm256_castps_pd(lo)),
            _mm256_castps_pd(hi),
        )))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn extract_hi_m256(v: Avx512F32x16) -> __m256 {
        _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v.0)))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn splat_halves_f32(lo: f32, hi: f32) -> Avx512F32x16 {
        Avx512F32x16(_mm512_setr_ps(
            lo, lo, lo, lo, lo, lo, lo, lo, hi, hi, hi, hi, hi, hi, hi, hi,
        ))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    unsafe fn fft_128_f32_avx512(
        re: &mut [f32],
        im: &mut [f32],
        twiddles: &[Complex<f32>; 112],
        inverse: bool,
    ) {
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let tp = twiddles.as_ptr();

        // SAFETY: `re.len() >= 128`, `im.len() >= 128`, `twiddles.len() == 112`, `avx512f+avx2+fma`.
        unsafe {
            let c = Avx512F32x16::splat(core::f64::consts::FRAC_1_SQRT_2 as f32);
            let neg_c = Avx512F32x16::splat(-(core::f64::consts::FRAC_1_SQRT_2 as f32));

            let x = [
                (
                    Avx512F32x16(_mm512_loadu_ps(rp)),
                    Avx512F32x16(_mm512_loadu_ps(ip)),
                ),
                (
                    Avx512F32x16(_mm512_loadu_ps(rp.add(16))),
                    Avx512F32x16(_mm512_loadu_ps(ip.add(16))),
                ),
                (
                    Avx512F32x16(_mm512_loadu_ps(rp.add(32))),
                    Avx512F32x16(_mm512_loadu_ps(ip.add(32))),
                ),
                (
                    Avx512F32x16(_mm512_loadu_ps(rp.add(48))),
                    Avx512F32x16(_mm512_loadu_ps(ip.add(48))),
                ),
                (
                    Avx512F32x16(_mm512_loadu_ps(rp.add(64))),
                    Avx512F32x16(_mm512_loadu_ps(ip.add(64))),
                ),
                (
                    Avx512F32x16(_mm512_loadu_ps(rp.add(80))),
                    Avx512F32x16(_mm512_loadu_ps(ip.add(80))),
                ),
                (
                    Avx512F32x16(_mm512_loadu_ps(rp.add(96))),
                    Avx512F32x16(_mm512_loadu_ps(ip.add(96))),
                ),
                (
                    Avx512F32x16(_mm512_loadu_ps(rp.add(112))),
                    Avx512F32x16(_mm512_loadu_ps(ip.add(112))),
                ),
            ];

            let mut y = bfly8_v(x, c, neg_c, inverse);
            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let (wr, wi) = Avx512F32x16::load_complex(tp.add((k1 - 1) * 16));
                *slot = cmul_v(slot.0, slot.1, wr, wi, inverse);
            }

            let tr_lo = transpose_8x8_f32([
                _mm512_castps512_ps256(y[0].0.0),
                _mm512_castps512_ps256(y[1].0.0),
                _mm512_castps512_ps256(y[2].0.0),
                _mm512_castps512_ps256(y[3].0.0),
                _mm512_castps512_ps256(y[4].0.0),
                _mm512_castps512_ps256(y[5].0.0),
                _mm512_castps512_ps256(y[6].0.0),
                _mm512_castps512_ps256(y[7].0.0),
            ]);
            let ti_lo = transpose_8x8_f32([
                _mm512_castps512_ps256(y[0].1.0),
                _mm512_castps512_ps256(y[1].1.0),
                _mm512_castps512_ps256(y[2].1.0),
                _mm512_castps512_ps256(y[3].1.0),
                _mm512_castps512_ps256(y[4].1.0),
                _mm512_castps512_ps256(y[5].1.0),
                _mm512_castps512_ps256(y[6].1.0),
                _mm512_castps512_ps256(y[7].1.0),
            ]);
            let tr_hi = transpose_8x8_f32([
                extract_hi_m256(y[0].0),
                extract_hi_m256(y[1].0),
                extract_hi_m256(y[2].0),
                extract_hi_m256(y[3].0),
                extract_hi_m256(y[4].0),
                extract_hi_m256(y[5].0),
                extract_hi_m256(y[6].0),
                extract_hi_m256(y[7].0),
            ]);
            let ti_hi = transpose_8x8_f32([
                extract_hi_m256(y[0].1),
                extract_hi_m256(y[1].1),
                extract_hi_m256(y[2].1),
                extract_hi_m256(y[3].1),
                extract_hi_m256(y[4].1),
                extract_hi_m256(y[5].1),
                extract_hi_m256(y[6].1),
                extract_hi_m256(y[7].1),
            ]);

            // Full 512-bit ZMM Pass 2 (`bfly16` executed as two pairs of 512-bit `bfly4`s,
            // packing two 8-wide rows per ZMM so all 32 ZMM registers stay spill-free).
            let mut c01 = bfly4_v(
                pack_m256_to_m512(tr_lo[0], tr_lo[1]),
                pack_m256_to_m512(ti_lo[0], ti_lo[1]),
                pack_m256_to_m512(tr_lo[4], tr_lo[5]),
                pack_m256_to_m512(ti_lo[4], ti_lo[5]),
                pack_m256_to_m512(tr_hi[0], tr_hi[1]),
                pack_m256_to_m512(ti_hi[0], ti_hi[1]),
                pack_m256_to_m512(tr_hi[4], tr_hi[5]),
                pack_m256_to_m512(ti_hi[4], ti_hi[5]),
                inverse,
            );
            let mut c23 = bfly4_v(
                pack_m256_to_m512(tr_lo[2], tr_lo[3]),
                pack_m256_to_m512(ti_lo[2], ti_lo[3]),
                pack_m256_to_m512(tr_lo[6], tr_lo[7]),
                pack_m256_to_m512(ti_lo[6], ti_lo[7]),
                pack_m256_to_m512(tr_hi[2], tr_hi[3]),
                pack_m256_to_m512(ti_hi[2], ti_hi[3]),
                pack_m256_to_m512(tr_hi[6], tr_hi[7]),
                pack_m256_to_m512(ti_hi[6], ti_hi[7]),
                inverse,
            );

            let c8 = 0.923_879_532_511_286_7_f64 as f32;
            let s8 = 0.382_683_432_365_089_8_f64 as f32;
            let sq = core::f64::consts::FRAC_1_SQRT_2 as f32;
            let sgn = if inverse { 1.0_f32 } else { -1.0_f32 };

            c01[1] = cmul_v(
                c01[1].0,
                c01[1].1,
                splat_halves_f32(1.0, c8),
                splat_halves_f32(0.0, sgn * s8),
                false,
            );
            c23[1] = cmul_v(
                c23[1].0,
                c23[1].1,
                splat_halves_f32(sq, s8),
                splat_halves_f32(sgn * sq, sgn * c8),
                false,
            );
            c01[2] = cmul_v(
                c01[2].0,
                c01[2].1,
                splat_halves_f32(1.0, sq),
                splat_halves_f32(0.0, sgn * sq),
                false,
            );
            c23[2] = cmul_v(
                c23[2].0,
                c23[2].1,
                splat_halves_f32(0.0, -sq),
                splat_halves_f32(sgn, sgn * sq),
                false,
            );
            c01[3] = cmul_v(
                c01[3].0,
                c01[3].1,
                splat_halves_f32(1.0, s8),
                splat_halves_f32(0.0, sgn * c8),
                false,
            );
            c23[3] = cmul_v(
                c23[3].0,
                c23[3].1,
                splat_halves_f32(-sq, -c8),
                splat_halves_f32(sgn * sq, -sgn * s8),
                false,
            );

            // Re-pack `[row0 | row1]` and `[row2 | row3]` so each `bfly4_v` output writes 16
            // contiguous `f32`s (`[out[4*m], out[4*m+1]]` and `[out[4*m+2], out[4*m+3]]`).
            let r01 = bfly4_v(
                pack_m256_to_m512(
                    _mm512_castps512_ps256(c01[0].0.0),
                    _mm512_castps512_ps256(c01[1].0.0),
                ),
                pack_m256_to_m512(
                    _mm512_castps512_ps256(c01[0].1.0),
                    _mm512_castps512_ps256(c01[1].1.0),
                ),
                pack_m256_to_m512(extract_hi_m256(c01[0].0), extract_hi_m256(c01[1].0)),
                pack_m256_to_m512(extract_hi_m256(c01[0].1), extract_hi_m256(c01[1].1)),
                pack_m256_to_m512(
                    _mm512_castps512_ps256(c23[0].0.0),
                    _mm512_castps512_ps256(c23[1].0.0),
                ),
                pack_m256_to_m512(
                    _mm512_castps512_ps256(c23[0].1.0),
                    _mm512_castps512_ps256(c23[1].1.0),
                ),
                pack_m256_to_m512(extract_hi_m256(c23[0].0), extract_hi_m256(c23[1].0)),
                pack_m256_to_m512(extract_hi_m256(c23[0].1), extract_hi_m256(c23[1].1)),
                inverse,
            );
            let r23 = bfly4_v(
                pack_m256_to_m512(
                    _mm512_castps512_ps256(c01[2].0.0),
                    _mm512_castps512_ps256(c01[3].0.0),
                ),
                pack_m256_to_m512(
                    _mm512_castps512_ps256(c01[2].1.0),
                    _mm512_castps512_ps256(c01[3].1.0),
                ),
                pack_m256_to_m512(extract_hi_m256(c01[2].0), extract_hi_m256(c01[3].0)),
                pack_m256_to_m512(extract_hi_m256(c01[2].1), extract_hi_m256(c01[3].1)),
                pack_m256_to_m512(
                    _mm512_castps512_ps256(c23[2].0.0),
                    _mm512_castps512_ps256(c23[3].0.0),
                ),
                pack_m256_to_m512(
                    _mm512_castps512_ps256(c23[2].1.0),
                    _mm512_castps512_ps256(c23[3].1.0),
                ),
                pack_m256_to_m512(extract_hi_m256(c23[2].0), extract_hi_m256(c23[3].0)),
                pack_m256_to_m512(extract_hi_m256(c23[2].1), extract_hi_m256(c23[3].1)),
                inverse,
            );

            for m in 0..4usize {
                _mm512_storeu_ps(rp.add(32 * m), r01[m].0.0);
                _mm512_storeu_ps(ip.add(32 * m), r01[m].1.0);
                _mm512_storeu_ps(rp.add(32 * m + 16), r23[m].0.0);
                _mm512_storeu_ps(ip.add(32 * m + 16), r23[m].1.0);
            }
        }
    }
}
