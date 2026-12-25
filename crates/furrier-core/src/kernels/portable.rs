//! Portable Stockham mixed-radix `(2, 3, 4, 5, 7, 8, 16)` butterfly stages.

use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

/// Complex multiply using direct Cartesian arithmetic (fast path for finite FFT data).
#[inline(always)]
pub(crate) fn cmul<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    Complex::new(
        a.re.mul_add(b.re, -(a.im * b.im)),
        a.re.mul_add(b.im, a.im * b.re),
    )
}

/// Complex multiply by conjugate `a * conj(b)` using direct Cartesian arithmetic.
#[inline(always)]
pub(crate) fn cmul_conj<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    Complex::new(
        a.re.mul_add(b.re, a.im * b.im),
        a.im.mul_add(b.re, -(a.re * b.im)),
    )
}

/// Complex multiply `a * w` (forward) or `a * conj(w)` (inverse).
#[inline(always)]
pub(crate) fn cmul_dir<F: Float>(a: Complex<F>, w: Complex<F>, inverse: bool) -> Complex<F> {
    if inverse { cmul_conj(a, w) } else { cmul(a, w) }
}

/// Stockham radix-2 stage: `src` -> `dst`, where `n = 2 * m * q`.
///
/// `twiddles` has length `m`, containing forward `W_{2m}^j` for `j in 0..m`
/// (conjugated on the fly when `inverse == true`).
pub(crate) fn stage_radix2<F: Float>(
    src: &[Complex<F>],
    dst: &mut [MaybeUninit<Complex<F>>],
    m: usize,
    q: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    let stride_src = 2 * q;
    let half_dst = m * q;

    if m == 1 {
        let s0 = &src[..q];
        let s1 = &src[q..2 * q];

        for p in 0..q {
            let a = s0[p];
            let b = s1[p];
            dst[p].write(a + b);
            dst[q + p].write(a - b);
        }

        return;
    }

    if q == 1 {
        for (j, &w1) in twiddles.iter().enumerate().take(m) {
            let a = src[2 * j];
            let b = cmul_dir(src[2 * j + 1], w1, inverse);
            dst[j].write(a + b);
            dst[j + m].write(a - b);
        }

        return;
    }

    for (j, &w1) in twiddles.iter().enumerate().take(m) {
        let s0 = &src[j * stride_src..j * stride_src + q];
        let s1 = &src[j * stride_src + q..j * stride_src + 2 * q];
        let d0_off = j * q;
        let d1_off = half_dst + d0_off;

        for p in 0..q {
            let a = s0[p];
            let b = cmul_dir(s1[p], w1, inverse);
            dst[d0_off + p].write(a + b);
            dst[d1_off + p].write(a - b);
        }
    }
}

/// Stockham radix-4 stage: `src` -> `dst`, where `n = 4 * m * q`.
///
/// `twiddles` has length `3 * m`, storing `[W_{4m}^j, W_{4m}^{2j}, W_{4m}^{3j}]`
/// at `3 * j .. 3 * j + 3`.
pub(crate) fn stage_radix4<F: Float>(
    src: &[Complex<F>],
    dst: &mut [MaybeUninit<Complex<F>>],
    m: usize,
    q: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    let stride_src = 4 * q;
    let qm = m * q;

    if m == 1 {
        let s0 = &src[..q];
        let s1 = &src[q..2 * q];
        let s2 = &src[2 * q..3 * q];
        let s3 = &src[3 * q..4 * q];

        for p in 0..q {
            let v0 = s0[p];
            let v1 = s1[p];
            let v2 = s2[p];
            let v3 = s3[p];

            let t0 = v0 + v2;
            let t1 = v0 - v2;
            let t2 = v1 + v3;
            let t3 = v1 - v3;
            let t3_rot = if inverse {
                Complex::new(-t3.im, t3.re)
            } else {
                Complex::new(t3.im, -t3.re)
            };

            dst[p].write(t0 + t2);
            dst[q + p].write(t1 + t3_rot);
            dst[2 * q + p].write(t0 - t2);
            dst[3 * q + p].write(t1 - t3_rot);
        }

        return;
    }

    if q == 1 {
        for j in 0..m {
            let w1 = twiddles[j];
            let w2 = twiddles[m + j];
            let w3 = twiddles[2 * m + j];

            let base = 4 * j;
            let v0 = src[base];
            let v1 = cmul_dir(src[base + 1], w1, inverse);
            let v2 = cmul_dir(src[base + 2], w2, inverse);
            let v3 = cmul_dir(src[base + 3], w3, inverse);

            let t0 = v0 + v2;
            let t1 = v0 - v2;
            let t2 = v1 + v3;
            let t3 = v1 - v3;
            let t3_rot = if inverse {
                Complex::new(-t3.im, t3.re)
            } else {
                Complex::new(t3.im, -t3.re)
            };

            dst[j].write(t0 + t2);
            dst[j + m].write(t1 + t3_rot);
            dst[j + 2 * m].write(t0 - t2);
            dst[j + 3 * m].write(t1 - t3_rot);
        }

        return;
    }

    for j in 0..m {
        let w1 = twiddles[3 * j];
        let w2 = twiddles[3 * j + 1];
        let w3 = twiddles[3 * j + 2];

        let s_base = j * stride_src;
        let s0 = &src[s_base..s_base + q];
        let s1 = &src[s_base + q..s_base + 2 * q];
        let s2 = &src[s_base + 2 * q..s_base + 3 * q];
        let s3 = &src[s_base + 3 * q..s_base + 4 * q];

        let d0 = j * q;
        let d1 = qm + d0;
        let d2 = 2 * qm + d0;
        let d3 = 3 * qm + d0;

        for p in 0..q {
            let v0 = s0[p];
            let v1 = cmul_dir(s1[p], w1, inverse);
            let v2 = cmul_dir(s2[p], w2, inverse);
            let v3 = cmul_dir(s3[p], w3, inverse);

            let t0 = v0 + v2;
            let t1 = v0 - v2;
            let t2 = v1 + v3;
            let t3 = v1 - v3;
            let t3_rot = if inverse {
                Complex::new(-t3.im, t3.re)
            } else {
                Complex::new(t3.im, -t3.re)
            };

            dst[d0 + p].write(t0 + t2);
            dst[d1 + p].write(t1 + t3_rot);
            dst[d2 + p].write(t0 - t2);
            dst[d3 + p].write(t1 - t3_rot);
        }
    }
}

#[inline(always)]
fn radix3_butterfly<F: Float>(
    v0: Complex<F>,
    v1: Complex<F>,
    v2: Complex<F>,
    neg_half: F,
    s: F,
) -> (Complex<F>, Complex<F>, Complex<F>) {
    let t1 = v1 + v2;
    let t2 = v1 - v2;

    let m1 = Complex::new(
        neg_half.mul_add(t1.re, v0.re),
        neg_half.mul_add(t1.im, v0.im),
    );
    let m2 = Complex::new((-s) * t2.im, s * t2.re);

    (v0 + t1, m1 + m2, m1 - m2)
}

/// Stockham radix-3 stage: `src` -> `dst`, where `n = 3 * m * q`.
///
/// `twiddles` has length `2 * m`, storing `[W_{3m}^j, W_{3m}^{2j}]`.
pub(crate) fn stage_radix3<F: Float>(
    src: &[Complex<F>],
    dst: &mut [MaybeUninit<Complex<F>>],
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
        let s0 = &src[..q];
        let s1 = &src[q..2 * q];
        let s2 = &src[2 * q..3 * q];

        for p in 0..q {
            let (y0, y1, y2) = radix3_butterfly(s0[p], s1[p], s2[p], neg_half, s);

            dst[p].write(y0);
            dst[q + p].write(y1);
            dst[2 * q + p].write(y2);
        }

        return;
    }

    if q == 1 {
        for j in 0..m {
            let base = 3 * j;
            let v0 = src[base];
            let v1 = cmul_dir(src[base + 1], twiddles[j], inverse);
            let v2 = cmul_dir(src[base + 2], twiddles[m + j], inverse);

            let (y0, y1, y2) = radix3_butterfly(v0, v1, v2, neg_half, s);

            dst[j].write(y0);
            dst[j + m].write(y1);
            dst[j + 2 * m].write(y2);
        }

        return;
    }

    for j in 0..m {
        let w1 = twiddles[2 * j];
        let w2 = twiddles[2 * j + 1];

        let s_base = j * stride_src;
        let d0 = j * q;
        let d1 = qm + d0;
        let d2 = 2 * qm + d0;

        for p in 0..q {
            let v0 = src[s_base + p];
            let v1 = cmul_dir(src[s_base + q + p], w1, inverse);
            let v2 = cmul_dir(src[s_base + 2 * q + p], w2, inverse);

            let (y0, y1, y2) = radix3_butterfly(v0, v1, v2, neg_half, s);

            dst[d0 + p].write(y0);
            dst[d1 + p].write(y1);
            dst[d2 + p].write(y2);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn radix5_butterfly<F: Float>(
    v0: Complex<F>,
    v1: Complex<F>,
    v2: Complex<F>,
    v3: Complex<F>,
    v4: Complex<F>,
    c1: F,
    c2: F,
    s1: F,
    s2: F,
) -> [Complex<F>; 5] {
    let t1 = v1 + v4;
    let t2 = v2 + v3;
    let t3 = v1 - v4;
    let t4 = v2 - v3;

    let r1 = Complex::new(
        c2.mul_add(t2.re, c1.mul_add(t1.re, v0.re)),
        c2.mul_add(t2.im, c1.mul_add(t1.im, v0.im)),
    );
    let r2 = Complex::new(
        c1.mul_add(t2.re, c2.mul_add(t1.re, v0.re)),
        c1.mul_add(t2.im, c2.mul_add(t1.im, v0.im)),
    );

    let u1_re = s2.mul_add(t4.re, s1 * t3.re);
    let u1_im = s2.mul_add(t4.im, s1 * t3.im);
    let i1 = Complex::new(-u1_im, u1_re);

    let neg_s1 = -s1;
    let u2_re = neg_s1.mul_add(t4.re, s2 * t3.re);
    let u2_im = neg_s1.mul_add(t4.im, s2 * t3.im);
    let i2 = Complex::new(-u2_im, u2_re);

    [v0 + (t1 + t2), r1 + i1, r2 + i2, r2 - i2, r1 - i1]
}

/// Stockham radix-5 stage: `src` -> `dst`, where `n = 5 * m * q`.
///
/// `twiddles` has length `4 * m`, storing `[W_{5m}^j, W_{5m}^{2j}, W_{5m}^{3j}, W_{5m}^{4j}]`.
pub(crate) fn stage_radix5<F: Float>(
    src: &[Complex<F>],
    dst: &mut [MaybeUninit<Complex<F>>],
    m: usize,
    q: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    // cos(2*pi/5), cos(4*pi/5), sin(2*pi/5), sin(4*pi/5)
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
        let s0 = &src[..q];
        let s1v = &src[q..2 * q];
        let s2v = &src[2 * q..3 * q];
        let s3v = &src[3 * q..4 * q];
        let s4v = &src[4 * q..5 * q];

        for p in 0..q {
            let [y0, y1, y2, y3, y4] =
                radix5_butterfly(s0[p], s1v[p], s2v[p], s3v[p], s4v[p], c1, c2, s1, s2);

            dst[p].write(y0);
            dst[q + p].write(y1);
            dst[2 * q + p].write(y2);
            dst[3 * q + p].write(y3);
            dst[4 * q + p].write(y4);
        }

        return;
    }

    if q == 1 {
        for j in 0..m {
            let base = 5 * j;
            let v0 = src[base];
            let v1 = cmul_dir(src[base + 1], twiddles[j], inverse);
            let v2 = cmul_dir(src[base + 2], twiddles[m + j], inverse);
            let v3 = cmul_dir(src[base + 3], twiddles[2 * m + j], inverse);
            let v4 = cmul_dir(src[base + 4], twiddles[3 * m + j], inverse);

            let [y0, y1, y2, y3, y4] = radix5_butterfly(v0, v1, v2, v3, v4, c1, c2, s1, s2);

            dst[j].write(y0);
            dst[j + m].write(y1);
            dst[j + 2 * m].write(y2);
            dst[j + 3 * m].write(y3);
            dst[j + 4 * m].write(y4);
        }

        return;
    }

    for j in 0..m {
        let w1 = twiddles[4 * j];
        let w2 = twiddles[4 * j + 1];
        let w3 = twiddles[4 * j + 2];
        let w4 = twiddles[4 * j + 3];

        let s_base = j * stride_src;
        let d0 = j * q;
        let d1 = qm + d0;
        let d2 = 2 * qm + d0;
        let d3 = 3 * qm + d0;
        let d4 = 4 * qm + d0;

        for p in 0..q {
            let v0 = src[s_base + p];
            let v1 = cmul_dir(src[s_base + q + p], w1, inverse);
            let v2 = cmul_dir(src[s_base + 2 * q + p], w2, inverse);
            let v3 = cmul_dir(src[s_base + 3 * q + p], w3, inverse);
            let v4 = cmul_dir(src[s_base + 4 * q + p], w4, inverse);

            let [y0, y1, y2, y3, y4] = radix5_butterfly(v0, v1, v2, v3, v4, c1, c2, s1, s2);

            dst[d0 + p].write(y0);
            dst[d1 + p].write(y1);
            dst[d2 + p].write(y2);
            dst[d3 + p].write(y3);
            dst[d4 + p].write(y4);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn radix7_butterfly<F: Float>(
    v0: Complex<F>,
    v1: Complex<F>,
    v2: Complex<F>,
    v3: Complex<F>,
    v4: Complex<F>,
    v5: Complex<F>,
    v6: Complex<F>,
    c1: F,
    c2: F,
    c3: F,
    s1: F,
    s2: F,
    s3: F,
) -> [Complex<F>; 7] {
    let t1 = v1 + v6;
    let t2 = v2 + v5;
    let t3 = v3 + v4;

    let d1 = v1 - v6;
    let d2 = v2 - v5;
    let d3 = v3 - v4;

    let r1 = Complex::new(
        c3.mul_add(t3.re, c2.mul_add(t2.re, c1.mul_add(t1.re, v0.re))),
        c3.mul_add(t3.im, c2.mul_add(t2.im, c1.mul_add(t1.im, v0.im))),
    );
    let r2 = Complex::new(
        c1.mul_add(t3.re, c3.mul_add(t2.re, c2.mul_add(t1.re, v0.re))),
        c1.mul_add(t3.im, c3.mul_add(t2.im, c2.mul_add(t1.im, v0.im))),
    );
    let r3 = Complex::new(
        c2.mul_add(t3.re, c1.mul_add(t2.re, c3.mul_add(t1.re, v0.re))),
        c2.mul_add(t3.im, c1.mul_add(t2.im, c3.mul_add(t1.im, v0.im))),
    );

    let u1_re = s3.mul_add(d3.re, s2.mul_add(d2.re, s1 * d1.re));
    let u1_im = s3.mul_add(d3.im, s2.mul_add(d2.im, s1 * d1.im));
    let i1 = Complex::new(-u1_im, u1_re);

    let neg_s1 = -s1;
    let neg_s3 = -s3;
    let u2_re = neg_s1.mul_add(d3.re, neg_s3.mul_add(d2.re, s2 * d1.re));
    let u2_im = neg_s1.mul_add(d3.im, neg_s3.mul_add(d2.im, s2 * d1.im));
    let i2 = Complex::new(-u2_im, u2_re);

    let u3_re = s2.mul_add(d3.re, neg_s1.mul_add(d2.re, s3 * d1.re));
    let u3_im = s2.mul_add(d3.im, neg_s1.mul_add(d2.im, s3 * d1.im));
    let i3 = Complex::new(-u3_im, u3_re);

    [
        v0 + ((t1 + t2) + t3),
        r1 + i1,
        r2 + i2,
        r3 + i3,
        r3 - i3,
        r2 - i2,
        r1 - i1,
    ]
}

/// Stockham radix-7 stage: `src` -> `dst`, where `n = 7 * m * q`.
///
/// `twiddles` has length `6 * m`, storing `[W_{7m}^j, ..., W_{7m}^{6j}]`.
pub(crate) fn stage_radix7<F: Float>(
    src: &[Complex<F>],
    dst: &mut [MaybeUninit<Complex<F>>],
    m: usize,
    q: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    // cos(2*pi*k/7) and sin(2*pi*k/7) for k = 1, 2, 3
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
            let [y0, y1, y2, y3, y4, y5, y6] = radix7_butterfly(
                src[p],
                src[q + p],
                src[2 * q + p],
                src[3 * q + p],
                src[4 * q + p],
                src[5 * q + p],
                src[6 * q + p],
                c1,
                c2,
                c3,
                s1,
                s2,
                s3,
            );

            dst[p].write(y0);
            dst[q + p].write(y1);
            dst[2 * q + p].write(y2);
            dst[3 * q + p].write(y3);
            dst[4 * q + p].write(y4);
            dst[5 * q + p].write(y5);
            dst[6 * q + p].write(y6);
        }

        return;
    }

    if q == 1 {
        for j in 0..m {
            let base = 7 * j;

            let [y0, y1, y2, y3, y4, y5, y6] = radix7_butterfly(
                src[base],
                cmul_dir(src[base + 1], twiddles[j], inverse),
                cmul_dir(src[base + 2], twiddles[m + j], inverse),
                cmul_dir(src[base + 3], twiddles[2 * m + j], inverse),
                cmul_dir(src[base + 4], twiddles[3 * m + j], inverse),
                cmul_dir(src[base + 5], twiddles[4 * m + j], inverse),
                cmul_dir(src[base + 6], twiddles[5 * m + j], inverse),
                c1,
                c2,
                c3,
                s1,
                s2,
                s3,
            );

            dst[j].write(y0);
            dst[j + m].write(y1);
            dst[j + 2 * m].write(y2);
            dst[j + 3 * m].write(y3);
            dst[j + 4 * m].write(y4);
            dst[j + 5 * m].write(y5);
            dst[j + 6 * m].write(y6);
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

        let s_base = j * stride_src;
        let d0 = j * q;
        let d1 = qm + d0;
        let d2 = 2 * qm + d0;
        let d3 = 3 * qm + d0;
        let d4 = 4 * qm + d0;
        let d5 = 5 * qm + d0;
        let d6 = 6 * qm + d0;

        for p in 0..q {
            let [y0, y1, y2, y3, y4, y5, y6] = radix7_butterfly(
                src[s_base + p],
                cmul_dir(src[s_base + q + p], w1, inverse),
                cmul_dir(src[s_base + 2 * q + p], w2, inverse),
                cmul_dir(src[s_base + 3 * q + p], w3, inverse),
                cmul_dir(src[s_base + 4 * q + p], w4, inverse),
                cmul_dir(src[s_base + 5 * q + p], w5, inverse),
                cmul_dir(src[s_base + 6 * q + p], w6, inverse),
                c1,
                c2,
                c3,
                s1,
                s2,
                s3,
            );

            dst[d0 + p].write(y0);
            dst[d1 + p].write(y1);
            dst[d2 + p].write(y2);
            dst[d3 + p].write(y3);
            dst[d4 + p].write(y4);
            dst[d5 + p].write(y5);
            dst[d6 + p].write(y6);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn radix8_butterfly<F: Float>(
    v0: Complex<F>,
    v1: Complex<F>,
    v2: Complex<F>,
    v3: Complex<F>,
    v4: Complex<F>,
    v5: Complex<F>,
    v6: Complex<F>,
    v7: Complex<F>,
    c: F,
    neg_c: F,
    inverse: bool,
) -> [Complex<F>; 8] {
    // Even 4-point DFT: (v0, v2, v4, v6)
    let a0 = v0 + v4;
    let a1 = v0 - v4;
    let a2 = v2 + v6;
    let a3 = v2 - v6;
    let a3_rot = if inverse {
        Complex::new(-a3.im, a3.re)
    } else {
        Complex::new(a3.im, -a3.re)
    };

    let e0 = a0 + a2;
    let e1 = a1 + a3_rot;
    let e2 = a0 - a2;
    let e3 = a1 - a3_rot;

    // Odd 4-point DFT: (v1, v3, v5, v7)
    let b0 = v1 + v5;
    let b1 = v1 - v5;
    let b2 = v3 + v7;
    let b3 = v3 - v7;
    let b3_rot = if inverse {
        Complex::new(-b3.im, b3.re)
    } else {
        Complex::new(b3.im, -b3.re)
    };

    let o0 = b0 + b2;
    let o1 = b1 + b3_rot;
    let o2 = b0 - b2;
    let o3 = b1 - b3_rot;

    let (u1, u2, u3) = if inverse {
        (
            Complex::new(c * (o1.re - o1.im), c * (o1.im + o1.re)),
            Complex::new(-o2.im, o2.re),
            Complex::new(neg_c * (o3.re + o3.im), c * (o3.re - o3.im)),
        )
    } else {
        (
            Complex::new(c * (o1.re + o1.im), c * (o1.im - o1.re)),
            Complex::new(o2.im, -o2.re),
            Complex::new(c * (o3.im - o3.re), neg_c * (o3.re + o3.im)),
        )
    };

    [
        e0 + o0,
        e1 + u1,
        e2 + u2,
        e3 + u3,
        e0 - o0,
        e1 - u1,
        e2 - u2,
        e3 - u3,
    ]
}

/// Stockham radix-8 stage: `src` -> `dst`, where `n = 8 * m * q`.
///
/// `twiddles` has length `7 * m`, storing `[W_{8m}^j, ..., W_{8m}^{7j}]`.
pub(crate) fn stage_radix8<F: Float>(
    src: &[Complex<F>],
    dst: &mut [MaybeUninit<Complex<F>>],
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
            let [y0, y1, y2, y3, y4, y5, y6, y7] = radix8_butterfly(
                src[p],
                src[q + p],
                src[2 * q + p],
                src[3 * q + p],
                src[4 * q + p],
                src[5 * q + p],
                src[6 * q + p],
                src[7 * q + p],
                c,
                neg_c,
                inverse,
            );

            dst[p].write(y0);
            dst[q + p].write(y1);
            dst[2 * q + p].write(y2);
            dst[3 * q + p].write(y3);
            dst[4 * q + p].write(y4);
            dst[5 * q + p].write(y5);
            dst[6 * q + p].write(y6);
            dst[7 * q + p].write(y7);
        }

        return;
    }

    if q == 1 {
        for j in 0..m {
            let base = 8 * j;

            let [y0, y1, y2, y3, y4, y5, y6, y7] = radix8_butterfly(
                src[base],
                cmul_dir(src[base + 1], twiddles[j], inverse),
                cmul_dir(src[base + 2], twiddles[m + j], inverse),
                cmul_dir(src[base + 3], twiddles[2 * m + j], inverse),
                cmul_dir(src[base + 4], twiddles[3 * m + j], inverse),
                cmul_dir(src[base + 5], twiddles[4 * m + j], inverse),
                cmul_dir(src[base + 6], twiddles[5 * m + j], inverse),
                cmul_dir(src[base + 7], twiddles[6 * m + j], inverse),
                c,
                neg_c,
                inverse,
            );

            dst[j].write(y0);
            dst[j + m].write(y1);
            dst[j + 2 * m].write(y2);
            dst[j + 3 * m].write(y3);
            dst[j + 4 * m].write(y4);
            dst[j + 5 * m].write(y5);
            dst[j + 6 * m].write(y6);
            dst[j + 7 * m].write(y7);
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

        let s_base = j * stride_src;
        let d0 = j * q;
        let d1 = qm + d0;
        let d2 = 2 * qm + d0;
        let d3 = 3 * qm + d0;
        let d4 = 4 * qm + d0;
        let d5 = 5 * qm + d0;
        let d6 = 6 * qm + d0;
        let d7 = 7 * qm + d0;

        for p in 0..q {
            let [y0, y1, y2, y3, y4, y5, y6, y7] = radix8_butterfly(
                src[s_base + p],
                cmul_dir(src[s_base + q + p], w1, inverse),
                cmul_dir(src[s_base + 2 * q + p], w2, inverse),
                cmul_dir(src[s_base + 3 * q + p], w3, inverse),
                cmul_dir(src[s_base + 4 * q + p], w4, inverse),
                cmul_dir(src[s_base + 5 * q + p], w5, inverse),
                cmul_dir(src[s_base + 6 * q + p], w6, inverse),
                cmul_dir(src[s_base + 7 * q + p], w7, inverse),
                c,
                neg_c,
                inverse,
            );

            dst[d0 + p].write(y0);
            dst[d1 + p].write(y1);
            dst[d2 + p].write(y2);
            dst[d3 + p].write(y3);
            dst[d4 + p].write(y4);
            dst[d5 + p].write(y5);
            dst[d6 + p].write(y6);
            dst[d7 + p].write(y7);
        }
    }
}

/// Portable in-place even-length RFFT forward unpack:
/// `data[0..half]` (half-size complex FFT output) -> `data[0..=half]` (Hermitian spectrum).
///
/// Exploits conjugate-pair symmetry (`k` and `half - k`) to halve arithmetic and twiddle loads.
pub(crate) fn rfft_unpack_even_in_place<F: Float>(
    data: &mut [Complex<F>],
    twiddles_fwd: &[Complex<F>],
) {
    let half = data.len() - 1;
    let z0 = data[0];
    data[0] = Complex::new(z0.re + z0.im, F::ZERO);
    data[half] = Complex::new(z0.re - z0.im, F::ZERO);

    let half_f = F::from_f64(0.5);
    let pairs = (half - 1) / 2;
    for k in 1..=pairs {
        let mk = half - k;
        let a = data[k];
        let b = data[mk];
        let even = Complex::new((a.re + b.re) * half_f, (a.im - b.im) * half_f);
        let odd = Complex::new((a.im + b.im) * half_f, (b.re - a.re) * half_f);
        let tw_odd = cmul(odd, twiddles_fwd[k]);
        data[k] = Complex::new(even.re + tw_odd.re, even.im + tw_odd.im);
        data[mk] = Complex::new(even.re - tw_odd.re, tw_odd.im - even.im);
    }

    if half.is_multiple_of(2) {
        let mid = half / 2;
        let a = data[mid];
        data[mid] = Complex::new(a.re, -a.im);
    }
}

/// Portable even-length IRFFT inverse pack: `spectrum[0..=half]` -> `buf[0..half]`
/// using forward `twiddles_fwd` conjugated on the fly, with optional fused output `scale`.
pub(crate) fn rfft_pack_even<F: Float>(
    spectrum: &[Complex<F>],
    twiddles_fwd: &[Complex<F>],
    buf: &mut [MaybeUninit<Complex<F>>],
    scale: Option<F>,
) {
    let half = buf.len();
    let dc = spectrum[0].re;
    let nyq = spectrum[half].re;
    let pairs = (half - 1) / 2;

    if let Some(s) = scale {
        buf[0].write(Complex::new((dc + nyq) * s, (dc - nyq) * s));

        for k in 1..=pairs {
            let mk = half - k;
            let a = spectrum[k];
            let b = spectrum[mk];

            let sum = Complex::new(a.re + b.re, a.im - b.im);
            let diff = Complex::new(a.re - b.re, a.im + b.im);
            let rot = cmul_conj(diff, twiddles_fwd[k]);

            buf[k].write(Complex::new((sum.re - rot.im) * s, (sum.im + rot.re) * s));
            buf[mk].write(Complex::new((sum.re + rot.im) * s, (rot.re - sum.im) * s));
        }

        if half.is_multiple_of(2) {
            let mid = half / 2;
            let a = spectrum[mid];
            buf[mid].write(Complex::new((a.re + a.re) * s, -(a.im + a.im) * s));
        }
    } else {
        buf[0].write(Complex::new(dc + nyq, dc - nyq));

        for k in 1..=pairs {
            let mk = half - k;
            let a = spectrum[k];
            let b = spectrum[mk];

            let sum = Complex::new(a.re + b.re, a.im - b.im);
            let diff = Complex::new(a.re - b.re, a.im + b.im);
            let rot = cmul_conj(diff, twiddles_fwd[k]);

            buf[k].write(Complex::new(sum.re - rot.im, sum.im + rot.re));
            buf[mk].write(Complex::new(sum.re + rot.im, rot.re - sum.im));
        }

        if half.is_multiple_of(2) {
            let mid = half / 2;
            let a = spectrum[mid];
            buf[mid].write(Complex::new(a.re + a.re, -(a.im + a.im)));
        }
    }
}

/// Portable pointwise multiply `data[i] *= twiddles[i]` (forward) or `conj(twiddles[i])` (inverse).
pub(crate) fn cmul_slice_dir<F: Float>(
    data: &mut [Complex<F>],
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    for (slot, &w) in data.iter_mut().zip(twiddles.iter()) {
        *slot = cmul_dir(*slot, w, inverse);
    }
}

/// Portable DIF radix-4 split pass: `src[i*m + j]` -> `dst[p*dst_stride + j]` with twiddles `W_{4m}^{p*j}`.
pub(crate) fn dif_split_radix4<F: Float>(
    src: &[Complex<F>],
    dst: &mut [MaybeUninit<Complex<F>>],
    m: usize,
    dst_stride: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    debug_assert!(src.len() >= 4 * m);
    debug_assert!(dst.len() >= 3 * dst_stride + m);
    debug_assert!(twiddles.len() >= 3 * m);

    for j in 0..m {
        let v0 = src[j];
        let v1 = src[m + j];
        let v2 = src[2 * m + j];
        let v3 = src[3 * m + j];

        let t0 = v0 + v2;
        let t1 = v0 - v2;
        let t2 = v1 + v3;
        let t3 = v1 - v3;

        let rot = if inverse {
            Complex::new(-t3.im, t3.re)
        } else {
            Complex::new(t3.im, -t3.re)
        };

        let y0 = t0 + t2;
        let y1 = t1 + rot;
        let y2 = t0 - t2;
        let y3 = t1 - rot;

        dst[j].write(y0);
        dst[dst_stride + j].write(cmul_dir(y1, twiddles[j], inverse));
        dst[2 * dst_stride + j].write(cmul_dir(y2, twiddles[m + j], inverse));
        dst[3 * dst_stride + j].write(cmul_dir(y3, twiddles[2 * m + j], inverse));
    }
}

/// Portable DIF radix-8 split pass: `src[i*m + j]` -> `dst[p*dst_stride + j]` with twiddles `W_{8m}^{p*j}`.
pub(crate) fn dif_split_radix8<F: Float>(
    src: &[Complex<F>],
    dst: &mut [MaybeUninit<Complex<F>>],
    m: usize,
    dst_stride: usize,
    twiddles: &[Complex<F>],
    inverse: bool,
) {
    debug_assert!(src.len() >= 8 * m);
    debug_assert!(dst.len() >= 7 * dst_stride + m);
    debug_assert!(twiddles.len() >= 7 * m);

    let c = F::from_f64(core::f64::consts::FRAC_1_SQRT_2);
    let neg_c = -c;

    for j in 0..m {
        let y = radix8_butterfly(
            src[j],
            src[m + j],
            src[2 * m + j],
            src[3 * m + j],
            src[4 * m + j],
            src[5 * m + j],
            src[6 * m + j],
            src[7 * m + j],
            c,
            neg_c,
            inverse,
        );

        dst[j].write(y[0]);

        for p in 1..8usize {
            dst[p * dst_stride + j].write(cmul_dir(y[p], twiddles[(p - 1) * m + j], inverse));
        }
    }
}

/// Portable pointwise complex scaling `data[i] *= scale`.
pub(crate) fn scale_slice<F: Float>(data: &mut [Complex<F>], scale: F) {
    for z in data.iter_mut() {
        *z = Complex::new(z.re * scale, z.im * scale);
    }
}

#[inline(always)]
fn bfly4_c<F: Float>(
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

/// Fused 4x4 in-register radix-16 butterfly (bit-identical to SIMD `bfly16_v`).
#[inline(always)]
pub(crate) fn radix16_butterfly<F: Float>(v: [Complex<F>; 16], inverse: bool) -> [Complex<F>; 16] {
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

    let c0 = bfly4_c(v[0], v[4], v[8], v[12], inverse);
    let c1 = bfly4_c(v[1], v[5], v[9], v[13], inverse);
    let c2 = bfly4_c(v[2], v[6], v[10], v[14], inverse);
    let c3 = bfly4_c(v[3], v[7], v[11], v[15], inverse);

    let m22 = if inverse {
        Complex::new(-c2[2].im, c2[2].re)
    } else {
        Complex::new(c2[2].im, -c2[2].re)
    };

    let r0 = bfly4_c(c0[0], c1[0], c2[0], c3[0], inverse);
    let r1 = bfly4_c(
        c0[1],
        cmul(c1[1], w1),
        cmul(c2[1], w2),
        cmul(c3[1], w3),
        inverse,
    );
    let r2 = bfly4_c(c0[2], cmul(c1[2], w2), m22, cmul(c3[2], w6), inverse);
    let r3 = bfly4_c(
        c0[3],
        cmul(c1[3], w3),
        cmul(c2[3], w6),
        cmul(c3[3], w9),
        inverse,
    );

    [
        r0[0], r1[0], r2[0], r3[0], r0[1], r1[1], r2[1], r3[1], r0[2], r1[2], r2[2], r3[2], r0[3],
        r1[3], r2[3], r3[3],
    ]
}

/// Stockham radix-16 stage: `src` -> `dst`, where `n = 16 * m * q`.
///
/// For `q == 1`, `twiddles` is stored in contiguous t-major order `twiddles[(t - 1) * m + j]`;
/// for `q > 1`, `twiddles` is stored in j-major order `twiddles[15 * j + (t - 1)]`.
pub(crate) fn stage_radix16<F: Float>(
    src: &[Complex<F>],
    dst: &mut [MaybeUninit<Complex<F>>],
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
                *slot = src[t * q + p];
            }

            let y = radix16_butterfly(v, inverse);
            for (t, &yt) in y.iter().enumerate() {
                dst[t * q + p].write(yt);
            }
        }

        return;
    }

    if q == 1 {
        for j in 0..m {
            let base = 16 * j;
            let mut v = [Complex::new(F::ZERO, F::ZERO); 16];
            v[0] = src[base];

            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                *slot = cmul_dir(src[base + t], twiddles[(t - 1) * m + j], inverse);
            }

            let y = radix16_butterfly(v, inverse);
            for (t, &yt) in y.iter().enumerate() {
                dst[t * m + j].write(yt);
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
            v[0] = src[sb + p];

            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                *slot = cmul_dir(src[sb + t * q + p], twiddles[tb + t - 1], inverse);
            }

            let y = radix16_butterfly(v, inverse);
            for (t, &yt) in y.iter().enumerate() {
                dst[t * qm + d0 + p].write(yt);
            }
        }
    }
}
