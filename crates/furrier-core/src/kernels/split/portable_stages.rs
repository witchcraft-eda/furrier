//! Portable Split-Complex (SoA) Stockham mixed-radix stages and DIF splits.

use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::super::portable::{
    cmul_dir, radix5_butterfly, radix7_butterfly, radix8_butterfly, radix16_butterfly,
};
use super::bfly4_soa;

/// Borrowed split-complex (SoA) source planes.
#[derive(Clone, Copy)]
pub(crate) struct SplitSrc<'a, F> {
    pub(crate) re: &'a [F],
    pub(crate) im: &'a [F],
}

/// Borrowed uninitialized split-complex (SoA) destination planes.
pub(crate) struct SplitDstUninit<'a, F> {
    pub(crate) re: &'a mut [MaybeUninit<F>],
    pub(crate) im: &'a mut [MaybeUninit<F>],
}

/// Geometry, twiddles, and direction for a split-complex Stockham stage or DIF split.
#[derive(Clone, Copy)]
pub(crate) struct SplitStageParams<'a, F> {
    pub(crate) m: usize,
    pub(crate) stride: usize,
    pub(crate) twiddles: &'a [Complex<F>],
    pub(crate) inverse: bool,
}

// ============================================================================
// Portable SoA Stockham Stages, DIF Split, and Utilities
// ============================================================================

pub(super) fn stage_radix2_portable<F: Float>(
    src: SplitSrc<'_, F>,
    dst: SplitDstUninit<'_, F>,
    params: SplitStageParams<'_, F>,
) {
    let (src_re, src_im) = (src.re, src.im);
    let (dst_re, dst_im) = (dst.re, dst.im);
    let SplitStageParams {
        m,
        stride: q,
        twiddles,
        inverse,
    } = params;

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
pub(super) fn radix3_bfly<F: Float>(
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

pub(super) fn stage_radix3_portable<F: Float>(
    src: SplitSrc<'_, F>,
    dst: SplitDstUninit<'_, F>,
    params: SplitStageParams<'_, F>,
) {
    let (src_re, src_im) = (src.re, src.im);
    let (dst_re, dst_im) = (dst.re, dst.im);
    let SplitStageParams {
        m,
        stride: q,
        twiddles,
        inverse,
    } = params;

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

pub(super) fn stage_radix4_portable<F: Float>(
    src: SplitSrc<'_, F>,
    dst: SplitDstUninit<'_, F>,
    params: SplitStageParams<'_, F>,
) {
    let (src_re, src_im) = (src.re, src.im);
    let (dst_re, dst_im) = (dst.re, dst.im);
    let SplitStageParams {
        m,
        stride: q,
        twiddles,
        inverse,
    } = params;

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

pub(super) fn stage_radix5_portable<F: Float>(
    src: SplitSrc<'_, F>,
    dst: SplitDstUninit<'_, F>,
    params: SplitStageParams<'_, F>,
) {
    let (src_re, src_im) = (src.re, src.im);
    let (dst_re, dst_im) = (dst.re, dst.im);
    let SplitStageParams {
        m,
        stride: q,
        twiddles,
        inverse,
    } = params;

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

pub(super) fn stage_radix7_portable<F: Float>(
    src: SplitSrc<'_, F>,
    dst: SplitDstUninit<'_, F>,
    params: SplitStageParams<'_, F>,
) {
    let (src_re, src_im) = (src.re, src.im);
    let (dst_re, dst_im) = (dst.re, dst.im);
    let SplitStageParams {
        m,
        stride: q,
        twiddles,
        inverse,
    } = params;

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

pub(super) fn stage_radix8_portable<F: Float>(
    src: SplitSrc<'_, F>,
    dst: SplitDstUninit<'_, F>,
    params: SplitStageParams<'_, F>,
) {
    let (src_re, src_im) = (src.re, src.im);
    let (dst_re, dst_im) = (dst.re, dst.im);
    let SplitStageParams {
        m,
        stride: q,
        twiddles,
        inverse,
    } = params;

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

pub(super) fn stage_radix16_portable<F: Float>(
    src: SplitSrc<'_, F>,
    dst: SplitDstUninit<'_, F>,
    params: SplitStageParams<'_, F>,
) {
    let (src_re, src_im) = (src.re, src.im);
    let (dst_re, dst_im) = (dst.re, dst.im);
    let SplitStageParams {
        m,
        stride: q,
        twiddles,
        inverse,
    } = params;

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

pub(super) fn dif_split_radix4_portable<F: Float>(
    src: SplitSrc<'_, F>,
    dst: SplitDstUninit<'_, F>,
    params: SplitStageParams<'_, F>,
) {
    let (src_re, src_im) = (src.re, src.im);
    let (dst_re, dst_im) = (dst.re, dst.im);
    let SplitStageParams {
        m,
        stride: dst_stride,
        twiddles,
        inverse,
    } = params;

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

pub(super) fn dif_split_radix8_portable<F: Float>(
    src: SplitSrc<'_, F>,
    dst: SplitDstUninit<'_, F>,
    params: SplitStageParams<'_, F>,
) {
    let (src_re, src_im) = (src.re, src.im);
    let (dst_re, dst_im) = (dst.re, dst.im);
    let SplitStageParams {
        m,
        stride: dst_stride,
        twiddles,
        inverse,
    } = params;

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
