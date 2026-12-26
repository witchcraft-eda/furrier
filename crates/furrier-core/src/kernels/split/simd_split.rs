//! Unified `SimdVec` Split-Complex (SoA) Stockham and pointwise kernels.

use core::any::TypeId;
use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::super::portable::radix16_butterfly;
use super::super::simd::{SimdVec, simd_available};
use super::{
    bfly4_soa, cmul_dir, radix3_bfly, radix5_butterfly, radix7_butterfly, radix8_butterfly,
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
                    let sr =
                        core::slice::from_raw_parts(src_re.as_ptr().cast::<f64>(), src_re.len());
                    let si =
                        core::slice::from_raw_parts(src_im.as_ptr().cast::<f64>(), src_im.len());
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
                    let sr =
                        core::slice::from_raw_parts(src_re.as_ptr().cast::<f32>(), src_re.len());
                    let si =
                        core::slice::from_raw_parts(src_im.as_ptr().cast::<f32>(), src_im.len());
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
            let dr =
                core::slice::from_raw_parts_mut(dst_re.as_mut_ptr().cast::<f64>(), dst_re.len());
            let di =
                core::slice::from_raw_parts_mut(dst_im.as_mut_ptr().cast::<f64>(), dst_im.len());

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
            let dr =
                core::slice::from_raw_parts_mut(dst_re.as_mut_ptr().cast::<f32>(), dst_re.len());
            let di =
                core::slice::from_raw_parts_mut(dst_im.as_mut_ptr().cast::<f32>(), dst_im.len());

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
