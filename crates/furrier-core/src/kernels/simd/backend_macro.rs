//! Macro-instantiated Stockham, RFFT, four-step, and NUFFT SIMD kernel backends.

macro_rules! define_simd_backend {
    ($mod_name:ident, $vec:ident, $scalar:ty $(, #[target_feature(enable = $feat:literal)])?) => {
        #[cfg_attr(target_arch = "x86_64", allow(dead_code))]
        mod $mod_name {
            use core::mem::MaybeUninit;

            use broomstick_complex::Complex;
            use broomstick_core::{Float, One, Zero};

            use super::{
                SimdVec, cmul_dir, portable, radix7_butterfly, radix8_butterfly, radix16_butterfly,
            };
            use super::$vec as V;

            type S = $scalar;

            #[inline]
            $(#[target_feature(enable = $feat)])?
            unsafe fn cmul_v(ar: V, ai: V, br: V, bi: V, inverse: bool) -> (V, V) {
                unsafe {
                    if inverse {
                        // a * conj(b) = (ar*br + ai*bi) + i*(ai*br - ar*bi)
                        let re = ar.fmadd(br, ai.mul(bi));

                        #[cfg(target_arch = "aarch64")]
                        let im = ar.fnmadd(bi, ai.mul(br));
                        #[cfg(not(target_arch = "aarch64"))]
                        let im = ai.fmsub(br, ar.mul(bi));

                        (re, im)
                    } else {
                        // a * b = (ar*br - ai*bi) + i*(ar*bi + ai*br)
                        #[cfg(target_arch = "aarch64")]
                        let re = ai.fnmadd(bi, ar.mul(br));
                        #[cfg(not(target_arch = "aarch64"))]
                        let re = ar.fmsub(br, ai.mul(bi));

                        let im = ar.fmadd(bi, ai.mul(br));
                        (re, im)
                    }
                }
            }

            #[inline]
            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn bfly4_v(
                v0r: V, v0i: V, v1r: V, v1i: V, v2r: V, v2i: V, v3r: V, v3i: V, inverse: bool,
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

            #[inline]
            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn bfly3_v(
                v0r: V, v0i: V, v1r: V, v1i: V, v2r: V, v2i: V, neg_half: V, s: V, neg_s: V,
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

            #[inline]
            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn bfly5_v(
                v: [(V, V); 5], c1: V, c2: V, s1: V, s2: V, neg_s1: V,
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

            #[inline]
            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn bfly7_v(
                v: [(V, V); 7],
                c1: V, c2: V, c3: V, s1: V, s2: V, s3: V, neg_s1: V, neg_s3: V,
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

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn stage_radix2(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 2 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= m);

                let l = V::LANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                unsafe {
                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let (ar, ai) = V::load_complex(sp.add(p));
                            let (br, bi) = V::load_complex(sp.add(q + p));

                            V::store_complex(dp.add(p), ar.add(br), ai.add(bi));
                            V::store_complex(dp.add(q + p), ar.sub(br), ai.sub(bi));
                            p += l;
                        }

                        while p < q {
                            let a = src[p];
                            let b = src[q + p];
                            dst[p].write(a + b);
                            dst[q + p].write(a - b);
                            p += 1;
                        }

                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let (ar, ai) = V::gather_complex::<2>(sp.add(2 * j));
                            let (br, bi) = V::gather_complex::<2>(sp.add(2 * j + 1));
                            let (wr, wi) = V::load_complex(tp.add(j));

                            let (tr, ti) = cmul_v(br, bi, wr, wi, inverse);

                            V::store_complex(dp.add(j), ar.add(tr), ai.add(ti));
                            V::store_complex(dp.add(m + j), ar.sub(tr), ai.sub(ti));
                            j += l;
                        }

                        while j < m {
                            let a = src[2 * j];
                            let b = cmul_dir(src[2 * j + 1], twiddles[j], inverse);
                            dst[j].write(a + b);
                            dst[m + j].write(a - b);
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
                            let (ar, ai) = V::load_complex(sp.add(sb + p));
                            let (br, bi) = V::load_complex(sp.add(sb + q + p));

                            let (tr, ti) = cmul_v(br, bi, wr, wi, inverse);

                            V::store_complex(dp.add(d0 + p), ar.add(tr), ai.add(ti));
                            V::store_complex(dp.add(d1 + p), ar.sub(tr), ai.sub(ti));
                            p += l;
                        }

                        while p < q {
                            let a = src[sb + p];
                            let b = cmul_dir(src[sb + q + p], w, inverse);
                            dst[d0 + p].write(a + b);
                            dst[d1 + p].write(a - b);
                            p += 1;
                        }
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn stage_radix3(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 3 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 2 * m);

                let l = V::LANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                let neg_half_s = S::from_f64(-0.5);
                let sqrt3_2 = S::from_f64(0.866_025_403_784_438_6);
                let s_sc = if inverse { sqrt3_2 } else { -sqrt3_2 };

                unsafe {
                    let neg_half = V::splat(neg_half_s);
                    let sv = V::splat(s_sc);
                    let neg_sv = V::splat(-s_sc);

                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let (v0r, v0i) = V::load_complex(sp.add(p));
                            let (v1r, v1i) = V::load_complex(sp.add(q + p));
                            let (v2r, v2i) = V::load_complex(sp.add(2 * q + p));

                            let y = bfly3_v(v0r, v0i, v1r, v1i, v2r, v2i, neg_half, sv, neg_sv);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * q + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let v0 = src[p];
                            let v1 = src[q + p];
                            let v2 = src[2 * q + p];

                            let t1 = v1 + v2;
                            let t2 = v1 - v2;
                            let m1 = Complex::new(
                                neg_half_s.mul_add(t1.re, v0.re),
                                neg_half_s.mul_add(t1.im, v0.im),
                            );
                            let m2 = Complex::new((-s_sc) * t2.im, s_sc * t2.re);

                            dst[p].write(v0 + t1);
                            dst[q + p].write(m1 + m2);
                            dst[2 * q + p].write(m1 - m2);
                            p += 1;
                        }

                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let (v0r, v0i) = V::gather_complex::<3>(sp.add(3 * j));
                            let (x1r, x1i) = V::gather_complex::<3>(sp.add(3 * j + 1));
                            let (x2r, x2i) = V::gather_complex::<3>(sp.add(3 * j + 2));
                            let (w1r, w1i) = V::load_complex(tp.add(j));
                            let (w2r, w2i) = V::load_complex(tp.add(m + j));

                            let (v1r, v1i) = cmul_v(x1r, x1i, w1r, w1i, inverse);
                            let (v2r, v2i) = cmul_v(x2r, x2i, w2r, w2i, inverse);
                            let y = bfly3_v(v0r, v0i, v1r, v1i, v2r, v2i, neg_half, sv, neg_sv);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * m + j), yr, yi);
                            }
                            j += l;
                        }

                        while j < m {
                            let v0 = src[3 * j];
                            let v1 = cmul_dir(src[3 * j + 1], twiddles[j], inverse);
                            let v2 = cmul_dir(src[3 * j + 2], twiddles[m + j], inverse);

                            let t1 = v1 + v2;
                            let t2 = v1 - v2;
                            let m1 = Complex::new(
                                neg_half_s.mul_add(t1.re, v0.re),
                                neg_half_s.mul_add(t1.im, v0.im),
                            );
                            let m2 = Complex::new((-s_sc) * t2.im, s_sc * t2.re);

                            dst[j].write(v0 + t1);
                            dst[m + j].write(m1 + m2);
                            dst[2 * m + j].write(m1 - m2);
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
                            let (v0r, v0i) = V::load_complex(sp.add(sb + p));
                            let (x1r, x1i) = V::load_complex(sp.add(sb + q + p));
                            let (x2r, x2i) = V::load_complex(sp.add(sb + 2 * q + p));

                            let (v1r, v1i) = cmul_v(x1r, x1i, w1r, w1i, inverse);
                            let (v2r, v2i) = cmul_v(x2r, x2i, w2r, w2i, inverse);
                            let y = bfly3_v(v0r, v0i, v1r, v1i, v2r, v2i, neg_half, sv, neg_sv);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * qm + d0 + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let v0 = src[sb + p];
                            let v1 = cmul_dir(src[sb + q + p], w1, inverse);
                            let v2 = cmul_dir(src[sb + 2 * q + p], w2, inverse);

                            let t1 = v1 + v2;
                            let t2 = v1 - v2;
                            let m1 = Complex::new(
                                neg_half_s.mul_add(t1.re, v0.re),
                                neg_half_s.mul_add(t1.im, v0.im),
                            );
                            let m2 = Complex::new((-s_sc) * t2.im, s_sc * t2.re);

                            dst[d0 + p].write(v0 + t1);
                            dst[qm + d0 + p].write(m1 + m2);
                            dst[2 * qm + d0 + p].write(m1 - m2);
                            p += 1;
                        }
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn stage_radix4(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 4 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 3 * m);

                let l = V::LANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                unsafe {
                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let (v0r, v0i) = V::load_complex(sp.add(p));
                            let (v1r, v1i) = V::load_complex(sp.add(q + p));
                            let (v2r, v2i) = V::load_complex(sp.add(2 * q + p));
                            let (v3r, v3i) = V::load_complex(sp.add(3 * q + p));

                            let y = bfly4_v(v0r, v0i, v1r, v1i, v2r, v2i, v3r, v3i, inverse);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * q + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let (v0, v1, v2, v3) = (src[p], src[q + p], src[2 * q + p], src[3 * q + p]);
                            let (t0, t1, t2, t3) = (v0 + v2, v0 - v2, v1 + v3, v1 - v3);
                            let rot = if inverse {
                                Complex::new(-t3.im, t3.re)
                            } else {
                                Complex::new(t3.im, -t3.re)
                            };

                            dst[p].write(t0 + t2);
                            dst[q + p].write(t1 + rot);
                            dst[2 * q + p].write(t0 - t2);
                            dst[3 * q + p].write(t1 - rot);
                            p += 1;
                        }

                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let (v0r, v0i) = V::gather_complex::<4>(sp.add(4 * j));
                            let (x1r, x1i) = V::gather_complex::<4>(sp.add(4 * j + 1));
                            let (x2r, x2i) = V::gather_complex::<4>(sp.add(4 * j + 2));
                            let (x3r, x3i) = V::gather_complex::<4>(sp.add(4 * j + 3));

                            let (w1r, w1i) = V::load_complex(tp.add(j));
                            let (w2r, w2i) = V::load_complex(tp.add(m + j));
                            let (w3r, w3i) = V::load_complex(tp.add(2 * m + j));

                            let (v1r, v1i) = cmul_v(x1r, x1i, w1r, w1i, inverse);
                            let (v2r, v2i) = cmul_v(x2r, x2i, w2r, w2i, inverse);
                            let (v3r, v3i) = cmul_v(x3r, x3i, w3r, w3i, inverse);

                            let y = bfly4_v(v0r, v0i, v1r, v1i, v2r, v2i, v3r, v3i, inverse);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * m + j), yr, yi);
                            }
                            j += l;
                        }

                        while j < m {
                            let b = 4 * j;
                            let v0 = src[b];
                            let v1 = cmul_dir(src[b + 1], twiddles[j], inverse);
                            let v2 = cmul_dir(src[b + 2], twiddles[m + j], inverse);
                            let v3 = cmul_dir(src[b + 3], twiddles[2 * m + j], inverse);

                            let (t0, t1, t2, t3) = (v0 + v2, v0 - v2, v1 + v3, v1 - v3);
                            let rot = if inverse {
                                Complex::new(-t3.im, t3.re)
                            } else {
                                Complex::new(t3.im, -t3.re)
                            };

                            dst[j].write(t0 + t2);
                            dst[m + j].write(t1 + rot);
                            dst[2 * m + j].write(t0 - t2);
                            dst[3 * m + j].write(t1 - rot);
                            j += 1;
                        }

                        return;
                    }

                    let qm = m * q;
                    let stride = 4 * q;

                    for j in 0..m {
                        let (w1, w2, w3) = (twiddles[3 * j], twiddles[3 * j + 1], twiddles[3 * j + 2]);
                        let (w1r, w1i) = (V::splat(w1.re), V::splat(w1.im));
                        let (w2r, w2i) = (V::splat(w2.re), V::splat(w2.im));
                        let (w3r, w3i) = (V::splat(w3.re), V::splat(w3.im));

                        let sb = j * stride;
                        let d0 = j * q;
                        let mut p = 0;

                        while p + l <= q {
                            let (v0r, v0i) = V::load_complex(sp.add(sb + p));
                            let (x1r, x1i) = V::load_complex(sp.add(sb + q + p));
                            let (x2r, x2i) = V::load_complex(sp.add(sb + 2 * q + p));
                            let (x3r, x3i) = V::load_complex(sp.add(sb + 3 * q + p));

                            let (v1r, v1i) = cmul_v(x1r, x1i, w1r, w1i, inverse);
                            let (v2r, v2i) = cmul_v(x2r, x2i, w2r, w2i, inverse);
                            let (v3r, v3i) = cmul_v(x3r, x3i, w3r, w3i, inverse);

                            let y = bfly4_v(v0r, v0i, v1r, v1i, v2r, v2i, v3r, v3i, inverse);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * qm + d0 + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let v0 = src[sb + p];
                            let v1 = cmul_dir(src[sb + q + p], w1, inverse);
                            let v2 = cmul_dir(src[sb + 2 * q + p], w2, inverse);
                            let v3 = cmul_dir(src[sb + 3 * q + p], w3, inverse);

                            let (t0, t1, t2, t3) = (v0 + v2, v0 - v2, v1 + v3, v1 - v3);
                            let rot = if inverse {
                                Complex::new(-t3.im, t3.re)
                            } else {
                                Complex::new(t3.im, -t3.re)
                            };

                            dst[d0 + p].write(t0 + t2);
                            dst[qm + d0 + p].write(t1 + rot);
                            dst[2 * qm + d0 + p].write(t0 - t2);
                            dst[3 * qm + d0 + p].write(t1 - rot);
                            p += 1;
                        }
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn stage_radix5(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 5 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 4 * m);

                let l = V::LANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                let c1_s = S::from_f64(0.309_016_994_374_947_45);
                let c2_s = S::from_f64(-0.809_016_994_374_947_5);
                let s1_abs = S::from_f64(0.951_056_516_295_153_5);
                let s2_abs = S::from_f64(0.587_785_252_292_473_1);
                let (s1_s, s2_s) = if inverse { (s1_abs, s2_abs) } else { (-s1_abs, -s2_abs) };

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
                                V::load_complex(sp.add(p)),
                                V::load_complex(sp.add(q + p)),
                                V::load_complex(sp.add(2 * q + p)),
                                V::load_complex(sp.add(3 * q + p)),
                                V::load_complex(sp.add(4 * q + p)),
                            ];

                            let y = bfly5_v(v, c1, c2, s1, s2, neg_s1);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * q + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let y = portable::radix5_butterfly(
                                src[p], src[q + p], src[2 * q + p], src[3 * q + p], src[4 * q + p],
                                c1_s, c2_s, s1_s, s2_s,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * q + p].write(yt);
                            }
                            p += 1;
                        }

                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let v0 = V::gather_complex::<5>(sp.add(5 * j));
                            let mut v = [v0; 5];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let (xr, xi) = V::gather_complex::<5>(sp.add(5 * j + t));
                                let (wr, wi) = V::load_complex(tp.add((t - 1) * m + j));
                                *slot = cmul_v(xr, xi, wr, wi, inverse);
                            }

                            let y = bfly5_v(v, c1, c2, s1, s2, neg_s1);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * m + j), yr, yi);
                            }
                            j += l;
                        }

                        while j < m {
                            let b = 5 * j;
                            let y = portable::radix5_butterfly(
                                src[b],
                                cmul_dir(src[b + 1], twiddles[j], inverse),
                                cmul_dir(src[b + 2], twiddles[m + j], inverse),
                                cmul_dir(src[b + 3], twiddles[2 * m + j], inverse),
                                cmul_dir(src[b + 4], twiddles[3 * m + j], inverse),
                                c1_s, c2_s, s1_s, s2_s,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * m + j].write(yt);
                            }
                            j += 1;
                        }

                        return;
                    }

                    let qm = m * q;
                    let stride = 5 * q;

                    for j in 0..m {
                        let tb = 4 * j;
                        let ws = [twiddles[tb], twiddles[tb + 1], twiddles[tb + 2], twiddles[tb + 3]];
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
                            let v0 = V::load_complex(sp.add(sb + p));
                            let mut v = [v0; 5];
                            for t in 1..5 {
                                let (xr, xi) = V::load_complex(sp.add(sb + t * q + p));
                                v[t] = cmul_v(xr, xi, wv[t - 1].0, wv[t - 1].1, inverse);
                            }

                            let y = bfly5_v(v, c1, c2, s1, s2, neg_s1);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * qm + d0 + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let y = portable::radix5_butterfly(
                                src[sb + p],
                                cmul_dir(src[sb + q + p], ws[0], inverse),
                                cmul_dir(src[sb + 2 * q + p], ws[1], inverse),
                                cmul_dir(src[sb + 3 * q + p], ws[2], inverse),
                                cmul_dir(src[sb + 4 * q + p], ws[3], inverse),
                                c1_s, c2_s, s1_s, s2_s,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * qm + d0 + p].write(yt);
                            }
                            p += 1;
                        }
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn stage_radix7(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 7 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 6 * m);

                let l = V::LANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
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
                            let v0 = V::load_complex(sp.add(p));
                            let mut v = [v0; 7];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                *slot = V::load_complex(sp.add(t * q + p));
                            }

                            let y = bfly7_v(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * q + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let y = radix7_butterfly(
                                src[p], src[q + p], src[2 * q + p], src[3 * q + p],
                                src[4 * q + p], src[5 * q + p], src[6 * q + p],
                                c1_s, c2_s, c3_s, s1_s, s2_s, s3_s,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * q + p].write(yt);
                            }
                            p += 1;
                        }

                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let v0 = V::gather_complex::<7>(sp.add(7 * j));
                            let mut v = [v0; 7];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let (xr, xi) = V::gather_complex::<7>(sp.add(7 * j + t));
                                let (wr, wi) = V::load_complex(tp.add((t - 1) * m + j));
                                *slot = cmul_v(xr, xi, wr, wi, inverse);
                            }

                            let y = bfly7_v(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * m + j), yr, yi);
                            }
                            j += l;
                        }

                        while j < m {
                            let b = 7 * j;
                            let y = radix7_butterfly(
                                src[b],
                                cmul_dir(src[b + 1], twiddles[j], inverse),
                                cmul_dir(src[b + 2], twiddles[m + j], inverse),
                                cmul_dir(src[b + 3], twiddles[2 * m + j], inverse),
                                cmul_dir(src[b + 4], twiddles[3 * m + j], inverse),
                                cmul_dir(src[b + 5], twiddles[4 * m + j], inverse),
                                cmul_dir(src[b + 6], twiddles[5 * m + j], inverse),
                                c1_s, c2_s, c3_s, s1_s, s2_s, s3_s,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * m + j].write(yt);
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
                            twiddles[tb], twiddles[tb + 1], twiddles[tb + 2],
                            twiddles[tb + 3], twiddles[tb + 4], twiddles[tb + 5],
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
                            let v0 = V::load_complex(sp.add(sb + p));
                            let mut v = [v0; 7];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let (xr, xi) = V::load_complex(sp.add(sb + t * q + p));
                                *slot = cmul_v(xr, xi, wv[t - 1].0, wv[t - 1].1, inverse);
                            }

                            let y = bfly7_v(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * qm + d0 + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let y = radix7_butterfly(
                                src[sb + p],
                                cmul_dir(src[sb + q + p], ws[0], inverse),
                                cmul_dir(src[sb + 2 * q + p], ws[1], inverse),
                                cmul_dir(src[sb + 3 * q + p], ws[2], inverse),
                                cmul_dir(src[sb + 4 * q + p], ws[3], inverse),
                                cmul_dir(src[sb + 5 * q + p], ws[4], inverse),
                                cmul_dir(src[sb + 6 * q + p], ws[5], inverse),
                                c1_s, c2_s, c3_s, s1_s, s2_s, s3_s,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * qm + d0 + p].write(yt);
                            }
                            p += 1;
                        }
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn stage_radix8(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 8 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 7 * m);

                let l = V::LANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                let c_s = S::from_f64(core::f64::consts::FRAC_1_SQRT_2);
                let neg_c_s = -c_s;

                unsafe {
                    let (cv, neg_cv) = (V::splat(c_s), V::splat(neg_c_s));

                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let v0 = V::load_complex(sp.add(p));
                            let mut v = [v0; 8];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                *slot = V::load_complex(sp.add(t * q + p));
                            }

                            let y = bfly8_v(v, cv, neg_cv, inverse);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * q + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let y = radix8_butterfly(
                                src[p], src[q + p], src[2 * q + p], src[3 * q + p],
                                src[4 * q + p], src[5 * q + p], src[6 * q + p], src[7 * q + p],
                                c_s, neg_c_s, inverse,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * q + p].write(yt);
                            }
                            p += 1;
                        }

                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let v0 = V::gather_complex::<8>(sp.add(8 * j));
                            let mut v = [v0; 8];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let (xr, xi) = V::gather_complex::<8>(sp.add(8 * j + t));
                                let (wr, wi) = V::load_complex(tp.add((t - 1) * m + j));
                                *slot = cmul_v(xr, xi, wr, wi, inverse);
                            }

                            let y = bfly8_v(v, cv, neg_cv, inverse);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * m + j), yr, yi);
                            }
                            j += l;
                        }

                        while j < m {
                            let b = 8 * j;
                            let y = radix8_butterfly(
                                src[b],
                                cmul_dir(src[b + 1], twiddles[j], inverse),
                                cmul_dir(src[b + 2], twiddles[m + j], inverse),
                                cmul_dir(src[b + 3], twiddles[2 * m + j], inverse),
                                cmul_dir(src[b + 4], twiddles[3 * m + j], inverse),
                                cmul_dir(src[b + 5], twiddles[4 * m + j], inverse),
                                cmul_dir(src[b + 6], twiddles[5 * m + j], inverse),
                                cmul_dir(src[b + 7], twiddles[6 * m + j], inverse),
                                c_s, neg_c_s, inverse,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * m + j].write(yt);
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
                            twiddles[tb], twiddles[tb + 1], twiddles[tb + 2], twiddles[tb + 3],
                            twiddles[tb + 4], twiddles[tb + 5], twiddles[tb + 6],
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
                            let v0 = V::load_complex(sp.add(sb + p));
                            let mut v = [v0; 8];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let (xr, xi) = V::load_complex(sp.add(sb + t * q + p));
                                *slot = cmul_v(xr, xi, wv[t - 1].0, wv[t - 1].1, inverse);
                            }

                            let y = bfly8_v(v, cv, neg_cv, inverse);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * qm + d0 + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let y = radix8_butterfly(
                                src[sb + p],
                                cmul_dir(src[sb + q + p], ws[0], inverse),
                                cmul_dir(src[sb + 2 * q + p], ws[1], inverse),
                                cmul_dir(src[sb + 3 * q + p], ws[2], inverse),
                                cmul_dir(src[sb + 4 * q + p], ws[3], inverse),
                                cmul_dir(src[sb + 5 * q + p], ws[4], inverse),
                                cmul_dir(src[sb + 6 * q + p], ws[5], inverse),
                                cmul_dir(src[sb + 7 * q + p], ws[6], inverse),
                                c_s, neg_c_s, inverse,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * qm + d0 + p].write(yt);
                            }
                            p += 1;
                        }
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn stage_radix16(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 16 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 15 * m);

                let l = V::LANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                unsafe {
                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let v0 = V::load_complex(sp.add(p));
                            let mut v = [v0; 16];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                *slot = V::load_complex(sp.add(t * q + p));
                            }

                            let y = bfly16_v(v, inverse);
                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * q + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let mut v = [Complex::new(S::ZERO, S::ZERO); 16];
                            for (t, slot) in v.iter_mut().enumerate() {
                                *slot = src[t * q + p];
                            }

                            let y = radix16_butterfly(v, inverse);
                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * q + p].write(yt);
                            }
                            p += 1;
                        }

                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let v0 = V::gather_complex::<16>(sp.add(16 * j));
                            let mut v = [v0; 16];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let (xr, xi) = V::gather_complex::<16>(sp.add(16 * j + t));
                                let (wr, wi) = V::load_complex(tp.add((t - 1) * m + j));
                                *slot = cmul_v(xr, xi, wr, wi, inverse);
                            }

                            let y = bfly16_v(v, inverse);
                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * m + j), yr, yi);
                            }
                            j += l;
                        }

                        while j < m {
                            let b = 16 * j;
                            let mut v = [Complex::new(S::ZERO, S::ZERO); 16];
                            v[0] = src[b];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                *slot = cmul_dir(src[b + t], twiddles[(t - 1) * m + j], inverse);
                            }

                            let y = radix16_butterfly(v, inverse);
                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * m + j].write(yt);
                            }
                            j += 1;
                        }

                        return;
                    }

                    let qm = m * q;
                    let stride = 16 * q;

                    for j in 0..m {
                        let tb = 15 * j;
                        let sb = j * stride;
                        let d0 = j * q;
                        let mut p = 0;

                        while p + l <= q {
                            let v0 = V::load_complex(sp.add(sb + p));
                            let mut v = [v0; 16];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let w = twiddles[tb + t - 1];
                                let (xr, xi) = V::load_complex(sp.add(sb + t * q + p));
                                *slot = cmul_v(
                                    xr,
                                    xi,
                                    V::splat(w.re),
                                    V::splat(w.im),
                                    inverse,
                                );
                            }

                            let y = bfly16_v(v, inverse);
                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * qm + d0 + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let mut v = [Complex::new(S::ZERO, S::ZERO); 16];
                            v[0] = src[sb + p];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                *slot = cmul_dir(src[sb + t * q + p], twiddles[tb + t - 1], inverse);
                            }

                            let y = radix16_butterfly(v, inverse);
                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * qm + d0 + p].write(yt);
                            }
                            p += 1;
                        }
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn rfft_unpack_even_in_place(
                data: &mut [Complex<S>],
                twiddles_fwd: &[Complex<S>],
            ) {
                let half = data.len() - 1;
                assert!(twiddles_fwd.len() >= half);

                let z0 = data[0];
                data[0] = Complex::new(z0.re + z0.im, S::ZERO);
                data[half] = Complex::new(z0.re - z0.im, S::ZERO);

                let pairs = (half - 1) / 2;
                let l = V::LANES;
                let dp = data.as_mut_ptr();
                let tp = twiddles_fwd.as_ptr();
                let half_s = S::from_f64(0.5);

                unsafe {
                    let half_v = V::splat(half_s);
                    let mut k = 1usize;

                    while k + l - 1 <= pairs {
                        let mk_lo = half - (k + l - 1);
                        let (ar, ai) = V::load_complex(dp.add(k));
                        let (br, bi) = V::load_complex_rev(dp.add(mk_lo));
                        let (wr, wi) = V::load_complex(tp.add(k));

                        let er = ar.add(br).mul(half_v);
                        let ei = ai.sub(bi).mul(half_v);
                        let or = ai.add(bi).mul(half_v);
                        let oi = br.sub(ar).mul(half_v);
                        let (twr, twi) = cmul_v(or, oi, wr, wi, false);

                        V::store_complex(
                            dp.add(k).cast::<MaybeUninit<Complex<S>>>(),
                            er.add(twr),
                            ei.add(twi),
                        );
                        V::store_complex_rev(
                            dp.add(mk_lo).cast::<MaybeUninit<Complex<S>>>(),
                            er.sub(twr),
                            twi.sub(ei),
                        );
                        k += l;
                    }

                    while k <= pairs {
                        let mk = half - k;
                        let a = data[k];
                        let b = data[mk];

                        let even = Complex::new((a.re + b.re) * half_s, (a.im - b.im) * half_s);
                        let odd = Complex::new((a.im + b.im) * half_s, (b.re - a.re) * half_s);
                        let tw_odd = portable::cmul(odd, twiddles_fwd[k]);

                        data[k] = Complex::new(even.re + tw_odd.re, even.im + tw_odd.im);
                        data[mk] = Complex::new(even.re - tw_odd.re, tw_odd.im - even.im);
                        k += 1;
                    }
                }

                if half.is_multiple_of(2) {
                    let mid = half / 2;
                    let a = data[mid];
                    data[mid] = Complex::new(a.re, -a.im);
                }
            }

            #[inline]
            $(#[target_feature(enable = $feat)])?
            unsafe fn rfft_pack_even_impl<const SCALED: bool>(
                spectrum: &[Complex<S>],
                twiddles_fwd: &[Complex<S>],
                buf: &mut [MaybeUninit<Complex<S>>],
                scale: S,
            ) {
                let half = buf.len();
                assert!(spectrum.len() > half && twiddles_fwd.len() >= half);

                let dc = spectrum[0].re;
                let nyq = spectrum[half].re;

                if SCALED {
                    buf[0].write(Complex::new((dc + nyq) * scale, (dc - nyq) * scale));
                } else {
                    buf[0].write(Complex::new(dc + nyq, dc - nyq));
                }

                let pairs = (half - 1) / 2;
                let l = V::LANES;
                let sp = spectrum.as_ptr();
                let tp = twiddles_fwd.as_ptr();
                let bp = buf.as_mut_ptr();

                unsafe {
                    let sv = V::splat(scale);
                    let mut k = 1usize;

                    while k + l - 1 <= pairs {
                        let mk_lo = half - (k + l - 1);
                        let (ar, ai) = V::load_complex(sp.add(k));
                        let (br, bi) = V::load_complex_rev(sp.add(mk_lo));
                        let (wr, wi) = V::load_complex(tp.add(k));

                        let sum_r = ar.add(br);
                        let sum_i = ai.sub(bi);
                        let diff_r = ar.sub(br);
                        let diff_i = ai.add(bi);
                        let (rot_r, rot_i) = cmul_v(diff_r, diff_i, wr, wi, true);

                        let kr = sum_r.sub(rot_i);
                        let ki = sum_i.add(rot_r);
                        let mkr = sum_r.add(rot_i);
                        let mki = rot_r.sub(sum_i);

                        if SCALED {
                            V::store_complex(bp.add(k), kr.mul(sv), ki.mul(sv));
                            V::store_complex_rev(bp.add(mk_lo), mkr.mul(sv), mki.mul(sv));
                        } else {
                            V::store_complex(bp.add(k), kr, ki);
                            V::store_complex_rev(bp.add(mk_lo), mkr, mki);
                        }

                        k += l;
                    }

                    while k <= pairs {
                        let mk = half - k;
                        let a = spectrum[k];
                        let b = spectrum[mk];

                        let sum = Complex::new(a.re + b.re, a.im - b.im);
                        let diff = Complex::new(a.re - b.re, a.im + b.im);
                        let rot = portable::cmul_conj(diff, twiddles_fwd[k]);

                        if SCALED {
                            buf[k].write(Complex::new(
                                (sum.re - rot.im) * scale,
                                (sum.im + rot.re) * scale,
                            ));
                            buf[mk].write(Complex::new(
                                (sum.re + rot.im) * scale,
                                (rot.re - sum.im) * scale,
                            ));
                        } else {
                            buf[k].write(Complex::new(sum.re - rot.im, sum.im + rot.re));
                            buf[mk].write(Complex::new(sum.re + rot.im, rot.re - sum.im));
                        }

                        k += 1;
                    }
                }

                if half.is_multiple_of(2) {
                    let mid = half / 2;
                    let a = spectrum[mid];

                    if SCALED {
                        buf[mid].write(Complex::new((a.re + a.re) * scale, -(a.im + a.im) * scale));
                    } else {
                        buf[mid].write(Complex::new(a.re + a.re, -(a.im + a.im)));
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn rfft_pack_even(
                spectrum: &[Complex<S>],
                twiddles_fwd: &[Complex<S>],
                buf: &mut [MaybeUninit<Complex<S>>],
                scale: Option<S>,
            ) {
                unsafe {
                    if let Some(s) = scale {
                        rfft_pack_even_impl::<true>(spectrum, twiddles_fwd, buf, s);
                    } else {
                        rfft_pack_even_impl::<false>(spectrum, twiddles_fwd, buf, S::ONE);
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn cmul_slice_dir(
                data: &mut [Complex<S>],
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = data.len().min(twiddles.len());
                let l = V::LANES;
                let dp = data.as_mut_ptr();
                let tp = twiddles.as_ptr();

                unsafe {
                    let mut i = 0;
                    while i + l <= n {
                        let (ar, ai) = V::load_complex(dp.add(i));
                        let (wr, wi) = V::load_complex(tp.add(i));
                        let (rr, ri) = cmul_v(ar, ai, wr, wi, inverse);
                        V::store_complex(dp.add(i).cast::<MaybeUninit<Complex<S>>>(), rr, ri);
                        i += l;
                    }

                    while i < n {
                        data[i] = cmul_dir(data[i], twiddles[i], inverse);
                        i += 1;
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn dif_split_radix4(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                dst_stride: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                assert!(src.len() >= 4 * m && dst.len() >= 3 * dst_stride + m && twiddles.len() >= 3 * m);

                let l = V::LANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                unsafe {
                    let mut j = 0;

                    while j + l <= m {
                        let (v0r, v0i) = V::load_complex(sp.add(j));
                        let (v1r, v1i) = V::load_complex(sp.add(m + j));
                        let (v2r, v2i) = V::load_complex(sp.add(2 * m + j));
                        let (v3r, v3i) = V::load_complex(sp.add(3 * m + j));

                        let y = bfly4_v(v0r, v0i, v1r, v1i, v2r, v2i, v3r, v3i, inverse);

                        let (w1r, w1i) = V::load_complex(tp.add(j));
                        let (w2r, w2i) = V::load_complex(tp.add(m + j));
                        let (w3r, w3i) = V::load_complex(tp.add(2 * m + j));

                        let (z1r, z1i) = cmul_v(y[1].0, y[1].1, w1r, w1i, inverse);
                        let (z2r, z2i) = cmul_v(y[2].0, y[2].1, w2r, w2i, inverse);
                        let (z3r, z3i) = cmul_v(y[3].0, y[3].1, w3r, w3i, inverse);

                        V::store_complex(dp.add(j), y[0].0, y[0].1);
                        V::store_complex(dp.add(dst_stride + j), z1r, z1i);
                        V::store_complex(dp.add(2 * dst_stride + j), z2r, z2i);
                        V::store_complex(dp.add(3 * dst_stride + j), z3r, z3i);

                        j += l;
                    }

                    while j < m {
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

                        dst[j].write(t0 + t2);
                        dst[dst_stride + j].write(cmul_dir(t1 + rot, twiddles[j], inverse));
                        dst[2 * dst_stride + j].write(cmul_dir(t0 - t2, twiddles[m + j], inverse));
                        dst[3 * dst_stride + j]
                            .write(cmul_dir(t1 - rot, twiddles[2 * m + j], inverse));

                        j += 1;
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn dif_split_radix8(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                dst_stride: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                assert!(src.len() >= 8 * m && dst.len() >= 7 * dst_stride + m && twiddles.len() >= 7 * m);

                let c_s = S::from_f64(core::f64::consts::FRAC_1_SQRT_2);
                let neg_c_s = -c_s;
                let l = V::LANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                unsafe {
                    let cv = V::splat(c_s);
                    let neg_cv = V::splat(neg_c_s);
                    let mut j = 0;

                    while j + l <= m {
                        let v = [
                            V::load_complex(sp.add(j)),
                            V::load_complex(sp.add(m + j)),
                            V::load_complex(sp.add(2 * m + j)),
                            V::load_complex(sp.add(3 * m + j)),
                            V::load_complex(sp.add(4 * m + j)),
                            V::load_complex(sp.add(5 * m + j)),
                            V::load_complex(sp.add(6 * m + j)),
                            V::load_complex(sp.add(7 * m + j)),
                        ];

                        let y = bfly8_v(v, cv, neg_cv, inverse);

                        V::store_complex(dp.add(j), y[0].0, y[0].1);

                        for p in 1..8usize {
                            let (wr, wi) = V::load_complex(tp.add((p - 1) * m + j));
                            let (zr, zi) = cmul_v(y[p].0, y[p].1, wr, wi, inverse);
                            V::store_complex(dp.add(p * dst_stride + j), zr, zi);
                        }

                        j += l;
                    }

                    while j < m {
                        let y = radix8_butterfly(
                            src[j],
                            src[m + j],
                            src[2 * m + j],
                            src[3 * m + j],
                            src[4 * m + j],
                            src[5 * m + j],
                            src[6 * m + j],
                            src[7 * m + j],
                            c_s,
                            neg_c_s,
                            inverse,
                        );

                        dst[j].write(y[0]);

                        for p in 1..8usize {
                            dst[p * dst_stride + j]
                                .write(cmul_dir(y[p], twiddles[(p - 1) * m + j], inverse));
                        }

                        j += 1;
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn scale_slice(data: &mut [Complex<S>], scale: S) {
                let n = data.len();
                let l = V::LANES;
                let dp = data.as_mut_ptr();

                unsafe {
                    let sv = V::splat(scale);
                    let mut i = 0;

                    while i + l <= n {
                        let (ar, ai) = V::load_complex(dp.add(i));
                        V::store_complex(
                            dp.add(i).cast::<MaybeUninit<Complex<S>>>(),
                            ar.mul(sv),
                            ai.mul(sv),
                        );
                        i += l;
                    }

                    while i < n {
                        data[i] = Complex::new(data[i].re * scale, data[i].im * scale);
                        i += 1;
                    }
                }
            }

            // ---- Zero-Global-Transpose 2-Pass Vertical SIMD Four-Step (`n1, n2 in {16, 32, 64, 128}`) ----

            macro_rules! vfft_fused {
                (16, $_tw:expr, $inverse:expr, |$li:ident| $load:expr, |$sk:ident, $sv:ident| $store:expr) => {{
                    let c8 = V::splat(S::from_f64(0.923_879_532_511_286_7));
                    let s8 = V::splat(S::from_f64(0.382_683_432_365_089_8));
                    let sq = V::splat(S::from_f64(core::f64::consts::FRAC_1_SQRT_2));

                    let (w1i, w2i, w3i, w6i, w9i) = if $inverse {
                        (s8, sq, c8, sq, s8.neg())
                    } else {
                        (s8.neg(), sq.neg(), c8.neg(), sq.neg(), s8)
                    };
                    let neg_sq = sq.neg();
                    let neg_c8 = c8.neg();

                    let c0 = {
                        let v0 = { let $li = 0usize; $load };
                        let v4 = { let $li = 4usize; $load };
                        let v8 = { let $li = 8usize; $load };
                        let v12 = { let $li = 12usize; $load };
                        bfly4_v(v0.0, v0.1, v4.0, v4.1, v8.0, v8.1, v12.0, v12.1, $inverse)
                    };
                    let c1 = {
                        let v1 = { let $li = 1usize; $load };
                        let v5 = { let $li = 5usize; $load };
                        let v9 = { let $li = 9usize; $load };
                        let v13 = { let $li = 13usize; $load };
                        bfly4_v(v1.0, v1.1, v5.0, v5.1, v9.0, v9.1, v13.0, v13.1, $inverse)
                    };
                    let c2 = {
                        let v2 = { let $li = 2usize; $load };
                        let v6 = { let $li = 6usize; $load };
                        let v10 = { let $li = 10usize; $load };
                        let v14 = { let $li = 14usize; $load };
                        bfly4_v(v2.0, v2.1, v6.0, v6.1, v10.0, v10.1, v14.0, v14.1, $inverse)
                    };
                    let c3 = {
                        let v3 = { let $li = 3usize; $load };
                        let v7 = { let $li = 7usize; $load };
                        let v11 = { let $li = 11usize; $load };
                        let v15 = { let $li = 15usize; $load };
                        bfly4_v(v3.0, v3.1, v7.0, v7.1, v11.0, v11.1, v15.0, v15.1, $inverse)
                    };

                    let r0 = bfly4_v(
                        c0[0].0, c0[0].1, c1[0].0, c1[0].1, c2[0].0, c2[0].1, c3[0].0, c3[0].1,
                        $inverse,
                    );
                    { let ($sk, $sv) = (0usize, r0[0]); $store }
                    { let ($sk, $sv) = (4usize, r0[1]); $store }
                    { let ($sk, $sv) = (8usize, r0[2]); $store }
                    { let ($sk, $sv) = (12usize, r0[3]); $store }

                    let m11 = cmul_v(c1[1].0, c1[1].1, c8, w1i, false);
                    let m21 = cmul_v(c2[1].0, c2[1].1, sq, w2i, false);
                    let m31 = cmul_v(c3[1].0, c3[1].1, s8, w3i, false);
                    let r1 = bfly4_v(
                        c0[1].0, c0[1].1, m11.0, m11.1, m21.0, m21.1, m31.0, m31.1, $inverse,
                    );
                    { let ($sk, $sv) = (1usize, r1[0]); $store }
                    { let ($sk, $sv) = (5usize, r1[1]); $store }
                    { let ($sk, $sv) = (9usize, r1[2]); $store }
                    { let ($sk, $sv) = (13usize, r1[3]); $store }

                    let m12 = cmul_v(c1[2].0, c1[2].1, sq, w2i, false);
                    let m22 = if $inverse {
                        (c2[2].1.neg(), c2[2].0)
                    } else {
                        (c2[2].1, c2[2].0.neg())
                    };
                    let m32 = cmul_v(c3[2].0, c3[2].1, neg_sq, w6i, false);
                    let r2 = bfly4_v(
                        c0[2].0, c0[2].1, m12.0, m12.1, m22.0, m22.1, m32.0, m32.1, $inverse,
                    );
                    { let ($sk, $sv) = (2usize, r2[0]); $store }
                    { let ($sk, $sv) = (6usize, r2[1]); $store }
                    { let ($sk, $sv) = (10usize, r2[2]); $store }
                    { let ($sk, $sv) = (14usize, r2[3]); $store }

                    let m13 = cmul_v(c1[3].0, c1[3].1, s8, w3i, false);
                    let m23 = cmul_v(c2[3].0, c2[3].1, neg_sq, w6i, false);
                    let m33 = cmul_v(c3[3].0, c3[3].1, neg_c8, w9i, false);
                    let r3 = bfly4_v(
                        c0[3].0, c0[3].1, m13.0, m13.1, m23.0, m23.1, m33.0, m33.1, $inverse,
                    );
                    { let ($sk, $sv) = (3usize, r3[0]); $store }
                    { let ($sk, $sv) = (7usize, r3[1]); $store }
                    { let ($sk, $sv) = (11usize, r3[2]); $store }
                    { let ($sk, $sv) = (15usize, r3[3]); $store }
                }};

                (32, $tw:expr, $inverse:expr, |$li:ident| $load:expr, |$sk:ident, $sv:ident| $store:expr) => {{
                    let mut tmp: [MaybeUninit<(V, V)>; 32] = [const { MaybeUninit::uninit() }; 32];
                    let twp = $tw.as_ptr();

                    for c_sub in 0..8usize {
                        let v0 = { let $li = c_sub; $load };
                        let v1 = { let $li = 8 + c_sub; $load };
                        let v2 = { let $li = 16 + c_sub; $load };
                        let v3 = { let $li = 24 + c_sub; $load };

                        let y = bfly4_v(v0.0, v0.1, v1.0, v1.1, v2.0, v2.1, v3.0, v3.1, $inverse);

                        tmp[c_sub].write(y[0]);
                        if c_sub == 0 {
                            tmp[8].write(y[1]);
                            tmp[16].write(y[2]);
                            tmp[24].write(y[3]);
                        } else {
                            let w1 = *twp.add(c_sub);
                            let w2 = *twp.add(8 + c_sub);
                            let w3 = *twp.add(16 + c_sub);
                            tmp[8 + c_sub].write(cmul_v(
                                y[1].0, y[1].1, V::splat(w1.re), V::splat(w1.im), $inverse,
                            ));
                            tmp[16 + c_sub].write(cmul_v(
                                y[2].0, y[2].1, V::splat(w2.re), V::splat(w2.im), $inverse,
                            ));
                            tmp[24 + c_sub].write(cmul_v(
                                y[3].0, y[3].1, V::splat(w3.re), V::splat(w3.im), $inverse,
                            ));
                        }
                    }

                    let cv = V::splat(S::from_f64(core::f64::consts::FRAC_1_SQRT_2));
                    let neg_cv = cv.neg();

                    for r_sub in 0..4usize {
                        let base = 8 * r_sub;
                        let out = bfly8_v(
                            [
                                tmp[base].assume_init(),
                                tmp[base + 1].assume_init(),
                                tmp[base + 2].assume_init(),
                                tmp[base + 3].assume_init(),
                                tmp[base + 4].assume_init(),
                                tmp[base + 5].assume_init(),
                                tmp[base + 6].assume_init(),
                                tmp[base + 7].assume_init(),
                            ],
                            cv,
                            neg_cv,
                            $inverse,
                        );

                        for (k2, &val) in out.iter().enumerate() {
                            let $sk = r_sub + 4 * k2;
                            let $sv = val;
                            $store
                        }
                    }
                }};

                (64, $tw:expr, $inverse:expr, |$li:ident| $load:expr, |$sk:ident, $sv:ident| $store:expr) => {{
                    let cv = V::splat(S::from_f64(core::f64::consts::FRAC_1_SQRT_2));
                    let neg_cv = cv.neg();
                    let mut tmp: [MaybeUninit<(V, V)>; 64] = [const { MaybeUninit::uninit() }; 64];
                    let twp = $tw.as_ptr();

                    for c_sub in 0..8usize {
                        let y = bfly8_v(
                            [
                                { let $li = c_sub; $load },
                                { let $li = 8 + c_sub; $load },
                                { let $li = 16 + c_sub; $load },
                                { let $li = 24 + c_sub; $load },
                                { let $li = 32 + c_sub; $load },
                                { let $li = 40 + c_sub; $load },
                                { let $li = 48 + c_sub; $load },
                                { let $li = 56 + c_sub; $load },
                            ],
                            cv,
                            neg_cv,
                            $inverse,
                        );

                        tmp[c_sub].write(y[0]);
                        if c_sub == 0 {
                            for (r_sub, &yr) in y.iter().enumerate().skip(1) {
                                tmp[8 * r_sub].write(yr);
                            }
                        } else {
                            for (r_sub, &yr) in y.iter().enumerate().skip(1) {
                                let w = *twp.add((r_sub - 1) * 8 + c_sub);
                                tmp[8 * r_sub + c_sub].write(cmul_v(
                                    yr.0, yr.1, V::splat(w.re), V::splat(w.im), $inverse,
                                ));
                            }
                        }
                    }

                    for r_sub in 0..8usize {
                        let base = 8 * r_sub;
                        let out = bfly8_v(
                            [
                                tmp[base].assume_init(),
                                tmp[base + 1].assume_init(),
                                tmp[base + 2].assume_init(),
                                tmp[base + 3].assume_init(),
                                tmp[base + 4].assume_init(),
                                tmp[base + 5].assume_init(),
                                tmp[base + 6].assume_init(),
                                tmp[base + 7].assume_init(),
                            ],
                            cv,
                            neg_cv,
                            $inverse,
                        );

                        for (k2, &val) in out.iter().enumerate() {
                            let $sk = r_sub + 8 * k2;
                            let $sv = val;
                            $store
                        }
                    }
                }};

                (128, $tw:expr, $inverse:expr, |$li:ident| $load:expr, |$sk:ident, $sv:ident| $store:expr) => {{
                    let cv = V::splat(S::from_f64(core::f64::consts::FRAC_1_SQRT_2));
                    let neg_cv = cv.neg();
                    let mut tmp: [MaybeUninit<(V, V)>; 128] =
                        [const { MaybeUninit::uninit() }; 128];
                    let twp = $tw.as_ptr();

                    for c_sub in 0..16usize {
                        let y = bfly8_v(
                            [
                                { let $li = c_sub; $load },
                                { let $li = 16 + c_sub; $load },
                                { let $li = 32 + c_sub; $load },
                                { let $li = 48 + c_sub; $load },
                                { let $li = 64 + c_sub; $load },
                                { let $li = 80 + c_sub; $load },
                                { let $li = 96 + c_sub; $load },
                                { let $li = 112 + c_sub; $load },
                            ],
                            cv,
                            neg_cv,
                            $inverse,
                        );

                        tmp[c_sub].write(y[0]);
                        if c_sub == 0 {
                            for (r_sub, &yr) in y.iter().enumerate().skip(1) {
                                tmp[16 * r_sub].write(yr);
                            }
                        } else {
                            for (r_sub, &yr) in y.iter().enumerate().skip(1) {
                                let w = *twp.add((r_sub - 1) * 16 + c_sub);
                                tmp[16 * r_sub + c_sub].write(cmul_v(
                                    yr.0, yr.1, V::splat(w.re), V::splat(w.im), $inverse,
                                ));
                            }
                        }
                    }

                    for r_sub in 0..8usize {
                        let row_base = 16 * r_sub;
                        vfft_fused!(
                            16,
                            $tw,
                            $inverse,
                            |i16| tmp[row_base + i16].assume_init(),
                            |k16, v16| {
                                let $sk = r_sub + 8 * k16;
                                let $sv = v16;
                                $store
                            }
                        );
                    }
                }};
            }

            macro_rules! define_vertical_pair {
                ($aos_fn:ident, $split_fn:ident, $n1:tt, $n2:tt) => {
                    #[allow(clippy::too_many_arguments)]
                    $(#[target_feature(enable = $feat)])?
                    unsafe fn $aos_fn<const INVERSE: bool>(
                        input: *const Complex<S>,
                        output: *mut Complex<S>,
                        scr_re: &mut [MaybeUninit<S>],
                        scr_im: &mut [MaybeUninit<S>],
                        s_stride: usize,
                        tw1: &[Complex<S>],
                        tw2: &[Complex<S>],
                        tw_inter_re: &[S],
                        tw_inter_im: &[S],
                        scale: Option<S>,
                    ) {
                        const N1: usize = $n1;
                        const N2: usize = $n2;
                        let _ = (tw1, tw2);
                        let l = V::LANES;

                        let sr_mut = scr_re.as_mut_ptr();
                        let si_mut = scr_im.as_mut_ptr();
                        let tpr = tw_inter_re.as_ptr();
                        let tpi = tw_inter_im.as_ptr();

                        unsafe {
                            let mut c = 0usize;
                            while c < N2 {
                                vfft_fused!(
                                    $n1,
                                    tw1,
                                    INVERSE,
                                    |i1| V::load_complex(input.add(i1 * N2 + c)),
                                    |k1, val| {
                                        if k1 == 0 {
                                            V::store_real(sr_mut.add(c), val.0);
                                            V::store_real(si_mut.add(c), val.1);
                                        } else {
                                            let off = k1 * N2 + c;
                                            let wr = V::load_real(tpr.add(off));
                                            let wi = V::load_real(tpi.add(off));
                                            let (zr, zi) = cmul_v(val.0, val.1, wr, wi, INVERSE);
                                            V::store_real(sr_mut.add(k1 * s_stride + c), zr);
                                            V::store_real(si_mut.add(k1 * s_stride + c), zi);
                                        }
                                    }
                                );

                                c += l;
                            }

                            let sr = sr_mut.cast::<S>() as *const S;
                            let si = si_mut.cast::<S>() as *const S;
                            let out_u = output.cast::<MaybeUninit<Complex<S>>>();
                            let zero_v = V::splat(S::ZERO);
                            let mut br = [zero_v; 16];
                            let mut bi = [zero_v; 16];
                            let mut row_buf: [MaybeUninit<(V, V)>; N2] =
                                [const { MaybeUninit::uninit() }; N2];

                            if let Some(sc) = scale {
                                let sv = V::splat(sc);
                                let mut r = 0usize;
                                while r < N1 {
                                    let row_base = r * s_stride;
                                    let mut i2 = 0usize;

                                    while i2 < N2 {
                                        V::load_transposed_real_block(
                                            sr.add(row_base + i2),
                                            s_stride,
                                            &mut br[..l],
                                        );
                                        V::load_transposed_real_block(
                                            si.add(row_base + i2),
                                            s_stride,
                                            &mut bi[..l],
                                        );

                                        for k in 0..l {
                                            row_buf[i2 + k].write((br[k], bi[k]));
                                        }
                                        i2 += l;
                                    }

                                    vfft_fused!(
                                        $n2,
                                        tw2,
                                        INVERSE,
                                        |idx| row_buf[idx].assume_init(),
                                        |k2, val| {
                                            V::store_complex(
                                                out_u.add(k2 * N1 + r),
                                                val.0.mul(sv),
                                                val.1.mul(sv),
                                            );
                                        }
                                    );

                                    r += l;
                                }
                            } else {
                                let mut r = 0usize;
                                while r < N1 {
                                    let row_base = r * s_stride;
                                    let mut i2 = 0usize;

                                    while i2 < N2 {
                                        V::load_transposed_real_block(
                                            sr.add(row_base + i2),
                                            s_stride,
                                            &mut br[..l],
                                        );
                                        V::load_transposed_real_block(
                                            si.add(row_base + i2),
                                            s_stride,
                                            &mut bi[..l],
                                        );

                                        for k in 0..l {
                                            row_buf[i2 + k].write((br[k], bi[k]));
                                        }
                                        i2 += l;
                                    }

                                    vfft_fused!(
                                        $n2,
                                        tw2,
                                        INVERSE,
                                        |idx| row_buf[idx].assume_init(),
                                        |k2, val| {
                                            V::store_complex(out_u.add(k2 * N1 + r), val.0, val.1);
                                        }
                                    );

                                    r += l;
                                }
                            }
                        }
                    }

                    #[allow(clippy::too_many_arguments)]
                    $(#[target_feature(enable = $feat)])?
                    unsafe fn $split_fn<const INVERSE: bool>(
                        re: &mut [S],
                        im: &mut [S],
                        scr_re: &mut [MaybeUninit<S>],
                        scr_im: &mut [MaybeUninit<S>],
                        s_stride: usize,
                        tw1: &[Complex<S>],
                        tw2: &[Complex<S>],
                        tw_inter_re: &[S],
                        tw_inter_im: &[S],
                        scale: Option<S>,
                    ) {
                        const N1: usize = $n1;
                        const N2: usize = $n2;
                        let _ = (tw1, tw2);
                        let l = V::LANES;

                        let rp = re.as_ptr();
                        let ip = im.as_ptr();
                        let sr_mut = scr_re.as_mut_ptr();
                        let si_mut = scr_im.as_mut_ptr();
                        let tpr = tw_inter_re.as_ptr();
                        let tpi = tw_inter_im.as_ptr();

                        unsafe {
                            let mut c = 0usize;
                            while c < N2 {
                                vfft_fused!(
                                    $n1,
                                    tw1,
                                    INVERSE,
                                    |i1| {
                                        let off = i1 * N2 + c;
                                        (V::load_real(rp.add(off)), V::load_real(ip.add(off)))
                                    },
                                    |k1, val| {
                                        if k1 == 0 {
                                            V::store_real(sr_mut.add(c), val.0);
                                            V::store_real(si_mut.add(c), val.1);
                                        } else {
                                            let off = k1 * N2 + c;
                                            let wr = V::load_real(tpr.add(off));
                                            let wi = V::load_real(tpi.add(off));
                                            let (zr, zi) = cmul_v(val.0, val.1, wr, wi, INVERSE);
                                            V::store_real(sr_mut.add(k1 * s_stride + c), zr);
                                            V::store_real(si_mut.add(k1 * s_stride + c), zi);
                                        }
                                    }
                                );

                                c += l;
                            }

                            let sr = sr_mut.cast::<S>() as *const S;
                            let si = si_mut.cast::<S>() as *const S;
                            let dr = re.as_mut_ptr().cast::<MaybeUninit<S>>();
                            let di = im.as_mut_ptr().cast::<MaybeUninit<S>>();
                            let zero_v = V::splat(S::ZERO);
                            let mut br = [zero_v; 16];
                            let mut bi = [zero_v; 16];
                            let mut row_buf: [MaybeUninit<(V, V)>; N2] =
                                [const { MaybeUninit::uninit() }; N2];

                            if let Some(sc) = scale {
                                let sv = V::splat(sc);
                                let mut r = 0usize;
                                while r < N1 {
                                    let row_base = r * s_stride;
                                    let mut i2 = 0usize;

                                    while i2 < N2 {
                                        V::load_transposed_real_block(
                                            sr.add(row_base + i2),
                                            s_stride,
                                            &mut br[..l],
                                        );
                                        V::load_transposed_real_block(
                                            si.add(row_base + i2),
                                            s_stride,
                                            &mut bi[..l],
                                        );

                                        for k in 0..l {
                                            row_buf[i2 + k].write((br[k], bi[k]));
                                        }
                                        i2 += l;
                                    }

                                    vfft_fused!(
                                        $n2,
                                        tw2,
                                        INVERSE,
                                        |idx| row_buf[idx].assume_init(),
                                        |k2, val| {
                                            let off = k2 * N1 + r;
                                            V::store_real(dr.add(off), val.0.mul(sv));
                                            V::store_real(di.add(off), val.1.mul(sv));
                                        }
                                    );

                                    r += l;
                                }
                            } else {
                                let mut r = 0usize;
                                while r < N1 {
                                    let row_base = r * s_stride;
                                    let mut i2 = 0usize;

                                    while i2 < N2 {
                                        V::load_transposed_real_block(
                                            sr.add(row_base + i2),
                                            s_stride,
                                            &mut br[..l],
                                        );
                                        V::load_transposed_real_block(
                                            si.add(row_base + i2),
                                            s_stride,
                                            &mut bi[..l],
                                        );

                                        for k in 0..l {
                                            row_buf[i2 + k].write((br[k], bi[k]));
                                        }
                                        i2 += l;
                                    }

                                    vfft_fused!(
                                        $n2,
                                        tw2,
                                        INVERSE,
                                        |idx| row_buf[idx].assume_init(),
                                        |k2, val| {
                                            let off = k2 * N1 + r;
                                            V::store_real(dr.add(off), val.0);
                                            V::store_real(di.add(off), val.1);
                                        }
                                    );

                                    r += l;
                                }
                            }
                        }
                    }
                };
            }

            define_vertical_pair!(v4s_aos_16x16, v4s_split_16x16, 16, 16);
            define_vertical_pair!(v4s_aos_16x32, v4s_split_16x32, 16, 32);
            define_vertical_pair!(v4s_aos_32x32, v4s_split_32x32, 32, 32);
            define_vertical_pair!(v4s_aos_32x64, v4s_split_32x64, 32, 64);
            define_vertical_pair!(v4s_aos_64x64, v4s_split_64x64, 64, 64);
            define_vertical_pair!(v4s_aos_64x128, v4s_split_64x128, 64, 128);

            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn vertical_four_step_aos(
                input: *const Complex<S>,
                output: *mut Complex<S>,
                scr_re: &mut [MaybeUninit<S>],
                scr_im: &mut [MaybeUninit<S>],
                n1: usize,
                n2: usize,
                s_stride: usize,
                tw1: &[Complex<S>],
                tw2: &[Complex<S>],
                tw_inter_re: &[S],
                tw_inter_im: &[S],
                inverse: bool,
                scale: Option<S>,
            ) {
                debug_assert!(scr_re.len() >= n1 * s_stride && scr_im.len() >= n1 * s_stride);
                debug_assert!(tw_inter_re.len() >= n1 * n2 && tw_inter_im.len() >= n1 * n2);

                unsafe {
                    if inverse {
                        match (n1, n2) {
                            (16, 16) => v4s_aos_16x16::<true>(
                                input, output, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (16, 32) => v4s_aos_16x32::<true>(
                                input, output, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (32, 32) => v4s_aos_32x32::<true>(
                                input, output, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (32, 64) => v4s_aos_32x64::<true>(
                                input, output, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (64, 64) => v4s_aos_64x64::<true>(
                                input, output, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (64, 128) => v4s_aos_64x128::<true>(
                                input, output, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            _ => unreachable!(),
                        }
                    } else {
                        match (n1, n2) {
                            (16, 16) => v4s_aos_16x16::<false>(
                                input, output, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (16, 32) => v4s_aos_16x32::<false>(
                                input, output, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (32, 32) => v4s_aos_32x32::<false>(
                                input, output, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (32, 64) => v4s_aos_32x64::<false>(
                                input, output, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (64, 64) => v4s_aos_64x64::<false>(
                                input, output, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (64, 128) => v4s_aos_64x128::<false>(
                                input, output, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            _ => unreachable!(),
                        }
                    }
                }
            }

            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn vertical_four_step_split(
                re: &mut [S],
                im: &mut [S],
                scr_re: &mut [MaybeUninit<S>],
                scr_im: &mut [MaybeUninit<S>],
                n1: usize,
                n2: usize,
                s_stride: usize,
                tw1: &[Complex<S>],
                tw2: &[Complex<S>],
                tw_inter_re: &[S],
                tw_inter_im: &[S],
                inverse: bool,
                scale: Option<S>,
            ) {
                debug_assert!(re.len() >= n1 * n2 && im.len() >= n1 * n2);
                debug_assert!(scr_re.len() >= n1 * s_stride && scr_im.len() >= n1 * s_stride);
                debug_assert!(tw_inter_re.len() >= n1 * n2 && tw_inter_im.len() >= n1 * n2);

                unsafe {
                    if inverse {
                        match (n1, n2) {
                            (16, 16) => v4s_split_16x16::<true>(
                                re, im, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (16, 32) => v4s_split_16x32::<true>(
                                re, im, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (32, 32) => v4s_split_32x32::<true>(
                                re, im, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (32, 64) => v4s_split_32x64::<true>(
                                re, im, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (64, 64) => v4s_split_64x64::<true>(
                                re, im, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (64, 128) => v4s_split_64x128::<true>(
                                re, im, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            _ => unreachable!(),
                        }
                    } else {
                        match (n1, n2) {
                            (16, 16) => v4s_split_16x16::<false>(
                                re, im, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (16, 32) => v4s_split_16x32::<false>(
                                re, im, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (32, 32) => v4s_split_32x32::<false>(
                                re, im, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (32, 64) => v4s_split_32x64::<false>(
                                re, im, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (64, 64) => v4s_split_64x64::<false>(
                                re, im, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            (64, 128) => v4s_split_64x128::<false>(
                                re, im, scr_re, scr_im, s_stride, tw1, tw2, tw_inter_re,
                                tw_inter_im, scale,
                            ),
                            _ => unreachable!(),
                        }
                    }
                }
            }

            #[inline]
            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn eval_es_weights(
                s0: S,
                inv_half_w: S,
                beta: S,
                w: usize,
                out: &mut [S; 24],
            ) {
                debug_assert!(w <= 24);

                let lanes = V::LANES;
                let offsets: [S; 16] = [
                    0.0 as S, 1.0 as S, 2.0 as S, 3.0 as S,
                    4.0 as S, 5.0 as S, 6.0 as S, 7.0 as S,
                    8.0 as S, 9.0 as S, 10.0 as S, 11.0 as S,
                    12.0 as S, 13.0 as S, 14.0 as S, 15.0 as S,
                ];

                unsafe {
                    let s0_v = V::splat(s0);
                    let inv_hw_v = V::splat(inv_half_w);
                    let beta_v = V::splat(beta);
                    let mut m_v = V::load_real(offsets.as_ptr());
                    let step_v = V::splat(lanes as S);

                    let out_ptr = out.as_mut_ptr().cast::<MaybeUninit<S>>();
                    let mut m = 0usize;

                    while m < w {
                        let z = s0_v.add(m_v).mul(inv_hw_v);
                        let wv = V::es_kernel_vec(z, beta_v);

                        if m + lanes <= out.len() {
                            V::store_real(out_ptr.add(m), wv);
                        } else {
                            let mut tail = [MaybeUninit::<S>::uninit(); 16];
                            V::store_real(tail.as_mut_ptr(), wv);
                            let rem = w - m;
                            for k in 0..rem {
                                *out.get_unchecked_mut(m + k) = tail[k].assume_init();
                            }
                        }

                        m += lanes;
                        m_v = m_v.add(step_v);
                    }
                }
            }

            #[inline]
            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn eval_es_poly_weights(
                x_loc: S,
                coeffs: &[S],
                degree: usize,
                stride: usize,
                w: usize,
                out: &mut [S; 24],
            ) {
                debug_assert!(w <= 24);
                debug_assert!(stride >= w.next_multiple_of(V::LANES));
                debug_assert!(coeffs.len() >= (degree + 1) * stride);

                let lanes = V::LANES;
                let cp = coeffs.as_ptr();
                let out_ptr = out.as_mut_ptr().cast::<MaybeUninit<S>>();

                unsafe {
                    let xv = V::splat(x_loc);
                    let mut m = 0usize;

                    // 4-way parallel Horner chains saturate multi-pipe FMA units (e.g. 4x f64x2 = 8 taps
                    // or 4x f32x4 = 16 taps in a single latency chain).
                    while m + 3 * lanes < w && m + 4 * lanes <= out.len() {
                        let top = degree * stride + m;
                        let mut a0 = V::load_real(cp.add(top));
                        let mut a1 = V::load_real(cp.add(top + lanes));
                        let mut a2 = V::load_real(cp.add(top + 2 * lanes));
                        let mut a3 = V::load_real(cp.add(top + 3 * lanes));

                        let mut d = degree;
                        while d > 0 {
                            d -= 1;
                            let base = d * stride + m;
                            a0 = xv.fmadd(a0, V::load_real(cp.add(base)));
                            a1 = xv.fmadd(a1, V::load_real(cp.add(base + lanes)));
                            a2 = xv.fmadd(a2, V::load_real(cp.add(base + 2 * lanes)));
                            a3 = xv.fmadd(a3, V::load_real(cp.add(base + 3 * lanes)));
                        }

                        V::store_real(out_ptr.add(m), a0);
                        V::store_real(out_ptr.add(m + lanes), a1);
                        V::store_real(out_ptr.add(m + 2 * lanes), a2);
                        V::store_real(out_ptr.add(m + 3 * lanes), a3);

                        m += 4 * lanes;
                    }

                    // 2-way parallel Horner chains for remaining 2*lanes taps.
                    while m + lanes < w && m + 2 * lanes <= out.len() {
                        let top = degree * stride + m;
                        let mut a0 = V::load_real(cp.add(top));
                        let mut a1 = V::load_real(cp.add(top + lanes));

                        let mut d = degree;
                        while d > 0 {
                            d -= 1;
                            let base = d * stride + m;
                            a0 = xv.fmadd(a0, V::load_real(cp.add(base)));
                            a1 = xv.fmadd(a1, V::load_real(cp.add(base + lanes)));
                        }

                        V::store_real(out_ptr.add(m), a0);
                        V::store_real(out_ptr.add(m + lanes), a1);

                        m += 2 * lanes;
                    }

                    while m < w {
                        let mut a0 = V::load_real(cp.add(degree * stride + m));
                        let mut d = degree;
                        while d > 0 {
                            d -= 1;
                            a0 = xv.fmadd(a0, V::load_real(cp.add(d * stride + m)));
                        }

                        if m + lanes <= out.len() {
                            V::store_real(out_ptr.add(m), a0);
                        } else {
                            let mut tail = [MaybeUninit::<S>::uninit(); 16];
                            V::store_real(tail.as_mut_ptr(), a0);
                            let rem = w - m;
                            for k in 0..rem {
                                *out.get_unchecked_mut(m + k) = tail[k].assume_init();
                            }
                        }

                        m += lanes;
                    }
                }
            }

            #[inline]
            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn spread_complex_row(
                dst: &mut [Complex<S>],
                c: Complex<S>,
                weights: &[S],
            ) {
                let n = weights.len();
                debug_assert_eq!(dst.len(), n);

                let lanes = V::LANES;
                let dst_ptr = dst.as_mut_ptr();
                let w_ptr = weights.as_ptr();

                unsafe {
                    let cre = V::splat(c.re);
                    let cim = V::splat(c.im);

                    let mut i = 0usize;
                    while i + lanes <= n {
                        let wv = V::load_real(w_ptr.add(i));
                        let (gre, gim) = V::load_complex(dst_ptr.add(i));
                        let nre = wv.fmadd(cre, gre);
                        let nim = wv.fmadd(cim, gim);
                        V::store_complex(
                            dst_ptr.add(i).cast::<MaybeUninit<Complex<S>>>(),
                            nre,
                            nim,
                        );
                        i += lanes;
                    }

                    while i < n {
                        let w = *w_ptr.add(i);
                        let slot = &mut *dst_ptr.add(i);
                        slot.re += c.re * w;
                        slot.im += c.im * w;
                        i += 1;
                    }
                }
            }

            #[inline]
            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn interp_complex_row(
                src: &[Complex<S>],
                weights: &[S],
            ) -> Complex<S> {
                let n = weights.len();
                debug_assert_eq!(src.len(), n);

                let lanes = V::LANES;
                let src_ptr = src.as_ptr();
                let w_ptr = weights.as_ptr();

                unsafe {
                    let mut acc_re = V::splat(0.0 as S);
                    let mut acc_im = V::splat(0.0 as S);

                    let mut i = 0usize;
                    while i + lanes <= n {
                        let wv = V::load_real(w_ptr.add(i));
                        let (sre, sim) = V::load_complex(src_ptr.add(i));
                        acc_re = wv.fmadd(sre, acc_re);
                        acc_im = wv.fmadd(sim, acc_im);
                        i += lanes;
                    }

                    let mut re = acc_re.hsum();
                    let mut im = acc_im.hsum();

                    while i < n {
                        let w = *w_ptr.add(i);
                        let val = *src_ptr.add(i);
                        re += val.re * w;
                        im += val.im * w;
                        i += 1;
                    }

                    Complex::new(re, im)
                }
            }
        }
    };
}
