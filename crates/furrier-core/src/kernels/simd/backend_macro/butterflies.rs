//! SIMD complex multiply and radix-(3, 4, 5, 7, 8, 16) butterfly macro definitions.

macro_rules! define_simd_butterflies {
    ($(#[target_feature(enable = $feat:literal)])?) => {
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
    };
}
