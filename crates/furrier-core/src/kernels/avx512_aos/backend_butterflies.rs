//! AVX-512F interleaved-complex multiply and radix-(3, 4, 5, 7, 8, 16) butterfly macro helpers.

macro_rules! define_avx512_aos_butterflies {
    () => {
        /// Bit-identical interleaved complex multiply `a * w` (forward) or `a * conj(w)` (inverse).
        #[inline]
        #[target_feature(enable = "avx512f")]
        pub(super) unsafe fn cmul_c(a: V, w: V, inverse: bool) -> V {
            // SAFETY: `avx512f` is enabled on this function.
            unsafe {
                if inverse {
                    // Even: fma(ar, wr, +(ai * wi)), Odd: fma(ai, wr, -(ar * wi))
                    a.fmsubadd(w.dup_re(), a.swap_re_im().mul(w.dup_im()))
                } else {
                    // Even: fma(ar, wr, -(ai * wi)), Odd: fma(ar, wi, +(ai * wr))
                    a.dup_re().fmaddsub(w, a.dup_im().mul(w.swap_re_im()))
                }
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn cmul_const_fwd(a: V, w_vec: V, w_swap: V) -> V {
            // SAFETY: `avx512f` is enabled on this function.
            unsafe { a.dup_re().fmaddsub(w_vec, a.dup_im().mul(w_swap)) }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn cmul_const_inv(a: V, wr_dup: V, wi_dup: V) -> V {
            // SAFETY: `avx512f` is enabled on this function.
            unsafe { a.fmsubadd(wr_dup, a.swap_re_im().mul(wi_dup)) }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        pub(super) unsafe fn bfly4_c(v0: V, v1: V, v2: V, v3: V, one: V, inverse: bool) -> [V; 4] {
            // SAFETY: `avx512f` is enabled on this function.
            unsafe {
                let t0 = v0.add(v2);
                let t1 = v0.sub(v2);
                let t2 = v1.add(v3);
                let t3 = v1.sub(v3);
                let t3s = t3.swap_re_im();

                let y0 = t0.add(t2);
                let y2 = t0.sub(t2);
                let (y1, y3) = if inverse {
                    (t1.fmaddsub(one, t3s), t1.fmsubadd(one, t3s))
                } else {
                    (t1.fmsubadd(one, t3s), t1.fmaddsub(one, t3s))
                };

                [y0, y1, y2, y3]
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        pub(super) unsafe fn bfly3_c(v0: V, v1: V, v2: V, neg_half: V, s_alt: V) -> [V; 3] {
            // SAFETY: `avx512f` is enabled on this function.
            unsafe {
                let t1 = v1.add(v2);
                let t2 = v1.sub(v2);
                let m1 = neg_half.fmadd(t1, v0);
                let m2 = s_alt.mul(t2.swap_re_im());

                [v0.add(t1), m1.add(m2), m1.sub(m2)]
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        #[allow(clippy::too_many_arguments)]
        pub(super) unsafe fn bfly5_c(
            v: [V; 5],
            c1: V,
            c2: V,
            s1: V,
            s2: V,
            neg_s1: V,
            one: V,
        ) -> [V; 5] {
            // SAFETY: `avx512f` is enabled on this function.
            unsafe {
                let t1 = v[1].add(v[4]);
                let t2 = v[2].add(v[3]);
                let t3 = v[1].sub(v[4]);
                let t4 = v[2].sub(v[3]);

                let r1 = c2.fmadd(t2, c1.fmadd(t1, v[0]));
                let r2 = c1.fmadd(t2, c2.fmadd(t1, v[0]));

                let u1s = s2.fmadd(t4, s1.mul(t3)).swap_re_im();
                let u2s = neg_s1.fmadd(t4, s2.mul(t3)).swap_re_im();

                [
                    v[0].add(t1.add(t2)),
                    r1.fmaddsub(one, u1s),
                    r2.fmaddsub(one, u2s),
                    r2.fmsubadd(one, u2s),
                    r1.fmsubadd(one, u1s),
                ]
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        #[allow(clippy::too_many_arguments)]
        pub(super) unsafe fn bfly7_c(
            v: [V; 7],
            c1: V,
            c2: V,
            c3: V,
            s1: V,
            s2: V,
            s3: V,
            neg_s1: V,
            neg_s3: V,
            one: V,
        ) -> [V; 7] {
            // SAFETY: `avx512f` is enabled on this function.
            unsafe {
                let t1 = v[1].add(v[6]);
                let t2 = v[2].add(v[5]);
                let t3 = v[3].add(v[4]);

                let d1 = v[1].sub(v[6]);
                let d2 = v[2].sub(v[5]);
                let d3 = v[3].sub(v[4]);

                let r1 = c3.fmadd(t3, c2.fmadd(t2, c1.fmadd(t1, v[0])));
                let r2 = c1.fmadd(t3, c3.fmadd(t2, c2.fmadd(t1, v[0])));
                let r3 = c2.fmadd(t3, c1.fmadd(t2, c3.fmadd(t1, v[0])));

                let u1s = s3.fmadd(d3, s2.fmadd(d2, s1.mul(d1))).swap_re_im();
                let u2s = neg_s1.fmadd(d3, neg_s3.fmadd(d2, s2.mul(d1))).swap_re_im();
                let u3s = s2.fmadd(d3, neg_s1.fmadd(d2, s3.mul(d1))).swap_re_im();

                [
                    v[0].add(t1.add(t2).add(t3)),
                    r1.fmaddsub(one, u1s),
                    r2.fmaddsub(one, u2s),
                    r3.fmaddsub(one, u3s),
                    r3.fmsubadd(one, u3s),
                    r2.fmsubadd(one, u2s),
                    r1.fmsubadd(one, u1s),
                ]
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        pub(super) unsafe fn bfly8_c(v: [V; 8], c: V, c_alt: V, one: V, inverse: bool) -> [V; 8] {
            // SAFETY: `avx512f` is enabled on this function.
            unsafe {
                let e = bfly4_c(v[0], v[2], v[4], v[6], one, inverse);
                let o = bfly4_c(v[1], v[3], v[5], v[7], one, inverse);

                let o1s = o[1].swap_re_im();
                let o2s = o[2].swap_re_im();
                let o3s = o[3].swap_re_im();

                if inverse {
                    // u1 = (c*(o1.re - o1.im), c*(o1.im + o1.re))
                    let u1 = c.mul(o[1].fmaddsub(one, o1s));
                    // u3 = (-c*(o3.re + o3.im), c*(o3.re - o3.im)) with c_alt = [-c, c]
                    let u3 = c_alt.mul(o3s.fmsubadd(one, o[3]));

                    [
                        e[0].add(o[0]),
                        e[1].add(u1),
                        e[2].fmaddsub(one, o2s),
                        e[3].add(u3),
                        e[0].sub(o[0]),
                        e[1].sub(u1),
                        e[2].fmsubadd(one, o2s),
                        e[3].sub(u3),
                    ]
                } else {
                    // u1 = (c*(o1.re + o1.im), c*(o1.im - o1.re))
                    let u1 = c.mul(o[1].fmsubadd(one, o1s));
                    // u3 = (c*(o3.im - o3.re), -c*(o3.re + o3.im)) with c_alt = [c, -c]
                    let u3 = c_alt.mul(o3s.fmaddsub(one, o[3]));

                    [
                        e[0].add(o[0]),
                        e[1].add(u1),
                        e[2].fmsubadd(one, o2s),
                        e[3].add(u3),
                        e[0].sub(o[0]),
                        e[1].sub(u1),
                        e[2].fmaddsub(one, o2s),
                        e[3].sub(u3),
                    ]
                }
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        pub(super) unsafe fn bfly16_c(v: [V; 16], one: V, inverse: bool) -> [V; 16] {
            // SAFETY: `avx512f` is enabled on this function.
            unsafe {
                let c8 = S::from_f64(0.923_879_532_511_286_7);
                let s8 = S::from_f64(0.382_683_432_365_089_8);
                let sq = S::from_f64(core::f64::consts::FRAC_1_SQRT_2);

                let c0 = bfly4_c(v[0], v[4], v[8], v[12], one, inverse);
                let c1 = bfly4_c(v[1], v[5], v[9], v[13], one, inverse);
                let c2 = bfly4_c(v[2], v[6], v[10], v[14], one, inverse);
                let c3 = bfly4_c(v[3], v[7], v[11], v[15], one, inverse);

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

                let w1_v = V::splat_complex(w1);
                let w1_s = w1_v.swap_re_im();
                let w2_v = V::splat_complex(w2);
                let w2_s = w2_v.swap_re_im();
                let w3_v = V::splat_complex(w3);
                let w3_s = w3_v.swap_re_im();
                let w6_v = V::splat_complex(w6);
                let w6_s = w6_v.swap_re_im();
                let w9_v = V::splat_complex(w9);
                let w9_s = w9_v.swap_re_im();

                let m11 = cmul_const_fwd(c1[1], w1_v, w1_s);
                let m21 = cmul_const_fwd(c2[1], w2_v, w2_s);
                let m31 = cmul_const_fwd(c3[1], w3_v, w3_s);

                let m12 = cmul_const_fwd(c1[2], w2_v, w2_s);
                let zero = V::splat_real(S::ZERO);
                let m22 = if inverse {
                    zero.fmaddsub(one, c2[2].swap_re_im())
                } else {
                    zero.fmsubadd(one, c2[2].swap_re_im())
                };
                let m32 = cmul_const_fwd(c3[2], w6_v, w6_s);

                let m13 = cmul_const_fwd(c1[3], w3_v, w3_s);
                let m23 = cmul_const_fwd(c2[3], w6_v, w6_s);
                let m33 = cmul_const_fwd(c3[3], w9_v, w9_s);

                let r0 = bfly4_c(c0[0], c1[0], c2[0], c3[0], one, inverse);
                let r1 = bfly4_c(c0[1], m11, m21, m31, one, inverse);
                let r2 = bfly4_c(c0[2], m12, m22, m32, one, inverse);
                let r3 = bfly4_c(c0[3], m13, m23, m33, one, inverse);

                [
                    r0[0], r1[0], r2[0], r3[0], r0[1], r1[1], r2[1], r3[1], r0[2], r1[2], r2[2],
                    r3[2], r0[3], r1[3], r2[3], r3[3],
                ]
            }
        }
    };
}
