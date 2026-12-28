//! AVX-512F interleaved-complex Stockham mixed-radix `(2, 3, 4, 5, 7, 8, 16)` stage macros.

macro_rules! define_avx512_aos_stages {
    () => {
        #[target_feature(enable = "avx512f")]
        pub(crate) unsafe fn stage_radix2(
            src: &[Complex<S>],
            dst: &mut [MaybeUninit<Complex<S>>],
            m: usize,
            q: usize,
            twiddles: &[Complex<S>],
            inverse: bool,
        ) {
            let n = 2 * m * q;
            assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= m);

            let l = V::CLANES;
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let tp = twiddles.as_ptr();

            // SAFETY: bounds asserted above; `avx512f` enabled.
            unsafe {
                if m == 1 {
                    let mut p = 0;
                    while p + 2 * l <= q {
                        let a0 = V::load(sp.add(p));
                        let b0 = V::load(sp.add(q + p));
                        let a1 = V::load(sp.add(p + l));
                        let b1 = V::load(sp.add(q + p + l));
                        V::store(dp.add(p), a0.add(b0));
                        V::store(dp.add(q + p), a0.sub(b0));
                        V::store(dp.add(p + l), a1.add(b1));
                        V::store(dp.add(q + p + l), a1.sub(b1));
                        p += 2 * l;
                    }
                    while p + l <= q {
                        let a = V::load(sp.add(p));
                        let b = V::load(sp.add(q + p));
                        V::store(dp.add(p), a.add(b));
                        V::store(dp.add(q + p), a.sub(b));
                        p += l;
                    }
                    if p < q {
                        let mask = V::tail_mask(q - p);
                        let a = V::load_masked(sp.add(p), mask);
                        let b = V::load_masked(sp.add(q + p), mask);
                        V::store_masked(dp.add(p), a.add(b), mask);
                        V::store_masked(dp.add(q + p), a.sub(b), mask);
                    }
                    return;
                }

                if q == 1 {
                    let mut j = 0;
                    while j + l <= m {
                        let [a, b] = V::load_deinterleaved2(sp.add(2 * j));
                        let w = V::load(tp.add(j));
                        let t = cmul_c(b, w, inverse);
                        V::store(dp.add(j), a.add(t));
                        V::store(dp.add(m + j), a.sub(t));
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
                let tail_rem = q % l;
                let tail_mask = V::tail_mask(tail_rem);

                if inverse {
                    for (j, &w) in twiddles.iter().enumerate().take(m) {
                        let wr = V::splat_real(w.re);
                        let wi = V::splat_real(w.im);
                        let sb = j * stride;
                        let d0 = j * q;
                        let d1 = qm + d0;

                        let mut p = 0;
                        while p + l <= q {
                            let a = V::load(sp.add(sb + p));
                            let b = V::load(sp.add(sb + q + p));
                            let t = cmul_const_inv(b, wr, wi);
                            V::store(dp.add(d0 + p), a.add(t));
                            V::store(dp.add(d1 + p), a.sub(t));
                            p += l;
                        }
                        if tail_rem != 0 {
                            let a = V::load_masked(sp.add(sb + p), tail_mask);
                            let b = V::load_masked(sp.add(sb + q + p), tail_mask);
                            let t = cmul_const_inv(b, wr, wi);
                            V::store_masked(dp.add(d0 + p), a.add(t), tail_mask);
                            V::store_masked(dp.add(d1 + p), a.sub(t), tail_mask);
                        }
                    }
                } else {
                    for (j, &w) in twiddles.iter().enumerate().take(m) {
                        let wv = V::splat_complex(w);
                        let ws = wv.swap_re_im();
                        let sb = j * stride;
                        let d0 = j * q;
                        let d1 = qm + d0;

                        let mut p = 0;
                        while p + l <= q {
                            let a = V::load(sp.add(sb + p));
                            let b = V::load(sp.add(sb + q + p));
                            let t = cmul_const_fwd(b, wv, ws);
                            V::store(dp.add(d0 + p), a.add(t));
                            V::store(dp.add(d1 + p), a.sub(t));
                            p += l;
                        }
                        if tail_rem != 0 {
                            let a = V::load_masked(sp.add(sb + p), tail_mask);
                            let b = V::load_masked(sp.add(sb + q + p), tail_mask);
                            let t = cmul_const_fwd(b, wv, ws);
                            V::store_masked(dp.add(d0 + p), a.add(t), tail_mask);
                            V::store_masked(dp.add(d1 + p), a.sub(t), tail_mask);
                        }
                    }
                }
            }
        }

        #[target_feature(enable = "avx512f")]
        pub(crate) unsafe fn stage_radix3(
            src: &[Complex<S>],
            dst: &mut [MaybeUninit<Complex<S>>],
            m: usize,
            q: usize,
            twiddles: &[Complex<S>],
            inverse: bool,
        ) {
            let n = 3 * m * q;
            assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 2 * m);

            let l = V::CLANES;
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let tp = twiddles.as_ptr();

            let neg_half_s = S::from_f64(-0.5);
            let sqrt3_2 = S::from_f64(0.866_025_403_784_438_6);
            let s_sc = if inverse { sqrt3_2 } else { -sqrt3_2 };

            // SAFETY: bounds asserted above; `avx512f` enabled.
            unsafe {
                let neg_half = V::splat_real(neg_half_s);
                let s_alt = V::splat_pair(-s_sc, s_sc);

                if m == 1 {
                    let mut p = 0;
                    while p + l <= q {
                        let v0 = V::load(sp.add(p));
                        let v1 = V::load(sp.add(q + p));
                        let v2 = V::load(sp.add(2 * q + p));
                        let y = bfly3_c(v0, v1, v2, neg_half, s_alt);
                        V::store(dp.add(p), y[0]);
                        V::store(dp.add(q + p), y[1]);
                        V::store(dp.add(2 * q + p), y[2]);
                        p += l;
                    }
                    if p < q {
                        let mask = V::tail_mask(q - p);
                        let v0 = V::load_masked(sp.add(p), mask);
                        let v1 = V::load_masked(sp.add(q + p), mask);
                        let v2 = V::load_masked(sp.add(2 * q + p), mask);
                        let y = bfly3_c(v0, v1, v2, neg_half, s_alt);
                        V::store_masked(dp.add(p), y[0], mask);
                        V::store_masked(dp.add(q + p), y[1], mask);
                        V::store_masked(dp.add(2 * q + p), y[2], mask);
                    }
                    return;
                }

                if q == 1 {
                    let mut j = 0;
                    while j + l <= m {
                        let [v0, x1, x2] = V::load_deinterleaved3(sp.add(3 * j));
                        let w1 = V::load(tp.add(j));
                        let w2 = V::load(tp.add(m + j));
                        let v1 = cmul_c(x1, w1, inverse);
                        let v2 = cmul_c(x2, w2, inverse);
                        let y = bfly3_c(v0, v1, v2, neg_half, s_alt);
                        V::store(dp.add(j), y[0]);
                        V::store(dp.add(m + j), y[1]);
                        V::store(dp.add(2 * m + j), y[2]);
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
                let tail_rem = q % l;
                let tail_mask = V::tail_mask(tail_rem);

                for j in 0..m {
                    let w1 = twiddles[2 * j];
                    let w2 = twiddles[2 * j + 1];
                    let (w1a, w1b) = if inverse {
                        (V::splat_real(w1.re), V::splat_real(w1.im))
                    } else {
                        let v = V::splat_complex(w1);
                        (v, v.swap_re_im())
                    };
                    let (w2a, w2b) = if inverse {
                        (V::splat_real(w2.re), V::splat_real(w2.im))
                    } else {
                        let v = V::splat_complex(w2);
                        (v, v.swap_re_im())
                    };

                    let sb = j * stride;
                    let d0 = j * q;
                    let mut p = 0;

                    while p + l <= q {
                        let v0 = V::load(sp.add(sb + p));
                        let x1 = V::load(sp.add(sb + q + p));
                        let x2 = V::load(sp.add(sb + 2 * q + p));
                        let (v1, v2) = if inverse {
                            (cmul_const_inv(x1, w1a, w1b), cmul_const_inv(x2, w2a, w2b))
                        } else {
                            (cmul_const_fwd(x1, w1a, w1b), cmul_const_fwd(x2, w2a, w2b))
                        };
                        let y = bfly3_c(v0, v1, v2, neg_half, s_alt);
                        V::store(dp.add(d0 + p), y[0]);
                        V::store(dp.add(qm + d0 + p), y[1]);
                        V::store(dp.add(2 * qm + d0 + p), y[2]);
                        p += l;
                    }

                    if tail_rem != 0 {
                        let v0 = V::load_masked(sp.add(sb + p), tail_mask);
                        let x1 = V::load_masked(sp.add(sb + q + p), tail_mask);
                        let x2 = V::load_masked(sp.add(sb + 2 * q + p), tail_mask);
                        let (v1, v2) = if inverse {
                            (cmul_const_inv(x1, w1a, w1b), cmul_const_inv(x2, w2a, w2b))
                        } else {
                            (cmul_const_fwd(x1, w1a, w1b), cmul_const_fwd(x2, w2a, w2b))
                        };
                        let y = bfly3_c(v0, v1, v2, neg_half, s_alt);
                        V::store_masked(dp.add(d0 + p), y[0], tail_mask);
                        V::store_masked(dp.add(qm + d0 + p), y[1], tail_mask);
                        V::store_masked(dp.add(2 * qm + d0 + p), y[2], tail_mask);
                    }
                }
            }
        }

        #[target_feature(enable = "avx512f")]
        pub(crate) unsafe fn stage_radix4(
            src: &[Complex<S>],
            dst: &mut [MaybeUninit<Complex<S>>],
            m: usize,
            q: usize,
            twiddles: &[Complex<S>],
            inverse: bool,
        ) {
            let n = 4 * m * q;
            assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 3 * m);

            let l = V::CLANES;
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let tp = twiddles.as_ptr();

            // SAFETY: bounds asserted above; `avx512f` enabled.
            unsafe {
                let one = V::splat_real(S::ONE);

                if m == 1 {
                    let mut p = 0;
                    while p + l <= q {
                        let y = bfly4_c(
                            V::load(sp.add(p)),
                            V::load(sp.add(q + p)),
                            V::load(sp.add(2 * q + p)),
                            V::load(sp.add(3 * q + p)),
                            one,
                            inverse,
                        );
                        V::store(dp.add(p), y[0]);
                        V::store(dp.add(q + p), y[1]);
                        V::store(dp.add(2 * q + p), y[2]);
                        V::store(dp.add(3 * q + p), y[3]);
                        p += l;
                    }
                    if p < q {
                        let mask = V::tail_mask(q - p);
                        let y = bfly4_c(
                            V::load_masked(sp.add(p), mask),
                            V::load_masked(sp.add(q + p), mask),
                            V::load_masked(sp.add(2 * q + p), mask),
                            V::load_masked(sp.add(3 * q + p), mask),
                            one,
                            inverse,
                        );
                        V::store_masked(dp.add(p), y[0], mask);
                        V::store_masked(dp.add(q + p), y[1], mask);
                        V::store_masked(dp.add(2 * q + p), y[2], mask);
                        V::store_masked(dp.add(3 * q + p), y[3], mask);
                    }
                    return;
                }

                if q == 1 {
                    let mut j = 0;
                    while j + l <= m {
                        let [v0, x1, x2, x3] = V::load_deinterleaved4(sp.add(4 * j));
                        let w1 = V::load(tp.add(j));
                        let w2 = V::load(tp.add(m + j));
                        let w3 = V::load(tp.add(2 * m + j));
                        let v1 = cmul_c(x1, w1, inverse);
                        let v2 = cmul_c(x2, w2, inverse);
                        let v3 = cmul_c(x3, w3, inverse);
                        let y = bfly4_c(v0, v1, v2, v3, one, inverse);
                        V::store(dp.add(j), y[0]);
                        V::store(dp.add(m + j), y[1]);
                        V::store(dp.add(2 * m + j), y[2]);
                        V::store(dp.add(3 * m + j), y[3]);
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
                let tail_rem = q % l;
                let tail_mask = V::tail_mask(tail_rem);

                for j in 0..m {
                    let (w1, w2, w3) = (twiddles[3 * j], twiddles[3 * j + 1], twiddles[3 * j + 2]);
                    let (w1a, w1b, w2a, w2b, w3a, w3b) = if inverse {
                        (
                            V::splat_real(w1.re),
                            V::splat_real(w1.im),
                            V::splat_real(w2.re),
                            V::splat_real(w2.im),
                            V::splat_real(w3.re),
                            V::splat_real(w3.im),
                        )
                    } else {
                        let v1 = V::splat_complex(w1);
                        let v2 = V::splat_complex(w2);
                        let v3 = V::splat_complex(w3);
                        (
                            v1,
                            v1.swap_re_im(),
                            v2,
                            v2.swap_re_im(),
                            v3,
                            v3.swap_re_im(),
                        )
                    };

                    let sb = j * stride;
                    let d0 = j * q;
                    let mut p = 0;

                    while p + l <= q {
                        let v0 = V::load(sp.add(sb + p));
                        let x1 = V::load(sp.add(sb + q + p));
                        let x2 = V::load(sp.add(sb + 2 * q + p));
                        let x3 = V::load(sp.add(sb + 3 * q + p));
                        let (v1, v2, v3) = if inverse {
                            (
                                cmul_const_inv(x1, w1a, w1b),
                                cmul_const_inv(x2, w2a, w2b),
                                cmul_const_inv(x3, w3a, w3b),
                            )
                        } else {
                            (
                                cmul_const_fwd(x1, w1a, w1b),
                                cmul_const_fwd(x2, w2a, w2b),
                                cmul_const_fwd(x3, w3a, w3b),
                            )
                        };
                        let y = bfly4_c(v0, v1, v2, v3, one, inverse);
                        V::store(dp.add(d0 + p), y[0]);
                        V::store(dp.add(qm + d0 + p), y[1]);
                        V::store(dp.add(2 * qm + d0 + p), y[2]);
                        V::store(dp.add(3 * qm + d0 + p), y[3]);
                        p += l;
                    }

                    if tail_rem != 0 {
                        let v0 = V::load_masked(sp.add(sb + p), tail_mask);
                        let x1 = V::load_masked(sp.add(sb + q + p), tail_mask);
                        let x2 = V::load_masked(sp.add(sb + 2 * q + p), tail_mask);
                        let x3 = V::load_masked(sp.add(sb + 3 * q + p), tail_mask);
                        let (v1, v2, v3) = if inverse {
                            (
                                cmul_const_inv(x1, w1a, w1b),
                                cmul_const_inv(x2, w2a, w2b),
                                cmul_const_inv(x3, w3a, w3b),
                            )
                        } else {
                            (
                                cmul_const_fwd(x1, w1a, w1b),
                                cmul_const_fwd(x2, w2a, w2b),
                                cmul_const_fwd(x3, w3a, w3b),
                            )
                        };
                        let y = bfly4_c(v0, v1, v2, v3, one, inverse);
                        V::store_masked(dp.add(d0 + p), y[0], tail_mask);
                        V::store_masked(dp.add(qm + d0 + p), y[1], tail_mask);
                        V::store_masked(dp.add(2 * qm + d0 + p), y[2], tail_mask);
                        V::store_masked(dp.add(3 * qm + d0 + p), y[3], tail_mask);
                    }
                }
            }
        }

        #[target_feature(enable = "avx512f")]
        pub(crate) unsafe fn stage_radix5(
            src: &[Complex<S>],
            dst: &mut [MaybeUninit<Complex<S>>],
            m: usize,
            q: usize,
            twiddles: &[Complex<S>],
            inverse: bool,
        ) {
            let n = 5 * m * q;
            assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 4 * m);

            let l = V::CLANES;
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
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

            // SAFETY: bounds asserted above; `avx512f` enabled.
            unsafe {
                let (c1, c2, s1, s2, neg_s1, one) = (
                    V::splat_real(c1_s),
                    V::splat_real(c2_s),
                    V::splat_real(s1_s),
                    V::splat_real(s2_s),
                    V::splat_real(-s1_s),
                    V::splat_real(S::ONE),
                );

                if m == 1 {
                    let mut p = 0;
                    while p + l <= q {
                        let v = [
                            V::load(sp.add(p)),
                            V::load(sp.add(q + p)),
                            V::load(sp.add(2 * q + p)),
                            V::load(sp.add(3 * q + p)),
                            V::load(sp.add(4 * q + p)),
                        ];
                        let y = bfly5_c(v, c1, c2, s1, s2, neg_s1, one);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store(dp.add(t * q + p), yt);
                        }
                        p += l;
                    }
                    if p < q {
                        let mask = V::tail_mask(q - p);
                        let v = [
                            V::load_masked(sp.add(p), mask),
                            V::load_masked(sp.add(q + p), mask),
                            V::load_masked(sp.add(2 * q + p), mask),
                            V::load_masked(sp.add(3 * q + p), mask),
                            V::load_masked(sp.add(4 * q + p), mask),
                        ];
                        let y = bfly5_c(v, c1, c2, s1, s2, neg_s1, one);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store_masked(dp.add(t * q + p), yt, mask);
                        }
                    }
                    return;
                }

                if q == 1 {
                    let mut j = 0;
                    while j + l <= m {
                        let mut v = V::load_deinterleaved5(sp.add(5 * j));
                        for (t, slot) in v.iter_mut().enumerate().skip(1) {
                            let w = V::load(tp.add((t - 1) * m + j));
                            *slot = cmul_c(*slot, w, inverse);
                        }
                        let y = bfly5_c(v, c1, c2, s1, s2, neg_s1, one);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store(dp.add(t * m + j), yt);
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
                            c1_s,
                            c2_s,
                            s1_s,
                            s2_s,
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
                let tail_rem = q % l;
                let tail_mask = V::tail_mask(tail_rem);

                for j in 0..m {
                    let tb = 4 * j;
                    let ws = [
                        twiddles[tb],
                        twiddles[tb + 1],
                        twiddles[tb + 2],
                        twiddles[tb + 3],
                    ];
                    let wv = if inverse {
                        [
                            (V::splat_real(ws[0].re), V::splat_real(ws[0].im)),
                            (V::splat_real(ws[1].re), V::splat_real(ws[1].im)),
                            (V::splat_real(ws[2].re), V::splat_real(ws[2].im)),
                            (V::splat_real(ws[3].re), V::splat_real(ws[3].im)),
                        ]
                    } else {
                        let a0 = V::splat_complex(ws[0]);
                        let a1 = V::splat_complex(ws[1]);
                        let a2 = V::splat_complex(ws[2]);
                        let a3 = V::splat_complex(ws[3]);
                        [
                            (a0, a0.swap_re_im()),
                            (a1, a1.swap_re_im()),
                            (a2, a2.swap_re_im()),
                            (a3, a3.swap_re_im()),
                        ]
                    };

                    let sb = j * stride;
                    let d0 = j * q;
                    let mut p = 0;

                    while p + l <= q {
                        let v0 = V::load(sp.add(sb + p));
                        let mut v = [v0; 5];
                        for t in 1..5 {
                            let x = V::load(sp.add(sb + t * q + p));
                            v[t] = if inverse {
                                cmul_const_inv(x, wv[t - 1].0, wv[t - 1].1)
                            } else {
                                cmul_const_fwd(x, wv[t - 1].0, wv[t - 1].1)
                            };
                        }
                        let y = bfly5_c(v, c1, c2, s1, s2, neg_s1, one);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store(dp.add(t * qm + d0 + p), yt);
                        }
                        p += l;
                    }

                    if tail_rem != 0 {
                        let v0 = V::load_masked(sp.add(sb + p), tail_mask);
                        let mut v = [v0; 5];
                        for t in 1..5 {
                            let x = V::load_masked(sp.add(sb + t * q + p), tail_mask);
                            v[t] = if inverse {
                                cmul_const_inv(x, wv[t - 1].0, wv[t - 1].1)
                            } else {
                                cmul_const_fwd(x, wv[t - 1].0, wv[t - 1].1)
                            };
                        }
                        let y = bfly5_c(v, c1, c2, s1, s2, neg_s1, one);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store_masked(dp.add(t * qm + d0 + p), yt, tail_mask);
                        }
                    }
                }
            }
        }

        #[target_feature(enable = "avx512f")]
        pub(crate) unsafe fn stage_radix7(
            src: &[Complex<S>],
            dst: &mut [MaybeUninit<Complex<S>>],
            m: usize,
            q: usize,
            twiddles: &[Complex<S>],
            inverse: bool,
        ) {
            let n = 7 * m * q;
            assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 6 * m);

            let l = V::CLANES;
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

            // SAFETY: bounds asserted above; `avx512f` enabled.
            unsafe {
                let (c1, c2, c3) = (
                    V::splat_real(c1_s),
                    V::splat_real(c2_s),
                    V::splat_real(c3_s),
                );
                let (s1, s2, s3) = (
                    V::splat_real(s1_s),
                    V::splat_real(s2_s),
                    V::splat_real(s3_s),
                );
                let (neg_s1, neg_s3, one) = (
                    V::splat_real(-s1_s),
                    V::splat_real(-s3_s),
                    V::splat_real(S::ONE),
                );

                if m == 1 {
                    let mut p = 0;
                    while p + l <= q {
                        let v = [
                            V::load(sp.add(p)),
                            V::load(sp.add(q + p)),
                            V::load(sp.add(2 * q + p)),
                            V::load(sp.add(3 * q + p)),
                            V::load(sp.add(4 * q + p)),
                            V::load(sp.add(5 * q + p)),
                            V::load(sp.add(6 * q + p)),
                        ];
                        let y = bfly7_c(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3, one);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store(dp.add(t * q + p), yt);
                        }
                        p += l;
                    }
                    if p < q {
                        let mask = V::tail_mask(q - p);
                        let v = [
                            V::load_masked(sp.add(p), mask),
                            V::load_masked(sp.add(q + p), mask),
                            V::load_masked(sp.add(2 * q + p), mask),
                            V::load_masked(sp.add(3 * q + p), mask),
                            V::load_masked(sp.add(4 * q + p), mask),
                            V::load_masked(sp.add(5 * q + p), mask),
                            V::load_masked(sp.add(6 * q + p), mask),
                        ];
                        let y = bfly7_c(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3, one);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store_masked(dp.add(t * q + p), yt, mask);
                        }
                    }
                    return;
                }

                if q == 1 {
                    let mut j = 0;
                    while j + l <= m {
                        let mut v = V::load_deinterleaved7(sp.add(7 * j));
                        for (t, slot) in v.iter_mut().enumerate().skip(1) {
                            let w = V::load(tp.add((t - 1) * m + j));
                            *slot = cmul_c(*slot, w, inverse);
                        }
                        let y = bfly7_c(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3, one);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store(dp.add(t * m + j), yt);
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
                            c1_s,
                            c2_s,
                            c3_s,
                            s1_s,
                            s2_s,
                            s3_s,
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
                let tail_rem = q % l;
                let tail_mask = V::tail_mask(tail_rem);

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
                    let wv = if inverse {
                        [
                            (V::splat_real(ws[0].re), V::splat_real(ws[0].im)),
                            (V::splat_real(ws[1].re), V::splat_real(ws[1].im)),
                            (V::splat_real(ws[2].re), V::splat_real(ws[2].im)),
                            (V::splat_real(ws[3].re), V::splat_real(ws[3].im)),
                            (V::splat_real(ws[4].re), V::splat_real(ws[4].im)),
                            (V::splat_real(ws[5].re), V::splat_real(ws[5].im)),
                        ]
                    } else {
                        let a0 = V::splat_complex(ws[0]);
                        let a1 = V::splat_complex(ws[1]);
                        let a2 = V::splat_complex(ws[2]);
                        let a3 = V::splat_complex(ws[3]);
                        let a4 = V::splat_complex(ws[4]);
                        let a5 = V::splat_complex(ws[5]);
                        [
                            (a0, a0.swap_re_im()),
                            (a1, a1.swap_re_im()),
                            (a2, a2.swap_re_im()),
                            (a3, a3.swap_re_im()),
                            (a4, a4.swap_re_im()),
                            (a5, a5.swap_re_im()),
                        ]
                    };

                    let sb = j * stride;
                    let d0 = j * q;
                    let mut p = 0;

                    while p + l <= q {
                        let v0 = V::load(sp.add(sb + p));
                        let mut v = [v0; 7];
                        for t in 1..7 {
                            let x = V::load(sp.add(sb + t * q + p));
                            v[t] = if inverse {
                                cmul_const_inv(x, wv[t - 1].0, wv[t - 1].1)
                            } else {
                                cmul_const_fwd(x, wv[t - 1].0, wv[t - 1].1)
                            };
                        }
                        let y = bfly7_c(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3, one);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store(dp.add(t * qm + d0 + p), yt);
                        }
                        p += l;
                    }

                    if tail_rem != 0 {
                        let v0 = V::load_masked(sp.add(sb + p), tail_mask);
                        let mut v = [v0; 7];
                        for t in 1..7 {
                            let x = V::load_masked(sp.add(sb + t * q + p), tail_mask);
                            v[t] = if inverse {
                                cmul_const_inv(x, wv[t - 1].0, wv[t - 1].1)
                            } else {
                                cmul_const_fwd(x, wv[t - 1].0, wv[t - 1].1)
                            };
                        }
                        let y = bfly7_c(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3, one);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store_masked(dp.add(t * qm + d0 + p), yt, tail_mask);
                        }
                    }
                }
            }
        }

        #[target_feature(enable = "avx512f")]
        pub(crate) unsafe fn stage_radix8(
            src: &[Complex<S>],
            dst: &mut [MaybeUninit<Complex<S>>],
            m: usize,
            q: usize,
            twiddles: &[Complex<S>],
            inverse: bool,
        ) {
            let n = 8 * m * q;
            assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 7 * m);

            let l = V::CLANES;
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let tp = twiddles.as_ptr();

            let c_s = S::from_f64(core::f64::consts::FRAC_1_SQRT_2);
            let neg_c_s = -c_s;

            // SAFETY: bounds asserted above; `avx512f` enabled.
            unsafe {
                let cv = V::splat_real(c_s);
                let c_alt = if inverse {
                    V::splat_pair(neg_c_s, c_s)
                } else {
                    V::splat_pair(c_s, neg_c_s)
                };
                let one = V::splat_real(S::ONE);

                if m == 1 {
                    let mut p = 0;
                    while p + l <= q {
                        let v = [
                            V::load(sp.add(p)),
                            V::load(sp.add(q + p)),
                            V::load(sp.add(2 * q + p)),
                            V::load(sp.add(3 * q + p)),
                            V::load(sp.add(4 * q + p)),
                            V::load(sp.add(5 * q + p)),
                            V::load(sp.add(6 * q + p)),
                            V::load(sp.add(7 * q + p)),
                        ];
                        let y = bfly8_c(v, cv, c_alt, one, inverse);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store(dp.add(t * q + p), yt);
                        }
                        p += l;
                    }
                    if p < q {
                        let mask = V::tail_mask(q - p);
                        let v = [
                            V::load_masked(sp.add(p), mask),
                            V::load_masked(sp.add(q + p), mask),
                            V::load_masked(sp.add(2 * q + p), mask),
                            V::load_masked(sp.add(3 * q + p), mask),
                            V::load_masked(sp.add(4 * q + p), mask),
                            V::load_masked(sp.add(5 * q + p), mask),
                            V::load_masked(sp.add(6 * q + p), mask),
                            V::load_masked(sp.add(7 * q + p), mask),
                        ];
                        let y = bfly8_c(v, cv, c_alt, one, inverse);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store_masked(dp.add(t * q + p), yt, mask);
                        }
                    }
                    return;
                }

                if q == 1 {
                    let mut j = 0;
                    while j + l <= m {
                        let mut v = V::load_deinterleaved8(sp.add(8 * j));
                        for (t, slot) in v.iter_mut().enumerate().skip(1) {
                            let w = V::load(tp.add((t - 1) * m + j));
                            *slot = cmul_c(*slot, w, inverse);
                        }
                        let y = bfly8_c(v, cv, c_alt, one, inverse);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store(dp.add(t * m + j), yt);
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
                            c_s,
                            neg_c_s,
                            inverse,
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
                let tail_rem = q % l;
                let tail_mask = V::tail_mask(tail_rem);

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
                    let wv = if inverse {
                        [
                            (V::splat_real(ws[0].re), V::splat_real(ws[0].im)),
                            (V::splat_real(ws[1].re), V::splat_real(ws[1].im)),
                            (V::splat_real(ws[2].re), V::splat_real(ws[2].im)),
                            (V::splat_real(ws[3].re), V::splat_real(ws[3].im)),
                            (V::splat_real(ws[4].re), V::splat_real(ws[4].im)),
                            (V::splat_real(ws[5].re), V::splat_real(ws[5].im)),
                            (V::splat_real(ws[6].re), V::splat_real(ws[6].im)),
                        ]
                    } else {
                        let a0 = V::splat_complex(ws[0]);
                        let a1 = V::splat_complex(ws[1]);
                        let a2 = V::splat_complex(ws[2]);
                        let a3 = V::splat_complex(ws[3]);
                        let a4 = V::splat_complex(ws[4]);
                        let a5 = V::splat_complex(ws[5]);
                        let a6 = V::splat_complex(ws[6]);
                        [
                            (a0, a0.swap_re_im()),
                            (a1, a1.swap_re_im()),
                            (a2, a2.swap_re_im()),
                            (a3, a3.swap_re_im()),
                            (a4, a4.swap_re_im()),
                            (a5, a5.swap_re_im()),
                            (a6, a6.swap_re_im()),
                        ]
                    };

                    let sb = j * stride;
                    let d0 = j * q;
                    let mut p = 0;

                    while p + l <= q {
                        let v0 = V::load(sp.add(sb + p));
                        let mut v = [v0; 8];
                        for t in 1..8 {
                            let x = V::load(sp.add(sb + t * q + p));
                            v[t] = if inverse {
                                cmul_const_inv(x, wv[t - 1].0, wv[t - 1].1)
                            } else {
                                cmul_const_fwd(x, wv[t - 1].0, wv[t - 1].1)
                            };
                        }
                        let y = bfly8_c(v, cv, c_alt, one, inverse);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store(dp.add(t * qm + d0 + p), yt);
                        }
                        p += l;
                    }

                    if tail_rem != 0 {
                        let v0 = V::load_masked(sp.add(sb + p), tail_mask);
                        let mut v = [v0; 8];
                        for t in 1..8 {
                            let x = V::load_masked(sp.add(sb + t * q + p), tail_mask);
                            v[t] = if inverse {
                                cmul_const_inv(x, wv[t - 1].0, wv[t - 1].1)
                            } else {
                                cmul_const_fwd(x, wv[t - 1].0, wv[t - 1].1)
                            };
                        }
                        let y = bfly8_c(v, cv, c_alt, one, inverse);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store_masked(dp.add(t * qm + d0 + p), yt, tail_mask);
                        }
                    }
                }
            }
        }

        #[target_feature(enable = "avx512f")]
        pub(crate) unsafe fn stage_radix16(
            src: &[Complex<S>],
            dst: &mut [MaybeUninit<Complex<S>>],
            m: usize,
            q: usize,
            twiddles: &[Complex<S>],
            inverse: bool,
        ) {
            let n = 16 * m * q;
            assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 15 * m);

            let l = V::CLANES;
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let tp = twiddles.as_ptr();

            // SAFETY: bounds asserted above; `avx512f` enabled.
            unsafe {
                let one = V::splat_real(S::ONE);

                if m == 1 {
                    let mut p = 0;
                    while p + l <= q {
                        let v0 = V::load(sp.add(p));
                        let mut v = [v0; 16];
                        for (t, slot) in v.iter_mut().enumerate().skip(1) {
                            *slot = V::load(sp.add(t * q + p));
                        }
                        let y = bfly16_c(v, one, inverse);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store(dp.add(t * q + p), yt);
                        }
                        p += l;
                    }
                    if p < q {
                        let mask = V::tail_mask(q - p);
                        let v0 = V::load_masked(sp.add(p), mask);
                        let mut v = [v0; 16];
                        for (t, slot) in v.iter_mut().enumerate().skip(1) {
                            *slot = V::load_masked(sp.add(t * q + p), mask);
                        }
                        let y = bfly16_c(v, one, inverse);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store_masked(dp.add(t * q + p), yt, mask);
                        }
                    }
                    return;
                }

                if q == 1 {
                    let mut j = 0;
                    while j + l <= m {
                        let mut v = V::load_deinterleaved16(sp.add(16 * j));
                        for (t, slot) in v.iter_mut().enumerate().skip(1) {
                            let w = V::load(tp.add((t - 1) * m + j));
                            *slot = cmul_c(*slot, w, inverse);
                        }
                        let y = bfly16_c(v, one, inverse);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store(dp.add(t * m + j), yt);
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
                let tail_rem = q % l;
                let tail_mask = V::tail_mask(tail_rem);

                for j in 0..m {
                    let tb = 15 * j;
                    let sb = j * stride;
                    let d0 = j * q;
                    let mut p = 0;

                    while p + l <= q {
                        let v0 = V::load(sp.add(sb + p));
                        let mut v = [v0; 16];
                        for (t, slot) in v.iter_mut().enumerate().skip(1) {
                            let w = twiddles[tb + t - 1];
                            let x = V::load(sp.add(sb + t * q + p));
                            *slot = if inverse {
                                cmul_const_inv(x, V::splat_real(w.re), V::splat_real(w.im))
                            } else {
                                let wv = V::splat_complex(w);
                                cmul_const_fwd(x, wv, wv.swap_re_im())
                            };
                        }
                        let y = bfly16_c(v, one, inverse);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store(dp.add(t * qm + d0 + p), yt);
                        }
                        p += l;
                    }

                    if tail_rem != 0 {
                        let v0 = V::load_masked(sp.add(sb + p), tail_mask);
                        let mut v = [v0; 16];
                        for (t, slot) in v.iter_mut().enumerate().skip(1) {
                            let w = twiddles[tb + t - 1];
                            let x = V::load_masked(sp.add(sb + t * q + p), tail_mask);
                            *slot = if inverse {
                                cmul_const_inv(x, V::splat_real(w.re), V::splat_real(w.im))
                            } else {
                                let wv = V::splat_complex(w);
                                cmul_const_fwd(x, wv, wv.swap_re_im())
                            };
                        }
                        let y = bfly16_c(v, one, inverse);
                        for (t, &yt) in y.iter().enumerate() {
                            V::store_masked(dp.add(t * qm + d0 + p), yt, tail_mask);
                        }
                    }
                }
            }
        }
    };
}
