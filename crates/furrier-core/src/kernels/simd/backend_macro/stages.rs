//! SIMD Stockham mixed-radix `(2, 3, 4, 5, 7, 8, 16)` stage macro definitions.

macro_rules! define_simd_stages {
    ($(#[target_feature(enable = $feat:literal)])?) => {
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
    };
}
