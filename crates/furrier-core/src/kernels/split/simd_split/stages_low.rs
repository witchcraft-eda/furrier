//! Split-complex (SoA) SIMD Stockham radix-(2, 3, 4, 5) stage macro definitions.

macro_rules! define_split_stages_low {
    ($(#[target_feature(enable = $feat:literal)])?) => {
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
    };
}
