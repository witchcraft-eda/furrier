//! Split-complex (SoA) SIMD Stockham radix-(7, 8, 16) stage macro definitions.

macro_rules! define_split_stages_high {
    ($(#[target_feature(enable = $feat:literal)])?) => {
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
    };
}
