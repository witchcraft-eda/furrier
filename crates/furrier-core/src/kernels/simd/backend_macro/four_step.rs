//! Zero-global-transpose 2-pass vertical SIMD four-step FFT macro definitions.

macro_rules! define_simd_four_step {
    ($(#[target_feature(enable = $feat:literal)])?) => {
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
    };
}
