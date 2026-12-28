//! Split-complex (SoA) SIMD DIF split-radix, interleave, pointwise, and pack/unpack macro definitions.

macro_rules! define_split_ops {
    ($(#[target_feature(enable = $feat:literal)])?) => {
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
    };
}
