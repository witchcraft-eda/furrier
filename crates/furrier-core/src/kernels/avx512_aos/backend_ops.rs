//! AVX-512F interleaved-complex RFFT pack/unpack, pointwise, and DIF split-radix macros.

macro_rules! define_avx512_aos_ops {
    () => {
        #[target_feature(enable = "avx512f")]
        pub(crate) unsafe fn rfft_unpack_even_in_place(
            data: &mut [Complex<S>],
            twiddles_fwd: &[Complex<S>],
        ) {
            let half = data.len() - 1;
            assert!(twiddles_fwd.len() >= half);

            let z0 = data[0];
            data[0] = Complex::new(z0.re + z0.im, S::ZERO);
            data[half] = Complex::new(z0.re - z0.im, S::ZERO);

            let pairs = (half - 1) / 2;
            let l = V::CLANES;
            let dp = data.as_mut_ptr();
            let tp = twiddles_fwd.as_ptr();
            let half_s = S::from_f64(0.5);

            // SAFETY: bounds asserted above; `k..k+l` and `mk_lo..mk_lo+l` are disjoint because `k + l - 1 <= (half - 1) / 2`.
            unsafe {
                let half_v = V::splat_real(half_s);
                let one = V::splat_real(S::ONE);
                let sign_alt = V::splat_pair(S::ONE, -S::ONE);
                let mut k = 1usize;

                while k + 2 * l - 1 <= pairs {
                    let mk_lo0 = half - (k + l - 1);
                    let mk_lo1 = half - (k + 2 * l - 1);
                    let a0 = V::load(dp.add(k));
                    let b0 = V::load_rev(dp.add(mk_lo0));
                    let w0 = V::load(tp.add(k));
                    let a1 = V::load(dp.add(k + l));
                    let b1 = V::load_rev(dp.add(mk_lo1));
                    let w1 = V::load(tp.add(k + l));

                    let even0 = a0.fmsubadd(one, b0).mul(half_v);
                    let odd0 = b0.swap_re_im().fmsubadd(one, a0.swap_re_im()).mul(half_v);
                    let even1 = a1.fmsubadd(one, b1).mul(half_v);
                    let odd1 = b1.swap_re_im().fmsubadd(one, a1.swap_re_im()).mul(half_v);

                    let tw0 = cmul_c(odd0, w0, false);
                    let tw1 = cmul_c(odd1, w1, false);

                    V::store(dp.add(k).cast::<MaybeUninit<Complex<S>>>(), even0.add(tw0));
                    V::store_rev(
                        dp.add(mk_lo0).cast::<MaybeUninit<Complex<S>>>(),
                        even0.fmaddsub(sign_alt, tw0),
                    );
                    V::store(
                        dp.add(k + l).cast::<MaybeUninit<Complex<S>>>(),
                        even1.add(tw1),
                    );
                    V::store_rev(
                        dp.add(mk_lo1).cast::<MaybeUninit<Complex<S>>>(),
                        even1.fmaddsub(sign_alt, tw1),
                    );
                    k += 2 * l;
                }

                while k + l - 1 <= pairs {
                    let mk_lo = half - (k + l - 1);
                    let a = V::load(dp.add(k));
                    let b = V::load_rev(dp.add(mk_lo));
                    let w = V::load(tp.add(k));

                    // even = ((ar + br) * 0.5, (ai - bi) * 0.5)
                    let even = a.fmsubadd(one, b).mul(half_v);
                    // odd = ((ai + bi) * 0.5, (br - ar) * 0.5)
                    let odd = b.swap_re_im().fmsubadd(one, a.swap_re_im()).mul(half_v);
                    let tw_odd = cmul_c(odd, w, false);

                    V::store(
                        dp.add(k).cast::<MaybeUninit<Complex<S>>>(),
                        even.add(tw_odd),
                    );
                    // (er - twr, twi - ei) = fmaddsub(even, [1, -1], tw_odd)
                    V::store_rev(
                        dp.add(mk_lo).cast::<MaybeUninit<Complex<S>>>(),
                        even.fmaddsub(sign_alt, tw_odd),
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
        #[target_feature(enable = "avx512f")]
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
            let l = V::CLANES;
            let sp = spectrum.as_ptr();
            let tp = twiddles_fwd.as_ptr();
            let bp = buf.as_mut_ptr();

            // SAFETY: bounds asserted above; `avx512f` enabled.
            unsafe {
                let sv = V::splat_real(scale);
                let one = V::splat_real(S::ONE);
                let mut k = 1usize;

                while k + 2 * l - 1 <= pairs {
                    let mk_lo0 = half - (k + l - 1);
                    let mk_lo1 = half - (k + 2 * l - 1);
                    let a0 = V::load(sp.add(k));
                    let b0 = V::load_rev(sp.add(mk_lo0));
                    let w0 = V::load(tp.add(k));
                    let a1 = V::load(sp.add(k + l));
                    let b1 = V::load_rev(sp.add(mk_lo1));
                    let w1 = V::load(tp.add(k + l));

                    let sum0 = a0.fmsubadd(one, b0);
                    let diff0 = a0.fmaddsub(one, b0);
                    let sum1 = a1.fmsubadd(one, b1);
                    let diff1 = a1.fmaddsub(one, b1);

                    let rot_swap0 = cmul_c(diff0, w0, true).swap_re_im();
                    let rot_swap1 = cmul_c(diff1, w1, true).swap_re_im();

                    let zk0 = sum0.fmaddsub(one, rot_swap0);
                    let zmk0 = rot_swap0.fmsubadd(one, sum0);
                    let zk1 = sum1.fmaddsub(one, rot_swap1);
                    let zmk1 = rot_swap1.fmsubadd(one, sum1);

                    if SCALED {
                        V::store(bp.add(k), zk0.mul(sv));
                        V::store_rev(bp.add(mk_lo0), zmk0.mul(sv));
                        V::store(bp.add(k + l), zk1.mul(sv));
                        V::store_rev(bp.add(mk_lo1), zmk1.mul(sv));
                    } else {
                        V::store(bp.add(k), zk0);
                        V::store_rev(bp.add(mk_lo0), zmk0);
                        V::store(bp.add(k + l), zk1);
                        V::store_rev(bp.add(mk_lo1), zmk1);
                    }

                    k += 2 * l;
                }

                while k + l - 1 <= pairs {
                    let mk_lo = half - (k + l - 1);
                    let a = V::load(sp.add(k));
                    let b = V::load_rev(sp.add(mk_lo));
                    let w = V::load(tp.add(k));

                    let sum = a.fmsubadd(one, b);
                    let diff = a.fmaddsub(one, b);
                    let rot_swap = cmul_c(diff, w, true).swap_re_im();

                    let zk = sum.fmaddsub(one, rot_swap);
                    let zmk = rot_swap.fmsubadd(one, sum);

                    if SCALED {
                        V::store(bp.add(k), zk.mul(sv));
                        V::store_rev(bp.add(mk_lo), zmk.mul(sv));
                    } else {
                        V::store(bp.add(k), zk);
                        V::store_rev(bp.add(mk_lo), zmk);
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

        #[target_feature(enable = "avx512f")]
        pub(crate) unsafe fn rfft_pack_even(
            spectrum: &[Complex<S>],
            twiddles_fwd: &[Complex<S>],
            buf: &mut [MaybeUninit<Complex<S>>],
            scale: Option<S>,
        ) {
            // SAFETY: `avx512f` enabled on caller.
            unsafe {
                if let Some(s) = scale {
                    rfft_pack_even_impl::<true>(spectrum, twiddles_fwd, buf, s);
                } else {
                    rfft_pack_even_impl::<false>(spectrum, twiddles_fwd, buf, S::ONE);
                }
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn cmul_slice_dir_impl<const INVERSE: bool>(
            data: &mut [Complex<S>],
            twiddles: &[Complex<S>],
        ) {
            let n = data.len().min(twiddles.len());
            let l = V::CLANES;
            let dp = data.as_mut_ptr();
            let tp = twiddles.as_ptr();

            // SAFETY: `i < n <= min(data.len(), twiddles.len())`; `avx512f` enabled.
            unsafe {
                let mut i = 0;
                while i + 2 * l <= n {
                    let a0 = V::load(dp.add(i));
                    let w0 = V::load(tp.add(i));
                    let a1 = V::load(dp.add(i + l));
                    let w1 = V::load(tp.add(i + l));
                    let r0 = cmul_c(a0, w0, INVERSE);
                    let r1 = cmul_c(a1, w1, INVERSE);
                    V::store(dp.add(i).cast::<MaybeUninit<Complex<S>>>(), r0);
                    V::store(dp.add(i + l).cast::<MaybeUninit<Complex<S>>>(), r1);
                    i += 2 * l;
                }
                while i + l <= n {
                    let a = V::load(dp.add(i));
                    let w = V::load(tp.add(i));
                    V::store(
                        dp.add(i).cast::<MaybeUninit<Complex<S>>>(),
                        cmul_c(a, w, INVERSE),
                    );
                    i += l;
                }
                if i < n {
                    let mask = V::tail_mask(n - i);
                    let a = V::load_masked(dp.add(i), mask);
                    let w = V::load_masked(tp.add(i), mask);
                    V::store_masked(
                        dp.add(i).cast::<MaybeUninit<Complex<S>>>(),
                        cmul_c(a, w, INVERSE),
                        mask,
                    );
                }
            }
        }

        #[target_feature(enable = "avx512f")]
        pub(crate) unsafe fn cmul_slice_dir(
            data: &mut [Complex<S>],
            twiddles: &[Complex<S>],
            inverse: bool,
        ) {
            // SAFETY: `avx512f` enabled on caller.
            unsafe {
                if inverse {
                    cmul_slice_dir_impl::<true>(data, twiddles);
                } else {
                    cmul_slice_dir_impl::<false>(data, twiddles);
                }
            }
        }

        #[target_feature(enable = "avx512f")]
        pub(crate) unsafe fn scale_slice(data: &mut [Complex<S>], scale: S) {
            let n = data.len();
            let l = V::CLANES;
            let dp = data.as_mut_ptr();

            // SAFETY: `i < n == data.len()`; `avx512f` enabled.
            unsafe {
                let sv = V::splat_real(scale);
                let mut i = 0;
                while i + 2 * l <= n {
                    let a0 = V::load(dp.add(i));
                    let a1 = V::load(dp.add(i + l));
                    V::store(dp.add(i).cast::<MaybeUninit<Complex<S>>>(), a0.mul(sv));
                    V::store(dp.add(i + l).cast::<MaybeUninit<Complex<S>>>(), a1.mul(sv));
                    i += 2 * l;
                }
                while i + l <= n {
                    let a = V::load(dp.add(i));
                    V::store(dp.add(i).cast::<MaybeUninit<Complex<S>>>(), a.mul(sv));
                    i += l;
                }
                if i < n {
                    let mask = V::tail_mask(n - i);
                    let a = V::load_masked(dp.add(i), mask);
                    V::store_masked(dp.add(i).cast::<MaybeUninit<Complex<S>>>(), a.mul(sv), mask);
                }
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn dif_split_radix4_impl<const INVERSE: bool>(
            src: &[Complex<S>],
            dst: &mut [MaybeUninit<Complex<S>>],
            m: usize,
            dst_stride: usize,
            twiddles: &[Complex<S>],
        ) {
            assert!(
                src.len() >= 4 * m && dst.len() >= 3 * dst_stride + m && twiddles.len() >= 3 * m
            );

            let l = V::CLANES;
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let tp = twiddles.as_ptr();

            // SAFETY: bounds asserted above; `avx512f` enabled.
            unsafe {
                let one = V::splat_real(S::ONE);
                let mut j = 0;

                while j + l <= m {
                    let y = bfly4_c(
                        V::load(sp.add(j)),
                        V::load(sp.add(m + j)),
                        V::load(sp.add(2 * m + j)),
                        V::load(sp.add(3 * m + j)),
                        one,
                        INVERSE,
                    );
                    let w1 = V::load(tp.add(j));
                    let w2 = V::load(tp.add(m + j));
                    let w3 = V::load(tp.add(2 * m + j));

                    V::store(dp.add(j), y[0]);
                    V::store(dp.add(dst_stride + j), cmul_c(y[1], w1, INVERSE));
                    V::store(dp.add(2 * dst_stride + j), cmul_c(y[2], w2, INVERSE));
                    V::store(dp.add(3 * dst_stride + j), cmul_c(y[3], w3, INVERSE));
                    j += l;
                }

                if j < m {
                    let mask = V::tail_mask(m - j);
                    let y = bfly4_c(
                        V::load_masked(sp.add(j), mask),
                        V::load_masked(sp.add(m + j), mask),
                        V::load_masked(sp.add(2 * m + j), mask),
                        V::load_masked(sp.add(3 * m + j), mask),
                        one,
                        INVERSE,
                    );
                    let w1 = V::load_masked(tp.add(j), mask);
                    let w2 = V::load_masked(tp.add(m + j), mask);
                    let w3 = V::load_masked(tp.add(2 * m + j), mask);

                    V::store_masked(dp.add(j), y[0], mask);
                    V::store_masked(dp.add(dst_stride + j), cmul_c(y[1], w1, INVERSE), mask);
                    V::store_masked(dp.add(2 * dst_stride + j), cmul_c(y[2], w2, INVERSE), mask);
                    V::store_masked(dp.add(3 * dst_stride + j), cmul_c(y[3], w3, INVERSE), mask);
                }
            }
        }

        #[target_feature(enable = "avx512f")]
        pub(crate) unsafe fn dif_split_radix4(
            src: &[Complex<S>],
            dst: &mut [MaybeUninit<Complex<S>>],
            m: usize,
            dst_stride: usize,
            twiddles: &[Complex<S>],
            inverse: bool,
        ) {
            // SAFETY: `avx512f` enabled on caller.
            unsafe {
                if inverse {
                    dif_split_radix4_impl::<true>(src, dst, m, dst_stride, twiddles);
                } else {
                    dif_split_radix4_impl::<false>(src, dst, m, dst_stride, twiddles);
                }
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn dif_split_radix8_impl<const INVERSE: bool>(
            src: &[Complex<S>],
            dst: &mut [MaybeUninit<Complex<S>>],
            m: usize,
            dst_stride: usize,
            twiddles: &[Complex<S>],
        ) {
            assert!(
                src.len() >= 8 * m && dst.len() >= 7 * dst_stride + m && twiddles.len() >= 7 * m
            );

            let c_s = S::from_f64(core::f64::consts::FRAC_1_SQRT_2);
            let neg_c_s = -c_s;
            let l = V::CLANES;
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let tp = twiddles.as_ptr();

            // SAFETY: bounds asserted above; `avx512f` enabled.
            unsafe {
                let cv = V::splat_real(c_s);
                let c_alt = if INVERSE {
                    V::splat_pair(neg_c_s, c_s)
                } else {
                    V::splat_pair(c_s, neg_c_s)
                };
                let one = V::splat_real(S::ONE);
                let mut j = 0;

                while j + l <= m {
                    let v = [
                        V::load(sp.add(j)),
                        V::load(sp.add(m + j)),
                        V::load(sp.add(2 * m + j)),
                        V::load(sp.add(3 * m + j)),
                        V::load(sp.add(4 * m + j)),
                        V::load(sp.add(5 * m + j)),
                        V::load(sp.add(6 * m + j)),
                        V::load(sp.add(7 * m + j)),
                    ];
                    let y = bfly8_c(v, cv, c_alt, one, INVERSE);
                    V::store(dp.add(j), y[0]);
                    for (p, &yp) in y.iter().enumerate().skip(1) {
                        let w = V::load(tp.add((p - 1) * m + j));
                        V::store(dp.add(p * dst_stride + j), cmul_c(yp, w, INVERSE));
                    }
                    j += l;
                }

                if j < m {
                    let mask = V::tail_mask(m - j);
                    let v = [
                        V::load_masked(sp.add(j), mask),
                        V::load_masked(sp.add(m + j), mask),
                        V::load_masked(sp.add(2 * m + j), mask),
                        V::load_masked(sp.add(3 * m + j), mask),
                        V::load_masked(sp.add(4 * m + j), mask),
                        V::load_masked(sp.add(5 * m + j), mask),
                        V::load_masked(sp.add(6 * m + j), mask),
                        V::load_masked(sp.add(7 * m + j), mask),
                    ];
                    let y = bfly8_c(v, cv, c_alt, one, INVERSE);
                    V::store_masked(dp.add(j), y[0], mask);
                    for (p, &yp) in y.iter().enumerate().skip(1) {
                        let w = V::load_masked(tp.add((p - 1) * m + j), mask);
                        V::store_masked(dp.add(p * dst_stride + j), cmul_c(yp, w, INVERSE), mask);
                    }
                }
            }
        }

        #[target_feature(enable = "avx512f")]
        pub(crate) unsafe fn dif_split_radix8(
            src: &[Complex<S>],
            dst: &mut [MaybeUninit<Complex<S>>],
            m: usize,
            dst_stride: usize,
            twiddles: &[Complex<S>],
            inverse: bool,
        ) {
            // SAFETY: `avx512f` enabled on caller.
            unsafe {
                if inverse {
                    dif_split_radix8_impl::<true>(src, dst, m, dst_stride, twiddles);
                } else {
                    dif_split_radix8_impl::<false>(src, dst, m, dst_stride, twiddles);
                }
            }
        }
    };
}
