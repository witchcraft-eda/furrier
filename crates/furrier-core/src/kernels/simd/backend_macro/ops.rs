//! SIMD RFFT pack/unpack, DIF split-radix, pointwise, and NUFFT ES-kernel macro definitions.

macro_rules! define_simd_ops {
    ($(#[target_feature(enable = $feat:literal)])?) => {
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
    };
}
