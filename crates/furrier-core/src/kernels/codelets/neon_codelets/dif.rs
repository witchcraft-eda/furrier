//! Cache-line-tiled AArch64 NEON DIF split-radix-4 and radix-8 `f64` kernels.
//!
//! Computes higher twiddle powers `W^2..W^7` in registers from `w1 = twiddles[0..m]` (cutting
//! twiddle table footprint by 3x–7x and eliminating 7-way L1d cache-set aliasing) and stages
//! 8-element (128-byte cache line) blocks for radix-8 so `src` reads and `dst` writes never
//! evict each other from 8-way L1d sets.

#![deny(unsafe_op_in_unsafe_fn)]

use super::*;

#[inline(always)]
unsafe fn csqr_f64x2(r: float64x2_t, i: float64x2_t) -> (float64x2_t, float64x2_t) {
    unsafe {
        (
            vfmsq_f64(vmulq_f64(r, r), i, i),
            vmulq_f64(vaddq_f64(r, r), i),
        )
    }
}

#[inline(always)]
unsafe fn cmul_fwd_f64x2(
    ar: float64x2_t,
    ai: float64x2_t,
    br: float64x2_t,
    bi: float64x2_t,
) -> (float64x2_t, float64x2_t) {
    unsafe {
        (
            vfmsq_f64(vmulq_f64(ar, br), ai, bi),
            vfmaq_f64(vmulq_f64(ai, br), ar, bi),
        )
    }
}

#[inline(always)]
unsafe fn dif_split_radix8_f64_impl<const INVERSE: bool>(
    src: &[Complex<f64>],
    dst: &mut [MaybeUninit<Complex<f64>>],
    m: usize,
    dst_stride: usize,
    twiddles: &[Complex<f64>],
) {
    assert!(src.len() >= 8 * m && dst.len() >= 7 * dst_stride + m && twiddles.len() >= 7 * m);

    let sp = src.as_ptr().cast::<f64>();
    let dp = dst.as_mut_ptr().cast::<f64>();
    let tp = twiddles.as_ptr().cast::<f64>();
    let m2 = 2 * m;
    let ds2 = 2 * dst_stride;

    let mut w_buf = [(unsafe { vdupq_n_f64(0.0) }, unsafe { vdupq_n_f64(0.0) }); 4];
    let mut tile: [[MaybeUninit<(float64x2_t, float64x2_t)>; 4]; 8] =
        [const { [const { MaybeUninit::uninit() }; 4] }; 8];

    // SAFETY: bounds checked above; `j0 + 8 <= m` guarantees every 8-element cache-line tile is in bounds.
    unsafe {
        let mut j0 = 0usize;

        while j0 + 8 <= m {
            for (s, w_slot) in w_buf.iter_mut().enumerate() {
                let w = vld2q_f64(tp.add(2 * (j0 + 2 * s)));
                *w_slot = if INVERSE {
                    (w.0, vnegq_f64(w.1))
                } else {
                    (w.0, w.1)
                };
            }

            for (s, &(w1r, w1i)) in w_buf.iter().enumerate() {
                let off = 2 * (j0 + 2 * s);
                let v0 = vld2q_f64(sp.add(off));
                let v1 = vld2q_f64(sp.add(m2 + off));
                let v2 = vld2q_f64(sp.add(2 * m2 + off));
                let v3 = vld2q_f64(sp.add(3 * m2 + off));
                let v4 = vld2q_f64(sp.add(4 * m2 + off));
                let v5 = vld2q_f64(sp.add(5 * m2 + off));
                let v6 = vld2q_f64(sp.add(6 * m2 + off));
                let v7 = vld2q_f64(sp.add(7 * m2 + off));

                let y = bfly8_f64x2(
                    [
                        (v0.0, v0.1),
                        (v1.0, v1.1),
                        (v2.0, v2.1),
                        (v3.0, v3.1),
                        (v4.0, v4.1),
                        (v5.0, v5.1),
                        (v6.0, v6.1),
                        (v7.0, v7.1),
                    ],
                    INVERSE,
                );

                let (w2r, w2i) = csqr_f64x2(w1r, w1i);
                let (w3r, w3i) = cmul_fwd_f64x2(w1r, w1i, w2r, w2i);
                let (w4r, w4i) = csqr_f64x2(w2r, w2i);
                let (w5r, w5i) = cmul_fwd_f64x2(w1r, w1i, w4r, w4i);
                let (w6r, w6i) = cmul_fwd_f64x2(w2r, w2i, w4r, w4i);
                let (w7r, w7i) = cmul_fwd_f64x2(w3r, w3i, w4r, w4i);

                tile[0][s].write(y[0]);
                tile[1][s].write(cmul_fwd_f64x2(y[1].0, y[1].1, w1r, w1i));
                tile[2][s].write(cmul_fwd_f64x2(y[2].0, y[2].1, w2r, w2i));
                tile[3][s].write(cmul_fwd_f64x2(y[3].0, y[3].1, w3r, w3i));
                tile[4][s].write(cmul_fwd_f64x2(y[4].0, y[4].1, w4r, w4i));
                tile[5][s].write(cmul_fwd_f64x2(y[5].0, y[5].1, w5r, w5i));
                tile[6][s].write(cmul_fwd_f64x2(y[6].0, y[6].1, w6r, w6i));
                tile[7][s].write(cmul_fwd_f64x2(y[7].0, y[7].1, w7r, w7i));
            }

            for (p, row) in tile.iter().enumerate() {
                let dst_row = dp.add(p * ds2 + 2 * j0);
                let a0 = row[0].assume_init();
                let a1 = row[1].assume_init();
                let a2 = row[2].assume_init();
                let a3 = row[3].assume_init();

                vst2q_f64(dst_row, float64x2x2_t(a0.0, a0.1));
                vst2q_f64(dst_row.add(4), float64x2x2_t(a1.0, a1.1));
                vst2q_f64(dst_row.add(8), float64x2x2_t(a2.0, a2.1));
                vst2q_f64(dst_row.add(12), float64x2x2_t(a3.0, a3.1));
            }

            j0 += 8;
        }

        let mut j = j0;

        while j + 2 <= m {
            let off = 2 * j;
            let v0 = vld2q_f64(sp.add(off));
            let v1 = vld2q_f64(sp.add(m2 + off));
            let v2 = vld2q_f64(sp.add(2 * m2 + off));
            let v3 = vld2q_f64(sp.add(3 * m2 + off));
            let v4 = vld2q_f64(sp.add(4 * m2 + off));
            let v5 = vld2q_f64(sp.add(5 * m2 + off));
            let v6 = vld2q_f64(sp.add(6 * m2 + off));
            let v7 = vld2q_f64(sp.add(7 * m2 + off));

            let y = bfly8_f64x2(
                [
                    (v0.0, v0.1),
                    (v1.0, v1.1),
                    (v2.0, v2.1),
                    (v3.0, v3.1),
                    (v4.0, v4.1),
                    (v5.0, v5.1),
                    (v6.0, v6.1),
                    (v7.0, v7.1),
                ],
                INVERSE,
            );

            let w_raw = vld2q_f64(tp.add(off));
            let (w1r, w1i) = if INVERSE {
                (w_raw.0, vnegq_f64(w_raw.1))
            } else {
                (w_raw.0, w_raw.1)
            };
            let (w2r, w2i) = csqr_f64x2(w1r, w1i);
            let (w3r, w3i) = cmul_fwd_f64x2(w1r, w1i, w2r, w2i);
            let (w4r, w4i) = csqr_f64x2(w2r, w2i);
            let (w5r, w5i) = cmul_fwd_f64x2(w1r, w1i, w4r, w4i);
            let (w6r, w6i) = cmul_fwd_f64x2(w2r, w2i, w4r, w4i);
            let (w7r, w7i) = cmul_fwd_f64x2(w3r, w3i, w4r, w4i);

            let z1 = cmul_fwd_f64x2(y[1].0, y[1].1, w1r, w1i);
            let z2 = cmul_fwd_f64x2(y[2].0, y[2].1, w2r, w2i);
            let z3 = cmul_fwd_f64x2(y[3].0, y[3].1, w3r, w3i);
            let z4 = cmul_fwd_f64x2(y[4].0, y[4].1, w4r, w4i);
            let z5 = cmul_fwd_f64x2(y[5].0, y[5].1, w5r, w5i);
            let z6 = cmul_fwd_f64x2(y[6].0, y[6].1, w6r, w6i);
            let z7 = cmul_fwd_f64x2(y[7].0, y[7].1, w7r, w7i);

            vst2q_f64(dp.add(off), float64x2x2_t(y[0].0, y[0].1));
            vst2q_f64(dp.add(ds2 + off), float64x2x2_t(z1.0, z1.1));
            vst2q_f64(dp.add(2 * ds2 + off), float64x2x2_t(z2.0, z2.1));
            vst2q_f64(dp.add(3 * ds2 + off), float64x2x2_t(z3.0, z3.1));
            vst2q_f64(dp.add(4 * ds2 + off), float64x2x2_t(z4.0, z4.1));
            vst2q_f64(dp.add(5 * ds2 + off), float64x2x2_t(z5.0, z5.1));
            vst2q_f64(dp.add(6 * ds2 + off), float64x2x2_t(z6.0, z6.1));
            vst2q_f64(dp.add(7 * ds2 + off), float64x2x2_t(z7.0, z7.1));

            j += 2;
        }

        if j < m {
            let c_s = core::f64::consts::FRAC_1_SQRT_2;
            let y = crate::kernels::portable::radix8_butterfly(
                src[j],
                src[m + j],
                src[2 * m + j],
                src[3 * m + j],
                src[4 * m + j],
                src[5 * m + j],
                src[6 * m + j],
                src[7 * m + j],
                c_s,
                -c_s,
                INVERSE,
            );

            dst[j].write(y[0]);

            for p in 1..8usize {
                dst[p * dst_stride + j].write(crate::kernels::portable::cmul_dir(
                    y[p],
                    twiddles[(p - 1) * m + j],
                    INVERSE,
                ));
            }
        }
    }
}

/// Cache-line-tiled NEON DIF split-radix-8 `f64` kernel.
#[inline]
pub(crate) fn dif_split_radix8_f64(
    src: &[Complex<f64>],
    dst: &mut [MaybeUninit<Complex<f64>>],
    m: usize,
    dst_stride: usize,
    twiddles: &[Complex<f64>],
    inverse: bool,
) {
    // SAFETY: NEON is mandatory on `aarch64`; bounds are asserted inside the implementation.
    unsafe {
        if inverse {
            dif_split_radix8_f64_impl::<true>(src, dst, m, dst_stride, twiddles);
        } else {
            dif_split_radix8_f64_impl::<false>(src, dst, m, dst_stride, twiddles);
        }
    }
}

#[inline(always)]
unsafe fn dif_split_radix4_f64_impl<const INVERSE: bool>(
    src: &[Complex<f64>],
    dst: &mut [MaybeUninit<Complex<f64>>],
    m: usize,
    dst_stride: usize,
    twiddles: &[Complex<f64>],
) {
    assert!(src.len() >= 4 * m && dst.len() >= 3 * dst_stride + m && twiddles.len() >= 3 * m);

    let sp = src.as_ptr().cast::<f64>();
    let dp = dst.as_mut_ptr().cast::<f64>();
    let tp = twiddles.as_ptr().cast::<f64>();
    let m2 = 2 * m;
    let ds2 = 2 * dst_stride;

    // SAFETY: bounds checked above.
    unsafe {
        let mut j = 0usize;

        while j + 2 <= m {
            let off = 2 * j;
            let v0 = vld2q_f64(sp.add(off));
            let v1 = vld2q_f64(sp.add(m2 + off));
            let v2 = vld2q_f64(sp.add(2 * m2 + off));
            let v3 = vld2q_f64(sp.add(3 * m2 + off));

            let y = bfly4_f64x2(v0.0, v0.1, v1.0, v1.1, v2.0, v2.1, v3.0, v3.1, INVERSE);

            let w_raw = vld2q_f64(tp.add(off));
            let (w1r, w1i) = if INVERSE {
                (w_raw.0, vnegq_f64(w_raw.1))
            } else {
                (w_raw.0, w_raw.1)
            };
            let (w2r, w2i) = csqr_f64x2(w1r, w1i);
            let (w3r, w3i) = cmul_fwd_f64x2(w1r, w1i, w2r, w2i);

            let z1 = cmul_fwd_f64x2(y[1].0, y[1].1, w1r, w1i);
            let z2 = cmul_fwd_f64x2(y[2].0, y[2].1, w2r, w2i);
            let z3 = cmul_fwd_f64x2(y[3].0, y[3].1, w3r, w3i);

            vst2q_f64(dp.add(off), float64x2x2_t(y[0].0, y[0].1));
            vst2q_f64(dp.add(ds2 + off), float64x2x2_t(z1.0, z1.1));
            vst2q_f64(dp.add(2 * ds2 + off), float64x2x2_t(z2.0, z2.1));
            vst2q_f64(dp.add(3 * ds2 + off), float64x2x2_t(z3.0, z3.1));

            j += 2;
        }

        if j < m {
            let v0 = src[j];
            let v1 = src[m + j];
            let v2 = src[2 * m + j];
            let v3 = src[3 * m + j];

            let t0 = v0 + v2;
            let t1 = v0 - v2;
            let t2 = v1 + v3;
            let t3 = v1 - v3;
            let rot = if INVERSE {
                Complex::new(-t3.im, t3.re)
            } else {
                Complex::new(t3.im, -t3.re)
            };

            dst[j].write(t0 + t2);
            dst[dst_stride + j].write(crate::kernels::portable::cmul_dir(
                t1 + rot,
                twiddles[j],
                INVERSE,
            ));
            dst[2 * dst_stride + j].write(crate::kernels::portable::cmul_dir(
                t0 - t2,
                twiddles[m + j],
                INVERSE,
            ));
            dst[3 * dst_stride + j].write(crate::kernels::portable::cmul_dir(
                t1 - rot,
                twiddles[2 * m + j],
                INVERSE,
            ));
        }
    }
}

/// Low-footprint NEON DIF split-radix-4 `f64` kernel (computes `W^2, W^3` from `W^1`).
#[inline]
pub(crate) fn dif_split_radix4_f64(
    src: &[Complex<f64>],
    dst: &mut [MaybeUninit<Complex<f64>>],
    m: usize,
    dst_stride: usize,
    twiddles: &[Complex<f64>],
    inverse: bool,
) {
    // SAFETY: NEON is mandatory on `aarch64`; bounds are asserted inside the implementation.
    unsafe {
        if inverse {
            dif_split_radix4_f64_impl::<true>(src, dst, m, dst_stride, twiddles);
        } else {
            dif_split_radix4_f64_impl::<false>(src, dst, m, dst_stride, twiddles);
        }
    }
}
