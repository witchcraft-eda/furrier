//! Dedicated zero-`row_buf`, zero-spill AArch64 NEON vertical four-step kernels (`32x32`).

#![deny(unsafe_op_in_unsafe_fn)]

use super::*;

const W32_C1: f64 = 0.980_785_280_403_230_4;
const W32_S1: f64 = 0.195_090_322_016_128_25;
const W32_C2: f64 = 0.923_879_532_511_286_7;
const W32_S2: f64 = 0.382_683_432_365_089_8;
const W32_C3: f64 = 0.831_469_612_302_545_2;
const W32_S3: f64 = 0.555_570_233_019_602_2;
const W32_SQ: f64 = core::f64::consts::FRAC_1_SQRT_2;

/// Load 2 contiguous `Complex<f64>` via `LDP q, q` + `TRN1/TRN2` (higher throughput than `LD2` on Apple Silicon).
#[inline(always)]
unsafe fn load_c64x2(ptr: *const f64) -> (float64x2_t, float64x2_t) {
    unsafe {
        let a = vld1q_f64(ptr);
        let b = vld1q_f64(ptr.add(2));

        (vtrn1q_f64(a, b), vtrn2q_f64(a, b))
    }
}

/// Store 2 contiguous `Complex<f64>` via `TRN1/TRN2` + `STP q, q` (higher throughput than `ST2` on Apple Silicon).
#[inline(always)]
unsafe fn store_c64x2(ptr: *mut f64, re: float64x2_t, im: float64x2_t) {
    unsafe {
        vst1q_f64(ptr, vtrn1q_f64(re, im));
        vst1q_f64(ptr.add(2), vtrn2q_f64(re, im));
    }
}

/// Multiply `(ar, ai)` by `(c, +s)` when `INVERSE`, or `(c, -s)` when forward.
#[inline(always)]
unsafe fn cmul_pp_f64x2<const INVERSE: bool>(
    a: (float64x2_t, float64x2_t),
    c: float64x2_t,
    s: float64x2_t,
) -> (float64x2_t, float64x2_t) {
    unsafe {
        if INVERSE {
            (
                vfmsq_f64(vmulq_f64(a.0, c), a.1, s),
                vfmaq_f64(vmulq_f64(a.1, c), a.0, s),
            )
        } else {
            (
                vfmaq_f64(vmulq_f64(a.0, c), a.1, s),
                vfmsq_f64(vmulq_f64(a.1, c), a.0, s),
            )
        }
    }
}

/// Multiply `(ar, ai)` by `(-c, +s)` when `INVERSE`, or `(-c, -s)` when forward.
#[inline(always)]
unsafe fn cmul_np_f64x2<const INVERSE: bool>(
    a: (float64x2_t, float64x2_t),
    c: float64x2_t,
    s: float64x2_t,
) -> (float64x2_t, float64x2_t) {
    unsafe {
        if INVERSE {
            (
                vnegq_f64(vfmaq_f64(vmulq_f64(a.0, c), a.1, s)),
                vfmsq_f64(vmulq_f64(a.0, s), a.1, c),
            )
        } else {
            (
                vfmsq_f64(vmulq_f64(a.1, s), a.0, c),
                vnegq_f64(vfmaq_f64(vmulq_f64(a.1, c), a.0, s)),
            )
        }
    }
}

/// Multiply `(ar, ai)` by `(-c, -s)` when `INVERSE`, or `(-c, +s)` when forward.
#[inline(always)]
unsafe fn cmul_nn_f64x2<const INVERSE: bool>(
    a: (float64x2_t, float64x2_t),
    c: float64x2_t,
    s: float64x2_t,
) -> (float64x2_t, float64x2_t) {
    unsafe {
        if INVERSE {
            cmul_np_f64x2::<false>(a, c, s)
        } else {
            cmul_np_f64x2::<true>(a, c, s)
        }
    }
}

/// Multiply `(ar, ai)` by `W_8^1 = (sqrt(2)/2, +/- sqrt(2)/2)`.
#[inline(always)]
unsafe fn mul_w8_1_f64x2<const INVERSE: bool>(
    a: (float64x2_t, float64x2_t),
    sq: float64x2_t,
) -> (float64x2_t, float64x2_t) {
    unsafe {
        if INVERSE {
            (
                vmulq_f64(sq, vsubq_f64(a.0, a.1)),
                vmulq_f64(sq, vaddq_f64(a.1, a.0)),
            )
        } else {
            (
                vmulq_f64(sq, vaddq_f64(a.0, a.1)),
                vmulq_f64(sq, vsubq_f64(a.1, a.0)),
            )
        }
    }
}

/// Multiply `(ar, ai)` by `W_8^3 = (-sqrt(2)/2, +/- sqrt(2)/2)`.
#[inline(always)]
unsafe fn mul_w8_3_f64x2<const INVERSE: bool>(
    a: (float64x2_t, float64x2_t),
    sq: float64x2_t,
) -> (float64x2_t, float64x2_t) {
    unsafe {
        if INVERSE {
            (
                vnegq_f64(vmulq_f64(sq, vaddq_f64(a.0, a.1))),
                vmulq_f64(sq, vsubq_f64(a.0, a.1)),
            )
        } else {
            (
                vmulq_f64(sq, vsubq_f64(a.1, a.0)),
                vnegq_f64(vmulq_f64(sq, vaddq_f64(a.0, a.1))),
            )
        }
    }
}

/// Multiply `(ar, ai)` by `+/- i`.
#[inline(always)]
unsafe fn mul_i_f64x2<const INVERSE: bool>(
    a: (float64x2_t, float64x2_t),
) -> (float64x2_t, float64x2_t) {
    unsafe {
        if INVERSE {
            (vnegq_f64(a.1), a.0)
        } else {
            (a.1, vnegq_f64(a.0))
        }
    }
}

/// Apply compile-time folded `W_32^(k1 * c_sub)` twiddles to a radix-4 output `y[0..4]` and
/// store into `tmp[k1][c_sub]`, materializing only the constants needed by `C_SUB` to keep
/// live NEON register pressure strictly below 32.
#[inline(always)]
unsafe fn store_twiddled_r4_f64x2<const C_SUB: usize, const INVERSE: bool>(
    y: [(float64x2_t, float64x2_t); 4],
    tmp: &mut [[MaybeUninit<(float64x2_t, float64x2_t)>; 8]; 4],
) {
    tmp[0][C_SUB].write(y[0]);

    unsafe {
        match C_SUB {
            0 => {
                tmp[1][0].write(y[1]);
                tmp[2][0].write(y[2]);
                tmp[3][0].write(y[3]);
            }
            1 => {
                tmp[1][1].write(cmul_pp_f64x2::<INVERSE>(
                    y[1],
                    vdupq_n_f64(W32_C1),
                    vdupq_n_f64(W32_S1),
                ));
                tmp[2][1].write(cmul_pp_f64x2::<INVERSE>(
                    y[2],
                    vdupq_n_f64(W32_C2),
                    vdupq_n_f64(W32_S2),
                ));
                tmp[3][1].write(cmul_pp_f64x2::<INVERSE>(
                    y[3],
                    vdupq_n_f64(W32_C3),
                    vdupq_n_f64(W32_S3),
                ));
            }
            2 => {
                let c2 = vdupq_n_f64(W32_C2);
                let s2 = vdupq_n_f64(W32_S2);
                tmp[1][2].write(cmul_pp_f64x2::<INVERSE>(y[1], c2, s2));
                tmp[2][2].write(mul_w8_1_f64x2::<INVERSE>(y[2], vdupq_n_f64(W32_SQ)));
                tmp[3][2].write(cmul_pp_f64x2::<INVERSE>(y[3], s2, c2));
            }
            3 => {
                tmp[1][3].write(cmul_pp_f64x2::<INVERSE>(
                    y[1],
                    vdupq_n_f64(W32_C3),
                    vdupq_n_f64(W32_S3),
                ));
                tmp[2][3].write(cmul_pp_f64x2::<INVERSE>(
                    y[2],
                    vdupq_n_f64(W32_S2),
                    vdupq_n_f64(W32_C2),
                ));
                tmp[3][3].write(cmul_np_f64x2::<INVERSE>(
                    y[3],
                    vdupq_n_f64(W32_S1),
                    vdupq_n_f64(W32_C1),
                ));
            }
            4 => {
                let sq = vdupq_n_f64(W32_SQ);
                tmp[1][4].write(mul_w8_1_f64x2::<INVERSE>(y[1], sq));
                tmp[2][4].write(mul_i_f64x2::<INVERSE>(y[2]));
                tmp[3][4].write(mul_w8_3_f64x2::<INVERSE>(y[3], sq));
            }
            5 => {
                tmp[1][5].write(cmul_pp_f64x2::<INVERSE>(
                    y[1],
                    vdupq_n_f64(W32_S3),
                    vdupq_n_f64(W32_C3),
                ));
                tmp[2][5].write(cmul_np_f64x2::<INVERSE>(
                    y[2],
                    vdupq_n_f64(W32_S2),
                    vdupq_n_f64(W32_C2),
                ));
                tmp[3][5].write(cmul_np_f64x2::<INVERSE>(
                    y[3],
                    vdupq_n_f64(W32_C1),
                    vdupq_n_f64(W32_S1),
                ));
            }
            6 => {
                let c2 = vdupq_n_f64(W32_C2);
                let s2 = vdupq_n_f64(W32_S2);
                tmp[1][6].write(cmul_pp_f64x2::<INVERSE>(y[1], s2, c2));
                tmp[2][6].write(mul_w8_3_f64x2::<INVERSE>(y[2], vdupq_n_f64(W32_SQ)));
                tmp[3][6].write(cmul_nn_f64x2::<INVERSE>(y[3], c2, s2));
            }
            7 => {
                tmp[1][7].write(cmul_pp_f64x2::<INVERSE>(
                    y[1],
                    vdupq_n_f64(W32_S1),
                    vdupq_n_f64(W32_C1),
                ));
                tmp[2][7].write(cmul_np_f64x2::<INVERSE>(
                    y[2],
                    vdupq_n_f64(W32_C2),
                    vdupq_n_f64(W32_S2),
                ));
                tmp[3][7].write(cmul_nn_f64x2::<INVERSE>(
                    y[3],
                    vdupq_n_f64(W32_S3),
                    vdupq_n_f64(W32_C3),
                ));
            }
            _ => unreachable!(),
        }
    }
}

/// Run Stage 1 (`8x bfly4` + folded `W_32` twiddles) reading 2 columns of a 32x32 AoS buffer.
#[inline(always)]
unsafe fn bfly32_4x8_stage1_aos_f64x2<const INVERSE: bool>(
    in_ptr: *const f64,
    col: usize,
    tmp: &mut [[MaybeUninit<(float64x2_t, float64x2_t)>; 8]; 4],
) {
    unsafe {
        macro_rules! step {
            ($c_sub:literal) => {{
                let v0 = load_c64x2(in_ptr.add(2 * (32 * $c_sub + col)));
                let v1 = load_c64x2(in_ptr.add(2 * (32 * (8 + $c_sub) + col)));
                let v2 = load_c64x2(in_ptr.add(2 * (32 * (16 + $c_sub) + col)));
                let v3 = load_c64x2(in_ptr.add(2 * (32 * (24 + $c_sub) + col)));
                let y = bfly4_f64x2(v0.0, v0.1, v1.0, v1.1, v2.0, v2.1, v3.0, v3.1, INVERSE);
                store_twiddled_r4_f64x2::<$c_sub, INVERSE>(y, tmp);
            }};
        }

        step!(0);
        step!(1);
        step!(2);
        step!(3);
        step!(4);
        step!(5);
        step!(6);
        step!(7);
    }
}

/// Run Stage 1 (`8x bfly4` + folded `W_32` twiddles) reading 2 columns of a 32x32 split buffer.
#[inline(always)]
unsafe fn bfly32_4x8_stage1_split_f64x2<const INVERSE: bool>(
    rp: *const f64,
    ip: *const f64,
    col: usize,
    tmp: &mut [[MaybeUninit<(float64x2_t, float64x2_t)>; 8]; 4],
) {
    unsafe {
        macro_rules! step {
            ($c_sub:literal) => {{
                let o0 = 32 * $c_sub + col;
                let o1 = 32 * (8 + $c_sub) + col;
                let o2 = 32 * (16 + $c_sub) + col;
                let o3 = 32 * (24 + $c_sub) + col;
                let y = bfly4_f64x2(
                    vld1q_f64(rp.add(o0)),
                    vld1q_f64(ip.add(o0)),
                    vld1q_f64(rp.add(o1)),
                    vld1q_f64(ip.add(o1)),
                    vld1q_f64(rp.add(o2)),
                    vld1q_f64(ip.add(o2)),
                    vld1q_f64(rp.add(o3)),
                    vld1q_f64(ip.add(o3)),
                    INVERSE,
                );
                store_twiddled_r4_f64x2::<$c_sub, INVERSE>(y, tmp);
            }};
        }

        step!(0);
        step!(1);
        step!(2);
        step!(3);
        step!(4);
        step!(5);
        step!(6);
        step!(7);
    }
}

/// Run Stage 1 (`8x bfly4` + folded `W_32` twiddles) reading 2 adjacent rows of SoA scratch
/// directly via on-the-fly 2x2 NEON `vtrn` transposes (zero `row_buf` staging).
#[inline(always)]
unsafe fn bfly32_4x8_stage1_transposed_soa_f64x2<const INVERSE: bool>(
    sr_ptr: *const f64,
    si_ptr: *const f64,
    row_base: usize,
    s_stride: usize,
    tmp: &mut [[MaybeUninit<(float64x2_t, float64x2_t)>; 8]; 4],
) {
    unsafe {
        let sr0 = sr_ptr.add(row_base);
        let sr1 = sr_ptr.add(row_base + s_stride);
        let si0 = si_ptr.add(row_base);
        let si1 = si_ptr.add(row_base + s_stride);

        macro_rules! pair_step {
            ($c0:literal, $c1:literal) => {{
                let (a0r, b0r) = {
                    let x = vld1q_f64(sr0.add($c0));
                    let y = vld1q_f64(sr1.add($c0));
                    (vtrn1q_f64(x, y), vtrn2q_f64(x, y))
                };
                let (a0i, b0i) = {
                    let x = vld1q_f64(si0.add($c0));
                    let y = vld1q_f64(si1.add($c0));
                    (vtrn1q_f64(x, y), vtrn2q_f64(x, y))
                };
                let (a1r, b1r) = {
                    let x = vld1q_f64(sr0.add(8 + $c0));
                    let y = vld1q_f64(sr1.add(8 + $c0));
                    (vtrn1q_f64(x, y), vtrn2q_f64(x, y))
                };
                let (a1i, b1i) = {
                    let x = vld1q_f64(si0.add(8 + $c0));
                    let y = vld1q_f64(si1.add(8 + $c0));
                    (vtrn1q_f64(x, y), vtrn2q_f64(x, y))
                };
                let (a2r, b2r) = {
                    let x = vld1q_f64(sr0.add(16 + $c0));
                    let y = vld1q_f64(sr1.add(16 + $c0));
                    (vtrn1q_f64(x, y), vtrn2q_f64(x, y))
                };
                let (a2i, b2i) = {
                    let x = vld1q_f64(si0.add(16 + $c0));
                    let y = vld1q_f64(si1.add(16 + $c0));
                    (vtrn1q_f64(x, y), vtrn2q_f64(x, y))
                };
                let (a3r, b3r) = {
                    let x = vld1q_f64(sr0.add(24 + $c0));
                    let y = vld1q_f64(sr1.add(24 + $c0));
                    (vtrn1q_f64(x, y), vtrn2q_f64(x, y))
                };
                let (a3i, b3i) = {
                    let x = vld1q_f64(si0.add(24 + $c0));
                    let y = vld1q_f64(si1.add(24 + $c0));
                    (vtrn1q_f64(x, y), vtrn2q_f64(x, y))
                };

                let ya = bfly4_f64x2(a0r, a0i, a1r, a1i, a2r, a2i, a3r, a3i, INVERSE);
                store_twiddled_r4_f64x2::<$c0, INVERSE>(ya, tmp);

                let yb = bfly4_f64x2(b0r, b0i, b1r, b1i, b2r, b2i, b3r, b3i, INVERSE);
                store_twiddled_r4_f64x2::<$c1, INVERSE>(yb, tmp);
            }};
        }

        pair_step!(0, 1);
        pair_step!(2, 3);
        pair_step!(4, 5);
        pair_step!(6, 7);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn v4s_aos_32x32_f64_impl<const INVERSE: bool>(
    input: *const Complex<f64>,
    output: *mut Complex<f64>,
    scr_re: &mut [MaybeUninit<f64>],
    scr_im: &mut [MaybeUninit<f64>],
    s_stride: usize,
    tw_inter_re: &[f64],
    tw_inter_im: &[f64],
    scale: Option<f64>,
) {
    let in_ptr = input.cast::<f64>();
    let out_ptr = output.cast::<f64>();
    let sr_ptr = scr_re.as_mut_ptr().cast::<f64>();
    let si_ptr = scr_im.as_mut_ptr().cast::<f64>();
    let tir_ptr = tw_inter_re.as_ptr();
    let tii_ptr = tw_inter_im.as_ptr();

    let mut tmp: [[MaybeUninit<(float64x2_t, float64x2_t)>; 8]; 4] =
        [const { [const { MaybeUninit::uninit() }; 8] }; 4];

    // SAFETY: caller guarantees 1024-element `input`/`output`, `32 * s_stride` scratch, and 1024 twiddles.
    unsafe {
        // Pass 1: 32-pt column FFTs (4x8 zero-spill) -> inter-factor twiddles -> SoA scratch
        for c_pair in 0..16usize {
            let col = 2 * c_pair;
            bfly32_4x8_stage1_aos_f64x2::<INVERSE>(in_ptr, col, &mut tmp);

            for (r_sub, tmp_row) in tmp.iter().enumerate() {
                let row = [
                    tmp_row[0].assume_init(),
                    tmp_row[1].assume_init(),
                    tmp_row[2].assume_init(),
                    tmp_row[3].assume_init(),
                    tmp_row[4].assume_init(),
                    tmp_row[5].assume_init(),
                    tmp_row[6].assume_init(),
                    tmp_row[7].assume_init(),
                ];
                let out = bfly8_f64x2(row, INVERSE);

                for (k2, &val) in out.iter().enumerate() {
                    let k1 = r_sub + 4 * k2;

                    if r_sub == 0 && k2 == 0 {
                        vst1q_f64(sr_ptr.add(col), val.0);
                        vst1q_f64(si_ptr.add(col), val.1);
                    } else {
                        let off = 32 * k1 + col;
                        let wr = vld1q_f64(tir_ptr.add(off));
                        let wi = vld1q_f64(tii_ptr.add(off));
                        let (zr, zi) = cmul_dir_f64x2(val.0, val.1, wr, wi, INVERSE);
                        let dst_off = k1 * s_stride + col;
                        vst1q_f64(sr_ptr.add(dst_off), zr);
                        vst1q_f64(si_ptr.add(dst_off), zi);
                    }
                }
            }
        }

        // Pass 2: 32-pt row FFTs directly from SoA scratch with on-the-fly 2x2 transpose (zero `row_buf`)
        let sr = sr_ptr as *const f64;
        let si = si_ptr as *const f64;

        if let Some(sc) = scale {
            let sv = vdupq_n_f64(sc);

            for r_pair in 0..16usize {
                let r = 2 * r_pair;
                bfly32_4x8_stage1_transposed_soa_f64x2::<INVERSE>(
                    sr,
                    si,
                    r * s_stride,
                    s_stride,
                    &mut tmp,
                );

                for (r_sub, tmp_row) in tmp.iter().enumerate() {
                    let row = [
                        tmp_row[0].assume_init(),
                        tmp_row[1].assume_init(),
                        tmp_row[2].assume_init(),
                        tmp_row[3].assume_init(),
                        tmp_row[4].assume_init(),
                        tmp_row[5].assume_init(),
                        tmp_row[6].assume_init(),
                        tmp_row[7].assume_init(),
                    ];
                    let out = bfly8_f64x2(row, INVERSE);

                    for (k2, &(or, oi)) in out.iter().enumerate() {
                        let out_row = r_sub + 4 * k2;
                        store_c64x2(
                            out_ptr.add(2 * (32 * out_row + r)),
                            vmulq_f64(or, sv),
                            vmulq_f64(oi, sv),
                        );
                    }
                }
            }
        } else {
            for r_pair in 0..16usize {
                let r = 2 * r_pair;
                bfly32_4x8_stage1_transposed_soa_f64x2::<INVERSE>(
                    sr,
                    si,
                    r * s_stride,
                    s_stride,
                    &mut tmp,
                );

                for (r_sub, tmp_row) in tmp.iter().enumerate() {
                    let row = [
                        tmp_row[0].assume_init(),
                        tmp_row[1].assume_init(),
                        tmp_row[2].assume_init(),
                        tmp_row[3].assume_init(),
                        tmp_row[4].assume_init(),
                        tmp_row[5].assume_init(),
                        tmp_row[6].assume_init(),
                        tmp_row[7].assume_init(),
                    ];
                    let out = bfly8_f64x2(row, INVERSE);

                    for (k2, &(or, oi)) in out.iter().enumerate() {
                        let out_row = r_sub + 4 * k2;
                        store_c64x2(out_ptr.add(2 * (32 * out_row + r)), or, oi);
                    }
                }
            }
        }
    }
}

/// Zero-`row_buf`, zero-spill NEON 32x32 (`N = 1024`) AoS four-step `f64` kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn v4s_aos_32x32_f64(
    input: *const Complex<f64>,
    output: *mut Complex<f64>,
    scr_re: &mut [MaybeUninit<f64>],
    scr_im: &mut [MaybeUninit<f64>],
    s_stride: usize,
    tw_inter_re: &[f64],
    tw_inter_im: &[f64],
    inverse: bool,
    scale: Option<f64>,
) {
    debug_assert!(s_stride >= 32);
    debug_assert!(scr_re.len() >= 32 * s_stride && scr_im.len() >= 32 * s_stride);
    debug_assert!(tw_inter_re.len() >= 1024 && tw_inter_im.len() >= 1024);

    unsafe {
        if inverse {
            v4s_aos_32x32_f64_impl::<true>(
                input,
                output,
                scr_re,
                scr_im,
                s_stride,
                tw_inter_re,
                tw_inter_im,
                scale,
            );
        } else {
            v4s_aos_32x32_f64_impl::<false>(
                input,
                output,
                scr_re,
                scr_im,
                s_stride,
                tw_inter_re,
                tw_inter_im,
                scale,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn v4s_split_32x32_f64_impl<const INVERSE: bool>(
    re: &mut [f64],
    im: &mut [f64],
    scr_re: &mut [MaybeUninit<f64>],
    scr_im: &mut [MaybeUninit<f64>],
    s_stride: usize,
    tw_inter_re: &[f64],
    tw_inter_im: &[f64],
    scale: Option<f64>,
) {
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let sr_ptr = scr_re.as_mut_ptr().cast::<f64>();
    let si_ptr = scr_im.as_mut_ptr().cast::<f64>();
    let tir_ptr = tw_inter_re.as_ptr();
    let tii_ptr = tw_inter_im.as_ptr();

    let mut tmp: [[MaybeUninit<(float64x2_t, float64x2_t)>; 8]; 4] =
        [const { [const { MaybeUninit::uninit() }; 8] }; 4];

    // SAFETY: bounds checked by caller.
    unsafe {
        for c_pair in 0..16usize {
            let col = 2 * c_pair;
            bfly32_4x8_stage1_split_f64x2::<INVERSE>(rp, ip, col, &mut tmp);

            for (r_sub, tmp_row) in tmp.iter().enumerate() {
                let row = [
                    tmp_row[0].assume_init(),
                    tmp_row[1].assume_init(),
                    tmp_row[2].assume_init(),
                    tmp_row[3].assume_init(),
                    tmp_row[4].assume_init(),
                    tmp_row[5].assume_init(),
                    tmp_row[6].assume_init(),
                    tmp_row[7].assume_init(),
                ];
                let out = bfly8_f64x2(row, INVERSE);

                for (k2, &val) in out.iter().enumerate() {
                    let k1 = r_sub + 4 * k2;

                    if r_sub == 0 && k2 == 0 {
                        vst1q_f64(sr_ptr.add(col), val.0);
                        vst1q_f64(si_ptr.add(col), val.1);
                    } else {
                        let off = 32 * k1 + col;
                        let wr = vld1q_f64(tir_ptr.add(off));
                        let wi = vld1q_f64(tii_ptr.add(off));
                        let (zr, zi) = cmul_dir_f64x2(val.0, val.1, wr, wi, INVERSE);
                        let dst_off = k1 * s_stride + col;
                        vst1q_f64(sr_ptr.add(dst_off), zr);
                        vst1q_f64(si_ptr.add(dst_off), zi);
                    }
                }
            }
        }

        let sr = sr_ptr as *const f64;
        let si = si_ptr as *const f64;

        if let Some(sc) = scale {
            let sv = vdupq_n_f64(sc);

            for r_pair in 0..16usize {
                let r = 2 * r_pair;
                bfly32_4x8_stage1_transposed_soa_f64x2::<INVERSE>(
                    sr,
                    si,
                    r * s_stride,
                    s_stride,
                    &mut tmp,
                );

                for (r_sub, tmp_row) in tmp.iter().enumerate() {
                    let row = [
                        tmp_row[0].assume_init(),
                        tmp_row[1].assume_init(),
                        tmp_row[2].assume_init(),
                        tmp_row[3].assume_init(),
                        tmp_row[4].assume_init(),
                        tmp_row[5].assume_init(),
                        tmp_row[6].assume_init(),
                        tmp_row[7].assume_init(),
                    ];
                    let out = bfly8_f64x2(row, INVERSE);

                    for (k2, &(or, oi)) in out.iter().enumerate() {
                        let off = 32 * (r_sub + 4 * k2) + r;
                        vst1q_f64(rp.add(off), vmulq_f64(or, sv));
                        vst1q_f64(ip.add(off), vmulq_f64(oi, sv));
                    }
                }
            }
        } else {
            for r_pair in 0..16usize {
                let r = 2 * r_pair;
                bfly32_4x8_stage1_transposed_soa_f64x2::<INVERSE>(
                    sr,
                    si,
                    r * s_stride,
                    s_stride,
                    &mut tmp,
                );

                for (r_sub, tmp_row) in tmp.iter().enumerate() {
                    let row = [
                        tmp_row[0].assume_init(),
                        tmp_row[1].assume_init(),
                        tmp_row[2].assume_init(),
                        tmp_row[3].assume_init(),
                        tmp_row[4].assume_init(),
                        tmp_row[5].assume_init(),
                        tmp_row[6].assume_init(),
                        tmp_row[7].assume_init(),
                    ];
                    let out = bfly8_f64x2(row, INVERSE);

                    for (k2, &(or, oi)) in out.iter().enumerate() {
                        let off = 32 * (r_sub + 4 * k2) + r;
                        vst1q_f64(rp.add(off), or);
                        vst1q_f64(ip.add(off), oi);
                    }
                }
            }
        }
    }
}

/// Zero-`row_buf`, zero-spill NEON 32x32 (`N = 1024`) split-complex SoA four-step `f64` kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn v4s_split_32x32_f64(
    re: &mut [f64],
    im: &mut [f64],
    scr_re: &mut [MaybeUninit<f64>],
    scr_im: &mut [MaybeUninit<f64>],
    s_stride: usize,
    tw_inter_re: &[f64],
    tw_inter_im: &[f64],
    inverse: bool,
    scale: Option<f64>,
) {
    debug_assert!(re.len() >= 1024 && im.len() >= 1024);
    debug_assert!(s_stride >= 32);
    debug_assert!(scr_re.len() >= 32 * s_stride && scr_im.len() >= 32 * s_stride);
    debug_assert!(tw_inter_re.len() >= 1024 && tw_inter_im.len() >= 1024);

    unsafe {
        if inverse {
            v4s_split_32x32_f64_impl::<true>(
                re,
                im,
                scr_re,
                scr_im,
                s_stride,
                tw_inter_re,
                tw_inter_im,
                scale,
            );
        } else {
            v4s_split_32x32_f64_impl::<false>(
                re,
                im,
                scr_re,
                scr_im,
                s_stride,
                tw_inter_re,
                tw_inter_im,
                scale,
            );
        }
    }
}

// ========================================================================
// Zero-`row_buf` NEON 64x64 (`N = 4096`) Vertical Four-Step `f64` Kernels
// ========================================================================

/// Apply `tw64` (`W_64^(r_sub * c_sub)`) to a radix-8 output `y[0..8]` and write into `tmp[r_sub][c_sub]`.
#[inline(always)]
unsafe fn store_twiddled_r8_64_f64x2<const INVERSE: bool>(
    c_sub: usize,
    y: [(float64x2_t, float64x2_t); 8],
    twp: *const Complex<f64>,
    tmp: &mut [[MaybeUninit<(float64x2_t, float64x2_t)>; 8]; 8],
) {
    tmp[0][c_sub].write(y[0]);

    if c_sub == 0 {
        for (r_sub, &yr) in y.iter().enumerate().skip(1) {
            tmp[r_sub][0].write(yr);
        }
        return;
    }

    unsafe {
        for (r_sub, &yr) in y.iter().enumerate().skip(1) {
            let w = *twp.add((r_sub - 1) * 8 + c_sub);
            tmp[r_sub][c_sub].write(cmul_dir_f64x2(
                yr.0,
                yr.1,
                vdupq_n_f64(w.re),
                vdupq_n_f64(w.im),
                INVERSE,
            ));
        }
    }
}

/// Run Stage 1 of a 64-pt `8x8` FFT reading 2 adjacent rows of SoA scratch directly via
/// on-the-fly 2x2 NEON `vtrn` transposes (eliminates `2 KiB` `row_buf[64]` staging).
#[inline(always)]
unsafe fn bfly64_stage1_transposed_soa_f64x2<const INVERSE: bool>(
    sr_ptr: *const f64,
    si_ptr: *const f64,
    row_base: usize,
    s_stride: usize,
    twp: *const Complex<f64>,
    tmp: &mut [[MaybeUninit<(float64x2_t, float64x2_t)>; 8]; 8],
) {
    unsafe {
        let sr0 = sr_ptr.add(row_base);
        let sr1 = sr_ptr.add(row_base + s_stride);
        let si0 = si_ptr.add(row_base);
        let si1 = si_ptr.add(row_base + s_stride);

        for cp in 0..4usize {
            let c0 = 2 * cp;

            // Even column `c0` via `vtrn1q_f64`
            let mut x_even = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 8];
            for (k, slot) in x_even.iter_mut().enumerate() {
                let off = 8 * k + c0;
                *slot = (
                    vtrn1q_f64(vld1q_f64(sr0.add(off)), vld1q_f64(sr1.add(off))),
                    vtrn1q_f64(vld1q_f64(si0.add(off)), vld1q_f64(si1.add(off))),
                );
            }
            let y_even = bfly8_f64x2(x_even, INVERSE);
            store_twiddled_r8_64_f64x2::<INVERSE>(c0, y_even, twp, tmp);

            // Odd column `c0 + 1` via `vtrn2q_f64` (hits the exact same 4 L1d cache lines)
            let mut x_odd = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 8];
            for (k, slot) in x_odd.iter_mut().enumerate() {
                let off = 8 * k + c0;
                *slot = (
                    vtrn2q_f64(vld1q_f64(sr0.add(off)), vld1q_f64(sr1.add(off))),
                    vtrn2q_f64(vld1q_f64(si0.add(off)), vld1q_f64(si1.add(off))),
                );
            }
            let y_odd = bfly8_f64x2(x_odd, INVERSE);
            store_twiddled_r8_64_f64x2::<INVERSE>(c0 + 1, y_odd, twp, tmp);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn v4s_aos_64x64_f64_impl<const INVERSE: bool>(
    input: *const Complex<f64>,
    output: *mut Complex<f64>,
    scr_re: &mut [MaybeUninit<f64>],
    scr_im: &mut [MaybeUninit<f64>],
    s_stride: usize,
    tw64: &[Complex<f64>],
    tw_inter_re: &[f64],
    tw_inter_im: &[f64],
    scale: Option<f64>,
) {
    let in_ptr = input.cast::<f64>();
    let out_ptr = output.cast::<f64>();
    let sr_ptr = scr_re.as_mut_ptr().cast::<f64>();
    let si_ptr = scr_im.as_mut_ptr().cast::<f64>();
    let twp = tw64.as_ptr();
    let tir_ptr = tw_inter_re.as_ptr();
    let tii_ptr = tw_inter_im.as_ptr();

    let mut tmp: [[MaybeUninit<(float64x2_t, float64x2_t)>; 8]; 8] =
        [const { [const { MaybeUninit::uninit() }; 8] }; 8];

    // SAFETY: caller guarantees 4096-element `input`/`output`, `64 * s_stride` scratch, 56 `tw64`, 4096 inter twiddles.
    unsafe {
        // Pass 1: 64-pt column FFTs (2 cols wide) -> inter-factor twiddles -> SoA scratch
        for c_pair in 0..32usize {
            let col = 2 * c_pair;

            for c_sub in 0..8usize {
                let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 8];
                for (k, slot) in x.iter_mut().enumerate() {
                    let v = vld2q_f64(in_ptr.add(2 * (64 * (8 * k + c_sub) + col)));
                    *slot = (v.0, v.1);
                }

                let y = bfly8_f64x2(x, INVERSE);
                store_twiddled_r8_64_f64x2::<INVERSE>(c_sub, y, twp, &mut tmp);
            }

            for (r_sub, tmp_row) in tmp.iter().enumerate() {
                let row = [
                    tmp_row[0].assume_init(),
                    tmp_row[1].assume_init(),
                    tmp_row[2].assume_init(),
                    tmp_row[3].assume_init(),
                    tmp_row[4].assume_init(),
                    tmp_row[5].assume_init(),
                    tmp_row[6].assume_init(),
                    tmp_row[7].assume_init(),
                ];
                let out = bfly8_f64x2(row, INVERSE);

                for (k2, &val) in out.iter().enumerate() {
                    let k1 = r_sub + 8 * k2;

                    if r_sub == 0 && k2 == 0 {
                        vst1q_f64(sr_ptr.add(col), val.0);
                        vst1q_f64(si_ptr.add(col), val.1);
                    } else {
                        let off = 64 * k1 + col;
                        let wr = vld1q_f64(tir_ptr.add(off));
                        let wi = vld1q_f64(tii_ptr.add(off));
                        let (zr, zi) = cmul_dir_f64x2(val.0, val.1, wr, wi, INVERSE);
                        let dst_off = k1 * s_stride + col;
                        vst1q_f64(sr_ptr.add(dst_off), zr);
                        vst1q_f64(si_ptr.add(dst_off), zi);
                    }
                }
            }
        }

        // Pass 2: 64-pt row FFTs directly from SoA scratch (zero `row_buf[64]` staging)
        let sr = sr_ptr as *const f64;
        let si = si_ptr as *const f64;

        if let Some(sc) = scale {
            let sv = vdupq_n_f64(sc);

            for r_pair in 0..32usize {
                let r = 2 * r_pair;
                bfly64_stage1_transposed_soa_f64x2::<INVERSE>(
                    sr,
                    si,
                    r * s_stride,
                    s_stride,
                    twp,
                    &mut tmp,
                );

                for (r_sub, tmp_row) in tmp.iter().enumerate() {
                    let row = [
                        tmp_row[0].assume_init(),
                        tmp_row[1].assume_init(),
                        tmp_row[2].assume_init(),
                        tmp_row[3].assume_init(),
                        tmp_row[4].assume_init(),
                        tmp_row[5].assume_init(),
                        tmp_row[6].assume_init(),
                        tmp_row[7].assume_init(),
                    ];
                    let out = bfly8_f64x2(row, INVERSE);

                    for (k2, &(or, oi)) in out.iter().enumerate() {
                        let out_row = r_sub + 8 * k2;
                        vst2q_f64(
                            out_ptr.add(2 * (64 * out_row + r)),
                            float64x2x2_t(vmulq_f64(or, sv), vmulq_f64(oi, sv)),
                        );
                    }
                }
            }
        } else {
            for r_pair in 0..32usize {
                let r = 2 * r_pair;
                bfly64_stage1_transposed_soa_f64x2::<INVERSE>(
                    sr,
                    si,
                    r * s_stride,
                    s_stride,
                    twp,
                    &mut tmp,
                );

                for (r_sub, tmp_row) in tmp.iter().enumerate() {
                    let row = [
                        tmp_row[0].assume_init(),
                        tmp_row[1].assume_init(),
                        tmp_row[2].assume_init(),
                        tmp_row[3].assume_init(),
                        tmp_row[4].assume_init(),
                        tmp_row[5].assume_init(),
                        tmp_row[6].assume_init(),
                        tmp_row[7].assume_init(),
                    ];
                    let out = bfly8_f64x2(row, INVERSE);

                    for (k2, &(or, oi)) in out.iter().enumerate() {
                        let out_row = r_sub + 8 * k2;
                        vst2q_f64(out_ptr.add(2 * (64 * out_row + r)), float64x2x2_t(or, oi));
                    }
                }
            }
        }
    }
}

/// Zero-`row_buf` NEON 64x64 (`N = 4096`) AoS four-step `f64` kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn v4s_aos_64x64_f64(
    input: *const Complex<f64>,
    output: *mut Complex<f64>,
    scr_re: &mut [MaybeUninit<f64>],
    scr_im: &mut [MaybeUninit<f64>],
    s_stride: usize,
    tw64: &[Complex<f64>],
    tw_inter_re: &[f64],
    tw_inter_im: &[f64],
    inverse: bool,
    scale: Option<f64>,
) {
    debug_assert!(s_stride >= 64);
    debug_assert!(scr_re.len() >= 64 * s_stride && scr_im.len() >= 64 * s_stride);
    debug_assert!(tw64.len() >= 56 && tw_inter_re.len() >= 4096 && tw_inter_im.len() >= 4096);

    unsafe {
        if inverse {
            v4s_aos_64x64_f64_impl::<true>(
                input,
                output,
                scr_re,
                scr_im,
                s_stride,
                tw64,
                tw_inter_re,
                tw_inter_im,
                scale,
            );
        } else {
            v4s_aos_64x64_f64_impl::<false>(
                input,
                output,
                scr_re,
                scr_im,
                s_stride,
                tw64,
                tw_inter_re,
                tw_inter_im,
                scale,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn v4s_split_64x64_f64_impl<const INVERSE: bool>(
    re: &mut [f64],
    im: &mut [f64],
    scr_re: &mut [MaybeUninit<f64>],
    scr_im: &mut [MaybeUninit<f64>],
    s_stride: usize,
    tw64: &[Complex<f64>],
    tw_inter_re: &[f64],
    tw_inter_im: &[f64],
    scale: Option<f64>,
) {
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let sr_ptr = scr_re.as_mut_ptr().cast::<f64>();
    let si_ptr = scr_im.as_mut_ptr().cast::<f64>();
    let twp = tw64.as_ptr();
    let tir_ptr = tw_inter_re.as_ptr();
    let tii_ptr = tw_inter_im.as_ptr();

    let mut tmp: [[MaybeUninit<(float64x2_t, float64x2_t)>; 8]; 8] =
        [const { [const { MaybeUninit::uninit() }; 8] }; 8];

    // SAFETY: bounds checked by caller.
    unsafe {
        for c_pair in 0..32usize {
            let col = 2 * c_pair;

            for c_sub in 0..8usize {
                let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 8];
                for (k, slot) in x.iter_mut().enumerate() {
                    let off = 64 * (8 * k + c_sub) + col;
                    *slot = (vld1q_f64(rp.add(off)), vld1q_f64(ip.add(off)));
                }

                let y = bfly8_f64x2(x, INVERSE);
                store_twiddled_r8_64_f64x2::<INVERSE>(c_sub, y, twp, &mut tmp);
            }

            for (r_sub, tmp_row) in tmp.iter().enumerate() {
                let row = [
                    tmp_row[0].assume_init(),
                    tmp_row[1].assume_init(),
                    tmp_row[2].assume_init(),
                    tmp_row[3].assume_init(),
                    tmp_row[4].assume_init(),
                    tmp_row[5].assume_init(),
                    tmp_row[6].assume_init(),
                    tmp_row[7].assume_init(),
                ];
                let out = bfly8_f64x2(row, INVERSE);

                for (k2, &val) in out.iter().enumerate() {
                    let k1 = r_sub + 8 * k2;

                    if r_sub == 0 && k2 == 0 {
                        vst1q_f64(sr_ptr.add(col), val.0);
                        vst1q_f64(si_ptr.add(col), val.1);
                    } else {
                        let off = 64 * k1 + col;
                        let wr = vld1q_f64(tir_ptr.add(off));
                        let wi = vld1q_f64(tii_ptr.add(off));
                        let (zr, zi) = cmul_dir_f64x2(val.0, val.1, wr, wi, INVERSE);
                        let dst_off = k1 * s_stride + col;
                        vst1q_f64(sr_ptr.add(dst_off), zr);
                        vst1q_f64(si_ptr.add(dst_off), zi);
                    }
                }
            }
        }

        let sr = sr_ptr as *const f64;
        let si = si_ptr as *const f64;

        if let Some(sc) = scale {
            let sv = vdupq_n_f64(sc);

            for r_pair in 0..32usize {
                let r = 2 * r_pair;
                bfly64_stage1_transposed_soa_f64x2::<INVERSE>(
                    sr,
                    si,
                    r * s_stride,
                    s_stride,
                    twp,
                    &mut tmp,
                );

                for (r_sub, tmp_row) in tmp.iter().enumerate() {
                    let row = [
                        tmp_row[0].assume_init(),
                        tmp_row[1].assume_init(),
                        tmp_row[2].assume_init(),
                        tmp_row[3].assume_init(),
                        tmp_row[4].assume_init(),
                        tmp_row[5].assume_init(),
                        tmp_row[6].assume_init(),
                        tmp_row[7].assume_init(),
                    ];
                    let out = bfly8_f64x2(row, INVERSE);

                    for (k2, &(or, oi)) in out.iter().enumerate() {
                        let off = 64 * (r_sub + 8 * k2) + r;
                        vst1q_f64(rp.add(off), vmulq_f64(or, sv));
                        vst1q_f64(ip.add(off), vmulq_f64(oi, sv));
                    }
                }
            }
        } else {
            for r_pair in 0..32usize {
                let r = 2 * r_pair;
                bfly64_stage1_transposed_soa_f64x2::<INVERSE>(
                    sr,
                    si,
                    r * s_stride,
                    s_stride,
                    twp,
                    &mut tmp,
                );

                for (r_sub, tmp_row) in tmp.iter().enumerate() {
                    let row = [
                        tmp_row[0].assume_init(),
                        tmp_row[1].assume_init(),
                        tmp_row[2].assume_init(),
                        tmp_row[3].assume_init(),
                        tmp_row[4].assume_init(),
                        tmp_row[5].assume_init(),
                        tmp_row[6].assume_init(),
                        tmp_row[7].assume_init(),
                    ];
                    let out = bfly8_f64x2(row, INVERSE);

                    for (k2, &(or, oi)) in out.iter().enumerate() {
                        let off = 64 * (r_sub + 8 * k2) + r;
                        vst1q_f64(rp.add(off), or);
                        vst1q_f64(ip.add(off), oi);
                    }
                }
            }
        }
    }
}

/// Zero-`row_buf` NEON 64x64 (`N = 4096`) split-complex SoA four-step `f64` kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn v4s_split_64x64_f64(
    re: &mut [f64],
    im: &mut [f64],
    scr_re: &mut [MaybeUninit<f64>],
    scr_im: &mut [MaybeUninit<f64>],
    s_stride: usize,
    tw64: &[Complex<f64>],
    tw_inter_re: &[f64],
    tw_inter_im: &[f64],
    inverse: bool,
    scale: Option<f64>,
) {
    debug_assert!(re.len() >= 4096 && im.len() >= 4096);
    debug_assert!(s_stride >= 64);
    debug_assert!(scr_re.len() >= 64 * s_stride && scr_im.len() >= 64 * s_stride);
    debug_assert!(tw64.len() >= 56 && tw_inter_re.len() >= 4096 && tw_inter_im.len() >= 4096);

    unsafe {
        if inverse {
            v4s_split_64x64_f64_impl::<true>(
                re,
                im,
                scr_re,
                scr_im,
                s_stride,
                tw64,
                tw_inter_re,
                tw_inter_im,
                scale,
            );
        } else {
            v4s_split_64x64_f64_impl::<false>(
                re,
                im,
                scr_re,
                scr_im,
                s_stride,
                tw64,
                tw_inter_re,
                tw_inter_im,
                scale,
            );
        }
    }
}
