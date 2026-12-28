//! Shared AArch64 NEON helpers for fused small-N RFFT/IRFFT codelets.

#![deny(unsafe_op_in_unsafe_fn)]

use super::*;

// ========================================================================
// Fused Small-N RFFT / IRFFT NEON Codelets (N = 16, 32, 64, 128, 256)
// ========================================================================

#[inline(always)]
unsafe fn rev_f64x2(v: float64x2_t) -> float64x2_t {
    unsafe { vextq_f64::<1>(v, v) }
}

#[inline(always)]
unsafe fn rev_f32x4(v: float32x4_t) -> float32x4_t {
    unsafe {
        let r = vrev64q_f32(v);
        vextq_f32::<2>(r, r)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn rfft_unpack_pair_f64x2(
    ar: float64x2_t,
    ai: float64x2_t,
    br: float64x2_t,
    bi: float64x2_t,
    wr: float64x2_t,
    wi: float64x2_t,
    half_v: float64x2_t,
) -> (float64x2_t, float64x2_t, float64x2_t, float64x2_t) {
    unsafe {
        let er = vmulq_f64(vaddq_f64(ar, br), half_v);
        let ei = vmulq_f64(vsubq_f64(ai, bi), half_v);
        let or = vmulq_f64(vaddq_f64(ai, bi), half_v);
        let oi = vmulq_f64(vsubq_f64(br, ar), half_v);
        let (twr, twi) = cmul_dir_f64x2(or, oi, wr, wi, false);

        (
            vaddq_f64(er, twr),
            vaddq_f64(ei, twi),
            vsubq_f64(er, twr),
            vsubq_f64(twi, ei),
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn rfft_unpack_pair_f32x4(
    ar: float32x4_t,
    ai: float32x4_t,
    br: float32x4_t,
    bi: float32x4_t,
    wr: float32x4_t,
    wi: float32x4_t,
    half_v: float32x4_t,
) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
    unsafe {
        let er = vmulq_f32(vaddq_f32(ar, br), half_v);
        let ei = vmulq_f32(vsubq_f32(ai, bi), half_v);
        let or = vmulq_f32(vaddq_f32(ai, bi), half_v);
        let oi = vmulq_f32(vsubq_f32(br, ar), half_v);
        let (twr, twi) = cmul_dir_f32x4(or, oi, wr, wi, false);

        (
            vaddq_f32(er, twr),
            vaddq_f32(ei, twi),
            vsubq_f32(er, twr),
            vsubq_f32(twi, ei),
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn rfft_pack_pair_f64x2<const SCALED: bool>(
    ar: float64x2_t,
    ai: float64x2_t,
    br: float64x2_t,
    bi: float64x2_t,
    wr: float64x2_t,
    wi: float64x2_t,
    sv: float64x2_t,
) -> (float64x2_t, float64x2_t, float64x2_t, float64x2_t) {
    unsafe {
        let sum_r = vaddq_f64(ar, br);
        let sum_i = vsubq_f64(ai, bi);
        let diff_r = vsubq_f64(ar, br);
        let diff_i = vaddq_f64(ai, bi);
        let (rot_r, rot_i) = cmul_dir_f64x2(diff_r, diff_i, wr, wi, true);

        let kr = vsubq_f64(sum_r, rot_i);
        let ki = vaddq_f64(sum_i, rot_r);
        let mkr = vaddq_f64(sum_r, rot_i);
        let mki = vsubq_f64(rot_r, sum_i);

        if SCALED {
            (
                vmulq_f64(kr, sv),
                vmulq_f64(ki, sv),
                vmulq_f64(mkr, sv),
                vmulq_f64(mki, sv),
            )
        } else {
            (kr, ki, mkr, mki)
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn rfft_pack_pair_f32x4<const SCALED: bool>(
    ar: float32x4_t,
    ai: float32x4_t,
    br: float32x4_t,
    bi: float32x4_t,
    wr: float32x4_t,
    wi: float32x4_t,
    sv: float32x4_t,
) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
    unsafe {
        let sum_r = vaddq_f32(ar, br);
        let sum_i = vsubq_f32(ai, bi);
        let diff_r = vsubq_f32(ar, br);
        let diff_i = vaddq_f32(ai, bi);
        let (rot_r, rot_i) = cmul_dir_f32x4(diff_r, diff_i, wr, wi, true);

        let kr = vsubq_f32(sum_r, rot_i);
        let ki = vaddq_f32(sum_i, rot_r);
        let mkr = vaddq_f32(sum_r, rot_i);
        let mki = vsubq_f32(rot_r, sum_i);

        if SCALED {
            (
                vmulq_f32(kr, sv),
                vmulq_f32(ki, sv),
                vmulq_f32(mkr, sv),
                vmulq_f32(mki, sv),
            )
        } else {
            (kr, ki, mkr, mki)
        }
    }
}

/// In-register 8-point `f64` FFT over 4 pairs `v[i] = [z_{2i}, z_{2i+1}]`.
#[inline(always)]
unsafe fn bfly8_inreg_f64(
    v: [(float64x2_t, float64x2_t); 4],
    inverse: bool,
) -> [(float64x2_t, float64x2_t); 4] {
    unsafe {
        let y = bfly4_f64x2(
            v[0].0, v[0].1, v[1].0, v[1].1, v[2].0, v[2].1, v[3].0, v[3].1, inverse,
        );

        let e01 = (vtrn1q_f64(y[0].0, y[1].0), vtrn1q_f64(y[0].1, y[1].1));
        let o01 = (vtrn2q_f64(y[0].0, y[1].0), vtrn2q_f64(y[0].1, y[1].1));
        let e23 = (vtrn1q_f64(y[2].0, y[3].0), vtrn1q_f64(y[2].1, y[3].1));
        let o23 = (vtrn2q_f64(y[2].0, y[3].0), vtrn2q_f64(y[2].1, y[3].1));

        let sq = core::f64::consts::FRAC_1_SQRT_2;
        let sgn = if inverse { 1.0_f64 } else { -1.0_f64 };

        let w01_r = [1.0_f64, sq];
        let w01_i = [0.0_f64, sgn * sq];
        let w23_r = [0.0_f64, -sq];
        let w23_i = [sgn, sgn * sq];

        let t01 = cmul_dir_f64x2(
            o01.0,
            o01.1,
            vld1q_f64(w01_r.as_ptr()),
            vld1q_f64(w01_i.as_ptr()),
            false,
        );
        let t23 = cmul_dir_f64x2(
            o23.0,
            o23.1,
            vld1q_f64(w23_r.as_ptr()),
            vld1q_f64(w23_i.as_ptr()),
            false,
        );

        [
            (vaddq_f64(e01.0, t01.0), vaddq_f64(e01.1, t01.1)),
            (vaddq_f64(e23.0, t23.0), vaddq_f64(e23.1, t23.1)),
            (vsubq_f64(e01.0, t01.0), vsubq_f64(e01.1, t01.1)),
            (vsubq_f64(e23.0, t23.0), vsubq_f64(e23.1, t23.1)),
        ]
    }
}

/// In-register 8-point `f32` DIF FFT over `a = z[0..4]`, `b = z[4..8]`.
#[inline(always)]
unsafe fn bfly8_inreg_f32(
    a: (float32x4_t, float32x4_t),
    b: (float32x4_t, float32x4_t),
    inverse: bool,
) -> [(float32x4_t, float32x4_t); 2] {
    unsafe {
        let sq = core::f64::consts::FRAC_1_SQRT_2 as f32;
        let sgn = if inverse { 1.0_f32 } else { -1.0_f32 };

        let ur = vaddq_f32(a.0, b.0);
        let ui = vaddq_f32(a.1, b.1);
        let dr = vsubq_f32(a.0, b.0);
        let di = vsubq_f32(a.1, b.1);

        let wr = [1.0_f32, sq, 0.0, -sq];
        let wi = [0.0_f32, sgn * sq, sgn, sgn * sq];
        let (vr, vi) = cmul_dir_f32x4(
            dr,
            di,
            vld1q_f32(wr.as_ptr()),
            vld1q_f32(wi.as_ptr()),
            false,
        );

        let lo_r = vreinterpretq_f32_f64(vtrn1q_f64(
            vreinterpretq_f64_f32(ur),
            vreinterpretq_f64_f32(vr),
        ));
        let lo_i = vreinterpretq_f32_f64(vtrn1q_f64(
            vreinterpretq_f64_f32(ui),
            vreinterpretq_f64_f32(vi),
        ));
        let hi_r = vreinterpretq_f32_f64(vtrn2q_f64(
            vreinterpretq_f64_f32(ur),
            vreinterpretq_f64_f32(vr),
        ));
        let hi_i = vreinterpretq_f32_f64(vtrn2q_f64(
            vreinterpretq_f64_f32(ui),
            vreinterpretq_f64_f32(vi),
        ));

        let pr = vaddq_f32(lo_r, hi_r);
        let pi = vaddq_f32(lo_i, hi_i);
        let qr = vsubq_f32(lo_r, hi_r);
        let qi = vsubq_f32(lo_i, hi_i);

        let (qr_rot, qi_rot) = if inverse {
            (vnegq_f32(qi), qr)
        } else {
            (qi, vnegq_f32(qr))
        };

        let ev_r = vuzp1q_f32(pr, qr);
        let ev_i = vuzp1q_f32(pi, qi);
        let od_r = vuzp2q_f32(pr, qr_rot);
        let od_i = vuzp2q_f32(pi, qi_rot);

        [
            (vaddq_f32(ev_r, od_r), vaddq_f32(ev_i, od_i)),
            (vsubq_f32(ev_r, od_r), vsubq_f32(ev_i, od_i)),
        ]
    }
}

/// In-register 16-point `f64` FFT over 8 pairs `z[0..8]` where `z[i] = [x_{2i}, x_{2i+1}]`.
#[inline(always)]
unsafe fn fft_16_inreg_f64(
    z: [(float64x2_t, float64x2_t); 8],
    inverse: bool,
) -> [(float64x2_t, float64x2_t); 8] {
    let c8 = 0.923_879_532_511_286_7_f64;
    let s8 = 0.382_683_432_365_089_8_f64;
    let sq = core::f64::consts::FRAC_1_SQRT_2;
    let sgn = if inverse { 1.0_f64 } else { -1.0_f64 };

    unsafe {
        let mut ya = bfly4_f64x2(
            z[0].0, z[0].1, z[2].0, z[2].1, z[4].0, z[4].1, z[6].0, z[6].1, inverse,
        );
        let mut yb = bfly4_f64x2(
            z[1].0, z[1].1, z[3].0, z[3].1, z[5].0, z[5].1, z[7].0, z[7].1, inverse,
        );

        let w1a_r = [1.0, c8];
        let w1a_i = [0.0, sgn * s8];
        let w1b_r = [sq, s8];
        let w1b_i = [sgn * sq, sgn * c8];

        let w2a_r = [1.0, sq];
        let w2a_i = [0.0, sgn * sq];
        let w2b_r = [0.0, -sq];
        let w2b_i = [sgn, sgn * sq];

        let w3a_r = [1.0, s8];
        let w3a_i = [0.0, sgn * c8];
        let w3b_r = [-sq, -c8];
        let w3b_i = [sgn * sq, -sgn * s8];

        ya[1] = cmul_dir_f64x2(
            ya[1].0,
            ya[1].1,
            vld1q_f64(w1a_r.as_ptr()),
            vld1q_f64(w1a_i.as_ptr()),
            false,
        );
        yb[1] = cmul_dir_f64x2(
            yb[1].0,
            yb[1].1,
            vld1q_f64(w1b_r.as_ptr()),
            vld1q_f64(w1b_i.as_ptr()),
            false,
        );
        ya[2] = cmul_dir_f64x2(
            ya[2].0,
            ya[2].1,
            vld1q_f64(w2a_r.as_ptr()),
            vld1q_f64(w2a_i.as_ptr()),
            false,
        );
        yb[2] = cmul_dir_f64x2(
            yb[2].0,
            yb[2].1,
            vld1q_f64(w2b_r.as_ptr()),
            vld1q_f64(w2b_i.as_ptr()),
            false,
        );
        ya[3] = cmul_dir_f64x2(
            ya[3].0,
            ya[3].1,
            vld1q_f64(w3a_r.as_ptr()),
            vld1q_f64(w3a_i.as_ptr()),
            false,
        );
        yb[3] = cmul_dir_f64x2(
            yb[3].0,
            yb[3].1,
            vld1q_f64(w3b_r.as_ptr()),
            vld1q_f64(w3b_i.as_ptr()),
            false,
        );

        let oa = bfly4_f64x2(
            vtrn1q_f64(ya[0].0, ya[1].0),
            vtrn1q_f64(ya[0].1, ya[1].1),
            vtrn2q_f64(ya[0].0, ya[1].0),
            vtrn2q_f64(ya[0].1, ya[1].1),
            vtrn1q_f64(yb[0].0, yb[1].0),
            vtrn1q_f64(yb[0].1, yb[1].1),
            vtrn2q_f64(yb[0].0, yb[1].0),
            vtrn2q_f64(yb[0].1, yb[1].1),
            inverse,
        );
        let ob = bfly4_f64x2(
            vtrn1q_f64(ya[2].0, ya[3].0),
            vtrn1q_f64(ya[2].1, ya[3].1),
            vtrn2q_f64(ya[2].0, ya[3].0),
            vtrn2q_f64(ya[2].1, ya[3].1),
            vtrn1q_f64(yb[2].0, yb[3].0),
            vtrn1q_f64(yb[2].1, yb[3].1),
            vtrn2q_f64(yb[2].0, yb[3].0),
            vtrn2q_f64(yb[2].1, yb[3].1),
            inverse,
        );

        [oa[0], ob[0], oa[1], ob[1], oa[2], ob[2], oa[3], ob[3]]
    }
}

/// In-register 16-point `f32` FFT over 4 quads `r[0..4]`.
#[inline(always)]
unsafe fn fft_16_inreg_f32(
    r: [(float32x4_t, float32x4_t); 4],
    inverse: bool,
) -> [(float32x4_t, float32x4_t); 4] {
    let c8 = 0.923_879_532_511_286_7_f64 as f32;
    let s8 = 0.382_683_432_365_089_8_f64 as f32;
    let sq = core::f64::consts::FRAC_1_SQRT_2 as f32;
    let sgn = if inverse { 1.0_f32 } else { -1.0_f32 };

    unsafe {
        let mut y = bfly4_f32x4(
            r[0].0, r[0].1, r[1].0, r[1].1, r[2].0, r[2].1, r[3].0, r[3].1, inverse,
        );

        let w1r = [1.0_f32, c8, sq, s8];
        let w1i = [0.0_f32, sgn * s8, sgn * sq, sgn * c8];
        let w2r = [1.0_f32, sq, 0.0, -sq];
        let w2i = [0.0_f32, sgn * sq, sgn, sgn * sq];
        let w3r = [1.0_f32, s8, -sq, -c8];
        let w3i = [0.0_f32, sgn * c8, sgn * sq, -sgn * s8];

        y[1] = cmul_dir_f32x4(
            y[1].0,
            y[1].1,
            vld1q_f32(w1r.as_ptr()),
            vld1q_f32(w1i.as_ptr()),
            false,
        );
        y[2] = cmul_dir_f32x4(
            y[2].0,
            y[2].1,
            vld1q_f32(w2r.as_ptr()),
            vld1q_f32(w2i.as_ptr()),
            false,
        );
        y[3] = cmul_dir_f32x4(
            y[3].0,
            y[3].1,
            vld1q_f32(w3r.as_ptr()),
            vld1q_f32(w3i.as_ptr()),
            false,
        );

        let tr = transpose_4x4_f32(y[0].0, y[1].0, y[2].0, y[3].0);
        let ti = transpose_4x4_f32(y[0].1, y[1].1, y[2].1, y[3].1);

        bfly4_f32x4(
            tr[0], ti[0], tr[1], ti[1], tr[2], ti[2], tr[3], ti[3], inverse,
        )
    }
}

/// Unpack SoA `z_re[0..HALF], z_im[0..HALF]` directly into AoS `output[0..=HALF]` (`HALF % 4 == 0`).
///
/// # Safety
/// `zr` and `zi` must point to `HALF` initialized `f64` values each.
#[inline(always)]
unsafe fn rfft_unpack_soa_to_aos_f64<const HALF: usize>(
    zr: *const f64,
    zi: *const f64,
    twiddles_fwd: &[Complex<f64>],
    output: &mut [Complex<f64>],
) {
    unsafe {
        let z0_re = *zr;
        let z0_im = *zi;
        output[0] = Complex::new(z0_re + z0_im, 0.0);
        output[HALF] = Complex::new(z0_re - z0_im, 0.0);

        let tp = twiddles_fwd.as_ptr().cast::<f64>();
        let op = output.as_mut_ptr().cast::<f64>();
        let half_v = vdupq_n_f64(0.5);
        let mid = HALF / 2;
        let mut k = 1usize;

        while k < mid {
            let mk_lo = HALF - (k + 1);
            let ar = vld1q_f64(zr.add(k));
            let ai = vld1q_f64(zi.add(k));
            let br = rev_f64x2(vld1q_f64(zr.add(mk_lo)));
            let bi = rev_f64x2(vld1q_f64(zi.add(mk_lo)));
            let w = vld2q_f64(tp.add(2 * k));

            let (kr, ki, mkr, mki) = rfft_unpack_pair_f64x2(ar, ai, br, bi, w.0, w.1, half_v);

            vst2q_f64(op.add(2 * k), float64x2x2_t(kr, ki));
            vst2q_f64(
                op.add(2 * mk_lo),
                float64x2x2_t(rev_f64x2(mkr), rev_f64x2(mki)),
            );
            k += 2;
        }
    }
}

/// Unpack SoA `z_re[0..HALF], z_im[0..HALF]` directly into AoS `output[0..=HALF]` (`HALF % 8 == 0`).
///
/// # Safety
/// `zr` and `zi` must point to `HALF` initialized `f32` values each.
#[inline(always)]
unsafe fn rfft_unpack_soa_to_aos_f32<const HALF: usize>(
    zr: *const f32,
    zi: *const f32,
    twiddles_fwd: &[Complex<f32>],
    output: &mut [Complex<f32>],
) {
    unsafe {
        let z0_re = *zr;
        let z0_im = *zi;
        output[0] = Complex::new(z0_re + z0_im, 0.0);
        output[HALF] = Complex::new(z0_re - z0_im, 0.0);

        let tp = twiddles_fwd.as_ptr().cast::<f32>();
        let op = output.as_mut_ptr().cast::<f32>();
        let half_v = vdupq_n_f32(0.5);
        let mid = HALF / 2;
        let mut k = 1usize;

        while k < mid {
            let mk_lo = HALF - (k + 3);
            let ar = vld1q_f32(zr.add(k));
            let ai = vld1q_f32(zi.add(k));
            let br = rev_f32x4(vld1q_f32(zr.add(mk_lo)));
            let bi = rev_f32x4(vld1q_f32(zi.add(mk_lo)));
            let w = vld2q_f32(tp.add(2 * k));

            let (kr, ki, mkr, mki) = rfft_unpack_pair_f32x4(ar, ai, br, bi, w.0, w.1, half_v);

            vst2q_f32(op.add(2 * k), float32x4x2_t(kr, ki));
            vst2q_f32(
                op.add(2 * mk_lo),
                float32x4x2_t(rev_f32x4(mkr), rev_f32x4(mki)),
            );
            k += 4;
        }
    }
}

/// Pack AoS `spectrum[0..=HALF]` into uninitialized SoA `zr[0..HALF], zi[0..HALF]` (`HALF % 4 == 0`).
///
/// # Safety
/// `zr` and `zi` must be valid for writing `HALF` `f64` values each.
#[inline(always)]
unsafe fn rfft_pack_aos_to_soa_f64<const HALF: usize, const SCALED: bool>(
    spectrum: &[Complex<f64>],
    twiddles_fwd: &[Complex<f64>],
    zr: *mut f64,
    zi: *mut f64,
    scale: f64,
) {
    let dc = spectrum[0].re;
    let nyq = spectrum[HALF].re;
    let sp = spectrum.as_ptr().cast::<f64>();
    let tp = twiddles_fwd.as_ptr().cast::<f64>();

    unsafe {
        if SCALED {
            zr.write((dc + nyq) * scale);
            zi.write((dc - nyq) * scale);
        } else {
            zr.write(dc + nyq);
            zi.write(dc - nyq);
        }

        let sv = vdupq_n_f64(scale);
        let mid = HALF / 2;
        let mut k = 1usize;

        while k < mid {
            let mk_lo = HALF - (k + 1);
            let a = vld2q_f64(sp.add(2 * k));
            let b_raw = vld2q_f64(sp.add(2 * mk_lo));
            let br = rev_f64x2(b_raw.0);
            let bi = rev_f64x2(b_raw.1);
            let w = vld2q_f64(tp.add(2 * k));

            let (kr, ki, mkr, mki) = rfft_pack_pair_f64x2::<SCALED>(a.0, a.1, br, bi, w.0, w.1, sv);

            vst1q_f64(zr.add(k), kr);
            vst1q_f64(zi.add(k), ki);
            vst1q_f64(zr.add(mk_lo), rev_f64x2(mkr));
            vst1q_f64(zi.add(mk_lo), rev_f64x2(mki));
            k += 2;
        }
    }
}

/// Pack AoS `spectrum[0..=HALF]` into uninitialized SoA `zr[0..HALF], zi[0..HALF]` (`HALF % 8 == 0`).
///
/// # Safety
/// `zr` and `zi` must be valid for writing `HALF` `f32` values each.
#[inline(always)]
unsafe fn rfft_pack_aos_to_soa_f32<const HALF: usize, const SCALED: bool>(
    spectrum: &[Complex<f32>],
    twiddles_fwd: &[Complex<f32>],
    zr: *mut f32,
    zi: *mut f32,
    scale: f32,
) {
    let dc = spectrum[0].re;
    let nyq = spectrum[HALF].re;
    let sp = spectrum.as_ptr().cast::<f32>();
    let tp = twiddles_fwd.as_ptr().cast::<f32>();

    unsafe {
        if SCALED {
            zr.write((dc + nyq) * scale);
            zi.write((dc - nyq) * scale);
        } else {
            zr.write(dc + nyq);
            zi.write(dc - nyq);
        }

        let sv = vdupq_n_f32(scale);
        let mid = HALF / 2;
        let mut k = 1usize;

        while k < mid {
            let mk_lo = HALF - (k + 3);
            let a = vld2q_f32(sp.add(2 * k));
            let b_raw = vld2q_f32(sp.add(2 * mk_lo));
            let br = rev_f32x4(b_raw.0);
            let bi = rev_f32x4(b_raw.1);
            let w = vld2q_f32(tp.add(2 * k));

            let (kr, ki, mkr, mki) = rfft_pack_pair_f32x4::<SCALED>(a.0, a.1, br, bi, w.0, w.1, sv);

            vst1q_f32(zr.add(k), kr);
            vst1q_f32(zi.add(k), ki);
            vst1q_f32(zr.add(mk_lo), rev_f32x4(mkr));
            vst1q_f32(zi.add(mk_lo), rev_f32x4(mki));
            k += 4;
        }
    }
}

mod dif_fuse;
mod large;
mod small;

pub(crate) use dif_fuse::try_dif_split_interleave_rfft_unpack;
pub(crate) use large::{
    try_irfft_inverse_64, try_irfft_inverse_128, try_irfft_inverse_256, try_rfft_forward_64,
    try_rfft_forward_128, try_rfft_forward_256,
};
pub(crate) use small::{
    try_irfft_inverse_16, try_irfft_inverse_32, try_rfft_forward_16, try_rfft_forward_32,
};
