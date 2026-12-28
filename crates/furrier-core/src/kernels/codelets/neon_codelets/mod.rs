//! AArch64 NEON zero-scratch small-N FFT, column FFT, and fused RFFT/IRFFT codelets.

#![deny(unsafe_op_in_unsafe_fn)]

use core::any::TypeId;
use core::arch::aarch64::{
    float32x4_t, float32x4x2_t, float64x2_t, float64x2x2_t, vaddq_f32, vaddq_f64, vdupq_n_f32,
    vdupq_n_f64, vextq_f32, vextq_f64, vfmaq_f32, vfmaq_f64, vfmsq_f32, vfmsq_f64, vgetq_lane_f32,
    vgetq_lane_f64, vld1q_f32, vld1q_f64, vld2q_f32, vld2q_f64, vmulq_f32, vmulq_f64, vnegq_f32,
    vnegq_f64, vreinterpretq_f32_f64, vreinterpretq_f64_f32, vrev64q_f32, vst1q_f32, vst1q_f64,
    vst2q_f32, vst2q_f64, vsubq_f32, vsubq_f64, vtrn1q_f32, vtrn1q_f64, vtrn2q_f32, vtrn2q_f64,
    vuzp1q_f32, vuzp2q_f32, vzip1q_f64, vzip2q_f64,
};
use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

#[inline(always)]
unsafe fn cmul_dir_f64x2(
    ar: float64x2_t,
    ai: float64x2_t,
    br: float64x2_t,
    bi: float64x2_t,
    inverse: bool,
) -> (float64x2_t, float64x2_t) {
    unsafe {
        if inverse {
            (
                vfmaq_f64(vmulq_f64(ai, bi), ar, br),
                vfmsq_f64(vmulq_f64(ai, br), ar, bi),
            )
        } else {
            (
                vfmsq_f64(vmulq_f64(ar, br), ai, bi),
                vfmaq_f64(vmulq_f64(ai, br), ar, bi),
            )
        }
    }
}

#[inline(always)]
unsafe fn cmul_dir_f32x4(
    ar: float32x4_t,
    ai: float32x4_t,
    br: float32x4_t,
    bi: float32x4_t,
    inverse: bool,
) -> (float32x4_t, float32x4_t) {
    unsafe {
        if inverse {
            (
                vfmaq_f32(vmulq_f32(ai, bi), ar, br),
                vfmsq_f32(vmulq_f32(ai, br), ar, bi),
            )
        } else {
            (
                vfmsq_f32(vmulq_f32(ar, br), ai, bi),
                vfmaq_f32(vmulq_f32(ai, br), ar, bi),
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn bfly4_f64x2(
    v0r: float64x2_t,
    v0i: float64x2_t,
    v1r: float64x2_t,
    v1i: float64x2_t,
    v2r: float64x2_t,
    v2i: float64x2_t,
    v3r: float64x2_t,
    v3i: float64x2_t,
    inverse: bool,
) -> [(float64x2_t, float64x2_t); 4] {
    unsafe {
        let t0r = vaddq_f64(v0r, v2r);
        let t0i = vaddq_f64(v0i, v2i);
        let t1r = vsubq_f64(v0r, v2r);
        let t1i = vsubq_f64(v0i, v2i);
        let t2r = vaddq_f64(v1r, v3r);
        let t2i = vaddq_f64(v1i, v3i);
        let t3r = vsubq_f64(v1r, v3r);
        let t3i = vsubq_f64(v1i, v3i);

        if inverse {
            [
                (vaddq_f64(t0r, t2r), vaddq_f64(t0i, t2i)),
                (vsubq_f64(t1r, t3i), vaddq_f64(t1i, t3r)),
                (vsubq_f64(t0r, t2r), vsubq_f64(t0i, t2i)),
                (vaddq_f64(t1r, t3i), vsubq_f64(t1i, t3r)),
            ]
        } else {
            [
                (vaddq_f64(t0r, t2r), vaddq_f64(t0i, t2i)),
                (vaddq_f64(t1r, t3i), vsubq_f64(t1i, t3r)),
                (vsubq_f64(t0r, t2r), vsubq_f64(t0i, t2i)),
                (vsubq_f64(t1r, t3i), vaddq_f64(t1i, t3r)),
            ]
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn bfly4_f32x4(
    v0r: float32x4_t,
    v0i: float32x4_t,
    v1r: float32x4_t,
    v1i: float32x4_t,
    v2r: float32x4_t,
    v2i: float32x4_t,
    v3r: float32x4_t,
    v3i: float32x4_t,
    inverse: bool,
) -> [(float32x4_t, float32x4_t); 4] {
    unsafe {
        let t0r = vaddq_f32(v0r, v2r);
        let t0i = vaddq_f32(v0i, v2i);
        let t1r = vsubq_f32(v0r, v2r);
        let t1i = vsubq_f32(v0i, v2i);
        let t2r = vaddq_f32(v1r, v3r);
        let t2i = vaddq_f32(v1i, v3i);
        let t3r = vsubq_f32(v1r, v3r);
        let t3i = vsubq_f32(v1i, v3i);

        let (rr, ri) = if inverse {
            (vnegq_f32(t3i), t3r)
        } else {
            (t3i, vnegq_f32(t3r))
        };

        [
            (vaddq_f32(t0r, t2r), vaddq_f32(t0i, t2i)),
            (vaddq_f32(t1r, rr), vaddq_f32(t1i, ri)),
            (vsubq_f32(t0r, t2r), vsubq_f32(t0i, t2i)),
            (vsubq_f32(t1r, rr), vsubq_f32(t1i, ri)),
        ]
    }
}

#[inline(always)]
unsafe fn bfly8_f64x2(
    x: [(float64x2_t, float64x2_t); 8],
    inverse: bool,
) -> [(float64x2_t, float64x2_t); 8] {
    unsafe {
        let e = bfly4_f64x2(
            x[0].0, x[0].1, x[2].0, x[2].1, x[4].0, x[4].1, x[6].0, x[6].1, inverse,
        );
        let o = bfly4_f64x2(
            x[1].0, x[1].1, x[3].0, x[3].1, x[5].0, x[5].1, x[7].0, x[7].1, inverse,
        );

        let c = vdupq_n_f64(core::f64::consts::FRAC_1_SQRT_2);

        if inverse {
            let t1r = vmulq_f64(c, vsubq_f64(o[1].0, o[1].1));
            let t1i = vmulq_f64(c, vaddq_f64(o[1].0, o[1].1));
            let p3r = vmulq_f64(c, vaddq_f64(o[3].0, o[3].1));
            let t3i = vmulq_f64(c, vsubq_f64(o[3].0, o[3].1));

            [
                (vaddq_f64(e[0].0, o[0].0), vaddq_f64(e[0].1, o[0].1)),
                (vaddq_f64(e[1].0, t1r), vaddq_f64(e[1].1, t1i)),
                (vsubq_f64(e[2].0, o[2].1), vaddq_f64(e[2].1, o[2].0)),
                (vsubq_f64(e[3].0, p3r), vaddq_f64(e[3].1, t3i)),
                (vsubq_f64(e[0].0, o[0].0), vsubq_f64(e[0].1, o[0].1)),
                (vsubq_f64(e[1].0, t1r), vsubq_f64(e[1].1, t1i)),
                (vaddq_f64(e[2].0, o[2].1), vsubq_f64(e[2].1, o[2].0)),
                (vaddq_f64(e[3].0, p3r), vsubq_f64(e[3].1, t3i)),
            ]
        } else {
            let t1r = vmulq_f64(c, vaddq_f64(o[1].0, o[1].1));
            let t1i = vmulq_f64(c, vsubq_f64(o[1].1, o[1].0));
            let t3r = vmulq_f64(c, vsubq_f64(o[3].1, o[3].0));
            let p3i = vmulq_f64(c, vaddq_f64(o[3].0, o[3].1));

            [
                (vaddq_f64(e[0].0, o[0].0), vaddq_f64(e[0].1, o[0].1)),
                (vaddq_f64(e[1].0, t1r), vaddq_f64(e[1].1, t1i)),
                (vaddq_f64(e[2].0, o[2].1), vsubq_f64(e[2].1, o[2].0)),
                (vaddq_f64(e[3].0, t3r), vsubq_f64(e[3].1, p3i)),
                (vsubq_f64(e[0].0, o[0].0), vsubq_f64(e[0].1, o[0].1)),
                (vsubq_f64(e[1].0, t1r), vsubq_f64(e[1].1, t1i)),
                (vsubq_f64(e[2].0, o[2].1), vaddq_f64(e[2].1, o[2].0)),
                (vsubq_f64(e[3].0, t3r), vaddq_f64(e[3].1, p3i)),
            ]
        }
    }
}

#[inline(always)]
unsafe fn bfly8_f32x4(
    x: [(float32x4_t, float32x4_t); 8],
    inverse: bool,
) -> [(float32x4_t, float32x4_t); 8] {
    unsafe {
        let e = bfly4_f32x4(
            x[0].0, x[0].1, x[2].0, x[2].1, x[4].0, x[4].1, x[6].0, x[6].1, inverse,
        );
        let o = bfly4_f32x4(
            x[1].0, x[1].1, x[3].0, x[3].1, x[5].0, x[5].1, x[7].0, x[7].1, inverse,
        );

        let c = vdupq_n_f32(core::f64::consts::FRAC_1_SQRT_2 as f32);
        let (t1, t2, t3) = if inverse {
            (
                (
                    vmulq_f32(c, vsubq_f32(o[1].0, o[1].1)),
                    vmulq_f32(c, vaddq_f32(o[1].0, o[1].1)),
                ),
                (vnegq_f32(o[2].1), o[2].0),
                (
                    vnegq_f32(vmulq_f32(c, vaddq_f32(o[3].0, o[3].1))),
                    vmulq_f32(c, vsubq_f32(o[3].0, o[3].1)),
                ),
            )
        } else {
            (
                (
                    vmulq_f32(c, vaddq_f32(o[1].0, o[1].1)),
                    vmulq_f32(c, vsubq_f32(o[1].1, o[1].0)),
                ),
                (o[2].1, vnegq_f32(o[2].0)),
                (
                    vmulq_f32(c, vsubq_f32(o[3].1, o[3].0)),
                    vnegq_f32(vmulq_f32(c, vaddq_f32(o[3].0, o[3].1))),
                ),
            )
        };

        let t = [o[0], t1, t2, t3];
        [
            (vaddq_f32(e[0].0, t[0].0), vaddq_f32(e[0].1, t[0].1)),
            (vaddq_f32(e[1].0, t[1].0), vaddq_f32(e[1].1, t[1].1)),
            (vaddq_f32(e[2].0, t[2].0), vaddq_f32(e[2].1, t[2].1)),
            (vaddq_f32(e[3].0, t[3].0), vaddq_f32(e[3].1, t[3].1)),
            (vsubq_f32(e[0].0, t[0].0), vsubq_f32(e[0].1, t[0].1)),
            (vsubq_f32(e[1].0, t[1].0), vsubq_f32(e[1].1, t[1].1)),
            (vsubq_f32(e[2].0, t[2].0), vsubq_f32(e[2].1, t[2].1)),
            (vsubq_f32(e[3].0, t[3].0), vsubq_f32(e[3].1, t[3].1)),
        ]
    }
}

#[inline(always)]
unsafe fn transpose_4x4_f32(
    r0: float32x4_t,
    r1: float32x4_t,
    r2: float32x4_t,
    r3: float32x4_t,
) -> [float32x4_t; 4] {
    unsafe {
        let t0 = vreinterpretq_f64_f32(vtrn1q_f32(r0, r1));
        let t1 = vreinterpretq_f64_f32(vtrn2q_f32(r0, r1));
        let t2 = vreinterpretq_f64_f32(vtrn1q_f32(r2, r3));
        let t3 = vreinterpretq_f64_f32(vtrn2q_f32(r2, r3));

        [
            vreinterpretq_f32_f64(vzip1q_f64(t0, t2)),
            vreinterpretq_f32_f64(vzip1q_f64(t1, t3)),
            vreinterpretq_f32_f64(vzip2q_f64(t0, t2)),
            vreinterpretq_f32_f64(vzip2q_f64(t1, t3)),
        ]
    }
}

#[inline]
pub(crate) fn try_fft_16<F: Float>(buf: &mut [Complex<F>], inverse: bool) -> bool {
    assert!(buf.len() >= 16);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let s = core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<Complex<f64>>(), 16);
            fft_16_f64(s, inverse);
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let s = core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<Complex<f32>>(), 16);
            fft_16_f32(s, inverse);
        }
        return true;
    }

    false
}

/// In-register NEON 16-point `f64` FFT (4x4 Cooley–Tukey, 2x `f64x2` column passes).
fn fft_16_f64(buf: &mut [Complex<f64>], inverse: bool) {
    let ptr = buf.as_mut_ptr().cast::<f64>();
    let c8 = 0.923_879_532_511_286_7_f64;
    let s8 = 0.382_683_432_365_089_8_f64;
    let sq = core::f64::consts::FRAC_1_SQRT_2;
    let sgn = if inverse { 1.0_f64 } else { -1.0_f64 };

    // SAFETY: `buf.len() == 16`, NEON is mandatory on `aarch64`.
    unsafe {
        // Pass 1: 4 column radix-4s as two 2-wide halves (cols 0..2 and cols 2..4)
        let a0 = vld2q_f64(ptr);
        let a1 = vld2q_f64(ptr.add(8));
        let a2 = vld2q_f64(ptr.add(16));
        let a3 = vld2q_f64(ptr.add(24));

        let b0 = vld2q_f64(ptr.add(4));
        let b1 = vld2q_f64(ptr.add(12));
        let b2 = vld2q_f64(ptr.add(20));
        let b3 = vld2q_f64(ptr.add(28));

        let mut ya = bfly4_f64x2(a0.0, a0.1, a1.0, a1.1, a2.0, a2.1, a3.0, a3.1, inverse);
        let mut yb = bfly4_f64x2(b0.0, b0.1, b1.0, b1.1, b2.0, b2.1, b3.0, b3.1, inverse);

        // Apply W_16^(k1 * n2) for k1 = 1, 2, 3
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
            core::arch::aarch64::vld1q_f64(w1a_r.as_ptr()),
            core::arch::aarch64::vld1q_f64(w1a_i.as_ptr()),
            false,
        );
        yb[1] = cmul_dir_f64x2(
            yb[1].0,
            yb[1].1,
            core::arch::aarch64::vld1q_f64(w1b_r.as_ptr()),
            core::arch::aarch64::vld1q_f64(w1b_i.as_ptr()),
            false,
        );

        ya[2] = cmul_dir_f64x2(
            ya[2].0,
            ya[2].1,
            core::arch::aarch64::vld1q_f64(w2a_r.as_ptr()),
            core::arch::aarch64::vld1q_f64(w2a_i.as_ptr()),
            false,
        );
        yb[2] = cmul_dir_f64x2(
            yb[2].0,
            yb[2].1,
            core::arch::aarch64::vld1q_f64(w2b_r.as_ptr()),
            core::arch::aarch64::vld1q_f64(w2b_i.as_ptr()),
            false,
        );

        ya[3] = cmul_dir_f64x2(
            ya[3].0,
            ya[3].1,
            core::arch::aarch64::vld1q_f64(w3a_r.as_ptr()),
            core::arch::aarch64::vld1q_f64(w3a_i.as_ptr()),
            false,
        );
        yb[3] = cmul_dir_f64x2(
            yb[3].0,
            yb[3].1,
            core::arch::aarch64::vld1q_f64(w3b_r.as_ptr()),
            core::arch::aarch64::vld1q_f64(w3b_i.as_ptr()),
            false,
        );

        // Transpose 4x4 in registers: T[n2, k1]
        // Left half (k1 in 0..2): rows n2 = 0,1,2,3
        let t0_lo_r = vtrn1q_f64(ya[0].0, ya[1].0);
        let t0_lo_i = vtrn1q_f64(ya[0].1, ya[1].1);
        let t1_lo_r = vtrn2q_f64(ya[0].0, ya[1].0);
        let t1_lo_i = vtrn2q_f64(ya[0].1, ya[1].1);
        let t2_lo_r = vtrn1q_f64(yb[0].0, yb[1].0);
        let t2_lo_i = vtrn1q_f64(yb[0].1, yb[1].1);
        let t3_lo_r = vtrn2q_f64(yb[0].0, yb[1].0);
        let t3_lo_i = vtrn2q_f64(yb[0].1, yb[1].1);

        // Right half (k1 in 2..4): rows n2 = 0,1,2,3
        let t0_hi_r = vtrn1q_f64(ya[2].0, ya[3].0);
        let t0_hi_i = vtrn1q_f64(ya[2].1, ya[3].1);
        let t1_hi_r = vtrn2q_f64(ya[2].0, ya[3].0);
        let t1_hi_i = vtrn2q_f64(ya[2].1, ya[3].1);
        let t2_hi_r = vtrn1q_f64(yb[2].0, yb[3].0);
        let t2_hi_i = vtrn1q_f64(yb[2].1, yb[3].1);
        let t3_hi_r = vtrn2q_f64(yb[2].0, yb[3].0);
        let t3_hi_i = vtrn2q_f64(yb[2].1, yb[3].1);

        // Pass 2: column radix-4s along n2 -> directly writes X[k1 + 4*k2]
        let oa = bfly4_f64x2(
            t0_lo_r, t0_lo_i, t1_lo_r, t1_lo_i, t2_lo_r, t2_lo_i, t3_lo_r, t3_lo_i, inverse,
        );
        let ob = bfly4_f64x2(
            t0_hi_r, t0_hi_i, t1_hi_r, t1_hi_i, t2_hi_r, t2_hi_i, t3_hi_r, t3_hi_i, inverse,
        );

        vst2q_f64(ptr, float64x2x2_t(oa[0].0, oa[0].1));
        vst2q_f64(ptr.add(4), float64x2x2_t(ob[0].0, ob[0].1));
        vst2q_f64(ptr.add(8), float64x2x2_t(oa[1].0, oa[1].1));
        vst2q_f64(ptr.add(12), float64x2x2_t(ob[1].0, ob[1].1));
        vst2q_f64(ptr.add(16), float64x2x2_t(oa[2].0, oa[2].1));
        vst2q_f64(ptr.add(20), float64x2x2_t(ob[2].0, ob[2].1));
        vst2q_f64(ptr.add(24), float64x2x2_t(oa[3].0, oa[3].1));
        vst2q_f64(ptr.add(28), float64x2x2_t(ob[3].0, ob[3].1));
    }
}

/// In-register NEON 16-point `f32` FFT (entire 4x4 grid fits in 8 `float32x4_t` registers).
fn fft_16_f32(buf: &mut [Complex<f32>], inverse: bool) {
    let ptr = buf.as_mut_ptr().cast::<f32>();
    let c8 = 0.923_879_532_511_286_7_f64 as f32;
    let s8 = 0.382_683_432_365_089_8_f64 as f32;
    let sq = core::f64::consts::FRAC_1_SQRT_2 as f32;
    let sgn = if inverse { 1.0_f32 } else { -1.0_f32 };

    // SAFETY: `buf.len() == 16`, NEON is mandatory on `aarch64`.
    unsafe {
        let r0 = vld2q_f32(ptr);
        let r1 = vld2q_f32(ptr.add(8));
        let r2 = vld2q_f32(ptr.add(16));
        let r3 = vld2q_f32(ptr.add(24));

        let mut y = bfly4_f32x4(r0.0, r0.1, r1.0, r1.1, r2.0, r2.1, r3.0, r3.1, inverse);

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

        let out = bfly4_f32x4(
            tr[0], ti[0], tr[1], ti[1], tr[2], ti[2], tr[3], ti[3], inverse,
        );

        vst2q_f32(ptr, float32x4x2_t(out[0].0, out[0].1));
        vst2q_f32(ptr.add(8), float32x4x2_t(out[1].0, out[1].1));
        vst2q_f32(ptr.add(16), float32x4x2_t(out[2].0, out[2].1));
        vst2q_f32(ptr.add(24), float32x4x2_t(out[3].0, out[3].1));
    }
}

#[inline]
pub(crate) fn try_fft_32<F: Float>(
    buf: &mut [Complex<F>],
    twiddles: &[Complex<F>; 24],
    inverse: bool,
) -> bool {
    assert!(buf.len() >= 32);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let s = core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<Complex<f64>>(), 32);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 24]>());
            fft_32_f64(s, tw, inverse);
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let s = core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<Complex<f32>>(), 32);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 24]>());
            fft_32_f32(s, tw, inverse);
        }
        return true;
    }

    false
}

fn fft_32_f64(buf: &mut [Complex<f64>], twiddles: &[Complex<f64>; 24], inverse: bool) {
    let mut tmp = [MaybeUninit::<Complex<f64>>::uninit(); 32];
    let src_ptr = buf.as_ptr().cast::<f64>();
    let tw_ptr = twiddles.as_ptr().cast::<f64>();
    let tmp_ptr = tmp.as_mut_ptr().cast::<f64>();
    let dst_ptr = buf.as_mut_ptr().cast::<f64>();

    // SAFETY: `buf.len() == 32`, `tmp.len() == 32`, `twiddles.len() == 24`.
    unsafe {
        // Pass 1: 4x8 vertical radix-4 across 8 cols in 4x2-wide chunks -> twiddle -> write transposed 8x4 into `tmp`
        for c_pair in 0..4usize {
            let col = 2 * c_pair;
            let s0 = vld2q_f64(src_ptr.add(2 * col));
            let s1 = vld2q_f64(src_ptr.add(2 * (8 + col)));
            let s2 = vld2q_f64(src_ptr.add(2 * (16 + col)));
            let s3 = vld2q_f64(src_ptr.add(2 * (24 + col)));
            let mut y = bfly4_f64x2(s0.0, s0.1, s1.0, s1.1, s2.0, s2.1, s3.0, s3.1, inverse);

            let w1 = vld2q_f64(tw_ptr.add(2 * col));
            let w2 = vld2q_f64(tw_ptr.add(2 * (8 + col)));
            let w3 = vld2q_f64(tw_ptr.add(2 * (16 + col)));
            y[1] = cmul_dir_f64x2(y[1].0, y[1].1, w1.0, w1.1, inverse);
            y[2] = cmul_dir_f64x2(y[2].0, y[2].1, w2.0, w2.1, inverse);
            y[3] = cmul_dir_f64x2(y[3].0, y[3].1, w3.0, w3.1, inverse);

            // Write rows `col` and `col + 1` of 8x4 `tmp` (row = n2, col = k1)
            let r0_lo = float64x2x2_t(vtrn1q_f64(y[0].0, y[1].0), vtrn1q_f64(y[0].1, y[1].1));
            let r0_hi = float64x2x2_t(vtrn1q_f64(y[2].0, y[3].0), vtrn1q_f64(y[2].1, y[3].1));
            let r1_lo = float64x2x2_t(vtrn2q_f64(y[0].0, y[1].0), vtrn2q_f64(y[0].1, y[1].1));
            let r1_hi = float64x2x2_t(vtrn2q_f64(y[2].0, y[3].0), vtrn2q_f64(y[2].1, y[3].1));

            vst2q_f64(tmp_ptr.add(2 * (4 * col)), r0_lo);
            vst2q_f64(tmp_ptr.add(2 * (4 * col + 2)), r0_hi);
            vst2q_f64(tmp_ptr.add(2 * (4 * (col + 1))), r1_lo);
            vst2q_f64(tmp_ptr.add(2 * (4 * (col + 1) + 2)), r1_hi);
        }

        // Pass 2: vertical radix-8 across 4 cols (`k1 in 0..4`) -> directly lands at `buf[4*k2 + k1]`
        for k_pair in 0..2usize {
            let k_off = 2 * k_pair;
            let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 8];
            for (n2, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f64(tmp_ptr.add(2 * (4 * n2 + k_off)));
                *slot = (v.0, v.1);
            }

            let out = bfly8_f64x2(x, inverse);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst2q_f64(dst_ptr.add(2 * (4 * k2 + k_off)), float64x2x2_t(or, oi));
            }
        }
    }
}

fn fft_32_f32(buf: &mut [Complex<f32>], twiddles: &[Complex<f32>; 24], inverse: bool) {
    let mut tmp = [MaybeUninit::<Complex<f32>>::uninit(); 32];
    let src_ptr = buf.as_ptr().cast::<f32>();
    let tw_ptr = twiddles.as_ptr().cast::<f32>();
    let tmp_ptr = tmp.as_mut_ptr().cast::<f32>();
    let dst_ptr = buf.as_mut_ptr().cast::<f32>();

    // SAFETY: `buf.len() == 32`, `tmp.len() == 32`, `twiddles.len() == 24`.
    unsafe {
        // Pass 1: 4x8 vertical radix-4 in 2x4-wide chunks -> twiddle -> transpose 4x4 into 8x4 `tmp`
        for half in 0..2usize {
            let col = 4 * half;
            let s0 = vld2q_f32(src_ptr.add(2 * col));
            let s1 = vld2q_f32(src_ptr.add(2 * (8 + col)));
            let s2 = vld2q_f32(src_ptr.add(2 * (16 + col)));
            let s3 = vld2q_f32(src_ptr.add(2 * (24 + col)));
            let mut y = bfly4_f32x4(s0.0, s0.1, s1.0, s1.1, s2.0, s2.1, s3.0, s3.1, inverse);

            let w1 = vld2q_f32(tw_ptr.add(2 * col));
            let w2 = vld2q_f32(tw_ptr.add(2 * (8 + col)));
            let w3 = vld2q_f32(tw_ptr.add(2 * (16 + col)));
            y[1] = cmul_dir_f32x4(y[1].0, y[1].1, w1.0, w1.1, inverse);
            y[2] = cmul_dir_f32x4(y[2].0, y[2].1, w2.0, w2.1, inverse);
            y[3] = cmul_dir_f32x4(y[3].0, y[3].1, w3.0, w3.1, inverse);

            let tr = transpose_4x4_f32(y[0].0, y[1].0, y[2].0, y[3].0);
            let ti = transpose_4x4_f32(y[0].1, y[1].1, y[2].1, y[3].1);

            for r in 0..4 {
                vst2q_f32(
                    tmp_ptr.add(2 * (4 * (col + r))),
                    float32x4x2_t(tr[r], ti[r]),
                );
            }
        }

        // Pass 2: single 4-wide vertical radix-8 across all 4 columns!
        let mut x = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 8];
        for (n2, slot) in x.iter_mut().enumerate() {
            let v = vld2q_f32(tmp_ptr.add(2 * (4 * n2)));
            *slot = (v.0, v.1);
        }

        let out = bfly8_f32x4(x, inverse);

        for (k2, &(or, oi)) in out.iter().enumerate() {
            vst2q_f32(dst_ptr.add(2 * (4 * k2)), float32x4x2_t(or, oi));
        }
    }
}

#[inline]
pub(crate) fn try_fft_64<F: Float>(
    buf: &mut [Complex<F>],
    twiddles: &[Complex<F>; 56],
    inverse: bool,
) -> bool {
    assert!(buf.len() >= 64);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let s = core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<Complex<f64>>(), 64);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 56]>());
            fft_64_f64(s, tw, inverse);
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let s = core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<Complex<f32>>(), 64);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 56]>());
            fft_64_f32(s, tw, inverse);
        }
        return true;
    }

    false
}

fn fft_64_f64(buf: &mut [Complex<f64>], twiddles: &[Complex<f64>; 56], inverse: bool) {
    let mut tmp = [MaybeUninit::<Complex<f64>>::uninit(); 64];
    let src_ptr = buf.as_ptr().cast::<f64>();
    let tw_ptr = twiddles.as_ptr().cast::<f64>();
    let tmp_ptr = tmp.as_mut_ptr().cast::<f64>();
    let dst_ptr = buf.as_mut_ptr().cast::<f64>();

    // SAFETY: `buf.len() == 64`, `tmp.len() == 64`, `twiddles.len() == 56`.
    unsafe {
        // Pass 1: vertical radix-8 across 8 cols in 4x2-wide passes -> twiddle -> write transposed into `tmp`
        for c_pair in 0..4usize {
            let col = 2 * c_pair;
            let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 8];
            for (n1, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f64(src_ptr.add(2 * (8 * n1 + col)));
                *slot = (v.0, v.1);
            }

            let mut y = bfly8_f64x2(x, inverse);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = vld2q_f64(tw_ptr.add(2 * ((k1 - 1) * 8 + col)));
                *slot = cmul_dir_f64x2(slot.0, slot.1, w.0, w.1, inverse);
            }

            // Write rows `col` and `col + 1` of 8x8 `tmp` (row = n2, col = k1)
            for k_pair in 0..4usize {
                let k0 = 2 * k_pair;
                let r0 = float64x2x2_t(
                    vtrn1q_f64(y[k0].0, y[k0 + 1].0),
                    vtrn1q_f64(y[k0].1, y[k0 + 1].1),
                );
                let r1 = float64x2x2_t(
                    vtrn2q_f64(y[k0].0, y[k0 + 1].0),
                    vtrn2q_f64(y[k0].1, y[k0 + 1].1),
                );

                vst2q_f64(tmp_ptr.add(2 * (8 * col + k0)), r0);
                vst2q_f64(tmp_ptr.add(2 * (8 * (col + 1) + k0)), r1);
            }
        }

        // Pass 2: vertical radix-8 across 8 cols of `tmp` -> directly lands at `buf[8*k2 + k1]`
        for k_pair in 0..4usize {
            let k_off = 2 * k_pair;
            let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 8];
            for (n2, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f64(tmp_ptr.add(2 * (8 * n2 + k_off)));
                *slot = (v.0, v.1);
            }

            let out = bfly8_f64x2(x, inverse);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst2q_f64(dst_ptr.add(2 * (8 * k2 + k_off)), float64x2x2_t(or, oi));
            }
        }
    }
}

fn fft_64_f32(buf: &mut [Complex<f32>], twiddles: &[Complex<f32>; 56], inverse: bool) {
    let mut tmp = [MaybeUninit::<Complex<f32>>::uninit(); 64];
    let src_ptr = buf.as_ptr().cast::<f32>();
    let tw_ptr = twiddles.as_ptr().cast::<f32>();
    let tmp_ptr = tmp.as_mut_ptr().cast::<f32>();
    let dst_ptr = buf.as_mut_ptr().cast::<f32>();

    // SAFETY: `buf.len() == 64`, `tmp.len() == 64`, `twiddles.len() == 56`.
    unsafe {
        // Pass 1: vertical radix-8 across 8 cols in 2x4-wide passes -> twiddle -> 4x4 transposed into `tmp`
        for half in 0..2usize {
            let col = 4 * half;
            let mut x = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 8];
            for (n1, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f32(src_ptr.add(2 * (8 * n1 + col)));
                *slot = (v.0, v.1);
            }

            let mut y = bfly8_f32x4(x, inverse);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = vld2q_f32(tw_ptr.add(2 * ((k1 - 1) * 8 + col)));
                *slot = cmul_dir_f32x4(slot.0, slot.1, w.0, w.1, inverse);
            }

            let tr0 = transpose_4x4_f32(y[0].0, y[1].0, y[2].0, y[3].0);
            let ti0 = transpose_4x4_f32(y[0].1, y[1].1, y[2].1, y[3].1);
            let tr1 = transpose_4x4_f32(y[4].0, y[5].0, y[6].0, y[7].0);
            let ti1 = transpose_4x4_f32(y[4].1, y[5].1, y[6].1, y[7].1);

            for r in 0..4 {
                vst2q_f32(
                    tmp_ptr.add(2 * (8 * (col + r))),
                    float32x4x2_t(tr0[r], ti0[r]),
                );
                vst2q_f32(
                    tmp_ptr.add(2 * (8 * (col + r) + 4)),
                    float32x4x2_t(tr1[r], ti1[r]),
                );
            }
        }

        // Pass 2: vertical radix-8 across 8 cols of `tmp` in 2x4-wide passes
        for half in 0..2usize {
            let k_off = 4 * half;
            let mut x = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 8];
            for (n2, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f32(tmp_ptr.add(2 * (8 * n2 + k_off)));
                *slot = (v.0, v.1);
            }

            let out = bfly8_f32x4(x, inverse);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst2q_f32(dst_ptr.add(2 * (8 * k2 + k_off)), float32x4x2_t(or, oi));
            }
        }
    }
}

#[inline(always)]
unsafe fn bfly16_f64x2(
    v: [(float64x2_t, float64x2_t); 16],
    inverse: bool,
) -> [(float64x2_t, float64x2_t); 16] {
    unsafe {
        let c8 = vdupq_n_f64(0.923_879_532_511_286_7);
        let s8 = vdupq_n_f64(0.382_683_432_365_089_8);
        let sq = vdupq_n_f64(core::f64::consts::FRAC_1_SQRT_2);

        let c0 = bfly4_f64x2(
            v[0].0, v[0].1, v[4].0, v[4].1, v[8].0, v[8].1, v[12].0, v[12].1, inverse,
        );
        let c1 = bfly4_f64x2(
            v[1].0, v[1].1, v[5].0, v[5].1, v[9].0, v[9].1, v[13].0, v[13].1, inverse,
        );
        let c2 = bfly4_f64x2(
            v[2].0, v[2].1, v[6].0, v[6].1, v[10].0, v[10].1, v[14].0, v[14].1, inverse,
        );
        let c3 = bfly4_f64x2(
            v[3].0, v[3].1, v[7].0, v[7].1, v[11].0, v[11].1, v[15].0, v[15].1, inverse,
        );

        let (w1i, w2i, w3i, w6i, w9i) = if inverse {
            (s8, sq, c8, sq, vnegq_f64(s8))
        } else {
            (
                vnegq_f64(s8),
                vnegq_f64(sq),
                vnegq_f64(c8),
                vnegq_f64(sq),
                s8,
            )
        };
        let neg_sq = vnegq_f64(sq);
        let neg_c8 = vnegq_f64(c8);

        let m11 = cmul_dir_f64x2(c1[1].0, c1[1].1, c8, w1i, false);
        let m21 = cmul_dir_f64x2(c2[1].0, c2[1].1, sq, w2i, false);
        let m31 = cmul_dir_f64x2(c3[1].0, c3[1].1, s8, w3i, false);

        let m12 = cmul_dir_f64x2(c1[2].0, c1[2].1, sq, w2i, false);
        let m22 = if inverse {
            (vnegq_f64(c2[2].1), c2[2].0)
        } else {
            (c2[2].1, vnegq_f64(c2[2].0))
        };
        let m32 = cmul_dir_f64x2(c3[2].0, c3[2].1, neg_sq, w6i, false);

        let m13 = cmul_dir_f64x2(c1[3].0, c1[3].1, s8, w3i, false);
        let m23 = cmul_dir_f64x2(c2[3].0, c2[3].1, neg_sq, w6i, false);
        let m33 = cmul_dir_f64x2(c3[3].0, c3[3].1, neg_c8, w9i, false);

        let r0 = bfly4_f64x2(
            c0[0].0, c0[0].1, c1[0].0, c1[0].1, c2[0].0, c2[0].1, c3[0].0, c3[0].1, inverse,
        );
        let r1 = bfly4_f64x2(
            c0[1].0, c0[1].1, m11.0, m11.1, m21.0, m21.1, m31.0, m31.1, inverse,
        );
        let r2 = bfly4_f64x2(
            c0[2].0, c0[2].1, m12.0, m12.1, m22.0, m22.1, m32.0, m32.1, inverse,
        );
        let r3 = bfly4_f64x2(
            c0[3].0, c0[3].1, m13.0, m13.1, m23.0, m23.1, m33.0, m33.1, inverse,
        );

        [
            r0[0], r1[0], r2[0], r3[0], r0[1], r1[1], r2[1], r3[1], r0[2], r1[2], r2[2], r3[2],
            r0[3], r1[3], r2[3], r3[3],
        ]
    }
}

#[inline(always)]
unsafe fn bfly16_f32x4(
    v: [(float32x4_t, float32x4_t); 16],
    inverse: bool,
) -> [(float32x4_t, float32x4_t); 16] {
    unsafe {
        let c8 = vdupq_n_f32(0.923_879_5_f32);
        let s8 = vdupq_n_f32(0.382_683_43_f32);
        let sq = vdupq_n_f32(core::f64::consts::FRAC_1_SQRT_2 as f32);

        let c0 = bfly4_f32x4(
            v[0].0, v[0].1, v[4].0, v[4].1, v[8].0, v[8].1, v[12].0, v[12].1, inverse,
        );
        let c1 = bfly4_f32x4(
            v[1].0, v[1].1, v[5].0, v[5].1, v[9].0, v[9].1, v[13].0, v[13].1, inverse,
        );
        let c2 = bfly4_f32x4(
            v[2].0, v[2].1, v[6].0, v[6].1, v[10].0, v[10].1, v[14].0, v[14].1, inverse,
        );
        let c3 = bfly4_f32x4(
            v[3].0, v[3].1, v[7].0, v[7].1, v[11].0, v[11].1, v[15].0, v[15].1, inverse,
        );

        let (w1i, w2i, w3i, w6i, w9i) = if inverse {
            (s8, sq, c8, sq, vnegq_f32(s8))
        } else {
            (
                vnegq_f32(s8),
                vnegq_f32(sq),
                vnegq_f32(c8),
                vnegq_f32(sq),
                s8,
            )
        };
        let neg_sq = vnegq_f32(sq);
        let neg_c8 = vnegq_f32(c8);

        let m11 = cmul_dir_f32x4(c1[1].0, c1[1].1, c8, w1i, false);
        let m21 = cmul_dir_f32x4(c2[1].0, c2[1].1, sq, w2i, false);
        let m31 = cmul_dir_f32x4(c3[1].0, c3[1].1, s8, w3i, false);

        let m12 = cmul_dir_f32x4(c1[2].0, c1[2].1, sq, w2i, false);
        let m22 = if inverse {
            (vnegq_f32(c2[2].1), c2[2].0)
        } else {
            (c2[2].1, vnegq_f32(c2[2].0))
        };
        let m32 = cmul_dir_f32x4(c3[2].0, c3[2].1, neg_sq, w6i, false);

        let m13 = cmul_dir_f32x4(c1[3].0, c1[3].1, s8, w3i, false);
        let m23 = cmul_dir_f32x4(c2[3].0, c2[3].1, neg_sq, w6i, false);
        let m33 = cmul_dir_f32x4(c3[3].0, c3[3].1, neg_c8, w9i, false);

        let r0 = bfly4_f32x4(
            c0[0].0, c0[0].1, c1[0].0, c1[0].1, c2[0].0, c2[0].1, c3[0].0, c3[0].1, inverse,
        );
        let r1 = bfly4_f32x4(
            c0[1].0, c0[1].1, m11.0, m11.1, m21.0, m21.1, m31.0, m31.1, inverse,
        );
        let r2 = bfly4_f32x4(
            c0[2].0, c0[2].1, m12.0, m12.1, m22.0, m22.1, m32.0, m32.1, inverse,
        );
        let r3 = bfly4_f32x4(
            c0[3].0, c0[3].1, m13.0, m13.1, m23.0, m23.1, m33.0, m33.1, inverse,
        );

        [
            r0[0], r1[0], r2[0], r3[0], r0[1], r1[1], r2[1], r3[1], r0[2], r1[2], r2[2], r3[2],
            r0[3], r1[3], r2[3], r3[3],
        ]
    }
}

#[inline]
pub(crate) fn try_fft_128<F: Float>(
    buf: &mut [Complex<F>],
    twiddles: &[Complex<F>; 112],
    inverse: bool,
) -> bool {
    assert!(buf.len() >= 128);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let s = core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<Complex<f64>>(), 128);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 112]>());
            fft_128_f64(s, tw, inverse);
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let s = core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<Complex<f32>>(), 128);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 112]>());
            fft_128_f32(s, tw, inverse);
        }
        return true;
    }

    false
}

fn fft_128_f64(buf: &mut [Complex<f64>], twiddles: &[Complex<f64>; 112], inverse: bool) {
    let mut tmp = [MaybeUninit::<Complex<f64>>::uninit(); 128];
    let src_ptr = buf.as_ptr().cast::<f64>();
    let tw_ptr = twiddles.as_ptr().cast::<f64>();
    let tmp_ptr = tmp.as_mut_ptr().cast::<f64>();
    let dst_ptr = buf.as_mut_ptr().cast::<f64>();

    // SAFETY: `buf.len() == 128`, `tmp.len() == 128`, `twiddles.len() == 112`.
    unsafe {
        // Pass 1: 8x16 vertical radix-8 in 8x2-wide passes -> twiddle -> write transposed 16x8 into `tmp`
        for c_pair in 0..8usize {
            let col = 2 * c_pair;
            let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 8];

            for (n1, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f64(src_ptr.add(2 * (16 * n1 + col)));
                *slot = (v.0, v.1);
            }

            let mut y = bfly8_f64x2(x, inverse);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = vld2q_f64(tw_ptr.add(2 * ((k1 - 1) * 16 + col)));
                *slot = cmul_dir_f64x2(slot.0, slot.1, w.0, w.1, inverse);
            }

            for k_pair in 0..4usize {
                let k0 = 2 * k_pair;
                let r0 = float64x2x2_t(
                    vtrn1q_f64(y[k0].0, y[k0 + 1].0),
                    vtrn1q_f64(y[k0].1, y[k0 + 1].1),
                );
                let r1 = float64x2x2_t(
                    vtrn2q_f64(y[k0].0, y[k0 + 1].0),
                    vtrn2q_f64(y[k0].1, y[k0 + 1].1),
                );

                vst2q_f64(tmp_ptr.add(2 * (8 * col + k0)), r0);
                vst2q_f64(tmp_ptr.add(2 * (8 * (col + 1) + k0)), r1);
            }
        }

        // Pass 2: vertical radix-16 across 8 cols of `tmp` -> directly lands at `buf[8*k2 + k1]`
        for k_pair in 0..4usize {
            let k_off = 2 * k_pair;
            let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 16];

            for (n2, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f64(tmp_ptr.add(2 * (8 * n2 + k_off)));
                *slot = (v.0, v.1);
            }

            let out = bfly16_f64x2(x, inverse);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst2q_f64(dst_ptr.add(2 * (8 * k2 + k_off)), float64x2x2_t(or, oi));
            }
        }
    }
}

fn fft_128_f32(buf: &mut [Complex<f32>], twiddles: &[Complex<f32>; 112], inverse: bool) {
    let mut tmp = [MaybeUninit::<Complex<f32>>::uninit(); 128];
    let src_ptr = buf.as_ptr().cast::<f32>();
    let tw_ptr = twiddles.as_ptr().cast::<f32>();
    let tmp_ptr = tmp.as_mut_ptr().cast::<f32>();
    let dst_ptr = buf.as_mut_ptr().cast::<f32>();

    // SAFETY: `buf.len() == 128`, `tmp.len() == 128`, `twiddles.len() == 112`.
    unsafe {
        // Pass 1: 8x16 vertical radix-8 in 4x4-wide passes -> twiddle -> 4x4 transposed into `tmp`
        for quarter in 0..4usize {
            let col = 4 * quarter;
            let mut x = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 8];

            for (n1, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f32(src_ptr.add(2 * (16 * n1 + col)));
                *slot = (v.0, v.1);
            }

            let mut y = bfly8_f32x4(x, inverse);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = vld2q_f32(tw_ptr.add(2 * ((k1 - 1) * 16 + col)));
                *slot = cmul_dir_f32x4(slot.0, slot.1, w.0, w.1, inverse);
            }

            let tr0 = transpose_4x4_f32(y[0].0, y[1].0, y[2].0, y[3].0);
            let ti0 = transpose_4x4_f32(y[0].1, y[1].1, y[2].1, y[3].1);
            let tr1 = transpose_4x4_f32(y[4].0, y[5].0, y[6].0, y[7].0);
            let ti1 = transpose_4x4_f32(y[4].1, y[5].1, y[6].1, y[7].1);

            for r in 0..4 {
                vst2q_f32(
                    tmp_ptr.add(2 * (8 * (col + r))),
                    float32x4x2_t(tr0[r], ti0[r]),
                );
                vst2q_f32(
                    tmp_ptr.add(2 * (8 * (col + r) + 4)),
                    float32x4x2_t(tr1[r], ti1[r]),
                );
            }
        }

        // Pass 2: vertical radix-16 across 8 cols of `tmp` in 2x4-wide passes
        for half in 0..2usize {
            let k_off = 4 * half;
            let mut x = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 16];

            for (n2, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f32(tmp_ptr.add(2 * (8 * n2 + k_off)));
                *slot = (v.0, v.1);
            }

            let out = bfly16_f32x4(x, inverse);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst2q_f32(dst_ptr.add(2 * (8 * k2 + k_off)), float32x4x2_t(or, oi));
            }
        }
    }
}

/// In-register transposed NEON 16×16 (`N = 256`) AoS four-step `f32` kernel (zero `row_buf` staging).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn v4s_aos_16x16_f32(
    input: *const Complex<f32>,
    output: *mut Complex<f32>,
    scr_re: &mut [MaybeUninit<f32>],
    scr_im: &mut [MaybeUninit<f32>],
    s_stride: usize,
    tw_inter_re: &[f32],
    tw_inter_im: &[f32],
    inverse: bool,
    scale: Option<f32>,
) {
    debug_assert!(s_stride >= 16);
    debug_assert!(scr_re.len() >= 16 * s_stride && scr_im.len() >= 16 * s_stride);
    debug_assert!(tw_inter_re.len() >= 256 && tw_inter_im.len() >= 256);

    let in_ptr = input.cast::<f32>();
    let out_ptr = output.cast::<f32>();
    let sr_ptr = scr_re.as_mut_ptr().cast::<f32>();
    let si_ptr = scr_im.as_mut_ptr().cast::<f32>();
    let tir_ptr = tw_inter_re.as_ptr();
    let tii_ptr = tw_inter_im.as_ptr();

    // SAFETY: caller upholds 256-element input/output and `16 * s_stride` scratch bounds.
    unsafe {
        for quarter in 0..4usize {
            let col = 4 * quarter;
            let mut x = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 16];

            for (n1, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f32(in_ptr.add(2 * (16 * n1 + col)));
                *slot = (v.0, v.1);
            }

            let mut y = bfly16_f32x4(x, inverse);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let off = 16 * k1 + col;
                let wr = vld1q_f32(tir_ptr.add(off));
                let wi = vld1q_f32(tii_ptr.add(off));
                *slot = cmul_dir_f32x4(slot.0, slot.1, wr, wi, inverse);
            }

            for blk in 0..4usize {
                let k0 = 4 * blk;
                let tr = transpose_4x4_f32(y[k0].0, y[k0 + 1].0, y[k0 + 2].0, y[k0 + 3].0);
                let ti = transpose_4x4_f32(y[k0].1, y[k0 + 1].1, y[k0 + 2].1, y[k0 + 3].1);

                for r in 0..4usize {
                    let dst_off = (col + r) * s_stride + k0;
                    vst1q_f32(sr_ptr.add(dst_off), tr[r]);
                    vst1q_f32(si_ptr.add(dst_off), ti[r]);
                }
            }
        }

        if let Some(sc) = scale {
            let sv = vdupq_n_f32(sc);

            for quarter in 0..4usize {
                let k_off = 4 * quarter;
                let mut x = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 16];

                for (n2, slot) in x.iter_mut().enumerate() {
                    let off = n2 * s_stride + k_off;
                    *slot = (vld1q_f32(sr_ptr.add(off)), vld1q_f32(si_ptr.add(off)));
                }

                let out = bfly16_f32x4(x, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    vst2q_f32(
                        out_ptr.add(2 * (16 * k2 + k_off)),
                        float32x4x2_t(vmulq_f32(or, sv), vmulq_f32(oi, sv)),
                    );
                }
            }
        } else {
            for quarter in 0..4usize {
                let k_off = 4 * quarter;
                let mut x = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 16];

                for (n2, slot) in x.iter_mut().enumerate() {
                    let off = n2 * s_stride + k_off;
                    *slot = (vld1q_f32(sr_ptr.add(off)), vld1q_f32(si_ptr.add(off)));
                }

                let out = bfly16_f32x4(x, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    vst2q_f32(out_ptr.add(2 * (16 * k2 + k_off)), float32x4x2_t(or, oi));
                }
            }
        }
    }
}

/// In-register transposed NEON 16×16 (`N = 256`) split-complex SoA four-step `f32` kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn v4s_split_16x16_f32(
    re: &mut [f32],
    im: &mut [f32],
    scr_re: &mut [MaybeUninit<f32>],
    scr_im: &mut [MaybeUninit<f32>],
    s_stride: usize,
    tw_inter_re: &[f32],
    tw_inter_im: &[f32],
    inverse: bool,
    scale: Option<f32>,
) {
    debug_assert!(re.len() >= 256 && im.len() >= 256);
    debug_assert!(s_stride >= 16);
    debug_assert!(scr_re.len() >= 16 * s_stride && scr_im.len() >= 16 * s_stride);
    debug_assert!(tw_inter_re.len() >= 256 && tw_inter_im.len() >= 256);

    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let sr_ptr = scr_re.as_mut_ptr().cast::<f32>();
    let si_ptr = scr_im.as_mut_ptr().cast::<f32>();
    let tir_ptr = tw_inter_re.as_ptr();
    let tii_ptr = tw_inter_im.as_ptr();

    // SAFETY: bounds checked above.
    unsafe {
        for quarter in 0..4usize {
            let col = 4 * quarter;
            let mut x = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 16];

            for (n1, slot) in x.iter_mut().enumerate() {
                let off = 16 * n1 + col;
                *slot = (vld1q_f32(rp.add(off)), vld1q_f32(ip.add(off)));
            }

            let mut y = bfly16_f32x4(x, inverse);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let off = 16 * k1 + col;
                let wr = vld1q_f32(tir_ptr.add(off));
                let wi = vld1q_f32(tii_ptr.add(off));
                *slot = cmul_dir_f32x4(slot.0, slot.1, wr, wi, inverse);
            }

            for blk in 0..4usize {
                let k0 = 4 * blk;
                let tr = transpose_4x4_f32(y[k0].0, y[k0 + 1].0, y[k0 + 2].0, y[k0 + 3].0);
                let ti = transpose_4x4_f32(y[k0].1, y[k0 + 1].1, y[k0 + 2].1, y[k0 + 3].1);

                for r in 0..4usize {
                    let dst_off = (col + r) * s_stride + k0;
                    vst1q_f32(sr_ptr.add(dst_off), tr[r]);
                    vst1q_f32(si_ptr.add(dst_off), ti[r]);
                }
            }
        }

        if let Some(sc) = scale {
            let sv = vdupq_n_f32(sc);

            for quarter in 0..4usize {
                let k_off = 4 * quarter;
                let mut x = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 16];

                for (n2, slot) in x.iter_mut().enumerate() {
                    let off = n2 * s_stride + k_off;
                    *slot = (vld1q_f32(sr_ptr.add(off)), vld1q_f32(si_ptr.add(off)));
                }

                let out = bfly16_f32x4(x, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    let off = 16 * k2 + k_off;
                    vst1q_f32(rp.add(off), vmulq_f32(or, sv));
                    vst1q_f32(ip.add(off), vmulq_f32(oi, sv));
                }
            }
        } else {
            for quarter in 0..4usize {
                let k_off = 4 * quarter;
                let mut x = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 16];

                for (n2, slot) in x.iter_mut().enumerate() {
                    let off = n2 * s_stride + k_off;
                    *slot = (vld1q_f32(sr_ptr.add(off)), vld1q_f32(si_ptr.add(off)));
                }

                let out = bfly16_f32x4(x, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    let off = 16 * k2 + k_off;
                    vst1q_f32(rp.add(off), or);
                    vst1q_f32(ip.add(off), oi);
                }
            }
        }
    }
}

/// In-register transposed NEON 16×16 (`N = 256`) AoS four-step `f64` kernel (zero `row_buf` staging).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn v4s_aos_16x16_f64(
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
    debug_assert!(s_stride >= 16);
    debug_assert!(scr_re.len() >= 16 * s_stride && scr_im.len() >= 16 * s_stride);
    debug_assert!(tw_inter_re.len() >= 256 && tw_inter_im.len() >= 256);

    let in_ptr = input.cast::<f64>();
    let out_ptr = output.cast::<f64>();
    let sr_ptr = scr_re.as_mut_ptr().cast::<f64>();
    let si_ptr = scr_im.as_mut_ptr().cast::<f64>();
    let tir_ptr = tw_inter_re.as_ptr();
    let tii_ptr = tw_inter_im.as_ptr();

    // SAFETY: caller upholds 256-element input/output and `16 * s_stride` scratch bounds.
    unsafe {
        for c_pair in 0..8usize {
            let col = 2 * c_pair;
            let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 16];

            for (n1, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f64(in_ptr.add(2 * (16 * n1 + col)));
                *slot = (v.0, v.1);
            }

            let mut y = bfly16_f64x2(x, inverse);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let off = 16 * k1 + col;
                let wr = vld1q_f64(tir_ptr.add(off));
                let wi = vld1q_f64(tii_ptr.add(off));
                *slot = cmul_dir_f64x2(slot.0, slot.1, wr, wi, inverse);
            }

            for k_pair in 0..8usize {
                let k0 = 2 * k_pair;
                let off0 = col * s_stride + k0;
                let off1 = (col + 1) * s_stride + k0;
                vst1q_f64(sr_ptr.add(off0), vtrn1q_f64(y[k0].0, y[k0 + 1].0));
                vst1q_f64(si_ptr.add(off0), vtrn1q_f64(y[k0].1, y[k0 + 1].1));
                vst1q_f64(sr_ptr.add(off1), vtrn2q_f64(y[k0].0, y[k0 + 1].0));
                vst1q_f64(si_ptr.add(off1), vtrn2q_f64(y[k0].1, y[k0 + 1].1));
            }
        }

        if let Some(sc) = scale {
            let sv = vdupq_n_f64(sc);

            for k_pair in 0..8usize {
                let k_off = 2 * k_pair;
                let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 16];

                for (n2, slot) in x.iter_mut().enumerate() {
                    let off = n2 * s_stride + k_off;
                    *slot = (vld1q_f64(sr_ptr.add(off)), vld1q_f64(si_ptr.add(off)));
                }

                let out = bfly16_f64x2(x, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    vst2q_f64(
                        out_ptr.add(2 * (16 * k2 + k_off)),
                        float64x2x2_t(vmulq_f64(or, sv), vmulq_f64(oi, sv)),
                    );
                }
            }
        } else {
            for k_pair in 0..8usize {
                let k_off = 2 * k_pair;
                let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 16];

                for (n2, slot) in x.iter_mut().enumerate() {
                    let off = n2 * s_stride + k_off;
                    *slot = (vld1q_f64(sr_ptr.add(off)), vld1q_f64(si_ptr.add(off)));
                }

                let out = bfly16_f64x2(x, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    vst2q_f64(out_ptr.add(2 * (16 * k2 + k_off)), float64x2x2_t(or, oi));
                }
            }
        }
    }
}

/// In-register transposed NEON 16×16 (`N = 256`) split-complex SoA four-step `f64` kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn v4s_split_16x16_f64(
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
    debug_assert!(re.len() >= 256 && im.len() >= 256);
    debug_assert!(s_stride >= 16);
    debug_assert!(scr_re.len() >= 16 * s_stride && scr_im.len() >= 16 * s_stride);
    debug_assert!(tw_inter_re.len() >= 256 && tw_inter_im.len() >= 256);

    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let sr_ptr = scr_re.as_mut_ptr().cast::<f64>();
    let si_ptr = scr_im.as_mut_ptr().cast::<f64>();
    let tir_ptr = tw_inter_re.as_ptr();
    let tii_ptr = tw_inter_im.as_ptr();

    // SAFETY: bounds checked above.
    unsafe {
        for c_pair in 0..8usize {
            let col = 2 * c_pair;
            let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 16];

            for (n1, slot) in x.iter_mut().enumerate() {
                let off = 16 * n1 + col;
                *slot = (vld1q_f64(rp.add(off)), vld1q_f64(ip.add(off)));
            }

            let mut y = bfly16_f64x2(x, inverse);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let off = 16 * k1 + col;
                let wr = vld1q_f64(tir_ptr.add(off));
                let wi = vld1q_f64(tii_ptr.add(off));
                *slot = cmul_dir_f64x2(slot.0, slot.1, wr, wi, inverse);
            }

            for k_pair in 0..8usize {
                let k0 = 2 * k_pair;
                let off0 = col * s_stride + k0;
                let off1 = (col + 1) * s_stride + k0;
                vst1q_f64(sr_ptr.add(off0), vtrn1q_f64(y[k0].0, y[k0 + 1].0));
                vst1q_f64(si_ptr.add(off0), vtrn1q_f64(y[k0].1, y[k0 + 1].1));
                vst1q_f64(sr_ptr.add(off1), vtrn2q_f64(y[k0].0, y[k0 + 1].0));
                vst1q_f64(si_ptr.add(off1), vtrn2q_f64(y[k0].1, y[k0 + 1].1));
            }
        }

        if let Some(sc) = scale {
            let sv = vdupq_n_f64(sc);

            for k_pair in 0..8usize {
                let k_off = 2 * k_pair;
                let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 16];

                for (n2, slot) in x.iter_mut().enumerate() {
                    let off = n2 * s_stride + k_off;
                    *slot = (vld1q_f64(sr_ptr.add(off)), vld1q_f64(si_ptr.add(off)));
                }

                let out = bfly16_f64x2(x, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    let off = 16 * k2 + k_off;
                    vst1q_f64(rp.add(off), vmulq_f64(or, sv));
                    vst1q_f64(ip.add(off), vmulq_f64(oi, sv));
                }
            }
        } else {
            for k_pair in 0..8usize {
                let k_off = 2 * k_pair;
                let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 16];

                for (n2, slot) in x.iter_mut().enumerate() {
                    let off = n2 * s_stride + k_off;
                    *slot = (vld1q_f64(sr_ptr.add(off)), vld1q_f64(si_ptr.add(off)));
                }

                let out = bfly16_f64x2(x, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    let off = 16 * k2 + k_off;
                    vst1q_f64(rp.add(off), or);
                    vst1q_f64(ip.add(off), oi);
                }
            }
        }
    }
}

mod cols;
mod dif;
mod rfft;
mod v4s;

pub(crate) use cols::{supports_direct_cols, try_fft_cols_direct};
pub(crate) use dif::{dif_split_radix4_f64, dif_split_radix8_f64};
pub(crate) use rfft::{
    try_dif_split_interleave_rfft_unpack, try_irfft_inverse_16, try_irfft_inverse_32,
    try_irfft_inverse_64, try_irfft_inverse_128, try_irfft_inverse_256, try_rfft_forward_16,
    try_rfft_forward_32, try_rfft_forward_64, try_rfft_forward_128, try_rfft_forward_256,
};
pub(crate) use v4s::{
    v4s_aos_32x32_f64, v4s_aos_64x64_f64, v4s_split_32x32_f64, v4s_split_64x64_f64,
};
