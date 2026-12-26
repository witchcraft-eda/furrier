//! AArch64 NEON in-register small Split-Complex (SoA) codelets (`N = 16, 32, 64, 128`).

use core::any::TypeId;
use core::arch::aarch64::{
    float32x4_t, vdupq_n_f32, vdupq_n_f64, vld1q_f32, vld1q_f64, vld2q_f32, vld2q_f64,
    vreinterpretq_f32_f64, vreinterpretq_f64_f32, vst1q_f32, vst1q_f64, vtrn1q_f32, vtrn1q_f64,
    vtrn2q_f32, vtrn2q_f64, vzip1q_f64, vzip2q_f64,
};
use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::super::simd::{NeonF32x4, NeonF64x2, SimdVec};

#[inline(always)]
unsafe fn cmul_v<V: SimdVec>(ar: V, ai: V, br: V, bi: V, inverse: bool) -> (V, V) {
    unsafe {
        if inverse {
            (ar.fmadd(br, ai.mul(bi)), ai.fmadd(br, ar.mul(bi).neg()))
        } else {
            (ar.fmadd(br, ai.mul(bi).neg()), ar.fmadd(bi, ai.mul(br)))
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn bfly4_v<V: SimdVec>(
    v0r: V,
    v0i: V,
    v1r: V,
    v1i: V,
    v2r: V,
    v2i: V,
    v3r: V,
    v3i: V,
    inverse: bool,
) -> [(V, V); 4] {
    unsafe {
        let t0r = v0r.add(v2r);
        let t0i = v0i.add(v2i);
        let t1r = v0r.sub(v2r);
        let t1i = v0i.sub(v2i);
        let t2r = v1r.add(v3r);
        let t2i = v1i.add(v3i);
        let t3r = v1r.sub(v3r);
        let t3i = v1i.sub(v3i);

        let (rot_r, rot_i) = if inverse {
            (t3i.neg(), t3r)
        } else {
            (t3i, t3r.neg())
        };

        [
            (t0r.add(t2r), t0i.add(t2i)),
            (t1r.add(rot_r), t1i.add(rot_i)),
            (t0r.sub(t2r), t0i.sub(t2i)),
            (t1r.sub(rot_r), t1i.sub(rot_i)),
        ]
    }
}

#[inline(always)]
unsafe fn bfly8_v<V: SimdVec>(v: [(V, V); 8], c: V, neg_c: V, inverse: bool) -> [(V, V); 8] {
    unsafe {
        let e = bfly4_v(
            v[0].0, v[0].1, v[2].0, v[2].1, v[4].0, v[4].1, v[6].0, v[6].1, inverse,
        );
        let o = bfly4_v(
            v[1].0, v[1].1, v[3].0, v[3].1, v[5].0, v[5].1, v[7].0, v[7].1, inverse,
        );

        let (u1, u2, u3) = if inverse {
            (
                (c.mul(o[1].0.sub(o[1].1)), c.mul(o[1].1.add(o[1].0))),
                (o[2].1.neg(), o[2].0),
                (neg_c.mul(o[3].0.add(o[3].1)), c.mul(o[3].0.sub(o[3].1))),
            )
        } else {
            (
                (c.mul(o[1].0.add(o[1].1)), c.mul(o[1].1.sub(o[1].0))),
                (o[2].1, o[2].0.neg()),
                (c.mul(o[3].1.sub(o[3].0)), neg_c.mul(o[3].0.add(o[3].1))),
            )
        };

        [
            (e[0].0.add(o[0].0), e[0].1.add(o[0].1)),
            (e[1].0.add(u1.0), e[1].1.add(u1.1)),
            (e[2].0.add(u2.0), e[2].1.add(u2.1)),
            (e[3].0.add(u3.0), e[3].1.add(u3.1)),
            (e[0].0.sub(o[0].0), e[0].1.sub(o[0].1)),
            (e[1].0.sub(u1.0), e[1].1.sub(u1.1)),
            (e[2].0.sub(u2.0), e[2].1.sub(u2.1)),
            (e[3].0.sub(u3.0), e[3].1.sub(u3.1)),
        ]
    }
}

#[inline(always)]
unsafe fn bfly16_v<V: SimdVec>(v: [(V, V); 16], inverse: bool) -> [(V, V); 16] {
    unsafe {
        let c8 = V::splat(V::Scalar::from_f64(0.923_879_532_511_286_7));
        let s8 = V::splat(V::Scalar::from_f64(0.382_683_432_365_089_8));
        let sq = V::splat(V::Scalar::from_f64(core::f64::consts::FRAC_1_SQRT_2));

        let c0 = bfly4_v(
            v[0].0, v[0].1, v[4].0, v[4].1, v[8].0, v[8].1, v[12].0, v[12].1, inverse,
        );
        let c1 = bfly4_v(
            v[1].0, v[1].1, v[5].0, v[5].1, v[9].0, v[9].1, v[13].0, v[13].1, inverse,
        );
        let c2 = bfly4_v(
            v[2].0, v[2].1, v[6].0, v[6].1, v[10].0, v[10].1, v[14].0, v[14].1, inverse,
        );
        let c3 = bfly4_v(
            v[3].0, v[3].1, v[7].0, v[7].1, v[11].0, v[11].1, v[15].0, v[15].1, inverse,
        );

        let (w1i, w2i, w3i, w6i, w9i) = if inverse {
            (s8, sq, c8, sq, s8.neg())
        } else {
            (s8.neg(), sq.neg(), c8.neg(), sq.neg(), s8)
        };
        let neg_sq = sq.neg();
        let neg_c8 = c8.neg();

        let m11 = cmul_v(c1[1].0, c1[1].1, c8, w1i, false);
        let m21 = cmul_v(c2[1].0, c2[1].1, sq, w2i, false);
        let m31 = cmul_v(c3[1].0, c3[1].1, s8, w3i, false);

        let m12 = cmul_v(c1[2].0, c1[2].1, sq, w2i, false);
        let m22 = if inverse {
            (c2[2].1.neg(), c2[2].0)
        } else {
            (c2[2].1, c2[2].0.neg())
        };
        let m32 = cmul_v(c3[2].0, c3[2].1, neg_sq, w6i, false);

        let m13 = cmul_v(c1[3].0, c1[3].1, s8, w3i, false);
        let m23 = cmul_v(c2[3].0, c2[3].1, neg_sq, w6i, false);
        let m33 = cmul_v(c3[3].0, c3[3].1, neg_c8, w9i, false);

        let r0 = bfly4_v(
            c0[0].0, c0[0].1, c1[0].0, c1[0].1, c2[0].0, c2[0].1, c3[0].0, c3[0].1, inverse,
        );
        let r1 = bfly4_v(
            c0[1].0, c0[1].1, m11.0, m11.1, m21.0, m21.1, m31.0, m31.1, inverse,
        );
        let r2 = bfly4_v(
            c0[2].0, c0[2].1, m12.0, m12.1, m22.0, m22.1, m32.0, m32.1, inverse,
        );
        let r3 = bfly4_v(
            c0[3].0, c0[3].1, m13.0, m13.1, m23.0, m23.1, m33.0, m33.1, inverse,
        );

        [
            r0[0], r1[0], r2[0], r3[0], r0[1], r1[1], r2[1], r3[1], r0[2], r1[2], r2[2], r3[2],
            r0[3], r1[3], r2[3], r3[3],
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
pub(super) fn try_fft_16<F: Float>(re: &mut [F], im: &mut [F], inverse: bool) -> bool {
    assert!(re.len() >= 16 && im.len() >= 16);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), 16);
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), 16);
            fft_16_f64(r, i, inverse);
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), 16);
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), 16);
            fft_16_f32(r, i, inverse);
        }
        return true;
    }

    false
}

fn fft_16_f64(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let c8 = 0.923_879_532_511_286_7_f64;
    let s8 = 0.382_683_432_365_089_8_f64;
    let sq = core::f64::consts::FRAC_1_SQRT_2;
    let sgn = if inverse { 1.0_f64 } else { -1.0_f64 };

    unsafe {
        let mut ya = bfly4_v(
            NeonF64x2(vld1q_f64(rp)),
            NeonF64x2(vld1q_f64(ip)),
            NeonF64x2(vld1q_f64(rp.add(4))),
            NeonF64x2(vld1q_f64(ip.add(4))),
            NeonF64x2(vld1q_f64(rp.add(8))),
            NeonF64x2(vld1q_f64(ip.add(8))),
            NeonF64x2(vld1q_f64(rp.add(12))),
            NeonF64x2(vld1q_f64(ip.add(12))),
            inverse,
        );
        let mut yb = bfly4_v(
            NeonF64x2(vld1q_f64(rp.add(2))),
            NeonF64x2(vld1q_f64(ip.add(2))),
            NeonF64x2(vld1q_f64(rp.add(6))),
            NeonF64x2(vld1q_f64(ip.add(6))),
            NeonF64x2(vld1q_f64(rp.add(10))),
            NeonF64x2(vld1q_f64(ip.add(10))),
            NeonF64x2(vld1q_f64(rp.add(14))),
            NeonF64x2(vld1q_f64(ip.add(14))),
            inverse,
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

        ya[1] = cmul_v(
            ya[1].0,
            ya[1].1,
            NeonF64x2(vld1q_f64(w1a_r.as_ptr())),
            NeonF64x2(vld1q_f64(w1a_i.as_ptr())),
            false,
        );
        yb[1] = cmul_v(
            yb[1].0,
            yb[1].1,
            NeonF64x2(vld1q_f64(w1b_r.as_ptr())),
            NeonF64x2(vld1q_f64(w1b_i.as_ptr())),
            false,
        );
        ya[2] = cmul_v(
            ya[2].0,
            ya[2].1,
            NeonF64x2(vld1q_f64(w2a_r.as_ptr())),
            NeonF64x2(vld1q_f64(w2a_i.as_ptr())),
            false,
        );
        yb[2] = cmul_v(
            yb[2].0,
            yb[2].1,
            NeonF64x2(vld1q_f64(w2b_r.as_ptr())),
            NeonF64x2(vld1q_f64(w2b_i.as_ptr())),
            false,
        );
        ya[3] = cmul_v(
            ya[3].0,
            ya[3].1,
            NeonF64x2(vld1q_f64(w3a_r.as_ptr())),
            NeonF64x2(vld1q_f64(w3a_i.as_ptr())),
            false,
        );
        yb[3] = cmul_v(
            yb[3].0,
            yb[3].1,
            NeonF64x2(vld1q_f64(w3b_r.as_ptr())),
            NeonF64x2(vld1q_f64(w3b_i.as_ptr())),
            false,
        );

        let oa = bfly4_v(
            NeonF64x2(vtrn1q_f64(ya[0].0.0, ya[1].0.0)),
            NeonF64x2(vtrn1q_f64(ya[0].1.0, ya[1].1.0)),
            NeonF64x2(vtrn2q_f64(ya[0].0.0, ya[1].0.0)),
            NeonF64x2(vtrn2q_f64(ya[0].1.0, ya[1].1.0)),
            NeonF64x2(vtrn1q_f64(yb[0].0.0, yb[1].0.0)),
            NeonF64x2(vtrn1q_f64(yb[0].1.0, yb[1].1.0)),
            NeonF64x2(vtrn2q_f64(yb[0].0.0, yb[1].0.0)),
            NeonF64x2(vtrn2q_f64(yb[0].1.0, yb[1].1.0)),
            inverse,
        );
        let ob = bfly4_v(
            NeonF64x2(vtrn1q_f64(ya[2].0.0, ya[3].0.0)),
            NeonF64x2(vtrn1q_f64(ya[2].1.0, ya[3].1.0)),
            NeonF64x2(vtrn2q_f64(ya[2].0.0, ya[3].0.0)),
            NeonF64x2(vtrn2q_f64(ya[2].1.0, ya[3].1.0)),
            NeonF64x2(vtrn1q_f64(yb[2].0.0, yb[3].0.0)),
            NeonF64x2(vtrn1q_f64(yb[2].1.0, yb[3].1.0)),
            NeonF64x2(vtrn2q_f64(yb[2].0.0, yb[3].0.0)),
            NeonF64x2(vtrn2q_f64(yb[2].1.0, yb[3].1.0)),
            inverse,
        );

        for k2 in 0..4usize {
            vst1q_f64(rp.add(4 * k2), oa[k2].0.0);
            vst1q_f64(ip.add(4 * k2), oa[k2].1.0);
            vst1q_f64(rp.add(4 * k2 + 2), ob[k2].0.0);
            vst1q_f64(ip.add(4 * k2 + 2), ob[k2].1.0);
        }
    }
}

fn fft_16_f32(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let c8 = 0.923_879_532_511_286_7_f64 as f32;
    let s8 = 0.382_683_432_365_089_8_f64 as f32;
    let sq = core::f64::consts::FRAC_1_SQRT_2 as f32;
    let sgn = if inverse { 1.0_f32 } else { -1.0_f32 };

    unsafe {
        let mut y = bfly4_v(
            NeonF32x4(vld1q_f32(rp)),
            NeonF32x4(vld1q_f32(ip)),
            NeonF32x4(vld1q_f32(rp.add(4))),
            NeonF32x4(vld1q_f32(ip.add(4))),
            NeonF32x4(vld1q_f32(rp.add(8))),
            NeonF32x4(vld1q_f32(ip.add(8))),
            NeonF32x4(vld1q_f32(rp.add(12))),
            NeonF32x4(vld1q_f32(ip.add(12))),
            inverse,
        );

        let w1r = [1.0_f32, c8, sq, s8];
        let w1i = [0.0_f32, sgn * s8, sgn * sq, sgn * c8];
        let w2r = [1.0_f32, sq, 0.0, -sq];
        let w2i = [0.0_f32, sgn * sq, sgn, sgn * sq];
        let w3r = [1.0_f32, s8, -sq, -c8];
        let w3i = [0.0_f32, sgn * c8, sgn * sq, -sgn * s8];

        y[1] = cmul_v(
            y[1].0,
            y[1].1,
            NeonF32x4(vld1q_f32(w1r.as_ptr())),
            NeonF32x4(vld1q_f32(w1i.as_ptr())),
            false,
        );
        y[2] = cmul_v(
            y[2].0,
            y[2].1,
            NeonF32x4(vld1q_f32(w2r.as_ptr())),
            NeonF32x4(vld1q_f32(w2i.as_ptr())),
            false,
        );
        y[3] = cmul_v(
            y[3].0,
            y[3].1,
            NeonF32x4(vld1q_f32(w3r.as_ptr())),
            NeonF32x4(vld1q_f32(w3i.as_ptr())),
            false,
        );

        let tr = transpose_4x4_f32(y[0].0.0, y[1].0.0, y[2].0.0, y[3].0.0);
        let ti = transpose_4x4_f32(y[0].1.0, y[1].1.0, y[2].1.0, y[3].1.0);

        let out = bfly4_v(
            NeonF32x4(tr[0]),
            NeonF32x4(ti[0]),
            NeonF32x4(tr[1]),
            NeonF32x4(ti[1]),
            NeonF32x4(tr[2]),
            NeonF32x4(ti[2]),
            NeonF32x4(tr[3]),
            NeonF32x4(ti[3]),
            inverse,
        );

        for (k2, &(or, oi)) in out.iter().enumerate() {
            vst1q_f32(rp.add(4 * k2), or.0);
            vst1q_f32(ip.add(4 * k2), oi.0);
        }
    }
}

#[inline]
pub(super) fn try_fft_32<F: Float>(
    re: &mut [F],
    im: &mut [F],
    twiddles: &[Complex<F>; 24],
    inverse: bool,
) -> bool {
    assert!(re.len() >= 32 && im.len() >= 32);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), 32);
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), 32);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 24]>());
            fft_32_f64(r, i, tw, inverse);
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), 32);
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), 32);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 24]>());
            fft_32_f32(r, i, tw, inverse);
        }
        return true;
    }

    false
}

fn fft_32_f64(re: &mut [f64], im: &mut [f64], twiddles: &[Complex<f64>; 24], inverse: bool) {
    let mut tmp_re = [MaybeUninit::<f64>::uninit(); 32];
    let mut tmp_im = [MaybeUninit::<f64>::uninit(); 32];
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let tw_ptr = twiddles.as_ptr().cast::<f64>();
    let tr = tmp_re.as_mut_ptr().cast::<f64>();
    let ti = tmp_im.as_mut_ptr().cast::<f64>();

    unsafe {
        for c_pair in 0..4usize {
            let col = 2 * c_pair;
            let mut y = bfly4_v(
                NeonF64x2(vld1q_f64(rp.add(col))),
                NeonF64x2(vld1q_f64(ip.add(col))),
                NeonF64x2(vld1q_f64(rp.add(8 + col))),
                NeonF64x2(vld1q_f64(ip.add(8 + col))),
                NeonF64x2(vld1q_f64(rp.add(16 + col))),
                NeonF64x2(vld1q_f64(ip.add(16 + col))),
                NeonF64x2(vld1q_f64(rp.add(24 + col))),
                NeonF64x2(vld1q_f64(ip.add(24 + col))),
                inverse,
            );

            let w1 = vld2q_f64(tw_ptr.add(2 * col));
            let w2 = vld2q_f64(tw_ptr.add(2 * (8 + col)));
            let w3 = vld2q_f64(tw_ptr.add(2 * (16 + col)));
            y[1] = cmul_v(y[1].0, y[1].1, NeonF64x2(w1.0), NeonF64x2(w1.1), inverse);
            y[2] = cmul_v(y[2].0, y[2].1, NeonF64x2(w2.0), NeonF64x2(w2.1), inverse);
            y[3] = cmul_v(y[3].0, y[3].1, NeonF64x2(w3.0), NeonF64x2(w3.1), inverse);

            let off0 = 4 * col;
            let off1 = 4 * (col + 1);
            vst1q_f64(tr.add(off0), vtrn1q_f64(y[0].0.0, y[1].0.0));
            vst1q_f64(ti.add(off0), vtrn1q_f64(y[0].1.0, y[1].1.0));
            vst1q_f64(tr.add(off0 + 2), vtrn1q_f64(y[2].0.0, y[3].0.0));
            vst1q_f64(ti.add(off0 + 2), vtrn1q_f64(y[2].1.0, y[3].1.0));

            vst1q_f64(tr.add(off1), vtrn2q_f64(y[0].0.0, y[1].0.0));
            vst1q_f64(ti.add(off1), vtrn2q_f64(y[0].1.0, y[1].1.0));
            vst1q_f64(tr.add(off1 + 2), vtrn2q_f64(y[2].0.0, y[3].0.0));
            vst1q_f64(ti.add(off1 + 2), vtrn2q_f64(y[2].1.0, y[3].1.0));
        }

        let c = NeonF64x2(vdupq_n_f64(core::f64::consts::FRAC_1_SQRT_2));
        let neg_c = NeonF64x2(vdupq_n_f64(-core::f64::consts::FRAC_1_SQRT_2));
        let zero = NeonF64x2(vdupq_n_f64(0.0));

        for k_pair in 0..2usize {
            let k_off = 2 * k_pair;
            let mut x = [(zero, zero); 8];

            for (n2, slot) in x.iter_mut().enumerate() {
                let off = 4 * n2 + k_off;
                *slot = (
                    NeonF64x2(vld1q_f64(tr.add(off))),
                    NeonF64x2(vld1q_f64(ti.add(off))),
                );
            }

            let out = bfly8_v(x, c, neg_c, inverse);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst1q_f64(rp.add(4 * k2 + k_off), or.0);
                vst1q_f64(ip.add(4 * k2 + k_off), oi.0);
            }
        }
    }
}

fn fft_32_f32(re: &mut [f32], im: &mut [f32], twiddles: &[Complex<f32>; 24], inverse: bool) {
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let tw_ptr = twiddles.as_ptr().cast::<f32>();

    unsafe {
        let mut ya = bfly4_v(
            NeonF32x4(vld1q_f32(rp)),
            NeonF32x4(vld1q_f32(ip)),
            NeonF32x4(vld1q_f32(rp.add(8))),
            NeonF32x4(vld1q_f32(ip.add(8))),
            NeonF32x4(vld1q_f32(rp.add(16))),
            NeonF32x4(vld1q_f32(ip.add(16))),
            NeonF32x4(vld1q_f32(rp.add(24))),
            NeonF32x4(vld1q_f32(ip.add(24))),
            inverse,
        );
        let wa1 = vld2q_f32(tw_ptr);
        let wa2 = vld2q_f32(tw_ptr.add(16));
        let wa3 = vld2q_f32(tw_ptr.add(32));
        ya[1] = cmul_v(
            ya[1].0,
            ya[1].1,
            NeonF32x4(wa1.0),
            NeonF32x4(wa1.1),
            inverse,
        );
        ya[2] = cmul_v(
            ya[2].0,
            ya[2].1,
            NeonF32x4(wa2.0),
            NeonF32x4(wa2.1),
            inverse,
        );
        ya[3] = cmul_v(
            ya[3].0,
            ya[3].1,
            NeonF32x4(wa3.0),
            NeonF32x4(wa3.1),
            inverse,
        );
        let tra = transpose_4x4_f32(ya[0].0.0, ya[1].0.0, ya[2].0.0, ya[3].0.0);
        let tia = transpose_4x4_f32(ya[0].1.0, ya[1].1.0, ya[2].1.0, ya[3].1.0);

        let mut yb = bfly4_v(
            NeonF32x4(vld1q_f32(rp.add(4))),
            NeonF32x4(vld1q_f32(ip.add(4))),
            NeonF32x4(vld1q_f32(rp.add(12))),
            NeonF32x4(vld1q_f32(ip.add(12))),
            NeonF32x4(vld1q_f32(rp.add(20))),
            NeonF32x4(vld1q_f32(ip.add(20))),
            NeonF32x4(vld1q_f32(rp.add(28))),
            NeonF32x4(vld1q_f32(ip.add(28))),
            inverse,
        );
        let wb1 = vld2q_f32(tw_ptr.add(8));
        let wb2 = vld2q_f32(tw_ptr.add(24));
        let wb3 = vld2q_f32(tw_ptr.add(40));
        yb[1] = cmul_v(
            yb[1].0,
            yb[1].1,
            NeonF32x4(wb1.0),
            NeonF32x4(wb1.1),
            inverse,
        );
        yb[2] = cmul_v(
            yb[2].0,
            yb[2].1,
            NeonF32x4(wb2.0),
            NeonF32x4(wb2.1),
            inverse,
        );
        yb[3] = cmul_v(
            yb[3].0,
            yb[3].1,
            NeonF32x4(wb3.0),
            NeonF32x4(wb3.1),
            inverse,
        );
        let trb = transpose_4x4_f32(yb[0].0.0, yb[1].0.0, yb[2].0.0, yb[3].0.0);
        let tib = transpose_4x4_f32(yb[0].1.0, yb[1].1.0, yb[2].1.0, yb[3].1.0);

        let c = NeonF32x4(vdupq_n_f32(core::f64::consts::FRAC_1_SQRT_2 as f32));
        let neg_c = NeonF32x4(vdupq_n_f32(-(core::f64::consts::FRAC_1_SQRT_2 as f32)));
        let out = bfly8_v(
            [
                (NeonF32x4(tra[0]), NeonF32x4(tia[0])),
                (NeonF32x4(tra[1]), NeonF32x4(tia[1])),
                (NeonF32x4(tra[2]), NeonF32x4(tia[2])),
                (NeonF32x4(tra[3]), NeonF32x4(tia[3])),
                (NeonF32x4(trb[0]), NeonF32x4(tib[0])),
                (NeonF32x4(trb[1]), NeonF32x4(tib[1])),
                (NeonF32x4(trb[2]), NeonF32x4(tib[2])),
                (NeonF32x4(trb[3]), NeonF32x4(tib[3])),
            ],
            c,
            neg_c,
            inverse,
        );

        for (k2, &(or, oi)) in out.iter().enumerate() {
            vst1q_f32(rp.add(4 * k2), or.0);
            vst1q_f32(ip.add(4 * k2), oi.0);
        }
    }
}

#[inline]
pub(super) fn try_fft_64<F: Float>(
    re: &mut [F],
    im: &mut [F],
    twiddles: &[Complex<F>; 56],
    inverse: bool,
) -> bool {
    assert!(re.len() >= 64 && im.len() >= 64);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), 64);
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), 64);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 56]>());
            fft_64_f64(r, i, tw, inverse);
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), 64);
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), 64);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 56]>());
            fft_64_f32(r, i, tw, inverse);
        }
        return true;
    }

    false
}

fn fft_64_f64(re: &mut [f64], im: &mut [f64], twiddles: &[Complex<f64>; 56], inverse: bool) {
    let mut tmp_re = [MaybeUninit::<f64>::uninit(); 64];
    let mut tmp_im = [MaybeUninit::<f64>::uninit(); 64];
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let tw_ptr = twiddles.as_ptr().cast::<f64>();
    let tr = tmp_re.as_mut_ptr().cast::<f64>();
    let ti = tmp_im.as_mut_ptr().cast::<f64>();

    unsafe {
        let c = NeonF64x2(vdupq_n_f64(core::f64::consts::FRAC_1_SQRT_2));
        let neg_c = NeonF64x2(vdupq_n_f64(-core::f64::consts::FRAC_1_SQRT_2));
        let zero = NeonF64x2(vdupq_n_f64(0.0));

        for c_pair in 0..4usize {
            let col = 2 * c_pair;
            let mut x = [(zero, zero); 8];

            for (n1, slot) in x.iter_mut().enumerate() {
                let off = 8 * n1 + col;
                *slot = (
                    NeonF64x2(vld1q_f64(rp.add(off))),
                    NeonF64x2(vld1q_f64(ip.add(off))),
                );
            }

            let mut y = bfly8_v(x, c, neg_c, inverse);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = vld2q_f64(tw_ptr.add(2 * ((k1 - 1) * 8 + col)));
                *slot = cmul_v(slot.0, slot.1, NeonF64x2(w.0), NeonF64x2(w.1), inverse);
            }

            for k_pair in 0..4usize {
                let k0 = 2 * k_pair;
                vst1q_f64(tr.add(8 * col + k0), vtrn1q_f64(y[k0].0.0, y[k0 + 1].0.0));
                vst1q_f64(ti.add(8 * col + k0), vtrn1q_f64(y[k0].1.0, y[k0 + 1].1.0));
                vst1q_f64(
                    tr.add(8 * (col + 1) + k0),
                    vtrn2q_f64(y[k0].0.0, y[k0 + 1].0.0),
                );
                vst1q_f64(
                    ti.add(8 * (col + 1) + k0),
                    vtrn2q_f64(y[k0].1.0, y[k0 + 1].1.0),
                );
            }
        }

        for k_pair in 0..4usize {
            let k_off = 2 * k_pair;
            let mut x = [(zero, zero); 8];

            for (n2, slot) in x.iter_mut().enumerate() {
                let off = 8 * n2 + k_off;
                *slot = (
                    NeonF64x2(vld1q_f64(tr.add(off))),
                    NeonF64x2(vld1q_f64(ti.add(off))),
                );
            }

            let out = bfly8_v(x, c, neg_c, inverse);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst1q_f64(rp.add(8 * k2 + k_off), or.0);
                vst1q_f64(ip.add(8 * k2 + k_off), oi.0);
            }
        }
    }
}

fn fft_64_f32(re: &mut [f32], im: &mut [f32], twiddles: &[Complex<f32>; 56], inverse: bool) {
    let mut tmp_re = [MaybeUninit::<f32>::uninit(); 64];
    let mut tmp_im = [MaybeUninit::<f32>::uninit(); 64];
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let tw_ptr = twiddles.as_ptr().cast::<f32>();
    let tr = tmp_re.as_mut_ptr().cast::<f32>();
    let ti = tmp_im.as_mut_ptr().cast::<f32>();

    unsafe {
        let c = NeonF32x4(vdupq_n_f32(core::f64::consts::FRAC_1_SQRT_2 as f32));
        let neg_c = NeonF32x4(vdupq_n_f32(-(core::f64::consts::FRAC_1_SQRT_2 as f32)));
        let zero = NeonF32x4(vdupq_n_f32(0.0));

        for half in 0..2usize {
            let col = 4 * half;
            let mut x = [(zero, zero); 8];

            for (n1, slot) in x.iter_mut().enumerate() {
                let off = 8 * n1 + col;
                *slot = (
                    NeonF32x4(vld1q_f32(rp.add(off))),
                    NeonF32x4(vld1q_f32(ip.add(off))),
                );
            }

            let mut y = bfly8_v(x, c, neg_c, inverse);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = vld2q_f32(tw_ptr.add(2 * ((k1 - 1) * 8 + col)));
                *slot = cmul_v(slot.0, slot.1, NeonF32x4(w.0), NeonF32x4(w.1), inverse);
            }

            let tr0 = transpose_4x4_f32(y[0].0.0, y[1].0.0, y[2].0.0, y[3].0.0);
            let ti0 = transpose_4x4_f32(y[0].1.0, y[1].1.0, y[2].1.0, y[3].1.0);
            let tr1 = transpose_4x4_f32(y[4].0.0, y[5].0.0, y[6].0.0, y[7].0.0);
            let ti1 = transpose_4x4_f32(y[4].1.0, y[5].1.0, y[6].1.0, y[7].1.0);

            for r in 0..4 {
                vst1q_f32(tr.add(8 * (col + r)), tr0[r]);
                vst1q_f32(ti.add(8 * (col + r)), ti0[r]);
                vst1q_f32(tr.add(8 * (col + r) + 4), tr1[r]);
                vst1q_f32(ti.add(8 * (col + r) + 4), ti1[r]);
            }
        }

        for half in 0..2usize {
            let k_off = 4 * half;
            let mut x = [(zero, zero); 8];

            for (n2, slot) in x.iter_mut().enumerate() {
                let off = 8 * n2 + k_off;
                *slot = (
                    NeonF32x4(vld1q_f32(tr.add(off))),
                    NeonF32x4(vld1q_f32(ti.add(off))),
                );
            }

            let out = bfly8_v(x, c, neg_c, inverse);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst1q_f32(rp.add(8 * k2 + k_off), or.0);
                vst1q_f32(ip.add(8 * k2 + k_off), oi.0);
            }
        }
    }
}

#[inline]
pub(super) fn try_fft_128<F: Float>(
    re: &mut [F],
    im: &mut [F],
    twiddles: &[Complex<F>; 112],
    inverse: bool,
) -> bool {
    assert!(re.len() >= 128 && im.len() >= 128);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), 128);
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), 128);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 112]>());
            fft_128_f64(r, i, tw, inverse);
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), 128);
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), 128);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 112]>());
            fft_128_f32(r, i, tw, inverse);
        }
        return true;
    }

    false
}

fn fft_128_f64(re: &mut [f64], im: &mut [f64], twiddles: &[Complex<f64>; 112], inverse: bool) {
    let mut tmp_re = [MaybeUninit::<f64>::uninit(); 128];
    let mut tmp_im = [MaybeUninit::<f64>::uninit(); 128];
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let tw_ptr = twiddles.as_ptr().cast::<f64>();
    let tr = tmp_re.as_mut_ptr().cast::<f64>();
    let ti = tmp_im.as_mut_ptr().cast::<f64>();

    unsafe {
        let c = NeonF64x2(vdupq_n_f64(core::f64::consts::FRAC_1_SQRT_2));
        let neg_c = NeonF64x2(vdupq_n_f64(-core::f64::consts::FRAC_1_SQRT_2));
        let zero = NeonF64x2(vdupq_n_f64(0.0));

        for c_pair in 0..8usize {
            let col = 2 * c_pair;
            let mut x = [(zero, zero); 8];

            for (n1, slot) in x.iter_mut().enumerate() {
                let off = 16 * n1 + col;
                *slot = (
                    NeonF64x2(vld1q_f64(rp.add(off))),
                    NeonF64x2(vld1q_f64(ip.add(off))),
                );
            }

            let mut y = bfly8_v(x, c, neg_c, inverse);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = vld2q_f64(tw_ptr.add(2 * ((k1 - 1) * 16 + col)));
                *slot = cmul_v(slot.0, slot.1, NeonF64x2(w.0), NeonF64x2(w.1), inverse);
            }

            for k_pair in 0..4usize {
                let k0 = 2 * k_pair;
                vst1q_f64(tr.add(8 * col + k0), vtrn1q_f64(y[k0].0.0, y[k0 + 1].0.0));
                vst1q_f64(ti.add(8 * col + k0), vtrn1q_f64(y[k0].1.0, y[k0 + 1].1.0));
                vst1q_f64(
                    tr.add(8 * (col + 1) + k0),
                    vtrn2q_f64(y[k0].0.0, y[k0 + 1].0.0),
                );
                vst1q_f64(
                    ti.add(8 * (col + 1) + k0),
                    vtrn2q_f64(y[k0].1.0, y[k0 + 1].1.0),
                );
            }
        }

        for k_pair in 0..4usize {
            let k_off = 2 * k_pair;
            let mut x = [(zero, zero); 16];

            for (n2, slot) in x.iter_mut().enumerate() {
                let off = 8 * n2 + k_off;
                *slot = (
                    NeonF64x2(vld1q_f64(tr.add(off))),
                    NeonF64x2(vld1q_f64(ti.add(off))),
                );
            }

            let out = bfly16_v(x, inverse);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst1q_f64(rp.add(8 * k2 + k_off), or.0);
                vst1q_f64(ip.add(8 * k2 + k_off), oi.0);
            }
        }
    }
}

fn fft_128_f32(re: &mut [f32], im: &mut [f32], twiddles: &[Complex<f32>; 112], inverse: bool) {
    let mut tmp_re = [MaybeUninit::<f32>::uninit(); 128];
    let mut tmp_im = [MaybeUninit::<f32>::uninit(); 128];
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let tw_ptr = twiddles.as_ptr().cast::<f32>();
    let tr = tmp_re.as_mut_ptr().cast::<f32>();
    let ti = tmp_im.as_mut_ptr().cast::<f32>();

    unsafe {
        let c = NeonF32x4(vdupq_n_f32(core::f64::consts::FRAC_1_SQRT_2 as f32));
        let neg_c = NeonF32x4(vdupq_n_f32(-(core::f64::consts::FRAC_1_SQRT_2 as f32)));
        let zero = NeonF32x4(vdupq_n_f32(0.0));

        for quarter in 0..4usize {
            let col = 4 * quarter;
            let mut x = [(zero, zero); 8];

            for (n1, slot) in x.iter_mut().enumerate() {
                let off = 16 * n1 + col;
                *slot = (
                    NeonF32x4(vld1q_f32(rp.add(off))),
                    NeonF32x4(vld1q_f32(ip.add(off))),
                );
            }

            let mut y = bfly8_v(x, c, neg_c, inverse);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = vld2q_f32(tw_ptr.add(2 * ((k1 - 1) * 16 + col)));
                *slot = cmul_v(slot.0, slot.1, NeonF32x4(w.0), NeonF32x4(w.1), inverse);
            }

            let tr0 = transpose_4x4_f32(y[0].0.0, y[1].0.0, y[2].0.0, y[3].0.0);
            let ti0 = transpose_4x4_f32(y[0].1.0, y[1].1.0, y[2].1.0, y[3].1.0);
            let tr1 = transpose_4x4_f32(y[4].0.0, y[5].0.0, y[6].0.0, y[7].0.0);
            let ti1 = transpose_4x4_f32(y[4].1.0, y[5].1.0, y[6].1.0, y[7].1.0);

            for r in 0..4 {
                vst1q_f32(tr.add(8 * (col + r)), tr0[r]);
                vst1q_f32(ti.add(8 * (col + r)), ti0[r]);
                vst1q_f32(tr.add(8 * (col + r) + 4), tr1[r]);
                vst1q_f32(ti.add(8 * (col + r) + 4), ti1[r]);
            }
        }

        for half in 0..2usize {
            let k_off = 4 * half;
            let mut x = [(zero, zero); 16];

            for (n2, slot) in x.iter_mut().enumerate() {
                let off = 8 * n2 + k_off;
                *slot = (
                    NeonF32x4(vld1q_f32(tr.add(off))),
                    NeonF32x4(vld1q_f32(ti.add(off))),
                );
            }

            let out = bfly16_v(x, inverse);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst1q_f32(rp.add(8 * k2 + k_off), or.0);
                vst1q_f32(ip.add(8 * k2 + k_off), oi.0);
            }
        }
    }
}
