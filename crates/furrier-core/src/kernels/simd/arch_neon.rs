//! AArch64 NEON [`SimdVec`](super::SimdVec) implementations (`f64x2`, `f32x4`).

use core::arch::aarch64::{
    float32x4_t, float32x4x2_t, float64x2_t, float64x2x2_t, vaddq_f32, vaddq_f64, vaddq_u32,
    vaddq_u64, vaddvq_f32, vaddvq_f64, vandq_u32, vandq_u64, vbslq_f32, vbslq_f64, vcgtq_f32,
    vcgtq_f64, vcombine_f32, vdupq_n_f32, vdupq_n_f64, vdupq_n_u32, vdupq_n_u64, vextq_f32,
    vextq_f64, vfmaq_f32, vfmaq_f64, vfmsq_f32, vfmsq_f64, vld1_f32, vld1q_f32, vld1q_f64,
    vld2q_f32, vld2q_f64, vld3q_f32, vld3q_f64, vmaxq_f32, vmaxq_f64, vmulq_f32, vmulq_f64,
    vnegq_f32, vnegq_f64, vreinterpretq_f32_f64, vreinterpretq_f32_u32, vreinterpretq_f64_f32,
    vreinterpretq_f64_u64, vreinterpretq_u32_f32, vreinterpretq_u64_f64, vrev64q_f32, vshlq_n_u32,
    vshlq_n_u64, vsqrtq_f32, vsqrtq_f64, vst1q_f32, vst1q_f64, vst2q_f32, vst2q_f64, vsubq_f32,
    vsubq_f64, vtrn1q_f32, vtrn1q_f64, vtrn2q_f32, vtrn2q_f64, vuzp1q_f32, vuzp2q_f32, vzip1q_f64,
    vzip2q_f64,
};
use core::mem::MaybeUninit;

use broomstick_complex::Complex;

use super::SimdVec;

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

#[derive(Clone, Copy)]
pub(crate) struct NeonF64x2(pub(crate) float64x2_t);

impl SimdVec for NeonF64x2 {
    type Scalar = f64;
    const LANES: usize = 2;

    #[inline(always)]
    unsafe fn splat(v: f64) -> Self {
        Self(unsafe { vdupq_n_f64(v) })
    }

    #[inline(always)]
    unsafe fn add(self, rhs: Self) -> Self {
        Self(unsafe { vaddq_f64(self.0, rhs.0) })
    }

    #[inline(always)]
    unsafe fn sub(self, rhs: Self) -> Self {
        Self(unsafe { vsubq_f64(self.0, rhs.0) })
    }

    #[inline(always)]
    unsafe fn mul(self, rhs: Self) -> Self {
        Self(unsafe { vmulq_f64(self.0, rhs.0) })
    }

    #[inline(always)]
    unsafe fn neg(self) -> Self {
        Self(unsafe { vnegq_f64(self.0) })
    }

    #[inline(always)]
    unsafe fn fmadd(self, b: Self, c: Self) -> Self {
        Self(unsafe { vfmaq_f64(c.0, self.0, b.0) })
    }

    #[inline(always)]
    unsafe fn fmsub(self, b: Self, c: Self) -> Self {
        Self(unsafe { vfmaq_f64(vnegq_f64(c.0), self.0, b.0) })
    }

    #[inline(always)]
    unsafe fn fnmadd(self, b: Self, c: Self) -> Self {
        Self(unsafe { vfmsq_f64(c.0, self.0, b.0) })
    }

    #[inline(always)]
    unsafe fn load_real(ptr: *const f64) -> Self {
        Self(unsafe { vld1q_f64(ptr) })
    }

    #[inline(always)]
    unsafe fn store_real(ptr: *mut MaybeUninit<f64>, v: Self) {
        unsafe { vst1q_f64(ptr.cast::<f64>(), v.0) };
    }

    #[inline(always)]
    unsafe fn load_strided2(ptr: *const f64) -> [Self; 2] {
        unsafe {
            let a = vld1q_f64(ptr);
            let b = vld1q_f64(ptr.add(2));
            [Self(vtrn1q_f64(a, b)), Self(vtrn2q_f64(a, b))]
        }
    }

    #[inline(always)]
    unsafe fn load_strided3(ptr: *const f64) -> [Self; 3] {
        let v = unsafe { vld3q_f64(ptr) };
        [Self(v.0), Self(v.1), Self(v.2)]
    }

    #[inline(always)]
    unsafe fn load_strided4(ptr: *const f64) -> [Self; 4] {
        unsafe {
            let a0 = vld1q_f64(ptr);
            let a1 = vld1q_f64(ptr.add(2));
            let b0 = vld1q_f64(ptr.add(4));
            let b1 = vld1q_f64(ptr.add(6));

            [
                Self(vtrn1q_f64(a0, b0)),
                Self(vtrn2q_f64(a0, b0)),
                Self(vtrn1q_f64(a1, b1)),
                Self(vtrn2q_f64(a1, b1)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn load_strided8(ptr: *const f64) -> [Self; 8] {
        unsafe {
            let a0 = vld1q_f64(ptr);
            let a1 = vld1q_f64(ptr.add(2));
            let a2 = vld1q_f64(ptr.add(4));
            let a3 = vld1q_f64(ptr.add(6));
            let b0 = vld1q_f64(ptr.add(8));
            let b1 = vld1q_f64(ptr.add(10));
            let b2 = vld1q_f64(ptr.add(12));
            let b3 = vld1q_f64(ptr.add(14));

            [
                Self(vtrn1q_f64(a0, b0)),
                Self(vtrn2q_f64(a0, b0)),
                Self(vtrn1q_f64(a1, b1)),
                Self(vtrn2q_f64(a1, b1)),
                Self(vtrn1q_f64(a2, b2)),
                Self(vtrn2q_f64(a2, b2)),
                Self(vtrn1q_f64(a3, b3)),
                Self(vtrn2q_f64(a3, b3)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn load_strided16(ptr: *const f64) -> [Self; 16] {
        unsafe {
            let a0 = vld1q_f64(ptr);
            let a1 = vld1q_f64(ptr.add(2));
            let a2 = vld1q_f64(ptr.add(4));
            let a3 = vld1q_f64(ptr.add(6));
            let a4 = vld1q_f64(ptr.add(8));
            let a5 = vld1q_f64(ptr.add(10));
            let a6 = vld1q_f64(ptr.add(12));
            let a7 = vld1q_f64(ptr.add(14));
            let b0 = vld1q_f64(ptr.add(16));
            let b1 = vld1q_f64(ptr.add(18));
            let b2 = vld1q_f64(ptr.add(20));
            let b3 = vld1q_f64(ptr.add(22));
            let b4 = vld1q_f64(ptr.add(24));
            let b5 = vld1q_f64(ptr.add(26));
            let b6 = vld1q_f64(ptr.add(28));
            let b7 = vld1q_f64(ptr.add(30));

            [
                Self(vtrn1q_f64(a0, b0)),
                Self(vtrn2q_f64(a0, b0)),
                Self(vtrn1q_f64(a1, b1)),
                Self(vtrn2q_f64(a1, b1)),
                Self(vtrn1q_f64(a2, b2)),
                Self(vtrn2q_f64(a2, b2)),
                Self(vtrn1q_f64(a3, b3)),
                Self(vtrn2q_f64(a3, b3)),
                Self(vtrn1q_f64(a4, b4)),
                Self(vtrn2q_f64(a4, b4)),
                Self(vtrn1q_f64(a5, b5)),
                Self(vtrn2q_f64(a5, b5)),
                Self(vtrn1q_f64(a6, b6)),
                Self(vtrn2q_f64(a6, b6)),
                Self(vtrn1q_f64(a7, b7)),
                Self(vtrn2q_f64(a7, b7)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn gather_real<const STRIDE: usize>(ptr: *const f64) -> Self {
        unsafe {
            let arr = [*ptr, *ptr.add(STRIDE)];
            Self(vld1q_f64(arr.as_ptr()))
        }
    }

    #[inline(always)]
    unsafe fn store_interleaved4(dst: *mut f64, v: [Self; 4]) {
        unsafe {
            vst1q_f64(dst, vtrn1q_f64(v[0].0, v[1].0));
            vst1q_f64(dst.add(2), vtrn1q_f64(v[2].0, v[3].0));
            vst1q_f64(dst.add(4), vtrn2q_f64(v[0].0, v[1].0));
            vst1q_f64(dst.add(6), vtrn2q_f64(v[2].0, v[3].0));
        }
    }

    #[inline(always)]
    unsafe fn store_interleaved8(dst: *mut f64, v: [Self; 8]) {
        unsafe {
            vst1q_f64(dst, vtrn1q_f64(v[0].0, v[1].0));
            vst1q_f64(dst.add(2), vtrn1q_f64(v[2].0, v[3].0));
            vst1q_f64(dst.add(4), vtrn1q_f64(v[4].0, v[5].0));
            vst1q_f64(dst.add(6), vtrn1q_f64(v[6].0, v[7].0));

            vst1q_f64(dst.add(8), vtrn2q_f64(v[0].0, v[1].0));
            vst1q_f64(dst.add(10), vtrn2q_f64(v[2].0, v[3].0));
            vst1q_f64(dst.add(12), vtrn2q_f64(v[4].0, v[5].0));
            vst1q_f64(dst.add(14), vtrn2q_f64(v[6].0, v[7].0));
        }
    }

    #[inline(always)]
    unsafe fn load_transposed_real_block(base: *const f64, row_stride: usize, out: &mut [Self]) {
        unsafe {
            let r0 = vld1q_f64(base);
            let r1 = vld1q_f64(base.add(row_stride));
            out[0] = Self(vtrn1q_f64(r0, r1));
            out[1] = Self(vtrn2q_f64(r0, r1));
        }
    }

    #[inline(always)]
    unsafe fn load_complex(ptr: *const Complex<f64>) -> (Self, Self) {
        let v = unsafe { vld2q_f64(ptr.cast::<f64>()) };
        (Self(v.0), Self(v.1))
    }

    #[inline(always)]
    unsafe fn store_complex(ptr: *mut MaybeUninit<Complex<f64>>, re: Self, im: Self) {
        unsafe { vst2q_f64(ptr.cast::<f64>(), float64x2x2_t(re.0, im.0)) };
    }

    #[inline(always)]
    unsafe fn load_complex_rev(ptr: *const Complex<f64>) -> (Self, Self) {
        let v = unsafe { vld2q_f64(ptr.cast::<f64>()) };
        unsafe {
            (
                Self(vextq_f64::<1>(v.0, v.0)),
                Self(vextq_f64::<1>(v.1, v.1)),
            )
        }
    }

    #[inline(always)]
    unsafe fn store_complex_rev(ptr: *mut MaybeUninit<Complex<f64>>, re: Self, im: Self) {
        unsafe {
            let r = vextq_f64::<1>(re.0, re.0);
            let i = vextq_f64::<1>(im.0, im.0);

            vst2q_f64(ptr.cast::<f64>(), float64x2x2_t(r, i));
        }
    }

    #[inline(always)]
    unsafe fn gather_complex<const STRIDE: usize>(ptr: *const Complex<f64>) -> (Self, Self) {
        unsafe {
            let a = vld1q_f64(ptr.cast::<f64>());
            let b = vld1q_f64(ptr.add(STRIDE).cast::<f64>());

            (Self(vtrn1q_f64(a, b)), Self(vtrn2q_f64(a, b)))
        }
    }

    #[inline(always)]
    unsafe fn es_kernel_vec(z: Self, beta: Self) -> Self {
        const INV_LN2: f64 = core::f64::consts::LOG2_E;
        const LN2_HI: f64 = 2_977_044_471.0 / 4_294_967_296.0;
        const LN2_LO: f64 = 1.908_214_929_270_587_8e-10;
        const SHIFT: f64 = 6_755_399_441_055_744.0;

        unsafe {
            let zero = vdupq_n_f64(0.0);
            let one = vdupq_n_f64(1.0);
            let omz2 = vsubq_f64(one, vmulq_f64(z.0, z.0));
            let in_support = vcgtq_f64(omz2, zero);
            let safe_omz2 = vbslq_f64(in_support, omz2, zero);

            let x_raw = vmulq_f64(beta.0, vsubq_f64(vsqrtq_f64(safe_omz2), one));
            let min_x = vdupq_n_f64(-708.0);
            let non_underflow = vcgtq_f64(x_raw, min_x);
            let mask = vandq_u64(in_support, non_underflow);
            let x = vmaxq_f64(x_raw, min_x);

            let shift = vdupq_n_f64(SHIFT);
            let z_rnd = vfmaq_f64(shift, x, vdupq_n_f64(INV_LN2));
            let kf = vsubq_f64(z_rnd, shift);
            let neg_kf = vnegq_f64(kf);
            let r = vfmaq_f64(x, neg_kf, vdupq_n_f64(LN2_HI));
            let r = vfmaq_f64(r, neg_kf, vdupq_n_f64(LN2_LO));

            let mut p = vdupq_n_f64(1.0 / 6_227_020_800.0);
            p = vfmaq_f64(vdupq_n_f64(1.0 / 479_001_600.0), r, p);
            p = vfmaq_f64(vdupq_n_f64(1.0 / 39_916_800.0), r, p);
            p = vfmaq_f64(vdupq_n_f64(1.0 / 3_628_800.0), r, p);
            p = vfmaq_f64(vdupq_n_f64(1.0 / 362_880.0), r, p);
            p = vfmaq_f64(vdupq_n_f64(1.0 / 40_320.0), r, p);
            p = vfmaq_f64(vdupq_n_f64(1.0 / 5_040.0), r, p);
            p = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), r, p);
            p = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), r, p);
            p = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), r, p);
            p = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), r, p);
            p = vfmaq_f64(vdupq_n_f64(0.5), r, p);
            p = vfmaq_f64(one, r, p);
            p = vfmaq_f64(one, r, p);

            let exp_bits =
                vshlq_n_u64::<52>(vaddq_u64(vreinterpretq_u64_f64(z_rnd), vdupq_n_u64(1023)));
            let pow2 = vreinterpretq_f64_u64(exp_bits);

            Self(vbslq_f64(mask, vmulq_f64(p, pow2), zero))
        }
    }

    #[inline(always)]
    unsafe fn hsum(self) -> f64 {
        unsafe { vaddvq_f64(self.0) }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct NeonF32x4(pub(crate) float32x4_t);

impl SimdVec for NeonF32x4 {
    type Scalar = f32;
    const LANES: usize = 4;

    #[inline(always)]
    unsafe fn splat(v: f32) -> Self {
        Self(unsafe { vdupq_n_f32(v) })
    }

    #[inline(always)]
    unsafe fn add(self, rhs: Self) -> Self {
        Self(unsafe { vaddq_f32(self.0, rhs.0) })
    }

    #[inline(always)]
    unsafe fn sub(self, rhs: Self) -> Self {
        Self(unsafe { vsubq_f32(self.0, rhs.0) })
    }

    #[inline(always)]
    unsafe fn mul(self, rhs: Self) -> Self {
        Self(unsafe { vmulq_f32(self.0, rhs.0) })
    }

    #[inline(always)]
    unsafe fn neg(self) -> Self {
        Self(unsafe { vnegq_f32(self.0) })
    }

    #[inline(always)]
    unsafe fn fmadd(self, b: Self, c: Self) -> Self {
        Self(unsafe { vfmaq_f32(c.0, self.0, b.0) })
    }

    #[inline(always)]
    unsafe fn fmsub(self, b: Self, c: Self) -> Self {
        Self(unsafe { vfmaq_f32(vnegq_f32(c.0), self.0, b.0) })
    }

    #[inline(always)]
    unsafe fn fnmadd(self, b: Self, c: Self) -> Self {
        Self(unsafe { vfmsq_f32(c.0, self.0, b.0) })
    }

    #[inline(always)]
    unsafe fn load_real(ptr: *const f32) -> Self {
        Self(unsafe { vld1q_f32(ptr) })
    }

    #[inline(always)]
    unsafe fn store_real(ptr: *mut MaybeUninit<f32>, v: Self) {
        unsafe { vst1q_f32(ptr.cast::<f32>(), v.0) };
    }

    #[inline(always)]
    unsafe fn load_strided2(ptr: *const f32) -> [Self; 2] {
        unsafe {
            let a = vld1q_f32(ptr);
            let b = vld1q_f32(ptr.add(4));
            [Self(vuzp1q_f32(a, b)), Self(vuzp2q_f32(a, b))]
        }
    }

    #[inline(always)]
    unsafe fn load_strided3(ptr: *const f32) -> [Self; 3] {
        let v = unsafe { vld3q_f32(ptr) };
        [Self(v.0), Self(v.1), Self(v.2)]
    }

    #[inline(always)]
    unsafe fn load_strided4(ptr: *const f32) -> [Self; 4] {
        unsafe {
            let t = transpose_4x4_f32(
                vld1q_f32(ptr),
                vld1q_f32(ptr.add(4)),
                vld1q_f32(ptr.add(8)),
                vld1q_f32(ptr.add(12)),
            );
            [Self(t[0]), Self(t[1]), Self(t[2]), Self(t[3])]
        }
    }

    #[inline(always)]
    unsafe fn load_strided8(ptr: *const f32) -> [Self; 8] {
        unsafe {
            let lo = transpose_4x4_f32(
                vld1q_f32(ptr),
                vld1q_f32(ptr.add(8)),
                vld1q_f32(ptr.add(16)),
                vld1q_f32(ptr.add(24)),
            );
            let hi = transpose_4x4_f32(
                vld1q_f32(ptr.add(4)),
                vld1q_f32(ptr.add(12)),
                vld1q_f32(ptr.add(20)),
                vld1q_f32(ptr.add(28)),
            );
            [
                Self(lo[0]),
                Self(lo[1]),
                Self(lo[2]),
                Self(lo[3]),
                Self(hi[0]),
                Self(hi[1]),
                Self(hi[2]),
                Self(hi[3]),
            ]
        }
    }

    #[inline(always)]
    unsafe fn load_strided16(ptr: *const f32) -> [Self; 16] {
        unsafe {
            let q0 = transpose_4x4_f32(
                vld1q_f32(ptr),
                vld1q_f32(ptr.add(16)),
                vld1q_f32(ptr.add(32)),
                vld1q_f32(ptr.add(48)),
            );
            let q1 = transpose_4x4_f32(
                vld1q_f32(ptr.add(4)),
                vld1q_f32(ptr.add(20)),
                vld1q_f32(ptr.add(36)),
                vld1q_f32(ptr.add(52)),
            );
            let q2 = transpose_4x4_f32(
                vld1q_f32(ptr.add(8)),
                vld1q_f32(ptr.add(24)),
                vld1q_f32(ptr.add(40)),
                vld1q_f32(ptr.add(56)),
            );
            let q3 = transpose_4x4_f32(
                vld1q_f32(ptr.add(12)),
                vld1q_f32(ptr.add(28)),
                vld1q_f32(ptr.add(44)),
                vld1q_f32(ptr.add(60)),
            );

            [
                Self(q0[0]),
                Self(q0[1]),
                Self(q0[2]),
                Self(q0[3]),
                Self(q1[0]),
                Self(q1[1]),
                Self(q1[2]),
                Self(q1[3]),
                Self(q2[0]),
                Self(q2[1]),
                Self(q2[2]),
                Self(q2[3]),
                Self(q3[0]),
                Self(q3[1]),
                Self(q3[2]),
                Self(q3[3]),
            ]
        }
    }

    #[inline(always)]
    unsafe fn gather_real<const STRIDE: usize>(ptr: *const f32) -> Self {
        unsafe {
            let arr = [
                *ptr,
                *ptr.add(STRIDE),
                *ptr.add(2 * STRIDE),
                *ptr.add(3 * STRIDE),
            ];
            Self(vld1q_f32(arr.as_ptr()))
        }
    }

    #[inline(always)]
    unsafe fn store_interleaved4(dst: *mut f32, v: [Self; 4]) {
        unsafe {
            let t = transpose_4x4_f32(v[0].0, v[1].0, v[2].0, v[3].0);
            vst1q_f32(dst, t[0]);
            vst1q_f32(dst.add(4), t[1]);
            vst1q_f32(dst.add(8), t[2]);
            vst1q_f32(dst.add(12), t[3]);
        }
    }

    #[inline(always)]
    unsafe fn store_interleaved8(dst: *mut f32, v: [Self; 8]) {
        unsafe {
            let lo = transpose_4x4_f32(v[0].0, v[1].0, v[2].0, v[3].0);
            let hi = transpose_4x4_f32(v[4].0, v[5].0, v[6].0, v[7].0);

            for k in 0..4usize {
                vst1q_f32(dst.add(8 * k), lo[k]);
                vst1q_f32(dst.add(8 * k + 4), hi[k]);
            }
        }
    }

    #[inline(always)]
    unsafe fn load_transposed_real_block(base: *const f32, row_stride: usize, out: &mut [Self]) {
        unsafe {
            let t = transpose_4x4_f32(
                vld1q_f32(base),
                vld1q_f32(base.add(row_stride)),
                vld1q_f32(base.add(2 * row_stride)),
                vld1q_f32(base.add(3 * row_stride)),
            );
            out[0] = Self(t[0]);
            out[1] = Self(t[1]);
            out[2] = Self(t[2]);
            out[3] = Self(t[3]);
        }
    }

    #[inline(always)]
    unsafe fn load_complex(ptr: *const Complex<f32>) -> (Self, Self) {
        let v = unsafe { vld2q_f32(ptr.cast::<f32>()) };
        (Self(v.0), Self(v.1))
    }

    #[inline(always)]
    unsafe fn store_complex(ptr: *mut MaybeUninit<Complex<f32>>, re: Self, im: Self) {
        unsafe { vst2q_f32(ptr.cast::<f32>(), float32x4x2_t(re.0, im.0)) };
    }

    #[inline(always)]
    unsafe fn load_complex_rev(ptr: *const Complex<f32>) -> (Self, Self) {
        unsafe {
            let v = vld2q_f32(ptr.cast::<f32>());
            let r = vrev64q_f32(v.0);
            let i = vrev64q_f32(v.1);

            (Self(vextq_f32::<2>(r, r)), Self(vextq_f32::<2>(i, i)))
        }
    }

    #[inline(always)]
    unsafe fn store_complex_rev(ptr: *mut MaybeUninit<Complex<f32>>, re: Self, im: Self) {
        unsafe {
            let r = vrev64q_f32(re.0);
            let i = vrev64q_f32(im.0);
            let r = vextq_f32::<2>(r, r);
            let i = vextq_f32::<2>(i, i);

            vst2q_f32(ptr.cast::<f32>(), float32x4x2_t(r, i));
        }
    }

    #[inline(always)]
    unsafe fn gather_complex<const STRIDE: usize>(ptr: *const Complex<f32>) -> (Self, Self) {
        unsafe {
            let lo = vcombine_f32(
                vld1_f32(ptr.cast::<f32>()),
                vld1_f32(ptr.add(STRIDE).cast::<f32>()),
            );
            let hi = vcombine_f32(
                vld1_f32(ptr.add(2 * STRIDE).cast::<f32>()),
                vld1_f32(ptr.add(3 * STRIDE).cast::<f32>()),
            );

            (Self(vuzp1q_f32(lo, hi)), Self(vuzp2q_f32(lo, hi)))
        }
    }

    #[inline(always)]
    unsafe fn es_kernel_vec(z: Self, beta: Self) -> Self {
        const INV_LN2: f32 = core::f32::consts::LOG2_E;
        const LN2_HI: f32 = 45_426.0 / 65_536.0;
        const LN2_LO: f32 = 1.428_606_8e-6;
        const SHIFT: f32 = 12_582_912.0;

        unsafe {
            let zero = vdupq_n_f32(0.0);
            let one = vdupq_n_f32(1.0);
            let omz2 = vsubq_f32(one, vmulq_f32(z.0, z.0));
            let in_support = vcgtq_f32(omz2, zero);
            let safe_omz2 = vbslq_f32(in_support, omz2, zero);

            let x_raw = vmulq_f32(beta.0, vsubq_f32(vsqrtq_f32(safe_omz2), one));
            let min_x = vdupq_n_f32(-87.0);
            let non_underflow = vcgtq_f32(x_raw, min_x);
            let mask = vandq_u32(in_support, non_underflow);
            let x = vmaxq_f32(x_raw, min_x);

            let shift = vdupq_n_f32(SHIFT);
            let z_rnd = vfmaq_f32(shift, x, vdupq_n_f32(INV_LN2));
            let kf = vsubq_f32(z_rnd, shift);
            let neg_kf = vnegq_f32(kf);
            let r = vfmaq_f32(x, neg_kf, vdupq_n_f32(LN2_HI));
            let r = vfmaq_f32(r, neg_kf, vdupq_n_f32(LN2_LO));

            let mut p = vdupq_n_f32(1.0 / 5_040.0);
            p = vfmaq_f32(vdupq_n_f32(1.0 / 720.0), r, p);
            p = vfmaq_f32(vdupq_n_f32(1.0 / 120.0), r, p);
            p = vfmaq_f32(vdupq_n_f32(1.0 / 24.0), r, p);
            p = vfmaq_f32(vdupq_n_f32(1.0 / 6.0), r, p);
            p = vfmaq_f32(vdupq_n_f32(0.5), r, p);
            p = vfmaq_f32(one, r, p);
            p = vfmaq_f32(one, r, p);

            let exp_bits =
                vshlq_n_u32::<23>(vaddq_u32(vreinterpretq_u32_f32(z_rnd), vdupq_n_u32(127)));
            let pow2 = vreinterpretq_f32_u32(exp_bits);

            Self(vbslq_f32(mask, vmulq_f32(p, pow2), zero))
        }
    }

    #[inline(always)]
    unsafe fn hsum(self) -> f32 {
        unsafe { vaddvq_f32(self.0) }
    }
}
