//! Unified SIMD Stockham mixed-radix `(2, 3, 4, 5, 7, 8, 16)`, split-complex SoA,
//! and RFFT kernels backed by a zero-cost [`SimdVec`] abstraction.
//!
//! - `aarch64`: mandatory NEON (`f64x2`, `f32x4`), bit-identical to [`super::portable`].
//! - `x86_64`: runtime-dispatched AVX-512F (`f64x8`, `f32x16`) and AVX2 + FMA (`f64x4`, `f32x8`),
//!   bit-identical to [`super::portable`].
//! - `wasm32` (`+simd128`): 128-bit WebAssembly SIMD (`f64x2`, `f32x4`).

#![deny(unsafe_op_in_unsafe_fn)]

use core::any::TypeId;
use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::portable::{self, cmul_dir, radix7_butterfly, radix8_butterfly, radix16_butterfly};

/// Low-level SIMD real vector supporting both interleaved AoS and split-complex SoA arithmetic.
pub(crate) trait SimdVec: Copy {
    type Scalar: Float;
    const LANES: usize;

    unsafe fn splat(v: Self::Scalar) -> Self;
    unsafe fn add(self, rhs: Self) -> Self;
    unsafe fn sub(self, rhs: Self) -> Self;
    unsafe fn mul(self, rhs: Self) -> Self;
    unsafe fn neg(self) -> Self;

    /// Fused multiply-add: `self * b + c`.
    unsafe fn fmadd(self, b: Self, c: Self) -> Self;

    /// Fused multiply-subtract: `self * b - c`.
    unsafe fn fmsub(self, b: Self, c: Self) -> Self;

    /// Load `LANES` contiguous real scalars.
    unsafe fn load_real(ptr: *const Self::Scalar) -> Self;

    /// Store `LANES` contiguous real scalars into `MaybeUninit`.
    unsafe fn store_real(ptr: *mut MaybeUninit<Self::Scalar>, v: Self);

    /// Deinterleave `2 * LANES` contiguous real scalars (`[a0,b0,a1,b1,...]`) into 2 vectors.
    unsafe fn load_strided2(ptr: *const Self::Scalar) -> [Self; 2];

    /// Deinterleave `3 * LANES` contiguous real scalars into 3 vectors.
    unsafe fn load_strided3(ptr: *const Self::Scalar) -> [Self; 3];

    /// Deinterleave `4 * LANES` contiguous real scalars into 4 vectors.
    unsafe fn load_strided4(ptr: *const Self::Scalar) -> [Self; 4];

    /// Deinterleave `8 * LANES` contiguous real scalars into 8 vectors.
    unsafe fn load_strided8(ptr: *const Self::Scalar) -> [Self; 8];

    /// Deinterleave `16 * LANES` contiguous real scalars into 16 vectors.
    unsafe fn load_strided16(ptr: *const Self::Scalar) -> [Self; 16];

    /// Gather `LANES` real scalars spaced by `STRIDE` elements.
    unsafe fn gather_real<const STRIDE: usize>(ptr: *const Self::Scalar) -> Self;

    /// Interleave 4 real vectors (`LANES` elements each) into `4 * LANES` contiguous scalars.
    unsafe fn store_interleaved4(dst: *mut Self::Scalar, v: [Self; 4]);

    /// Interleave 8 real vectors (`LANES` elements each) into `8 * LANES` contiguous scalars.
    unsafe fn store_interleaved8(dst: *mut Self::Scalar, v: [Self; 8]);

    /// Load a `LANES x LANES` real tile from `base` (row stride `row_stride`) transposed into `out[..LANES]`.
    unsafe fn load_transposed_real_block(
        base: *const Self::Scalar,
        row_stride: usize,
        out: &mut [Self],
    );

    /// Load `LANES` contiguous `Complex<Scalar>` into `(re, im)`.
    unsafe fn load_complex(ptr: *const Complex<Self::Scalar>) -> (Self, Self);

    /// Store `(re, im)` into `LANES` contiguous `MaybeUninit<Complex<Scalar>>`.
    unsafe fn store_complex(ptr: *mut MaybeUninit<Complex<Self::Scalar>>, re: Self, im: Self);

    /// Load `LANES` contiguous `Complex<Scalar>` in reversed lane order `[LANES - 1 .. 0]`.
    unsafe fn load_complex_rev(ptr: *const Complex<Self::Scalar>) -> (Self, Self);

    /// Store `(re, im)` in reversed lane order `[LANES - 1 .. 0]`.
    unsafe fn store_complex_rev(ptr: *mut MaybeUninit<Complex<Self::Scalar>>, re: Self, im: Self);

    /// Gather `LANES` `Complex<Scalar>` spaced by `STRIDE` complex elements.
    unsafe fn gather_complex<const STRIDE: usize>(
        ptr: *const Complex<Self::Scalar>,
    ) -> (Self, Self);

    /// Evaluate the Exponential-of-Semicircle kernel `exp(beta * (sqrt(1 - z^2) - 1))`
    /// where `1 - z^2 > 0`, returning `0` outside the support `|z| >= 1`.
    unsafe fn es_kernel_vec(z: Self, beta: Self) -> Self;

    /// Horizontal sum of all `LANES` scalar lanes.
    unsafe fn hsum(self) -> Self::Scalar;
}

// ============================================================================
// Architecture Backends: aarch64 NEON & x86_64 AVX2+FMA
// ============================================================================

#[cfg(target_arch = "aarch64")]
mod arch_neon {
    use core::arch::aarch64::{
        float32x4_t, float32x4x2_t, float64x2_t, float64x2x2_t, vaddq_f32, vaddq_f64, vaddq_u32,
        vaddq_u64, vaddvq_f32, vaddvq_f64, vandq_u32, vandq_u64, vbslq_f32, vbslq_f64, vcgtq_f32,
        vcgtq_f64, vcombine_f32, vdupq_n_f32, vdupq_n_f64, vdupq_n_u32, vdupq_n_u64, vextq_f32,
        vextq_f64, vfmaq_f32, vfmaq_f64, vld1_f32, vld1q_f32, vld1q_f64, vld2q_f32, vld2q_f64,
        vld3q_f32, vld3q_f64, vmaxq_f32, vmaxq_f64, vmulq_f32, vmulq_f64, vnegq_f32, vnegq_f64,
        vreinterpretq_f32_f64, vreinterpretq_f32_u32, vreinterpretq_f64_f32, vreinterpretq_f64_u64,
        vreinterpretq_u32_f32, vreinterpretq_u64_f64, vrev64q_f32, vshlq_n_u32, vshlq_n_u64,
        vsqrtq_f32, vsqrtq_f64, vst1q_f32, vst1q_f64, vst2q_f32, vst2q_f64, vsubq_f32, vsubq_f64,
        vtrn1q_f32, vtrn1q_f64, vtrn2q_f32, vtrn2q_f64, vuzp1q_f32, vuzp2q_f32, vzip1q_f64,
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
        unsafe fn load_transposed_real_block(
            base: *const f64,
            row_stride: usize,
            out: &mut [Self],
        ) {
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
        unsafe fn load_transposed_real_block(
            base: *const f32,
            row_stride: usize,
            out: &mut [Self],
        ) {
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
}

#[cfg(target_arch = "x86_64")]
mod arch_avx2 {
    use core::arch::x86_64::{
        __m256, __m256d, _CMP_GT_OQ, _mm_add_pd, _mm_add_ps, _mm_add_sd, _mm_add_ss, _mm_cvtsd_f64,
        _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps, _mm_unpackhi_pd, _mm256_add_epi32,
        _mm256_add_epi64, _mm256_add_pd, _mm256_add_ps, _mm256_and_pd, _mm256_and_ps,
        _mm256_castpd_ps, _mm256_castpd_si256, _mm256_castpd256_pd128, _mm256_castps_pd,
        _mm256_castps_si256, _mm256_castps256_ps128, _mm256_castsi256_pd, _mm256_castsi256_ps,
        _mm256_cmp_pd, _mm256_cmp_ps, _mm256_extractf128_pd, _mm256_extractf128_ps,
        _mm256_fmadd_pd, _mm256_fmadd_ps, _mm256_fmsub_pd, _mm256_fmsub_ps, _mm256_fnmadd_pd,
        _mm256_fnmadd_ps, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_max_pd, _mm256_max_ps,
        _mm256_mul_pd, _mm256_mul_ps, _mm256_permute2f128_pd, _mm256_permute2f128_ps,
        _mm256_permute4x64_pd, _mm256_permutevar8x32_ps, _mm256_set1_epi32, _mm256_set1_epi64x,
        _mm256_set1_pd, _mm256_set1_ps, _mm256_setr_epi32, _mm256_shuffle_ps, _mm256_slli_epi32,
        _mm256_slli_epi64, _mm256_sqrt_pd, _mm256_sqrt_ps, _mm256_storeu_pd, _mm256_storeu_ps,
        _mm256_sub_pd, _mm256_sub_ps, _mm256_unpackhi_pd, _mm256_unpackhi_ps, _mm256_unpacklo_pd,
        _mm256_unpacklo_ps, _mm256_xor_pd, _mm256_xor_ps,
    };
    use core::mem::MaybeUninit;

    use broomstick_complex::Complex;

    use super::SimdVec;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn transpose_4x4_f64(
        r0: __m256d,
        r1: __m256d,
        r2: __m256d,
        r3: __m256d,
    ) -> [__m256d; 4] {
        let t0 = _mm256_unpacklo_pd(r0, r1);
        let t1 = _mm256_unpackhi_pd(r0, r1);
        let t2 = _mm256_unpacklo_pd(r2, r3);
        let t3 = _mm256_unpackhi_pd(r2, r3);

        [
            _mm256_permute2f128_pd::<0x20>(t0, t2),
            _mm256_permute2f128_pd::<0x20>(t1, t3),
            _mm256_permute2f128_pd::<0x31>(t0, t2),
            _mm256_permute2f128_pd::<0x31>(t1, t3),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn transpose_8x8_f32(r: [__m256; 8]) -> [__m256; 8] {
        let t0 = _mm256_unpacklo_ps(r[0], r[1]);
        let t1 = _mm256_unpackhi_ps(r[0], r[1]);
        let t2 = _mm256_unpacklo_ps(r[2], r[3]);
        let t3 = _mm256_unpackhi_ps(r[2], r[3]);
        let t4 = _mm256_unpacklo_ps(r[4], r[5]);
        let t5 = _mm256_unpackhi_ps(r[4], r[5]);
        let t6 = _mm256_unpacklo_ps(r[6], r[7]);
        let t7 = _mm256_unpackhi_ps(r[6], r[7]);

        let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

        [
            _mm256_permute2f128_ps::<0x20>(s0, s4),
            _mm256_permute2f128_ps::<0x20>(s1, s5),
            _mm256_permute2f128_ps::<0x20>(s2, s6),
            _mm256_permute2f128_ps::<0x20>(s3, s7),
            _mm256_permute2f128_ps::<0x31>(s0, s4),
            _mm256_permute2f128_ps::<0x31>(s1, s5),
            _mm256_permute2f128_ps::<0x31>(s2, s6),
            _mm256_permute2f128_ps::<0x31>(s3, s7),
        ]
    }

    #[derive(Clone, Copy)]
    pub(crate) struct Avx2F64x4(pub(crate) __m256d);

    impl SimdVec for Avx2F64x4 {
        type Scalar = f64;
        const LANES: usize = 4;

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn splat(v: f64) -> Self {
            Self(_mm256_set1_pd(v))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn add(self, rhs: Self) -> Self {
            Self(_mm256_add_pd(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn sub(self, rhs: Self) -> Self {
            Self(_mm256_sub_pd(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn mul(self, rhs: Self) -> Self {
            Self(_mm256_mul_pd(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn neg(self) -> Self {
            Self(_mm256_xor_pd(self.0, _mm256_set1_pd(-0.0)))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn fmadd(self, b: Self, c: Self) -> Self {
            Self(_mm256_fmadd_pd(self.0, b.0, c.0))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn fmsub(self, b: Self, c: Self) -> Self {
            Self(_mm256_fmsub_pd(self.0, b.0, c.0))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_real(ptr: *const f64) -> Self {
            Self(unsafe { _mm256_loadu_pd(ptr) })
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn store_real(ptr: *mut MaybeUninit<f64>, v: Self) {
            unsafe { _mm256_storeu_pd(ptr.cast::<f64>(), v.0) };
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_strided2(ptr: *const f64) -> [Self; 2] {
            let a = unsafe { _mm256_loadu_pd(ptr) };
            let b = unsafe { _mm256_loadu_pd(ptr.add(4)) };
            let c0 = _mm256_permute4x64_pd::<0xD8>(_mm256_unpacklo_pd(a, b));
            let c1 = _mm256_permute4x64_pd::<0xD8>(_mm256_unpackhi_pd(a, b));

            [Self(c0), Self(c1)]
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_strided3(ptr: *const f64) -> [Self; 3] {
            unsafe {
                [
                    Self::gather_real::<3>(ptr),
                    Self::gather_real::<3>(ptr.add(1)),
                    Self::gather_real::<3>(ptr.add(2)),
                ]
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_strided4(ptr: *const f64) -> [Self; 4] {
            let t = unsafe {
                transpose_4x4_f64(
                    _mm256_loadu_pd(ptr),
                    _mm256_loadu_pd(ptr.add(4)),
                    _mm256_loadu_pd(ptr.add(8)),
                    _mm256_loadu_pd(ptr.add(12)),
                )
            };

            [Self(t[0]), Self(t[1]), Self(t[2]), Self(t[3])]
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_strided8(ptr: *const f64) -> [Self; 8] {
            let lo = unsafe {
                transpose_4x4_f64(
                    _mm256_loadu_pd(ptr),
                    _mm256_loadu_pd(ptr.add(8)),
                    _mm256_loadu_pd(ptr.add(16)),
                    _mm256_loadu_pd(ptr.add(24)),
                )
            };
            let hi = unsafe {
                transpose_4x4_f64(
                    _mm256_loadu_pd(ptr.add(4)),
                    _mm256_loadu_pd(ptr.add(12)),
                    _mm256_loadu_pd(ptr.add(20)),
                    _mm256_loadu_pd(ptr.add(28)),
                )
            };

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

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_strided16(ptr: *const f64) -> [Self; 16] {
            let q0 = unsafe {
                transpose_4x4_f64(
                    _mm256_loadu_pd(ptr),
                    _mm256_loadu_pd(ptr.add(16)),
                    _mm256_loadu_pd(ptr.add(32)),
                    _mm256_loadu_pd(ptr.add(48)),
                )
            };
            let q1 = unsafe {
                transpose_4x4_f64(
                    _mm256_loadu_pd(ptr.add(4)),
                    _mm256_loadu_pd(ptr.add(20)),
                    _mm256_loadu_pd(ptr.add(36)),
                    _mm256_loadu_pd(ptr.add(52)),
                )
            };
            let q2 = unsafe {
                transpose_4x4_f64(
                    _mm256_loadu_pd(ptr.add(8)),
                    _mm256_loadu_pd(ptr.add(24)),
                    _mm256_loadu_pd(ptr.add(40)),
                    _mm256_loadu_pd(ptr.add(56)),
                )
            };
            let q3 = unsafe {
                transpose_4x4_f64(
                    _mm256_loadu_pd(ptr.add(12)),
                    _mm256_loadu_pd(ptr.add(28)),
                    _mm256_loadu_pd(ptr.add(44)),
                    _mm256_loadu_pd(ptr.add(60)),
                )
            };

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

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn gather_real<const STRIDE: usize>(ptr: *const f64) -> Self {
            unsafe {
                let arr = [
                    *ptr,
                    *ptr.add(STRIDE),
                    *ptr.add(2 * STRIDE),
                    *ptr.add(3 * STRIDE),
                ];
                Self(_mm256_loadu_pd(arr.as_ptr()))
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn store_interleaved4(dst: *mut f64, v: [Self; 4]) {
            unsafe {
                let t = transpose_4x4_f64(v[0].0, v[1].0, v[2].0, v[3].0);
                _mm256_storeu_pd(dst, t[0]);
                _mm256_storeu_pd(dst.add(4), t[1]);
                _mm256_storeu_pd(dst.add(8), t[2]);
                _mm256_storeu_pd(dst.add(12), t[3]);
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn store_interleaved8(dst: *mut f64, v: [Self; 8]) {
            unsafe {
                let lo = transpose_4x4_f64(v[0].0, v[1].0, v[2].0, v[3].0);
                let hi = transpose_4x4_f64(v[4].0, v[5].0, v[6].0, v[7].0);

                for k in 0..4usize {
                    _mm256_storeu_pd(dst.add(8 * k), lo[k]);
                    _mm256_storeu_pd(dst.add(8 * k + 4), hi[k]);
                }
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_transposed_real_block(
            base: *const f64,
            row_stride: usize,
            out: &mut [Self],
        ) {
            let t = unsafe {
                transpose_4x4_f64(
                    _mm256_loadu_pd(base),
                    _mm256_loadu_pd(base.add(row_stride)),
                    _mm256_loadu_pd(base.add(2 * row_stride)),
                    _mm256_loadu_pd(base.add(3 * row_stride)),
                )
            };
            out[0] = Self(t[0]);
            out[1] = Self(t[1]);
            out[2] = Self(t[2]);
            out[3] = Self(t[3]);
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_complex(ptr: *const Complex<f64>) -> (Self, Self) {
            let p = ptr.cast::<f64>();
            let a = unsafe { _mm256_loadu_pd(p) };
            let b = unsafe { _mm256_loadu_pd(p.add(4)) };

            let re = _mm256_permute4x64_pd::<0xD8>(_mm256_unpacklo_pd(a, b));
            let im = _mm256_permute4x64_pd::<0xD8>(_mm256_unpackhi_pd(a, b));

            (Self(re), Self(im))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn store_complex(ptr: *mut MaybeUninit<Complex<f64>>, re: Self, im: Self) {
            let p = ptr.cast::<f64>();
            let rp = _mm256_permute4x64_pd::<0xD8>(re.0);
            let ip = _mm256_permute4x64_pd::<0xD8>(im.0);

            unsafe {
                _mm256_storeu_pd(p, _mm256_unpacklo_pd(rp, ip));
                _mm256_storeu_pd(p.add(4), _mm256_unpackhi_pd(rp, ip));
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_complex_rev(ptr: *const Complex<f64>) -> (Self, Self) {
            let (r, i) = unsafe { Self::load_complex(ptr) };

            (
                Self(_mm256_permute4x64_pd::<0x1B>(r.0)),
                Self(_mm256_permute4x64_pd::<0x1B>(i.0)),
            )
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn store_complex_rev(ptr: *mut MaybeUninit<Complex<f64>>, re: Self, im: Self) {
            let r = Self(_mm256_permute4x64_pd::<0x1B>(re.0));
            let i = Self(_mm256_permute4x64_pd::<0x1B>(im.0));

            unsafe { Self::store_complex(ptr, r, i) };
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn gather_complex<const STRIDE: usize>(ptr: *const Complex<f64>) -> (Self, Self) {
            let z0 = unsafe { *ptr };
            let z1 = unsafe { *ptr.add(STRIDE) };
            let z2 = unsafe { *ptr.add(2 * STRIDE) };
            let z3 = unsafe { *ptr.add(3 * STRIDE) };

            let re = [z0.re, z1.re, z2.re, z3.re];
            let im = [z0.im, z1.im, z2.im, z3.im];

            unsafe {
                (
                    Self(_mm256_loadu_pd(re.as_ptr())),
                    Self(_mm256_loadu_pd(im.as_ptr())),
                )
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn es_kernel_vec(z: Self, beta: Self) -> Self {
            const INV_LN2: f64 = core::f64::consts::LOG2_E;
            const LN2_HI: f64 = 2_977_044_471.0 / 4_294_967_296.0;
            const LN2_LO: f64 = 1.908_214_929_270_587_8e-10;
            const SHIFT: f64 = 6_755_399_441_055_744.0;

            let zero = _mm256_set1_pd(0.0);
            let one = _mm256_set1_pd(1.0);
            let omz2 = _mm256_sub_pd(one, _mm256_mul_pd(z.0, z.0));
            let in_support = _mm256_cmp_pd::<_CMP_GT_OQ>(omz2, zero);
            let safe_omz2 = _mm256_and_pd(in_support, omz2);

            let x_raw = _mm256_mul_pd(beta.0, _mm256_sub_pd(_mm256_sqrt_pd(safe_omz2), one));
            let min_x = _mm256_set1_pd(-708.0);
            let non_underflow = _mm256_cmp_pd::<_CMP_GT_OQ>(x_raw, min_x);
            let mask = _mm256_and_pd(in_support, non_underflow);
            let x = _mm256_max_pd(x_raw, min_x);

            let shift = _mm256_set1_pd(SHIFT);
            let z_rnd = _mm256_fmadd_pd(x, _mm256_set1_pd(INV_LN2), shift);
            let kf = _mm256_sub_pd(z_rnd, shift);
            let r = _mm256_fnmadd_pd(kf, _mm256_set1_pd(LN2_HI), x);
            let r = _mm256_fnmadd_pd(kf, _mm256_set1_pd(LN2_LO), r);

            let mut p = _mm256_set1_pd(1.0 / 6_227_020_800.0);
            p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(1.0 / 479_001_600.0));
            p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(1.0 / 39_916_800.0));
            p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(1.0 / 3_628_800.0));
            p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(1.0 / 362_880.0));
            p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(1.0 / 40_320.0));
            p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(1.0 / 5_040.0));
            p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(1.0 / 720.0));
            p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(1.0 / 120.0));
            p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(1.0 / 24.0));
            p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(1.0 / 6.0));
            p = _mm256_fmadd_pd(r, p, _mm256_set1_pd(0.5));
            p = _mm256_fmadd_pd(r, p, one);
            p = _mm256_fmadd_pd(r, p, one);

            let exp_bits = _mm256_slli_epi64::<52>(_mm256_add_epi64(
                _mm256_castpd_si256(z_rnd),
                _mm256_set1_epi64x(1023),
            ));
            let pow2 = _mm256_castsi256_pd(exp_bits);

            Self(_mm256_and_pd(mask, _mm256_mul_pd(p, pow2)))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn hsum(self) -> f64 {
            let lo = _mm256_castpd256_pd128(self.0);
            let hi = _mm256_extractf128_pd::<1>(self.0);
            let sum2 = _mm_add_pd(lo, hi);
            let hi1 = _mm_unpackhi_pd(sum2, sum2);

            _mm_cvtsd_f64(_mm_add_sd(sum2, hi1))
        }
    }

    #[derive(Clone, Copy)]
    pub(crate) struct Avx2F32x8(pub(crate) __m256);

    impl SimdVec for Avx2F32x8 {
        type Scalar = f32;
        const LANES: usize = 8;

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn splat(v: f32) -> Self {
            Self(_mm256_set1_ps(v))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn add(self, rhs: Self) -> Self {
            Self(_mm256_add_ps(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn sub(self, rhs: Self) -> Self {
            Self(_mm256_sub_ps(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn mul(self, rhs: Self) -> Self {
            Self(_mm256_mul_ps(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn neg(self) -> Self {
            Self(_mm256_xor_ps(self.0, _mm256_set1_ps(-0.0)))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn fmadd(self, b: Self, c: Self) -> Self {
            Self(_mm256_fmadd_ps(self.0, b.0, c.0))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn fmsub(self, b: Self, c: Self) -> Self {
            Self(_mm256_fmsub_ps(self.0, b.0, c.0))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_real(ptr: *const f32) -> Self {
            Self(unsafe { _mm256_loadu_ps(ptr) })
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn store_real(ptr: *mut MaybeUninit<f32>, v: Self) {
            unsafe { _mm256_storeu_ps(ptr.cast::<f32>(), v.0) };
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_strided2(ptr: *const f32) -> [Self; 2] {
            let a = unsafe { _mm256_loadu_ps(ptr) };
            let b = unsafe { _mm256_loadu_ps(ptr.add(8)) };
            let c0 = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(
                _mm256_shuffle_ps::<0x88>(a, b),
            )));
            let c1 = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(
                _mm256_shuffle_ps::<0xDD>(a, b),
            )));

            [Self(c0), Self(c1)]
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_strided3(ptr: *const f32) -> [Self; 3] {
            unsafe {
                [
                    Self::gather_real::<3>(ptr),
                    Self::gather_real::<3>(ptr.add(1)),
                    Self::gather_real::<3>(ptr.add(2)),
                ]
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_strided4(ptr: *const f32) -> [Self; 4] {
            let r0 = unsafe { _mm256_loadu_ps(ptr) };
            let r1 = unsafe { _mm256_loadu_ps(ptr.add(8)) };
            let r2 = unsafe { _mm256_loadu_ps(ptr.add(16)) };
            let r3 = unsafe { _mm256_loadu_ps(ptr.add(24)) };

            let a0 = _mm256_permute2f128_ps::<0x20>(r0, r2);
            let a1 = _mm256_permute2f128_ps::<0x31>(r0, r2);
            let a2 = _mm256_permute2f128_ps::<0x20>(r1, r3);
            let a3 = _mm256_permute2f128_ps::<0x31>(r1, r3);

            let t0 = _mm256_unpacklo_ps(a0, a1);
            let t1 = _mm256_unpackhi_ps(a0, a1);
            let t2 = _mm256_unpacklo_ps(a2, a3);
            let t3 = _mm256_unpackhi_ps(a2, a3);

            [
                Self(_mm256_shuffle_ps::<0x44>(t0, t2)),
                Self(_mm256_shuffle_ps::<0xEE>(t0, t2)),
                Self(_mm256_shuffle_ps::<0x44>(t1, t3)),
                Self(_mm256_shuffle_ps::<0xEE>(t1, t3)),
            ]
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_strided8(ptr: *const f32) -> [Self; 8] {
            let t = unsafe {
                transpose_8x8_f32([
                    _mm256_loadu_ps(ptr),
                    _mm256_loadu_ps(ptr.add(8)),
                    _mm256_loadu_ps(ptr.add(16)),
                    _mm256_loadu_ps(ptr.add(24)),
                    _mm256_loadu_ps(ptr.add(32)),
                    _mm256_loadu_ps(ptr.add(40)),
                    _mm256_loadu_ps(ptr.add(48)),
                    _mm256_loadu_ps(ptr.add(56)),
                ])
            };

            [
                Self(t[0]),
                Self(t[1]),
                Self(t[2]),
                Self(t[3]),
                Self(t[4]),
                Self(t[5]),
                Self(t[6]),
                Self(t[7]),
            ]
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_strided16(ptr: *const f32) -> [Self; 16] {
            let lo = unsafe {
                transpose_8x8_f32([
                    _mm256_loadu_ps(ptr),
                    _mm256_loadu_ps(ptr.add(16)),
                    _mm256_loadu_ps(ptr.add(32)),
                    _mm256_loadu_ps(ptr.add(48)),
                    _mm256_loadu_ps(ptr.add(64)),
                    _mm256_loadu_ps(ptr.add(80)),
                    _mm256_loadu_ps(ptr.add(96)),
                    _mm256_loadu_ps(ptr.add(112)),
                ])
            };
            let hi = unsafe {
                transpose_8x8_f32([
                    _mm256_loadu_ps(ptr.add(8)),
                    _mm256_loadu_ps(ptr.add(24)),
                    _mm256_loadu_ps(ptr.add(40)),
                    _mm256_loadu_ps(ptr.add(56)),
                    _mm256_loadu_ps(ptr.add(72)),
                    _mm256_loadu_ps(ptr.add(88)),
                    _mm256_loadu_ps(ptr.add(104)),
                    _mm256_loadu_ps(ptr.add(120)),
                ])
            };

            [
                Self(lo[0]),
                Self(lo[1]),
                Self(lo[2]),
                Self(lo[3]),
                Self(lo[4]),
                Self(lo[5]),
                Self(lo[6]),
                Self(lo[7]),
                Self(hi[0]),
                Self(hi[1]),
                Self(hi[2]),
                Self(hi[3]),
                Self(hi[4]),
                Self(hi[5]),
                Self(hi[6]),
                Self(hi[7]),
            ]
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn gather_real<const STRIDE: usize>(ptr: *const f32) -> Self {
            let mut arr = [0.0_f32; 8];
            for (k, slot) in arr.iter_mut().enumerate() {
                *slot = unsafe { *ptr.add(k * STRIDE) };
            }

            Self(unsafe { _mm256_loadu_ps(arr.as_ptr()) })
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn store_interleaved4(dst: *mut f32, v: [Self; 4]) {
            let t0 = _mm256_unpacklo_ps(v[0].0, v[1].0);
            let t1 = _mm256_unpackhi_ps(v[0].0, v[1].0);
            let t2 = _mm256_unpacklo_ps(v[2].0, v[3].0);
            let t3 = _mm256_unpackhi_ps(v[2].0, v[3].0);

            let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
            let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
            let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
            let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);

            unsafe {
                _mm256_storeu_ps(dst, _mm256_permute2f128_ps::<0x20>(s0, s1));
                _mm256_storeu_ps(dst.add(8), _mm256_permute2f128_ps::<0x20>(s2, s3));
                _mm256_storeu_ps(dst.add(16), _mm256_permute2f128_ps::<0x31>(s0, s1));
                _mm256_storeu_ps(dst.add(24), _mm256_permute2f128_ps::<0x31>(s2, s3));
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn store_interleaved8(dst: *mut f32, v: [Self; 8]) {
            let t = unsafe {
                transpose_8x8_f32([
                    v[0].0, v[1].0, v[2].0, v[3].0, v[4].0, v[5].0, v[6].0, v[7].0,
                ])
            };

            unsafe {
                for (k, &row) in t.iter().enumerate() {
                    _mm256_storeu_ps(dst.add(8 * k), row);
                }
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_transposed_real_block(
            base: *const f32,
            row_stride: usize,
            out: &mut [Self],
        ) {
            let t = unsafe {
                transpose_8x8_f32([
                    _mm256_loadu_ps(base),
                    _mm256_loadu_ps(base.add(row_stride)),
                    _mm256_loadu_ps(base.add(2 * row_stride)),
                    _mm256_loadu_ps(base.add(3 * row_stride)),
                    _mm256_loadu_ps(base.add(4 * row_stride)),
                    _mm256_loadu_ps(base.add(5 * row_stride)),
                    _mm256_loadu_ps(base.add(6 * row_stride)),
                    _mm256_loadu_ps(base.add(7 * row_stride)),
                ])
            };
            for (slot, &col) in out.iter_mut().take(8).zip(t.iter()) {
                *slot = Self(col);
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_complex(ptr: *const Complex<f32>) -> (Self, Self) {
            let p = ptr.cast::<f32>();
            let a = unsafe { _mm256_loadu_ps(p) };
            let b = unsafe { _mm256_loadu_ps(p.add(8)) };

            let re_s = _mm256_shuffle_ps::<0x88>(a, b);
            let im_s = _mm256_shuffle_ps::<0xDD>(a, b);
            let re = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(re_s)));
            let im = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(im_s)));

            (Self(re), Self(im))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn store_complex(ptr: *mut MaybeUninit<Complex<f32>>, re: Self, im: Self) {
            let p = ptr.cast::<f32>();
            let rp = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(re.0)));
            let ip = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(im.0)));

            unsafe {
                _mm256_storeu_ps(p, _mm256_unpacklo_ps(rp, ip));
                _mm256_storeu_ps(p.add(8), _mm256_unpackhi_ps(rp, ip));
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_complex_rev(ptr: *const Complex<f32>) -> (Self, Self) {
            let (r, i) = unsafe { Self::load_complex(ptr) };
            let idx = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);

            (
                Self(_mm256_permutevar8x32_ps(r.0, idx)),
                Self(_mm256_permutevar8x32_ps(i.0, idx)),
            )
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn store_complex_rev(ptr: *mut MaybeUninit<Complex<f32>>, re: Self, im: Self) {
            let idx = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
            let r = Self(_mm256_permutevar8x32_ps(re.0, idx));
            let i = Self(_mm256_permutevar8x32_ps(im.0, idx));

            unsafe { Self::store_complex(ptr, r, i) };
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn gather_complex<const STRIDE: usize>(ptr: *const Complex<f32>) -> (Self, Self) {
            let mut re = [0.0_f32; 8];
            let mut im = [0.0_f32; 8];

            for k in 0..8 {
                let z = unsafe { *ptr.add(k * STRIDE) };
                re[k] = z.re;
                im[k] = z.im;
            }

            unsafe {
                (
                    Self(_mm256_loadu_ps(re.as_ptr())),
                    Self(_mm256_loadu_ps(im.as_ptr())),
                )
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn es_kernel_vec(z: Self, beta: Self) -> Self {
            const INV_LN2: f32 = core::f32::consts::LOG2_E;
            const LN2_HI: f32 = 45_426.0 / 65_536.0;
            const LN2_LO: f32 = 1.428_606_8e-6;
            const SHIFT: f32 = 12_582_912.0;

            let zero = _mm256_set1_ps(0.0);
            let one = _mm256_set1_ps(1.0);
            let omz2 = _mm256_sub_ps(one, _mm256_mul_ps(z.0, z.0));
            let in_support = _mm256_cmp_ps::<_CMP_GT_OQ>(omz2, zero);
            let safe_omz2 = _mm256_and_ps(in_support, omz2);

            let x_raw = _mm256_mul_ps(beta.0, _mm256_sub_ps(_mm256_sqrt_ps(safe_omz2), one));
            let min_x = _mm256_set1_ps(-87.0);
            let non_underflow = _mm256_cmp_ps::<_CMP_GT_OQ>(x_raw, min_x);
            let mask = _mm256_and_ps(in_support, non_underflow);
            let x = _mm256_max_ps(x_raw, min_x);

            let shift = _mm256_set1_ps(SHIFT);
            let z_rnd = _mm256_fmadd_ps(x, _mm256_set1_ps(INV_LN2), shift);
            let kf = _mm256_sub_ps(z_rnd, shift);
            let r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(LN2_HI), x);
            let r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(LN2_LO), r);

            let mut p = _mm256_set1_ps(1.0 / 5_040.0);
            p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0 / 720.0));
            p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0 / 120.0));
            p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0 / 24.0));
            p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0 / 6.0));
            p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5));
            p = _mm256_fmadd_ps(r, p, one);
            p = _mm256_fmadd_ps(r, p, one);

            let exp_bits = _mm256_slli_epi32::<23>(_mm256_add_epi32(
                _mm256_castps_si256(z_rnd),
                _mm256_set1_epi32(127),
            ));
            let pow2 = _mm256_castsi256_ps(exp_bits);

            Self(_mm256_and_ps(mask, _mm256_mul_ps(p, pow2)))
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn hsum(self) -> f32 {
            let lo = _mm256_castps256_ps128(self.0);
            let hi = _mm256_extractf128_ps::<1>(self.0);
            let sum4 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(sum4);
            let sum2 = _mm_add_ps(sum4, shuf);
            let hi1 = _mm_movehl_ps(sum2, sum2);

            _mm_cvtss_f32(_mm_add_ss(sum2, hi1))
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod arch_avx512 {
    use core::arch::x86_64::{
        __m512, __m512d, _CMP_GT_OQ, _mm_add_pd, _mm_add_ps, _mm_add_sd, _mm_add_ss, _mm_cvtsd_f64,
        _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps, _mm_unpackhi_pd, _mm256_add_pd,
        _mm256_add_ps, _mm256_castpd_ps, _mm256_castpd256_pd128, _mm256_castps256_ps128,
        _mm256_extractf128_pd, _mm256_extractf128_ps, _mm512_add_epi32, _mm512_add_epi64,
        _mm512_add_pd, _mm512_add_ps, _mm512_castpd_si512, _mm512_castpd512_pd256,
        _mm512_castps_pd, _mm512_castps_si512, _mm512_castps512_ps256, _mm512_castsi512_pd,
        _mm512_castsi512_ps, _mm512_cmp_pd_mask, _mm512_cmp_ps_mask, _mm512_extractf64x4_pd,
        _mm512_fmadd_pd, _mm512_fmadd_ps, _mm512_fmsub_pd, _mm512_fmsub_ps, _mm512_fnmadd_pd,
        _mm512_fnmadd_ps, _mm512_loadu_pd, _mm512_loadu_ps, _mm512_maskz_mov_pd,
        _mm512_maskz_mov_ps, _mm512_max_pd, _mm512_max_ps, _mm512_mul_pd, _mm512_mul_ps,
        _mm512_permutex2var_pd, _mm512_permutex2var_ps, _mm512_set1_epi32, _mm512_set1_epi64,
        _mm512_set1_pd, _mm512_set1_ps, _mm512_setr_epi32, _mm512_setr_epi64, _mm512_shuffle_f32x4,
        _mm512_shuffle_f64x2, _mm512_shuffle_ps, _mm512_slli_epi32, _mm512_slli_epi64,
        _mm512_sqrt_pd, _mm512_sqrt_ps, _mm512_storeu_pd, _mm512_storeu_ps, _mm512_sub_pd,
        _mm512_sub_ps, _mm512_unpackhi_pd, _mm512_unpackhi_ps, _mm512_unpacklo_pd,
        _mm512_unpacklo_ps, _mm512_xor_epi32, _mm512_xor_epi64,
    };
    use core::mem::MaybeUninit;

    use broomstick_complex::Complex;

    use super::SimdVec;

    #[inline]
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn transpose_8x8_f64(r: [__m512d; 8]) -> [__m512d; 8] {
        let t0 = _mm512_unpacklo_pd(r[0], r[1]);
        let t1 = _mm512_unpackhi_pd(r[0], r[1]);
        let t2 = _mm512_unpacklo_pd(r[2], r[3]);
        let t3 = _mm512_unpackhi_pd(r[2], r[3]);
        let t4 = _mm512_unpacklo_pd(r[4], r[5]);
        let t5 = _mm512_unpackhi_pd(r[4], r[5]);
        let t6 = _mm512_unpacklo_pd(r[6], r[7]);
        let t7 = _mm512_unpackhi_pd(r[6], r[7]);

        let s0 = _mm512_shuffle_f64x2::<0x44>(t0, t2);
        let s1 = _mm512_shuffle_f64x2::<0xEE>(t0, t2);
        let s2 = _mm512_shuffle_f64x2::<0x44>(t1, t3);
        let s3 = _mm512_shuffle_f64x2::<0xEE>(t1, t3);
        let s4 = _mm512_shuffle_f64x2::<0x44>(t4, t6);
        let s5 = _mm512_shuffle_f64x2::<0xEE>(t4, t6);
        let s6 = _mm512_shuffle_f64x2::<0x44>(t5, t7);
        let s7 = _mm512_shuffle_f64x2::<0xEE>(t5, t7);

        [
            _mm512_shuffle_f64x2::<0x88>(s0, s4),
            _mm512_shuffle_f64x2::<0x88>(s2, s6),
            _mm512_shuffle_f64x2::<0xDD>(s0, s4),
            _mm512_shuffle_f64x2::<0xDD>(s2, s6),
            _mm512_shuffle_f64x2::<0x88>(s1, s5),
            _mm512_shuffle_f64x2::<0x88>(s3, s7),
            _mm512_shuffle_f64x2::<0xDD>(s1, s5),
            _mm512_shuffle_f64x2::<0xDD>(s3, s7),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn transpose_4_f32_rows(r0: __m512, r1: __m512, r2: __m512, r3: __m512) -> [__m512; 4] {
        let a0 = _mm512_unpacklo_ps(r0, r1);
        let a1 = _mm512_unpackhi_ps(r0, r1);
        let a2 = _mm512_unpacklo_ps(r2, r3);
        let a3 = _mm512_unpackhi_ps(r2, r3);

        [
            _mm512_shuffle_ps::<0x44>(a0, a2),
            _mm512_shuffle_ps::<0xEE>(a0, a2),
            _mm512_shuffle_ps::<0x44>(a1, a3),
            _mm512_shuffle_ps::<0xEE>(a1, a3),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn transpose_16x16_f32(r: [__m512; 16]) -> [__m512; 16] {
        let b0 = unsafe { transpose_4_f32_rows(r[0], r[1], r[2], r[3]) };
        let b1 = unsafe { transpose_4_f32_rows(r[4], r[5], r[6], r[7]) };
        let b2 = unsafe { transpose_4_f32_rows(r[8], r[9], r[10], r[11]) };
        let b3 = unsafe { transpose_4_f32_rows(r[12], r[13], r[14], r[15]) };

        let mut out = [_mm512_set1_ps(0.0); 16];
        for m in 0..4usize {
            let u0 = _mm512_shuffle_f32x4::<0x44>(b0[m], b1[m]);
            let u1 = _mm512_shuffle_f32x4::<0xEE>(b0[m], b1[m]);
            let u2 = _mm512_shuffle_f32x4::<0x44>(b2[m], b3[m]);
            let u3 = _mm512_shuffle_f32x4::<0xEE>(b2[m], b3[m]);

            out[m] = _mm512_shuffle_f32x4::<0x88>(u0, u2);
            out[4 + m] = _mm512_shuffle_f32x4::<0xDD>(u0, u2);
            out[8 + m] = _mm512_shuffle_f32x4::<0x88>(u1, u3);
            out[12 + m] = _mm512_shuffle_f32x4::<0xDD>(u1, u3);
        }
        out
    }

    #[derive(Clone, Copy)]
    pub(crate) struct Avx512F64x8(pub(crate) __m512d);

    impl SimdVec for Avx512F64x8 {
        type Scalar = f64;
        const LANES: usize = 8;

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn splat(v: f64) -> Self {
            Self(_mm512_set1_pd(v))
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn add(self, rhs: Self) -> Self {
            Self(_mm512_add_pd(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn sub(self, rhs: Self) -> Self {
            Self(_mm512_sub_pd(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn mul(self, rhs: Self) -> Self {
            Self(_mm512_mul_pd(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn neg(self) -> Self {
            Self(_mm512_castsi512_pd(_mm512_xor_epi64(
                _mm512_castpd_si512(self.0),
                _mm512_set1_epi64(i64::MIN),
            )))
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn fmadd(self, b: Self, c: Self) -> Self {
            Self(_mm512_fmadd_pd(self.0, b.0, c.0))
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn fmsub(self, b: Self, c: Self) -> Self {
            Self(_mm512_fmsub_pd(self.0, b.0, c.0))
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_real(ptr: *const f64) -> Self {
            Self(unsafe { _mm512_loadu_pd(ptr) })
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn store_real(ptr: *mut MaybeUninit<f64>, v: Self) {
            unsafe { _mm512_storeu_pd(ptr.cast::<f64>(), v.0) };
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_strided2(ptr: *const f64) -> [Self; 2] {
            let a = unsafe { _mm512_loadu_pd(ptr) };
            let b = unsafe { _mm512_loadu_pd(ptr.add(8)) };
            let idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);

            [
                Self(_mm512_permutex2var_pd(a, idx_even, b)),
                Self(_mm512_permutex2var_pd(a, idx_odd, b)),
            ]
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_strided3(ptr: *const f64) -> [Self; 3] {
            // SAFETY: caller guarantees `ptr` is valid for `24` contiguous `f64`s.
            let a = unsafe { _mm512_loadu_pd(ptr) };
            let b = unsafe { _mm512_loadu_pd(ptr.add(8)) };
            let c = unsafe { _mm512_loadu_pd(ptr.add(16)) };

            let t0 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(0, 3, 6, 9, 12, 15, 0, 0), b);
            let v0 = _mm512_permutex2var_pd(t0, _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 10, 13), c);

            let t1 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(1, 4, 7, 10, 13, 0, 0, 0), b);
            let v1 = _mm512_permutex2var_pd(t1, _mm512_setr_epi64(0, 1, 2, 3, 4, 8, 11, 14), c);

            let t2 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(2, 5, 8, 11, 14, 0, 0, 0), b);
            let v2 = _mm512_permutex2var_pd(t2, _mm512_setr_epi64(0, 1, 2, 3, 4, 9, 12, 15), c);

            [Self(v0), Self(v1), Self(v2)]
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_strided4(ptr: *const f64) -> [Self; 4] {
            let r0 = unsafe { _mm512_loadu_pd(ptr) };
            let r1 = unsafe { _mm512_loadu_pd(ptr.add(8)) };
            let r2 = unsafe { _mm512_loadu_pd(ptr.add(16)) };
            let r3 = unsafe { _mm512_loadu_pd(ptr.add(24)) };

            let idx_ab = _mm512_setr_epi64(0, 4, 8, 12, 1, 5, 9, 13);
            let idx_cd = _mm512_setr_epi64(2, 6, 10, 14, 3, 7, 11, 15);

            let lo0 = _mm512_permutex2var_pd(r0, idx_ab, r1);
            let hi0 = _mm512_permutex2var_pd(r2, idx_ab, r3);
            let lo1 = _mm512_permutex2var_pd(r0, idx_cd, r1);
            let hi1 = _mm512_permutex2var_pd(r2, idx_cd, r3);

            [
                Self(_mm512_shuffle_f64x2::<0x44>(lo0, hi0)),
                Self(_mm512_shuffle_f64x2::<0xEE>(lo0, hi0)),
                Self(_mm512_shuffle_f64x2::<0x44>(lo1, hi1)),
                Self(_mm512_shuffle_f64x2::<0xEE>(lo1, hi1)),
            ]
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_strided8(ptr: *const f64) -> [Self; 8] {
            let t = unsafe {
                transpose_8x8_f64([
                    _mm512_loadu_pd(ptr),
                    _mm512_loadu_pd(ptr.add(8)),
                    _mm512_loadu_pd(ptr.add(16)),
                    _mm512_loadu_pd(ptr.add(24)),
                    _mm512_loadu_pd(ptr.add(32)),
                    _mm512_loadu_pd(ptr.add(40)),
                    _mm512_loadu_pd(ptr.add(48)),
                    _mm512_loadu_pd(ptr.add(56)),
                ])
            };

            [
                Self(t[0]),
                Self(t[1]),
                Self(t[2]),
                Self(t[3]),
                Self(t[4]),
                Self(t[5]),
                Self(t[6]),
                Self(t[7]),
            ]
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_strided16(ptr: *const f64) -> [Self; 16] {
            let lo = unsafe {
                transpose_8x8_f64([
                    _mm512_loadu_pd(ptr),
                    _mm512_loadu_pd(ptr.add(16)),
                    _mm512_loadu_pd(ptr.add(32)),
                    _mm512_loadu_pd(ptr.add(48)),
                    _mm512_loadu_pd(ptr.add(64)),
                    _mm512_loadu_pd(ptr.add(80)),
                    _mm512_loadu_pd(ptr.add(96)),
                    _mm512_loadu_pd(ptr.add(112)),
                ])
            };
            let hi = unsafe {
                transpose_8x8_f64([
                    _mm512_loadu_pd(ptr.add(8)),
                    _mm512_loadu_pd(ptr.add(24)),
                    _mm512_loadu_pd(ptr.add(40)),
                    _mm512_loadu_pd(ptr.add(56)),
                    _mm512_loadu_pd(ptr.add(72)),
                    _mm512_loadu_pd(ptr.add(88)),
                    _mm512_loadu_pd(ptr.add(104)),
                    _mm512_loadu_pd(ptr.add(120)),
                ])
            };

            [
                Self(lo[0]),
                Self(lo[1]),
                Self(lo[2]),
                Self(lo[3]),
                Self(lo[4]),
                Self(lo[5]),
                Self(lo[6]),
                Self(lo[7]),
                Self(hi[0]),
                Self(hi[1]),
                Self(hi[2]),
                Self(hi[3]),
                Self(hi[4]),
                Self(hi[5]),
                Self(hi[6]),
                Self(hi[7]),
            ]
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn gather_real<const STRIDE: usize>(ptr: *const f64) -> Self {
            let mut arr = [0.0_f64; 8];
            for (k, slot) in arr.iter_mut().enumerate() {
                *slot = unsafe { *ptr.add(k * STRIDE) };
            }

            Self(unsafe { _mm512_loadu_pd(arr.as_ptr()) })
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn store_interleaved4(dst: *mut f64, v: [Self; 4]) {
            let ab0 = _mm512_unpacklo_pd(v[0].0, v[1].0);
            let ab1 = _mm512_unpackhi_pd(v[0].0, v[1].0);
            let cd0 = _mm512_unpacklo_pd(v[2].0, v[3].0);
            let cd1 = _mm512_unpackhi_pd(v[2].0, v[3].0);

            let idx_lo = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
            let idx_hi = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);

            let t0 = _mm512_permutex2var_pd(ab0, idx_lo, cd0);
            let t1 = _mm512_permutex2var_pd(ab1, idx_lo, cd1);
            let t2 = _mm512_permutex2var_pd(ab0, idx_hi, cd0);
            let t3 = _mm512_permutex2var_pd(ab1, idx_hi, cd1);

            unsafe {
                _mm512_storeu_pd(dst, _mm512_shuffle_f64x2::<0x44>(t0, t1));
                _mm512_storeu_pd(dst.add(8), _mm512_shuffle_f64x2::<0xEE>(t0, t1));
                _mm512_storeu_pd(dst.add(16), _mm512_shuffle_f64x2::<0x44>(t2, t3));
                _mm512_storeu_pd(dst.add(24), _mm512_shuffle_f64x2::<0xEE>(t2, t3));
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn store_interleaved8(dst: *mut f64, v: [Self; 8]) {
            let t = unsafe {
                transpose_8x8_f64([
                    v[0].0, v[1].0, v[2].0, v[3].0, v[4].0, v[5].0, v[6].0, v[7].0,
                ])
            };

            unsafe {
                for (k, &row) in t.iter().enumerate() {
                    _mm512_storeu_pd(dst.add(8 * k), row);
                }
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_transposed_real_block(
            base: *const f64,
            row_stride: usize,
            out: &mut [Self],
        ) {
            let t = unsafe {
                transpose_8x8_f64([
                    _mm512_loadu_pd(base),
                    _mm512_loadu_pd(base.add(row_stride)),
                    _mm512_loadu_pd(base.add(2 * row_stride)),
                    _mm512_loadu_pd(base.add(3 * row_stride)),
                    _mm512_loadu_pd(base.add(4 * row_stride)),
                    _mm512_loadu_pd(base.add(5 * row_stride)),
                    _mm512_loadu_pd(base.add(6 * row_stride)),
                    _mm512_loadu_pd(base.add(7 * row_stride)),
                ])
            };

            for (slot, &col) in out.iter_mut().take(8).zip(t.iter()) {
                *slot = Self(col);
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_complex(ptr: *const Complex<f64>) -> (Self, Self) {
            let p = ptr.cast::<f64>();
            let a = unsafe { _mm512_loadu_pd(p) };
            let b = unsafe { _mm512_loadu_pd(p.add(8)) };
            let idx_re = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let idx_im = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);

            (
                Self(_mm512_permutex2var_pd(a, idx_re, b)),
                Self(_mm512_permutex2var_pd(a, idx_im, b)),
            )
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn store_complex(ptr: *mut MaybeUninit<Complex<f64>>, re: Self, im: Self) {
            let p = ptr.cast::<f64>();
            let idx_lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
            let idx_hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);

            unsafe {
                _mm512_storeu_pd(p, _mm512_permutex2var_pd(re.0, idx_lo, im.0));
                _mm512_storeu_pd(p.add(8), _mm512_permutex2var_pd(re.0, idx_hi, im.0));
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_complex_rev(ptr: *const Complex<f64>) -> (Self, Self) {
            let p = ptr.cast::<f64>();
            let a = unsafe { _mm512_loadu_pd(p) };
            let b = unsafe { _mm512_loadu_pd(p.add(8)) };
            let idx_re = _mm512_setr_epi64(14, 12, 10, 8, 6, 4, 2, 0);
            let idx_im = _mm512_setr_epi64(15, 13, 11, 9, 7, 5, 3, 1);

            (
                Self(_mm512_permutex2var_pd(a, idx_re, b)),
                Self(_mm512_permutex2var_pd(a, idx_im, b)),
            )
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn store_complex_rev(ptr: *mut MaybeUninit<Complex<f64>>, re: Self, im: Self) {
            let p = ptr.cast::<f64>();
            let idx_lo = _mm512_setr_epi64(7, 15, 6, 14, 5, 13, 4, 12);
            let idx_hi = _mm512_setr_epi64(3, 11, 2, 10, 1, 9, 0, 8);

            unsafe {
                _mm512_storeu_pd(p, _mm512_permutex2var_pd(re.0, idx_lo, im.0));
                _mm512_storeu_pd(p.add(8), _mm512_permutex2var_pd(re.0, idx_hi, im.0));
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn gather_complex<const STRIDE: usize>(ptr: *const Complex<f64>) -> (Self, Self) {
            let mut re = [0.0_f64; 8];
            let mut im = [0.0_f64; 8];

            for k in 0..8usize {
                let z = unsafe { *ptr.add(k * STRIDE) };
                re[k] = z.re;
                im[k] = z.im;
            }

            unsafe {
                (
                    Self(_mm512_loadu_pd(re.as_ptr())),
                    Self(_mm512_loadu_pd(im.as_ptr())),
                )
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn es_kernel_vec(z: Self, beta: Self) -> Self {
            const INV_LN2: f64 = core::f64::consts::LOG2_E;
            const LN2_HI: f64 = 2_977_044_471.0 / 4_294_967_296.0;
            const LN2_LO: f64 = 1.908_214_929_270_587_8e-10;
            const SHIFT: f64 = 6_755_399_441_055_744.0;

            let zero = _mm512_set1_pd(0.0);
            let one = _mm512_set1_pd(1.0);
            let omz2 = _mm512_sub_pd(one, _mm512_mul_pd(z.0, z.0));
            let in_support = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(omz2, zero);
            let safe_omz2 = _mm512_maskz_mov_pd(in_support, omz2);

            let x_raw = _mm512_mul_pd(beta.0, _mm512_sub_pd(_mm512_sqrt_pd(safe_omz2), one));
            let min_x = _mm512_set1_pd(-708.0);
            let non_underflow = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(x_raw, min_x);
            let mask = in_support & non_underflow;
            let x = _mm512_max_pd(x_raw, min_x);

            let shift = _mm512_set1_pd(SHIFT);
            let z_rnd = _mm512_fmadd_pd(x, _mm512_set1_pd(INV_LN2), shift);
            let kf = _mm512_sub_pd(z_rnd, shift);
            let r = _mm512_fnmadd_pd(kf, _mm512_set1_pd(LN2_HI), x);
            let r = _mm512_fnmadd_pd(kf, _mm512_set1_pd(LN2_LO), r);

            let mut p = _mm512_set1_pd(1.0 / 6_227_020_800.0);
            p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 479_001_600.0));
            p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 39_916_800.0));
            p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 3_628_800.0));
            p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 362_880.0));
            p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 40_320.0));
            p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 5_040.0));
            p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 720.0));
            p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 120.0));
            p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 24.0));
            p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(1.0 / 6.0));
            p = _mm512_fmadd_pd(r, p, _mm512_set1_pd(0.5));
            p = _mm512_fmadd_pd(r, p, one);
            p = _mm512_fmadd_pd(r, p, one);

            let exp_bits = _mm512_slli_epi64::<52>(_mm512_add_epi64(
                _mm512_castpd_si512(z_rnd),
                _mm512_set1_epi64(1023),
            ));
            let pow2 = _mm512_castsi512_pd(exp_bits);

            Self(_mm512_maskz_mov_pd(mask, _mm512_mul_pd(p, pow2)))
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn hsum(self) -> f64 {
            let lo4 = _mm512_castpd512_pd256(self.0);
            let hi4 = _mm512_extractf64x4_pd::<1>(self.0);
            let sum4 = _mm256_add_pd(lo4, hi4);
            let lo2 = _mm256_castpd256_pd128(sum4);
            let hi2 = _mm256_extractf128_pd::<1>(sum4);
            let sum2 = _mm_add_pd(lo2, hi2);
            let hi1 = _mm_unpackhi_pd(sum2, sum2);

            _mm_cvtsd_f64(_mm_add_sd(sum2, hi1))
        }
    }

    #[derive(Clone, Copy)]
    pub(crate) struct Avx512F32x16(pub(crate) __m512);

    impl SimdVec for Avx512F32x16 {
        type Scalar = f32;
        const LANES: usize = 16;

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn splat(v: f32) -> Self {
            Self(_mm512_set1_ps(v))
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn add(self, rhs: Self) -> Self {
            Self(_mm512_add_ps(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn sub(self, rhs: Self) -> Self {
            Self(_mm512_sub_ps(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn mul(self, rhs: Self) -> Self {
            Self(_mm512_mul_ps(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn neg(self) -> Self {
            Self(_mm512_castsi512_ps(_mm512_xor_epi32(
                _mm512_castps_si512(self.0),
                _mm512_set1_epi32(i32::MIN),
            )))
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn fmadd(self, b: Self, c: Self) -> Self {
            Self(_mm512_fmadd_ps(self.0, b.0, c.0))
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn fmsub(self, b: Self, c: Self) -> Self {
            Self(_mm512_fmsub_ps(self.0, b.0, c.0))
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_real(ptr: *const f32) -> Self {
            Self(unsafe { _mm512_loadu_ps(ptr) })
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn store_real(ptr: *mut MaybeUninit<f32>, v: Self) {
            unsafe { _mm512_storeu_ps(ptr.cast::<f32>(), v.0) };
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_strided2(ptr: *const f32) -> [Self; 2] {
            let a = unsafe { _mm512_loadu_ps(ptr) };
            let b = unsafe { _mm512_loadu_ps(ptr.add(16)) };
            let idx_even =
                _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
            let idx_odd =
                _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);

            [
                Self(_mm512_permutex2var_ps(a, idx_even, b)),
                Self(_mm512_permutex2var_ps(a, idx_odd, b)),
            ]
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_strided3(ptr: *const f32) -> [Self; 3] {
            // SAFETY: caller guarantees `ptr` is valid for `48` contiguous `f32`s.
            let a = unsafe { _mm512_loadu_ps(ptr) };
            let b = unsafe { _mm512_loadu_ps(ptr.add(16)) };
            let c = unsafe { _mm512_loadu_ps(ptr.add(32)) };

            let t0 = _mm512_permutex2var_ps(
                a,
                _mm512_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 0, 0, 0, 0, 0),
                b,
            );
            let v0 = _mm512_permutex2var_ps(
                t0,
                _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 20, 23, 26, 29),
                c,
            );

            let t1 = _mm512_permutex2var_ps(
                a,
                _mm512_setr_epi32(1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 0, 0, 0, 0, 0),
                b,
            );
            let v1 = _mm512_permutex2var_ps(
                t1,
                _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 18, 21, 24, 27, 30),
                c,
            );

            let t2 = _mm512_permutex2var_ps(
                a,
                _mm512_setr_epi32(2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 0, 0, 0, 0, 0, 0),
                b,
            );
            let v2 = _mm512_permutex2var_ps(
                t2,
                _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 19, 22, 25, 28, 31),
                c,
            );

            [Self(v0), Self(v1), Self(v2)]
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_strided4(ptr: *const f32) -> [Self; 4] {
            let r0 = unsafe { _mm512_loadu_ps(ptr) };
            let r1 = unsafe { _mm512_loadu_ps(ptr.add(16)) };
            let r2 = unsafe { _mm512_loadu_ps(ptr.add(32)) };
            let r3 = unsafe { _mm512_loadu_ps(ptr.add(48)) };

            let u0 = _mm512_shuffle_f32x4::<0x44>(r0, r1);
            let u1 = _mm512_shuffle_f32x4::<0xEE>(r0, r1);
            let u2 = _mm512_shuffle_f32x4::<0x44>(r2, r3);
            let u3 = _mm512_shuffle_f32x4::<0xEE>(r2, r3);

            let c0 = _mm512_shuffle_f32x4::<0x88>(u0, u2);
            let c1 = _mm512_shuffle_f32x4::<0xDD>(u0, u2);
            let c2 = _mm512_shuffle_f32x4::<0x88>(u1, u3);
            let c3 = _mm512_shuffle_f32x4::<0xDD>(u1, u3);

            let t = unsafe { transpose_4_f32_rows(c0, c1, c2, c3) };
            [Self(t[0]), Self(t[1]), Self(t[2]), Self(t[3])]
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_strided8(ptr: *const f32) -> [Self; 8] {
            let b0 = unsafe {
                transpose_4_f32_rows(
                    _mm512_loadu_ps(ptr),
                    _mm512_loadu_ps(ptr.add(16)),
                    _mm512_loadu_ps(ptr.add(32)),
                    _mm512_loadu_ps(ptr.add(48)),
                )
            };
            let b1 = unsafe {
                transpose_4_f32_rows(
                    _mm512_loadu_ps(ptr.add(64)),
                    _mm512_loadu_ps(ptr.add(80)),
                    _mm512_loadu_ps(ptr.add(96)),
                    _mm512_loadu_ps(ptr.add(112)),
                )
            };

            let idx_lo =
                _mm512_setr_epi32(0, 8, 1, 9, 2, 10, 3, 11, 16, 24, 17, 25, 18, 26, 19, 27);
            let idx_hi =
                _mm512_setr_epi32(4, 12, 5, 13, 6, 14, 7, 15, 20, 28, 21, 29, 22, 30, 23, 31);

            [
                Self(_mm512_permutex2var_ps(b0[0], idx_lo, b1[0])),
                Self(_mm512_permutex2var_ps(b0[1], idx_lo, b1[1])),
                Self(_mm512_permutex2var_ps(b0[2], idx_lo, b1[2])),
                Self(_mm512_permutex2var_ps(b0[3], idx_lo, b1[3])),
                Self(_mm512_permutex2var_ps(b0[0], idx_hi, b1[0])),
                Self(_mm512_permutex2var_ps(b0[1], idx_hi, b1[1])),
                Self(_mm512_permutex2var_ps(b0[2], idx_hi, b1[2])),
                Self(_mm512_permutex2var_ps(b0[3], idx_hi, b1[3])),
            ]
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_strided16(ptr: *const f32) -> [Self; 16] {
            let t = unsafe {
                transpose_16x16_f32([
                    _mm512_loadu_ps(ptr),
                    _mm512_loadu_ps(ptr.add(16)),
                    _mm512_loadu_ps(ptr.add(32)),
                    _mm512_loadu_ps(ptr.add(48)),
                    _mm512_loadu_ps(ptr.add(64)),
                    _mm512_loadu_ps(ptr.add(80)),
                    _mm512_loadu_ps(ptr.add(96)),
                    _mm512_loadu_ps(ptr.add(112)),
                    _mm512_loadu_ps(ptr.add(128)),
                    _mm512_loadu_ps(ptr.add(144)),
                    _mm512_loadu_ps(ptr.add(160)),
                    _mm512_loadu_ps(ptr.add(176)),
                    _mm512_loadu_ps(ptr.add(192)),
                    _mm512_loadu_ps(ptr.add(208)),
                    _mm512_loadu_ps(ptr.add(224)),
                    _mm512_loadu_ps(ptr.add(240)),
                ])
            };

            [
                Self(t[0]),
                Self(t[1]),
                Self(t[2]),
                Self(t[3]),
                Self(t[4]),
                Self(t[5]),
                Self(t[6]),
                Self(t[7]),
                Self(t[8]),
                Self(t[9]),
                Self(t[10]),
                Self(t[11]),
                Self(t[12]),
                Self(t[13]),
                Self(t[14]),
                Self(t[15]),
            ]
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn gather_real<const STRIDE: usize>(ptr: *const f32) -> Self {
            let mut arr = [0.0_f32; 16];
            for (k, slot) in arr.iter_mut().enumerate() {
                *slot = unsafe { *ptr.add(k * STRIDE) };
            }

            Self(unsafe { _mm512_loadu_ps(arr.as_ptr()) })
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn store_interleaved4(dst: *mut f32, v: [Self; 4]) {
            let p = unsafe { transpose_4_f32_rows(v[0].0, v[1].0, v[2].0, v[3].0) };

            let u0 = _mm512_shuffle_f32x4::<0x44>(p[0], p[1]);
            let u1 = _mm512_shuffle_f32x4::<0xEE>(p[0], p[1]);
            let u2 = _mm512_shuffle_f32x4::<0x44>(p[2], p[3]);
            let u3 = _mm512_shuffle_f32x4::<0xEE>(p[2], p[3]);

            unsafe {
                _mm512_storeu_ps(dst, _mm512_shuffle_f32x4::<0x88>(u0, u2));
                _mm512_storeu_ps(dst.add(16), _mm512_shuffle_f32x4::<0xDD>(u0, u2));
                _mm512_storeu_ps(dst.add(32), _mm512_shuffle_f32x4::<0x88>(u1, u3));
                _mm512_storeu_ps(dst.add(48), _mm512_shuffle_f32x4::<0xDD>(u1, u3));
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn store_interleaved8(dst: *mut f32, v: [Self; 8]) {
            let p = unsafe { transpose_4_f32_rows(v[0].0, v[1].0, v[2].0, v[3].0) };
            let q = unsafe { transpose_4_f32_rows(v[4].0, v[5].0, v[6].0, v[7].0) };

            let lo0 = _mm512_shuffle_f32x4::<0x44>(p[0], q[0]);
            let hi0 = _mm512_shuffle_f32x4::<0xEE>(p[0], q[0]);
            let lo1 = _mm512_shuffle_f32x4::<0x44>(p[1], q[1]);
            let hi1 = _mm512_shuffle_f32x4::<0xEE>(p[1], q[1]);
            let lo2 = _mm512_shuffle_f32x4::<0x44>(p[2], q[2]);
            let hi2 = _mm512_shuffle_f32x4::<0xEE>(p[2], q[2]);
            let lo3 = _mm512_shuffle_f32x4::<0x44>(p[3], q[3]);
            let hi3 = _mm512_shuffle_f32x4::<0xEE>(p[3], q[3]);

            unsafe {
                _mm512_storeu_ps(dst, _mm512_shuffle_f32x4::<0x88>(lo0, lo1));
                _mm512_storeu_ps(dst.add(16), _mm512_shuffle_f32x4::<0x88>(lo2, lo3));
                _mm512_storeu_ps(dst.add(32), _mm512_shuffle_f32x4::<0xDD>(lo0, lo1));
                _mm512_storeu_ps(dst.add(48), _mm512_shuffle_f32x4::<0xDD>(lo2, lo3));
                _mm512_storeu_ps(dst.add(64), _mm512_shuffle_f32x4::<0x88>(hi0, hi1));
                _mm512_storeu_ps(dst.add(80), _mm512_shuffle_f32x4::<0x88>(hi2, hi3));
                _mm512_storeu_ps(dst.add(96), _mm512_shuffle_f32x4::<0xDD>(hi0, hi1));
                _mm512_storeu_ps(dst.add(112), _mm512_shuffle_f32x4::<0xDD>(hi2, hi3));
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_transposed_real_block(
            base: *const f32,
            row_stride: usize,
            out: &mut [Self],
        ) {
            let t = unsafe {
                transpose_16x16_f32([
                    _mm512_loadu_ps(base),
                    _mm512_loadu_ps(base.add(row_stride)),
                    _mm512_loadu_ps(base.add(2 * row_stride)),
                    _mm512_loadu_ps(base.add(3 * row_stride)),
                    _mm512_loadu_ps(base.add(4 * row_stride)),
                    _mm512_loadu_ps(base.add(5 * row_stride)),
                    _mm512_loadu_ps(base.add(6 * row_stride)),
                    _mm512_loadu_ps(base.add(7 * row_stride)),
                    _mm512_loadu_ps(base.add(8 * row_stride)),
                    _mm512_loadu_ps(base.add(9 * row_stride)),
                    _mm512_loadu_ps(base.add(10 * row_stride)),
                    _mm512_loadu_ps(base.add(11 * row_stride)),
                    _mm512_loadu_ps(base.add(12 * row_stride)),
                    _mm512_loadu_ps(base.add(13 * row_stride)),
                    _mm512_loadu_ps(base.add(14 * row_stride)),
                    _mm512_loadu_ps(base.add(15 * row_stride)),
                ])
            };

            for (slot, &col) in out.iter_mut().take(16).zip(t.iter()) {
                *slot = Self(col);
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_complex(ptr: *const Complex<f32>) -> (Self, Self) {
            let p = ptr.cast::<f32>();
            let a = unsafe { _mm512_loadu_ps(p) };
            let b = unsafe { _mm512_loadu_ps(p.add(16)) };
            let idx_re =
                _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
            let idx_im =
                _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);

            (
                Self(_mm512_permutex2var_ps(a, idx_re, b)),
                Self(_mm512_permutex2var_ps(a, idx_im, b)),
            )
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn store_complex(ptr: *mut MaybeUninit<Complex<f32>>, re: Self, im: Self) {
            let p = ptr.cast::<f32>();
            let idx_lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            let idx_hi =
                _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);

            unsafe {
                _mm512_storeu_ps(p, _mm512_permutex2var_ps(re.0, idx_lo, im.0));
                _mm512_storeu_ps(p.add(16), _mm512_permutex2var_ps(re.0, idx_hi, im.0));
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn load_complex_rev(ptr: *const Complex<f32>) -> (Self, Self) {
            let p = ptr.cast::<f32>();
            let a = unsafe { _mm512_loadu_ps(p) };
            let b = unsafe { _mm512_loadu_ps(p.add(16)) };
            let idx_re =
                _mm512_setr_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
            let idx_im =
                _mm512_setr_epi32(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);

            (
                Self(_mm512_permutex2var_ps(a, idx_re, b)),
                Self(_mm512_permutex2var_ps(a, idx_im, b)),
            )
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn store_complex_rev(ptr: *mut MaybeUninit<Complex<f32>>, re: Self, im: Self) {
            let p = ptr.cast::<f32>();
            let idx_lo =
                _mm512_setr_epi32(15, 31, 14, 30, 13, 29, 12, 28, 11, 27, 10, 26, 9, 25, 8, 24);
            let idx_hi = _mm512_setr_epi32(7, 23, 6, 22, 5, 21, 4, 20, 3, 19, 2, 18, 1, 17, 0, 16);

            unsafe {
                _mm512_storeu_ps(p, _mm512_permutex2var_ps(re.0, idx_lo, im.0));
                _mm512_storeu_ps(p.add(16), _mm512_permutex2var_ps(re.0, idx_hi, im.0));
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn gather_complex<const STRIDE: usize>(ptr: *const Complex<f32>) -> (Self, Self) {
            let mut re = [0.0_f32; 16];
            let mut im = [0.0_f32; 16];

            for k in 0..16usize {
                let z = unsafe { *ptr.add(k * STRIDE) };
                re[k] = z.re;
                im[k] = z.im;
            }

            unsafe {
                (
                    Self(_mm512_loadu_ps(re.as_ptr())),
                    Self(_mm512_loadu_ps(im.as_ptr())),
                )
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn es_kernel_vec(z: Self, beta: Self) -> Self {
            const INV_LN2: f32 = core::f32::consts::LOG2_E;
            const LN2_HI: f32 = 45_426.0 / 65_536.0;
            const LN2_LO: f32 = 1.428_606_8e-6;
            const SHIFT: f32 = 12_582_912.0;

            let zero = _mm512_set1_ps(0.0);
            let one = _mm512_set1_ps(1.0);
            let omz2 = _mm512_sub_ps(one, _mm512_mul_ps(z.0, z.0));
            let in_support = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(omz2, zero);
            let safe_omz2 = _mm512_maskz_mov_ps(in_support, omz2);

            let x_raw = _mm512_mul_ps(beta.0, _mm512_sub_ps(_mm512_sqrt_ps(safe_omz2), one));
            let min_x = _mm512_set1_ps(-87.0);
            let non_underflow = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x_raw, min_x);
            let mask = in_support & non_underflow;
            let x = _mm512_max_ps(x_raw, min_x);

            let shift = _mm512_set1_ps(SHIFT);
            let z_rnd = _mm512_fmadd_ps(x, _mm512_set1_ps(INV_LN2), shift);
            let kf = _mm512_sub_ps(z_rnd, shift);
            let r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(LN2_HI), x);
            let r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(LN2_LO), r);

            let mut p = _mm512_set1_ps(1.0 / 5_040.0);
            p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0 / 720.0));
            p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0 / 120.0));
            p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0 / 24.0));
            p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0 / 6.0));
            p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(0.5));
            p = _mm512_fmadd_ps(r, p, one);
            p = _mm512_fmadd_ps(r, p, one);

            let exp_bits = _mm512_slli_epi32::<23>(_mm512_add_epi32(
                _mm512_castps_si512(z_rnd),
                _mm512_set1_epi32(127),
            ));
            let pow2 = _mm512_castsi512_ps(exp_bits);

            Self(_mm512_maskz_mov_ps(mask, _mm512_mul_ps(p, pow2)))
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn hsum(self) -> f32 {
            let lo8 = _mm512_castps512_ps256(self.0);
            let hi8 = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(self.0)));
            let sum8 = _mm256_add_ps(lo8, hi8);
            let lo4 = _mm256_castps256_ps128(sum8);
            let hi4 = _mm256_extractf128_ps::<1>(sum8);
            let sum4 = _mm_add_ps(lo4, hi4);
            let shuf = _mm_movehdup_ps(sum4);
            let sum2 = _mm_add_ps(sum4, shuf);
            let hi1 = _mm_movehl_ps(sum2, sum2);

            _mm_cvtss_f32(_mm_add_ss(sum2, hi1))
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod arch_wasm {
    use core::arch::wasm32::{
        f32x4_add, f32x4_extract_lane, f32x4_gt, f32x4_max, f32x4_mul, f32x4_neg, f32x4_splat,
        f32x4_sqrt, f32x4_sub, f64x2_add, f64x2_extract_lane, f64x2_gt, f64x2_max, f64x2_mul,
        f64x2_neg, f64x2_splat, f64x2_sqrt, f64x2_sub, i32x4_add, i32x4_shl, i32x4_splat,
        i64x2_add, i64x2_shl, i64x2_splat, u32x4_shuffle, u64x2_shuffle, v128, v128_and, v128_load,
        v128_store,
    };
    use core::mem::MaybeUninit;

    use broomstick_complex::Complex;

    use super::SimdVec;

    #[inline(always)]
    fn transpose_4x4_f32(r0: v128, r1: v128, r2: v128, r3: v128) -> [v128; 4] {
        let t0 = u32x4_shuffle::<0, 4, 1, 5>(r0, r1);
        let t1 = u32x4_shuffle::<2, 6, 3, 7>(r0, r1);
        let t2 = u32x4_shuffle::<0, 4, 1, 5>(r2, r3);
        let t3 = u32x4_shuffle::<2, 6, 3, 7>(r2, r3);

        [
            u64x2_shuffle::<0, 2>(t0, t2),
            u64x2_shuffle::<1, 3>(t0, t2),
            u64x2_shuffle::<0, 2>(t1, t3),
            u64x2_shuffle::<1, 3>(t1, t3),
        ]
    }

    #[derive(Clone, Copy)]
    pub(crate) struct WasmF64x2(v128);

    impl SimdVec for WasmF64x2 {
        type Scalar = f64;
        const LANES: usize = 2;

        #[inline(always)]
        unsafe fn splat(v: f64) -> Self {
            Self(f64x2_splat(v))
        }

        #[inline(always)]
        unsafe fn add(self, rhs: Self) -> Self {
            Self(f64x2_add(self.0, rhs.0))
        }

        #[inline(always)]
        unsafe fn sub(self, rhs: Self) -> Self {
            Self(f64x2_sub(self.0, rhs.0))
        }

        #[inline(always)]
        unsafe fn mul(self, rhs: Self) -> Self {
            Self(f64x2_mul(self.0, rhs.0))
        }

        #[inline(always)]
        unsafe fn neg(self) -> Self {
            Self(f64x2_neg(self.0))
        }

        #[inline(always)]
        unsafe fn fmadd(self, b: Self, c: Self) -> Self {
            Self(f64x2_add(f64x2_mul(self.0, b.0), c.0))
        }

        #[inline(always)]
        unsafe fn fmsub(self, b: Self, c: Self) -> Self {
            Self(f64x2_sub(f64x2_mul(self.0, b.0), c.0))
        }

        #[inline(always)]
        unsafe fn load_real(ptr: *const f64) -> Self {
            Self(unsafe { v128_load(ptr.cast::<v128>()) })
        }

        #[inline(always)]
        unsafe fn store_real(ptr: *mut MaybeUninit<f64>, v: Self) {
            unsafe { v128_store(ptr.cast::<v128>(), v.0) };
        }

        #[inline(always)]
        unsafe fn load_strided2(ptr: *const f64) -> [Self; 2] {
            unsafe {
                let a = v128_load(ptr.cast::<v128>());
                let b = v128_load(ptr.add(2).cast::<v128>());
                [
                    Self(u64x2_shuffle::<0, 2>(a, b)),
                    Self(u64x2_shuffle::<1, 3>(a, b)),
                ]
            }
        }

        #[inline(always)]
        unsafe fn load_strided3(ptr: *const f64) -> [Self; 3] {
            unsafe {
                [
                    Self::gather_real::<3>(ptr),
                    Self::gather_real::<3>(ptr.add(1)),
                    Self::gather_real::<3>(ptr.add(2)),
                ]
            }
        }

        #[inline(always)]
        unsafe fn load_strided4(ptr: *const f64) -> [Self; 4] {
            unsafe {
                let a0 = v128_load(ptr.cast::<v128>());
                let a1 = v128_load(ptr.add(2).cast::<v128>());
                let b0 = v128_load(ptr.add(4).cast::<v128>());
                let b1 = v128_load(ptr.add(6).cast::<v128>());

                [
                    Self(u64x2_shuffle::<0, 2>(a0, b0)),
                    Self(u64x2_shuffle::<1, 3>(a0, b0)),
                    Self(u64x2_shuffle::<0, 2>(a1, b1)),
                    Self(u64x2_shuffle::<1, 3>(a1, b1)),
                ]
            }
        }

        #[inline(always)]
        unsafe fn load_strided8(ptr: *const f64) -> [Self; 8] {
            unsafe {
                let a0 = v128_load(ptr.cast::<v128>());
                let a1 = v128_load(ptr.add(2).cast::<v128>());
                let a2 = v128_load(ptr.add(4).cast::<v128>());
                let a3 = v128_load(ptr.add(6).cast::<v128>());
                let b0 = v128_load(ptr.add(8).cast::<v128>());
                let b1 = v128_load(ptr.add(10).cast::<v128>());
                let b2 = v128_load(ptr.add(12).cast::<v128>());
                let b3 = v128_load(ptr.add(14).cast::<v128>());

                [
                    Self(u64x2_shuffle::<0, 2>(a0, b0)),
                    Self(u64x2_shuffle::<1, 3>(a0, b0)),
                    Self(u64x2_shuffle::<0, 2>(a1, b1)),
                    Self(u64x2_shuffle::<1, 3>(a1, b1)),
                    Self(u64x2_shuffle::<0, 2>(a2, b2)),
                    Self(u64x2_shuffle::<1, 3>(a2, b2)),
                    Self(u64x2_shuffle::<0, 2>(a3, b3)),
                    Self(u64x2_shuffle::<1, 3>(a3, b3)),
                ]
            }
        }

        #[inline(always)]
        unsafe fn load_strided16(ptr: *const f64) -> [Self; 16] {
            unsafe {
                let a0 = v128_load(ptr.cast::<v128>());
                let a1 = v128_load(ptr.add(2).cast::<v128>());
                let a2 = v128_load(ptr.add(4).cast::<v128>());
                let a3 = v128_load(ptr.add(6).cast::<v128>());
                let a4 = v128_load(ptr.add(8).cast::<v128>());
                let a5 = v128_load(ptr.add(10).cast::<v128>());
                let a6 = v128_load(ptr.add(12).cast::<v128>());
                let a7 = v128_load(ptr.add(14).cast::<v128>());
                let b0 = v128_load(ptr.add(16).cast::<v128>());
                let b1 = v128_load(ptr.add(18).cast::<v128>());
                let b2 = v128_load(ptr.add(20).cast::<v128>());
                let b3 = v128_load(ptr.add(22).cast::<v128>());
                let b4 = v128_load(ptr.add(24).cast::<v128>());
                let b5 = v128_load(ptr.add(26).cast::<v128>());
                let b6 = v128_load(ptr.add(28).cast::<v128>());
                let b7 = v128_load(ptr.add(30).cast::<v128>());

                [
                    Self(u64x2_shuffle::<0, 2>(a0, b0)),
                    Self(u64x2_shuffle::<1, 3>(a0, b0)),
                    Self(u64x2_shuffle::<0, 2>(a1, b1)),
                    Self(u64x2_shuffle::<1, 3>(a1, b1)),
                    Self(u64x2_shuffle::<0, 2>(a2, b2)),
                    Self(u64x2_shuffle::<1, 3>(a2, b2)),
                    Self(u64x2_shuffle::<0, 2>(a3, b3)),
                    Self(u64x2_shuffle::<1, 3>(a3, b3)),
                    Self(u64x2_shuffle::<0, 2>(a4, b4)),
                    Self(u64x2_shuffle::<1, 3>(a4, b4)),
                    Self(u64x2_shuffle::<0, 2>(a5, b5)),
                    Self(u64x2_shuffle::<1, 3>(a5, b5)),
                    Self(u64x2_shuffle::<0, 2>(a6, b6)),
                    Self(u64x2_shuffle::<1, 3>(a6, b6)),
                    Self(u64x2_shuffle::<0, 2>(a7, b7)),
                    Self(u64x2_shuffle::<1, 3>(a7, b7)),
                ]
            }
        }

        #[inline(always)]
        unsafe fn gather_real<const STRIDE: usize>(ptr: *const f64) -> Self {
            unsafe {
                let arr = [*ptr, *ptr.add(STRIDE)];
                Self(v128_load(arr.as_ptr().cast::<v128>()))
            }
        }

        #[inline(always)]
        unsafe fn store_interleaved4(dst: *mut f64, v: [Self; 4]) {
            unsafe {
                v128_store(dst.cast::<v128>(), u64x2_shuffle::<0, 2>(v[0].0, v[1].0));
                v128_store(
                    dst.add(2).cast::<v128>(),
                    u64x2_shuffle::<0, 2>(v[2].0, v[3].0),
                );
                v128_store(
                    dst.add(4).cast::<v128>(),
                    u64x2_shuffle::<1, 3>(v[0].0, v[1].0),
                );
                v128_store(
                    dst.add(6).cast::<v128>(),
                    u64x2_shuffle::<1, 3>(v[2].0, v[3].0),
                );
            }
        }

        #[inline(always)]
        unsafe fn store_interleaved8(dst: *mut f64, v: [Self; 8]) {
            unsafe {
                v128_store(dst.cast::<v128>(), u64x2_shuffle::<0, 2>(v[0].0, v[1].0));
                v128_store(
                    dst.add(2).cast::<v128>(),
                    u64x2_shuffle::<0, 2>(v[2].0, v[3].0),
                );
                v128_store(
                    dst.add(4).cast::<v128>(),
                    u64x2_shuffle::<0, 2>(v[4].0, v[5].0),
                );
                v128_store(
                    dst.add(6).cast::<v128>(),
                    u64x2_shuffle::<0, 2>(v[6].0, v[7].0),
                );

                v128_store(
                    dst.add(8).cast::<v128>(),
                    u64x2_shuffle::<1, 3>(v[0].0, v[1].0),
                );
                v128_store(
                    dst.add(10).cast::<v128>(),
                    u64x2_shuffle::<1, 3>(v[2].0, v[3].0),
                );
                v128_store(
                    dst.add(12).cast::<v128>(),
                    u64x2_shuffle::<1, 3>(v[4].0, v[5].0),
                );
                v128_store(
                    dst.add(14).cast::<v128>(),
                    u64x2_shuffle::<1, 3>(v[6].0, v[7].0),
                );
            }
        }

        #[inline(always)]
        unsafe fn load_transposed_real_block(
            base: *const f64,
            row_stride: usize,
            out: &mut [Self],
        ) {
            unsafe {
                let r0 = v128_load(base.cast::<v128>());
                let r1 = v128_load(base.add(row_stride).cast::<v128>());
                out[0] = Self(u64x2_shuffle::<0, 2>(r0, r1));
                out[1] = Self(u64x2_shuffle::<1, 3>(r0, r1));
            }
        }

        #[inline(always)]
        unsafe fn load_complex(ptr: *const Complex<f64>) -> (Self, Self) {
            unsafe {
                let a = v128_load(ptr.cast::<v128>());
                let b = v128_load(ptr.add(1).cast::<v128>());
                (
                    Self(u64x2_shuffle::<0, 2>(a, b)),
                    Self(u64x2_shuffle::<1, 3>(a, b)),
                )
            }
        }

        #[inline(always)]
        unsafe fn store_complex(ptr: *mut MaybeUninit<Complex<f64>>, re: Self, im: Self) {
            unsafe {
                let a = u64x2_shuffle::<0, 2>(re.0, im.0);
                let b = u64x2_shuffle::<1, 3>(re.0, im.0);
                v128_store(ptr.cast::<v128>(), a);
                v128_store(ptr.add(1).cast::<v128>(), b);
            }
        }

        #[inline(always)]
        unsafe fn load_complex_rev(ptr: *const Complex<f64>) -> (Self, Self) {
            let (re, im) = unsafe { Self::load_complex(ptr) };
            (
                Self(u64x2_shuffle::<1, 0>(re.0, re.0)),
                Self(u64x2_shuffle::<1, 0>(im.0, im.0)),
            )
        }

        #[inline(always)]
        unsafe fn store_complex_rev(ptr: *mut MaybeUninit<Complex<f64>>, re: Self, im: Self) {
            let r = Self(u64x2_shuffle::<1, 0>(re.0, re.0));
            let i = Self(u64x2_shuffle::<1, 0>(im.0, im.0));
            unsafe { Self::store_complex(ptr, r, i) };
        }

        #[inline(always)]
        unsafe fn gather_complex<const STRIDE: usize>(ptr: *const Complex<f64>) -> (Self, Self) {
            unsafe {
                let a = v128_load(ptr.cast::<v128>());
                let b = v128_load(ptr.add(STRIDE).cast::<v128>());
                (
                    Self(u64x2_shuffle::<0, 2>(a, b)),
                    Self(u64x2_shuffle::<1, 3>(a, b)),
                )
            }
        }

        #[inline(always)]
        unsafe fn es_kernel_vec(z: Self, beta: Self) -> Self {
            const INV_LN2: f64 = core::f64::consts::LOG2_E;
            const LN2_HI: f64 = 2_977_044_471.0 / 4_294_967_296.0;
            const LN2_LO: f64 = 1.908_214_929_270_587_8e-10;
            const SHIFT: f64 = 6_755_399_441_055_744.0;

            let zero = f64x2_splat(0.0);
            let one = f64x2_splat(1.0);
            let omz2 = f64x2_sub(one, f64x2_mul(z.0, z.0));
            let in_support = f64x2_gt(omz2, zero);
            let safe_omz2 = v128_and(in_support, omz2);

            let x_raw = f64x2_mul(beta.0, f64x2_sub(f64x2_sqrt(safe_omz2), one));
            let min_x = f64x2_splat(-708.0);
            let non_underflow = f64x2_gt(x_raw, min_x);
            let mask = v128_and(in_support, non_underflow);
            let x = f64x2_max(x_raw, min_x);

            let shift = f64x2_splat(SHIFT);
            let z_rnd = f64x2_add(f64x2_mul(x, f64x2_splat(INV_LN2)), shift);
            let kf = f64x2_sub(z_rnd, shift);
            let r = f64x2_sub(x, f64x2_mul(kf, f64x2_splat(LN2_HI)));
            let r = f64x2_sub(r, f64x2_mul(kf, f64x2_splat(LN2_LO)));

            let mut p = f64x2_splat(1.0 / 6_227_020_800.0);
            p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 479_001_600.0));
            p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 39_916_800.0));
            p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 3_628_800.0));
            p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 362_880.0));
            p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 40_320.0));
            p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 5_040.0));
            p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 720.0));
            p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 120.0));
            p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 24.0));
            p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 6.0));
            p = f64x2_add(f64x2_mul(r, p), f64x2_splat(0.5));
            p = f64x2_add(f64x2_mul(r, p), one);
            p = f64x2_add(f64x2_mul(r, p), one);

            let pow2 = i64x2_shl(i64x2_add(z_rnd, i64x2_splat(1023)), 52);

            Self(v128_and(mask, f64x2_mul(p, pow2)))
        }

        #[inline(always)]
        unsafe fn hsum(self) -> f64 {
            f64x2_extract_lane::<0>(self.0) + f64x2_extract_lane::<1>(self.0)
        }
    }

    #[derive(Clone, Copy)]
    pub(crate) struct WasmF32x4(v128);

    impl SimdVec for WasmF32x4 {
        type Scalar = f32;
        const LANES: usize = 4;

        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            Self(f32x4_splat(v))
        }

        #[inline(always)]
        unsafe fn add(self, rhs: Self) -> Self {
            Self(f32x4_add(self.0, rhs.0))
        }

        #[inline(always)]
        unsafe fn sub(self, rhs: Self) -> Self {
            Self(f32x4_sub(self.0, rhs.0))
        }

        #[inline(always)]
        unsafe fn mul(self, rhs: Self) -> Self {
            Self(f32x4_mul(self.0, rhs.0))
        }

        #[inline(always)]
        unsafe fn neg(self) -> Self {
            Self(f32x4_neg(self.0))
        }

        #[inline(always)]
        unsafe fn fmadd(self, b: Self, c: Self) -> Self {
            Self(f32x4_add(f32x4_mul(self.0, b.0), c.0))
        }

        #[inline(always)]
        unsafe fn fmsub(self, b: Self, c: Self) -> Self {
            Self(f32x4_sub(f32x4_mul(self.0, b.0), c.0))
        }

        #[inline(always)]
        unsafe fn load_real(ptr: *const f32) -> Self {
            Self(unsafe { v128_load(ptr.cast::<v128>()) })
        }

        #[inline(always)]
        unsafe fn store_real(ptr: *mut MaybeUninit<f32>, v: Self) {
            unsafe { v128_store(ptr.cast::<v128>(), v.0) };
        }

        #[inline(always)]
        unsafe fn load_strided2(ptr: *const f32) -> [Self; 2] {
            unsafe {
                let a = v128_load(ptr.cast::<v128>());
                let b = v128_load(ptr.add(4).cast::<v128>());
                [
                    Self(u32x4_shuffle::<0, 2, 4, 6>(a, b)),
                    Self(u32x4_shuffle::<1, 3, 5, 7>(a, b)),
                ]
            }
        }

        #[inline(always)]
        unsafe fn load_strided3(ptr: *const f32) -> [Self; 3] {
            unsafe {
                [
                    Self::gather_real::<3>(ptr),
                    Self::gather_real::<3>(ptr.add(1)),
                    Self::gather_real::<3>(ptr.add(2)),
                ]
            }
        }

        #[inline(always)]
        unsafe fn load_strided4(ptr: *const f32) -> [Self; 4] {
            let t = unsafe {
                transpose_4x4_f32(
                    v128_load(ptr.cast::<v128>()),
                    v128_load(ptr.add(4).cast::<v128>()),
                    v128_load(ptr.add(8).cast::<v128>()),
                    v128_load(ptr.add(12).cast::<v128>()),
                )
            };

            [Self(t[0]), Self(t[1]), Self(t[2]), Self(t[3])]
        }

        #[inline(always)]
        unsafe fn load_strided8(ptr: *const f32) -> [Self; 8] {
            let lo = unsafe {
                transpose_4x4_f32(
                    v128_load(ptr.cast::<v128>()),
                    v128_load(ptr.add(8).cast::<v128>()),
                    v128_load(ptr.add(16).cast::<v128>()),
                    v128_load(ptr.add(24).cast::<v128>()),
                )
            };
            let hi = unsafe {
                transpose_4x4_f32(
                    v128_load(ptr.add(4).cast::<v128>()),
                    v128_load(ptr.add(12).cast::<v128>()),
                    v128_load(ptr.add(20).cast::<v128>()),
                    v128_load(ptr.add(28).cast::<v128>()),
                )
            };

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

        #[inline(always)]
        unsafe fn load_strided16(ptr: *const f32) -> [Self; 16] {
            let q0 = unsafe {
                transpose_4x4_f32(
                    v128_load(ptr.cast::<v128>()),
                    v128_load(ptr.add(16).cast::<v128>()),
                    v128_load(ptr.add(32).cast::<v128>()),
                    v128_load(ptr.add(48).cast::<v128>()),
                )
            };
            let q1 = unsafe {
                transpose_4x4_f32(
                    v128_load(ptr.add(4).cast::<v128>()),
                    v128_load(ptr.add(20).cast::<v128>()),
                    v128_load(ptr.add(36).cast::<v128>()),
                    v128_load(ptr.add(52).cast::<v128>()),
                )
            };
            let q2 = unsafe {
                transpose_4x4_f32(
                    v128_load(ptr.add(8).cast::<v128>()),
                    v128_load(ptr.add(24).cast::<v128>()),
                    v128_load(ptr.add(40).cast::<v128>()),
                    v128_load(ptr.add(56).cast::<v128>()),
                )
            };
            let q3 = unsafe {
                transpose_4x4_f32(
                    v128_load(ptr.add(12).cast::<v128>()),
                    v128_load(ptr.add(28).cast::<v128>()),
                    v128_load(ptr.add(44).cast::<v128>()),
                    v128_load(ptr.add(60).cast::<v128>()),
                )
            };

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

        #[inline(always)]
        unsafe fn gather_real<const STRIDE: usize>(ptr: *const f32) -> Self {
            unsafe {
                let arr = [
                    *ptr,
                    *ptr.add(STRIDE),
                    *ptr.add(2 * STRIDE),
                    *ptr.add(3 * STRIDE),
                ];
                Self(v128_load(arr.as_ptr().cast::<v128>()))
            }
        }

        #[inline(always)]
        unsafe fn store_interleaved4(dst: *mut f32, v: [Self; 4]) {
            let t = transpose_4x4_f32(v[0].0, v[1].0, v[2].0, v[3].0);
            unsafe {
                v128_store(dst.cast::<v128>(), t[0]);
                v128_store(dst.add(4).cast::<v128>(), t[1]);
                v128_store(dst.add(8).cast::<v128>(), t[2]);
                v128_store(dst.add(12).cast::<v128>(), t[3]);
            }
        }

        #[inline(always)]
        unsafe fn store_interleaved8(dst: *mut f32, v: [Self; 8]) {
            let lo = transpose_4x4_f32(v[0].0, v[1].0, v[2].0, v[3].0);
            let hi = transpose_4x4_f32(v[4].0, v[5].0, v[6].0, v[7].0);

            unsafe {
                for k in 0..4usize {
                    v128_store(dst.add(8 * k).cast::<v128>(), lo[k]);
                    v128_store(dst.add(8 * k + 4).cast::<v128>(), hi[k]);
                }
            }
        }

        #[inline(always)]
        unsafe fn load_transposed_real_block(
            base: *const f32,
            row_stride: usize,
            out: &mut [Self],
        ) {
            let t = unsafe {
                transpose_4x4_f32(
                    v128_load(base.cast::<v128>()),
                    v128_load(base.add(row_stride).cast::<v128>()),
                    v128_load(base.add(2 * row_stride).cast::<v128>()),
                    v128_load(base.add(3 * row_stride).cast::<v128>()),
                )
            };
            out[0] = Self(t[0]);
            out[1] = Self(t[1]);
            out[2] = Self(t[2]);
            out[3] = Self(t[3]);
        }

        #[inline(always)]
        unsafe fn load_complex(ptr: *const Complex<f32>) -> (Self, Self) {
            unsafe {
                let a = v128_load(ptr.cast::<v128>());
                let b = v128_load(ptr.add(2).cast::<v128>());
                (
                    Self(u32x4_shuffle::<0, 2, 4, 6>(a, b)),
                    Self(u32x4_shuffle::<1, 3, 5, 7>(a, b)),
                )
            }
        }

        #[inline(always)]
        unsafe fn store_complex(ptr: *mut MaybeUninit<Complex<f32>>, re: Self, im: Self) {
            unsafe {
                let a = u32x4_shuffle::<0, 4, 1, 5>(re.0, im.0);
                let b = u32x4_shuffle::<2, 6, 3, 7>(re.0, im.0);
                v128_store(ptr.cast::<v128>(), a);
                v128_store(ptr.add(2).cast::<v128>(), b);
            }
        }

        #[inline(always)]
        unsafe fn load_complex_rev(ptr: *const Complex<f32>) -> (Self, Self) {
            let (re, im) = unsafe { Self::load_complex(ptr) };
            (
                Self(u32x4_shuffle::<3, 2, 1, 0>(re.0, re.0)),
                Self(u32x4_shuffle::<3, 2, 1, 0>(im.0, im.0)),
            )
        }

        #[inline(always)]
        unsafe fn store_complex_rev(ptr: *mut MaybeUninit<Complex<f32>>, re: Self, im: Self) {
            let r = Self(u32x4_shuffle::<3, 2, 1, 0>(re.0, re.0));
            let i = Self(u32x4_shuffle::<3, 2, 1, 0>(im.0, im.0));
            unsafe { Self::store_complex(ptr, r, i) };
        }

        #[inline(always)]
        unsafe fn gather_complex<const STRIDE: usize>(ptr: *const Complex<f32>) -> (Self, Self) {
            let mut re = [0.0_f32; 4];
            let mut im = [0.0_f32; 4];

            for k in 0..4 {
                let z = unsafe { *ptr.add(k * STRIDE) };
                re[k] = z.re;
                im[k] = z.im;
            }

            unsafe {
                (
                    Self(v128_load(re.as_ptr().cast::<v128>())),
                    Self(v128_load(im.as_ptr().cast::<v128>())),
                )
            }
        }

        #[inline(always)]
        unsafe fn es_kernel_vec(z: Self, beta: Self) -> Self {
            const INV_LN2: f32 = core::f32::consts::LOG2_E;
            const LN2_HI: f32 = 45_426.0 / 65_536.0;
            const LN2_LO: f32 = 1.428_606_8e-6;
            const SHIFT: f32 = 12_582_912.0;

            let zero = f32x4_splat(0.0);
            let one = f32x4_splat(1.0);
            let omz2 = f32x4_sub(one, f32x4_mul(z.0, z.0));
            let in_support = f32x4_gt(omz2, zero);
            let safe_omz2 = v128_and(in_support, omz2);

            let x_raw = f32x4_mul(beta.0, f32x4_sub(f32x4_sqrt(safe_omz2), one));
            let min_x = f32x4_splat(-87.0);
            let non_underflow = f32x4_gt(x_raw, min_x);
            let mask = v128_and(in_support, non_underflow);
            let x = f32x4_max(x_raw, min_x);

            let shift = f32x4_splat(SHIFT);
            let z_rnd = f32x4_add(f32x4_mul(x, f32x4_splat(INV_LN2)), shift);
            let kf = f32x4_sub(z_rnd, shift);
            let r = f32x4_sub(x, f32x4_mul(kf, f32x4_splat(LN2_HI)));
            let r = f32x4_sub(r, f32x4_mul(kf, f32x4_splat(LN2_LO)));

            let mut p = f32x4_splat(1.0 / 5_040.0);
            p = f32x4_add(f32x4_mul(r, p), f32x4_splat(1.0 / 720.0));
            p = f32x4_add(f32x4_mul(r, p), f32x4_splat(1.0 / 120.0));
            p = f32x4_add(f32x4_mul(r, p), f32x4_splat(1.0 / 24.0));
            p = f32x4_add(f32x4_mul(r, p), f32x4_splat(1.0 / 6.0));
            p = f32x4_add(f32x4_mul(r, p), f32x4_splat(0.5));
            p = f32x4_add(f32x4_mul(r, p), one);
            p = f32x4_add(f32x4_mul(r, p), one);

            let pow2 = i32x4_shl(i32x4_add(z_rnd, i32x4_splat(127)), 23);

            Self(v128_and(mask, f32x4_mul(p, pow2)))
        }

        #[inline(always)]
        unsafe fn hsum(self) -> f32 {
            (f32x4_extract_lane::<0>(self.0) + f32x4_extract_lane::<1>(self.0))
                + (f32x4_extract_lane::<2>(self.0) + f32x4_extract_lane::<3>(self.0))
        }
    }
}

// ============================================================================
// Macro-Instantiated Stockham + RFFT + Pointwise Kernels
// ============================================================================
// Instantiating per backend lets `#[target_feature(enable = "avx2,fma")]` sit
// directly on every x86_64 kernel entrypoint so LLVM inlines all intrinsics.

macro_rules! define_simd_backend {
    ($mod_name:ident, $vec:ident, $scalar:ty $(, #[target_feature(enable = $feat:literal)])?) => {
        #[cfg_attr(target_arch = "x86_64", allow(dead_code))]
        mod $mod_name {
            use core::mem::MaybeUninit;

            use broomstick_complex::Complex;
            use broomstick_core::{Float, One, Zero};

            use super::{
                SimdVec, cmul_dir, portable, radix7_butterfly, radix8_butterfly, radix16_butterfly,
            };
            use super::$vec as V;

            type S = $scalar;

            #[inline]
            $(#[target_feature(enable = $feat)])?
            unsafe fn cmul_v(ar: V, ai: V, br: V, bi: V, inverse: bool) -> (V, V) {
                unsafe {
                    if inverse {
                        // a * conj(b) = (ar*br + ai*bi) + i*(ai*br - ar*bi)
                        let re = ar.fmadd(br, ai.mul(bi));
                        let im = ai.fmsub(br, ar.mul(bi));
                        (re, im)
                    } else {
                        // a * b = (ar*br - ai*bi) + i*(ar*bi + ai*br)
                        let re = ar.fmsub(br, ai.mul(bi));
                        let im = ar.fmadd(bi, ai.mul(br));
                        (re, im)
                    }
                }
            }

            #[inline]
            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn bfly4_v(
                v0r: V, v0i: V, v1r: V, v1i: V, v2r: V, v2i: V, v3r: V, v3i: V, inverse: bool,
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

                    if inverse {
                        [
                            (t0r.add(t2r), t0i.add(t2i)),
                            (t1r.sub(t3i), t1i.add(t3r)),
                            (t0r.sub(t2r), t0i.sub(t2i)),
                            (t1r.add(t3i), t1i.sub(t3r)),
                        ]
                    } else {
                        [
                            (t0r.add(t2r), t0i.add(t2i)),
                            (t1r.add(t3i), t1i.sub(t3r)),
                            (t0r.sub(t2r), t0i.sub(t2i)),
                            (t1r.sub(t3i), t1i.add(t3r)),
                        ]
                    }
                }
            }

            #[inline]
            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn bfly3_v(
                v0r: V, v0i: V, v1r: V, v1i: V, v2r: V, v2i: V, neg_half: V, s: V, neg_s: V,
            ) -> [(V, V); 3] {
                unsafe {
                    let t1r = v1r.add(v2r);
                    let t1i = v1i.add(v2i);
                    let t2r = v1r.sub(v2r);
                    let t2i = v1i.sub(v2i);

                    let m1r = neg_half.fmadd(t1r, v0r);
                    let m1i = neg_half.fmadd(t1i, v0i);
                    let m2r = neg_s.mul(t2i);
                    let m2i = s.mul(t2r);

                    [
                        (v0r.add(t1r), v0i.add(t1i)),
                        (m1r.add(m2r), m1i.add(m2i)),
                        (m1r.sub(m2r), m1i.sub(m2i)),
                    ]
                }
            }

            #[inline]
            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn bfly5_v(
                v: [(V, V); 5], c1: V, c2: V, s1: V, s2: V, neg_s1: V,
            ) -> [(V, V); 5] {
                unsafe {
                    let t1r = v[1].0.add(v[4].0);
                    let t1i = v[1].1.add(v[4].1);
                    let t2r = v[2].0.add(v[3].0);
                    let t2i = v[2].1.add(v[3].1);
                    let t3r = v[1].0.sub(v[4].0);
                    let t3i = v[1].1.sub(v[4].1);
                    let t4r = v[2].0.sub(v[3].0);
                    let t4i = v[2].1.sub(v[3].1);

                    let r1r = c2.fmadd(t2r, c1.fmadd(t1r, v[0].0));
                    let r1i = c2.fmadd(t2i, c1.fmadd(t1i, v[0].1));
                    let r2r = c1.fmadd(t2r, c2.fmadd(t1r, v[0].0));
                    let r2i = c1.fmadd(t2i, c2.fmadd(t1i, v[0].1));

                    let u1r = s2.fmadd(t4r, s1.mul(t3r));
                    let u1i = s2.fmadd(t4i, s1.mul(t3i));

                    let u2r = neg_s1.fmadd(t4r, s2.mul(t3r));
                    let u2i = neg_s1.fmadd(t4i, s2.mul(t3i));

                    [
                        (v[0].0.add(t1r.add(t2r)), v[0].1.add(t1i.add(t2i))),
                        (r1r.sub(u1i), r1i.add(u1r)),
                        (r2r.sub(u2i), r2i.add(u2r)),
                        (r2r.add(u2i), r2i.sub(u2r)),
                        (r1r.add(u1i), r1i.sub(u1r)),
                    ]
                }
            }

            #[inline]
            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn bfly7_v(
                v: [(V, V); 7],
                c1: V, c2: V, c3: V, s1: V, s2: V, s3: V, neg_s1: V, neg_s3: V,
            ) -> [(V, V); 7] {
                unsafe {
                    let t1r = v[1].0.add(v[6].0);
                    let t1i = v[1].1.add(v[6].1);
                    let t2r = v[2].0.add(v[5].0);
                    let t2i = v[2].1.add(v[5].1);
                    let t3r = v[3].0.add(v[4].0);
                    let t3i = v[3].1.add(v[4].1);

                    let d1r = v[1].0.sub(v[6].0);
                    let d1i = v[1].1.sub(v[6].1);
                    let d2r = v[2].0.sub(v[5].0);
                    let d2i = v[2].1.sub(v[5].1);
                    let d3r = v[3].0.sub(v[4].0);
                    let d3i = v[3].1.sub(v[4].1);

                    let r1r = c3.fmadd(t3r, c2.fmadd(t2r, c1.fmadd(t1r, v[0].0)));
                    let r1i = c3.fmadd(t3i, c2.fmadd(t2i, c1.fmadd(t1i, v[0].1)));
                    let r2r = c1.fmadd(t3r, c3.fmadd(t2r, c2.fmadd(t1r, v[0].0)));
                    let r2i = c1.fmadd(t3i, c3.fmadd(t2i, c2.fmadd(t1i, v[0].1)));
                    let r3r = c2.fmadd(t3r, c1.fmadd(t2r, c3.fmadd(t1r, v[0].0)));
                    let r3i = c2.fmadd(t3i, c1.fmadd(t2i, c3.fmadd(t1i, v[0].1)));

                    let u1r = s3.fmadd(d3r, s2.fmadd(d2r, s1.mul(d1r)));
                    let u1i = s3.fmadd(d3i, s2.fmadd(d2i, s1.mul(d1i)));
                    let u2r = neg_s1.fmadd(d3r, neg_s3.fmadd(d2r, s2.mul(d1r)));
                    let u2i = neg_s1.fmadd(d3i, neg_s3.fmadd(d2i, s2.mul(d1i)));
                    let u3r = s2.fmadd(d3r, neg_s1.fmadd(d2r, s3.mul(d1r)));
                    let u3i = s2.fmadd(d3i, neg_s1.fmadd(d2i, s3.mul(d1i)));

                    [
                        (
                            v[0].0.add(t1r.add(t2r).add(t3r)),
                            v[0].1.add(t1i.add(t2i).add(t3i)),
                        ),
                        (r1r.sub(u1i), r1i.add(u1r)),
                        (r2r.sub(u2i), r2i.add(u2r)),
                        (r3r.sub(u3i), r3i.add(u3r)),
                        (r3r.add(u3i), r3i.sub(u3r)),
                        (r2r.add(u2i), r2i.sub(u2r)),
                        (r1r.add(u1i), r1i.sub(u1r)),
                    ]
                }
            }

            #[inline]
            $(#[target_feature(enable = $feat)])?
            unsafe fn bfly8_v(v: [(V, V); 8], c: V, neg_c: V, inverse: bool) -> [(V, V); 8] {
                unsafe {
                    let e = bfly4_v(
                        v[0].0, v[0].1, v[2].0, v[2].1, v[4].0, v[4].1, v[6].0, v[6].1, inverse,
                    );
                    let o = bfly4_v(
                        v[1].0, v[1].1, v[3].0, v[3].1, v[5].0, v[5].1, v[7].0, v[7].1, inverse,
                    );

                    if inverse {
                        let u1 = (c.mul(o[1].0.sub(o[1].1)), c.mul(o[1].1.add(o[1].0)));
                        let u3 = (neg_c.mul(o[3].0.add(o[3].1)), c.mul(o[3].0.sub(o[3].1)));
                        [
                            (e[0].0.add(o[0].0), e[0].1.add(o[0].1)),
                            (e[1].0.add(u1.0), e[1].1.add(u1.1)),
                            (e[2].0.sub(o[2].1), e[2].1.add(o[2].0)),
                            (e[3].0.add(u3.0), e[3].1.add(u3.1)),
                            (e[0].0.sub(o[0].0), e[0].1.sub(o[0].1)),
                            (e[1].0.sub(u1.0), e[1].1.sub(u1.1)),
                            (e[2].0.add(o[2].1), e[2].1.sub(o[2].0)),
                            (e[3].0.sub(u3.0), e[3].1.sub(u3.1)),
                        ]
                    } else {
                        let u1 = (c.mul(o[1].0.add(o[1].1)), c.mul(o[1].1.sub(o[1].0)));
                        let u3 = (c.mul(o[3].1.sub(o[3].0)), neg_c.mul(o[3].0.add(o[3].1)));
                        [
                            (e[0].0.add(o[0].0), e[0].1.add(o[0].1)),
                            (e[1].0.add(u1.0), e[1].1.add(u1.1)),
                            (e[2].0.add(o[2].1), e[2].1.sub(o[2].0)),
                            (e[3].0.add(u3.0), e[3].1.add(u3.1)),
                            (e[0].0.sub(o[0].0), e[0].1.sub(o[0].1)),
                            (e[1].0.sub(u1.0), e[1].1.sub(u1.1)),
                            (e[2].0.sub(o[2].1), e[2].1.add(o[2].0)),
                            (e[3].0.sub(u3.0), e[3].1.sub(u3.1)),
                        ]
                    }
                }
            }

            #[inline]
            $(#[target_feature(enable = $feat)])?
            unsafe fn bfly16_v(v: [(V, V); 16], inverse: bool) -> [(V, V); 16] {
                unsafe {
                    let c8 = V::splat(S::from_f64(0.923_879_532_511_286_7));
                    let s8 = V::splat(S::from_f64(0.382_683_432_365_089_8));
                    let sq = V::splat(S::from_f64(core::f64::consts::FRAC_1_SQRT_2));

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
                        c0[0].0, c0[0].1, c1[0].0, c1[0].1, c2[0].0, c2[0].1, c3[0].0, c3[0].1,
                        inverse,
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
                        r0[0], r1[0], r2[0], r3[0], r0[1], r1[1], r2[1], r3[1], r0[2], r1[2],
                        r2[2], r3[2], r0[3], r1[3], r2[3], r3[3],
                    ]
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn stage_radix2(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 2 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= m);

                let l = V::LANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                unsafe {
                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let (ar, ai) = V::load_complex(sp.add(p));
                            let (br, bi) = V::load_complex(sp.add(q + p));

                            V::store_complex(dp.add(p), ar.add(br), ai.add(bi));
                            V::store_complex(dp.add(q + p), ar.sub(br), ai.sub(bi));
                            p += l;
                        }

                        while p < q {
                            let a = src[p];
                            let b = src[q + p];
                            dst[p].write(a + b);
                            dst[q + p].write(a - b);
                            p += 1;
                        }

                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let (ar, ai) = V::gather_complex::<2>(sp.add(2 * j));
                            let (br, bi) = V::gather_complex::<2>(sp.add(2 * j + 1));
                            let (wr, wi) = V::load_complex(tp.add(j));

                            let (tr, ti) = cmul_v(br, bi, wr, wi, inverse);

                            V::store_complex(dp.add(j), ar.add(tr), ai.add(ti));
                            V::store_complex(dp.add(m + j), ar.sub(tr), ai.sub(ti));
                            j += l;
                        }

                        while j < m {
                            let a = src[2 * j];
                            let b = cmul_dir(src[2 * j + 1], twiddles[j], inverse);
                            dst[j].write(a + b);
                            dst[m + j].write(a - b);
                            j += 1;
                        }

                        return;
                    }

                    let qm = m * q;
                    let stride = 2 * q;

                    for (j, &w) in twiddles.iter().enumerate().take(m) {
                        let wr = V::splat(w.re);
                        let wi = V::splat(w.im);
                        let sb = j * stride;
                        let d0 = j * q;
                        let d1 = qm + d0;

                        let mut p = 0;
                        while p + l <= q {
                            let (ar, ai) = V::load_complex(sp.add(sb + p));
                            let (br, bi) = V::load_complex(sp.add(sb + q + p));

                            let (tr, ti) = cmul_v(br, bi, wr, wi, inverse);

                            V::store_complex(dp.add(d0 + p), ar.add(tr), ai.add(ti));
                            V::store_complex(dp.add(d1 + p), ar.sub(tr), ai.sub(ti));
                            p += l;
                        }

                        while p < q {
                            let a = src[sb + p];
                            let b = cmul_dir(src[sb + q + p], w, inverse);
                            dst[d0 + p].write(a + b);
                            dst[d1 + p].write(a - b);
                            p += 1;
                        }
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn stage_radix3(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 3 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 2 * m);

                let l = V::LANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                let neg_half_s = S::from_f64(-0.5);
                let sqrt3_2 = S::from_f64(0.866_025_403_784_438_6);
                let s_sc = if inverse { sqrt3_2 } else { -sqrt3_2 };

                unsafe {
                    let neg_half = V::splat(neg_half_s);
                    let sv = V::splat(s_sc);
                    let neg_sv = V::splat(-s_sc);

                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let (v0r, v0i) = V::load_complex(sp.add(p));
                            let (v1r, v1i) = V::load_complex(sp.add(q + p));
                            let (v2r, v2i) = V::load_complex(sp.add(2 * q + p));

                            let y = bfly3_v(v0r, v0i, v1r, v1i, v2r, v2i, neg_half, sv, neg_sv);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * q + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let v0 = src[p];
                            let v1 = src[q + p];
                            let v2 = src[2 * q + p];

                            let t1 = v1 + v2;
                            let t2 = v1 - v2;
                            let m1 = Complex::new(
                                neg_half_s.mul_add(t1.re, v0.re),
                                neg_half_s.mul_add(t1.im, v0.im),
                            );
                            let m2 = Complex::new((-s_sc) * t2.im, s_sc * t2.re);

                            dst[p].write(v0 + t1);
                            dst[q + p].write(m1 + m2);
                            dst[2 * q + p].write(m1 - m2);
                            p += 1;
                        }

                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let (v0r, v0i) = V::gather_complex::<3>(sp.add(3 * j));
                            let (x1r, x1i) = V::gather_complex::<3>(sp.add(3 * j + 1));
                            let (x2r, x2i) = V::gather_complex::<3>(sp.add(3 * j + 2));
                            let (w1r, w1i) = V::load_complex(tp.add(j));
                            let (w2r, w2i) = V::load_complex(tp.add(m + j));

                            let (v1r, v1i) = cmul_v(x1r, x1i, w1r, w1i, inverse);
                            let (v2r, v2i) = cmul_v(x2r, x2i, w2r, w2i, inverse);
                            let y = bfly3_v(v0r, v0i, v1r, v1i, v2r, v2i, neg_half, sv, neg_sv);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * m + j), yr, yi);
                            }
                            j += l;
                        }

                        while j < m {
                            let v0 = src[3 * j];
                            let v1 = cmul_dir(src[3 * j + 1], twiddles[j], inverse);
                            let v2 = cmul_dir(src[3 * j + 2], twiddles[m + j], inverse);

                            let t1 = v1 + v2;
                            let t2 = v1 - v2;
                            let m1 = Complex::new(
                                neg_half_s.mul_add(t1.re, v0.re),
                                neg_half_s.mul_add(t1.im, v0.im),
                            );
                            let m2 = Complex::new((-s_sc) * t2.im, s_sc * t2.re);

                            dst[j].write(v0 + t1);
                            dst[m + j].write(m1 + m2);
                            dst[2 * m + j].write(m1 - m2);
                            j += 1;
                        }

                        return;
                    }

                    let qm = m * q;
                    let stride = 3 * q;

                    for j in 0..m {
                        let w1 = twiddles[2 * j];
                        let w2 = twiddles[2 * j + 1];
                        let (w1r, w1i) = (V::splat(w1.re), V::splat(w1.im));
                        let (w2r, w2i) = (V::splat(w2.re), V::splat(w2.im));

                        let sb = j * stride;
                        let d0 = j * q;
                        let mut p = 0;

                        while p + l <= q {
                            let (v0r, v0i) = V::load_complex(sp.add(sb + p));
                            let (x1r, x1i) = V::load_complex(sp.add(sb + q + p));
                            let (x2r, x2i) = V::load_complex(sp.add(sb + 2 * q + p));

                            let (v1r, v1i) = cmul_v(x1r, x1i, w1r, w1i, inverse);
                            let (v2r, v2i) = cmul_v(x2r, x2i, w2r, w2i, inverse);
                            let y = bfly3_v(v0r, v0i, v1r, v1i, v2r, v2i, neg_half, sv, neg_sv);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * qm + d0 + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let v0 = src[sb + p];
                            let v1 = cmul_dir(src[sb + q + p], w1, inverse);
                            let v2 = cmul_dir(src[sb + 2 * q + p], w2, inverse);

                            let t1 = v1 + v2;
                            let t2 = v1 - v2;
                            let m1 = Complex::new(
                                neg_half_s.mul_add(t1.re, v0.re),
                                neg_half_s.mul_add(t1.im, v0.im),
                            );
                            let m2 = Complex::new((-s_sc) * t2.im, s_sc * t2.re);

                            dst[d0 + p].write(v0 + t1);
                            dst[qm + d0 + p].write(m1 + m2);
                            dst[2 * qm + d0 + p].write(m1 - m2);
                            p += 1;
                        }
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn stage_radix4(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 4 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 3 * m);

                let l = V::LANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                unsafe {
                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let (v0r, v0i) = V::load_complex(sp.add(p));
                            let (v1r, v1i) = V::load_complex(sp.add(q + p));
                            let (v2r, v2i) = V::load_complex(sp.add(2 * q + p));
                            let (v3r, v3i) = V::load_complex(sp.add(3 * q + p));

                            let y = bfly4_v(v0r, v0i, v1r, v1i, v2r, v2i, v3r, v3i, inverse);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * q + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let (v0, v1, v2, v3) = (src[p], src[q + p], src[2 * q + p], src[3 * q + p]);
                            let (t0, t1, t2, t3) = (v0 + v2, v0 - v2, v1 + v3, v1 - v3);
                            let rot = if inverse {
                                Complex::new(-t3.im, t3.re)
                            } else {
                                Complex::new(t3.im, -t3.re)
                            };

                            dst[p].write(t0 + t2);
                            dst[q + p].write(t1 + rot);
                            dst[2 * q + p].write(t0 - t2);
                            dst[3 * q + p].write(t1 - rot);
                            p += 1;
                        }

                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let (v0r, v0i) = V::gather_complex::<4>(sp.add(4 * j));
                            let (x1r, x1i) = V::gather_complex::<4>(sp.add(4 * j + 1));
                            let (x2r, x2i) = V::gather_complex::<4>(sp.add(4 * j + 2));
                            let (x3r, x3i) = V::gather_complex::<4>(sp.add(4 * j + 3));

                            let (w1r, w1i) = V::load_complex(tp.add(j));
                            let (w2r, w2i) = V::load_complex(tp.add(m + j));
                            let (w3r, w3i) = V::load_complex(tp.add(2 * m + j));

                            let (v1r, v1i) = cmul_v(x1r, x1i, w1r, w1i, inverse);
                            let (v2r, v2i) = cmul_v(x2r, x2i, w2r, w2i, inverse);
                            let (v3r, v3i) = cmul_v(x3r, x3i, w3r, w3i, inverse);

                            let y = bfly4_v(v0r, v0i, v1r, v1i, v2r, v2i, v3r, v3i, inverse);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * m + j), yr, yi);
                            }
                            j += l;
                        }

                        while j < m {
                            let b = 4 * j;
                            let v0 = src[b];
                            let v1 = cmul_dir(src[b + 1], twiddles[j], inverse);
                            let v2 = cmul_dir(src[b + 2], twiddles[m + j], inverse);
                            let v3 = cmul_dir(src[b + 3], twiddles[2 * m + j], inverse);

                            let (t0, t1, t2, t3) = (v0 + v2, v0 - v2, v1 + v3, v1 - v3);
                            let rot = if inverse {
                                Complex::new(-t3.im, t3.re)
                            } else {
                                Complex::new(t3.im, -t3.re)
                            };

                            dst[j].write(t0 + t2);
                            dst[m + j].write(t1 + rot);
                            dst[2 * m + j].write(t0 - t2);
                            dst[3 * m + j].write(t1 - rot);
                            j += 1;
                        }

                        return;
                    }

                    let qm = m * q;
                    let stride = 4 * q;

                    for j in 0..m {
                        let (w1, w2, w3) = (twiddles[3 * j], twiddles[3 * j + 1], twiddles[3 * j + 2]);
                        let (w1r, w1i) = (V::splat(w1.re), V::splat(w1.im));
                        let (w2r, w2i) = (V::splat(w2.re), V::splat(w2.im));
                        let (w3r, w3i) = (V::splat(w3.re), V::splat(w3.im));

                        let sb = j * stride;
                        let d0 = j * q;
                        let mut p = 0;

                        while p + l <= q {
                            let (v0r, v0i) = V::load_complex(sp.add(sb + p));
                            let (x1r, x1i) = V::load_complex(sp.add(sb + q + p));
                            let (x2r, x2i) = V::load_complex(sp.add(sb + 2 * q + p));
                            let (x3r, x3i) = V::load_complex(sp.add(sb + 3 * q + p));

                            let (v1r, v1i) = cmul_v(x1r, x1i, w1r, w1i, inverse);
                            let (v2r, v2i) = cmul_v(x2r, x2i, w2r, w2i, inverse);
                            let (v3r, v3i) = cmul_v(x3r, x3i, w3r, w3i, inverse);

                            let y = bfly4_v(v0r, v0i, v1r, v1i, v2r, v2i, v3r, v3i, inverse);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * qm + d0 + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let v0 = src[sb + p];
                            let v1 = cmul_dir(src[sb + q + p], w1, inverse);
                            let v2 = cmul_dir(src[sb + 2 * q + p], w2, inverse);
                            let v3 = cmul_dir(src[sb + 3 * q + p], w3, inverse);

                            let (t0, t1, t2, t3) = (v0 + v2, v0 - v2, v1 + v3, v1 - v3);
                            let rot = if inverse {
                                Complex::new(-t3.im, t3.re)
                            } else {
                                Complex::new(t3.im, -t3.re)
                            };

                            dst[d0 + p].write(t0 + t2);
                            dst[qm + d0 + p].write(t1 + rot);
                            dst[2 * qm + d0 + p].write(t0 - t2);
                            dst[3 * qm + d0 + p].write(t1 - rot);
                            p += 1;
                        }
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn stage_radix5(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 5 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 4 * m);

                let l = V::LANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                let c1_s = S::from_f64(0.309_016_994_374_947_45);
                let c2_s = S::from_f64(-0.809_016_994_374_947_5);
                let s1_abs = S::from_f64(0.951_056_516_295_153_5);
                let s2_abs = S::from_f64(0.587_785_252_292_473_1);
                let (s1_s, s2_s) = if inverse { (s1_abs, s2_abs) } else { (-s1_abs, -s2_abs) };

                unsafe {
                    let (c1, c2, s1, s2, neg_s1) = (
                        V::splat(c1_s),
                        V::splat(c2_s),
                        V::splat(s1_s),
                        V::splat(s2_s),
                        V::splat(-s1_s),
                    );

                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let v = [
                                V::load_complex(sp.add(p)),
                                V::load_complex(sp.add(q + p)),
                                V::load_complex(sp.add(2 * q + p)),
                                V::load_complex(sp.add(3 * q + p)),
                                V::load_complex(sp.add(4 * q + p)),
                            ];

                            let y = bfly5_v(v, c1, c2, s1, s2, neg_s1);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * q + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let y = portable::radix5_butterfly(
                                src[p], src[q + p], src[2 * q + p], src[3 * q + p], src[4 * q + p],
                                c1_s, c2_s, s1_s, s2_s,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * q + p].write(yt);
                            }
                            p += 1;
                        }

                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let v0 = V::gather_complex::<5>(sp.add(5 * j));
                            let mut v = [v0; 5];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let (xr, xi) = V::gather_complex::<5>(sp.add(5 * j + t));
                                let (wr, wi) = V::load_complex(tp.add((t - 1) * m + j));
                                *slot = cmul_v(xr, xi, wr, wi, inverse);
                            }

                            let y = bfly5_v(v, c1, c2, s1, s2, neg_s1);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * m + j), yr, yi);
                            }
                            j += l;
                        }

                        while j < m {
                            let b = 5 * j;
                            let y = portable::radix5_butterfly(
                                src[b],
                                cmul_dir(src[b + 1], twiddles[j], inverse),
                                cmul_dir(src[b + 2], twiddles[m + j], inverse),
                                cmul_dir(src[b + 3], twiddles[2 * m + j], inverse),
                                cmul_dir(src[b + 4], twiddles[3 * m + j], inverse),
                                c1_s, c2_s, s1_s, s2_s,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * m + j].write(yt);
                            }
                            j += 1;
                        }

                        return;
                    }

                    let qm = m * q;
                    let stride = 5 * q;

                    for j in 0..m {
                        let tb = 4 * j;
                        let ws = [twiddles[tb], twiddles[tb + 1], twiddles[tb + 2], twiddles[tb + 3]];
                        let wv = [
                            (V::splat(ws[0].re), V::splat(ws[0].im)),
                            (V::splat(ws[1].re), V::splat(ws[1].im)),
                            (V::splat(ws[2].re), V::splat(ws[2].im)),
                            (V::splat(ws[3].re), V::splat(ws[3].im)),
                        ];

                        let sb = j * stride;
                        let d0 = j * q;
                        let mut p = 0;

                        while p + l <= q {
                            let v0 = V::load_complex(sp.add(sb + p));
                            let mut v = [v0; 5];
                            for t in 1..5 {
                                let (xr, xi) = V::load_complex(sp.add(sb + t * q + p));
                                v[t] = cmul_v(xr, xi, wv[t - 1].0, wv[t - 1].1, inverse);
                            }

                            let y = bfly5_v(v, c1, c2, s1, s2, neg_s1);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * qm + d0 + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let y = portable::radix5_butterfly(
                                src[sb + p],
                                cmul_dir(src[sb + q + p], ws[0], inverse),
                                cmul_dir(src[sb + 2 * q + p], ws[1], inverse),
                                cmul_dir(src[sb + 3 * q + p], ws[2], inverse),
                                cmul_dir(src[sb + 4 * q + p], ws[3], inverse),
                                c1_s, c2_s, s1_s, s2_s,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * qm + d0 + p].write(yt);
                            }
                            p += 1;
                        }
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn stage_radix7(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 7 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 6 * m);

                let l = V::LANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                let c1_s = S::from_f64(6.234_898_018_587_336e-1);
                let c2_s = S::from_f64(-2.225_209_339_563_143_4e-1);
                let c3_s = S::from_f64(-9.009_688_679_024_19e-1);
                let s1_abs = S::from_f64(7.818_314_824_680_298e-1);
                let s2_abs = S::from_f64(9.749_279_121_818_236e-1);
                let s3_abs = S::from_f64(4.338_837_391_175_582_3e-1);
                let (s1_s, s2_s, s3_s) = if inverse {
                    (s1_abs, s2_abs, s3_abs)
                } else {
                    (-s1_abs, -s2_abs, -s3_abs)
                };

                unsafe {
                    let (c1, c2, c3) = (V::splat(c1_s), V::splat(c2_s), V::splat(c3_s));
                    let (s1, s2, s3) = (V::splat(s1_s), V::splat(s2_s), V::splat(s3_s));
                    let (neg_s1, neg_s3) = (V::splat(-s1_s), V::splat(-s3_s));

                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let v0 = V::load_complex(sp.add(p));
                            let mut v = [v0; 7];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                *slot = V::load_complex(sp.add(t * q + p));
                            }

                            let y = bfly7_v(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * q + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let y = radix7_butterfly(
                                src[p], src[q + p], src[2 * q + p], src[3 * q + p],
                                src[4 * q + p], src[5 * q + p], src[6 * q + p],
                                c1_s, c2_s, c3_s, s1_s, s2_s, s3_s,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * q + p].write(yt);
                            }
                            p += 1;
                        }

                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let v0 = V::gather_complex::<7>(sp.add(7 * j));
                            let mut v = [v0; 7];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let (xr, xi) = V::gather_complex::<7>(sp.add(7 * j + t));
                                let (wr, wi) = V::load_complex(tp.add((t - 1) * m + j));
                                *slot = cmul_v(xr, xi, wr, wi, inverse);
                            }

                            let y = bfly7_v(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * m + j), yr, yi);
                            }
                            j += l;
                        }

                        while j < m {
                            let b = 7 * j;
                            let y = radix7_butterfly(
                                src[b],
                                cmul_dir(src[b + 1], twiddles[j], inverse),
                                cmul_dir(src[b + 2], twiddles[m + j], inverse),
                                cmul_dir(src[b + 3], twiddles[2 * m + j], inverse),
                                cmul_dir(src[b + 4], twiddles[3 * m + j], inverse),
                                cmul_dir(src[b + 5], twiddles[4 * m + j], inverse),
                                cmul_dir(src[b + 6], twiddles[5 * m + j], inverse),
                                c1_s, c2_s, c3_s, s1_s, s2_s, s3_s,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * m + j].write(yt);
                            }
                            j += 1;
                        }

                        return;
                    }

                    let qm = m * q;
                    let stride = 7 * q;

                    for j in 0..m {
                        let tb = 6 * j;
                        let ws = [
                            twiddles[tb], twiddles[tb + 1], twiddles[tb + 2],
                            twiddles[tb + 3], twiddles[tb + 4], twiddles[tb + 5],
                        ];
                        let wv = [
                            (V::splat(ws[0].re), V::splat(ws[0].im)),
                            (V::splat(ws[1].re), V::splat(ws[1].im)),
                            (V::splat(ws[2].re), V::splat(ws[2].im)),
                            (V::splat(ws[3].re), V::splat(ws[3].im)),
                            (V::splat(ws[4].re), V::splat(ws[4].im)),
                            (V::splat(ws[5].re), V::splat(ws[5].im)),
                        ];

                        let sb = j * stride;
                        let d0 = j * q;
                        let mut p = 0;

                        while p + l <= q {
                            let v0 = V::load_complex(sp.add(sb + p));
                            let mut v = [v0; 7];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let (xr, xi) = V::load_complex(sp.add(sb + t * q + p));
                                *slot = cmul_v(xr, xi, wv[t - 1].0, wv[t - 1].1, inverse);
                            }

                            let y = bfly7_v(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * qm + d0 + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let y = radix7_butterfly(
                                src[sb + p],
                                cmul_dir(src[sb + q + p], ws[0], inverse),
                                cmul_dir(src[sb + 2 * q + p], ws[1], inverse),
                                cmul_dir(src[sb + 3 * q + p], ws[2], inverse),
                                cmul_dir(src[sb + 4 * q + p], ws[3], inverse),
                                cmul_dir(src[sb + 5 * q + p], ws[4], inverse),
                                cmul_dir(src[sb + 6 * q + p], ws[5], inverse),
                                c1_s, c2_s, c3_s, s1_s, s2_s, s3_s,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * qm + d0 + p].write(yt);
                            }
                            p += 1;
                        }
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn stage_radix8(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 8 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 7 * m);

                let l = V::LANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                let c_s = S::from_f64(core::f64::consts::FRAC_1_SQRT_2);
                let neg_c_s = -c_s;

                unsafe {
                    let (cv, neg_cv) = (V::splat(c_s), V::splat(neg_c_s));

                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let v0 = V::load_complex(sp.add(p));
                            let mut v = [v0; 8];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                *slot = V::load_complex(sp.add(t * q + p));
                            }

                            let y = bfly8_v(v, cv, neg_cv, inverse);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * q + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let y = radix8_butterfly(
                                src[p], src[q + p], src[2 * q + p], src[3 * q + p],
                                src[4 * q + p], src[5 * q + p], src[6 * q + p], src[7 * q + p],
                                c_s, neg_c_s, inverse,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * q + p].write(yt);
                            }
                            p += 1;
                        }

                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let v0 = V::gather_complex::<8>(sp.add(8 * j));
                            let mut v = [v0; 8];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let (xr, xi) = V::gather_complex::<8>(sp.add(8 * j + t));
                                let (wr, wi) = V::load_complex(tp.add((t - 1) * m + j));
                                *slot = cmul_v(xr, xi, wr, wi, inverse);
                            }

                            let y = bfly8_v(v, cv, neg_cv, inverse);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * m + j), yr, yi);
                            }
                            j += l;
                        }

                        while j < m {
                            let b = 8 * j;
                            let y = radix8_butterfly(
                                src[b],
                                cmul_dir(src[b + 1], twiddles[j], inverse),
                                cmul_dir(src[b + 2], twiddles[m + j], inverse),
                                cmul_dir(src[b + 3], twiddles[2 * m + j], inverse),
                                cmul_dir(src[b + 4], twiddles[3 * m + j], inverse),
                                cmul_dir(src[b + 5], twiddles[4 * m + j], inverse),
                                cmul_dir(src[b + 6], twiddles[5 * m + j], inverse),
                                cmul_dir(src[b + 7], twiddles[6 * m + j], inverse),
                                c_s, neg_c_s, inverse,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * m + j].write(yt);
                            }
                            j += 1;
                        }

                        return;
                    }

                    let qm = m * q;
                    let stride = 8 * q;

                    for j in 0..m {
                        let tb = 7 * j;
                        let ws = [
                            twiddles[tb], twiddles[tb + 1], twiddles[tb + 2], twiddles[tb + 3],
                            twiddles[tb + 4], twiddles[tb + 5], twiddles[tb + 6],
                        ];
                        let wv = [
                            (V::splat(ws[0].re), V::splat(ws[0].im)),
                            (V::splat(ws[1].re), V::splat(ws[1].im)),
                            (V::splat(ws[2].re), V::splat(ws[2].im)),
                            (V::splat(ws[3].re), V::splat(ws[3].im)),
                            (V::splat(ws[4].re), V::splat(ws[4].im)),
                            (V::splat(ws[5].re), V::splat(ws[5].im)),
                            (V::splat(ws[6].re), V::splat(ws[6].im)),
                        ];

                        let sb = j * stride;
                        let d0 = j * q;
                        let mut p = 0;

                        while p + l <= q {
                            let v0 = V::load_complex(sp.add(sb + p));
                            let mut v = [v0; 8];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let (xr, xi) = V::load_complex(sp.add(sb + t * q + p));
                                *slot = cmul_v(xr, xi, wv[t - 1].0, wv[t - 1].1, inverse);
                            }

                            let y = bfly8_v(v, cv, neg_cv, inverse);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * qm + d0 + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let y = radix8_butterfly(
                                src[sb + p],
                                cmul_dir(src[sb + q + p], ws[0], inverse),
                                cmul_dir(src[sb + 2 * q + p], ws[1], inverse),
                                cmul_dir(src[sb + 3 * q + p], ws[2], inverse),
                                cmul_dir(src[sb + 4 * q + p], ws[3], inverse),
                                cmul_dir(src[sb + 5 * q + p], ws[4], inverse),
                                cmul_dir(src[sb + 6 * q + p], ws[5], inverse),
                                cmul_dir(src[sb + 7 * q + p], ws[6], inverse),
                                c_s, neg_c_s, inverse,
                            );

                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * qm + d0 + p].write(yt);
                            }
                            p += 1;
                        }
                    }
                }
            }

            $(#[target_feature(enable = $feat)])?
            pub(super) unsafe fn stage_radix16(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 16 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 15 * m);

                let l = V::LANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                unsafe {
                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let v0 = V::load_complex(sp.add(p));
                            let mut v = [v0; 16];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                *slot = V::load_complex(sp.add(t * q + p));
                            }

                            let y = bfly16_v(v, inverse);
                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * q + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let mut v = [Complex::new(S::ZERO, S::ZERO); 16];
                            for (t, slot) in v.iter_mut().enumerate() {
                                *slot = src[t * q + p];
                            }

                            let y = radix16_butterfly(v, inverse);
                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * q + p].write(yt);
                            }
                            p += 1;
                        }

                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let v0 = V::gather_complex::<16>(sp.add(16 * j));
                            let mut v = [v0; 16];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let (xr, xi) = V::gather_complex::<16>(sp.add(16 * j + t));
                                let (wr, wi) = V::load_complex(tp.add((t - 1) * m + j));
                                *slot = cmul_v(xr, xi, wr, wi, inverse);
                            }

                            let y = bfly16_v(v, inverse);
                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * m + j), yr, yi);
                            }
                            j += l;
                        }

                        while j < m {
                            let b = 16 * j;
                            let mut v = [Complex::new(S::ZERO, S::ZERO); 16];
                            v[0] = src[b];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                *slot = cmul_dir(src[b + t], twiddles[(t - 1) * m + j], inverse);
                            }

                            let y = radix16_butterfly(v, inverse);
                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * m + j].write(yt);
                            }
                            j += 1;
                        }

                        return;
                    }

                    let qm = m * q;
                    let stride = 16 * q;

                    for j in 0..m {
                        let tb = 15 * j;
                        let sb = j * stride;
                        let d0 = j * q;
                        let mut p = 0;

                        while p + l <= q {
                            let v0 = V::load_complex(sp.add(sb + p));
                            let mut v = [v0; 16];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let w = twiddles[tb + t - 1];
                                let (xr, xi) = V::load_complex(sp.add(sb + t * q + p));
                                *slot = cmul_v(
                                    xr,
                                    xi,
                                    V::splat(w.re),
                                    V::splat(w.im),
                                    inverse,
                                );
                            }

                            let y = bfly16_v(v, inverse);
                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * qm + d0 + p), yr, yi);
                            }
                            p += l;
                        }

                        while p < q {
                            let mut v = [Complex::new(S::ZERO, S::ZERO); 16];
                            v[0] = src[sb + p];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                *slot = cmul_dir(src[sb + t * q + p], twiddles[tb + t - 1], inverse);
                            }

                            let y = radix16_butterfly(v, inverse);
                            for (t, &yt) in y.iter().enumerate() {
                                dst[t * qm + d0 + p].write(yt);
                            }
                            p += 1;
                        }
                    }
                }
            }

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
        }
    };
}

#[cfg(target_arch = "aarch64")]
pub(super) use arch_neon::{NeonF32x4, NeonF64x2};
#[cfg(target_arch = "aarch64")]
define_simd_backend!(backend_f64, NeonF64x2, f64);
#[cfg(target_arch = "aarch64")]
define_simd_backend!(backend_f32, NeonF32x4, f32);

#[cfg(target_arch = "x86_64")]
pub(super) use arch_avx2::{Avx2F32x8, Avx2F64x4};
#[cfg(target_arch = "x86_64")]
pub(super) use arch_avx512::{Avx512F32x16, Avx512F64x8};
#[cfg(target_arch = "x86_64")]
define_simd_backend!(backend_f64, Avx2F64x4, f64, #[target_feature(enable = "avx2,fma")]);
#[cfg(target_arch = "x86_64")]
define_simd_backend!(backend_f32, Avx2F32x8, f32, #[target_feature(enable = "avx2,fma")]);
#[cfg(target_arch = "x86_64")]
define_simd_backend!(backend_avx512_f64, Avx512F64x8, f64, #[target_feature(enable = "avx512f")]);
#[cfg(target_arch = "x86_64")]
define_simd_backend!(backend_avx512_f32, Avx512F32x16, f32, #[target_feature(enable = "avx512f")]);

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use arch_wasm::{WasmF32x4, WasmF64x2};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
define_simd_backend!(backend_f64, WasmF64x2, f64);
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
define_simd_backend!(backend_f32, WasmF32x4, f32);

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn avx512f_available() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }

    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx512f")
    }
}

#[inline(always)]
pub(super) fn simd_available() -> bool {
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    {
        true
    }

    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        avx512f_available()
            || (std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma"))
    }

    #[cfg(all(target_arch = "x86_64", not(feature = "std")))]
    {
        avx512f_available() || cfg!(all(target_feature = "avx2", target_feature = "fma"))
    }
}

macro_rules! call_backend_f64 {
    ($fn_name:ident ( $($arg:expr),* $(,)? )) => {{
        #[cfg(target_arch = "x86_64")]
        {
            if avx512f_available() {
                backend_avx512_f64::$fn_name($($arg),*)
            } else {
                backend_f64::$fn_name($($arg),*)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            backend_f64::$fn_name($($arg),*)
        }
    }};
}

macro_rules! call_backend_f32 {
    ($fn_name:ident ( $($arg:expr),* $(,)? )) => {{
        #[cfg(target_arch = "x86_64")]
        {
            if avx512f_available() {
                backend_avx512_f32::$fn_name($($arg),*)
            } else {
                backend_f32::$fn_name($($arg),*)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            backend_f32::$fn_name($($arg),*)
        }
    }};
}

macro_rules! call_backend_aos_f64 {
    ($fn_name:ident ( $($arg:expr),* $(,)? )) => {{
        #[cfg(target_arch = "x86_64")]
        {
            if avx512f_available() {
                crate::kernels::avx512_aos::backend_aos_f64::$fn_name($($arg),*)
            } else {
                backend_f64::$fn_name($($arg),*)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            backend_f64::$fn_name($($arg),*)
        }
    }};
}

macro_rules! call_backend_aos_f32 {
    ($fn_name:ident ( $($arg:expr),* $(,)? )) => {{
        #[cfg(target_arch = "x86_64")]
        {
            if avx512f_available() {
                crate::kernels::avx512_aos::backend_aos_f32::$fn_name($($arg),*)
            } else {
                backend_f32::$fn_name($($arg),*)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            backend_f32::$fn_name($($arg),*)
        }
    }};
}

macro_rules! dispatch_stage {
    ($fn_name:ident, $backend_fn:ident) => {
        #[inline]
        pub(crate) fn $fn_name<F: Float>(
            src: &[Complex<F>],
            dst: &mut [MaybeUninit<Complex<F>>],
            m: usize,
            q: usize,
            twiddles: &[Complex<F>],
            inverse: bool,
        ) -> bool {
            if !simd_available() {
                return false;
            }

            if TypeId::of::<F>() == TypeId::of::<f64>() {
                // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
                unsafe {
                    let src =
                        core::slice::from_raw_parts(src.as_ptr().cast::<Complex<f64>>(), src.len());
                    let dst = core::slice::from_raw_parts_mut(
                        dst.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>(),
                        dst.len(),
                    );
                    let tw = core::slice::from_raw_parts(
                        twiddles.as_ptr().cast::<Complex<f64>>(),
                        twiddles.len(),
                    );

                    call_backend_aos_f64!($backend_fn(src, dst, m, q, tw, inverse));
                }
                return true;
            }

            if TypeId::of::<F>() == TypeId::of::<f32>() {
                // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
                unsafe {
                    let src =
                        core::slice::from_raw_parts(src.as_ptr().cast::<Complex<f32>>(), src.len());
                    let dst = core::slice::from_raw_parts_mut(
                        dst.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>(),
                        dst.len(),
                    );
                    let tw = core::slice::from_raw_parts(
                        twiddles.as_ptr().cast::<Complex<f32>>(),
                        twiddles.len(),
                    );

                    call_backend_aos_f32!($backend_fn(src, dst, m, q, tw, inverse));
                }
                return true;
            }

            false
        }
    };
}

dispatch_stage!(try_stage_radix2, stage_radix2);
dispatch_stage!(try_stage_radix3, stage_radix3);
dispatch_stage!(try_stage_radix4, stage_radix4);
dispatch_stage!(try_stage_radix5, stage_radix5);
dispatch_stage!(try_stage_radix7, stage_radix7);
dispatch_stage!(try_stage_radix8, stage_radix8);
dispatch_stage!(try_stage_radix16, stage_radix16);
dispatch_stage!(try_dif_split_radix4, dif_split_radix4);
dispatch_stage!(try_dif_split_radix8, dif_split_radix8);

#[inline]
pub(crate) fn try_rfft_unpack_even_in_place<F: Float>(
    data: &mut [Complex<F>],
    twiddles_fwd: &[Complex<F>],
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let d = core::slice::from_raw_parts_mut(
                data.as_mut_ptr().cast::<Complex<f64>>(),
                data.len(),
            );
            let tw = core::slice::from_raw_parts(
                twiddles_fwd.as_ptr().cast::<Complex<f64>>(),
                twiddles_fwd.len(),
            );

            call_backend_aos_f64!(rfft_unpack_even_in_place(d, tw));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let d = core::slice::from_raw_parts_mut(
                data.as_mut_ptr().cast::<Complex<f32>>(),
                data.len(),
            );
            let tw = core::slice::from_raw_parts(
                twiddles_fwd.as_ptr().cast::<Complex<f32>>(),
                twiddles_fwd.len(),
            );

            call_backend_aos_f32!(rfft_unpack_even_in_place(d, tw));
        }
        return true;
    }

    false
}

#[inline]
pub(crate) fn try_rfft_pack_even<F: Float>(
    spectrum: &[Complex<F>],
    twiddles_fwd: &[Complex<F>],
    buf: &mut [MaybeUninit<Complex<F>>],
    scale: Option<F>,
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let s = core::slice::from_raw_parts(
                spectrum.as_ptr().cast::<Complex<f64>>(),
                spectrum.len(),
            );
            let tw = core::slice::from_raw_parts(
                twiddles_fwd.as_ptr().cast::<Complex<f64>>(),
                twiddles_fwd.len(),
            );
            let b = core::slice::from_raw_parts_mut(
                buf.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>(),
                buf.len(),
            );

            call_backend_aos_f64!(rfft_pack_even(s, tw, b, scale.map(Float::to_f64)));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let s = core::slice::from_raw_parts(
                spectrum.as_ptr().cast::<Complex<f32>>(),
                spectrum.len(),
            );
            let tw = core::slice::from_raw_parts(
                twiddles_fwd.as_ptr().cast::<Complex<f32>>(),
                twiddles_fwd.len(),
            );
            let b = core::slice::from_raw_parts_mut(
                buf.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>(),
                buf.len(),
            );

            call_backend_aos_f32!(rfft_pack_even(s, tw, b, scale.map(|v| v.to_f64() as f32)));
        }
        return true;
    }

    false
}

#[inline]
pub(crate) fn try_cmul_slice_dir<F: Float>(
    data: &mut [Complex<F>],
    twiddles: &[Complex<F>],
    inverse: bool,
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let d = core::slice::from_raw_parts_mut(
                data.as_mut_ptr().cast::<Complex<f64>>(),
                data.len(),
            );
            let tw = core::slice::from_raw_parts(
                twiddles.as_ptr().cast::<Complex<f64>>(),
                twiddles.len(),
            );

            call_backend_aos_f64!(cmul_slice_dir(d, tw, inverse));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let d = core::slice::from_raw_parts_mut(
                data.as_mut_ptr().cast::<Complex<f32>>(),
                data.len(),
            );
            let tw = core::slice::from_raw_parts(
                twiddles.as_ptr().cast::<Complex<f32>>(),
                twiddles.len(),
            );

            call_backend_aos_f32!(cmul_slice_dir(d, tw, inverse));
        }
        return true;
    }

    false
}

#[inline]
pub(crate) fn try_scale_slice<F: Float>(data: &mut [Complex<F>], scale: F) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let d = core::slice::from_raw_parts_mut(
                data.as_mut_ptr().cast::<Complex<f64>>(),
                data.len(),
            );

            call_backend_aos_f64!(scale_slice(d, scale.to_f64()));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let d = core::slice::from_raw_parts_mut(
                data.as_mut_ptr().cast::<Complex<f32>>(),
                data.len(),
            );

            call_backend_aos_f32!(scale_slice(d, scale.to_f64() as f32));
        }
        return true;
    }

    false
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn try_vertical_four_step_aos_in_place<F: Float>(
    buf: &mut [Complex<F>],
    scr_re: &mut [MaybeUninit<F>],
    scr_im: &mut [MaybeUninit<F>],
    n1: usize,
    n2: usize,
    s_stride: usize,
    tw1: &[Complex<F>],
    tw2: &[Complex<F>],
    tw_inter_re: &[F],
    tw_inter_im: &[F],
    inverse: bool,
    scale: Option<F>,
) -> bool {
    if !simd_available() {
        return false;
    }

    assert!(buf.len() >= n1 * n2);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`; Pass A reads `buf` into scratch before Pass B writes `buf`.
        unsafe {
            let bp = buf.as_mut_ptr().cast::<Complex<f64>>();
            let sr = core::slice::from_raw_parts_mut(
                scr_re.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                scr_re.len(),
            );
            let si = core::slice::from_raw_parts_mut(
                scr_im.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                scr_im.len(),
            );
            let t1 = core::slice::from_raw_parts(tw1.as_ptr().cast::<Complex<f64>>(), tw1.len());
            let t2 = core::slice::from_raw_parts(tw2.as_ptr().cast::<Complex<f64>>(), tw2.len());
            let tir =
                core::slice::from_raw_parts(tw_inter_re.as_ptr().cast::<f64>(), tw_inter_re.len());
            let tii =
                core::slice::from_raw_parts(tw_inter_im.as_ptr().cast::<f64>(), tw_inter_im.len());

            call_backend_f64!(vertical_four_step_aos(
                bp,
                bp,
                sr,
                si,
                n1,
                n2,
                s_stride,
                t1,
                t2,
                tir,
                tii,
                inverse,
                scale.map(Float::to_f64),
            ));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`; Pass A reads `buf` into scratch before Pass B writes `buf`.
        unsafe {
            let bp = buf.as_mut_ptr().cast::<Complex<f32>>();
            let sr = core::slice::from_raw_parts_mut(
                scr_re.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                scr_re.len(),
            );
            let si = core::slice::from_raw_parts_mut(
                scr_im.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                scr_im.len(),
            );
            let t1 = core::slice::from_raw_parts(tw1.as_ptr().cast::<Complex<f32>>(), tw1.len());
            let t2 = core::slice::from_raw_parts(tw2.as_ptr().cast::<Complex<f32>>(), tw2.len());
            let tir =
                core::slice::from_raw_parts(tw_inter_re.as_ptr().cast::<f32>(), tw_inter_re.len());
            let tii =
                core::slice::from_raw_parts(tw_inter_im.as_ptr().cast::<f32>(), tw_inter_im.len());

            call_backend_f32!(vertical_four_step_aos(
                bp,
                bp,
                sr,
                si,
                n1,
                n2,
                s_stride,
                t1,
                t2,
                tir,
                tii,
                inverse,
                scale.map(|v| v.to_f64() as f32),
            ));
        }
        return true;
    }

    false
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn try_vertical_four_step_aos_out_of_place<F: Float>(
    input: &[Complex<F>],
    output: &mut [Complex<F>],
    scr_re: &mut [MaybeUninit<F>],
    scr_im: &mut [MaybeUninit<F>],
    n1: usize,
    n2: usize,
    s_stride: usize,
    tw1: &[Complex<F>],
    tw2: &[Complex<F>],
    tw_inter_re: &[F],
    tw_inter_im: &[F],
    inverse: bool,
    scale: Option<F>,
) -> bool {
    if !simd_available() {
        return false;
    }

    assert!(input.len() >= n1 * n2 && output.len() >= n1 * n2);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let ip = input.as_ptr().cast::<Complex<f64>>();
            let op = output.as_mut_ptr().cast::<Complex<f64>>();
            let sr = core::slice::from_raw_parts_mut(
                scr_re.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                scr_re.len(),
            );
            let si = core::slice::from_raw_parts_mut(
                scr_im.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                scr_im.len(),
            );
            let t1 = core::slice::from_raw_parts(tw1.as_ptr().cast::<Complex<f64>>(), tw1.len());
            let t2 = core::slice::from_raw_parts(tw2.as_ptr().cast::<Complex<f64>>(), tw2.len());
            let tir =
                core::slice::from_raw_parts(tw_inter_re.as_ptr().cast::<f64>(), tw_inter_re.len());
            let tii =
                core::slice::from_raw_parts(tw_inter_im.as_ptr().cast::<f64>(), tw_inter_im.len());

            call_backend_f64!(vertical_four_step_aos(
                ip,
                op,
                sr,
                si,
                n1,
                n2,
                s_stride,
                t1,
                t2,
                tir,
                tii,
                inverse,
                scale.map(Float::to_f64),
            ));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let ip = input.as_ptr().cast::<Complex<f32>>();
            let op = output.as_mut_ptr().cast::<Complex<f32>>();
            let sr = core::slice::from_raw_parts_mut(
                scr_re.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                scr_re.len(),
            );
            let si = core::slice::from_raw_parts_mut(
                scr_im.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                scr_im.len(),
            );
            let t1 = core::slice::from_raw_parts(tw1.as_ptr().cast::<Complex<f32>>(), tw1.len());
            let t2 = core::slice::from_raw_parts(tw2.as_ptr().cast::<Complex<f32>>(), tw2.len());
            let tir =
                core::slice::from_raw_parts(tw_inter_re.as_ptr().cast::<f32>(), tw_inter_re.len());
            let tii =
                core::slice::from_raw_parts(tw_inter_im.as_ptr().cast::<f32>(), tw_inter_im.len());

            call_backend_f32!(vertical_four_step_aos(
                ip,
                op,
                sr,
                si,
                n1,
                n2,
                s_stride,
                t1,
                t2,
                tir,
                tii,
                inverse,
                scale.map(|v| v.to_f64() as f32),
            ));
        }
        return true;
    }

    false
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn try_vertical_four_step_split_in_place<F: Float>(
    re: &mut [F],
    im: &mut [F],
    scr_re: &mut [MaybeUninit<F>],
    scr_im: &mut [MaybeUninit<F>],
    n1: usize,
    n2: usize,
    s_stride: usize,
    tw1: &[Complex<F>],
    tw2: &[Complex<F>],
    tw_inter_re: &[F],
    tw_inter_im: &[F],
    inverse: bool,
    scale: Option<F>,
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), re.len());
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), im.len());
            let sr = core::slice::from_raw_parts_mut(
                scr_re.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                scr_re.len(),
            );
            let si = core::slice::from_raw_parts_mut(
                scr_im.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                scr_im.len(),
            );
            let t1 = core::slice::from_raw_parts(tw1.as_ptr().cast::<Complex<f64>>(), tw1.len());
            let t2 = core::slice::from_raw_parts(tw2.as_ptr().cast::<Complex<f64>>(), tw2.len());
            let tir =
                core::slice::from_raw_parts(tw_inter_re.as_ptr().cast::<f64>(), tw_inter_re.len());
            let tii =
                core::slice::from_raw_parts(tw_inter_im.as_ptr().cast::<f64>(), tw_inter_im.len());

            call_backend_f64!(vertical_four_step_split(
                r,
                i,
                sr,
                si,
                n1,
                n2,
                s_stride,
                t1,
                t2,
                tir,
                tii,
                inverse,
                scale.map(Float::to_f64),
            ));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), re.len());
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), im.len());
            let sr = core::slice::from_raw_parts_mut(
                scr_re.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                scr_re.len(),
            );
            let si = core::slice::from_raw_parts_mut(
                scr_im.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                scr_im.len(),
            );
            let t1 = core::slice::from_raw_parts(tw1.as_ptr().cast::<Complex<f32>>(), tw1.len());
            let t2 = core::slice::from_raw_parts(tw2.as_ptr().cast::<Complex<f32>>(), tw2.len());
            let tir =
                core::slice::from_raw_parts(tw_inter_re.as_ptr().cast::<f32>(), tw_inter_re.len());
            let tii =
                core::slice::from_raw_parts(tw_inter_im.as_ptr().cast::<f32>(), tw_inter_im.len());

            call_backend_f32!(vertical_four_step_split(
                r,
                i,
                sr,
                si,
                n1,
                n2,
                s_stride,
                t1,
                t2,
                tir,
                tii,
                inverse,
                scale.map(|v| v.to_f64() as f32),
            ));
        }
        return true;
    }

    false
}

#[inline]
pub(crate) fn try_eval_es_weights<F: Float>(
    s0: f64,
    inv_half_w: f64,
    beta: f64,
    w: usize,
    out: &mut [F; 24],
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let out_f64 = &mut *out.as_mut_ptr().cast::<[f64; 24]>();
            call_backend_f64!(eval_es_weights(s0, inv_half_w, beta, w, out_f64));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let out_f32 = &mut *out.as_mut_ptr().cast::<[f32; 24]>();
            call_backend_f32!(eval_es_weights(
                s0 as f32,
                inv_half_w as f32,
                beta as f32,
                w,
                out_f32,
            ));
        }
        return true;
    }

    false
}

#[inline]
pub(crate) fn try_spread_complex_row<F: Float>(
    dst: &mut [Complex<F>],
    c: Complex<F>,
    weights: &[F],
) -> bool {
    if !simd_available() {
        return false;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        unsafe {
            let d =
                core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<Complex<f64>>(), dst.len());
            let w = core::slice::from_raw_parts(weights.as_ptr().cast::<f64>(), weights.len());
            let c64 = Complex::new(c.re.to_f64(), c.im.to_f64());

            call_backend_f64!(spread_complex_row(d, c64, w));
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        unsafe {
            let d =
                core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<Complex<f32>>(), dst.len());
            let w = core::slice::from_raw_parts(weights.as_ptr().cast::<f32>(), weights.len());
            let c32 = Complex::new(c.re.to_f64() as f32, c.im.to_f64() as f32);

            call_backend_f32!(spread_complex_row(d, c32, w));
        }
        return true;
    }

    false
}

#[inline]
pub(crate) fn try_interp_complex_row<F: Float>(
    src: &[Complex<F>],
    weights: &[F],
) -> Option<Complex<F>> {
    if !simd_available() {
        return None;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64` and `simd_available()` verified ISA support.
        let z = unsafe {
            let s = core::slice::from_raw_parts(src.as_ptr().cast::<Complex<f64>>(), src.len());
            let w = core::slice::from_raw_parts(weights.as_ptr().cast::<f64>(), weights.len());

            call_backend_f64!(interp_complex_row(s, w))
        };

        return Some(Complex::new(F::from_f64(z.re), F::from_f64(z.im)));
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32` and `simd_available()` verified ISA support.
        let z = unsafe {
            let s = core::slice::from_raw_parts(src.as_ptr().cast::<Complex<f32>>(), src.len());
            let w = core::slice::from_raw_parts(weights.as_ptr().cast::<f32>(), weights.len());

            call_backend_f32!(interp_complex_row(s, w))
        };

        return Some(Complex::new(
            F::from_f64(f64::from(z.re)),
            F::from_f64(f64::from(z.im)),
        ));
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::twiddle::{half_twiddle, twiddle};

    fn make_input<F: Float>(n: usize) -> Vec<Complex<F>> {
        (0..n)
            .map(|i| {
                let t = (i as f64) + 1.0;
                Complex::new(
                    F::from_f64((t * 0.73).sin() * 2.5 - 0.4),
                    F::from_f64((t * 1.19).cos() * 1.8 + 0.25),
                )
            })
            .collect()
    }

    fn make_twiddles<F: Float>(radix: usize, m: usize, q: usize) -> Vec<Complex<F>> {
        let rm = radix * m;
        let mut tw = Vec::with_capacity((radix - 1) * m);

        if q == 1 {
            for t in 1..radix {
                for j in 0..m {
                    tw.push(twiddle(t * j, rm, false));
                }
            }
        } else {
            for j in 0..m {
                for t in 1..radix {
                    tw.push(twiddle(t * j, rm, false));
                }
            }
        }

        tw
    }

    #[test]
    fn simd_radix2_3_4_5_7_8_16_are_bit_identical_to_portable() {
        if !simd_available() {
            return;
        }

        for &(m, q) in &[(1usize, 13usize), (11, 1), (9, 7), (8, 8)] {
            for inverse in [false, true] {
                for &radix in &[2usize, 3, 4, 5, 7, 8, 16] {
                    let n = radix * m * q;
                    let src64 = make_input::<f64>(n);
                    let tw64 = make_twiddles::<f64>(radix, m, q);
                    let mut p_dst64 = vec![MaybeUninit::uninit(); n];
                    let mut s_dst64 = vec![MaybeUninit::uninit(); n];

                    match radix {
                        2 => {
                            portable::stage_radix2(&src64, &mut p_dst64, m, q, &tw64, inverse);
                            assert!(try_stage_radix2(&src64, &mut s_dst64, m, q, &tw64, inverse));
                        }
                        3 => {
                            portable::stage_radix3(&src64, &mut p_dst64, m, q, &tw64, inverse);
                            assert!(try_stage_radix3(&src64, &mut s_dst64, m, q, &tw64, inverse));
                        }
                        4 => {
                            portable::stage_radix4(&src64, &mut p_dst64, m, q, &tw64, inverse);
                            assert!(try_stage_radix4(&src64, &mut s_dst64, m, q, &tw64, inverse));
                        }
                        5 => {
                            portable::stage_radix5(&src64, &mut p_dst64, m, q, &tw64, inverse);
                            assert!(try_stage_radix5(&src64, &mut s_dst64, m, q, &tw64, inverse));
                        }
                        7 => {
                            portable::stage_radix7(&src64, &mut p_dst64, m, q, &tw64, inverse);
                            assert!(try_stage_radix7(&src64, &mut s_dst64, m, q, &tw64, inverse));
                        }
                        8 => {
                            portable::stage_radix8(&src64, &mut p_dst64, m, q, &tw64, inverse);
                            assert!(try_stage_radix8(&src64, &mut s_dst64, m, q, &tw64, inverse));
                        }
                        16 => {
                            portable::stage_radix16(&src64, &mut p_dst64, m, q, &tw64, inverse);
                            assert!(try_stage_radix16(
                                &src64,
                                &mut s_dst64,
                                m,
                                q,
                                &tw64,
                                inverse
                            ));
                        }
                        _ => unreachable!(),
                    }

                    for i in 0..n {
                        let a = unsafe { p_dst64[i].assume_init() };
                        let b = unsafe { s_dst64[i].assume_init() };
                        assert_eq!(
                            (a.re.to_bits(), a.im.to_bits()),
                            (b.re.to_bits(), b.im.to_bits()),
                            "f64 r={radix} m={m} q={q} inv={inverse} i={i}"
                        );
                    }

                    let src32 = make_input::<f32>(n);
                    let tw32 = make_twiddles::<f32>(radix, m, q);
                    let mut p_dst32 = vec![MaybeUninit::uninit(); n];
                    let mut s_dst32 = vec![MaybeUninit::uninit(); n];

                    match radix {
                        2 => {
                            portable::stage_radix2(&src32, &mut p_dst32, m, q, &tw32, inverse);
                            assert!(try_stage_radix2(&src32, &mut s_dst32, m, q, &tw32, inverse));
                        }
                        3 => {
                            portable::stage_radix3(&src32, &mut p_dst32, m, q, &tw32, inverse);
                            assert!(try_stage_radix3(&src32, &mut s_dst32, m, q, &tw32, inverse));
                        }
                        4 => {
                            portable::stage_radix4(&src32, &mut p_dst32, m, q, &tw32, inverse);
                            assert!(try_stage_radix4(&src32, &mut s_dst32, m, q, &tw32, inverse));
                        }
                        5 => {
                            portable::stage_radix5(&src32, &mut p_dst32, m, q, &tw32, inverse);
                            assert!(try_stage_radix5(&src32, &mut s_dst32, m, q, &tw32, inverse));
                        }
                        7 => {
                            portable::stage_radix7(&src32, &mut p_dst32, m, q, &tw32, inverse);
                            assert!(try_stage_radix7(&src32, &mut s_dst32, m, q, &tw32, inverse));
                        }
                        8 => {
                            portable::stage_radix8(&src32, &mut p_dst32, m, q, &tw32, inverse);
                            assert!(try_stage_radix8(&src32, &mut s_dst32, m, q, &tw32, inverse));
                        }
                        16 => {
                            portable::stage_radix16(&src32, &mut p_dst32, m, q, &tw32, inverse);
                            assert!(try_stage_radix16(
                                &src32,
                                &mut s_dst32,
                                m,
                                q,
                                &tw32,
                                inverse
                            ));
                        }
                        _ => unreachable!(),
                    }

                    for i in 0..n {
                        let a = unsafe { p_dst32[i].assume_init() };
                        let b = unsafe { s_dst32[i].assume_init() };
                        assert_eq!(
                            (a.re.to_bits(), a.im.to_bits()),
                            (b.re.to_bits(), b.im.to_bits()),
                            "f32 r={radix} m={m} q={q} inv={inverse} i={i}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn simd_rfft_unpack_and_pack_are_bit_identical_to_portable() {
        if !simd_available() {
            return;
        }

        for &half in &[15usize, 16, 17, 32, 33] {
            let tw64: Vec<Complex<f64>> = (0..half).map(|k| half_twiddle(k, half, false)).collect();
            let mut p64 = make_input::<f64>(half + 1);
            let mut s64 = p64.clone();
            portable::rfft_unpack_even_in_place(&mut p64, &tw64);
            assert!(try_rfft_unpack_even_in_place(&mut s64, &tw64));

            for i in 0..=half {
                assert_eq!(
                    (p64[i].re.to_bits(), p64[i].im.to_bits()),
                    (s64[i].re.to_bits(), s64[i].im.to_bits())
                );
            }

            for scale64 in [None, Some(1.0 / ((2 * half) as f64))] {
                let mut bp64 = vec![MaybeUninit::uninit(); half];
                let mut bs64 = vec![MaybeUninit::uninit(); half];
                portable::rfft_pack_even(&p64, &tw64, &mut bp64, scale64);
                assert!(try_rfft_pack_even(&p64, &tw64, &mut bs64, scale64));

                for i in 0..half {
                    let a = unsafe { bp64[i].assume_init() };
                    let b = unsafe { bs64[i].assume_init() };
                    assert_eq!(
                        (a.re.to_bits(), a.im.to_bits()),
                        (b.re.to_bits(), b.im.to_bits())
                    );
                }
            }

            let tw32: Vec<Complex<f32>> = (0..half).map(|k| half_twiddle(k, half, false)).collect();
            let mut p32 = make_input::<f32>(half + 1);
            let mut s32 = p32.clone();
            portable::rfft_unpack_even_in_place(&mut p32, &tw32);
            assert!(try_rfft_unpack_even_in_place(&mut s32, &tw32));

            for i in 0..=half {
                assert_eq!(
                    (p32[i].re.to_bits(), p32[i].im.to_bits()),
                    (s32[i].re.to_bits(), s32[i].im.to_bits())
                );
            }

            for scale32 in [None, Some(1.0 / ((2 * half) as f32))] {
                let mut bp32 = vec![MaybeUninit::uninit(); half];
                let mut bs32 = vec![MaybeUninit::uninit(); half];
                portable::rfft_pack_even(&p32, &tw32, &mut bp32, scale32);
                assert!(try_rfft_pack_even(&p32, &tw32, &mut bs32, scale32));

                for i in 0..half {
                    let a = unsafe { bp32[i].assume_init() };
                    let b = unsafe { bs32[i].assume_init() };
                    assert_eq!(
                        (a.re.to_bits(), a.im.to_bits()),
                        (b.re.to_bits(), b.im.to_bits())
                    );
                }
            }
        }
    }

    #[test]
    fn simd_es_weights_spread_and_interp_match_scalar() {
        if !simd_available() {
            return;
        }

        let scalar_es = |z: f64, beta: f64| -> f64 {
            let omz2 = 1.0 - z * z;
            if omz2 > 0.0 {
                (beta * (omz2.sqrt() - 1.0)).exp()
            } else {
                0.0
            }
        };

        for &w in &[3usize, 5, 7, 13, 16, 20] {
            let inv_hw = 2.0 / (w as f64);

            for &beta in &[0.0, 5.2, 18.4, 36.8] {
                for &frac in &[0.0, 0.27, 0.5, 0.89] {
                    let s0 = -0.5 * (w as f64) + frac;

                    let mut out64 = [0.0_f64; 24];
                    assert!(try_eval_es_weights(s0, inv_hw, beta, w, &mut out64));

                    let mut out32 = [0.0_f32; 24];
                    assert!(try_eval_es_weights(s0, inv_hw, beta, w, &mut out32));

                    for m in 0..w {
                        let z = (s0 + (m as f64)) * inv_hw;
                        let want = scalar_es(z, beta);

                        let err64 = (out64[m] - want).abs();
                        assert!(
                            err64 < 1e-14,
                            "f64 ES mismatch w={w} beta={beta} m={m} z={z}: got={} want={want} err={err64:e}",
                            out64[m]
                        );

                        let err32 = (f64::from(out32[m]) - want).abs();
                        assert!(
                            err32 < 3e-6,
                            "f32 ES mismatch w={w} beta={beta} m={m} z={z}: got={} want={want} err={err32:e}",
                            out32[m]
                        );
                    }

                    // Spread & interp parity (f64)
                    let mut dst_simd64 = make_input::<f64>(w);
                    let mut dst_ref64 = dst_simd64.clone();
                    let c64 = Complex::new(1.37, -0.83);

                    assert!(try_spread_complex_row(&mut dst_simd64, c64, &out64[..w]));
                    for (slot, &wt) in dst_ref64.iter_mut().zip(out64[..w].iter()) {
                        slot.re += c64.re * wt;
                        slot.im += c64.im * wt;
                    }

                    for i in 0..w {
                        assert!((dst_simd64[i].re - dst_ref64[i].re).abs() < 1e-14);
                        assert!((dst_simd64[i].im - dst_ref64[i].im).abs() < 1e-14);
                    }

                    let interp_simd64 = try_interp_complex_row(&dst_ref64, &out64[..w]).unwrap();
                    let mut interp_ref64 = Complex::new(0.0_f64, 0.0_f64);
                    for (&val, &wt) in dst_ref64.iter().zip(out64[..w].iter()) {
                        interp_ref64.re += val.re * wt;
                        interp_ref64.im += val.im * wt;
                    }

                    assert!((interp_simd64.re - interp_ref64.re).abs() < 1e-13);
                    assert!((interp_simd64.im - interp_ref64.im).abs() < 1e-13);

                    // Spread & interp parity (f32)
                    let mut dst_simd32 = make_input::<f32>(w);
                    let mut dst_ref32 = dst_simd32.clone();
                    let c32 = Complex::new(1.37_f32, -0.83_f32);

                    assert!(try_spread_complex_row(&mut dst_simd32, c32, &out32[..w]));
                    for (slot, &wt) in dst_ref32.iter_mut().zip(out32[..w].iter()) {
                        slot.re += c32.re * wt;
                        slot.im += c32.im * wt;
                    }

                    for i in 0..w {
                        assert!((dst_simd32[i].re - dst_ref32[i].re).abs() < 1e-5);
                        assert!((dst_simd32[i].im - dst_ref32[i].im).abs() < 1e-5);
                    }

                    let interp_simd32 = try_interp_complex_row(&dst_ref32, &out32[..w]).unwrap();
                    let mut interp_ref32 = Complex::new(0.0_f32, 0.0_f32);
                    for (&val, &wt) in dst_ref32.iter().zip(out32[..w].iter()) {
                        interp_ref32.re += val.re * wt;
                        interp_ref32.im += val.im * wt;
                    }

                    assert!((interp_simd32.re - interp_ref32.re).abs() < 1e-5);
                    assert!((interp_simd32.im - interp_ref32.im).abs() < 1e-5);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512f_and_avx2_backends_are_bit_identical_on_zen5() {
        if !avx512f_available() {
            return;
        }
        let has_avx2 = {
            #[cfg(feature = "std")]
            {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
            }
            #[cfg(not(feature = "std"))]
            {
                cfg!(all(target_feature = "avx2", target_feature = "fma"))
            }
        };
        if !has_avx2 {
            return;
        }

        // Exercise widths >= 16 so Avx512F64x8 (8 lanes) and Avx512F32x16 (16 lanes) hit full vector loops.
        for &(m, q) in &[(1usize, 33usize), (32, 1), (17, 17)] {
            for inverse in [false, true] {
                for &radix in &[2usize, 3, 4, 5, 7, 8, 16] {
                    let n = radix * m * q;
                    let src64 = make_input::<f64>(n);
                    let tw64 = make_twiddles::<f64>(radix, m, q);
                    let mut avx2_64 = vec![MaybeUninit::uninit(); n];
                    let mut avx512_64 = vec![MaybeUninit::uninit(); n];
                    // SAFETY: runtime checks verified both `avx2+fma` and `avx512f`.
                    unsafe {
                        match radix {
                            2 => {
                                backend_f64::stage_radix2(
                                    &src64,
                                    &mut avx2_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                                backend_avx512_f64::stage_radix2(
                                    &src64,
                                    &mut avx512_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                            }
                            3 => {
                                backend_f64::stage_radix3(
                                    &src64,
                                    &mut avx2_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                                backend_avx512_f64::stage_radix3(
                                    &src64,
                                    &mut avx512_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                            }
                            4 => {
                                backend_f64::stage_radix4(
                                    &src64,
                                    &mut avx2_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                                backend_avx512_f64::stage_radix4(
                                    &src64,
                                    &mut avx512_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                            }
                            5 => {
                                backend_f64::stage_radix5(
                                    &src64,
                                    &mut avx2_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                                backend_avx512_f64::stage_radix5(
                                    &src64,
                                    &mut avx512_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                            }
                            7 => {
                                backend_f64::stage_radix7(
                                    &src64,
                                    &mut avx2_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                                backend_avx512_f64::stage_radix7(
                                    &src64,
                                    &mut avx512_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                            }
                            8 => {
                                backend_f64::stage_radix8(
                                    &src64,
                                    &mut avx2_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                                backend_avx512_f64::stage_radix8(
                                    &src64,
                                    &mut avx512_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                            }
                            16 => {
                                backend_f64::stage_radix16(
                                    &src64,
                                    &mut avx2_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                                backend_avx512_f64::stage_radix16(
                                    &src64,
                                    &mut avx512_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                            }
                            _ => unreachable!(),
                        }
                    }
                    for i in 0..n {
                        let a = unsafe { avx2_64[i].assume_init() };
                        let b = unsafe { avx512_64[i].assume_init() };
                        assert_eq!(
                            (a.re.to_bits(), a.im.to_bits()),
                            (b.re.to_bits(), b.im.to_bits()),
                            "f64 AVX2 vs AVX-512F r={radix} m={m} q={q} inv={inverse} i={i}"
                        );
                    }

                    let src32 = make_input::<f32>(n);
                    let tw32 = make_twiddles::<f32>(radix, m, q);
                    let mut avx2_32 = vec![MaybeUninit::uninit(); n];
                    let mut avx512_32 = vec![MaybeUninit::uninit(); n];
                    // SAFETY: runtime checks verified both `avx2+fma` and `avx512f`.
                    unsafe {
                        match radix {
                            2 => {
                                backend_f32::stage_radix2(
                                    &src32,
                                    &mut avx2_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                                backend_avx512_f32::stage_radix2(
                                    &src32,
                                    &mut avx512_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                            }
                            3 => {
                                backend_f32::stage_radix3(
                                    &src32,
                                    &mut avx2_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                                backend_avx512_f32::stage_radix3(
                                    &src32,
                                    &mut avx512_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                            }
                            4 => {
                                backend_f32::stage_radix4(
                                    &src32,
                                    &mut avx2_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                                backend_avx512_f32::stage_radix4(
                                    &src32,
                                    &mut avx512_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                            }
                            5 => {
                                backend_f32::stage_radix5(
                                    &src32,
                                    &mut avx2_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                                backend_avx512_f32::stage_radix5(
                                    &src32,
                                    &mut avx512_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                            }
                            7 => {
                                backend_f32::stage_radix7(
                                    &src32,
                                    &mut avx2_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                                backend_avx512_f32::stage_radix7(
                                    &src32,
                                    &mut avx512_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                            }
                            8 => {
                                backend_f32::stage_radix8(
                                    &src32,
                                    &mut avx2_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                                backend_avx512_f32::stage_radix8(
                                    &src32,
                                    &mut avx512_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                            }
                            16 => {
                                backend_f32::stage_radix16(
                                    &src32,
                                    &mut avx2_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                                backend_avx512_f32::stage_radix16(
                                    &src32,
                                    &mut avx512_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                            }
                            _ => unreachable!(),
                        }
                    }
                    for i in 0..n {
                        let a = unsafe { avx2_32[i].assume_init() };
                        let b = unsafe { avx512_32[i].assume_init() };
                        assert_eq!(
                            (a.re.to_bits(), a.im.to_bits()),
                            (b.re.to_bits(), b.im.to_bits()),
                            "f32 AVX2 vs AVX-512F r={radix} m={m} q={q} inv={inverse} i={i}"
                        );
                    }
                }
            }
        }

        // Also verify native interleaved `avx512_aos` backend is bit-identical to AVX2/portable.
        for &(m, q) in &[(1usize, 33usize), (32, 1), (17, 17)] {
            for inverse in [false, true] {
                for &radix in &[2usize, 3, 4, 5, 7, 8, 16] {
                    let n = radix * m * q;
                    let src64 = make_input::<f64>(n);
                    let tw64 = make_twiddles::<f64>(radix, m, q);
                    let mut avx2_64 = vec![MaybeUninit::uninit(); n];
                    let mut aos_64 = vec![MaybeUninit::uninit(); n];
                    // SAFETY: runtime checks verified both `avx2+fma` and `avx512f`.
                    unsafe {
                        match radix {
                            2 => {
                                backend_f64::stage_radix2(
                                    &src64,
                                    &mut avx2_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                                crate::kernels::avx512_aos::backend_aos_f64::stage_radix2(
                                    &src64,
                                    &mut aos_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                            }
                            3 => {
                                backend_f64::stage_radix3(
                                    &src64,
                                    &mut avx2_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                                crate::kernels::avx512_aos::backend_aos_f64::stage_radix3(
                                    &src64,
                                    &mut aos_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                            }
                            4 => {
                                backend_f64::stage_radix4(
                                    &src64,
                                    &mut avx2_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                                crate::kernels::avx512_aos::backend_aos_f64::stage_radix4(
                                    &src64,
                                    &mut aos_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                            }
                            5 => {
                                backend_f64::stage_radix5(
                                    &src64,
                                    &mut avx2_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                                crate::kernels::avx512_aos::backend_aos_f64::stage_radix5(
                                    &src64,
                                    &mut aos_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                            }
                            7 => {
                                backend_f64::stage_radix7(
                                    &src64,
                                    &mut avx2_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                                crate::kernels::avx512_aos::backend_aos_f64::stage_radix7(
                                    &src64,
                                    &mut aos_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                            }
                            8 => {
                                backend_f64::stage_radix8(
                                    &src64,
                                    &mut avx2_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                                crate::kernels::avx512_aos::backend_aos_f64::stage_radix8(
                                    &src64,
                                    &mut aos_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                            }
                            16 => {
                                backend_f64::stage_radix16(
                                    &src64,
                                    &mut avx2_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                                crate::kernels::avx512_aos::backend_aos_f64::stage_radix16(
                                    &src64,
                                    &mut aos_64,
                                    m,
                                    q,
                                    &tw64,
                                    inverse,
                                );
                            }
                            _ => unreachable!(),
                        }
                    }
                    for i in 0..n {
                        let a = unsafe { avx2_64[i].assume_init() };
                        let b = unsafe { aos_64[i].assume_init() };
                        assert_eq!(
                            (a.re.to_bits(), a.im.to_bits()),
                            (b.re.to_bits(), b.im.to_bits()),
                            "f64 AVX2 vs AVX-512F AoS r={radix} m={m} q={q} inv={inverse} i={i}"
                        );
                    }

                    let src32 = make_input::<f32>(n);
                    let tw32 = make_twiddles::<f32>(radix, m, q);
                    let mut avx2_32 = vec![MaybeUninit::uninit(); n];
                    let mut aos_32 = vec![MaybeUninit::uninit(); n];
                    // SAFETY: runtime checks verified both `avx2+fma` and `avx512f`.
                    unsafe {
                        match radix {
                            2 => {
                                backend_f32::stage_radix2(
                                    &src32,
                                    &mut avx2_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                                crate::kernels::avx512_aos::backend_aos_f32::stage_radix2(
                                    &src32,
                                    &mut aos_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                            }
                            3 => {
                                backend_f32::stage_radix3(
                                    &src32,
                                    &mut avx2_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                                crate::kernels::avx512_aos::backend_aos_f32::stage_radix3(
                                    &src32,
                                    &mut aos_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                            }
                            4 => {
                                backend_f32::stage_radix4(
                                    &src32,
                                    &mut avx2_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                                crate::kernels::avx512_aos::backend_aos_f32::stage_radix4(
                                    &src32,
                                    &mut aos_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                            }
                            5 => {
                                backend_f32::stage_radix5(
                                    &src32,
                                    &mut avx2_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                                crate::kernels::avx512_aos::backend_aos_f32::stage_radix5(
                                    &src32,
                                    &mut aos_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                            }
                            7 => {
                                backend_f32::stage_radix7(
                                    &src32,
                                    &mut avx2_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                                crate::kernels::avx512_aos::backend_aos_f32::stage_radix7(
                                    &src32,
                                    &mut aos_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                            }
                            8 => {
                                backend_f32::stage_radix8(
                                    &src32,
                                    &mut avx2_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                                crate::kernels::avx512_aos::backend_aos_f32::stage_radix8(
                                    &src32,
                                    &mut aos_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                            }
                            16 => {
                                backend_f32::stage_radix16(
                                    &src32,
                                    &mut avx2_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                                crate::kernels::avx512_aos::backend_aos_f32::stage_radix16(
                                    &src32,
                                    &mut aos_32,
                                    m,
                                    q,
                                    &tw32,
                                    inverse,
                                );
                            }
                            _ => unreachable!(),
                        }
                    }
                    for i in 0..n {
                        let a = unsafe { avx2_32[i].assume_init() };
                        let b = unsafe { aos_32[i].assume_init() };
                        assert_eq!(
                            (a.re.to_bits(), a.im.to_bits()),
                            (b.re.to_bits(), b.im.to_bits()),
                            "f32 AVX2 vs AVX-512F AoS r={radix} m={m} q={q} inv={inverse} i={i}"
                        );
                    }
                }
            }
        }
    }
}
