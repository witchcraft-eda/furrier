//! Unified SIMD Stockham mixed-radix `(2, 3, 4, 5, 7, 8)` and RFFT kernels
//! backed by a zero-cost [`SimdVec`] abstraction.
//!
//! - `aarch64`: mandatory NEON (`f64x2`, `f32x4`), bit-identical to [`super::portable`].
//! - `x86_64`: runtime-dispatched AVX2 + FMA (`f64x4`, `f32x8`), bit-identical to [`super::portable`].
//! - `wasm32` (`+simd128`): 128-bit WebAssembly SIMD (`f64x2`, `f32x4`).

#![deny(unsafe_op_in_unsafe_fn)]

use core::any::TypeId;
use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::portable::{self, cmul_dir, radix7_butterfly, radix8_butterfly};

/// Low-level SIMD real vector supporting deinterleaved complex arithmetic.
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
}

// ============================================================================
// Architecture Backends: aarch64 NEON & x86_64 AVX2+FMA
// ============================================================================

#[cfg(target_arch = "aarch64")]
mod arch_neon {
    use core::arch::aarch64::{
        float32x4_t, float32x4x2_t, float64x2_t, float64x2x2_t, vaddq_f32, vaddq_f64, vcombine_f32,
        vdupq_n_f32, vdupq_n_f64, vextq_f32, vextq_f64, vfmaq_f32, vfmaq_f64, vld1_f32, vld1q_f64,
        vld2q_f32, vld2q_f64, vmulq_f32, vmulq_f64, vnegq_f32, vnegq_f64, vrev64q_f32, vst2q_f32,
        vst2q_f64, vsubq_f32, vsubq_f64, vtrn1q_f64, vtrn2q_f64, vuzp1q_f32, vuzp2q_f32,
    };
    use core::mem::MaybeUninit;

    use broomstick_complex::Complex;

    use super::SimdVec;

    #[derive(Clone, Copy)]
    pub(crate) struct NeonF64x2(float64x2_t);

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
    }

    #[derive(Clone, Copy)]
    pub(crate) struct NeonF32x4(float32x4_t);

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
    }
}

#[cfg(target_arch = "x86_64")]
mod arch_avx2 {
    use core::arch::x86_64::{
        __m256, __m256d, _mm256_add_pd, _mm256_add_ps, _mm256_castpd_ps, _mm256_castps_pd,
        _mm256_fmadd_pd, _mm256_fmadd_ps, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_mul_pd,
        _mm256_mul_ps, _mm256_permute4x64_pd, _mm256_permutevar8x32_ps, _mm256_set1_pd,
        _mm256_set1_ps, _mm256_setr_epi32, _mm256_shuffle_ps, _mm256_storeu_pd, _mm256_storeu_ps,
        _mm256_sub_pd, _mm256_sub_ps, _mm256_unpackhi_pd, _mm256_unpackhi_ps, _mm256_unpacklo_pd,
        _mm256_unpacklo_ps, _mm256_xor_pd, _mm256_xor_ps,
    };
    use core::mem::MaybeUninit;

    use broomstick_complex::Complex;

    use super::SimdVec;

    #[derive(Clone, Copy)]
    pub(crate) struct Avx2F64x4(__m256d);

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
    }

    #[derive(Clone, Copy)]
    pub(crate) struct Avx2F32x8(__m256);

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
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod arch_wasm {
    use core::arch::wasm32::{
        f32x4_add, f32x4_mul, f32x4_neg, f32x4_splat, f32x4_sub, f64x2_add, f64x2_mul, f64x2_neg,
        f64x2_splat, f64x2_sub, u32x4_shuffle, u64x2_shuffle, v128, v128_load, v128_store,
    };
    use core::mem::MaybeUninit;

    use broomstick_complex::Complex;

    use super::SimdVec;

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
    }
}

// ============================================================================
// Macro-Instantiated Stockham + RFFT + Pointwise Kernels
// ============================================================================
// Instantiating per backend lets `#[target_feature(enable = "avx2,fma")]` sit
// directly on every x86_64 kernel entrypoint so LLVM inlines all intrinsics.

macro_rules! define_simd_backend {
    ($mod_name:ident, $vec:ident, $scalar:ty $(, #[target_feature(enable = $feat:literal)])?) => {
        mod $mod_name {
            use core::mem::MaybeUninit;

            use broomstick_complex::Complex;
            use broomstick_core::{Float, One, Zero};

            use super::{SimdVec, cmul_dir, portable, radix7_butterfly, radix8_butterfly};
            use super::$vec as V;

            type S = $scalar;

            #[inline]
            $(#[target_feature(enable = $feat)])?
            unsafe fn cmul_v(ar: V, ai: V, br: V, bi: V, inverse: bool) -> (V, V) {
                unsafe {
                    if inverse {
                        // a * conj(b) = (ar*br + ai*bi) + i*(ai*br - ar*bi)
                        let re = ar.fmadd(br, ai.mul(bi));
                        let im = ai.fmadd(br, ar.mul(bi).neg());
                        (re, im)
                    } else {
                        // a * b = (ar*br - ai*bi) + i*(ar*bi + ai*br)
                        let re = ar.fmadd(br, ai.mul(bi).neg());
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
                    let i1r = u1i.neg();
                    let i1i = u1r;

                    let u2r = neg_s1.fmadd(t4r, s2.mul(t3r));
                    let u2i = neg_s1.fmadd(t4i, s2.mul(t3i));
                    let i2r = u2i.neg();
                    let i2i = u2r;

                    [
                        (v[0].0.add(t1r.add(t2r)), v[0].1.add(t1i.add(t2i))),
                        (r1r.add(i1r), r1i.add(i1i)),
                        (r2r.add(i2r), r2i.add(i2i)),
                        (r2r.sub(i2r), r2i.sub(i2i)),
                        (r1r.sub(i1r), r1i.sub(i1i)),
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

                    let i1r = u1i.neg();
                    let i2r = u2i.neg();
                    let i3r = u3i.neg();

                    [
                        (
                            v[0].0.add(t1r.add(t2r).add(t3r)),
                            v[0].1.add(t1i.add(t2i).add(t3i)),
                        ),
                        (r1r.add(i1r), r1i.add(u1r)),
                        (r2r.add(i2r), r2i.add(u2r)),
                        (r3r.add(i3r), r3i.add(u3r)),
                        (r3r.sub(i3r), r3i.sub(u3r)),
                        (r2r.sub(i2r), r2i.sub(u2r)),
                        (r1r.sub(i1r), r1i.sub(u1r)),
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
                            let (w1r, w1i) = V::gather_complex::<2>(tp.add(2 * j));
                            let (w2r, w2i) = V::gather_complex::<2>(tp.add(2 * j + 1));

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
                            let v1 = cmul_dir(src[3 * j + 1], twiddles[2 * j], inverse);
                            let v2 = cmul_dir(src[3 * j + 2], twiddles[2 * j + 1], inverse);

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

                            let (w1r, w1i) = V::gather_complex::<3>(tp.add(3 * j));
                            let (w2r, w2i) = V::gather_complex::<3>(tp.add(3 * j + 1));
                            let (w3r, w3i) = V::gather_complex::<3>(tp.add(3 * j + 2));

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
                            let v1 = cmul_dir(src[b + 1], twiddles[3 * j], inverse);
                            let v2 = cmul_dir(src[b + 2], twiddles[3 * j + 1], inverse);
                            let v3 = cmul_dir(src[b + 3], twiddles[3 * j + 2], inverse);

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
                            for t in 1..5 {
                                let (xr, xi) = V::gather_complex::<5>(sp.add(5 * j + t));
                                let (wr, wi) = V::gather_complex::<4>(tp.add(4 * j + t - 1));
                                v[t] = cmul_v(xr, xi, wr, wi, inverse);
                            }

                            let y = bfly5_v(v, c1, c2, s1, s2, neg_s1);

                            for (t, &(yr, yi)) in y.iter().enumerate() {
                                V::store_complex(dp.add(t * m + j), yr, yi);
                            }
                            j += l;
                        }

                        while j < m {
                            let b = 5 * j;
                            let tb = 4 * j;
                            let y = portable::radix5_butterfly(
                                src[b],
                                cmul_dir(src[b + 1], twiddles[tb], inverse),
                                cmul_dir(src[b + 2], twiddles[tb + 1], inverse),
                                cmul_dir(src[b + 3], twiddles[tb + 2], inverse),
                                cmul_dir(src[b + 4], twiddles[tb + 3], inverse),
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
                                let (wr, wi) = V::gather_complex::<6>(tp.add(6 * j + t - 1));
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
                            let tb = 6 * j;
                            let y = radix7_butterfly(
                                src[b],
                                cmul_dir(src[b + 1], twiddles[tb], inverse),
                                cmul_dir(src[b + 2], twiddles[tb + 1], inverse),
                                cmul_dir(src[b + 3], twiddles[tb + 2], inverse),
                                cmul_dir(src[b + 4], twiddles[tb + 3], inverse),
                                cmul_dir(src[b + 5], twiddles[tb + 4], inverse),
                                cmul_dir(src[b + 6], twiddles[tb + 5], inverse),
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
                                let (wr, wi) = V::gather_complex::<7>(tp.add(7 * j + t - 1));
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
                            let tb = 7 * j;
                            let y = radix8_butterfly(
                                src[b],
                                cmul_dir(src[b + 1], twiddles[tb], inverse),
                                cmul_dir(src[b + 2], twiddles[tb + 1], inverse),
                                cmul_dir(src[b + 3], twiddles[tb + 2], inverse),
                                cmul_dir(src[b + 4], twiddles[tb + 3], inverse),
                                cmul_dir(src[b + 5], twiddles[tb + 4], inverse),
                                cmul_dir(src[b + 6], twiddles[tb + 5], inverse),
                                cmul_dir(src[b + 7], twiddles[tb + 6], inverse),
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
        }
    };
}

#[cfg(target_arch = "aarch64")]
use arch_neon::{NeonF32x4, NeonF64x2};
#[cfg(target_arch = "aarch64")]
define_simd_backend!(backend_f64, NeonF64x2, f64);
#[cfg(target_arch = "aarch64")]
define_simd_backend!(backend_f32, NeonF32x4, f32);

#[cfg(target_arch = "x86_64")]
use arch_avx2::{Avx2F32x8, Avx2F64x4};
#[cfg(target_arch = "x86_64")]
define_simd_backend!(backend_f64, Avx2F64x4, f64, #[target_feature(enable = "avx2,fma")]);
#[cfg(target_arch = "x86_64")]
define_simd_backend!(backend_f32, Avx2F32x8, f32, #[target_feature(enable = "avx2,fma")]);

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use arch_wasm::{WasmF32x4, WasmF64x2};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
define_simd_backend!(backend_f64, WasmF64x2, f64);
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
define_simd_backend!(backend_f32, WasmF32x4, f32);

#[inline(always)]
fn simd_available() -> bool {
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    {
        true
    }

    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }

    #[cfg(all(target_arch = "x86_64", not(feature = "std")))]
    {
        cfg!(all(target_feature = "avx2", target_feature = "fma"))
    }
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

                    backend_f64::$backend_fn(src, dst, m, q, tw, inverse);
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

                    backend_f32::$backend_fn(src, dst, m, q, tw, inverse);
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

            backend_f64::rfft_unpack_even_in_place(d, tw);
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

            backend_f32::rfft_unpack_even_in_place(d, tw);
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

            backend_f64::rfft_pack_even(s, tw, b, scale.map(Float::to_f64));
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

            backend_f32::rfft_pack_even(s, tw, b, scale.map(|v| v.to_f64() as f32));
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

            backend_f64::cmul_slice_dir(d, tw, inverse);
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

            backend_f32::cmul_slice_dir(d, tw, inverse);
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

            backend_f64::scale_slice(d, scale.to_f64());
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

            backend_f32::scale_slice(d, scale.to_f64() as f32);
        }
        return true;
    }

    false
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

    fn make_twiddles<F: Float>(radix: usize, m: usize) -> Vec<Complex<F>> {
        let rm = radix * m;
        let mut tw = Vec::with_capacity((radix - 1) * m);

        for j in 0..m {
            for t in 1..radix {
                tw.push(twiddle(t * j, rm, false));
            }
        }

        tw
    }

    #[test]
    fn simd_radix2_3_4_5_7_8_are_bit_identical_to_portable() {
        if !simd_available() {
            return;
        }

        for &(m, q) in &[(1usize, 13usize), (11, 1), (9, 7), (8, 8)] {
            for inverse in [false, true] {
                for &radix in &[2usize, 3, 4, 5, 7, 8] {
                    let n = radix * m * q;
                    let src64 = make_input::<f64>(n);
                    let tw64 = make_twiddles::<f64>(radix, m);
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
                    let tw32 = make_twiddles::<f32>(radix, m);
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
}
