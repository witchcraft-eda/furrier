//! Native runtime-detected AVX-512F interleaved-complex (`AoS`) FFT kernels for Zen 5 / x86_64.
//!
//! Uses 512-bit ZMM interleaved complex arithmetic (`4 x Complex<f64>` and `8 x Complex<f32>` per
//! register) backed by:
//! - `_mm512_fmaddsub_pd` / `_mm512_fmsubadd_pd` and `_mm512_fmaddsub_ps` / `_mm512_fmsubadd_ps`
//!   for zero-deinterleave complex multiplications and radix-4/5/7/8/16 butterflies (bit-identical
//!   to [`super::portable`] on all Stockham stages and RFFT pack/unpack).
//! - `_mm512_permutex2var_pd` / `_mm512_permutex2var_ps` and `_mm512_shuffle_f64x2` for
//!   in-register strided deinterleaving (`q == 1` final stages) and 4x4 / 8x8 transposes.
//! - Zero-scratch in-register small-N codelets (`N = 16, 32, 64, 128` C2C and `N = 16..=256`
//!   RFFT/IRFFT) plus direct transpose-free 2D column FFTs (`rows in {2, 4, 8, 16, 32, 64}`).

#![deny(unsafe_op_in_unsafe_fn)]

use core::any::TypeId;
use core::arch::x86_64::{
    __m256, __m512, __m512d, __mmask8, __mmask16, _mm256_add_ps, _mm256_castpd_ps,
    _mm256_castps_pd, _mm256_fmaddsub_ps, _mm256_fmsubadd_ps, _mm256_loadu_ps,
    _mm256_mask_storeu_pd, _mm256_mask_storeu_ps, _mm256_movehdup_ps, _mm256_moveldup_ps,
    _mm256_mul_ps, _mm256_permute_ps, _mm256_permute2f128_pd, _mm256_set1_pd, _mm256_set1_ps,
    _mm256_setr_ps, _mm256_storeu_pd, _mm256_storeu_ps, _mm256_sub_ps, _mm256_unpackhi_pd,
    _mm256_unpacklo_pd, _mm256_xor_pd, _mm256_xor_ps, _mm512_add_pd, _mm512_add_ps,
    _mm512_castpd_ps, _mm512_castpd512_pd256, _mm512_castps_pd, _mm512_castps512_ps256,
    _mm512_extractf32x8_ps, _mm512_extractf64x4_pd, _mm512_fmadd_pd, _mm512_fmadd_ps,
    _mm512_fmaddsub_pd, _mm512_fmaddsub_ps, _mm512_fmsubadd_pd, _mm512_fmsubadd_ps,
    _mm512_loadu_pd, _mm512_loadu_ps, _mm512_mask_storeu_pd, _mm512_mask_storeu_ps,
    _mm512_maskz_loadu_pd, _mm512_maskz_loadu_ps, _mm512_movedup_pd, _mm512_movehdup_ps,
    _mm512_moveldup_ps, _mm512_mul_pd, _mm512_mul_ps, _mm512_permute_pd, _mm512_permute_ps,
    _mm512_permutex2var_pd, _mm512_permutexvar_pd, _mm512_permutexvar_ps, _mm512_set1_pd,
    _mm512_set1_ps, _mm512_setr_epi32, _mm512_setr_epi64, _mm512_setr_pd, _mm512_setr_ps,
    _mm512_shuffle_f64x2, _mm512_storeu_pd, _mm512_storeu_ps, _mm512_sub_pd, _mm512_sub_ps,
};
use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::portable::{self, cmul_dir, radix7_butterfly, radix8_butterfly, radix16_butterfly};
use super::simd::{arch_avx512::transpose_8x8_f64, avx512f_available, avx512vl_available};

// ============================================================================
// Interleaved Complex ZMM Abstraction (`Avx512C64x4` & `Avx512C32x8`)
// ============================================================================

trait Avx512ComplexVec: Copy {
    type Scalar: Float;
    type Mask: Copy;
    const CLANES: usize;

    /// Build a write/load opmask covering the first `rem` complex lanes (`0 <= rem < CLANES`).
    fn tail_mask(rem: usize) -> Self::Mask;

    unsafe fn load(ptr: *const Complex<Self::Scalar>) -> Self;
    unsafe fn store(ptr: *mut MaybeUninit<Complex<Self::Scalar>>, v: Self);
    unsafe fn load_masked(ptr: *const Complex<Self::Scalar>, mask: Self::Mask) -> Self;
    unsafe fn store_masked(ptr: *mut MaybeUninit<Complex<Self::Scalar>>, v: Self, mask: Self::Mask);
    unsafe fn load_rev(ptr: *const Complex<Self::Scalar>) -> Self;
    unsafe fn store_rev(ptr: *mut MaybeUninit<Complex<Self::Scalar>>, v: Self);

    unsafe fn splat_real(v: Self::Scalar) -> Self;
    unsafe fn splat_pair(even: Self::Scalar, odd: Self::Scalar) -> Self;
    unsafe fn splat_complex(z: Complex<Self::Scalar>) -> Self;

    unsafe fn add(self, rhs: Self) -> Self;
    unsafe fn sub(self, rhs: Self) -> Self;
    unsafe fn mul(self, rhs: Self) -> Self;
    unsafe fn fmadd(self, b: Self, c: Self) -> Self;
    /// Even lanes: `self * b - c`, odd lanes: `self * b + c`.
    unsafe fn fmaddsub(self, b: Self, c: Self) -> Self;
    /// Even lanes: `self * b + c`, odd lanes: `self * b - c`.
    unsafe fn fmsubadd(self, b: Self, c: Self) -> Self;

    unsafe fn swap_re_im(self) -> Self;
    unsafe fn dup_re(self) -> Self;
    unsafe fn dup_im(self) -> Self;

    unsafe fn load_deinterleaved2(ptr: *const Complex<Self::Scalar>) -> [Self; 2];
    unsafe fn load_deinterleaved3(ptr: *const Complex<Self::Scalar>) -> [Self; 3];
    unsafe fn load_deinterleaved4(ptr: *const Complex<Self::Scalar>) -> [Self; 4];
    unsafe fn load_deinterleaved5(ptr: *const Complex<Self::Scalar>) -> [Self; 5];
    unsafe fn load_deinterleaved7(ptr: *const Complex<Self::Scalar>) -> [Self; 7];
    unsafe fn load_deinterleaved8(ptr: *const Complex<Self::Scalar>) -> [Self; 8];
    unsafe fn load_deinterleaved16(ptr: *const Complex<Self::Scalar>) -> [Self; 16];
}

/// In-register 4x4 transpose of 128-bit (`Complex<f64>`) lanes across 4 ZMM registers.
#[inline]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn transpose_4x4_c64(r: [__m512d; 4]) -> [__m512d; 4] {
    let t0 = _mm512_shuffle_f64x2::<0x44>(r[0], r[1]);
    let t1 = _mm512_shuffle_f64x2::<0xEE>(r[0], r[1]);
    let t2 = _mm512_shuffle_f64x2::<0x44>(r[2], r[3]);
    let t3 = _mm512_shuffle_f64x2::<0xEE>(r[2], r[3]);

    [
        _mm512_shuffle_f64x2::<0x88>(t0, t2),
        _mm512_shuffle_f64x2::<0xDD>(t0, t2),
        _mm512_shuffle_f64x2::<0x88>(t1, t3),
        _mm512_shuffle_f64x2::<0xDD>(t1, t3),
    ]
}

/// In-register 8x8 transpose of 64-bit (`Complex<f32>`) lanes across 8 ZMM registers.
#[inline]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn transpose_8x8_c32(r: [__m512; 8]) -> [__m512; 8] {
    let d = [
        _mm512_castps_pd(r[0]),
        _mm512_castps_pd(r[1]),
        _mm512_castps_pd(r[2]),
        _mm512_castps_pd(r[3]),
        _mm512_castps_pd(r[4]),
        _mm512_castps_pd(r[5]),
        _mm512_castps_pd(r[6]),
        _mm512_castps_pd(r[7]),
    ];
    // SAFETY: `avx512f` is enabled on this function.
    let t = unsafe { transpose_8x8_f64(d) };
    [
        _mm512_castpd_ps(t[0]),
        _mm512_castpd_ps(t[1]),
        _mm512_castpd_ps(t[2]),
        _mm512_castpd_ps(t[3]),
        _mm512_castpd_ps(t[4]),
        _mm512_castpd_ps(t[5]),
        _mm512_castpd_ps(t[6]),
        _mm512_castpd_ps(t[7]),
    ]
}

/// Extract 4 complex `f64` elements `[off, off+S, off+2S, off+3S]` from contiguous ZMMs `zs`.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn gather_c64_from_zmms<const S: usize>(zs: &[__m512d], off: usize) -> __m512d {
    let i0 = off;
    let i1 = off + S;
    let i2 = off + 2 * S;
    let i3 = off + 3 * S;

    let (z0, l0) = (zs[i0 / 4], ((i0 % 4) * 2) as i64);
    let (z1, l1) = (zs[i1 / 4], ((i1 % 4) * 2) as i64);
    let (z2, l2) = (zs[i2 / 4], ((i2 % 4) * 2) as i64);
    let (z3, l3) = (zs[i3 / 4], ((i3 % 4) * 2) as i64);

    let lo = _mm512_permutex2var_pd(
        z0,
        _mm512_setr_epi64(l0, l0 + 1, 8 + l1, 9 + l1, 0, 1, 0, 1),
        z1,
    );
    let hi = _mm512_permutex2var_pd(
        z2,
        _mm512_setr_epi64(l2, l2 + 1, 8 + l3, 9 + l3, 0, 1, 0, 1),
        z3,
    );
    _mm512_shuffle_f64x2::<0x44>(lo, hi)
}

/// Extract 8 complex `f32` elements (viewed as 64-bit `f64` lanes) `[off + k*S for k in 0..8]`
/// from contiguous ZMMs `zs`.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn gather_c32_from_zmms<const S: usize>(zs: &[__m512d], off: usize) -> __m512 {
    let idx = [
        off,
        off + S,
        off + 2 * S,
        off + 3 * S,
        off + 4 * S,
        off + 5 * S,
        off + 6 * S,
        off + 7 * S,
    ];

    let p01 = _mm512_permutex2var_pd(
        zs[idx[0] / 8],
        _mm512_setr_epi64(
            (idx[0] % 8) as i64,
            8 + (idx[1] % 8) as i64,
            0,
            0,
            0,
            0,
            0,
            0,
        ),
        zs[idx[1] / 8],
    );
    let p23 = _mm512_permutex2var_pd(
        zs[idx[2] / 8],
        _mm512_setr_epi64(
            (idx[2] % 8) as i64,
            8 + (idx[3] % 8) as i64,
            0,
            0,
            0,
            0,
            0,
            0,
        ),
        zs[idx[3] / 8],
    );
    let p45 = _mm512_permutex2var_pd(
        zs[idx[4] / 8],
        _mm512_setr_epi64(
            (idx[4] % 8) as i64,
            8 + (idx[5] % 8) as i64,
            0,
            0,
            0,
            0,
            0,
            0,
        ),
        zs[idx[5] / 8],
    );
    let p67 = _mm512_permutex2var_pd(
        zs[idx[6] / 8],
        _mm512_setr_epi64(
            (idx[6] % 8) as i64,
            8 + (idx[7] % 8) as i64,
            0,
            0,
            0,
            0,
            0,
            0,
        ),
        zs[idx[7] / 8],
    );

    let merge = _mm512_setr_epi64(0, 1, 8, 9, 0, 0, 0, 0);
    let lo4 = _mm512_permutex2var_pd(p01, merge, p23);
    let hi4 = _mm512_permutex2var_pd(p45, merge, p67);
    _mm512_castpd_ps(_mm512_shuffle_f64x2::<0x44>(lo4, hi4))
}

#[derive(Clone, Copy)]
struct Avx512C64x4(__m512d);

impl Avx512ComplexVec for Avx512C64x4 {
    type Scalar = f64;
    type Mask = __mmask8;
    const CLANES: usize = 4;

    #[inline]
    fn tail_mask(rem: usize) -> __mmask8 {
        debug_assert!(rem < Self::CLANES);
        ((1u16 << (2 * rem)) - 1) as __mmask8
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load(ptr: *const Complex<f64>) -> Self {
        // SAFETY: caller guarantees `ptr` is valid for 4 `Complex<f64>` (8 `f64`s).
        Self(unsafe { _mm512_loadu_pd(ptr.cast::<f64>()) })
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn store(ptr: *mut MaybeUninit<Complex<f64>>, v: Self) {
        // SAFETY: caller guarantees `ptr` is valid to write 4 `Complex<f64>` (8 `f64`s).
        unsafe { _mm512_storeu_pd(ptr.cast::<f64>(), v.0) };
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_masked(ptr: *const Complex<f64>, mask: __mmask8) -> Self {
        // SAFETY: caller guarantees `ptr` is valid for all lanes enabled in `mask`; AVX-512 suppresses faults on masked-off lanes.
        Self(unsafe { _mm512_maskz_loadu_pd(mask, ptr.cast::<f64>()) })
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn store_masked(ptr: *mut MaybeUninit<Complex<f64>>, v: Self, mask: __mmask8) {
        // SAFETY: caller guarantees `ptr` is valid to write all lanes enabled in `mask`; masked-off lanes are not touched.
        unsafe { _mm512_mask_storeu_pd(ptr.cast::<f64>(), mask, v.0) };
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_rev(ptr: *const Complex<f64>) -> Self {
        // SAFETY: caller guarantees `ptr` is valid for 4 `Complex<f64>`.
        let v = unsafe { _mm512_loadu_pd(ptr.cast::<f64>()) };
        Self(_mm512_shuffle_f64x2::<0x1B>(v, v))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn store_rev(ptr: *mut MaybeUninit<Complex<f64>>, v: Self) {
        let rev = _mm512_shuffle_f64x2::<0x1B>(v.0, v.0);
        // SAFETY: caller guarantees `ptr` is valid to write 4 `Complex<f64>`.
        unsafe { _mm512_storeu_pd(ptr.cast::<f64>(), rev) };
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn splat_real(v: f64) -> Self {
        Self(_mm512_set1_pd(v))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn splat_pair(even: f64, odd: f64) -> Self {
        Self(_mm512_setr_pd(even, odd, even, odd, even, odd, even, odd))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn splat_complex(z: Complex<f64>) -> Self {
        Self(_mm512_setr_pd(
            z.re, z.im, z.re, z.im, z.re, z.im, z.re, z.im,
        ))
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
    unsafe fn fmadd(self, b: Self, c: Self) -> Self {
        Self(_mm512_fmadd_pd(self.0, b.0, c.0))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn fmaddsub(self, b: Self, c: Self) -> Self {
        Self(_mm512_fmaddsub_pd(self.0, b.0, c.0))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn fmsubadd(self, b: Self, c: Self) -> Self {
        Self(_mm512_fmsubadd_pd(self.0, b.0, c.0))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn swap_re_im(self) -> Self {
        Self(_mm512_permute_pd::<0x55>(self.0))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn dup_re(self) -> Self {
        Self(_mm512_movedup_pd(self.0))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn dup_im(self) -> Self {
        Self(_mm512_permute_pd::<0xFF>(self.0))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_deinterleaved2(ptr: *const Complex<f64>) -> [Self; 2] {
        let p = ptr.cast::<f64>();
        // SAFETY: caller guarantees `ptr` is valid for 8 `Complex<f64>` (16 `f64`s).
        let z0 = unsafe { _mm512_loadu_pd(p) };
        let z1 = unsafe { _mm512_loadu_pd(p.add(8)) };
        [
            Self(_mm512_shuffle_f64x2::<0x88>(z0, z1)),
            Self(_mm512_shuffle_f64x2::<0xDD>(z0, z1)),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_deinterleaved3(ptr: *const Complex<f64>) -> [Self; 3] {
        let p = ptr.cast::<f64>();
        // SAFETY: caller guarantees `ptr` is valid for 12 `Complex<f64>` (24 `f64`s).
        let z0 = unsafe { _mm512_loadu_pd(p) };
        let z1 = unsafe { _mm512_loadu_pd(p.add(8)) };
        let z2 = unsafe { _mm512_loadu_pd(p.add(16)) };

        let t0 = _mm512_permutex2var_pd(z0, _mm512_setr_epi64(0, 1, 6, 7, 12, 13, 0, 1), z1);
        let v0 = _mm512_permutex2var_pd(t0, _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 10, 11), z2);

        let t1 = _mm512_permutex2var_pd(z0, _mm512_setr_epi64(2, 3, 8, 9, 14, 15, 0, 1), z1);
        let v1 = _mm512_permutex2var_pd(t1, _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 12, 13), z2);

        let t2 = _mm512_permutex2var_pd(z0, _mm512_setr_epi64(4, 5, 10, 11, 0, 1, 0, 1), z1);
        let v2 = _mm512_permutex2var_pd(t2, _mm512_setr_epi64(0, 1, 2, 3, 8, 9, 14, 15), z2);

        [Self(v0), Self(v1), Self(v2)]
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_deinterleaved4(ptr: *const Complex<f64>) -> [Self; 4] {
        let p = ptr.cast::<f64>();
        // SAFETY: caller guarantees `ptr` is valid for 16 `Complex<f64>` (32 `f64`s).
        let t = unsafe {
            transpose_4x4_c64([
                _mm512_loadu_pd(p),
                _mm512_loadu_pd(p.add(8)),
                _mm512_loadu_pd(p.add(16)),
                _mm512_loadu_pd(p.add(24)),
            ])
        };
        [Self(t[0]), Self(t[1]), Self(t[2]), Self(t[3])]
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_deinterleaved5(ptr: *const Complex<f64>) -> [Self; 5] {
        let p = ptr.cast::<f64>();
        // SAFETY: caller guarantees `ptr` is valid for 20 `Complex<f64>` (40 `f64`s).
        let zs = unsafe {
            [
                _mm512_loadu_pd(p),
                _mm512_loadu_pd(p.add(8)),
                _mm512_loadu_pd(p.add(16)),
                _mm512_loadu_pd(p.add(24)),
                _mm512_loadu_pd(p.add(32)),
            ]
        };
        // SAFETY: `avx512f` is enabled and all indices are within `0..20`.
        unsafe {
            [
                Self(gather_c64_from_zmms::<5>(&zs, 0)),
                Self(gather_c64_from_zmms::<5>(&zs, 1)),
                Self(gather_c64_from_zmms::<5>(&zs, 2)),
                Self(gather_c64_from_zmms::<5>(&zs, 3)),
                Self(gather_c64_from_zmms::<5>(&zs, 4)),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_deinterleaved7(ptr: *const Complex<f64>) -> [Self; 7] {
        let p = ptr.cast::<f64>();
        // SAFETY: caller guarantees `ptr` is valid for 28 `Complex<f64>` (56 `f64`s).
        let zs = unsafe {
            [
                _mm512_loadu_pd(p),
                _mm512_loadu_pd(p.add(8)),
                _mm512_loadu_pd(p.add(16)),
                _mm512_loadu_pd(p.add(24)),
                _mm512_loadu_pd(p.add(32)),
                _mm512_loadu_pd(p.add(40)),
                _mm512_loadu_pd(p.add(48)),
            ]
        };
        // SAFETY: `avx512f` is enabled and all indices are within `0..28`.
        unsafe {
            [
                Self(gather_c64_from_zmms::<7>(&zs, 0)),
                Self(gather_c64_from_zmms::<7>(&zs, 1)),
                Self(gather_c64_from_zmms::<7>(&zs, 2)),
                Self(gather_c64_from_zmms::<7>(&zs, 3)),
                Self(gather_c64_from_zmms::<7>(&zs, 4)),
                Self(gather_c64_from_zmms::<7>(&zs, 5)),
                Self(gather_c64_from_zmms::<7>(&zs, 6)),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_deinterleaved8(ptr: *const Complex<f64>) -> [Self; 8] {
        let p = ptr.cast::<f64>();
        // SAFETY: caller guarantees `ptr` is valid for 32 `Complex<f64>` (64 `f64`s).
        let lo = unsafe {
            transpose_4x4_c64([
                _mm512_loadu_pd(p),
                _mm512_loadu_pd(p.add(16)),
                _mm512_loadu_pd(p.add(32)),
                _mm512_loadu_pd(p.add(48)),
            ])
        };
        let hi = unsafe {
            transpose_4x4_c64([
                _mm512_loadu_pd(p.add(8)),
                _mm512_loadu_pd(p.add(24)),
                _mm512_loadu_pd(p.add(40)),
                _mm512_loadu_pd(p.add(56)),
            ])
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
    #[target_feature(enable = "avx512f")]
    unsafe fn load_deinterleaved16(ptr: *const Complex<f64>) -> [Self; 16] {
        let p = ptr.cast::<f64>();
        // SAFETY: caller guarantees `ptr` is valid for 64 `Complex<f64>` (128 `f64`s).
        let q0 = unsafe {
            transpose_4x4_c64([
                _mm512_loadu_pd(p),
                _mm512_loadu_pd(p.add(32)),
                _mm512_loadu_pd(p.add(64)),
                _mm512_loadu_pd(p.add(96)),
            ])
        };
        let q1 = unsafe {
            transpose_4x4_c64([
                _mm512_loadu_pd(p.add(8)),
                _mm512_loadu_pd(p.add(40)),
                _mm512_loadu_pd(p.add(72)),
                _mm512_loadu_pd(p.add(104)),
            ])
        };
        let q2 = unsafe {
            transpose_4x4_c64([
                _mm512_loadu_pd(p.add(16)),
                _mm512_loadu_pd(p.add(48)),
                _mm512_loadu_pd(p.add(80)),
                _mm512_loadu_pd(p.add(112)),
            ])
        };
        let q3 = unsafe {
            transpose_4x4_c64([
                _mm512_loadu_pd(p.add(24)),
                _mm512_loadu_pd(p.add(56)),
                _mm512_loadu_pd(p.add(88)),
                _mm512_loadu_pd(p.add(120)),
            ])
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
}

#[derive(Clone, Copy)]
struct Avx512C32x8(__m512);

impl Avx512ComplexVec for Avx512C32x8 {
    type Scalar = f32;
    type Mask = __mmask16;
    const CLANES: usize = 8;

    #[inline]
    fn tail_mask(rem: usize) -> __mmask16 {
        debug_assert!(rem < Self::CLANES);
        ((1u32 << (2 * rem)) - 1) as __mmask16
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load(ptr: *const Complex<f32>) -> Self {
        // SAFETY: caller guarantees `ptr` is valid for 8 `Complex<f32>` (16 `f32`s).
        Self(unsafe { _mm512_loadu_ps(ptr.cast::<f32>()) })
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn store(ptr: *mut MaybeUninit<Complex<f32>>, v: Self) {
        // SAFETY: caller guarantees `ptr` is valid to write 8 `Complex<f32>` (16 `f32`s).
        unsafe { _mm512_storeu_ps(ptr.cast::<f32>(), v.0) };
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_masked(ptr: *const Complex<f32>, mask: __mmask16) -> Self {
        // SAFETY: caller guarantees `ptr` is valid for all lanes enabled in `mask`; AVX-512 suppresses faults on masked-off lanes.
        Self(unsafe { _mm512_maskz_loadu_ps(mask, ptr.cast::<f32>()) })
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn store_masked(ptr: *mut MaybeUninit<Complex<f32>>, v: Self, mask: __mmask16) {
        // SAFETY: caller guarantees `ptr` is valid to write all lanes enabled in `mask`; masked-off lanes are not touched.
        unsafe { _mm512_mask_storeu_ps(ptr.cast::<f32>(), mask, v.0) };
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_rev(ptr: *const Complex<f32>) -> Self {
        // SAFETY: caller guarantees `ptr` is valid for 8 `Complex<f32>`.
        let v = unsafe { _mm512_loadu_ps(ptr.cast::<f32>()) };
        let idx = _mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0);
        Self(_mm512_castpd_ps(_mm512_permutexvar_pd(
            idx,
            _mm512_castps_pd(v),
        )))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn store_rev(ptr: *mut MaybeUninit<Complex<f32>>, v: Self) {
        let idx = _mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0);
        let rev = _mm512_castpd_ps(_mm512_permutexvar_pd(idx, _mm512_castps_pd(v.0)));
        // SAFETY: caller guarantees `ptr` is valid to write 8 `Complex<f32>`.
        unsafe { _mm512_storeu_ps(ptr.cast::<f32>(), rev) };
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn splat_real(v: f32) -> Self {
        Self(_mm512_set1_ps(v))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn splat_pair(even: f32, odd: f32) -> Self {
        Self(_mm512_setr_ps(
            even, odd, even, odd, even, odd, even, odd, even, odd, even, odd, even, odd, even, odd,
        ))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn splat_complex(z: Complex<f32>) -> Self {
        Self(_mm512_setr_ps(
            z.re, z.im, z.re, z.im, z.re, z.im, z.re, z.im, z.re, z.im, z.re, z.im, z.re, z.im,
            z.re, z.im,
        ))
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
    unsafe fn fmadd(self, b: Self, c: Self) -> Self {
        Self(_mm512_fmadd_ps(self.0, b.0, c.0))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn fmaddsub(self, b: Self, c: Self) -> Self {
        Self(_mm512_fmaddsub_ps(self.0, b.0, c.0))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn fmsubadd(self, b: Self, c: Self) -> Self {
        Self(_mm512_fmsubadd_ps(self.0, b.0, c.0))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn swap_re_im(self) -> Self {
        Self(_mm512_permute_ps::<0xB1>(self.0))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn dup_re(self) -> Self {
        Self(_mm512_moveldup_ps(self.0))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn dup_im(self) -> Self {
        Self(_mm512_movehdup_ps(self.0))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_deinterleaved2(ptr: *const Complex<f32>) -> [Self; 2] {
        let p = ptr.cast::<f32>();
        // SAFETY: caller guarantees `ptr` is valid for 16 `Complex<f32>` (32 `f32`s).
        let a = _mm512_castps_pd(unsafe { _mm512_loadu_ps(p) });
        let b = _mm512_castps_pd(unsafe { _mm512_loadu_ps(p.add(16)) });
        let idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        [
            Self(_mm512_castpd_ps(_mm512_permutex2var_pd(a, idx_even, b))),
            Self(_mm512_castpd_ps(_mm512_permutex2var_pd(a, idx_odd, b))),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_deinterleaved3(ptr: *const Complex<f32>) -> [Self; 3] {
        let p = ptr.cast::<f32>();
        // SAFETY: caller guarantees `ptr` is valid for 24 `Complex<f32>` (48 `f32`s).
        let a = _mm512_castps_pd(unsafe { _mm512_loadu_ps(p) });
        let b = _mm512_castps_pd(unsafe { _mm512_loadu_ps(p.add(16)) });
        let c = _mm512_castps_pd(unsafe { _mm512_loadu_ps(p.add(32)) });

        let t0 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(0, 3, 6, 9, 12, 15, 0, 0), b);
        let v0 = _mm512_permutex2var_pd(t0, _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 10, 13), c);

        let t1 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(1, 4, 7, 10, 13, 0, 0, 0), b);
        let v1 = _mm512_permutex2var_pd(t1, _mm512_setr_epi64(0, 1, 2, 3, 4, 8, 11, 14), c);

        let t2 = _mm512_permutex2var_pd(a, _mm512_setr_epi64(2, 5, 8, 11, 14, 0, 0, 0), b);
        let v2 = _mm512_permutex2var_pd(t2, _mm512_setr_epi64(0, 1, 2, 3, 4, 9, 12, 15), c);

        [
            Self(_mm512_castpd_ps(v0)),
            Self(_mm512_castpd_ps(v1)),
            Self(_mm512_castpd_ps(v2)),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_deinterleaved4(ptr: *const Complex<f32>) -> [Self; 4] {
        let p = ptr.cast::<f32>();
        // SAFETY: caller guarantees `ptr` is valid for 32 `Complex<f32>` (64 `f32`s).
        let r0 = _mm512_castps_pd(unsafe { _mm512_loadu_ps(p) });
        let r1 = _mm512_castps_pd(unsafe { _mm512_loadu_ps(p.add(16)) });
        let r2 = _mm512_castps_pd(unsafe { _mm512_loadu_ps(p.add(32)) });
        let r3 = _mm512_castps_pd(unsafe { _mm512_loadu_ps(p.add(48)) });

        let idx_ab = _mm512_setr_epi64(0, 4, 8, 12, 1, 5, 9, 13);
        let idx_cd = _mm512_setr_epi64(2, 6, 10, 14, 3, 7, 11, 15);

        let lo0 = _mm512_permutex2var_pd(r0, idx_ab, r1);
        let hi0 = _mm512_permutex2var_pd(r2, idx_ab, r3);
        let lo1 = _mm512_permutex2var_pd(r0, idx_cd, r1);
        let hi1 = _mm512_permutex2var_pd(r2, idx_cd, r3);

        [
            Self(_mm512_castpd_ps(_mm512_shuffle_f64x2::<0x44>(lo0, hi0))),
            Self(_mm512_castpd_ps(_mm512_shuffle_f64x2::<0xEE>(lo0, hi0))),
            Self(_mm512_castpd_ps(_mm512_shuffle_f64x2::<0x44>(lo1, hi1))),
            Self(_mm512_castpd_ps(_mm512_shuffle_f64x2::<0xEE>(lo1, hi1))),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_deinterleaved5(ptr: *const Complex<f32>) -> [Self; 5] {
        let p = ptr.cast::<f32>();
        // SAFETY: caller guarantees `ptr` is valid for 40 `Complex<f32>` (80 `f32`s).
        let zs = unsafe {
            [
                _mm512_castps_pd(_mm512_loadu_ps(p)),
                _mm512_castps_pd(_mm512_loadu_ps(p.add(16))),
                _mm512_castps_pd(_mm512_loadu_ps(p.add(32))),
                _mm512_castps_pd(_mm512_loadu_ps(p.add(48))),
                _mm512_castps_pd(_mm512_loadu_ps(p.add(64))),
            ]
        };
        // SAFETY: `avx512f` is enabled and all indices are within `0..40`.
        unsafe {
            [
                Self(gather_c32_from_zmms::<5>(&zs, 0)),
                Self(gather_c32_from_zmms::<5>(&zs, 1)),
                Self(gather_c32_from_zmms::<5>(&zs, 2)),
                Self(gather_c32_from_zmms::<5>(&zs, 3)),
                Self(gather_c32_from_zmms::<5>(&zs, 4)),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_deinterleaved7(ptr: *const Complex<f32>) -> [Self; 7] {
        let p = ptr.cast::<f32>();
        // SAFETY: caller guarantees `ptr` is valid for 56 `Complex<f32>` (112 `f32`s).
        let zs = unsafe {
            [
                _mm512_castps_pd(_mm512_loadu_ps(p)),
                _mm512_castps_pd(_mm512_loadu_ps(p.add(16))),
                _mm512_castps_pd(_mm512_loadu_ps(p.add(32))),
                _mm512_castps_pd(_mm512_loadu_ps(p.add(48))),
                _mm512_castps_pd(_mm512_loadu_ps(p.add(64))),
                _mm512_castps_pd(_mm512_loadu_ps(p.add(80))),
                _mm512_castps_pd(_mm512_loadu_ps(p.add(96))),
            ]
        };
        // SAFETY: `avx512f` is enabled and all indices are within `0..56`.
        unsafe {
            [
                Self(gather_c32_from_zmms::<7>(&zs, 0)),
                Self(gather_c32_from_zmms::<7>(&zs, 1)),
                Self(gather_c32_from_zmms::<7>(&zs, 2)),
                Self(gather_c32_from_zmms::<7>(&zs, 3)),
                Self(gather_c32_from_zmms::<7>(&zs, 4)),
                Self(gather_c32_from_zmms::<7>(&zs, 5)),
                Self(gather_c32_from_zmms::<7>(&zs, 6)),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_deinterleaved8(ptr: *const Complex<f32>) -> [Self; 8] {
        let p = ptr.cast::<f32>();
        // SAFETY: caller guarantees `ptr` is valid for 64 `Complex<f32>` (128 `f32`s).
        let t = unsafe {
            transpose_8x8_c32([
                _mm512_loadu_ps(p),
                _mm512_loadu_ps(p.add(16)),
                _mm512_loadu_ps(p.add(32)),
                _mm512_loadu_ps(p.add(48)),
                _mm512_loadu_ps(p.add(64)),
                _mm512_loadu_ps(p.add(80)),
                _mm512_loadu_ps(p.add(96)),
                _mm512_loadu_ps(p.add(112)),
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
    unsafe fn load_deinterleaved16(ptr: *const Complex<f32>) -> [Self; 16] {
        let p = ptr.cast::<f32>();
        // SAFETY: caller guarantees `ptr` is valid for 128 `Complex<f32>` (256 `f32`s).
        let lo = unsafe {
            transpose_8x8_c32([
                _mm512_loadu_ps(p),
                _mm512_loadu_ps(p.add(32)),
                _mm512_loadu_ps(p.add(64)),
                _mm512_loadu_ps(p.add(96)),
                _mm512_loadu_ps(p.add(128)),
                _mm512_loadu_ps(p.add(160)),
                _mm512_loadu_ps(p.add(192)),
                _mm512_loadu_ps(p.add(224)),
            ])
        };
        let hi = unsafe {
            transpose_8x8_c32([
                _mm512_loadu_ps(p.add(16)),
                _mm512_loadu_ps(p.add(48)),
                _mm512_loadu_ps(p.add(80)),
                _mm512_loadu_ps(p.add(112)),
                _mm512_loadu_ps(p.add(144)),
                _mm512_loadu_ps(p.add(176)),
                _mm512_loadu_ps(p.add(208)),
                _mm512_loadu_ps(p.add(240)),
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
}

// ============================================================================
// Macro-Instantiated Interleaved AVX-512F Kernels (`f64` & `f32`)
// ============================================================================

macro_rules! define_avx512_aos_backend {
    ($mod_name:ident, $vec:ident, $scalar:ty) => {
        pub(super) mod $mod_name {
            use core::mem::MaybeUninit;

            use broomstick_complex::Complex;
            use broomstick_core::{Float, One, Zero};

            use super::$vec as V;
            use super::{
                Avx512ComplexVec, cmul_dir, portable, radix7_butterfly, radix8_butterfly,
                radix16_butterfly,
            };

            type S = $scalar;

            /// Bit-identical interleaved complex multiply `a * w` (forward) or `a * conj(w)` (inverse).
            #[inline]
            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn cmul_c(a: V, w: V, inverse: bool) -> V {
                // SAFETY: `avx512f` is enabled on this function.
                unsafe {
                    if inverse {
                        // Even: fma(ar, wr, +(ai * wi)), Odd: fma(ai, wr, -(ar * wi))
                        a.fmsubadd(w.dup_re(), a.swap_re_im().mul(w.dup_im()))
                    } else {
                        // Even: fma(ar, wr, -(ai * wi)), Odd: fma(ar, wi, +(ai * wr))
                        a.dup_re().fmaddsub(w, a.dup_im().mul(w.swap_re_im()))
                    }
                }
            }

            #[inline]
            #[target_feature(enable = "avx512f")]
            unsafe fn cmul_const_fwd(a: V, w_vec: V, w_swap: V) -> V {
                // SAFETY: `avx512f` is enabled on this function.
                unsafe { a.dup_re().fmaddsub(w_vec, a.dup_im().mul(w_swap)) }
            }

            #[inline]
            #[target_feature(enable = "avx512f")]
            unsafe fn cmul_const_inv(a: V, wr_dup: V, wi_dup: V) -> V {
                // SAFETY: `avx512f` is enabled on this function.
                unsafe { a.fmsubadd(wr_dup, a.swap_re_im().mul(wi_dup)) }
            }

            #[inline]
            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn bfly4_c(
                v0: V,
                v1: V,
                v2: V,
                v3: V,
                one: V,
                inverse: bool,
            ) -> [V; 4] {
                // SAFETY: `avx512f` is enabled on this function.
                unsafe {
                    let t0 = v0.add(v2);
                    let t1 = v0.sub(v2);
                    let t2 = v1.add(v3);
                    let t3 = v1.sub(v3);
                    let t3s = t3.swap_re_im();

                    let y0 = t0.add(t2);
                    let y2 = t0.sub(t2);
                    let (y1, y3) = if inverse {
                        (t1.fmaddsub(one, t3s), t1.fmsubadd(one, t3s))
                    } else {
                        (t1.fmsubadd(one, t3s), t1.fmaddsub(one, t3s))
                    };

                    [y0, y1, y2, y3]
                }
            }

            #[inline]
            #[target_feature(enable = "avx512f")]
            unsafe fn bfly3_c(v0: V, v1: V, v2: V, neg_half: V, s_alt: V) -> [V; 3] {
                // SAFETY: `avx512f` is enabled on this function.
                unsafe {
                    let t1 = v1.add(v2);
                    let t2 = v1.sub(v2);
                    let m1 = neg_half.fmadd(t1, v0);
                    let m2 = s_alt.mul(t2.swap_re_im());

                    [v0.add(t1), m1.add(m2), m1.sub(m2)]
                }
            }

            #[inline]
            #[target_feature(enable = "avx512f")]
            #[allow(clippy::too_many_arguments)]
            unsafe fn bfly5_c(v: [V; 5], c1: V, c2: V, s1: V, s2: V, neg_s1: V, one: V) -> [V; 5] {
                // SAFETY: `avx512f` is enabled on this function.
                unsafe {
                    let t1 = v[1].add(v[4]);
                    let t2 = v[2].add(v[3]);
                    let t3 = v[1].sub(v[4]);
                    let t4 = v[2].sub(v[3]);

                    let r1 = c2.fmadd(t2, c1.fmadd(t1, v[0]));
                    let r2 = c1.fmadd(t2, c2.fmadd(t1, v[0]));

                    let u1s = s2.fmadd(t4, s1.mul(t3)).swap_re_im();
                    let u2s = neg_s1.fmadd(t4, s2.mul(t3)).swap_re_im();

                    [
                        v[0].add(t1.add(t2)),
                        r1.fmaddsub(one, u1s),
                        r2.fmaddsub(one, u2s),
                        r2.fmsubadd(one, u2s),
                        r1.fmsubadd(one, u1s),
                    ]
                }
            }

            #[inline]
            #[target_feature(enable = "avx512f")]
            #[allow(clippy::too_many_arguments)]
            unsafe fn bfly7_c(
                v: [V; 7],
                c1: V,
                c2: V,
                c3: V,
                s1: V,
                s2: V,
                s3: V,
                neg_s1: V,
                neg_s3: V,
                one: V,
            ) -> [V; 7] {
                // SAFETY: `avx512f` is enabled on this function.
                unsafe {
                    let t1 = v[1].add(v[6]);
                    let t2 = v[2].add(v[5]);
                    let t3 = v[3].add(v[4]);

                    let d1 = v[1].sub(v[6]);
                    let d2 = v[2].sub(v[5]);
                    let d3 = v[3].sub(v[4]);

                    let r1 = c3.fmadd(t3, c2.fmadd(t2, c1.fmadd(t1, v[0])));
                    let r2 = c1.fmadd(t3, c3.fmadd(t2, c2.fmadd(t1, v[0])));
                    let r3 = c2.fmadd(t3, c1.fmadd(t2, c3.fmadd(t1, v[0])));

                    let u1s = s3.fmadd(d3, s2.fmadd(d2, s1.mul(d1))).swap_re_im();
                    let u2s = neg_s1.fmadd(d3, neg_s3.fmadd(d2, s2.mul(d1))).swap_re_im();
                    let u3s = s2.fmadd(d3, neg_s1.fmadd(d2, s3.mul(d1))).swap_re_im();

                    [
                        v[0].add(t1.add(t2).add(t3)),
                        r1.fmaddsub(one, u1s),
                        r2.fmaddsub(one, u2s),
                        r3.fmaddsub(one, u3s),
                        r3.fmsubadd(one, u3s),
                        r2.fmsubadd(one, u2s),
                        r1.fmsubadd(one, u1s),
                    ]
                }
            }

            #[inline]
            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn bfly8_c(
                v: [V; 8],
                c: V,
                c_alt: V,
                one: V,
                inverse: bool,
            ) -> [V; 8] {
                // SAFETY: `avx512f` is enabled on this function.
                unsafe {
                    let e = bfly4_c(v[0], v[2], v[4], v[6], one, inverse);
                    let o = bfly4_c(v[1], v[3], v[5], v[7], one, inverse);

                    let o1s = o[1].swap_re_im();
                    let o2s = o[2].swap_re_im();
                    let o3s = o[3].swap_re_im();

                    if inverse {
                        // u1 = (c*(o1.re - o1.im), c*(o1.im + o1.re))
                        let u1 = c.mul(o[1].fmaddsub(one, o1s));
                        // u3 = (-c*(o3.re + o3.im), c*(o3.re - o3.im)) with c_alt = [-c, c]
                        let u3 = c_alt.mul(o3s.fmsubadd(one, o[3]));

                        [
                            e[0].add(o[0]),
                            e[1].add(u1),
                            e[2].fmaddsub(one, o2s),
                            e[3].add(u3),
                            e[0].sub(o[0]),
                            e[1].sub(u1),
                            e[2].fmsubadd(one, o2s),
                            e[3].sub(u3),
                        ]
                    } else {
                        // u1 = (c*(o1.re + o1.im), c*(o1.im - o1.re))
                        let u1 = c.mul(o[1].fmsubadd(one, o1s));
                        // u3 = (c*(o3.im - o3.re), -c*(o3.re + o3.im)) with c_alt = [c, -c]
                        let u3 = c_alt.mul(o3s.fmaddsub(one, o[3]));

                        [
                            e[0].add(o[0]),
                            e[1].add(u1),
                            e[2].fmsubadd(one, o2s),
                            e[3].add(u3),
                            e[0].sub(o[0]),
                            e[1].sub(u1),
                            e[2].fmaddsub(one, o2s),
                            e[3].sub(u3),
                        ]
                    }
                }
            }

            #[inline]
            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn bfly16_c(v: [V; 16], one: V, inverse: bool) -> [V; 16] {
                // SAFETY: `avx512f` is enabled on this function.
                unsafe {
                    let c8 = S::from_f64(0.923_879_532_511_286_7);
                    let s8 = S::from_f64(0.382_683_432_365_089_8);
                    let sq = S::from_f64(core::f64::consts::FRAC_1_SQRT_2);

                    let c0 = bfly4_c(v[0], v[4], v[8], v[12], one, inverse);
                    let c1 = bfly4_c(v[1], v[5], v[9], v[13], one, inverse);
                    let c2 = bfly4_c(v[2], v[6], v[10], v[14], one, inverse);
                    let c3 = bfly4_c(v[3], v[7], v[11], v[15], one, inverse);

                    let (w1, w2, w3, w6, w9) = if inverse {
                        (
                            Complex::new(c8, s8),
                            Complex::new(sq, sq),
                            Complex::new(s8, c8),
                            Complex::new(-sq, sq),
                            Complex::new(-c8, -s8),
                        )
                    } else {
                        (
                            Complex::new(c8, -s8),
                            Complex::new(sq, -sq),
                            Complex::new(s8, -c8),
                            Complex::new(-sq, -sq),
                            Complex::new(-c8, s8),
                        )
                    };

                    let w1_v = V::splat_complex(w1);
                    let w1_s = w1_v.swap_re_im();
                    let w2_v = V::splat_complex(w2);
                    let w2_s = w2_v.swap_re_im();
                    let w3_v = V::splat_complex(w3);
                    let w3_s = w3_v.swap_re_im();
                    let w6_v = V::splat_complex(w6);
                    let w6_s = w6_v.swap_re_im();
                    let w9_v = V::splat_complex(w9);
                    let w9_s = w9_v.swap_re_im();

                    let m11 = cmul_const_fwd(c1[1], w1_v, w1_s);
                    let m21 = cmul_const_fwd(c2[1], w2_v, w2_s);
                    let m31 = cmul_const_fwd(c3[1], w3_v, w3_s);

                    let m12 = cmul_const_fwd(c1[2], w2_v, w2_s);
                    let zero = V::splat_real(S::ZERO);
                    let m22 = if inverse {
                        zero.fmaddsub(one, c2[2].swap_re_im())
                    } else {
                        zero.fmsubadd(one, c2[2].swap_re_im())
                    };
                    let m32 = cmul_const_fwd(c3[2], w6_v, w6_s);

                    let m13 = cmul_const_fwd(c1[3], w3_v, w3_s);
                    let m23 = cmul_const_fwd(c2[3], w6_v, w6_s);
                    let m33 = cmul_const_fwd(c3[3], w9_v, w9_s);

                    let r0 = bfly4_c(c0[0], c1[0], c2[0], c3[0], one, inverse);
                    let r1 = bfly4_c(c0[1], m11, m21, m31, one, inverse);
                    let r2 = bfly4_c(c0[2], m12, m22, m32, one, inverse);
                    let r3 = bfly4_c(c0[3], m13, m23, m33, one, inverse);

                    [
                        r0[0], r1[0], r2[0], r3[0], r0[1], r1[1], r2[1], r3[1], r0[2], r1[2],
                        r2[2], r3[2], r0[3], r1[3], r2[3], r3[3],
                    ]
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(crate) unsafe fn stage_radix2(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 2 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= m);

                let l = V::CLANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                // SAFETY: bounds asserted above; `avx512f` enabled.
                unsafe {
                    if m == 1 {
                        let mut p = 0;
                        while p + 2 * l <= q {
                            let a0 = V::load(sp.add(p));
                            let b0 = V::load(sp.add(q + p));
                            let a1 = V::load(sp.add(p + l));
                            let b1 = V::load(sp.add(q + p + l));
                            V::store(dp.add(p), a0.add(b0));
                            V::store(dp.add(q + p), a0.sub(b0));
                            V::store(dp.add(p + l), a1.add(b1));
                            V::store(dp.add(q + p + l), a1.sub(b1));
                            p += 2 * l;
                        }
                        while p + l <= q {
                            let a = V::load(sp.add(p));
                            let b = V::load(sp.add(q + p));
                            V::store(dp.add(p), a.add(b));
                            V::store(dp.add(q + p), a.sub(b));
                            p += l;
                        }
                        if p < q {
                            let mask = V::tail_mask(q - p);
                            let a = V::load_masked(sp.add(p), mask);
                            let b = V::load_masked(sp.add(q + p), mask);
                            V::store_masked(dp.add(p), a.add(b), mask);
                            V::store_masked(dp.add(q + p), a.sub(b), mask);
                        }
                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let [a, b] = V::load_deinterleaved2(sp.add(2 * j));
                            let w = V::load(tp.add(j));
                            let t = cmul_c(b, w, inverse);
                            V::store(dp.add(j), a.add(t));
                            V::store(dp.add(m + j), a.sub(t));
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
                    let tail_rem = q % l;
                    let tail_mask = V::tail_mask(tail_rem);

                    if inverse {
                        for (j, &w) in twiddles.iter().enumerate().take(m) {
                            let wr = V::splat_real(w.re);
                            let wi = V::splat_real(w.im);
                            let sb = j * stride;
                            let d0 = j * q;
                            let d1 = qm + d0;

                            let mut p = 0;
                            while p + l <= q {
                                let a = V::load(sp.add(sb + p));
                                let b = V::load(sp.add(sb + q + p));
                                let t = cmul_const_inv(b, wr, wi);
                                V::store(dp.add(d0 + p), a.add(t));
                                V::store(dp.add(d1 + p), a.sub(t));
                                p += l;
                            }
                            if tail_rem != 0 {
                                let a = V::load_masked(sp.add(sb + p), tail_mask);
                                let b = V::load_masked(sp.add(sb + q + p), tail_mask);
                                let t = cmul_const_inv(b, wr, wi);
                                V::store_masked(dp.add(d0 + p), a.add(t), tail_mask);
                                V::store_masked(dp.add(d1 + p), a.sub(t), tail_mask);
                            }
                        }
                    } else {
                        for (j, &w) in twiddles.iter().enumerate().take(m) {
                            let wv = V::splat_complex(w);
                            let ws = wv.swap_re_im();
                            let sb = j * stride;
                            let d0 = j * q;
                            let d1 = qm + d0;

                            let mut p = 0;
                            while p + l <= q {
                                let a = V::load(sp.add(sb + p));
                                let b = V::load(sp.add(sb + q + p));
                                let t = cmul_const_fwd(b, wv, ws);
                                V::store(dp.add(d0 + p), a.add(t));
                                V::store(dp.add(d1 + p), a.sub(t));
                                p += l;
                            }
                            if tail_rem != 0 {
                                let a = V::load_masked(sp.add(sb + p), tail_mask);
                                let b = V::load_masked(sp.add(sb + q + p), tail_mask);
                                let t = cmul_const_fwd(b, wv, ws);
                                V::store_masked(dp.add(d0 + p), a.add(t), tail_mask);
                                V::store_masked(dp.add(d1 + p), a.sub(t), tail_mask);
                            }
                        }
                    }
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(crate) unsafe fn stage_radix3(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 3 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 2 * m);

                let l = V::CLANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                let neg_half_s = S::from_f64(-0.5);
                let sqrt3_2 = S::from_f64(0.866_025_403_784_438_6);
                let s_sc = if inverse { sqrt3_2 } else { -sqrt3_2 };

                // SAFETY: bounds asserted above; `avx512f` enabled.
                unsafe {
                    let neg_half = V::splat_real(neg_half_s);
                    let s_alt = V::splat_pair(-s_sc, s_sc);

                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let v0 = V::load(sp.add(p));
                            let v1 = V::load(sp.add(q + p));
                            let v2 = V::load(sp.add(2 * q + p));
                            let y = bfly3_c(v0, v1, v2, neg_half, s_alt);
                            V::store(dp.add(p), y[0]);
                            V::store(dp.add(q + p), y[1]);
                            V::store(dp.add(2 * q + p), y[2]);
                            p += l;
                        }
                        if p < q {
                            let mask = V::tail_mask(q - p);
                            let v0 = V::load_masked(sp.add(p), mask);
                            let v1 = V::load_masked(sp.add(q + p), mask);
                            let v2 = V::load_masked(sp.add(2 * q + p), mask);
                            let y = bfly3_c(v0, v1, v2, neg_half, s_alt);
                            V::store_masked(dp.add(p), y[0], mask);
                            V::store_masked(dp.add(q + p), y[1], mask);
                            V::store_masked(dp.add(2 * q + p), y[2], mask);
                        }
                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let [v0, x1, x2] = V::load_deinterleaved3(sp.add(3 * j));
                            let w1 = V::load(tp.add(j));
                            let w2 = V::load(tp.add(m + j));
                            let v1 = cmul_c(x1, w1, inverse);
                            let v2 = cmul_c(x2, w2, inverse);
                            let y = bfly3_c(v0, v1, v2, neg_half, s_alt);
                            V::store(dp.add(j), y[0]);
                            V::store(dp.add(m + j), y[1]);
                            V::store(dp.add(2 * m + j), y[2]);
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
                    let tail_rem = q % l;
                    let tail_mask = V::tail_mask(tail_rem);

                    for j in 0..m {
                        let w1 = twiddles[2 * j];
                        let w2 = twiddles[2 * j + 1];
                        let (w1a, w1b) = if inverse {
                            (V::splat_real(w1.re), V::splat_real(w1.im))
                        } else {
                            let v = V::splat_complex(w1);
                            (v, v.swap_re_im())
                        };
                        let (w2a, w2b) = if inverse {
                            (V::splat_real(w2.re), V::splat_real(w2.im))
                        } else {
                            let v = V::splat_complex(w2);
                            (v, v.swap_re_im())
                        };

                        let sb = j * stride;
                        let d0 = j * q;
                        let mut p = 0;

                        while p + l <= q {
                            let v0 = V::load(sp.add(sb + p));
                            let x1 = V::load(sp.add(sb + q + p));
                            let x2 = V::load(sp.add(sb + 2 * q + p));
                            let (v1, v2) = if inverse {
                                (cmul_const_inv(x1, w1a, w1b), cmul_const_inv(x2, w2a, w2b))
                            } else {
                                (cmul_const_fwd(x1, w1a, w1b), cmul_const_fwd(x2, w2a, w2b))
                            };
                            let y = bfly3_c(v0, v1, v2, neg_half, s_alt);
                            V::store(dp.add(d0 + p), y[0]);
                            V::store(dp.add(qm + d0 + p), y[1]);
                            V::store(dp.add(2 * qm + d0 + p), y[2]);
                            p += l;
                        }

                        if tail_rem != 0 {
                            let v0 = V::load_masked(sp.add(sb + p), tail_mask);
                            let x1 = V::load_masked(sp.add(sb + q + p), tail_mask);
                            let x2 = V::load_masked(sp.add(sb + 2 * q + p), tail_mask);
                            let (v1, v2) = if inverse {
                                (cmul_const_inv(x1, w1a, w1b), cmul_const_inv(x2, w2a, w2b))
                            } else {
                                (cmul_const_fwd(x1, w1a, w1b), cmul_const_fwd(x2, w2a, w2b))
                            };
                            let y = bfly3_c(v0, v1, v2, neg_half, s_alt);
                            V::store_masked(dp.add(d0 + p), y[0], tail_mask);
                            V::store_masked(dp.add(qm + d0 + p), y[1], tail_mask);
                            V::store_masked(dp.add(2 * qm + d0 + p), y[2], tail_mask);
                        }
                    }
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(crate) unsafe fn stage_radix4(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 4 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 3 * m);

                let l = V::CLANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                // SAFETY: bounds asserted above; `avx512f` enabled.
                unsafe {
                    let one = V::splat_real(S::ONE);

                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let y = bfly4_c(
                                V::load(sp.add(p)),
                                V::load(sp.add(q + p)),
                                V::load(sp.add(2 * q + p)),
                                V::load(sp.add(3 * q + p)),
                                one,
                                inverse,
                            );
                            V::store(dp.add(p), y[0]);
                            V::store(dp.add(q + p), y[1]);
                            V::store(dp.add(2 * q + p), y[2]);
                            V::store(dp.add(3 * q + p), y[3]);
                            p += l;
                        }
                        if p < q {
                            let mask = V::tail_mask(q - p);
                            let y = bfly4_c(
                                V::load_masked(sp.add(p), mask),
                                V::load_masked(sp.add(q + p), mask),
                                V::load_masked(sp.add(2 * q + p), mask),
                                V::load_masked(sp.add(3 * q + p), mask),
                                one,
                                inverse,
                            );
                            V::store_masked(dp.add(p), y[0], mask);
                            V::store_masked(dp.add(q + p), y[1], mask);
                            V::store_masked(dp.add(2 * q + p), y[2], mask);
                            V::store_masked(dp.add(3 * q + p), y[3], mask);
                        }
                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let [v0, x1, x2, x3] = V::load_deinterleaved4(sp.add(4 * j));
                            let w1 = V::load(tp.add(j));
                            let w2 = V::load(tp.add(m + j));
                            let w3 = V::load(tp.add(2 * m + j));
                            let v1 = cmul_c(x1, w1, inverse);
                            let v2 = cmul_c(x2, w2, inverse);
                            let v3 = cmul_c(x3, w3, inverse);
                            let y = bfly4_c(v0, v1, v2, v3, one, inverse);
                            V::store(dp.add(j), y[0]);
                            V::store(dp.add(m + j), y[1]);
                            V::store(dp.add(2 * m + j), y[2]);
                            V::store(dp.add(3 * m + j), y[3]);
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
                    let tail_rem = q % l;
                    let tail_mask = V::tail_mask(tail_rem);

                    for j in 0..m {
                        let (w1, w2, w3) =
                            (twiddles[3 * j], twiddles[3 * j + 1], twiddles[3 * j + 2]);
                        let (w1a, w1b, w2a, w2b, w3a, w3b) = if inverse {
                            (
                                V::splat_real(w1.re),
                                V::splat_real(w1.im),
                                V::splat_real(w2.re),
                                V::splat_real(w2.im),
                                V::splat_real(w3.re),
                                V::splat_real(w3.im),
                            )
                        } else {
                            let v1 = V::splat_complex(w1);
                            let v2 = V::splat_complex(w2);
                            let v3 = V::splat_complex(w3);
                            (
                                v1,
                                v1.swap_re_im(),
                                v2,
                                v2.swap_re_im(),
                                v3,
                                v3.swap_re_im(),
                            )
                        };

                        let sb = j * stride;
                        let d0 = j * q;
                        let mut p = 0;

                        while p + l <= q {
                            let v0 = V::load(sp.add(sb + p));
                            let x1 = V::load(sp.add(sb + q + p));
                            let x2 = V::load(sp.add(sb + 2 * q + p));
                            let x3 = V::load(sp.add(sb + 3 * q + p));
                            let (v1, v2, v3) = if inverse {
                                (
                                    cmul_const_inv(x1, w1a, w1b),
                                    cmul_const_inv(x2, w2a, w2b),
                                    cmul_const_inv(x3, w3a, w3b),
                                )
                            } else {
                                (
                                    cmul_const_fwd(x1, w1a, w1b),
                                    cmul_const_fwd(x2, w2a, w2b),
                                    cmul_const_fwd(x3, w3a, w3b),
                                )
                            };
                            let y = bfly4_c(v0, v1, v2, v3, one, inverse);
                            V::store(dp.add(d0 + p), y[0]);
                            V::store(dp.add(qm + d0 + p), y[1]);
                            V::store(dp.add(2 * qm + d0 + p), y[2]);
                            V::store(dp.add(3 * qm + d0 + p), y[3]);
                            p += l;
                        }

                        if tail_rem != 0 {
                            let v0 = V::load_masked(sp.add(sb + p), tail_mask);
                            let x1 = V::load_masked(sp.add(sb + q + p), tail_mask);
                            let x2 = V::load_masked(sp.add(sb + 2 * q + p), tail_mask);
                            let x3 = V::load_masked(sp.add(sb + 3 * q + p), tail_mask);
                            let (v1, v2, v3) = if inverse {
                                (
                                    cmul_const_inv(x1, w1a, w1b),
                                    cmul_const_inv(x2, w2a, w2b),
                                    cmul_const_inv(x3, w3a, w3b),
                                )
                            } else {
                                (
                                    cmul_const_fwd(x1, w1a, w1b),
                                    cmul_const_fwd(x2, w2a, w2b),
                                    cmul_const_fwd(x3, w3a, w3b),
                                )
                            };
                            let y = bfly4_c(v0, v1, v2, v3, one, inverse);
                            V::store_masked(dp.add(d0 + p), y[0], tail_mask);
                            V::store_masked(dp.add(qm + d0 + p), y[1], tail_mask);
                            V::store_masked(dp.add(2 * qm + d0 + p), y[2], tail_mask);
                            V::store_masked(dp.add(3 * qm + d0 + p), y[3], tail_mask);
                        }
                    }
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(crate) unsafe fn stage_radix5(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 5 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 4 * m);

                let l = V::CLANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                let c1_s = S::from_f64(0.309_016_994_374_947_45);
                let c2_s = S::from_f64(-0.809_016_994_374_947_5);
                let s1_abs = S::from_f64(0.951_056_516_295_153_5);
                let s2_abs = S::from_f64(0.587_785_252_292_473_1);
                let (s1_s, s2_s) = if inverse {
                    (s1_abs, s2_abs)
                } else {
                    (-s1_abs, -s2_abs)
                };

                // SAFETY: bounds asserted above; `avx512f` enabled.
                unsafe {
                    let (c1, c2, s1, s2, neg_s1, one) = (
                        V::splat_real(c1_s),
                        V::splat_real(c2_s),
                        V::splat_real(s1_s),
                        V::splat_real(s2_s),
                        V::splat_real(-s1_s),
                        V::splat_real(S::ONE),
                    );

                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let v = [
                                V::load(sp.add(p)),
                                V::load(sp.add(q + p)),
                                V::load(sp.add(2 * q + p)),
                                V::load(sp.add(3 * q + p)),
                                V::load(sp.add(4 * q + p)),
                            ];
                            let y = bfly5_c(v, c1, c2, s1, s2, neg_s1, one);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store(dp.add(t * q + p), yt);
                            }
                            p += l;
                        }
                        if p < q {
                            let mask = V::tail_mask(q - p);
                            let v = [
                                V::load_masked(sp.add(p), mask),
                                V::load_masked(sp.add(q + p), mask),
                                V::load_masked(sp.add(2 * q + p), mask),
                                V::load_masked(sp.add(3 * q + p), mask),
                                V::load_masked(sp.add(4 * q + p), mask),
                            ];
                            let y = bfly5_c(v, c1, c2, s1, s2, neg_s1, one);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store_masked(dp.add(t * q + p), yt, mask);
                            }
                        }
                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let mut v = V::load_deinterleaved5(sp.add(5 * j));
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let w = V::load(tp.add((t - 1) * m + j));
                                *slot = cmul_c(*slot, w, inverse);
                            }
                            let y = bfly5_c(v, c1, c2, s1, s2, neg_s1, one);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store(dp.add(t * m + j), yt);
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
                                c1_s,
                                c2_s,
                                s1_s,
                                s2_s,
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
                    let tail_rem = q % l;
                    let tail_mask = V::tail_mask(tail_rem);

                    for j in 0..m {
                        let tb = 4 * j;
                        let ws = [
                            twiddles[tb],
                            twiddles[tb + 1],
                            twiddles[tb + 2],
                            twiddles[tb + 3],
                        ];
                        let wv = if inverse {
                            [
                                (V::splat_real(ws[0].re), V::splat_real(ws[0].im)),
                                (V::splat_real(ws[1].re), V::splat_real(ws[1].im)),
                                (V::splat_real(ws[2].re), V::splat_real(ws[2].im)),
                                (V::splat_real(ws[3].re), V::splat_real(ws[3].im)),
                            ]
                        } else {
                            let a0 = V::splat_complex(ws[0]);
                            let a1 = V::splat_complex(ws[1]);
                            let a2 = V::splat_complex(ws[2]);
                            let a3 = V::splat_complex(ws[3]);
                            [
                                (a0, a0.swap_re_im()),
                                (a1, a1.swap_re_im()),
                                (a2, a2.swap_re_im()),
                                (a3, a3.swap_re_im()),
                            ]
                        };

                        let sb = j * stride;
                        let d0 = j * q;
                        let mut p = 0;

                        while p + l <= q {
                            let v0 = V::load(sp.add(sb + p));
                            let mut v = [v0; 5];
                            for t in 1..5 {
                                let x = V::load(sp.add(sb + t * q + p));
                                v[t] = if inverse {
                                    cmul_const_inv(x, wv[t - 1].0, wv[t - 1].1)
                                } else {
                                    cmul_const_fwd(x, wv[t - 1].0, wv[t - 1].1)
                                };
                            }
                            let y = bfly5_c(v, c1, c2, s1, s2, neg_s1, one);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store(dp.add(t * qm + d0 + p), yt);
                            }
                            p += l;
                        }

                        if tail_rem != 0 {
                            let v0 = V::load_masked(sp.add(sb + p), tail_mask);
                            let mut v = [v0; 5];
                            for t in 1..5 {
                                let x = V::load_masked(sp.add(sb + t * q + p), tail_mask);
                                v[t] = if inverse {
                                    cmul_const_inv(x, wv[t - 1].0, wv[t - 1].1)
                                } else {
                                    cmul_const_fwd(x, wv[t - 1].0, wv[t - 1].1)
                                };
                            }
                            let y = bfly5_c(v, c1, c2, s1, s2, neg_s1, one);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store_masked(dp.add(t * qm + d0 + p), yt, tail_mask);
                            }
                        }
                    }
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(crate) unsafe fn stage_radix7(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 7 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 6 * m);

                let l = V::CLANES;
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

                // SAFETY: bounds asserted above; `avx512f` enabled.
                unsafe {
                    let (c1, c2, c3) = (
                        V::splat_real(c1_s),
                        V::splat_real(c2_s),
                        V::splat_real(c3_s),
                    );
                    let (s1, s2, s3) = (
                        V::splat_real(s1_s),
                        V::splat_real(s2_s),
                        V::splat_real(s3_s),
                    );
                    let (neg_s1, neg_s3, one) = (
                        V::splat_real(-s1_s),
                        V::splat_real(-s3_s),
                        V::splat_real(S::ONE),
                    );

                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let v = [
                                V::load(sp.add(p)),
                                V::load(sp.add(q + p)),
                                V::load(sp.add(2 * q + p)),
                                V::load(sp.add(3 * q + p)),
                                V::load(sp.add(4 * q + p)),
                                V::load(sp.add(5 * q + p)),
                                V::load(sp.add(6 * q + p)),
                            ];
                            let y = bfly7_c(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3, one);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store(dp.add(t * q + p), yt);
                            }
                            p += l;
                        }
                        if p < q {
                            let mask = V::tail_mask(q - p);
                            let v = [
                                V::load_masked(sp.add(p), mask),
                                V::load_masked(sp.add(q + p), mask),
                                V::load_masked(sp.add(2 * q + p), mask),
                                V::load_masked(sp.add(3 * q + p), mask),
                                V::load_masked(sp.add(4 * q + p), mask),
                                V::load_masked(sp.add(5 * q + p), mask),
                                V::load_masked(sp.add(6 * q + p), mask),
                            ];
                            let y = bfly7_c(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3, one);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store_masked(dp.add(t * q + p), yt, mask);
                            }
                        }
                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let mut v = V::load_deinterleaved7(sp.add(7 * j));
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let w = V::load(tp.add((t - 1) * m + j));
                                *slot = cmul_c(*slot, w, inverse);
                            }
                            let y = bfly7_c(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3, one);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store(dp.add(t * m + j), yt);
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
                                c1_s,
                                c2_s,
                                c3_s,
                                s1_s,
                                s2_s,
                                s3_s,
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
                    let tail_rem = q % l;
                    let tail_mask = V::tail_mask(tail_rem);

                    for j in 0..m {
                        let tb = 6 * j;
                        let ws = [
                            twiddles[tb],
                            twiddles[tb + 1],
                            twiddles[tb + 2],
                            twiddles[tb + 3],
                            twiddles[tb + 4],
                            twiddles[tb + 5],
                        ];
                        let wv = if inverse {
                            [
                                (V::splat_real(ws[0].re), V::splat_real(ws[0].im)),
                                (V::splat_real(ws[1].re), V::splat_real(ws[1].im)),
                                (V::splat_real(ws[2].re), V::splat_real(ws[2].im)),
                                (V::splat_real(ws[3].re), V::splat_real(ws[3].im)),
                                (V::splat_real(ws[4].re), V::splat_real(ws[4].im)),
                                (V::splat_real(ws[5].re), V::splat_real(ws[5].im)),
                            ]
                        } else {
                            let a0 = V::splat_complex(ws[0]);
                            let a1 = V::splat_complex(ws[1]);
                            let a2 = V::splat_complex(ws[2]);
                            let a3 = V::splat_complex(ws[3]);
                            let a4 = V::splat_complex(ws[4]);
                            let a5 = V::splat_complex(ws[5]);
                            [
                                (a0, a0.swap_re_im()),
                                (a1, a1.swap_re_im()),
                                (a2, a2.swap_re_im()),
                                (a3, a3.swap_re_im()),
                                (a4, a4.swap_re_im()),
                                (a5, a5.swap_re_im()),
                            ]
                        };

                        let sb = j * stride;
                        let d0 = j * q;
                        let mut p = 0;

                        while p + l <= q {
                            let v0 = V::load(sp.add(sb + p));
                            let mut v = [v0; 7];
                            for t in 1..7 {
                                let x = V::load(sp.add(sb + t * q + p));
                                v[t] = if inverse {
                                    cmul_const_inv(x, wv[t - 1].0, wv[t - 1].1)
                                } else {
                                    cmul_const_fwd(x, wv[t - 1].0, wv[t - 1].1)
                                };
                            }
                            let y = bfly7_c(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3, one);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store(dp.add(t * qm + d0 + p), yt);
                            }
                            p += l;
                        }

                        if tail_rem != 0 {
                            let v0 = V::load_masked(sp.add(sb + p), tail_mask);
                            let mut v = [v0; 7];
                            for t in 1..7 {
                                let x = V::load_masked(sp.add(sb + t * q + p), tail_mask);
                                v[t] = if inverse {
                                    cmul_const_inv(x, wv[t - 1].0, wv[t - 1].1)
                                } else {
                                    cmul_const_fwd(x, wv[t - 1].0, wv[t - 1].1)
                                };
                            }
                            let y = bfly7_c(v, c1, c2, c3, s1, s2, s3, neg_s1, neg_s3, one);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store_masked(dp.add(t * qm + d0 + p), yt, tail_mask);
                            }
                        }
                    }
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(crate) unsafe fn stage_radix8(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 8 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 7 * m);

                let l = V::CLANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                let c_s = S::from_f64(core::f64::consts::FRAC_1_SQRT_2);
                let neg_c_s = -c_s;

                // SAFETY: bounds asserted above; `avx512f` enabled.
                unsafe {
                    let cv = V::splat_real(c_s);
                    let c_alt = if inverse {
                        V::splat_pair(neg_c_s, c_s)
                    } else {
                        V::splat_pair(c_s, neg_c_s)
                    };
                    let one = V::splat_real(S::ONE);

                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let v = [
                                V::load(sp.add(p)),
                                V::load(sp.add(q + p)),
                                V::load(sp.add(2 * q + p)),
                                V::load(sp.add(3 * q + p)),
                                V::load(sp.add(4 * q + p)),
                                V::load(sp.add(5 * q + p)),
                                V::load(sp.add(6 * q + p)),
                                V::load(sp.add(7 * q + p)),
                            ];
                            let y = bfly8_c(v, cv, c_alt, one, inverse);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store(dp.add(t * q + p), yt);
                            }
                            p += l;
                        }
                        if p < q {
                            let mask = V::tail_mask(q - p);
                            let v = [
                                V::load_masked(sp.add(p), mask),
                                V::load_masked(sp.add(q + p), mask),
                                V::load_masked(sp.add(2 * q + p), mask),
                                V::load_masked(sp.add(3 * q + p), mask),
                                V::load_masked(sp.add(4 * q + p), mask),
                                V::load_masked(sp.add(5 * q + p), mask),
                                V::load_masked(sp.add(6 * q + p), mask),
                                V::load_masked(sp.add(7 * q + p), mask),
                            ];
                            let y = bfly8_c(v, cv, c_alt, one, inverse);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store_masked(dp.add(t * q + p), yt, mask);
                            }
                        }
                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let mut v = V::load_deinterleaved8(sp.add(8 * j));
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let w = V::load(tp.add((t - 1) * m + j));
                                *slot = cmul_c(*slot, w, inverse);
                            }
                            let y = bfly8_c(v, cv, c_alt, one, inverse);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store(dp.add(t * m + j), yt);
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
                                c_s,
                                neg_c_s,
                                inverse,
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
                    let tail_rem = q % l;
                    let tail_mask = V::tail_mask(tail_rem);

                    for j in 0..m {
                        let tb = 7 * j;
                        let ws = [
                            twiddles[tb],
                            twiddles[tb + 1],
                            twiddles[tb + 2],
                            twiddles[tb + 3],
                            twiddles[tb + 4],
                            twiddles[tb + 5],
                            twiddles[tb + 6],
                        ];
                        let wv = if inverse {
                            [
                                (V::splat_real(ws[0].re), V::splat_real(ws[0].im)),
                                (V::splat_real(ws[1].re), V::splat_real(ws[1].im)),
                                (V::splat_real(ws[2].re), V::splat_real(ws[2].im)),
                                (V::splat_real(ws[3].re), V::splat_real(ws[3].im)),
                                (V::splat_real(ws[4].re), V::splat_real(ws[4].im)),
                                (V::splat_real(ws[5].re), V::splat_real(ws[5].im)),
                                (V::splat_real(ws[6].re), V::splat_real(ws[6].im)),
                            ]
                        } else {
                            let a0 = V::splat_complex(ws[0]);
                            let a1 = V::splat_complex(ws[1]);
                            let a2 = V::splat_complex(ws[2]);
                            let a3 = V::splat_complex(ws[3]);
                            let a4 = V::splat_complex(ws[4]);
                            let a5 = V::splat_complex(ws[5]);
                            let a6 = V::splat_complex(ws[6]);
                            [
                                (a0, a0.swap_re_im()),
                                (a1, a1.swap_re_im()),
                                (a2, a2.swap_re_im()),
                                (a3, a3.swap_re_im()),
                                (a4, a4.swap_re_im()),
                                (a5, a5.swap_re_im()),
                                (a6, a6.swap_re_im()),
                            ]
                        };

                        let sb = j * stride;
                        let d0 = j * q;
                        let mut p = 0;

                        while p + l <= q {
                            let v0 = V::load(sp.add(sb + p));
                            let mut v = [v0; 8];
                            for t in 1..8 {
                                let x = V::load(sp.add(sb + t * q + p));
                                v[t] = if inverse {
                                    cmul_const_inv(x, wv[t - 1].0, wv[t - 1].1)
                                } else {
                                    cmul_const_fwd(x, wv[t - 1].0, wv[t - 1].1)
                                };
                            }
                            let y = bfly8_c(v, cv, c_alt, one, inverse);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store(dp.add(t * qm + d0 + p), yt);
                            }
                            p += l;
                        }

                        if tail_rem != 0 {
                            let v0 = V::load_masked(sp.add(sb + p), tail_mask);
                            let mut v = [v0; 8];
                            for t in 1..8 {
                                let x = V::load_masked(sp.add(sb + t * q + p), tail_mask);
                                v[t] = if inverse {
                                    cmul_const_inv(x, wv[t - 1].0, wv[t - 1].1)
                                } else {
                                    cmul_const_fwd(x, wv[t - 1].0, wv[t - 1].1)
                                };
                            }
                            let y = bfly8_c(v, cv, c_alt, one, inverse);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store_masked(dp.add(t * qm + d0 + p), yt, tail_mask);
                            }
                        }
                    }
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(crate) unsafe fn stage_radix16(
                src: &[Complex<S>],
                dst: &mut [MaybeUninit<Complex<S>>],
                m: usize,
                q: usize,
                twiddles: &[Complex<S>],
                inverse: bool,
            ) {
                let n = 16 * m * q;
                assert!(src.len() >= n && dst.len() >= n && twiddles.len() >= 15 * m);

                let l = V::CLANES;
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let tp = twiddles.as_ptr();

                // SAFETY: bounds asserted above; `avx512f` enabled.
                unsafe {
                    let one = V::splat_real(S::ONE);

                    if m == 1 {
                        let mut p = 0;
                        while p + l <= q {
                            let v0 = V::load(sp.add(p));
                            let mut v = [v0; 16];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                *slot = V::load(sp.add(t * q + p));
                            }
                            let y = bfly16_c(v, one, inverse);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store(dp.add(t * q + p), yt);
                            }
                            p += l;
                        }
                        if p < q {
                            let mask = V::tail_mask(q - p);
                            let v0 = V::load_masked(sp.add(p), mask);
                            let mut v = [v0; 16];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                *slot = V::load_masked(sp.add(t * q + p), mask);
                            }
                            let y = bfly16_c(v, one, inverse);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store_masked(dp.add(t * q + p), yt, mask);
                            }
                        }
                        return;
                    }

                    if q == 1 {
                        let mut j = 0;
                        while j + l <= m {
                            let mut v = V::load_deinterleaved16(sp.add(16 * j));
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let w = V::load(tp.add((t - 1) * m + j));
                                *slot = cmul_c(*slot, w, inverse);
                            }
                            let y = bfly16_c(v, one, inverse);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store(dp.add(t * m + j), yt);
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
                    let tail_rem = q % l;
                    let tail_mask = V::tail_mask(tail_rem);

                    for j in 0..m {
                        let tb = 15 * j;
                        let sb = j * stride;
                        let d0 = j * q;
                        let mut p = 0;

                        while p + l <= q {
                            let v0 = V::load(sp.add(sb + p));
                            let mut v = [v0; 16];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let w = twiddles[tb + t - 1];
                                let x = V::load(sp.add(sb + t * q + p));
                                *slot = if inverse {
                                    cmul_const_inv(x, V::splat_real(w.re), V::splat_real(w.im))
                                } else {
                                    let wv = V::splat_complex(w);
                                    cmul_const_fwd(x, wv, wv.swap_re_im())
                                };
                            }
                            let y = bfly16_c(v, one, inverse);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store(dp.add(t * qm + d0 + p), yt);
                            }
                            p += l;
                        }

                        if tail_rem != 0 {
                            let v0 = V::load_masked(sp.add(sb + p), tail_mask);
                            let mut v = [v0; 16];
                            for (t, slot) in v.iter_mut().enumerate().skip(1) {
                                let w = twiddles[tb + t - 1];
                                let x = V::load_masked(sp.add(sb + t * q + p), tail_mask);
                                *slot = if inverse {
                                    cmul_const_inv(x, V::splat_real(w.re), V::splat_real(w.im))
                                } else {
                                    let wv = V::splat_complex(w);
                                    cmul_const_fwd(x, wv, wv.swap_re_im())
                                };
                            }
                            let y = bfly16_c(v, one, inverse);
                            for (t, &yt) in y.iter().enumerate() {
                                V::store_masked(dp.add(t * qm + d0 + p), yt, tail_mask);
                            }
                        }
                    }
                }
            }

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
                        V::store_masked(
                            dp.add(i).cast::<MaybeUninit<Complex<S>>>(),
                            a.mul(sv),
                            mask,
                        );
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
                    src.len() >= 4 * m
                        && dst.len() >= 3 * dst_stride + m
                        && twiddles.len() >= 3 * m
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
                        V::store_masked(
                            dp.add(2 * dst_stride + j),
                            cmul_c(y[2], w2, INVERSE),
                            mask,
                        );
                        V::store_masked(
                            dp.add(3 * dst_stride + j),
                            cmul_c(y[3], w3, INVERSE),
                            mask,
                        );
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
                    src.len() >= 8 * m
                        && dst.len() >= 7 * dst_stride + m
                        && twiddles.len() >= 7 * m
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
                            V::store_masked(
                                dp.add(p * dst_stride + j),
                                cmul_c(yp, w, INVERSE),
                                mask,
                            );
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
        }
    };
}

define_avx512_aos_backend!(backend_aos_f64, Avx512C64x4, f64);
define_avx512_aos_backend!(backend_aos_f32, Avx512C32x8, f32);

// ============================================================================
// Zero-Scratch In-Register AVX-512F Small Codelets (`N = 16, 32, 64, 128`)
// ============================================================================

/// In-register 4x4 transpose of 64-bit (`Complex<f32>`) lanes across 4 YMM registers.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_4x4_c32_ymm(r: [__m256; 4]) -> [__m256; 4] {
    let d0 = _mm256_castps_pd(r[0]);
    let d1 = _mm256_castps_pd(r[1]);
    let d2 = _mm256_castps_pd(r[2]);
    let d3 = _mm256_castps_pd(r[3]);

    let t0 = _mm256_unpacklo_pd(d0, d1);
    let t1 = _mm256_unpackhi_pd(d0, d1);
    let t2 = _mm256_unpacklo_pd(d2, d3);
    let t3 = _mm256_unpackhi_pd(d2, d3);

    [
        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x20>(t0, t2)),
        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x20>(t1, t3)),
        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x31>(t0, t2)),
        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x31>(t1, t3)),
    ]
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn cmul_c32_ymm(a: __m256, w: __m256, inverse: bool) -> __m256 {
    if inverse {
        let wr = _mm256_moveldup_ps(w);
        let wi = _mm256_movehdup_ps(w);
        let a_s = _mm256_permute_ps::<0xB1>(a);
        _mm256_fmsubadd_ps(a, wr, _mm256_mul_ps(a_s, wi))
    } else {
        let ar = _mm256_moveldup_ps(a);
        let ai = _mm256_movehdup_ps(a);
        let w_s = _mm256_permute_ps::<0xB1>(w);
        _mm256_fmaddsub_ps(ar, w, _mm256_mul_ps(ai, w_s))
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn bfly4_c32_ymm(
    v0: __m256,
    v1: __m256,
    v2: __m256,
    v3: __m256,
    one: __m256,
    inverse: bool,
) -> [__m256; 4] {
    let t0 = _mm256_add_ps(v0, v2);
    let t1 = _mm256_sub_ps(v0, v2);
    let t2 = _mm256_add_ps(v1, v3);
    let t3 = _mm256_sub_ps(v1, v3);
    let t3s = _mm256_permute_ps::<0xB1>(t3);

    let y0 = _mm256_add_ps(t0, t2);
    let y2 = _mm256_sub_ps(t0, t2);
    let (y1, y3) = if inverse {
        (
            _mm256_fmaddsub_ps(t1, one, t3s),
            _mm256_fmsubadd_ps(t1, one, t3s),
        )
    } else {
        (
            _mm256_fmsubadd_ps(t1, one, t3s),
            _mm256_fmaddsub_ps(t1, one, t3s),
        )
    };
    [y0, y1, y2, y3]
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn bfly8_c32_ymm(v: [__m256; 8], one: __m256, inverse: bool) -> [__m256; 8] {
    // SAFETY: `avx512f` is enabled on this function.
    let (e, o) = unsafe {
        (
            bfly4_c32_ymm(v[0], v[2], v[4], v[6], one, inverse),
            bfly4_c32_ymm(v[1], v[3], v[5], v[7], one, inverse),
        )
    };

    let c_s = core::f64::consts::FRAC_1_SQRT_2 as f32;
    let c = _mm256_set1_ps(c_s);
    let o1s = _mm256_permute_ps::<0xB1>(o[1]);
    let o2s = _mm256_permute_ps::<0xB1>(o[2]);
    let o3s = _mm256_permute_ps::<0xB1>(o[3]);

    if inverse {
        let c_alt = _mm256_setr_ps(-c_s, c_s, -c_s, c_s, -c_s, c_s, -c_s, c_s);
        let u1 = _mm256_mul_ps(c, _mm256_fmaddsub_ps(o[1], one, o1s));
        let u3 = _mm256_mul_ps(c_alt, _mm256_fmsubadd_ps(o3s, one, o[3]));
        [
            _mm256_add_ps(e[0], o[0]),
            _mm256_add_ps(e[1], u1),
            _mm256_fmaddsub_ps(e[2], one, o2s),
            _mm256_add_ps(e[3], u3),
            _mm256_sub_ps(e[0], o[0]),
            _mm256_sub_ps(e[1], u1),
            _mm256_fmsubadd_ps(e[2], one, o2s),
            _mm256_sub_ps(e[3], u3),
        ]
    } else {
        let c_alt = _mm256_setr_ps(c_s, -c_s, c_s, -c_s, c_s, -c_s, c_s, -c_s);
        let u1 = _mm256_mul_ps(c, _mm256_fmsubadd_ps(o[1], one, o1s));
        let u3 = _mm256_mul_ps(c_alt, _mm256_fmaddsub_ps(o3s, one, o[3]));
        [
            _mm256_add_ps(e[0], o[0]),
            _mm256_add_ps(e[1], u1),
            _mm256_fmsubadd_ps(e[2], one, o2s),
            _mm256_add_ps(e[3], u3),
            _mm256_sub_ps(e[0], o[0]),
            _mm256_sub_ps(e[1], u1),
            _mm256_fmaddsub_ps(e[2], one, o2s),
            _mm256_sub_ps(e[3], u3),
        ]
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 16-point `f64` FFT in 4 ZMM registers.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_16_f64_raw(
    src: *const Complex<f64>,
    dst: *mut Complex<f64>,
    inverse: bool,
) {
    let sp = src.cast::<f64>();
    let dp = dst.cast::<f64>();
    let c8 = 0.923_879_532_511_286_7_f64;
    let s8 = 0.382_683_432_365_089_8_f64;
    let sq = core::f64::consts::FRAC_1_SQRT_2;

    // SAFETY: caller guarantees `src` and `dst` each span at least 16 `Complex<f64>`.
    unsafe {
        let one = Avx512C64x4(_mm512_set1_pd(1.0));
        let y = backend_aos_f64::bfly4_c(
            Avx512C64x4(_mm512_loadu_pd(sp)),
            Avx512C64x4(_mm512_loadu_pd(sp.add(8))),
            Avx512C64x4(_mm512_loadu_pd(sp.add(16))),
            Avx512C64x4(_mm512_loadu_pd(sp.add(24))),
            one,
            inverse,
        );

        let w1 = Avx512C64x4(_mm512_setr_pd(1.0, 0.0, c8, -s8, sq, -sq, s8, -c8));
        let w2 = Avx512C64x4(_mm512_setr_pd(1.0, 0.0, sq, -sq, 0.0, -1.0, -sq, -sq));
        let w3 = Avx512C64x4(_mm512_setr_pd(1.0, 0.0, s8, -c8, -sq, -sq, -c8, s8));

        let m1 = backend_aos_f64::cmul_c(y[1], w1, inverse);
        let m2 = backend_aos_f64::cmul_c(y[2], w2, inverse);
        let m3 = backend_aos_f64::cmul_c(y[3], w3, inverse);

        let t = transpose_4x4_c64([y[0].0, m1.0, m2.0, m3.0]);
        let out = backend_aos_f64::bfly4_c(
            Avx512C64x4(t[0]),
            Avx512C64x4(t[1]),
            Avx512C64x4(t[2]),
            Avx512C64x4(t[3]),
            one,
            inverse,
        );

        _mm512_storeu_pd(dp, out[0].0);
        _mm512_storeu_pd(dp.add(8), out[1].0);
        _mm512_storeu_pd(dp.add(16), out[2].0);
        _mm512_storeu_pd(dp.add(24), out[3].0);
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 16-point `f32` FFT in 4 YMM registers.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_16_f32_raw(
    src: *const Complex<f32>,
    dst: *mut Complex<f32>,
    inverse: bool,
) {
    let sp = src.cast::<f32>();
    let dp = dst.cast::<f32>();
    let c8 = 0.923_879_532_511_286_7_f64 as f32;
    let s8 = 0.382_683_432_365_089_8_f64 as f32;
    let sq = core::f64::consts::FRAC_1_SQRT_2 as f32;

    // SAFETY: caller guarantees `src` and `dst` each span at least 16 `Complex<f32>`.
    unsafe {
        let one = _mm256_set1_ps(1.0);
        let y = bfly4_c32_ymm(
            _mm256_loadu_ps(sp),
            _mm256_loadu_ps(sp.add(8)),
            _mm256_loadu_ps(sp.add(16)),
            _mm256_loadu_ps(sp.add(24)),
            one,
            inverse,
        );

        let w1 = _mm256_setr_ps(1.0, 0.0, c8, -s8, sq, -sq, s8, -c8);
        let w2 = _mm256_setr_ps(1.0, 0.0, sq, -sq, 0.0, -1.0, -sq, -sq);
        let w3 = _mm256_setr_ps(1.0, 0.0, s8, -c8, -sq, -sq, -c8, s8);

        let m1 = cmul_c32_ymm(y[1], w1, inverse);
        let m2 = cmul_c32_ymm(y[2], w2, inverse);
        let m3 = cmul_c32_ymm(y[3], w3, inverse);

        let t = transpose_4x4_c32_ymm([y[0], m1, m2, m3]);
        let out = bfly4_c32_ymm(t[0], t[1], t[2], t[3], one, inverse);

        _mm256_storeu_ps(dp, out[0]);
        _mm256_storeu_ps(dp.add(8), out[1]);
        _mm256_storeu_ps(dp.add(16), out[2]);
        _mm256_storeu_ps(dp.add(24), out[3]);
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 32-point `f64` FFT in 8 ZMM registers (zero stack).
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_32_f64_raw(
    src: *const Complex<f64>,
    dst: *mut Complex<f64>,
    twiddles: &[Complex<f64>; 24],
    inverse: bool,
) {
    let sp = src.cast::<f64>();
    let dp = dst.cast::<f64>();
    let tp = twiddles.as_ptr().cast::<f64>();
    let c_s = core::f64::consts::FRAC_1_SQRT_2;

    // SAFETY: caller guarantees `src` and `dst` each span at least 32 `Complex<f64>`.
    unsafe {
        let one = Avx512C64x4(_mm512_set1_pd(1.0));
        let cv = Avx512C64x4(_mm512_set1_pd(c_s));
        let c_alt = if inverse {
            Avx512C64x4::splat_pair(-c_s, c_s)
        } else {
            Avx512C64x4::splat_pair(c_s, -c_s)
        };

        // Pass 1a: cols 0..4
        let ya = backend_aos_f64::bfly4_c(
            Avx512C64x4(_mm512_loadu_pd(sp)),
            Avx512C64x4(_mm512_loadu_pd(sp.add(16))),
            Avx512C64x4(_mm512_loadu_pd(sp.add(32))),
            Avx512C64x4(_mm512_loadu_pd(sp.add(48))),
            one,
            inverse,
        );
        let ma1 = backend_aos_f64::cmul_c(ya[1], Avx512C64x4(_mm512_loadu_pd(tp)), inverse);
        let ma2 = backend_aos_f64::cmul_c(ya[2], Avx512C64x4(_mm512_loadu_pd(tp.add(16))), inverse);
        let ma3 = backend_aos_f64::cmul_c(ya[3], Avx512C64x4(_mm512_loadu_pd(tp.add(32))), inverse);
        let ta = transpose_4x4_c64([ya[0].0, ma1.0, ma2.0, ma3.0]);

        // Pass 1b: cols 4..8
        let yb = backend_aos_f64::bfly4_c(
            Avx512C64x4(_mm512_loadu_pd(sp.add(8))),
            Avx512C64x4(_mm512_loadu_pd(sp.add(24))),
            Avx512C64x4(_mm512_loadu_pd(sp.add(40))),
            Avx512C64x4(_mm512_loadu_pd(sp.add(56))),
            one,
            inverse,
        );
        let mb1 = backend_aos_f64::cmul_c(yb[1], Avx512C64x4(_mm512_loadu_pd(tp.add(8))), inverse);
        let mb2 = backend_aos_f64::cmul_c(yb[2], Avx512C64x4(_mm512_loadu_pd(tp.add(24))), inverse);
        let mb3 = backend_aos_f64::cmul_c(yb[3], Avx512C64x4(_mm512_loadu_pd(tp.add(40))), inverse);
        let tb = transpose_4x4_c64([yb[0].0, mb1.0, mb2.0, mb3.0]);

        // Pass 2: single 4-wide bfly8 across k1=0..4 -> lands directly in buf[4*k2 + k1]
        let out = backend_aos_f64::bfly8_c(
            [
                Avx512C64x4(ta[0]),
                Avx512C64x4(ta[1]),
                Avx512C64x4(ta[2]),
                Avx512C64x4(ta[3]),
                Avx512C64x4(tb[0]),
                Avx512C64x4(tb[1]),
                Avx512C64x4(tb[2]),
                Avx512C64x4(tb[3]),
            ],
            cv,
            c_alt,
            one,
            inverse,
        );

        for (k2, &v) in out.iter().enumerate() {
            _mm512_storeu_pd(dp.add(8 * k2), v.0);
        }
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 32-point `f32` FFT in 4 ZMM / 8 YMM registers.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_32_f32_raw(
    src: *const Complex<f32>,
    dst: *mut Complex<f32>,
    twiddles: &[Complex<f32>; 24],
    inverse: bool,
) {
    let sp = src.cast::<f32>();
    let dp = dst.cast::<f32>();
    let tp = twiddles.as_ptr().cast::<f32>();

    // SAFETY: caller guarantees `src` and `dst` each span at least 32 `Complex<f32>`.
    unsafe {
        let one512 = Avx512C32x8(_mm512_set1_ps(1.0));
        let y = backend_aos_f32::bfly4_c(
            Avx512C32x8(_mm512_loadu_ps(sp)),
            Avx512C32x8(_mm512_loadu_ps(sp.add(16))),
            Avx512C32x8(_mm512_loadu_ps(sp.add(32))),
            Avx512C32x8(_mm512_loadu_ps(sp.add(48))),
            one512,
            inverse,
        );

        let m1 = backend_aos_f32::cmul_c(y[1], Avx512C32x8(_mm512_loadu_ps(tp)), inverse);
        let m2 = backend_aos_f32::cmul_c(y[2], Avx512C32x8(_mm512_loadu_ps(tp.add(16))), inverse);
        let m3 = backend_aos_f32::cmul_c(y[3], Avx512C32x8(_mm512_loadu_ps(tp.add(32))), inverse);

        let ta = transpose_4x4_c32_ymm([
            _mm512_castps512_ps256(y[0].0),
            _mm512_castps512_ps256(m1.0),
            _mm512_castps512_ps256(m2.0),
            _mm512_castps512_ps256(m3.0),
        ]);
        let tb = transpose_4x4_c32_ymm([
            _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(y[0].0))),
            _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(m1.0))),
            _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(m2.0))),
            _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(m3.0))),
        ]);

        let one256 = _mm256_set1_ps(1.0);
        let out = bfly8_c32_ymm(
            [ta[0], ta[1], ta[2], ta[3], tb[0], tb[1], tb[2], tb[3]],
            one256,
            inverse,
        );

        for (k2, &v) in out.iter().enumerate() {
            _mm256_storeu_ps(dp.add(8 * k2), v);
        }
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 64-point `f64` FFT in 16 ZMM registers (zero stack).
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_64_f64_raw(
    src: *const Complex<f64>,
    dst: *mut Complex<f64>,
    twiddles: &[Complex<f64>; 56],
    inverse: bool,
) {
    let sp = src.cast::<f64>();
    let dp = dst.cast::<f64>();
    let tp = twiddles.as_ptr().cast::<f64>();
    let c_s = core::f64::consts::FRAC_1_SQRT_2;

    // SAFETY: caller guarantees `src` and `dst` each span at least 64 `Complex<f64>`.
    unsafe {
        let one = Avx512C64x4(_mm512_set1_pd(1.0));
        let cv = Avx512C64x4(_mm512_set1_pd(c_s));
        let c_alt = if inverse {
            Avx512C64x4::splat_pair(-c_s, c_s)
        } else {
            Avx512C64x4::splat_pair(c_s, -c_s)
        };

        // Pass 1a: cols 0..4
        let mut ya = backend_aos_f64::bfly8_c(
            [
                Avx512C64x4(_mm512_loadu_pd(sp)),
                Avx512C64x4(_mm512_loadu_pd(sp.add(16))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(32))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(48))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(64))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(80))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(96))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(112))),
            ],
            cv,
            c_alt,
            one,
            inverse,
        );
        for (k1, slot) in ya.iter_mut().enumerate().skip(1) {
            let w = Avx512C64x4(_mm512_loadu_pd(tp.add(16 * (k1 - 1))));
            *slot = backend_aos_f64::cmul_c(*slot, w, inverse);
        }
        let t_a_lo = transpose_4x4_c64([ya[0].0, ya[1].0, ya[2].0, ya[3].0]);
        let t_a_hi = transpose_4x4_c64([ya[4].0, ya[5].0, ya[6].0, ya[7].0]);

        // Pass 1b: cols 4..8
        let mut yb = backend_aos_f64::bfly8_c(
            [
                Avx512C64x4(_mm512_loadu_pd(sp.add(8))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(24))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(40))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(56))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(72))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(88))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(104))),
                Avx512C64x4(_mm512_loadu_pd(sp.add(120))),
            ],
            cv,
            c_alt,
            one,
            inverse,
        );
        for (k1, slot) in yb.iter_mut().enumerate().skip(1) {
            let w = Avx512C64x4(_mm512_loadu_pd(tp.add(16 * (k1 - 1) + 8)));
            *slot = backend_aos_f64::cmul_c(*slot, w, inverse);
        }
        let t_b_lo = transpose_4x4_c64([yb[0].0, yb[1].0, yb[2].0, yb[3].0]);
        let t_b_hi = transpose_4x4_c64([yb[4].0, yb[5].0, yb[6].0, yb[7].0]);

        // Pass 2a: k1 in 0..4
        let out_lo = backend_aos_f64::bfly8_c(
            [
                Avx512C64x4(t_a_lo[0]),
                Avx512C64x4(t_a_lo[1]),
                Avx512C64x4(t_a_lo[2]),
                Avx512C64x4(t_a_lo[3]),
                Avx512C64x4(t_b_lo[0]),
                Avx512C64x4(t_b_lo[1]),
                Avx512C64x4(t_b_lo[2]),
                Avx512C64x4(t_b_lo[3]),
            ],
            cv,
            c_alt,
            one,
            inverse,
        );
        for (k2, &v) in out_lo.iter().enumerate() {
            _mm512_storeu_pd(dp.add(16 * k2), v.0);
        }

        // Pass 2b: k1 in 4..8
        let out_hi = backend_aos_f64::bfly8_c(
            [
                Avx512C64x4(t_a_hi[0]),
                Avx512C64x4(t_a_hi[1]),
                Avx512C64x4(t_a_hi[2]),
                Avx512C64x4(t_a_hi[3]),
                Avx512C64x4(t_b_hi[0]),
                Avx512C64x4(t_b_hi[1]),
                Avx512C64x4(t_b_hi[2]),
                Avx512C64x4(t_b_hi[3]),
            ],
            cv,
            c_alt,
            one,
            inverse,
        );
        for (k2, &v) in out_hi.iter().enumerate() {
            _mm512_storeu_pd(dp.add(16 * k2 + 8), v.0);
        }
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 64-point `f32` FFT in 8 ZMM registers (zero stack).
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_64_f32_raw(
    src: *const Complex<f32>,
    dst: *mut Complex<f32>,
    twiddles: &[Complex<f32>; 56],
    inverse: bool,
) {
    let sp = src.cast::<f32>();
    let dp = dst.cast::<f32>();
    let tp = twiddles.as_ptr().cast::<f32>();
    let c_s = core::f64::consts::FRAC_1_SQRT_2 as f32;

    // SAFETY: caller guarantees `src` and `dst` each span at least 64 `Complex<f32>`.
    unsafe {
        let one = Avx512C32x8(_mm512_set1_ps(1.0));
        let cv = Avx512C32x8(_mm512_set1_ps(c_s));
        let c_alt = if inverse {
            Avx512C32x8::splat_pair(-c_s, c_s)
        } else {
            Avx512C32x8::splat_pair(c_s, -c_s)
        };

        let mut y = backend_aos_f32::bfly8_c(
            [
                Avx512C32x8(_mm512_loadu_ps(sp)),
                Avx512C32x8(_mm512_loadu_ps(sp.add(16))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(32))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(48))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(64))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(80))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(96))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(112))),
            ],
            cv,
            c_alt,
            one,
            inverse,
        );
        for (k1, slot) in y.iter_mut().enumerate().skip(1) {
            let w = Avx512C32x8(_mm512_loadu_ps(tp.add(16 * (k1 - 1))));
            *slot = backend_aos_f32::cmul_c(*slot, w, inverse);
        }

        let t = transpose_8x8_c32([
            y[0].0, y[1].0, y[2].0, y[3].0, y[4].0, y[5].0, y[6].0, y[7].0,
        ]);
        let out = backend_aos_f32::bfly8_c(
            [
                Avx512C32x8(t[0]),
                Avx512C32x8(t[1]),
                Avx512C32x8(t[2]),
                Avx512C32x8(t[3]),
                Avx512C32x8(t[4]),
                Avx512C32x8(t[5]),
                Avx512C32x8(t[6]),
                Avx512C32x8(t[7]),
            ],
            cv,
            c_alt,
            one,
            inverse,
        );

        for (k2, &v) in out.iter().enumerate() {
            _mm512_storeu_ps(dp.add(16 * k2), v.0);
        }
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 128-point `f64` FFT (`8x16` Cooley–Tukey).
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_128_f64_raw(
    src: *const Complex<f64>,
    dst: *mut Complex<f64>,
    twiddles: &[Complex<f64>; 112],
    inverse: bool,
) {
    let sp = src.cast::<f64>();
    let dp = dst.cast::<f64>();
    let tp = twiddles.as_ptr().cast::<f64>();
    let c_s = core::f64::consts::FRAC_1_SQRT_2;

    // SAFETY: caller guarantees `src` and `dst` each span at least 128 `Complex<f64>`.
    unsafe {
        let one = Avx512C64x4(_mm512_set1_pd(1.0));
        let cv = Avx512C64x4(_mm512_set1_pd(c_s));
        let c_alt = if inverse {
            Avx512C64x4::splat_pair(-c_s, c_s)
        } else {
            Avx512C64x4::splat_pair(c_s, -c_s)
        };
        let zero = Avx512C64x4(_mm512_set1_pd(0.0));
        let mut tmp_lo = [zero; 16];
        let mut tmp_hi = [zero; 16];

        // Pass 1: 4 quarters of 4 cols each (`n2 in 4*q .. 4*q+4`)
        for q in 0..4usize {
            let col = 4 * q;
            let mut y = backend_aos_f64::bfly8_c(
                [
                    Avx512C64x4(_mm512_loadu_pd(sp.add(2 * col))),
                    Avx512C64x4(_mm512_loadu_pd(sp.add(2 * (16 + col)))),
                    Avx512C64x4(_mm512_loadu_pd(sp.add(2 * (32 + col)))),
                    Avx512C64x4(_mm512_loadu_pd(sp.add(2 * (48 + col)))),
                    Avx512C64x4(_mm512_loadu_pd(sp.add(2 * (64 + col)))),
                    Avx512C64x4(_mm512_loadu_pd(sp.add(2 * (80 + col)))),
                    Avx512C64x4(_mm512_loadu_pd(sp.add(2 * (96 + col)))),
                    Avx512C64x4(_mm512_loadu_pd(sp.add(2 * (112 + col)))),
                ],
                cv,
                c_alt,
                one,
                inverse,
            );
            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = Avx512C64x4(_mm512_loadu_pd(tp.add(2 * ((k1 - 1) * 16 + col))));
                *slot = backend_aos_f64::cmul_c(*slot, w, inverse);
            }

            let t_lo = transpose_4x4_c64([y[0].0, y[1].0, y[2].0, y[3].0]);
            let t_hi = transpose_4x4_c64([y[4].0, y[5].0, y[6].0, y[7].0]);
            for r in 0..4usize {
                tmp_lo[col + r] = Avx512C64x4(t_lo[r]);
                tmp_hi[col + r] = Avx512C64x4(t_hi[r]);
            }
        }

        // Pass 2a: k1 in 0..4
        let out_lo = backend_aos_f64::bfly16_c(tmp_lo, one, inverse);
        for (k2, &v) in out_lo.iter().enumerate() {
            _mm512_storeu_pd(dp.add(16 * k2), v.0);
        }

        // Pass 2b: k1 in 4..8
        let out_hi = backend_aos_f64::bfly16_c(tmp_hi, one, inverse);
        for (k2, &v) in out_hi.iter().enumerate() {
            _mm512_storeu_pd(dp.add(16 * k2 + 8), v.0);
        }
    }
}

/// Out-of-place or in-place (`src == dst` allowed) 128-point `f32` FFT in 16 ZMM registers (zero stack).
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fft_128_f32_raw(
    src: *const Complex<f32>,
    dst: *mut Complex<f32>,
    twiddles: &[Complex<f32>; 112],
    inverse: bool,
) {
    let sp = src.cast::<f32>();
    let dp = dst.cast::<f32>();
    let tp = twiddles.as_ptr().cast::<f32>();
    let c_s = core::f64::consts::FRAC_1_SQRT_2 as f32;

    // SAFETY: caller guarantees `src` and `dst` each span at least 128 `Complex<f32>`.
    unsafe {
        let one = Avx512C32x8(_mm512_set1_ps(1.0));
        let cv = Avx512C32x8(_mm512_set1_ps(c_s));
        let c_alt = if inverse {
            Avx512C32x8::splat_pair(-c_s, c_s)
        } else {
            Avx512C32x8::splat_pair(c_s, -c_s)
        };

        // Pass 1a: cols 0..8
        let mut ya = backend_aos_f32::bfly8_c(
            [
                Avx512C32x8(_mm512_loadu_ps(sp)),
                Avx512C32x8(_mm512_loadu_ps(sp.add(32))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(64))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(96))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(128))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(160))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(192))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(224))),
            ],
            cv,
            c_alt,
            one,
            inverse,
        );
        for (k1, slot) in ya.iter_mut().enumerate().skip(1) {
            let w = Avx512C32x8(_mm512_loadu_ps(tp.add(32 * (k1 - 1))));
            *slot = backend_aos_f32::cmul_c(*slot, w, inverse);
        }
        let ta = transpose_8x8_c32([
            ya[0].0, ya[1].0, ya[2].0, ya[3].0, ya[4].0, ya[5].0, ya[6].0, ya[7].0,
        ]);

        // Pass 1b: cols 8..16
        let mut yb = backend_aos_f32::bfly8_c(
            [
                Avx512C32x8(_mm512_loadu_ps(sp.add(16))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(48))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(80))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(112))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(144))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(176))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(208))),
                Avx512C32x8(_mm512_loadu_ps(sp.add(240))),
            ],
            cv,
            c_alt,
            one,
            inverse,
        );
        for (k1, slot) in yb.iter_mut().enumerate().skip(1) {
            let w = Avx512C32x8(_mm512_loadu_ps(tp.add(32 * (k1 - 1) + 16)));
            *slot = backend_aos_f32::cmul_c(*slot, w, inverse);
        }
        let tb = transpose_8x8_c32([
            yb[0].0, yb[1].0, yb[2].0, yb[3].0, yb[4].0, yb[5].0, yb[6].0, yb[7].0,
        ]);

        // Pass 2: single 8-wide bfly16 across k1=0..8 -> lands directly in dst[8*k2 + k1]
        let out = backend_aos_f32::bfly16_c(
            [
                Avx512C32x8(ta[0]),
                Avx512C32x8(ta[1]),
                Avx512C32x8(ta[2]),
                Avx512C32x8(ta[3]),
                Avx512C32x8(ta[4]),
                Avx512C32x8(ta[5]),
                Avx512C32x8(ta[6]),
                Avx512C32x8(ta[7]),
                Avx512C32x8(tb[0]),
                Avx512C32x8(tb[1]),
                Avx512C32x8(tb[2]),
                Avx512C32x8(tb[3]),
                Avx512C32x8(tb[4]),
                Avx512C32x8(tb[5]),
                Avx512C32x8(tb[6]),
                Avx512C32x8(tb[7]),
            ],
            one,
            inverse,
        );

        for (k2, &v) in out.iter().enumerate() {
            _mm512_storeu_ps(dp.add(16 * k2), v.0);
        }
    }
}

// ============================================================================
// Direct Transpose-Free 2D Column FFTs (`rows in {2, 4, 8, 16, 32, 64}`)
// ============================================================================

macro_rules! define_direct_cols {
    ($mod_name:ident, $backend:ident, $vec:ident, $scalar:ty) => {
        mod $mod_name {
            use broomstick_complex::Complex;
            use broomstick_core::{Float, One, Zero};

            use super::$vec as V;
            use super::{Avx512ComplexVec, $backend};

            type S = $scalar;

            #[inline]
            #[target_feature(enable = "avx512f")]
            unsafe fn store_scaled(ptr: *mut Complex<S>, v: V, sv: Option<V>) {
                // SAFETY: caller guarantees `ptr` is valid for `V::CLANES` elements.
                unsafe {
                    let out = match sv {
                        Some(s) => v.mul(s),
                        None => v,
                    };
                    V::store(ptr.cast(), out);
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn fft_cols_2(
                data: &mut [Complex<S>],
                cols: usize,
                simd_cols: usize,
                scale: Option<S>,
            ) {
                let ptr = data.as_mut_ptr();
                let l = V::CLANES;
                // SAFETY: caller ensures `data.len() >= 2 * cols` and `simd_cols <= cols`.
                unsafe {
                    let sv = scale.map(|s| V::splat_real(s));
                    let mut c = 0;
                    while c < simd_cols {
                        let p = ptr.add(c);
                        let a = V::load(p);
                        let b = V::load(p.add(cols));
                        store_scaled(p, a.add(b), sv);
                        store_scaled(p.add(cols), a.sub(b), sv);
                        c += l;
                    }
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn fft_cols_4(
                data: &mut [Complex<S>],
                cols: usize,
                simd_cols: usize,
                inverse: bool,
                scale: Option<S>,
            ) {
                let ptr = data.as_mut_ptr();
                let l = V::CLANES;
                // SAFETY: caller ensures `data.len() >= 4 * cols` and `simd_cols <= cols`.
                unsafe {
                    let one = V::splat_real(S::ONE);
                    let sv = scale.map(|s| V::splat_real(s));
                    let mut c = 0;
                    while c < simd_cols {
                        let p = ptr.add(c);
                        let y = $backend::bfly4_c(
                            V::load(p),
                            V::load(p.add(cols)),
                            V::load(p.add(2 * cols)),
                            V::load(p.add(3 * cols)),
                            one,
                            inverse,
                        );
                        for (r, &yr) in y.iter().enumerate() {
                            store_scaled(p.add(r * cols), yr, sv);
                        }
                        c += l;
                    }
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn fft_cols_8(
                data: &mut [Complex<S>],
                cols: usize,
                simd_cols: usize,
                inverse: bool,
                scale: Option<S>,
            ) {
                let ptr = data.as_mut_ptr();
                let l = V::CLANES;
                let c_s = S::from_f64(core::f64::consts::FRAC_1_SQRT_2);
                // SAFETY: caller ensures `data.len() >= 8 * cols` and `simd_cols <= cols`.
                unsafe {
                    let one = V::splat_real(S::ONE);
                    let cv = V::splat_real(c_s);
                    let c_alt = if inverse {
                        V::splat_pair(-c_s, c_s)
                    } else {
                        V::splat_pair(c_s, -c_s)
                    };
                    let sv = scale.map(|s| V::splat_real(s));
                    let mut c = 0;
                    while c < simd_cols {
                        let p = ptr.add(c);
                        let v = [
                            V::load(p),
                            V::load(p.add(cols)),
                            V::load(p.add(2 * cols)),
                            V::load(p.add(3 * cols)),
                            V::load(p.add(4 * cols)),
                            V::load(p.add(5 * cols)),
                            V::load(p.add(6 * cols)),
                            V::load(p.add(7 * cols)),
                        ];
                        let y = $backend::bfly8_c(v, cv, c_alt, one, inverse);
                        for (r, &yr) in y.iter().enumerate() {
                            store_scaled(p.add(r * cols), yr, sv);
                        }
                        c += l;
                    }
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn fft_cols_16(
                data: &mut [Complex<S>],
                cols: usize,
                simd_cols: usize,
                inverse: bool,
                scale: Option<S>,
            ) {
                let ptr = data.as_mut_ptr();
                let l = V::CLANES;
                // SAFETY: caller ensures `data.len() >= 16 * cols` and `simd_cols <= cols`.
                unsafe {
                    let one = V::splat_real(S::ONE);
                    let sv = scale.map(|s| V::splat_real(s));
                    let zero = V::splat_real(S::ZERO);
                    let mut c = 0;
                    while c < simd_cols {
                        let p = ptr.add(c);
                        let mut x = [zero; 16];
                        for (r, slot) in x.iter_mut().enumerate() {
                            *slot = V::load(p.add(r * cols));
                        }
                        let y = $backend::bfly16_c(x, one, inverse);
                        for (r, &yr) in y.iter().enumerate() {
                            store_scaled(p.add(r * cols), yr, sv);
                        }
                        c += l;
                    }
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn fft_cols_32(
                data: &mut [Complex<S>],
                cols: usize,
                simd_cols: usize,
                twiddles: &[Complex<S>; 24],
                inverse: bool,
                scale: Option<S>,
            ) {
                let ptr = data.as_mut_ptr();
                let l = V::CLANES;
                let c_s = S::from_f64(core::f64::consts::FRAC_1_SQRT_2);
                // SAFETY: caller ensures `data.len() >= 32 * cols` and `simd_cols <= cols`.
                unsafe {
                    let one = V::splat_real(S::ONE);
                    let cv = V::splat_real(c_s);
                    let c_alt = if inverse {
                        V::splat_pair(-c_s, c_s)
                    } else {
                        V::splat_pair(c_s, -c_s)
                    };
                    let sv = scale.map(|s| V::splat_real(s));
                    let zero = V::splat_real(S::ZERO);
                    let mut tmp = [[zero; 8]; 4];
                    let mut c = 0;

                    while c < simd_cols {
                        let p = ptr.add(c);
                        for n2 in 0..8usize {
                            let y = $backend::bfly4_c(
                                V::load(p.add(n2 * cols)),
                                V::load(p.add((8 + n2) * cols)),
                                V::load(p.add((16 + n2) * cols)),
                                V::load(p.add((24 + n2) * cols)),
                                one,
                                inverse,
                            );
                            tmp[0][n2] = y[0];
                            if n2 == 0 {
                                tmp[1][0] = y[1];
                                tmp[2][0] = y[2];
                                tmp[3][0] = y[3];
                            } else {
                                for k1 in 1..4usize {
                                    let tw = V::splat_complex(twiddles[(k1 - 1) * 8 + n2]);
                                    tmp[k1][n2] = $backend::cmul_c(y[k1], tw, inverse);
                                }
                            }
                        }

                        for (k1, row) in tmp.iter().enumerate() {
                            let out = $backend::bfly8_c(*row, cv, c_alt, one, inverse);
                            for (k2, &v) in out.iter().enumerate() {
                                store_scaled(p.add((k1 + 4 * k2) * cols), v, sv);
                            }
                        }
                        c += l;
                    }
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn fft_cols_64(
                data: &mut [Complex<S>],
                cols: usize,
                simd_cols: usize,
                twiddles: &[Complex<S>; 56],
                inverse: bool,
                scale: Option<S>,
            ) {
                let ptr = data.as_mut_ptr();
                let l = V::CLANES;
                let c_s = S::from_f64(core::f64::consts::FRAC_1_SQRT_2);
                // SAFETY: caller ensures `data.len() >= 64 * cols` and `simd_cols <= cols`.
                unsafe {
                    let one = V::splat_real(S::ONE);
                    let cv = V::splat_real(c_s);
                    let c_alt = if inverse {
                        V::splat_pair(-c_s, c_s)
                    } else {
                        V::splat_pair(c_s, -c_s)
                    };
                    let sv = scale.map(|s| V::splat_real(s));
                    let zero = V::splat_real(S::ZERO);
                    let mut tmp = [[zero; 8]; 8];
                    let mut c = 0;

                    while c < simd_cols {
                        let p = ptr.add(c);
                        for n2 in 0..8usize {
                            let mut x = [zero; 8];
                            for (n1, slot) in x.iter_mut().enumerate() {
                                *slot = V::load(p.add((8 * n1 + n2) * cols));
                            }
                            let y = $backend::bfly8_c(x, cv, c_alt, one, inverse);
                            tmp[0][n2] = y[0];
                            if n2 == 0 {
                                for k1 in 1..8usize {
                                    tmp[k1][0] = y[k1];
                                }
                            } else {
                                for k1 in 1..8usize {
                                    let tw = V::splat_complex(twiddles[(k1 - 1) * 8 + n2]);
                                    tmp[k1][n2] = $backend::cmul_c(y[k1], tw, inverse);
                                }
                            }
                        }

                        for (k1, row) in tmp.iter().enumerate() {
                            let out = $backend::bfly8_c(*row, cv, c_alt, one, inverse);
                            for (k2, &v) in out.iter().enumerate() {
                                store_scaled(p.add((k1 + 8 * k2) * cols), v, sv);
                            }
                        }
                        c += l;
                    }
                }
            }
        }
    };
}

define_direct_cols!(cols_f64, backend_aos_f64, Avx512C64x4, f64);
define_direct_cols!(cols_f32, backend_aos_f32, Avx512C32x8, f32);

// ============================================================================
// Runtime-Dispatched Small Codelet Entrypoints (Called by `codelets.rs`)
// ============================================================================

#[inline]
pub(crate) fn try_fft_16<F: Float>(buf: &mut [Complex<F>], inverse: bool) -> bool {
    if !avx512f_available() {
        return false;
    }
    assert!(buf.len() >= 16);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, `buf.len() >= 16`.
        unsafe {
            let p = buf.as_mut_ptr().cast::<Complex<f64>>();
            fft_16_f64_raw(p, p, inverse);
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified, `buf.len() >= 16`.
        unsafe {
            let p = buf.as_mut_ptr().cast::<Complex<f32>>();
            fft_16_f32_raw(p, p, inverse);
        }
        return true;
    }
    false
}

#[inline]
pub(crate) fn try_fft_32<F: Float>(
    buf: &mut [Complex<F>],
    twiddles: &[Complex<F>; 24],
    inverse: bool,
) -> bool {
    if !avx512f_available() {
        return false;
    }
    assert!(buf.len() >= 32);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, `buf.len() >= 32`.
        unsafe {
            let p = buf.as_mut_ptr().cast::<Complex<f64>>();
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 24]>());
            fft_32_f64_raw(p, p, tw, inverse);
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified, `buf.len() >= 32`.
        unsafe {
            let p = buf.as_mut_ptr().cast::<Complex<f32>>();
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 24]>());
            fft_32_f32_raw(p, p, tw, inverse);
        }
        return true;
    }
    false
}

#[inline]
pub(crate) fn try_fft_64<F: Float>(
    buf: &mut [Complex<F>],
    twiddles: &[Complex<F>; 56],
    inverse: bool,
) -> bool {
    if !avx512f_available() {
        return false;
    }
    assert!(buf.len() >= 64);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, `buf.len() >= 64`.
        unsafe {
            let p = buf.as_mut_ptr().cast::<Complex<f64>>();
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 56]>());
            fft_64_f64_raw(p, p, tw, inverse);
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified, `buf.len() >= 64`.
        unsafe {
            let p = buf.as_mut_ptr().cast::<Complex<f32>>();
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 56]>());
            fft_64_f32_raw(p, p, tw, inverse);
        }
        return true;
    }
    false
}

#[inline]
pub(crate) fn try_fft_128<F: Float>(
    buf: &mut [Complex<F>],
    twiddles: &[Complex<F>; 112],
    inverse: bool,
) -> bool {
    if !avx512f_available() {
        return false;
    }
    assert!(buf.len() >= 128);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, `buf.len() >= 128`.
        unsafe {
            let p = buf.as_mut_ptr().cast::<Complex<f64>>();
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 112]>());
            fft_128_f64_raw(p, p, tw, inverse);
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified, `buf.len() >= 128`.
        unsafe {
            let p = buf.as_mut_ptr().cast::<Complex<f32>>();
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 112]>());
            fft_128_f32_raw(p, p, tw, inverse);
        }
        return true;
    }
    false
}

#[inline]
pub(crate) fn try_rfft_forward_32<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    twiddles_fwd: &[Complex<F>],
) -> bool {
    const {
        assert!(core::mem::size_of::<Complex<f64>>() == 2 * core::mem::size_of::<f64>());
        assert!(core::mem::align_of::<Complex<f64>>() == core::mem::align_of::<f64>());
        assert!(core::mem::size_of::<Complex<f32>>() == 2 * core::mem::size_of::<f32>());
        assert!(core::mem::align_of::<Complex<f32>>() == core::mem::align_of::<f32>());
    }
    if !avx512f_available() {
        return false;
    }
    assert!(input.len() >= 32 && output.len() >= 17 && twiddles_fwd.len() >= 16);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `Complex<f64>` has identical alignment to `f64` and `2*size_of::<f64>()`, `avx512f` verified.
        unsafe {
            let src = input.as_ptr().cast::<Complex<f64>>();
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f64>>(), 17);
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 16);
            fft_16_f64_raw(src, out.as_mut_ptr(), false);
            backend_aos_f64::rfft_unpack_even_in_place(out, tw);
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified.
        unsafe {
            let src = input.as_ptr().cast::<Complex<f32>>();
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f32>>(), 17);
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 16);
            fft_16_f32_raw(src, out.as_mut_ptr(), false);
            backend_aos_f32::rfft_unpack_even_in_place(out, tw);
        }
        return true;
    }
    false
}

#[inline]
pub(crate) fn try_irfft_inverse_32<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) -> bool {
    if !avx512f_available() {
        return false;
    }
    assert!(spectrum.len() >= 17 && output.len() >= 32 && twiddles_fwd.len() >= 16);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, `Complex<f64>` matches `[f64; 2]` layout & alignment.
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f64>>(), 17);
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 16);
            let out_u = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>(),
                16,
            );
            backend_aos_f64::rfft_pack_even(spec, tw, out_u, scale.map(Float::to_f64));
            let p = output.as_mut_ptr().cast::<Complex<f64>>();
            fft_16_f64_raw(p, p, true);
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified.
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f32>>(), 17);
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 16);
            let out_u = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>(),
                16,
            );
            backend_aos_f32::rfft_pack_even(spec, tw, out_u, scale.map(|s| s.to_f64() as f32));
            let p = output.as_mut_ptr().cast::<Complex<f32>>();
            fft_16_f32_raw(p, p, true);
        }
        return true;
    }
    false
}

#[inline]
pub(crate) fn try_rfft_forward_64<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    tw32: &[Complex<F>; 24],
    twiddles_fwd: &[Complex<F>],
) -> bool {
    if !avx512f_available() {
        return false;
    }
    assert!(input.len() >= 64 && output.len() >= 33 && twiddles_fwd.len() >= 32);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified.
        unsafe {
            let src = input.as_ptr().cast::<Complex<f64>>();
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f64>>(), 33);
            let t32 = &*(tw32.as_ptr().cast::<[Complex<f64>; 24]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 32);
            fft_32_f64_raw(src, out.as_mut_ptr(), t32, false);
            backend_aos_f64::rfft_unpack_even_in_place(out, tw);
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified.
        unsafe {
            let src = input.as_ptr().cast::<Complex<f32>>();
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f32>>(), 33);
            let t32 = &*(tw32.as_ptr().cast::<[Complex<f32>; 24]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 32);
            fft_32_f32_raw(src, out.as_mut_ptr(), t32, false);
            backend_aos_f32::rfft_unpack_even_in_place(out, tw);
        }
        return true;
    }
    false
}

#[inline]
pub(crate) fn try_irfft_inverse_64<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    tw32: &[Complex<F>; 24],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) -> bool {
    if !avx512f_available() {
        return false;
    }
    assert!(spectrum.len() >= 33 && output.len() >= 64 && twiddles_fwd.len() >= 32);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified.
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f64>>(), 33);
            let t32 = &*(tw32.as_ptr().cast::<[Complex<f64>; 24]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 32);
            let out_u = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>(),
                32,
            );
            backend_aos_f64::rfft_pack_even(spec, tw, out_u, scale.map(Float::to_f64));
            let p = output.as_mut_ptr().cast::<Complex<f64>>();
            fft_32_f64_raw(p, p, t32, true);
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified.
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f32>>(), 33);
            let t32 = &*(tw32.as_ptr().cast::<[Complex<f32>; 24]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 32);
            let out_u = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>(),
                32,
            );
            backend_aos_f32::rfft_pack_even(spec, tw, out_u, scale.map(|s| s.to_f64() as f32));
            let p = output.as_mut_ptr().cast::<Complex<f32>>();
            fft_32_f32_raw(p, p, t32, true);
        }
        return true;
    }
    false
}

#[inline]
pub(crate) fn try_rfft_forward_128<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    tw64: &[Complex<F>; 56],
    twiddles_fwd: &[Complex<F>],
) -> bool {
    if !avx512f_available() {
        return false;
    }
    assert!(input.len() >= 128 && output.len() >= 65 && twiddles_fwd.len() >= 64);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified.
        unsafe {
            let src = input.as_ptr().cast::<Complex<f64>>();
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f64>>(), 65);
            let t64 = &*(tw64.as_ptr().cast::<[Complex<f64>; 56]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 64);
            fft_64_f64_raw(src, out.as_mut_ptr(), t64, false);
            backend_aos_f64::rfft_unpack_even_in_place(out, tw);
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified.
        unsafe {
            let src = input.as_ptr().cast::<Complex<f32>>();
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f32>>(), 65);
            let t64 = &*(tw64.as_ptr().cast::<[Complex<f32>; 56]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 64);
            fft_64_f32_raw(src, out.as_mut_ptr(), t64, false);
            backend_aos_f32::rfft_unpack_even_in_place(out, tw);
        }
        return true;
    }
    false
}

#[inline]
pub(crate) fn try_irfft_inverse_128<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    tw64: &[Complex<F>; 56],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) -> bool {
    if !avx512f_available() {
        return false;
    }
    assert!(spectrum.len() >= 65 && output.len() >= 128 && twiddles_fwd.len() >= 64);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified.
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f64>>(), 65);
            let t64 = &*(tw64.as_ptr().cast::<[Complex<f64>; 56]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 64);
            let out_u = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>(),
                64,
            );
            backend_aos_f64::rfft_pack_even(spec, tw, out_u, scale.map(Float::to_f64));
            let p = output.as_mut_ptr().cast::<Complex<f64>>();
            fft_64_f64_raw(p, p, t64, true);
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified.
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f32>>(), 65);
            let t64 = &*(tw64.as_ptr().cast::<[Complex<f32>; 56]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 64);
            let out_u = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>(),
                64,
            );
            backend_aos_f32::rfft_pack_even(spec, tw, out_u, scale.map(|s| s.to_f64() as f32));
            let p = output.as_mut_ptr().cast::<Complex<f32>>();
            fft_64_f32_raw(p, p, t64, true);
        }
        return true;
    }
    false
}

#[inline]
pub(crate) fn try_rfft_forward_256<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    tw128: &[Complex<F>; 112],
    twiddles_fwd: &[Complex<F>],
) -> bool {
    if !avx512f_available() {
        return false;
    }
    assert!(input.len() >= 256 && output.len() >= 129 && twiddles_fwd.len() >= 128);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified.
        unsafe {
            let src = input.as_ptr().cast::<Complex<f64>>();
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f64>>(), 129);
            let t128 = &*(tw128.as_ptr().cast::<[Complex<f64>; 112]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 128);
            fft_128_f64_raw(src, out.as_mut_ptr(), t128, false);
            backend_aos_f64::rfft_unpack_even_in_place(out, tw);
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified.
        unsafe {
            let src = input.as_ptr().cast::<Complex<f32>>();
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f32>>(), 129);
            let t128 = &*(tw128.as_ptr().cast::<[Complex<f32>; 112]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 128);
            fft_128_f32_raw(src, out.as_mut_ptr(), t128, false);
            backend_aos_f32::rfft_unpack_even_in_place(out, tw);
        }
        return true;
    }
    false
}

#[inline]
pub(crate) fn try_irfft_inverse_256<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    tw128: &[Complex<F>; 112],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) -> bool {
    if !avx512f_available() {
        return false;
    }
    assert!(spectrum.len() >= 129 && output.len() >= 256 && twiddles_fwd.len() >= 128);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified.
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f64>>(), 129);
            let t128 = &*(tw128.as_ptr().cast::<[Complex<f64>; 112]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 128);
            let out_u = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>(),
                128,
            );
            backend_aos_f64::rfft_pack_even(spec, tw, out_u, scale.map(Float::to_f64));
            let p = output.as_mut_ptr().cast::<Complex<f64>>();
            fft_128_f64_raw(p, p, t128, true);
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified.
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f32>>(), 129);
            let t128 = &*(tw128.as_ptr().cast::<[Complex<f32>; 112]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 128);
            let out_u = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>(),
                128,
            );
            backend_aos_f32::rfft_pack_even(spec, tw, out_u, scale.map(|s| s.to_f64() as f32));
            let p = output.as_mut_ptr().cast::<Complex<f32>>();
            fft_128_f32_raw(p, p, t128, true);
        }
        return true;
    }
    false
}

#[inline]
pub(crate) fn supports_direct_cols<F: Float>(rows: usize, cols: usize) -> bool {
    if !avx512f_available() {
        return false;
    }

    let min_cols = if TypeId::of::<F>() == TypeId::of::<f64>() {
        4
    } else if TypeId::of::<F>() == TypeId::of::<f32>() {
        8
    } else {
        return false;
    };

    if cols < min_cols {
        return false;
    }

    let elem_bytes = core::mem::size_of::<Complex<F>>();
    let total_bytes = rows.saturating_mul(cols).saturating_mul(elem_bytes);
    let row_bytes = cols.saturating_mul(elem_bytes);

    match rows {
        2 | 4 | 8 | 16 => total_bytes <= 65_536,
        32 | 64 => total_bytes <= 65_536 && row_bytes <= 1024,
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn try_fft_cols_direct<F: Float>(
    data: &mut [Complex<F>],
    rows: usize,
    cols: usize,
    tw32: Option<&[Complex<F>; 24]>,
    tw64: Option<&[Complex<F>; 56]>,
    inverse: bool,
    scale: Option<F>,
) -> bool {
    if !supports_direct_cols::<F>(rows, cols) {
        return false;
    }
    assert!(data.len() >= rows * cols);

    let simd_cols = if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, `data.len() >= rows * cols`.
        let s = unsafe {
            core::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<Complex<f64>>(), rows * cols)
        };
        let sc = scale.map(Float::to_f64);
        let done = cols & !3;

        // SAFETY: `avx512f` verified via `supports_direct_cols`.
        unsafe {
            match rows {
                2 => cols_f64::fft_cols_2(s, cols, done, sc),
                4 => cols_f64::fft_cols_4(s, cols, done, inverse, sc),
                8 => cols_f64::fft_cols_8(s, cols, done, inverse, sc),
                16 => cols_f64::fft_cols_16(s, cols, done, inverse, sc),
                32 => {
                    let Some(tw) = tw32 else { return false };
                    let tw = &*(tw.as_ptr().cast::<[Complex<f64>; 24]>());
                    cols_f64::fft_cols_32(s, cols, done, tw, inverse, sc);
                }
                64 => {
                    let Some(tw) = tw64 else { return false };
                    let tw = &*(tw.as_ptr().cast::<[Complex<f64>; 56]>());
                    cols_f64::fft_cols_64(s, cols, done, tw, inverse, sc);
                }
                _ => return false,
            }
        }
        done
    } else if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified, `data.len() >= rows * cols`.
        let s = unsafe {
            core::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<Complex<f32>>(), rows * cols)
        };
        let sc = scale.map(|v| v.to_f64() as f32);
        let done = cols & !7;

        // SAFETY: `avx512f` verified via `supports_direct_cols`.
        unsafe {
            match rows {
                2 => cols_f32::fft_cols_2(s, cols, done, sc),
                4 => cols_f32::fft_cols_4(s, cols, done, inverse, sc),
                8 => cols_f32::fft_cols_8(s, cols, done, inverse, sc),
                16 => cols_f32::fft_cols_16(s, cols, done, inverse, sc),
                32 => {
                    let Some(tw) = tw32 else { return false };
                    let tw = &*(tw.as_ptr().cast::<[Complex<f32>; 24]>());
                    cols_f32::fft_cols_32(s, cols, done, tw, inverse, sc);
                }
                64 => {
                    let Some(tw) = tw64 else { return false };
                    let tw = &*(tw.as_ptr().cast::<[Complex<f32>; 56]>());
                    cols_f32::fft_cols_64(s, cols, done, tw, inverse, sc);
                }
                _ => return false,
            }
        }
        done
    } else {
        return false;
    };

    if simd_cols < cols {
        let mut col_buf = [Complex::new(F::ZERO, F::ZERO); 64];
        let col = &mut col_buf[..rows];

        for c in simd_cols..cols {
            for (r, slot) in col.iter_mut().enumerate() {
                *slot = data[r * cols + c];
            }
            match rows {
                2 => super::codelets::fft_2(col),
                4 => super::codelets::fft_4(col, inverse),
                8 => super::codelets::fft_8(col, inverse),
                16 => super::codelets::fft_16(col, inverse),
                32 => super::codelets::fft_32(col, tw32.unwrap(), inverse),
                64 => super::codelets::fft_64(col, tw64.unwrap(), inverse),
                _ => unreachable!(),
            }
            if let Some(s) = scale {
                for (r, &val) in col.iter().enumerate() {
                    data[r * cols + c] = Complex::new(val.re * s, val.im * s);
                }
            } else {
                for (r, &val) in col.iter().enumerate() {
                    data[r * cols + c] = val;
                }
            }
        }
    }

    true
}

// ============================================================================
// Zen 5 AVX-512F DCT-II Reorder & Post-Twiddle Kernels
// ============================================================================

#[target_feature(enable = "avx512f")]
unsafe fn dct2_reorder_f64_avx512(input: &[f64], out: &mut [MaybeUninit<f64>]) {
    let n = input.len();
    let half = n / 2;
    let inp = input.as_ptr();
    let outp = out.as_mut_ptr().cast::<f64>();
    let idx = _mm512_setr_epi64(0, 2, 4, 6, 7, 5, 3, 1);

    let mut m = 0usize;
    while m + 4 <= half {
        // SAFETY: `2 * m + 8 <= 2 * half <= n`, `m + 4 <= half`, `n - m - 4 >= half`.
        unsafe {
            let v = _mm512_loadu_pd(inp.add(2 * m));
            let p = _mm512_permutexvar_pd(idx, v);
            _mm256_storeu_pd(outp.add(m), _mm512_castpd512_pd256(p));
            _mm256_storeu_pd(outp.add(n - m - 4), _mm512_extractf64x4_pd::<1>(p));
        }
        m += 4;
    }
    while m < half {
        // SAFETY: `2 * m + 1 < n`, `m < half`, `n - 1 - m >= half`.
        unsafe {
            outp.add(m).write(*inp.add(2 * m));
            outp.add(n - 1 - m).write(*inp.add(2 * m + 1));
        }
        m += 1;
    }
    if !n.is_multiple_of(2) {
        // SAFETY: `n` is odd, so `half == (n - 1) / 2` and `2 * half == n - 1`.
        unsafe {
            outp.add(half).write(*inp.add(n - 1));
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn dct2_reorder_f32_avx512(input: &[f32], out: &mut [MaybeUninit<f32>]) {
    let n = input.len();
    let half = n / 2;
    let inp = input.as_ptr();
    let outp = out.as_mut_ptr().cast::<f32>();
    let idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 15, 13, 11, 9, 7, 5, 3, 1);

    let mut m = 0usize;
    while m + 8 <= half {
        // SAFETY: `2 * m + 16 <= 2 * half <= n`, `m + 8 <= half`, `n - m - 8 >= half`.
        unsafe {
            let v = _mm512_loadu_ps(inp.add(2 * m));
            let p = _mm512_permutexvar_ps(idx, v);
            _mm256_storeu_ps(outp.add(m), _mm512_castps512_ps256(p));
            _mm256_storeu_ps(outp.add(n - m - 8), _mm512_extractf32x8_ps::<1>(p));
        }
        m += 8;
    }
    while m < half {
        // SAFETY: `2 * m + 1 < n`, `m < half`, `n - 1 - m >= half`.
        unsafe {
            outp.add(m).write(*inp.add(2 * m));
            outp.add(n - 1 - m).write(*inp.add(2 * m + 1));
        }
        m += 1;
    }
    if !n.is_multiple_of(2) {
        // SAFETY: `n` is odd, so `half == (n - 1) / 2` and `2 * half == n - 1`.
        unsafe {
            outp.add(half).write(*inp.add(n - 1));
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn dct2_post_f64_avx512(
    spec: &[Complex<f64>],
    twiddles_scaled: &[Complex<f64>],
    output: &mut [f64],
    scale0: f64,
) {
    let n = output.len();
    let pairs = (n - 1) / 2;
    let sp = spec.as_ptr().cast::<f64>();
    let tp = twiddles_scaled.as_ptr().cast::<f64>();
    let op = output.as_mut_ptr();

    // SAFETY: `n >= 2` so `spec[0]` and `output[0]` are valid.
    unsafe {
        *op = scale0 * (*sp);
    }

    let deint = _mm512_setr_epi64(0, 2, 4, 6, 7, 5, 3, 1);
    let sign_mask = _mm256_set1_pd(-0.0_f64);

    let mut k = 1usize;
    while k + 3 <= pairs {
        // SAFETY: `k + 3 <= pairs <= spec.len() - 1`, `n - k - 3 >= n - pairs >= pairs + 1`.
        unsafe {
            let s = _mm512_loadu_pd(sp.add(2 * k));
            let t = _mm512_loadu_pd(tp.add(2 * k));
            let t_re = _mm512_movedup_pd(t);
            let t_im = _mm512_permute_pd::<0xFF>(t);
            let s_sw = _mm512_permute_pd::<0x55>(s);
            let prod = _mm512_fmaddsub_pd(s, t_re, _mm512_mul_pd(s_sw, t_im));
            let p = _mm512_permutexvar_pd(deint, prod);
            let re = _mm512_castpd512_pd256(p);
            let neg_im_rev = _mm256_xor_pd(_mm512_extractf64x4_pd::<1>(p), sign_mask);
            _mm256_storeu_pd(op.add(k), re);
            _mm256_storeu_pd(op.add(n - k - 3), neg_im_rev);
        }
        k += 4;
    }

    while k <= pairs {
        // SAFETY: `k <= pairs < spec.len()`, `n - k < n`.
        unsafe {
            let z = *spec.get_unchecked(k);
            let w = *twiddles_scaled.get_unchecked(k);
            let re = z.re.mul_add(w.re, -(z.im * w.im));
            let im = z.re.mul_add(w.im, z.im * w.re);
            *op.add(k) = re;
            *op.add(n - k) = -im;
        }
        k += 1;
    }

    if n.is_multiple_of(2) {
        let mid = n / 2;
        // SAFETY: `mid == n / 2 < spec.len()` and `mid < n`.
        unsafe {
            let z = *spec.get_unchecked(mid);
            let w = *twiddles_scaled.get_unchecked(mid);
            *op.add(mid) = z.re.mul_add(w.re, -(z.im * w.im));
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn dct2_post_f32_avx512(
    spec: &[Complex<f32>],
    twiddles_scaled: &[Complex<f32>],
    output: &mut [f32],
    scale0: f32,
) {
    let n = output.len();
    let pairs = (n - 1) / 2;
    let sp = spec.as_ptr().cast::<f32>();
    let tp = twiddles_scaled.as_ptr().cast::<f32>();
    let op = output.as_mut_ptr();

    // SAFETY: `n >= 2` so `spec[0]` and `output[0]` are valid.
    unsafe {
        *op = scale0 * (*sp);
    }

    let deint = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 15, 13, 11, 9, 7, 5, 3, 1);
    let sign_mask = _mm256_set1_ps(-0.0_f32);

    let mut k = 1usize;
    while k + 7 <= pairs {
        // SAFETY: `k + 7 <= pairs <= spec.len() - 1`, `n - k - 7 >= pairs + 1`.
        unsafe {
            let s = _mm512_loadu_ps(sp.add(2 * k));
            let t = _mm512_loadu_ps(tp.add(2 * k));
            let t_re = _mm512_moveldup_ps(t);
            let t_im = _mm512_movehdup_ps(t);
            let s_sw = _mm512_permute_ps::<0xB1>(s);
            let prod = _mm512_fmaddsub_ps(s, t_re, _mm512_mul_ps(s_sw, t_im));
            let p = _mm512_permutexvar_ps(deint, prod);
            let re = _mm512_castps512_ps256(p);
            let neg_im_rev = _mm256_xor_ps(_mm512_extractf32x8_ps::<1>(p), sign_mask);
            _mm256_storeu_ps(op.add(k), re);
            _mm256_storeu_ps(op.add(n - k - 7), neg_im_rev);
        }
        k += 8;
    }

    while k <= pairs {
        // SAFETY: `k <= pairs < spec.len()`, `n - k < n`.
        unsafe {
            let z = *spec.get_unchecked(k);
            let w = *twiddles_scaled.get_unchecked(k);
            let re = z.re.mul_add(w.re, -(z.im * w.im));
            let im = z.re.mul_add(w.im, z.im * w.re);
            *op.add(k) = re;
            *op.add(n - k) = -im;
        }
        k += 1;
    }

    if n.is_multiple_of(2) {
        let mid = n / 2;
        // SAFETY: `mid == n / 2 < spec.len()` and `mid < n`.
        unsafe {
            let z = *spec.get_unchecked(mid);
            let w = *twiddles_scaled.get_unchecked(mid);
            *op.add(mid) = z.re.mul_add(w.re, -(z.im * w.im));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn dct2_reorder_f64_avx512vl(input: &[f64], out: &mut [MaybeUninit<f64>]) {
    let n = input.len();
    let half = n / 2;
    let inp = input.as_ptr();
    let outp = out.as_mut_ptr().cast::<f64>();
    let idx = _mm512_setr_epi64(0, 2, 4, 6, 7, 5, 3, 1);

    let mut m = 0usize;
    while m + 4 <= half {
        // SAFETY: `2 * m + 8 <= 2 * half <= n`, `m + 4 <= half`, `n - m - 4 >= half`.
        unsafe {
            let v = _mm512_loadu_pd(inp.add(2 * m));
            let p = _mm512_permutexvar_pd(idx, v);
            _mm256_storeu_pd(outp.add(m), _mm512_castpd512_pd256(p));
            _mm256_storeu_pd(outp.add(n - m - 4), _mm512_extractf64x4_pd::<1>(p));
        }
        m += 4;
    }
    if m < half && n >= m + 4 {
        let rem = half - m;
        let load_mask = ((1u16 << (2 * rem)) - 1) as __mmask8;
        let lo_mask = ((1u16 << rem) - 1) as __mmask8;
        let hi_mask = ((0x0Fu16 << (4 - rem)) & 0x0F) as __mmask8;
        // SAFETY: `2 * m + 2 * rem == 2 * half <= n`, `m + rem == half`, `n - m >= 4`, and
        // `hi_mask` only enables lanes `(4 - rem)..4` mapping to `(n - m - rem)..(n - m)`.
        unsafe {
            let v = _mm512_maskz_loadu_pd(load_mask, inp.add(2 * m));
            let p = _mm512_permutexvar_pd(idx, v);
            _mm256_mask_storeu_pd(outp.add(m), lo_mask, _mm512_castpd512_pd256(p));
            _mm256_mask_storeu_pd(outp.add(n - m - 4), hi_mask, _mm512_extractf64x4_pd::<1>(p));
        }
        m = half;
    }
    while m < half {
        // SAFETY: `2 * m + 1 < n`, `m < half`, `n - 1 - m >= half`.
        unsafe {
            outp.add(m).write(*inp.add(2 * m));
            outp.add(n - 1 - m).write(*inp.add(2 * m + 1));
        }
        m += 1;
    }
    if !n.is_multiple_of(2) {
        // SAFETY: `n` is odd, so `half == (n - 1) / 2` and `2 * half == n - 1`.
        unsafe {
            outp.add(half).write(*inp.add(n - 1));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn dct2_reorder_f32_avx512vl(input: &[f32], out: &mut [MaybeUninit<f32>]) {
    let n = input.len();
    let half = n / 2;
    let inp = input.as_ptr();
    let outp = out.as_mut_ptr().cast::<f32>();
    let idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 15, 13, 11, 9, 7, 5, 3, 1);

    let mut m = 0usize;
    while m + 8 <= half {
        // SAFETY: `2 * m + 16 <= 2 * half <= n`, `m + 8 <= half`, `n - m - 8 >= half`.
        unsafe {
            let v = _mm512_loadu_ps(inp.add(2 * m));
            let p = _mm512_permutexvar_ps(idx, v);
            _mm256_storeu_ps(outp.add(m), _mm512_castps512_ps256(p));
            _mm256_storeu_ps(outp.add(n - m - 8), _mm512_extractf32x8_ps::<1>(p));
        }
        m += 8;
    }
    if m < half && n >= m + 8 {
        let rem = half - m;
        let load_mask = ((1u32 << (2 * rem)) - 1) as __mmask16;
        let lo_mask = ((1u16 << rem) - 1) as __mmask8;
        let hi_mask = ((0xFFu16 << (8 - rem)) & 0xFF) as __mmask8;
        // SAFETY: `2 * m + 2 * rem == 2 * half <= n`, `m + rem == half`, `n - m >= 8`, and
        // `hi_mask` only enables lanes `(8 - rem)..8` mapping to `(n - m - rem)..(n - m)`.
        unsafe {
            let v = _mm512_maskz_loadu_ps(load_mask, inp.add(2 * m));
            let p = _mm512_permutexvar_ps(idx, v);
            _mm256_mask_storeu_ps(outp.add(m), lo_mask, _mm512_castps512_ps256(p));
            _mm256_mask_storeu_ps(outp.add(n - m - 8), hi_mask, _mm512_extractf32x8_ps::<1>(p));
        }
        m = half;
    }
    while m < half {
        // SAFETY: `2 * m + 1 < n`, `m < half`, `n - 1 - m >= half`.
        unsafe {
            outp.add(m).write(*inp.add(2 * m));
            outp.add(n - 1 - m).write(*inp.add(2 * m + 1));
        }
        m += 1;
    }
    if !n.is_multiple_of(2) {
        // SAFETY: `n` is odd, so `half == (n - 1) / 2` and `2 * half == n - 1`.
        unsafe {
            outp.add(half).write(*inp.add(n - 1));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn dct2_post_f64_avx512vl(
    spec: &[Complex<f64>],
    twiddles_scaled: &[Complex<f64>],
    output: &mut [f64],
    scale0: f64,
) {
    let n = output.len();
    let pairs = (n - 1) / 2;
    let sp = spec.as_ptr().cast::<f64>();
    let tp = twiddles_scaled.as_ptr().cast::<f64>();
    let op = output.as_mut_ptr();

    // SAFETY: `n >= 2` so `spec[0]` and `output[0]` are valid.
    unsafe {
        *op = scale0 * (*sp);
    }

    let deint = _mm512_setr_epi64(0, 2, 4, 6, 7, 5, 3, 1);
    let sign_mask = _mm256_set1_pd(-0.0_f64);

    let mut k = 1usize;
    while k + 3 <= pairs {
        // SAFETY: `k + 3 <= pairs <= spec.len() - 1`, `n - k - 3 >= n - pairs >= pairs + 1`.
        unsafe {
            let s = _mm512_loadu_pd(sp.add(2 * k));
            let t = _mm512_loadu_pd(tp.add(2 * k));
            let t_re = _mm512_movedup_pd(t);
            let t_im = _mm512_permute_pd::<0xFF>(t);
            let s_sw = _mm512_permute_pd::<0x55>(s);
            let prod = _mm512_fmaddsub_pd(s, t_re, _mm512_mul_pd(s_sw, t_im));
            let p = _mm512_permutexvar_pd(deint, prod);
            let re = _mm512_castpd512_pd256(p);
            let neg_im_rev = _mm256_xor_pd(_mm512_extractf64x4_pd::<1>(p), sign_mask);
            _mm256_storeu_pd(op.add(k), re);
            _mm256_storeu_pd(op.add(n - k - 3), neg_im_rev);
        }
        k += 4;
    }

    if k <= pairs && n >= k + 3 {
        let rem = pairs - k + 1;
        let load_mask = ((1u16 << (2 * rem)) - 1) as __mmask8;
        let lo_mask = ((1u16 << rem) - 1) as __mmask8;
        let hi_mask = ((0x0Fu16 << (4 - rem)) & 0x0F) as __mmask8;
        // SAFETY: `k + rem - 1 == pairs < spec.len()`, `n - k >= 3`, and `hi_mask` writes
        // exclusively into `(n - k - rem + 1)..=(n - k)`.
        unsafe {
            let s = _mm512_maskz_loadu_pd(load_mask, sp.add(2 * k));
            let t = _mm512_maskz_loadu_pd(load_mask, tp.add(2 * k));
            let t_re = _mm512_movedup_pd(t);
            let t_im = _mm512_permute_pd::<0xFF>(t);
            let s_sw = _mm512_permute_pd::<0x55>(s);
            let prod = _mm512_fmaddsub_pd(s, t_re, _mm512_mul_pd(s_sw, t_im));
            let p = _mm512_permutexvar_pd(deint, prod);
            let re = _mm512_castpd512_pd256(p);
            let neg_im_rev = _mm256_xor_pd(_mm512_extractf64x4_pd::<1>(p), sign_mask);
            _mm256_mask_storeu_pd(op.add(k), lo_mask, re);
            _mm256_mask_storeu_pd(op.add(n - k - 3), hi_mask, neg_im_rev);
        }
        k = pairs + 1;
    }

    while k <= pairs {
        // SAFETY: `k <= pairs < spec.len()`, `n - k < n`.
        unsafe {
            let z = *spec.get_unchecked(k);
            let w = *twiddles_scaled.get_unchecked(k);
            let re = z.re.mul_add(w.re, -(z.im * w.im));
            let im = z.re.mul_add(w.im, z.im * w.re);
            *op.add(k) = re;
            *op.add(n - k) = -im;
        }
        k += 1;
    }

    if n.is_multiple_of(2) {
        let mid = n / 2;
        // SAFETY: `mid == n / 2 < spec.len()` and `mid < n`.
        unsafe {
            let z = *spec.get_unchecked(mid);
            let w = *twiddles_scaled.get_unchecked(mid);
            *op.add(mid) = z.re.mul_add(w.re, -(z.im * w.im));
        }
    }
}

#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn dct2_post_f32_avx512vl(
    spec: &[Complex<f32>],
    twiddles_scaled: &[Complex<f32>],
    output: &mut [f32],
    scale0: f32,
) {
    let n = output.len();
    let pairs = (n - 1) / 2;
    let sp = spec.as_ptr().cast::<f32>();
    let tp = twiddles_scaled.as_ptr().cast::<f32>();
    let op = output.as_mut_ptr();

    // SAFETY: `n >= 2` so `spec[0]` and `output[0]` are valid.
    unsafe {
        *op = scale0 * (*sp);
    }

    let deint = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 15, 13, 11, 9, 7, 5, 3, 1);
    let sign_mask = _mm256_set1_ps(-0.0_f32);

    let mut k = 1usize;
    while k + 7 <= pairs {
        // SAFETY: `k + 7 <= pairs <= spec.len() - 1`, `n - k - 7 >= pairs + 1`.
        unsafe {
            let s = _mm512_loadu_ps(sp.add(2 * k));
            let t = _mm512_loadu_ps(tp.add(2 * k));
            let t_re = _mm512_moveldup_ps(t);
            let t_im = _mm512_movehdup_ps(t);
            let s_sw = _mm512_permute_ps::<0xB1>(s);
            let prod = _mm512_fmaddsub_ps(s, t_re, _mm512_mul_ps(s_sw, t_im));
            let p = _mm512_permutexvar_ps(deint, prod);
            let re = _mm512_castps512_ps256(p);
            let neg_im_rev = _mm256_xor_ps(_mm512_extractf32x8_ps::<1>(p), sign_mask);
            _mm256_storeu_ps(op.add(k), re);
            _mm256_storeu_ps(op.add(n - k - 7), neg_im_rev);
        }
        k += 8;
    }

    if k <= pairs && n >= k + 7 {
        let rem = pairs - k + 1;
        let load_mask = ((1u32 << (2 * rem)) - 1) as __mmask16;
        let lo_mask = ((1u16 << rem) - 1) as __mmask8;
        let hi_mask = ((0xFFu16 << (8 - rem)) & 0xFF) as __mmask8;
        // SAFETY: `k + rem - 1 == pairs < spec.len()`, `n - k >= 7`, and `hi_mask` writes
        // exclusively into `(n - k - rem + 1)..=(n - k)`.
        unsafe {
            let s = _mm512_maskz_loadu_ps(load_mask, sp.add(2 * k));
            let t = _mm512_maskz_loadu_ps(load_mask, tp.add(2 * k));
            let t_re = _mm512_moveldup_ps(t);
            let t_im = _mm512_movehdup_ps(t);
            let s_sw = _mm512_permute_ps::<0xB1>(s);
            let prod = _mm512_fmaddsub_ps(s, t_re, _mm512_mul_ps(s_sw, t_im));
            let p = _mm512_permutexvar_ps(deint, prod);
            let re = _mm512_castps512_ps256(p);
            let neg_im_rev = _mm256_xor_ps(_mm512_extractf32x8_ps::<1>(p), sign_mask);
            _mm256_mask_storeu_ps(op.add(k), lo_mask, re);
            _mm256_mask_storeu_ps(op.add(n - k - 7), hi_mask, neg_im_rev);
        }
        k = pairs + 1;
    }

    while k <= pairs {
        // SAFETY: `k <= pairs < spec.len()`, `n - k < n`.
        unsafe {
            let z = *spec.get_unchecked(k);
            let w = *twiddles_scaled.get_unchecked(k);
            let re = z.re.mul_add(w.re, -(z.im * w.im));
            let im = z.re.mul_add(w.im, z.im * w.re);
            *op.add(k) = re;
            *op.add(n - k) = -im;
        }
        k += 1;
    }

    if n.is_multiple_of(2) {
        let mid = n / 2;
        // SAFETY: `mid == n / 2 < spec.len()` and `mid < n`.
        unsafe {
            let z = *spec.get_unchecked(mid);
            let w = *twiddles_scaled.get_unchecked(mid);
            *op.add(mid) = z.re.mul_add(w.re, -(z.im * w.im));
        }
    }
}

#[inline]
pub(crate) fn try_dct2_reorder<F: Float>(input: &[F], out: &mut [MaybeUninit<F>]) -> bool {
    if !avx512f_available() {
        return false;
    }
    assert_eq!(input.len(), out.len());
    let use_vl = avx512vl_available();

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` (and `avx512vl` when `use_vl`) verified, lengths match.
        unsafe {
            let inp = core::slice::from_raw_parts(input.as_ptr().cast::<f64>(), input.len());
            let outp = core::slice::from_raw_parts_mut(
                out.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                out.len(),
            );
            if use_vl {
                dct2_reorder_f64_avx512vl(inp, outp);
            } else {
                dct2_reorder_f64_avx512(inp, outp);
            }
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` (and `avx512vl` when `use_vl`) verified, lengths match.
        unsafe {
            let inp = core::slice::from_raw_parts(input.as_ptr().cast::<f32>(), input.len());
            let outp = core::slice::from_raw_parts_mut(
                out.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                out.len(),
            );
            if use_vl {
                dct2_reorder_f32_avx512vl(inp, outp);
            } else {
                dct2_reorder_f32_avx512(inp, outp);
            }
        }
        return true;
    }
    false
}

#[inline]
pub(crate) fn try_dct2_post<F: Float>(
    spec: &[Complex<F>],
    twiddles_scaled: &[Complex<F>],
    output: &mut [F],
    scale0: F,
) -> bool {
    if !avx512f_available() || output.len() < 2 {
        return false;
    }
    let spec_len = output.len() / 2 + 1;
    assert!(spec.len() >= spec_len && twiddles_scaled.len() >= spec_len);
    let use_vl = avx512vl_available();

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` (and `avx512vl` when `use_vl`) verified, lengths asserted above.
        unsafe {
            let sp = core::slice::from_raw_parts(spec.as_ptr().cast::<Complex<f64>>(), spec_len);
            let tp = core::slice::from_raw_parts(
                twiddles_scaled.as_ptr().cast::<Complex<f64>>(),
                spec_len,
            );
            let op =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<f64>(), output.len());
            if use_vl {
                dct2_post_f64_avx512vl(sp, tp, op, scale0.to_f64());
            } else {
                dct2_post_f64_avx512(sp, tp, op, scale0.to_f64());
            }
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` (and `avx512vl` when `use_vl`) verified, lengths asserted above.
        unsafe {
            let sp = core::slice::from_raw_parts(spec.as_ptr().cast::<Complex<f32>>(), spec_len);
            let tp = core::slice::from_raw_parts(
                twiddles_scaled.as_ptr().cast::<Complex<f32>>(),
                spec_len,
            );
            let op =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<f32>(), output.len());
            if use_vl {
                dct2_post_f32_avx512vl(sp, tp, op, scale0.to_f64() as f32);
            } else {
                dct2_post_f32_avx512(sp, tp, op, scale0.to_f64() as f32);
            }
        }
        return true;
    }
    false
}
