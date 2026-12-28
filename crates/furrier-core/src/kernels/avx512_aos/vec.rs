//! Interleaved complex ZMM vector abstraction (`Avx512C64x4`, `Avx512C32x8`) and transposes.

use core::arch::x86_64::{
    __m512, __m512d, __mmask8, __mmask16, _mm512_add_pd, _mm512_add_ps, _mm512_castpd_ps,
    _mm512_castps_pd, _mm512_fmadd_pd, _mm512_fmadd_ps, _mm512_fmaddsub_pd, _mm512_fmaddsub_ps,
    _mm512_fmsubadd_pd, _mm512_fmsubadd_ps, _mm512_loadu_pd, _mm512_loadu_ps,
    _mm512_mask_storeu_pd, _mm512_mask_storeu_ps, _mm512_maskz_loadu_pd, _mm512_maskz_loadu_ps,
    _mm512_movedup_pd, _mm512_movehdup_ps, _mm512_moveldup_ps, _mm512_mul_pd, _mm512_mul_ps,
    _mm512_permute_pd, _mm512_permute_ps, _mm512_permutex2var_pd, _mm512_permutexvar_pd,
    _mm512_set1_pd, _mm512_set1_ps, _mm512_setr_epi64, _mm512_setr_pd, _mm512_setr_ps,
    _mm512_shuffle_f64x2, _mm512_storeu_pd, _mm512_storeu_ps, _mm512_sub_pd, _mm512_sub_ps,
};
use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::super::simd::arch_avx512::transpose_8x8_f64;

pub(super) trait Avx512ComplexVec: Copy {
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
pub(super) struct Avx512C64x4(pub(super) __m512d);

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
pub(super) struct Avx512C32x8(pub(super) __m512);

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
