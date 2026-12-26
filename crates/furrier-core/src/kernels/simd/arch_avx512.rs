//! x86_64 AVX-512F [`SimdVec`](super::SimdVec) implementations (`f64x8`, `f32x16`).

use core::arch::x86_64::{
    __m512, __m512d, _CMP_GT_OQ, _mm_add_pd, _mm_add_ps, _mm_add_sd, _mm_add_ss, _mm_cvtsd_f64,
    _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps, _mm_unpackhi_pd, _mm256_add_pd, _mm256_add_ps,
    _mm256_castpd_ps, _mm256_castpd256_pd128, _mm256_castps256_ps128, _mm256_extractf128_pd,
    _mm256_extractf128_ps, _mm512_add_epi32, _mm512_add_epi64, _mm512_add_pd, _mm512_add_ps,
    _mm512_castpd_si512, _mm512_castpd512_pd256, _mm512_castps_pd, _mm512_castps_si512,
    _mm512_castps512_ps256, _mm512_castsi512_pd, _mm512_castsi512_ps, _mm512_cmp_pd_mask,
    _mm512_cmp_ps_mask, _mm512_extractf64x4_pd, _mm512_fmadd_pd, _mm512_fmadd_ps, _mm512_fmsub_pd,
    _mm512_fmsub_ps, _mm512_fnmadd_pd, _mm512_fnmadd_ps, _mm512_loadu_pd, _mm512_loadu_ps,
    _mm512_maskz_mov_pd, _mm512_maskz_mov_ps, _mm512_max_pd, _mm512_max_ps, _mm512_mul_pd,
    _mm512_mul_ps, _mm512_permutex2var_pd, _mm512_permutex2var_ps, _mm512_set1_epi32,
    _mm512_set1_epi64, _mm512_set1_pd, _mm512_set1_ps, _mm512_setr_epi32, _mm512_setr_epi64,
    _mm512_shuffle_f32x4, _mm512_shuffle_f64x2, _mm512_shuffle_ps, _mm512_slli_epi32,
    _mm512_slli_epi64, _mm512_sqrt_pd, _mm512_sqrt_ps, _mm512_storeu_pd, _mm512_storeu_ps,
    _mm512_sub_pd, _mm512_sub_ps, _mm512_unpackhi_pd, _mm512_unpackhi_ps, _mm512_unpacklo_pd,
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
    unsafe fn fnmadd(self, b: Self, c: Self) -> Self {
        Self(_mm512_fnmadd_pd(self.0, b.0, c.0))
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
    unsafe fn load_transposed_real_block(base: *const f64, row_stride: usize, out: &mut [Self]) {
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
    unsafe fn fnmadd(self, b: Self, c: Self) -> Self {
        Self(_mm512_fnmadd_ps(self.0, b.0, c.0))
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
        let idx_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        let idx_odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);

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

        let idx_lo = _mm512_setr_epi32(0, 8, 1, 9, 2, 10, 3, 11, 16, 24, 17, 25, 18, 26, 19, 27);
        let idx_hi = _mm512_setr_epi32(4, 12, 5, 13, 6, 14, 7, 15, 20, 28, 21, 29, 22, 30, 23, 31);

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
    unsafe fn load_transposed_real_block(base: *const f32, row_stride: usize, out: &mut [Self]) {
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
        let idx_re = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        let idx_im = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);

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
        let idx_re = _mm512_setr_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
        let idx_im = _mm512_setr_epi32(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);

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
