//! x86_64 AVX2 + FMA [`SimdVec`](super::SimdVec) implementations (`f64x4`, `f32x8`).

use core::arch::x86_64::{
    __m256, __m256d, _CMP_GT_OQ, _mm_add_pd, _mm_add_ps, _mm_add_sd, _mm_add_ss, _mm_cvtsd_f64,
    _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps, _mm_unpackhi_pd, _mm256_add_epi32,
    _mm256_add_epi64, _mm256_add_pd, _mm256_add_ps, _mm256_and_pd, _mm256_and_ps, _mm256_castpd_ps,
    _mm256_castpd_si256, _mm256_castpd256_pd128, _mm256_castps_pd, _mm256_castps_si256,
    _mm256_castps256_ps128, _mm256_castsi256_pd, _mm256_castsi256_ps, _mm256_cmp_pd, _mm256_cmp_ps,
    _mm256_extractf128_pd, _mm256_extractf128_ps, _mm256_fmadd_pd, _mm256_fmadd_ps,
    _mm256_fmsub_pd, _mm256_fmsub_ps, _mm256_fnmadd_pd, _mm256_fnmadd_ps, _mm256_loadu_pd,
    _mm256_loadu_ps, _mm256_max_pd, _mm256_max_ps, _mm256_mul_pd, _mm256_mul_ps,
    _mm256_permute2f128_pd, _mm256_permute2f128_ps, _mm256_permute4x64_pd,
    _mm256_permutevar8x32_ps, _mm256_set1_epi32, _mm256_set1_epi64x, _mm256_set1_pd,
    _mm256_set1_ps, _mm256_setr_epi32, _mm256_shuffle_ps, _mm256_slli_epi32, _mm256_slli_epi64,
    _mm256_sqrt_pd, _mm256_sqrt_ps, _mm256_storeu_pd, _mm256_storeu_ps, _mm256_sub_pd,
    _mm256_sub_ps, _mm256_unpackhi_pd, _mm256_unpackhi_ps, _mm256_unpacklo_pd, _mm256_unpacklo_ps,
    _mm256_xor_pd, _mm256_xor_ps,
};
use core::mem::MaybeUninit;

use broomstick_complex::Complex;

use super::SimdVec;

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn transpose_4x4_f64(r0: __m256d, r1: __m256d, r2: __m256d, r3: __m256d) -> [__m256d; 4] {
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
    unsafe fn fnmadd(self, b: Self, c: Self) -> Self {
        Self(_mm256_fnmadd_pd(self.0, b.0, c.0))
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
    unsafe fn load_transposed_real_block(base: *const f64, row_stride: usize, out: &mut [Self]) {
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
    unsafe fn fnmadd(self, b: Self, c: Self) -> Self {
        Self(_mm256_fnmadd_ps(self.0, b.0, c.0))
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
    unsafe fn load_transposed_real_block(base: *const f32, row_stride: usize, out: &mut [Self]) {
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
