//! x86_64 AVX-512F / AVX2+FMA in-register small Split-Complex (SoA) codelets (`N = 16..128`).

use core::any::TypeId;
use core::arch::x86_64::{
    __m128, __m256, __m256d, _mm_add_ps, _mm_fmadd_ps, _mm_fmsub_ps, _mm_loadu_ps, _mm_movehl_ps,
    _mm_movelh_ps, _mm_mul_ps, _mm_set1_ps, _mm_storeu_ps, _mm_sub_ps, _mm_unpackhi_ps,
    _mm_unpacklo_ps, _mm256_castpd_ps, _mm256_castps_pd, _mm256_castps256_ps128,
    _mm256_extractf128_ps, _mm256_permute2f128_pd, _mm256_permute2f128_ps, _mm256_shuffle_ps,
    _mm256_unpackhi_pd, _mm256_unpackhi_ps, _mm256_unpacklo_pd, _mm256_unpacklo_ps,
    _mm512_castpd_ps, _mm512_castpd256_pd512, _mm512_castpd512_pd256, _mm512_castps_pd,
    _mm512_castps512_ps256, _mm512_extractf64x4_pd, _mm512_insertf64x4, _mm512_loadu_pd,
    _mm512_loadu_ps, _mm512_setr_ps, _mm512_storeu_pd, _mm512_storeu_ps,
};

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::super::simd::arch_avx512::transpose_8x8_f64;
use super::super::simd::{
    Avx2F32x8, Avx2F64x4, Avx512F32x16, Avx512F64x8, SimdVec, avx512f_available, simd_available,
};

// ---- 128-bit f32 helpers (4 lanes, zero stack spills for N = 16/32 f32) ----

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn cmul_m128(ar: __m128, ai: __m128, br: __m128, bi: __m128) -> (__m128, __m128) {
    (
        _mm_fmsub_ps(ar, br, _mm_mul_ps(ai, bi)),
        _mm_fmadd_ps(ar, bi, _mm_mul_ps(ai, br)),
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn bfly4_m128(
    v0r: __m128,
    v0i: __m128,
    v1r: __m128,
    v1i: __m128,
    v2r: __m128,
    v2i: __m128,
    v3r: __m128,
    v3i: __m128,
    inverse: bool,
) -> [(__m128, __m128); 4] {
    let t0r = _mm_add_ps(v0r, v2r);
    let t0i = _mm_add_ps(v0i, v2i);
    let t1r = _mm_sub_ps(v0r, v2r);
    let t1i = _mm_sub_ps(v0i, v2i);
    let t2r = _mm_add_ps(v1r, v3r);
    let t2i = _mm_add_ps(v1i, v3i);
    let t3r = _mm_sub_ps(v1r, v3r);
    let t3i = _mm_sub_ps(v1i, v3i);

    if inverse {
        [
            (_mm_add_ps(t0r, t2r), _mm_add_ps(t0i, t2i)),
            (_mm_sub_ps(t1r, t3i), _mm_add_ps(t1i, t3r)),
            (_mm_sub_ps(t0r, t2r), _mm_sub_ps(t0i, t2i)),
            (_mm_add_ps(t1r, t3i), _mm_sub_ps(t1i, t3r)),
        ]
    } else {
        [
            (_mm_add_ps(t0r, t2r), _mm_add_ps(t0i, t2i)),
            (_mm_add_ps(t1r, t3i), _mm_sub_ps(t1i, t3r)),
            (_mm_sub_ps(t0r, t2r), _mm_sub_ps(t0i, t2i)),
            (_mm_sub_ps(t1r, t3i), _mm_add_ps(t1i, t3r)),
        ]
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn bfly8_m128(v: [(__m128, __m128); 8], inverse: bool) -> [(__m128, __m128); 8] {
    let c = _mm_set1_ps(core::f64::consts::FRAC_1_SQRT_2 as f32);
    let neg_c = _mm_set1_ps(-(core::f64::consts::FRAC_1_SQRT_2 as f32));
    // SAFETY: `avx2,fma` enabled on caller.
    let (e, o) = unsafe {
        (
            bfly4_m128(
                v[0].0, v[0].1, v[2].0, v[2].1, v[4].0, v[4].1, v[6].0, v[6].1, inverse,
            ),
            bfly4_m128(
                v[1].0, v[1].1, v[3].0, v[3].1, v[5].0, v[5].1, v[7].0, v[7].1, inverse,
            ),
        )
    };

    if inverse {
        let u1 = (
            _mm_mul_ps(c, _mm_sub_ps(o[1].0, o[1].1)),
            _mm_mul_ps(c, _mm_add_ps(o[1].1, o[1].0)),
        );
        let u3 = (
            _mm_mul_ps(neg_c, _mm_add_ps(o[3].0, o[3].1)),
            _mm_mul_ps(c, _mm_sub_ps(o[3].0, o[3].1)),
        );
        [
            (_mm_add_ps(e[0].0, o[0].0), _mm_add_ps(e[0].1, o[0].1)),
            (_mm_add_ps(e[1].0, u1.0), _mm_add_ps(e[1].1, u1.1)),
            (_mm_sub_ps(e[2].0, o[2].1), _mm_add_ps(e[2].1, o[2].0)),
            (_mm_add_ps(e[3].0, u3.0), _mm_add_ps(e[3].1, u3.1)),
            (_mm_sub_ps(e[0].0, o[0].0), _mm_sub_ps(e[0].1, o[0].1)),
            (_mm_sub_ps(e[1].0, u1.0), _mm_sub_ps(e[1].1, u1.1)),
            (_mm_add_ps(e[2].0, o[2].1), _mm_sub_ps(e[2].1, o[2].0)),
            (_mm_sub_ps(e[3].0, u3.0), _mm_sub_ps(e[3].1, u3.1)),
        ]
    } else {
        let u1 = (
            _mm_mul_ps(c, _mm_add_ps(o[1].0, o[1].1)),
            _mm_mul_ps(c, _mm_sub_ps(o[1].1, o[1].0)),
        );
        let u3 = (
            _mm_mul_ps(c, _mm_sub_ps(o[3].1, o[3].0)),
            _mm_mul_ps(neg_c, _mm_add_ps(o[3].0, o[3].1)),
        );
        [
            (_mm_add_ps(e[0].0, o[0].0), _mm_add_ps(e[0].1, o[0].1)),
            (_mm_add_ps(e[1].0, u1.0), _mm_add_ps(e[1].1, u1.1)),
            (_mm_add_ps(e[2].0, o[2].1), _mm_sub_ps(e[2].1, o[2].0)),
            (_mm_add_ps(e[3].0, u3.0), _mm_add_ps(e[3].1, u3.1)),
            (_mm_sub_ps(e[0].0, o[0].0), _mm_sub_ps(e[0].1, o[0].1)),
            (_mm_sub_ps(e[1].0, u1.0), _mm_sub_ps(e[1].1, u1.1)),
            (_mm_sub_ps(e[2].0, o[2].1), _mm_add_ps(e[2].1, o[2].0)),
            (_mm_sub_ps(e[3].0, u3.0), _mm_sub_ps(e[3].1, u3.1)),
        ]
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn transpose_4x4_f32(r0: __m128, r1: __m128, r2: __m128, r3: __m128) -> [__m128; 4] {
    let t0 = _mm_unpacklo_ps(r0, r1);
    let t1 = _mm_unpackhi_ps(r0, r1);
    let t2 = _mm_unpacklo_ps(r2, r3);
    let t3 = _mm_unpackhi_ps(r2, r3);
    [
        _mm_movelh_ps(t0, t2),
        _mm_movehl_ps(t2, t0),
        _mm_movelh_ps(t1, t3),
        _mm_movehl_ps(t3, t1),
    ]
}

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

    let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
    let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
    let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
    let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
    let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
    let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
    let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
    let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

    [
        _mm256_permute2f128_ps::<0x20>(u0, u4),
        _mm256_permute2f128_ps::<0x20>(u1, u5),
        _mm256_permute2f128_ps::<0x20>(u2, u6),
        _mm256_permute2f128_ps::<0x20>(u3, u7),
        _mm256_permute2f128_ps::<0x31>(u0, u4),
        _mm256_permute2f128_ps::<0x31>(u1, u5),
        _mm256_permute2f128_ps::<0x31>(u2, u6),
        _mm256_permute2f128_ps::<0x31>(u3, u7),
    ]
}

// ---- Generic SimdVec butterfly helpers (specialized via #[inline(always)]) ----

#[inline(always)]
unsafe fn cmul_v<V: SimdVec>(ar: V, ai: V, br: V, bi: V, inverse: bool) -> (V, V) {
    // SAFETY: caller guarantees target features for `V`.
    unsafe {
        if inverse {
            (ar.fmadd(br, ai.mul(bi)), ai.fmsub(br, ar.mul(bi)))
        } else {
            (ar.fmsub(br, ai.mul(bi)), ar.fmadd(bi, ai.mul(br)))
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
    // SAFETY: caller guarantees target features for `V`.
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

#[inline(always)]
unsafe fn bfly8_v<V: SimdVec>(v: [(V, V); 8], c: V, neg_c: V, inverse: bool) -> [(V, V); 8] {
    // SAFETY: caller guarantees target features for `V`.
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

#[inline(always)]
unsafe fn bfly16_v<V: SimdVec>(v: [(V, V); 16], inverse: bool) -> [(V, V); 16] {
    // SAFETY: caller guarantees target features for `V`.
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

// ---- N = 16 (4x4 in-register, zero stack scratch) ----

#[inline]
pub(super) fn try_fft_16<F: Float>(re: &mut [F], im: &mut [F], inverse: bool) -> bool {
    if !simd_available() {
        return false;
    }
    assert!(re.len() >= 16 && im.len() >= 16);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx2+fma` verified, bounds >= 16.
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), 16);
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), 16);
            fft_16_f64(r, i, inverse);
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx2+fma` verified, bounds >= 16.
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), 16);
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), 16);
            fft_16_f32(r, i, inverse);
        }
        return true;
    }
    false
}

#[target_feature(enable = "avx2,fma")]
unsafe fn fft_16_f64(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let c8 = 0.923_879_532_511_286_7_f64;
    let s8 = 0.382_683_432_365_089_8_f64;
    let sq = core::f64::consts::FRAC_1_SQRT_2;
    let sgn = if inverse { 1.0_f64 } else { -1.0_f64 };

    // SAFETY: `re.len() >= 16`, `im.len() >= 16`, `avx2+fma` enabled.
    unsafe {
        let mut y = bfly4_v(
            Avx2F64x4::load_real(rp),
            Avx2F64x4::load_real(ip),
            Avx2F64x4::load_real(rp.add(4)),
            Avx2F64x4::load_real(ip.add(4)),
            Avx2F64x4::load_real(rp.add(8)),
            Avx2F64x4::load_real(ip.add(8)),
            Avx2F64x4::load_real(rp.add(12)),
            Avx2F64x4::load_real(ip.add(12)),
            inverse,
        );

        let w1r = [1.0, c8, sq, s8];
        let w1i = [0.0, sgn * s8, sgn * sq, sgn * c8];
        let w2r = [1.0, sq, 0.0, -sq];
        let w2i = [0.0, sgn * sq, sgn, sgn * sq];
        let w3r = [1.0, s8, -sq, -c8];
        let w3i = [0.0, sgn * c8, sgn * sq, -sgn * s8];

        y[1] = cmul_v(
            y[1].0,
            y[1].1,
            Avx2F64x4::load_real(w1r.as_ptr()),
            Avx2F64x4::load_real(w1i.as_ptr()),
            false,
        );
        y[2] = cmul_v(
            y[2].0,
            y[2].1,
            Avx2F64x4::load_real(w2r.as_ptr()),
            Avx2F64x4::load_real(w2i.as_ptr()),
            false,
        );
        y[3] = cmul_v(
            y[3].0,
            y[3].1,
            Avx2F64x4::load_real(w3r.as_ptr()),
            Avx2F64x4::load_real(w3i.as_ptr()),
            false,
        );

        let tr = transpose_4x4_f64(y[0].0.0, y[1].0.0, y[2].0.0, y[3].0.0);
        let ti = transpose_4x4_f64(y[0].1.0, y[1].1.0, y[2].1.0, y[3].1.0);

        let out = bfly4_v(
            Avx2F64x4(tr[0]),
            Avx2F64x4(ti[0]),
            Avx2F64x4(tr[1]),
            Avx2F64x4(ti[1]),
            Avx2F64x4(tr[2]),
            Avx2F64x4(ti[2]),
            Avx2F64x4(tr[3]),
            Avx2F64x4(ti[3]),
            inverse,
        );

        for (k2, &(or, oi)) in out.iter().enumerate() {
            Avx2F64x4::store_real(rp.add(4 * k2).cast(), or);
            Avx2F64x4::store_real(ip.add(4 * k2).cast(), oi);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn fft_16_f32(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let c8 = 0.923_879_532_511_286_7_f64 as f32;
    let s8 = 0.382_683_432_365_089_8_f64 as f32;
    let sq = core::f64::consts::FRAC_1_SQRT_2 as f32;
    let sgn = if inverse { 1.0_f32 } else { -1.0_f32 };

    // SAFETY: `re.len() >= 16`, `im.len() >= 16`, `avx2+fma` enabled.
    unsafe {
        let mut y = bfly4_m128(
            _mm_loadu_ps(rp),
            _mm_loadu_ps(ip),
            _mm_loadu_ps(rp.add(4)),
            _mm_loadu_ps(ip.add(4)),
            _mm_loadu_ps(rp.add(8)),
            _mm_loadu_ps(ip.add(8)),
            _mm_loadu_ps(rp.add(12)),
            _mm_loadu_ps(ip.add(12)),
            inverse,
        );

        let w1r = [1.0_f32, c8, sq, s8];
        let w1i = [0.0_f32, sgn * s8, sgn * sq, sgn * c8];
        let w2r = [1.0_f32, sq, 0.0, -sq];
        let w2i = [0.0_f32, sgn * sq, sgn, sgn * sq];
        let w3r = [1.0_f32, s8, -sq, -c8];
        let w3i = [0.0_f32, sgn * c8, sgn * sq, -sgn * s8];

        y[1] = cmul_m128(
            y[1].0,
            y[1].1,
            _mm_loadu_ps(w1r.as_ptr()),
            _mm_loadu_ps(w1i.as_ptr()),
        );
        y[2] = cmul_m128(
            y[2].0,
            y[2].1,
            _mm_loadu_ps(w2r.as_ptr()),
            _mm_loadu_ps(w2i.as_ptr()),
        );
        y[3] = cmul_m128(
            y[3].0,
            y[3].1,
            _mm_loadu_ps(w3r.as_ptr()),
            _mm_loadu_ps(w3i.as_ptr()),
        );

        let tr = transpose_4x4_f32(y[0].0, y[1].0, y[2].0, y[3].0);
        let ti = transpose_4x4_f32(y[0].1, y[1].1, y[2].1, y[3].1);

        let out = bfly4_m128(
            tr[0], ti[0], tr[1], ti[1], tr[2], ti[2], tr[3], ti[3], inverse,
        );

        for (k2, &(or, oi)) in out.iter().enumerate() {
            _mm_storeu_ps(rp.add(4 * k2), or);
            _mm_storeu_ps(ip.add(4 * k2), oi);
        }
    }
}

// ---- N = 32 (4x8 in-register) ----

#[inline]
pub(super) fn try_fft_32<F: Float>(
    re: &mut [F],
    im: &mut [F],
    twiddles: &[Complex<F>; 24],
    inverse: bool,
) -> bool {
    if !simd_available() {
        return false;
    }
    assert!(re.len() >= 32 && im.len() >= 32);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        if !avx512f_available() {
            return false;
        }
        // SAFETY: `TypeId` proves `F == f64`, `avx512f+avx2+fma` verified, bounds >= 32.
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), 32);
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), 32);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 24]>());
            fft_32_f64_avx512(r, i, tw, inverse);
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx2+fma` verified, bounds >= 32.
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), 32);
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), 32);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 24]>());
            fft_32_f32_avx2(r, i, tw, inverse);
        }
        return true;
    }
    false
}

#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn fft_32_f64_avx512(
    re: &mut [f64],
    im: &mut [f64],
    twiddles: &[Complex<f64>; 24],
    inverse: bool,
) {
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let tp = twiddles.as_ptr();

    // SAFETY: `re.len() >= 32`, `im.len() >= 32`, `twiddles.len() == 24`, `avx512f+avx2+fma`.
    unsafe {
        let mut y = bfly4_v(
            Avx512F64x8(_mm512_loadu_pd(rp)),
            Avx512F64x8(_mm512_loadu_pd(ip)),
            Avx512F64x8(_mm512_loadu_pd(rp.add(8))),
            Avx512F64x8(_mm512_loadu_pd(ip.add(8))),
            Avx512F64x8(_mm512_loadu_pd(rp.add(16))),
            Avx512F64x8(_mm512_loadu_pd(ip.add(16))),
            Avx512F64x8(_mm512_loadu_pd(rp.add(24))),
            Avx512F64x8(_mm512_loadu_pd(ip.add(24))),
            inverse,
        );

        for (k1, slot) in y.iter_mut().enumerate().skip(1) {
            let (wr, wi) = Avx512F64x8::load_complex(tp.add((k1 - 1) * 8));
            *slot = cmul_v(slot.0, slot.1, wr, wi, inverse);
        }

        let tr_lo = transpose_4x4_f64(
            _mm512_castpd512_pd256(y[0].0.0),
            _mm512_castpd512_pd256(y[1].0.0),
            _mm512_castpd512_pd256(y[2].0.0),
            _mm512_castpd512_pd256(y[3].0.0),
        );
        let ti_lo = transpose_4x4_f64(
            _mm512_castpd512_pd256(y[0].1.0),
            _mm512_castpd512_pd256(y[1].1.0),
            _mm512_castpd512_pd256(y[2].1.0),
            _mm512_castpd512_pd256(y[3].1.0),
        );
        let tr_hi = transpose_4x4_f64(
            _mm512_extractf64x4_pd::<1>(y[0].0.0),
            _mm512_extractf64x4_pd::<1>(y[1].0.0),
            _mm512_extractf64x4_pd::<1>(y[2].0.0),
            _mm512_extractf64x4_pd::<1>(y[3].0.0),
        );
        let ti_hi = transpose_4x4_f64(
            _mm512_extractf64x4_pd::<1>(y[0].1.0),
            _mm512_extractf64x4_pd::<1>(y[1].1.0),
            _mm512_extractf64x4_pd::<1>(y[2].1.0),
            _mm512_extractf64x4_pd::<1>(y[3].1.0),
        );

        let c = Avx2F64x4::splat(core::f64::consts::FRAC_1_SQRT_2);
        let neg_c = Avx2F64x4::splat(-core::f64::consts::FRAC_1_SQRT_2);
        let x = [
            (Avx2F64x4(tr_lo[0]), Avx2F64x4(ti_lo[0])),
            (Avx2F64x4(tr_lo[1]), Avx2F64x4(ti_lo[1])),
            (Avx2F64x4(tr_lo[2]), Avx2F64x4(ti_lo[2])),
            (Avx2F64x4(tr_lo[3]), Avx2F64x4(ti_lo[3])),
            (Avx2F64x4(tr_hi[0]), Avx2F64x4(ti_hi[0])),
            (Avx2F64x4(tr_hi[1]), Avx2F64x4(ti_hi[1])),
            (Avx2F64x4(tr_hi[2]), Avx2F64x4(ti_hi[2])),
            (Avx2F64x4(tr_hi[3]), Avx2F64x4(ti_hi[3])),
        ];
        let out = bfly8_v(x, c, neg_c, inverse);

        for (k2, &(or, oi)) in out.iter().enumerate() {
            Avx2F64x4::store_real(rp.add(4 * k2).cast(), or);
            Avx2F64x4::store_real(ip.add(4 * k2).cast(), oi);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn fft_32_f32_avx2(
    re: &mut [f32],
    im: &mut [f32],
    twiddles: &[Complex<f32>; 24],
    inverse: bool,
) {
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let tp = twiddles.as_ptr();

    // SAFETY: `re.len() >= 32`, `im.len() >= 32`, `twiddles.len() == 24`, `avx2+fma`.
    unsafe {
        let mut y = bfly4_v(
            Avx2F32x8::load_real(rp),
            Avx2F32x8::load_real(ip),
            Avx2F32x8::load_real(rp.add(8)),
            Avx2F32x8::load_real(ip.add(8)),
            Avx2F32x8::load_real(rp.add(16)),
            Avx2F32x8::load_real(ip.add(16)),
            Avx2F32x8::load_real(rp.add(24)),
            Avx2F32x8::load_real(ip.add(24)),
            inverse,
        );

        for (k1, slot) in y.iter_mut().enumerate().skip(1) {
            let (wr, wi) = Avx2F32x8::load_complex(tp.add((k1 - 1) * 8));
            *slot = cmul_v(slot.0, slot.1, wr, wi, inverse);
        }

        let tr_lo = transpose_4x4_f32(
            _mm256_castps256_ps128(y[0].0.0),
            _mm256_castps256_ps128(y[1].0.0),
            _mm256_castps256_ps128(y[2].0.0),
            _mm256_castps256_ps128(y[3].0.0),
        );
        let ti_lo = transpose_4x4_f32(
            _mm256_castps256_ps128(y[0].1.0),
            _mm256_castps256_ps128(y[1].1.0),
            _mm256_castps256_ps128(y[2].1.0),
            _mm256_castps256_ps128(y[3].1.0),
        );
        let tr_hi = transpose_4x4_f32(
            _mm256_extractf128_ps::<1>(y[0].0.0),
            _mm256_extractf128_ps::<1>(y[1].0.0),
            _mm256_extractf128_ps::<1>(y[2].0.0),
            _mm256_extractf128_ps::<1>(y[3].0.0),
        );
        let ti_hi = transpose_4x4_f32(
            _mm256_extractf128_ps::<1>(y[0].1.0),
            _mm256_extractf128_ps::<1>(y[1].1.0),
            _mm256_extractf128_ps::<1>(y[2].1.0),
            _mm256_extractf128_ps::<1>(y[3].1.0),
        );

        let out = bfly8_m128(
            [
                (tr_lo[0], ti_lo[0]),
                (tr_lo[1], ti_lo[1]),
                (tr_lo[2], ti_lo[2]),
                (tr_lo[3], ti_lo[3]),
                (tr_hi[0], ti_hi[0]),
                (tr_hi[1], ti_hi[1]),
                (tr_hi[2], ti_hi[2]),
                (tr_hi[3], ti_hi[3]),
            ],
            inverse,
        );

        for (k2, &(or, oi)) in out.iter().enumerate() {
            _mm_storeu_ps(rp.add(4 * k2), or);
            _mm_storeu_ps(ip.add(4 * k2), oi);
        }
    }
}

// ---- N = 64 (8x8 fully in-register in 512-bit ZMM for f64, 256-bit YMM for f32) ----

#[inline]
pub(super) fn try_fft_64<F: Float>(
    re: &mut [F],
    im: &mut [F],
    twiddles: &[Complex<F>; 56],
    inverse: bool,
) -> bool {
    if !simd_available() {
        return false;
    }
    assert!(re.len() >= 64 && im.len() >= 64);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        if !avx512f_available() {
            return false;
        }
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, bounds >= 64.
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), 64);
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), 64);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 56]>());
            fft_64_f64_avx512(r, i, tw, inverse);
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx2+fma` verified, bounds >= 64.
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), 64);
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), 64);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 56]>());
            fft_64_f32_avx2(r, i, tw, inverse);
        }
        return true;
    }
    false
}

#[target_feature(enable = "avx512f")]
unsafe fn fft_64_f64_avx512(
    re: &mut [f64],
    im: &mut [f64],
    twiddles: &[Complex<f64>; 56],
    inverse: bool,
) {
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let tp = twiddles.as_ptr();

    // SAFETY: `re.len() >= 64`, `im.len() >= 64`, `twiddles.len() == 56`, `avx512f`.
    unsafe {
        let c = Avx512F64x8::splat(core::f64::consts::FRAC_1_SQRT_2);
        let neg_c = Avx512F64x8::splat(-core::f64::consts::FRAC_1_SQRT_2);

        let x = [
            (
                Avx512F64x8(_mm512_loadu_pd(rp)),
                Avx512F64x8(_mm512_loadu_pd(ip)),
            ),
            (
                Avx512F64x8(_mm512_loadu_pd(rp.add(8))),
                Avx512F64x8(_mm512_loadu_pd(ip.add(8))),
            ),
            (
                Avx512F64x8(_mm512_loadu_pd(rp.add(16))),
                Avx512F64x8(_mm512_loadu_pd(ip.add(16))),
            ),
            (
                Avx512F64x8(_mm512_loadu_pd(rp.add(24))),
                Avx512F64x8(_mm512_loadu_pd(ip.add(24))),
            ),
            (
                Avx512F64x8(_mm512_loadu_pd(rp.add(32))),
                Avx512F64x8(_mm512_loadu_pd(ip.add(32))),
            ),
            (
                Avx512F64x8(_mm512_loadu_pd(rp.add(40))),
                Avx512F64x8(_mm512_loadu_pd(ip.add(40))),
            ),
            (
                Avx512F64x8(_mm512_loadu_pd(rp.add(48))),
                Avx512F64x8(_mm512_loadu_pd(ip.add(48))),
            ),
            (
                Avx512F64x8(_mm512_loadu_pd(rp.add(56))),
                Avx512F64x8(_mm512_loadu_pd(ip.add(56))),
            ),
        ];

        let mut y = bfly8_v(x, c, neg_c, inverse);
        for (k1, slot) in y.iter_mut().enumerate().skip(1) {
            let (wr, wi) = Avx512F64x8::load_complex(tp.add((k1 - 1) * 8));
            *slot = cmul_v(slot.0, slot.1, wr, wi, inverse);
        }

        let tr = transpose_8x8_f64([
            y[0].0.0, y[1].0.0, y[2].0.0, y[3].0.0, y[4].0.0, y[5].0.0, y[6].0.0, y[7].0.0,
        ]);
        let ti = transpose_8x8_f64([
            y[0].1.0, y[1].1.0, y[2].1.0, y[3].1.0, y[4].1.0, y[5].1.0, y[6].1.0, y[7].1.0,
        ]);

        let out = bfly8_v(
            [
                (Avx512F64x8(tr[0]), Avx512F64x8(ti[0])),
                (Avx512F64x8(tr[1]), Avx512F64x8(ti[1])),
                (Avx512F64x8(tr[2]), Avx512F64x8(ti[2])),
                (Avx512F64x8(tr[3]), Avx512F64x8(ti[3])),
                (Avx512F64x8(tr[4]), Avx512F64x8(ti[4])),
                (Avx512F64x8(tr[5]), Avx512F64x8(ti[5])),
                (Avx512F64x8(tr[6]), Avx512F64x8(ti[6])),
                (Avx512F64x8(tr[7]), Avx512F64x8(ti[7])),
            ],
            c,
            neg_c,
            inverse,
        );

        for (k2, &(or, oi)) in out.iter().enumerate() {
            _mm512_storeu_pd(rp.add(8 * k2), or.0);
            _mm512_storeu_pd(ip.add(8 * k2), oi.0);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn fft_64_f32_avx2(
    re: &mut [f32],
    im: &mut [f32],
    twiddles: &[Complex<f32>; 56],
    inverse: bool,
) {
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let tp = twiddles.as_ptr();

    // SAFETY: `re.len() >= 64`, `im.len() >= 64`, `twiddles.len() == 56`, `avx2+fma`.
    unsafe {
        let c = Avx2F32x8::splat(core::f64::consts::FRAC_1_SQRT_2 as f32);
        let neg_c = Avx2F32x8::splat(-(core::f64::consts::FRAC_1_SQRT_2 as f32));

        let x = [
            (Avx2F32x8::load_real(rp), Avx2F32x8::load_real(ip)),
            (
                Avx2F32x8::load_real(rp.add(8)),
                Avx2F32x8::load_real(ip.add(8)),
            ),
            (
                Avx2F32x8::load_real(rp.add(16)),
                Avx2F32x8::load_real(ip.add(16)),
            ),
            (
                Avx2F32x8::load_real(rp.add(24)),
                Avx2F32x8::load_real(ip.add(24)),
            ),
            (
                Avx2F32x8::load_real(rp.add(32)),
                Avx2F32x8::load_real(ip.add(32)),
            ),
            (
                Avx2F32x8::load_real(rp.add(40)),
                Avx2F32x8::load_real(ip.add(40)),
            ),
            (
                Avx2F32x8::load_real(rp.add(48)),
                Avx2F32x8::load_real(ip.add(48)),
            ),
            (
                Avx2F32x8::load_real(rp.add(56)),
                Avx2F32x8::load_real(ip.add(56)),
            ),
        ];

        let mut y = bfly8_v(x, c, neg_c, inverse);
        for (k1, slot) in y.iter_mut().enumerate().skip(1) {
            let (wr, wi) = Avx2F32x8::load_complex(tp.add((k1 - 1) * 8));
            *slot = cmul_v(slot.0, slot.1, wr, wi, inverse);
        }

        let tr = transpose_8x8_f32([
            y[0].0.0, y[1].0.0, y[2].0.0, y[3].0.0, y[4].0.0, y[5].0.0, y[6].0.0, y[7].0.0,
        ]);
        let ti = transpose_8x8_f32([
            y[0].1.0, y[1].1.0, y[2].1.0, y[3].1.0, y[4].1.0, y[5].1.0, y[6].1.0, y[7].1.0,
        ]);

        let out = bfly8_v(
            [
                (Avx2F32x8(tr[0]), Avx2F32x8(ti[0])),
                (Avx2F32x8(tr[1]), Avx2F32x8(ti[1])),
                (Avx2F32x8(tr[2]), Avx2F32x8(ti[2])),
                (Avx2F32x8(tr[3]), Avx2F32x8(ti[3])),
                (Avx2F32x8(tr[4]), Avx2F32x8(ti[4])),
                (Avx2F32x8(tr[5]), Avx2F32x8(ti[5])),
                (Avx2F32x8(tr[6]), Avx2F32x8(ti[6])),
                (Avx2F32x8(tr[7]), Avx2F32x8(ti[7])),
            ],
            c,
            neg_c,
            inverse,
        );

        for (k2, &(or, oi)) in out.iter().enumerate() {
            Avx2F32x8::store_real(rp.add(8 * k2).cast(), or);
            Avx2F32x8::store_real(ip.add(8 * k2).cast(), oi);
        }
    }
}

// ---- N = 128 (8x16 full 512-bit ZMM for f64 and 512-bit/256-bit for f32) ----

#[inline]
pub(super) fn try_fft_128<F: Float>(
    re: &mut [F],
    im: &mut [F],
    twiddles: &[Complex<F>; 112],
    inverse: bool,
) -> bool {
    if !(avx512f_available() && simd_available()) {
        return false;
    }
    assert!(re.len() >= 128 && im.len() >= 128);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, bounds >= 128.
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f64>(), 128);
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f64>(), 128);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 112]>());
            fft_128_f64_avx512(r, i, tw, inverse);
        }
        return true;
    }
    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f+avx2+fma` verified, bounds >= 128.
        unsafe {
            let r = core::slice::from_raw_parts_mut(re.as_mut_ptr().cast::<f32>(), 128);
            let i = core::slice::from_raw_parts_mut(im.as_mut_ptr().cast::<f32>(), 128);
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 112]>());
            fft_128_f32_avx512(r, i, tw, inverse);
        }
        return true;
    }
    false
}

#[target_feature(enable = "avx512f")]
unsafe fn fft_128_f64_avx512(
    re: &mut [f64],
    im: &mut [f64],
    twiddles: &[Complex<f64>; 112],
    inverse: bool,
) {
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let tp = twiddles.as_ptr();

    // SAFETY: `re.len() >= 128`, `im.len() >= 128`, `twiddles.len() == 112`, `avx512f`.
    unsafe {
        let c = Avx512F64x8::splat(core::f64::consts::FRAC_1_SQRT_2);
        let neg_c = Avx512F64x8::splat(-core::f64::consts::FRAC_1_SQRT_2);
        let zero = Avx512F64x8::splat(0.0);
        let mut mid = [(zero, zero); 16];

        for half in 0..2usize {
            let col = 8 * half;
            let x = [
                (
                    Avx512F64x8(_mm512_loadu_pd(rp.add(col))),
                    Avx512F64x8(_mm512_loadu_pd(ip.add(col))),
                ),
                (
                    Avx512F64x8(_mm512_loadu_pd(rp.add(16 + col))),
                    Avx512F64x8(_mm512_loadu_pd(ip.add(16 + col))),
                ),
                (
                    Avx512F64x8(_mm512_loadu_pd(rp.add(32 + col))),
                    Avx512F64x8(_mm512_loadu_pd(ip.add(32 + col))),
                ),
                (
                    Avx512F64x8(_mm512_loadu_pd(rp.add(48 + col))),
                    Avx512F64x8(_mm512_loadu_pd(ip.add(48 + col))),
                ),
                (
                    Avx512F64x8(_mm512_loadu_pd(rp.add(64 + col))),
                    Avx512F64x8(_mm512_loadu_pd(ip.add(64 + col))),
                ),
                (
                    Avx512F64x8(_mm512_loadu_pd(rp.add(80 + col))),
                    Avx512F64x8(_mm512_loadu_pd(ip.add(80 + col))),
                ),
                (
                    Avx512F64x8(_mm512_loadu_pd(rp.add(96 + col))),
                    Avx512F64x8(_mm512_loadu_pd(ip.add(96 + col))),
                ),
                (
                    Avx512F64x8(_mm512_loadu_pd(rp.add(112 + col))),
                    Avx512F64x8(_mm512_loadu_pd(ip.add(112 + col))),
                ),
            ];

            let mut y = bfly8_v(x, c, neg_c, inverse);
            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let (wr, wi) = Avx512F64x8::load_complex(tp.add((k1 - 1) * 16 + col));
                *slot = cmul_v(slot.0, slot.1, wr, wi, inverse);
            }

            let tr = transpose_8x8_f64([
                y[0].0.0, y[1].0.0, y[2].0.0, y[3].0.0, y[4].0.0, y[5].0.0, y[6].0.0, y[7].0.0,
            ]);
            let ti = transpose_8x8_f64([
                y[0].1.0, y[1].1.0, y[2].1.0, y[3].1.0, y[4].1.0, y[5].1.0, y[6].1.0, y[7].1.0,
            ]);

            for r in 0..8usize {
                mid[col + r] = (Avx512F64x8(tr[r]), Avx512F64x8(ti[r]));
            }
        }

        let out = bfly16_v(mid, inverse);
        for (k2, &(or, oi)) in out.iter().enumerate() {
            _mm512_storeu_pd(rp.add(8 * k2), or.0);
            _mm512_storeu_pd(ip.add(8 * k2), oi.0);
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn pack_m256_to_m512(lo: __m256, hi: __m256) -> Avx512F32x16 {
    Avx512F32x16(_mm512_castpd_ps(_mm512_insertf64x4::<1>(
        _mm512_castpd256_pd512(_mm256_castps_pd(lo)),
        _mm256_castps_pd(hi),
    )))
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn extract_hi_m256(v: Avx512F32x16) -> __m256 {
    _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v.0)))
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn splat_halves_f32(lo: f32, hi: f32) -> Avx512F32x16 {
    Avx512F32x16(_mm512_setr_ps(
        lo, lo, lo, lo, lo, lo, lo, lo, hi, hi, hi, hi, hi, hi, hi, hi,
    ))
}

#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn fft_128_f32_avx512(
    re: &mut [f32],
    im: &mut [f32],
    twiddles: &[Complex<f32>; 112],
    inverse: bool,
) {
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let tp = twiddles.as_ptr();

    // SAFETY: `re.len() >= 128`, `im.len() >= 128`, `twiddles.len() == 112`, `avx512f+avx2+fma`.
    unsafe {
        let c = Avx512F32x16::splat(core::f64::consts::FRAC_1_SQRT_2 as f32);
        let neg_c = Avx512F32x16::splat(-(core::f64::consts::FRAC_1_SQRT_2 as f32));

        let x = [
            (
                Avx512F32x16(_mm512_loadu_ps(rp)),
                Avx512F32x16(_mm512_loadu_ps(ip)),
            ),
            (
                Avx512F32x16(_mm512_loadu_ps(rp.add(16))),
                Avx512F32x16(_mm512_loadu_ps(ip.add(16))),
            ),
            (
                Avx512F32x16(_mm512_loadu_ps(rp.add(32))),
                Avx512F32x16(_mm512_loadu_ps(ip.add(32))),
            ),
            (
                Avx512F32x16(_mm512_loadu_ps(rp.add(48))),
                Avx512F32x16(_mm512_loadu_ps(ip.add(48))),
            ),
            (
                Avx512F32x16(_mm512_loadu_ps(rp.add(64))),
                Avx512F32x16(_mm512_loadu_ps(ip.add(64))),
            ),
            (
                Avx512F32x16(_mm512_loadu_ps(rp.add(80))),
                Avx512F32x16(_mm512_loadu_ps(ip.add(80))),
            ),
            (
                Avx512F32x16(_mm512_loadu_ps(rp.add(96))),
                Avx512F32x16(_mm512_loadu_ps(ip.add(96))),
            ),
            (
                Avx512F32x16(_mm512_loadu_ps(rp.add(112))),
                Avx512F32x16(_mm512_loadu_ps(ip.add(112))),
            ),
        ];

        let mut y = bfly8_v(x, c, neg_c, inverse);
        for (k1, slot) in y.iter_mut().enumerate().skip(1) {
            let (wr, wi) = Avx512F32x16::load_complex(tp.add((k1 - 1) * 16));
            *slot = cmul_v(slot.0, slot.1, wr, wi, inverse);
        }

        let tr_lo = transpose_8x8_f32([
            _mm512_castps512_ps256(y[0].0.0),
            _mm512_castps512_ps256(y[1].0.0),
            _mm512_castps512_ps256(y[2].0.0),
            _mm512_castps512_ps256(y[3].0.0),
            _mm512_castps512_ps256(y[4].0.0),
            _mm512_castps512_ps256(y[5].0.0),
            _mm512_castps512_ps256(y[6].0.0),
            _mm512_castps512_ps256(y[7].0.0),
        ]);
        let ti_lo = transpose_8x8_f32([
            _mm512_castps512_ps256(y[0].1.0),
            _mm512_castps512_ps256(y[1].1.0),
            _mm512_castps512_ps256(y[2].1.0),
            _mm512_castps512_ps256(y[3].1.0),
            _mm512_castps512_ps256(y[4].1.0),
            _mm512_castps512_ps256(y[5].1.0),
            _mm512_castps512_ps256(y[6].1.0),
            _mm512_castps512_ps256(y[7].1.0),
        ]);
        let tr_hi = transpose_8x8_f32([
            extract_hi_m256(y[0].0),
            extract_hi_m256(y[1].0),
            extract_hi_m256(y[2].0),
            extract_hi_m256(y[3].0),
            extract_hi_m256(y[4].0),
            extract_hi_m256(y[5].0),
            extract_hi_m256(y[6].0),
            extract_hi_m256(y[7].0),
        ]);
        let ti_hi = transpose_8x8_f32([
            extract_hi_m256(y[0].1),
            extract_hi_m256(y[1].1),
            extract_hi_m256(y[2].1),
            extract_hi_m256(y[3].1),
            extract_hi_m256(y[4].1),
            extract_hi_m256(y[5].1),
            extract_hi_m256(y[6].1),
            extract_hi_m256(y[7].1),
        ]);

        // Full 512-bit ZMM Pass 2 (`bfly16` executed as two pairs of 512-bit `bfly4`s,
        // packing two 8-wide rows per ZMM so all 32 ZMM registers stay spill-free).
        let mut c01 = bfly4_v(
            pack_m256_to_m512(tr_lo[0], tr_lo[1]),
            pack_m256_to_m512(ti_lo[0], ti_lo[1]),
            pack_m256_to_m512(tr_lo[4], tr_lo[5]),
            pack_m256_to_m512(ti_lo[4], ti_lo[5]),
            pack_m256_to_m512(tr_hi[0], tr_hi[1]),
            pack_m256_to_m512(ti_hi[0], ti_hi[1]),
            pack_m256_to_m512(tr_hi[4], tr_hi[5]),
            pack_m256_to_m512(ti_hi[4], ti_hi[5]),
            inverse,
        );
        let mut c23 = bfly4_v(
            pack_m256_to_m512(tr_lo[2], tr_lo[3]),
            pack_m256_to_m512(ti_lo[2], ti_lo[3]),
            pack_m256_to_m512(tr_lo[6], tr_lo[7]),
            pack_m256_to_m512(ti_lo[6], ti_lo[7]),
            pack_m256_to_m512(tr_hi[2], tr_hi[3]),
            pack_m256_to_m512(ti_hi[2], ti_hi[3]),
            pack_m256_to_m512(tr_hi[6], tr_hi[7]),
            pack_m256_to_m512(ti_hi[6], ti_hi[7]),
            inverse,
        );

        let c8 = 0.923_879_532_511_286_7_f64 as f32;
        let s8 = 0.382_683_432_365_089_8_f64 as f32;
        let sq = core::f64::consts::FRAC_1_SQRT_2 as f32;
        let sgn = if inverse { 1.0_f32 } else { -1.0_f32 };

        c01[1] = cmul_v(
            c01[1].0,
            c01[1].1,
            splat_halves_f32(1.0, c8),
            splat_halves_f32(0.0, sgn * s8),
            false,
        );
        c23[1] = cmul_v(
            c23[1].0,
            c23[1].1,
            splat_halves_f32(sq, s8),
            splat_halves_f32(sgn * sq, sgn * c8),
            false,
        );
        c01[2] = cmul_v(
            c01[2].0,
            c01[2].1,
            splat_halves_f32(1.0, sq),
            splat_halves_f32(0.0, sgn * sq),
            false,
        );
        c23[2] = cmul_v(
            c23[2].0,
            c23[2].1,
            splat_halves_f32(0.0, -sq),
            splat_halves_f32(sgn, sgn * sq),
            false,
        );
        c01[3] = cmul_v(
            c01[3].0,
            c01[3].1,
            splat_halves_f32(1.0, s8),
            splat_halves_f32(0.0, sgn * c8),
            false,
        );
        c23[3] = cmul_v(
            c23[3].0,
            c23[3].1,
            splat_halves_f32(-sq, -c8),
            splat_halves_f32(sgn * sq, -sgn * s8),
            false,
        );

        // Re-pack `[row0 | row1]` and `[row2 | row3]` so each `bfly4_v` output writes 16
        // contiguous `f32`s (`[out[4*m], out[4*m+1]]` and `[out[4*m+2], out[4*m+3]]`).
        let r01 = bfly4_v(
            pack_m256_to_m512(
                _mm512_castps512_ps256(c01[0].0.0),
                _mm512_castps512_ps256(c01[1].0.0),
            ),
            pack_m256_to_m512(
                _mm512_castps512_ps256(c01[0].1.0),
                _mm512_castps512_ps256(c01[1].1.0),
            ),
            pack_m256_to_m512(extract_hi_m256(c01[0].0), extract_hi_m256(c01[1].0)),
            pack_m256_to_m512(extract_hi_m256(c01[0].1), extract_hi_m256(c01[1].1)),
            pack_m256_to_m512(
                _mm512_castps512_ps256(c23[0].0.0),
                _mm512_castps512_ps256(c23[1].0.0),
            ),
            pack_m256_to_m512(
                _mm512_castps512_ps256(c23[0].1.0),
                _mm512_castps512_ps256(c23[1].1.0),
            ),
            pack_m256_to_m512(extract_hi_m256(c23[0].0), extract_hi_m256(c23[1].0)),
            pack_m256_to_m512(extract_hi_m256(c23[0].1), extract_hi_m256(c23[1].1)),
            inverse,
        );
        let r23 = bfly4_v(
            pack_m256_to_m512(
                _mm512_castps512_ps256(c01[2].0.0),
                _mm512_castps512_ps256(c01[3].0.0),
            ),
            pack_m256_to_m512(
                _mm512_castps512_ps256(c01[2].1.0),
                _mm512_castps512_ps256(c01[3].1.0),
            ),
            pack_m256_to_m512(extract_hi_m256(c01[2].0), extract_hi_m256(c01[3].0)),
            pack_m256_to_m512(extract_hi_m256(c01[2].1), extract_hi_m256(c01[3].1)),
            pack_m256_to_m512(
                _mm512_castps512_ps256(c23[2].0.0),
                _mm512_castps512_ps256(c23[3].0.0),
            ),
            pack_m256_to_m512(
                _mm512_castps512_ps256(c23[2].1.0),
                _mm512_castps512_ps256(c23[3].1.0),
            ),
            pack_m256_to_m512(extract_hi_m256(c23[2].0), extract_hi_m256(c23[3].0)),
            pack_m256_to_m512(extract_hi_m256(c23[2].1), extract_hi_m256(c23[3].1)),
            inverse,
        );

        for m in 0..4usize {
            _mm512_storeu_ps(rp.add(32 * m), r01[m].0.0);
            _mm512_storeu_ps(ip.add(32 * m), r01[m].1.0);
            _mm512_storeu_ps(rp.add(32 * m + 16), r23[m].0.0);
            _mm512_storeu_ps(ip.add(32 * m + 16), r23[m].1.0);
        }
    }
}
