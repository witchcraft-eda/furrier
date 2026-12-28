#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::{
    __m256, __m256d, _mm256_castpd_ps, _mm256_castps_pd, _mm256_loadu_pd, _mm256_loadu_ps,
    _mm256_permute2f128_pd, _mm256_permute2f128_ps, _mm256_shuffle_ps, _mm256_storeu_pd,
    _mm256_storeu_ps, _mm256_unpackhi_pd, _mm256_unpackhi_ps, _mm256_unpacklo_pd,
    _mm256_unpacklo_ps,
};

use broomstick_complex::Complex;

#[inline(always)]
pub(super) fn has_avx2() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }

    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx2")
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transpose_4x4_f64_regs(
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
#[target_feature(enable = "avx2")]
unsafe fn transpose_8x8_f32_regs(r: [__m256; 8]) -> [__m256; 8] {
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

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transpose_4x4_complex_f64_tile(
    src: *const f64,
    src_stride: usize,
    dst: *mut f64,
    dst_stride: usize,
) {
    unsafe {
        let r00 = _mm256_loadu_pd(src);
        let r01 = _mm256_loadu_pd(src.add(4));
        let r10 = _mm256_loadu_pd(src.add(src_stride));
        let r11 = _mm256_loadu_pd(src.add(src_stride + 4));
        let r20 = _mm256_loadu_pd(src.add(2 * src_stride));
        let r21 = _mm256_loadu_pd(src.add(2 * src_stride + 4));
        let r30 = _mm256_loadu_pd(src.add(3 * src_stride));
        let r31 = _mm256_loadu_pd(src.add(3 * src_stride + 4));

        _mm256_storeu_pd(dst, _mm256_permute2f128_pd::<0x20>(r00, r10));
        _mm256_storeu_pd(dst.add(4), _mm256_permute2f128_pd::<0x20>(r20, r30));
        _mm256_storeu_pd(
            dst.add(dst_stride),
            _mm256_permute2f128_pd::<0x31>(r00, r10),
        );
        _mm256_storeu_pd(
            dst.add(dst_stride + 4),
            _mm256_permute2f128_pd::<0x31>(r20, r30),
        );
        _mm256_storeu_pd(
            dst.add(2 * dst_stride),
            _mm256_permute2f128_pd::<0x20>(r01, r11),
        );
        _mm256_storeu_pd(
            dst.add(2 * dst_stride + 4),
            _mm256_permute2f128_pd::<0x20>(r21, r31),
        );
        _mm256_storeu_pd(
            dst.add(3 * dst_stride),
            _mm256_permute2f128_pd::<0x31>(r01, r11),
        );
        _mm256_storeu_pd(
            dst.add(3 * dst_stride + 4),
            _mm256_permute2f128_pd::<0x31>(r21, r31),
        );
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transpose_4x4_complex_f32_tile(
    src: *const f32,
    src_stride: usize,
    dst: *mut f32,
    dst_stride: usize,
) {
    unsafe {
        let t = transpose_4x4_f64_regs(
            _mm256_castps_pd(_mm256_loadu_ps(src)),
            _mm256_castps_pd(_mm256_loadu_ps(src.add(src_stride))),
            _mm256_castps_pd(_mm256_loadu_ps(src.add(2 * src_stride))),
            _mm256_castps_pd(_mm256_loadu_ps(src.add(3 * src_stride))),
        );

        _mm256_storeu_ps(dst, _mm256_castpd_ps(t[0]));
        _mm256_storeu_ps(dst.add(dst_stride), _mm256_castpd_ps(t[1]));
        _mm256_storeu_ps(dst.add(2 * dst_stride), _mm256_castpd_ps(t[2]));
        _mm256_storeu_ps(dst.add(3 * dst_stride), _mm256_castpd_ps(t[3]));
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn transpose_strided_complex_f64(
    src: *const Complex<f64>,
    src_stride: usize,
    dst: *mut Complex<f64>,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    let sp = src.cast::<f64>();
    let dp = dst.cast::<f64>();
    let s_stride = 2 * src_stride;
    let d_stride = 2 * dst_stride;

    let mut r0 = 0usize;
    while r0 + 4 <= rows {
        let mut c0 = 0usize;
        while c0 + 4 <= cols {
            unsafe {
                transpose_4x4_complex_f64_tile(
                    sp.add(r0 * s_stride + 2 * c0),
                    s_stride,
                    dp.add(c0 * d_stride + 2 * r0),
                    d_stride,
                );
            }
            c0 += 4;
        }

        if c0 < cols {
            for r in r0..r0 + 4 {
                for c in c0..cols {
                    unsafe {
                        dst.add(c * dst_stride + r)
                            .write(*src.add(r * src_stride + c))
                    };
                }
            }
        }

        r0 += 4;
    }

    for r in r0..rows {
        for c in 0..cols {
            unsafe {
                dst.add(c * dst_stride + r)
                    .write(*src.add(r * src_stride + c))
            };
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn transpose_strided_complex_f32(
    src: *const Complex<f32>,
    src_stride: usize,
    dst: *mut Complex<f32>,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    let sp = src.cast::<f32>();
    let dp = dst.cast::<f32>();
    let s_stride = 2 * src_stride;
    let d_stride = 2 * dst_stride;

    let mut r0 = 0usize;
    while r0 + 4 <= rows {
        let mut c0 = 0usize;
        while c0 + 4 <= cols {
            unsafe {
                transpose_4x4_complex_f32_tile(
                    sp.add(r0 * s_stride + 2 * c0),
                    s_stride,
                    dp.add(c0 * d_stride + 2 * r0),
                    d_stride,
                );
            }
            c0 += 4;
        }

        if c0 < cols {
            for r in r0..r0 + 4 {
                for c in c0..cols {
                    unsafe {
                        dst.add(c * dst_stride + r)
                            .write(*src.add(r * src_stride + c))
                    };
                }
            }
        }

        r0 += 4;
    }

    for r in r0..rows {
        for c in 0..cols {
            unsafe {
                dst.add(c * dst_stride + r)
                    .write(*src.add(r * src_stride + c))
            };
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn transpose_strided_real_f64(
    src: *const f64,
    src_stride: usize,
    dst: *mut f64,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    let mut r0 = 0usize;
    while r0 + 4 <= rows {
        let mut c0 = 0usize;
        while c0 + 4 <= cols {
            unsafe {
                let t = transpose_4x4_f64_regs(
                    _mm256_loadu_pd(src.add(r0 * src_stride + c0)),
                    _mm256_loadu_pd(src.add((r0 + 1) * src_stride + c0)),
                    _mm256_loadu_pd(src.add((r0 + 2) * src_stride + c0)),
                    _mm256_loadu_pd(src.add((r0 + 3) * src_stride + c0)),
                );

                _mm256_storeu_pd(dst.add(c0 * dst_stride + r0), t[0]);
                _mm256_storeu_pd(dst.add((c0 + 1) * dst_stride + r0), t[1]);
                _mm256_storeu_pd(dst.add((c0 + 2) * dst_stride + r0), t[2]);
                _mm256_storeu_pd(dst.add((c0 + 3) * dst_stride + r0), t[3]);
            }
            c0 += 4;
        }

        if c0 < cols {
            for r in r0..r0 + 4 {
                for c in c0..cols {
                    unsafe {
                        dst.add(c * dst_stride + r)
                            .write(*src.add(r * src_stride + c))
                    };
                }
            }
        }

        r0 += 4;
    }

    for r in r0..rows {
        for c in 0..cols {
            unsafe {
                dst.add(c * dst_stride + r)
                    .write(*src.add(r * src_stride + c))
            };
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn transpose_strided_real_f32(
    src: *const f32,
    src_stride: usize,
    dst: *mut f32,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    let mut r0 = 0usize;
    while r0 + 8 <= rows {
        let mut c0 = 0usize;
        while c0 + 8 <= cols {
            unsafe {
                let t = transpose_8x8_f32_regs([
                    _mm256_loadu_ps(src.add(r0 * src_stride + c0)),
                    _mm256_loadu_ps(src.add((r0 + 1) * src_stride + c0)),
                    _mm256_loadu_ps(src.add((r0 + 2) * src_stride + c0)),
                    _mm256_loadu_ps(src.add((r0 + 3) * src_stride + c0)),
                    _mm256_loadu_ps(src.add((r0 + 4) * src_stride + c0)),
                    _mm256_loadu_ps(src.add((r0 + 5) * src_stride + c0)),
                    _mm256_loadu_ps(src.add((r0 + 6) * src_stride + c0)),
                    _mm256_loadu_ps(src.add((r0 + 7) * src_stride + c0)),
                ]);

                for (k, &row) in t.iter().enumerate() {
                    _mm256_storeu_ps(dst.add((c0 + k) * dst_stride + r0), row);
                }
            }
            c0 += 8;
        }

        if c0 < cols {
            for r in r0..r0 + 8 {
                for c in c0..cols {
                    unsafe {
                        dst.add(c * dst_stride + r)
                            .write(*src.add(r * src_stride + c))
                    };
                }
            }
        }

        r0 += 8;
    }

    for r in r0..rows {
        for c in 0..cols {
            unsafe {
                dst.add(c * dst_stride + r)
                    .write(*src.add(r * src_stride + c))
            };
        }
    }
}
