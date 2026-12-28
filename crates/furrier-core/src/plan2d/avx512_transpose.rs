#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::{
    __m512, __m512d, _mm_loadu_ps, _mm_movehl_ps, _mm_movelh_ps, _mm_sfence, _mm_storeu_ps,
    _mm_unpackhi_ps, _mm_unpacklo_ps, _mm256_castpd_ps, _mm256_castps_pd, _mm256_loadu_pd,
    _mm256_loadu_ps, _mm256_permute2f128_pd, _mm256_permute2f128_ps, _mm256_shuffle_ps,
    _mm256_storeu_pd, _mm256_storeu_ps, _mm256_unpackhi_pd, _mm256_unpackhi_ps, _mm256_unpacklo_pd,
    _mm256_unpacklo_ps, _mm512_loadu_pd, _mm512_loadu_ps, _mm512_storeu_pd, _mm512_storeu_ps,
    _mm512_stream_pd, _mm512_stream_ps,
};

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn store_512d_nt_or_u(ptr: *mut f64, v: __m512d) {
    if (ptr as usize).is_multiple_of(64) {
        // SAFETY: caller guarantees `ptr` is valid to write 8 `f64`s and 64-byte alignment is checked.
        unsafe { _mm512_stream_pd(ptr, v) };
    } else {
        // SAFETY: caller guarantees `ptr` is valid to write 8 `f64`s.
        unsafe { _mm512_storeu_pd(ptr, v) };
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn store_512s_nt_or_u(ptr: *mut f32, v: __m512) {
    if (ptr as usize).is_multiple_of(64) {
        // SAFETY: caller guarantees `ptr` is valid to write 16 `f32`s and 64-byte alignment is checked.
        unsafe { _mm512_stream_ps(ptr, v) };
    } else {
        // SAFETY: caller guarantees `ptr` is valid to write 16 `f32`s.
        unsafe { _mm512_storeu_ps(ptr, v) };
    }
}

#[inline]
pub(super) fn sfence() {
    // SAFETY: `_mm_sfence` (`SFENCE`, SSE) is architecturally guaranteed on all x86_64 CPUs.
    unsafe { _mm_sfence() };
}

use broomstick_complex::Complex;

use crate::kernels::avx512_aos::{transpose_4x4_c64, transpose_8x8_c32};
use crate::kernels::simd::arch_avx512::{transpose_8x8_f64, transpose_16x16_f32};

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_4x4_complex_f32_tile(
    src: *const f32,
    src_stride: usize,
    dst: *mut f32,
    dst_stride: usize,
) {
    // SAFETY: caller guarantees 4x4 `Complex<f32>` tile (8 `f32` per row) in bounds.
    unsafe {
        let r0 = _mm256_castps_pd(_mm256_loadu_ps(src));
        let r1 = _mm256_castps_pd(_mm256_loadu_ps(src.add(src_stride)));
        let r2 = _mm256_castps_pd(_mm256_loadu_ps(src.add(2 * src_stride)));
        let r3 = _mm256_castps_pd(_mm256_loadu_ps(src.add(3 * src_stride)));

        let t0 = _mm256_unpacklo_pd(r0, r1);
        let t1 = _mm256_unpackhi_pd(r0, r1);
        let t2 = _mm256_unpacklo_pd(r2, r3);
        let t3 = _mm256_unpackhi_pd(r2, r3);

        _mm256_storeu_ps(
            dst,
            _mm256_castpd_ps(_mm256_permute2f128_pd::<0x20>(t0, t2)),
        );
        _mm256_storeu_ps(
            dst.add(dst_stride),
            _mm256_castpd_ps(_mm256_permute2f128_pd::<0x20>(t1, t3)),
        );
        _mm256_storeu_ps(
            dst.add(2 * dst_stride),
            _mm256_castpd_ps(_mm256_permute2f128_pd::<0x31>(t0, t2)),
        );
        _mm256_storeu_ps(
            dst.add(3 * dst_stride),
            _mm256_castpd_ps(_mm256_permute2f128_pd::<0x31>(t1, t3)),
        );
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_4x4_real_f64_tile(
    src: *const f64,
    src_stride: usize,
    dst: *mut f64,
    dst_stride: usize,
) {
    // SAFETY: caller guarantees 4x4 `f64` tile in bounds.
    unsafe {
        let r0 = _mm256_loadu_pd(src);
        let r1 = _mm256_loadu_pd(src.add(src_stride));
        let r2 = _mm256_loadu_pd(src.add(2 * src_stride));
        let r3 = _mm256_loadu_pd(src.add(3 * src_stride));

        let t0 = _mm256_unpacklo_pd(r0, r1);
        let t1 = _mm256_unpackhi_pd(r0, r1);
        let t2 = _mm256_unpacklo_pd(r2, r3);
        let t3 = _mm256_unpackhi_pd(r2, r3);

        _mm256_storeu_pd(dst, _mm256_permute2f128_pd::<0x20>(t0, t2));
        _mm256_storeu_pd(dst.add(dst_stride), _mm256_permute2f128_pd::<0x20>(t1, t3));
        _mm256_storeu_pd(
            dst.add(2 * dst_stride),
            _mm256_permute2f128_pd::<0x31>(t0, t2),
        );
        _mm256_storeu_pd(
            dst.add(3 * dst_stride),
            _mm256_permute2f128_pd::<0x31>(t1, t3),
        );
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_8x8_real_f32_tile(
    src: *const f32,
    src_stride: usize,
    dst: *mut f32,
    dst_stride: usize,
) {
    // SAFETY: caller guarantees 8x8 `f32` tile in bounds.
    unsafe {
        let r0 = _mm256_loadu_ps(src);
        let r1 = _mm256_loadu_ps(src.add(src_stride));
        let r2 = _mm256_loadu_ps(src.add(2 * src_stride));
        let r3 = _mm256_loadu_ps(src.add(3 * src_stride));
        let r4 = _mm256_loadu_ps(src.add(4 * src_stride));
        let r5 = _mm256_loadu_ps(src.add(5 * src_stride));
        let r6 = _mm256_loadu_ps(src.add(6 * src_stride));
        let r7 = _mm256_loadu_ps(src.add(7 * src_stride));

        let t0 = _mm256_unpacklo_ps(r0, r1);
        let t1 = _mm256_unpackhi_ps(r0, r1);
        let t2 = _mm256_unpacklo_ps(r2, r3);
        let t3 = _mm256_unpackhi_ps(r2, r3);
        let t4 = _mm256_unpacklo_ps(r4, r5);
        let t5 = _mm256_unpackhi_ps(r4, r5);
        let t6 = _mm256_unpacklo_ps(r6, r7);
        let t7 = _mm256_unpackhi_ps(r6, r7);

        let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

        _mm256_storeu_ps(dst, _mm256_permute2f128_ps::<0x20>(s0, s4));
        _mm256_storeu_ps(dst.add(dst_stride), _mm256_permute2f128_ps::<0x20>(s1, s5));
        _mm256_storeu_ps(
            dst.add(2 * dst_stride),
            _mm256_permute2f128_ps::<0x20>(s2, s6),
        );
        _mm256_storeu_ps(
            dst.add(3 * dst_stride),
            _mm256_permute2f128_ps::<0x20>(s3, s7),
        );
        _mm256_storeu_ps(
            dst.add(4 * dst_stride),
            _mm256_permute2f128_ps::<0x31>(s0, s4),
        );
        _mm256_storeu_ps(
            dst.add(5 * dst_stride),
            _mm256_permute2f128_ps::<0x31>(s1, s5),
        );
        _mm256_storeu_ps(
            dst.add(6 * dst_stride),
            _mm256_permute2f128_ps::<0x31>(s2, s6),
        );
        _mm256_storeu_ps(
            dst.add(7 * dst_stride),
            _mm256_permute2f128_ps::<0x31>(s3, s7),
        );
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_4x4_real_f32_tile(
    src: *const f32,
    src_stride: usize,
    dst: *mut f32,
    dst_stride: usize,
) {
    // SAFETY: caller guarantees 4x4 `f32` tile in bounds.
    unsafe {
        let r0 = _mm_loadu_ps(src);
        let r1 = _mm_loadu_ps(src.add(src_stride));
        let r2 = _mm_loadu_ps(src.add(2 * src_stride));
        let r3 = _mm_loadu_ps(src.add(3 * src_stride));

        let t0 = _mm_unpacklo_ps(r0, r1);
        let t1 = _mm_unpackhi_ps(r0, r1);
        let t2 = _mm_unpacklo_ps(r2, r3);
        let t3 = _mm_unpackhi_ps(r2, r3);

        _mm_storeu_ps(dst, _mm_movelh_ps(t0, t2));
        _mm_storeu_ps(dst.add(dst_stride), _mm_movehl_ps(t2, t0));
        _mm_storeu_ps(dst.add(2 * dst_stride), _mm_movelh_ps(t1, t3));
        _mm_storeu_ps(dst.add(3 * dst_stride), _mm_movehl_ps(t3, t1));
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_4x4_complex_f64_tile(
    src: *const f64,
    src_stride: usize,
    dst: *mut f64,
    dst_stride: usize,
) {
    // SAFETY: caller guarantees 4x4 `Complex<f64>` tile (8 `f64` per row) in bounds.
    unsafe {
        let t = transpose_4x4_c64([
            _mm512_loadu_pd(src),
            _mm512_loadu_pd(src.add(src_stride)),
            _mm512_loadu_pd(src.add(2 * src_stride)),
            _mm512_loadu_pd(src.add(3 * src_stride)),
        ]);
        _mm512_storeu_pd(dst, t[0]);
        _mm512_storeu_pd(dst.add(dst_stride), t[1]);
        _mm512_storeu_pd(dst.add(2 * dst_stride), t[2]);
        _mm512_storeu_pd(dst.add(3 * dst_stride), t[3]);
    }
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn swap_transpose_4x4_complex_f64_tiles(pa: *mut f64, pb: *mut f64, stride: usize) {
    // SAFETY: caller guarantees disjoint 4x4 `Complex<f64>` tiles at `pa` and `pb`.
    unsafe {
        let ta = transpose_4x4_c64([
            _mm512_loadu_pd(pa),
            _mm512_loadu_pd(pa.add(stride)),
            _mm512_loadu_pd(pa.add(2 * stride)),
            _mm512_loadu_pd(pa.add(3 * stride)),
        ]);
        let tb = transpose_4x4_c64([
            _mm512_loadu_pd(pb),
            _mm512_loadu_pd(pb.add(stride)),
            _mm512_loadu_pd(pb.add(2 * stride)),
            _mm512_loadu_pd(pb.add(3 * stride)),
        ]);
        _mm512_storeu_pd(pb, ta[0]);
        _mm512_storeu_pd(pb.add(stride), ta[1]);
        _mm512_storeu_pd(pb.add(2 * stride), ta[2]);
        _mm512_storeu_pd(pb.add(3 * stride), ta[3]);

        _mm512_storeu_pd(pa, tb[0]);
        _mm512_storeu_pd(pa.add(stride), tb[1]);
        _mm512_storeu_pd(pa.add(2 * stride), tb[2]);
        _mm512_storeu_pd(pa.add(3 * stride), tb[3]);
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_8x8_complex_f32_tile(
    src: *const f32,
    src_stride: usize,
    dst: *mut f32,
    dst_stride: usize,
) {
    // SAFETY: caller guarantees 8x8 `Complex<f32>` tile (16 `f32` per row) in bounds.
    unsafe {
        let t = transpose_8x8_c32([
            _mm512_loadu_ps(src),
            _mm512_loadu_ps(src.add(src_stride)),
            _mm512_loadu_ps(src.add(2 * src_stride)),
            _mm512_loadu_ps(src.add(3 * src_stride)),
            _mm512_loadu_ps(src.add(4 * src_stride)),
            _mm512_loadu_ps(src.add(5 * src_stride)),
            _mm512_loadu_ps(src.add(6 * src_stride)),
            _mm512_loadu_ps(src.add(7 * src_stride)),
        ]);
        for (k, &row) in t.iter().enumerate() {
            _mm512_storeu_ps(dst.add(k * dst_stride), row);
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn swap_transpose_8x8_complex_f32_tiles(pa: *mut f32, pb: *mut f32, stride: usize) {
    // SAFETY: caller guarantees disjoint 8x8 `Complex<f32>` tiles at `pa` and `pb`.
    unsafe {
        let ta = transpose_8x8_c32([
            _mm512_loadu_ps(pa),
            _mm512_loadu_ps(pa.add(stride)),
            _mm512_loadu_ps(pa.add(2 * stride)),
            _mm512_loadu_ps(pa.add(3 * stride)),
            _mm512_loadu_ps(pa.add(4 * stride)),
            _mm512_loadu_ps(pa.add(5 * stride)),
            _mm512_loadu_ps(pa.add(6 * stride)),
            _mm512_loadu_ps(pa.add(7 * stride)),
        ]);
        let tb = transpose_8x8_c32([
            _mm512_loadu_ps(pb),
            _mm512_loadu_ps(pb.add(stride)),
            _mm512_loadu_ps(pb.add(2 * stride)),
            _mm512_loadu_ps(pb.add(3 * stride)),
            _mm512_loadu_ps(pb.add(4 * stride)),
            _mm512_loadu_ps(pb.add(5 * stride)),
            _mm512_loadu_ps(pb.add(6 * stride)),
            _mm512_loadu_ps(pb.add(7 * stride)),
        ]);
        for (k, (&ra, &rb)) in ta.iter().zip(tb.iter()).enumerate() {
            _mm512_storeu_ps(pb.add(k * stride), ra);
            _mm512_storeu_ps(pa.add(k * stride), rb);
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_8x8_real_f64_tile(
    src: *const f64,
    src_stride: usize,
    dst: *mut f64,
    dst_stride: usize,
) {
    // SAFETY: caller guarantees 8x8 `f64` tile in bounds.
    unsafe {
        let t = transpose_8x8_f64([
            _mm512_loadu_pd(src),
            _mm512_loadu_pd(src.add(src_stride)),
            _mm512_loadu_pd(src.add(2 * src_stride)),
            _mm512_loadu_pd(src.add(3 * src_stride)),
            _mm512_loadu_pd(src.add(4 * src_stride)),
            _mm512_loadu_pd(src.add(5 * src_stride)),
            _mm512_loadu_pd(src.add(6 * src_stride)),
            _mm512_loadu_pd(src.add(7 * src_stride)),
        ]);
        for (k, &row) in t.iter().enumerate() {
            _mm512_storeu_pd(dst.add(k * dst_stride), row);
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn swap_transpose_8x8_real_f64_tiles(pa: *mut f64, pb: *mut f64, stride: usize) {
    // SAFETY: caller guarantees disjoint 8x8 `f64` tiles at `pa` and `pb`.
    unsafe {
        let ta = transpose_8x8_f64([
            _mm512_loadu_pd(pa),
            _mm512_loadu_pd(pa.add(stride)),
            _mm512_loadu_pd(pa.add(2 * stride)),
            _mm512_loadu_pd(pa.add(3 * stride)),
            _mm512_loadu_pd(pa.add(4 * stride)),
            _mm512_loadu_pd(pa.add(5 * stride)),
            _mm512_loadu_pd(pa.add(6 * stride)),
            _mm512_loadu_pd(pa.add(7 * stride)),
        ]);
        let tb = transpose_8x8_f64([
            _mm512_loadu_pd(pb),
            _mm512_loadu_pd(pb.add(stride)),
            _mm512_loadu_pd(pb.add(2 * stride)),
            _mm512_loadu_pd(pb.add(3 * stride)),
            _mm512_loadu_pd(pb.add(4 * stride)),
            _mm512_loadu_pd(pb.add(5 * stride)),
            _mm512_loadu_pd(pb.add(6 * stride)),
            _mm512_loadu_pd(pb.add(7 * stride)),
        ]);
        for (k, (&ra, &rb)) in ta.iter().zip(tb.iter()).enumerate() {
            _mm512_storeu_pd(pb.add(k * stride), ra);
            _mm512_storeu_pd(pa.add(k * stride), rb);
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_16x16_real_f32_tile(
    src: *const f32,
    src_stride: usize,
    dst: *mut f32,
    dst_stride: usize,
) {
    // SAFETY: caller guarantees 16x16 `f32` tile in bounds.
    unsafe {
        let t = transpose_16x16_f32([
            _mm512_loadu_ps(src),
            _mm512_loadu_ps(src.add(src_stride)),
            _mm512_loadu_ps(src.add(2 * src_stride)),
            _mm512_loadu_ps(src.add(3 * src_stride)),
            _mm512_loadu_ps(src.add(4 * src_stride)),
            _mm512_loadu_ps(src.add(5 * src_stride)),
            _mm512_loadu_ps(src.add(6 * src_stride)),
            _mm512_loadu_ps(src.add(7 * src_stride)),
            _mm512_loadu_ps(src.add(8 * src_stride)),
            _mm512_loadu_ps(src.add(9 * src_stride)),
            _mm512_loadu_ps(src.add(10 * src_stride)),
            _mm512_loadu_ps(src.add(11 * src_stride)),
            _mm512_loadu_ps(src.add(12 * src_stride)),
            _mm512_loadu_ps(src.add(13 * src_stride)),
            _mm512_loadu_ps(src.add(14 * src_stride)),
            _mm512_loadu_ps(src.add(15 * src_stride)),
        ]);
        for (k, &row) in t.iter().enumerate() {
            _mm512_storeu_ps(dst.add(k * dst_stride), row);
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn swap_transpose_16x16_real_f32_tiles(pa: *mut f32, pb: *mut f32, stride: usize) {
    let mut tmp = [0.0_f32; 256];
    // SAFETY: caller guarantees disjoint 16x16 `f32` tiles at `pa` and `pb`.
    unsafe {
        transpose_16x16_real_f32_tile(pa, stride, tmp.as_mut_ptr(), 16);
        transpose_16x16_real_f32_tile(pb, stride, pa, stride);
        for k in 0..16usize {
            let row = _mm512_loadu_ps(tmp.as_ptr().add(16 * k));
            _mm512_storeu_ps(pb.add(k * stride), row);
        }
    }
}

/// Zen 5 L1d-blocked AVX-512F transpose for `Complex<f64>` using 4x4 512-bit ZMM register
/// micro-tiles. Dynamically shrinks row/column block size from 32 to 8 when `src_stride` or
/// `dst_stride` aliases Zen 5's 4 KiB 12-way L1d cache sets (`stride >= 256` and multiple of 64).
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn transpose_strided_complex_f64(
    src: *const Complex<f64>,
    src_stride: usize,
    dst: *mut Complex<f64>,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    let r_block: usize = if src_stride >= 256 && src_stride.is_multiple_of(64) {
        8
    } else {
        32
    };
    let c_block: usize = if dst_stride >= 256 && dst_stride.is_multiple_of(64) {
        8
    } else {
        32
    };
    let sp = src.cast::<f64>();
    let dp = dst.cast::<f64>();
    let s_stride = 2 * src_stride;
    let d_stride = 2 * dst_stride;

    let mut rb = 0usize;
    while rb < rows {
        let r_end = (rb + r_block).min(rows);
        let mut cb = 0usize;
        while cb < cols {
            let c_end = (cb + c_block).min(cols);

            let mut r0 = rb;
            while r0 + 4 <= r_end {
                let mut c0 = cb;
                while c0 + 4 <= c_end {
                    // SAFETY: `r0 + 4 <= rows`, `c0 + 4 <= cols`, caller upholds stride bounds.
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
                if c0 < c_end {
                    for r in r0..r0 + 4 {
                        for c in c0..c_end {
                            // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                            unsafe {
                                dst.add(c * dst_stride + r)
                                    .write(*src.add(r * src_stride + c));
                            }
                        }
                    }
                }
                r0 += 4;
            }
            for r in r0..r_end {
                for c in cb..c_end {
                    // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                    unsafe {
                        dst.add(c * dst_stride + r)
                            .write(*src.add(r * src_stride + c));
                    }
                }
            }
            cb = c_end;
        }
        rb = r_end;
    }
}

/// Zen 5 L1d-blocked AVX-512F transpose for `Complex<f32>` using 8x8 512-bit ZMM register
/// micro-tiles. Shrinks block size to 8 on 4 KiB L1d set-aliasing strides.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn transpose_strided_complex_f32(
    src: *const Complex<f32>,
    src_stride: usize,
    dst: *mut Complex<f32>,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    let r_block: usize = if src_stride >= 512 && src_stride.is_multiple_of(128) {
        8
    } else {
        32
    };
    let c_block: usize = if dst_stride >= 512 && dst_stride.is_multiple_of(128) {
        8
    } else {
        32
    };
    let sp = src.cast::<f32>();
    let dp = dst.cast::<f32>();
    let s_stride = 2 * src_stride;
    let d_stride = 2 * dst_stride;

    let mut rb = 0usize;
    while rb < rows {
        let r_end = (rb + r_block).min(rows);
        let mut cb = 0usize;
        while cb < cols {
            let c_end = (cb + c_block).min(cols);

            let mut r0 = rb;
            while r0 + 8 <= r_end {
                let mut c0 = cb;
                while c0 + 8 <= c_end {
                    // SAFETY: `r0 + 8 <= rows`, `c0 + 8 <= cols`, caller upholds stride bounds.
                    unsafe {
                        transpose_8x8_complex_f32_tile(
                            sp.add(r0 * s_stride + 2 * c0),
                            s_stride,
                            dp.add(c0 * d_stride + 2 * r0),
                            d_stride,
                        );
                    }
                    c0 += 8;
                }
                if c0 + 4 <= c_end {
                    // SAFETY: `r0 + 8 <= rows`, `c0 + 4 <= cols`.
                    unsafe {
                        transpose_4x4_complex_f32_tile(
                            sp.add(r0 * s_stride + 2 * c0),
                            s_stride,
                            dp.add(c0 * d_stride + 2 * r0),
                            d_stride,
                        );
                        transpose_4x4_complex_f32_tile(
                            sp.add((r0 + 4) * s_stride + 2 * c0),
                            s_stride,
                            dp.add(c0 * d_stride + 2 * (r0 + 4)),
                            d_stride,
                        );
                    }
                    c0 += 4;
                }
                if c0 < c_end {
                    for r in r0..r0 + 8 {
                        for c in c0..c_end {
                            // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                            unsafe {
                                dst.add(c * dst_stride + r)
                                    .write(*src.add(r * src_stride + c));
                            }
                        }
                    }
                }
                r0 += 8;
            }
            while r0 + 4 <= r_end {
                let mut c0 = cb;
                while c0 + 4 <= c_end {
                    // SAFETY: `r0 + 4 <= rows`, `c0 + 4 <= cols`.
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
                if c0 < c_end {
                    for r in r0..r0 + 4 {
                        for c in c0..c_end {
                            // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                            unsafe {
                                dst.add(c * dst_stride + r)
                                    .write(*src.add(r * src_stride + c));
                            }
                        }
                    }
                }
                r0 += 4;
            }
            for r in r0..r_end {
                for c in cb..c_end {
                    // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                    unsafe {
                        dst.add(c * dst_stride + r)
                            .write(*src.add(r * src_stride + c));
                    }
                }
            }
            cb = c_end;
        }
        rb = r_end;
    }
}

/// Zen 5 L1d-blocked AVX-512F transpose for real `f64` planes using 8x8 512-bit ZMM register
/// micro-tiles. Shrinks block size to 8 on 4 KiB L1d set-aliasing strides.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn transpose_strided_real_f64(
    src: *const f64,
    src_stride: usize,
    dst: *mut f64,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    let r_block: usize = if src_stride >= 512 && src_stride.is_multiple_of(128) {
        8
    } else {
        32
    };
    let c_block: usize = if dst_stride >= 512 && dst_stride.is_multiple_of(128) {
        8
    } else {
        32
    };

    let mut rb = 0usize;
    while rb < rows {
        let r_end = (rb + r_block).min(rows);
        let mut cb = 0usize;
        while cb < cols {
            let c_end = (cb + c_block).min(cols);

            let mut r0 = rb;
            while r0 + 8 <= r_end {
                let mut c0 = cb;
                while c0 + 8 <= c_end {
                    // SAFETY: `r0 + 8 <= rows`, `c0 + 8 <= cols`, caller upholds stride bounds.
                    unsafe {
                        transpose_8x8_real_f64_tile(
                            src.add(r0 * src_stride + c0),
                            src_stride,
                            dst.add(c0 * dst_stride + r0),
                            dst_stride,
                        );
                    }
                    c0 += 8;
                }
                if c0 + 4 <= c_end {
                    // SAFETY: `r0 + 8 <= rows`, `c0 + 4 <= cols`.
                    unsafe {
                        transpose_4x4_real_f64_tile(
                            src.add(r0 * src_stride + c0),
                            src_stride,
                            dst.add(c0 * dst_stride + r0),
                            dst_stride,
                        );
                        transpose_4x4_real_f64_tile(
                            src.add((r0 + 4) * src_stride + c0),
                            src_stride,
                            dst.add(c0 * dst_stride + r0 + 4),
                            dst_stride,
                        );
                    }
                    c0 += 4;
                }
                if c0 < c_end {
                    for r in r0..r0 + 8 {
                        for c in c0..c_end {
                            // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                            unsafe {
                                dst.add(c * dst_stride + r)
                                    .write(*src.add(r * src_stride + c));
                            }
                        }
                    }
                }
                r0 += 8;
            }
            while r0 + 4 <= r_end {
                let mut c0 = cb;
                while c0 + 4 <= c_end {
                    // SAFETY: `r0 + 4 <= rows`, `c0 + 4 <= cols`.
                    unsafe {
                        transpose_4x4_real_f64_tile(
                            src.add(r0 * src_stride + c0),
                            src_stride,
                            dst.add(c0 * dst_stride + r0),
                            dst_stride,
                        );
                    }
                    c0 += 4;
                }
                if c0 < c_end {
                    for r in r0..r0 + 4 {
                        for c in c0..c_end {
                            // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                            unsafe {
                                dst.add(c * dst_stride + r)
                                    .write(*src.add(r * src_stride + c));
                            }
                        }
                    }
                }
                r0 += 4;
            }
            for r in r0..r_end {
                for c in cb..c_end {
                    // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                    unsafe {
                        dst.add(c * dst_stride + r)
                            .write(*src.add(r * src_stride + c));
                    }
                }
            }
            cb = c_end;
        }
        rb = r_end;
    }
}

/// Zen 5 L1d-blocked AVX-512F transpose for real `f32` planes using 16x16 512-bit ZMM
/// register micro-tiles. Shrinks block size to 16 on 4 KiB L1d set-aliasing strides.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn transpose_strided_real_f32(
    src: *const f32,
    src_stride: usize,
    dst: *mut f32,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    let r_block: usize = if src_stride >= 1024 && src_stride.is_multiple_of(256) {
        16
    } else {
        64
    };
    let c_block: usize = if dst_stride >= 1024 && dst_stride.is_multiple_of(256) {
        16
    } else {
        64
    };

    let mut rb = 0usize;
    while rb < rows {
        let r_end = (rb + r_block).min(rows);
        let mut cb = 0usize;
        while cb < cols {
            let c_end = (cb + c_block).min(cols);

            let mut r0 = rb;
            while r0 + 16 <= r_end {
                let mut c0 = cb;
                while c0 + 16 <= c_end {
                    // SAFETY: `r0 + 16 <= rows`, `c0 + 16 <= cols`, caller upholds stride bounds.
                    unsafe {
                        transpose_16x16_real_f32_tile(
                            src.add(r0 * src_stride + c0),
                            src_stride,
                            dst.add(c0 * dst_stride + r0),
                            dst_stride,
                        );
                    }
                    c0 += 16;
                }
                if c0 + 8 <= c_end {
                    // SAFETY: `r0 + 16 <= rows`, `c0 + 8 <= cols`.
                    unsafe {
                        transpose_8x8_real_f32_tile(
                            src.add(r0 * src_stride + c0),
                            src_stride,
                            dst.add(c0 * dst_stride + r0),
                            dst_stride,
                        );
                        transpose_8x8_real_f32_tile(
                            src.add((r0 + 8) * src_stride + c0),
                            src_stride,
                            dst.add(c0 * dst_stride + r0 + 8),
                            dst_stride,
                        );
                    }
                    c0 += 8;
                }
                if c0 < c_end {
                    for r in r0..r0 + 16 {
                        for c in c0..c_end {
                            // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                            unsafe {
                                dst.add(c * dst_stride + r)
                                    .write(*src.add(r * src_stride + c));
                            }
                        }
                    }
                }
                r0 += 16;
            }
            while r0 + 8 <= r_end {
                let mut c0 = cb;
                while c0 + 8 <= c_end {
                    // SAFETY: `r0 + 8 <= rows`, `c0 + 8 <= cols`.
                    unsafe {
                        transpose_8x8_real_f32_tile(
                            src.add(r0 * src_stride + c0),
                            src_stride,
                            dst.add(c0 * dst_stride + r0),
                            dst_stride,
                        );
                    }
                    c0 += 8;
                }
                if c0 < c_end {
                    for r in r0..r0 + 8 {
                        for c in c0..c_end {
                            // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                            unsafe {
                                dst.add(c * dst_stride + r)
                                    .write(*src.add(r * src_stride + c));
                            }
                        }
                    }
                }
                r0 += 8;
            }
            while r0 + 4 <= r_end {
                let mut c0 = cb;
                while c0 + 4 <= c_end {
                    // SAFETY: `r0 + 4 <= rows`, `c0 + 4 <= cols`.
                    unsafe {
                        transpose_4x4_real_f32_tile(
                            src.add(r0 * src_stride + c0),
                            src_stride,
                            dst.add(c0 * dst_stride + r0),
                            dst_stride,
                        );
                    }
                    c0 += 4;
                }
                if c0 < c_end {
                    for r in r0..r0 + 4 {
                        for c in c0..c_end {
                            // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                            unsafe {
                                dst.add(c * dst_stride + r)
                                    .write(*src.add(r * src_stride + c));
                            }
                        }
                    }
                }
                r0 += 4;
            }
            for r in r0..r_end {
                for c in cb..c_end {
                    // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                    unsafe {
                        dst.add(c * dst_stride + r)
                            .write(*src.add(r * src_stride + c));
                    }
                }
            }
            cb = c_end;
        }
        rb = r_end;
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_4x4_complex_f64_tile_streaming(
    src: *const f64,
    src_stride: usize,
    dst: *mut f64,
    dst_stride: usize,
) {
    // SAFETY: caller guarantees 4x4 `Complex<f64>` tile (8 `f64` per row) in bounds.
    unsafe {
        let t = transpose_4x4_c64([
            _mm512_loadu_pd(src),
            _mm512_loadu_pd(src.add(src_stride)),
            _mm512_loadu_pd(src.add(2 * src_stride)),
            _mm512_loadu_pd(src.add(3 * src_stride)),
        ]);
        store_512d_nt_or_u(dst, t[0]);
        store_512d_nt_or_u(dst.add(dst_stride), t[1]);
        store_512d_nt_or_u(dst.add(2 * dst_stride), t[2]);
        store_512d_nt_or_u(dst.add(3 * dst_stride), t[3]);
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_8x8_complex_f32_tile_streaming(
    src: *const f32,
    src_stride: usize,
    dst: *mut f32,
    dst_stride: usize,
) {
    // SAFETY: caller guarantees 8x8 `Complex<f32>` tile (16 `f32` per row) in bounds.
    unsafe {
        let t = transpose_8x8_c32([
            _mm512_loadu_ps(src),
            _mm512_loadu_ps(src.add(src_stride)),
            _mm512_loadu_ps(src.add(2 * src_stride)),
            _mm512_loadu_ps(src.add(3 * src_stride)),
            _mm512_loadu_ps(src.add(4 * src_stride)),
            _mm512_loadu_ps(src.add(5 * src_stride)),
            _mm512_loadu_ps(src.add(6 * src_stride)),
            _mm512_loadu_ps(src.add(7 * src_stride)),
        ]);
        for (k, &row) in t.iter().enumerate() {
            store_512s_nt_or_u(dst.add(k * dst_stride), row);
        }
    }
}

/// Streaming non-temporal variant of [`transpose_strided_complex_f64`]: emits
/// `_mm512_stream_pd` for 64-byte-aligned output lines (falling back safely to unaligned
/// stores otherwise) to avoid DDR5 RFO traffic on large out-of-place sweeps (`N >= 2M`).
/// Caller must issue [`sfence`] after all streaming panels complete.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn transpose_strided_complex_f64_streaming(
    src: *const Complex<f64>,
    src_stride: usize,
    dst: *mut Complex<f64>,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    let r_block: usize = if src_stride >= 256 && src_stride.is_multiple_of(64) {
        8
    } else {
        32
    };
    let c_block: usize = if dst_stride >= 256 && dst_stride.is_multiple_of(64) {
        8
    } else {
        32
    };
    let sp = src.cast::<f64>();
    let dp = dst.cast::<f64>();
    let s_stride = 2 * src_stride;
    let d_stride = 2 * dst_stride;

    let mut rb = 0usize;
    while rb < rows {
        let r_end = (rb + r_block).min(rows);
        let mut cb = 0usize;
        while cb < cols {
            let c_end = (cb + c_block).min(cols);

            let mut r0 = rb;
            while r0 + 4 <= r_end {
                let mut c0 = cb;
                while c0 + 4 <= c_end {
                    // SAFETY: `r0 + 4 <= rows`, `c0 + 4 <= cols`, caller upholds stride bounds.
                    unsafe {
                        transpose_4x4_complex_f64_tile_streaming(
                            sp.add(r0 * s_stride + 2 * c0),
                            s_stride,
                            dp.add(c0 * d_stride + 2 * r0),
                            d_stride,
                        );
                    }
                    c0 += 4;
                }
                if c0 < c_end {
                    for r in r0..r0 + 4 {
                        for c in c0..c_end {
                            // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                            unsafe {
                                dst.add(c * dst_stride + r)
                                    .write(*src.add(r * src_stride + c));
                            }
                        }
                    }
                }
                r0 += 4;
            }
            for r in r0..r_end {
                for c in cb..c_end {
                    // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                    unsafe {
                        dst.add(c * dst_stride + r)
                            .write(*src.add(r * src_stride + c));
                    }
                }
            }
            cb = c_end;
        }
        rb = r_end;
    }
}

/// Streaming non-temporal variant of [`transpose_strided_complex_f32`]: emits
/// `_mm512_stream_ps` for 64-byte-aligned output lines (falling back safely to unaligned
/// stores otherwise) to avoid DDR5 RFO traffic on large out-of-place sweeps (`N >= 4M`).
/// Caller must issue [`sfence`] after all streaming panels complete.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn transpose_strided_complex_f32_streaming(
    src: *const Complex<f32>,
    src_stride: usize,
    dst: *mut Complex<f32>,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    let r_block: usize = if src_stride >= 512 && src_stride.is_multiple_of(128) {
        8
    } else {
        32
    };
    let c_block: usize = if dst_stride >= 512 && dst_stride.is_multiple_of(128) {
        8
    } else {
        32
    };
    let sp = src.cast::<f32>();
    let dp = dst.cast::<f32>();
    let s_stride = 2 * src_stride;
    let d_stride = 2 * dst_stride;

    let mut rb = 0usize;
    while rb < rows {
        let r_end = (rb + r_block).min(rows);
        let mut cb = 0usize;
        while cb < cols {
            let c_end = (cb + c_block).min(cols);

            let mut r0 = rb;
            while r0 + 8 <= r_end {
                let mut c0 = cb;
                while c0 + 8 <= c_end {
                    // SAFETY: `r0 + 8 <= rows`, `c0 + 8 <= cols`, caller upholds stride bounds.
                    unsafe {
                        transpose_8x8_complex_f32_tile_streaming(
                            sp.add(r0 * s_stride + 2 * c0),
                            s_stride,
                            dp.add(c0 * d_stride + 2 * r0),
                            d_stride,
                        );
                    }
                    c0 += 8;
                }
                if c0 + 4 <= c_end {
                    // SAFETY: `r0 + 8 <= rows`, `c0 + 4 <= cols`.
                    unsafe {
                        transpose_4x4_complex_f32_tile(
                            sp.add(r0 * s_stride + 2 * c0),
                            s_stride,
                            dp.add(c0 * d_stride + 2 * r0),
                            d_stride,
                        );
                        transpose_4x4_complex_f32_tile(
                            sp.add((r0 + 4) * s_stride + 2 * c0),
                            s_stride,
                            dp.add(c0 * d_stride + 2 * (r0 + 4)),
                            d_stride,
                        );
                    }
                    c0 += 4;
                }
                if c0 < c_end {
                    for r in r0..r0 + 8 {
                        for c in c0..c_end {
                            // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                            unsafe {
                                dst.add(c * dst_stride + r)
                                    .write(*src.add(r * src_stride + c));
                            }
                        }
                    }
                }
                r0 += 8;
            }
            while r0 + 4 <= r_end {
                let mut c0 = cb;
                while c0 + 4 <= c_end {
                    // SAFETY: `r0 + 4 <= rows`, `c0 + 4 <= cols`.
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
                if c0 < c_end {
                    for r in r0..r0 + 4 {
                        for c in c0..c_end {
                            // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                            unsafe {
                                dst.add(c * dst_stride + r)
                                    .write(*src.add(r * src_stride + c));
                            }
                        }
                    }
                }
                r0 += 4;
            }
            for r in r0..r_end {
                for c in cb..c_end {
                    // SAFETY: `r < rows`, `c < cols`, non-overlapping `src` / `dst`.
                    unsafe {
                        dst.add(c * dst_stride + r)
                            .write(*src.add(r * src_stride + c));
                    }
                }
            }
            cb = c_end;
        }
        rb = r_end;
    }
}

/// Cache-blocked AVX-512F in-place transpose of a contiguous square `n x n` `Complex<f64>` matrix.
#[cfg_attr(not(test), allow(dead_code))]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn transpose_square_in_place_complex_f64(data: &mut [Complex<f64>], n: usize) {
    assert_eq!(data.len(), n * n);

    let ptr = data.as_mut_ptr();
    let base = ptr.cast::<f64>();
    let stride = 2 * n;

    // SAFETY: `data.len() == n * n`, tile coords stay within `0..n`, and off-diagonal pairs
    // satisfy `c0 >= r0 + 4` so their 4x4 footprints are disjoint.
    unsafe {
        let mut r0 = 0usize;
        while r0 + 4 <= n {
            transpose_4x4_complex_f64_tile(
                base.add(r0 * stride + 2 * r0),
                stride,
                base.add(r0 * stride + 2 * r0),
                stride,
            );

            let mut c0 = r0 + 4;
            while c0 + 4 <= n {
                swap_transpose_4x4_complex_f64_tiles(
                    base.add(r0 * stride + 2 * c0),
                    base.add(c0 * stride + 2 * r0),
                    stride,
                );
                c0 += 4;
            }

            for r in r0..r0 + 4 {
                for c in c0..n {
                    core::ptr::swap(ptr.add(r * n + c), ptr.add(c * n + r));
                }
            }
            r0 += 4;
        }

        for r in r0..n {
            for c in (r + 1)..n {
                core::ptr::swap(ptr.add(r * n + c), ptr.add(c * n + r));
            }
        }
    }
}

/// Cache-blocked AVX-512F in-place transpose of a contiguous square `n x n` `Complex<f32>` matrix.
#[cfg_attr(not(test), allow(dead_code))]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn transpose_square_in_place_complex_f32(data: &mut [Complex<f32>], n: usize) {
    assert_eq!(data.len(), n * n);

    let ptr = data.as_mut_ptr();
    let base = ptr.cast::<f32>();
    let stride = 2 * n;

    // SAFETY: `data.len() == n * n`, tile coords stay within `0..n`, and off-diagonal pairs
    // satisfy `c0 >= r0 + 8` so their 8x8 footprints are disjoint.
    unsafe {
        let mut r0 = 0usize;
        while r0 + 8 <= n {
            transpose_8x8_complex_f32_tile(
                base.add(r0 * stride + 2 * r0),
                stride,
                base.add(r0 * stride + 2 * r0),
                stride,
            );

            let mut c0 = r0 + 8;
            while c0 + 8 <= n {
                swap_transpose_8x8_complex_f32_tiles(
                    base.add(r0 * stride + 2 * c0),
                    base.add(c0 * stride + 2 * r0),
                    stride,
                );
                c0 += 8;
            }

            for r in r0..r0 + 8 {
                for c in c0..n {
                    core::ptr::swap(ptr.add(r * n + c), ptr.add(c * n + r));
                }
            }
            r0 += 8;
        }

        for r in r0..n {
            for c in (r + 1)..n {
                core::ptr::swap(ptr.add(r * n + c), ptr.add(c * n + r));
            }
        }
    }
}

/// Cache-blocked AVX-512F in-place transpose of a contiguous square `n x n` real `f64` matrix.
#[cfg_attr(not(test), allow(dead_code))]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn transpose_square_in_place_real_f64(data: &mut [f64], n: usize) {
    assert_eq!(data.len(), n * n);
    let ptr = data.as_mut_ptr();

    // SAFETY: `data.len() == n * n`, tile coords stay within `0..n`, and off-diagonal pairs
    // satisfy `c0 >= r0 + 8` so their 8x8 footprints are disjoint.
    unsafe {
        let mut r0 = 0usize;
        while r0 + 8 <= n {
            transpose_8x8_real_f64_tile(ptr.add(r0 * n + r0), n, ptr.add(r0 * n + r0), n);

            let mut c0 = r0 + 8;
            while c0 + 8 <= n {
                swap_transpose_8x8_real_f64_tiles(ptr.add(r0 * n + c0), ptr.add(c0 * n + r0), n);
                c0 += 8;
            }

            for r in r0..r0 + 8 {
                for c in c0..n {
                    core::ptr::swap(ptr.add(r * n + c), ptr.add(c * n + r));
                }
            }
            r0 += 8;
        }

        for r in r0..n {
            for c in (r + 1)..n {
                core::ptr::swap(ptr.add(r * n + c), ptr.add(c * n + r));
            }
        }
    }
}

/// Cache-blocked AVX-512F in-place transpose of a contiguous square `n x n` real `f32` matrix.
#[cfg_attr(not(test), allow(dead_code))]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn transpose_square_in_place_real_f32(data: &mut [f32], n: usize) {
    assert_eq!(data.len(), n * n);
    let ptr = data.as_mut_ptr();

    // SAFETY: `data.len() == n * n`, tile coords stay within `0..n`, and off-diagonal pairs
    // satisfy `c0 >= r0 + 16` so their 16x16 footprints are disjoint.
    unsafe {
        let mut r0 = 0usize;
        while r0 + 16 <= n {
            transpose_16x16_real_f32_tile(ptr.add(r0 * n + r0), n, ptr.add(r0 * n + r0), n);

            let mut c0 = r0 + 16;
            while c0 + 16 <= n {
                swap_transpose_16x16_real_f32_tiles(ptr.add(r0 * n + c0), ptr.add(c0 * n + r0), n);
                c0 += 16;
            }

            for r in r0..r0 + 16 {
                for c in c0..n {
                    core::ptr::swap(ptr.add(r * n + c), ptr.add(c * n + r));
                }
            }
            r0 += 16;
        }

        for r in r0..n {
            for c in (r + 1)..n {
                core::ptr::swap(ptr.add(r * n + c), ptr.add(c * n + r));
            }
        }
    }
}
