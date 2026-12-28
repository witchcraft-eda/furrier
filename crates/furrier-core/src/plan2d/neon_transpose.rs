#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::aarch64::{
    float32x4_t, vld1q_f32, vld1q_f64, vreinterpretq_f32_f64, vreinterpretq_f32_u64,
    vreinterpretq_f64_f32, vreinterpretq_u64_f32, vst1q_f32, vst1q_f64, vtrn1q_f32, vtrn1q_f64,
    vtrn1q_u64, vtrn2q_f32, vtrn2q_f64, vtrn2q_u64, vzip1q_f64, vzip2q_f64,
};

use broomstick_complex::Complex;

/// In-register 4x4 transpose of `Complex<f64>` (16x `float64x2_t`, zero stack spills).
#[inline(always)]
unsafe fn transpose_4x4_f64_tile(
    src: *const f64,
    src_stride_f64: usize,
    dst: *mut f64,
    dst_stride_f64: usize,
) {
    unsafe {
        let s0 = src;
        let s1 = src.add(src_stride_f64);
        let s2 = src.add(2 * src_stride_f64);
        let s3 = src.add(3 * src_stride_f64);

        let a00 = vld1q_f64(s0);
        let a01 = vld1q_f64(s0.add(2));
        let a02 = vld1q_f64(s0.add(4));
        let a03 = vld1q_f64(s0.add(6));

        let a10 = vld1q_f64(s1);
        let a11 = vld1q_f64(s1.add(2));
        let a12 = vld1q_f64(s1.add(4));
        let a13 = vld1q_f64(s1.add(6));

        let a20 = vld1q_f64(s2);
        let a21 = vld1q_f64(s2.add(2));
        let a22 = vld1q_f64(s2.add(4));
        let a23 = vld1q_f64(s2.add(6));

        let a30 = vld1q_f64(s3);
        let a31 = vld1q_f64(s3.add(2));
        let a32 = vld1q_f64(s3.add(4));
        let a33 = vld1q_f64(s3.add(6));

        let d0 = dst;
        let d1 = dst.add(dst_stride_f64);
        let d2 = dst.add(2 * dst_stride_f64);
        let d3 = dst.add(3 * dst_stride_f64);

        vst1q_f64(d0, a00);
        vst1q_f64(d0.add(2), a10);
        vst1q_f64(d0.add(4), a20);
        vst1q_f64(d0.add(6), a30);

        vst1q_f64(d1, a01);
        vst1q_f64(d1.add(2), a11);
        vst1q_f64(d1.add(4), a21);
        vst1q_f64(d1.add(6), a31);

        vst1q_f64(d2, a02);
        vst1q_f64(d2.add(2), a12);
        vst1q_f64(d2.add(4), a22);
        vst1q_f64(d2.add(6), a32);

        vst1q_f64(d3, a03);
        vst1q_f64(d3.add(2), a13);
        vst1q_f64(d3.add(4), a23);
        vst1q_f64(d3.add(6), a33);
    }
}

/// In-register diagonal 4x4 in-place transpose of `Complex<f64>`.
#[inline(always)]
unsafe fn transpose_diag_4x4_f64(tile: *mut f64, stride_f64: usize) {
    unsafe {
        transpose_4x4_f64_tile(tile, stride_f64, tile, stride_f64);
    }
}

/// In-register off-diagonal 4x4 transposed swap of two disjoint `Complex<f64>` tiles.
#[inline(always)]
unsafe fn swap_transpose_4x4_f64_tiles(pa: *mut f64, pb: *mut f64, stride_f64: usize) {
    unsafe {
        let a0 = pa;
        let a1 = pa.add(stride_f64);
        let a2 = pa.add(2 * stride_f64);
        let a3 = pa.add(3 * stride_f64);

        let a00 = vld1q_f64(a0);
        let a01 = vld1q_f64(a0.add(2));
        let a02 = vld1q_f64(a0.add(4));
        let a03 = vld1q_f64(a0.add(6));

        let a10 = vld1q_f64(a1);
        let a11 = vld1q_f64(a1.add(2));
        let a12 = vld1q_f64(a1.add(4));
        let a13 = vld1q_f64(a1.add(6));

        let a20 = vld1q_f64(a2);
        let a21 = vld1q_f64(a2.add(2));
        let a22 = vld1q_f64(a2.add(4));
        let a23 = vld1q_f64(a2.add(6));

        let a30 = vld1q_f64(a3);
        let a31 = vld1q_f64(a3.add(2));
        let a32 = vld1q_f64(a3.add(4));
        let a33 = vld1q_f64(a3.add(6));

        let b0 = pb;
        let b1 = pb.add(stride_f64);
        let b2 = pb.add(2 * stride_f64);
        let b3 = pb.add(3 * stride_f64);

        let b00 = vld1q_f64(b0);
        let b01 = vld1q_f64(b0.add(2));
        let b02 = vld1q_f64(b0.add(4));
        let b03 = vld1q_f64(b0.add(6));

        let b10 = vld1q_f64(b1);
        let b11 = vld1q_f64(b1.add(2));
        let b12 = vld1q_f64(b1.add(4));
        let b13 = vld1q_f64(b1.add(6));

        let b20 = vld1q_f64(b2);
        let b21 = vld1q_f64(b2.add(2));
        let b22 = vld1q_f64(b2.add(4));
        let b23 = vld1q_f64(b2.add(6));

        let b30 = vld1q_f64(b3);
        let b31 = vld1q_f64(b3.add(2));
        let b32 = vld1q_f64(b3.add(4));
        let b33 = vld1q_f64(b3.add(6));

        vst1q_f64(b0, a00);
        vst1q_f64(b0.add(2), a10);
        vst1q_f64(b0.add(4), a20);
        vst1q_f64(b0.add(6), a30);

        vst1q_f64(b1, a01);
        vst1q_f64(b1.add(2), a11);
        vst1q_f64(b1.add(4), a21);
        vst1q_f64(b1.add(6), a31);

        vst1q_f64(b2, a02);
        vst1q_f64(b2.add(2), a12);
        vst1q_f64(b2.add(4), a22);
        vst1q_f64(b2.add(6), a32);

        vst1q_f64(b3, a03);
        vst1q_f64(b3.add(2), a13);
        vst1q_f64(b3.add(4), a23);
        vst1q_f64(b3.add(6), a33);

        vst1q_f64(a0, b00);
        vst1q_f64(a0.add(2), b10);
        vst1q_f64(a0.add(4), b20);
        vst1q_f64(a0.add(6), b30);

        vst1q_f64(a1, b01);
        vst1q_f64(a1.add(2), b11);
        vst1q_f64(a1.add(4), b21);
        vst1q_f64(a1.add(6), b31);

        vst1q_f64(a2, b02);
        vst1q_f64(a2.add(2), b12);
        vst1q_f64(a2.add(4), b22);
        vst1q_f64(a2.add(6), b32);

        vst1q_f64(a3, b03);
        vst1q_f64(a3.add(2), b13);
        vst1q_f64(a3.add(4), b23);
        vst1q_f64(a3.add(6), b33);
    }
}

/// In-register 4x4 transpose of `Complex<f32>` (8x 128-bit loads/stores via 64-bit `vtrn`).
///
/// Uses `vld1q_f32` / `vst1q_f32` so 4-byte `Complex<f32>` alignment is always satisfied.
#[inline(always)]
unsafe fn transpose_4x4_f32_tile(
    src: *const f32,
    src_stride_f32: usize,
    dst: *mut f32,
    dst_stride_f32: usize,
) {
    unsafe {
        let s0 = src;
        let s1 = src.add(src_stride_f32);
        let s2 = src.add(2 * src_stride_f32);
        let s3 = src.add(3 * src_stride_f32);

        let r0_lo = vreinterpretq_u64_f32(vld1q_f32(s0));
        let r0_hi = vreinterpretq_u64_f32(vld1q_f32(s0.add(4)));
        let r1_lo = vreinterpretq_u64_f32(vld1q_f32(s1));
        let r1_hi = vreinterpretq_u64_f32(vld1q_f32(s1.add(4)));
        let r2_lo = vreinterpretq_u64_f32(vld1q_f32(s2));
        let r2_hi = vreinterpretq_u64_f32(vld1q_f32(s2.add(4)));
        let r3_lo = vreinterpretq_u64_f32(vld1q_f32(s3));
        let r3_hi = vreinterpretq_u64_f32(vld1q_f32(s3.add(4)));

        let d0_lo = vtrn1q_u64(r0_lo, r1_lo);
        let d1_lo = vtrn2q_u64(r0_lo, r1_lo);
        let d0_hi = vtrn1q_u64(r2_lo, r3_lo);
        let d1_hi = vtrn2q_u64(r2_lo, r3_lo);

        let d2_lo = vtrn1q_u64(r0_hi, r1_hi);
        let d3_lo = vtrn2q_u64(r0_hi, r1_hi);
        let d2_hi = vtrn1q_u64(r2_hi, r3_hi);
        let d3_hi = vtrn2q_u64(r2_hi, r3_hi);

        let d0 = dst;
        let d1 = dst.add(dst_stride_f32);
        let d2 = dst.add(2 * dst_stride_f32);
        let d3 = dst.add(3 * dst_stride_f32);

        vst1q_f32(d0, vreinterpretq_f32_u64(d0_lo));
        vst1q_f32(d0.add(4), vreinterpretq_f32_u64(d0_hi));
        vst1q_f32(d1, vreinterpretq_f32_u64(d1_lo));
        vst1q_f32(d1.add(4), vreinterpretq_f32_u64(d1_hi));
        vst1q_f32(d2, vreinterpretq_f32_u64(d2_lo));
        vst1q_f32(d2.add(4), vreinterpretq_f32_u64(d2_hi));
        vst1q_f32(d3, vreinterpretq_f32_u64(d3_lo));
        vst1q_f32(d3.add(4), vreinterpretq_f32_u64(d3_hi));
    }
}

/// In-register diagonal 4x4 in-place transpose of `Complex<f32>`.
#[inline(always)]
unsafe fn transpose_diag_4x4_f32(tile: *mut f32, stride_f32: usize) {
    unsafe {
        transpose_4x4_f32_tile(tile, stride_f32, tile, stride_f32);
    }
}

/// In-register off-diagonal 4x4 transposed swap of two disjoint `Complex<f32>` tiles.
#[inline(always)]
unsafe fn swap_transpose_4x4_f32_tiles(pa: *mut f32, pb: *mut f32, stride_f32: usize) {
    unsafe {
        let a0 = pa;
        let a1 = pa.add(stride_f32);
        let a2 = pa.add(2 * stride_f32);
        let a3 = pa.add(3 * stride_f32);

        let ar0_lo = vreinterpretq_u64_f32(vld1q_f32(a0));
        let ar0_hi = vreinterpretq_u64_f32(vld1q_f32(a0.add(4)));
        let ar1_lo = vreinterpretq_u64_f32(vld1q_f32(a1));
        let ar1_hi = vreinterpretq_u64_f32(vld1q_f32(a1.add(4)));
        let ar2_lo = vreinterpretq_u64_f32(vld1q_f32(a2));
        let ar2_hi = vreinterpretq_u64_f32(vld1q_f32(a2.add(4)));
        let ar3_lo = vreinterpretq_u64_f32(vld1q_f32(a3));
        let ar3_hi = vreinterpretq_u64_f32(vld1q_f32(a3.add(4)));

        let b0 = pb;
        let b1 = pb.add(stride_f32);
        let b2 = pb.add(2 * stride_f32);
        let b3 = pb.add(3 * stride_f32);

        let br0_lo = vreinterpretq_u64_f32(vld1q_f32(b0));
        let br0_hi = vreinterpretq_u64_f32(vld1q_f32(b0.add(4)));
        let br1_lo = vreinterpretq_u64_f32(vld1q_f32(b1));
        let br1_hi = vreinterpretq_u64_f32(vld1q_f32(b1.add(4)));
        let br2_lo = vreinterpretq_u64_f32(vld1q_f32(b2));
        let br2_hi = vreinterpretq_u64_f32(vld1q_f32(b2.add(4)));
        let br3_lo = vreinterpretq_u64_f32(vld1q_f32(b3));
        let br3_hi = vreinterpretq_u64_f32(vld1q_f32(b3.add(4)));

        // Write transposed A -> B
        vst1q_f32(b0, vreinterpretq_f32_u64(vtrn1q_u64(ar0_lo, ar1_lo)));
        vst1q_f32(b0.add(4), vreinterpretq_f32_u64(vtrn1q_u64(ar2_lo, ar3_lo)));
        vst1q_f32(b1, vreinterpretq_f32_u64(vtrn2q_u64(ar0_lo, ar1_lo)));
        vst1q_f32(b1.add(4), vreinterpretq_f32_u64(vtrn2q_u64(ar2_lo, ar3_lo)));
        vst1q_f32(b2, vreinterpretq_f32_u64(vtrn1q_u64(ar0_hi, ar1_hi)));
        vst1q_f32(b2.add(4), vreinterpretq_f32_u64(vtrn1q_u64(ar2_hi, ar3_hi)));
        vst1q_f32(b3, vreinterpretq_f32_u64(vtrn2q_u64(ar0_hi, ar1_hi)));
        vst1q_f32(b3.add(4), vreinterpretq_f32_u64(vtrn2q_u64(ar2_hi, ar3_hi)));

        // Write transposed B -> A
        vst1q_f32(a0, vreinterpretq_f32_u64(vtrn1q_u64(br0_lo, br1_lo)));
        vst1q_f32(a0.add(4), vreinterpretq_f32_u64(vtrn1q_u64(br2_lo, br3_lo)));
        vst1q_f32(a1, vreinterpretq_f32_u64(vtrn2q_u64(br0_lo, br1_lo)));
        vst1q_f32(a1.add(4), vreinterpretq_f32_u64(vtrn2q_u64(br2_lo, br3_lo)));
        vst1q_f32(a2, vreinterpretq_f32_u64(vtrn1q_u64(br0_hi, br1_hi)));
        vst1q_f32(a2.add(4), vreinterpretq_f32_u64(vtrn1q_u64(br2_hi, br3_hi)));
        vst1q_f32(a3, vreinterpretq_f32_u64(vtrn2q_u64(br0_hi, br1_hi)));
        vst1q_f32(a3.add(4), vreinterpretq_f32_u64(vtrn2q_u64(br2_hi, br3_hi)));
    }
}

/// Contiguous full-cache-line NEON transpose for `8 x cols` `Complex<f64>` (`DifSplit(8, m)`).
#[inline(always)]
unsafe fn transpose_8_rows_complex_f64(
    src: *const Complex<f64>,
    src_stride: usize,
    dst: *mut Complex<f64>,
    dst_stride: usize,
    cols: usize,
) {
    let sp = src.cast::<f64>();
    let dp = dst.cast::<f64>();
    let s_stride = 2 * src_stride;
    let d_stride = 2 * dst_stride;

    unsafe {
        let s0 = sp;
        let s1 = sp.add(s_stride);
        let s2 = sp.add(2 * s_stride);
        let s3 = sp.add(3 * s_stride);
        let s4 = sp.add(4 * s_stride);
        let s5 = sp.add(5 * s_stride);
        let s6 = sp.add(6 * s_stride);
        let s7 = sp.add(7 * s_stride);

        let mut c = 0usize;

        while c + 2 <= cols {
            let c2 = 2 * c;

            let a0 = vld1q_f64(s0.add(c2));
            let b0 = vld1q_f64(s0.add(c2 + 2));
            let a1 = vld1q_f64(s1.add(c2));
            let b1 = vld1q_f64(s1.add(c2 + 2));
            let a2 = vld1q_f64(s2.add(c2));
            let b2 = vld1q_f64(s2.add(c2 + 2));
            let a3 = vld1q_f64(s3.add(c2));
            let b3 = vld1q_f64(s3.add(c2 + 2));
            let a4 = vld1q_f64(s4.add(c2));
            let b4 = vld1q_f64(s4.add(c2 + 2));
            let a5 = vld1q_f64(s5.add(c2));
            let b5 = vld1q_f64(s5.add(c2 + 2));
            let a6 = vld1q_f64(s6.add(c2));
            let b6 = vld1q_f64(s6.add(c2 + 2));
            let a7 = vld1q_f64(s7.add(c2));
            let b7 = vld1q_f64(s7.add(c2 + 2));

            let d0 = dp.add(c * d_stride);
            vst1q_f64(d0, a0);
            vst1q_f64(d0.add(2), a1);
            vst1q_f64(d0.add(4), a2);
            vst1q_f64(d0.add(6), a3);
            vst1q_f64(d0.add(8), a4);
            vst1q_f64(d0.add(10), a5);
            vst1q_f64(d0.add(12), a6);
            vst1q_f64(d0.add(14), a7);

            let d1 = dp.add((c + 1) * d_stride);
            vst1q_f64(d1, b0);
            vst1q_f64(d1.add(2), b1);
            vst1q_f64(d1.add(4), b2);
            vst1q_f64(d1.add(6), b3);
            vst1q_f64(d1.add(8), b4);
            vst1q_f64(d1.add(10), b5);
            vst1q_f64(d1.add(12), b6);
            vst1q_f64(d1.add(14), b7);

            c += 2;
        }

        if c < cols {
            let c2 = 2 * c;
            let d0 = dp.add(c * d_stride);
            vst1q_f64(d0, vld1q_f64(s0.add(c2)));
            vst1q_f64(d0.add(2), vld1q_f64(s1.add(c2)));
            vst1q_f64(d0.add(4), vld1q_f64(s2.add(c2)));
            vst1q_f64(d0.add(6), vld1q_f64(s3.add(c2)));
            vst1q_f64(d0.add(8), vld1q_f64(s4.add(c2)));
            vst1q_f64(d0.add(10), vld1q_f64(s5.add(c2)));
            vst1q_f64(d0.add(12), vld1q_f64(s6.add(c2)));
            vst1q_f64(d0.add(14), vld1q_f64(s7.add(c2)));
        }
    }
}

/// Contiguous full-cache-line NEON transpose for `4 x cols` `Complex<f64>` (`DifSplit(4, m)`).
#[inline(always)]
unsafe fn transpose_4_rows_complex_f64(
    src: *const Complex<f64>,
    src_stride: usize,
    dst: *mut Complex<f64>,
    dst_stride: usize,
    cols: usize,
) {
    let sp = src.cast::<f64>();
    let dp = dst.cast::<f64>();
    let s_stride = 2 * src_stride;
    let d_stride = 2 * dst_stride;

    unsafe {
        let s0 = sp;
        let s1 = sp.add(s_stride);
        let s2 = sp.add(2 * s_stride);
        let s3 = sp.add(3 * s_stride);

        let mut c = 0usize;

        while c + 4 <= cols {
            let c2 = 2 * c;

            let r00 = vld1q_f64(s0.add(c2));
            let r01 = vld1q_f64(s0.add(c2 + 2));
            let r02 = vld1q_f64(s0.add(c2 + 4));
            let r03 = vld1q_f64(s0.add(c2 + 6));

            let r10 = vld1q_f64(s1.add(c2));
            let r11 = vld1q_f64(s1.add(c2 + 2));
            let r12 = vld1q_f64(s1.add(c2 + 4));
            let r13 = vld1q_f64(s1.add(c2 + 6));

            let r20 = vld1q_f64(s2.add(c2));
            let r21 = vld1q_f64(s2.add(c2 + 2));
            let r22 = vld1q_f64(s2.add(c2 + 4));
            let r23 = vld1q_f64(s2.add(c2 + 6));

            let r30 = vld1q_f64(s3.add(c2));
            let r31 = vld1q_f64(s3.add(c2 + 2));
            let r32 = vld1q_f64(s3.add(c2 + 4));
            let r33 = vld1q_f64(s3.add(c2 + 6));

            let d0 = dp.add(c * d_stride);
            vst1q_f64(d0, r00);
            vst1q_f64(d0.add(2), r10);
            vst1q_f64(d0.add(4), r20);
            vst1q_f64(d0.add(6), r30);

            let d1 = dp.add((c + 1) * d_stride);
            vst1q_f64(d1, r01);
            vst1q_f64(d1.add(2), r11);
            vst1q_f64(d1.add(4), r21);
            vst1q_f64(d1.add(6), r31);

            let d2 = dp.add((c + 2) * d_stride);
            vst1q_f64(d2, r02);
            vst1q_f64(d2.add(2), r12);
            vst1q_f64(d2.add(4), r22);
            vst1q_f64(d2.add(6), r32);

            let d3 = dp.add((c + 3) * d_stride);
            vst1q_f64(d3, r03);
            vst1q_f64(d3.add(2), r13);
            vst1q_f64(d3.add(4), r23);
            vst1q_f64(d3.add(6), r33);

            c += 4;
        }

        while c < cols {
            let c2 = 2 * c;
            let d0 = dp.add(c * d_stride);
            vst1q_f64(d0, vld1q_f64(s0.add(c2)));
            vst1q_f64(d0.add(2), vld1q_f64(s1.add(c2)));
            vst1q_f64(d0.add(4), vld1q_f64(s2.add(c2)));
            vst1q_f64(d0.add(6), vld1q_f64(s3.add(c2)));
            c += 1;
        }
    }
}

/// Cache-blocked 32×32 L1d-tiled NEON transpose for `Complex<f64>` using 8×8 / 4×4 in-register tiles.
///
/// # Safety
/// Same preconditions as `transpose_strided_raw`.
pub(super) unsafe fn transpose_strided_complex_f64(
    src: *const Complex<f64>,
    src_stride: usize,
    dst: *mut Complex<f64>,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    const BLOCK: usize = 32;

    if rows == 8 {
        // SAFETY: caller guarantees `src[0..8, 0..cols]` and `dst[0..cols, 0..8]` are valid.
        unsafe {
            transpose_8_rows_complex_f64(src, src_stride, dst, dst_stride, cols);
        }
        return;
    }

    if rows == 4 {
        // SAFETY: caller guarantees `src[0..4, 0..cols]` and `dst[0..cols, 0..4]` are valid.
        unsafe {
            transpose_4_rows_complex_f64(src, src_stride, dst, dst_stride, cols);
        }
        return;
    }

    let mut rb = 0usize;
    while rb < rows {
        let r_cnt = BLOCK.min(rows - rb);
        let mut cb = 0usize;

        while cb < cols {
            let c_cnt = BLOCK.min(cols - cb);

            // SAFETY: `[rb..rb + r_cnt, cb..cb + c_cnt]` lies strictly inside `[0..rows, 0..cols]`.
            unsafe {
                transpose_strided_complex_f64_block(
                    src.add(rb * src_stride + cb),
                    src_stride,
                    dst.add(cb * dst_stride + rb),
                    dst_stride,
                    r_cnt,
                    c_cnt,
                );
            }

            cb += c_cnt;
        }

        rb += r_cnt;
    }
}

#[inline(always)]
unsafe fn transpose_strided_complex_f64_block(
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
    while r0 + 8 <= rows {
        let mut c0 = 0usize;
        while c0 + 8 <= cols {
            unsafe {
                transpose_4x4_f64_tile(
                    sp.add(r0 * s_stride + 2 * c0),
                    s_stride,
                    dp.add(c0 * d_stride + 2 * r0),
                    d_stride,
                );
                transpose_4x4_f64_tile(
                    sp.add(r0 * s_stride + 2 * (c0 + 4)),
                    s_stride,
                    dp.add((c0 + 4) * d_stride + 2 * r0),
                    d_stride,
                );
                transpose_4x4_f64_tile(
                    sp.add((r0 + 4) * s_stride + 2 * c0),
                    s_stride,
                    dp.add(c0 * d_stride + 2 * (r0 + 4)),
                    d_stride,
                );
                transpose_4x4_f64_tile(
                    sp.add((r0 + 4) * s_stride + 2 * (c0 + 4)),
                    s_stride,
                    dp.add((c0 + 4) * d_stride + 2 * (r0 + 4)),
                    d_stride,
                );
            }
            c0 += 8;
        }

        if c0 + 4 <= cols {
            unsafe {
                transpose_4x4_f64_tile(
                    sp.add(r0 * s_stride + 2 * c0),
                    s_stride,
                    dp.add(c0 * d_stride + 2 * r0),
                    d_stride,
                );
                transpose_4x4_f64_tile(
                    sp.add((r0 + 4) * s_stride + 2 * c0),
                    s_stride,
                    dp.add(c0 * d_stride + 2 * (r0 + 4)),
                    d_stride,
                );
            }
            c0 += 4;
        }

        if c0 < cols {
            for r in r0..r0 + 8 {
                let s_off = r * src_stride;
                for c in c0..cols {
                    unsafe { dst.add(c * dst_stride + r).write(*src.add(s_off + c)) };
                }
            }
        }

        r0 += 8;
    }

    if r0 + 4 <= rows {
        let mut c0 = 0usize;
        while c0 + 4 <= cols {
            unsafe {
                transpose_4x4_f64_tile(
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
                let s_off = r * src_stride;
                for c in c0..cols {
                    unsafe { dst.add(c * dst_stride + r).write(*src.add(s_off + c)) };
                }
            }
        }

        r0 += 4;
    }

    if r0 < rows {
        for r in r0..rows {
            let s_off = r * src_stride;
            for c in 0..cols {
                unsafe { dst.add(c * dst_stride + r).write(*src.add(s_off + c)) };
            }
        }
    }
}

/// Cache-blocked 32×32 L1d-tiled NEON transpose for `Complex<f32>` using 8×8 / 4×4 in-register tiles.
///
/// # Safety
/// Same preconditions as `transpose_strided_raw`.
pub(super) unsafe fn transpose_strided_complex_f32(
    src: *const Complex<f32>,
    src_stride: usize,
    dst: *mut Complex<f32>,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    const BLOCK: usize = 32;

    let mut rb = 0usize;
    while rb < rows {
        let r_cnt = BLOCK.min(rows - rb);
        let mut cb = 0usize;

        while cb < cols {
            let c_cnt = BLOCK.min(cols - cb);

            // SAFETY: `[rb..rb + r_cnt, cb..cb + c_cnt]` lies strictly inside `[0..rows, 0..cols]`.
            unsafe {
                transpose_strided_complex_f32_block(
                    src.add(rb * src_stride + cb),
                    src_stride,
                    dst.add(cb * dst_stride + rb),
                    dst_stride,
                    r_cnt,
                    c_cnt,
                );
            }

            cb += c_cnt;
        }

        rb += r_cnt;
    }
}

#[inline(always)]
unsafe fn transpose_strided_complex_f32_block(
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
    while r0 + 8 <= rows {
        let mut c0 = 0usize;
        while c0 + 8 <= cols {
            unsafe {
                transpose_4x4_f32_tile(
                    sp.add(r0 * s_stride + 2 * c0),
                    s_stride,
                    dp.add(c0 * d_stride + 2 * r0),
                    d_stride,
                );
                transpose_4x4_f32_tile(
                    sp.add(r0 * s_stride + 2 * (c0 + 4)),
                    s_stride,
                    dp.add((c0 + 4) * d_stride + 2 * r0),
                    d_stride,
                );
                transpose_4x4_f32_tile(
                    sp.add((r0 + 4) * s_stride + 2 * c0),
                    s_stride,
                    dp.add(c0 * d_stride + 2 * (r0 + 4)),
                    d_stride,
                );
                transpose_4x4_f32_tile(
                    sp.add((r0 + 4) * s_stride + 2 * (c0 + 4)),
                    s_stride,
                    dp.add((c0 + 4) * d_stride + 2 * (r0 + 4)),
                    d_stride,
                );
            }
            c0 += 8;
        }

        if c0 + 4 <= cols {
            unsafe {
                transpose_4x4_f32_tile(
                    sp.add(r0 * s_stride + 2 * c0),
                    s_stride,
                    dp.add(c0 * d_stride + 2 * r0),
                    d_stride,
                );
                transpose_4x4_f32_tile(
                    sp.add((r0 + 4) * s_stride + 2 * c0),
                    s_stride,
                    dp.add(c0 * d_stride + 2 * (r0 + 4)),
                    d_stride,
                );
            }
            c0 += 4;
        }

        if c0 < cols {
            for r in r0..r0 + 8 {
                let s_off = r * src_stride;
                for c in c0..cols {
                    unsafe { dst.add(c * dst_stride + r).write(*src.add(s_off + c)) };
                }
            }
        }

        r0 += 8;
    }

    if r0 + 4 <= rows {
        let mut c0 = 0usize;
        while c0 + 4 <= cols {
            unsafe {
                transpose_4x4_f32_tile(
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
                let s_off = r * src_stride;
                for c in c0..cols {
                    unsafe { dst.add(c * dst_stride + r).write(*src.add(s_off + c)) };
                }
            }
        }

        r0 += 4;
    }

    if r0 < rows {
        for r in r0..rows {
            let s_off = r * src_stride;
            for c in 0..cols {
                unsafe { dst.add(c * dst_stride + r).write(*src.add(s_off + c)) };
            }
        }
    }
}

/// Cache-blocked 8x8 NEON in-place transpose of a contiguous square `n x n` `Complex<f64>` matrix.
pub(super) fn transpose_square_in_place_complex_f64(data: &mut [Complex<f64>], n: usize) {
    assert_eq!(data.len(), n * n);

    let ptr = data.as_mut_ptr();
    let base = ptr.cast::<f64>();
    let stride = 2 * n;

    // SAFETY: `data.len() == n * n`, all tile coordinates stay within `0..n`, and off-diagonal
    // pairs satisfy `c0 >= r0 + 4` so their 4x4 row/col footprints are disjoint.
    unsafe {
        let mut r0 = 0usize;
        while r0 + 8 <= n {
            // Diagonal 8x8 block: two diagonal 4x4 tiles + one off-diagonal 4x4 swap
            transpose_diag_4x4_f64(base.add(r0 * stride + 2 * r0), stride);
            transpose_diag_4x4_f64(base.add((r0 + 4) * stride + 2 * (r0 + 4)), stride);
            swap_transpose_4x4_f64_tiles(
                base.add(r0 * stride + 2 * (r0 + 4)),
                base.add((r0 + 4) * stride + 2 * r0),
                stride,
            );

            // Strictly upper-triangular 8x8 off-diagonal blocks
            let mut c0 = r0 + 8;
            while c0 + 8 <= n {
                swap_transpose_4x4_f64_tiles(
                    base.add(r0 * stride + 2 * c0),
                    base.add(c0 * stride + 2 * r0),
                    stride,
                );
                swap_transpose_4x4_f64_tiles(
                    base.add(r0 * stride + 2 * (c0 + 4)),
                    base.add((c0 + 4) * stride + 2 * r0),
                    stride,
                );
                swap_transpose_4x4_f64_tiles(
                    base.add((r0 + 4) * stride + 2 * c0),
                    base.add(c0 * stride + 2 * (r0 + 4)),
                    stride,
                );
                swap_transpose_4x4_f64_tiles(
                    base.add((r0 + 4) * stride + 2 * (c0 + 4)),
                    base.add((c0 + 4) * stride + 2 * (r0 + 4)),
                    stride,
                );
                c0 += 8;
            }

            if c0 + 4 <= n {
                swap_transpose_4x4_f64_tiles(
                    base.add(r0 * stride + 2 * c0),
                    base.add(c0 * stride + 2 * r0),
                    stride,
                );
                swap_transpose_4x4_f64_tiles(
                    base.add((r0 + 4) * stride + 2 * c0),
                    base.add(c0 * stride + 2 * (r0 + 4)),
                    stride,
                );
                c0 += 4;
            }

            for r in r0..r0 + 8 {
                for c in c0..n {
                    core::ptr::swap(ptr.add(r * n + c), ptr.add(c * n + r));
                }
            }

            r0 += 8;
        }

        if r0 + 4 <= n {
            transpose_diag_4x4_f64(base.add(r0 * stride + 2 * r0), stride);

            for r in r0..r0 + 4 {
                for c in (r0 + 4)..n {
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

/// Cache-blocked 8x8 NEON in-place transpose of a contiguous square `n x n` `Complex<f32>` matrix.
pub(super) fn transpose_square_in_place_complex_f32(data: &mut [Complex<f32>], n: usize) {
    assert_eq!(data.len(), n * n);

    let ptr = data.as_mut_ptr();
    let base = ptr.cast::<f32>();
    let stride = 2 * n;

    // SAFETY: `data.len() == n * n`, all tile coordinates stay within `0..n`, and off-diagonal
    // pairs satisfy `c0 >= r0 + 4` so their 4x4 row/col footprints are disjoint.
    unsafe {
        let mut r0 = 0usize;
        while r0 + 8 <= n {
            transpose_diag_4x4_f32(base.add(r0 * stride + 2 * r0), stride);
            transpose_diag_4x4_f32(base.add((r0 + 4) * stride + 2 * (r0 + 4)), stride);
            swap_transpose_4x4_f32_tiles(
                base.add(r0 * stride + 2 * (r0 + 4)),
                base.add((r0 + 4) * stride + 2 * r0),
                stride,
            );

            let mut c0 = r0 + 8;
            while c0 + 8 <= n {
                swap_transpose_4x4_f32_tiles(
                    base.add(r0 * stride + 2 * c0),
                    base.add(c0 * stride + 2 * r0),
                    stride,
                );
                swap_transpose_4x4_f32_tiles(
                    base.add(r0 * stride + 2 * (c0 + 4)),
                    base.add((c0 + 4) * stride + 2 * r0),
                    stride,
                );
                swap_transpose_4x4_f32_tiles(
                    base.add((r0 + 4) * stride + 2 * c0),
                    base.add(c0 * stride + 2 * (r0 + 4)),
                    stride,
                );
                swap_transpose_4x4_f32_tiles(
                    base.add((r0 + 4) * stride + 2 * (c0 + 4)),
                    base.add((c0 + 4) * stride + 2 * (r0 + 4)),
                    stride,
                );
                c0 += 8;
            }

            if c0 + 4 <= n {
                swap_transpose_4x4_f32_tiles(
                    base.add(r0 * stride + 2 * c0),
                    base.add(c0 * stride + 2 * r0),
                    stride,
                );
                swap_transpose_4x4_f32_tiles(
                    base.add((r0 + 4) * stride + 2 * c0),
                    base.add(c0 * stride + 2 * (r0 + 4)),
                    stride,
                );
                c0 += 4;
            }

            for r in r0..r0 + 8 {
                for c in c0..n {
                    core::ptr::swap(ptr.add(r * n + c), ptr.add(c * n + r));
                }
            }

            r0 += 8;
        }

        if r0 + 4 <= n {
            transpose_diag_4x4_f32(base.add(r0 * stride + 2 * r0), stride);

            for r in r0..r0 + 4 {
                for c in (r0 + 4)..n {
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

#[inline(always)]
unsafe fn transpose_4x4_real_f32_regs(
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

#[inline(always)]
unsafe fn transpose_4x4_real_f64_tile(
    src: *const f64,
    src_stride: usize,
    dst: *mut f64,
    dst_stride: usize,
) {
    unsafe {
        let r00 = vld1q_f64(src);
        let r01 = vld1q_f64(src.add(2));
        let r10 = vld1q_f64(src.add(src_stride));
        let r11 = vld1q_f64(src.add(src_stride + 2));
        let r20 = vld1q_f64(src.add(2 * src_stride));
        let r21 = vld1q_f64(src.add(2 * src_stride + 2));
        let r30 = vld1q_f64(src.add(3 * src_stride));
        let r31 = vld1q_f64(src.add(3 * src_stride + 2));

        vst1q_f64(dst, vtrn1q_f64(r00, r10));
        vst1q_f64(dst.add(2), vtrn1q_f64(r20, r30));
        vst1q_f64(dst.add(dst_stride), vtrn2q_f64(r00, r10));
        vst1q_f64(dst.add(dst_stride + 2), vtrn2q_f64(r20, r30));
        vst1q_f64(dst.add(2 * dst_stride), vtrn1q_f64(r01, r11));
        vst1q_f64(dst.add(2 * dst_stride + 2), vtrn1q_f64(r21, r31));
        vst1q_f64(dst.add(3 * dst_stride), vtrn2q_f64(r01, r11));
        vst1q_f64(dst.add(3 * dst_stride + 2), vtrn2q_f64(r21, r31));
    }
}

#[inline(always)]
unsafe fn swap_transpose_4x4_real_f64_tiles(pa: *mut f64, pb: *mut f64, stride: usize) {
    unsafe {
        let a00 = vld1q_f64(pa);
        let a01 = vld1q_f64(pa.add(2));
        let a10 = vld1q_f64(pa.add(stride));
        let a11 = vld1q_f64(pa.add(stride + 2));
        let a20 = vld1q_f64(pa.add(2 * stride));
        let a21 = vld1q_f64(pa.add(2 * stride + 2));
        let a30 = vld1q_f64(pa.add(3 * stride));
        let a31 = vld1q_f64(pa.add(3 * stride + 2));

        let b00 = vld1q_f64(pb);
        let b01 = vld1q_f64(pb.add(2));
        let b10 = vld1q_f64(pb.add(stride));
        let b11 = vld1q_f64(pb.add(stride + 2));
        let b20 = vld1q_f64(pb.add(2 * stride));
        let b21 = vld1q_f64(pb.add(2 * stride + 2));
        let b30 = vld1q_f64(pb.add(3 * stride));
        let b31 = vld1q_f64(pb.add(3 * stride + 2));

        vst1q_f64(pb, vtrn1q_f64(a00, a10));
        vst1q_f64(pb.add(2), vtrn1q_f64(a20, a30));
        vst1q_f64(pb.add(stride), vtrn2q_f64(a00, a10));
        vst1q_f64(pb.add(stride + 2), vtrn2q_f64(a20, a30));
        vst1q_f64(pb.add(2 * stride), vtrn1q_f64(a01, a11));
        vst1q_f64(pb.add(2 * stride + 2), vtrn1q_f64(a21, a31));
        vst1q_f64(pb.add(3 * stride), vtrn2q_f64(a01, a11));
        vst1q_f64(pb.add(3 * stride + 2), vtrn2q_f64(a21, a31));

        vst1q_f64(pa, vtrn1q_f64(b00, b10));
        vst1q_f64(pa.add(2), vtrn1q_f64(b20, b30));
        vst1q_f64(pa.add(stride), vtrn2q_f64(b00, b10));
        vst1q_f64(pa.add(stride + 2), vtrn2q_f64(b20, b30));
        vst1q_f64(pa.add(2 * stride), vtrn1q_f64(b01, b11));
        vst1q_f64(pa.add(2 * stride + 2), vtrn1q_f64(b21, b31));
        vst1q_f64(pa.add(3 * stride), vtrn2q_f64(b01, b11));
        vst1q_f64(pa.add(3 * stride + 2), vtrn2q_f64(b21, b31));
    }
}

#[inline(always)]
unsafe fn transpose_4x4_real_f32_tile(
    src: *const f32,
    src_stride: usize,
    dst: *mut f32,
    dst_stride: usize,
) {
    unsafe {
        let t = transpose_4x4_real_f32_regs(
            vld1q_f32(src),
            vld1q_f32(src.add(src_stride)),
            vld1q_f32(src.add(2 * src_stride)),
            vld1q_f32(src.add(3 * src_stride)),
        );

        vst1q_f32(dst, t[0]);
        vst1q_f32(dst.add(dst_stride), t[1]);
        vst1q_f32(dst.add(2 * dst_stride), t[2]);
        vst1q_f32(dst.add(3 * dst_stride), t[3]);
    }
}

#[inline(always)]
unsafe fn swap_transpose_4x4_real_f32_tiles(pa: *mut f32, pb: *mut f32, stride: usize) {
    unsafe {
        let ta = transpose_4x4_real_f32_regs(
            vld1q_f32(pa),
            vld1q_f32(pa.add(stride)),
            vld1q_f32(pa.add(2 * stride)),
            vld1q_f32(pa.add(3 * stride)),
        );
        let tb = transpose_4x4_real_f32_regs(
            vld1q_f32(pb),
            vld1q_f32(pb.add(stride)),
            vld1q_f32(pb.add(2 * stride)),
            vld1q_f32(pb.add(3 * stride)),
        );

        vst1q_f32(pb, ta[0]);
        vst1q_f32(pb.add(stride), ta[1]);
        vst1q_f32(pb.add(2 * stride), ta[2]);
        vst1q_f32(pb.add(3 * stride), ta[3]);

        vst1q_f32(pa, tb[0]);
        vst1q_f32(pa.add(stride), tb[1]);
        vst1q_f32(pa.add(2 * stride), tb[2]);
        vst1q_f32(pa.add(3 * stride), tb[3]);
    }
}

pub(super) unsafe fn transpose_strided_real_f64(
    src: *const f64,
    src_stride: usize,
    dst: *mut f64,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    const BLOCK: usize = 32;

    let mut rb = 0usize;
    while rb < rows {
        let r_cnt = BLOCK.min(rows - rb);
        let mut cb = 0usize;

        while cb < cols {
            let c_cnt = BLOCK.min(cols - cb);

            // SAFETY: `[rb..rb + r_cnt, cb..cb + c_cnt]` lies strictly inside `[0..rows, 0..cols]`.
            unsafe {
                transpose_strided_real_f64_block(
                    src.add(rb * src_stride + cb),
                    src_stride,
                    dst.add(cb * dst_stride + rb),
                    dst_stride,
                    r_cnt,
                    c_cnt,
                );
            }

            cb += c_cnt;
        }

        rb += r_cnt;
    }
}

#[inline(always)]
unsafe fn transpose_strided_real_f64_block(
    src: *const f64,
    src_stride: usize,
    dst: *mut f64,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    let mut r0 = 0usize;
    while r0 + 8 <= rows {
        let mut c0 = 0usize;
        while c0 + 8 <= cols {
            unsafe {
                transpose_4x4_real_f64_tile(
                    src.add(r0 * src_stride + c0),
                    src_stride,
                    dst.add(c0 * dst_stride + r0),
                    dst_stride,
                );
                transpose_4x4_real_f64_tile(
                    src.add(r0 * src_stride + c0 + 4),
                    src_stride,
                    dst.add((c0 + 4) * dst_stride + r0),
                    dst_stride,
                );
                transpose_4x4_real_f64_tile(
                    src.add((r0 + 4) * src_stride + c0),
                    src_stride,
                    dst.add(c0 * dst_stride + r0 + 4),
                    dst_stride,
                );
                transpose_4x4_real_f64_tile(
                    src.add((r0 + 4) * src_stride + c0 + 4),
                    src_stride,
                    dst.add((c0 + 4) * dst_stride + r0 + 4),
                    dst_stride,
                );
            }
            c0 += 8;
        }

        if c0 + 4 <= cols {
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

    if r0 + 4 <= rows {
        let mut c0 = 0usize;
        while c0 + 4 <= cols {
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

pub(super) unsafe fn transpose_strided_real_f32(
    src: *const f32,
    src_stride: usize,
    dst: *mut f32,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    const BLOCK: usize = 32;

    let mut rb = 0usize;
    while rb < rows {
        let r_cnt = BLOCK.min(rows - rb);
        let mut cb = 0usize;

        while cb < cols {
            let c_cnt = BLOCK.min(cols - cb);

            // SAFETY: `[rb..rb + r_cnt, cb..cb + c_cnt]` lies strictly inside `[0..rows, 0..cols]`.
            unsafe {
                transpose_strided_real_f32_block(
                    src.add(rb * src_stride + cb),
                    src_stride,
                    dst.add(cb * dst_stride + rb),
                    dst_stride,
                    r_cnt,
                    c_cnt,
                );
            }

            cb += c_cnt;
        }

        rb += r_cnt;
    }
}

#[inline(always)]
unsafe fn transpose_strided_real_f32_block(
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
                transpose_4x4_real_f32_tile(
                    src.add(r0 * src_stride + c0),
                    src_stride,
                    dst.add(c0 * dst_stride + r0),
                    dst_stride,
                );
                transpose_4x4_real_f32_tile(
                    src.add(r0 * src_stride + c0 + 4),
                    src_stride,
                    dst.add((c0 + 4) * dst_stride + r0),
                    dst_stride,
                );
                transpose_4x4_real_f32_tile(
                    src.add((r0 + 4) * src_stride + c0),
                    src_stride,
                    dst.add(c0 * dst_stride + r0 + 4),
                    dst_stride,
                );
                transpose_4x4_real_f32_tile(
                    src.add((r0 + 4) * src_stride + c0 + 4),
                    src_stride,
                    dst.add((c0 + 4) * dst_stride + r0 + 4),
                    dst_stride,
                );
            }
            c0 += 8;
        }

        if c0 + 4 <= cols {
            unsafe {
                transpose_4x4_real_f32_tile(
                    src.add(r0 * src_stride + c0),
                    src_stride,
                    dst.add(c0 * dst_stride + r0),
                    dst_stride,
                );
                transpose_4x4_real_f32_tile(
                    src.add((r0 + 4) * src_stride + c0),
                    src_stride,
                    dst.add(c0 * dst_stride + r0 + 4),
                    dst_stride,
                );
            }
            c0 += 4;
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

    if r0 + 4 <= rows {
        let mut c0 = 0usize;
        while c0 + 4 <= cols {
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

pub(super) fn transpose_square_in_place_real_f64(data: &mut [f64], n: usize) {
    assert_eq!(data.len(), n * n);
    let ptr = data.as_mut_ptr();

    unsafe {
        let mut r0 = 0usize;
        while r0 + 4 <= n {
            transpose_4x4_real_f64_tile(ptr.add(r0 * n + r0), n, ptr.add(r0 * n + r0), n);

            let mut c0 = r0 + 4;
            while c0 + 4 <= n {
                swap_transpose_4x4_real_f64_tiles(ptr.add(r0 * n + c0), ptr.add(c0 * n + r0), n);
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

pub(super) fn transpose_square_in_place_real_f32(data: &mut [f32], n: usize) {
    assert_eq!(data.len(), n * n);
    let ptr = data.as_mut_ptr();

    unsafe {
        let mut r0 = 0usize;
        while r0 + 4 <= n {
            transpose_4x4_real_f32_tile(ptr.add(r0 * n + r0), n, ptr.add(r0 * n + r0), n);

            let mut c0 = r0 + 4;
            while c0 + 4 <= n {
                swap_transpose_4x4_real_f32_tiles(ptr.add(r0 * n + c0), ptr.add(c0 * n + r0), n);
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
