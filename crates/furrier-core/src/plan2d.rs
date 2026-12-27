//! 2D complex-to-complex and real-to-complex FFT plans over row-major slices
//! and [`broomstick_views::MatrixViewMut`].

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::any::TypeId;
use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;
use broomstick_views::{MatrixView, MatrixViewMut};
use dyn_stack::{MemStack, StackReq};

use crate::kernels::assume_init_slice_mut;
use crate::plan1d::check_stack;
use crate::workspace::alloc_scratch_buffer;
use crate::{Direction, FftError, FftPlan, FftWorkspace, Normalization, RfftPlan};

/// Padded transposed row stride avoiding power-of-two L1 cache-set aliasing.
#[inline]
pub const fn padded_trans_stride(rows: usize) -> usize {
    if rows >= 64 && rows.is_multiple_of(16) {
        rows + 8
    } else {
        rows
    }
}

/// Core cache-blocked 8x8 transpose kernel over raw pointers.
///
/// # Safety
/// - `src` must be valid to read for all `r * src_stride + c` (`r < rows`, `c < cols`).
/// - `dst` must be valid to write for all `c * dst_stride + r` (`c < cols`, `r < rows`).
/// - `src` and `dst` must not overlap.
unsafe fn transpose_strided_raw<T: Copy>(
    src: *const T,
    src_stride: usize,
    dst: *mut T,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    const TILE: usize = 8;
    let mut tile = [[MaybeUninit::<T>::uninit(); TILE]; TILE];

    let mut r0 = 0;
    while r0 + TILE <= rows {
        let mut c0 = 0;
        while c0 + TILE <= cols {
            for r in 0..TILE {
                let s_off = (r0 + r) * src_stride + c0;
                for (c, col_slot) in tile.iter_mut().enumerate() {
                    // SAFETY: caller guarantees `src[..rows, ..cols]` is initialized and in bounds.
                    col_slot[r].write(unsafe { *src.add(s_off + c) });
                }
            }

            for (c, col_slot) in tile.iter().enumerate() {
                let d_off = (c0 + c) * dst_stride + r0;
                for (r, val) in col_slot.iter().enumerate() {
                    // SAFETY: `tile[c][r]` was written above and `dst[..cols, ..rows]` is in bounds.
                    unsafe { dst.add(d_off + r).write(val.assume_init()) };
                }
            }

            c0 += TILE;
        }

        if c0 < cols {
            for r in r0..r0 + TILE {
                let s_off = r * src_stride;
                for c in c0..cols {
                    // SAFETY: caller guarantees in-bounds, initialized reads and non-overlapping writes.
                    unsafe { dst.add(c * dst_stride + r).write(*src.add(s_off + c)) };
                }
            }
        }

        r0 += TILE;
    }

    if r0 < rows {
        for r in r0..rows {
            let s_off = r * src_stride;
            for c in 0..cols {
                // SAFETY: caller guarantees in-bounds, initialized reads and non-overlapping writes.
                unsafe { dst.add(c * dst_stride + r).write(*src.add(s_off + c)) };
            }
        }
    }
}

/// Cache-blocked 8x8 stack-buffered in-place transpose of a contiguous square `n x n` matrix.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn transpose_square_in_place<T: Copy>(data: &mut [T], n: usize) {
    const TILE: usize = 8;

    debug_assert_eq!(data.len(), n * n);

    if n <= 1 {
        return;
    }

    let mut tile_a = [[MaybeUninit::<T>::uninit(); TILE]; TILE];
    let mut tile_b = [[MaybeUninit::<T>::uninit(); TILE]; TILE];

    let mut r0 = 0;
    while r0 + TILE <= n {
        // Diagonal tile (r0, r0)
        for r in 0..TILE {
            for (c, col_a) in tile_a.iter_mut().enumerate() {
                col_a[r].write(data[(r0 + r) * n + r0 + c]);
            }
        }

        for (c, col_a) in tile_a.iter().enumerate() {
            for (r, val) in col_a.iter().enumerate() {
                // SAFETY: `tile_a` was fully written above.
                data[(r0 + c) * n + r0 + r] = unsafe { val.assume_init() };
            }
        }

        // Strictly upper-triangular off-diagonal tiles (r0, c0) <-> (c0, r0)
        let mut c0 = r0 + TILE;
        while c0 + TILE <= n {
            for r in 0..TILE {
                for c in 0..TILE {
                    tile_a[c][r].write(data[(r0 + r) * n + c0 + c]);
                    tile_b[c][r].write(data[(c0 + r) * n + r0 + c]);
                }
            }

            for c in 0..TILE {
                for r in 0..TILE {
                    // SAFETY: `tile_a` and `tile_b` were fully written above.
                    data[(c0 + c) * n + r0 + r] = unsafe { tile_a[c][r].assume_init() };
                    data[(r0 + c) * n + c0 + r] = unsafe { tile_b[c][r].assume_init() };
                }
            }

            c0 += TILE;
        }

        // Right remainder strip for rows r0..r0+TILE
        for r in r0..r0 + TILE {
            for c in c0..n {
                data.swap(r * n + c, c * n + r);
            }
        }

        r0 += TILE;
    }

    // Bottom-right remainder corner
    for r in r0..n {
        for c in (r + 1)..n {
            data.swap(r * n + c, c * n + r);
        }
    }
}

/// Cache-blocked 8x8 stack-buffered transpose from `rows x cols` (stride `src_stride`)
/// into `cols x rows` (stride `dst_stride`) without requiring `dst` to be pre-initialized.
#[cfg(test)]
pub(crate) fn transpose_strided_uninit<T: Copy>(
    src: &[T],
    src_stride: usize,
    dst: &mut [MaybeUninit<T>],
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    if rows == 0 || cols == 0 {
        return;
    }

    assert!(src.len() >= (rows - 1) * src_stride + cols);
    assert!(dst.len() >= (cols - 1) * dst_stride + rows);

    // SAFETY: bounds checked above and Rust aliasing guarantees non-overlapping `src` / `dst`.
    unsafe {
        transpose_strided_raw(
            src.as_ptr(),
            src_stride,
            dst.as_mut_ptr().cast::<T>(),
            dst_stride,
            rows,
            cols,
        );
    }
}

/// Cache-blocked 8x8 stack-buffered transpose from `rows x cols` (stride `src_stride`)
/// into initialized `cols x rows` (stride `dst_stride`).
pub(crate) fn transpose_strided_init<T: Copy>(
    src: &[T],
    src_stride: usize,
    dst: &mut [T],
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    if rows == 0 || cols == 0 {
        return;
    }

    assert!(src.len() >= (rows - 1) * src_stride + cols);
    assert!(dst.len() >= (cols - 1) * dst_stride + rows);

    // SAFETY: bounds checked above and Rust aliasing guarantees non-overlapping `src` / `dst`.
    unsafe {
        transpose_strided_raw(
            src.as_ptr(),
            src_stride,
            dst.as_mut_ptr(),
            dst_stride,
            rows,
            cols,
        );
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod neon_transpose {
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

    /// Cache-blocked 8x8 NEON transpose for `Complex<f64>` using 4x4 in-register sub-tiles.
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
                    swap_transpose_4x4_real_f64_tiles(
                        ptr.add(r0 * n + c0),
                        ptr.add(c0 * n + r0),
                        n,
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

    pub(super) fn transpose_square_in_place_real_f32(data: &mut [f32], n: usize) {
        assert_eq!(data.len(), n * n);
        let ptr = data.as_mut_ptr();

        unsafe {
            let mut r0 = 0usize;
            while r0 + 4 <= n {
                transpose_4x4_real_f32_tile(ptr.add(r0 * n + r0), n, ptr.add(r0 * n + r0), n);

                let mut c0 = r0 + 4;
                while c0 + 4 <= n {
                    swap_transpose_4x4_real_f32_tiles(
                        ptr.add(r0 * n + c0),
                        ptr.add(c0 * n + r0),
                        n,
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
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod avx2_transpose {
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
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod avx512_transpose {
    #![deny(unsafe_op_in_unsafe_fn)]

    use core::arch::x86_64::{
        __m512, __m512d, _mm_loadu_ps, _mm_movehl_ps, _mm_movelh_ps, _mm_sfence, _mm_storeu_ps,
        _mm_unpackhi_ps, _mm_unpacklo_ps, _mm256_castpd_ps, _mm256_castps_pd, _mm256_loadu_pd,
        _mm256_loadu_ps, _mm256_permute2f128_pd, _mm256_permute2f128_ps, _mm256_shuffle_ps,
        _mm256_storeu_pd, _mm256_storeu_ps, _mm256_unpackhi_pd, _mm256_unpackhi_ps,
        _mm256_unpacklo_pd, _mm256_unpacklo_ps, _mm512_loadu_pd, _mm512_loadu_ps, _mm512_storeu_pd,
        _mm512_storeu_ps, _mm512_stream_pd, _mm512_stream_ps,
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
    pub(super) unsafe fn transpose_square_in_place_complex_f64(
        data: &mut [Complex<f64>],
        n: usize,
    ) {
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
    pub(super) unsafe fn transpose_square_in_place_complex_f32(
        data: &mut [Complex<f32>],
        n: usize,
    ) {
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
                    swap_transpose_8x8_real_f64_tiles(
                        ptr.add(r0 * n + c0),
                        ptr.add(c0 * n + r0),
                        n,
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
                    swap_transpose_16x16_real_f32_tiles(
                        ptr.add(r0 * n + c0),
                        ptr.add(c0 * n + r0),
                        n,
                    );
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
}

/// Core cache-blocked transpose kernel specialized for `Complex<F>` (SIMD-accelerated on AArch64 and x86_64).
///
/// # Safety
/// - `src` must be valid to read for all `r * src_stride + c` (`r < rows`, `c < cols`).
/// - `dst` must be valid to write for all `c * dst_stride + r` (`c < cols`, `r < rows`).
/// - `src` and `dst` must not overlap.
unsafe fn transpose_complex_strided_raw<F: Float>(
    src: *const Complex<F>,
    src_stride: usize,
    dst: *mut Complex<F>,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if TypeId::of::<F>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `F == f64`; caller upholds pointer bounds and non-overlap.
            unsafe {
                neon_transpose::transpose_strided_complex_f64(
                    src.cast::<Complex<f64>>(),
                    src_stride,
                    dst.cast::<Complex<f64>>(),
                    dst_stride,
                    rows,
                    cols,
                );
            }
            return;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `F == f32`; caller upholds pointer bounds and non-overlap.
            unsafe {
                neon_transpose::transpose_strided_complex_f32(
                    src.cast::<Complex<f32>>(),
                    src_stride,
                    dst.cast::<Complex<f32>>(),
                    dst_stride,
                    rows,
                    cols,
                );
            }
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::kernels::simd::avx512f_available() {
        if TypeId::of::<F>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `F == f64` and `avx512f_available()` verified AVX-512F support.
            unsafe {
                avx512_transpose::transpose_strided_complex_f64(
                    src.cast::<Complex<f64>>(),
                    src_stride,
                    dst.cast::<Complex<f64>>(),
                    dst_stride,
                    rows,
                    cols,
                );
            }
            return;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `F == f32` and `avx512f_available()` verified AVX-512F support.
            unsafe {
                avx512_transpose::transpose_strided_complex_f32(
                    src.cast::<Complex<f32>>(),
                    src_stride,
                    dst.cast::<Complex<f32>>(),
                    dst_stride,
                    rows,
                    cols,
                );
            }
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if avx2_transpose::has_avx2() {
        if TypeId::of::<F>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `F == f64` and `has_avx2()` verified AVX2 support.
            unsafe {
                avx2_transpose::transpose_strided_complex_f64(
                    src.cast::<Complex<f64>>(),
                    src_stride,
                    dst.cast::<Complex<f64>>(),
                    dst_stride,
                    rows,
                    cols,
                );
            }
            return;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `F == f32` and `has_avx2()` verified AVX2 support.
            unsafe {
                avx2_transpose::transpose_strided_complex_f32(
                    src.cast::<Complex<f32>>(),
                    src_stride,
                    dst.cast::<Complex<f32>>(),
                    dst_stride,
                    rows,
                    cols,
                );
            }
            return;
        }
    }

    // SAFETY: caller upholds all raw transpose preconditions.
    unsafe { transpose_strided_raw(src, src_stride, dst, dst_stride, rows, cols) };
}

/// Core cache-blocked transpose kernel specialized for real scalars `F` (SIMD on AArch64 & x86_64).
///
/// # Safety
/// - `src` must be valid to read for all `r * src_stride + c` (`r < rows`, `c < cols`).
/// - `dst` must be valid to write for all `c * dst_stride + r` (`c < cols`, `r < rows`).
/// - `src` and `dst` must not overlap.
unsafe fn transpose_real_strided_raw<F: Float>(
    src: *const F,
    src_stride: usize,
    dst: *mut F,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if TypeId::of::<F>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `F == f64`; caller upholds pointer bounds and non-overlap.
            unsafe {
                neon_transpose::transpose_strided_real_f64(
                    src.cast::<f64>(),
                    src_stride,
                    dst.cast::<f64>(),
                    dst_stride,
                    rows,
                    cols,
                );
            }
            return;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `F == f32`; caller upholds pointer bounds and non-overlap.
            unsafe {
                neon_transpose::transpose_strided_real_f32(
                    src.cast::<f32>(),
                    src_stride,
                    dst.cast::<f32>(),
                    dst_stride,
                    rows,
                    cols,
                );
            }
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::kernels::simd::avx512f_available() {
        if TypeId::of::<F>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `F == f64` and `avx512f_available()` verified AVX-512F support.
            unsafe {
                avx512_transpose::transpose_strided_real_f64(
                    src.cast::<f64>(),
                    src_stride,
                    dst.cast::<f64>(),
                    dst_stride,
                    rows,
                    cols,
                );
            }
            return;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `F == f32` and `avx512f_available()` verified AVX-512F support.
            unsafe {
                avx512_transpose::transpose_strided_real_f32(
                    src.cast::<f32>(),
                    src_stride,
                    dst.cast::<f32>(),
                    dst_stride,
                    rows,
                    cols,
                );
            }
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if avx2_transpose::has_avx2() {
        if TypeId::of::<F>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `F == f64` and `has_avx2()` verified AVX2 support.
            unsafe {
                avx2_transpose::transpose_strided_real_f64(
                    src.cast::<f64>(),
                    src_stride,
                    dst.cast::<f64>(),
                    dst_stride,
                    rows,
                    cols,
                );
            }
            return;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `F == f32` and `has_avx2()` verified AVX2 support.
            unsafe {
                avx2_transpose::transpose_strided_real_f32(
                    src.cast::<f32>(),
                    src_stride,
                    dst.cast::<f32>(),
                    dst_stride,
                    rows,
                    cols,
                );
            }
            return;
        }
    }

    // SAFETY: caller upholds all raw transpose preconditions.
    unsafe { transpose_strided_raw(src, src_stride, dst, dst_stride, rows, cols) };
}

/// Type-dispatched SIMD/cache-blocked strided transpose over raw pointers.
///
/// Routes `Complex<f64>`, `Complex<f32>`, `f64`, and `f32` to the platform's SIMD transpose
/// microkernels (NEON on AArch64, AVX-512F/AVX2 on x86_64) and falls back to the portable
/// 8×8 cache-blocked kernel for other `Copy` types.
///
/// # Safety
/// - `src` must be valid to read for all `r * src_stride + c` (`r < rows`, `c < cols`).
/// - `dst` must be valid to write for all `c * dst_stride + r` (`c < cols`, `r < rows`).
/// - `src` and `dst` must not overlap.
pub unsafe fn transpose_strided_raw_dispatch<T: Copy + 'static>(
    src: *const T,
    src_stride: usize,
    dst: *mut T,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    if rows == 0 || cols == 0 {
        return;
    }

    if TypeId::of::<T>() == TypeId::of::<Complex<f64>>() {
        // SAFETY: `TypeId` proves `T == Complex<f64>`; caller upholds pointer bounds and non-overlap.
        unsafe {
            transpose_complex_strided_raw::<f64>(
                src.cast::<Complex<f64>>(),
                src_stride,
                dst.cast::<Complex<f64>>(),
                dst_stride,
                rows,
                cols,
            );
        }
        return;
    }

    if TypeId::of::<T>() == TypeId::of::<Complex<f32>>() {
        // SAFETY: `TypeId` proves `T == Complex<f32>`; caller upholds pointer bounds and non-overlap.
        unsafe {
            transpose_complex_strided_raw::<f32>(
                src.cast::<Complex<f32>>(),
                src_stride,
                dst.cast::<Complex<f32>>(),
                dst_stride,
                rows,
                cols,
            );
        }
        return;
    }

    if TypeId::of::<T>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `T == f64`; caller upholds pointer bounds and non-overlap.
        unsafe {
            transpose_real_strided_raw::<f64>(
                src.cast::<f64>(),
                src_stride,
                dst.cast::<f64>(),
                dst_stride,
                rows,
                cols,
            );
        }
        return;
    }

    if TypeId::of::<T>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `T == f32`; caller upholds pointer bounds and non-overlap.
        unsafe {
            transpose_real_strided_raw::<f32>(
                src.cast::<f32>(),
                src_stride,
                dst.cast::<f32>(),
                dst_stride,
                rows,
                cols,
            );
        }
        return;
    }

    // SAFETY: caller upholds all raw transpose preconditions.
    unsafe { transpose_strided_raw(src, src_stride, dst, dst_stride, rows, cols) };
}

/// Cache-blocked in-place transpose of a contiguous square `n x n` real matrix `F`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn transpose_real_square_in_place<F: Float>(data: &mut [F], n: usize) {
    debug_assert_eq!(data.len(), n * n);

    if n <= 1 {
        return;
    }

    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if TypeId::of::<F>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `F == f64`.
            let s = unsafe {
                core::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<f64>(), data.len())
            };
            neon_transpose::transpose_square_in_place_real_f64(s, n);
            return;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `F == f32`.
            let s = unsafe {
                core::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<f32>(), data.len())
            };
            neon_transpose::transpose_square_in_place_real_f32(s, n);
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::kernels::simd::avx512f_available() {
        if TypeId::of::<F>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `F == f64` and `avx512f_available()` verified AVX-512F.
            unsafe {
                let s =
                    core::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<f64>(), data.len());
                avx512_transpose::transpose_square_in_place_real_f64(s, n);
            }
            return;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `F == f32` and `avx512f_available()` verified AVX-512F.
            unsafe {
                let s =
                    core::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<f32>(), data.len());
                avx512_transpose::transpose_square_in_place_real_f32(s, n);
            }
            return;
        }
    }

    transpose_square_in_place(data, n);
}

/// Cache-blocked SIMD transpose of real scalars `F` from `rows x cols` into uninitialized `cols x rows`.
pub(crate) fn transpose_real_strided_uninit<F: Float>(
    src: &[F],
    src_stride: usize,
    dst: &mut [MaybeUninit<F>],
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    if rows == 0 || cols == 0 {
        return;
    }

    assert!(src.len() >= (rows - 1) * src_stride + cols);
    assert!(dst.len() >= (cols - 1) * dst_stride + rows);

    // SAFETY: bounds checked above and Rust aliasing guarantees non-overlapping `src` / `dst`.
    unsafe {
        transpose_real_strided_raw(
            src.as_ptr(),
            src_stride,
            dst.as_mut_ptr().cast::<F>(),
            dst_stride,
            rows,
            cols,
        );
    }
}

/// Cache-blocked SIMD transpose of initialized prefix `rows x cols` inside `&[MaybeUninit<F>]`
/// into initialized `dst`.
///
/// # Safety
/// Every element `src[r * src_stride + c]` for `r in 0..rows`, `c in 0..cols` must be initialized.
pub(crate) unsafe fn transpose_real_strided_from_uninit<F: Float>(
    src: &[MaybeUninit<F>],
    src_stride: usize,
    dst: &mut [F],
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    if rows == 0 || cols == 0 {
        return;
    }

    assert!(src.len() >= (rows - 1) * src_stride + cols);
    assert!(dst.len() >= (cols - 1) * dst_stride + rows);

    // SAFETY: caller guarantees `src[..rows, ..cols]` is initialized; bounds checked above.
    unsafe {
        transpose_real_strided_raw(
            src.as_ptr().cast::<F>(),
            src_stride,
            dst.as_mut_ptr(),
            dst_stride,
            rows,
            cols,
        );
    }
}

/// Cache-blocked SIMD transpose of initialized prefix `rows x cols` inside `&[MaybeUninit<F>]`
/// into `&mut [MaybeUninit<F>]`.
///
/// # Safety
/// Every element `src[r * src_stride + c]` for `r in 0..rows`, `c in 0..cols` must be initialized.
pub(crate) unsafe fn transpose_real_strided_uninit_to_uninit<F: Float>(
    src: &[MaybeUninit<F>],
    src_stride: usize,
    dst: &mut [MaybeUninit<F>],
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    if rows == 0 || cols == 0 {
        return;
    }

    assert!(src.len() >= (rows - 1) * src_stride + cols);
    assert!(dst.len() >= (cols - 1) * dst_stride + rows);

    // SAFETY: caller guarantees `src[..rows, ..cols]` is initialized; bounds checked above.
    unsafe {
        transpose_real_strided_raw(
            src.as_ptr().cast::<F>(),
            src_stride,
            dst.as_mut_ptr().cast::<F>(),
            dst_stride,
            rows,
            cols,
        );
    }
}

/// Cache-blocked in-place transpose of a contiguous square `n x n` `Complex<F>` matrix
/// (AVX-512F / NEON register-tiled where supported, scalar 8x8 fallback elsewhere).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn transpose_complex_square_in_place<F: Float>(data: &mut [Complex<F>], n: usize) {
    debug_assert_eq!(data.len(), n * n);

    if n <= 1 {
        return;
    }

    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if TypeId::of::<F>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `F == f64`.
            let s = unsafe {
                core::slice::from_raw_parts_mut(
                    data.as_mut_ptr().cast::<Complex<f64>>(),
                    data.len(),
                )
            };
            neon_transpose::transpose_square_in_place_complex_f64(s, n);
            return;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `F == f32`.
            let s = unsafe {
                core::slice::from_raw_parts_mut(
                    data.as_mut_ptr().cast::<Complex<f32>>(),
                    data.len(),
                )
            };
            neon_transpose::transpose_square_in_place_complex_f32(s, n);
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::kernels::simd::avx512f_available() {
        if TypeId::of::<F>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `F == f64` and `avx512f_available()` verified AVX-512F.
            unsafe {
                let s = core::slice::from_raw_parts_mut(
                    data.as_mut_ptr().cast::<Complex<f64>>(),
                    data.len(),
                );
                avx512_transpose::transpose_square_in_place_complex_f64(s, n);
            }
            return;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `F == f32` and `avx512f_available()` verified AVX-512F.
            unsafe {
                let s = core::slice::from_raw_parts_mut(
                    data.as_mut_ptr().cast::<Complex<f32>>(),
                    data.len(),
                );
                avx512_transpose::transpose_square_in_place_complex_f32(s, n);
            }
            return;
        }
    }

    transpose_square_in_place(data, n);
}

/// Cache-blocked transpose of `Complex<F>` from `rows x cols` (`src_stride`) into uninitialized
/// `cols x rows` (`dst_stride`), using NEON 4x4 register tiles on AArch64.
pub(crate) fn transpose_complex_strided_uninit<F: Float>(
    src: &[Complex<F>],
    src_stride: usize,
    dst: &mut [MaybeUninit<Complex<F>>],
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    if rows == 0 || cols == 0 {
        return;
    }

    assert!(src.len() >= (rows - 1) * src_stride + cols);
    assert!(dst.len() >= (cols - 1) * dst_stride + rows);

    // SAFETY: bounds checked above and Rust aliasing guarantees non-overlapping `src` / `dst`.
    unsafe {
        transpose_complex_strided_raw(
            src.as_ptr(),
            src_stride,
            dst.as_mut_ptr().cast::<Complex<F>>(),
            dst_stride,
            rows,
            cols,
        );
    }
}

/// Cache-blocked transpose of initialized prefix `rows x cols` inside `&[MaybeUninit<Complex<F>>]`
/// into initialized `dst`, using NEON 4x4 register tiles on AArch64.
///
/// # Safety
/// Every element `src[r * src_stride + c]` for `r in 0..rows`, `c in 0..cols` must be initialized.
pub(crate) unsafe fn transpose_complex_strided_from_uninit<F: Float>(
    src: &[MaybeUninit<Complex<F>>],
    src_stride: usize,
    dst: &mut [Complex<F>],
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    if rows == 0 || cols == 0 {
        return;
    }

    assert!(src.len() >= (rows - 1) * src_stride + cols);
    assert!(dst.len() >= (cols - 1) * dst_stride + rows);

    // SAFETY: caller guarantees `src[..rows, ..cols]` is initialized; bounds checked above.
    unsafe {
        transpose_complex_strided_raw(
            src.as_ptr().cast::<Complex<F>>(),
            src_stride,
            dst.as_mut_ptr(),
            dst_stride,
            rows,
            cols,
        );
    }
}

/// Store fence ordering all prior AVX-512F non-temporal streaming stores globally on x86_64.
#[inline]
pub(crate) fn streaming_store_fence() {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    avx512_transpose::sfence();
}

/// Streaming non-temporal variant of [`transpose_complex_strided_from_uninit`] for large
/// out-of-place output sweeps exceeding `L3 / 2`. Emits `_mm512_stream_pd`/`ps` on AVX-512F
/// CPUs for 64-byte-aligned rows (falling back to normal SIMD/scalar stores elsewhere).
/// Caller must call [`streaming_store_fence`] once after all streaming panels complete.
///
/// # Safety
/// Every element `src[r * src_stride + c]` for `r in 0..rows`, `c in 0..cols` must be initialized.
pub(crate) unsafe fn transpose_complex_strided_from_uninit_streaming<F: Float>(
    src: &[MaybeUninit<Complex<F>>],
    src_stride: usize,
    dst: &mut [Complex<F>],
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    if rows == 0 || cols == 0 {
        return;
    }

    assert!(src.len() >= (rows - 1) * src_stride + cols);
    assert!(dst.len() >= (cols - 1) * dst_stride + rows);

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::kernels::simd::avx512f_available() {
        if TypeId::of::<F>() == TypeId::of::<f64>() {
            // SAFETY: `TypeId` proves `F == f64`, `avx512f_available()` verified AVX-512F, bounds checked above.
            unsafe {
                avx512_transpose::transpose_strided_complex_f64_streaming(
                    src.as_ptr().cast::<Complex<f64>>(),
                    src_stride,
                    dst.as_mut_ptr().cast::<Complex<f64>>(),
                    dst_stride,
                    rows,
                    cols,
                );
            }
            return;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `F == f32`, `avx512f_available()` verified AVX-512F, bounds checked above.
            unsafe {
                avx512_transpose::transpose_strided_complex_f32_streaming(
                    src.as_ptr().cast::<Complex<f32>>(),
                    src_stride,
                    dst.as_mut_ptr().cast::<Complex<f32>>(),
                    dst_stride,
                    rows,
                    cols,
                );
            }
            return;
        }
    }

    // SAFETY: caller guarantees `src[..rows, ..cols]` is initialized; bounds checked above.
    unsafe {
        transpose_complex_strided_raw(
            src.as_ptr().cast::<Complex<F>>(),
            src_stride,
            dst.as_mut_ptr(),
            dst_stride,
            rows,
            cols,
        );
    }
}

/// Cache-blocked transpose of initialized prefix `rows x cols` inside `&[MaybeUninit<Complex<F>>]`
/// into `&mut [MaybeUninit<Complex<F>>]`, using NEON 4x4 register tiles on AArch64.
///
/// # Safety
/// Every element `src[r * src_stride + c]` for `r in 0..rows`, `c in 0..cols` must be initialized.
pub(crate) unsafe fn transpose_complex_strided_uninit_to_uninit<F: Float>(
    src: &[MaybeUninit<Complex<F>>],
    src_stride: usize,
    dst: &mut [MaybeUninit<Complex<F>>],
    dst_stride: usize,
    rows: usize,
    cols: usize,
) {
    if rows == 0 || cols == 0 {
        return;
    }

    assert!(src.len() >= (rows - 1) * src_stride + cols);
    assert!(dst.len() >= (cols - 1) * dst_stride + rows);

    // SAFETY: caller guarantees `src[..rows, ..cols]` is initialized; bounds checked above.
    unsafe {
        transpose_complex_strided_raw(
            src.as_ptr().cast::<Complex<F>>(),
            src_stride,
            dst.as_mut_ptr().cast::<Complex<F>>(),
            dst_stride,
            rows,
            cols,
        );
    }
}

/// Cache-blocked out-of-place transpose from `rows x cols` into `cols x rows`.
///
/// # Errors
///
/// Returns [`FftError::SizeOverflow`] if `rows * cols` overflows `usize`, or
/// [`FftError::LengthMismatch`] if `src.len() != rows * cols` or `dst.len() != rows * cols`.
pub fn transpose_tiled<T: Copy>(
    src: &[T],
    dst: &mut [T],
    rows: usize,
    cols: usize,
) -> Result<(), FftError> {
    let expected = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;

    if src.len() != expected {
        return Err(FftError::LengthMismatch {
            expected,
            actual: src.len(),
        });
    }

    if dst.len() != expected {
        return Err(FftError::LengthMismatch {
            expected,
            actual: dst.len(),
        });
    }

    if rows == 0 || cols == 0 {
        return Ok(());
    }

    transpose_strided_init(src, cols, dst, rows, rows, cols);
    Ok(())
}

/// Zen 5 L2-hot / DTLB-friendly panel width for 2D column-phase panel-fused FFTs:
/// pairs with conflict-free `r_block = 8` / `c_block = 8` AVX-512F transposes so each sweep keeps
/// the transposed panel comfortably inside Zen 5's 1 MiB L2 while amortizing DTLB misses across
/// 4 sequential cache lines per row (`16 x Complex<f64>` or `32 x Complex<f32>`).
#[inline]
const fn col_panel_width<F: Float>(rows: usize, cols: usize) -> usize {
    let target = if core::mem::size_of::<F>() == 4 {
        if rows <= 1_024 { 32 } else { 16 }
    } else if rows <= 2_048 {
        16
    } else {
        8
    };
    let clamped = if target < cols { target } else { cols };
    if clamped == 0 { 1 } else { clamped }
}

/// Execute an in-place 2D FFT on a contiguous row-major `rows x cols` slice with optional fused scaling.
#[allow(clippy::too_many_arguments)]
fn run_2d_row_major<F: Float>(
    rows: usize,
    cols: usize,
    row_plan: &FftPlan<F>,
    col_plan: &FftPlan<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    if rows == 1 {
        row_plan.process_scaled_unchecked(data, direction, scale, stack);
        return;
    }

    if cols == 1 {
        col_plan.process_scaled_unchecked(data, direction, scale, stack);
        return;
    }

    for row in data.chunks_exact_mut(cols) {
        row_plan.process_unchecked(row, direction, stack);
    }

    if crate::kernels::codelets::try_fft_cols_direct(
        data,
        rows,
        cols,
        col_plan.fixed_32_twiddles(),
        col_plan.fixed_64_twiddles(),
        direction == Direction::Inverse,
        scale,
    ) {
        return;
    }

    let trans_stride = padded_trans_stride(rows);
    let bw_max = col_panel_width::<F>(rows, cols);
    let (panel, rest) = stack.make_uninit::<Complex<F>>(bw_max * trans_stride);

    let mut c0 = 0usize;
    while c0 < cols {
        let bw = bw_max.min(cols - c0);
        transpose_complex_strided_uninit(
            &data[c0..],
            cols,
            &mut panel[..bw * trans_stride],
            trans_stride,
            rows,
            bw,
        );

        for dc in 0..bw {
            // SAFETY: transpose above initialized `panel[dc * trans_stride .. dc * trans_stride + rows]`.
            let col = unsafe {
                assume_init_slice_mut(&mut panel[dc * trans_stride..dc * trans_stride + rows])
            };
            col_plan.process_scaled_unchecked(col, direction, scale, rest);
        }

        // SAFETY: `panel[dc * trans_stride + r]` for `dc < bw, r < rows` is initialized.
        unsafe {
            transpose_complex_strided_from_uninit(
                &panel[..bw * trans_stride],
                trans_stride,
                &mut data[c0..],
                cols,
                bw,
                rows,
            );
        }

        c0 += bw;
    }
}

/// Precomputed 2D complex-to-complex FFT plan for any `rows >= 1, cols >= 1`.
///
/// Transforms are unnormalized; use [`Self::inverse_normalized_with_stack`]
/// (or [`Self::inverse_normalized_in_place`]) to scale by `1 / (rows * cols)`.
#[derive(Clone, Debug)]
pub struct FftPlan2D<F: Float> {
    rows: usize,
    cols: usize,
    row_plan: Arc<FftPlan<F>>,
    col_plan: Arc<FftPlan<F>>,
}

impl<F: Float> FftPlan2D<F> {
    /// Construct a 2D complex FFT plan for a `rows x cols` grid.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if either dimension is zero, or
    /// [`FftError::SizeOverflow`] if grid or padded scratch dimensions overflow `usize`.
    pub fn new(rows: usize, cols: usize) -> Result<Self, FftError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength);
        }

        let row_plan = Arc::new(FftPlan::new(cols)?);
        let col_plan = if rows == cols {
            Arc::clone(&row_plan)
        } else {
            Arc::new(FftPlan::new(rows)?)
        };

        Self::from_plans(row_plan, col_plan)
    }

    /// Construct a 2D complex FFT plan consulting a host-calibrated [`crate::FftWisdom`] table
    /// (works in `no_std + alloc`).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `rows == 0` or `cols == 0`, or
    /// [`FftError::SizeOverflow`] if dimensions overflow `usize`.
    pub fn with_wisdom(
        rows: usize,
        cols: usize,
        wisdom: &crate::FftWisdom,
    ) -> Result<Self, FftError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength);
        }

        let row_plan = Arc::new(FftPlan::with_wisdom(cols, wisdom)?);
        let col_plan = if rows == cols {
            Arc::clone(&row_plan)
        } else {
            Arc::new(FftPlan::with_wisdom(rows, wisdom)?)
        };

        Self::from_plans(row_plan, col_plan)
    }

    /// Construct a 2D complex FFT plan directly from pre-built 1D row (`cols`) and column (`rows`)
    /// plans, sharing their underlying twiddle allocations via `Arc`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if either subplan is empty, or [`FftError::SizeOverflow`]
    /// if grid or internal scratch dimensions overflow `usize`.
    pub fn from_plans(
        row_plan: Arc<FftPlan<F>>,
        col_plan: Arc<FftPlan<F>>,
    ) -> Result<Self, FftError> {
        let rows = col_plan.len();
        let cols = row_plan.len();
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength);
        }

        rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        cols.checked_mul(padded_trans_stride(rows))
            .ok_or(FftError::SizeOverflow)?;
        rows.checked_mul(padded_trans_stride(cols))
            .ok_or(FftError::SizeOverflow)?;

        Ok(Self {
            rows,
            cols,
            row_plan,
            col_plan,
        })
    }

    /// Dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Total element count `rows * cols`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Always `false` since valid plans have non-zero dimensions.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows == 0 || self.cols == 0
    }

    /// Borrow the 1D plan applied along each row (length `cols`).
    #[must_use]
    #[inline]
    pub fn row_plan(&self) -> &FftPlan<F> {
        &self.row_plan
    }

    /// Borrow the 1D plan applied along each column (length `rows`).
    #[must_use]
    #[inline]
    pub fn col_plan(&self) -> &FftPlan<F> {
        &self.col_plan
    }

    /// Scratch requirement for [`Self::process_with_stack`].
    #[must_use]
    #[inline]
    pub fn scratch_req(&self) -> StackReq {
        let trans_buf = if self.rows == 1
            || self.cols == 1
            || crate::kernels::codelets::supports_direct_cols::<F>(self.rows, self.cols)
        {
            StackReq::EMPTY
        } else {
            let stride = padded_trans_stride(self.rows);
            let bw = col_panel_width::<F>(self.rows, self.cols);
            StackReq::new::<Complex<F>>(bw * stride)
        };

        let inner = StackReq::any_of(&[self.row_plan.scratch_req(), self.col_plan.scratch_req()]);
        trans_buf.and(inner)
    }

    /// Scratch requirement for [`Self::process_view_with_stack`] on arbitrarily strided views.
    #[must_use]
    #[inline]
    pub fn view_scratch_req(&self) -> StackReq {
        let col_major_req = if self.rows == 1
            || self.cols == 1
            || crate::kernels::codelets::supports_direct_cols::<F>(self.cols, self.rows)
        {
            StackReq::EMPTY
        } else {
            let stride = padded_trans_stride(self.cols);
            let bw = col_panel_width::<F>(self.cols, self.rows);
            StackReq::new::<Complex<F>>(bw * stride)
        }
        .and(StackReq::any_of(&[
            self.row_plan.scratch_req(),
            self.col_plan.scratch_req(),
        ]));

        let strided_req =
            StackReq::new::<Complex<F>>(self.rows * self.cols).and(self.scratch_req());

        StackReq::any_of(&[col_major_req, strided_req])
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        let mut bytes = size_of::<Self>() + self.row_plan.estimated_bytes();
        if !Arc::ptr_eq(&self.row_plan, &self.col_plan) {
            bytes += self.col_plan.estimated_bytes();
        }

        bytes
    }

    /// Execute an in-place 2D transform on a contiguous row-major `rows x cols` slice.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn process_with_stack(
        &self,
        data: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_scaled_with_stack(data, direction, None, stack)
    }

    fn process_scaled_with_stack(
        &self,
        data: &mut [Complex<F>],
        direction: Direction,
        scale: Option<F>,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let total = self.rows * self.cols;
        if data.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: data.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        run_2d_row_major(
            self.rows,
            self.cols,
            &self.row_plan,
            &self.col_plan,
            data,
            direction,
            scale,
            stack,
        );

        Ok(())
    }

    /// Execute an in-place forward 2D transform on a row-major slice.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    #[inline]
    pub fn forward_with_stack(
        &self,
        data: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_with_stack(data, Direction::Forward, stack)
    }

    /// Execute an unnormalized in-place inverse 2D transform on a row-major slice.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    #[inline]
    pub fn inverse_with_stack(
        &self,
        data: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_with_stack(data, Direction::Inverse, stack)
    }

    /// Execute an in-place inverse 2D transform scaled by `1 / (rows * cols)`
    /// (fused into the L1-resident column pass).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn inverse_normalized_with_stack(
        &self,
        data: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let scale = F::from_f64(1.0 / ((self.rows * self.cols) as f64));
        self.process_scaled_with_stack(data, Direction::Inverse, Some(scale), stack)
    }

    /// Execute an in-place 2D transform over an arbitrary [`MatrixViewMut`].
    ///
    /// Both contiguous row-major and contiguous column-major views execute directly
    /// in place without extra packing copies; arbitrarily strided views pack into
    /// `stack` and write back.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ShapeMismatch`] if `view.shape() != self.shape()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy the required scratch
    /// (bounded by [`Self::view_scratch_req`]).
    pub fn process_view_with_stack(
        &self,
        mut view: MatrixViewMut<'_, Complex<F>>,
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if view.shape() != (self.rows, self.cols) {
            return Err(FftError::ShapeMismatch {
                expected: (self.rows, self.cols),
                actual: view.shape(),
            });
        }

        if let Some(slice) = view.as_row_major_slice_mut() {
            return self.process_with_stack(slice, direction, stack);
        }

        if let Some(slice) = view.as_col_major_slice_mut() {
            // A contiguous column-major (rows x cols) buffer is row-major (cols x rows).
            let req = if self.rows == 1
                || self.cols == 1
                || crate::kernels::codelets::supports_direct_cols::<F>(self.cols, self.rows)
            {
                StackReq::EMPTY
            } else {
                let stride = padded_trans_stride(self.cols);
                let bw = col_panel_width::<F>(self.cols, self.rows);
                StackReq::new::<Complex<F>>(bw * stride)
            }
            .and(StackReq::any_of(&[
                self.row_plan.scratch_req(),
                self.col_plan.scratch_req(),
            ]));

            check_stack(stack, req)?;

            run_2d_row_major(
                self.cols,
                self.rows,
                &self.col_plan,
                &self.row_plan,
                slice,
                direction,
                None,
                stack,
            );

            return Ok(());
        }

        check_stack(stack, self.view_scratch_req())?;

        let total = self.rows * self.cols;
        let (packed_uninit, rest) = stack.make_uninit::<Complex<F>>(total);

        for r in 0..self.rows {
            for c in 0..self.cols {
                packed_uninit[r * self.cols + c].write(view[(r, c)]);
            }
        }

        // SAFETY: all `total` elements were initialized above.
        let packed = unsafe { assume_init_slice_mut(packed_uninit) };
        self.process_with_stack(packed, direction, rest)?;

        for r in 0..self.rows {
            for c in 0..self.cols {
                view[(r, c)] = packed[r * self.cols + c];
            }
        }

        Ok(())
    }

    /// Execute an in-place 2D FFT in `direction` using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    #[inline]
    pub fn process_with(
        &self,
        data: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_with_stack(data, direction, workspace.stack_for(self.scratch_req()))
    }

    /// Execute an in-place forward 2D FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    #[inline]
    pub fn forward_with(
        &self,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.forward_with_stack(data, workspace.stack_for(self.scratch_req()))
    }

    /// Execute an unnormalized in-place inverse 2D FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    #[inline]
    pub fn inverse_with(
        &self,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_with_stack(data, workspace.stack_for(self.scratch_req()))
    }

    /// Execute a normalized (`1 / (rows * cols)`) in-place inverse 2D FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    #[inline]
    pub fn inverse_normalized_with(
        &self,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_normalized_with_stack(data, workspace.stack_for(self.scratch_req()))
    }

    /// Convenience allocating in-place 2D FFT in `direction` on a row-major slice.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn process_in_place(
        &self,
        data: &mut [Complex<F>],
        direction: Direction,
    ) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_with_stack(data, direction, MemStack::new(&mut mem))
    }

    /// Convenience allocating in-place forward 2D FFT on a row-major slice.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn forward_in_place(&self, data: &mut [Complex<F>]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.forward_with_stack(data, MemStack::new(&mut mem))
    }

    /// Convenience allocating unnormalized in-place inverse 2D FFT on a row-major slice.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn inverse_in_place(&self, data: &mut [Complex<F>]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.inverse_with_stack(data, MemStack::new(&mut mem))
    }

    /// Convenience allocating `1 / (rows * cols)`-scaled in-place inverse 2D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn inverse_normalized_in_place(&self, data: &mut [Complex<F>]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.inverse_normalized_with_stack(data, MemStack::new(&mut mem))
    }

    /// Convenience allocating forward 2D FFT returning a new row-major `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
        let total = self.len();
        if input.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: input.len(),
            });
        }

        let mut out = input.to_vec();
        self.forward_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience allocating unnormalized inverse 2D FFT returning a new row-major `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn inverse(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
        let total = self.len();
        if input.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: input.len(),
            });
        }

        let mut out = input.to_vec();
        self.inverse_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience allocating `1 / (rows * cols)`-scaled inverse 2D FFT returning a new row-major `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn inverse_normalized(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
        let total = self.len();
        if input.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: input.len(),
            });
        }

        let mut out = input.to_vec();
        self.inverse_normalized_in_place(&mut out)?;
        Ok(out)
    }
}

/// Precomputed 2D real-to-complex FFT plan for `rows x cols` real data.
///
/// Transforms row-major `rows x cols` real input into row-major
/// `rows x (cols / 2 + 1)` Hermitian-packed complex bins (applying 1D `RFFT`
/// along rows followed by 1D complex `FFT` along columns).
#[derive(Clone, Debug)]
pub struct RfftPlan2D<F: Float> {
    rows: usize,
    cols: usize,
    row_plan: Arc<RfftPlan<F>>,
    col_plan: Arc<FftPlan<F>>,
}

impl<F: Float> RfftPlan2D<F> {
    /// Construct a 2D real FFT plan for `rows >= 1, cols >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `rows == 0` or `cols == 0`, or
    /// [`FftError::SizeOverflow`] if grid, spectrum, or internal scratch dimensions overflow `usize`.
    pub fn new(rows: usize, cols: usize) -> Result<Self, FftError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength);
        }

        let row_plan = Arc::new(RfftPlan::new(cols)?);
        let col_plan = Arc::new(FftPlan::new(rows)?);

        Self::from_plans(row_plan, col_plan)
    }

    /// Construct a 2D real FFT plan consulting a host-calibrated [`crate::FftWisdom`] table
    /// (works in `no_std + alloc`).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `rows == 0` or `cols == 0`, or
    /// [`FftError::SizeOverflow`] if dimensions overflow `usize`.
    pub fn with_wisdom(
        rows: usize,
        cols: usize,
        wisdom: &crate::FftWisdom,
    ) -> Result<Self, FftError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength);
        }

        let row_plan = Arc::new(RfftPlan::with_wisdom(cols, wisdom)?);
        let col_plan = Arc::new(FftPlan::with_wisdom(rows, wisdom)?);

        Self::from_plans(row_plan, col_plan)
    }

    /// Construct a 2D real FFT plan directly from pre-built 1D row ([`RfftPlan`]) and column
    /// ([`FftPlan`]) subplans, sharing their twiddle allocations via `Arc`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if either subplan is empty, or [`FftError::SizeOverflow`]
    /// if grid, spectrum, or internal scratch dimensions overflow `usize`.
    pub fn from_plans(
        row_plan: Arc<RfftPlan<F>>,
        col_plan: Arc<FftPlan<F>>,
    ) -> Result<Self, FftError> {
        let rows = col_plan.len();
        let cols = row_plan.len();
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength);
        }

        rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let spec_cols = row_plan.spectrum_len();
        rows.checked_mul(spec_cols).ok_or(FftError::SizeOverflow)?;
        spec_cols
            .checked_mul(padded_trans_stride(rows))
            .ok_or(FftError::SizeOverflow)?;

        Ok(Self {
            rows,
            cols,
            row_plan,
            col_plan,
        })
    }

    /// Spatial real dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Total real element count `rows * cols`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows == 0 || self.cols == 0
    }

    /// Complex spectrum dimensions `(rows, cols / 2 + 1)`.
    #[must_use]
    #[inline]
    pub fn spectrum_shape(&self) -> (usize, usize) {
        (self.rows, self.row_plan.spectrum_len())
    }

    /// Total complex half-spectrum element count `rows * (cols / 2 + 1)`.
    #[must_use]
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.rows * self.row_plan.spectrum_len()
    }

    /// Borrow the 1D real plan applied along each row.
    #[must_use]
    #[inline]
    pub fn row_plan(&self) -> &RfftPlan<F> {
        &self.row_plan
    }

    /// Borrow the 1D complex plan applied along each spectrum column.
    #[must_use]
    #[inline]
    pub fn col_plan(&self) -> &FftPlan<F> {
        &self.col_plan
    }

    /// Scratch requirement for [`Self::forward_with_stack`].
    #[must_use]
    #[inline]
    pub fn forward_scratch_req(&self) -> StackReq {
        let spec_cols = self.row_plan.spectrum_len();
        let trans = if self.rows == 1
            || crate::kernels::codelets::supports_direct_cols::<F>(self.rows, spec_cols)
        {
            StackReq::EMPTY
        } else {
            let stride = padded_trans_stride(self.rows);
            let bw = col_panel_width::<F>(self.rows, spec_cols);
            StackReq::new::<Complex<F>>(bw * stride)
        };

        let inner = StackReq::any_of(&[
            self.row_plan.forward_scratch_req(),
            self.col_plan.scratch_req(),
        ]);

        trans.and(inner)
    }

    /// Scratch requirement for [`Self::inverse_with_stack`] and [`Self::inverse_normalized_with_stack`].
    #[must_use]
    #[inline]
    pub fn inverse_scratch_req(&self) -> StackReq {
        let spec_cols = self.row_plan.spectrum_len();
        let work = StackReq::new::<Complex<F>>(self.rows * spec_cols);
        let trans = if self.rows == 1
            || crate::kernels::codelets::supports_direct_cols::<F>(self.rows, spec_cols)
        {
            StackReq::EMPTY
        } else {
            let stride = padded_trans_stride(self.rows);
            let bw = col_panel_width::<F>(self.rows, spec_cols);
            StackReq::new::<Complex<F>>(bw * stride)
        };

        let inner = StackReq::any_of(&[
            self.row_plan.inverse_scratch_req(),
            self.col_plan.scratch_req(),
        ]);

        work.and(trans).and(inner)
    }

    /// Forward 2D real-to-complex FFT: `rows * cols` real -> `rows * (cols/2 + 1)` complex.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or `output.len()`
    /// does not match `self.spectrum_shape()`, or [`FftError::ScratchTooSmall`] if `stack`
    /// cannot satisfy [`Self::forward_scratch_req`].
    pub fn forward_with_stack(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let real_len = self.rows * self.cols;
        let spec_cols = self.row_plan.spectrum_len();
        let spec_len = self.rows * spec_cols;

        if input.len() != real_len {
            return Err(FftError::LengthMismatch {
                expected: real_len,
                actual: input.len(),
            });
        }

        if output.len() != spec_len {
            return Err(FftError::LengthMismatch {
                expected: spec_len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.forward_scratch_req())?;

        if self.rows == 1 {
            return self.row_plan.forward_with_stack(input, output, stack);
        }

        for (row_in, row_out) in input
            .chunks_exact(self.cols)
            .zip(output.chunks_exact_mut(spec_cols))
        {
            self.row_plan.forward_with_stack(row_in, row_out, stack)?;
        }

        if crate::kernels::codelets::try_fft_cols_direct(
            output,
            self.rows,
            spec_cols,
            self.col_plan.fixed_32_twiddles(),
            self.col_plan.fixed_64_twiddles(),
            false,
            None,
        ) {
            return Ok(());
        }

        let trans_stride = padded_trans_stride(self.rows);
        let bw_max = col_panel_width::<F>(self.rows, spec_cols);
        let (panel, rest) = stack.make_uninit::<Complex<F>>(bw_max * trans_stride);

        let mut c0 = 0usize;
        while c0 < spec_cols {
            let bw = bw_max.min(spec_cols - c0);

            transpose_complex_strided_uninit(
                &output[c0..],
                spec_cols,
                &mut panel[..bw * trans_stride],
                trans_stride,
                self.rows,
                bw,
            );

            for dc in 0..bw {
                // SAFETY: `transpose_complex_strided_uninit` initialized `panel[dc * trans_stride .. + self.rows]`.
                let col = unsafe {
                    assume_init_slice_mut(
                        &mut panel[dc * trans_stride..dc * trans_stride + self.rows],
                    )
                };
                self.col_plan
                    .process_unchecked(col, Direction::Forward, rest);
            }

            // SAFETY: `panel[dc * trans_stride + r]` for `dc < bw, r < self.rows` is initialized.
            unsafe {
                transpose_complex_strided_from_uninit(
                    &panel[..bw * trans_stride],
                    trans_stride,
                    &mut output[c0..],
                    spec_cols,
                    bw,
                    self.rows,
                );
            }

            c0 += bw;
        }

        Ok(())
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>() + self.row_plan.estimated_bytes() + self.col_plan.estimated_bytes()
    }

    /// Unnormalized inverse 2D complex-to-real FFT: `rows * (cols/2 + 1)` complex -> `rows * cols` real.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len()` does not match
    /// `self.spectrum_shape()` or `output.len() != self.len()`, or [`FftError::ScratchTooSmall`]
    /// if `stack` cannot satisfy [`Self::inverse_scratch_req`].
    pub fn inverse_with_stack(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.inverse_scaled_with_stack(spectrum, output, None, stack)
    }

    /// Normalized (`1 / (rows * cols)`) inverse 2D complex-to-real FFT
    /// (fuses scaling into the L1-resident column pass).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len()` does not match
    /// `self.spectrum_shape()` or `output.len() != self.len()`, or [`FftError::ScratchTooSmall`]
    /// if `stack` cannot satisfy [`Self::inverse_scratch_req`].
    pub fn inverse_normalized_with_stack(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let scale = F::from_f64(1.0 / ((self.rows * self.cols) as f64));
        self.inverse_scaled_with_stack(spectrum, output, Some(scale), stack)
    }

    fn inverse_scaled_with_stack(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        scale: Option<F>,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let real_len = self.rows * self.cols;
        let spec_cols = self.row_plan.spectrum_len();
        let spec_len = self.rows * spec_cols;

        if spectrum.len() != spec_len {
            return Err(FftError::LengthMismatch {
                expected: spec_len,
                actual: spectrum.len(),
            });
        }

        if output.len() != real_len {
            return Err(FftError::LengthMismatch {
                expected: real_len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.inverse_scratch_req())?;

        if self.rows == 1 {
            return match scale {
                Some(_) => self
                    .row_plan
                    .inverse_normalized_with_stack(spectrum, output, stack),
                None => self.row_plan.inverse_with_stack(spectrum, output, stack),
            };
        }

        let (work_uninit, rest) = stack.make_uninit::<Complex<F>>(spec_len);

        if crate::kernels::codelets::supports_direct_cols::<F>(self.rows, spec_cols) {
            for (dst, &src) in work_uninit.iter_mut().zip(spectrum.iter()) {
                dst.write(src);
            }

            // SAFETY: every slot `0..spec_len` of `work_uninit` was initialized above.
            let work = unsafe { crate::kernels::assume_init_slice_mut(work_uninit) };
            let used = crate::kernels::codelets::try_fft_cols_direct(
                work,
                self.rows,
                spec_cols,
                self.col_plan.fixed_32_twiddles(),
                self.col_plan.fixed_64_twiddles(),
                true,
                scale,
            );
            debug_assert!(used);

            for (row_in, row_out) in work
                .chunks_exact(spec_cols)
                .zip(output.chunks_exact_mut(self.cols))
            {
                self.row_plan.inverse_with_stack(row_in, row_out, rest)?;
            }

            return Ok(());
        }

        let trans_stride = padded_trans_stride(self.rows);
        let bw_max = col_panel_width::<F>(self.rows, spec_cols);
        let (panel, rest) = rest.make_uninit::<Complex<F>>(bw_max * trans_stride);

        let mut c0 = 0usize;
        while c0 < spec_cols {
            let bw = bw_max.min(spec_cols - c0);

            transpose_complex_strided_uninit(
                &spectrum[c0..],
                spec_cols,
                &mut panel[..bw * trans_stride],
                trans_stride,
                self.rows,
                bw,
            );

            for dc in 0..bw {
                // SAFETY: `transpose_complex_strided_uninit` initialized `panel[dc * trans_stride .. + self.rows]`.
                let col = unsafe {
                    assume_init_slice_mut(
                        &mut panel[dc * trans_stride..dc * trans_stride + self.rows],
                    )
                };
                self.col_plan
                    .process_scaled_unchecked(col, Direction::Inverse, scale, rest);
            }

            // SAFETY: `panel[dc * trans_stride + r]` for `dc < bw, r < self.rows` is initialized.
            unsafe {
                transpose_complex_strided_uninit_to_uninit(
                    &panel[..bw * trans_stride],
                    trans_stride,
                    &mut work_uninit[c0..],
                    spec_cols,
                    bw,
                    self.rows,
                );
            }

            c0 += bw;
        }

        // SAFETY: every slot `0..spec_len` of `work_uninit` was initialized across all column panels.
        let work = unsafe { crate::kernels::assume_init_slice_mut(work_uninit) };

        for (row_in, row_out) in work
            .chunks_exact(spec_cols)
            .zip(output.chunks_exact_mut(self.cols))
        {
            self.row_plan.inverse_with_stack(row_in, row_out, rest)?;
        }

        Ok(())
    }

    /// Forward 2D real-to-complex FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or `output.len()`
    /// does not match `self.spectrum_shape()`.
    #[inline]
    pub fn forward_with(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.forward_with_stack(
            input,
            output,
            workspace.stack_for(self.forward_scratch_req()),
        )
    }

    /// Unnormalized inverse 2D complex-to-real FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len()` does not match
    /// `self.spectrum_shape()` or `output.len() != self.len()`.
    #[inline]
    pub fn inverse_with(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_with_stack(
            spectrum,
            output,
            workspace.stack_for(self.inverse_scratch_req()),
        )
    }

    /// Normalized (`1 / (rows * cols)`) inverse 2D complex-to-real FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len()` does not match
    /// `self.spectrum_shape()` or `output.len() != self.len()`.
    #[inline]
    pub fn inverse_normalized_with(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_normalized_with_stack(
            spectrum,
            output,
            workspace.stack_for(self.inverse_scratch_req()),
        )
    }

    /// Scratch requirement for [`Self::forward_view_with_stack`] on arbitrarily strided views.
    #[must_use]
    #[inline]
    pub fn forward_view_scratch_req(&self) -> StackReq {
        let (_, sc) = self.spectrum_shape();
        StackReq::new::<F>(self.rows * self.cols)
            .and(StackReq::new::<Complex<F>>(self.rows * sc))
            .and(self.forward_scratch_req())
    }

    /// Scratch requirement for [`Self::inverse_view_with_stack`] on arbitrarily strided views.
    #[must_use]
    #[inline]
    pub fn inverse_view_scratch_req(&self) -> StackReq {
        let (_, sc) = self.spectrum_shape();
        StackReq::new::<Complex<F>>(self.rows * sc)
            .and(StackReq::new::<F>(self.rows * self.cols))
            .and(self.inverse_scratch_req())
    }

    /// Forward 2D real-to-complex FFT over arbitrary [`MatrixView`] / [`MatrixViewMut`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ShapeMismatch`] if `input.shape() != self.shape()` or
    /// `output.shape() != self.spectrum_shape()`, or [`FftError::ScratchTooSmall`] if `stack`
    /// cannot satisfy the required scratch (bounded by [`Self::forward_view_scratch_req`]).
    pub fn forward_view_with_stack(
        &self,
        input: MatrixView<'_, F>,
        mut output: MatrixViewMut<'_, Complex<F>>,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if input.shape() != (self.rows, self.cols) {
            return Err(FftError::ShapeMismatch {
                expected: (self.rows, self.cols),
                actual: input.shape(),
            });
        }

        let spec_shape = self.spectrum_shape();
        if output.shape() != spec_shape {
            return Err(FftError::ShapeMismatch {
                expected: spec_shape,
                actual: output.shape(),
            });
        }

        if let (Some(in_s), Some(out_s)) =
            (input.as_row_major_slice(), output.as_row_major_slice_mut())
        {
            return self.forward_with_stack(in_s, out_s, stack);
        }

        check_stack(stack, self.forward_view_scratch_req())?;

        let real_len = self.rows * self.cols;
        let spec_cols = spec_shape.1;
        let spec_len = self.rows * spec_cols;
        let (in_uninit, rest) = stack.make_uninit::<F>(real_len);

        for r in 0..self.rows {
            for c in 0..self.cols {
                in_uninit[r * self.cols + c].write(input[(r, c)]);
            }
        }

        // SAFETY: all `real_len` elements initialized above.
        let in_packed = unsafe { assume_init_slice_mut(in_uninit) };
        let (mut out_packed, rest) = rest.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
        self.forward_with_stack(in_packed, &mut out_packed, rest)?;

        for r in 0..self.rows {
            for c in 0..spec_cols {
                output[(r, c)] = out_packed[r * spec_cols + c];
            }
        }

        Ok(())
    }

    /// Inverse 2D complex-to-real FFT over arbitrary [`MatrixView`] / [`MatrixViewMut`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ShapeMismatch`] if `spectrum.shape() != self.spectrum_shape()` or
    /// `output.shape() != self.shape()`, or [`FftError::ScratchTooSmall`] if `stack` cannot
    /// satisfy the required scratch (bounded by [`Self::inverse_view_scratch_req`]).
    pub fn inverse_view_with_stack(
        &self,
        spectrum: MatrixView<'_, Complex<F>>,
        mut output: MatrixViewMut<'_, F>,
        norm: Normalization,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let spec_shape = self.spectrum_shape();
        if spectrum.shape() != spec_shape {
            return Err(FftError::ShapeMismatch {
                expected: spec_shape,
                actual: spectrum.shape(),
            });
        }

        if output.shape() != (self.rows, self.cols) {
            return Err(FftError::ShapeMismatch {
                expected: (self.rows, self.cols),
                actual: output.shape(),
            });
        }

        if let (Some(spec_s), Some(out_s)) = (
            spectrum.as_row_major_slice(),
            output.as_row_major_slice_mut(),
        ) {
            return match norm {
                Normalization::Unnormalized => self.inverse_with_stack(spec_s, out_s, stack),
                Normalization::Normalized => {
                    self.inverse_normalized_with_stack(spec_s, out_s, stack)
                }
                Normalization::Ortho => {
                    self.inverse_with_stack(spec_s, out_s, stack)?;
                    if let Some(s) = norm.scale_factor(Direction::Inverse, self.len()) {
                        let sf = F::from_f64(s);
                        for v in out_s.iter_mut() {
                            *v *= sf;
                        }
                    }
                    Ok(())
                }
            };
        }

        check_stack(stack, self.inverse_view_scratch_req())?;

        let spec_cols = spec_shape.1;
        let spec_len = self.rows * spec_cols;
        let real_len = self.rows * self.cols;
        let (spec_uninit, rest) = stack.make_uninit::<Complex<F>>(spec_len);

        for r in 0..self.rows {
            for c in 0..spec_cols {
                spec_uninit[r * spec_cols + c].write(spectrum[(r, c)]);
            }
        }

        // SAFETY: all `spec_len` elements initialized above.
        let spec_packed = unsafe { assume_init_slice_mut(spec_uninit) };
        let (mut out_packed, rest) = rest.make_with(real_len, |_| F::ZERO);

        match norm {
            Normalization::Unnormalized => {
                self.inverse_with_stack(spec_packed, &mut out_packed, rest)?;
            }
            Normalization::Normalized => {
                self.inverse_normalized_with_stack(spec_packed, &mut out_packed, rest)?;
            }
            Normalization::Ortho => {
                self.inverse_with_stack(spec_packed, &mut out_packed, rest)?;
                if let Some(s) = norm.scale_factor(Direction::Inverse, real_len) {
                    let sf = F::from_f64(s);
                    for v in out_packed.iter_mut() {
                        *v *= sf;
                    }
                }
            }
        }

        for r in 0..self.rows {
            for c in 0..self.cols {
                output[(r, c)] = out_packed[r * self.cols + c];
            }
        }

        Ok(())
    }

    /// Convenience allocating forward 2D RFFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward(&self, input: &[F]) -> Result<Vec<Complex<F>>, FftError> {
        if input.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: input.len(),
            });
        }

        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.spectrum_len()];
        let mut mem = alloc_scratch_buffer(self.forward_scratch_req());
        self.forward_with_stack(input, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }

    /// Convenience allocating unnormalized inverse 2D RFFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len()` does not match
    /// `self.spectrum_shape()`.
    pub fn inverse(&self, spectrum: &[Complex<F>]) -> Result<Vec<F>, FftError> {
        if spectrum.len() != self.spectrum_len() {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len(),
                actual: spectrum.len(),
            });
        }

        let mut out = vec![F::ZERO; self.rows * self.cols];
        let mut mem = alloc_scratch_buffer(self.inverse_scratch_req());
        self.inverse_with_stack(spectrum, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }

    /// Convenience allocating normalized inverse 2D RFFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len()` does not match
    /// `self.spectrum_shape()`.
    pub fn inverse_normalized(&self, spectrum: &[Complex<F>]) -> Result<Vec<F>, FftError> {
        if spectrum.len() != self.spectrum_len() {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len(),
                actual: spectrum.len(),
            });
        }

        let mut out = vec![F::ZERO; self.rows * self.cols];
        let mut mem = alloc_scratch_buffer(self.inverse_scratch_req());
        self.inverse_normalized_with_stack(spectrum, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_matrix<F: Float>(rows: usize, stride: usize) -> Vec<Complex<F>> {
        (0..rows * stride)
            .map(|i| {
                let t = (i as f64) + 1.0;
                Complex::new(F::from_f64((t * 0.37).sin()), F::from_f64((t * 0.71).cos()))
            })
            .collect()
    }

    #[test]
    fn complex_strided_transpose_matches_scalar_bit_for_bit() {
        let shapes = [
            (1usize, 1usize, 1usize, 1usize),
            (3, 5, 5, 3),
            (4, 4, 4, 4),
            (5, 7, 9, 8),
            (8, 8, 8, 8),
            (9, 13, 15, 11),
            (12, 16, 16, 16),
            (17, 23, 25, 19),
            (32, 32, 32, 40),
            (64, 65, 65, 72),
        ];

        for &(rows, cols, src_stride, dst_stride) in &shapes {
            let src64 = sample_matrix::<f64>(rows, src_stride);
            let mut ref64 = vec![MaybeUninit::uninit(); cols * dst_stride];
            let mut got64 = vec![MaybeUninit::uninit(); cols * dst_stride];

            transpose_strided_uninit(&src64, src_stride, &mut ref64, dst_stride, rows, cols);
            transpose_complex_strided_uninit(
                &src64, src_stride, &mut got64, dst_stride, rows, cols,
            );

            for c in 0..cols {
                for r in 0..rows {
                    let a = unsafe { ref64[c * dst_stride + r].assume_init() };
                    let b = unsafe { got64[c * dst_stride + r].assume_init() };
                    assert_eq!(
                        (a.re.to_bits(), a.im.to_bits()),
                        (b.re.to_bits(), b.im.to_bits()),
                        "f64 strided ({rows}x{cols}) at ({c},{r})"
                    );
                }
            }

            let src32 = sample_matrix::<f32>(rows, src_stride);
            let mut ref32 = vec![MaybeUninit::uninit(); cols * dst_stride];
            let mut got32 = vec![MaybeUninit::uninit(); cols * dst_stride];

            transpose_strided_uninit(&src32, src_stride, &mut ref32, dst_stride, rows, cols);
            transpose_complex_strided_uninit(
                &src32, src_stride, &mut got32, dst_stride, rows, cols,
            );

            for c in 0..cols {
                for r in 0..rows {
                    let a = unsafe { ref32[c * dst_stride + r].assume_init() };
                    let b = unsafe { got32[c * dst_stride + r].assume_init() };
                    assert_eq!(
                        (a.re.to_bits(), a.im.to_bits()),
                        (b.re.to_bits(), b.im.to_bits()),
                        "f32 strided ({rows}x{cols}) at ({c},{r})"
                    );
                }
            }
        }
    }

    #[test]
    fn complex_square_in_place_transpose_matches_scalar_bit_for_bit() {
        for &n in &[
            1usize, 2, 3, 4, 5, 7, 8, 9, 11, 12, 15, 16, 17, 20, 23, 32, 64, 65,
        ] {
            let orig64 = sample_matrix::<f64>(n, n);
            let mut ref64 = orig64.clone();
            let mut got64 = orig64;

            transpose_square_in_place(&mut ref64, n);
            transpose_complex_square_in_place(&mut got64, n);

            for (i, (a, b)) in ref64.iter().zip(got64.iter()).enumerate() {
                assert_eq!(
                    (a.re.to_bits(), a.im.to_bits()),
                    (b.re.to_bits(), b.im.to_bits()),
                    "f64 square n={n} i={i}"
                );
            }

            let orig32 = sample_matrix::<f32>(n, n);
            let mut ref32 = orig32.clone();
            let mut got32 = orig32;

            transpose_square_in_place(&mut ref32, n);
            transpose_complex_square_in_place(&mut got32, n);

            for (i, (a, b)) in ref32.iter().zip(got32.iter()).enumerate() {
                assert_eq!(
                    (a.re.to_bits(), a.im.to_bits()),
                    (b.re.to_bits(), b.im.to_bits()),
                    "f32 square n={n} i={i}"
                );
            }
        }
    }

    #[test]
    fn real_plane_transposes_match_scalar_bit_for_bit() {
        for &(rows, cols, src_pad, dst_pad) in &[
            (1usize, 1usize, 0usize, 0usize),
            (4, 4, 0, 0),
            (7, 9, 3, 2),
            (16, 16, 0, 8),
            (31, 19, 5, 4),
            (64, 64, 0, 8),
        ] {
            let src_stride = cols + src_pad;
            let dst_stride = rows + dst_pad;

            let src64: Vec<f64> = (0..rows * src_stride)
                .map(|i| ((i as f64) * 0.37).sin())
                .collect();
            let mut ref64 = vec![MaybeUninit::uninit(); cols * dst_stride];
            let mut got64 = vec![MaybeUninit::uninit(); cols * dst_stride];

            transpose_strided_uninit(&src64, src_stride, &mut ref64, dst_stride, rows, cols);
            transpose_real_strided_uninit(&src64, src_stride, &mut got64, dst_stride, rows, cols);

            for c in 0..cols {
                for r in 0..rows {
                    let a = unsafe { ref64[c * dst_stride + r].assume_init() };
                    let b = unsafe { got64[c * dst_stride + r].assume_init() };
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }

            let src32: Vec<f32> = src64.iter().map(|&v| v as f32).collect();
            let mut ref32 = vec![MaybeUninit::uninit(); cols * dst_stride];
            let mut got32 = vec![MaybeUninit::uninit(); cols * dst_stride];

            transpose_strided_uninit(&src32, src_stride, &mut ref32, dst_stride, rows, cols);
            transpose_real_strided_uninit(&src32, src_stride, &mut got32, dst_stride, rows, cols);

            for c in 0..cols {
                for r in 0..rows {
                    let a = unsafe { ref32[c * dst_stride + r].assume_init() };
                    let b = unsafe { got32[c * dst_stride + r].assume_init() };
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }

        for &n in &[1usize, 3, 4, 7, 8, 12, 17, 32, 64] {
            let orig64: Vec<f64> = (0..n * n).map(|i| ((i as f64) * 0.23).cos()).collect();
            let mut ref64 = orig64.clone();
            let mut got64 = orig64;
            transpose_square_in_place(&mut ref64, n);
            transpose_real_square_in_place(&mut got64, n);
            for (a, b) in ref64.iter().zip(got64.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }

            let orig32: Vec<f32> = ref64.iter().map(|&v| v as f32).collect();
            let mut ref32 = orig32.clone();
            let mut got32 = orig32;
            transpose_square_in_place(&mut ref32, n);
            transpose_real_square_in_place(&mut got32, n);
            for (a, b) in ref32.iter().zip(got32.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
}
