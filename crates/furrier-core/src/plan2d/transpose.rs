use core::any::TypeId;
use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

use crate::FftError;

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
use super::neon_transpose;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use super::{avx2_transpose, avx512_transpose};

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
            #[cfg(feature = "std")]
            // SAFETY: `TypeId` proves `F == f64`; caller upholds pointer bounds and non-overlap.
            if unsafe {
                crate::kernels::sme2::try_transpose_complex_f64(
                    src.cast::<Complex<f64>>(),
                    src_stride,
                    dst.cast::<Complex<f64>>(),
                    dst_stride,
                    rows,
                    cols,
                )
            } {
                return;
            }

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
            #[cfg(feature = "std")]
            // SAFETY: `TypeId` proves `F == f32`; caller upholds pointer bounds and non-overlap.
            if unsafe {
                crate::kernels::sme2::try_transpose_complex_f32(
                    src.cast::<Complex<f32>>(),
                    src_stride,
                    dst.cast::<Complex<f32>>(),
                    dst_stride,
                    rows,
                    cols,
                )
            } {
                return;
            }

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
            #[cfg(feature = "std")]
            // SAFETY: `TypeId` proves `F == f64`; caller upholds pointer bounds and non-overlap.
            if unsafe {
                crate::kernels::sme2::try_transpose_real_f64(
                    src.cast::<f64>(),
                    src_stride,
                    dst.cast::<f64>(),
                    dst_stride,
                    rows,
                    cols,
                )
            } {
                return;
            }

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
            #[cfg(feature = "std")]
            // SAFETY: `TypeId` proves `F == f32`; caller upholds pointer bounds and non-overlap.
            if unsafe {
                crate::kernels::sme2::try_transpose_real_f32(
                    src.cast::<f32>(),
                    src_stride,
                    dst.cast::<f32>(),
                    dst_stride,
                    rows,
                    cols,
                )
            } {
                return;
            }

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

            #[cfg(feature = "std")]
            if crate::kernels::sme2::try_transpose_square_real_f64(s, n) {
                return;
            }

            neon_transpose::transpose_square_in_place_real_f64(s, n);
            return;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            // SAFETY: `TypeId` proves `F == f32`.
            let s = unsafe {
                core::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<f32>(), data.len())
            };

            #[cfg(feature = "std")]
            if crate::kernels::sme2::try_transpose_square_real_f32(s, n) {
                return;
            }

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

            #[cfg(feature = "std")]
            if crate::kernels::sme2::try_transpose_square_complex_f64(s, n) {
                return;
            }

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

            #[cfg(feature = "std")]
            if crate::kernels::sme2::try_transpose_square_complex_f32(s, n) {
                return;
            }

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
