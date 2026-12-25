//! 2D complex-to-complex and real-to-complex FFT plans over row-major slices
//! and [`broomstick_views::MatrixViewMut`].

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;
use broomstick_views::{MatrixView, MatrixViewMut};
use dyn_stack::{MemBuffer, MemStack, StackReq};

use crate::kernels::assume_init_slice_mut;
use crate::plan1d::check_stack;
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
pub(crate) fn transpose_square_in_place<T: Copy>(data: &mut [T], n: usize) {
    debug_assert_eq!(data.len(), n * n);

    if n <= 1 {
        return;
    }

    const TILE: usize = 8;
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

/// Cache-blocked 8x8 stack-buffered transpose from initialized prefix `rows x cols`
/// (with row stride `src_stride >= cols`) inside `&[MaybeUninit<T>]` into initialized `dst`.
///
/// # Safety
/// Every element `src[r * src_stride + c]` for `r in 0..rows`, `c in 0..cols` must be initialized.
pub(crate) unsafe fn transpose_strided_from_uninit<T: Copy>(
    src: &[MaybeUninit<T>],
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

    // SAFETY: caller guarantees `src[..rows, ..cols]` is initialized; bounds checked above.
    unsafe {
        transpose_strided_raw(
            src.as_ptr().cast::<T>(),
            src_stride,
            dst.as_mut_ptr(),
            dst_stride,
            rows,
            cols,
        );
    }
}

/// Cache-blocked 8x8 stack-buffered transpose from initialized prefix `rows x cols`
/// (with row stride `src_stride >= cols`) inside `&[MaybeUninit<T>]` into `&mut [MaybeUninit<T>]`.
///
/// # Safety
/// Every element `src[r * src_stride + c]` for `r in 0..rows`, `c in 0..cols` must be initialized.
pub(crate) unsafe fn transpose_strided_uninit_to_uninit<T: Copy>(
    src: &[MaybeUninit<T>],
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

    // SAFETY: caller guarantees `src[..rows, ..cols]` is initialized; bounds checked above.
    unsafe {
        transpose_strided_raw(
            src.as_ptr().cast::<T>(),
            src_stride,
            dst.as_mut_ptr().cast::<T>(),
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
    let (transposed, rest) = stack.make_uninit::<Complex<F>>(cols * trans_stride);

    transpose_strided_uninit(data, cols, transposed, trans_stride, rows, cols);

    for col_padded in transposed.chunks_exact_mut(trans_stride) {
        // SAFETY: `transpose_strided_uninit` initialized `col_padded[..rows]` for every column.
        let col = unsafe { assume_init_slice_mut(&mut col_padded[..rows]) };
        col_plan.process_scaled_unchecked(col, direction, scale, rest);
    }

    // SAFETY: `transposed[c * trans_stride + r]` for `c < cols, r < rows` is initialized.
    unsafe {
        transpose_strided_from_uninit(transposed, trans_stride, data, cols, cols, rows);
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

    pub(crate) fn from_plans(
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
            StackReq::new::<Complex<F>>(self.cols * stride)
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
            StackReq::new::<Complex<F>>(self.rows * stride)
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
    #[inline]
    pub fn forward_with_stack(
        &self,
        data: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_with_stack(data, Direction::Forward, stack)
    }

    /// Execute an unnormalized in-place inverse 2D transform on a row-major slice.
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
                StackReq::new::<Complex<F>>(self.rows * padded_trans_stride(self.cols))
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
    #[inline]
    pub fn forward_with(
        &self,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.forward_with_stack(data, workspace.stack_for(self.scratch_req()))
    }

    /// Execute an unnormalized in-place inverse 2D FFT using a reusable [`FftWorkspace`].
    #[inline]
    pub fn inverse_with(
        &self,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_with_stack(data, workspace.stack_for(self.scratch_req()))
    }

    /// Execute a normalized (`1 / (rows * cols)`) in-place inverse 2D FFT using a reusable [`FftWorkspace`].
    #[inline]
    pub fn inverse_normalized_with(
        &self,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_normalized_with_stack(data, workspace.stack_for(self.scratch_req()))
    }

    /// Convenience allocating in-place 2D FFT in `direction` on a row-major slice.
    pub fn process_in_place(
        &self,
        data: &mut [Complex<F>],
        direction: Direction,
    ) -> Result<(), FftError> {
        let mut mem = MemBuffer::new(self.scratch_req());
        self.process_with_stack(data, direction, MemStack::new(&mut mem))
    }

    /// Convenience allocating in-place forward 2D FFT on a row-major slice.
    pub fn forward_in_place(&self, data: &mut [Complex<F>]) -> Result<(), FftError> {
        let mut mem = MemBuffer::new(self.scratch_req());
        self.forward_with_stack(data, MemStack::new(&mut mem))
    }

    /// Convenience allocating unnormalized in-place inverse 2D FFT on a row-major slice.
    pub fn inverse_in_place(&self, data: &mut [Complex<F>]) -> Result<(), FftError> {
        let mut mem = MemBuffer::new(self.scratch_req());
        self.inverse_with_stack(data, MemStack::new(&mut mem))
    }

    /// Convenience allocating `1 / (rows * cols)`-scaled in-place inverse 2D FFT.
    pub fn inverse_normalized_in_place(&self, data: &mut [Complex<F>]) -> Result<(), FftError> {
        let mut mem = MemBuffer::new(self.scratch_req());
        self.inverse_normalized_with_stack(data, MemStack::new(&mut mem))
    }

    /// Convenience allocating forward 2D FFT returning a new row-major `Vec`.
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
    pub fn new(rows: usize, cols: usize) -> Result<Self, FftError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength);
        }

        let row_plan = Arc::new(RfftPlan::new(cols)?);
        let col_plan = Arc::new(FftPlan::new(rows)?);

        Self::from_plans(row_plan, col_plan)
    }

    pub(crate) fn from_plans(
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
            StackReq::new::<Complex<F>>(spec_cols * stride)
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
            StackReq::new::<Complex<F>>(spec_cols * stride)
        };

        let inner = StackReq::any_of(&[
            self.row_plan.inverse_scratch_req(),
            self.col_plan.scratch_req(),
        ]);

        work.and(trans).and(inner)
    }

    /// Forward 2D real-to-complex FFT: `rows * cols` real -> `rows * (cols/2 + 1)` complex.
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
        let (transposed, rest) = stack.make_uninit::<Complex<F>>(spec_cols * trans_stride);

        transpose_strided_uninit(
            output,
            spec_cols,
            transposed,
            trans_stride,
            self.rows,
            spec_cols,
        );

        for col_padded in transposed.chunks_exact_mut(trans_stride) {
            // SAFETY: `transpose_strided_uninit` initialized `col_padded[..self.rows]`.
            let col = unsafe { assume_init_slice_mut(&mut col_padded[..self.rows]) };
            self.col_plan
                .process_unchecked(col, Direction::Forward, rest);
        }

        // SAFETY: `transposed[c * trans_stride + r]` for `c < spec_cols, r < self.rows` is initialized.
        unsafe {
            transpose_strided_from_uninit(
                transposed,
                trans_stride,
                output,
                spec_cols,
                spec_cols,
                self.rows,
            );
        }

        Ok(())
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>() + self.row_plan.estimated_bytes() + self.col_plan.estimated_bytes()
    }

    /// Unnormalized inverse 2D complex-to-real FFT: `rows * (cols/2 + 1)` complex -> `rows * cols` real.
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
        let (transposed, rest) = rest.make_uninit::<Complex<F>>(spec_cols * trans_stride);

        transpose_strided_uninit(
            spectrum,
            spec_cols,
            transposed,
            trans_stride,
            self.rows,
            spec_cols,
        );

        for col_padded in transposed.chunks_exact_mut(trans_stride) {
            // SAFETY: `transpose_strided_uninit` initialized `col_padded[..self.rows]`.
            let col = unsafe { assume_init_slice_mut(&mut col_padded[..self.rows]) };
            self.col_plan
                .process_scaled_unchecked(col, Direction::Inverse, scale, rest);
        }

        // Transpose initialized `spec_cols x rows` into `work_uninit` (`rows x spec_cols`).
        // SAFETY: `transposed[c * trans_stride + r]` for `c < spec_cols, r < self.rows` is initialized.
        unsafe {
            transpose_strided_uninit_to_uninit(
                transposed,
                trans_stride,
                work_uninit,
                spec_cols,
                spec_cols,
                self.rows,
            );
        }

        // SAFETY: every slot `0..spec_len` of `work_uninit` was initialized above.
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
        }

        for r in 0..self.rows {
            for c in 0..self.cols {
                output[(r, c)] = out_packed[r * self.cols + c];
            }
        }

        Ok(())
    }

    /// Convenience allocating forward 2D RFFT.
    pub fn forward(&self, input: &[F]) -> Result<Vec<Complex<F>>, FftError> {
        let (sr, sc) = self.spectrum_shape();
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); sr * sc];
        let mut mem = MemBuffer::new(self.forward_scratch_req());
        self.forward_with_stack(input, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }

    /// Convenience allocating unnormalized inverse 2D RFFT.
    pub fn inverse(&self, spectrum: &[Complex<F>]) -> Result<Vec<F>, FftError> {
        let mut out = vec![F::ZERO; self.rows * self.cols];
        let mut mem = MemBuffer::new(self.inverse_scratch_req());
        self.inverse_with_stack(spectrum, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }

    /// Convenience allocating normalized inverse 2D RFFT.
    pub fn inverse_normalized(&self, spectrum: &[Complex<F>]) -> Result<Vec<F>, FftError> {
        let mut out = vec![F::ZERO; self.rows * self.cols];
        let mut mem = MemBuffer::new(self.inverse_scratch_req());
        self.inverse_normalized_with_stack(spectrum, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }
}
