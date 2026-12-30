use alloc::sync::Arc;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use broomstick_views::MatrixViewMut;
use dyn_stack::{MemStack, StackReq};

use crate::kernels::assume_init_slice_mut;
use crate::plan1d::check_stack;
use crate::workspace::alloc_scratch_buffer;
use crate::{Direction, FftError, FftPlan, FftWorkspace};

use super::transpose::{
    padded_trans_stride, transpose_complex_strided_from_uninit, transpose_complex_strided_uninit,
};

/// Zen 5 L2-hot / DTLB-friendly panel width for 2D column-phase panel-fused FFTs:
/// pairs with conflict-free `r_block = 8` / `c_block = 8` AVX-512F transposes so each sweep keeps
/// the transposed panel comfortably inside Zen 5's 1 MiB L2 while amortizing DTLB misses across
/// 4 sequential cache lines per row (`16 x Complex<f64>` or `32 x Complex<f32>`).
#[inline]
pub(super) const fn col_panel_width<F: Float>(rows: usize, cols: usize) -> usize {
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

#[derive(Clone, Copy)]
struct RowMajorGrid2D<'a, F: Float> {
    rows: usize,
    cols: usize,
    row_plan: &'a FftPlan<F>,
    col_plan: &'a FftPlan<F>,
}

/// Execute an in-place 2D FFT on a contiguous row-major `rows x cols` slice with optional fused scaling.
fn run_2d_row_major<F: Float>(
    grid: RowMajorGrid2D<'_, F>,
    data: &mut [Complex<F>],
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let RowMajorGrid2D {
        rows,
        cols,
        row_plan,
        col_plan,
    } = grid;

    if rows == 1 {
        row_plan.process_scaled_unchecked(data, direction, scale, stack);
        return;
    }

    if cols == 1 {
        col_plan.process_scaled_unchecked(data, direction, scale, stack);
        return;
    }

    let inverse = direction == Direction::Inverse;
    let _sme2_region = crate::kernels::sme2::try_enter_region();

    if crate::kernels::sme2::try_fft2d_fused(data, rows, cols, inverse, scale) {
        return;
    }

    if !crate::kernels::sme2::try_fft_batch_strided(data, cols, cols, rows, inverse, None) {
        for row in data.chunks_exact_mut(cols) {
            row_plan.process_unchecked(row, direction, stack);
        }
    }

    if crate::kernels::sme2::try_fft_cols_direct(
        data, rows, cols, cols, None, None, 0, inverse, scale,
    ) {
        return;
    }

    if crate::kernels::codelets::try_fft_cols_direct(
        data,
        rows,
        cols,
        col_plan.fixed_32_twiddles(),
        col_plan.fixed_64_twiddles(),
        inverse,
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
            RowMajorGrid2D {
                rows: self.rows,
                cols: self.cols,
                row_plan: &self.row_plan,
                col_plan: &self.col_plan,
            },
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
                RowMajorGrid2D {
                    rows: self.cols,
                    cols: self.rows,
                    row_plan: &self.col_plan,
                    col_plan: &self.row_plan,
                },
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
