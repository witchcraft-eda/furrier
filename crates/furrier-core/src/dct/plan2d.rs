//! Separable 2D Discrete Cosine and Sine Transform plans (`DctPlan2D`, `DstPlan2D`).

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};

use crate::kernels::assume_init_slice_mut;
use crate::plan1d::check_stack;
use crate::plan2d::{
    padded_trans_stride, transpose_real_strided_from_uninit, transpose_real_strided_uninit,
};
use crate::workspace::alloc_scratch_buffer;
use crate::{FftError, FftWorkspace};

use super::{DctNorm, DctPlan, DctType, DstPlan, DstType};

/// Precomputed separable 2D Discrete Cosine Transform plan (DCT I–IV) over row-major `rows x cols` data.
#[derive(Clone, Debug)]
pub struct DctPlan2D<F: Float> {
    rows: usize,
    cols: usize,
    row_plan: Arc<DctPlan<F>>,
    col_plan: Arc<DctPlan<F>>,
}

impl<F: Float> DctPlan2D<F> {
    /// Construct a 2D DCT plan of shape `(rows, cols)` for `dct_type` and normalization `norm`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `rows == 0` or `cols == 0`,
    /// [`FftError::LengthTooSmall`] if `dct_type == DctType::Type1` and either dimension is `< 2`,
    /// or [`FftError::SizeOverflow`] if grid or internal scratch dimensions overflow `usize`.
    pub fn new(
        rows: usize,
        cols: usize,
        dct_type: DctType,
        norm: DctNorm,
    ) -> Result<Self, FftError> {
        let row_plan = Arc::new(DctPlan::new(cols, dct_type, norm)?);
        let col_plan = if rows == cols {
            Arc::clone(&row_plan)
        } else {
            Arc::new(DctPlan::new(rows, dct_type, norm)?)
        };

        Self::from_plans(row_plan, col_plan)
    }

    /// Construct a 2D DCT plan directly from pre-built 1D row (`cols`) and column (`rows`)
    /// subplans, sharing their twiddle allocations via `Arc`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::SizeOverflow`] if grid or internal scratch dimensions overflow `usize`.
    pub fn from_plans(
        row_plan: Arc<DctPlan<F>>,
        col_plan: Arc<DctPlan<F>>,
    ) -> Result<Self, FftError> {
        let rows = col_plan.len();
        let cols = row_plan.len();

        rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        cols.checked_mul(padded_trans_stride(rows))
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

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the 1D row plan (length `cols`).
    #[must_use]
    #[inline]
    pub fn row_plan(&self) -> &DctPlan<F> {
        &self.row_plan
    }

    /// Borrow the 1D column plan (length `rows`).
    #[must_use]
    #[inline]
    pub fn col_plan(&self) -> &DctPlan<F> {
        &self.col_plan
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

    /// Scratch requirement for [`Self::process_with_stack`] and [`Self::process_in_place_with_stack`].
    #[must_use]
    #[inline]
    pub fn scratch_req(&self) -> StackReq {
        let trans_stride = padded_trans_stride(self.rows);
        let trans = StackReq::new::<F>(self.cols * trans_stride);
        let inner = StackReq::any_of(&[
            self.row_plan.in_place_scratch_req(),
            self.col_plan.in_place_scratch_req(),
        ]);

        trans.and(inner)
    }

    /// Execute the 2D DCT from `input` into `output` using caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot
    /// satisfy [`Self::scratch_req`].
    pub fn process_with_stack(
        &self,
        input: &[F],
        output: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let total = self.len();

        if input.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: input.len(),
            });
        }

        if output.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: output.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let trans_stride = padded_trans_stride(self.rows);
        let (transposed, rest) = stack.make_uninit::<F>(self.cols * trans_stride);

        for (in_row, out_row) in input
            .chunks_exact(self.cols)
            .zip(output.chunks_exact_mut(self.cols))
        {
            self.row_plan.process_unchecked(in_row, out_row, rest);
        }

        transpose_real_strided_uninit(
            output,
            self.cols,
            transposed,
            trans_stride,
            self.rows,
            self.cols,
        );

        for col_padded in transposed.chunks_exact_mut(trans_stride) {
            // SAFETY: `transpose_real_strided_uninit` initialized `col_padded[..self.rows]`.
            let col = unsafe { assume_init_slice_mut(&mut col_padded[..self.rows]) };
            self.col_plan.process_in_place_with_stack(col, rest)?;
        }

        // SAFETY: `transposed[c * trans_stride + r]` for `c < self.cols, r < self.rows` is initialized.
        unsafe {
            transpose_real_strided_from_uninit(
                transposed,
                trans_stride,
                output,
                self.cols,
                self.cols,
                self.rows,
            );
        }

        Ok(())
    }

    /// Execute the 2D DCT in place on `data` using caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn process_in_place_with_stack(
        &self,
        data: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let total = self.len();

        if data.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: data.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let trans_stride = padded_trans_stride(self.rows);
        let (transposed, rest) = stack.make_uninit::<F>(self.cols * trans_stride);

        for row in data.chunks_exact_mut(self.cols) {
            self.row_plan.process_in_place_with_stack(row, rest)?;
        }

        transpose_real_strided_uninit(
            data,
            self.cols,
            transposed,
            trans_stride,
            self.rows,
            self.cols,
        );

        for col_padded in transposed.chunks_exact_mut(trans_stride) {
            // SAFETY: `transpose_real_strided_uninit` initialized `col_padded[..self.rows]`.
            let col = unsafe { assume_init_slice_mut(&mut col_padded[..self.rows]) };
            self.col_plan.process_in_place_with_stack(col, rest)?;
        }

        // SAFETY: `transposed[c * trans_stride + r]` for `c < self.cols, r < self.rows` is initialized.
        unsafe {
            transpose_real_strided_from_uninit(
                transposed,
                trans_stride,
                data,
                self.cols,
                self.cols,
                self.rows,
            );
        }

        Ok(())
    }

    /// Execute the 2D DCT from `input` into `output` using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`.
    #[inline]
    pub fn process_with(
        &self,
        input: &[F],
        output: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_with_stack(input, output, workspace.stack_for(self.scratch_req()))
    }

    /// Execute the 2D DCT in place on `data` using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    #[inline]
    pub fn process_in_place_with(
        &self,
        data: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_in_place_with_stack(data, workspace.stack_for(self.scratch_req()))
    }

    /// Convenience allocating 2D DCT returning a new `Vec<F>`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn process(&self, input: &[F]) -> Result<Vec<F>, FftError> {
        let mut out = vec![F::ZERO; self.len()];
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_with_stack(input, &mut out, MemStack::new(&mut mem))?;

        Ok(out)
    }

    /// Convenience allocating in-place 2D DCT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn process_in_place(&self, data: &mut [F]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_in_place_with_stack(data, MemStack::new(&mut mem))
    }
}

/// Precomputed separable 2D Discrete Sine Transform plan (DST I–IV) over row-major `rows x cols` data.
#[derive(Clone, Debug)]
pub struct DstPlan2D<F: Float> {
    rows: usize,
    cols: usize,
    row_plan: Arc<DstPlan<F>>,
    col_plan: Arc<DstPlan<F>>,
}

impl<F: Float> DstPlan2D<F> {
    /// Construct a 2D DST plan of shape `(rows, cols)` for `dst_type` and normalization `norm`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `rows == 0` or `cols == 0`, or
    /// [`FftError::SizeOverflow`] if grid or internal scratch dimensions overflow `usize`.
    pub fn new(
        rows: usize,
        cols: usize,
        dst_type: DstType,
        norm: DctNorm,
    ) -> Result<Self, FftError> {
        let row_plan = Arc::new(DstPlan::new(cols, dst_type, norm)?);
        let col_plan = if rows == cols {
            Arc::clone(&row_plan)
        } else {
            Arc::new(DstPlan::new(rows, dst_type, norm)?)
        };

        Self::from_plans(row_plan, col_plan)
    }

    /// Construct a 2D DST plan directly from pre-built 1D row (`cols`) and column (`rows`)
    /// subplans, sharing their twiddle allocations via `Arc`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::SizeOverflow`] if grid or internal scratch dimensions overflow `usize`.
    pub fn from_plans(
        row_plan: Arc<DstPlan<F>>,
        col_plan: Arc<DstPlan<F>>,
    ) -> Result<Self, FftError> {
        let rows = col_plan.len();
        let cols = row_plan.len();

        rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        cols.checked_mul(padded_trans_stride(rows))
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

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the 1D row plan (length `cols`).
    #[must_use]
    #[inline]
    pub fn row_plan(&self) -> &DstPlan<F> {
        &self.row_plan
    }

    /// Borrow the 1D column plan (length `rows`).
    #[must_use]
    #[inline]
    pub fn col_plan(&self) -> &DstPlan<F> {
        &self.col_plan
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

    /// Scratch requirement for [`Self::process_with_stack`] and [`Self::process_in_place_with_stack`].
    #[must_use]
    #[inline]
    pub fn scratch_req(&self) -> StackReq {
        let trans_stride = padded_trans_stride(self.rows);
        let trans = StackReq::new::<F>(self.cols * trans_stride);
        let inner = StackReq::any_of(&[
            self.row_plan.in_place_scratch_req(),
            self.col_plan.in_place_scratch_req(),
        ]);

        trans.and(inner)
    }

    /// Execute the 2D DST from `input` into `output` using caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot
    /// satisfy [`Self::scratch_req`].
    pub fn process_with_stack(
        &self,
        input: &[F],
        output: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let total = self.len();

        if input.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: input.len(),
            });
        }

        if output.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: output.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let trans_stride = padded_trans_stride(self.rows);
        let (transposed, rest) = stack.make_uninit::<F>(self.cols * trans_stride);

        for (in_row, out_row) in input
            .chunks_exact(self.cols)
            .zip(output.chunks_exact_mut(self.cols))
        {
            self.row_plan.process_unchecked(in_row, out_row, rest);
        }

        transpose_real_strided_uninit(
            output,
            self.cols,
            transposed,
            trans_stride,
            self.rows,
            self.cols,
        );

        for col_padded in transposed.chunks_exact_mut(trans_stride) {
            // SAFETY: `transpose_real_strided_uninit` initialized `col_padded[..self.rows]`.
            let col = unsafe { assume_init_slice_mut(&mut col_padded[..self.rows]) };
            self.col_plan.process_in_place_with_stack(col, rest)?;
        }

        // SAFETY: `transposed[c * trans_stride + r]` for `c < self.cols, r < self.rows` is initialized.
        unsafe {
            transpose_real_strided_from_uninit(
                transposed,
                trans_stride,
                output,
                self.cols,
                self.cols,
                self.rows,
            );
        }

        Ok(())
    }

    /// Execute the 2D DST in place on `data` using caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn process_in_place_with_stack(
        &self,
        data: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let total = self.len();

        if data.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: data.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let trans_stride = padded_trans_stride(self.rows);
        let (transposed, rest) = stack.make_uninit::<F>(self.cols * trans_stride);

        for row in data.chunks_exact_mut(self.cols) {
            self.row_plan.process_in_place_with_stack(row, rest)?;
        }

        transpose_real_strided_uninit(
            data,
            self.cols,
            transposed,
            trans_stride,
            self.rows,
            self.cols,
        );

        for col_padded in transposed.chunks_exact_mut(trans_stride) {
            // SAFETY: `transpose_real_strided_uninit` initialized `col_padded[..self.rows]`.
            let col = unsafe { assume_init_slice_mut(&mut col_padded[..self.rows]) };
            self.col_plan.process_in_place_with_stack(col, rest)?;
        }

        // SAFETY: `transposed[c * trans_stride + r]` for `c < self.cols, r < self.rows` is initialized.
        unsafe {
            transpose_real_strided_from_uninit(
                transposed,
                trans_stride,
                data,
                self.cols,
                self.cols,
                self.rows,
            );
        }

        Ok(())
    }

    /// Execute the 2D DST from `input` into `output` using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`.
    #[inline]
    pub fn process_with(
        &self,
        input: &[F],
        output: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_with_stack(input, output, workspace.stack_for(self.scratch_req()))
    }

    /// Execute the 2D DST in place on `data` using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    #[inline]
    pub fn process_in_place_with(
        &self,
        data: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_in_place_with_stack(data, workspace.stack_for(self.scratch_req()))
    }

    /// Convenience allocating 2D DST returning a new `Vec<F>`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn process(&self, input: &[F]) -> Result<Vec<F>, FftError> {
        let mut out = vec![F::ZERO; self.len()];
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_with_stack(input, &mut out, MemStack::new(&mut mem))?;

        Ok(out)
    }

    /// Convenience allocating in-place 2D DST.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn process_in_place(&self, data: &mut [F]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_in_place_with_stack(data, MemStack::new(&mut mem))
    }
}
