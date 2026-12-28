use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use broomstick_views::{MatrixView, MatrixViewMut};
use dyn_stack::{MemStack, StackReq};

use crate::kernels::assume_init_slice_mut;
use crate::plan1d::check_stack;
use crate::workspace::alloc_scratch_buffer;
use crate::{Direction, FftError, FftPlan, FftWorkspace, Normalization, RfftPlan};

use super::fft2d::col_panel_width;
use super::transpose::{
    padded_trans_stride, transpose_complex_strided_from_uninit, transpose_complex_strided_uninit,
    transpose_complex_strided_uninit_to_uninit,
};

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
