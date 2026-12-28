use broomstick_core::Float;
use furrier_core::{DctPlan, DctPlan2D, DstPlan, DstPlan2D, FftError, FftWorkspace};

use super::FftExecutor;
use crate::ParallelFftError;
use crate::batch::{par_dct_batch_with, par_dst_batch_with};
use crate::grid2d::{
    par_dct_2d, par_dct_2d_in_place, par_dct_2d_in_place_with, par_dct_2d_with, par_dst_2d,
    par_dst_2d_in_place, par_dst_2d_in_place_with, par_dst_2d_with,
};

impl<'a> FftExecutor<'a> {
    /// Execute a contiguous batch of 1D DCTs.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.len()` or
    /// `output.len() != input.len()`, or [`ParallelFftError::Cancelled`] if cancelled in
    /// parallel mode.
    pub fn dct_batch<F: Float>(
        &self,
        plan: &DctPlan<F>,
        input: &[F],
        output: &mut [F],
    ) -> Result<(), ParallelFftError> {
        let mut ws = FftWorkspace::new();
        self.dct_batch_with(plan, input, output, &mut ws)
    }

    /// Execute a contiguous batch of 1D DCTs reusing `workspace` in sequential mode.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.len()` or
    /// `output.len() != input.len()`, or [`ParallelFftError::Cancelled`] if cancelled in
    /// parallel mode.
    pub fn dct_batch_with<F: Float>(
        &self,
        plan: &DctPlan<F>,
        input: &[F],
        output: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                let n = plan.len();

                if !input.len().is_multiple_of(n) {
                    return Err(FftError::BatchLengthMismatch {
                        stride: n,
                        actual: input.len(),
                    }
                    .into());
                }

                if output.len() != input.len() {
                    return Err(FftError::LengthMismatch {
                        expected: input.len(),
                        actual: output.len(),
                    }
                    .into());
                }

                let req = plan.scratch_req();

                for (inp, out) in input.chunks_exact(n).zip(output.chunks_exact_mut(n)) {
                    plan.process_with_stack(inp, out, workspace.stack_for(req))?;
                }

                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_dct_batch_with(scheduler, plan, input, output, workspace, options.clone())
            }
        }
    }

    /// Execute a contiguous batch of 1D DSTs.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.len()` or
    /// `output.len() != input.len()`, or [`ParallelFftError::Cancelled`] if cancelled in
    /// parallel mode.
    pub fn dst_batch<F: Float>(
        &self,
        plan: &DstPlan<F>,
        input: &[F],
        output: &mut [F],
    ) -> Result<(), ParallelFftError> {
        let mut ws = FftWorkspace::new();
        self.dst_batch_with(plan, input, output, &mut ws)
    }

    /// Execute a contiguous batch of 1D DSTs reusing `workspace` in sequential mode.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.len()` or
    /// `output.len() != input.len()`, or [`ParallelFftError::Cancelled`] if cancelled in
    /// parallel mode.
    pub fn dst_batch_with<F: Float>(
        &self,
        plan: &DstPlan<F>,
        input: &[F],
        output: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                let n = plan.len();

                if !input.len().is_multiple_of(n) {
                    return Err(FftError::BatchLengthMismatch {
                        stride: n,
                        actual: input.len(),
                    }
                    .into());
                }

                if output.len() != input.len() {
                    return Err(FftError::LengthMismatch {
                        expected: input.len(),
                        actual: output.len(),
                    }
                    .into());
                }

                let req = plan.scratch_req();

                for (inp, out) in input.chunks_exact(n).zip(output.chunks_exact_mut(n)) {
                    plan.process_with_stack(inp, out, workspace.stack_for(req))?;
                }

                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_dst_batch_with(scheduler, plan, input, output, workspace, options.clone())
            }
        }
    }

    /// Execute a 2D DCT from `input` into `output`.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
    /// `plan.shape()`, or [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn dct_2d<F: Float>(
        &self,
        plan: &DctPlan2D<F>,
        input: &[F],
        output: &mut [F],
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                let mut ws = FftWorkspace::new();
                plan.process_with(input, output, &mut ws)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_dct_2d(scheduler, plan, input, output, options.clone())
            }
        }
    }

    /// Execute a 2D DCT from `input` into `output` using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
    /// `plan.shape()`, or [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn dct_2d_with<F: Float>(
        &self,
        plan: &DctPlan2D<F>,
        input: &[F],
        output: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.process_with(input, output, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_dct_2d_with(scheduler, plan, input, output, workspace, options.clone())
            }
        }
    }

    /// Execute a 2D DCT in place.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn dct_2d_in_place<F: Float>(
        &self,
        plan: &DctPlan2D<F>,
        data: &mut [F],
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.process_in_place(data)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_dct_2d_in_place(scheduler, plan, data, options.clone())
            }
        }
    }

    /// Execute a 2D DCT in place using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn dct_2d_in_place_with<F: Float>(
        &self,
        plan: &DctPlan2D<F>,
        data: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.process_in_place_with(data, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_dct_2d_in_place_with(scheduler, plan, data, workspace, options.clone())
            }
        }
    }

    /// Execute a 2D DST from `input` into `output`.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
    /// `plan.shape()`, or [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn dst_2d<F: Float>(
        &self,
        plan: &DstPlan2D<F>,
        input: &[F],
        output: &mut [F],
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                let mut ws = FftWorkspace::new();
                plan.process_with(input, output, &mut ws)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_dst_2d(scheduler, plan, input, output, options.clone())
            }
        }
    }

    /// Execute a 2D DST from `input` into `output` using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
    /// `plan.shape()`, or [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn dst_2d_with<F: Float>(
        &self,
        plan: &DstPlan2D<F>,
        input: &[F],
        output: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.process_with(input, output, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_dst_2d_with(scheduler, plan, input, output, workspace, options.clone())
            }
        }
    }

    /// Execute a 2D DST in place.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn dst_2d_in_place<F: Float>(
        &self,
        plan: &DstPlan2D<F>,
        data: &mut [F],
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.process_in_place(data)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_dst_2d_in_place(scheduler, plan, data, options.clone())
            }
        }
    }

    /// Execute a 2D DST in place using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn dst_2d_in_place_with<F: Float>(
        &self,
        plan: &DstPlan2D<F>,
        data: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.process_in_place_with(data, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_dst_2d_in_place_with(scheduler, plan, data, workspace, options.clone())
            }
        }
    }
}
