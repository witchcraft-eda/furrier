use broomstick_complex::Complex;
use broomstick_core::Float;
use furrier_core::{CztPlan, Direction, FftError, FftPlan, FftWorkspace, Normalization, RfftPlan};

use super::FftExecutor;
use crate::ParallelFftError;
use crate::batch::{
    par_czt_batch_with, par_czt_real_batch_with, par_fft_batch_with,
    par_ifft_normalized_batch_with, par_irfft_batch_with, par_rfft_batch_with,
};
use crate::fft1d::{
    par_fft_1d, par_fft_1d_with, par_ifft_1d_normalized, par_ifft_1d_normalized_with,
};

impl<'a> FftExecutor<'a> {
    /// Execute a single 1D complex FFT in place (using parallel 4-step for large `N`).
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn fft_1d<F: Float>(
        &self,
        plan: &FftPlan<F>,
        data: &mut [Complex<F>],
        direction: Direction,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.process_in_place(data, direction)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_fft_1d(scheduler, plan, data, direction, options.clone())
            }
        }
    }

    /// Execute a single 1D complex FFT in place using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn fft_1d_with<F: Float>(
        &self,
        plan: &FftPlan<F>,
        data: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.process_with(data, direction, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_fft_1d_with(scheduler, plan, data, direction, workspace, options.clone())
            }
        }
    }

    /// Execute a normalized (`1 / N`) inverse 1D complex FFT in place.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn ifft_1d_normalized<F: Float>(
        &self,
        plan: &FftPlan<F>,
        data: &mut [Complex<F>],
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.inverse_normalized_in_place(data)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_ifft_1d_normalized(scheduler, plan, data, options.clone())
            }
        }
    }

    /// Execute a normalized (`1 / N`) inverse 1D complex FFT in place using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn ifft_1d_normalized_with<F: Float>(
        &self,
        plan: &FftPlan<F>,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.inverse_normalized_with(data, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_ifft_1d_normalized_with(scheduler, plan, data, workspace, options.clone())
            }
        }
    }

    /// Execute a contiguous batch of 1D complex FFTs.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len()` is not a multiple of `plan.len()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn fft_batch<F: Float>(
        &self,
        plan: &FftPlan<F>,
        data: &mut [Complex<F>],
        direction: Direction,
    ) -> Result<(), ParallelFftError> {
        let mut ws = FftWorkspace::new();
        self.fft_batch_with(plan, data, direction, &mut ws)
    }

    /// Execute a contiguous batch of 1D complex FFTs reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len()` is not a multiple of `plan.len()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn fft_batch_with<F: Float>(
        &self,
        plan: &FftPlan<F>,
        data: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.process_batch_with(data, direction, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_fft_batch_with(scheduler, plan, data, direction, workspace, options.clone())
            }
        }
    }

    /// Execute a contiguous batch of normalized (`1 / N`) inverse 1D complex FFTs.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len()` is not a multiple of `plan.len()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn ifft_normalized_batch<F: Float>(
        &self,
        plan: &FftPlan<F>,
        data: &mut [Complex<F>],
    ) -> Result<(), ParallelFftError> {
        let mut ws = FftWorkspace::new();
        self.ifft_normalized_batch_with(plan, data, &mut ws)
    }

    /// Execute a contiguous batch of normalized (`1 / N`) inverse 1D complex FFTs reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len()` is not a multiple of `plan.len()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn ifft_normalized_batch_with<F: Float>(
        &self,
        plan: &FftPlan<F>,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.inverse_normalized_batch_with(data, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_ifft_normalized_batch_with(scheduler, plan, data, workspace, options.clone())
            }
        }
    }

    /// Execute a contiguous batch of forward 1D real-to-complex FFTs.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.len()`,
    /// the expected output length overflows `usize`, or `output.len()` does not match
    /// `batch * plan.spectrum_len()`; or [`ParallelFftError::Cancelled`] if cancelled in
    /// parallel mode.
    pub fn rfft_batch<F: Float>(
        &self,
        plan: &RfftPlan<F>,
        input: &[F],
        output: &mut [Complex<F>],
    ) -> Result<(), ParallelFftError> {
        let mut ws = FftWorkspace::new();
        self.rfft_batch_with(plan, input, output, &mut ws)
    }

    /// Execute a contiguous batch of forward 1D real-to-complex FFTs reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.len()`,
    /// the expected output length overflows `usize`, or `output.len()` does not match
    /// `batch * plan.spectrum_len()`; or [`ParallelFftError::Cancelled`] if cancelled in
    /// parallel mode.
    pub fn rfft_batch_with<F: Float>(
        &self,
        plan: &RfftPlan<F>,
        input: &[F],
        output: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.forward_batch_with(input, output, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_rfft_batch_with(scheduler, plan, input, output, workspace, options.clone())
            }
        }
    }

    /// Execute a contiguous batch of inverse 1D complex-to-real FFTs.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `spectra.len()` is not a multiple of
    /// `plan.spectrum_len()`, the expected output length overflows `usize`, or `output.len()`
    /// does not match `batch * plan.len()`; or [`ParallelFftError::Cancelled`] if cancelled in
    /// parallel mode.
    pub fn irfft_batch<F: Float>(
        &self,
        plan: &RfftPlan<F>,
        spectra: &[Complex<F>],
        output: &mut [F],
        normalization: Normalization,
    ) -> Result<(), ParallelFftError> {
        let mut ws = FftWorkspace::new();
        self.irfft_batch_with(plan, spectra, output, normalization, &mut ws)
    }

    /// Execute a contiguous batch of inverse 1D complex-to-real FFTs reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `spectra.len()` is not a multiple of
    /// `plan.spectrum_len()`, the expected output length overflows `usize`, or `output.len()`
    /// does not match `batch * plan.len()`; or [`ParallelFftError::Cancelled`] if cancelled in
    /// parallel mode.
    pub fn irfft_batch_with<F: Float>(
        &self,
        plan: &RfftPlan<F>,
        spectra: &[Complex<F>],
        output: &mut [F],
        normalization: Normalization,
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.inverse_batch_with(spectra, output, normalization, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => par_irfft_batch_with(
                scheduler,
                plan,
                spectra,
                output,
                normalization,
                workspace,
                options.clone(),
            ),
        }
    }

    /// Execute a contiguous batch of complex Chirp-Z Transforms.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of
    /// `plan.input_len()`, the expected output length overflows `usize`, or `output.len()`
    /// does not match `batch * plan.output_len()`; or [`ParallelFftError::Cancelled`] if
    /// cancelled in parallel mode.
    pub fn czt_batch<F: Float>(
        &self,
        plan: &CztPlan<F>,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
    ) -> Result<(), ParallelFftError> {
        let mut ws = FftWorkspace::new();
        self.czt_batch_with(plan, input, output, &mut ws)
    }

    /// Execute a contiguous batch of complex Chirp-Z Transforms reusing `workspace` in sequential mode.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of
    /// `plan.input_len()`, the expected output length overflows `usize`, or `output.len()`
    /// does not match `batch * plan.output_len()`; or [`ParallelFftError::Cancelled`] if
    /// cancelled in parallel mode.
    pub fn czt_batch_with<F: Float>(
        &self,
        plan: &CztPlan<F>,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                let n = plan.input_len();
                let m = plan.output_len();

                if !input.len().is_multiple_of(n) {
                    return Err(FftError::BatchLengthMismatch {
                        stride: n,
                        actual: input.len(),
                    }
                    .into());
                }

                let expected = (input.len() / n)
                    .checked_mul(m)
                    .ok_or(FftError::SizeOverflow)?;

                if output.len() != expected {
                    return Err(FftError::LengthMismatch {
                        expected,
                        actual: output.len(),
                    }
                    .into());
                }

                let req = plan.scratch_req();

                for (inp, out) in input.chunks_exact(n).zip(output.chunks_exact_mut(m)) {
                    plan.process_with_stack(inp, out, workspace.stack_for(req))?;
                }

                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_czt_batch_with(scheduler, plan, input, output, workspace, options.clone())
            }
        }
    }

    /// Execute a contiguous batch of real-input Chirp-Z Transforms.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of
    /// `plan.input_len()`, the expected output length overflows `usize`, or `output.len()`
    /// does not match `batch * plan.output_len()`; or [`ParallelFftError::Cancelled`] if
    /// cancelled in parallel mode.
    pub fn czt_real_batch<F: Float>(
        &self,
        plan: &CztPlan<F>,
        input: &[F],
        output: &mut [Complex<F>],
    ) -> Result<(), ParallelFftError> {
        let mut ws = FftWorkspace::new();
        self.czt_real_batch_with(plan, input, output, &mut ws)
    }

    /// Execute a contiguous batch of real-input Chirp-Z Transforms reusing `workspace` in sequential mode.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of
    /// `plan.input_len()`, the expected output length overflows `usize`, or `output.len()`
    /// does not match `batch * plan.output_len()`; or [`ParallelFftError::Cancelled`] if
    /// cancelled in parallel mode.
    pub fn czt_real_batch_with<F: Float>(
        &self,
        plan: &CztPlan<F>,
        input: &[F],
        output: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                let n = plan.input_len();
                let m = plan.output_len();

                if !input.len().is_multiple_of(n) {
                    return Err(FftError::BatchLengthMismatch {
                        stride: n,
                        actual: input.len(),
                    }
                    .into());
                }

                let expected = (input.len() / n)
                    .checked_mul(m)
                    .ok_or(FftError::SizeOverflow)?;

                if output.len() != expected {
                    return Err(FftError::LengthMismatch {
                        expected,
                        actual: output.len(),
                    }
                    .into());
                }

                let req = plan.scratch_req();

                for (inp, out) in input.chunks_exact(n).zip(output.chunks_exact_mut(m)) {
                    plan.process_real_with_stack(inp, out, workspace.stack_for(req))?;
                }

                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_czt_real_batch_with(scheduler, plan, input, output, workspace, options.clone())
            }
        }
    }
}
