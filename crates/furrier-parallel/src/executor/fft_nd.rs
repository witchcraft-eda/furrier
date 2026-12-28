use broomstick_complex::Complex;
use broomstick_core::Float;
use furrier_core::{
    Direction, FftPlan2D, FftPlan3D, FftPlanNd, FftWorkspace, Normalization, RfftPlan2D,
    RfftPlan3D, RfftPlanNd,
};

use super::FftExecutor;
use crate::ParallelFftError;
use crate::grid_nd::{
    par_fft_nd, par_fft_nd_with, par_ifft_nd_normalized, par_ifft_nd_normalized_with, par_irfft_nd,
    par_irfft_nd_with, par_rfft_nd, par_rfft_nd_with,
};
use crate::grid2d::{
    par_fft_2d, par_fft_2d_with, par_ifft_2d_normalized, par_ifft_2d_normalized_with, par_irfft_2d,
    par_irfft_2d_with, par_rfft_2d, par_rfft_2d_with,
};
use crate::grid3d::{
    par_fft_3d, par_fft_3d_with, par_ifft_3d_normalized, par_ifft_3d_normalized_with, par_irfft_3d,
    par_irfft_3d_with, par_rfft_3d, par_rfft_3d_with,
};

impl<'a> FftExecutor<'a> {
    /// Execute a 2D complex FFT in place.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn fft_2d<F: Float>(
        &self,
        plan: &FftPlan2D<F>,
        data: &mut [Complex<F>],
        direction: Direction,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.process_in_place(data, direction)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_fft_2d(scheduler, plan, data, direction, options.clone())
            }
        }
    }

    /// Execute a 2D complex FFT in place using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn fft_2d_with<F: Float>(
        &self,
        plan: &FftPlan2D<F>,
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
                par_fft_2d_with(scheduler, plan, data, direction, workspace, options.clone())
            }
        }
    }

    /// Execute a normalized (`1 / (rows * cols)`) inverse 2D complex FFT in place.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn ifft_2d_normalized<F: Float>(
        &self,
        plan: &FftPlan2D<F>,
        data: &mut [Complex<F>],
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.inverse_normalized_in_place(data)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_ifft_2d_normalized(scheduler, plan, data, options.clone())
            }
        }
    }

    /// Execute a normalized (`1 / (rows * cols)`) inverse 2D complex FFT in place using [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn ifft_2d_normalized_with<F: Float>(
        &self,
        plan: &FftPlan2D<F>,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.inverse_normalized_with(data, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_ifft_2d_normalized_with(scheduler, plan, data, workspace, options.clone())
            }
        }
    }

    /// Execute a forward 2D real-to-complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
    /// `plan.shape()` / `plan.spectrum_shape()`, or [`ParallelFftError::Cancelled`] if cancelled
    /// in parallel mode.
    pub fn rfft_2d<F: Float>(
        &self,
        plan: &RfftPlan2D<F>,
        input: &[F],
        output: &mut [Complex<F>],
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                let mut ws = FftWorkspace::new();
                plan.forward_with(input, output, &mut ws)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_rfft_2d(scheduler, plan, input, output, options.clone())
            }
        }
    }

    /// Execute a forward 2D real-to-complex FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
    /// `plan.shape()` / `plan.spectrum_shape()`, or [`ParallelFftError::Cancelled`] if cancelled
    /// in parallel mode.
    pub fn rfft_2d_with<F: Float>(
        &self,
        plan: &RfftPlan2D<F>,
        input: &[F],
        output: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.forward_with(input, output, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_rfft_2d_with(scheduler, plan, input, output, workspace, options.clone())
            }
        }
    }

    /// Execute an inverse 2D complex-to-real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `spectrum.len()` or `output.len()` does not match
    /// `plan.spectrum_shape()` / `plan.shape()`, or [`ParallelFftError::Cancelled`] if cancelled
    /// in parallel mode.
    pub fn irfft_2d<F: Float>(
        &self,
        plan: &RfftPlan2D<F>,
        spectrum: &[Complex<F>],
        output: &mut [F],
        normalization: Normalization,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                let mut ws = FftWorkspace::new();
                self.irfft_2d_with(plan, spectrum, output, normalization, &mut ws)
            }
            Self::Parallel { scheduler, options } => par_irfft_2d(
                scheduler,
                plan,
                spectrum,
                output,
                normalization,
                options.clone(),
            ),
        }
    }

    /// Execute an inverse 2D complex-to-real FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `spectrum.len()` or `output.len()` does not match
    /// `plan.spectrum_shape()` / `plan.shape()`, or [`ParallelFftError::Cancelled`] if cancelled
    /// in parallel mode.
    pub fn irfft_2d_with<F: Float>(
        &self,
        plan: &RfftPlan2D<F>,
        spectrum: &[Complex<F>],
        output: &mut [F],
        normalization: Normalization,
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                match normalization {
                    Normalization::Normalized => {
                        plan.inverse_normalized_with(spectrum, output, workspace)?;
                    }
                    Normalization::Unnormalized => {
                        plan.inverse_with(spectrum, output, workspace)?;
                    }
                    Normalization::Ortho => {
                        plan.inverse_with(spectrum, output, workspace)?;

                        if let Some(s) = normalization.scale_factor(Direction::Inverse, plan.len())
                        {
                            let sf = F::from_f64(s);

                            for v in output.iter_mut() {
                                *v *= sf;
                            }
                        }
                    }
                }

                Ok(())
            }
            Self::Parallel { scheduler, options } => par_irfft_2d_with(
                scheduler,
                plan,
                spectrum,
                output,
                normalization,
                workspace,
                options.clone(),
            ),
        }
    }

    /// Execute a 3D complex FFT in place.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn fft_3d<F: Float>(
        &self,
        plan: &FftPlan3D<F>,
        data: &mut [Complex<F>],
        direction: Direction,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.process_in_place(data, direction)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_fft_3d(scheduler, plan, data, direction, options.clone())
            }
        }
    }

    /// Execute a 3D complex FFT in place using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn fft_3d_with<F: Float>(
        &self,
        plan: &FftPlan3D<F>,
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
                par_fft_3d_with(scheduler, plan, data, direction, workspace, options.clone())
            }
        }
    }

    /// Execute a normalized inverse 3D complex FFT in place.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn ifft_3d_normalized<F: Float>(
        &self,
        plan: &FftPlan3D<F>,
        data: &mut [Complex<F>],
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.inverse_normalized_in_place(data)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_ifft_3d_normalized(scheduler, plan, data, options.clone())
            }
        }
    }

    /// Execute a normalized inverse 3D complex FFT in place using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn ifft_3d_normalized_with<F: Float>(
        &self,
        plan: &FftPlan3D<F>,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.inverse_normalized_with(data, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_ifft_3d_normalized_with(scheduler, plan, data, workspace, options.clone())
            }
        }
    }

    /// Execute a forward 3D real-to-complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
    /// `plan.shape()` / `plan.spectrum_shape()`, or [`ParallelFftError::Cancelled`] if cancelled
    /// in parallel mode.
    pub fn rfft_3d<F: Float>(
        &self,
        plan: &RfftPlan3D<F>,
        input: &[F],
        output: &mut [Complex<F>],
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                let mut ws = FftWorkspace::new();
                plan.forward_with(input, output, &mut ws)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_rfft_3d(scheduler, plan, input, output, options.clone())
            }
        }
    }

    /// Execute a forward 3D real-to-complex FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
    /// `plan.shape()` / `plan.spectrum_shape()`, or [`ParallelFftError::Cancelled`] if cancelled
    /// in parallel mode.
    pub fn rfft_3d_with<F: Float>(
        &self,
        plan: &RfftPlan3D<F>,
        input: &[F],
        output: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.forward_with(input, output, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_rfft_3d_with(scheduler, plan, input, output, workspace, options.clone())
            }
        }
    }

    /// Execute an inverse 3D complex-to-real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `spectrum.len()` or `output.len()` does not match
    /// `plan.spectrum_shape()` / `plan.shape()`, or [`ParallelFftError::Cancelled`] if cancelled
    /// in parallel mode.
    pub fn irfft_3d<F: Float>(
        &self,
        plan: &RfftPlan3D<F>,
        spectrum: &[Complex<F>],
        output: &mut [F],
        normalization: Normalization,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                let mut ws = FftWorkspace::new();
                self.irfft_3d_with(plan, spectrum, output, normalization, &mut ws)
            }
            Self::Parallel { scheduler, options } => par_irfft_3d(
                scheduler,
                plan,
                spectrum,
                output,
                normalization,
                options.clone(),
            ),
        }
    }

    /// Execute an inverse 3D complex-to-real FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `spectrum.len()` or `output.len()` does not match
    /// `plan.spectrum_shape()` / `plan.shape()`, or [`ParallelFftError::Cancelled`] if cancelled
    /// in parallel mode.
    pub fn irfft_3d_with<F: Float>(
        &self,
        plan: &RfftPlan3D<F>,
        spectrum: &[Complex<F>],
        output: &mut [F],
        normalization: Normalization,
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                match normalization {
                    Normalization::Normalized => {
                        plan.inverse_normalized_with(spectrum, output, workspace)?;
                    }
                    Normalization::Unnormalized => {
                        plan.inverse_with(spectrum, output, workspace)?;
                    }
                    Normalization::Ortho => {
                        plan.inverse_with(spectrum, output, workspace)?;

                        if let Some(s) = normalization.scale_factor(Direction::Inverse, plan.len())
                        {
                            let sf = F::from_f64(s);

                            for v in output.iter_mut() {
                                *v *= sf;
                            }
                        }
                    }
                }

                Ok(())
            }
            Self::Parallel { scheduler, options } => par_irfft_3d_with(
                scheduler,
                plan,
                spectrum,
                output,
                normalization,
                workspace,
                options.clone(),
            ),
        }
    }

    /// Execute an arbitrary-rank N-dimensional complex FFT in place.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn fft_nd<F: Float>(
        &self,
        plan: &FftPlanNd<F>,
        data: &mut [Complex<F>],
        direction: Direction,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.process_in_place(data, direction)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_fft_nd(scheduler, plan, data, direction, options.clone())
            }
        }
    }

    /// Execute an N-dimensional complex FFT in place using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn fft_nd_with<F: Float>(
        &self,
        plan: &FftPlanNd<F>,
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
                par_fft_nd_with(scheduler, plan, data, direction, workspace, options.clone())
            }
        }
    }

    /// Execute a normalized inverse N-dimensional complex FFT in place.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn ifft_nd_normalized<F: Float>(
        &self,
        plan: &FftPlanNd<F>,
        data: &mut [Complex<F>],
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.inverse_normalized_in_place(data)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_ifft_nd_normalized(scheduler, plan, data, options.clone())
            }
        }
    }

    /// Execute a normalized inverse N-dimensional complex FFT in place using [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn ifft_nd_normalized_with<F: Float>(
        &self,
        plan: &FftPlanNd<F>,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.inverse_normalized_with(data, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_ifft_nd_normalized_with(scheduler, plan, data, workspace, options.clone())
            }
        }
    }

    /// Execute a forward N-dimensional real-to-complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len() != plan.input_len()` or
    /// `output.len() != plan.spectrum_len()`, or [`ParallelFftError::Cancelled`] if cancelled
    /// in parallel mode.
    pub fn rfft_nd<F: Float>(
        &self,
        plan: &RfftPlanNd<F>,
        input: &[F],
        output: &mut [Complex<F>],
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                let mut ws = FftWorkspace::new();
                plan.forward_with(input, output, &mut ws)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_rfft_nd(scheduler, plan, input, output, options.clone())
            }
        }
    }

    /// Execute a forward N-dimensional real-to-complex FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `input.len() != plan.input_len()` or
    /// `output.len() != plan.spectrum_len()`, or [`ParallelFftError::Cancelled`] if cancelled
    /// in parallel mode.
    pub fn rfft_nd_with<F: Float>(
        &self,
        plan: &RfftPlanNd<F>,
        input: &[F],
        output: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.forward_with(input, output, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => {
                par_rfft_nd_with(scheduler, plan, input, output, workspace, options.clone())
            }
        }
    }

    /// Execute an inverse N-dimensional complex-to-real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `spectrum.len() != plan.spectrum_len()` or
    /// `output.len() != plan.input_len()`, or [`ParallelFftError::Cancelled`] if cancelled
    /// in parallel mode.
    pub fn irfft_nd<F: Float>(
        &self,
        plan: &RfftPlanNd<F>,
        spectrum: &[Complex<F>],
        output: &mut [F],
        normalization: Normalization,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                let mut ws = FftWorkspace::new();
                self.irfft_nd_with(plan, spectrum, output, normalization, &mut ws)
            }
            Self::Parallel { scheduler, options } => par_irfft_nd(
                scheduler,
                plan,
                spectrum,
                output,
                normalization,
                options.clone(),
            ),
        }
    }

    /// Execute an inverse N-dimensional complex-to-real FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `spectrum.len() != plan.spectrum_len()` or
    /// `output.len() != plan.input_len()`, or [`ParallelFftError::Cancelled`] if cancelled
    /// in parallel mode.
    pub fn irfft_nd_with<F: Float>(
        &self,
        plan: &RfftPlanNd<F>,
        spectrum: &[Complex<F>],
        output: &mut [F],
        normalization: Normalization,
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                match normalization {
                    Normalization::Normalized => {
                        plan.inverse_normalized_with(spectrum, output, workspace)?;
                    }
                    Normalization::Unnormalized => {
                        plan.inverse_with(spectrum, output, workspace)?;
                    }
                    Normalization::Ortho => {
                        plan.inverse_with(spectrum, output, workspace)?;

                        if let Some(s) = normalization.scale_factor(Direction::Inverse, plan.len())
                        {
                            let sf = F::from_f64(s);

                            for v in output.iter_mut() {
                                *v *= sf;
                            }
                        }
                    }
                }

                Ok(())
            }
            Self::Parallel { scheduler, options } => par_irfft_nd_with(
                scheduler,
                plan,
                spectrum,
                output,
                normalization,
                workspace,
                options.clone(),
            ),
        }
    }
}
