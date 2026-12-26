use broomstick_complex::Complex;
use broomstick_core::Float;
use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
use furrier_core::{
    CztPlan, DctPlan, DctPlan2D, Direction, DstPlan, DstPlan2D, FftError, FftPlan, FftPlan2D,
    FftPlan3D, FftPlanNd, FftWorkspace, Normalization, NufftPlan1D, NufftPlan2D, NufftPlan3D,
    RfftPlan, RfftPlan2D, RfftPlan3D, RfftPlanNd,
};

use crate::ParallelFftError;
use crate::batch::{
    par_czt_batch_with, par_czt_real_batch_with, par_dct_batch_with, par_dst_batch_with,
    par_fft_batch_with, par_ifft_normalized_batch_with, par_irfft_batch_with, par_rfft_batch_with,
};
use crate::fft1d::{
    par_fft_1d, par_fft_1d_with, par_ifft_1d_normalized, par_ifft_1d_normalized_with,
};
use crate::grid_nd::{
    par_fft_nd, par_fft_nd_with, par_ifft_nd_normalized, par_ifft_nd_normalized_with, par_irfft_nd,
    par_irfft_nd_with, par_rfft_nd, par_rfft_nd_with,
};
use crate::grid2d::{
    par_dct_2d, par_dct_2d_in_place, par_dct_2d_in_place_with, par_dct_2d_with, par_dst_2d,
    par_dst_2d_in_place, par_dst_2d_in_place_with, par_dst_2d_with, par_fft_2d, par_fft_2d_with,
    par_ifft_2d_normalized, par_ifft_2d_normalized_with, par_irfft_2d, par_irfft_2d_with,
    par_rfft_2d, par_rfft_2d_with,
};
use crate::grid3d::{
    par_fft_3d, par_fft_3d_with, par_ifft_3d_normalized, par_ifft_3d_normalized_with, par_irfft_3d,
    par_irfft_3d_with, par_rfft_3d, par_rfft_3d_with,
};
use crate::nufft::{
    par_nufft_1d_type1_with, par_nufft_1d_type2_with, par_nufft_2d_type1_with,
    par_nufft_2d_type2_with, par_nufft_3d_type1_with, par_nufft_3d_type2_with,
};

/// Unified serial-or-parallel FFT execution strategy.
///
/// Write transform pipelines once against `&FftExecutor<'_>` and switch between single-threaded
/// execution ([`FftExecutor::Seq`]) and [`WorkScheduler`]-backed parallelism
/// ([`FftExecutor::Parallel`]) at runtime without duplicating call sites.
///
/// Use the `*_with` methods to pass a reusable [`FftWorkspace`] and avoid scratch heap
/// allocations in both sequential and parallel modes.
///
/// ```rust
/// use furrier_core::{Complex64, Direction, FftPlan2D, FftWorkspace};
/// use furrier_parallel::{DispatchOptions, FftExecutor};
///
/// let plan = FftPlan2D::<f64>::new(16, 16).unwrap();
/// let mut data = vec![Complex64::new(1.0, 0.0); 16 * 16];
/// let mut ws = FftWorkspace::new();
///
/// let exec = FftExecutor::global_parallel(DispatchOptions::interactive());
/// exec.fft_2d_with(&plan, &mut data, Direction::Forward, &mut ws).unwrap();
/// exec.ifft_2d_normalized_with(&plan, &mut data, &mut ws).unwrap();
/// assert!((data[0].re - 1.0).abs() < 1e-12);
/// ```
#[derive(Clone)]
pub enum FftExecutor<'a> {
    /// Execute sequentially on the calling thread.
    Seq,

    /// Dispatch across a [`WorkScheduler`] with the given [`DispatchOptions`].
    Parallel {
        /// Scheduler pool executing parallel stages.
        scheduler: &'a WorkScheduler,
        /// Dispatch priority, cancellation token, and scheduling options.
        options: DispatchOptions,
    },
}

impl<'a> FftExecutor<'a> {
    /// Create a sequential executor.
    #[must_use]
    #[inline]
    pub const fn seq() -> Self {
        Self::Seq
    }

    /// Create a parallel executor bound to `scheduler` and `options`.
    #[must_use]
    #[inline]
    pub const fn parallel(scheduler: &'a WorkScheduler, options: DispatchOptions) -> Self {
        Self::Parallel { scheduler, options }
    }

    /// Create a parallel executor bound to [`WorkScheduler::global`].
    #[must_use]
    #[inline]
    pub fn global_parallel(options: DispatchOptions) -> FftExecutor<'static> {
        FftExecutor::Parallel {
            scheduler: WorkScheduler::global(),
            options,
        }
    }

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
                        plan.inverse_normalized_with(spectrum, output, workspace)?
                    }
                    Normalization::Unnormalized => {
                        plan.inverse_with(spectrum, output, workspace)?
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
                        plan.inverse_normalized_with(spectrum, output, workspace)?
                    }
                    Normalization::Unnormalized => {
                        plan.inverse_with(spectrum, output, workspace)?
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
                        plan.inverse_normalized_with(spectrum, output, workspace)?
                    }
                    Normalization::Unnormalized => {
                        plan.inverse_with(spectrum, output, workspace)?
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

    /// Compute Welch PSD either sequentially or in parallel using a precomputed [`furrier_spectral::WelchPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Spectral`] if `sample_rate_hz` is non-positive or non-finite,
    /// or if `samples.len()` is shorter than `plan.options().segment_len`; or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    #[cfg(feature = "spectral")]
    pub fn welch<F: Float>(
        &self,
        plan: &furrier_spectral::WelchPlan<F>,
        samples: &[F],
        sample_rate_hz: F,
    ) -> Result<furrier_spectral::PsdReport<F>, ParallelFftError> {
        match self {
            Self::Seq => Ok(plan.welch(samples, sample_rate_hz)?),
            Self::Parallel { scheduler, options } => crate::spectral::par_welch(
                scheduler,
                plan,
                samples,
                sample_rate_hz,
                options.clone(),
            ),
        }
    }

    /// Compute cross-spectral density `P_xy(f)` either sequentially or in parallel.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Spectral`] if `x.len() != y.len()`, `sample_rate_hz` is
    /// non-positive or non-finite, or the signals are shorter than `plan.options().segment_len`;
    /// or [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    #[cfg(feature = "spectral")]
    pub fn csd<F: Float>(
        &self,
        plan: &furrier_spectral::WelchPlan<F>,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
    ) -> Result<furrier_spectral::CsdReport<F>, ParallelFftError> {
        match self {
            Self::Seq => Ok(plan.csd(x, y, sample_rate_hz)?),
            Self::Parallel { scheduler, options } => {
                crate::spectral::par_csd(scheduler, plan, x, y, sample_rate_hz, options.clone())
            }
        }
    }

    /// Compute magnitude-squared coherence `C_xy(f)` either sequentially or in parallel.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Spectral`] if `x.len() != y.len()`, `sample_rate_hz` is
    /// non-positive or non-finite, or the signals are shorter than `plan.options().segment_len`;
    /// or [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    #[cfg(feature = "spectral")]
    pub fn coherence<F: Float>(
        &self,
        plan: &furrier_spectral::WelchPlan<F>,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
    ) -> Result<furrier_spectral::CoherenceReport<F>, ParallelFftError> {
        match self {
            Self::Seq => Ok(plan.coherence(x, y, sample_rate_hz)?),
            Self::Parallel { scheduler, options } => crate::spectral::par_coherence(
                scheduler,
                plan,
                x,
                y,
                sample_rate_hz,
                options.clone(),
            ),
        }
    }

    /// Compute empirical transfer function `H(f) = P_xy(f) / P_xx(f)` either sequentially or in parallel.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Spectral`] if `x.len() != y.len()`, `sample_rate_hz` is
    /// non-positive or non-finite, or the signals are shorter than `plan.options().segment_len`;
    /// or [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    #[cfg(feature = "spectral")]
    pub fn tfestimate<F: Float>(
        &self,
        plan: &furrier_spectral::WelchPlan<F>,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
    ) -> Result<furrier_spectral::TransferFunctionReport<F>, ParallelFftError> {
        match self {
            Self::Seq => Ok(plan.tfestimate(x, y, sample_rate_hz)?),
            Self::Parallel { scheduler, options } => crate::spectral::par_tfestimate(
                scheduler,
                plan,
                x,
                y,
                sample_rate_hz,
                options.clone(),
            ),
        }
    }

    /// Compute STFT either sequentially or in parallel.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Spectral`] if `sample_rate_hz` is non-positive or non-finite,
    /// or if `signal` is empty; or [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    #[cfg(feature = "spectral")]
    pub fn stft<F: Float>(
        &self,
        plan: &furrier_spectral::StftPlan<F>,
        signal: &[F],
        sample_rate_hz: F,
    ) -> Result<furrier_spectral::StftReport<F>, ParallelFftError> {
        match self {
            Self::Seq => Ok(plan.stft(signal, sample_rate_hz)?),
            Self::Parallel { scheduler, options } => {
                crate::spectral::par_stft(scheduler, plan, signal, sample_rate_hz, options.clone())
            }
        }
    }

    /// Execute a contiguous batch of inverse 1-tone or 2-tone real torus transforms.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `specs.len()` is not a multiple of
    /// `plan.num_tones()`, the expected output length overflows `usize`, or `out_samples.len()`
    /// does not match `batch * plan.num_samples()`; [`ParallelFftError::Spectral`] if an
    /// underlying torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled in
    /// parallel mode.
    #[cfg(feature = "spectral")]
    pub fn torus_ifft_batch<F: Float>(
        &self,
        plan: &furrier_spectral::RealTorusPlan<F>,
        specs: &[Complex<F>],
        out_samples: &mut [F],
    ) -> Result<(), ParallelFftError> {
        let mut ws = FftWorkspace::new();
        self.torus_ifft_batch_with(plan, specs, out_samples, &mut ws)
    }

    /// Execute a contiguous batch of inverse 1-tone or 2-tone real torus transforms reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `specs.len()` is not a multiple of
    /// `plan.num_tones()`, the expected output length overflows `usize`, or `out_samples.len()`
    /// does not match `batch * plan.num_samples()`; [`ParallelFftError::Spectral`] if an
    /// underlying torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled in
    /// parallel mode.
    #[cfg(feature = "spectral")]
    pub fn torus_ifft_batch_with<F: Float>(
        &self,
        plan: &furrier_spectral::RealTorusPlan<F>,
        specs: &[Complex<F>],
        out_samples: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                let num_tones = plan.num_tones();
                let num_samples = plan.num_samples();

                if !specs.len().is_multiple_of(num_tones) {
                    return Err(FftError::BatchLengthMismatch {
                        stride: num_tones,
                        actual: specs.len(),
                    }
                    .into());
                }

                let batch = specs.len() / num_tones;
                let expected_out = batch
                    .checked_mul(num_samples)
                    .ok_or(FftError::SizeOverflow)?;

                if out_samples.len() != expected_out {
                    return Err(FftError::LengthMismatch {
                        expected: expected_out,
                        actual: out_samples.len(),
                    }
                    .into());
                }

                let stack = workspace.stack_for(plan.scratch_req());
                for (spec, out) in specs
                    .chunks_exact(num_tones)
                    .zip(out_samples.chunks_exact_mut(num_samples))
                {
                    plan.ifft_real_with_stack(spec, out, stack)?;
                }

                Ok(())
            }
            Self::Parallel { scheduler, options } => crate::spectral::par_torus_ifft_batch_with(
                scheduler,
                plan,
                specs,
                out_samples,
                workspace,
                options.clone(),
            ),
        }
    }

    /// Execute a contiguous batch of forward 1-tone or 2-tone real torus transforms.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `samples.len()` is not a multiple of
    /// `plan.num_samples()`, the expected output length overflows `usize`, or `out_specs.len()`
    /// does not match `batch * plan.num_tones()`; [`ParallelFftError::Spectral`] if an
    /// underlying torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled in
    /// parallel mode.
    #[cfg(feature = "spectral")]
    pub fn torus_fft_batch<F: Float>(
        &self,
        plan: &furrier_spectral::RealTorusPlan<F>,
        samples: &[F],
        out_specs: &mut [Complex<F>],
    ) -> Result<(), ParallelFftError> {
        let mut ws = FftWorkspace::new();
        self.torus_fft_batch_with(plan, samples, out_specs, &mut ws)
    }

    /// Execute a contiguous batch of forward 1-tone or 2-tone real torus transforms reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `samples.len()` is not a multiple of
    /// `plan.num_samples()`, the expected output length overflows `usize`, or `out_specs.len()`
    /// does not match `batch * plan.num_tones()`; [`ParallelFftError::Spectral`] if an
    /// underlying torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled in
    /// parallel mode.
    #[cfg(feature = "spectral")]
    pub fn torus_fft_batch_with<F: Float>(
        &self,
        plan: &furrier_spectral::RealTorusPlan<F>,
        samples: &[F],
        out_specs: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                let num_tones = plan.num_tones();
                let num_samples = plan.num_samples();

                if !samples.len().is_multiple_of(num_samples) {
                    return Err(FftError::BatchLengthMismatch {
                        stride: num_samples,
                        actual: samples.len(),
                    }
                    .into());
                }

                let batch = samples.len() / num_samples;
                let expected_out = batch.checked_mul(num_tones).ok_or(FftError::SizeOverflow)?;

                if out_specs.len() != expected_out {
                    return Err(FftError::LengthMismatch {
                        expected: expected_out,
                        actual: out_specs.len(),
                    }
                    .into());
                }

                let stack = workspace.stack_for(plan.scratch_req());
                for (samp, spec) in samples
                    .chunks_exact(num_samples)
                    .zip(out_specs.chunks_exact_mut(num_tones))
                {
                    plan.fft_real_with_stack(samp, spec, stack)?;
                }

                Ok(())
            }
            Self::Parallel { scheduler, options } => crate::spectral::par_torus_fft_batch_with(
                scheduler,
                plan,
                samples,
                out_specs,
                workspace,
                options.clone(),
            ),
        }
    }

    /// Execute a contiguous batch of inverse N-dimensional real torus transforms.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `specs.len()` is not a multiple of
    /// `plan.num_tones()`, the expected output length overflows `usize`, or `out_samples.len()`
    /// does not match `batch * plan.num_samples()`; [`ParallelFftError::Spectral`] if an
    /// underlying torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled in
    /// parallel mode.
    #[cfg(feature = "spectral")]
    pub fn torus_nd_ifft_batch<F: Float>(
        &self,
        plan: &furrier_spectral::RealTorusPlanNd<F>,
        specs: &[Complex<F>],
        out_samples: &mut [F],
    ) -> Result<(), ParallelFftError> {
        let mut ws = FftWorkspace::new();
        self.torus_nd_ifft_batch_with(plan, specs, out_samples, &mut ws)
    }

    /// Execute a contiguous batch of inverse N-dimensional real torus transforms reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `specs.len()` is not a multiple of
    /// `plan.num_tones()`, the expected output length overflows `usize`, or `out_samples.len()`
    /// does not match `batch * plan.num_samples()`; [`ParallelFftError::Spectral`] if an
    /// underlying torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled in
    /// parallel mode.
    #[cfg(feature = "spectral")]
    pub fn torus_nd_ifft_batch_with<F: Float>(
        &self,
        plan: &furrier_spectral::RealTorusPlanNd<F>,
        specs: &[Complex<F>],
        out_samples: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                let num_tones = plan.num_tones();
                let num_samples = plan.num_samples();

                if !specs.len().is_multiple_of(num_tones) {
                    return Err(FftError::BatchLengthMismatch {
                        stride: num_tones,
                        actual: specs.len(),
                    }
                    .into());
                }

                let batch = specs.len() / num_tones;
                let expected_out = batch
                    .checked_mul(num_samples)
                    .ok_or(FftError::SizeOverflow)?;

                if out_samples.len() != expected_out {
                    return Err(FftError::LengthMismatch {
                        expected: expected_out,
                        actual: out_samples.len(),
                    }
                    .into());
                }

                let stack = workspace.stack_for(plan.scratch_req());
                for (spec, out) in specs
                    .chunks_exact(num_tones)
                    .zip(out_samples.chunks_exact_mut(num_samples))
                {
                    plan.ifft_real_with_stack(spec, out, stack)?;
                }

                Ok(())
            }
            Self::Parallel { scheduler, options } => crate::spectral::par_torus_nd_ifft_batch_with(
                scheduler,
                plan,
                specs,
                out_samples,
                workspace,
                options.clone(),
            ),
        }
    }

    /// Execute a contiguous batch of forward N-dimensional real torus transforms.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `samples.len()` is not a multiple of
    /// `plan.num_samples()`, the expected output length overflows `usize`, or `out_specs.len()`
    /// does not match `batch * plan.num_tones()`; [`ParallelFftError::Spectral`] if an
    /// underlying torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled in
    /// parallel mode.
    #[cfg(feature = "spectral")]
    pub fn torus_nd_fft_batch<F: Float>(
        &self,
        plan: &furrier_spectral::RealTorusPlanNd<F>,
        samples: &[F],
        out_specs: &mut [Complex<F>],
    ) -> Result<(), ParallelFftError> {
        let mut ws = FftWorkspace::new();
        self.torus_nd_fft_batch_with(plan, samples, out_specs, &mut ws)
    }

    /// Execute a contiguous batch of forward N-dimensional real torus transforms reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `samples.len()` is not a multiple of
    /// `plan.num_samples()`, the expected output length overflows `usize`, or `out_specs.len()`
    /// does not match `batch * plan.num_tones()`; [`ParallelFftError::Spectral`] if an
    /// underlying torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled in
    /// parallel mode.
    #[cfg(feature = "spectral")]
    pub fn torus_nd_fft_batch_with<F: Float>(
        &self,
        plan: &furrier_spectral::RealTorusPlanNd<F>,
        samples: &[F],
        out_specs: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                let num_tones = plan.num_tones();
                let num_samples = plan.num_samples();

                if !samples.len().is_multiple_of(num_samples) {
                    return Err(FftError::BatchLengthMismatch {
                        stride: num_samples,
                        actual: samples.len(),
                    }
                    .into());
                }

                let batch = samples.len() / num_samples;
                let expected_out = batch.checked_mul(num_tones).ok_or(FftError::SizeOverflow)?;

                if out_specs.len() != expected_out {
                    return Err(FftError::LengthMismatch {
                        expected: expected_out,
                        actual: out_specs.len(),
                    }
                    .into());
                }

                let stack = workspace.stack_for(plan.scratch_req());
                for (samp, spec) in samples
                    .chunks_exact(num_samples)
                    .zip(out_specs.chunks_exact_mut(num_tones))
                {
                    plan.fft_real_with_stack(samp, spec, stack)?;
                }

                Ok(())
            }
            Self::Parallel { scheduler, options } => crate::spectral::par_torus_nd_fft_batch_with(
                scheduler,
                plan,
                samples,
                out_specs,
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

    /// Execute a 1D Type-1 NUFFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `x.len() != strengths.len()`,
    /// `output.len() != plan.num_modes()`, or any coordinate in `x` is non-finite; or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn nufft_1d_type1_with<F: Float>(
        &self,
        plan: &NufftPlan1D<F>,
        x: &[F],
        strengths: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.type1_with(x, strengths, output, direction, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => par_nufft_1d_type1_with(
                scheduler,
                plan,
                x,
                strengths,
                output,
                direction,
                workspace,
                options.clone(),
            ),
        }
    }

    /// Execute a 1D Type-2 NUFFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `modes.len() != plan.num_modes()`,
    /// `output.len() != x.len()`, or any coordinate in `x` is non-finite; or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    pub fn nufft_1d_type2_with<F: Float>(
        &self,
        plan: &NufftPlan1D<F>,
        x: &[F],
        modes: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.type2_with(x, modes, output, direction, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => par_nufft_1d_type2_with(
                scheduler,
                plan,
                x,
                modes,
                output,
                direction,
                workspace,
                options.clone(),
            ),
        }
    }

    /// Execute a 2D Type-1 NUFFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `x`, `y`, and `strengths` differ in length,
    /// `output.len() != plan.num_modes()`, or any coordinate in `x` or `y` is non-finite; or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    #[allow(clippy::too_many_arguments)]
    pub fn nufft_2d_type1_with<F: Float>(
        &self,
        plan: &NufftPlan2D<F>,
        x: &[F],
        y: &[F],
        strengths: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.type1_with(x, y, strengths, output, direction, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => par_nufft_2d_type1_with(
                scheduler,
                plan,
                x,
                y,
                strengths,
                output,
                direction,
                workspace,
                options.clone(),
            ),
        }
    }

    /// Execute a 2D Type-2 NUFFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `x`, `y`, and `output` differ in length,
    /// `modes.len() != plan.num_modes()`, or any coordinate in `x` or `y` is non-finite; or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    #[allow(clippy::too_many_arguments)]
    pub fn nufft_2d_type2_with<F: Float>(
        &self,
        plan: &NufftPlan2D<F>,
        x: &[F],
        y: &[F],
        modes: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.type2_with(x, y, modes, output, direction, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => par_nufft_2d_type2_with(
                scheduler,
                plan,
                x,
                y,
                modes,
                output,
                direction,
                workspace,
                options.clone(),
            ),
        }
    }

    /// Execute a 3D Type-1 NUFFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `x`, `y`, `z`, and `strengths` differ in length,
    /// `output.len() != plan.num_modes()`, or any coordinate in `x`, `y`, or `z` is non-finite;
    /// or [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    #[allow(clippy::too_many_arguments)]
    pub fn nufft_3d_type1_with<F: Float>(
        &self,
        plan: &NufftPlan3D<F>,
        x: &[F],
        y: &[F],
        z: &[F],
        strengths: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.type1_with(x, y, z, strengths, output, direction, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => par_nufft_3d_type1_with(
                scheduler,
                plan,
                x,
                y,
                z,
                strengths,
                output,
                direction,
                workspace,
                options.clone(),
            ),
        }
    }

    /// Execute a 3D Type-2 NUFFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Fft`] if `x`, `y`, `z`, and `output` differ in length,
    /// `modes.len() != plan.num_modes()`, or any coordinate in `x`, `y`, or `z` is non-finite;
    /// or [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    #[allow(clippy::too_many_arguments)]
    pub fn nufft_3d_type2_with<F: Float>(
        &self,
        plan: &NufftPlan3D<F>,
        x: &[F],
        y: &[F],
        z: &[F],
        modes: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), ParallelFftError> {
        match self {
            Self::Seq => {
                plan.type2_with(x, y, z, modes, output, direction, workspace)?;
                Ok(())
            }
            Self::Parallel { scheduler, options } => par_nufft_3d_type2_with(
                scheduler,
                plan,
                x,
                y,
                z,
                modes,
                output,
                direction,
                workspace,
                options.clone(),
            ),
        }
    }

    /// Execute a 2D linear FFT convolution either sequentially or in parallel.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Spectral`] if either shape contains a zero dimension or
    /// `a.len()` / `b.len()` does not match `a_shape` / `b_shape`; [`ParallelFftError::Fft`] if
    /// the padded FFT dimensions overflow `usize` or internal FFT planning/execution fails; or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
    #[cfg(feature = "spectral")]
    pub fn convolve_fft_2d<F: Float>(
        &self,
        a: &[F],
        a_shape: (usize, usize),
        b: &[F],
        b_shape: (usize, usize),
        mode: furrier_spectral::ConvolveMode,
    ) -> Result<(Vec<F>, (usize, usize)), ParallelFftError> {
        match self {
            Self::Seq => Ok(furrier_spectral::convolve_fft_2d(
                a, a_shape, b, b_shape, mode,
            )?),
            Self::Parallel { scheduler, options } => crate::spectral::par_convolve_fft_2d(
                scheduler,
                a,
                a_shape,
                b,
                b_shape,
                mode,
                options.clone(),
            ),
        }
    }
}
