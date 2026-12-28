use broomstick_complex::Complex;
use broomstick_core::Float;
use furrier_core::{Direction, FftWorkspace, NufftPlan1D, NufftPlan2D, NufftPlan3D};

use super::FftExecutor;
use crate::ParallelFftError;
use crate::nufft::{
    par_nufft_1d_type1_with, par_nufft_1d_type2_with, par_nufft_2d_type1_with,
    par_nufft_2d_type2_with, par_nufft_3d_type1_with, par_nufft_3d_type2_with,
};

impl<'a> FftExecutor<'a> {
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
}
