use broomstick_complex::Complex;
use broomstick_core::Float;
use furrier_core::{FftError, FftWorkspace};

use super::FftExecutor;
use crate::ParallelFftError;

impl<'a> FftExecutor<'a> {
    /// Compute Welch PSD either sequentially or in parallel using a precomputed [`furrier_spectral::WelchPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Spectral`] if `sample_rate_hz` is non-positive or non-finite,
    /// or if `samples.len()` is shorter than `plan.options().segment_len`; or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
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

    /// Execute a 2D linear FFT convolution either sequentially or in parallel.
    ///
    /// # Errors
    ///
    /// Returns [`ParallelFftError::Spectral`] if either shape contains a zero dimension or
    /// `a.len()` / `b.len()` does not match `a_shape` / `b_shape`; [`ParallelFftError::Fft`] if
    /// the padded FFT dimensions overflow `usize` or internal FFT planning/execution fails; or
    /// [`ParallelFftError::Cancelled`] if cancelled in parallel mode.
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
