use broomstick_complex::Complex;
use broomstick_core::Float;
use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
use furrier_core::{FftError, FftWorkspace};
use furrier_spectral::{ApftPlan, SpectralError};

use super::PAR_SPECTRAL_WORK_THRESHOLD;
use crate::{ParallelFftError, check_cancelled};

/// Parallel batched Almost-Periodic Fourier Transform synthesis (`specs -> samples_out`)
/// distributing independent HB waveforms across `scheduler`.
///
/// # Errors
///
/// Returns [`ParallelFftError::Spectral`] on slice length mismatch or
/// [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_apft_freq_to_time_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &ApftPlan,
    specs: &[Complex<F>],
    samples_out: &mut [F],
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let h = plan.num_tones();
    let ns = plan.num_samples();

    if !specs.len().is_multiple_of(h) {
        return Err(SpectralError::LengthMismatch {
            expected: (specs.len() / h + 1) * h,
            actual: specs.len(),
        }
        .into());
    }

    let batch = specs.len() / h;
    let expected_out = batch.checked_mul(ns).ok_or(FftError::SizeOverflow)?;

    if samples_out.len() != expected_out {
        return Err(SpectralError::LengthMismatch {
            expected: expected_out,
            actual: samples_out.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&dispatch_opts)?;

    let work = batch
        .saturating_mul(ns)
        .saturating_mul(plan.num_real_coeffs());

    if batch <= 1 || work < PAR_SPECTRAL_WORK_THRESHOLD {
        let mut ws = FftWorkspace::new();
        plan.freq_to_time_batch_with(specs, samples_out, &mut ws)?;
        return Ok(());
    }

    let req = plan.scratch_req();

    scheduler
        .dispatch(dispatch_opts)
        .scratch(req)
        .for_each_chunks_mut(samples_out, ns, |b, out_lane, ctx| {
            let in_lane = &specs[b * h..(b + 1) * h];

            plan.freq_to_time_with_stack(in_lane, out_lane, ctx.stack)
                .expect("validated APFT batch lane lengths and scratch");
        })?;

    Ok(())
}

/// Parallel batched Almost-Periodic Fourier Transform analysis (`samples -> specs_out`)
/// distributing independent HB waveforms across `scheduler`.
///
/// # Errors
///
/// Returns [`ParallelFftError::Spectral`] on slice length mismatch or
/// [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_apft_time_to_freq_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &ApftPlan,
    samples: &[F],
    specs_out: &mut [Complex<F>],
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let h = plan.num_tones();
    let ns = plan.num_samples();

    if !samples.len().is_multiple_of(ns) {
        return Err(SpectralError::LengthMismatch {
            expected: (samples.len() / ns + 1) * ns,
            actual: samples.len(),
        }
        .into());
    }

    let batch = samples.len() / ns;
    let expected_out = batch.checked_mul(h).ok_or(FftError::SizeOverflow)?;

    if specs_out.len() != expected_out {
        return Err(SpectralError::LengthMismatch {
            expected: expected_out,
            actual: specs_out.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&dispatch_opts)?;

    let work = batch
        .saturating_mul(ns)
        .saturating_mul(plan.num_real_coeffs());

    if batch <= 1 || work < PAR_SPECTRAL_WORK_THRESHOLD {
        let mut ws = FftWorkspace::new();
        plan.time_to_freq_batch_with(samples, specs_out, &mut ws)?;
        return Ok(());
    }

    let req = plan.scratch_req();

    scheduler
        .dispatch(dispatch_opts)
        .scratch(req)
        .for_each_chunks_mut(specs_out, h, |b, out_lane, ctx| {
            let in_lane = &samples[b * ns..(b + 1) * ns];

            plan.time_to_freq_with_stack(in_lane, out_lane, ctx.stack)
                .expect("validated APFT batch lane lengths and scratch");
        })?;

    Ok(())
}
