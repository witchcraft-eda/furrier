use broomstick_complex::Complex;
use broomstick_core::Float;
use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
use furrier_core::{FftError, FftWorkspace, MemStack};
use furrier_spectral::{RealTorusPlan, RealTorusPlanNd};

use crate::{ParallelFftError, check_cancelled, par_1d_batch_threshold};

/// Parallel batched inverse real torus synthesis (`batch * num_tones -> batch * num_samples`)
/// for a 1-tone or 2-tone [`RealTorusPlan`], reusing caller-owned `stack` scratch on the serial path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `specs.len()` is not a multiple of `plan.num_tones()`,
/// the expected output length overflows `usize`, or `out_samples.len()` does not match
/// `batch * plan.num_samples()`; [`ParallelFftError::Spectral`] if an underlying torus
/// transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_ifft_batch_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlan<F>,
    specs: &[Complex<F>],
    out_samples: &mut [F],
    stack: &mut MemStack,
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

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

    if batch == 0 {
        return Ok(());
    }

    if batch == 1 || expected_out < par_1d_batch_threshold() {
        for (spec, out) in specs
            .chunks_exact(num_tones)
            .zip(out_samples.chunks_exact_mut(num_samples))
        {
            plan.ifft_real_with_stack(spec, out, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(dispatch_opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(out_samples, num_samples, |b, out_slice, ctx| {
            let spec = &specs[b * num_tones..(b + 1) * num_tones];

            plan.ifft_real_with_stack(spec, out_slice, ctx.stack)
                .expect("validated torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched inverse real torus synthesis reusing `workspace` on the serial path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `specs.len()` is not a multiple of `plan.num_tones()`,
/// the expected output length overflows `usize`, or `out_samples.len()` does not match
/// `batch * plan.num_samples()`; [`ParallelFftError::Spectral`] if an underlying torus
/// transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_ifft_batch_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlan<F>,
    specs: &[Complex<F>],
    out_samples: &mut [F],
    workspace: &mut FftWorkspace,
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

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

    if batch == 0 {
        return Ok(());
    }

    if batch == 1 || expected_out < par_1d_batch_threshold() {
        let stack = workspace.stack_for(plan.scratch_req());

        for (spec, out) in specs
            .chunks_exact(num_tones)
            .zip(out_samples.chunks_exact_mut(num_samples))
        {
            plan.ifft_real_with_stack(spec, out, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(dispatch_opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(out_samples, num_samples, |b, out_slice, ctx| {
            let spec = &specs[b * num_tones..(b + 1) * num_tones];

            plan.ifft_real_with_stack(spec, out_slice, ctx.stack)
                .expect("validated torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched inverse real torus synthesis (`batch * num_tones -> batch * num_samples`)
/// for a 1-tone or 2-tone [`RealTorusPlan`].
///
/// Designed for Harmonic Balance residual and matrix-free Jacobian matvecs transforming
/// multiple nonlinear-active circuit nodes simultaneously across worker threads.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `specs.len()` is not a multiple of `plan.num_tones()`,
/// the expected output length overflows `usize`, or `out_samples.len()` does not match
/// `batch * plan.num_samples()`; [`ParallelFftError::Spectral`] if an underlying torus
/// transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_ifft_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlan<F>,
    specs: &[Complex<F>],
    out_samples: &mut [F],
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut ws = FftWorkspace::new();
    par_torus_ifft_batch_with(scheduler, plan, specs, out_samples, &mut ws, dispatch_opts)
}

/// Parallel batched forward real torus analysis (`batch * num_samples -> batch * num_tones`)
/// for a 1-tone or 2-tone [`RealTorusPlan`], reusing caller-owned `stack` scratch on the serial path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `samples.len()` is not a multiple of
/// `plan.num_samples()`, the expected output length overflows `usize`, or `out_specs.len()`
/// does not match `batch * plan.num_tones()`; [`ParallelFftError::Spectral`] if an underlying
/// torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_fft_batch_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlan<F>,
    samples: &[F],
    out_specs: &mut [Complex<F>],
    stack: &mut MemStack,
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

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

    if batch == 0 {
        return Ok(());
    }

    if batch == 1 || samples.len() < par_1d_batch_threshold() {
        for (samp, spec) in samples
            .chunks_exact(num_samples)
            .zip(out_specs.chunks_exact_mut(num_tones))
        {
            plan.fft_real_with_stack(samp, spec, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(dispatch_opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(out_specs, num_tones, |b, spec_slice, ctx| {
            let samp = &samples[b * num_samples..(b + 1) * num_samples];

            plan.fft_real_with_stack(samp, spec_slice, ctx.stack)
                .expect("validated torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched forward real torus analysis reusing `workspace` on the serial path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `samples.len()` is not a multiple of
/// `plan.num_samples()`, the expected output length overflows `usize`, or `out_specs.len()`
/// does not match `batch * plan.num_tones()`; [`ParallelFftError::Spectral`] if an underlying
/// torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_fft_batch_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlan<F>,
    samples: &[F],
    out_specs: &mut [Complex<F>],
    workspace: &mut FftWorkspace,
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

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

    if batch == 0 {
        return Ok(());
    }

    if batch == 1 || samples.len() < par_1d_batch_threshold() {
        let stack = workspace.stack_for(plan.scratch_req());

        for (samp, spec) in samples
            .chunks_exact(num_samples)
            .zip(out_specs.chunks_exact_mut(num_tones))
        {
            plan.fft_real_with_stack(samp, spec, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(dispatch_opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(out_specs, num_tones, |b, spec_slice, ctx| {
            let samp = &samples[b * num_samples..(b + 1) * num_samples];

            plan.fft_real_with_stack(samp, spec_slice, ctx.stack)
                .expect("validated torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched forward real torus analysis (`batch * num_samples -> batch * num_tones`)
/// for a 1-tone or 2-tone [`RealTorusPlan`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `samples.len()` is not a multiple of
/// `plan.num_samples()`, the expected output length overflows `usize`, or `out_specs.len()`
/// does not match `batch * plan.num_tones()`; [`ParallelFftError::Spectral`] if an underlying
/// torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_fft_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlan<F>,
    samples: &[F],
    out_specs: &mut [Complex<F>],
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut ws = FftWorkspace::new();
    par_torus_fft_batch_with(scheduler, plan, samples, out_specs, &mut ws, dispatch_opts)
}

/// Parallel batched inverse N-dimensional real torus synthesis reusing caller-owned `stack` scratch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `specs.len()` is not a multiple of `plan.num_tones()`,
/// the expected output length overflows `usize`, or `out_samples.len()` does not match
/// `batch * plan.num_samples()`; [`ParallelFftError::Spectral`] if an underlying torus
/// transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_nd_ifft_batch_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlanNd<F>,
    specs: &[Complex<F>],
    out_samples: &mut [F],
    stack: &mut MemStack,
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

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

    if batch == 0 {
        return Ok(());
    }

    if batch == 1 || expected_out < par_1d_batch_threshold() {
        for (spec, out) in specs
            .chunks_exact(num_tones)
            .zip(out_samples.chunks_exact_mut(num_samples))
        {
            plan.ifft_real_with_stack(spec, out, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(dispatch_opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(out_samples, num_samples, |b, out_slice, ctx| {
            let spec = &specs[b * num_tones..(b + 1) * num_tones];

            plan.ifft_real_with_stack(spec, out_slice, ctx.stack)
                .expect("validated ND torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched inverse N-dimensional real torus synthesis reusing `workspace`.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `specs.len()` is not a multiple of `plan.num_tones()`,
/// the expected output length overflows `usize`, or `out_samples.len()` does not match
/// `batch * plan.num_samples()`; [`ParallelFftError::Spectral`] if an underlying torus
/// transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_nd_ifft_batch_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlanNd<F>,
    specs: &[Complex<F>],
    out_samples: &mut [F],
    workspace: &mut FftWorkspace,
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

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

    if batch == 0 {
        return Ok(());
    }

    if batch == 1 || expected_out < par_1d_batch_threshold() {
        let stack = workspace.stack_for(plan.scratch_req());

        for (spec, out) in specs
            .chunks_exact(num_tones)
            .zip(out_samples.chunks_exact_mut(num_samples))
        {
            plan.ifft_real_with_stack(spec, out, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(dispatch_opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(out_samples, num_samples, |b, out_slice, ctx| {
            let spec = &specs[b * num_tones..(b + 1) * num_tones];

            plan.ifft_real_with_stack(spec, out_slice, ctx.stack)
                .expect("validated ND torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched inverse N-dimensional real torus synthesis
/// (`batch * num_tones -> batch * num_samples`) for an arbitrary-tone [`RealTorusPlanNd`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `specs.len()` is not a multiple of `plan.num_tones()`,
/// the expected output length overflows `usize`, or `out_samples.len()` does not match
/// `batch * plan.num_samples()`; [`ParallelFftError::Spectral`] if an underlying torus
/// transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_nd_ifft_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlanNd<F>,
    specs: &[Complex<F>],
    out_samples: &mut [F],
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut ws = FftWorkspace::new();
    par_torus_nd_ifft_batch_with(scheduler, plan, specs, out_samples, &mut ws, dispatch_opts)
}

/// Parallel batched forward N-dimensional real torus analysis reusing caller-owned `stack` scratch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `samples.len()` is not a multiple of
/// `plan.num_samples()`, the expected output length overflows `usize`, or `out_specs.len()`
/// does not match `batch * plan.num_tones()`; [`ParallelFftError::Spectral`] if an underlying
/// torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_nd_fft_batch_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlanNd<F>,
    samples: &[F],
    out_specs: &mut [Complex<F>],
    stack: &mut MemStack,
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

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

    if batch == 0 {
        return Ok(());
    }

    if batch == 1 || samples.len() < par_1d_batch_threshold() {
        for (samp, spec) in samples
            .chunks_exact(num_samples)
            .zip(out_specs.chunks_exact_mut(num_tones))
        {
            plan.fft_real_with_stack(samp, spec, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(dispatch_opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(out_specs, num_tones, |b, spec_slice, ctx| {
            let samp = &samples[b * num_samples..(b + 1) * num_samples];

            plan.fft_real_with_stack(samp, spec_slice, ctx.stack)
                .expect("validated ND torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched forward N-dimensional real torus analysis reusing `workspace`.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `samples.len()` is not a multiple of
/// `plan.num_samples()`, the expected output length overflows `usize`, or `out_specs.len()`
/// does not match `batch * plan.num_tones()`; [`ParallelFftError::Spectral`] if an underlying
/// torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_nd_fft_batch_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlanNd<F>,
    samples: &[F],
    out_specs: &mut [Complex<F>],
    workspace: &mut FftWorkspace,
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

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

    if batch == 0 {
        return Ok(());
    }

    if batch == 1 || samples.len() < par_1d_batch_threshold() {
        let stack = workspace.stack_for(plan.scratch_req());

        for (samp, spec) in samples
            .chunks_exact(num_samples)
            .zip(out_specs.chunks_exact_mut(num_tones))
        {
            plan.fft_real_with_stack(samp, spec, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(dispatch_opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(out_specs, num_tones, |b, spec_slice, ctx| {
            let samp = &samples[b * num_samples..(b + 1) * num_samples];

            plan.fft_real_with_stack(samp, spec_slice, ctx.stack)
                .expect("validated ND torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched forward N-dimensional real torus analysis
/// (`batch * num_samples -> batch * num_tones`) for an arbitrary-tone [`RealTorusPlanNd`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `samples.len()` is not a multiple of
/// `plan.num_samples()`, the expected output length overflows `usize`, or `out_specs.len()`
/// does not match `batch * plan.num_tones()`; [`ParallelFftError::Spectral`] if an underlying
/// torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_nd_fft_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlanNd<F>,
    samples: &[F],
    out_specs: &mut [Complex<F>],
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut ws = FftWorkspace::new();
    par_torus_nd_fft_batch_with(scheduler, plan, samples, out_specs, &mut ws, dispatch_opts)
}
