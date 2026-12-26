use broomstick_complex::Complex;
use broomstick_core::Float;
use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
use furrier_core::{
    CztPlan, DctPlan, Direction, DstPlan, FftError, FftPlan, FftWorkspace, MemBuffer, MemStack,
    Normalization, RfftPlan,
};

use crate::{PAR_1D_SERIAL_THRESHOLD, ParallelFftError, check_cancelled};

/// Execute `plan` in parallel across a contiguous batch of length-`N` complex slices,
/// reusing caller-owned `stack` scratch on the serial fast path (zero heap allocations).
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` is not a multiple of `plan.len()` or
/// `stack` cannot satisfy `plan.scratch_req()` on the serial path, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_fft_batch_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.len();

    if !data.len().is_multiple_of(n) {
        return Err(FftError::BatchLengthMismatch {
            stride: n,
            actual: data.len(),
        }
        .into());
    }

    let batch = data.len() / n;
    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || data.len() <= PAR_1D_SERIAL_THRESHOLD {
        plan.process_batch_with_stack(data, direction, stack)?;
        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(data, n, |_, slice, ctx| {
            plan.process_with_stack(slice, direction, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute `plan` in parallel across a contiguous batch of length-`N` complex slices,
/// reusing `workspace` on the serial fast path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` is not a multiple of `plan.len()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_fft_batch_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.len();

    if !data.len().is_multiple_of(n) {
        return Err(FftError::BatchLengthMismatch {
            stride: n,
            actual: data.len(),
        }
        .into());
    }

    let batch = data.len() / n;
    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || data.len() <= PAR_1D_SERIAL_THRESHOLD {
        plan.process_batch_with(data, direction, workspace)?;
        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(data, n, |_, slice, ctx| {
            plan.process_with_stack(slice, direction, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute `plan` in parallel across a contiguous batch of length-`N` complex slices.
///
/// Small batches (`batch <= 1` or `batch * N <= 2048`) execute serially on the calling thread
/// to avoid thread-pool wake-up overhead while still honoring [`crate::CancelToken`] cancellation.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` is not a multiple of `plan.len()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_fft_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.len();

    if !data.len().is_multiple_of(n) {
        return Err(FftError::BatchLengthMismatch {
            stride: n,
            actual: data.len(),
        }
        .into());
    }

    let batch = data.len() / n;
    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || data.len() <= PAR_1D_SERIAL_THRESHOLD {
        let mut mem = MemBuffer::new(plan.scratch_req());
        plan.process_batch_with_stack(data, direction, MemStack::new(&mut mem))?;
        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(data, n, |_, slice, ctx| {
            plan.process_with_stack(slice, direction, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute normalized (`1 / N`) inverse 1D FFTs in parallel across a contiguous batch,
/// reusing caller-owned `stack` scratch on the serial fast path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` is not a multiple of `plan.len()` or
/// `stack` cannot satisfy `plan.scratch_req()` on the serial path, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_ifft_normalized_batch_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan<F>,
    data: &mut [Complex<F>],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.len();

    if !data.len().is_multiple_of(n) {
        return Err(FftError::BatchLengthMismatch {
            stride: n,
            actual: data.len(),
        }
        .into());
    }

    let batch = data.len() / n;
    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || data.len() <= PAR_1D_SERIAL_THRESHOLD {
        plan.inverse_normalized_batch_with_stack(data, stack)?;
        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(data, n, |_, slice, ctx| {
            plan.inverse_normalized_with_stack(slice, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute normalized (`1 / N`) inverse 1D FFTs in parallel across a contiguous batch,
/// reusing `workspace` on the serial fast path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` is not a multiple of `plan.len()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_ifft_normalized_batch_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan<F>,
    data: &mut [Complex<F>],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.len();

    if !data.len().is_multiple_of(n) {
        return Err(FftError::BatchLengthMismatch {
            stride: n,
            actual: data.len(),
        }
        .into());
    }

    let batch = data.len() / n;
    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || data.len() <= PAR_1D_SERIAL_THRESHOLD {
        plan.inverse_normalized_batch_with(data, workspace)?;
        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(data, n, |_, slice, ctx| {
            plan.inverse_normalized_with_stack(slice, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute normalized (`1 / N`) inverse 1D FFTs in parallel across a contiguous batch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` is not a multiple of `plan.len()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_ifft_normalized_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan<F>,
    data: &mut [Complex<F>],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.len();

    if !data.len().is_multiple_of(n) {
        return Err(FftError::BatchLengthMismatch {
            stride: n,
            actual: data.len(),
        }
        .into());
    }

    let batch = data.len() / n;
    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || data.len() <= PAR_1D_SERIAL_THRESHOLD {
        let mut mem = MemBuffer::new(plan.scratch_req());
        plan.inverse_normalized_batch_with_stack(data, MemStack::new(&mut mem))?;
        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(data, n, |_, slice, ctx| {
            plan.inverse_normalized_with_stack(slice, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute forward 1D real-to-complex FFTs in parallel across `batch` contiguous real signals,
/// reusing caller-owned `stack` scratch on the serial fast path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.len()`,
/// the expected output length overflows `usize`, `output.len()` does not match
/// `batch * plan.spectrum_len()`, or `stack` is too small on the serial path; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_rfft_batch_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan<F>,
    input: &[F],
    output: &mut [Complex<F>],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.len();
    let spec_len = plan.spectrum_len();

    if !input.len().is_multiple_of(n) {
        return Err(FftError::BatchLengthMismatch {
            stride: n,
            actual: input.len(),
        }
        .into());
    }

    let batch = input.len() / n;
    let expected_out = batch.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;

    if output.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: output.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || input.len() <= PAR_1D_SERIAL_THRESHOLD {
        plan.forward_batch_with_stack(input, output, stack)?;
        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.forward_scratch_req())
        .for_each_chunks_mut(output, spec_len, |idx, out, ctx| {
            let inp = &input[idx * n..(idx + 1) * n];
            plan.forward_with_stack(inp, out, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute forward 1D real-to-complex FFTs in parallel across `batch` contiguous real signals,
/// reusing `workspace` on the serial fast path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.len()`,
/// the expected output length overflows `usize`, or `output.len()` does not match
/// `batch * plan.spectrum_len()`; or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_rfft_batch_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan<F>,
    input: &[F],
    output: &mut [Complex<F>],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.len();
    let spec_len = plan.spectrum_len();

    if !input.len().is_multiple_of(n) {
        return Err(FftError::BatchLengthMismatch {
            stride: n,
            actual: input.len(),
        }
        .into());
    }

    let batch = input.len() / n;
    let expected_out = batch.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;

    if output.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: output.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || input.len() <= PAR_1D_SERIAL_THRESHOLD {
        plan.forward_batch_with(input, output, workspace)?;
        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.forward_scratch_req())
        .for_each_chunks_mut(output, spec_len, |idx, out, ctx| {
            let inp = &input[idx * n..(idx + 1) * n];
            plan.forward_with_stack(inp, out, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute forward 1D real-to-complex FFTs in parallel across `batch` contiguous real signals.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.len()`,
/// the expected output length overflows `usize`, or `output.len()` does not match
/// `batch * plan.spectrum_len()`; or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_rfft_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan<F>,
    input: &[F],
    output: &mut [Complex<F>],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.len();
    let spec_len = plan.spectrum_len();

    if !input.len().is_multiple_of(n) {
        return Err(FftError::BatchLengthMismatch {
            stride: n,
            actual: input.len(),
        }
        .into());
    }

    let batch = input.len() / n;
    let expected_out = batch.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;

    if output.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: output.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || input.len() <= PAR_1D_SERIAL_THRESHOLD {
        let mut mem = MemBuffer::new(plan.forward_scratch_req());
        plan.forward_batch_with_stack(input, output, MemStack::new(&mut mem))?;
        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.forward_scratch_req())
        .for_each_chunks_mut(output, spec_len, |idx, out, ctx| {
            let inp = &input[idx * n..(idx + 1) * n];
            plan.forward_with_stack(inp, out, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Internal helper running inverse 1D RFFT batch with an optional fused L1-hot scale factor.
pub(crate) fn par_irfft_batch_scaled_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan<F>,
    spectra: &[Complex<F>],
    output: &mut [F],
    scale: Option<F>,
    stack: Option<&mut MemStack>,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.len();
    let spec_len = plan.spectrum_len();

    if !spectra.len().is_multiple_of(spec_len) {
        return Err(FftError::BatchLengthMismatch {
            stride: spec_len,
            actual: spectra.len(),
        }
        .into());
    }

    let batch = spectra.len() / spec_len;
    let expected_out = batch.checked_mul(n).ok_or(FftError::SizeOverflow)?;

    if output.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: output.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || output.len() <= PAR_1D_SERIAL_THRESHOLD {
        if let Some(st) = stack {
            plan.inverse_batch_with_stack(spectra, output, Normalization::Unnormalized, st)?;
        } else {
            let mut mem = MemBuffer::new(plan.inverse_scratch_req());
            plan.inverse_batch_with_stack(
                spectra,
                output,
                Normalization::Unnormalized,
                MemStack::new(&mut mem),
            )?;
        }

        if let Some(s) = scale {
            for x in output.iter_mut() {
                *x *= s;
            }
        }

        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.inverse_scratch_req())
        .for_each_chunks_mut(output, n, |idx, out, ctx| {
            let spec = &spectra[idx * spec_len..(idx + 1) * spec_len];
            plan.inverse_with_stack(spec, out, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");

            if let Some(s) = scale {
                for x in out.iter_mut() {
                    *x *= s;
                }
            }
        })?;

    Ok(())
}

/// Internal helper running inverse 1D RFFT batch with an optional fused L1-hot scale factor.
pub(crate) fn par_irfft_batch_scaled<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan<F>,
    spectra: &[Complex<F>],
    output: &mut [F],
    scale: Option<F>,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_irfft_batch_scaled_with_stack(scheduler, plan, spectra, output, scale, None, opts)
}

/// Execute inverse 1D complex-to-real FFTs in parallel across `batch` contiguous spectra,
/// reusing caller-owned `stack` scratch on the serial fast path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `spectra.len()` is not a multiple of
/// `plan.spectrum_len()`, the expected output length overflows `usize`, `output.len()`
/// does not match `batch * plan.len()`, or `stack` is too small on the serial path; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_irfft_batch_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan<F>,
    spectra: &[Complex<F>],
    output: &mut [F],
    normalization: Normalization,
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let scale = match normalization {
        Normalization::Normalized => Some(F::from_f64(1.0 / (plan.len() as f64))),
        Normalization::Unnormalized => None,
    };

    par_irfft_batch_scaled_with_stack(scheduler, plan, spectra, output, scale, Some(stack), opts)
}

/// Execute inverse 1D complex-to-real FFTs in parallel across `batch` contiguous spectra,
/// reusing `workspace` on the serial fast path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `spectra.len()` is not a multiple of
/// `plan.spectrum_len()`, the expected output length overflows `usize`, or `output.len()`
/// does not match `batch * plan.len()`; or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_irfft_batch_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan<F>,
    spectra: &[Complex<F>],
    output: &mut [F],
    normalization: Normalization,
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.len();
    let spec_len = plan.spectrum_len();

    if !spectra.len().is_multiple_of(spec_len) {
        return Err(FftError::BatchLengthMismatch {
            stride: spec_len,
            actual: spectra.len(),
        }
        .into());
    }

    let batch = spectra.len() / spec_len;
    let expected_out = batch.checked_mul(n).ok_or(FftError::SizeOverflow)?;

    if output.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: output.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || output.len() <= PAR_1D_SERIAL_THRESHOLD {
        plan.inverse_batch_with(spectra, output, normalization, workspace)?;
        return Ok(());
    }

    let scale = match normalization {
        Normalization::Normalized => Some(F::from_f64(1.0 / (n as f64))),
        Normalization::Unnormalized => None,
    };

    par_irfft_batch_scaled_with_stack(scheduler, plan, spectra, output, scale, None, opts)
}

/// Execute inverse 1D complex-to-real FFTs in parallel across `batch` contiguous spectra.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `spectra.len()` is not a multiple of
/// `plan.spectrum_len()`, the expected output length overflows `usize`, or `output.len()`
/// does not match `batch * plan.len()`; or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_irfft_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan<F>,
    spectra: &[Complex<F>],
    output: &mut [F],
    normalization: Normalization,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let scale = match normalization {
        Normalization::Normalized => Some(F::from_f64(1.0 / (plan.len() as f64))),
        Normalization::Unnormalized => None,
    };

    par_irfft_batch_scaled(scheduler, plan, spectra, output, scale, opts)
}

/// Execute 1D DCTs in parallel across a contiguous batch of length-`N` real slices,
/// reusing caller-owned `stack` scratch on the serial fast path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.len()`,
/// `output.len() != input.len()`, or `stack` is too small on the serial path; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_dct_batch_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DctPlan<F>,
    input: &[F],
    output: &mut [F],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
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

    let batch = input.len() / n;
    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || input.len() <= PAR_1D_SERIAL_THRESHOLD {
        for (inp, out) in input.chunks_exact(n).zip(output.chunks_exact_mut(n)) {
            plan.process_with_stack(inp, out, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(output, n, |idx, out, ctx| {
            let inp = &input[idx * n..(idx + 1) * n];
            plan.process_with_stack(inp, out, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute 1D DCTs in parallel across a contiguous batch of length-`N` real slices,
/// reusing `workspace` on the serial fast path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.len()` or
/// `output.len() != input.len()`, or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_dct_batch_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DctPlan<F>,
    input: &[F],
    output: &mut [F],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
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

    let batch = input.len() / n;
    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || input.len() <= PAR_1D_SERIAL_THRESHOLD {
        let stack = workspace.stack_for(plan.scratch_req());

        for (inp, out) in input.chunks_exact(n).zip(output.chunks_exact_mut(n)) {
            plan.process_with_stack(inp, out, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(output, n, |idx, out, ctx| {
            let inp = &input[idx * n..(idx + 1) * n];
            plan.process_with_stack(inp, out, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute 1D DCTs in parallel across a contiguous batch of length-`N` real slices.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.len()` or
/// `output.len() != input.len()`, or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_dct_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DctPlan<F>,
    input: &[F],
    output: &mut [F],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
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

    let batch = input.len() / n;
    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || input.len() <= PAR_1D_SERIAL_THRESHOLD {
        let mut mem = MemBuffer::new(plan.scratch_req());

        for (inp, out) in input.chunks_exact(n).zip(output.chunks_exact_mut(n)) {
            plan.process_with_stack(inp, out, MemStack::new(&mut mem))?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(output, n, |idx, out, ctx| {
            let inp = &input[idx * n..(idx + 1) * n];
            plan.process_with_stack(inp, out, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute 1D DSTs in parallel across a contiguous batch of length-`N` real slices,
/// reusing caller-owned `stack` scratch on the serial fast path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.len()`,
/// `output.len() != input.len()`, or `stack` is too small on the serial path; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_dst_batch_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DstPlan<F>,
    input: &[F],
    output: &mut [F],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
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

    let batch = input.len() / n;
    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || input.len() <= PAR_1D_SERIAL_THRESHOLD {
        for (inp, out) in input.chunks_exact(n).zip(output.chunks_exact_mut(n)) {
            plan.process_with_stack(inp, out, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(output, n, |idx, out, ctx| {
            let inp = &input[idx * n..(idx + 1) * n];
            plan.process_with_stack(inp, out, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute 1D DSTs in parallel across a contiguous batch of length-`N` real slices,
/// reusing `workspace` on the serial fast path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.len()` or
/// `output.len() != input.len()`, or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_dst_batch_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DstPlan<F>,
    input: &[F],
    output: &mut [F],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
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

    let batch = input.len() / n;
    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || input.len() <= PAR_1D_SERIAL_THRESHOLD {
        let stack = workspace.stack_for(plan.scratch_req());

        for (inp, out) in input.chunks_exact(n).zip(output.chunks_exact_mut(n)) {
            plan.process_with_stack(inp, out, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(output, n, |idx, out, ctx| {
            let inp = &input[idx * n..(idx + 1) * n];
            plan.process_with_stack(inp, out, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute 1D DSTs in parallel across a contiguous batch of length-`N` real slices.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.len()` or
/// `output.len() != input.len()`, or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_dst_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DstPlan<F>,
    input: &[F],
    output: &mut [F],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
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

    let batch = input.len() / n;
    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || input.len() <= PAR_1D_SERIAL_THRESHOLD {
        let mut mem = MemBuffer::new(plan.scratch_req());

        for (inp, out) in input.chunks_exact(n).zip(output.chunks_exact_mut(n)) {
            plan.process_with_stack(inp, out, MemStack::new(&mut mem))?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(output, n, |idx, out, ctx| {
            let inp = &input[idx * n..(idx + 1) * n];
            plan.process_with_stack(inp, out, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute Chirp-Z Transforms in parallel across a contiguous batch of complex length-`N` signals,
/// reusing caller-owned `stack` scratch on the serial fast path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.input_len()`,
/// the expected output length overflows `usize`, `output.len()` does not match
/// `batch * plan.output_len()`, or `stack` is too small on the serial path; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_czt_batch_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &CztPlan<F>,
    input: &[Complex<F>],
    output: &mut [Complex<F>],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.input_len();
    let m = plan.output_len();

    if !input.len().is_multiple_of(n) {
        return Err(FftError::BatchLengthMismatch {
            stride: n,
            actual: input.len(),
        }
        .into());
    }

    let batch = input.len() / n;
    let expected_out = batch.checked_mul(m).ok_or(FftError::SizeOverflow)?;

    if output.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: output.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || (batch * plan.fft_len()) <= PAR_1D_SERIAL_THRESHOLD {
        for (inp, out) in input.chunks_exact(n).zip(output.chunks_exact_mut(m)) {
            plan.process_with_stack(inp, out, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(output, m, |idx, out, ctx| {
            let inp = &input[idx * n..(idx + 1) * n];
            plan.process_with_stack(inp, out, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute Chirp-Z Transforms in parallel across a contiguous batch of complex length-`N` signals,
/// reusing `workspace` on the serial fast path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.input_len()`,
/// the expected output length overflows `usize`, or `output.len()` does not match
/// `batch * plan.output_len()`; or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_czt_batch_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &CztPlan<F>,
    input: &[Complex<F>],
    output: &mut [Complex<F>],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.input_len();
    let m = plan.output_len();

    if !input.len().is_multiple_of(n) {
        return Err(FftError::BatchLengthMismatch {
            stride: n,
            actual: input.len(),
        }
        .into());
    }

    let batch = input.len() / n;
    let expected_out = batch.checked_mul(m).ok_or(FftError::SizeOverflow)?;

    if output.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: output.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || (batch * plan.fft_len()) <= PAR_1D_SERIAL_THRESHOLD {
        let stack = workspace.stack_for(plan.scratch_req());

        for (inp, out) in input.chunks_exact(n).zip(output.chunks_exact_mut(m)) {
            plan.process_with_stack(inp, out, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(output, m, |idx, out, ctx| {
            let inp = &input[idx * n..(idx + 1) * n];
            plan.process_with_stack(inp, out, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute Chirp-Z Transforms in parallel across a contiguous batch of complex length-`N` signals,
/// writing `batch * M` outputs into `output`.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.input_len()`,
/// the expected output length overflows `usize`, or `output.len()` does not match
/// `batch * plan.output_len()`; or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_czt_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &CztPlan<F>,
    input: &[Complex<F>],
    output: &mut [Complex<F>],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.input_len();
    let m = plan.output_len();

    if !input.len().is_multiple_of(n) {
        return Err(FftError::BatchLengthMismatch {
            stride: n,
            actual: input.len(),
        }
        .into());
    }

    let batch = input.len() / n;
    let expected_out = batch.checked_mul(m).ok_or(FftError::SizeOverflow)?;

    if output.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: output.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || (batch * plan.fft_len()) <= PAR_1D_SERIAL_THRESHOLD {
        let mut mem = MemBuffer::new(plan.scratch_req());

        for (inp, out) in input.chunks_exact(n).zip(output.chunks_exact_mut(m)) {
            plan.process_with_stack(inp, out, MemStack::new(&mut mem))?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(output, m, |idx, out, ctx| {
            let inp = &input[idx * n..(idx + 1) * n];
            plan.process_with_stack(inp, out, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute Chirp-Z Transforms in parallel across a contiguous batch of real-valued length-`N`
/// signals, reusing caller-owned `stack` scratch on the serial fast path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.input_len()`,
/// the expected output length overflows `usize`, `output.len()` does not match
/// `batch * plan.output_len()`, or `stack` is too small on the serial path; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_czt_real_batch_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &CztPlan<F>,
    input: &[F],
    output: &mut [Complex<F>],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.input_len();
    let m = plan.output_len();

    if !input.len().is_multiple_of(n) {
        return Err(FftError::BatchLengthMismatch {
            stride: n,
            actual: input.len(),
        }
        .into());
    }

    let batch = input.len() / n;
    let expected_out = batch.checked_mul(m).ok_or(FftError::SizeOverflow)?;

    if output.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: output.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || (batch * plan.fft_len()) <= PAR_1D_SERIAL_THRESHOLD {
        for (inp, out) in input.chunks_exact(n).zip(output.chunks_exact_mut(m)) {
            plan.process_real_with_stack(inp, out, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(output, m, |idx, out, ctx| {
            let inp = &input[idx * n..(idx + 1) * n];
            plan.process_real_with_stack(inp, out, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute Chirp-Z Transforms in parallel across a contiguous batch of real-valued length-`N`
/// signals, reusing `workspace` on the serial fast path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.input_len()`,
/// the expected output length overflows `usize`, or `output.len()` does not match
/// `batch * plan.output_len()`; or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_czt_real_batch_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &CztPlan<F>,
    input: &[F],
    output: &mut [Complex<F>],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.input_len();
    let m = plan.output_len();

    if !input.len().is_multiple_of(n) {
        return Err(FftError::BatchLengthMismatch {
            stride: n,
            actual: input.len(),
        }
        .into());
    }

    let batch = input.len() / n;
    let expected_out = batch.checked_mul(m).ok_or(FftError::SizeOverflow)?;

    if output.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: output.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || (batch * plan.fft_len()) <= PAR_1D_SERIAL_THRESHOLD {
        let stack = workspace.stack_for(plan.scratch_req());

        for (inp, out) in input.chunks_exact(n).zip(output.chunks_exact_mut(m)) {
            plan.process_real_with_stack(inp, out, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(output, m, |idx, out, ctx| {
            let inp = &input[idx * n..(idx + 1) * n];
            plan.process_real_with_stack(inp, out, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Execute Chirp-Z Transforms in parallel across a contiguous batch of real-valued length-`N`
/// signals, writing `batch * M` complex outputs into `output`.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` is not a multiple of `plan.input_len()`,
/// the expected output length overflows `usize`, or `output.len()` does not match
/// `batch * plan.output_len()`; or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_czt_real_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &CztPlan<F>,
    input: &[F],
    output: &mut [Complex<F>],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.input_len();
    let m = plan.output_len();

    if !input.len().is_multiple_of(n) {
        return Err(FftError::BatchLengthMismatch {
            stride: n,
            actual: input.len(),
        }
        .into());
    }

    let batch = input.len() / n;
    let expected_out = batch.checked_mul(m).ok_or(FftError::SizeOverflow)?;

    if output.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: output.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&opts)?;

    if batch == 1 || (batch * plan.fft_len()) <= PAR_1D_SERIAL_THRESHOLD {
        let mut mem = MemBuffer::new(plan.scratch_req());

        for (inp, out) in input.chunks_exact(n).zip(output.chunks_exact_mut(m)) {
            plan.process_real_with_stack(inp, out, MemStack::new(&mut mem))?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(output, m, |idx, out, ctx| {
            let inp = &input[idx * n..(idx + 1) * n];
            plan.process_real_with_stack(inp, out, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}
