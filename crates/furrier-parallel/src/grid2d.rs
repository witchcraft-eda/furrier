use broomstick_complex::Complex;
use broomstick_core::Float;
use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
use furrier_core::__internal::{padded_trans_stride, scale_slice};
use furrier_core::{
    DctPlan2D, Direction, DstPlan2D, FftError, FftPlan2D, FftWorkspace, MemBuffer, MemStack,
    Normalization, RfftPlan2D, StackReq,
};

use crate::batch::{
    par_dct_batch, par_dst_batch, par_fft_batch, par_irfft_batch_scaled, par_rfft_batch,
};
use crate::disjoint::{
    TransposeDims, par_dct_strided_uninit_rows, par_dst_strided_uninit_rows,
    par_fft_strided_uninit_rows, par_transpose_strided_from_uninit, par_transpose_strided_uninit,
    par_transpose_strided_uninit_to_uninit,
};
use crate::{PAR_2D_SERIAL_THRESHOLD, ParallelFftError, check_cancelled, check_stack};

/// Scratch requirement for [`par_fft_2d_with_stack`] and [`par_ifft_2d_normalized_with_stack`].
#[must_use]
#[inline]
pub fn par_fft_2d_scratch_req<F: Float>(plan: &FftPlan2D<F>) -> StackReq {
    let (rows, cols) = plan.shape();

    if rows == 1 || cols == 1 || rows * cols <= PAR_2D_SERIAL_THRESHOLD {
        return plan.scratch_req();
    }

    let trans_stride = padded_trans_stride(rows);
    StackReq::new::<Complex<F>>(cols * trans_stride)
}

#[inline]
pub(crate) fn par_fft_2d_scaled_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan2D<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let (rows, cols) = plan.shape();
    let total = rows * cols;

    if data.len() != total {
        return Err(FftError::LengthMismatch {
            expected: total,
            actual: data.len(),
        }
        .into());
    }

    if rows == 1 || cols == 1 || total <= PAR_2D_SERIAL_THRESHOLD {
        check_cancelled(&opts)?;

        if direction == Direction::Inverse && scale.is_some() {
            plan.inverse_normalized_with_stack(data, stack)?;
        } else {
            plan.process_with_stack(data, direction, stack)?;

            if let Some(s) = scale {
                scale_slice(data, s);
            }
        }

        return Ok(());
    }

    check_stack(stack, par_fft_2d_scratch_req(plan))?;
    check_cancelled(&opts)?;

    let trans_stride = padded_trans_stride(rows);
    let (transposed, _) = stack.make_uninit::<Complex<F>>(cols * trans_stride);

    par_fft_batch(scheduler, plan.row_plan(), data, direction, opts.clone())?;

    par_transpose_strided_uninit(
        scheduler,
        data,
        transposed,
        TransposeDims {
            src_stride: cols,
            dst_stride: trans_stride,
            rows,
            cols,
        },
        opts.clone(),
    )?;

    // SAFETY: `par_transpose_strided_uninit` initialized `transposed[c * trans_stride .. c * trans_stride + rows]` for all `c < cols`.
    unsafe {
        par_fft_strided_uninit_rows(
            scheduler,
            plan.col_plan(),
            transposed,
            trans_stride,
            direction,
            scale,
            opts.clone(),
        )?;

        par_transpose_strided_from_uninit(
            scheduler,
            transposed,
            data,
            TransposeDims {
                src_stride: trans_stride,
                dst_stride: cols,
                rows: cols,
                cols: rows,
            },
            opts,
        )?;
    }

    Ok(())
}

/// Execute a 2D complex FFT in parallel using caller-owned `stack` scratch (zero heap allocations).
///
/// Degenerate (`rows == 1 || cols == 1`) and small (`rows * cols <= 16384`) grids run serially
/// on the calling thread while honoring [`crate::CancelToken`] cancellation.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()` or `stack`
/// cannot satisfy `par_fft_2d_scratch_req(plan)`, or [`ParallelFftError::Cancelled`] if cancelled
/// via `opts`.
#[inline]
pub fn par_fft_2d_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan2D<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_fft_2d_scaled_with_stack(scheduler, plan, data, direction, None, stack, opts)
}

/// Execute a normalized (`1 / (rows * cols)`) inverse 2D complex FFT in parallel using caller-owned scratch,
/// fusing scaling into the parallel column FFT pass.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()` or `stack`
/// cannot satisfy `par_fft_2d_scratch_req(plan)`, or [`ParallelFftError::Cancelled`] if cancelled
/// via `opts`.
#[inline]
pub fn par_ifft_2d_normalized_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan2D<F>,
    data: &mut [Complex<F>],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let (rows, cols) = plan.shape();
    let scale = F::from_f64(1.0 / ((rows * cols) as f64));

    par_fft_2d_scaled_with_stack(
        scheduler,
        plan,
        data,
        Direction::Inverse,
        Some(scale),
        stack,
        opts,
    )
}

/// Execute a 2D complex FFT in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[inline]
pub fn par_fft_2d_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan2D<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_fft_2d_with_stack(
        scheduler,
        plan,
        data,
        direction,
        workspace.stack_for(par_fft_2d_scratch_req(plan)),
        opts,
    )
}

/// Execute a normalized (`1 / (rows * cols)`) inverse 2D complex FFT in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[inline]
pub fn par_ifft_2d_normalized_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan2D<F>,
    data: &mut [Complex<F>],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_ifft_2d_normalized_with_stack(
        scheduler,
        plan,
        data,
        workspace.stack_for(par_fft_2d_scratch_req(plan)),
        opts,
    )
}

/// Execute a 2D complex FFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_fft_2d<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan2D<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_fft_2d_scratch_req(plan));

    par_fft_2d_with_stack(
        scheduler,
        plan,
        data,
        direction,
        MemStack::new(&mut mem),
        opts,
    )
}

/// Execute a normalized (`1 / (rows * cols)`) inverse 2D complex FFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_ifft_2d_normalized<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan2D<F>,
    data: &mut [Complex<F>],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_fft_2d_scratch_req(plan));
    par_ifft_2d_normalized_with_stack(scheduler, plan, data, MemStack::new(&mut mem), opts)
}

/// Scratch requirement for [`par_rfft_2d_with_stack`].
#[must_use]
#[inline]
pub fn par_rfft_2d_scratch_req<F: Float>(plan: &RfftPlan2D<F>) -> StackReq {
    let (rows, cols) = plan.shape();

    if rows == 1 || cols == 1 || rows * cols <= PAR_2D_SERIAL_THRESHOLD {
        return plan.forward_scratch_req();
    }

    let (_, spec_cols) = plan.spectrum_shape();
    let trans_stride = padded_trans_stride(rows);
    StackReq::new::<Complex<F>>(spec_cols * trans_stride)
}

/// Execute a forward 2D real-to-complex FFT in parallel using caller-owned scratch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
/// `plan.shape()` / `plan.spectrum_shape()`, or `stack` cannot satisfy
/// `par_rfft_2d_scratch_req(plan)`; or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[inline]
pub fn par_rfft_2d_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan2D<F>,
    input: &[F],
    output: &mut [Complex<F>],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let (rows, cols) = plan.shape();
    let (_, spec_cols) = plan.spectrum_shape();
    let real_len = rows * cols;
    let spec_len = rows * spec_cols;

    if input.len() != real_len {
        return Err(FftError::LengthMismatch {
            expected: real_len,
            actual: input.len(),
        }
        .into());
    }

    if output.len() != spec_len {
        return Err(FftError::LengthMismatch {
            expected: spec_len,
            actual: output.len(),
        }
        .into());
    }

    if rows == 1 || cols == 1 || real_len <= PAR_2D_SERIAL_THRESHOLD {
        check_cancelled(&opts)?;
        plan.forward_with_stack(input, output, stack)?;
        return Ok(());
    }

    check_stack(stack, par_rfft_2d_scratch_req(plan))?;
    check_cancelled(&opts)?;

    par_rfft_batch(scheduler, plan.row_plan(), input, output, opts.clone())?;

    let trans_stride = padded_trans_stride(rows);
    let (transposed, _) = stack.make_uninit::<Complex<F>>(spec_cols * trans_stride);

    par_transpose_strided_uninit(
        scheduler,
        output,
        transposed,
        TransposeDims {
            src_stride: spec_cols,
            dst_stride: trans_stride,
            rows,
            cols: spec_cols,
        },
        opts.clone(),
    )?;

    // SAFETY: `par_transpose_strided_uninit` initialized `..rows` of all `spec_cols` columns.
    unsafe {
        par_fft_strided_uninit_rows(
            scheduler,
            plan.col_plan(),
            transposed,
            trans_stride,
            Direction::Forward,
            None,
            opts.clone(),
        )?;

        par_transpose_strided_from_uninit(
            scheduler,
            transposed,
            output,
            TransposeDims {
                src_stride: trans_stride,
                dst_stride: spec_cols,
                rows: spec_cols,
                cols: rows,
            },
            opts,
        )?;
    }

    Ok(())
}

/// Execute a forward 2D real-to-complex FFT in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
/// `plan.shape()` / `plan.spectrum_shape()`, or [`ParallelFftError::Cancelled`] if cancelled
/// via `opts`.
#[inline]
pub fn par_rfft_2d_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan2D<F>,
    input: &[F],
    output: &mut [Complex<F>],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_rfft_2d_with_stack(
        scheduler,
        plan,
        input,
        output,
        workspace.stack_for(par_rfft_2d_scratch_req(plan)),
        opts,
    )
}

/// Execute a forward 2D real-to-complex FFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
/// `plan.shape()` / `plan.spectrum_shape()`, or [`ParallelFftError::Cancelled`] if cancelled
/// via `opts`.
pub fn par_rfft_2d<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan2D<F>,
    input: &[F],
    output: &mut [Complex<F>],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_rfft_2d_scratch_req(plan));

    par_rfft_2d_with_stack(
        scheduler,
        plan,
        input,
        output,
        MemStack::new(&mut mem),
        opts,
    )
}

/// Scratch requirement for [`par_irfft_2d_with_stack`].
#[must_use]
#[inline]
pub fn par_irfft_2d_scratch_req<F: Float>(plan: &RfftPlan2D<F>) -> StackReq {
    let (rows, cols) = plan.shape();

    if rows == 1 || cols == 1 || rows * cols <= PAR_2D_SERIAL_THRESHOLD {
        return plan.inverse_scratch_req();
    }

    let (_, spec_cols) = plan.spectrum_shape();
    let trans_stride = padded_trans_stride(rows);
    StackReq::new::<Complex<F>>(spec_cols * trans_stride)
        .and(StackReq::new::<Complex<F>>(rows * spec_cols))
}

/// Execute an inverse 2D complex-to-real FFT in parallel using caller-owned scratch,
/// fusing optional `1 / (rows * cols)` normalization into the parallel row IRFFT pass.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `spectrum.len()` or `output.len()` does not match
/// `plan.spectrum_shape()` / `plan.shape()`, or `stack` cannot satisfy
/// `par_irfft_2d_scratch_req(plan)`; or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[inline]
pub fn par_irfft_2d_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan2D<F>,
    spectrum: &[Complex<F>],
    output: &mut [F],
    normalization: Normalization,
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let (rows, cols) = plan.shape();
    let (_, spec_cols) = plan.spectrum_shape();
    let real_len = rows * cols;
    let spec_len = rows * spec_cols;

    if spectrum.len() != spec_len {
        return Err(FftError::LengthMismatch {
            expected: spec_len,
            actual: spectrum.len(),
        }
        .into());
    }

    if output.len() != real_len {
        return Err(FftError::LengthMismatch {
            expected: real_len,
            actual: output.len(),
        }
        .into());
    }

    if rows == 1 || cols == 1 || real_len <= PAR_2D_SERIAL_THRESHOLD {
        check_cancelled(&opts)?;

        match normalization {
            Normalization::Normalized => {
                plan.inverse_normalized_with_stack(spectrum, output, stack)?
            }
            Normalization::Unnormalized => plan.inverse_with_stack(spectrum, output, stack)?,
            Normalization::Ortho => {
                plan.inverse_with_stack(spectrum, output, stack)?;
                if let Some(s) = normalization.scale_factor(Direction::Inverse, real_len) {
                    let sf = F::from_f64(s);
                    for v in output.iter_mut() {
                        *v *= sf;
                    }
                }
            }
        }

        return Ok(());
    }

    check_stack(stack, par_irfft_2d_scratch_req(plan))?;
    check_cancelled(&opts)?;

    let trans_stride = padded_trans_stride(rows);
    let (transposed, rest) = stack.make_uninit::<Complex<F>>(spec_cols * trans_stride);
    let (row_specs_uninit, _) = rest.make_uninit::<Complex<F>>(spec_len);

    par_transpose_strided_uninit(
        scheduler,
        spectrum,
        transposed,
        TransposeDims {
            src_stride: spec_cols,
            dst_stride: trans_stride,
            rows,
            cols: spec_cols,
        },
        opts.clone(),
    )?;

    // SAFETY: `par_transpose_strided_uninit` initialized `..rows` of all `spec_cols` columns.
    unsafe {
        par_fft_strided_uninit_rows(
            scheduler,
            plan.col_plan(),
            transposed,
            trans_stride,
            Direction::Inverse,
            None,
            opts.clone(),
        )?;

        par_transpose_strided_uninit_to_uninit(
            scheduler,
            transposed,
            row_specs_uninit,
            TransposeDims {
                src_stride: trans_stride,
                dst_stride: spec_cols,
                rows: spec_cols,
                cols: rows,
            },
            opts.clone(),
        )?;
    }

    // SAFETY: `par_transpose_strided_uninit_to_uninit` initialized all `spec_len` entries of `row_specs_uninit`.
    let row_specs = unsafe {
        std::slice::from_raw_parts(row_specs_uninit.as_ptr().cast::<Complex<F>>(), spec_len)
    };

    let scale = normalization
        .scale_factor(Direction::Inverse, real_len)
        .map(F::from_f64);

    par_irfft_batch_scaled(scheduler, plan.row_plan(), row_specs, output, scale, opts)?;

    Ok(())
}

/// Execute an inverse 2D complex-to-real FFT in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `spectrum.len()` or `output.len()` does not match
/// `plan.spectrum_shape()` / `plan.shape()`, or [`ParallelFftError::Cancelled`] if cancelled
/// via `opts`.
#[inline]
pub fn par_irfft_2d_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan2D<F>,
    spectrum: &[Complex<F>],
    output: &mut [F],
    normalization: Normalization,
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_irfft_2d_with_stack(
        scheduler,
        plan,
        spectrum,
        output,
        normalization,
        workspace.stack_for(par_irfft_2d_scratch_req(plan)),
        opts,
    )
}

/// Execute an inverse 2D complex-to-real FFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `spectrum.len()` or `output.len()` does not match
/// `plan.spectrum_shape()` / `plan.shape()`, or [`ParallelFftError::Cancelled`] if cancelled
/// via `opts`.
pub fn par_irfft_2d<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan2D<F>,
    spectrum: &[Complex<F>],
    output: &mut [F],
    normalization: Normalization,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_irfft_2d_scratch_req(plan));

    par_irfft_2d_with_stack(
        scheduler,
        plan,
        spectrum,
        output,
        normalization,
        MemStack::new(&mut mem),
        opts,
    )
}

/// Scratch requirement for [`par_dct_2d_with_stack`] and [`par_dct_2d_in_place_with_stack`].
#[must_use]
#[inline]
pub fn par_dct_2d_scratch_req<F: Float>(plan: &DctPlan2D<F>) -> StackReq {
    let (rows, cols) = plan.shape();

    if rows == 1 || cols == 1 || rows * cols <= PAR_2D_SERIAL_THRESHOLD {
        return plan.scratch_req();
    }

    let trans_stride = padded_trans_stride(rows);
    StackReq::new::<F>(cols * trans_stride)
}

/// Execute a 2D DCT from `input` into `output` in parallel using caller-owned scratch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
/// `plan.shape()`, or `stack` cannot satisfy `par_dct_2d_scratch_req(plan)`; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_dct_2d_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DctPlan2D<F>,
    input: &[F],
    output: &mut [F],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let (rows, cols) = plan.shape();
    let total = rows * cols;

    if input.len() != total {
        return Err(FftError::LengthMismatch {
            expected: total,
            actual: input.len(),
        }
        .into());
    }

    if output.len() != total {
        return Err(FftError::LengthMismatch {
            expected: total,
            actual: output.len(),
        }
        .into());
    }

    if rows == 1 || cols == 1 || total <= PAR_2D_SERIAL_THRESHOLD {
        check_cancelled(&opts)?;
        plan.process_with_stack(input, output, stack)?;
        return Ok(());
    }

    check_stack(stack, par_dct_2d_scratch_req(plan))?;
    check_cancelled(&opts)?;

    let trans_stride = padded_trans_stride(rows);
    let (transposed, _) = stack.make_uninit::<F>(cols * trans_stride);

    par_dct_batch(scheduler, plan.row_plan(), input, output, opts.clone())?;

    par_transpose_strided_uninit(
        scheduler,
        output,
        transposed,
        TransposeDims {
            src_stride: cols,
            dst_stride: trans_stride,
            rows,
            cols,
        },
        opts.clone(),
    )?;

    // SAFETY: `par_transpose_strided_uninit` initialized `..rows` of every column.
    unsafe {
        par_dct_strided_uninit_rows(
            scheduler,
            plan.col_plan(),
            transposed,
            trans_stride,
            opts.clone(),
        )?;

        par_transpose_strided_from_uninit(
            scheduler,
            transposed,
            output,
            TransposeDims {
                src_stride: trans_stride,
                dst_stride: cols,
                rows: cols,
                cols: rows,
            },
            opts,
        )?;
    }

    Ok(())
}

/// Execute a 2D DCT in place on `data` in parallel using caller-owned scratch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()` or `stack`
/// cannot satisfy `par_dct_2d_scratch_req(plan)`, or [`ParallelFftError::Cancelled`] if cancelled
/// via `opts`.
pub fn par_dct_2d_in_place_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DctPlan2D<F>,
    data: &mut [F],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let (rows, cols) = plan.shape();
    let total = rows * cols;

    if data.len() != total {
        return Err(FftError::LengthMismatch {
            expected: total,
            actual: data.len(),
        }
        .into());
    }

    if rows == 1 || cols == 1 || total <= PAR_2D_SERIAL_THRESHOLD {
        check_cancelled(&opts)?;
        plan.process_in_place_with_stack(data, stack)?;
        return Ok(());
    }

    check_stack(stack, par_dct_2d_scratch_req(plan))?;
    check_cancelled(&opts)?;

    let row_plan = plan.row_plan();
    scheduler
        .dispatch(opts.clone())
        .scratch(row_plan.in_place_scratch_req())
        .for_each_chunks_mut(data, cols, |_, row, ctx| {
            row_plan
                .process_in_place_with_stack(row, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    let trans_stride = padded_trans_stride(rows);
    let (transposed, _) = stack.make_uninit::<F>(cols * trans_stride);

    par_transpose_strided_uninit(
        scheduler,
        data,
        transposed,
        TransposeDims {
            src_stride: cols,
            dst_stride: trans_stride,
            rows,
            cols,
        },
        opts.clone(),
    )?;

    // SAFETY: `par_transpose_strided_uninit` initialized `..rows` of every column.
    unsafe {
        par_dct_strided_uninit_rows(
            scheduler,
            plan.col_plan(),
            transposed,
            trans_stride,
            opts.clone(),
        )?;

        par_transpose_strided_from_uninit(
            scheduler,
            transposed,
            data,
            TransposeDims {
                src_stride: trans_stride,
                dst_stride: cols,
                rows: cols,
                cols: rows,
            },
            opts,
        )?;
    }

    Ok(())
}

/// Execute a 2D DCT from `input` into `output` in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
/// `plan.shape()`, or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[inline]
pub fn par_dct_2d_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DctPlan2D<F>,
    input: &[F],
    output: &mut [F],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_dct_2d_with_stack(
        scheduler,
        plan,
        input,
        output,
        workspace.stack_for(par_dct_2d_scratch_req(plan)),
        opts,
    )
}

/// Execute a 2D DCT in place in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[inline]
pub fn par_dct_2d_in_place_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DctPlan2D<F>,
    data: &mut [F],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_dct_2d_in_place_with_stack(
        scheduler,
        plan,
        data,
        workspace.stack_for(par_dct_2d_scratch_req(plan)),
        opts,
    )
}

/// Execute a 2D DCT from `input` into `output` in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
/// `plan.shape()`, or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_dct_2d<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DctPlan2D<F>,
    input: &[F],
    output: &mut [F],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_dct_2d_scratch_req(plan));
    par_dct_2d_with_stack(
        scheduler,
        plan,
        input,
        output,
        MemStack::new(&mut mem),
        opts,
    )
}

/// Execute a 2D DCT in place in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_dct_2d_in_place<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DctPlan2D<F>,
    data: &mut [F],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_dct_2d_scratch_req(plan));
    par_dct_2d_in_place_with_stack(scheduler, plan, data, MemStack::new(&mut mem), opts)
}

/// Scratch requirement for [`par_dst_2d_with_stack`] and [`par_dst_2d_in_place_with_stack`].
#[must_use]
#[inline]
pub fn par_dst_2d_scratch_req<F: Float>(plan: &DstPlan2D<F>) -> StackReq {
    let (rows, cols) = plan.shape();

    if rows == 1 || cols == 1 || rows * cols <= PAR_2D_SERIAL_THRESHOLD {
        return plan.scratch_req();
    }

    let trans_stride = padded_trans_stride(rows);
    StackReq::new::<F>(cols * trans_stride)
}

/// Execute a 2D DST from `input` into `output` in parallel using caller-owned scratch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
/// `plan.shape()`, or `stack` cannot satisfy `par_dst_2d_scratch_req(plan)`; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_dst_2d_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DstPlan2D<F>,
    input: &[F],
    output: &mut [F],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let (rows, cols) = plan.shape();
    let total = rows * cols;

    if input.len() != total {
        return Err(FftError::LengthMismatch {
            expected: total,
            actual: input.len(),
        }
        .into());
    }

    if output.len() != total {
        return Err(FftError::LengthMismatch {
            expected: total,
            actual: output.len(),
        }
        .into());
    }

    if rows == 1 || cols == 1 || total <= PAR_2D_SERIAL_THRESHOLD {
        check_cancelled(&opts)?;
        plan.process_with_stack(input, output, stack)?;
        return Ok(());
    }

    check_stack(stack, par_dst_2d_scratch_req(plan))?;
    check_cancelled(&opts)?;

    let trans_stride = padded_trans_stride(rows);
    let (transposed, _) = stack.make_uninit::<F>(cols * trans_stride);

    par_dst_batch(scheduler, plan.row_plan(), input, output, opts.clone())?;

    par_transpose_strided_uninit(
        scheduler,
        output,
        transposed,
        TransposeDims {
            src_stride: cols,
            dst_stride: trans_stride,
            rows,
            cols,
        },
        opts.clone(),
    )?;

    // SAFETY: `par_transpose_strided_uninit` initialized `..rows` of every column.
    unsafe {
        par_dst_strided_uninit_rows(
            scheduler,
            plan.col_plan(),
            transposed,
            trans_stride,
            opts.clone(),
        )?;

        par_transpose_strided_from_uninit(
            scheduler,
            transposed,
            output,
            TransposeDims {
                src_stride: trans_stride,
                dst_stride: cols,
                rows: cols,
                cols: rows,
            },
            opts,
        )?;
    }

    Ok(())
}

/// Execute a 2D DST in place on `data` in parallel using caller-owned scratch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()` or `stack`
/// cannot satisfy `par_dst_2d_scratch_req(plan)`, or [`ParallelFftError::Cancelled`] if cancelled
/// via `opts`.
pub fn par_dst_2d_in_place_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DstPlan2D<F>,
    data: &mut [F],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let (rows, cols) = plan.shape();
    let total = rows * cols;

    if data.len() != total {
        return Err(FftError::LengthMismatch {
            expected: total,
            actual: data.len(),
        }
        .into());
    }

    if rows == 1 || cols == 1 || total <= PAR_2D_SERIAL_THRESHOLD {
        check_cancelled(&opts)?;
        plan.process_in_place_with_stack(data, stack)?;
        return Ok(());
    }

    check_stack(stack, par_dst_2d_scratch_req(plan))?;
    check_cancelled(&opts)?;

    let row_plan = plan.row_plan();
    scheduler
        .dispatch(opts.clone())
        .scratch(row_plan.in_place_scratch_req())
        .for_each_chunks_mut(data, cols, |_, row, ctx| {
            row_plan
                .process_in_place_with_stack(row, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    let trans_stride = padded_trans_stride(rows);
    let (transposed, _) = stack.make_uninit::<F>(cols * trans_stride);

    par_transpose_strided_uninit(
        scheduler,
        data,
        transposed,
        TransposeDims {
            src_stride: cols,
            dst_stride: trans_stride,
            rows,
            cols,
        },
        opts.clone(),
    )?;

    // SAFETY: `par_transpose_strided_uninit` initialized `..rows` of every column.
    unsafe {
        par_dst_strided_uninit_rows(
            scheduler,
            plan.col_plan(),
            transposed,
            trans_stride,
            opts.clone(),
        )?;

        par_transpose_strided_from_uninit(
            scheduler,
            transposed,
            data,
            TransposeDims {
                src_stride: trans_stride,
                dst_stride: cols,
                rows: cols,
                cols: rows,
            },
            opts,
        )?;
    }

    Ok(())
}

/// Execute a 2D DST from `input` into `output` in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
/// `plan.shape()`, or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[inline]
pub fn par_dst_2d_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DstPlan2D<F>,
    input: &[F],
    output: &mut [F],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_dst_2d_with_stack(
        scheduler,
        plan,
        input,
        output,
        workspace.stack_for(par_dst_2d_scratch_req(plan)),
        opts,
    )
}

/// Execute a 2D DST in place in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[inline]
pub fn par_dst_2d_in_place_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DstPlan2D<F>,
    data: &mut [F],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_dst_2d_in_place_with_stack(
        scheduler,
        plan,
        data,
        workspace.stack_for(par_dst_2d_scratch_req(plan)),
        opts,
    )
}

/// Execute a 2D DST from `input` into `output` in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
/// `plan.shape()`, or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_dst_2d<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DstPlan2D<F>,
    input: &[F],
    output: &mut [F],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_dst_2d_scratch_req(plan));
    par_dst_2d_with_stack(
        scheduler,
        plan,
        input,
        output,
        MemStack::new(&mut mem),
        opts,
    )
}

/// Execute a 2D DST in place in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len()` does not match `plan.shape()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_dst_2d_in_place<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DstPlan2D<F>,
    data: &mut [F],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_dst_2d_scratch_req(plan));
    par_dst_2d_in_place_with_stack(scheduler, plan, data, MemStack::new(&mut mem), opts)
}
