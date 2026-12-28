use broomstick_complex::Complex;
use broomstick_core::Float;
use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
use furrier_core::__internal::scale_slice;
use furrier_core::{
    Direction, FftError, FftPlan, FftPlanNd, FftWorkspace, MemBuffer, MemStack, Normalization,
    RfftPlanNd, StackReq,
};

use crate::batch::{par_fft_batch, par_irfft_batch_scaled, par_rfft_batch};
use crate::disjoint::DisjointNdFibersMut;
use crate::{PAR_2D_SERIAL_THRESHOLD, ParallelFftError, check_cancelled, check_stack};

/// Stride layout and transform parameters for a single parallel N-D axis pass.
#[derive(Clone, Copy)]
struct NdAxisConfig<F> {
    outer: usize,
    inner: usize,
    direction: Direction,
    scale: Option<F>,
}

/// Execute one parallel axis pass along `(outer, axis_len, inner)` with optional fused scaling.
fn par_process_nd_axis<F: Float>(
    scheduler: &WorkScheduler,
    axis_plan: &FftPlan<F>,
    data: &mut [Complex<F>],
    cfg: NdAxisConfig<F>,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    const FIBER_TILE: usize = 16;

    let NdAxisConfig {
        outer,
        inner,
        direction,
        scale,
    } = cfg;

    let axis_len = axis_plan.len();

    if inner == 1 {
        if scale.is_none() {
            return par_fft_batch(scheduler, axis_plan, data, direction, opts);
        }

        let s = scale.expect("checked Some");

        scheduler
            .dispatch(opts)
            .scratch(axis_plan.scratch_req())
            .for_each_chunks_mut(data, axis_len, |_, row, ctx| {
                axis_plan
                    .process_with_stack(row, direction, ctx.stack)
                    .expect("scheduler guaranteed scratch and valid length");
                scale_slice(row, s);
            })?;

        return Ok(());
    }

    let fibers = DisjointNdFibersMut::new(data, outer, axis_len, inner);
    let inner_tiles = inner.div_ceil(FIBER_TILE);
    let total_tiles = outer * inner_tiles;
    let tile_req = StackReq::new::<Complex<F>>(axis_len).and(axis_plan.scratch_req());

    scheduler.par_for_each_with_options(
        total_tiles,
        opts.with_scratch(tile_req),
        |tile_idx, ctx| {
            let o = tile_idx / inner_tiles;
            let k_start = (tile_idx % inner_tiles) * FIBER_TILE;
            let k_end = (k_start + FIBER_TILE).min(inner);

            let (mut fiber_buf, rest) = ctx
                .stack
                .make_with(axis_len, |_| Complex::new(F::ZERO, F::ZERO));

            for k in k_start..k_end {
                // SAFETY: each `(o, k)` tile owns strictly disjoint fibers.
                unsafe { fibers.gather(o, k, &mut fiber_buf) };

                axis_plan
                    .process_with_stack(&mut fiber_buf, direction, rest)
                    .expect("scheduler guaranteed scratch and valid length");

                if let Some(s) = scale {
                    scale_slice(&mut fiber_buf, s);
                }

                // SAFETY: exclusive ownership of fiber `(o, k)`.
                unsafe { fibers.scatter(o, k, &fiber_buf) };
            }
        },
    )?;

    Ok(())
}

/// Scratch requirement for [`par_fft_nd_with_stack`] and [`par_ifft_nd_normalized_with_stack`].
#[must_use]
#[inline]
pub fn par_fft_nd_scratch_req<F: Float>(plan: &FftPlanNd<F>) -> StackReq {
    if plan.len() <= PAR_2D_SERIAL_THRESHOLD {
        return plan.scratch_req();
    }

    StackReq::EMPTY
}

fn par_fft_nd_scaled_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlanNd<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let total = plan.len();

    if data.len() != total {
        return Err(FftError::LengthMismatch {
            expected: total,
            actual: data.len(),
        }
        .into());
    }

    check_stack(stack, par_fft_nd_scratch_req(plan))?;
    check_cancelled(&opts)?;

    if total <= PAR_2D_SERIAL_THRESHOLD {
        plan.process_with_stack(data, direction, stack)?;

        if let Some(s) = scale {
            scale_slice(data, s);
        }

        return Ok(());
    }

    let shape = plan.shape();
    let axes = plan.axes();
    let axis_plans = plan.axis_plans();

    let last_active = axis_plans
        .iter()
        .enumerate()
        .rev()
        .find_map(|(idx, p)| (p.len() > 1).then_some(idx));

    let Some(last_idx) = last_active else {
        if let Some(s) = scale {
            scale_slice(data, s);
        }

        return Ok(());
    };

    for (idx, (&axis, axis_plan)) in axes.iter().zip(axis_plans.iter()).enumerate() {
        if axis_plan.len() <= 1 {
            continue;
        }

        let outer: usize = shape[..axis].iter().product();
        let inner: usize = shape[(axis + 1)..].iter().product();
        let axis_scale = if idx == last_idx { scale } else { None };

        par_process_nd_axis(
            scheduler,
            axis_plan,
            data,
            NdAxisConfig {
                outer,
                inner,
                direction,
                scale: axis_scale,
            },
            opts.clone(),
        )?;
    }

    Ok(())
}

/// Execute an arbitrary-rank N-dimensional complex FFT in parallel using caller-owned scratch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()` or `stack` cannot satisfy
/// `par_fft_nd_scratch_req(plan)`, or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_fft_nd_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlanNd<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_fft_nd_scaled_with_stack(scheduler, plan, data, direction, None, stack, opts)
}

/// Execute a normalized (`1 / plan.transform_len()`) inverse N-dimensional complex FFT in parallel
/// using caller-owned scratch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()` or `stack` cannot satisfy
/// `par_fft_nd_scratch_req(plan)`, or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_ifft_nd_normalized_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlanNd<F>,
    data: &mut [Complex<F>],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let scale = F::from_f64(1.0 / (plan.transform_len() as f64));

    par_fft_nd_scaled_with_stack(
        scheduler,
        plan,
        data,
        Direction::Inverse,
        Some(scale),
        stack,
        opts,
    )
}

/// Execute an N-dimensional complex FFT in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[inline]
pub fn par_fft_nd_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlanNd<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_fft_nd_with_stack(
        scheduler,
        plan,
        data,
        direction,
        workspace.stack_for(par_fft_nd_scratch_req(plan)),
        opts,
    )
}

/// Execute a normalized inverse N-dimensional complex FFT in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[inline]
pub fn par_ifft_nd_normalized_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlanNd<F>,
    data: &mut [Complex<F>],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_ifft_nd_normalized_with_stack(
        scheduler,
        plan,
        data,
        workspace.stack_for(par_fft_nd_scratch_req(plan)),
        opts,
    )
}

/// Execute an N-dimensional complex FFT in parallel.
///
/// ```rust
/// use furrier_core::{Complex64, Direction, FftPlanNd};
/// use furrier_parallel::{DispatchOptions, WorkScheduler, par_fft_nd, par_ifft_nd_normalized};
///
/// let plan = FftPlanNd::<f64>::new(&[2, 4, 4]).unwrap();
/// let mut data: Vec<Complex64> = (0..32)
///     .map(|i| Complex64::new(i as f64, 0.0))
///     .collect();
/// let orig = data.clone();
///
/// par_fft_nd(WorkScheduler::global(), &plan, &mut data, Direction::Forward, DispatchOptions::interactive()).unwrap();
/// par_ifft_nd_normalized(WorkScheduler::global(), &plan, &mut data, DispatchOptions::interactive()).unwrap();
/// assert!((data[5].re - orig[5].re).abs() < 1e-11);
/// ```
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_fft_nd<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlanNd<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_fft_nd_scratch_req(plan));
    par_fft_nd_with_stack(
        scheduler,
        plan,
        data,
        direction,
        MemStack::new(&mut mem),
        opts,
    )
}

/// Execute a normalized inverse N-dimensional complex FFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_ifft_nd_normalized<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlanNd<F>,
    data: &mut [Complex<F>],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_fft_nd_scratch_req(plan));
    par_ifft_nd_normalized_with_stack(scheduler, plan, data, MemStack::new(&mut mem), opts)
}

/// Scratch requirement for [`par_rfft_nd_with_stack`].
#[must_use]
#[inline]
pub fn par_rfft_nd_scratch_req<F: Float>(plan: &RfftPlanNd<F>) -> StackReq {
    if plan.input_len() <= PAR_2D_SERIAL_THRESHOLD {
        return plan.forward_scratch_req();
    }

    StackReq::EMPTY
}

/// Execute a forward N-dimensional real-to-complex FFT in parallel using caller-owned scratch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len() != plan.input_len()`,
/// `output.len() != plan.spectrum_len()`, or `stack` cannot satisfy
/// `par_rfft_nd_scratch_req(plan)`; or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_rfft_nd_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlanNd<F>,
    input: &[F],
    output: &mut [Complex<F>],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let real_len = plan.input_len();
    let spec_len = plan.spectrum_len();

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

    check_stack(stack, par_rfft_nd_scratch_req(plan))?;
    check_cancelled(&opts)?;

    if real_len <= PAR_2D_SERIAL_THRESHOLD {
        plan.forward_with_stack(input, output, stack)?;
        return Ok(());
    }

    // 1. Batched RFFT along the last (contiguous) axis
    par_rfft_batch(scheduler, plan.last_rfft(), input, output, opts.clone())?;

    // 2. Complex FFT along each outer axis in parallel
    let spec_shape = plan.spectrum_shape();
    let outer_plans = plan.outer_plans();

    for (axis, axis_plan) in outer_plans.iter().enumerate().rev() {
        if axis_plan.len() <= 1 {
            continue;
        }

        let outer: usize = spec_shape[..axis].iter().product();
        let inner: usize = spec_shape[(axis + 1)..].iter().product();

        par_process_nd_axis(
            scheduler,
            axis_plan,
            output,
            NdAxisConfig {
                outer,
                inner,
                direction: Direction::Forward,
                scale: None,
            },
            opts.clone(),
        )?;
    }

    Ok(())
}

/// Execute a forward N-dimensional real-to-complex FFT in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len() != plan.input_len()` or
/// `output.len() != plan.spectrum_len()`, or [`ParallelFftError::Cancelled`] if cancelled
/// via `opts`.
#[inline]
pub fn par_rfft_nd_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlanNd<F>,
    input: &[F],
    output: &mut [Complex<F>],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_rfft_nd_with_stack(
        scheduler,
        plan,
        input,
        output,
        workspace.stack_for(par_rfft_nd_scratch_req(plan)),
        opts,
    )
}

/// Execute a forward N-dimensional real-to-complex FFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len() != plan.input_len()` or
/// `output.len() != plan.spectrum_len()`, or [`ParallelFftError::Cancelled`] if cancelled
/// via `opts`.
pub fn par_rfft_nd<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlanNd<F>,
    input: &[F],
    output: &mut [Complex<F>],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_rfft_nd_scratch_req(plan));
    par_rfft_nd_with_stack(
        scheduler,
        plan,
        input,
        output,
        MemStack::new(&mut mem),
        opts,
    )
}

/// Scratch requirement for [`par_irfft_nd_with_stack`].
#[must_use]
#[inline]
pub fn par_irfft_nd_scratch_req<F: Float>(plan: &RfftPlanNd<F>) -> StackReq {
    if plan.input_len() <= PAR_2D_SERIAL_THRESHOLD {
        return plan.inverse_scratch_req();
    }

    StackReq::new::<Complex<F>>(plan.spectrum_len())
}

/// Execute an inverse N-dimensional complex-to-real FFT in parallel using caller-owned scratch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `spectrum.len() != plan.spectrum_len()`,
/// `output.len() != plan.input_len()`, or `stack` cannot satisfy
/// `par_irfft_nd_scratch_req(plan)`; or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_irfft_nd_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlanNd<F>,
    spectrum: &[Complex<F>],
    output: &mut [F],
    normalization: Normalization,
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let real_len = plan.input_len();
    let spec_len = plan.spectrum_len();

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

    check_stack(stack, par_irfft_nd_scratch_req(plan))?;
    check_cancelled(&opts)?;

    if real_len <= PAR_2D_SERIAL_THRESHOLD {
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

    let (mut spec_work, _) = stack.make_with(spec_len, |i| spectrum[i]);

    // 1. Inverse complex FFT along each outer axis
    let spec_shape = plan.spectrum_shape();
    let outer_plans = plan.outer_plans();

    for (axis, axis_plan) in outer_plans.iter().enumerate() {
        if axis_plan.len() <= 1 {
            continue;
        }

        let outer: usize = spec_shape[..axis].iter().product();
        let inner: usize = spec_shape[(axis + 1)..].iter().product();

        par_process_nd_axis(
            scheduler,
            axis_plan,
            &mut spec_work,
            NdAxisConfig {
                outer,
                inner,
                direction: Direction::Inverse,
                scale: None,
            },
            opts.clone(),
        )?;
    }

    // 2. Inverse RFFT along the last (contiguous) axis with optional fused normalization
    let scale = normalization
        .scale_factor(Direction::Inverse, real_len)
        .map(F::from_f64);

    par_irfft_batch_scaled(scheduler, plan.last_rfft(), &spec_work, output, scale, opts)?;

    Ok(())
}

/// Execute an inverse N-dimensional complex-to-real FFT in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `spectrum.len() != plan.spectrum_len()` or
/// `output.len() != plan.input_len()`, or [`ParallelFftError::Cancelled`] if cancelled
/// via `opts`.
#[inline]
pub fn par_irfft_nd_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlanNd<F>,
    spectrum: &[Complex<F>],
    output: &mut [F],
    normalization: Normalization,
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_irfft_nd_with_stack(
        scheduler,
        plan,
        spectrum,
        output,
        normalization,
        workspace.stack_for(par_irfft_nd_scratch_req(plan)),
        opts,
    )
}

/// Execute an inverse N-dimensional complex-to-real FFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `spectrum.len() != plan.spectrum_len()` or
/// `output.len() != plan.input_len()`, or [`ParallelFftError::Cancelled`] if cancelled
/// via `opts`.
pub fn par_irfft_nd<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlanNd<F>,
    spectrum: &[Complex<F>],
    output: &mut [F],
    normalization: Normalization,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_irfft_nd_scratch_req(plan));

    par_irfft_nd_with_stack(
        scheduler,
        plan,
        spectrum,
        output,
        normalization,
        MemStack::new(&mut mem),
        opts,
    )
}
