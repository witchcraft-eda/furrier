use broomstick_complex::Complex;
use broomstick_core::Float;
use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
use furrier_core::__internal::{padded_trans_stride, scale_slice, transpose_strided_raw_dispatch};
use furrier_core::{
    Direction, FftError, FftPlan, FftPlan3D, FftWorkspace, MemBuffer, MemStack, Normalization,
    RfftPlan3D, StackReq,
};

use crate::disjoint::SendMutPtr;
use crate::grid2d::{
    par_fft_2d_scaled_with_stack, par_fft_2d_scratch_req, par_irfft_2d_scratch_req,
    par_irfft_2d_with_stack, par_rfft_2d_scratch_req, par_rfft_2d_with_stack,
};
use crate::{PAR_2D_SERIAL_THRESHOLD, ParallelFftError, check_cancelled, check_stack};

/// Number of adjacent axis-0 fibers gathered/scattered together per plane slice for full
/// cache-line utilization and SIMD strided transpose dispatch.
const AXIS0_FIBER_TILE: usize = 16;

/// Axis-0 tiled FFT geometry and transform parameters.
#[derive(Clone, Copy)]
struct Axis0FftConfig<F> {
    d0: usize,
    plane_size: usize,
    direction: Direction,
    scale: Option<F>,
}

/// Execute 1D FFTs along axis 0 (`d0` planes, `plane_size` fibers per plane) in parallel tiles
/// of up to 16 adjacent fibers using SIMD strided gather/scatter transposes into L1d-hot padded
/// worker-local scratch.
fn par_axis0_tiled_fft<F: Float>(
    scheduler: &WorkScheduler,
    axis0: &FftPlan<F>,
    data: &mut [Complex<F>],
    cfg: Axis0FftConfig<F>,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let Axis0FftConfig {
        d0,
        plane_size,
        direction,
        scale,
    } = cfg;
    if d0 <= 1 || plane_size == 0 {
        if let Some(s) = scale {
            scale_slice(data, s);
        }

        return Ok(());
    }

    let tile_w = AXIS0_FIBER_TILE.min(plane_size);
    let stride = padded_trans_stride(d0);
    let num_tiles = plane_size.div_ceil(tile_w);
    let tile_req = StackReq::new::<Complex<F>>(tile_w * stride).and(axis0.scratch_req());
    let data_p = SendMutPtr::new(data.as_mut_ptr());

    scheduler.par_for_each_with_options(
        num_tiles,
        opts.with_scratch(tile_req),
        |tile_idx, ctx| {
            let k_start = tile_idx * tile_w;
            let cnt = tile_w.min(plane_size - k_start);
            let (tile_uninit, rest) = ctx.stack.make_uninit::<Complex<F>>(cnt * stride);
            let tile_ptr = tile_uninit.as_mut_ptr().cast::<Complex<F>>();

            // SAFETY: each `tile_idx` owns strictly disjoint column strip `k_start..k_start + cnt`
            // across all `d0` planes; `tile_ptr` is worker-private with capacity `cnt * stride`.
            unsafe {
                transpose_strided_raw_dispatch(
                    data_p.ptr().add(k_start).cast_const(),
                    plane_size,
                    tile_ptr,
                    stride,
                    d0,
                    cnt,
                );
            }

            for b in 0..cnt {
                // SAFETY: gather transpose above initialized `tile_ptr[b * stride .. b * stride + d0]`.
                let fiber = unsafe { std::slice::from_raw_parts_mut(tile_ptr.add(b * stride), d0) };

                axis0
                    .process_with_stack(fiber, direction, rest)
                    .expect("scheduler guaranteed scratch and valid length");

                if let Some(s) = scale {
                    scale_slice(fiber, s);
                }
            }

            // SAFETY: exclusive ownership of column strip `k_start..k_start + cnt` across all `d0` planes.
            unsafe {
                transpose_strided_raw_dispatch(
                    tile_ptr.cast_const(),
                    stride,
                    data_p.ptr().add(k_start),
                    plane_size,
                    cnt,
                    d0,
                );
            }
        },
    )?;

    Ok(())
}

/// Scratch requirement for [`par_fft_3d_with_stack`] and [`par_ifft_3d_normalized_with_stack`].
#[must_use]
#[inline]
pub fn par_fft_3d_scratch_req<F: Float>(plan: &FftPlan3D<F>) -> StackReq {
    let (d0, d1, d2) = plan.shape();

    if d0 * d1 * d2 <= PAR_2D_SERIAL_THRESHOLD {
        return plan.scratch_req();
    }

    if d0 < 4 {
        par_fft_2d_scratch_req(plan.plane_plan())
    } else {
        StackReq::EMPTY
    }
}

fn par_fft_3d_scaled_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan3D<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let (d0, d1, d2) = plan.shape();
    let plane_size = d1 * d2;
    let total = d0 * plane_size;

    if data.len() != total {
        return Err(FftError::LengthMismatch {
            expected: total,
            actual: data.len(),
        }
        .into());
    }

    check_stack(stack, par_fft_3d_scratch_req(plan))?;
    check_cancelled(&opts)?;

    if total <= PAR_2D_SERIAL_THRESHOLD {
        plan.process_with_stack(data, direction, stack)?;

        if let Some(s) = scale {
            scale_slice(data, s);
        }

        return Ok(());
    }

    // 1. 2D transforms across all `d0` planes `(d1 x d2)`
    let plane_scale = if d0 == 1 { scale } else { None };

    if d0 >= 4 {
        let plane_plan = plan.plane_plan();

        scheduler
            .dispatch(opts.clone())
            .scratch(plane_plan.scratch_req())
            .for_each_chunks_mut(data, plane_size, |_, slice, ctx| {
                plane_plan
                    .process_with_stack(slice, direction, ctx.stack)
                    .expect("scheduler guaranteed scratch and valid length");

                if let Some(s) = plane_scale {
                    scale_slice(slice, s);
                }
            })?;
    } else {
        for plane in data.chunks_exact_mut(plane_size) {
            par_fft_2d_scaled_with_stack(
                scheduler,
                plan.plane_plan(),
                plane,
                direction,
                plane_scale,
                stack,
                opts.clone(),
            )?;
        }
    }

    if d0 == 1 {
        return Ok(());
    }

    // 2. Parallel 1D transforms along axis 0 gathering 16 adjacent fibers per SIMD tile
    par_axis0_tiled_fft(
        scheduler,
        plan.axis0_plan(),
        data,
        Axis0FftConfig {
            d0,
            plane_size,
            direction,
            scale,
        },
        opts,
    )
}

/// Execute a 3D complex FFT in parallel using caller-owned scratch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()` or `stack` cannot satisfy
/// `par_fft_3d_scratch_req(plan)`, or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_fft_3d_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan3D<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_fft_3d_scaled_with_stack(scheduler, plan, data, direction, None, stack, opts)
}

/// Execute a normalized (`1 / (d0 * d1 * d2)`) inverse 3D complex FFT in parallel using caller-owned scratch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()` or `stack` cannot satisfy
/// `par_fft_3d_scratch_req(plan)`, or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_ifft_3d_normalized_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan3D<F>,
    data: &mut [Complex<F>],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let scale = F::from_f64(1.0 / (plan.len() as f64));

    par_fft_3d_scaled_with_stack(
        scheduler,
        plan,
        data,
        Direction::Inverse,
        Some(scale),
        stack,
        opts,
    )
}

/// Execute a 3D complex FFT in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[inline]
pub fn par_fft_3d_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan3D<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_fft_3d_with_stack(
        scheduler,
        plan,
        data,
        direction,
        workspace.stack_for(par_fft_3d_scratch_req(plan)),
        opts,
    )
}

/// Execute a normalized (`1 / (d0 * d1 * d2)`) inverse 3D complex FFT in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[inline]
pub fn par_ifft_3d_normalized_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan3D<F>,
    data: &mut [Complex<F>],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_ifft_3d_normalized_with_stack(
        scheduler,
        plan,
        data,
        workspace.stack_for(par_fft_3d_scratch_req(plan)),
        opts,
    )
}

/// Execute a 3D complex FFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_fft_3d<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan3D<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_fft_3d_scratch_req(plan));

    par_fft_3d_with_stack(
        scheduler,
        plan,
        data,
        direction,
        MemStack::new(&mut mem),
        opts,
    )
}

/// Execute a normalized (`1 / (d0 * d1 * d2)`) inverse 3D complex FFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_ifft_3d_normalized<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan3D<F>,
    data: &mut [Complex<F>],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_fft_3d_scratch_req(plan));
    par_ifft_3d_normalized_with_stack(scheduler, plan, data, MemStack::new(&mut mem), opts)
}

/// Scratch requirement for [`par_rfft_3d_with_stack`].
#[must_use]
#[inline]
pub fn par_rfft_3d_scratch_req<F: Float>(plan: &RfftPlan3D<F>) -> StackReq {
    let (d0, d1, d2) = plan.shape();

    if d0 * d1 * d2 <= PAR_2D_SERIAL_THRESHOLD {
        return plan.forward_scratch_req();
    }

    if d0 < 4 {
        par_rfft_2d_scratch_req(plan.plane_plan())
    } else {
        StackReq::EMPTY
    }
}

/// Execute a forward 3D real-to-complex FFT in parallel using caller-owned scratch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
/// `plan.shape()` / `plan.spectrum_shape()`, or `stack` cannot satisfy
/// `par_rfft_3d_scratch_req(plan)`; or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_rfft_3d_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan3D<F>,
    input: &[F],
    output: &mut [Complex<F>],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let (d0, d1, d2) = plan.shape();
    let (_, _, spec_d2) = plan.spectrum_shape();
    let real_plane = d1 * d2;
    let spec_plane = d1 * spec_d2;
    let real_len = d0 * real_plane;
    let spec_len = d0 * spec_plane;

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

    check_stack(stack, par_rfft_3d_scratch_req(plan))?;
    check_cancelled(&opts)?;

    if real_len <= PAR_2D_SERIAL_THRESHOLD {
        plan.forward_with_stack(input, output, stack)?;
        return Ok(());
    }

    // 1. 2D RFFTs across all `d0` planes
    let plane_plan = plan.plane_plan();

    if d0 >= 4 {
        scheduler
            .dispatch(opts.clone())
            .scratch(plane_plan.forward_scratch_req())
            .for_each_chunks_mut(output, spec_plane, |p, out, ctx| {
                let inp = &input[p * real_plane..(p + 1) * real_plane];
                plane_plan
                    .forward_with_stack(inp, out, ctx.stack)
                    .expect("scheduler guaranteed scratch and valid length");
            })?;
    } else {
        for p in 0..d0 {
            let inp = &input[p * real_plane..(p + 1) * real_plane];
            let out = &mut output[p * spec_plane..(p + 1) * spec_plane];
            par_rfft_2d_with_stack(scheduler, plane_plan, inp, out, stack, opts.clone())?;
        }
    }

    if d0 == 1 {
        return Ok(());
    }

    // 2. Parallel 1D complex FFTs along axis 0 gathering 16 adjacent fibers per SIMD tile
    par_axis0_tiled_fft(
        scheduler,
        plan.axis0_plan(),
        output,
        Axis0FftConfig {
            d0,
            plane_size: spec_plane,
            direction: Direction::Forward,
            scale: None,
        },
        opts,
    )
}

/// Execute a forward 3D real-to-complex FFT in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
/// `plan.shape()` / `plan.spectrum_shape()`, or [`ParallelFftError::Cancelled`] if cancelled
/// via `opts`.
#[inline]
pub fn par_rfft_3d_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan3D<F>,
    input: &[F],
    output: &mut [Complex<F>],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_rfft_3d_with_stack(
        scheduler,
        plan,
        input,
        output,
        workspace.stack_for(par_rfft_3d_scratch_req(plan)),
        opts,
    )
}

/// Execute a forward 3D real-to-complex FFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `input.len()` or `output.len()` does not match
/// `plan.shape()` / `plan.spectrum_shape()`, or [`ParallelFftError::Cancelled`] if cancelled
/// via `opts`.
pub fn par_rfft_3d<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan3D<F>,
    input: &[F],
    output: &mut [Complex<F>],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_rfft_3d_scratch_req(plan));

    par_rfft_3d_with_stack(
        scheduler,
        plan,
        input,
        output,
        MemStack::new(&mut mem),
        opts,
    )
}

/// Scratch requirement for [`par_irfft_3d_with_stack`].
#[must_use]
#[inline]
pub fn par_irfft_3d_scratch_req<F: Float>(plan: &RfftPlan3D<F>) -> StackReq {
    let (d0, d1, d2) = plan.shape();

    if d0 * d1 * d2 <= PAR_2D_SERIAL_THRESHOLD {
        return plan.inverse_scratch_req();
    }

    let (_, _, spec_d2) = plan.spectrum_shape();
    let spec_req = StackReq::new::<Complex<F>>(d0 * d1 * spec_d2);

    if d0 < 4 {
        spec_req.and(par_irfft_2d_scratch_req(plan.plane_plan()))
    } else {
        spec_req
    }
}

/// Execute an inverse 3D complex-to-real FFT in parallel using caller-owned scratch (zero heap allocations).
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `spectrum.len()` or `output.len()` does not match
/// `plan.spectrum_shape()` / `plan.shape()`, or `stack` cannot satisfy
/// `par_irfft_3d_scratch_req(plan)`; or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_irfft_3d_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan3D<F>,
    spectrum: &[Complex<F>],
    output: &mut [F],
    normalization: Normalization,
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let (d0, d1, d2) = plan.shape();
    let (_, _, spec_d2) = plan.spectrum_shape();
    let real_plane = d1 * d2;
    let spec_plane = d1 * spec_d2;
    let real_len = d0 * real_plane;
    let spec_len = d0 * spec_plane;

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

    check_stack(stack, par_irfft_3d_scratch_req(plan))?;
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

    let scale = normalization
        .scale_factor(Direction::Inverse, real_len)
        .map(F::from_f64);

    // 1. Copy spectrum into scratch working buffer & inverse 1D complex FFT along axis 0
    let (work_spec_uninit, rest) = stack.make_uninit::<Complex<F>>(spec_len);

    for (dst, &src) in work_spec_uninit.iter_mut().zip(spectrum.iter()) {
        dst.write(src);
    }

    // SAFETY: every element of `work_spec_uninit` was initialized from `spectrum`.
    let work_spec = unsafe {
        std::slice::from_raw_parts_mut(work_spec_uninit.as_mut_ptr().cast::<Complex<F>>(), spec_len)
    };

    if d0 > 1 {
        par_axis0_tiled_fft(
            scheduler,
            plan.axis0_plan(),
            work_spec,
            Axis0FftConfig {
                d0,
                plane_size: spec_plane,
                direction: Direction::Inverse,
                scale: None,
            },
            opts.clone(),
        )?;
    }

    // 2. Inverse 2D RFFT across all `d0` planes, fusing final scale into output planes
    let plane_plan = plan.plane_plan();

    if d0 >= 4 {
        scheduler
            .dispatch(opts)
            .scratch(plane_plan.inverse_scratch_req())
            .for_each_chunks_mut(output, real_plane, |p, out, ctx| {
                let sp = &work_spec[p * spec_plane..(p + 1) * spec_plane];

                plane_plan
                    .inverse_with_stack(sp, out, ctx.stack)
                    .expect("scheduler guaranteed scratch and valid length");

                if let Some(s) = scale {
                    for x in out.iter_mut() {
                        *x *= s;
                    }
                }
            })?;
    } else {
        for p in 0..d0 {
            let sp = &work_spec[p * spec_plane..(p + 1) * spec_plane];
            let out = &mut output[p * real_plane..(p + 1) * real_plane];

            par_irfft_2d_with_stack(
                scheduler,
                plane_plan,
                sp,
                out,
                Normalization::Unnormalized,
                rest,
                opts.clone(),
            )?;

            if let Some(s) = scale {
                for x in out.iter_mut() {
                    *x *= s;
                }
            }
        }
    }

    Ok(())
}

/// Execute an inverse 3D complex-to-real FFT in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `spectrum.len()` or `output.len()` does not match
/// `plan.spectrum_shape()` / `plan.shape()`, or [`ParallelFftError::Cancelled`] if cancelled
/// via `opts`.
#[inline]
pub fn par_irfft_3d_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan3D<F>,
    spectrum: &[Complex<F>],
    output: &mut [F],
    normalization: Normalization,
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_irfft_3d_with_stack(
        scheduler,
        plan,
        spectrum,
        output,
        normalization,
        workspace.stack_for(par_irfft_3d_scratch_req(plan)),
        opts,
    )
}

/// Execute an inverse 3D complex-to-real FFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `spectrum.len()` or `output.len()` does not match
/// `plan.spectrum_shape()` / `plan.shape()`, or [`ParallelFftError::Cancelled`] if cancelled
/// via `opts`.
pub fn par_irfft_3d<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RfftPlan3D<F>,
    spectrum: &[Complex<F>],
    output: &mut [F],
    normalization: Normalization,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_irfft_3d_scratch_req(plan));

    par_irfft_3d_with_stack(
        scheduler,
        plan,
        spectrum,
        output,
        normalization,
        MemStack::new(&mut mem),
        opts,
    )
}
