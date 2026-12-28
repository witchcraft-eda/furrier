//! Lock-free multi-threaded 1D, 2D, and 3D Non-Uniform FFT drivers (Types 1 and 2).
//!
//! Type-1 spreading partitions fine-grid axis 0 into an even number of stripes of width `>= w`
//! and executes two disjoint color passes (even stripes, then odd stripes) using safe
//! `split_at_mut` ownership — achieving zero locks, zero atomics, and zero `unsafe` code.

use broomstick_complex::Complex;
use broomstick_core::Float;
use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
use furrier_core::{
    Direction, FftError, FftWorkspace, MemStack, NufftPlan1D, NufftPlan2D, NufftPlan3D, StackReq,
};

use crate::fft1d::{par_fft_1d_scratch_req, par_fft_1d_with_stack};
use crate::grid2d::{par_fft_2d_scratch_req, par_fft_2d_with_stack};
use crate::grid3d::{par_fft_3d_scratch_req, par_fft_3d_with_stack};
use crate::{ParallelFftError, check_cancelled};

/// Minimum point count to engage multi-threaded 1D NUFFT spreading/interpolation.
const PAR_NUFFT_1D_THRESHOLD: usize = 2048;

/// Minimum point count to engage multi-threaded 2D NUFFT spreading/interpolation.
const PAR_NUFFT_2D_THRESHOLD: usize = 1024;

/// Minimum point count to engage multi-threaded 3D NUFFT spreading/interpolation.
const PAR_NUFFT_3D_THRESHOLD: usize = 512;

/// Number of points processed per Type-2 parallel interpolation chunk.
const INTERP_CHUNK: usize = 256;

#[inline]
fn validate_finite<F: Float>(coords: &[F]) -> Result<(), ParallelFftError> {
    for &v in coords {
        if !v.is_finite() {
            return Err(FftError::InvalidParameter {
                message: "NUFFT coordinates must be finite".into(),
            }
            .into());
        }
    }

    Ok(())
}

#[inline]
fn stripe_edge(b: usize, nf0: usize, num_stripes: usize) -> usize {
    b * nf0 / num_stripes
}

#[inline]
fn stripe_for_row(start0: usize, nf0: usize, num_stripes: usize) -> usize {
    let mut b = (((start0 as u128) * (num_stripes as u128)) / (nf0 as u128)) as usize;
    if b >= num_stripes {
        b = num_stripes - 1;
    }

    while b + 1 < num_stripes && start0 >= stripe_edge(b + 1, nf0, num_stripes) {
        b += 1;
    }

    while b > 0 && start0 < stripe_edge(b, nf0, num_stripes) {
        b -= 1;
    }

    b
}

/// Scratch requirement for zero-allocation single-pass stripe counting sort + two-color spread.
#[inline]
fn stripe_spread_scratch_req<F: Float>(num_points: usize, num_stripes: usize) -> StackReq {
    if num_stripes < 4 || num_points == 0 {
        return StackReq::EMPTY;
    }

    let pairs = num_stripes / 2;

    StackReq::new::<usize>(num_stripes + 1)
        .and(StackReq::new::<u32>(num_points))
        .and(StackReq::new::<usize>(num_points))
        .and(StackReq::new::<usize>(num_stripes).or(StackReq::new::<StripeTask<'_, '_, F>>(pairs)))
}

/// Axis-0 stripe geometry for lock-free two-color NUFFT spreading.
#[derive(Clone, Copy)]
struct StripeLayout {
    nf0: usize,
    plane_len: usize,
    num_stripes: usize,
}

/// Scheduler and dispatch options bundled for two-color stripe spreading.
#[derive(Clone, Copy)]
struct StripeSchedule<'a> {
    scheduler: &'a WorkScheduler,
    opts: &'a DispatchOptions,
}

/// Partition `0..num_points` into `layout.num_stripes` axis-0 stripes inside `stack` (zero heap
/// allocations, single pass over `start_row_of`) and execute lock-free two-color stripe spreading.
fn partition_and_spread_two_color<F: Float, R, S>(
    sched: StripeSchedule<'_>,
    layout: StripeLayout,
    grid: &mut [Complex<F>],
    num_points: usize,
    stack: &mut MemStack,
    start_row_of: R,
    spread_point: S,
) -> Result<(), ParallelFftError>
where
    R: Fn(usize) -> usize,
    S: Fn(usize, usize, &mut [Complex<F>], &mut [Complex<F>]) + Sync,
{
    let StripeLayout {
        nf0, num_stripes, ..
    } = layout;

    debug_assert!(num_stripes >= 4 && num_stripes.is_multiple_of(2));

    let (mut offsets, rest) = stack.make_with(num_stripes + 1, |_| 0usize);
    let (mut stripes, rest) = rest.make_with(num_points, |_| 0u32);

    for (j, slot) in stripes.iter_mut().enumerate() {
        let b = stripe_for_row(start_row_of(j), nf0, num_stripes);
        *slot = b as u32;
        offsets[b] += 1;
    }

    let mut acc = 0usize;
    for slot in offsets.iter_mut().take(num_stripes) {
        let count = *slot;
        *slot = acc;
        acc += count;
    }
    offsets[num_stripes] = acc;

    let (mut order, rest) = rest.make_with(num_points, |_| 0usize);

    {
        let (mut cursors, _) = rest.make_with(num_stripes, |b| offsets[b]);

        for (j, &b_u32) in stripes.iter().enumerate() {
            let b = b_u32 as usize;
            let pos = cursors[b];
            cursors[b] = pos + 1;
            order[pos] = j;
        }
    }

    par_spread_two_color(sched, layout, grid, &offsets, &order, rest, spread_point)
}

/// Disjoint per-stripe task owning exclusive mutable grid slices for one color pass.
struct StripeTask<'a, 'b, F: Float> {
    pts: &'a [usize],
    r_start: usize,
    first: &'b mut [Complex<F>],
    second: &'b mut [Complex<F>],
}

/// Execute lock-free two-color stripe spreading across `grid` (outer length `nf0`, slab `plane_len`)
/// using `task_stack` for zero heap allocations.
fn par_spread_two_color<F: Float, S>(
    sched: StripeSchedule<'_>,
    layout: StripeLayout,
    grid: &mut [Complex<F>],
    offsets: &[usize],
    order: &[usize],
    task_stack: &mut MemStack,
    spread_point: S,
) -> Result<(), ParallelFftError>
where
    S: Fn(usize, usize, &mut [Complex<F>], &mut [Complex<F>]) + Sync,
{
    let StripeLayout {
        nf0,
        plane_len,
        num_stripes,
    } = layout;

    debug_assert!(num_stripes >= 4 && num_stripes.is_multiple_of(2));
    let pairs = num_stripes / 2;

    // Color 0: even stripes `0, 2, ..., num_stripes - 2` (disjoint contiguous pairs).
    {
        let mut rem = &mut grid[..];
        let (mut tasks, _) = task_stack.make_with(pairs, |p| {
            let b = 2 * p;
            let r_start = stripe_edge(b, nf0, num_stripes);
            let r_end = stripe_edge(b + 2, nf0, num_stripes);
            let (first, next) =
                std::mem::take(&mut rem).split_at_mut((r_end - r_start) * plane_len);
            rem = next;

            StripeTask {
                pts: &order[offsets[b]..offsets[b + 1]],
                r_start,
                first,
                second: &mut [],
            }
        });

        let sp = &spread_point;

        sched
            .scheduler
            .dispatch(sched.opts.clone())
            .for_each_chunks_mut(&mut tasks, 1, |_, slot, _| {
                let task = &mut slot[0];

                for &j in task.pts {
                    sp(j, task.r_start, task.first, task.second);
                }
            })?;
    }

    // Color 1: odd stripes `1, 3, ..., num_stripes - 1` (last stripe wraps safely into `head`).
    {
        let head_rows = stripe_edge(1, nf0, num_stripes);
        let (head, rem_init) = grid.split_at_mut(head_rows * plane_len);
        let mut rem = rem_init;
        let mut head_opt = Some(head);
        let last_b = num_stripes - 1;

        let (mut tasks, _) = task_stack.make_with(pairs, |p| {
            if p + 1 < pairs {
                let b = 2 * p + 1;
                let r_start = stripe_edge(b, nf0, num_stripes);
                let r_end = stripe_edge(b + 2, nf0, num_stripes);
                let (first, next) =
                    std::mem::take(&mut rem).split_at_mut((r_end - r_start) * plane_len);
                rem = next;

                StripeTask {
                    pts: &order[offsets[b]..offsets[b + 1]],
                    r_start,
                    first,
                    second: &mut [],
                }
            } else {
                let last_start = stripe_edge(last_b, nf0, num_stripes);

                StripeTask {
                    pts: &order[offsets[last_b]..offsets[last_b + 1]],
                    r_start: last_start,
                    first: std::mem::take(&mut rem),
                    second: head_opt.take().expect("last odd stripe consumes head"),
                }
            }
        });

        let sp = &spread_point;

        sched
            .scheduler
            .dispatch(sched.opts.clone())
            .for_each_chunks_mut(&mut tasks, 1, |_, slot, _| {
                let task = &mut slot[0];

                for &j in task.pts {
                    sp(j, task.r_start, task.first, task.second);
                }
            })?;
    }

    Ok(())
}

#[inline]
fn choose_num_stripes(scheduler: &WorkScheduler, nf0: usize, w: usize) -> usize {
    let max_stripes = (nf0 / w).min(scheduler.total_lanes().max(2) * 4);
    max_stripes & !1
}

// ============================================================================
// 1D Parallel NUFFT
// ============================================================================

/// Execute a 1D Type-1 NUFFT in parallel using lock-free two-color stripe spreading and
/// parallel fine-grid FFT, reusing a growable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `x.len() != strengths.len()`,
/// `output.len() != plan.num_modes()`, or any coordinate in `x` is non-finite; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[allow(clippy::too_many_arguments)]
pub fn par_nufft_1d_type1_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &NufftPlan1D<F>,
    x: &[F],
    strengths: &[Complex<F>],
    output: &mut [Complex<F>],
    direction: Direction,
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    if x.len() != strengths.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        }
        .into());
    }

    if output.len() != plan.num_modes() {
        return Err(FftError::LengthMismatch {
            expected: plan.num_modes(),
            actual: output.len(),
        }
        .into());
    }

    check_cancelled(&opts)?;

    if x.is_empty() {
        output.fill(Complex::new(F::ZERO, F::ZERO));
        return Ok(());
    }

    let nf = plan.grid_len();
    let w = plan.kernel_width();
    let num_stripes = choose_num_stripes(scheduler, nf, w);

    if x.len() < PAR_NUFFT_1D_THRESHOLD || num_stripes < 4 {
        plan.type1_with(x, strengths, output, direction, workspace)?;
        return Ok(());
    }

    validate_finite(x)?;

    let stripe_req = stripe_spread_scratch_req::<F>(x.len(), num_stripes);
    let req =
        StackReq::new::<Complex<F>>(nf).and(par_fft_1d_scratch_req(plan.fft_plan()).or(stripe_req));
    let stack = workspace.stack_for(req);
    let (mut grid, rest) = stack.make_with(nf, |_| Complex::new(F::ZERO, F::ZERO));

    partition_and_spread_two_color(
        StripeSchedule {
            scheduler,
            opts: &opts,
        },
        StripeLayout {
            nf0: nf,
            plane_len: 1,
            num_stripes,
        },
        &mut grid,
        x.len(),
        rest,
        |j| plan.fold_start_cell(x[j]),
        |j, r_start, first, second| {
            plan.spread_point_into_pair(first, r_start, second, x[j], strengths[j]);
        },
    )?;

    par_fft_1d_with_stack(scheduler, plan.fft_plan(), &mut grid, direction, rest, opts)?;

    plan.extract_deconv_modes(&grid, output);
    Ok(())
}

/// Execute a 1D Type-1 NUFFT in parallel using lock-free two-color stripe spreading.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `x.len() != strengths.len()`,
/// `output.len() != plan.num_modes()`, or any coordinate in `x` is non-finite; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_nufft_1d_type1<F: Float>(
    scheduler: &WorkScheduler,
    plan: &NufftPlan1D<F>,
    x: &[F],
    strengths: &[Complex<F>],
    output: &mut [Complex<F>],
    direction: Direction,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut ws = FftWorkspace::new();
    par_nufft_1d_type1_with(
        scheduler, plan, x, strengths, output, direction, &mut ws, opts,
    )
}

/// Execute a 1D Type-2 NUFFT in parallel reusing a growable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `modes.len() != plan.num_modes()`,
/// `output.len() != x.len()`, or any coordinate in `x` is non-finite; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[allow(clippy::too_many_arguments)]
pub fn par_nufft_1d_type2_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &NufftPlan1D<F>,
    x: &[F],
    modes: &[Complex<F>],
    output: &mut [Complex<F>],
    direction: Direction,
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    if modes.len() != plan.num_modes() {
        return Err(FftError::LengthMismatch {
            expected: plan.num_modes(),
            actual: modes.len(),
        }
        .into());
    }

    if output.len() != x.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: output.len(),
        }
        .into());
    }

    check_cancelled(&opts)?;

    if x.is_empty() {
        return Ok(());
    }

    if x.len() < PAR_NUFFT_1D_THRESHOLD {
        plan.type2_with(x, modes, output, direction, workspace)?;
        return Ok(());
    }

    validate_finite(x)?;

    let nf = plan.grid_len();
    let req = StackReq::new::<Complex<F>>(nf).and(par_fft_1d_scratch_req(plan.fft_plan()));
    let stack = workspace.stack_for(req);
    let (mut grid, fft_stack) = stack.make_with(nf, |_| Complex::new(F::ZERO, F::ZERO));

    plan.embed_deconv_modes(modes, &mut grid);
    par_fft_1d_with_stack(
        scheduler,
        plan.fft_plan(),
        &mut grid,
        direction,
        fft_stack,
        opts.clone(),
    )?;

    let grid_ref: &[Complex<F>] = &grid;
    scheduler.dispatch(opts).for_each_chunks_mut(
        output,
        INTERP_CHUNK,
        |chunk_idx, out_chunk, _| {
            let base = chunk_idx * INTERP_CHUNK;
            for (k, slot) in out_chunk.iter_mut().enumerate() {
                *slot = plan.interp_point_finite(grid_ref, x[base + k]);
            }
        },
    )?;

    Ok(())
}

/// Execute a 1D Type-2 NUFFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `modes.len() != plan.num_modes()`,
/// `output.len() != x.len()`, or any coordinate in `x` is non-finite; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_nufft_1d_type2<F: Float>(
    scheduler: &WorkScheduler,
    plan: &NufftPlan1D<F>,
    x: &[F],
    modes: &[Complex<F>],
    output: &mut [Complex<F>],
    direction: Direction,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut ws = FftWorkspace::new();
    par_nufft_1d_type2_with(scheduler, plan, x, modes, output, direction, &mut ws, opts)
}

// ============================================================================
// 2D Parallel NUFFT
// ============================================================================

/// Execute a 2D Type-1 NUFFT in parallel using lock-free two-color stripe spreading,
/// parallel 2D fine-grid FFT, and parallel deconvolution, reusing a [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `x`, `y`, and `strengths` differ in length,
/// `output.len() != plan.num_modes()`, or any coordinate in `x` or `y` is non-finite; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[allow(clippy::too_many_arguments)]
pub fn par_nufft_2d_type1_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &NufftPlan2D<F>,
    x: &[F],
    y: &[F],
    strengths: &[Complex<F>],
    output: &mut [Complex<F>],
    direction: Direction,
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    if x.len() != y.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        }
        .into());
    }

    if x.len() != strengths.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        }
        .into());
    }

    if output.len() != plan.num_modes() {
        return Err(FftError::LengthMismatch {
            expected: plan.num_modes(),
            actual: output.len(),
        }
        .into());
    }

    check_cancelled(&opts)?;

    if x.is_empty() {
        output.fill(Complex::new(F::ZERO, F::ZERO));
        return Ok(());
    }

    let (nf0, nf1) = plan.grid_shape();
    let w = plan.kernel_width();
    let num_stripes = choose_num_stripes(scheduler, nf0, w);

    if x.len() < PAR_NUFFT_2D_THRESHOLD && (nf0 * nf1) < crate::PAR_2D_SERIAL_THRESHOLD {
        plan.type1_with(x, y, strengths, output, direction, workspace)?;
        return Ok(());
    }

    validate_finite(x)?;
    validate_finite(y)?;

    let use_stripes = x.len() >= PAR_NUFFT_2D_THRESHOLD && num_stripes >= 4;
    let stripe_req = if use_stripes {
        stripe_spread_scratch_req::<F>(x.len(), num_stripes)
    } else {
        StackReq::EMPTY
    };
    let req = StackReq::new::<Complex<F>>(nf0 * nf1)
        .and(par_fft_2d_scratch_req(plan.fft_plan()).or(stripe_req));
    let stack = workspace.stack_for(req);
    let (mut grid, rest) = stack.make_with(nf0 * nf1, |_| Complex::new(F::ZERO, F::ZERO));

    if use_stripes {
        partition_and_spread_two_color(
            StripeSchedule {
                scheduler,
                opts: &opts,
            },
            StripeLayout {
                nf0,
                plane_len: nf1,
                num_stripes,
            },
            &mut grid,
            x.len(),
            rest,
            |j| plan.fold_axis0_start_cell(x[j]),
            |j, r_start, first, second| {
                plan.spread_point_into_pair(first, r_start, second, x[j], y[j], strengths[j]);
            },
        )?;
    } else {
        for j in 0..x.len() {
            plan.spread_point_finite(&mut grid, x[j], y[j], strengths[j]);
        }
    }

    par_fft_2d_with_stack(
        scheduler,
        plan.fft_plan(),
        &mut grid,
        direction,
        rest,
        opts.clone(),
    )?;

    let (_, n1) = plan.shape();
    let grid_ref: &[Complex<F>] = &grid;
    scheduler
        .dispatch(opts)
        .for_each_chunks_mut(output, n1, |idx0, out_row, _| {
            plan.extract_deconv_row(idx0, grid_ref, out_row);
        })?;

    Ok(())
}

/// Execute a 2D Type-1 NUFFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `x`, `y`, and `strengths` differ in length,
/// `output.len() != plan.num_modes()`, or any coordinate in `x` or `y` is non-finite; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[allow(clippy::too_many_arguments)]
pub fn par_nufft_2d_type1<F: Float>(
    scheduler: &WorkScheduler,
    plan: &NufftPlan2D<F>,
    x: &[F],
    y: &[F],
    strengths: &[Complex<F>],
    output: &mut [Complex<F>],
    direction: Direction,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut ws = FftWorkspace::new();
    par_nufft_2d_type1_with(
        scheduler, plan, x, y, strengths, output, direction, &mut ws, opts,
    )
}

/// Execute a 2D Type-2 NUFFT in parallel reusing a [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `x`, `y`, and `output` differ in length,
/// `modes.len() != plan.num_modes()`, or any coordinate in `x` or `y` is non-finite; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[allow(clippy::too_many_arguments)]
pub fn par_nufft_2d_type2_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &NufftPlan2D<F>,
    x: &[F],
    y: &[F],
    modes: &[Complex<F>],
    output: &mut [Complex<F>],
    direction: Direction,
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    if x.len() != y.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        }
        .into());
    }

    if modes.len() != plan.num_modes() {
        return Err(FftError::LengthMismatch {
            expected: plan.num_modes(),
            actual: modes.len(),
        }
        .into());
    }

    if output.len() != x.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: output.len(),
        }
        .into());
    }

    check_cancelled(&opts)?;

    if x.is_empty() {
        return Ok(());
    }

    let (nf0, nf1) = plan.grid_shape();
    if x.len() < PAR_NUFFT_2D_THRESHOLD && (nf0 * nf1) < crate::PAR_2D_SERIAL_THRESHOLD {
        plan.type2_with(x, y, modes, output, direction, workspace)?;
        return Ok(());
    }

    validate_finite(x)?;
    validate_finite(y)?;

    let req = StackReq::new::<Complex<F>>(nf0 * nf1).and(par_fft_2d_scratch_req(plan.fft_plan()));
    let stack = workspace.stack_for(req);
    let (mut grid, fft_stack) = stack.make_with(nf0 * nf1, |_| Complex::new(F::ZERO, F::ZERO));

    plan.embed_deconv_modes(modes, &mut grid);
    par_fft_2d_with_stack(
        scheduler,
        plan.fft_plan(),
        &mut grid,
        direction,
        fft_stack,
        opts.clone(),
    )?;

    let grid_ref: &[Complex<F>] = &grid;
    scheduler.dispatch(opts).for_each_chunks_mut(
        output,
        INTERP_CHUNK,
        |chunk_idx, out_chunk, _| {
            let base = chunk_idx * INTERP_CHUNK;
            for (k, slot) in out_chunk.iter_mut().enumerate() {
                let idx = base + k;
                *slot = plan.interp_point_finite(grid_ref, x[idx], y[idx]);
            }
        },
    )?;

    Ok(())
}

/// Execute a 2D Type-2 NUFFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `x`, `y`, and `output` differ in length,
/// `modes.len() != plan.num_modes()`, or any coordinate in `x` or `y` is non-finite; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[allow(clippy::too_many_arguments)]
pub fn par_nufft_2d_type2<F: Float>(
    scheduler: &WorkScheduler,
    plan: &NufftPlan2D<F>,
    x: &[F],
    y: &[F],
    modes: &[Complex<F>],
    output: &mut [Complex<F>],
    direction: Direction,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut ws = FftWorkspace::new();
    par_nufft_2d_type2_with(
        scheduler, plan, x, y, modes, output, direction, &mut ws, opts,
    )
}

// ============================================================================
// 3D Parallel NUFFT
// ============================================================================

/// Execute a 3D Type-1 NUFFT in parallel using lock-free two-color stripe spreading,
/// parallel 3D fine-grid FFT, and parallel plane deconvolution, reusing a [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `x`, `y`, `z`, and `strengths` differ in length,
/// `output.len() != plan.num_modes()`, or any coordinate in `x`, `y`, or `z` is non-finite; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[allow(clippy::too_many_arguments)]
pub fn par_nufft_3d_type1_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &NufftPlan3D<F>,
    x: &[F],
    y: &[F],
    z: &[F],
    strengths: &[Complex<F>],
    output: &mut [Complex<F>],
    direction: Direction,
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    if x.len() != y.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        }
        .into());
    }

    if x.len() != z.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: z.len(),
        }
        .into());
    }

    if x.len() != strengths.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        }
        .into());
    }

    if output.len() != plan.num_modes() {
        return Err(FftError::LengthMismatch {
            expected: plan.num_modes(),
            actual: output.len(),
        }
        .into());
    }

    check_cancelled(&opts)?;

    if x.is_empty() {
        output.fill(Complex::new(F::ZERO, F::ZERO));
        return Ok(());
    }

    let (nf0, nf1, nf2) = plan.grid_shape();
    let plane_stride = nf1 * nf2;
    let total_grid = nf0 * plane_stride;
    let w = plan.kernel_width();
    let num_stripes = choose_num_stripes(scheduler, nf0, w);

    if x.len() < PAR_NUFFT_3D_THRESHOLD && total_grid < crate::PAR_2D_SERIAL_THRESHOLD {
        plan.type1_with(x, y, z, strengths, output, direction, workspace)?;
        return Ok(());
    }

    validate_finite(x)?;
    validate_finite(y)?;
    validate_finite(z)?;

    let use_stripes = x.len() >= PAR_NUFFT_3D_THRESHOLD && num_stripes >= 4;
    let stripe_req = if use_stripes {
        stripe_spread_scratch_req::<F>(x.len(), num_stripes)
    } else {
        StackReq::EMPTY
    };
    let req = StackReq::new::<Complex<F>>(total_grid)
        .and(par_fft_3d_scratch_req(plan.fft_plan()).or(stripe_req));
    let stack = workspace.stack_for(req);
    let (mut grid, rest) = stack.make_with(total_grid, |_| Complex::new(F::ZERO, F::ZERO));

    if use_stripes {
        partition_and_spread_two_color(
            StripeSchedule {
                scheduler,
                opts: &opts,
            },
            StripeLayout {
                nf0,
                plane_len: plane_stride,
                num_stripes,
            },
            &mut grid,
            x.len(),
            rest,
            |j| plan.fold_axis0_start_cell(x[j]),
            |j, r_start, first, second| {
                plan.spread_point_into_pair(
                    first,
                    r_start,
                    second,
                    [x[j], y[j], z[j]],
                    strengths[j],
                );
            },
        )?;
    } else {
        for j in 0..x.len() {
            plan.spread_point_finite(&mut grid, x[j], y[j], z[j], strengths[j]);
        }
    }

    par_fft_3d_with_stack(
        scheduler,
        plan.fft_plan(),
        &mut grid,
        direction,
        rest,
        opts.clone(),
    )?;

    let (_, n1, n2) = plan.shape();
    let mode_plane = n1 * n2;
    let grid_ref: &[Complex<F>] = &grid;

    scheduler
        .dispatch(opts)
        .for_each_chunks_mut(output, mode_plane, |idx0, out_plane, _| {
            plan.extract_deconv_plane(idx0, grid_ref, out_plane);
        })?;

    Ok(())
}

/// Execute a 3D Type-1 NUFFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `x`, `y`, `z`, and `strengths` differ in length,
/// `output.len() != plan.num_modes()`, or any coordinate in `x`, `y`, or `z` is non-finite; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[allow(clippy::too_many_arguments)]
pub fn par_nufft_3d_type1<F: Float>(
    scheduler: &WorkScheduler,
    plan: &NufftPlan3D<F>,
    x: &[F],
    y: &[F],
    z: &[F],
    strengths: &[Complex<F>],
    output: &mut [Complex<F>],
    direction: Direction,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut ws = FftWorkspace::new();
    par_nufft_3d_type1_with(
        scheduler, plan, x, y, z, strengths, output, direction, &mut ws, opts,
    )
}

/// Execute a 3D Type-2 NUFFT in parallel reusing a [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `x`, `y`, `z`, and `output` differ in length,
/// `modes.len() != plan.num_modes()`, or any coordinate in `x`, `y`, or `z` is non-finite; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[allow(clippy::too_many_arguments)]
pub fn par_nufft_3d_type2_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &NufftPlan3D<F>,
    x: &[F],
    y: &[F],
    z: &[F],
    modes: &[Complex<F>],
    output: &mut [Complex<F>],
    direction: Direction,
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    if x.len() != y.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        }
        .into());
    }

    if x.len() != z.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: z.len(),
        }
        .into());
    }

    if modes.len() != plan.num_modes() {
        return Err(FftError::LengthMismatch {
            expected: plan.num_modes(),
            actual: modes.len(),
        }
        .into());
    }

    if output.len() != x.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: output.len(),
        }
        .into());
    }

    check_cancelled(&opts)?;

    if x.is_empty() {
        return Ok(());
    }

    let (nf0, nf1, nf2) = plan.grid_shape();
    let total_grid = nf0 * nf1 * nf2;

    if x.len() < PAR_NUFFT_3D_THRESHOLD && total_grid < crate::PAR_2D_SERIAL_THRESHOLD {
        plan.type2_with(x, y, z, modes, output, direction, workspace)?;
        return Ok(());
    }

    validate_finite(x)?;
    validate_finite(y)?;
    validate_finite(z)?;

    let req = StackReq::new::<Complex<F>>(total_grid).and(par_fft_3d_scratch_req(plan.fft_plan()));
    let stack = workspace.stack_for(req);
    let (mut grid, fft_stack) = stack.make_with(total_grid, |_| Complex::new(F::ZERO, F::ZERO));

    plan.embed_deconv_modes(modes, &mut grid);
    par_fft_3d_with_stack(
        scheduler,
        plan.fft_plan(),
        &mut grid,
        direction,
        fft_stack,
        opts.clone(),
    )?;

    let grid_ref: &[Complex<F>] = &grid;
    scheduler.dispatch(opts).for_each_chunks_mut(
        output,
        INTERP_CHUNK,
        |chunk_idx, out_chunk, _| {
            let base = chunk_idx * INTERP_CHUNK;
            for (k, slot) in out_chunk.iter_mut().enumerate() {
                let idx = base + k;
                *slot = plan.interp_point_finite(grid_ref, x[idx], y[idx], z[idx]);
            }
        },
    )?;

    Ok(())
}

/// Execute a 3D Type-2 NUFFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `x`, `y`, `z`, and `output` differ in length,
/// `modes.len() != plan.num_modes()`, or any coordinate in `x`, `y`, or `z` is non-finite; or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[allow(clippy::too_many_arguments)]
pub fn par_nufft_3d_type2<F: Float>(
    scheduler: &WorkScheduler,
    plan: &NufftPlan3D<F>,
    x: &[F],
    y: &[F],
    z: &[F],
    modes: &[Complex<F>],
    output: &mut [Complex<F>],
    direction: Direction,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut ws = FftWorkspace::new();
    par_nufft_3d_type2_with(
        scheduler, plan, x, y, z, modes, output, direction, &mut ws, opts,
    )
}
