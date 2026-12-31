use broomstick_complex::Complex;
use broomstick_core::Float;
use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
use furrier_core::__internal::{
    cmul_slice_dir, dif_padded_stride, dif_split_radix4, dif_split_radix8, padded_trans_stride,
    scale_slice, transpose_strided_raw_dispatch,
};
use furrier_core::{Direction, FftError, FftPlan, FftWorkspace, MemBuffer, MemStack, StackReq};

use crate::disjoint::{SendConstPtr, SendMutPtr, TransposeDims, par_transpose_strided_from_uninit};
use crate::{ParallelFftError, check_cancelled, check_stack, par_1d_single_threshold};

/// Choose an L1d-hot panel width (multiple of 8 when `>= 8`) for parallel 2-sweep 4-step FFTs
/// while exposing at least `2 * n_lanes` parallel panels across worker threads.
#[inline]
fn par_four_step_panel_width<F: Float>(
    inner_len: usize,
    outer_len: usize,
    n_lanes: usize,
) -> usize {
    const L1_PANEL_BYTES: usize = 48 * 1024;

    let row_bytes = padded_trans_stride(inner_len)
        .saturating_mul(std::mem::size_of::<Complex<F>>())
        .max(1);
    let l1_max = (L1_PANEL_BYTES / row_bytes).clamp(8, 64);
    let par_target = outer_len.div_ceil(n_lanes.saturating_mul(2).max(1));
    let raw = l1_max.min(par_target.max(8));
    let rounded = if raw >= 8 { raw & !7 } else { raw };

    rounded.max(1).min(outer_len.max(1))
}

#[inline]
fn cmul<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    Complex::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

/// Scratch requirement for [`par_fft_1d_with_stack`] and [`par_ifft_1d_normalized_with_stack`].
#[must_use]
pub fn par_fft_1d_scratch_req<F: Float>(plan: &FftPlan<F>) -> StackReq {
    if plan.len() >= par_1d_single_threshold() {
        if let Some(fs) = plan.four_step_view() {
            let s2 = padded_trans_stride(fs.n2);
            return StackReq::new::<Complex<F>>(fs.n1 * s2);
        }

        if let Some(d) = plan.dif_split_view() {
            let stride = dif_padded_stride(d.m);
            return StackReq::new::<Complex<F>>(d.radix * stride);
        }

        if let Some(b) = plan.bluestein_view()
            && (b.inner.four_step_view().is_some() || b.inner.dif_split_view().is_some())
        {
            return StackReq::new::<Complex<F>>(b.fft_len).and(par_fft_1d_scratch_req(b.inner));
        }
    }

    plan.scratch_req()
}

fn par_fft_1d_scaled_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let n = plan.len();

    if data.len() != n {
        return Err(FftError::LengthMismatch {
            expected: n,
            actual: data.len(),
        }
        .into());
    }

    check_stack(stack, par_fft_1d_scratch_req(plan))?;
    check_cancelled(&opts)?;

    if n >= par_1d_single_threshold() {
        if let Some(fs) = plan.four_step_view() {
            let (n1, n2) = (fs.n1, fs.n2);
            let s1 = padded_trans_stride(n1);
            let s2 = padded_trans_stride(n2);
            let n_lanes = scheduler.total_lanes().max(1);
            let bw_max = par_four_step_panel_width::<F>(n1, n2, n_lanes);
            let bh_max = par_four_step_panel_width::<F>(n2, n1, n_lanes);
            let inverse = direction == Direction::Inverse;
            let twiddles = fs.twiddles;

            let (mid, _) = stack.make_uninit::<Complex<F>>(n1 * s2);
            let data_r = SendConstPtr::new(data.as_ptr());
            let mid_p = SendMutPtr::new(mid.as_mut_ptr().cast::<Complex<F>>());

            // Sweep 1 (1 barrier): parallel L1d-hot column panels
            // `data -> panel -> plan1 + fused twiddles -> mid`.
            let num_col_panels = n2.div_ceil(bw_max);
            let sweep1_req = StackReq::new::<Complex<F>>(bw_max * s1).and(fs.plan1.scratch_req());

            scheduler.par_for_each_with_options(
                num_col_panels,
                opts.clone().with_scratch(sweep1_req),
                |panel_idx, ctx| {
                    let c0 = panel_idx * bw_max;
                    let bw = bw_max.min(n2 - c0);
                    let (panel_uninit, rest) = ctx.stack.make_uninit::<Complex<F>>(bw * s1);
                    let panel_ptr = panel_uninit.as_mut_ptr().cast::<Complex<F>>();

                    // SAFETY: `data` is read-only during Sweep 1; `panel` is worker-private
                    // with capacity `bw * s1`.
                    unsafe {
                        transpose_strided_raw_dispatch(
                            data_r.ptr().add(c0),
                            n2,
                            panel_ptr,
                            s1,
                            n1,
                            bw,
                        );
                    }

                    for dc in 0..bw {
                        let i2 = c0 + dc;

                        // SAFETY: transpose above initialized `panel[dc * s1 .. dc * s1 + n1]`.
                        let row =
                            unsafe { std::slice::from_raw_parts_mut(panel_ptr.add(dc * s1), n1) };

                        fs.plan1
                            .process_with_stack(row, direction, rest)
                            .expect("scheduler guaranteed scratch and valid length");

                        if i2 > 0 {
                            let base = i2 * n1;
                            cmul_slice_dir(&mut row[1..], &twiddles[base + 1..base + n1], inverse);
                        }
                    }

                    // SAFETY: each `panel_idx` writes strictly disjoint columns `c0..c0 + bw`
                    // across all `n1` rows of `mid`.
                    unsafe {
                        transpose_strided_raw_dispatch(
                            panel_ptr.cast_const(),
                            s1,
                            mid_p.ptr().add(c0),
                            s2,
                            bw,
                            n1,
                        );
                    }
                },
            )?;

            // Sweep 2 (1 barrier): parallel L1d-hot row panels
            // `mid -> plan2 (+ fused scale) -> direct transposed store into data`.
            let num_row_panels = n1.div_ceil(bh_max);
            let out_p = SendMutPtr::new(data.as_mut_ptr());
            let sweep2_req = fs.plan2.scratch_req();

            scheduler.par_for_each_with_options(
                num_row_panels,
                opts.with_scratch(sweep2_req),
                |panel_idx, ctx| {
                    let r0 = panel_idx * bh_max;
                    let bh = bh_max.min(n1 - r0);

                    for dr in 0..bh {
                        let k1 = r0 + dr;

                        // SAFETY: Sweep 1 initialized all `n2` entries of row `k1` in `mid`,
                        // and each `panel_idx` owns strictly disjoint rows `r0..r0 + bh`.
                        let row =
                            unsafe { std::slice::from_raw_parts_mut(mid_p.ptr().add(k1 * s2), n2) };

                        fs.plan2
                            .process_with_stack(row, direction, ctx.stack)
                            .expect("scheduler guaranteed scratch and valid length");

                        if let Some(s) = scale {
                            scale_slice(row, s);
                        }
                    }

                    // SAFETY: each `panel_idx` reads strictly disjoint rows `r0..r0 + bh` of `mid`
                    // and writes strictly disjoint columns `r0..r0 + bh` across all `n2` rows of `data`.
                    unsafe {
                        transpose_strided_raw_dispatch(
                            mid_p.ptr().add(r0 * s2).cast_const(),
                            s2,
                            out_p.ptr().add(r0),
                            n1,
                            bh,
                            n2,
                        );
                    }
                },
            )?;

            return Ok(());
        }

        if let Some(d) = plan.dif_split_view() {
            let m = d.m;
            let stride = dif_padded_stride(m);
            let inverse = direction == Direction::Inverse;
            let (scratch, _) = stack.make_uninit::<Complex<F>>(d.radix * stride);

            match d.radix {
                4 => dif_split_radix4(data, scratch, m, stride, d.twiddles, inverse),
                8 => dif_split_radix8(data, scratch, m, stride, d.twiddles, inverse),
                _ => unreachable!(),
            }

            scheduler
                .dispatch(opts.clone())
                .scratch(d.sub.scratch_req())
                .for_each_chunks_mut(scratch, stride, |_, raw, ctx| {
                    // SAFETY: DIF pass above initialized `raw[..m]` for every radix row.
                    let row = unsafe {
                        std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<Complex<F>>(), m)
                    };
                    d.sub
                        .process_with_stack(row, direction, ctx.stack)
                        .expect("scheduler guaranteed scratch and valid length");
                    if let Some(s) = scale {
                        scale_slice(row, s);
                    }
                })?;

            // SAFETY: All `d.radix * m` elements in `scratch` are initialized.
            unsafe {
                par_transpose_strided_from_uninit(
                    scheduler,
                    scratch,
                    data,
                    TransposeDims {
                        src_stride: stride,
                        dst_stride: d.radix,
                        rows: d.radix,
                        cols: m,
                    },
                    opts,
                )?;
            }

            return Ok(());
        }

        if let Some(b) = plan.bluestein_view()
            && (b.inner.four_step_view().is_some() || b.inner.dif_split_view().is_some())
        {
            const CHUNK: usize = 4096;

            let inverse = direction == Direction::Inverse;
            let (padded_uninit, rest) = stack.make_uninit::<Complex<F>>(b.fft_len);
            let padded_p = SendMutPtr::new(padded_uninit.as_mut_ptr());
            let data_p = SendConstPtr::new(data.as_ptr());
            let chirp = b.chirp;
            let zero = Complex::new(F::ZERO, F::ZERO);
            let num_pad_chunks = b.fft_len.div_ceil(CHUNK);

            scheduler.par_for_each_with_options(num_pad_chunks, opts.clone(), move |c, _| {
                let start = c * CHUNK;
                let end = (start + CHUNK).min(b.fft_len);
                let data_base = data_p.ptr();
                let padded_base = padded_p.ptr();
                let active_end = end.min(n);

                for (offset, &w) in chirp[start.min(n)..active_end].iter().enumerate() {
                    let idx = start + offset;

                    // SAFETY: `idx < n == data.len()`, disjoint per chunk `c`.
                    let x = unsafe { *data_base.add(idx) };
                    let src = if inverse { x.conj() } else { x };

                    // SAFETY: `idx < b.fft_len`, disjoint per chunk `c`.
                    unsafe {
                        (*padded_base.add(idx)).write(cmul(src, w));
                    }
                }

                for idx in start.max(n)..end {
                    // SAFETY: `idx < b.fft_len`, disjoint per chunk `c`.
                    unsafe {
                        (*padded_base.add(idx)).write(zero);
                    }
                }
            })?;

            // SAFETY: all `b.fft_len` entries of `padded_uninit` were written above.
            let padded = unsafe {
                std::slice::from_raw_parts_mut(
                    padded_uninit.as_mut_ptr().cast::<Complex<F>>(),
                    b.fft_len,
                )
            };

            par_fft_1d_scaled_with_stack(
                scheduler,
                b.inner,
                padded,
                Direction::Forward,
                None,
                rest,
                opts.clone(),
            )?;

            let kernel = b.kernel_fft_scaled;
            let padded_mul_p = SendMutPtr::new(padded.as_mut_ptr());

            scheduler.par_for_each_with_options(num_pad_chunks, opts.clone(), move |c, _| {
                let start = c * CHUNK;
                let count = CHUNK.min(b.fft_len - start);

                // SAFETY: each chunk `c` owns the disjoint range `start..start + count`.
                let slice =
                    unsafe { std::slice::from_raw_parts_mut(padded_mul_p.ptr().add(start), count) };

                cmul_slice_dir(slice, &kernel[start..start + count], false);
            })?;

            par_fft_1d_scaled_with_stack(
                scheduler,
                b.inner,
                padded,
                Direction::Inverse,
                None,
                rest,
                opts.clone(),
            )?;

            let out_p = SendMutPtr::new(data.as_mut_ptr());
            let conv_p = SendConstPtr::new(padded.as_ptr());
            let num_out_chunks = n.div_ceil(CHUNK);

            scheduler.par_for_each_with_options(num_out_chunks, opts, move |c, _| {
                let start = c * CHUNK;
                let end = (start + CHUNK).min(n);
                let conv_base = conv_p.ptr();
                let out_base = out_p.ptr();

                for (offset, &w) in chirp[start..end].iter().enumerate() {
                    let idx = start + offset;

                    // SAFETY: `idx < n <= b.fft_len`, disjoint per chunk `c`.
                    let conv = unsafe { *conv_base.add(idx) };
                    let mut val = cmul(conv, w);

                    if inverse {
                        val = val.conj();
                    }

                    if let Some(s) = scale {
                        val = Complex::new(val.re * s, val.im * s);
                    }

                    // SAFETY: `idx < n == data.len()`, disjoint per chunk `c`.
                    unsafe {
                        *out_base.add(idx) = val;
                    }
                }
            })?;

            return Ok(());
        }
    }

    // Serial fast path for lengths below the parallel 4-step threshold.
    if direction == Direction::Inverse && scale.is_some() {
        plan.inverse_normalized_with_stack(data, stack)?;
    } else {
        plan.process_with_stack(data, direction, stack)?;

        if let Some(s) = scale {
            scale_slice(data, s);
        }
    }

    Ok(())
}

/// Execute a single large 1D complex FFT in parallel using Bailey's 4-step algorithm
/// (and parallelized Bluestein for large primes) with caller-owned scratch.
///
/// Transforms shorter than `16384` execute serially on the calling thread while still
/// honoring [`crate::CancelToken`] cancellation.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()` or `stack` cannot satisfy
/// `par_fft_1d_scratch_req(plan)`, or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_fft_1d_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_fft_1d_scaled_with_stack(scheduler, plan, data, direction, None, stack, opts)
}

/// Execute a normalized (`1 / N`) inverse 1D complex FFT in parallel using caller-owned scratch,
/// fusing scaling into the L1-resident second sub-FFT pass.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()` or `stack` cannot satisfy
/// `par_fft_1d_scratch_req(plan)`, or [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_ifft_1d_normalized_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan<F>,
    data: &mut [Complex<F>],
    stack: &mut MemStack,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let scale = F::from_f64(1.0 / (plan.len() as f64));

    par_fft_1d_scaled_with_stack(
        scheduler,
        plan,
        data,
        Direction::Inverse,
        Some(scale),
        stack,
        opts,
    )
}

/// Execute a single large 1D complex FFT in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[inline]
pub fn par_fft_1d_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_fft_1d_with_stack(
        scheduler,
        plan,
        data,
        direction,
        workspace.stack_for(par_fft_1d_scratch_req(plan)),
        opts,
    )
}

/// Execute a normalized (`1 / N`) inverse 1D complex FFT in parallel using a reusable [`FftWorkspace`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
#[inline]
pub fn par_ifft_1d_normalized_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan<F>,
    data: &mut [Complex<F>],
    workspace: &mut FftWorkspace,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    par_ifft_1d_normalized_with_stack(
        scheduler,
        plan,
        data,
        workspace.stack_for(par_fft_1d_scratch_req(plan)),
        opts,
    )
}

/// Execute a single large 1D complex FFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_fft_1d<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan<F>,
    data: &mut [Complex<F>],
    direction: Direction,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_fft_1d_scratch_req(plan));

    par_fft_1d_with_stack(
        scheduler,
        plan,
        data,
        direction,
        MemStack::new(&mut mem),
        opts,
    )
}

/// Execute a normalized (`1 / N`) inverse 1D complex FFT in parallel.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `data.len() != plan.len()`, or
/// [`ParallelFftError::Cancelled`] if cancelled via `opts`.
pub fn par_ifft_1d_normalized<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan<F>,
    data: &mut [Complex<F>],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut mem = MemBuffer::new(par_fft_1d_scratch_req(plan));
    par_ifft_1d_normalized_with_stack(scheduler, plan, data, MemStack::new(&mut mem), opts)
}
