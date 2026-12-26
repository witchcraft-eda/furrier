use broomstick_complex::Complex;
use broomstick_core::Float;
use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
use furrier_core::__internal::{
    cmul_slice_dir, dif_padded_stride, dif_split_radix4, dif_split_radix8, padded_trans_stride,
    scale_slice,
};
use furrier_core::{Direction, FftError, FftPlan, FftWorkspace, MemBuffer, MemStack, StackReq};

use crate::disjoint::{
    SendConstPtr, SendMutPtr, par_copy_from_uninit, par_transpose_strided_from_uninit,
    par_transpose_strided_uninit,
};
use crate::{PAR_1D_SINGLE_THRESHOLD, ParallelFftError, check_cancelled, check_stack};

#[inline]
fn cmul<F: Float>(a: Complex<F>, b: Complex<F>) -> Complex<F> {
    Complex::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

/// Scratch requirement for [`par_fft_1d_with_stack`] and [`par_ifft_1d_normalized_with_stack`].
#[must_use]
pub fn par_fft_1d_scratch_req<F: Float>(plan: &FftPlan<F>) -> StackReq {
    if plan.len() >= PAR_1D_SINGLE_THRESHOLD {
        if let Some(fs) = plan.four_step_view() {
            let trans_stride = padded_trans_stride(fs.n1);
            return StackReq::new::<Complex<F>>(fs.n2 * trans_stride);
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

    if n >= PAR_1D_SINGLE_THRESHOLD {
        if let Some(fs) = plan.four_step_view() {
            let (n1, n2) = (fs.n1, fs.n2);
            let trans_stride = padded_trans_stride(n1);
            let inverse = direction == Direction::Inverse;
            let (scratch, _) = stack.make_uninit::<Complex<F>>(n2 * trans_stride);

            // 1. Parallel transpose `n1 x n2 -> n2 x padded(n1)`
            par_transpose_strided_uninit(
                scheduler,
                data,
                n2,
                scratch,
                trans_stride,
                n1,
                n2,
                opts.clone(),
            )?;

            // 2. Parallel `n2` length-`n1` FFTs with fused L1 SIMD inter-factor twiddles
            let twiddles = fs.twiddles;

            scheduler
                .dispatch(opts.clone())
                .scratch(fs.plan1.scratch_req())
                .for_each_chunks_mut(scratch, trans_stride, |i2, raw, ctx| {
                    // SAFETY: Step 1 initialized `raw[..n1]` for every row `i2 < n2`.
                    let row = unsafe {
                        std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<Complex<F>>(), n1)
                    };

                    fs.plan1
                        .process_with_stack(row, direction, ctx.stack)
                        .expect("scheduler guaranteed scratch and valid length");

                    if i2 > 0 {
                        let base = i2 * n1;
                        cmul_slice_dir(&mut row[1..], &twiddles[base + 1..base + n1], inverse);
                    }
                })?;

            // 3. Parallel transpose `n2 x padded(n1) -> n1 x n2` back into `data`
            // SAFETY: Step 1 initialized `scratch[i2 * trans_stride + k1]` for all `i2 < n2, k1 < n1`.
            unsafe {
                par_transpose_strided_from_uninit(
                    scheduler,
                    scratch,
                    trans_stride,
                    data,
                    n2,
                    n2,
                    n1,
                    opts.clone(),
                )?;
            }

            // 4. Parallel `n1` length-`n2` FFTs with fused L1 SIMD scaling
            scheduler
                .dispatch(opts.clone())
                .scratch(fs.plan2.scratch_req())
                .for_each_chunks_mut(data, n2, |_, row, ctx| {
                    fs.plan2
                        .process_with_stack(row, direction, ctx.stack)
                        .expect("scheduler guaranteed scratch and valid length");

                    if let Some(s) = scale {
                        scale_slice(row, s);
                    }
                })?;

            // 5. Final parallel transpose `n1 x n2 -> n2 x n1` via `scratch[..n]`
            par_transpose_strided_uninit(
                scheduler,
                data,
                n2,
                &mut scratch[..n],
                n1,
                n1,
                n2,
                opts.clone(),
            )?;

            // SAFETY: Step 5 initialized every element of `scratch[..n]`.
            unsafe {
                par_copy_from_uninit(scheduler, &scratch[..n], data, opts)?;
            }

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
                    scheduler, scratch, stride, data, d.radix, d.radix, m, opts,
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
