use broomstick_complex::Complex;
use broomstick_core::Float;
use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
use furrier_core::{FftError, MemBuffer, MemStack, Normalization, RfftPlan2D, next_fast_len};
use furrier_spectral::{ConvolveMode, SpectralError};

use crate::grid2d::{
    par_irfft_2d_scratch_req, par_irfft_2d_with_stack, par_rfft_2d_scratch_req,
    par_rfft_2d_with_stack,
};
use crate::{PAR_2D_SERIAL_THRESHOLD, ParallelFftError, check_cancelled};

#[inline]
fn conv_mode_range(na: usize, nb: usize, mode: ConvolveMode) -> (usize, usize) {
    let full = na + nb - 1;

    match mode {
        ConvolveMode::Full => (0, full),
        ConvolveMode::Same => {
            let start = (nb - 1) / 2;
            (start, start + na)
        }
        ConvolveMode::Valid => {
            let min_len = na.min(nb);
            let max_len = na.max(nb);
            let start = min_len - 1;
            let len = max_len - min_len + 1;
            (start, start + len)
        }
    }
}

/// Parallel 2D linear convolution of row-major real arrays `a` (`a_shape = (ar, ac)`) and `b`
/// (`b_shape = (br, bc)`) via multi-threaded 2D real FFTs (`RfftPlan2D`).
///
/// Matches [`furrier_spectral::convolve_fft_2d`] across [`ConvolveMode::Full`],
/// [`ConvolveMode::Same`], and [`ConvolveMode::Valid`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Spectral`] if either shape contains a zero dimension or `a.len()`
/// / `b.len()` does not match `a_shape` / `b_shape`; [`ParallelFftError::Fft`] if the padded FFT
/// dimensions overflow `usize` or internal FFT planning/execution fails; or
/// [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_convolve_fft_2d<F: Float>(
    scheduler: &WorkScheduler,
    a: &[F],
    a_shape: (usize, usize),
    b: &[F],
    b_shape: (usize, usize),
    mode: ConvolveMode,
    dispatch_opts: DispatchOptions,
) -> Result<(Vec<F>, (usize, usize)), ParallelFftError> {
    const MUL_CHUNK: usize = 2048;

    check_cancelled(&dispatch_opts)?;

    let (ar, ac) = a_shape;
    let (br, bc) = b_shape;

    if ar == 0 || ac == 0 || br == 0 || bc == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "convolve_fft_2d dimensions must be non-zero".into(),
        }
        .into());
    }

    let a_len = ar.checked_mul(ac).ok_or(FftError::SizeOverflow)?;
    let b_len = br.checked_mul(bc).ok_or(FftError::SizeOverflow)?;

    if a.len() != a_len {
        return Err(SpectralError::LengthMismatch {
            expected: a_len,
            actual: a.len(),
        }
        .into());
    }

    if b.len() != b_len {
        return Err(SpectralError::LengthMismatch {
            expected: b_len,
            actual: b.len(),
        }
        .into());
    }

    let full_r = ar
        .checked_add(br)
        .and_then(|v| v.checked_sub(1))
        .ok_or(FftError::SizeOverflow)?;
    let full_c = ac
        .checked_add(bc)
        .and_then(|v| v.checked_sub(1))
        .ok_or(FftError::SizeOverflow)?;

    let fft_r = next_fast_len(full_r);
    let fft_c = next_fast_len(full_c);

    if fft_r < full_r || fft_r == usize::MAX || fft_c < full_c || fft_c == usize::MAX {
        return Err(FftError::SizeOverflow.into());
    }

    let total = fft_r.checked_mul(fft_c).ok_or(FftError::SizeOverflow)?;

    if total < PAR_2D_SERIAL_THRESHOLD {
        return Ok(furrier_spectral::convolve_fft_2d(
            a, a_shape, b, b_shape, mode,
        )?);
    }

    let rfft2d = RfftPlan2D::<F>::new(fft_r, fft_c)?;
    let (sr, sc) = rfft2d.spectrum_shape();
    let spec_len = sr * sc;

    let mut pad_a = vec![F::ZERO; total];
    for r in 0..ar {
        pad_a[r * fft_c..r * fft_c + ac].copy_from_slice(&a[r * ac..(r + 1) * ac]);
    }

    let mut pad_b = vec![F::ZERO; total];
    for r in 0..br {
        pad_b[r * fft_c..r * fft_c + bc].copy_from_slice(&b[r * bc..(r + 1) * bc]);
    }

    let mut spec_a = vec![Complex::new(F::ZERO, F::ZERO); spec_len];
    let mut spec_b = vec![Complex::new(F::ZERO, F::ZERO); spec_len];

    let req = par_rfft_2d_scratch_req(&rfft2d).or(par_irfft_2d_scratch_req(&rfft2d));
    let mut mem = MemBuffer::new(req);

    par_rfft_2d_with_stack(
        scheduler,
        &rfft2d,
        &pad_a,
        &mut spec_a,
        MemStack::new(&mut mem),
        dispatch_opts.clone(),
    )?;
    par_rfft_2d_with_stack(
        scheduler,
        &rfft2d,
        &pad_b,
        &mut spec_b,
        MemStack::new(&mut mem),
        dispatch_opts.clone(),
    )?;

    let sb_ref: &[Complex<F>] = &spec_b;

    scheduler
        .dispatch(dispatch_opts.clone())
        .for_each_chunks_mut(&mut spec_a, MUL_CHUNK, |chunk_idx, sa_chunk, _| {
            let base = chunk_idx * MUL_CHUNK;

            for (sa, &sb) in sa_chunk.iter_mut().zip(sb_ref[base..].iter()) {
                *sa = Complex::new(
                    sa.re.mul_add(sb.re, -(sa.im * sb.im)),
                    sa.re.mul_add(sb.im, sa.im * sb.re),
                );
            }
        })?;

    par_irfft_2d_with_stack(
        scheduler,
        &rfft2d,
        &spec_a,
        &mut pad_a,
        Normalization::Normalized,
        MemStack::new(&mut mem),
        dispatch_opts,
    )?;

    let (r_start, r_end) = conv_mode_range(ar, br, mode);
    let (c_start, c_end) = conv_mode_range(ac, bc, mode);
    let out_r = r_end - r_start;
    let out_c = c_end - c_start;
    let mut out = Vec::with_capacity(out_r * out_c);

    for r in r_start..r_end {
        let row_off = r * fft_c;
        out.extend_from_slice(&pad_a[row_off + c_start..row_off + c_end]);
    }

    Ok((out, (out_r, out_c)))
}
