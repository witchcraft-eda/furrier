use broomstick_complex::Complex;
use broomstick_core::Float;
use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
use furrier_core::StackReq;
use furrier_spectral::{SpectralError, StftPlan, StftReport};

use super::PAR_SPECTRAL_WORK_THRESHOLD;
use crate::{ParallelFftError, check_cancelled};

/// Parallel Short-Time Fourier Transform (`STFT`) over [`WorkScheduler`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Spectral`] if `sample_rate_hz` is non-positive or non-finite, or
/// if `signal` is empty; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_stft<F: Float>(
    scheduler: &WorkScheduler,
    plan: &StftPlan<F>,
    signal: &[F],
    sample_rate_hz: F,
    dispatch_opts: DispatchOptions,
) -> Result<StftReport<F>, ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

    if !sample_rate_hz.is_finite() || sample_rate_hz <= F::ZERO {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be positive and finite".into(),
        }
        .into());
    }

    if signal.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "STFT input signal must be non-empty".into(),
        }
        .into());
    }

    let num_frames = plan.frame_count(signal.len());
    let nfft = plan.nfft();

    if num_frames <= 2 || num_frames.saturating_mul(nfft) < PAR_SPECTRAL_WORK_THRESHOLD {
        return Ok(plan.stft(signal, sample_rate_hz)?);
    }

    let opts = plan.options();
    let win_len = opts.window_len;
    let hop = opts.hop_len;
    let pad = if opts.center { win_len / 2 } else { 0 };
    let freq_bins = plan.freq_bins();
    let w = plan.window().as_slice();
    let rfft = plan.rfft();

    let mut frames = vec![Complex::new(F::ZERO, F::ZERO); num_frames * freq_bins];
    let req = StackReq::new::<F>(nfft).and(rfft.forward_scratch_req());

    scheduler
        .dispatch(dispatch_opts)
        .scratch(req)
        .for_each_chunks_mut(&mut frames, freq_bins, |f, out, ctx| {
            let start = f * hop;
            let (mut frame_buf, rest) = ctx.stack.make_with(nfft, |_| F::ZERO);

            if start >= pad && (start - pad) + win_len <= signal.len() {
                let sig = &signal[start - pad..start - pad + win_len];

                for (dst, (&s, &wi)) in frame_buf[..win_len]
                    .iter_mut()
                    .zip(sig.iter().zip(w.iter()))
                {
                    *dst = s * wi;
                }
            } else {
                for i in 0..win_len {
                    let p_idx = start + i;
                    let sample = if p_idx >= pad && (p_idx - pad) < signal.len() {
                        signal[p_idx - pad]
                    } else {
                        F::ZERO
                    };

                    frame_buf[i] = sample * w[i];
                }
            }

            rfft.forward_with_stack(&frame_buf, out, rest)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    let fs = sample_rate_hz.to_f64();
    let times: Vec<F> = (0..num_frames)
        .map(|f| {
            let center_sample = ((f * hop) as f64) + 0.5 * (win_len as f64) - (pad as f64);
            F::from_f64(center_sample / fs)
        })
        .collect();

    let df = fs / (nfft as f64);
    let freqs: Vec<F> = (0..freq_bins)
        .map(|k| F::from_f64((k as f64) * df))
        .collect();

    Ok(StftReport {
        freqs,
        times,
        frames,
        num_frames,
        freq_bins,
        signal_len: signal.len(),
    })
}
