use std::sync::Mutex;

use broomstick_complex::Complex;
use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};
use furrier_core::StackReq;
use furrier_spectral::psd::{build_psd_freqs, compute_segment_power, segment_power_scratch_req};
use furrier_spectral::{
    PsdReport, SpectralError, SpectrumScaling, StftPlan, StftReport, WelchPlan,
};
use gemmstone_scheduler::{DispatchOptions, WorkScheduler};

use crate::{ParallelFftError, check_cancelled};

/// Parallel Welch PSD estimation over [`WorkScheduler`] using a precomputed [`WelchPlan`].
///
/// Accumulates each worker's segments into per-lane compensated [`Accumulator`]s and
/// merges them without premature rounding.
pub fn par_welch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &WelchPlan<F>,
    samples: &[F],
    sample_rate_hz: F,
    dispatch_opts: DispatchOptions,
) -> Result<PsdReport<F>, ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

    if !sample_rate_hz.is_finite() || sample_rate_hz <= F::ZERO {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be positive and finite".into(),
        }
        .into());
    }

    let welch_opts = plan.options();
    let n = welch_opts.segment_len;

    if n > samples.len() {
        return Err(SpectralError::InvalidParameter {
            message: "segment_len must satisfy 1 <= segment_len <= samples.len()".into(),
        }
        .into());
    }

    let step = n - welch_opts.overlap;
    let n_segments = (samples.len() - welch_opts.overlap) / step;

    if n_segments <= 1 {
        return Ok(plan.welch(samples, sample_rate_hz)?);
    }

    let nfft = plan.nfft();
    let seg_plan = plan.segment_plan();
    let bins = seg_plan.bins();
    let win = plan.window();

    let seg_req = segment_power_scratch_req(seg_plan);
    let total_req = StackReq::new::<f64>(bins).and(seg_req);
    let n_acc = scheduler.total_lanes().max(1).min(n_segments);
    let lane_accum: Vec<Mutex<Vec<Accumulator<f64, Neumaier>>>> = (0..n_acc)
        .map(|_| Mutex::new((0..bins).map(|_| Accumulator::new()).collect()))
        .collect();

    scheduler.par_for_each_with_options(
        n_segments,
        dispatch_opts.with_scratch(total_req),
        |s, ctx| {
            let start = s * step;
            let (mut power_buf, rest) = ctx.stack.make_with(bins, |_| 0.0_f64);

            compute_segment_power(
                &samples[start..start + n],
                win,
                welch_opts.detrend,
                seg_plan,
                rest,
                &mut power_buf,
            )
            .expect("validated Welch segment parameters");

            let lane = ctx.lane_id % lane_accum.len();
            let mut guard = lane_accum[lane]
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());

            for (acc, &p) in guard.iter_mut().zip(power_buf.iter()) {
                acc.add(p);
            }
        },
    )?;

    let mut merged: Vec<Accumulator<f64, Neumaier>> =
        (0..bins).map(|_| Accumulator::new()).collect();

    for lane_mutex in lane_accum {
        let lane_vec = lane_mutex
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        for (dst, src) in merged.iter_mut().zip(lane_vec) {
            dst.merge(src);
        }
    }

    let fs = sample_rate_hz.to_f64();
    let norm = match welch_opts.scaling {
        SpectrumScaling::Density => fs * win.power_sum(),
        SpectrumScaling::Power => win.sum() * win.sum(),
    };
    let inv_scale = 1.0 / (norm * (n_segments as f64));

    let values: Vec<F> = merged
        .into_iter()
        .map(|acc| F::from_f64(acc.total() * inv_scale))
        .collect();
    let freqs = build_psd_freqs(nfft, sample_rate_hz, welch_opts.sides);
    let df = fs / (nfft as f64);
    let df_win = fs / (n as f64);

    Ok(PsdReport {
        freqs,
        values,
        df: F::from_f64(df),
        enbw_hz: F::from_f64(win.enbw() * df_win),
        segments: n_segments,
        nfft,
        scaling: welch_opts.scaling,
        sides: welch_opts.sides,
    })
}

/// Parallel Short-Time Fourier Transform (`STFT`) over [`WorkScheduler`].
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
    if num_frames <= 2 {
        return Ok(plan.stft(signal, sample_rate_hz)?);
    }

    let opts = plan.options();
    let win_len = opts.window_len;
    let hop = opts.hop_len;
    let pad = if opts.center { win_len / 2 } else { 0 };
    let nfft = plan.nfft();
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

            for i in 0..win_len {
                let p_idx = start + i;
                let sample = if p_idx >= pad && (p_idx - pad) < signal.len() {
                    signal[p_idx - pad]
                } else {
                    F::ZERO
                };
                frame_buf[i] = sample * w[i];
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
