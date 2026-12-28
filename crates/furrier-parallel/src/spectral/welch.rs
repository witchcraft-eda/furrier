use broomstick_complex::Complex;
use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};
use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
use furrier_core::{MemBuffer, MemStack, StackReq};
use furrier_spectral::__internal::{accumulate_segment_power_soa, build_psd_freqs};
use furrier_spectral::{PsdReport, SampleChunkSource, SpectralError, SpectrumScaling, WelchPlan};

use super::PAR_SPECTRAL_WORK_THRESHOLD;
use crate::{ParallelFftError, check_cancelled};

/// Lock-free per-worker SoA compensated bin accumulator (`sum + comp`).
struct SoaBinAccum {
    sum: Vec<f64>,
    comp: Vec<f64>,
}

impl SoaBinAccum {
    fn new(bins: usize) -> Self {
        Self {
            sum: vec![0.0; bins],
            comp: vec![0.0; bins],
        }
    }
}

/// Merge disjoint per-chunk SoA compensated accumulators in deterministic order.
fn merge_soa_bin_accums(chunks: &[SoaBinAccum], bins: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(bins);

    for k in 0..bins {
        let mut acc = Accumulator::<f64, Neumaier>::new();

        for chunk in chunks {
            acc.add(chunk.sum[k]);
            acc.add(chunk.comp[k]);
        }

        out.push(acc.total());
    }

    out
}

/// Parallel Welch PSD estimation over [`WorkScheduler`] using a precomputed [`WelchPlan`].
///
/// Partitions segments into disjoint per-worker ranges accumulated lock-free into SoA
/// compensated buffers, then merges them deterministically without premature rounding.
///
/// # Errors
///
/// Returns [`ParallelFftError::Spectral`] if `sample_rate_hz` is non-positive or non-finite, or
/// if `samples.len()` is shorter than `plan.options().segment_len`; or
/// [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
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
    let nfft = plan.nfft();

    if n_segments <= 1 || n_segments.saturating_mul(nfft) < PAR_SPECTRAL_WORK_THRESHOLD {
        return Ok(plan.welch(samples, sample_rate_hz)?);
    }

    let seg_plan = plan.segment_plan();
    let spec_len = seg_plan.rfft.spectrum_len();
    let bins = seg_plan.bins();
    let win = plan.window();

    let worker_req = StackReq::new::<F>(nfft)
        .and(StackReq::new::<Complex<F>>(spec_len))
        .and(seg_plan.rfft.forward_scratch_req());
    let n_chunks = scheduler.total_lanes().max(1).min(n_segments);
    let mut chunk_accums: Vec<SoaBinAccum> =
        (0..n_chunks).map(|_| SoaBinAccum::new(bins)).collect();

    scheduler
        .dispatch(dispatch_opts)
        .scratch(worker_req)
        .for_each_chunks_mut(&mut chunk_accums, 1, |chunk_idx, slot, ctx| {
            let seg_start = chunk_idx * n_segments / n_chunks;
            let seg_end = (chunk_idx + 1) * n_segments / n_chunks;

            let (mut windowed, rest) = ctx.stack.make_with(nfft, |_| F::ZERO);
            let (mut half_spec, fft_stack) =
                rest.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
            let acc = &mut slot[0];

            for s in seg_start..seg_end {
                let start = s * step;

                accumulate_segment_power_soa(
                    &samples[start..start + n],
                    win,
                    welch_opts.detrend,
                    seg_plan,
                    &mut windowed,
                    &mut half_spec,
                    fft_stack,
                    &mut acc.sum,
                    &mut acc.comp,
                )
                .expect("validated Welch segment parameters");
            }
        })?;

    let merged = merge_soa_bin_accums(&chunk_accums, bins);

    let fs = sample_rate_hz.to_f64();
    let norm = match welch_opts.scaling {
        SpectrumScaling::Density => fs * win.power_sum(),
        SpectrumScaling::Power => win.sum() * win.sum(),
    };
    let inv_scale = 1.0 / (norm * (n_segments as f64));

    let values: Vec<F> = merged
        .into_iter()
        .map(|v| F::from_f64(v * inv_scale))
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

/// Multi-threaded, bounded-RAM out-of-core Welch PSD estimation over an arbitrary-length
/// [`SampleChunkSource`].
///
/// Streams fixed macro-chunks of at most `macro_chunk_len` samples (carrying exact overlap across
/// macro-chunk boundaries so zero Welch segments are dropped or duplicated) and evaluates each
/// macro-chunk's segments lock-free across [`WorkScheduler`] workers with compensated SoA
/// accumulation. Matches offline [`WelchPlan::welch`] within `< 1e-13` while keeping working RAM
/// strictly `O(macro_chunk_len + nfft)`.
///
/// # Errors
///
/// Returns [`ParallelFftError::Spectral`] if `sample_rate_hz` is non-positive/non-finite,
/// `macro_chunk_len < plan.options().segment_len`, source reading fails, or fewer than 1 full
/// segment is present; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_out_of_core_welch<F: Float, S: SampleChunkSource<F>>(
    scheduler: &WorkScheduler,
    plan: &WelchPlan<F>,
    source: &mut S,
    sample_rate_hz: F,
    macro_chunk_len: usize,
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
    let seg_len = welch_opts.segment_len;
    let overlap = welch_opts.overlap;
    let step = seg_len - overlap;

    if macro_chunk_len < seg_len {
        return Err(SpectralError::InvalidParameter {
            message: "macro_chunk_len must be at least plan.options().segment_len".into(),
        }
        .into());
    }

    let nfft = plan.nfft();
    let seg_plan = plan.segment_plan();
    let spec_len = seg_plan.rfft.spectrum_len();
    let bins = seg_plan.bins();
    let win = plan.window();

    let worker_req = StackReq::new::<F>(nfft)
        .and(StackReq::new::<Complex<F>>(spec_len))
        .and(seg_plan.rfft.forward_scratch_req());

    let max_chunks = scheduler.total_lanes().max(1);
    let mut chunk_accums: Vec<SoaBinAccum> =
        (0..max_chunks).map(|_| SoaBinAccum::new(bins)).collect();
    let mut serial_mem = MemBuffer::new(worker_req);
    let mut total_segments = 0usize;

    // Buffer holds `[carry_over_samples | newly_read_samples]` with hard cap `macro_chunk_len`.
    let mut buf = vec![F::ZERO; macro_chunk_len];
    let mut valid = 0usize;

    loop {
        check_cancelled(&dispatch_opts)?;

        // Fill the remaining capacity of `buf[valid..macro_chunk_len]` until full or EOF.
        let mut eof = false;

        while valid < macro_chunk_len {
            let n_read = source.next_chunk(&mut buf[valid..macro_chunk_len])?;

            if n_read == 0 {
                eof = true;
                break;
            }

            valid += n_read;
        }

        if valid >= seg_len {
            let n_seg = (valid - overlap) / step;
            let active_slice = &buf[..valid];

            if n_seg <= 1 || n_seg.saturating_mul(nfft) < PAR_SPECTRAL_WORK_THRESHOLD {
                let stack = MemStack::new(&mut serial_mem);
                let (mut windowed, rest) = stack.make_with(nfft, |_| F::ZERO);
                let (mut half_spec, fft_stack) =
                    rest.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
                let acc = &mut chunk_accums[0];

                for s in 0..n_seg {
                    let start = s * step;

                    accumulate_segment_power_soa(
                        &active_slice[start..start + seg_len],
                        win,
                        welch_opts.detrend,
                        seg_plan,
                        &mut windowed,
                        &mut half_spec,
                        fft_stack,
                        &mut acc.sum,
                        &mut acc.comp,
                    )?;
                }
            } else {
                let active_chunks = max_chunks.min(n_seg);

                scheduler
                    .dispatch(dispatch_opts.clone())
                    .scratch(worker_req)
                    .for_each_chunks_mut(
                        &mut chunk_accums[..active_chunks],
                        1,
                        |chunk_idx, slot, ctx| {
                            let seg_start = chunk_idx * n_seg / active_chunks;
                            let seg_end = (chunk_idx + 1) * n_seg / active_chunks;

                            let (mut windowed, rest) = ctx.stack.make_with(nfft, |_| F::ZERO);
                            let (mut half_spec, fft_stack) =
                                rest.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
                            let acc = &mut slot[0];

                            for s in seg_start..seg_end {
                                let start = s * step;

                                accumulate_segment_power_soa(
                                    &active_slice[start..start + seg_len],
                                    win,
                                    welch_opts.detrend,
                                    seg_plan,
                                    &mut windowed,
                                    &mut half_spec,
                                    fft_stack,
                                    &mut acc.sum,
                                    &mut acc.comp,
                                )
                                .expect("validated out-of-core Welch segment parameters");
                            }
                        },
                    )?;
            }

            total_segments += n_seg;

            // Shift unconsumed trailing samples (starting at `n_seg * step`) to the front of `buf`.
            let consumed = n_seg * step;
            let carry = valid - consumed;
            buf.copy_within(consumed..valid, 0);
            valid = carry;
        }

        if eof {
            break;
        }
    }

    if total_segments == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "stream contained fewer samples than segment_len".into(),
        }
        .into());
    }

    let merged = merge_soa_bin_accums(&chunk_accums, bins);

    let fs = sample_rate_hz.to_f64();
    let norm = match welch_opts.scaling {
        SpectrumScaling::Density => fs * win.power_sum(),
        SpectrumScaling::Power => win.sum() * win.sum(),
    };
    let inv_scale = 1.0 / (norm * (total_segments as f64));

    let values: Vec<F> = merged
        .into_iter()
        .map(|v| F::from_f64(v * inv_scale))
        .collect();
    let freqs = build_psd_freqs(nfft, sample_rate_hz, welch_opts.sides);
    let df = fs / (nfft as f64);
    let df_win = fs / (seg_len as f64);

    Ok(PsdReport {
        freqs,
        values,
        df: F::from_f64(df),
        enbw_hz: F::from_f64(win.enbw() * df_win),
        segments: total_segments,
        nfft,
        scaling: welch_opts.scaling,
        sides: welch_opts.sides,
    })
}
