use broomstick_complex::Complex;
use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};
use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
use furrier_core::{
    FftError, FftWorkspace, MemBuffer, MemStack, Normalization, RfftPlan2D, StackReq, next_fast_len,
};
use furrier_spectral::__internal::{
    accumulate_segment_power_soa, build_psd_freqs, knuth_two_sum, neumaier_add_nonneg,
    transform_real_segment_into,
};
use furrier_spectral::{
    ApftPlan, CoherenceReport, ConvolveMode, CsdReport, FrfPlan, FrfReport, PsdReport,
    RealTorusPlan, RealTorusPlanNd, SampleChunkSource, SpectralError, SpectrumScaling,
    SpectrumSides, StftPlan, StftReport, TransferFunctionReport, WelchPlan,
};

use crate::grid2d::{
    par_irfft_2d_scratch_req, par_irfft_2d_with_stack, par_rfft_2d_scratch_req,
    par_rfft_2d_with_stack,
};
use crate::{PAR_1D_SERIAL_THRESHOLD, PAR_2D_SERIAL_THRESHOLD, ParallelFftError, check_cancelled};

/// Minimum total FFT elements (`segments * nfft` or `frames * nfft`) before spawning
/// multi-threaded spectral work. Smaller workloads stay on the calling thread.
const PAR_SPECTRAL_WORK_THRESHOLD: usize = 16_384;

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

/// Lock-free per-worker SoA cross-spectral accumulators.
struct CrossChunkAccum {
    pxx_sum: Vec<f64>,
    pxx_comp: Vec<f64>,
    pyy_sum: Vec<f64>,
    pyy_comp: Vec<f64>,
    pxy_re_sum: Vec<f64>,
    pxy_re_comp: Vec<f64>,
    pxy_im_sum: Vec<f64>,
    pxy_im_comp: Vec<f64>,
}

impl CrossChunkAccum {
    fn new(spec_len: usize, need_auto: bool) -> Self {
        let auto_len = if need_auto { spec_len } else { 0 };

        Self {
            pxx_sum: vec![0.0; auto_len],
            pxx_comp: vec![0.0; auto_len],
            pyy_sum: vec![0.0; auto_len],
            pyy_comp: vec![0.0; auto_len],
            pxy_re_sum: vec![0.0; spec_len],
            pxy_re_comp: vec![0.0; spec_len],
            pxy_im_sum: vec![0.0; spec_len],
            pxy_im_comp: vec![0.0; spec_len],
        }
    }
}

#[allow(clippy::type_complexity)]
fn par_accumulate_cross<F: Float>(
    scheduler: &WorkScheduler,
    plan: &WelchPlan<F>,
    x: &[F],
    y: &[F],
    sample_rate_hz: F,
    need_auto: bool,
    dispatch_opts: DispatchOptions,
) -> Result<(Vec<f64>, Vec<f64>, Vec<(f64, f64)>, usize), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

    if x.len() != y.len() {
        return Err(SpectralError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        }
        .into());
    }

    if !sample_rate_hz.is_finite() || sample_rate_hz <= F::ZERO {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be positive and finite".into(),
        }
        .into());
    }

    let welch_opts = plan.options();
    let n = welch_opts.segment_len;

    if n > x.len() {
        return Err(SpectralError::InvalidParameter {
            message: "segment_len must satisfy 1 <= segment_len <= samples.len()".into(),
        }
        .into());
    }

    let step = n - welch_opts.overlap;
    let n_segments = (x.len() - welch_opts.overlap) / step;
    let nfft = plan.nfft();
    let seg_plan = plan.segment_plan();
    let rfft = seg_plan.rfft;
    let spec_len = rfft.spectrum_len();
    let bins = seg_plan.bins();
    let win = plan.window();
    let one_sided = welch_opts.sides == SpectrumSides::OneSided;
    let even = nfft.is_multiple_of(2);

    let total_req = StackReq::new::<Complex<F>>(spec_len)
        .and(StackReq::new::<Complex<F>>(spec_len))
        .and(StackReq::new::<F>(nfft))
        .and(rfft.forward_scratch_req());

    let n_chunks = scheduler.total_lanes().max(1).min(n_segments.max(1));
    let mut chunk_accums: Vec<CrossChunkAccum> = (0..n_chunks)
        .map(|_| CrossChunkAccum::new(spec_len, need_auto))
        .collect();

    scheduler
        .dispatch(dispatch_opts)
        .scratch(total_req)
        .for_each_chunks_mut(&mut chunk_accums, 1, |chunk_idx, slot, ctx| {
            let seg_start = chunk_idx * n_segments / n_chunks;
            let seg_end = (chunk_idx + 1) * n_segments / n_chunks;

            let (mut sx, rest) = ctx
                .stack
                .make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
            let (mut sy, rest) = rest.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
            let (mut windowed, fft_stack) = rest.make_with(nfft, |_| F::ZERO);
            let acc = &mut slot[0];

            for s in seg_start..seg_end {
                let start = s * step;

                transform_real_segment_into(
                    &x[start..start + n],
                    win,
                    welch_opts.detrend,
                    rfft,
                    &mut windowed,
                    fft_stack,
                    &mut sx,
                )
                .expect("validated cross-spectral segment parameters");

                transform_real_segment_into(
                    &y[start..start + n],
                    win,
                    welch_opts.detrend,
                    rfft,
                    &mut windowed,
                    fft_stack,
                    &mut sy,
                )
                .expect("validated cross-spectral segment parameters");

                if need_auto {
                    for k in 0..spec_len {
                        let xr = sx[k].re.to_f64();
                        let xi = sx[k].im.to_f64();
                        let yr = sy[k].re.to_f64();
                        let yi = sy[k].im.to_f64();

                        neumaier_add_nonneg(
                            &mut acc.pxx_sum[k],
                            &mut acc.pxx_comp[k],
                            xr * xr + xi * xi,
                        );
                        neumaier_add_nonneg(
                            &mut acc.pyy_sum[k],
                            &mut acc.pyy_comp[k],
                            yr * yr + yi * yi,
                        );
                        knuth_two_sum(
                            &mut acc.pxy_re_sum[k],
                            &mut acc.pxy_re_comp[k],
                            xr * yr + xi * yi,
                        );
                        knuth_two_sum(
                            &mut acc.pxy_im_sum[k],
                            &mut acc.pxy_im_comp[k],
                            xr * yi - xi * yr,
                        );
                    }
                } else {
                    for k in 0..spec_len {
                        let xr = sx[k].re.to_f64();
                        let xi = sx[k].im.to_f64();
                        let yr = sy[k].re.to_f64();
                        let yi = sy[k].im.to_f64();

                        knuth_two_sum(
                            &mut acc.pxy_re_sum[k],
                            &mut acc.pxy_re_comp[k],
                            xr * yr + xi * yi,
                        );
                        knuth_two_sum(
                            &mut acc.pxy_im_sum[k],
                            &mut acc.pxy_im_comp[k],
                            xr * yi - xi * yr,
                        );
                    }
                }
            }
        })?;

    let mut pxx = if need_auto {
        Vec::with_capacity(bins)
    } else {
        Vec::new()
    };
    let mut pyy = if need_auto {
        Vec::with_capacity(bins)
    } else {
        Vec::new()
    };
    let mut pxy: Vec<(f64, f64)> = Vec::with_capacity(bins);

    for k in 0..spec_len {
        let factor = if one_sided && !(k == 0 || (even && k == spec_len - 1)) {
            2.0
        } else {
            1.0
        };

        if need_auto {
            let mut acc_xx = Accumulator::<f64, Neumaier>::new();
            let mut acc_yy = Accumulator::<f64, Neumaier>::new();

            for ch in &chunk_accums {
                acc_xx.add(ch.pxx_sum[k]);
                acc_xx.add(ch.pxx_comp[k]);
                acc_yy.add(ch.pyy_sum[k]);
                acc_yy.add(ch.pyy_comp[k]);
            }

            pxx.push(factor * acc_xx.total());
            pyy.push(factor * acc_yy.total());
        }

        let mut acc_re = Accumulator::<f64, Neumaier>::new();
        let mut acc_im = Accumulator::<f64, Neumaier>::new();

        for ch in &chunk_accums {
            acc_re.add(ch.pxy_re_sum[k]);
            acc_re.add(ch.pxy_re_comp[k]);
            acc_im.add(ch.pxy_im_sum[k]);
            acc_im.add(ch.pxy_im_comp[k]);
        }

        pxy.push((factor * acc_re.total(), factor * acc_im.total()));
    }

    if !one_sided {
        if need_auto {
            pxx.resize(bins, 0.0);
            pyy.resize(bins, 0.0);
        }
        pxy.resize(bins, (0.0, 0.0));

        let mirror_end = nfft.div_ceil(2);
        for k in 1..mirror_end {
            let m = nfft - k;

            if need_auto {
                pxx[m] = pxx[k];
                pyy[m] = pyy[k];
            }

            pxy[m] = (pxy[k].0, -pxy[k].1);
        }
    }

    Ok((pxx, pyy, pxy, n_segments))
}

#[inline]
fn should_run_cross_serial<F: Float>(plan: &WelchPlan<F>, x: &[F], y: &[F]) -> bool {
    let welch_opts = plan.options();
    let step = welch_opts.segment_len - welch_opts.overlap;

    if x.len() != y.len() || welch_opts.segment_len > x.len() {
        return false;
    }

    let n_segments = (x.len() - welch_opts.overlap) / step;
    n_segments <= 1 || n_segments.saturating_mul(plan.nfft()) < PAR_SPECTRAL_WORK_THRESHOLD
}

/// Parallel cross-spectral density `P_xy(f) = E[conj(X(f)) * Y(f)]` over [`WorkScheduler`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Spectral`] if `x.len() != y.len()`, `sample_rate_hz` is
/// non-positive or non-finite, or the signals are shorter than `plan.options().segment_len`; or
/// [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_csd<F: Float>(
    scheduler: &WorkScheduler,
    plan: &WelchPlan<F>,
    x: &[F],
    y: &[F],
    sample_rate_hz: F,
    dispatch_opts: DispatchOptions,
) -> Result<CsdReport<F>, ParallelFftError> {
    if should_run_cross_serial(plan, x, y) {
        check_cancelled(&dispatch_opts)?;
        return Ok(plan.csd(x, y, sample_rate_hz)?);
    }

    let (_, _, pxy, n_segments) =
        par_accumulate_cross(scheduler, plan, x, y, sample_rate_hz, false, dispatch_opts)?;

    let welch_opts = plan.options();
    let fs = sample_rate_hz.to_f64();
    let win = plan.window();
    let norm = match welch_opts.scaling {
        SpectrumScaling::Density => fs * win.power_sum(),
        SpectrumScaling::Power => win.sum() * win.sum(),
    };
    let inv_scale = 1.0 / (norm * (n_segments as f64));

    let values: Vec<Complex<F>> = pxy
        .into_iter()
        .map(|(re, im)| Complex::new(F::from_f64(re * inv_scale), F::from_f64(im * inv_scale)))
        .collect();
    let freqs = build_psd_freqs(plan.nfft(), sample_rate_hz, welch_opts.sides);
    let df = fs / (plan.nfft() as f64);
    let df_win = fs / (welch_opts.segment_len as f64);

    Ok(CsdReport {
        freqs,
        values,
        df: F::from_f64(df),
        enbw_hz: F::from_f64(win.enbw() * df_win),
        segments: n_segments,
    })
}

/// Parallel magnitude-squared coherence `C_xy(f) = |P_xy(f)|^2 / (P_xx(f) * P_yy(f))` over
/// [`WorkScheduler`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Spectral`] if `x.len() != y.len()`, `sample_rate_hz` is
/// non-positive or non-finite, or the signals are shorter than `plan.options().segment_len`; or
/// [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_coherence<F: Float>(
    scheduler: &WorkScheduler,
    plan: &WelchPlan<F>,
    x: &[F],
    y: &[F],
    sample_rate_hz: F,
    dispatch_opts: DispatchOptions,
) -> Result<CoherenceReport<F>, ParallelFftError> {
    if should_run_cross_serial(plan, x, y) {
        check_cancelled(&dispatch_opts)?;
        return Ok(plan.coherence(x, y, sample_rate_hz)?);
    }

    let (pxx, pyy, pxy, n_segments) =
        par_accumulate_cross(scheduler, plan, x, y, sample_rate_hz, true, dispatch_opts)?;

    let values: Vec<F> = pxx
        .iter()
        .zip(pyy.iter())
        .zip(pxy.iter())
        .map(|((&xx, &yy), &(re, im))| {
            let denom = xx * yy;
            if denom > 0.0 {
                F::from_f64(((re * re + im * im) / denom).clamp(0.0, 1.0))
            } else {
                F::ZERO
            }
        })
        .collect();

    let freqs = build_psd_freqs(plan.nfft(), sample_rate_hz, plan.options().sides);
    let df = sample_rate_hz.to_f64() / (plan.nfft() as f64);

    Ok(CoherenceReport {
        freqs,
        values,
        df: F::from_f64(df),
        segments: n_segments,
    })
}

/// Parallel empirical transfer function `H(f) = P_xy(f) / P_xx(f)` with companion coherence
/// over [`WorkScheduler`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Spectral`] if `x.len() != y.len()`, `sample_rate_hz` is
/// non-positive or non-finite, or the signals are shorter than `plan.options().segment_len`; or
/// [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_tfestimate<F: Float>(
    scheduler: &WorkScheduler,
    plan: &WelchPlan<F>,
    x: &[F],
    y: &[F],
    sample_rate_hz: F,
    dispatch_opts: DispatchOptions,
) -> Result<TransferFunctionReport<F>, ParallelFftError> {
    if should_run_cross_serial(plan, x, y) {
        check_cancelled(&dispatch_opts)?;
        return Ok(plan.tfestimate(x, y, sample_rate_hz)?);
    }

    let (pxx, pyy, pxy, n_segments) =
        par_accumulate_cross(scheduler, plan, x, y, sample_rate_hz, true, dispatch_opts)?;

    let mut response = Vec::with_capacity(pxx.len());
    let mut coh = Vec::with_capacity(pxx.len());

    for ((&xx, &yy), &(re, im)) in pxx.iter().zip(pyy.iter()).zip(pxy.iter()) {
        if xx > 0.0 {
            response.push(Complex::new(F::from_f64(re / xx), F::from_f64(im / xx)));
        } else {
            response.push(Complex::new(F::ZERO, F::ZERO));
        }

        let denom = xx * yy;
        if denom > 0.0 {
            coh.push(F::from_f64(((re * re + im * im) / denom).clamp(0.0, 1.0)));
        } else {
            coh.push(F::ZERO);
        }
    }

    let freqs = build_psd_freqs(plan.nfft(), sample_rate_hz, plan.options().sides);
    let df = sample_rate_hz.to_f64() / (plan.nfft() as f64);

    Ok(TransferFunctionReport {
        freqs,
        response,
        coherence: coh,
        df: F::from_f64(df),
        segments: n_segments,
    })
}

/// Parallel batched inverse real torus synthesis (`batch * num_tones -> batch * num_samples`)
/// for a 1-tone or 2-tone [`RealTorusPlan`], reusing caller-owned `stack` scratch on the serial path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `specs.len()` is not a multiple of `plan.num_tones()`,
/// the expected output length overflows `usize`, or `out_samples.len()` does not match
/// `batch * plan.num_samples()`; [`ParallelFftError::Spectral`] if an underlying torus
/// transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_ifft_batch_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlan<F>,
    specs: &[Complex<F>],
    out_samples: &mut [F],
    stack: &mut MemStack,
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

    let num_tones = plan.num_tones();
    let num_samples = plan.num_samples();

    if !specs.len().is_multiple_of(num_tones) {
        return Err(FftError::BatchLengthMismatch {
            stride: num_tones,
            actual: specs.len(),
        }
        .into());
    }

    let batch = specs.len() / num_tones;
    let expected_out = batch
        .checked_mul(num_samples)
        .ok_or(FftError::SizeOverflow)?;

    if out_samples.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: out_samples.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    if batch == 1 || expected_out < PAR_1D_SERIAL_THRESHOLD {
        for (spec, out) in specs
            .chunks_exact(num_tones)
            .zip(out_samples.chunks_exact_mut(num_samples))
        {
            plan.ifft_real_with_stack(spec, out, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(dispatch_opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(out_samples, num_samples, |b, out_slice, ctx| {
            let spec = &specs[b * num_tones..(b + 1) * num_tones];
            plan.ifft_real_with_stack(spec, out_slice, ctx.stack)
                .expect("validated torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched inverse real torus synthesis reusing `workspace` on the serial path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `specs.len()` is not a multiple of `plan.num_tones()`,
/// the expected output length overflows `usize`, or `out_samples.len()` does not match
/// `batch * plan.num_samples()`; [`ParallelFftError::Spectral`] if an underlying torus
/// transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_ifft_batch_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlan<F>,
    specs: &[Complex<F>],
    out_samples: &mut [F],
    workspace: &mut FftWorkspace,
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

    let num_tones = plan.num_tones();
    let num_samples = plan.num_samples();

    if !specs.len().is_multiple_of(num_tones) {
        return Err(FftError::BatchLengthMismatch {
            stride: num_tones,
            actual: specs.len(),
        }
        .into());
    }

    let batch = specs.len() / num_tones;
    let expected_out = batch
        .checked_mul(num_samples)
        .ok_or(FftError::SizeOverflow)?;

    if out_samples.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: out_samples.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    if batch == 1 || expected_out < PAR_1D_SERIAL_THRESHOLD {
        let stack = workspace.stack_for(plan.scratch_req());

        for (spec, out) in specs
            .chunks_exact(num_tones)
            .zip(out_samples.chunks_exact_mut(num_samples))
        {
            plan.ifft_real_with_stack(spec, out, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(dispatch_opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(out_samples, num_samples, |b, out_slice, ctx| {
            let spec = &specs[b * num_tones..(b + 1) * num_tones];
            plan.ifft_real_with_stack(spec, out_slice, ctx.stack)
                .expect("validated torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched inverse real torus synthesis (`batch * num_tones -> batch * num_samples`)
/// for a 1-tone or 2-tone [`RealTorusPlan`].
///
/// Designed for Harmonic Balance residual and matrix-free Jacobian matvecs transforming
/// multiple nonlinear-active circuit nodes simultaneously across worker threads.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `specs.len()` is not a multiple of `plan.num_tones()`,
/// the expected output length overflows `usize`, or `out_samples.len()` does not match
/// `batch * plan.num_samples()`; [`ParallelFftError::Spectral`] if an underlying torus
/// transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_ifft_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlan<F>,
    specs: &[Complex<F>],
    out_samples: &mut [F],
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut ws = FftWorkspace::new();
    par_torus_ifft_batch_with(scheduler, plan, specs, out_samples, &mut ws, dispatch_opts)
}

/// Parallel batched forward real torus analysis (`batch * num_samples -> batch * num_tones`)
/// for a 1-tone or 2-tone [`RealTorusPlan`], reusing caller-owned `stack` scratch on the serial path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `samples.len()` is not a multiple of
/// `plan.num_samples()`, the expected output length overflows `usize`, or `out_specs.len()`
/// does not match `batch * plan.num_tones()`; [`ParallelFftError::Spectral`] if an underlying
/// torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_fft_batch_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlan<F>,
    samples: &[F],
    out_specs: &mut [Complex<F>],
    stack: &mut MemStack,
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

    let num_tones = plan.num_tones();
    let num_samples = plan.num_samples();

    if !samples.len().is_multiple_of(num_samples) {
        return Err(FftError::BatchLengthMismatch {
            stride: num_samples,
            actual: samples.len(),
        }
        .into());
    }

    let batch = samples.len() / num_samples;
    let expected_out = batch.checked_mul(num_tones).ok_or(FftError::SizeOverflow)?;

    if out_specs.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: out_specs.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    if batch == 1 || samples.len() < PAR_1D_SERIAL_THRESHOLD {
        for (samp, spec) in samples
            .chunks_exact(num_samples)
            .zip(out_specs.chunks_exact_mut(num_tones))
        {
            plan.fft_real_with_stack(samp, spec, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(dispatch_opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(out_specs, num_tones, |b, spec_slice, ctx| {
            let samp = &samples[b * num_samples..(b + 1) * num_samples];
            plan.fft_real_with_stack(samp, spec_slice, ctx.stack)
                .expect("validated torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched forward real torus analysis reusing `workspace` on the serial path.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `samples.len()` is not a multiple of
/// `plan.num_samples()`, the expected output length overflows `usize`, or `out_specs.len()`
/// does not match `batch * plan.num_tones()`; [`ParallelFftError::Spectral`] if an underlying
/// torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_fft_batch_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlan<F>,
    samples: &[F],
    out_specs: &mut [Complex<F>],
    workspace: &mut FftWorkspace,
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

    let num_tones = plan.num_tones();
    let num_samples = plan.num_samples();

    if !samples.len().is_multiple_of(num_samples) {
        return Err(FftError::BatchLengthMismatch {
            stride: num_samples,
            actual: samples.len(),
        }
        .into());
    }

    let batch = samples.len() / num_samples;
    let expected_out = batch.checked_mul(num_tones).ok_or(FftError::SizeOverflow)?;

    if out_specs.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: out_specs.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    if batch == 1 || samples.len() < PAR_1D_SERIAL_THRESHOLD {
        let stack = workspace.stack_for(plan.scratch_req());

        for (samp, spec) in samples
            .chunks_exact(num_samples)
            .zip(out_specs.chunks_exact_mut(num_tones))
        {
            plan.fft_real_with_stack(samp, spec, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(dispatch_opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(out_specs, num_tones, |b, spec_slice, ctx| {
            let samp = &samples[b * num_samples..(b + 1) * num_samples];
            plan.fft_real_with_stack(samp, spec_slice, ctx.stack)
                .expect("validated torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched forward real torus analysis (`batch * num_samples -> batch * num_tones`)
/// for a 1-tone or 2-tone [`RealTorusPlan`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `samples.len()` is not a multiple of
/// `plan.num_samples()`, the expected output length overflows `usize`, or `out_specs.len()`
/// does not match `batch * plan.num_tones()`; [`ParallelFftError::Spectral`] if an underlying
/// torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_fft_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlan<F>,
    samples: &[F],
    out_specs: &mut [Complex<F>],
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut ws = FftWorkspace::new();
    par_torus_fft_batch_with(scheduler, plan, samples, out_specs, &mut ws, dispatch_opts)
}

/// Parallel batched inverse N-dimensional real torus synthesis reusing caller-owned `stack` scratch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `specs.len()` is not a multiple of `plan.num_tones()`,
/// the expected output length overflows `usize`, or `out_samples.len()` does not match
/// `batch * plan.num_samples()`; [`ParallelFftError::Spectral`] if an underlying torus
/// transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_nd_ifft_batch_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlanNd<F>,
    specs: &[Complex<F>],
    out_samples: &mut [F],
    stack: &mut MemStack,
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

    let num_tones = plan.num_tones();
    let num_samples = plan.num_samples();

    if !specs.len().is_multiple_of(num_tones) {
        return Err(FftError::BatchLengthMismatch {
            stride: num_tones,
            actual: specs.len(),
        }
        .into());
    }

    let batch = specs.len() / num_tones;
    let expected_out = batch
        .checked_mul(num_samples)
        .ok_or(FftError::SizeOverflow)?;

    if out_samples.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: out_samples.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    if batch == 1 || expected_out < PAR_1D_SERIAL_THRESHOLD {
        for (spec, out) in specs
            .chunks_exact(num_tones)
            .zip(out_samples.chunks_exact_mut(num_samples))
        {
            plan.ifft_real_with_stack(spec, out, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(dispatch_opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(out_samples, num_samples, |b, out_slice, ctx| {
            let spec = &specs[b * num_tones..(b + 1) * num_tones];
            plan.ifft_real_with_stack(spec, out_slice, ctx.stack)
                .expect("validated ND torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched inverse N-dimensional real torus synthesis reusing `workspace`.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `specs.len()` is not a multiple of `plan.num_tones()`,
/// the expected output length overflows `usize`, or `out_samples.len()` does not match
/// `batch * plan.num_samples()`; [`ParallelFftError::Spectral`] if an underlying torus
/// transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_nd_ifft_batch_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlanNd<F>,
    specs: &[Complex<F>],
    out_samples: &mut [F],
    workspace: &mut FftWorkspace,
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

    let num_tones = plan.num_tones();
    let num_samples = plan.num_samples();

    if !specs.len().is_multiple_of(num_tones) {
        return Err(FftError::BatchLengthMismatch {
            stride: num_tones,
            actual: specs.len(),
        }
        .into());
    }

    let batch = specs.len() / num_tones;
    let expected_out = batch
        .checked_mul(num_samples)
        .ok_or(FftError::SizeOverflow)?;

    if out_samples.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: out_samples.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    if batch == 1 || expected_out < PAR_1D_SERIAL_THRESHOLD {
        let stack = workspace.stack_for(plan.scratch_req());

        for (spec, out) in specs
            .chunks_exact(num_tones)
            .zip(out_samples.chunks_exact_mut(num_samples))
        {
            plan.ifft_real_with_stack(spec, out, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(dispatch_opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(out_samples, num_samples, |b, out_slice, ctx| {
            let spec = &specs[b * num_tones..(b + 1) * num_tones];
            plan.ifft_real_with_stack(spec, out_slice, ctx.stack)
                .expect("validated ND torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched inverse N-dimensional real torus synthesis
/// (`batch * num_tones -> batch * num_samples`) for an arbitrary-tone [`RealTorusPlanNd`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `specs.len()` is not a multiple of `plan.num_tones()`,
/// the expected output length overflows `usize`, or `out_samples.len()` does not match
/// `batch * plan.num_samples()`; [`ParallelFftError::Spectral`] if an underlying torus
/// transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_nd_ifft_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlanNd<F>,
    specs: &[Complex<F>],
    out_samples: &mut [F],
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut ws = FftWorkspace::new();
    par_torus_nd_ifft_batch_with(scheduler, plan, specs, out_samples, &mut ws, dispatch_opts)
}

/// Parallel batched forward N-dimensional real torus analysis reusing caller-owned `stack` scratch.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `samples.len()` is not a multiple of
/// `plan.num_samples()`, the expected output length overflows `usize`, or `out_specs.len()`
/// does not match `batch * plan.num_tones()`; [`ParallelFftError::Spectral`] if an underlying
/// torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_nd_fft_batch_with_stack<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlanNd<F>,
    samples: &[F],
    out_specs: &mut [Complex<F>],
    stack: &mut MemStack,
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

    let num_tones = plan.num_tones();
    let num_samples = plan.num_samples();

    if !samples.len().is_multiple_of(num_samples) {
        return Err(FftError::BatchLengthMismatch {
            stride: num_samples,
            actual: samples.len(),
        }
        .into());
    }

    let batch = samples.len() / num_samples;
    let expected_out = batch.checked_mul(num_tones).ok_or(FftError::SizeOverflow)?;

    if out_specs.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: out_specs.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    if batch == 1 || samples.len() < PAR_1D_SERIAL_THRESHOLD {
        for (samp, spec) in samples
            .chunks_exact(num_samples)
            .zip(out_specs.chunks_exact_mut(num_tones))
        {
            plan.fft_real_with_stack(samp, spec, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(dispatch_opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(out_specs, num_tones, |b, spec_slice, ctx| {
            let samp = &samples[b * num_samples..(b + 1) * num_samples];
            plan.fft_real_with_stack(samp, spec_slice, ctx.stack)
                .expect("validated ND torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched forward N-dimensional real torus analysis reusing `workspace`.
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `samples.len()` is not a multiple of
/// `plan.num_samples()`, the expected output length overflows `usize`, or `out_specs.len()`
/// does not match `batch * plan.num_tones()`; [`ParallelFftError::Spectral`] if an underlying
/// torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_nd_fft_batch_with<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlanNd<F>,
    samples: &[F],
    out_specs: &mut [Complex<F>],
    workspace: &mut FftWorkspace,
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

    let num_tones = plan.num_tones();
    let num_samples = plan.num_samples();

    if !samples.len().is_multiple_of(num_samples) {
        return Err(FftError::BatchLengthMismatch {
            stride: num_samples,
            actual: samples.len(),
        }
        .into());
    }

    let batch = samples.len() / num_samples;
    let expected_out = batch.checked_mul(num_tones).ok_or(FftError::SizeOverflow)?;

    if out_specs.len() != expected_out {
        return Err(FftError::LengthMismatch {
            expected: expected_out,
            actual: out_specs.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    if batch == 1 || samples.len() < PAR_1D_SERIAL_THRESHOLD {
        let stack = workspace.stack_for(plan.scratch_req());

        for (samp, spec) in samples
            .chunks_exact(num_samples)
            .zip(out_specs.chunks_exact_mut(num_tones))
        {
            plan.fft_real_with_stack(samp, spec, stack)?;
        }

        return Ok(());
    }

    scheduler
        .dispatch(dispatch_opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(out_specs, num_tones, |b, spec_slice, ctx| {
            let samp = &samples[b * num_samples..(b + 1) * num_samples];
            plan.fft_real_with_stack(samp, spec_slice, ctx.stack)
                .expect("validated ND torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched forward N-dimensional real torus analysis
/// (`batch * num_samples -> batch * num_tones`) for an arbitrary-tone [`RealTorusPlanNd`].
///
/// # Errors
///
/// Returns [`ParallelFftError::Fft`] if `samples.len()` is not a multiple of
/// `plan.num_samples()`, the expected output length overflows `usize`, or `out_specs.len()`
/// does not match `batch * plan.num_tones()`; [`ParallelFftError::Spectral`] if an underlying
/// torus transform fails; or [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_torus_nd_fft_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlanNd<F>,
    samples: &[F],
    out_specs: &mut [Complex<F>],
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let mut ws = FftWorkspace::new();
    par_torus_nd_fft_batch_with(scheduler, plan, samples, out_specs, &mut ws, dispatch_opts)
}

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

/// Parallel Frequency Response Function (`H1`, `H2`, `Hv`, coherence, and Bendat–Piersol CIs)
/// backed by lock-free SoA cross-Welch segment accumulation across `scheduler`.
///
/// # Errors
///
/// Returns [`ParallelFftError::Spectral`] on mismatched lengths or invalid sample rate, or
/// [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_frf<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FrfPlan<F>,
    x: &[F],
    y: &[F],
    sample_rate_hz: F,
    dispatch_opts: DispatchOptions,
) -> Result<FrfReport<F>, ParallelFftError> {
    check_cancelled(&dispatch_opts)?;

    let welch = plan.welch_plan();
    let opts = welch.options();
    let n = opts.segment_len;
    let step = n.saturating_sub(opts.overlap).max(1);
    let n_segments = x.len().saturating_sub(opts.overlap) / step;

    if n_segments <= 2 || n_segments.saturating_mul(welch.nfft()) < PAR_SPECTRAL_WORK_THRESHOLD {
        return Ok(plan.estimate(x, y, sample_rate_hz)?);
    }

    let (pxx, pyy, pxy, segs) =
        par_accumulate_cross(scheduler, welch, x, y, sample_rate_hz, true, dispatch_opts)?;

    Ok(plan.finish_report_from_scaled_cross(sample_rate_hz, &pxx, &pyy, &pxy, segs))
}

/// Parallel batched Almost-Periodic Fourier Transform synthesis (`specs -> samples_out`)
/// distributing independent HB waveforms across `scheduler`.
///
/// # Errors
///
/// Returns [`ParallelFftError::Spectral`] on slice length mismatch or
/// [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_apft_freq_to_time_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &ApftPlan,
    specs: &[Complex<F>],
    samples_out: &mut [F],
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let h = plan.num_tones();
    let ns = plan.num_samples();

    if !specs.len().is_multiple_of(h) {
        return Err(SpectralError::LengthMismatch {
            expected: (specs.len() / h + 1) * h,
            actual: specs.len(),
        }
        .into());
    }

    let batch = specs.len() / h;
    let expected_out = batch.checked_mul(ns).ok_or(FftError::SizeOverflow)?;

    if samples_out.len() != expected_out {
        return Err(SpectralError::LengthMismatch {
            expected: expected_out,
            actual: samples_out.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&dispatch_opts)?;

    let work = batch
        .saturating_mul(ns)
        .saturating_mul(plan.num_real_coeffs());
    if batch <= 1 || work < PAR_SPECTRAL_WORK_THRESHOLD {
        let mut ws = FftWorkspace::new();
        plan.freq_to_time_batch_with(specs, samples_out, &mut ws)?;
        return Ok(());
    }

    let req = plan.scratch_req();
    scheduler
        .dispatch(dispatch_opts)
        .scratch(req)
        .for_each_chunks_mut(samples_out, ns, |b, out_lane, ctx| {
            let in_lane = &specs[b * h..(b + 1) * h];
            plan.freq_to_time_with_stack(in_lane, out_lane, ctx.stack)
                .expect("validated APFT batch lane lengths and scratch");
        })?;

    Ok(())
}

/// Parallel batched Almost-Periodic Fourier Transform analysis (`samples -> specs_out`)
/// distributing independent HB waveforms across `scheduler`.
///
/// # Errors
///
/// Returns [`ParallelFftError::Spectral`] on slice length mismatch or
/// [`ParallelFftError::Cancelled`] if cancelled via `dispatch_opts`.
pub fn par_apft_time_to_freq_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &ApftPlan,
    samples: &[F],
    specs_out: &mut [Complex<F>],
    dispatch_opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let h = plan.num_tones();
    let ns = plan.num_samples();

    if !samples.len().is_multiple_of(ns) {
        return Err(SpectralError::LengthMismatch {
            expected: (samples.len() / ns + 1) * ns,
            actual: samples.len(),
        }
        .into());
    }

    let batch = samples.len() / ns;
    let expected_out = batch.checked_mul(h).ok_or(FftError::SizeOverflow)?;

    if specs_out.len() != expected_out {
        return Err(SpectralError::LengthMismatch {
            expected: expected_out,
            actual: specs_out.len(),
        }
        .into());
    }

    if batch == 0 {
        return Ok(());
    }

    check_cancelled(&dispatch_opts)?;

    let work = batch
        .saturating_mul(ns)
        .saturating_mul(plan.num_real_coeffs());
    if batch <= 1 || work < PAR_SPECTRAL_WORK_THRESHOLD {
        let mut ws = FftWorkspace::new();
        plan.time_to_freq_batch_with(samples, specs_out, &mut ws)?;
        return Ok(());
    }

    let req = plan.scratch_req();
    scheduler
        .dispatch(dispatch_opts)
        .scratch(req)
        .for_each_chunks_mut(specs_out, h, |b, out_lane, ctx| {
            let in_lane = &samples[b * ns..(b + 1) * ns];
            plan.time_to_freq_with_stack(in_lane, out_lane, ctx.stack)
                .expect("validated APFT batch lane lengths and scratch");
        })?;

    Ok(())
}
