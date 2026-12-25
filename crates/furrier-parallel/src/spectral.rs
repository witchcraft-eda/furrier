use std::sync::Mutex;

use broomstick_complex::Complex;
use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};
use furrier_core::{FftError, MemBuffer, MemStack, StackReq};
use furrier_spectral::psd::{
    build_psd_freqs, compute_segment_power, segment_power_scratch_req, transform_real_segment,
};
use furrier_spectral::{
    CoherenceReport, CsdReport, PsdReport, RealTorusPlan, RealTorusPlanNd, SpectralError,
    SpectrumScaling, SpectrumSides, StftPlan, StftReport, TransferFunctionReport, WelchPlan,
};
use gemmstone_scheduler::{DispatchOptions, WorkScheduler};

use crate::{PAR_1D_SERIAL_THRESHOLD, ParallelFftError, check_cancelled};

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

struct CrossLaneAccum {
    pxx: Vec<Accumulator<f64, Neumaier>>,
    pyy: Vec<Accumulator<f64, Neumaier>>,
    pxy_re: Vec<Accumulator<f64, Neumaier>>,
    pxy_im: Vec<Accumulator<f64, Neumaier>>,
}

impl CrossLaneAccum {
    fn new(spec_len: usize) -> Self {
        Self {
            pxx: (0..spec_len).map(|_| Accumulator::new()).collect(),
            pyy: (0..spec_len).map(|_| Accumulator::new()).collect(),
            pxy_re: (0..spec_len).map(|_| Accumulator::new()).collect(),
            pxy_im: (0..spec_len).map(|_| Accumulator::new()).collect(),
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

    let n_acc = scheduler.total_lanes().max(1).min(n_segments.max(1));
    let lane_accum: Vec<Mutex<CrossLaneAccum>> = (0..n_acc)
        .map(|_| Mutex::new(CrossLaneAccum::new(spec_len)))
        .collect();

    scheduler.par_for_each_with_options(
        n_segments,
        dispatch_opts.with_scratch(total_req),
        |s, ctx| {
            let start = s * step;
            let (mut sx, rest) = ctx
                .stack
                .make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
            let (mut sy, rest) = rest.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));

            transform_real_segment(
                &x[start..start + n],
                win,
                welch_opts.detrend,
                rfft,
                rest,
                &mut sx,
            )
            .expect("validated cross-spectral segment parameters");

            transform_real_segment(
                &y[start..start + n],
                win,
                welch_opts.detrend,
                rfft,
                rest,
                &mut sy,
            )
            .expect("validated cross-spectral segment parameters");

            let lane = ctx.lane_id % lane_accum.len();
            let mut guard = lane_accum[lane]
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());

            for k in 0..spec_len {
                let xr = sx[k].re.to_f64();
                let xi = sx[k].im.to_f64();
                let yr = sy[k].re.to_f64();
                let yi = sy[k].im.to_f64();
                let factor = if one_sided && !(k == 0 || (even && k == spec_len - 1)) {
                    2.0
                } else {
                    1.0
                };

                guard.pxx[k].add(factor * (xr * xr + xi * xi));
                guard.pyy[k].add(factor * (yr * yr + yi * yi));
                guard.pxy_re[k].add(factor * (xr * yr + xi * yi));
                guard.pxy_im[k].add(factor * (xr * yi - xi * yr));
            }
        },
    )?;

    let mut merged = CrossLaneAccum::new(spec_len);

    for lane_mutex in lane_accum {
        let lane = lane_mutex
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        for k in 0..spec_len {
            merged.pxx[k].merge(lane.pxx[k]);
            merged.pyy[k].merge(lane.pyy[k]);
            merged.pxy_re[k].merge(lane.pxy_re[k]);
            merged.pxy_im[k].merge(lane.pxy_im[k]);
        }
    }

    let mut pxx: Vec<f64> = Vec::with_capacity(bins);
    pxx.extend(merged.pxx.into_iter().map(Accumulator::total));

    let mut pyy: Vec<f64> = Vec::with_capacity(bins);
    pyy.extend(merged.pyy.into_iter().map(Accumulator::total));

    let mut pxy: Vec<(f64, f64)> = Vec::with_capacity(bins);
    pxy.extend(
        merged
            .pxy_re
            .into_iter()
            .zip(merged.pxy_im)
            .map(|(r, i)| (r.total(), i.total())),
    );

    if !one_sided {
        pxx.resize(bins, 0.0);
        pyy.resize(bins, 0.0);
        pxy.resize(bins, (0.0, 0.0));

        let mirror_end = nfft.div_ceil(2);
        for k in 1..mirror_end {
            let m = nfft - k;
            pxx[m] = pxx[k];
            pyy[m] = pyy[k];
            pxy[m] = (pxy[k].0, -pxy[k].1);
        }
    }

    Ok((pxx, pyy, pxy, n_segments))
}

/// Parallel cross-spectral density `P_xy(f) = E[conj(X(f)) * Y(f)]` over [`WorkScheduler`].
pub fn par_csd<F: Float>(
    scheduler: &WorkScheduler,
    plan: &WelchPlan<F>,
    x: &[F],
    y: &[F],
    sample_rate_hz: F,
    dispatch_opts: DispatchOptions,
) -> Result<CsdReport<F>, ParallelFftError> {
    let welch_opts = plan.options();
    let step = welch_opts.segment_len - welch_opts.overlap;

    if x.len() == y.len()
        && welch_opts.segment_len <= x.len()
        && (x.len() - welch_opts.overlap) / step <= 1
    {
        check_cancelled(&dispatch_opts)?;
        return Ok(plan.csd(x, y, sample_rate_hz)?);
    }

    let (_, _, pxy, n_segments) =
        par_accumulate_cross(scheduler, plan, x, y, sample_rate_hz, dispatch_opts)?;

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
pub fn par_coherence<F: Float>(
    scheduler: &WorkScheduler,
    plan: &WelchPlan<F>,
    x: &[F],
    y: &[F],
    sample_rate_hz: F,
    dispatch_opts: DispatchOptions,
) -> Result<CoherenceReport<F>, ParallelFftError> {
    let welch_opts = plan.options();
    let step = welch_opts.segment_len - welch_opts.overlap;

    if x.len() == y.len()
        && welch_opts.segment_len <= x.len()
        && (x.len() - welch_opts.overlap) / step <= 1
    {
        check_cancelled(&dispatch_opts)?;
        return Ok(plan.coherence(x, y, sample_rate_hz)?);
    }

    let (pxx, pyy, pxy, n_segments) =
        par_accumulate_cross(scheduler, plan, x, y, sample_rate_hz, dispatch_opts)?;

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

    let freqs = build_psd_freqs(plan.nfft(), sample_rate_hz, welch_opts.sides);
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
pub fn par_tfestimate<F: Float>(
    scheduler: &WorkScheduler,
    plan: &WelchPlan<F>,
    x: &[F],
    y: &[F],
    sample_rate_hz: F,
    dispatch_opts: DispatchOptions,
) -> Result<TransferFunctionReport<F>, ParallelFftError> {
    let welch_opts = plan.options();
    let step = welch_opts.segment_len - welch_opts.overlap;

    if x.len() == y.len()
        && welch_opts.segment_len <= x.len()
        && (x.len() - welch_opts.overlap) / step <= 1
    {
        check_cancelled(&dispatch_opts)?;
        return Ok(plan.tfestimate(x, y, sample_rate_hz)?);
    }

    let (pxx, pyy, pxy, n_segments) =
        par_accumulate_cross(scheduler, plan, x, y, sample_rate_hz, dispatch_opts)?;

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

    let freqs = build_psd_freqs(plan.nfft(), sample_rate_hz, welch_opts.sides);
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
/// for a 1-tone or 2-tone [`RealTorusPlan`].
///
/// Designed for Harmonic Balance residual and matrix-free Jacobian matvecs transforming
/// multiple nonlinear-active circuit nodes simultaneously across worker threads.
pub fn par_torus_ifft_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlan<F>,
    specs: &[Complex<F>],
    out_samples: &mut [F],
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

    let req = plan.scratch_req();
    if batch == 1 || expected_out < PAR_1D_SERIAL_THRESHOLD {
        let mut mem = MemBuffer::new(req);
        let stack = MemStack::new(&mut mem);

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
        .scratch(req)
        .for_each_chunks_mut(out_samples, num_samples, |b, out_slice, ctx| {
            let spec = &specs[b * num_tones..(b + 1) * num_tones];
            plan.ifft_real_with_stack(spec, out_slice, ctx.stack)
                .expect("validated torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched forward real torus analysis (`batch * num_samples -> batch * num_tones`)
/// for a 1-tone or 2-tone [`RealTorusPlan`].
pub fn par_torus_fft_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlan<F>,
    samples: &[F],
    out_specs: &mut [Complex<F>],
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

    let req = plan.scratch_req();
    if batch == 1 || samples.len() < PAR_1D_SERIAL_THRESHOLD {
        let mut mem = MemBuffer::new(req);
        let stack = MemStack::new(&mut mem);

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
        .scratch(req)
        .for_each_chunks_mut(out_specs, num_tones, |b, spec_slice, ctx| {
            let samp = &samples[b * num_samples..(b + 1) * num_samples];
            plan.fft_real_with_stack(samp, spec_slice, ctx.stack)
                .expect("validated torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched inverse N-dimensional real torus synthesis
/// (`batch * num_tones -> batch * num_samples`) for an arbitrary-tone [`RealTorusPlanNd`].
pub fn par_torus_nd_ifft_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlanNd<F>,
    specs: &[Complex<F>],
    out_samples: &mut [F],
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

    let req = plan.scratch_req();
    if batch == 1 || expected_out < PAR_1D_SERIAL_THRESHOLD {
        let mut mem = MemBuffer::new(req);
        let stack = MemStack::new(&mut mem);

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
        .scratch(req)
        .for_each_chunks_mut(out_samples, num_samples, |b, out_slice, ctx| {
            let spec = &specs[b * num_tones..(b + 1) * num_tones];
            plan.ifft_real_with_stack(spec, out_slice, ctx.stack)
                .expect("validated ND torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}

/// Parallel batched forward N-dimensional real torus analysis
/// (`batch * num_samples -> batch * num_tones`) for an arbitrary-tone [`RealTorusPlanNd`].
pub fn par_torus_nd_fft_batch<F: Float>(
    scheduler: &WorkScheduler,
    plan: &RealTorusPlanNd<F>,
    samples: &[F],
    out_specs: &mut [Complex<F>],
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

    let req = plan.scratch_req();
    if batch == 1 || samples.len() < PAR_1D_SERIAL_THRESHOLD {
        let mut mem = MemBuffer::new(req);
        let stack = MemStack::new(&mut mem);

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
        .scratch(req)
        .for_each_chunks_mut(out_specs, num_tones, |b, spec_slice, ctx| {
            let samp = &samples[b * num_samples..(b + 1) * num_samples];
            plan.fft_real_with_stack(samp, spec_slice, ctx.stack)
                .expect("validated ND torus batch dimensions and scheduler scratch");
        })?;

    Ok(())
}
