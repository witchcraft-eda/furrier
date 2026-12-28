use broomstick_complex::Complex;
use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};
use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
use furrier_core::StackReq;
use furrier_spectral::__internal::{
    build_psd_freqs, knuth_two_sum, neumaier_add_nonneg, transform_real_segment_into,
};
use furrier_spectral::{
    CoherenceReport, CsdReport, FrfPlan, FrfReport, SpectralError, SpectrumScaling, SpectrumSides,
    TransferFunctionReport, WelchPlan,
};

use super::PAR_SPECTRAL_WORK_THRESHOLD;
use crate::{ParallelFftError, check_cancelled};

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
