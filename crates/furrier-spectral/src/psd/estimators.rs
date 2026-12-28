//! One-shot periodogram, Welch, complex I/Q Welch, CSD, coherence, and transfer-function helpers.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};
use dyn_stack::{MemBuffer, MemStack};
use furrier_core::FftPlan;

use crate::SpectralError;
use crate::window::{Window, WindowCoefficients, WindowSymmetry};

use super::segment::{build_psd_freqs, complex_detrend_params, validate_welch_input};
use super::{
    CoherenceReport, CsdReport, Detrend, PsdReport, SpectrumScaling, SpectrumSides,
    TransferFunctionReport, WelchOptions, WelchPlan,
};

/// Compute a single-segment periodogram for real-valued `samples`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `samples` is empty, `sample_rate_hz` is
/// non-positive or non-finite, or `window` parameters are invalid, or [`SpectralError::Fft`] if
/// FFT planning or execution fails.
pub fn periodogram<F: Float>(
    samples: &[F],
    sample_rate_hz: F,
    window: Window,
    detrend: Detrend,
    scaling: SpectrumScaling,
    sides: SpectrumSides,
) -> Result<PsdReport<F>, SpectralError> {
    if samples.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "periodogram requires at least 1 sample".into(),
        });
    }

    welch(
        samples,
        sample_rate_hz,
        WelchOptions {
            segment_len: samples.len(),
            overlap: 0,
            nfft: None,
            window,
            detrend,
            scaling,
            sides,
        },
    )
}

/// Compute Welch's averaged modified periodogram for real-valued `samples`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite,
/// `opts` has invalid `segment_len`, `overlap`, `nfft`, or `window` parameters, or
/// `samples.len() < opts.segment_len`, or [`SpectralError::Fft`] if FFT planning or execution
/// fails.
pub fn welch<F: Float>(
    samples: &[F],
    sample_rate_hz: F,
    opts: WelchOptions,
) -> Result<PsdReport<F>, SpectralError> {
    WelchPlan::<F>::new(opts)?.welch(samples, sample_rate_hz)
}

/// Compute Welch's two-sided averaged modified periodogram for complex I/Q `samples`.
///
/// Output frequencies follow standard two-sided DFT order (`[0, ..., +fs/2, -fs/2, ..., -df]`).
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite,
/// `opts` has invalid `segment_len`, `overlap`, `nfft`, or `window` parameters, or
/// `samples.len() < opts.segment_len`, or [`SpectralError::Fft`] if FFT planning or execution
/// fails.
pub fn welch_complex<F: Float>(
    samples: &[Complex<F>],
    sample_rate_hz: F,
    opts: WelchOptions,
) -> Result<PsdReport<F>, SpectralError> {
    let (n_seg, nfft, step, n_segments) =
        validate_welch_input(samples.len(), sample_rate_hz, opts)?;

    let win = WindowCoefficients::<F>::generate(opts.window, n_seg, WindowSymmetry::Periodic)?;
    let w = win.as_slice();
    let fft = FftPlan::<F>::new(nfft)?;
    let mut mem = MemBuffer::new(fft.scratch_req());
    let mut seg_buf = vec![Complex::new(F::ZERO, F::ZERO); nfft];
    let mut accum: Vec<Accumulator<f64, Neumaier>> =
        (0..nfft).map(|_| Accumulator::new()).collect();

    for s in 0..n_segments {
        let start = s * step;
        let slice = &samples[start..start + n_seg];
        let (mean_re, mean_im, slope_re, slope_im, center) =
            complex_detrend_params(slice, opts.detrend);

        for (i, slot) in seg_buf.iter_mut().enumerate().take(nfft) {
            if i < n_seg {
                let dx = (i as f64) - center;
                let re = F::from_f64(slice[i].re.to_f64() - (mean_re + slope_re * dx)) * w[i];
                let im = F::from_f64(slice[i].im.to_f64() - (mean_im + slope_im * dx)) * w[i];
                *slot = Complex::new(re, im);
            } else {
                *slot = Complex::new(F::ZERO, F::ZERO);
            }
        }

        fft.forward_with_stack(&mut seg_buf, MemStack::new(&mut mem))?;

        for (acc, &z) in accum.iter_mut().zip(seg_buf.iter()) {
            let re = z.re.to_f64();
            let im = z.im.to_f64();
            acc.add(re * re + im * im);
        }
    }

    let fs = sample_rate_hz.to_f64();
    let norm = match opts.scaling {
        SpectrumScaling::Density => fs * win.power_sum(),
        SpectrumScaling::Power => win.sum() * win.sum(),
    };
    let inv_scale = 1.0 / (norm * (n_segments as f64));

    let values: Vec<F> = accum
        .into_iter()
        .map(|acc| F::from_f64(acc.total() * inv_scale))
        .collect();
    let freqs = build_psd_freqs(nfft, sample_rate_hz, SpectrumSides::TwoSided);
    let df = fs / (nfft as f64);
    let df_win = fs / (n_seg as f64);

    Ok(PsdReport {
        freqs,
        values,
        df: F::from_f64(df),
        enbw_hz: F::from_f64(win.enbw() * df_win),
        segments: n_segments,
        nfft,
        scaling: opts.scaling,
        sides: SpectrumSides::TwoSided,
    })
}

/// Compute a single-segment two-sided periodogram for complex I/Q `samples`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `samples` is empty, `sample_rate_hz` is
/// non-positive or non-finite, or `window` parameters are invalid, or [`SpectralError::Fft`] if
/// FFT planning or execution fails.
pub fn periodogram_complex<F: Float>(
    samples: &[Complex<F>],
    sample_rate_hz: F,
    window: Window,
    detrend: Detrend,
    scaling: SpectrumScaling,
) -> Result<PsdReport<F>, SpectralError> {
    if samples.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "periodogram_complex requires at least 1 sample".into(),
        });
    }

    welch_complex(
        samples,
        sample_rate_hz,
        WelchOptions {
            segment_len: samples.len(),
            overlap: 0,
            nfft: None,
            window,
            detrend,
            scaling,
            sides: SpectrumSides::TwoSided,
        },
    )
}

/// Estimate the cross-spectral density `P_xy(f) = E[conj(X(f)) * Y(f)]` using Welch's method.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()`,
/// [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite, `opts`
/// has invalid `segment_len`, `overlap`, `nfft`, or `window` parameters, or
/// `x.len() < opts.segment_len`, or [`SpectralError::Fft`] if FFT planning or execution fails.
pub fn csd<F: Float>(
    x: &[F],
    y: &[F],
    sample_rate_hz: F,
    opts: WelchOptions,
) -> Result<CsdReport<F>, SpectralError> {
    WelchPlan::<F>::new(opts)?.csd(x, y, sample_rate_hz)
}

/// Estimate the magnitude-squared coherence `C_xy(f) = |P_xy(f)|^2 / (P_xx(f) * P_yy(f))` in `[0, 1]`.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()`,
/// [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite, `opts`
/// has invalid `segment_len`, `overlap`, `nfft`, or `window` parameters, or
/// `x.len() < opts.segment_len`, or [`SpectralError::Fft`] if FFT planning or execution fails.
pub fn coherence<F: Float>(
    x: &[F],
    y: &[F],
    sample_rate_hz: F,
    opts: WelchOptions,
) -> Result<CoherenceReport<F>, SpectralError> {
    WelchPlan::<F>::new(opts)?.coherence(x, y, sample_rate_hz)
}

/// Estimate the empirical transfer function `H(f) = P_xy(f) / P_xx(f)` (input `x` -> output `y`)
/// together with its companion magnitude-squared coherence `C_xy(f)`.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()`,
/// [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite, `opts`
/// has invalid `segment_len`, `overlap`, `nfft`, or `window` parameters, or
/// `x.len() < opts.segment_len`, or [`SpectralError::Fft`] if FFT planning or execution fails.
pub fn tfestimate<F: Float>(
    x: &[F],
    y: &[F],
    sample_rate_hz: F,
    opts: WelchOptions,
) -> Result<TransferFunctionReport<F>, SpectralError> {
    WelchPlan::<F>::new(opts)?.tfestimate(x, y, sample_rate_hz)
}
