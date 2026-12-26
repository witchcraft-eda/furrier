//! Periodogram, Welch PSD, cross-spectral density (`csd`), magnitude-squared
//! coherence (`coherence`), empirical transfer function (`tfestimate`), reusable
//! [`WelchPlan`], and complex I/Q PSD estimators.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};
use dyn_stack::{MemBuffer, MemStack, StackReq};
use furrier_core::{FftPlan, FftWorkspace, RfftPlan};

use crate::window::{Window, WindowCoefficients, WindowSymmetry};
use crate::{SpectralError, check_stack};

/// Spectral normalization convention.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SpectrumScaling {
    /// Power spectral density (`unit^2 / Hz`): divides by `fs * sum(w^2)`.
    #[default]
    Density,
    /// Power spectrum (`unit^2`): divides by `sum(w)^2` (pure tone peak yields `A^2 / 2`).
    Power,
}

/// One-sided vs two-sided frequency convention for real signals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SpectrumSides {
    /// Non-negative frequencies `[0, fs / 2]` with interior bins doubled.
    #[default]
    OneSided,
    /// Standard DFT frequency order `[0, ..., fs/2, -fs/2, ..., -df]`.
    TwoSided,
}

/// Per-segment detrending mode applied prior to windowing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Detrend {
    /// Do not modify segment samples before windowing.
    None,
    /// Subtract the compensated mean of each segment before windowing.
    #[default]
    Constant,
    /// Subtract the ordinary-least-squares linear trend of each segment before windowing.
    Linear,
}

/// Configuration for [`WelchPlan`], [`welch`], [`welch_complex`], [`csd`],
/// [`coherence`], and [`tfestimate`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WelchOptions {
    /// Samples per segment (`nperseg >= 1`).
    pub segment_len: usize,
    /// Overlap between consecutive segments (`0 <= overlap < segment_len`).
    pub overlap: usize,
    /// Optional zero-padded FFT length (`>= segment_len`). Defaults to `segment_len` when `None`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub nfft: Option<usize>,
    /// Window applied to each segment (periodic symmetry).
    pub window: Window,
    /// Detrending applied to each segment prior to windowing.
    pub detrend: Detrend,
    /// Density (`unit^2/Hz`) vs Power (`unit^2`) scaling.
    pub scaling: SpectrumScaling,
    /// One-sided or two-sided spectrum output (ignored for complex signals, which are always two-sided).
    pub sides: SpectrumSides,
}

impl WelchOptions {
    /// Construct Welch defaults for `segment_len`: 50% overlap, no zero-padding (`nfft = None`),
    /// Hann window, constant detrending, one-sided PSD (`Density`).
    #[must_use]
    pub fn new(segment_len: usize) -> Self {
        Self {
            segment_len,
            overlap: segment_len / 2,
            nfft: None,
            window: Window::Hann,
            detrend: Detrend::Constant,
            scaling: SpectrumScaling::Density,
            sides: SpectrumSides::OneSided,
        }
    }

    /// Set segment overlap in samples (`0 <= overlap < segment_len`).
    #[must_use]
    #[inline]
    pub const fn with_overlap(mut self, overlap: usize) -> Self {
        self.overlap = overlap;
        self
    }

    /// Set zero-padded FFT length (`nfft >= segment_len`).
    #[must_use]
    #[inline]
    pub const fn with_nfft(mut self, nfft: usize) -> Self {
        self.nfft = Some(nfft);
        self
    }

    /// Set analysis window.
    #[must_use]
    #[inline]
    pub const fn with_window(mut self, window: Window) -> Self {
        self.window = window;
        self
    }

    /// Set per-segment detrending mode.
    #[must_use]
    #[inline]
    pub const fn with_detrend(mut self, detrend: Detrend) -> Self {
        self.detrend = detrend;
        self
    }

    /// Set density (`unit^2/Hz`) vs power (`unit^2`) scaling.
    #[must_use]
    #[inline]
    pub const fn with_scaling(mut self, scaling: SpectrumScaling) -> Self {
        self.scaling = scaling;
        self
    }

    /// Set one-sided vs two-sided frequency convention.
    #[must_use]
    #[inline]
    pub const fn with_sides(mut self, sides: SpectrumSides) -> Self {
        self.sides = sides;
        self
    }

    /// Resolve the effective FFT length (`nfft.unwrap_or(segment_len)`).
    #[must_use]
    #[inline]
    pub fn effective_nfft(&self) -> usize {
        self.nfft.unwrap_or(self.segment_len)
    }
}

/// Estimate the spectral slope in `dB / decade` over log-spaced frequency bands within
/// `[f_lo, f_hi]` (Hz) for any `(freqs, values)` power or density spectrum, skipping
/// bin indices listed in `exclude_bins`.
///
/// Returns `None` if fewer than 3 valid positive-power bands exist inside `[f_lo, f_hi]`.
#[must_use]
pub fn log_band_slope_db_per_decade<F: Float>(
    freqs: &[F],
    values: &[F],
    f_lo: F,
    f_hi: F,
    exclude_bins: &[usize],
) -> Option<F> {
    let lo = f_lo.to_f64();
    let hi = f_hi.to_f64();
    if !lo.is_finite() || !hi.is_finite() || lo >= hi || freqs.len() != values.len() {
        return None;
    }

    let n = freqs.len();
    let start = (0..n).find(|&k| {
        let f = freqs[k].to_f64();
        f >= lo && f > 0.0
    })?;
    let end = (start..n)
        .rfind(|&k| freqs[k].to_f64() <= hi)
        .map(|k| k + 1)?;

    if end <= start + 2 {
        return None;
    }

    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut b_lo = start;

    while b_lo < end {
        let rel = (b_lo - start).max(1);
        let b_hi = (start + ((rel as f64) * 1.8).ceil() as usize)
            .max(b_lo + 1)
            .min(end);

        let mut sum_p = 0.0_f64;
        let mut sum_f = 0.0_f64;
        let mut cnt = 0usize;

        for k in b_lo..b_hi {
            if exclude_bins.contains(&k) {
                continue;
            }

            let f = freqs[k].to_f64();
            let p = values[k].to_f64();
            if f > 0.0 && f.is_finite() && p.is_finite() && p >= 0.0 {
                sum_p += p;
                sum_f += f;
                cnt += 1;
            }
        }

        if cnt > 0 && sum_p > 0.0 {
            let avg_f = sum_f / (cnt as f64);
            let avg_p = sum_p / (cnt as f64);
            xs.push(avg_f.log10());
            ys.push(10.0 * avg_p.max(1e-300).log10());
        }

        b_lo = b_hi;
    }

    if xs.len() < 3 {
        return None;
    }

    let m = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / m;
    let my = ys.iter().sum::<f64>() / m;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        num += dx * (y - my);
        den += dx * dx;
    }

    if den > 1e-12 {
        Some(F::from_f64(num / den))
    } else {
        None
    }
}

/// Result of [`periodogram`], [`welch`], [`periodogram_complex`], or [`welch_complex`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PsdReport<F> {
    /// Frequency grid in Hz corresponding to [`Self::values`].
    pub freqs: Vec<F>,
    /// Estimated spectral density (`unit^2/Hz`) or power (`unit^2`) per bin.
    pub values: Vec<F>,
    /// Bin spacing `fs / nfft` in Hz.
    pub df: F,
    /// Window equivalent noise bandwidth in Hz (`enbw_bins * fs / segment_len`).
    pub enbw_hz: F,
    /// Number of segments averaged (`1` for a plain periodogram).
    pub segments: usize,
    /// Underlying FFT length `nfft` used to compute the spectrum.
    #[cfg_attr(feature = "serde", serde(default))]
    pub nfft: usize,
    /// Scaling convention (`Density` vs `Power`) of [`Self::values`].
    #[cfg_attr(feature = "serde", serde(default))]
    pub scaling: SpectrumScaling,
    /// Frequency-side convention (`OneSided` vs `TwoSided`) of [`Self::freqs`].
    #[cfg_attr(feature = "serde", serde(default))]
    pub sides: SpectrumSides,
}

impl<F: Float> PsdReport<F> {
    /// Integrate spectral power over `[f_lo, f_hi]` (Hz) using exact bin-centered
    /// rectangular overlap integration.
    ///
    /// Preserves Parseval's identity identically across DC, Nyquist, interior tones,
    /// and flat white noise for both [`SpectrumSides::OneSided`] and
    /// [`SpectrumSides::TwoSided`] reports and both [`SpectrumScaling::Density`]
    /// (`unit^2 / Hz`) and [`SpectrumScaling::Power`] (`unit^2`) conventions.
    ///
    /// # Errors
    ///
    /// Rejects mismatched `freqs`/`values` lengths, non-finite bounds, or `f_lo > f_hi`.
    pub fn band_power(&self, f_lo: F, f_hi: F) -> Result<F, SpectralError> {
        if self.freqs.len() != self.values.len() {
            return Err(SpectralError::LengthMismatch {
                expected: self.freqs.len(),
                actual: self.values.len(),
            });
        }

        let lo = f_lo.to_f64();
        let hi = f_hi.to_f64();
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(SpectralError::InvalidParameter {
                message: "band_power requires finite bounds with f_lo <= f_hi".into(),
            });
        }

        let n = self.freqs.len();
        if n == 0 || lo == hi {
            return Ok(F::ZERO);
        }

        let mut df = self.df.to_f64();
        if !df.is_finite() || df <= 0.0 {
            if n >= 2 {
                df = (self.freqs[1].to_f64() - self.freqs[0].to_f64()).abs();
            }

            if !df.is_finite() || df <= 0.0 {
                return Err(SpectralError::InvalidParameter {
                    message: "PsdReport::df must be positive and finite for band_power".into(),
                });
            }
        }

        let half_df = 0.5 * df;
        let inferred_nfft = if self.nfft > 0 {
            self.nfft
        } else {
            match self.sides {
                SpectrumSides::TwoSided => n,
                SpectrumSides::OneSided => n.saturating_sub(1).saturating_mul(2).max(1),
            }
        };
        let even = inferred_nfft.is_multiple_of(2);

        let mut acc = Accumulator::<f64, Neumaier>::new();

        match self.sides {
            SpectrumSides::OneSided => {
                let last = n - 1;

                for k in 0..n {
                    let f = self.freqs[k].to_f64();
                    let v = self.values[k].to_f64();
                    let bin_power = match self.scaling {
                        SpectrumScaling::Density => v * df,
                        SpectrumScaling::Power => v,
                    };

                    let (b_lo, b_hi) = if k == 0 {
                        (0.0, half_df)
                    } else if k == last && even {
                        (f - half_df, f)
                    } else {
                        (f - half_df, f + half_df)
                    };

                    let width = b_hi - b_lo;
                    let ov = (hi.min(b_hi) - lo.max(b_lo)).max(0.0);
                    if ov > 0.0 && width > 0.0 {
                        acc.add_product(bin_power, ov / width);
                    }
                }
            }
            SpectrumSides::TwoSided => {
                let f_nyq = 0.5 * (inferred_nfft as f64) * df;

                for k in 0..n {
                    let f = self.freqs[k].to_f64();
                    let v = self.values[k].to_f64();
                    let bin_power = match self.scaling {
                        SpectrumScaling::Density => v * df,
                        SpectrumScaling::Power => v,
                    };

                    if even && (f + f_nyq).abs() <= 1e-9 * df.max(1.0) {
                        let ov_neg = (hi.min(-f_nyq + half_df) - lo.max(-f_nyq)).max(0.0);
                        let ov_pos = (hi.min(f_nyq) - lo.max(f_nyq - half_df)).max(0.0);
                        let ov = ov_neg + ov_pos;
                        if ov > 0.0 {
                            acc.add_product(bin_power, ov / df);
                        }
                    } else {
                        let ov = (hi.min(f + half_df) - lo.max(f - half_df)).max(0.0);
                        if ov > 0.0 {
                            acc.add_product(bin_power, ov / df);
                        }
                    }
                }
            }
        }

        Ok(F::from_f64(acc.total().max(0.0)))
    }

    /// Compute integrated RMS noise `sqrt(band_power(f_lo, f_hi))` over `[f_lo, f_hi]` (Hz).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `self.freqs` and `self.values` differ in
    /// length, or [`SpectralError::InvalidParameter`] if `f_lo` or `f_hi` is non-finite,
    /// `f_lo > f_hi`, or the bin spacing `df` is non-positive or non-finite.
    pub fn integrated_rms(&self, f_lo: F, f_hi: F) -> Result<F, SpectralError> {
        let p = self.band_power(f_lo, f_hi)?.to_f64();
        Ok(F::from_f64(p.max(0.0).sqrt()))
    }

    /// Estimate the spectral slope in `dB / decade` over log-spaced frequency bands
    /// within `[f_lo, f_hi]` (Hz), skipping any bin indices in `exclude_bins`.
    ///
    /// Returns `None` if fewer than 3 valid positive-power bands exist inside `[f_lo, f_hi]`.
    /// Useful for measuring Delta-Sigma modulator noise-shaping orders (`+20`, `+40`, `+60` dB/dec)
    /// or `1/f` flicker noise roll-off (`-10` dB/dec).
    #[must_use]
    pub fn log_band_slope_db_per_decade(
        &self,
        f_lo: F,
        f_hi: F,
        exclude_bins: &[usize],
    ) -> Option<F> {
        log_band_slope_db_per_decade(&self.freqs, &self.values, f_lo, f_hi, exclude_bins)
    }
}

/// Result of [`csd`] cross-spectral density estimation (`P_xy = E[X* Y]`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CsdReport<F> {
    /// Frequency grid in Hz corresponding to [`Self::values`].
    pub freqs: Vec<F>,
    /// Complex cross-spectral density or cross-power spectrum per bin.
    pub values: Vec<Complex<F>>,
    /// Bin spacing `fs / nfft` in Hz.
    pub df: F,
    /// Window equivalent noise bandwidth in Hz.
    pub enbw_hz: F,
    /// Number of segments averaged.
    pub segments: usize,
}

/// Result of [`coherence`] magnitude-squared coherence estimation (`|P_xy|^2 / (P_xx P_yy)`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CoherenceReport<F> {
    /// Frequency grid in Hz corresponding to [`Self::values`].
    pub freqs: Vec<F>,
    /// Magnitude-squared coherence in `[0, 1]` per bin.
    pub values: Vec<F>,
    /// Bin spacing `fs / nfft` in Hz.
    pub df: F,
    /// Number of segments averaged.
    pub segments: usize,
}

/// Result of [`tfestimate`] empirical transfer function estimation (`H(f) = P_xy / P_xx`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TransferFunctionReport<F> {
    /// Frequency grid in Hz.
    pub freqs: Vec<F>,
    /// Estimated complex frequency response `H(f) = P_xy(f) / P_xx(f)`.
    pub response: Vec<Complex<F>>,
    /// Companion magnitude-squared coherence `C_xy(f) in [0, 1]`.
    pub coherence: Vec<F>,
    /// Bin spacing `fs / nfft` in Hz.
    pub df: F,
    /// Number of segments averaged.
    pub segments: usize,
}

/// Compute frequency grid for an FFT of length `nfft`.
#[must_use]
pub fn build_psd_freqs<F: Float>(nfft: usize, sample_rate_hz: F, sides: SpectrumSides) -> Vec<F> {
    let fs = sample_rate_hz.to_f64();
    let df = fs / (nfft as f64);

    match sides {
        SpectrumSides::OneSided => {
            let bins = nfft / 2 + 1;
            (0..bins).map(|k| F::from_f64((k as f64) * df)).collect()
        }
        SpectrumSides::TwoSided => {
            let pos = nfft.div_ceil(2);

            (0..nfft)
                .map(|k| {
                    let signed = if k < pos {
                        k as f64
                    } else {
                        (k as f64) - (nfft as f64)
                    };
                    F::from_f64(signed * df)
                })
                .collect()
        }
    }
}

/// Pre-built real-to-complex plan paired with [`SpectrumSides`] for zero-allocation segment
/// evaluation (both one-sided and two-sided real PSDs exploit Hermitian symmetry via [`RfftPlan`]).
#[derive(Clone, Copy, Debug)]
pub struct SegmentPlan<'a, F: Float> {
    /// Underlying real-to-complex FFT plan of length `nfft`.
    pub rfft: &'a RfftPlan<F>,
    /// Output frequency-side convention.
    pub sides: SpectrumSides,
}

impl<'a, F: Float> SegmentPlan<'a, F> {
    /// Construct a segment plan backed by `rfft` and `sides`.
    #[must_use]
    #[inline]
    pub const fn new(rfft: &'a RfftPlan<F>, sides: SpectrumSides) -> Self {
        Self { rfft, sides }
    }

    /// FFT length `nfft`.
    #[must_use]
    #[inline]
    pub fn nfft(&self) -> usize {
        self.rfft.len()
    }

    /// Number of output spectral bins (`nfft / 2 + 1` one-sided, `nfft` two-sided).
    #[must_use]
    #[inline]
    pub fn bins(&self) -> usize {
        match self.sides {
            SpectrumSides::OneSided => self.rfft.spectrum_len(),
            SpectrumSides::TwoSided => self.rfft.len(),
        }
    }
}

/// Branchless Knuth TwoSum accumulation (`sum + comp` preserves ~106 bits of precision for
/// arbitrary signed or unsigned inputs while enabling full SIMD auto-vectorization).
#[inline(always)]
pub fn knuth_two_sum(sum: &mut f64, comp: &mut f64, x: f64) {
    let s = *sum;
    let t = s + x;
    let v = t - s;
    *comp += (s - (t - v)) + (x - v);
    *sum = t;
}

#[inline]
fn neumaier_sum_4way<F: Float>(segment: &[F]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut c0 = 0.0_f64;
    let mut c1 = 0.0_f64;
    let mut c2 = 0.0_f64;
    let mut c3 = 0.0_f64;

    let (chunks, rem) = segment.as_chunks::<4>();

    for ch in chunks {
        knuth_two_sum(&mut s0, &mut c0, ch[0].to_f64());
        knuth_two_sum(&mut s1, &mut c1, ch[1].to_f64());
        knuth_two_sum(&mut s2, &mut c2, ch[2].to_f64());
        knuth_two_sum(&mut s3, &mut c3, ch[3].to_f64());
    }

    let mut total = Accumulator::<f64, Neumaier>::new();
    total.add(s0);
    total.add(c0);
    total.add(s1);
    total.add(c1);
    total.add(s2);
    total.add(c2);
    total.add(s3);
    total.add(c3);

    for &x in rem {
        total.add(x.to_f64());
    }

    total.total()
}

/// Branchless non-negative Neumaier accumulation (`sum >= 0`, `p >= 0`).
#[inline]
pub fn neumaier_add_nonneg(sum: &mut f64, comp: &mut f64, p: f64) {
    let s = *sum;
    let t = s + p;
    let c = if s >= p { (s - t) + p } else { (p - t) + s };
    *sum = t;
    *comp += c;
}

/// Compute OLS `(mean, slope, center_index)` for detrending a real segment.
#[inline]
pub(crate) fn segment_detrend_params<F: Float>(segment: &[F], detrend: Detrend) -> (f64, f64, f64) {
    let n = segment.len();

    match detrend {
        Detrend::None => (0.0, 0.0, 0.0),
        Detrend::Constant => (neumaier_sum_4way(segment) / (n as f64), 0.0, 0.0),
        Detrend::Linear => {
            let nf = n as f64;
            let mean = neumaier_sum_4way(segment) / nf;
            if n <= 1 {
                return (mean, 0.0, 0.0);
            }

            let center = 0.5 * ((n - 1) as f64);
            let sxx = nf * (nf * nf - 1.0) / 12.0;
            let mut sxy = Accumulator::<f64, Neumaier>::new();

            for (i, &x) in segment.iter().enumerate() {
                sxy.add_product((i as f64) - center, x.to_f64() - mean);
            }

            (mean, sxy.total() / sxx, center)
        }
    }
}

/// Compute OLS `(mean_re, mean_im, slope_re, slope_im, center)` for detrending a complex segment.
#[inline]
fn complex_detrend_params<F: Float>(
    segment: &[Complex<F>],
    detrend: Detrend,
) -> (f64, f64, f64, f64, f64) {
    let n = segment.len();

    match detrend {
        Detrend::None => (0.0, 0.0, 0.0, 0.0, 0.0),
        Detrend::Constant => {
            let mut acc_re = Accumulator::<f64, Neumaier>::new();
            let mut acc_im = Accumulator::<f64, Neumaier>::new();
            for &z in segment {
                acc_re.add(z.re.to_f64());
                acc_im.add(z.im.to_f64());
            }

            let nf = n as f64;
            (acc_re.total() / nf, acc_im.total() / nf, 0.0, 0.0, 0.0)
        }
        Detrend::Linear => {
            let mut acc_re = Accumulator::<f64, Neumaier>::new();
            let mut acc_im = Accumulator::<f64, Neumaier>::new();
            for &z in segment {
                acc_re.add(z.re.to_f64());
                acc_im.add(z.im.to_f64());
            }

            let nf = n as f64;
            let mean_re = acc_re.total() / nf;
            let mean_im = acc_im.total() / nf;
            if n <= 1 {
                return (mean_re, mean_im, 0.0, 0.0, 0.0);
            }

            let center = 0.5 * ((n - 1) as f64);
            let sxx = nf * (nf * nf - 1.0) / 12.0;
            let mut sxy_re = Accumulator::<f64, Neumaier>::new();
            let mut sxy_im = Accumulator::<f64, Neumaier>::new();

            for (i, &z) in segment.iter().enumerate() {
                let dx = (i as f64) - center;
                sxy_re.add_product(dx, z.re.to_f64() - mean_re);
                sxy_im.add_product(dx, z.im.to_f64() - mean_im);
            }

            (
                mean_re,
                mean_im,
                sxy_re.total() / sxx,
                sxy_im.total() / sxx,
                center,
            )
        }
    }
}

/// Detrend, apply `win`, and optionally zero-pad `segment` into pre-allocated `windowed`
/// (length `rfft.len()`), then compute its Hermitian half-spectrum into `out_half`.
///
/// # Errors
///
/// Returns [`SpectralError::Fft`] if the underlying forward real FFT fails.
#[inline]
pub fn transform_real_segment_into<F: Float>(
    segment: &[F],
    win: &WindowCoefficients<F>,
    detrend: Detrend,
    rfft: &RfftPlan<F>,
    windowed: &mut [F],
    rest: &mut MemStack,
    out_half: &mut [Complex<F>],
) -> Result<(), SpectralError> {
    let n_seg = segment.len();
    let nfft = rfft.len();
    let w = &win.as_slice()[..n_seg];
    let seg = &segment[..n_seg];
    let dst = &mut windowed[..n_seg];

    match detrend {
        Detrend::None => {
            for (d, (&x, &wi)) in dst.iter_mut().zip(seg.iter().zip(w.iter())) {
                *d = x * wi;
            }
        }
        Detrend::Constant => {
            let (mean, _, _) = segment_detrend_params(seg, Detrend::Constant);
            for (d, (&x, &wi)) in dst.iter_mut().zip(seg.iter().zip(w.iter())) {
                *d = F::from_f64(x.to_f64() - mean) * wi;
            }
        }
        Detrend::Linear => {
            let (mean, slope, center) = segment_detrend_params(seg, Detrend::Linear);
            for (i, (d, (&x, &wi))) in dst.iter_mut().zip(seg.iter().zip(w.iter())).enumerate() {
                let trend = mean + slope * ((i as f64) - center);
                *d = F::from_f64(x.to_f64() - trend) * wi;
            }
        }
    }

    if nfft > n_seg {
        windowed[n_seg..nfft].fill(F::ZERO);
    }

    rfft.forward_with_stack(&windowed[..nfft], out_half, rest)?;
    Ok(())
}

/// Transform one detrended, windowed, and optionally zero-padded real segment into its
/// Hermitian half-spectrum `out_half` (length `nfft / 2 + 1`).
///
/// # Errors
///
/// Returns [`SpectralError::Fft`] if `out_half.len() != rfft.spectrum_len()` or the underlying
/// forward real FFT fails (including undersized scratch in `stack`).
pub fn transform_real_segment<F: Float>(
    segment: &[F],
    win: &WindowCoefficients<F>,
    detrend: Detrend,
    rfft: &RfftPlan<F>,
    stack: &mut MemStack,
    out_half: &mut [Complex<F>],
) -> Result<(), SpectralError> {
    let n_seg = segment.len();
    let nfft = rfft.len();
    let w = &win.as_slice()[..n_seg];
    let seg = &segment[..n_seg];

    if nfft == n_seg {
        match detrend {
            Detrend::None => {
                let (windowed, rest) = stack.make_with(n_seg, |i| seg[i] * w[i]);
                rfft.forward_with_stack(&windowed, out_half, rest)?;
            }
            Detrend::Constant => {
                let (mean, _, _) = segment_detrend_params(seg, Detrend::Constant);
                let (windowed, rest) =
                    stack.make_with(n_seg, |i| F::from_f64(seg[i].to_f64() - mean) * w[i]);
                rfft.forward_with_stack(&windowed, out_half, rest)?;
            }
            Detrend::Linear => {
                let (mean, slope, center) = segment_detrend_params(seg, Detrend::Linear);
                let (windowed, rest) = stack.make_with(n_seg, |i| {
                    let trend = mean + slope * ((i as f64) - center);
                    F::from_f64(seg[i].to_f64() - trend) * w[i]
                });
                rfft.forward_with_stack(&windowed, out_half, rest)?;
            }
        }

        return Ok(());
    }

    let (mut windowed, rest) = stack.make_with(nfft, |_| F::ZERO);
    transform_real_segment_into(segment, win, detrend, rfft, &mut windowed, rest, out_half)
}

/// Fused segment FFT + branchless SoA non-negative Neumaier power accumulation directly into
/// `(accum_sum, accum_comp)`, reusing caller-owned `windowed` and `half_spec` scratch with
/// zero per-segment zero-initialization overhead.
///
/// # Errors
///
/// Returns [`SpectralError::Fft`] if the underlying forward real FFT fails.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_segment_power_soa<F: Float>(
    segment: &[F],
    win: &WindowCoefficients<F>,
    detrend: Detrend,
    plan: SegmentPlan<'_, F>,
    windowed: &mut [F],
    half_spec: &mut [Complex<F>],
    fft_stack: &mut MemStack,
    accum_sum: &mut [f64],
    accum_comp: &mut [f64],
) -> Result<(), SpectralError> {
    let nfft = plan.nfft();
    let spec_len = plan.rfft.spectrum_len();

    transform_real_segment_into(
        segment,
        win,
        detrend,
        plan.rfft,
        windowed,
        fft_stack,
        &mut half_spec[..spec_len],
    )?;

    match plan.sides {
        SpectrumSides::OneSided => {
            let even = nfft.is_multiple_of(2);
            let interior_end = if even && spec_len > 1 {
                spec_len - 1
            } else {
                spec_len
            };

            // DC bin (`k = 0`): unscaled.
            let z0 = half_spec[0];
            let p0 = z0.re.to_f64() * z0.re.to_f64() + z0.im.to_f64() * z0.im.to_f64();
            neumaier_add_nonneg(&mut accum_sum[0], &mut accum_comp[0], p0);

            // Interior bins (`1..interior_end`): constant factor 2.0 (branchless auto-vectorized).
            for ((sum, comp), &z) in accum_sum[1..interior_end]
                .iter_mut()
                .zip(accum_comp[1..interior_end].iter_mut())
                .zip(half_spec[1..interior_end].iter())
            {
                let re = z.re.to_f64();
                let im = z.im.to_f64();
                let p = 2.0 * (re * re + im * im);
                neumaier_add_nonneg(sum, comp, p);
            }

            // Nyquist bin (when `nfft` is even): unscaled.
            if interior_end < spec_len {
                let zn = half_spec[interior_end];
                let pn = zn.re.to_f64() * zn.re.to_f64() + zn.im.to_f64() * zn.im.to_f64();
                neumaier_add_nonneg(
                    &mut accum_sum[interior_end],
                    &mut accum_comp[interior_end],
                    pn,
                );
            }
        }
        SpectrumSides::TwoSided => {
            for ((sum, comp), &z) in accum_sum[..spec_len]
                .iter_mut()
                .zip(accum_comp[..spec_len].iter_mut())
                .zip(half_spec[..spec_len].iter())
            {
                let re = z.re.to_f64();
                let im = z.im.to_f64();
                let p = re * re + im * im;
                neumaier_add_nonneg(sum, comp, p);
            }

            let mirror_end = nfft.div_ceil(2);
            for k in 1..mirror_end {
                let dst = nfft - k;
                accum_sum[dst] = accum_sum[k];
                accum_comp[dst] = accum_comp[k];
            }
        }
    }

    Ok(())
}

/// Compute a single real segment's scaled squared-magnitude spectrum into `out_power`,
/// overwriting every entry of `out_power`.
///
/// Supports zero-padding when `plan.nfft() >= segment.len()` and exploits Hermitian symmetry
/// via [`RfftPlan`] for both one-sided and two-sided outputs.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `out_power.len() != plan.bins()` or
/// `segment.len() != win.len()`.
pub fn compute_segment_power<F: Float>(
    segment: &[F],
    win: &WindowCoefficients<F>,
    detrend: Detrend,
    plan: SegmentPlan<'_, F>,
    stack: &mut MemStack,
    out_power: &mut [f64],
) -> Result<(), SpectralError> {
    if segment.len() != win.len() {
        return Err(SpectralError::LengthMismatch {
            expected: win.len(),
            actual: segment.len(),
        });
    }

    let bins = plan.bins();
    if out_power.len() != bins {
        return Err(SpectralError::LengthMismatch {
            expected: bins,
            actual: out_power.len(),
        });
    }

    let nfft = plan.nfft();
    let spec_len = plan.rfft.spectrum_len();
    let (mut half_spec, rest) = stack.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
    transform_real_segment(segment, win, detrend, plan.rfft, rest, &mut half_spec)?;

    match plan.sides {
        SpectrumSides::OneSided => {
            let even = nfft.is_multiple_of(2);
            let interior_end = if even && spec_len > 1 {
                spec_len - 1
            } else {
                spec_len
            };

            let z0 = half_spec[0];
            out_power[0] = z0.re.to_f64() * z0.re.to_f64() + z0.im.to_f64() * z0.im.to_f64();

            for (dst, &z) in out_power[1..interior_end]
                .iter_mut()
                .zip(half_spec[1..interior_end].iter())
            {
                let re = z.re.to_f64();
                let im = z.im.to_f64();
                *dst = 2.0 * (re * re + im * im);
            }

            if interior_end < spec_len {
                let zn = half_spec[interior_end];
                out_power[interior_end] =
                    zn.re.to_f64() * zn.re.to_f64() + zn.im.to_f64() * zn.im.to_f64();
            }
        }
        SpectrumSides::TwoSided => {
            for (dst, &z) in out_power[..spec_len].iter_mut().zip(half_spec.iter()) {
                let re = z.re.to_f64();
                let im = z.im.to_f64();
                *dst = re * re + im * im;
            }

            let mirror_end = nfft.div_ceil(2);
            for k in 1..mirror_end {
                out_power[nfft - k] = out_power[k];
            }
        }
    }

    Ok(())
}

/// Scratch requirement for [`compute_segment_power`].
#[must_use]
pub fn segment_power_scratch_req<F: Float>(plan: SegmentPlan<'_, F>) -> StackReq {
    StackReq::new::<Complex<F>>(plan.rfft.spectrum_len())
        .and(StackReq::new::<F>(plan.nfft()))
        .and(plan.rfft.forward_scratch_req())
}

fn validate_welch_opts_only(opts: WelchOptions) -> Result<(usize, usize, usize), SpectralError> {
    if opts.segment_len == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "segment_len must be at least 1".into(),
        });
    }

    if opts.overlap >= opts.segment_len {
        return Err(SpectralError::InvalidParameter {
            message: "overlap must be strictly less than segment_len".into(),
        });
    }

    let nfft = opts.effective_nfft();
    if nfft < opts.segment_len {
        return Err(SpectralError::InvalidParameter {
            message: "nfft must be greater than or equal to segment_len".into(),
        });
    }

    let step = opts.segment_len - opts.overlap;
    Ok((opts.segment_len, nfft, step))
}

fn validate_welch_input<F: Float>(
    len: usize,
    sample_rate_hz: F,
    opts: WelchOptions,
) -> Result<(usize, usize, usize, usize), SpectralError> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= F::ZERO {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be positive and finite".into(),
        });
    }

    let (n_seg, nfft, step) = validate_welch_opts_only(opts)?;
    if n_seg > len {
        return Err(SpectralError::InvalidParameter {
            message: "segment_len must satisfy 1 <= segment_len <= samples.len()".into(),
        });
    }

    let n_segments = (len - opts.overlap) / step;
    Ok((n_seg, nfft, step, n_segments))
}

/// Reusable Welch / cross-spectral estimation plan precomputing window coefficients and
/// the underlying real-to-complex FFT plan once for repeated channel evaluations.
#[derive(Clone, Debug)]
pub struct WelchPlan<F: Float> {
    opts: WelchOptions,
    nfft: usize,
    step: usize,
    window: WindowCoefficients<F>,
    rfft: RfftPlan<F>,
}

impl<F: Float> WelchPlan<F> {
    /// Construct a reusable Welch spectral plan for `opts`.
    ///
    /// # Errors
    ///
    /// Rejects invalid segment length, overlap, zero-padded `nfft`, or window parameters.
    pub fn new(opts: WelchOptions) -> Result<Self, SpectralError> {
        let (n_seg, nfft, step) = validate_welch_opts_only(opts)?;
        let window =
            WindowCoefficients::<F>::generate(opts.window, n_seg, WindowSymmetry::Periodic)?;
        let rfft = RfftPlan::<F>::new(nfft)?;

        Ok(Self {
            opts,
            nfft,
            step,
            window,
            rfft,
        })
    }

    /// Borrow the Welch configuration.
    #[must_use]
    #[inline]
    pub fn options(&self) -> WelchOptions {
        self.opts
    }

    /// Effective FFT length (`nfft`).
    #[must_use]
    #[inline]
    pub fn nfft(&self) -> usize {
        self.nfft
    }

    /// Number of output spectral bins.
    #[must_use]
    #[inline]
    pub fn bins(&self) -> usize {
        self.segment_plan().bins()
    }

    /// Borrow the precomputed window coefficients.
    #[must_use]
    #[inline]
    pub fn window(&self) -> &WindowCoefficients<F> {
        &self.window
    }

    /// Borrow the underlying real-to-complex segment plan.
    #[must_use]
    #[inline]
    pub fn segment_plan(&self) -> SegmentPlan<'_, F> {
        SegmentPlan::new(&self.rfft, self.opts.sides)
    }

    /// Scratch requirement for [`Self::welch_into_with_stack`].
    #[must_use]
    pub fn welch_scratch_req(&self) -> StackReq {
        let seg_plan = self.segment_plan();
        let bins = seg_plan.bins();

        StackReq::new::<f64>(bins)
            .and(StackReq::new::<f64>(bins))
            .and(segment_power_scratch_req(seg_plan))
    }

    /// Scratch requirement for [`Self::csd_into_with_stack`], [`Self::coherence_into_with_stack`],
    /// and [`Self::tfestimate_into_with_stack`].
    #[must_use]
    pub fn cross_scratch_req(&self) -> StackReq {
        let spec_len = self.rfft.spectrum_len();

        StackReq::new::<Complex<F>>(spec_len)
            .and(StackReq::new::<Complex<F>>(spec_len))
            .and(StackReq::new::<f64>(spec_len))
            .and(StackReq::new::<f64>(spec_len))
            .and(StackReq::new::<f64>(spec_len))
            .and(StackReq::new::<f64>(spec_len))
            .and(StackReq::new::<f64>(spec_len))
            .and(StackReq::new::<f64>(spec_len))
            .and(StackReq::new::<f64>(spec_len))
            .and(StackReq::new::<f64>(spec_len))
            .and(StackReq::new::<F>(self.nfft))
            .and(self.rfft.forward_scratch_req())
    }

    /// Compute Welch's PSD values directly into `out_values` (length [`Self::bins`]) using
    /// caller-owned scratch with zero heap allocations, returning the number of averaged segments.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or
    /// non-finite, or `samples.len() < self.options().segment_len`; [`SpectralError::LengthMismatch`]
    /// if `out_values.len() != self.bins()`; or [`SpectralError::Fft`] if `stack` is smaller than
    /// [`Self::welch_scratch_req`] (`FftError::ScratchTooSmall`) or an underlying FFT fails.
    pub fn welch_into_with_stack(
        &self,
        samples: &[F],
        sample_rate_hz: F,
        out_values: &mut [F],
        stack: &mut MemStack,
    ) -> Result<usize, SpectralError> {
        let (n_seg, _, _, n_segments) =
            validate_welch_input(samples.len(), sample_rate_hz, self.opts)?;

        let seg_plan = self.segment_plan();
        let bins = seg_plan.bins();

        if out_values.len() != bins {
            return Err(SpectralError::LengthMismatch {
                expected: bins,
                actual: out_values.len(),
            });
        }

        check_stack(stack, self.welch_scratch_req())?;

        let spec_len = self.rfft.spectrum_len();
        let (mut accum_sum, rest) = stack.make_with(bins, |_| 0.0_f64);
        let (mut accum_comp, rest) = rest.make_with(bins, |_| 0.0_f64);
        let (mut half_spec, rest) = rest.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
        let (mut windowed, rest) = rest.make_with(self.nfft, |_| F::ZERO);

        for s in 0..n_segments {
            let start = s * self.step;
            accumulate_segment_power_soa(
                &samples[start..start + n_seg],
                &self.window,
                self.opts.detrend,
                seg_plan,
                &mut windowed,
                &mut half_spec,
                rest,
                &mut accum_sum,
                &mut accum_comp,
            )?;
        }

        let fs = sample_rate_hz.to_f64();
        let norm = match self.opts.scaling {
            SpectrumScaling::Density => fs * self.window.power_sum(),
            SpectrumScaling::Power => self.window.sum() * self.window.sum(),
        };
        let inv_scale = 1.0 / (norm * (n_segments as f64));

        for (dst, (&sum, &comp)) in out_values
            .iter_mut()
            .zip(accum_sum.iter().zip(accum_comp.iter()))
        {
            *dst = F::from_f64((sum + comp) * inv_scale);
        }

        Ok(n_segments)
    }

    /// Compute Welch's PSD values directly into `out_values` reusing a growable [`FftWorkspace`]
    /// with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or
    /// non-finite, or `samples.len() < self.options().segment_len`; [`SpectralError::LengthMismatch`]
    /// if `out_values.len() != self.bins()`; or [`SpectralError::Fft`] if an underlying FFT fails.
    #[inline]
    pub fn welch_into_with(
        &self,
        samples: &[F],
        sample_rate_hz: F,
        out_values: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<usize, SpectralError> {
        let stack = workspace.stack_for(self.welch_scratch_req());
        self.welch_into_with_stack(samples, sample_rate_hz, out_values, stack)
    }

    /// Compute Welch's averaged modified periodogram for real-valued `samples`, reusing a growable
    /// [`FftWorkspace`] to avoid per-call scratch heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or
    /// non-finite, or `samples.len() < self.options().segment_len`, or [`SpectralError::Fft`] if
    /// an underlying FFT fails.
    pub fn welch_with(
        &self,
        samples: &[F],
        sample_rate_hz: F,
        workspace: &mut FftWorkspace,
    ) -> Result<PsdReport<F>, SpectralError> {
        let bins = self.bins();
        let mut values = vec![F::ZERO; bins];
        let n_segments = self.welch_into_with(samples, sample_rate_hz, &mut values, workspace)?;

        let fs = sample_rate_hz.to_f64();
        let freqs = build_psd_freqs(self.nfft, sample_rate_hz, self.opts.sides);
        let df = fs / (self.nfft as f64);
        let df_win = fs / (self.opts.segment_len as f64);

        Ok(PsdReport {
            freqs,
            values,
            df: F::from_f64(df),
            enbw_hz: F::from_f64(self.window.enbw() * df_win),
            segments: n_segments,
            nfft: self.nfft,
            scaling: self.opts.scaling,
            sides: self.opts.sides,
        })
    }

    /// Compute Welch's averaged modified periodogram for real-valued `samples`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or
    /// non-finite, or `samples.len() < self.options().segment_len`, or [`SpectralError::Fft`] if
    /// an underlying FFT fails.
    pub fn welch(&self, samples: &[F], sample_rate_hz: F) -> Result<PsdReport<F>, SpectralError> {
        let mut ws = FftWorkspace::new();
        self.welch_with(samples, sample_rate_hz, &mut ws)
    }

    /// Segment hop step in samples (`segment_len - overlap`).
    #[inline]
    pub(crate) fn step(&self) -> usize {
        self.step
    }

    /// Hermitian RFFT spectrum length (`nfft / 2 + 1`).
    #[inline]
    pub(crate) fn rfft_spectrum_len(&self) -> usize {
        self.rfft.spectrum_len()
    }

    /// Accumulate unscaled half-spectrum `P_xx`, `P_yy`, `Re(P_xy)`, `Im(P_xy)` in branchless
    /// SoA compensated `f64` buffers on `stack` with zero heap allocations and pass the summed
    /// slices to `finish`.
    ///
    /// Note: one-sided `2.0` interior-bin scaling is deliberately NOT applied per segment; callers
    /// that output scaled power/CSD apply it once in `finish`, while ratio estimators (`H1`, `H2`,
    /// `Hv`, coherence) omit it because the constant factor cancels algebraically.
    pub(crate) fn with_cross_accum_on_stack<R>(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
        stack: &mut MemStack,
        finish: impl FnOnce(&[f64], &[f64], &[f64], &[f64], usize) -> R,
    ) -> Result<R, SpectralError> {
        if x.len() != y.len() {
            return Err(SpectralError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            });
        }

        let (n_seg, _, _, n_segments) = validate_welch_input(x.len(), sample_rate_hz, self.opts)?;
        check_stack(stack, self.cross_scratch_req())?;

        let spec_len = self.rfft.spectrum_len();
        let (mut sx, rest) = stack.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
        let (mut sy, rest) = rest.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
        let (mut pxx_s, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pxx_c, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pyy_s, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pyy_c, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pxy_re_s, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pxy_re_c, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pxy_im_s, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pxy_im_c, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut windowed, rest) = rest.make_with(self.nfft, |_| F::ZERO);

        for s in 0..n_segments {
            let start = s * self.step;
            transform_real_segment_into(
                &x[start..start + n_seg],
                &self.window,
                self.opts.detrend,
                &self.rfft,
                &mut windowed,
                rest,
                &mut sx,
            )?;
            transform_real_segment_into(
                &y[start..start + n_seg],
                &self.window,
                self.opts.detrend,
                &self.rfft,
                &mut windowed,
                rest,
                &mut sy,
            )?;

            for k in 0..spec_len {
                let xr = sx[k].re.to_f64();
                let xi = sx[k].im.to_f64();
                let yr = sy[k].re.to_f64();
                let yi = sy[k].im.to_f64();

                knuth_two_sum(&mut pxx_s[k], &mut pxx_c[k], xr * xr + xi * xi);
                knuth_two_sum(&mut pyy_s[k], &mut pyy_c[k], yr * yr + yi * yi);

                // conj(X) * Y = (xr - i*xi)(yr + i*yi) = (xr*yr + xi*yi) + i*(xr*yi - xi*yr)
                knuth_two_sum(&mut pxy_re_s[k], &mut pxy_re_c[k], xr * yr + xi * yi);
                knuth_two_sum(&mut pxy_im_s[k], &mut pxy_im_c[k], xr * yi - xi * yr);
            }
        }

        for k in 0..spec_len {
            pxx_s[k] += pxx_c[k];
            pyy_s[k] += pyy_c[k];
            pxy_re_s[k] += pxy_re_c[k];
            pxy_im_s[k] += pxy_im_c[k];
        }

        Ok(finish(&pxx_s, &pyy_s, &pxy_re_s, &pxy_im_s, n_segments))
    }

    /// Estimate cross-spectral density `P_xy(f)` directly into `out_values` (length [`Self::bins`])
    /// using caller scratch with zero heap allocations, returning the number of segments averaged.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()` or
    /// `out_values.len() != self.bins()`; [`SpectralError::InvalidParameter`] if `sample_rate_hz`
    /// is non-positive or non-finite, or `x.len() < self.options().segment_len`; or
    /// [`SpectralError::Fft`] if `stack` is smaller than [`Self::cross_scratch_req`]
    /// (`FftError::ScratchTooSmall`) or an underlying FFT fails.
    pub fn csd_into_with_stack(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
        out_values: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<usize, SpectralError> {
        let bins = self.bins();
        if out_values.len() != bins {
            return Err(SpectralError::LengthMismatch {
                expected: bins,
                actual: out_values.len(),
            });
        }

        if x.len() != y.len() {
            return Err(SpectralError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            });
        }

        let (n_seg, _, _, n_segments) = validate_welch_input(x.len(), sample_rate_hz, self.opts)?;
        check_stack(stack, self.cross_scratch_req())?;

        let spec_len = self.rfft.spectrum_len();
        let (mut sx, rest) = stack.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
        let (mut sy, rest) = rest.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
        let (mut pxy_re_s, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pxy_re_c, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pxy_im_s, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pxy_im_c, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut windowed, rest) = rest.make_with(self.nfft, |_| F::ZERO);

        for s in 0..n_segments {
            let start = s * self.step;
            transform_real_segment_into(
                &x[start..start + n_seg],
                &self.window,
                self.opts.detrend,
                &self.rfft,
                &mut windowed,
                rest,
                &mut sx,
            )?;
            transform_real_segment_into(
                &y[start..start + n_seg],
                &self.window,
                self.opts.detrend,
                &self.rfft,
                &mut windowed,
                rest,
                &mut sy,
            )?;

            for k in 0..spec_len {
                let xr = sx[k].re.to_f64();
                let xi = sx[k].im.to_f64();
                let yr = sy[k].re.to_f64();
                let yi = sy[k].im.to_f64();

                knuth_two_sum(&mut pxy_re_s[k], &mut pxy_re_c[k], xr * yr + xi * yi);
                knuth_two_sum(&mut pxy_im_s[k], &mut pxy_im_c[k], xr * yi - xi * yr);
            }
        }

        let one_sided = self.opts.sides == SpectrumSides::OneSided;
        let even = self.nfft.is_multiple_of(2);
        let fs = sample_rate_hz.to_f64();
        let norm = match self.opts.scaling {
            SpectrumScaling::Density => fs * self.window.power_sum(),
            SpectrumScaling::Power => self.window.sum() * self.window.sum(),
        };
        let inv_scale = 1.0 / (norm * (n_segments as f64));
        let interior_scale = if one_sided {
            2.0 * inv_scale
        } else {
            inv_scale
        };
        let interior_end = if one_sided && even && spec_len > 1 {
            spec_len - 1
        } else {
            spec_len
        };

        out_values[0] = Complex::new(
            F::from_f64((pxy_re_s[0] + pxy_re_c[0]) * inv_scale),
            F::from_f64((pxy_im_s[0] + pxy_im_c[0]) * inv_scale),
        );

        for k in 1..interior_end {
            out_values[k] = Complex::new(
                F::from_f64((pxy_re_s[k] + pxy_re_c[k]) * interior_scale),
                F::from_f64((pxy_im_s[k] + pxy_im_c[k]) * interior_scale),
            );
        }

        if interior_end < spec_len {
            out_values[interior_end] = Complex::new(
                F::from_f64((pxy_re_s[interior_end] + pxy_re_c[interior_end]) * inv_scale),
                F::from_f64((pxy_im_s[interior_end] + pxy_im_c[interior_end]) * inv_scale),
            );
        }

        if !one_sided {
            let mirror_end = self.nfft.div_ceil(2);
            for k in 1..mirror_end {
                let v = out_values[k];
                out_values[self.nfft - k] = Complex::new(v.re, -v.im);
            }
        }

        Ok(n_segments)
    }

    /// Estimate cross-spectral density `P_xy(f)` directly into `out_values` reusing [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()` or
    /// `out_values.len() != self.bins()`; [`SpectralError::InvalidParameter`] if `sample_rate_hz`
    /// is non-positive or non-finite, or `x.len() < self.options().segment_len`; or
    /// [`SpectralError::Fft`] if an underlying FFT fails.
    #[inline]
    pub fn csd_into_with(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
        out_values: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<usize, SpectralError> {
        let stack = workspace.stack_for(self.cross_scratch_req());
        self.csd_into_with_stack(x, y, sample_rate_hz, out_values, stack)
    }

    /// Estimate cross-spectral density `P_xy(f) = E[conj(X(f)) * Y(f)]`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()`,
    /// [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite, or
    /// `x.len() < self.options().segment_len`, or [`SpectralError::Fft`] if an underlying FFT
    /// fails.
    pub fn csd(&self, x: &[F], y: &[F], sample_rate_hz: F) -> Result<CsdReport<F>, SpectralError> {
        let mut values = vec![Complex::new(F::ZERO, F::ZERO); self.bins()];
        let mut mem = MemBuffer::new(self.cross_scratch_req());
        let n_segments =
            self.csd_into_with_stack(x, y, sample_rate_hz, &mut values, MemStack::new(&mut mem))?;

        let fs = sample_rate_hz.to_f64();
        let freqs = build_psd_freqs(self.nfft, sample_rate_hz, self.opts.sides);
        let df = fs / (self.nfft as f64);
        let df_win = fs / (self.opts.segment_len as f64);

        Ok(CsdReport {
            freqs,
            values,
            df: F::from_f64(df),
            enbw_hz: F::from_f64(self.window.enbw() * df_win),
            segments: n_segments,
        })
    }

    /// Estimate magnitude-squared coherence `C_xy(f)` directly into `out_values` (length
    /// [`Self::bins`]) using caller scratch with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()` or
    /// `out_values.len() != self.bins()`; [`SpectralError::InvalidParameter`] if `sample_rate_hz`
    /// is non-positive or non-finite, or `x.len() < self.options().segment_len`; or
    /// [`SpectralError::Fft`] if `stack` is smaller than [`Self::cross_scratch_req`]
    /// (`FftError::ScratchTooSmall`) or an underlying FFT fails.
    pub fn coherence_into_with_stack(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
        out_values: &mut [F],
        stack: &mut MemStack,
    ) -> Result<usize, SpectralError> {
        let bins = self.bins();
        if out_values.len() != bins {
            return Err(SpectralError::LengthMismatch {
                expected: bins,
                actual: out_values.len(),
            });
        }

        let spec_len = self.rfft.spectrum_len();
        let one_sided = self.opts.sides == SpectrumSides::OneSided;

        self.with_cross_accum_on_stack(
            x,
            y,
            sample_rate_hz,
            stack,
            |pxx, pyy, re, im, n_segments| {
                for k in 0..spec_len {
                    let xx = pxx[k];
                    let yy = pyy[k];
                    let r = re[k];
                    let i = im[k];
                    let denom = xx * yy;

                    out_values[k] = if denom > 0.0 {
                        F::from_f64(((r * r + i * i) / denom).clamp(0.0, 1.0))
                    } else {
                        F::ZERO
                    };
                }

                if !one_sided {
                    let mirror_end = self.nfft.div_ceil(2);
                    for k in 1..mirror_end {
                        out_values[self.nfft - k] = out_values[k];
                    }
                }

                n_segments
            },
        )
    }

    /// Estimate magnitude-squared coherence directly into `out_values` reusing [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()` or
    /// `out_values.len() != self.bins()`; [`SpectralError::InvalidParameter`] if `sample_rate_hz`
    /// is non-positive or non-finite, or `x.len() < self.options().segment_len`; or
    /// [`SpectralError::Fft`] if an underlying FFT fails.
    #[inline]
    pub fn coherence_into_with(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
        out_values: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<usize, SpectralError> {
        let stack = workspace.stack_for(self.cross_scratch_req());
        self.coherence_into_with_stack(x, y, sample_rate_hz, out_values, stack)
    }

    /// Estimate magnitude-squared coherence `C_xy(f) = |P_xy(f)|^2 / (P_xx(f) * P_yy(f))` in `[0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()`,
    /// [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite, or
    /// `x.len() < self.options().segment_len`, or [`SpectralError::Fft`] if an underlying FFT
    /// fails.
    pub fn coherence(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
    ) -> Result<CoherenceReport<F>, SpectralError> {
        let mut values = vec![F::ZERO; self.bins()];
        let mut mem = MemBuffer::new(self.cross_scratch_req());
        let n_segments = self.coherence_into_with_stack(
            x,
            y,
            sample_rate_hz,
            &mut values,
            MemStack::new(&mut mem),
        )?;

        let freqs = build_psd_freqs(self.nfft, sample_rate_hz, self.opts.sides);
        let df = sample_rate_hz.to_f64() / (self.nfft as f64);

        Ok(CoherenceReport {
            freqs,
            values,
            df: F::from_f64(df),
            segments: n_segments,
        })
    }

    /// Estimate empirical transfer function `H(f) = P_xy(f) / P_xx(f)` and coherence directly
    /// into caller-owned slices with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()`,
    /// `out_response.len() != self.bins()`, or `out_coherence.len() != self.bins()`;
    /// [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite, or
    /// `x.len() < self.options().segment_len`; or [`SpectralError::Fft`] if `stack` is smaller
    /// than [`Self::cross_scratch_req`] (`FftError::ScratchTooSmall`) or an underlying FFT fails.
    pub fn tfestimate_into_with_stack(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
        out_response: &mut [Complex<F>],
        out_coherence: &mut [F],
        stack: &mut MemStack,
    ) -> Result<usize, SpectralError> {
        let bins = self.bins();
        if out_response.len() != bins {
            return Err(SpectralError::LengthMismatch {
                expected: bins,
                actual: out_response.len(),
            });
        }

        if out_coherence.len() != bins {
            return Err(SpectralError::LengthMismatch {
                expected: bins,
                actual: out_coherence.len(),
            });
        }

        let spec_len = self.rfft.spectrum_len();
        let one_sided = self.opts.sides == SpectrumSides::OneSided;

        self.with_cross_accum_on_stack(
            x,
            y,
            sample_rate_hz,
            stack,
            |pxx, pyy, re, im, n_segments| {
                for k in 0..spec_len {
                    let xx = pxx[k];
                    let yy = pyy[k];
                    let r = re[k];
                    let i = im[k];

                    out_response[k] = if xx > 0.0 {
                        Complex::new(F::from_f64(r / xx), F::from_f64(i / xx))
                    } else {
                        Complex::new(F::ZERO, F::ZERO)
                    };

                    let denom = xx * yy;
                    out_coherence[k] = if denom > 0.0 {
                        F::from_f64(((r * r + i * i) / denom).clamp(0.0, 1.0))
                    } else {
                        F::ZERO
                    };
                }

                if !one_sided {
                    let mirror_end = self.nfft.div_ceil(2);
                    for k in 1..mirror_end {
                        let h = out_response[k];
                        out_response[self.nfft - k] = Complex::new(h.re, -h.im);
                        out_coherence[self.nfft - k] = out_coherence[k];
                    }
                }

                n_segments
            },
        )
    }

    /// Estimate empirical transfer function and coherence directly into caller slices reusing
    /// [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()`,
    /// `out_response.len() != self.bins()`, or `out_coherence.len() != self.bins()`;
    /// [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite, or
    /// `x.len() < self.options().segment_len`; or [`SpectralError::Fft`] if an underlying FFT
    /// fails.
    #[inline]
    pub fn tfestimate_into_with(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
        out_response: &mut [Complex<F>],
        out_coherence: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<usize, SpectralError> {
        let stack = workspace.stack_for(self.cross_scratch_req());
        self.tfestimate_into_with_stack(x, y, sample_rate_hz, out_response, out_coherence, stack)
    }

    /// Estimate empirical transfer function `H(f) = P_xy(f) / P_xx(f)` together with
    /// companion magnitude-squared coherence `C_xy(f)`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()`,
    /// [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite, or
    /// `x.len() < self.options().segment_len`, or [`SpectralError::Fft`] if an underlying FFT
    /// fails.
    pub fn tfestimate(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
    ) -> Result<TransferFunctionReport<F>, SpectralError> {
        let bins = self.bins();
        let mut response = vec![Complex::new(F::ZERO, F::ZERO); bins];
        let mut coh = vec![F::ZERO; bins];
        let mut mem = MemBuffer::new(self.cross_scratch_req());
        let n_segments = self.tfestimate_into_with_stack(
            x,
            y,
            sample_rate_hz,
            &mut response,
            &mut coh,
            MemStack::new(&mut mem),
        )?;

        let freqs = build_psd_freqs(self.nfft, sample_rate_hz, self.opts.sides);
        let df = sample_rate_hz.to_f64() / (self.nfft as f64);

        Ok(TransferFunctionReport {
            freqs,
            response,
            coherence: coh,
            df: F::from_f64(df),
            segments: n_segments,
        })
    }
}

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
