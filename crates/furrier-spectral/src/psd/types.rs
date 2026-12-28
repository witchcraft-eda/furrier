//! Configuration types, reports, band-power integration, and log-band spectral slope helpers.

use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};

use crate::SpectralError;
use crate::window::Window;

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

/// Configuration for [`crate::psd::WelchPlan`], [`crate::psd::welch`],
/// [`crate::psd::welch_complex`], [`crate::psd::csd`], [`crate::psd::coherence`], and
/// [`crate::psd::tfestimate`].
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

/// Result of [`crate::psd::periodogram`], [`crate::psd::welch`],
/// [`crate::psd::periodogram_complex`], or [`crate::psd::welch_complex`].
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

/// Result of [`crate::psd::csd`] cross-spectral density estimation (`P_xy = E[X* Y]`).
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

/// Result of [`crate::psd::coherence`] magnitude-squared coherence estimation
/// (`|P_xy|^2 / (P_xx P_yy)`).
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

/// Result of [`crate::psd::tfestimate`] empirical transfer function estimation
/// (`H(f) = P_xy / P_xx`).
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
