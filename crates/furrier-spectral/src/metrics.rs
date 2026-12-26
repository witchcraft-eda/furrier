//! IEEE-1241 RF / ADC spectral tone metrics (`SNR`, `THD`, `SINAD`, `SFDR`, `ENOB`),
//! sub-bin peak frequency/amplitude interpolation, and pure-phasor harmonic / IP3 distortion helpers.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::{Complex, Complex64};
use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};
use dyn_stack::{MemBuffer, MemStack};
use furrier_core::RfftPlan;

use crate::SpectralError;
use crate::psd::{Detrend, PsdReport, SpectrumScaling, segment_detrend_params};
use crate::window::{Window, WindowCoefficients, WindowSymmetry};

/// Amplitude scale used by [`refine_peak_parabolic`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PeakScale {
    /// Fit a parabola directly to linear magnitudes `|X[k]|`.
    Linear,
    /// Fit a parabola to log-magnitudes `ln(|X[k]|)` (Gaussian log-magnitude model, ideal
    /// for Hann and Blackman–Harris windows).
    #[default]
    Log,
}

/// Sub-bin refined spectral peak location and magnitude.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PeakEstimate<F> {
    /// Refined fractional bin index (`peak_bin + delta`).
    pub bin: F,
    /// Sub-bin offset relative to `peak_bin` (typically in `[-0.5, 0.5]`).
    pub delta: F,
    /// Estimated interpolated peak magnitude.
    pub magnitude: F,
}

/// Refine a discrete magnitude peak at `peak_bin` via 3-point parabolic interpolation.
///
/// If the three points do not form a concave local maximum (`alpha - 2*beta + gamma >= -1e-30`),
/// returns a zero shift (`delta = 0`, `magnitude = magnitudes[peak_bin]`) rather than jumping
/// away from the peak.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `peak_bin == 0` or
/// `peak_bin + 1 >= magnitudes.len()`, or if `scale == PeakScale::Log` and any neighbor is `<= 0`.
pub fn refine_peak_parabolic<F: Float>(
    magnitudes: &[F],
    peak_bin: usize,
    scale: PeakScale,
) -> Result<PeakEstimate<F>, SpectralError> {
    if peak_bin == 0 || peak_bin + 1 >= magnitudes.len() {
        return Err(SpectralError::InvalidParameter {
            message: "peak_bin must be strictly interior (0 < peak_bin < len - 1)".into(),
        });
    }

    let m_prev = magnitudes[peak_bin - 1].to_f64();
    let m_curr = magnitudes[peak_bin].to_f64();
    let m_next = magnitudes[peak_bin + 1].to_f64();

    let (alpha, beta, gamma) = match scale {
        PeakScale::Log => {
            if m_prev <= 0.0 || m_curr <= 0.0 || m_next <= 0.0 {
                return Err(SpectralError::InvalidParameter {
                    message:
                        "log-scale parabolic peak refinement requires strictly positive magnitudes"
                            .into(),
                });
            }

            (m_prev.ln(), m_curr.ln(), m_next.ln())
        }
        PeakScale::Linear => (m_prev, m_curr, m_next),
    };

    let denom = alpha - 2.0 * beta + gamma;

    // Concave downward peak requires denom < 0; flat or convex triples return delta = 0.
    let (delta, peak_val) = if denom >= -1e-30 {
        (0.0, beta)
    } else {
        let d = (0.5 * (alpha - gamma) / denom).clamp(-0.5, 0.5);
        (d, beta - 0.25 * (alpha - gamma) * d)
    };

    let mag = match scale {
        PeakScale::Log => peak_val.exp(),
        PeakScale::Linear => peak_val,
    };

    Ok(PeakEstimate {
        bin: F::from_f64((peak_bin as f64) + delta),
        delta: F::from_f64(delta),
        magnitude: F::from_f64(mag),
    })
}

/// Refine a complex FFT spectral peak at `peak_bin` using Jacobsen's (2007) 3-bin complex estimator:
/// `delta = -Re((X[k+1] - X[k-1]) / (2 X[k] - X[k-1] - X[k+1]))`.
///
/// Unbiased for rectangular (unwindowed) DFT spectra; for Hann or Blackman–Harris windowed
/// spectra, prefer [`refine_peak_parabolic`] with [`PeakScale::Log`].
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `peak_bin == 0` or `peak_bin + 1 >= spectrum.len()`.
pub fn refine_peak_jacobsen<F: Float>(
    spectrum: &[Complex<F>],
    peak_bin: usize,
) -> Result<PeakEstimate<F>, SpectralError> {
    if peak_bin == 0 || peak_bin + 1 >= spectrum.len() {
        return Err(SpectralError::InvalidParameter {
            message: "peak_bin must be strictly interior (0 < peak_bin < len - 1)".into(),
        });
    }

    let xm = spectrum[peak_bin - 1];
    let x0 = spectrum[peak_bin];
    let xp = spectrum[peak_bin + 1];

    let num_re = xp.re.to_f64() - xm.re.to_f64();
    let num_im = xp.im.to_f64() - xm.im.to_f64();
    let den_re = 2.0 * x0.re.to_f64() - xm.re.to_f64() - xp.re.to_f64();
    let den_im = 2.0 * x0.im.to_f64() - xm.im.to_f64() - xp.im.to_f64();
    let den_sq = den_re * den_re + den_im * den_im;

    let delta = if den_sq <= 1e-30 {
        0.0
    } else {
        (-((num_re * den_re + num_im * den_im) / den_sq)).clamp(-0.5, 0.5)
    };

    // Dirichlet sinc amplitude correction for rectangular/unwindowed peak, falling back to |X[k]|.
    let mag0 = (x0.re.to_f64().powi(2) + x0.im.to_f64().powi(2)).sqrt();
    let mag = if delta.abs() > 1e-9 {
        let pi_d = core::f64::consts::PI * delta;
        mag0 * (pi_d / pi_d.sin()).abs()
    } else {
        mag0
    };

    Ok(PeakEstimate {
        bin: F::from_f64((peak_bin as f64) + delta),
        delta: F::from_f64(delta),
        magnitude: F::from_f64(mag),
    })
}

/// Configuration for IEEE-1241 single-tone RF / ADC spectral analysis ([`analyze_tone_spectrum`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ToneMetricsOptions {
    /// Analysis window (defaults to [`Window::BlackmanHarris4`], -92 dB sidelobes).
    pub window: Window,
    /// Detrending prior to windowing (defaults to [`Detrend::Constant`]).
    pub detrend: Detrend,
    /// Highest harmonic order `H >= 2` to integrate into THD (defaults to `5`, i.e., `2..=5`).
    pub num_harmonics: usize,
    /// Half-width in bins around the fundamental peak integrated as signal power (defaults to `4`).
    pub fundamental_guard_bins: usize,
    /// Half-width in bins around each harmonic peak integrated as distortion power (defaults to `2`).
    pub harmonic_guard_bins: usize,
    /// Number of bins starting at DC (`0..=dc_guard_bins`) excluded from signal/noise/spur searches.
    pub dc_guard_bins: usize,
    /// Optional full-scale peak-to-peak amplitude (e.g., ADC reference `V_ref` in Volts).
    /// When `Some(vpp)`, populates `fundamental_dbfs`, `harmonics_dbfs`, `worst_spur_dbfs`,
    /// and `spectrum_dbfs` relative to a full-scale sine wave of amplitude `vpp / 2`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub full_scale_pp: Option<f64>,
    /// Optional analysis frequency band `(f_lo_hz, f_hi_hz)` restricting fundamental search,
    /// noise integration, and spur detection (e.g., `(0.0, fs / (2 * OSR))` for oversampled
    /// Delta-Sigma ADCs). Defaults to `None` (entire Nyquist band).
    #[cfg_attr(feature = "serde", serde(default))]
    pub freq_band: Option<(f64, f64)>,
    /// Optional fixed integer fundamental bin index, bypassing automatic peak search.
    #[cfg_attr(feature = "serde", serde(default))]
    pub fundamental_bin: Option<usize>,
    /// When `true`, scales integrated noise power by `total_band_bins / noise_bin_count` per
    /// IEEE-1241 to compensate for noise power lying inside excluded DC/fundamental/harmonic
    /// guard bands (defaults to `false`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub compensate_excluded_noise_bins: bool,
}

impl Default for ToneMetricsOptions {
    fn default() -> Self {
        Self {
            window: Window::BlackmanHarris4,
            detrend: Detrend::Constant,
            num_harmonics: 5,
            fundamental_guard_bins: 4,
            harmonic_guard_bins: 2,
            dc_guard_bins: 4,
            full_scale_pp: None,
            freq_band: None,
            fundamental_bin: None,
            compensate_excluded_noise_bins: false,
        }
    }
}

impl ToneMetricsOptions {
    /// Preset for coherent single-tone sampling (rectangular window, zero guard lobes,
    /// DC bin 0 excluded).
    #[must_use]
    pub fn coherent() -> Self {
        Self {
            window: Window::Rectangular,
            detrend: Detrend::Constant,
            num_harmonics: 5,
            fundamental_guard_bins: 0,
            harmonic_guard_bins: 0,
            dc_guard_bins: 0,
            full_scale_pp: None,
            freq_band: None,
            fundamental_bin: None,
            compensate_excluded_noise_bins: false,
        }
    }

    /// Set the analysis window.
    #[must_use]
    #[inline]
    pub const fn with_window(mut self, window: Window) -> Self {
        self.window = window;
        self
    }

    /// Set the detrending mode applied prior to windowing.
    #[must_use]
    #[inline]
    pub const fn with_detrend(mut self, detrend: Detrend) -> Self {
        self.detrend = detrend;
        self
    }

    /// Set the highest harmonic order (`2..=num_harmonics`, or `0`/`1` to disable harmonic tracking).
    #[must_use]
    #[inline]
    pub const fn with_num_harmonics(mut self, num_harmonics: usize) -> Self {
        self.num_harmonics = num_harmonics;
        self
    }

    /// Set half-width in bins around the fundamental peak integrated as signal power.
    #[must_use]
    #[inline]
    pub const fn with_fundamental_guard_bins(mut self, bins: usize) -> Self {
        self.fundamental_guard_bins = bins;
        self
    }

    /// Set half-width in bins around each harmonic peak integrated as distortion power.
    #[must_use]
    #[inline]
    pub const fn with_harmonic_guard_bins(mut self, bins: usize) -> Self {
        self.harmonic_guard_bins = bins;
        self
    }

    /// Set the number of DC bins (`0..=dc_guard_bins`) excluded from signal/noise/spur searches.
    #[must_use]
    #[inline]
    pub const fn with_dc_guard_bins(mut self, bins: usize) -> Self {
        self.dc_guard_bins = bins;
        self
    }

    /// Set peak-to-peak full-scale amplitude to populate `dBFS` metrics.
    #[must_use]
    #[inline]
    pub const fn with_full_scale_pp(mut self, full_scale_pp: f64) -> Self {
        self.full_scale_pp = Some(full_scale_pp);
        self
    }

    /// Restrict fundamental search, noise integration, and spur detection to `[f_lo_hz, f_hi_hz]`.
    #[must_use]
    #[inline]
    pub const fn with_freq_band(mut self, f_lo_hz: f64, f_hi_hz: f64) -> Self {
        self.freq_band = Some((f_lo_hz, f_hi_hz));
        self
    }

    /// Force a known integer fundamental FFT bin instead of searching for the peak.
    #[must_use]
    #[inline]
    pub const fn with_fundamental_bin(mut self, bin: usize) -> Self {
        self.fundamental_bin = Some(bin);
        self
    }

    /// Enable or disable IEEE-1241 noise-bin exclusion compensation.
    #[must_use]
    #[inline]
    pub const fn with_compensate_excluded_noise_bins(mut self, enable: bool) -> Self {
        self.compensate_excluded_noise_bins = enable;
        self
    }
}

/// IEEE-1241 RF / ADC single-tone spectral performance metrics.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ToneMetrics<F> {
    /// Integer FFT bin of the fundamental peak.
    pub fundamental_bin: usize,
    /// Sub-bin refined fundamental bin index (log-parabolic interpolation).
    pub fundamental_bin_refined: F,
    /// Estimated fundamental tone frequency in Hz.
    pub fundamental_hz: F,
    /// Integrated fundamental power (`unit^2`, matching mean-square `A^2 / 2` for a sine wave).
    pub fundamental_power: F,
    /// Signal-to-Noise Ratio in dB (excluding DC, fundamental, and tracked harmonics).
    pub snr_db: F,
    /// Total Harmonic Distortion in dB (`10 log10(P_harmonics / P_fundamental)`).
    pub thd_db: F,
    /// Signal-to-Noise-and-Distortion ratio in dB (`10 log10(P_fundamental / (P_noise + P_harmonics))`).
    pub sinad_db: F,
    /// Spurious-Free Dynamic Range in dB relative to the fundamental (`dBc`).
    pub sfdr_db: F,
    /// Effective Number of Bits: `(SINAD_dB - 1.7609) / 6.0206`.
    pub enob: F,
    /// Individual harmonic powers in dBc (`harmonics_dbc[0]` is 2nd harmonic, etc.).
    pub harmonics_dbc: Vec<F>,
    /// Folded Nyquist FFT bin of each tracked harmonic (`2..=num_harmonics`).
    pub harmonic_bins: Vec<usize>,
    /// `true` when harmonic `h` aliased into the DC or fundamental guard band so its power
    /// could not be separated from DC/fundamental.
    pub harmonic_collided: Vec<bool>,
    /// FFT bin index of the largest non-DC, non-fundamental spur inside the analysis band.
    pub worst_spur_bin: usize,
    /// Frequency in Hz of the largest non-DC, non-fundamental spur.
    pub worst_spur_hz: F,
    /// One-sided frequency grid in Hz (`0..=n/2`).
    pub freqs: Vec<F>,
    /// One-sided Parseval-normalized bin power (`unit^2`).
    pub power_spectrum: Vec<F>,
    /// Integrated fundamental level in dBFS (populated when `opts.full_scale_pp` is `Some`).
    pub fundamental_dbfs: Option<F>,
    /// Individual harmonic levels in dBFS (populated when `opts.full_scale_pp` is `Some`).
    pub harmonics_dbfs: Vec<F>,
    /// Worst spur peak level in dBFS (populated when `opts.full_scale_pp` is `Some`).
    pub worst_spur_dbfs: Option<F>,
    /// One-sided bin magnitude spectrum in dBFS (populated when `opts.full_scale_pp` is `Some`).
    pub spectrum_dbfs: Vec<F>,
}

impl<F: Float> ToneMetrics<F> {
    /// Estimate the out-of-band or in-band spectral noise slope in `dB / decade`
    /// over `[f_lo, f_hi]` (Hz), automatically excluding [`Self::fundamental_bin`].
    #[must_use]
    pub fn noise_slope_db_per_decade(&self, f_lo: F, f_hi: F) -> Option<F> {
        crate::psd::log_band_slope_db_per_decade(
            &self.freqs,
            &self.power_spectrum,
            f_lo,
            f_hi,
            &[self.fundamental_bin],
        )
    }
}

/// Fold an arbitrary non-negative real frequency bin `bin` into the first Nyquist zone `[0, n/2]`.
#[inline]
fn fold_nyquist_bin(bin: f64, n: usize) -> usize {
    let nf = n as f64;
    let rem = bin.rem_euclid(nf);
    let folded = if rem > 0.5 * nf { nf - rem } else { rem };
    (folded.round() as usize).min(n / 2)
}

/// Analyze a real single-tone waveform for IEEE-1241 RF / ADC metrics
/// (`SNR`, `THD`, `SINAD`, `SFDR`, `ENOB`, harmonic levels in `dBc` / `dBFS`, and worst spur).
///
/// Harmonics above Nyquist (`fs / 2`) are automatically alias-folded into `[0, fs / 2]`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz <= 0` or non-finite,
/// if `full_scale_pp` or `freq_band` is invalid, if `samples` is too short to locate a
/// fundamental bin outside the DC guard band, or if the signal has zero non-DC energy.
pub fn analyze_tone_spectrum<F: Float>(
    samples: &[F],
    sample_rate_hz: F,
    opts: ToneMetricsOptions,
) -> Result<ToneMetrics<F>, SpectralError> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= F::ZERO {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be positive and finite".into(),
        });
    }

    if let Some(fs_pp) = opts.full_scale_pp
        && (!fs_pp.is_finite() || fs_pp <= 0.0)
    {
        return Err(SpectralError::InvalidParameter {
            message: "full_scale_pp must be positive and finite".into(),
        });
    }

    if let Some((f_lo, f_hi)) = opts.freq_band
        && (!f_lo.is_finite() || !f_hi.is_finite() || f_lo < 0.0 || f_hi <= f_lo)
    {
        return Err(SpectralError::InvalidParameter {
            message: "freq_band must satisfy 0 <= f_lo < f_hi with finite bounds".into(),
        });
    }

    let n = samples.len();
    let spec_len = n / 2 + 1;

    if n < 8 || opts.dc_guard_bins + 2 >= spec_len {
        return Err(SpectralError::InvalidParameter {
            message: "samples too short for tone spectrum analysis with requested dc_guard_bins"
                .into(),
        });
    }

    let win = WindowCoefficients::<F>::generate(opts.window, n, WindowSymmetry::Periodic)?;
    let (mean, slope, center) = segment_detrend_params(samples, opts.detrend);
    let windowed: Vec<F> = samples
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let trend = mean + slope * ((i as f64) - center);
            F::from_f64(x.to_f64() - trend) * win.as_slice()[i]
        })
        .collect();

    let rfft = RfftPlan::<F>::new(n)?;
    let mut spec = vec![Complex::new(F::ZERO, F::ZERO); spec_len];
    let mut mem = MemBuffer::new(rfft.forward_scratch_req());
    rfft.forward_with_stack(&windowed, &mut spec, MemStack::new(&mut mem))?;

    let fs = sample_rate_hz.to_f64();
    let df = fs / (n as f64);
    let freqs: Vec<F> = (0..spec_len)
        .map(|k| F::from_f64((k as f64) * df))
        .collect();

    // One-sided power normalized by `N * sum(w^2)` so integrating a window mainlobe yields exact
    // mean-square tone power `A^2 / 2` (Parseval identity for windowed tones).
    let norm = (n as f64) * win.power_sum();
    let inv_norm = 1.0 / norm;
    let even = n.is_multiple_of(2);
    let mut power = Vec::with_capacity(spec_len);
    let mut raw_one_sided_power = Vec::with_capacity(spec_len);

    for (k, &z) in spec.iter().enumerate() {
        let re = z.re.to_f64();
        let im = z.im.to_f64();
        let m2 = re * re + im * im;
        let factor = if k == 0 || (even && k == spec_len - 1) {
            1.0
        } else {
            2.0
        };
        let raw_p = factor * m2;
        raw_one_sided_power.push(raw_p);
        power.push(raw_p * inv_norm);
    }

    // Resolve active analysis bin band `[band_lo, band_hi]`.
    let (band_lo, band_hi) = if let Some((f_lo, f_hi)) = opts.freq_band {
        let lo = ((f_lo / df).ceil().max(0.0) as usize).min(spec_len - 1);
        let hi = ((f_hi / df).floor().max(0.0) as usize).min(spec_len - 1);
        if hi <= lo {
            return Err(SpectralError::InvalidParameter {
                message: "freq_band contains fewer than 2 FFT bins".into(),
            });
        }

        (lo, hi)
    } else {
        (0usize, spec_len - 1)
    };

    // Locate fundamental bin inside `[max(dc_guard_bins + 1, band_lo), band_hi]`.
    let search_start = (opts.dc_guard_bins + 1).max(band_lo).min(band_hi);
    let fund_bin = if let Some(forced) = opts.fundamental_bin {
        if forced == 0 || forced >= spec_len {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "fundamental_bin ({forced}) must satisfy 1 <= fundamental_bin < {spec_len}"
                ),
            });
        }

        forced
    } else {
        let mut best_k = search_start;
        let mut best_p = -1.0_f64;

        for (k, &p) in power
            .iter()
            .enumerate()
            .take(band_hi + 1)
            .skip(search_start)
        {
            if p > best_p {
                best_p = p;
                best_k = k;
            }
        }

        best_k
    };

    let fund_peak = power[fund_bin];
    if fund_peak <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "input signal has zero AC energy in the analysis band".into(),
        });
    }

    // Sub-bin frequency refinement (log-parabolic when interior and strictly positive),
    // computing `sqrt` only on the 3 local bins instead of all `N/2 + 1` bins.
    let refined_bin = if opts.fundamental_bin.is_none() && fund_bin > 0 && fund_bin + 1 < spec_len {
        let bin_mag = |idx: usize| -> f64 {
            let z = spec[idx];
            let re = z.re.to_f64();
            let im = z.im.to_f64();
            (re * re + im * im).sqrt()
        };
        let m_prev = bin_mag(fund_bin - 1);
        let m_curr = bin_mag(fund_bin);
        let m_next = bin_mag(fund_bin + 1);

        if m_prev > 0.0 && m_curr > 0.0 && m_next > 0.0 {
            let triplet = [m_prev, m_curr, m_next];
            refine_peak_parabolic(&triplet, 1, PeakScale::Log)
                .map(|est| (fund_bin as f64) + (est.bin - 1.0))
                .unwrap_or(fund_bin as f64)
        } else {
            fund_bin as f64
        }
    } else {
        fund_bin as f64
    };

    // Classify every bin: 0 = noise, 1 = DC, 2 = fundamental, 3 = harmonic.
    let mut mask = vec![0u8; spec_len];
    for slot in mask.iter_mut().take((opts.dc_guard_bins + 1).min(spec_len)) {
        *slot = 1;
    }

    let f_lo = fund_bin.saturating_sub(opts.fundamental_guard_bins);
    let f_hi = (fund_bin + opts.fundamental_guard_bins).min(spec_len - 1);
    let mut fund_acc = Accumulator::<f64, Neumaier>::new();

    for k in f_lo..=f_hi {
        if mask[k] == 0 {
            mask[k] = 2;
            fund_acc.add(power[k]);
        }
    }

    let fund_power = fund_acc.total().max(1e-300);

    // Optional dBFS reference:
    // - `p_fs_integrated = 0.5 * (full_scale_pp / 2)^2` matches Parseval-normalized integrated power
    // - `p_fs_bin = 0.5 * (A_fs * sum(w))^2` matches raw single-sided peak bin power
    let dbfs_refs = opts.full_scale_pp.map(|vpp| {
        let a_fs = 0.5 * vpp;
        let p_fs_integrated = 0.5 * a_fs * a_fs;
        let p_fs_bin = 0.5 * (a_fs * win.sum()) * (a_fs * win.sum());
        (p_fs_integrated, p_fs_bin)
    });

    // Track harmonics 2..=opts.num_harmonics (with Nyquist alias folding).
    let mut harm_total_acc = Accumulator::<f64, Neumaier>::new();
    let mut harmonics_dbc = Vec::new();
    let mut harmonic_bins = Vec::new();
    let mut harmonic_collided = Vec::new();
    let mut harmonics_dbfs = Vec::new();

    if opts.num_harmonics >= 2 {
        for h in 2..=opts.num_harmonics {
            let h_bin = fold_nyquist_bin((h as f64) * refined_bin, n);
            harmonic_bins.push(h_bin);
            let collided = mask[h_bin] == 1 || mask[h_bin] == 2;
            harmonic_collided.push(collided);

            let h_lo = h_bin.saturating_sub(opts.harmonic_guard_bins);
            let h_hi = (h_bin + opts.harmonic_guard_bins).min(spec_len - 1);
            let mut h_acc = Accumulator::<f64, Neumaier>::new();

            if !collided {
                for k in h_lo..=h_hi {
                    if mask[k] == 0 {
                        mask[k] = 3;
                        h_acc.add(power[k]);
                    }
                }
            }

            let hp = h_acc.total();
            if h_bin >= band_lo && h_bin <= band_hi {
                harm_total_acc.add(hp);
            }

            let dbc = if hp > 0.0 {
                10.0 * (hp / fund_power).log10()
            } else {
                f64::NEG_INFINITY
            };
            harmonics_dbc.push(F::from_f64(dbc));

            if let Some((p_fs_int, _)) = dbfs_refs {
                let dbfs = if hp > 0.0 {
                    10.0 * (hp / p_fs_int).log10()
                } else {
                    f64::NEG_INFINITY
                };
                harmonics_dbfs.push(F::from_f64(dbfs));
            }
        }
    }

    let harm_power = harm_total_acc.total();

    // Integrate remaining noise bins and find largest spur inside `[band_lo, band_hi]`.
    let mut noise_acc = Accumulator::<f64, Neumaier>::new();
    let mut noise_bins = 0usize;
    let mut total_band_bins = 0usize;
    let mut max_spur = 0.0_f64;
    let mut worst_spur_bin = search_start;

    for k in band_lo..=band_hi {
        let p = power[k];
        if mask[k] != 1 {
            total_band_bins += 1;
        }
        if mask[k] == 0 {
            noise_acc.add(p);
            noise_bins += 1;
        }
        if mask[k] != 1 && mask[k] != 2 && p > max_spur {
            max_spur = p;
            worst_spur_bin = k;
        }
    }

    let raw_noise_power = noise_acc.total();
    let noise_power =
        if opts.compensate_excluded_noise_bins && noise_bins > 0 && total_band_bins > noise_bins {
            raw_noise_power * (total_band_bins as f64) / (noise_bins as f64)
        } else {
            raw_noise_power
        };

    let snr_db = if noise_power > 0.0 {
        10.0 * (fund_power / noise_power).log10()
    } else {
        f64::INFINITY
    };

    let thd_db = if harm_power > 0.0 {
        10.0 * (harm_power / fund_power).log10()
    } else {
        f64::NEG_INFINITY
    };

    let nd = noise_power + harm_power;
    let sinad_db = if nd > 0.0 {
        10.0 * (fund_power / nd).log10()
    } else {
        f64::INFINITY
    };

    let sfdr_db = if max_spur > 0.0 {
        10.0 * (fund_peak / max_spur).log10()
    } else {
        f64::INFINITY
    };

    let enob = (sinad_db - 1.760_912_590_556_812_4) / 6.020_599_913_279_624;

    let (fundamental_dbfs, worst_spur_dbfs, spectrum_dbfs) =
        if let Some((p_fs_int, p_fs_bin)) = dbfs_refs {
            let fund_dbfs = 10.0 * (fund_power / p_fs_int).max(1e-300).log10();

            let spur_dbfs = if max_spur > 0.0 {
                10.0 * (raw_one_sided_power[worst_spur_bin] / p_fs_bin)
                    .max(1e-300)
                    .log10()
            } else {
                f64::NEG_INFINITY
            };

            let spec_dbfs: Vec<F> = raw_one_sided_power
                .iter()
                .map(|&p_raw| {
                    if p_raw > 0.0 {
                        F::from_f64(10.0 * (p_raw / p_fs_bin).log10())
                    } else {
                        F::from_f64(f64::NEG_INFINITY)
                    }
                })
                .collect();

            (
                Some(F::from_f64(fund_dbfs)),
                Some(F::from_f64(spur_dbfs)),
                spec_dbfs,
            )
        } else {
            (None, None, Vec::new())
        };

    let power_spectrum: Vec<F> = power.into_iter().map(F::from_f64).collect();

    Ok(ToneMetrics {
        fundamental_bin: fund_bin,
        fundamental_bin_refined: F::from_f64(refined_bin),
        fundamental_hz: F::from_f64(refined_bin * df),
        fundamental_power: F::from_f64(fund_power),
        snr_db: F::from_f64(snr_db),
        thd_db: F::from_f64(thd_db),
        sinad_db: F::from_f64(sinad_db),
        sfdr_db: F::from_f64(sfdr_db),
        enob: F::from_f64(enob),
        harmonics_dbc,
        harmonic_bins,
        harmonic_collided,
        worst_spur_bin,
        worst_spur_hz: F::from_f64((worst_spur_bin as f64) * df),
        freqs,
        power_spectrum,
        fundamental_dbfs,
        harmonics_dbfs,
        worst_spur_dbfs,
        spectrum_dbfs,
    })
}

/// Harmonic distortion metrics computed directly from complex harmonic phasors (e.g., from
/// Harmonic Balance, PSS Filon integration, or coherent FFTs).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HarmonicDistortionReport {
    /// Fundamental phasor magnitude `|H_1|`.
    pub fundamental_mag: f64,
    /// Total Harmonic Distortion in dB: `10 log10(sum_{k>=2} |H_k|^2 / |H_1|^2)`.
    pub thd_db: f64,
    /// Second-harmonic distortion in dBc (`20 log10(|H_2| / |H_1|)`), if present.
    pub hd2_dbc: Option<f64>,
    /// Third-harmonic distortion in dBc (`20 log10(|H_3| / |H_1|)`), if present.
    pub hd3_dbc: Option<f64>,
    /// All harmonic levels `k >= 2` in dBc (`harmonics_dbc[0]` is H2).
    pub harmonics_dbc: Vec<f64>,
}

/// Compute harmonic distortion (`THD`, `HD2`, `HD3`, `harmonics_dbc`) from fundamental-first
/// harmonic phasors `harmonics = [H_1, H_2, H_3, ...]`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `harmonics` is empty or `|H_1| <= 0`.
pub fn harmonic_distortion_from_phasors(
    harmonics: &[Complex64],
) -> Result<HarmonicDistortionReport, SpectralError> {
    if harmonics.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "harmonic_distortion_from_phasors requires at least the fundamental H1".into(),
        });
    }

    let h1_sq = harmonics[0].re * harmonics[0].re + harmonics[0].im * harmonics[0].im;
    if !h1_sq.is_finite() || h1_sq <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "fundamental harmonic magnitude must be positive and finite".into(),
        });
    }

    let fundamental_mag = h1_sq.sqrt();
    let mut harm_sq = Accumulator::<f64, Neumaier>::new();
    let mut harmonics_dbc = Vec::with_capacity(harmonics.len().saturating_sub(1));

    for z in &harmonics[1..] {
        let m2 = z.re * z.re + z.im * z.im;
        harm_sq.add(m2);
        let dbc = if m2 > 0.0 {
            10.0 * (m2 / h1_sq).log10()
        } else {
            f64::NEG_INFINITY
        };
        harmonics_dbc.push(dbc);
    }

    let total_sq = harm_sq.total();
    let thd_db = if total_sq > 0.0 {
        10.0 * (total_sq / h1_sq).log10()
    } else {
        f64::NEG_INFINITY
    };

    Ok(HarmonicDistortionReport {
        fundamental_mag,
        thd_db,
        hd2_dbc: harmonics_dbc.first().copied(),
        hd3_dbc: harmonics_dbc.get(1).copied(),
        harmonics_dbc,
    })
}

/// Compute harmonic distortion from a DC-first Fourier series `[DC, H_1, H_2, ...]`
/// (such as the direct output of [`crate::FilonHarmonicPlan::eval`]).
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `series` has fewer than 2 entries
/// (`[DC, H_1]`) or if the fundamental magnitude `|H_1|` is non-positive or non-finite.
pub fn harmonic_distortion_from_series(
    series: &[Complex64],
) -> Result<HarmonicDistortionReport, SpectralError> {
    if series.len() < 2 {
        return Err(SpectralError::InvalidParameter {
            message: "harmonic_distortion_from_series requires at least [DC, H1]".into(),
        });
    }

    harmonic_distortion_from_phasors(&series[1..])
}

/// Two-tone third-order intermodulation (`IM3` / `IIP3` / `OIP3`) metrics in dBm / dBc.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TwoToneIp3Report {
    /// Per-tone input power in dBm.
    pub pin_dbm: f64,
    /// Mean per-tone output fundamental power `0.5 * (P_f1 + P_f2)` in dBm.
    pub pout_dbm: f64,
    /// Worst-case IM3 product power `max(P_{2f1-f2}, P_{2f2-f1})` in dBm.
    pub im3_dbm: f64,
    /// Worst-case IM3 suppression relative to output fundamental (`im3_dbm - pout_dbm`, dBc).
    pub im3_dbc: f64,
    /// Output third-order intercept point `OIP3 = P_out + (P_out - P_IM3) / 2` (dBm).
    pub oip3_dbm: f64,
    /// Input third-order intercept point `IIP3 = P_in + (P_out - P_IM3) / 2` (dBm).
    pub iip3_dbm: f64,
}

/// Compute standard two-tone third-order intercept metrics (`IM3`, `OIP3`, `IIP3`) from
/// fundamental powers `(p_fund1_dbm, p_fund2_dbm)`, lower/upper IM3 powers
/// `(p_im3_lo_dbm, p_im3_hi_dbm)`, and per-tone input drive power `pin_dbm`.
#[must_use]
pub fn two_tone_ip3(
    p_fund1_dbm: f64,
    p_fund2_dbm: f64,
    p_im3_lo_dbm: f64,
    p_im3_hi_dbm: f64,
    pin_dbm: f64,
) -> TwoToneIp3Report {
    let pout_dbm = f64::midpoint(p_fund1_dbm, p_fund2_dbm);
    let im3_dbm = p_im3_lo_dbm.max(p_im3_hi_dbm);
    let delta = pout_dbm - im3_dbm;

    TwoToneIp3Report {
        pin_dbm,
        pout_dbm,
        im3_dbm,
        im3_dbc: im3_dbm - pout_dbm,
        oip3_dbm: pout_dbm + 0.5 * delta,
        iip3_dbm: pin_dbm + 0.5 * delta,
    }
}

// ============================================================================
// Single-Sideband Phase Noise & Integrated RMS Jitter (IEEE / RF Oscillator)
// ============================================================================

/// Single-sideband (`SSB`) oscillator / PLL phase-noise profile extracted from a PSD.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PhaseNoiseReport<F> {
    /// Positive offset frequencies `df = f - f_carrier` in Hz.
    pub offset_hz: Vec<F>,
    /// Single-sideband phase noise `L(df)` in `dBc/Hz`.
    pub phase_noise_dbc_hz: Vec<F>,
    /// Integrated RMS timing jitter in seconds across `[offset_hz.first, offset_hz.last]`.
    pub rms_jitter_s: Option<F>,
    /// Estimated `1/f^3 -> 1/f^2` flicker corner offset frequency in Hz, if detected.
    pub flicker_corner_hz: Option<F>,
}

/// Integrate a single power-law segment of `S(f) = 10^(L(f)/10)` over `[f1, f2]` where `0 < f1 < f2`.
#[inline]
fn integrate_power_law_segment(f1: f64, l1_db: f64, f2: f64, l2_db: f64) -> f64 {
    let s1 = 10.0_f64.powf(l1_db / 10.0);
    let s2 = 10.0_f64.powf(l2_db / 10.0);
    let ln_ratio = (f2 / f1).ln();

    if ln_ratio <= 0.0 || !ln_ratio.is_finite() {
        return 0.0;
    }

    let alpha = (s2 / s1.max(1e-300)).ln() / ln_ratio;
    let seg = if (alpha + 1.0).abs() < 1e-4 {
        s1 * f1 * ln_ratio
    } else {
        (s2 * f2 - s1 * f1) / (alpha + 1.0)
    };

    if seg.is_finite() && seg > 0.0 {
        seg
    } else {
        0.0
    }
}

/// Integrate single-sideband phase noise `L(df)` (in `dBc/Hz`) over `[offset_hz.first, offset_hz.last]`
/// using exact piecewise log-log power-law quadrature to obtain RMS timing jitter in seconds:
///
/// `sigma_t = (1 / (2 * pi * f_carrier)) * sqrt(2 * integral_{df_min}^{df_max} 10^(L(f)/10) df)`.
///
/// ```rust
/// use furrier_spectral::integrate_ssb_rms_jitter_s;
///
/// // Flat -120 dBc/Hz white phase-noise floor from 10 kHz to 10 MHz at 1 GHz carrier.
/// let offsets = [10e3_f64, 100e3, 1e6, 10e6];
/// let l_dbc = [-120.0_f64; 4];
/// let jitter = integrate_ssb_rms_jitter_s(&offsets, &l_dbc, 1e9).unwrap();
/// let expected = (2.0_f64 * 1e-12 * (10e6 - 10e3)).sqrt() / (core::f64::consts::TAU * 1e9);
/// assert!((jitter - expected).abs() / expected < 1e-10);
/// ```
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `offset_hz.len() != phase_noise_dbc_hz.len()`,
/// or [`SpectralError::InvalidParameter`] if fewer than 2 points are given, `carrier_hz <= 0`,
/// or the integrated area is non-positive.
pub fn integrate_ssb_rms_jitter_s<F: Float>(
    offset_hz: &[F],
    phase_noise_dbc_hz: &[F],
    carrier_hz: F,
) -> Result<F, SpectralError> {
    if offset_hz.len() != phase_noise_dbc_hz.len() {
        return Err(SpectralError::LengthMismatch {
            expected: offset_hz.len(),
            actual: phase_noise_dbc_hz.len(),
        });
    }

    let f0 = carrier_hz.to_f64();
    if offset_hz.len() < 2 || !f0.is_finite() || f0 <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "integrate_ssb_rms_jitter_s requires >= 2 offset points and carrier_hz > 0"
                .into(),
        });
    }

    let mut area = Accumulator::<f64, Neumaier>::new();
    for i in 0..(offset_hz.len() - 1) {
        let f1 = offset_hz[i].to_f64();
        let f2 = offset_hz[i + 1].to_f64();
        if f1 <= 0.0 || f2 <= f1 || !f1.is_finite() || !f2.is_finite() {
            continue;
        }

        let seg = integrate_power_law_segment(
            f1,
            phase_noise_dbc_hz[i].to_f64(),
            f2,
            phase_noise_dbc_hz[i + 1].to_f64(),
        );
        area.add(seg);
    }

    let total = area.total();
    if total <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "phase-noise integral over offset_hz is zero or invalid".into(),
        });
    }

    let sigma_phi = (2.0 * total).sqrt();
    Ok(F::from_f64(sigma_phi / (core::f64::consts::TAU * f0)))
}

/// Integrate SSB phase noise `L(df)` (in `dBc/Hz`) over an explicit sub-band `[f_lo_hz, f_hi_hz]`
/// using log-linear interpolation at the integration endpoints and exact power-law quadrature.
///
/// # Errors
///
/// Rejects mismatched lengths, invalid bounds (`f_lo_hz <= 0` or `f_hi_hz <= f_lo_hz`),
/// `carrier_hz <= 0`, or sub-bands with zero overlap with `offset_hz`.
pub fn integrate_ssb_rms_jitter_band_s<F: Float>(
    offset_hz: &[F],
    phase_noise_dbc_hz: &[F],
    carrier_hz: F,
    f_lo_hz: F,
    f_hi_hz: F,
) -> Result<F, SpectralError> {
    if offset_hz.len() != phase_noise_dbc_hz.len() {
        return Err(SpectralError::LengthMismatch {
            expected: offset_hz.len(),
            actual: phase_noise_dbc_hz.len(),
        });
    }

    let f0 = carrier_hz.to_f64();
    let lo = f_lo_hz.to_f64();
    let hi = f_hi_hz.to_f64();

    if offset_hz.len() < 2
        || !f0.is_finite()
        || f0 <= 0.0
        || !lo.is_finite()
        || !hi.is_finite()
        || lo <= 0.0
        || hi <= lo
    {
        return Err(SpectralError::InvalidParameter {
            message: "integrate_ssb_rms_jitter_band_s requires valid positive band and carrier_hz"
                .into(),
        });
    }

    let mut area = Accumulator::<f64, Neumaier>::new();

    for i in 0..(offset_hz.len() - 1) {
        let f1 = offset_hz[i].to_f64();
        let f2 = offset_hz[i + 1].to_f64();
        if f1 <= 0.0 || f2 <= f1 || f2 <= lo || f1 >= hi {
            continue;
        }

        let l1 = phase_noise_dbc_hz[i].to_f64();
        let l2 = phase_noise_dbc_hz[i + 1].to_f64();
        let ln_span = (f2 / f1).ln();

        let a = f1.max(lo);
        let b = f2.min(hi);
        let la = l1 + (l2 - l1) * ((a / f1).ln() / ln_span);
        let lb = l1 + (l2 - l1) * ((b / f1).ln() / ln_span);

        area.add(integrate_power_law_segment(a, la, b, lb));
    }

    let total = area.total();
    if total <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "phase-noise integral over requested sub-band is zero".into(),
        });
    }

    let sigma_phi = (2.0 * total).sqrt();
    Ok(F::from_f64(sigma_phi / (core::f64::consts::TAU * f0)))
}

/// Estimate the `1/f^3 -> 1/f^2` flicker phase-noise corner frequency (Hz) where the local
/// log-log slope of `phase_noise_dbc_hz` transitions upward across `-25 dB/decade`.
///
/// Returns `None` if fewer than 3 valid points exist or no `-30 dB/dec -> -20 dB/dec`
/// transition is present in the curve.
#[must_use]
pub fn estimate_flicker_corner_hz<F: Float>(
    offset_hz: &[F],
    phase_noise_dbc_hz: &[F],
) -> Option<F> {
    if offset_hz.len() < 3 || offset_hz.len() != phase_noise_dbc_hz.len() {
        return None;
    }

    for i in 0..(offset_hz.len() - 1) {
        let f1 = offset_hz[i].to_f64();
        let f2 = offset_hz[i + 1].to_f64();
        if f1 <= 0.0 || f2 <= f1 || !f1.is_finite() || !f2.is_finite() {
            continue;
        }

        let slope = (phase_noise_dbc_hz[i + 1].to_f64() - phase_noise_dbc_hz[i].to_f64())
            / (f2 / f1).log10();

        if slope > -25.0 && i > 0 {
            let f0 = offset_hz[i - 1].to_f64();
            if f0 > 0.0 && f1 > f0 {
                let prev_slope = (phase_noise_dbc_hz[i].to_f64()
                    - phase_noise_dbc_hz[i - 1].to_f64())
                    / (f1 / f0).log10();
                if prev_slope <= -25.0 {
                    return Some(F::from_f64((f0 * f2).sqrt()));
                }
            }
        }
    }

    None
}

/// Extract single-sideband phase noise `L(df)` (in `dBc/Hz`) from a carrier PSD (`PsdReport`)
/// across offset range `[min_offset_hz, max_offset_hz]` above `carrier_hz`.
///
/// When `psd.scaling == SpectrumScaling::Power`, each bin power is divided by `psd.df` to
/// convert to spectral density (`unit^2 / Hz`) before normalizing by `carrier_power`.
///
/// # Errors
///
/// Rejects non-positive `carrier_hz`, `carrier_power`, invalid offset bounds, or PSD reports
/// with no bins falling inside `[carrier_hz + min_offset_hz, carrier_hz + max_offset_hz]`.
pub fn ssb_phase_noise_from_psd<F: Float>(
    psd: &PsdReport<F>,
    carrier_hz: F,
    carrier_power: F,
    min_offset_hz: F,
    max_offset_hz: F,
) -> Result<PhaseNoiseReport<F>, SpectralError> {
    if psd.freqs.len() != psd.values.len() {
        return Err(SpectralError::LengthMismatch {
            expected: psd.freqs.len(),
            actual: psd.values.len(),
        });
    }

    let f0 = carrier_hz.to_f64();
    let p_car = carrier_power.to_f64();
    let df_min = min_offset_hz.to_f64();
    let df_max = max_offset_hz.to_f64();

    if !f0.is_finite()
        || f0 <= 0.0
        || !p_car.is_finite()
        || p_car <= 0.0
        || !df_min.is_finite()
        || !df_max.is_finite()
        || df_min <= 0.0
        || df_max <= df_min
    {
        return Err(SpectralError::InvalidParameter {
            message: "ssb_phase_noise_from_psd requires positive carrier_hz, carrier_power, and offset range".into(),
        });
    }

    let df_bin = psd.df.to_f64();
    let density_scale = match psd.scaling {
        SpectrumScaling::Density => 1.0,
        SpectrumScaling::Power => {
            if !df_bin.is_finite() || df_bin <= 0.0 {
                return Err(SpectralError::InvalidParameter {
                    message: "PsdReport::df must be positive to convert Power scaling to dBc/Hz"
                        .into(),
                });
            }
            1.0 / df_bin
        }
    };

    let mut offset_hz = Vec::new();
    let mut phase_noise_dbc_hz = Vec::new();

    for (&f, &v) in psd.freqs.iter().zip(psd.values.iter()) {
        let off = f.to_f64() - f0;
        if off >= df_min && off <= df_max {
            let dens = (v.to_f64() * density_scale / p_car).max(1e-30);
            offset_hz.push(F::from_f64(off));
            phase_noise_dbc_hz.push(F::from_f64(10.0 * dens.log10()));
        }
    }

    if offset_hz.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message:
                "no PSD bins fell within [carrier_hz + min_offset_hz, carrier_hz + max_offset_hz]"
                    .into(),
        });
    }

    let rms_jitter_s = integrate_ssb_rms_jitter_s(&offset_hz, &phase_noise_dbc_hz, carrier_hz).ok();
    let flicker_corner_hz = estimate_flicker_corner_hz(&offset_hz, &phase_noise_dbc_hz);

    Ok(PhaseNoiseReport {
        offset_hz,
        phase_noise_dbc_hz,
        rms_jitter_s,
        flicker_corner_hz,
    })
}
