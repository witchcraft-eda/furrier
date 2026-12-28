//! Direct time-domain oscillator phase noise (`L(f)` in `dBc/Hz`), jitter decomposition
//! (`TIE`, period jitter, cycle-to-cycle jitter), overlapping Allan deviation (`ADEV`),
//! and band-integrated RMS phase jitter from raw transient waveforms.
//!
//! Designed for Spectre/SPICE oscillator transient (`tran`) verification and lab oscilloscope
//! captures: sub-sample 4-point cubic Lagrange threshold crossing extraction achieves
//! $O(\Delta t^4)$ timing accuracy (`< -140 dBc/Hz` interpolation floor at 8+ samples/cycle),
//! while pre-whitened first-difference phase spectral estimation eliminates random-walk
//! non-stationarity leakage across 100+ dB dynamic range from white through $1/f^3$ noise.

use alloc::format;
use alloc::vec::Vec;
use core::f64::consts::{PI, TAU};

use broomstick_core::{Elementary, Float};
use broomstick_sum::{Accumulator, Neumaier};

use crate::SpectralError;
use crate::metrics::{
    estimate_flicker_corner_hz, integrate_ssb_rms_jitter_band_s, integrate_ssb_rms_jitter_s,
};
use crate::multitaper::{MultitaperOptions, multitaper_psd};
use crate::psd::{Detrend, SpectrumScaling, SpectrumSides, WelchOptions, welch};
use crate::window::Window;

/// Threshold-crossing edge polarity extracted from a transient oscillator waveform.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CrossingSlope {
    /// Rising edges (`x[i] < threshold <= x[i + 1]`).
    #[default]
    Rising,
    /// Falling edges (`x[i] > threshold >= x[i + 1]`).
    Falling,
    /// Both rising and falling edges (halves Nyquist offset folding period, with alternating
    /// duty-cycle offset removed prior to phase-noise estimation).
    Both,
}

/// Spectral density estimator used to compute calibrated SSB phase noise `L(f)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PhaseNoiseMethod {
    /// Pre-whitened overlapped Welch PSD (default; low variance for long transient captures).
    #[default]
    Welch,
    /// Pre-whitened Thomson multitaper PSD with Slepian (`DPSS`) tapers (optimal bias/variance
    /// trade-off for shorter captures or steep $1/f^2$–$1/f^3$ skirts).
    Multitaper,
}

/// Configuration for [`analyze_transient_phase_noise`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TransientPhaseNoiseOptions {
    /// Uniform waveform sample rate in Hz (`> 0`).
    pub sample_rate_hz: f64,
    /// Crossing threshold level. When `None`, uses the 50% midpoint `(min + max) / 2`.
    pub threshold: Option<f64>,
    /// Optional symmetric hysteresis half-band (`>= 0`) around `threshold` suppressing
    /// double-triggers on noisy slow-slew transitions (default `0.0`).
    pub hysteresis: f64,
    /// Edge slope polarity (`Rising`, `Falling`, or `Both`).
    pub slope: CrossingSlope,
    /// Optional known nominal carrier frequency in Hz. When `None`, estimated by ordinary
    /// least-squares regression over the unwrapped crossing timestamps.
    pub nominal_freq_hz: Option<f64>,
    /// Spectral estimator (`Welch` or `Multitaper`) for `L(f)`.
    pub method: PhaseNoiseMethod,
    /// Analysis window used when `method == PhaseNoiseMethod::Welch` (default
    /// [`Window::BlackmanHarris4`], `-92 dB` sidelobes).
    pub window: Window,
    /// Optional Welch segment length in edges. When `None`, chosen automatically to yield
    /// multiple 50%-overlapped segments while preserving low-offset frequency resolution.
    pub segment_len: Option<usize>,
    /// Time-half-bandwidth product `NW` used when `method == PhaseNoiseMethod::Multitaper`
    /// (default `3.5`).
    pub multitaper_nw: f64,
    /// Optional offset-frequency integration band `(f_lo_hz, f_hi_hz)` for computing
    /// `integrated_rms_jitter_s`. When `None`, integrates across the full returned offset grid.
    pub integration_band_hz: Option<(f64, f64)>,
}

impl TransientPhaseNoiseOptions {
    /// Construct defaults for a transient waveform sampled at `sample_rate_hz`.
    #[must_use]
    pub const fn new(sample_rate_hz: f64) -> Self {
        Self {
            sample_rate_hz,
            threshold: None,
            hysteresis: 0.0,
            slope: CrossingSlope::Rising,
            nominal_freq_hz: None,
            method: PhaseNoiseMethod::Welch,
            window: Window::BlackmanHarris4,
            segment_len: None,
            multitaper_nw: 3.5,
            integration_band_hz: None,
        }
    }

    /// Set an explicit crossing threshold level.
    #[must_use]
    #[inline]
    pub const fn with_threshold(mut self, threshold: f64) -> Self {
        self.threshold = Some(threshold);
        self
    }

    /// Set a symmetric hysteresis half-band around the threshold (`>= 0`).
    #[must_use]
    #[inline]
    pub const fn with_hysteresis(mut self, hysteresis: f64) -> Self {
        self.hysteresis = hysteresis;
        self
    }

    /// Set edge slope polarity.
    #[must_use]
    #[inline]
    pub const fn with_slope(mut self, slope: CrossingSlope) -> Self {
        self.slope = slope;
        self
    }

    /// Provide a known nominal carrier frequency in Hz.
    #[must_use]
    #[inline]
    pub const fn with_nominal_freq_hz(mut self, nominal_freq_hz: f64) -> Self {
        self.nominal_freq_hz = Some(nominal_freq_hz);
        self
    }

    /// Choose the spectral estimation method (`Welch` or `Multitaper`).
    #[must_use]
    #[inline]
    pub const fn with_method(mut self, method: PhaseNoiseMethod) -> Self {
        self.method = method;
        self
    }

    /// Set the Welch analysis window.
    #[must_use]
    #[inline]
    pub const fn with_window(mut self, window: Window) -> Self {
        self.window = window;
        self
    }

    /// Override the Welch segment length (in detected edges).
    #[must_use]
    #[inline]
    pub const fn with_segment_len(mut self, segment_len: usize) -> Self {
        self.segment_len = Some(segment_len);
        self
    }

    /// Set the Thomson multitaper time-half-bandwidth product `NW`.
    #[must_use]
    #[inline]
    pub const fn with_multitaper_nw(mut self, nw: f64) -> Self {
        self.multitaper_nw = nw;
        self
    }

    /// Set the offset-frequency integration band `(f_lo_hz, f_hi_hz)` for RMS phase jitter.
    #[must_use]
    #[inline]
    pub const fn with_integration_band_hz(mut self, f_lo_hz: f64, f_hi_hz: f64) -> Self {
        self.integration_band_hz = Some((f_lo_hz, f_hi_hz));
        self
    }
}

/// Single overlapping Allan deviation sample `sigma_y(tau)` at averaging time `tau_s`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AllanPoint<F> {
    /// Averaging time `tau = m * tau_0` in seconds.
    pub tau_s: F,
    /// Overlapping Allan deviation `sigma_y(tau)` (dimensionless fractional frequency stability).
    pub adev: F,
}

/// Complete time- and frequency-domain oscillator jitter and phase-noise report returned by
/// [`analyze_transient_phase_noise`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TransientPhaseNoiseReport<F> {
    /// Carrier frequency `f_0` (Hz) recovered via OLS over unwrapped crossings (or nominal override).
    pub carrier_freq_hz: F,
    /// Crossing threshold used for edge extraction.
    pub threshold: F,
    /// Sub-sample cubic-interpolated crossing timestamps in seconds.
    pub crossing_times_s: Vec<F>,
    /// Zero-mean Time Interval Error `TIE[k] = t_k - (t_0 + k * dt_edge)` in seconds.
    pub tie_s: Vec<F>,
    /// Full-cycle period sequence `T_k` in seconds.
    pub period_s: Vec<F>,
    /// RMS Time Interval Error in seconds.
    pub tie_rms_s: F,
    /// Peak-to-peak Time Interval Error in seconds.
    pub tie_pp_s: F,
    /// Mean full-cycle period in seconds.
    pub period_mean_s: F,
    /// RMS period jitter `std(T_k)` in seconds.
    pub period_jitter_rms_s: F,
    /// Peak-to-peak period jitter `max(T_k) - min(T_k)` in seconds.
    pub period_jitter_pp_s: F,
    /// RMS cycle-to-cycle jitter `rms(T_{k+1} - T_k)` in seconds.
    pub cycle_to_cycle_rms_s: F,
    /// Peak-to-peak cycle-to-cycle jitter `max(|T_{k+1} - T_k|)` in seconds.
    pub cycle_to_cycle_pp_s: F,
    /// Overlapping Allan deviation curve across dyadic averaging strides.
    pub allan_deviation: Vec<AllanPoint<F>>,
    /// Strictly positive offset frequencies `df` in Hz (`(0, f_edge / 2]`).
    pub offset_hz: Vec<F>,
    /// Calibrated IEEE-1139 single-sideband phase noise `L(df)` in `dBc/Hz`.
    pub phase_noise_dbc_hz: Vec<F>,
    /// Integrated RMS phase jitter (seconds) across `integration_band_hz` (or full offset grid).
    pub integrated_rms_jitter_s: Option<F>,
    /// Estimated `1/f^3 -> 1/f^2` flicker corner frequency in Hz, if detected.
    pub flicker_corner_hz: Option<F>,
}

/// Solve the 4-point Lagrange cubic polynomial passing through `(-1, u_m1), (0, u0), (1, u1),
/// (2, u2)` for its root in `[0, 1]` using safeguarded Newton-bisection.
#[inline]
fn refine_cubic_root(u_m1: f64, u0: f64, u1: f64, u2: f64) -> f64 {
    if u0 == 0.0 {
        return 0.0;
    }

    if u1 == 0.0 {
        return 1.0;
    }

    // Exact coefficients of p(s) = c0 + c1*s + c2*s^2 + c3*s^3 interpolating the 4 stencil points.
    let c0 = u0;
    let c1 = (-2.0 * u_m1 - 3.0 * u0 + 6.0 * u1 - u2) / 6.0;
    let c2 = f64::midpoint(u_m1, u1) - u0;
    let c3 = (-u_m1 + 3.0 * u0 - 3.0 * u1 + u2) / 6.0;

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let f_lo = u0;
    let mut s = (-u0 / (u1 - u0)).clamp(0.0, 1.0);

    for _ in 0..16 {
        let f = ((c3 * s + c2) * s + c1) * s + c0;
        if f.abs() <= 1e-15 * (u0.abs() + u1.abs()).max(1.0) {
            return s;
        }

        if (f > 0.0) == (f_lo > 0.0) {
            lo = s;
        } else {
            hi = s;
        }

        if (hi - lo) <= 1e-15 {
            return f64::midpoint(lo, hi);
        }

        let df = (3.0 * c3 * s + 2.0 * c2) * s + c1;
        let next = if df.abs() > 1e-30 {
            let cand = s - f / df;
            if cand > lo && cand < hi {
                cand
            } else {
                f64::midpoint(lo, hi)
            }
        } else {
            f64::midpoint(lo, hi)
        };

        if (next - s).abs() <= 1e-15 {
            return next;
        }

        s = next;
    }

    f64::midpoint(lo, hi)
}

/// Solve the 3-point quadratic passing through `(0, u0), (1, u1), (2, u2)` (or `(-1, u_m1),
/// (0, u0), (1, u1)`) for its root in `[0, 1]` near boundary samples.
#[inline]
fn refine_boundary_root(u0: f64, u1: f64, u_extra: Option<(f64, bool)>) -> f64 {
    if u0 == 0.0 {
        return 0.0;
    }

    if u1 == 0.0 {
        return 1.0;
    }

    let linear = (-u0 / (u1 - u0)).clamp(0.0, 1.0);

    let Some((ue, is_right)) = u_extra else {
        return linear;
    };

    // Quadratic p(s) = a*s^2 + b*s + c with p(0) = u0, p(1) = u1.
    let (a, b) = if is_right {
        // Third point at s = 2: 4a + 2b + u0 = ue, a + b + u0 = u1
        let a_val = f64::midpoint(ue, u0) - u1;
        let b_val = (u1 - u0) - a_val;
        (a_val, b_val)
    } else {
        // Third point at s = -1: a - b + u0 = ue, a + b + u0 = u1
        let a_val = f64::midpoint(u1, ue) - u0;
        let b_val = 0.5 * (u1 - ue);
        (a_val, b_val)
    };

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut s = linear;

    for _ in 0..12 {
        let f = (a * s + b) * s + u0;
        if (f > 0.0) == (u0 > 0.0) {
            lo = s;
        } else {
            hi = s;
        }

        let df = 2.0 * a * s + b;
        let next = if df.abs() > 1e-30 {
            let cand = s - f / df;
            if cand > lo && cand < hi {
                cand
            } else {
                f64::midpoint(lo, hi)
            }
        } else {
            f64::midpoint(lo, hi)
        };

        if (next - s).abs() <= 1e-15 {
            return next;
        }

        s = next;
    }

    f64::midpoint(lo, hi)
}

/// Extract sub-sample threshold crossing timestamps (in seconds) from a uniformly sampled
/// waveform using 4-point cubic Lagrange interpolation with safeguarded Newton refinement.
///
/// When `hysteresis > 0`, the waveform must rise above `threshold + hysteresis` (or fall below
/// `threshold - hysteresis`) before re-arming the opposite transition, suppressing false edges
/// from additive noise on slow-slew transitions.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `samples.len() < 4`, `sample_rate_hz <= 0`
/// or non-finite, `threshold` or `hysteresis` is non-finite, `hysteresis < 0`, or any sample
/// is non-finite.
pub fn extract_crossings_cubic<F: Float>(
    samples: &[F],
    sample_rate_hz: f64,
    threshold: f64,
    slope: CrossingSlope,
    hysteresis: f64,
) -> Result<Vec<f64>, SpectralError> {
    if samples.len() < 4 {
        return Err(SpectralError::InvalidParameter {
            message: "extract_crossings_cubic requires at least 4 samples".into(),
        });
    }

    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be finite and positive".into(),
        });
    }

    if !threshold.is_finite() || !hysteresis.is_finite() || hysteresis < 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "threshold must be finite and hysteresis must be finite and >= 0".into(),
        });
    }

    for &v in samples {
        if !v.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "waveform samples must be finite".into(),
            });
        }
    }

    let n = samples.len();
    let inv_fs = 1.0 / sample_rate_hz;
    let hi_arm = threshold + hysteresis;
    let lo_arm = threshold - hysteresis;

    // Track hysteresis state: `None` until signal establishes clearly above or below threshold.
    let mut state: Option<bool> = None;
    if hysteresis > 0.0 {
        let v0 = samples[0].to_f64();
        if v0 >= hi_arm {
            state = Some(true);
        } else if v0 <= lo_arm {
            state = Some(false);
        }
    }

    let mut crossings = Vec::new();
    let mut last_crossing_idx: Option<usize> = None;

    for i in 0..(n - 1) {
        let y0 = samples[i].to_f64();
        let y1 = samples[i + 1].to_f64();
        let u0 = y0 - threshold;
        let u1 = y1 - threshold;

        let is_rising = u0 < 0.0 && u1 >= 0.0;
        let is_falling = u0 > 0.0 && u1 <= 0.0;

        let armed_rising = if hysteresis > 0.0 {
            matches!(state, Some(false))
        } else {
            true
        };
        let armed_falling = if hysteresis > 0.0 {
            matches!(state, Some(true))
        } else {
            true
        };

        let accept = match slope {
            CrossingSlope::Rising => is_rising && armed_rising,
            CrossingSlope::Falling => is_falling && armed_falling,
            CrossingSlope::Both => (is_rising && armed_rising) || (is_falling && armed_falling),
        };

        if accept && last_crossing_idx != Some(i) {
            let frac = if i >= 1 && i + 2 < n {
                let u_m1 = samples[i - 1].to_f64() - threshold;
                let u2 = samples[i + 2].to_f64() - threshold;
                refine_cubic_root(u_m1, u0, u1, u2)
            } else if i + 2 < n {
                let u2 = samples[i + 2].to_f64() - threshold;
                refine_boundary_root(u0, u1, Some((u2, true)))
            } else if i >= 1 {
                let u_m1 = samples[i - 1].to_f64() - threshold;
                refine_boundary_root(u0, u1, Some((u_m1, false)))
            } else {
                refine_boundary_root(u0, u1, None)
            };

            crossings.push(((i as f64) + frac) * inv_fs);
            last_crossing_idx = Some(i);

            if hysteresis > 0.0 && (is_rising || is_falling) {
                state = None;
            }
        }

        if hysteresis > 0.0 {
            if y1 >= hi_arm {
                state = Some(true);
            } else if y1 <= lo_arm {
                state = Some(false);
            }
        }
    }

    Ok(crossings)
}

/// Compute the overlapping Allan deviation `sigma_y(tau)` from uniformly indexed phase-time
/// error samples `tie_s` (seconds) with nominal inter-sample spacing `tau0_s` (seconds).
///
/// Evaluates dyadic averaging factors `m = 1, 2, 4, ...` while `2 * m < tie_s.len()`, using
/// Neumaier-compensated summation for double-precision stability:
///
/// $$\sigma_y^2(m \tau_0) = \frac{1}{2 (m \tau_0)^2 (M - 2m)} \sum_{k=0}^{M-2m-1} (x_{k+2m} - 2 x_{k+m} + x_k)^2$$
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `tie_s.len() < 3`, `tau0_s <= 0` or non-finite,
/// or any sample is non-finite.
pub fn overlapping_allan_deviation<F: Float>(
    tie_s: &[F],
    tau0_s: f64,
) -> Result<Vec<AllanPoint<F>>, SpectralError> {
    if tie_s.len() < 3 {
        return Err(SpectralError::InvalidParameter {
            message: "overlapping_allan_deviation requires at least 3 phase-time samples".into(),
        });
    }

    if !tau0_s.is_finite() || tau0_s <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "tau0_s must be finite and positive".into(),
        });
    }

    for &x in tie_s {
        if !x.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "tie_s samples must be finite".into(),
            });
        }
    }

    let m_len = tie_s.len();
    let max_stride = (m_len - 1) / 2;
    let mut out = Vec::new();
    let mut stride = 1usize;

    while stride <= max_stride {
        let count = m_len - 2 * stride;
        let tau = (stride as f64) * tau0_s;
        let mut acc = Accumulator::<f64, Neumaier>::new();

        for k in 0..count {
            let x0 = tie_s[k].to_f64();
            let x1 = tie_s[k + stride].to_f64();
            let x2 = tie_s[k + 2 * stride].to_f64();
            let d2 = x2 - 2.0 * x1 + x0;
            acc.add(d2 * d2);
        }

        let avar = (acc.total() / (2.0 * tau * tau * (count as f64))).max(0.0);
        out.push(AllanPoint {
            tau_s: F::from_f64(tau),
            adev: F::from_f64(Elementary::sqrt(avar)),
        });

        // Require at least 2 averaging terms at the next octave (m <= (M - 1) / 3 for good DOF).
        if stride > max_stride / 2 {
            break;
        }

        stride *= 2;
    }

    Ok(out)
}

/// Compute compensated sample standard deviation (`1 / (n - 1)` when `n > 1`) and peak-to-peak
/// spread of `values`.
fn stats_rms_pp(values: &[f64]) -> (f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0);
    }

    let mut sum = Accumulator::<f64, Neumaier>::new();
    let mut min_v = values[0];
    let mut max_v = values[0];

    for &v in values {
        sum.add(v);
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }

    let mean = sum.total() / (values.len() as f64);
    let mut var = Accumulator::<f64, Neumaier>::new();

    for &v in values {
        let d = v - mean;
        var.add(d * d);
    }

    let denom = if values.len() > 1 {
        (values.len() - 1) as f64
    } else {
        1.0
    };
    let rms = Elementary::sqrt((var.total() / denom).max(0.0));

    (mean, rms, max_v - min_v)
}

/// Configuration for non-uniform adaptive-timestep transient phase noise analysis
/// ([`analyze_nonuniform_phase_noise`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NonUniformPhaseNoiseOptions {
    /// Crossing threshold level. When `None`, uses the 50% midpoint `(min + max) / 2`.
    pub threshold: Option<f64>,
    /// Optional symmetric hysteresis half-band (`>= 0`) around `threshold` (default `0.0`).
    pub hysteresis: f64,
    /// Edge slope polarity (`Rising`, `Falling`, or `Both`).
    pub slope: CrossingSlope,
    /// Optional known nominal carrier frequency in Hz. When `None`, estimated via OLS over
    /// unwrapped crossing timestamps.
    pub nominal_freq_hz: Option<f64>,
    /// Spectral estimator (`Welch` or `Multitaper`) for `L(f)`.
    pub method: PhaseNoiseMethod,
    /// Analysis window used when `method == PhaseNoiseMethod::Welch` (default
    /// [`Window::BlackmanHarris4`]).
    pub window: Window,
    /// Optional Welch segment length in detected crossings.
    pub segment_len: Option<usize>,
    /// Time-half-bandwidth product `NW` used when `method == PhaseNoiseMethod::Multitaper`
    /// (default `3.5`).
    pub multitaper_nw: f64,
    /// Optional offset-frequency integration band `(f_lo_hz, f_hi_hz)` for RMS phase jitter.
    pub integration_band_hz: Option<(f64, f64)>,
}

impl Default for NonUniformPhaseNoiseOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl NonUniformPhaseNoiseOptions {
    /// Construct default options for non-uniform SPICE `.tran` phase-noise analysis.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            threshold: None,
            hysteresis: 0.0,
            slope: CrossingSlope::Rising,
            nominal_freq_hz: None,
            method: PhaseNoiseMethod::Welch,
            window: Window::BlackmanHarris4,
            segment_len: None,
            multitaper_nw: 3.5,
            integration_band_hz: None,
        }
    }

    /// Set an explicit crossing threshold level.
    #[must_use]
    #[inline]
    pub const fn with_threshold(mut self, threshold: f64) -> Self {
        self.threshold = Some(threshold);
        self
    }

    /// Set a symmetric hysteresis half-band around the threshold (`>= 0`).
    #[must_use]
    #[inline]
    pub const fn with_hysteresis(mut self, hysteresis: f64) -> Self {
        self.hysteresis = hysteresis;
        self
    }

    /// Set edge slope polarity.
    #[must_use]
    #[inline]
    pub const fn with_slope(mut self, slope: CrossingSlope) -> Self {
        self.slope = slope;
        self
    }

    /// Provide a known nominal carrier frequency in Hz.
    #[must_use]
    #[inline]
    pub const fn with_nominal_freq_hz(mut self, nominal_freq_hz: f64) -> Self {
        self.nominal_freq_hz = Some(nominal_freq_hz);
        self
    }

    /// Choose the spectral estimation method (`Welch` or `Multitaper`).
    #[must_use]
    #[inline]
    pub const fn with_method(mut self, method: PhaseNoiseMethod) -> Self {
        self.method = method;
        self
    }

    /// Set the Welch analysis window.
    #[must_use]
    #[inline]
    pub const fn with_window(mut self, window: Window) -> Self {
        self.window = window;
        self
    }

    /// Override the Welch segment length (in detected crossings).
    #[must_use]
    #[inline]
    pub const fn with_segment_len(mut self, segment_len: usize) -> Self {
        self.segment_len = Some(segment_len);
        self
    }

    /// Set the Thomson multitaper time-half-bandwidth product `NW`.
    #[must_use]
    #[inline]
    pub const fn with_multitaper_nw(mut self, nw: f64) -> Self {
        self.multitaper_nw = nw;
        self
    }

    /// Set the offset-frequency integration band `(f_lo_hz, f_hi_hz)` for RMS phase jitter.
    #[must_use]
    #[inline]
    pub const fn with_integration_band_hz(mut self, f_lo_hz: f64, f_hi_hz: f64) -> Self {
        self.integration_band_hz = Some((f_lo_hz, f_hi_hz));
        self
    }
}

/// Compute the Fritsch–Carlson monotone PCHIP derivative `m_k` at node `k` of a non-uniform
/// waveform `(times_s, samples)`.
#[inline]
fn pchip_slope<F: Float>(times_s: &[F], samples: &[F], k: usize) -> f64 {
    let n = times_s.len();
    if n < 2 {
        return 0.0;
    }

    if k > 0 && k + 1 < n {
        let h_prev = times_s[k].to_f64() - times_s[k - 1].to_f64();
        let h_next = times_s[k + 1].to_f64() - times_s[k].to_f64();
        let d_prev = (samples[k].to_f64() - samples[k - 1].to_f64()) / h_prev;
        let d_next = (samples[k + 1].to_f64() - samples[k].to_f64()) / h_next;

        if d_prev * d_next <= 0.0 || d_prev == 0.0 || d_next == 0.0 {
            return 0.0;
        }

        let w1 = 2.0 * h_next + h_prev;
        let w2 = h_next + 2.0 * h_prev;
        (w1 + w2) / (w1 / d_prev + w2 / d_next)
    } else if k == 0 {
        let h0 = times_s[1].to_f64() - times_s[0].to_f64();
        let d0 = (samples[1].to_f64() - samples[0].to_f64()) / h0;
        if n == 2 {
            return d0;
        }

        let h1 = times_s[2].to_f64() - times_s[1].to_f64();
        let d1 = (samples[2].to_f64() - samples[1].to_f64()) / h1;
        let mut m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);

        if m * d0 <= 0.0 {
            m = 0.0;
        } else if d0 * d1 <= 0.0 && m.abs() > 3.0 * d0.abs() {
            m = 3.0 * d0;
        }

        m
    } else {
        let h_last = times_s[n - 1].to_f64() - times_s[n - 2].to_f64();
        let d_last = (samples[n - 1].to_f64() - samples[n - 2].to_f64()) / h_last;
        if n == 2 {
            return d_last;
        }

        let h_prev = times_s[n - 2].to_f64() - times_s[n - 3].to_f64();
        let d_prev = (samples[n - 2].to_f64() - samples[n - 3].to_f64()) / h_prev;
        let mut m = ((2.0 * h_last + h_prev) * d_last - h_last * d_prev) / (h_last + h_prev);

        if m * d_last <= 0.0 {
            m = 0.0;
        } else if d_last * d_prev <= 0.0 && m.abs() > 3.0 * d_last.abs() {
            m = 3.0 * d_last;
        }

        m
    }
}

/// Solve the cubic Hermite polynomial on `s in [0, 1]` matching `(u0, h * m0)` at `s = 0` and
/// `(u1, h * m1)` at `s = 1` for its root using safeguarded Newton–bisection.
#[inline]
fn refine_hermite_root(u0: f64, u1: f64, h: f64, m0: f64, m1: f64) -> f64 {
    if u0 == 0.0 {
        return 0.0;
    }

    if u1 == 0.0 {
        return 1.0;
    }

    let hm0 = h * m0;
    let hm1 = h * m1;
    let c0 = u0;
    let c1 = hm0;
    let c2 = 3.0 * (u1 - u0) - (2.0 * hm0 + hm1);
    let c3 = 2.0 * (u0 - u1) + (hm0 + hm1);

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let f_lo = u0;
    let mut s = (-u0 / (u1 - u0)).clamp(0.0, 1.0);

    for _ in 0..18 {
        let f = ((c3 * s + c2) * s + c1) * s + c0;
        if f.abs() <= 1e-15 * (u0.abs() + u1.abs()).max(1.0) {
            return s;
        }

        if (f > 0.0) == (f_lo > 0.0) {
            lo = s;
        } else {
            hi = s;
        }

        if (hi - lo) <= 1e-15 {
            return f64::midpoint(lo, hi);
        }

        let df = (3.0 * c3 * s + 2.0 * c2) * s + c1;
        let next = if df.abs() > 1e-30 {
            let cand = s - f / df;
            if cand > lo && cand < hi {
                cand
            } else {
                f64::midpoint(lo, hi)
            }
        } else {
            f64::midpoint(lo, hi)
        };

        if (next - s).abs() <= 1e-15 {
            return next;
        }

        s = next;
    }

    f64::midpoint(lo, hi)
}

/// Solve the exact 4-point non-uniform Newton divided-difference cubic passing through
/// `(t[0], u[0]), ..., (t[3], u[3])` for its root inside `[t[1], t[2]]` via safeguarded
/// Newton–bisection. Returns the offset `tau in [0, t[2] - t[1]]` relative to `t[1]`.
#[inline]
fn refine_nonuniform_cubic_root(t: [f64; 4], u: [f64; 4]) -> f64 {
    let [t0, t1, t2, t3] = t;
    let [u0, u1, u2, u3] = u;
    if u1 == 0.0 {
        return 0.0;
    }

    let h = t2 - t1;
    if u2 == 0.0 {
        return h;
    }

    // Shift origin to `t1` so `tau1 = 0`, `tau2 = h > 0`, `tau0 < 0`, `tau3 > h`.
    let tau0 = t0 - t1;
    let tau2 = h;
    let tau3 = t3 - t1;

    let d01 = (u1 - u0) / (-tau0);
    let d12 = (u2 - u1) / tau2;
    let d23 = (u3 - u2) / (tau3 - tau2);

    let d012 = (d12 - d01) / (tau2 - tau0);
    let d123 = (d23 - d12) / tau3;
    let d0123 = (d123 - d012) / (tau3 - tau0);

    // Convert Newton form `u1 + tau * (d12 + (tau - tau2) * (d012 + (tau - tau0) * d0123))`
    // to monomial Horner form `c0 + c1*tau + c2*tau^2 + c3*tau^3`.
    let c0 = u1;
    let c3 = d0123;
    let c2 = d012 - (tau0 + tau2) * d0123;
    let c1 = d12 - tau2 * d012 + (tau0 * tau2) * d0123;

    let mut lo = 0.0_f64;
    let mut hi = h;
    let mut tau = (-u1 / (u2 - u1)).clamp(0.0, 1.0) * h;

    for _ in 0..18 {
        let f = ((c3 * tau + c2) * tau + c1) * tau + c0;
        if f.abs() <= 1e-15 * (u1.abs() + u2.abs()).max(1.0) {
            return tau;
        }

        if (f > 0.0) == (u1 > 0.0) {
            lo = tau;
        } else {
            hi = tau;
        }

        if (hi - lo) <= 1e-15 * h.max(1e-30) {
            return f64::midpoint(lo, hi);
        }

        let df = (3.0 * c3 * tau + 2.0 * c2) * tau + c1;
        let next = if df.abs() > 1e-30 {
            let cand = tau - f / df;
            if cand > lo && cand < hi {
                cand
            } else {
                f64::midpoint(lo, hi)
            }
        } else {
            f64::midpoint(lo, hi)
        };

        if (next - tau).abs() <= 1e-15 * h.max(1e-30) {
            return next;
        }

        tau = next;
    }

    f64::midpoint(lo, hi)
}

/// Extract sub-sample threshold crossing timestamps (seconds) directly from a **non-uniform
/// adaptive-timestep** SPICE `.tran` waveform `(times_s, samples)` using 4-point non-uniform
/// Lagrange cubic interpolation ($O(h^4)$ on smooth variable-step brackets) with automatic
/// Fritsch–Carlson monotone PCHIP fallback at boundaries or extreme step-size jumps (`> 16x`),
/// requiring zero uniform resampling.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `times_s.len() != samples.len()`, or
/// [`SpectralError::InvalidParameter`] if fewer than 4 points are supplied, `times_s` is not
/// finite and strictly increasing, any sample is non-finite, `threshold` is non-finite, or
/// `hysteresis` is negative/non-finite.
pub fn extract_crossings_nonuniform<F: Float>(
    times_s: &[F],
    samples: &[F],
    threshold: f64,
    slope: CrossingSlope,
    hysteresis: f64,
) -> Result<Vec<f64>, SpectralError> {
    if times_s.len() != samples.len() {
        return Err(SpectralError::LengthMismatch {
            expected: times_s.len(),
            actual: samples.len(),
        });
    }

    let n = samples.len();
    if n < 4 {
        return Err(SpectralError::InvalidParameter {
            message: "extract_crossings_nonuniform requires at least 4 samples".into(),
        });
    }

    if !threshold.is_finite() || !hysteresis.is_finite() || hysteresis < 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "threshold must be finite and hysteresis must be finite and >= 0".into(),
        });
    }

    for i in 0..n {
        let ti = times_s[i].to_f64();
        let yi = samples[i].to_f64();
        if !ti.is_finite() || !yi.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "non-uniform waveform timestamps and samples must be finite".into(),
            });
        }
        if i > 0 && ti <= times_s[i - 1].to_f64() {
            return Err(SpectralError::InvalidParameter {
                message: "times_s must be strictly increasing".into(),
            });
        }
    }

    let hi_arm = threshold + hysteresis;
    let lo_arm = threshold - hysteresis;
    let mut state: Option<bool> = None;

    if hysteresis > 0.0 {
        let v0 = samples[0].to_f64();
        if v0 >= hi_arm {
            state = Some(true);
        } else if v0 <= lo_arm {
            state = Some(false);
        }
    }

    let mut crossings = Vec::new();
    let mut last_crossing_idx: Option<usize> = None;

    for i in 0..(n - 1) {
        let y0 = samples[i].to_f64();
        let y1 = samples[i + 1].to_f64();
        let u0 = y0 - threshold;
        let u1 = y1 - threshold;

        let is_rising = u0 < 0.0 && u1 >= 0.0;
        let is_falling = u0 > 0.0 && u1 <= 0.0;

        let armed_rising = if hysteresis > 0.0 {
            matches!(state, Some(false))
        } else {
            true
        };
        let armed_falling = if hysteresis > 0.0 {
            matches!(state, Some(true))
        } else {
            true
        };

        let accept = match slope {
            CrossingSlope::Rising => is_rising && armed_rising,
            CrossingSlope::Falling => is_falling && armed_falling,
            CrossingSlope::Both => (is_rising && armed_rising) || (is_falling && armed_falling),
        };

        if accept && last_crossing_idx != Some(i) {
            let t1 = times_s[i].to_f64();
            let t2 = times_s[i + 1].to_f64();
            let h = t2 - t1;

            let use_lagrange = if i >= 1 && i + 2 < n {
                let h_left = t1 - times_s[i - 1].to_f64();
                let h_right = times_s[i + 2].to_f64() - t2;
                let max_h = h.max(h_left).max(h_right);
                let min_h = h.min(h_left).min(h_right);
                min_h > 0.0 && (max_h / min_h) <= 16.0
            } else {
                false
            };

            let tau = if use_lagrange {
                let t0 = times_s[i - 1].to_f64();
                let t3 = times_s[i + 2].to_f64();
                let u_m1 = samples[i - 1].to_f64() - threshold;
                let u2 = samples[i + 2].to_f64() - threshold;
                refine_nonuniform_cubic_root([t0, t1, t2, t3], [u_m1, u0, u1, u2])
            } else {
                let m0 = pchip_slope(times_s, samples, i);
                let m1 = pchip_slope(times_s, samples, i + 1);
                refine_hermite_root(u0, u1, h, m0, m1) * h
            };

            crossings.push(t1 + tau);
            last_crossing_idx = Some(i);

            if hysteresis > 0.0 && (is_rising || is_falling) {
                state = None;
            }
        }

        if hysteresis > 0.0 {
            if y1 >= hi_arm {
                state = Some(true);
            } else if y1 <= lo_arm {
                state = Some(false);
            }
        }
    }

    Ok(crossings)
}

/// Bundled configuration for post-crossing phase-noise and jitter analysis.
#[derive(Clone, Copy)]
struct PhaseNoiseAnalysisConfig {
    threshold: f64,
    slope: CrossingSlope,
    nominal_freq_hz: Option<f64>,
    method: PhaseNoiseMethod,
    window: Window,
    segment_len: Option<usize>,
    multitaper_nw: f64,
    integration_band_hz: Option<(f64, f64)>,
}

/// Shared post-crossing phase-noise and jitter analysis core used by both uniform and non-uniform
/// transient oscillator analyzers.
fn analyze_phase_noise_from_crossings<F: Float>(
    crossings: Vec<f64>,
    cfg: PhaseNoiseAnalysisConfig,
) -> Result<TransientPhaseNoiseReport<F>, SpectralError> {
    let PhaseNoiseAnalysisConfig {
        threshold,
        slope,
        nominal_freq_hz,
        method,
        window,
        segment_len,
        multitaper_nw,
        integration_band_hz,
    } = cfg;
    let m = crossings.len();
    if m < 16 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "detected only {m} threshold crossings; need at least 16 for phase-noise analysis"
            ),
        });
    }

    // Ordinary least-squares regression `t_k ≈ t0 + k * dt_edge` for unbiased carrier frequency.
    let m_f = m as f64;
    let k_mean = 0.5 * ((m - 1) as f64);
    let mut t_sum = Accumulator::<f64, Neumaier>::new();
    for &t in &crossings {
        t_sum.add(t);
    }
    let t_mean = t_sum.total() / m_f;

    let mut s_kt = Accumulator::<f64, Neumaier>::new();
    let mut s_kk = Accumulator::<f64, Neumaier>::new();
    for (k, &t) in crossings.iter().enumerate() {
        let dk = (k as f64) - k_mean;
        s_kt.add(dk * (t - t_mean));
        s_kk.add(dk * dk);
    }

    let edges_per_cycle = match slope {
        CrossingSlope::Rising | CrossingSlope::Falling => 1.0,
        CrossingSlope::Both => 2.0,
    };

    let dt_ols = s_kt.total() / s_kk.total();
    if !dt_ols.is_finite() || dt_ols <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "recovered crossing period is non-positive".into(),
        });
    }

    let (carrier_freq_hz, dt_edge) = match nominal_freq_hz {
        Some(f0) => (f0, 1.0 / (f0 * edges_per_cycle)),
        None => (1.0 / (dt_ols * edges_per_cycle), dt_ols),
    };

    let t0_fit = t_mean - dt_edge * k_mean;

    // Time Interval Error `TIE[k]` (with alternating duty-cycle offset removed for `Both`).
    let mut tie_raw: Vec<f64> = crossings
        .iter()
        .enumerate()
        .map(|(k, &t)| t - (t0_fit + (k as f64) * dt_edge))
        .collect();

    if slope == CrossingSlope::Both {
        let mut even_sum = Accumulator::<f64, Neumaier>::new();
        let mut odd_sum = Accumulator::<f64, Neumaier>::new();
        let mut n_even = 0usize;
        let mut n_odd = 0usize;

        for (k, &x) in tie_raw.iter().enumerate() {
            if k.is_multiple_of(2) {
                even_sum.add(x);
                n_even += 1;
            } else {
                odd_sum.add(x);
                n_odd += 1;
            }
        }

        let even_mean = even_sum.total() / (n_even.max(1) as f64);
        let odd_mean = odd_sum.total() / (n_odd.max(1) as f64);

        for (k, x) in tie_raw.iter_mut().enumerate() {
            *x -= if k.is_multiple_of(2) {
                even_mean
            } else {
                odd_mean
            };
        }
    }

    let (_, tie_rms_s, tie_pp_s) = stats_rms_pp(&tie_raw);

    // Full-cycle periods and cycle-to-cycle jitter.
    let stride_cycle = match slope {
        CrossingSlope::Rising | CrossingSlope::Falling => 1usize,
        CrossingSlope::Both => 2usize,
    };

    let mut periods = Vec::with_capacity(m.saturating_sub(stride_cycle));
    for k in 0..(m - stride_cycle) {
        periods.push(crossings[k + stride_cycle] - crossings[k]);
    }

    let (period_mean_s, period_jitter_rms_s, period_jitter_pp_s) = stats_rms_pp(&periods);

    let mut c2c_acc = Accumulator::<f64, Neumaier>::new();
    let mut c2c_pp = 0.0_f64;
    let c2c_count = periods.len().saturating_sub(stride_cycle);

    for k in 0..c2c_count {
        let diff = periods[k + stride_cycle] - periods[k];
        c2c_acc.add(diff * diff);
        let ad = diff.abs();
        if ad > c2c_pp {
            c2c_pp = ad;
        }
    }

    let cycle_to_cycle_rms_s = if c2c_count > 0 {
        Elementary::sqrt(c2c_acc.total() / (c2c_count as f64))
    } else {
        0.0
    };

    // Overlapping Allan deviation on `TIE[k]`.
    let allan_f64 = overlapping_allan_deviation(&tie_raw, dt_edge)?;

    // First-differenced phase `dphi[k] = 2*pi*f0 * (TIE[k+1] - TIE[k])` sampled at `f_edge`.
    // Eliminates non-stationary random-walk drift across white, 1/f, 1/f^2, and 1/f^3 regimes.
    let f_edge = 1.0 / dt_edge;
    let scale_phi = TAU * carrier_freq_hz;
    let dphi: Vec<f64> = (0..(m - 1))
        .map(|k| scale_phi * (tie_raw[k + 1] - tie_raw[k]))
        .collect();

    let psd_dphi = match method {
        PhaseNoiseMethod::Welch => {
            let n_dphi = dphi.len();
            let seg_len = segment_len.unwrap_or_else(|| {
                let target = (n_dphi / 4).clamp(8, 4096);
                let pow2 = target.next_power_of_two() / 2;
                pow2.clamp(8, n_dphi)
            });

            if seg_len < 8 || seg_len > n_dphi {
                return Err(SpectralError::InvalidParameter {
                    message: format!(
                        "segment_len ({seg_len}) must lie in [8, {n_dphi}] for {} crossings",
                        m
                    ),
                });
            }

            let w_opts = WelchOptions::new(seg_len)
                .with_overlap(seg_len / 2)
                .with_window(window)
                .with_detrend(Detrend::Constant)
                .with_scaling(SpectrumScaling::Density)
                .with_sides(SpectrumSides::OneSided);

            welch(&dphi, f_edge, w_opts)?
        }
        PhaseNoiseMethod::Multitaper => {
            let mt_opts = MultitaperOptions::new(multitaper_nw)
                .with_detrend(Detrend::Constant)
                .with_scaling(SpectrumScaling::Density)
                .with_sides(SpectrumSides::OneSided);

            multitaper_psd(&dphi, f_edge, mt_opts)?
        }
    };

    // Convert `S_{dphi}(f)` to calibrated SSB `L(f) = S_{dphi}(f) / (8 * sin^2(pi * f / f_edge))`.
    let mut offset_hz = Vec::with_capacity(psd_dphi.freqs.len());
    let mut phase_noise_dbc_hz = Vec::with_capacity(psd_dphi.freqs.len());

    for (&f, &s_dphi) in psd_dphi.freqs.iter().zip(psd_dphi.values.iter()) {
        if f <= 0.0 || !f.is_finite() {
            continue;
        }

        let sin_term = Elementary::sin(PI * f / f_edge);
        let denom = 8.0 * sin_term * sin_term;
        if denom <= 1e-30 {
            continue;
        }

        let l_lin = (s_dphi / denom).max(1e-30);
        offset_hz.push(F::from_f64(f));
        phase_noise_dbc_hz.push(F::from_f64(10.0 * Elementary::log10(l_lin)));
    }

    if offset_hz.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "no positive offset frequency bins produced".into(),
        });
    }

    let integrated_rms_jitter_s = match integration_band_hz {
        Some((f_lo, f_hi)) => integrate_ssb_rms_jitter_band_s(
            &offset_hz,
            &phase_noise_dbc_hz,
            F::from_f64(carrier_freq_hz),
            F::from_f64(f_lo),
            F::from_f64(f_hi),
        )
        .ok(),
        None => integrate_ssb_rms_jitter_s(
            &offset_hz,
            &phase_noise_dbc_hz,
            F::from_f64(carrier_freq_hz),
        )
        .ok(),
    };

    let flicker_corner_hz = estimate_flicker_corner_hz(&offset_hz, &phase_noise_dbc_hz);

    Ok(TransientPhaseNoiseReport {
        carrier_freq_hz: F::from_f64(carrier_freq_hz),
        threshold: F::from_f64(threshold),
        crossing_times_s: crossings.into_iter().map(F::from_f64).collect(),
        tie_s: tie_raw.into_iter().map(F::from_f64).collect(),
        period_s: periods.into_iter().map(F::from_f64).collect(),
        tie_rms_s: F::from_f64(tie_rms_s),
        tie_pp_s: F::from_f64(tie_pp_s),
        period_mean_s: F::from_f64(period_mean_s),
        period_jitter_rms_s: F::from_f64(period_jitter_rms_s),
        period_jitter_pp_s: F::from_f64(period_jitter_pp_s),
        cycle_to_cycle_rms_s: F::from_f64(cycle_to_cycle_rms_s),
        cycle_to_cycle_pp_s: F::from_f64(c2c_pp),
        allan_deviation: allan_f64
            .into_iter()
            .map(|p| AllanPoint {
                tau_s: F::from_f64(p.tau_s),
                adev: F::from_f64(p.adev),
            })
            .collect(),
        offset_hz,
        phase_noise_dbc_hz,
        integrated_rms_jitter_s,
        flicker_corner_hz,
    })
}

/// Analyze a raw uniformly sampled oscillator transient waveform, extracting sub-sample cubic
/// threshold crossings, `TIE`, period jitter, cycle-to-cycle jitter, overlapping Allan
/// deviation, calibrated IEEE-1139 SSB phase noise `L(f)` (`dBc/Hz`), and integrated RMS jitter.
///
/// Uses a pre-whitened first-difference phase spectral estimator:
///
/// $$L(f) = \frac{1}{2} S_\phi(f) = \frac{S_{\Delta\phi}(f)}{8 \sin^2(\pi f / f_{\text{edge}})}$$
///
/// which eliminates non-stationary random-walk drift leakage for $1/f^2$ and $1/f^3$ oscillators
/// while remaining exact for white phase noise.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if options are invalid, samples are non-finite,
/// fewer than 16 threshold crossings are detected, or spectral estimation fails.
pub fn analyze_transient_phase_noise<F: Float>(
    samples: &[F],
    opts: &TransientPhaseNoiseOptions,
) -> Result<TransientPhaseNoiseReport<F>, SpectralError> {
    if samples.len() < 16 {
        return Err(SpectralError::InvalidParameter {
            message: "analyze_transient_phase_noise requires at least 16 samples".into(),
        });
    }

    if !opts.sample_rate_hz.is_finite() || opts.sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be finite and positive".into(),
        });
    }

    if let Some(f_nom) = opts.nominal_freq_hz
        && (!f_nom.is_finite() || f_nom <= 0.0)
    {
        return Err(SpectralError::InvalidParameter {
            message: "nominal_freq_hz must be finite and positive".into(),
        });
    }

    if let Some((f_lo, f_hi)) = opts.integration_band_hz
        && (!f_lo.is_finite() || !f_hi.is_finite() || f_lo <= 0.0 || f_hi <= f_lo)
    {
        return Err(SpectralError::InvalidParameter {
            message: "integration_band_hz must satisfy 0 < f_lo < f_hi".into(),
        });
    }

    let mut min_s = f64::INFINITY;
    let mut max_s = f64::NEG_INFINITY;
    for &v in samples {
        let vf = v.to_f64();
        if !vf.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "waveform samples must be finite".into(),
            });
        }
        if vf < min_s {
            min_s = vf;
        }
        if vf > max_s {
            max_s = vf;
        }
    }

    let threshold = opts
        .threshold
        .unwrap_or_else(|| f64::midpoint(min_s, max_s));
    let crossings = extract_crossings_cubic(
        samples,
        opts.sample_rate_hz,
        threshold,
        opts.slope,
        opts.hysteresis,
    )?;

    analyze_phase_noise_from_crossings(
        crossings,
        PhaseNoiseAnalysisConfig {
            threshold,
            slope: opts.slope,
            nominal_freq_hz: opts.nominal_freq_hz,
            method: opts.method,
            window: opts.window,
            segment_len: opts.segment_len,
            multitaper_nw: opts.multitaper_nw,
            integration_band_hz: opts.integration_band_hz,
        },
    )
}

/// Analyze a **non-uniform adaptive-timestep** SPICE `.tran` / `.trannoise` oscillator waveform
/// `(times_s, samples)` directly without uniform resampling, using Fritsch–Carlson monotone
/// piecewise-cubic Hermite crossing extraction ([`extract_crossings_nonuniform`]) and the
/// IEEE-1139 pre-whitened phase-noise & overlapping Allan deviation pipeline.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `times_s.len() != samples.len()`, or
/// [`SpectralError::InvalidParameter`] if options are invalid, timestamps are not strictly
/// increasing and finite, fewer than 16 crossings are detected, or spectral estimation fails.
pub fn analyze_nonuniform_phase_noise<F: Float>(
    times_s: &[F],
    samples: &[F],
    opts: &NonUniformPhaseNoiseOptions,
) -> Result<TransientPhaseNoiseReport<F>, SpectralError> {
    if times_s.len() != samples.len() {
        return Err(SpectralError::LengthMismatch {
            expected: times_s.len(),
            actual: samples.len(),
        });
    }

    if samples.len() < 16 {
        return Err(SpectralError::InvalidParameter {
            message: "analyze_nonuniform_phase_noise requires at least 16 samples".into(),
        });
    }

    if let Some(f_nom) = opts.nominal_freq_hz
        && (!f_nom.is_finite() || f_nom <= 0.0)
    {
        return Err(SpectralError::InvalidParameter {
            message: "nominal_freq_hz must be finite and positive".into(),
        });
    }

    if let Some((f_lo, f_hi)) = opts.integration_band_hz
        && (!f_lo.is_finite() || !f_hi.is_finite() || f_lo <= 0.0 || f_hi <= f_lo)
    {
        return Err(SpectralError::InvalidParameter {
            message: "integration_band_hz must satisfy 0 < f_lo < f_hi".into(),
        });
    }

    let mut min_s = f64::INFINITY;
    let mut max_s = f64::NEG_INFINITY;
    for &v in samples {
        let vf = v.to_f64();
        if !vf.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "waveform samples must be finite".into(),
            });
        }
        if vf < min_s {
            min_s = vf;
        }
        if vf > max_s {
            max_s = vf;
        }
    }

    let threshold = opts
        .threshold
        .unwrap_or_else(|| f64::midpoint(min_s, max_s));
    let crossings =
        extract_crossings_nonuniform(times_s, samples, threshold, opts.slope, opts.hysteresis)?;

    analyze_phase_noise_from_crossings(
        crossings,
        PhaseNoiseAnalysisConfig {
            threshold,
            slope: opts.slope,
            nominal_freq_hz: opts.nominal_freq_hz,
            method: opts.method,
            window: opts.window,
            segment_len: opts.segment_len,
            multitaper_nw: opts.multitaper_nw,
            integration_band_hz: opts.integration_band_hz,
        },
    )
}
