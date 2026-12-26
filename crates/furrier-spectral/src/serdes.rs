//! High-speed SerDes eye diagram folding, Clock–Data Recovery (CDR), Dual-Dirac & Q-scale
//! tail-fitted jitter decomposition (`RJ`, `DJ`, `DCD`, `PJ`, `ISI`, `TJ @ BER = 1e-12`),
//! horizontal/vertical bathtub curves, eye mask margins, and bounded-RAM streaming accumulation
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`).

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{FRAC_2_SQRT_PI, SQRT_2};

use broomstick_core::{Elementary, Float};

use crate::SpectralError;
use crate::psd::{Detrend, SpectrumScaling, WelchOptions, welch};
use crate::window::Window;

/// Configuration for SerDes eye diagram and Dual-Dirac jitter analysis.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SerdesEyeOptions {
    /// Waveform sampling frequency in Hz (`> 2 * bit_rate_bps`).
    pub sample_rate_hz: f64,

    /// Nominal symbol / bit rate in bits per second (`UI = 1 / bit_rate_bps`).
    pub bit_rate_bps: f64,

    /// Decision slicing threshold in Volts (`None` automatically selects `(v_min + v_max) / 2`).
    pub threshold: Option<f64>,

    /// Target Bit Error Rate for Total Jitter and eye opening extrapolation (default `1e-12`).
    pub target_ber: f64,

    /// Horizontal phase resolution of the folded eye histogram across `[0, 1) UI` (default `64`).
    pub eye_bins_x: usize,

    /// Vertical amplitude resolution of the folded eye histogram (default `64`).
    pub eye_bins_y: usize,

    /// Refine the exact unit interval `T_UI` via linear regression over unwrapped threshold
    /// crossings (default `true`).
    pub cdr_track_rate: bool,
}

impl SerdesEyeOptions {
    /// Create a SerDes eye & jitter configuration for `sample_rate_hz` and `bit_rate_bps`.
    #[must_use]
    pub const fn new(sample_rate_hz: f64, bit_rate_bps: f64) -> Self {
        Self {
            sample_rate_hz,
            bit_rate_bps,
            threshold: None,
            target_ber: 1e-12,
            eye_bins_x: 64,
            eye_bins_y: 64,
            cdr_track_rate: true,
        }
    }

    /// Override the slicing decision threshold in Volts.
    #[must_use]
    #[inline]
    pub const fn with_threshold(mut self, threshold: f64) -> Self {
        self.threshold = Some(threshold);
        self
    }

    /// Set the target BER for `TJ`, eye width, and eye height (e.g. `1e-12` or `1e-15`).
    #[must_use]
    #[inline]
    pub const fn with_target_ber(mut self, target_ber: f64) -> Self {
        self.target_ber = target_ber;
        self
    }

    /// Set the `(eye_bins_x, eye_bins_y)` dimensions of the folded eye density histogram.
    #[must_use]
    #[inline]
    pub const fn with_eye_bins(mut self, eye_bins_x: usize, eye_bins_y: usize) -> Self {
        self.eye_bins_x = eye_bins_x;
        self.eye_bins_y = eye_bins_y;
        self
    }

    /// Enable or disable CDR frequency-offset regression (default `true`).
    #[must_use]
    #[inline]
    pub const fn with_cdr_track_rate(mut self, cdr_track_rate: bool) -> Self {
        self.cdr_track_rate = cdr_track_rate;
        self
    }
}

/// One sample `(position, ber)` on a horizontal (`UI`) or vertical (`V`) SerDes bathtub curve.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BathtubPoint {
    /// Sampling position (`UI` in `[0, 1]` for horizontal bathtub; Volts for vertical bathtub).
    pub position: f64,

    /// Extrapolated Bit Error Rate at `position` (`in [0, 0.5]`).
    pub ber: f64,
}

/// Rectangular compliance eye mask centered at `(0.5 UI, center_v)`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EyeMask {
    /// Required minimum horizontal opening in Unit Intervals (`UI`).
    pub width_ui: f64,

    /// Required minimum vertical opening in Volts.
    pub height_v: f64,

    /// Vertical mask center voltage in Volts.
    pub center_v: f64,
}

/// Horizontal and vertical eye mask compliance margin report.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EyeMaskMargin {
    /// Excess horizontal opening `(eye_width_ui - mask.width_ui)` (`>= 0` passes).
    pub horizontal_margin_ui: f64,

    /// Excess vertical opening `(eye_height_v - mask.height_v)` (`>= 0` passes).
    pub vertical_margin_v: f64,

    /// `true` iff both horizontal and vertical margins are non-negative and the mask voltage band
    /// fits inside the open eye at `target_ber`.
    pub passed: bool,
}

/// Dual-Dirac & Q-scale jitter decomposition extracted from SerDes threshold crossings.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct JitterDecomposition {
    /// Unbounded Gaussian RMS Random Jitter (`σ_RJ`) in seconds.
    pub rj_rms_s: f64,

    /// Unbounded Gaussian RMS Random Jitter (`σ_RJ`) in Unit Intervals (`UI`).
    pub rj_rms_ui: f64,

    /// Dual-Dirac Deterministic Jitter (`DJ_δδ = μ_R - μ_L`) in seconds.
    pub dj_dd_s: f64,

    /// Dual-Dirac Deterministic Jitter (`DJ_δδ`) in Unit Intervals (`UI`).
    pub dj_dd_ui: f64,

    /// Duty-Cycle Distortion (`|mean(TIE_rise) - mean(TIE_fall)|`) in seconds.
    pub dcd_s: f64,

    /// Periodic Jitter peak-to-peak (`PJ_pp`) estimated from coherent TIE spectral peaks in seconds.
    pub pj_pp_s: f64,

    /// Residual Intersymbol Interference / Data-Dependent Jitter estimate in seconds.
    pub isi_pp_s: f64,

    /// Total Jitter at `target_ber`: `TJ(BER) = DJ_δδ + 2 * Q(BER) * RJ` in seconds.
    pub tj_at_ber_s: f64,

    /// Total Jitter at `target_ber` in Unit Intervals (`UI`).
    pub tj_at_ber_ui: f64,

    /// Target BER used for `tj_at_ber_s`.
    pub target_ber: f64,

    /// One-sided Gaussian Q-factor `Q(target_ber) = sqrt(2) * erfc^-1(2 * BER)`.
    pub q_factor: f64,

    /// Left Dual-Dirac Gaussian lobe mean `μ_L` in seconds (relative to ideal edge at `0`).
    pub mu_left_s: f64,

    /// Right Dual-Dirac Gaussian lobe mean `μ_R` in seconds (relative to ideal edge at `0`).
    pub mu_right_s: f64,

    /// Total threshold crossings analyzed.
    pub num_crossings: usize,

    /// Number of rising threshold crossings analyzed.
    pub rising_crossings: usize,

    /// Number of falling threshold crossings analyzed.
    pub falling_crossings: usize,
}

/// Complete SerDes eye diagram, Dual-Dirac jitter decomposition, and bathtub report.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SerdesEyeReport {
    /// Recovered unit interval `T_UI` in seconds.
    pub ui_s: f64,

    /// Slicing decision threshold in Volts.
    pub threshold: f64,

    /// Extrapolated horizontal eye width at `target_ber` in seconds.
    pub eye_width_s: f64,

    /// Extrapolated horizontal eye width at `target_ber` in `UI` (`max(0, 1 - tj_at_ber_ui)`).
    pub eye_width_ui: f64,

    /// Extrapolated vertical eye height at `target_ber` around the eye center (`0.5 UI`) in Volts.
    pub eye_height_v: f64,

    /// Mean logic-1 voltage level sampled near the eye center (`0.5 UI`).
    pub v_high_mean: f64,

    /// Mean logic-0 voltage level sampled near the eye center (`0.5 UI`).
    pub v_low_mean: f64,

    /// Logic-1 RMS noise/ISI standard deviation near the eye center.
    pub v_high_sigma: f64,

    /// Logic-0 RMS noise/ISI standard deviation near the eye center.
    pub v_low_sigma: f64,

    /// Full Dual-Dirac & Q-scale jitter decomposition.
    pub jitter: JitterDecomposition,

    /// Horizontal bathtub curve `BER(phase_ui)` across `[0, 1] UI`.
    pub horizontal_bathtub: Vec<BathtubPoint>,

    /// Vertical bathtub curve `BER(v)` across `[v_min, v_max]`.
    pub vertical_bathtub: Vec<BathtubPoint>,

    /// Row-major (`eye_bins_y * eye_bins_x`) folded eye hit-count density histogram.
    pub eye_histogram: Vec<u32>,

    /// Horizontal bin count of `eye_histogram`.
    pub eye_bins_x: usize,

    /// Vertical bin count of `eye_histogram`.
    pub eye_bins_y: usize,

    /// Minimum voltage mapped to row `0` of `eye_histogram`.
    pub v_min: f64,

    /// Maximum voltage mapped to row `eye_bins_y - 1` of `eye_histogram`.
    pub v_max: f64,
}

impl SerdesEyeReport {
    /// Evaluate horizontal and vertical margin against a compliance [`EyeMask`].
    #[must_use]
    pub fn mask_margin(&self, mask: &EyeMask) -> EyeMaskMargin {
        let q = self.jitter.q_factor;
        let open_top = self.v_high_mean - q * self.v_high_sigma;
        let open_bot = self.v_low_mean + q * self.v_low_sigma;

        let mask_top = mask.center_v + 0.5 * mask.height_v;
        let mask_bot = mask.center_v - 0.5 * mask.height_v;

        let horiz_margin = self.eye_width_ui - mask.width_ui;
        let top_clearance = open_top - mask_top;
        let bot_clearance = mask_bot - open_bot;
        let vert_margin =
            (top_clearance.min(bot_clearance) * 2.0).min(self.eye_height_v - mask.height_v);

        EyeMaskMargin {
            horizontal_margin_ui: horiz_margin,
            vertical_margin_v: vert_margin,
            passed: horiz_margin >= 0.0 && top_clearance >= 0.0 && bot_clearance >= 0.0,
        }
    }
}

/// Compute the complementary error function `erfc(x) = (2 / sqrt(pi)) * integral_x^inf exp(-t^2) dt`
/// to full double precision (`< 1e-14` relative error across all finite `x`, including deep SerDes
/// BER tails up to `x = 10`).
#[must_use]
pub fn erfc_exact(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    if x < 0.0 {
        return 2.0 - erfc_exact(-x);
    }

    if x == 0.0 {
        return 1.0;
    }

    if x > 27.0 {
        return 0.0;
    }

    // Power series for erf(x) when x < 2.2; continued fraction for erfc(x) when x >= 2.2.
    if x < 2.2 {
        let x2 = x * x;
        let mut term = x;
        let mut sum = term;

        for k in 1..=80 {
            term *= -x2 / (k as f64);
            let contrib = term / ((2 * k + 1) as f64);
            sum += contrib;
            if contrib.abs() <= sum.abs() * 1e-16 {
                break;
            }
        }

        (1.0 - FRAC_2_SQRT_PI * sum).clamp(0.0, 1.0)
    } else {
        // Lentz continued fraction for erfc(x) = (exp(-x^2) / (sqrt(pi) * x)) * CF:
        //   1 / (x + (1/2) / (x + (2/2) / (x + (3/2) / ...)))
        // Equivalent form: erfc(x) = exp(-x^2) / sqrt(pi) * (1 / (x + 0.5 / (x + 1.0 / (x + 1.5 / ...))))
        let tiny = 1e-300_f64;
        let mut b = x;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;

        for k in 1..=120 {
            let a = 0.5 * (k as f64);
            b = x;
            d = b + a * d;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + a / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-15 {
                break;
            }
        }

        let pref = Elementary::exp(-x * x) * (0.5 * FRAC_2_SQRT_PI);
        (pref * h).max(0.0)
    }
}

/// Convert a one-sided Gaussian Q-factor `q` to Bit Error Rate `BER = 0.5 * erfc(q / sqrt(2))`.
#[must_use]
#[inline]
pub fn ber_from_q_factor(q: f64) -> f64 {
    0.5 * erfc_exact(q / SQRT_2)
}

/// Compute the one-sided Gaussian Q-factor `Q(ber) = sqrt(2) * erfc^-1(2 * ber)` solving
/// `0.5 * erfc(Q / sqrt(2)) == ber` to `< 1e-13` relative accuracy.
///
/// For standard SerDes sign-off `ber = 1e-12`, `q_factor_from_ber(1e-12) ≈ 7.0344838`
/// (`2 * Q(1e-12) ≈ 14.0689675`).
///
/// ```rust
/// use furrier_spectral::{ber_from_q_factor, q_factor_from_ber};
///
/// let q = q_factor_from_ber(1e-12).unwrap();
/// assert!((q - 7.034_483_77).abs() < 1e-6);
/// assert!((ber_from_q_factor(q) - 1e-12).abs() < 1e-22);
/// ```
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `ber` is non-finite or not strictly inside
/// `(0.0, 0.5)`.
pub fn q_factor_from_ber(ber: f64) -> Result<f64, SpectralError> {
    if !ber.is_finite() || ber <= 0.0 || ber >= 0.5 {
        return Err(SpectralError::InvalidParameter {
            message: format!("ber must lie strictly inside (0, 0.5), got {ber}"),
        });
    }

    // Initial asymptotic estimate: Q ≈ sqrt(-2 * ln(ber * sqrt(2*pi))) refined by Newton-Halley
    // in log-BER space (monotone and quadratic even at ber = 1e-30!).
    let t = Elementary::sqrt(-2.0 * Elementary::ln(ber));
    let mut q = t
        - (2.515_517 + 0.802_853 * t + 0.010_328 * t * t)
            / (1.0 + 1.432_788 * t + 0.189_269 * t * t + 0.001_308 * t * t * t);
    q = q.max(1e-6);

    let target_ln = Elementary::ln(ber);
    let inv_sqrt_2pi = 0.5 * FRAC_2_SQRT_PI / SQRT_2;

    for _ in 0..16 {
        let f_ber = ber_from_q_factor(q);
        if f_ber <= 0.0 {
            q *= 0.9;
            continue;
        }

        // Work on `g(q) = ln(BER(q)) - ln(target)` whose derivative is
        // `g'(q) = -pdf(q) / BER(q)` (never underflows or stalls in extreme tails!).
        let g = Elementary::ln(f_ber) - target_ln;
        let pdf = inv_sqrt_2pi * Elementary::exp(-0.5 * q * q);
        let g_prime = -pdf / f_ber;

        let step = g / g_prime;
        q -= step;

        if step.abs() <= q.abs() * 1e-14 {
            break;
        }
    }

    Ok(q)
}

/// Analyze a real-valued SerDes transient waveform, performing CDR clock recovery, UI eye folding,
/// Dual-Dirac + Q-scale jitter decomposition (`RJ`, `DJ`, `DCD`, `PJ`, `ISI`, `TJ @ target_ber`),
/// and horizontal/vertical bathtub curve extraction.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `samples` is too short, contains non-finite
/// values, options are invalid, or fewer than 16 threshold crossings are present.
pub fn analyze_serdes_eye<F: Float>(
    samples: &[F],
    opts: &SerdesEyeOptions,
) -> Result<SerdesEyeReport, SpectralError> {
    validate_serdes_options(opts)?;

    if samples.len() < 16 {
        return Err(SpectralError::InvalidParameter {
            message: "analyze_serdes_eye requires at least 16 samples".into(),
        });
    }

    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;

    for &s in samples {
        let v = s.to_f64();
        if !v.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "SerDes waveform contains non-finite samples".into(),
            });
        }
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }

    if (v_max - v_min).abs() <= 1e-15 {
        return Err(SpectralError::InvalidParameter {
            message: "SerDes waveform is flat (zero eye swing)".into(),
        });
    }

    let threshold = opts
        .threshold
        .unwrap_or_else(|| f64::midpoint(v_min, v_max));

    let mut acc = SerdesEyeAccumulator::new(opts, threshold, v_min, v_max)?;
    acc.push_chunk(samples)?;
    acc.finish()
}

/// Bounded-memory streaming SerDes eye and jitter accumulator usable over arbitrarily long
/// (`100M+`-sample) out-of-core waveforms.
///
/// Tracks threshold crossings (keeping a bounded reservoir for Dual-Dirac tail fitting if the
/// crossing count exceeds the reservoir cap), running Welford moments for vertical logic-0 /
/// logic-1 distributions at the eye center, and the folded `eye_bins_y x eye_bins_x` histogram.
#[derive(Clone, Debug)]
pub struct SerdesEyeAccumulator {
    opts: SerdesEyeOptions,
    threshold: f64,
    v_min: f64,
    v_max: f64,
    dt: f64,
    nominal_ui: f64,
    sample_index: u64,
    prev_sample: Option<f64>,
    // Unwrapped crossing state
    first_crossing_s: Option<f64>,
    last_crossing_s: f64,
    last_ui_index: i64,
    // Online CDR linear regression sums (t_k vs n_k)
    cdr_count: u64,
    cdr_sum_n: f64,
    cdr_sum_t: f64,
    cdr_sum_nn: f64,
    cdr_sum_nt: f64,
    // Bounded crossing reservoir `(ui_index, time_s, is_rising)` for Dual-Dirac + PJ analysis
    crossings: Vec<(i64, f64, bool)>,
    max_stored_crossings: usize,
    total_crossings: usize,
    rising_crossings: usize,
    falling_crossings: usize,
    rng_state: u64,
    // Streaming eye histogram & eye-center voltage Welford accumulators (using nominal/initial lock)
    eye_histogram: Vec<u32>,
    v_high_count: u64,
    v_high_mean: f64,
    v_high_m2: f64,
    v_low_count: u64,
    v_low_mean: f64,
    v_low_m2: f64,
}

impl SerdesEyeAccumulator {
    /// Construct a streaming SerDes eye accumulator with known `threshold` and histogram bounds
    /// `[v_min, v_max]`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `opts`, `threshold`, or `[v_min, v_max]` is
    /// invalid.
    pub fn new(
        opts: &SerdesEyeOptions,
        threshold: f64,
        v_min: f64,
        v_max: f64,
    ) -> Result<Self, SpectralError> {
        validate_serdes_options(opts)?;

        if !threshold.is_finite() || !v_min.is_finite() || !v_max.is_finite() || v_max <= v_min {
            return Err(SpectralError::InvalidParameter {
                message: "SerdesEyeAccumulator requires finite threshold and v_min < v_max".into(),
            });
        }

        let hist_len = opts
            .eye_bins_x
            .checked_mul(opts.eye_bins_y)
            .ok_or(furrier_core::FftError::SizeOverflow)?;

        Ok(Self {
            opts: opts.clone(),
            threshold,
            v_min,
            v_max,
            dt: 1.0 / opts.sample_rate_hz,
            nominal_ui: 1.0 / opts.bit_rate_bps,
            sample_index: 0,
            prev_sample: None,
            first_crossing_s: None,
            last_crossing_s: 0.0,
            last_ui_index: 0,
            cdr_count: 0,
            cdr_sum_n: 0.0,
            cdr_sum_t: 0.0,
            cdr_sum_nn: 0.0,
            cdr_sum_nt: 0.0,
            crossings: Vec::new(),
            max_stored_crossings: 65_536,
            total_crossings: 0,
            rising_crossings: 0,
            falling_crossings: 0,
            rng_state: 0x5E2D_E500_0001_u64,
            eye_histogram: vec![0u32; hist_len],
            v_high_count: 0,
            v_high_mean: 0.0,
            v_high_m2: 0.0,
            v_low_count: 0,
            v_low_mean: 0.0,
            v_low_m2: 0.0,
        })
    }

    /// Cap the internal crossing reservoir length (default `65_536`) to enforce a hard RAM ceiling
    /// on multi-million-UI streams.
    #[must_use]
    pub fn with_max_stored_crossings(mut self, max_stored_crossings: usize) -> Self {
        self.max_stored_crossings = max_stored_crossings.max(256);
        self
    }

    /// Total number of waveform samples ingested so far.
    #[must_use]
    #[inline]
    pub const fn samples_seen(&self) -> u64 {
        self.sample_index
    }

    /// Total number of threshold crossings detected so far.
    #[must_use]
    #[inline]
    pub const fn crossings_seen(&self) -> usize {
        self.total_crossings
    }

    /// Ingest the next contiguous chunk of SerDes waveform samples.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if any sample is non-finite.
    pub fn push_chunk<F: Float>(&mut self, chunk: &[F]) -> Result<(), SpectralError> {
        let th = self.threshold;
        let inv_span_v = 1.0 / (self.v_max - self.v_min);
        let nx = self.opts.eye_bins_x;
        let ny = self.opts.eye_bins_y;

        for &sample in chunk {
            let v = sample.to_f64();
            if !v.is_finite() {
                return Err(SpectralError::InvalidParameter {
                    message: "SerDes waveform chunk contains non-finite samples".into(),
                });
            }

            let t_now = (self.sample_index as f64) * self.dt;

            if let Some(prev) = self.prev_sample {
                let d0 = prev - th;
                let d1 = v - th;

                let rising = d0 <= 0.0 && d1 > 0.0;
                let falling = d0 >= 0.0 && d1 < 0.0;

                if rising || falling {
                    let frac = if (d1 - d0).abs() > 1e-30 {
                        (-d0 / (d1 - d0)).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let t_cross = (((self.sample_index - 1) as f64) + frac) * self.dt;
                    self.record_crossing(t_cross, rising);
                }
            }

            // Fold sample into the eye diagram once the first edge phase anchor is locked.
            if let Some(t0) = self.first_crossing_s {
                let ui_now = self.current_ui_estimate();
                let mut phase = (t_now - t0) / ui_now;
                phase -= Float::floor(phase);

                let ix = ((phase * (nx as f64)) as usize).min(nx - 1);
                let norm_v = ((v - self.v_min) * inv_span_v).clamp(0.0, 1.0);
                let iy = ((norm_v * ((ny - 1) as f64)) as usize).min(ny - 1);

                let slot = &mut self.eye_histogram[iy * nx + ix];
                *slot = slot.saturating_add(1);

                // Sample vertical eye distribution inside the central 10% window `[0.45, 0.55] UI`.
                if (0.45..=0.55).contains(&phase) {
                    if v >= th {
                        self.v_high_count += 1;
                        let delta = v - self.v_high_mean;
                        self.v_high_mean += delta / (self.v_high_count as f64);
                        let delta2 = v - self.v_high_mean;
                        self.v_high_m2 += delta * delta2;
                    } else {
                        self.v_low_count += 1;
                        let delta = v - self.v_low_mean;
                        self.v_low_mean += delta / (self.v_low_count as f64);
                        let delta2 = v - self.v_low_mean;
                        self.v_low_m2 += delta * delta2;
                    }
                }
            }

            self.prev_sample = Some(v);
            self.sample_index += 1;
        }

        Ok(())
    }

    fn current_ui_estimate(&self) -> f64 {
        if !self.opts.cdr_track_rate || self.cdr_count < 8 {
            return self.nominal_ui;
        }

        let n = self.cdr_count as f64;
        let denom = n * self.cdr_sum_nn - self.cdr_sum_n * self.cdr_sum_n;
        if denom.abs() > 1e-12 {
            let ui = (n * self.cdr_sum_nt - self.cdr_sum_n * self.cdr_sum_t) / denom;
            if ui > 0.5 * self.nominal_ui && ui < 1.5 * self.nominal_ui {
                return ui;
            }
        }

        self.nominal_ui
    }

    fn record_crossing(&mut self, t_cross: f64, is_rising: bool) {
        let ui_idx = if let Some(t0) = self.first_crossing_s {
            let ui_est = self.current_ui_estimate();
            let delta_ui = Float::round((t_cross - self.last_crossing_s) / ui_est) as i64;
            if delta_ui <= 0 {
                // Reject sub-UI glitch re-crossing on the same edge.
                return;
            }
            let next_idx = self.last_ui_index + delta_ui;
            self.last_crossing_s = t_cross;
            self.last_ui_index = next_idx;
            let _ = t0;
            next_idx
        } else {
            self.first_crossing_s = Some(t_cross);
            self.last_crossing_s = t_cross;
            self.last_ui_index = 0;
            0
        };

        // Shift time origin to `first_crossing_s` so regression sums stay well-conditioned even
        // on long captures.
        let t_rel = t_cross - self.first_crossing_s.unwrap_or(0.0);
        let nf = ui_idx as f64;

        self.cdr_count += 1;
        self.cdr_sum_n += nf;
        self.cdr_sum_t += t_rel;
        self.cdr_sum_nn += nf * nf;
        self.cdr_sum_nt += nf * t_rel;

        self.total_crossings += 1;
        if is_rising {
            self.rising_crossings += 1;
        } else {
            self.falling_crossings += 1;
        }

        if self.crossings.len() < self.max_stored_crossings {
            self.crossings.push((ui_idx, t_rel, is_rising));
        } else {
            // Algorithm R reservoir sampling preserves exact marginal TIE distribution & tails
            // under a hard RAM ceiling.
            self.rng_state = self
                .rng_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let slot = (self.rng_state as usize) % self.total_crossings;
            if slot < self.max_stored_crossings {
                self.crossings[slot] = (ui_idx, t_rel, is_rising);
            }
        }
    }

    /// Finalize accumulated eye statistics and compute the complete [`SerdesEyeReport`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if fewer than 16 threshold crossings were
    /// observed.
    pub fn finish(self) -> Result<SerdesEyeReport, SpectralError> {
        if self.total_crossings < 16 || self.crossings.len() < 16 {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "SerDes eye analysis requires at least 16 crossings, found {}",
                    self.total_crossings
                ),
            });
        }

        // Recover exact CDR slope `ui_s` and phase intercept `t_offset` from all observed edges.
        let n_cdr = self.cdr_count as f64;
        let ui_s = if self.opts.cdr_track_rate {
            let denom = n_cdr * self.cdr_sum_nn - self.cdr_sum_n * self.cdr_sum_n;
            if denom.abs() > 1e-12 {
                (n_cdr * self.cdr_sum_nt - self.cdr_sum_n * self.cdr_sum_t) / denom
            } else {
                self.nominal_ui
            }
        } else {
            self.nominal_ui
        };

        let t_offset = (self.cdr_sum_t - ui_s * self.cdr_sum_n) / n_cdr;

        // Compute Time Interval Error (TIE) for every stored crossing.
        let mut tie_all = Vec::with_capacity(self.crossings.len());
        let mut rise_sum = 0.0_f64;
        let mut rise_cnt = 0usize;
        let mut fall_sum = 0.0_f64;
        let mut fall_cnt = 0usize;

        for &(ui_idx, t_rel, is_rising) in &self.crossings {
            let mut tie = t_rel - (t_offset + (ui_idx as f64) * ui_s);

            // Wrap into [-0.5 * ui_s, +0.5 * ui_s).
            tie -= Float::round(tie / ui_s) * ui_s;
            tie_all.push(tie);

            if is_rising {
                rise_sum += tie;
                rise_cnt += 1;
            } else {
                fall_sum += tie;
                fall_cnt += 1;
            }
        }

        let rise_mean = if rise_cnt > 0 {
            rise_sum / (rise_cnt as f64)
        } else {
            0.0
        };
        let fall_mean = if fall_cnt > 0 {
            fall_sum / (fall_cnt as f64)
        } else {
            0.0
        };
        let dcd_s = if rise_cnt > 0 && fall_cnt > 0 {
            (rise_mean - fall_mean).abs()
        } else {
            0.0
        };

        // Remove rising/falling DCD bias before spectral PJ extraction so alternating edge
        // duty-cycle distortion does not masquerade as periodic jitter.
        let tie_no_dcd: Vec<f64> = tie_all
            .iter()
            .zip(self.crossings.iter())
            .map(|(&tie, &(_, _, is_rising))| tie - if is_rising { rise_mean } else { fall_mean })
            .collect();

        // Estimate Periodic Jitter (PJ) peak-to-peak from coherent spectral peaks in the TIE sequence.
        let pj_pp_s = estimate_periodic_jitter_pp(&tie_no_dcd);

        // Fit Dual-Dirac parameters `(mu_left, mu_right, rj_rms)` via cumulant initialization +
        // Q-scale CDF tail optimization.
        let (mu_left_s, mu_right_s, rj_rms_s) = fit_dual_dirac_q_scale(&tie_all)?;
        let dj_dd_s = (mu_right_s - mu_left_s).max(0.0);

        // Decompose ISI as residual deterministic jitter beyond DCD and PJ.
        let isi_pp_s = (dj_dd_s - dcd_s - pj_pp_s).max(0.0);

        let q_factor = q_factor_from_ber(self.opts.target_ber)?;
        let tj_at_ber_s = dj_dd_s + 2.0 * q_factor * rj_rms_s;
        let tj_at_ber_ui = tj_at_ber_s / ui_s;

        let eye_width_ui = (1.0 - tj_at_ber_ui).max(0.0);
        let eye_width_s = eye_width_ui * ui_s;

        let v_high_mean = if self.v_high_count > 0 {
            self.v_high_mean
        } else {
            self.v_max
        };
        let v_low_mean = if self.v_low_count > 0 {
            self.v_low_mean
        } else {
            self.v_min
        };
        let v_high_sigma = if self.v_high_count > 1 {
            Elementary::sqrt(self.v_high_m2 / ((self.v_high_count - 1) as f64))
        } else {
            0.0
        };
        let v_low_sigma = if self.v_low_count > 1 {
            Elementary::sqrt(self.v_low_m2 / ((self.v_low_count - 1) as f64))
        } else {
            0.0
        };

        let eye_height_v =
            ((v_high_mean - v_low_mean) - q_factor * (v_high_sigma + v_low_sigma)).max(0.0);

        // Build horizontal bathtub curve `BER(tau)` across `[0, 1] UI`.
        let mu_r_ui = mu_right_s / ui_s;
        let mu_l_ui = mu_left_s / ui_s;
        let rj_ui = rj_rms_s / ui_s;
        let n_h_pts = 101usize;
        let mut horizontal_bathtub = Vec::with_capacity(n_h_pts);

        for i in 0..n_h_pts {
            let pos = (i as f64) / ((n_h_pts - 1) as f64);
            let ber = if rj_ui > 1e-15 {
                let b_left = ber_from_q_factor((pos - mu_r_ui) / rj_ui);
                let b_right = ber_from_q_factor(((1.0 + mu_l_ui) - pos) / rj_ui);
                (b_left + b_right).clamp(0.0, 0.5)
            } else if pos > mu_r_ui && pos < 1.0 + mu_l_ui {
                0.0
            } else {
                0.5
            };
            horizontal_bathtub.push(BathtubPoint { position: pos, ber });
        }

        // Build vertical bathtub curve `BER(v)` across `[v_min, v_max]`.
        let n_v_pts = 101usize;
        let mut vertical_bathtub = Vec::with_capacity(n_v_pts);

        for i in 0..n_v_pts {
            let v = self.v_min + ((i as f64) / ((n_v_pts - 1) as f64)) * (self.v_max - self.v_min);
            let b_hi = if v_high_sigma > 1e-15 {
                ber_from_q_factor((v_high_mean - v) / v_high_sigma)
            } else if v < v_high_mean {
                0.0
            } else {
                0.5
            };
            let b_lo = if v_low_sigma > 1e-15 {
                ber_from_q_factor((v - v_low_mean) / v_low_sigma)
            } else if v > v_low_mean {
                0.0
            } else {
                0.5
            };
            vertical_bathtub.push(BathtubPoint {
                position: v,
                ber: (b_hi + b_lo).clamp(0.0, 0.5),
            });
        }

        let jitter = JitterDecomposition {
            rj_rms_s,
            rj_rms_ui: rj_ui,
            dj_dd_s,
            dj_dd_ui: dj_dd_s / ui_s,
            dcd_s,
            pj_pp_s,
            isi_pp_s,
            tj_at_ber_s,
            tj_at_ber_ui,
            target_ber: self.opts.target_ber,
            q_factor,
            mu_left_s,
            mu_right_s,
            num_crossings: self.total_crossings,
            rising_crossings: self.rising_crossings,
            falling_crossings: self.falling_crossings,
        };

        Ok(SerdesEyeReport {
            ui_s,
            threshold: self.threshold,
            eye_width_s,
            eye_width_ui,
            eye_height_v,
            v_high_mean,
            v_low_mean,
            v_high_sigma,
            v_low_sigma,
            jitter,
            horizontal_bathtub,
            vertical_bathtub,
            eye_histogram: self.eye_histogram,
            eye_bins_x: self.opts.eye_bins_x,
            eye_bins_y: self.opts.eye_bins_y,
            v_min: self.v_min,
            v_max: self.v_max,
        })
    }
}

/// Fit Dual-Dirac parameters `(mu_left, mu_right, rj_rms)` directly to the empirical TIE sample
/// vector using 4th-cumulant initialization followed by Q-scale CDF least-squares refinement.
///
/// Exact in both the pure-Gaussian limit (`DJ = 0, RJ = σ`) and the bimodal Dual-Dirac limit
/// (`DJ = μ_R - μ_L > 0, RJ = σ > 0`).
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `tie` has fewer than 16 finite samples.
pub fn fit_dual_dirac_q_scale(tie: &[f64]) -> Result<(f64, f64, f64), SpectralError> {
    if tie.len() < 16 {
        return Err(SpectralError::InvalidParameter {
            message: "Dual-Dirac fitting requires at least 16 TIE samples".into(),
        });
    }

    let mut sorted = tie.to_vec();
    for &v in &sorted {
        if !v.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "TIE samples must be finite".into(),
            });
        }
    }
    sorted.sort_by(f64::total_cmp);

    let n = sorted.len() as f64;
    let mean: f64 = sorted.iter().sum::<f64>() / n;

    let mut m2 = 0.0_f64;
    let mut m4 = 0.0_f64;
    for &e in &sorted {
        let d = e - mean;
        let d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }

    let var = m2 / n;
    if var <= 1e-36 {
        return Ok((mean, mean, 0.0));
    }

    let std_total = Elementary::sqrt(var);
    let mu4 = m4 / n;
    let kappa4 = mu4 - 3.0 * var * var;

    // Exact Dual-Dirac 4th cumulant identity: `kappa_4 = -2 * delta^4` where `delta = DJ / 2`.
    let delta0 = if kappa4 < 0.0 {
        Elementary::powf(-0.5 * kappa4, 0.25).min(0.99 * std_total)
    } else {
        0.0
    };
    let sigma0 = Elementary::sqrt((var - delta0 * delta0).max(1e-12 * var));

    // Subsample up to 256 quantiles weighted toward both tails (`F` in `[0.002, 0.998]`) so
    // Q-scale CDF fitting emphasizes the Gaussian tail slope (`RJ`) and Dual-Dirac separation (`DJ`).
    let m_len = sorted.len();
    let mut q_pts: Vec<(f64, f64, f64)> = Vec::new(); // (x_norm, q_obs, weight)

    let target_probs = [
        0.002, 0.004, 0.007, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.14, 0.20, 0.30,
        0.40, 0.50, 0.60, 0.70, 0.80, 0.86, 0.90, 0.92, 0.94, 0.96, 0.97, 0.98, 0.985, 0.99, 0.993,
        0.996, 0.998,
    ];

    for &p in &target_probs {
        let idx_f = p * (m_len as f64) - 0.5;
        if idx_f < 1.0 || idx_f > (m_len as f64) - 2.0 {
            continue;
        }

        let lo = Float::floor(idx_f) as usize;
        let frac = idx_f - (lo as f64);
        let x_val = sorted[lo] + frac * (sorted[lo + 1] - sorted[lo]);
        let x_norm = (x_val - mean) / std_total;

        let q_obs = signed_probit(p)?;
        // Weight tails higher (1 + 0.5 * |q_obs|) to pin down asymptotic RJ slope accurately.
        let w = 1.0 + 0.5 * q_obs.abs();
        q_pts.push((x_norm, q_obs, w));
    }

    // Coordinate / Nelder-style grid + golden refinement over normalized `(mu_l, mu_r, sigma)`
    // minimizing weighted Q-scale residual `sum w * (q_obs - probit(F_DD(x; mu_l, mu_r, sigma)))^2`.
    let mut best_mu_l = -delta0 / std_total;
    let mut best_mu_r = delta0 / std_total;
    let mut best_sigma = (sigma0 / std_total).max(0.05);
    let mut best_loss = dual_dirac_q_loss(&q_pts, best_mu_l, best_mu_r, best_sigma);

    // Also test the pure-Gaussian hypothesis (`delta = 0, sigma = 1.0`) as a competing seed.
    let gauss_loss = dual_dirac_q_loss(&q_pts, 0.0, 0.0, 1.0);
    if gauss_loss < best_loss {
        best_mu_l = 0.0;
        best_mu_r = 0.0;
        best_sigma = 1.0;
        best_loss = gauss_loss;
    }

    let mut step = 0.25_f64;
    for _ in 0..14 {
        let mut improved = true;

        while improved {
            improved = false;

            // Adjust `delta = (mu_r - mu_l)/2`, `center = (mu_r + mu_l)/2`, `sigma`.
            let center = f64::midpoint(best_mu_l, best_mu_r);
            let delta = 0.5 * (best_mu_r - best_mu_l);

            let d_up = (delta + step).min(0.99);
            let d_dn = (delta - step).clamp(0.0, 0.99);
            let candidates = [
                (center, (delta + step).min(1.5), best_sigma),
                (center, (delta - step).max(0.0), best_sigma),
                (center + 0.5 * step, delta, best_sigma),
                (center - 0.5 * step, delta, best_sigma),
                (center, delta, (best_sigma + step).min(1.5)),
                (center, delta, (best_sigma - step).max(0.02)),
                // Coupled variance-preserving move: increase delta, decrease sigma.
                (
                    center,
                    (delta + step).min(1.5),
                    Elementary::sqrt((1.0 - d_up * d_up).max(0.02)),
                ),
                (
                    center,
                    (delta - step).max(0.0),
                    Elementary::sqrt((1.0 - d_dn * d_dn).max(0.02)),
                ),
            ];

            for (c, d, s) in candidates {
                let ml = c - d;
                let mr = c + d;
                let loss = dual_dirac_q_loss(&q_pts, ml, mr, s);
                if loss + 1e-12 < best_loss {
                    best_loss = loss;
                    best_mu_l = ml;
                    best_mu_r = mr;
                    best_sigma = s;
                    improved = true;
                }
            }
        }

        step *= 0.5;
    }

    let mu_left_s = mean + best_mu_l * std_total;
    let mu_right_s = mean + best_mu_r * std_total;
    let rj_rms_s = best_sigma * std_total;

    Ok((mu_left_s, mu_right_s, rj_rms_s))
}

fn dual_dirac_q_loss(q_pts: &[(f64, f64, f64)], mu_l: f64, mu_r: f64, sigma: f64) -> f64 {
    let inv_s = 1.0 / (sigma * SQRT_2);
    let mut loss = 0.0_f64;

    for &(x, q_obs, w) in q_pts {
        let f_l = 0.5 * erfc_exact(-(x - mu_l) * inv_s);
        let f_r = 0.5 * erfc_exact(-(x - mu_r) * inv_s);
        let f_dd = f64::midpoint(f_l, f_r).clamp(1e-15, 1.0 - 1e-15);

        if let Ok(q_pred) = signed_probit(f_dd) {
            let diff = q_obs - q_pred;
            loss += w * diff * diff;
        }
    }

    loss
}

/// Signed inverse standard normal CDF `Phi^-1(p)` for `p ∈ (0, 1)`.
fn signed_probit(p: f64) -> Result<f64, SpectralError> {
    if (p - 0.5).abs() < 1e-15 {
        return Ok(0.0);
    }

    if p < 0.5 {
        Ok(-q_factor_from_ber(p)?)
    } else {
        Ok(q_factor_from_ber(1.0 - p)?)
    }
}

/// Estimate peak-to-peak Periodic Jitter (`PJ_pp`) from coherent tonal spikes in the TIE sequence.
fn estimate_periodic_jitter_pp(tie: &[f64]) -> f64 {
    let n = tie.len();
    if n < 64 {
        return 0.0;
    }

    let seg_len = (n / 4).clamp(64, 1024).next_power_of_two().min(n);
    let opts = WelchOptions::new(seg_len)
        .with_window(Window::Hann)
        .with_detrend(Detrend::Constant)
        .with_scaling(SpectrumScaling::Density);

    let Ok(report) = welch(tie, 1.0, opts) else {
        return 0.0;
    };

    if report.values.len() < 8 {
        return 0.0;
    }

    // Robust noise floor estimate via median of interior PSD bins.
    let mut sorted_p: Vec<f64> = report.values[2..report.values.len() - 1].to_vec();
    sorted_p.sort_by(f64::total_cmp);
    let floor = sorted_p[sorted_p.len() / 2].max(1e-36);

    // Integrate excess PSD (`S(f) * df`) over tonal peaks exceeding the median floor by > 16x (+12 dB).
    let df = 1.0 / (seg_len as f64);
    let spike_threshold = 16.0 * floor;
    let mut tonal_power = 0.0_f64;

    for &p in &report.values[2..report.values.len() - 1] {
        if p > spike_threshold {
            tonal_power += (p - floor).max(0.0) * df;
        }
    }

    // For a sinusoid `A sin(w n)`, integrated one-sided power is `A^2 / 2`, so `pp = 2 * sqrt(2 * P)`.
    2.0 * Elementary::sqrt(2.0 * tonal_power)
}

fn validate_serdes_options(opts: &SerdesEyeOptions) -> Result<(), SpectralError> {
    if !opts.sample_rate_hz.is_finite() || opts.sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be finite and strictly positive".into(),
        });
    }

    if !opts.bit_rate_bps.is_finite()
        || opts.bit_rate_bps <= 0.0
        || opts.sample_rate_hz <= 2.0 * opts.bit_rate_bps
    {
        return Err(SpectralError::InvalidParameter {
            message: "require 0 < 2 * bit_rate_bps < sample_rate_hz".into(),
        });
    }

    if !opts.target_ber.is_finite() || opts.target_ber <= 0.0 || opts.target_ber >= 0.5 {
        return Err(SpectralError::InvalidParameter {
            message: "target_ber must lie strictly inside (0, 0.5)".into(),
        });
    }

    if opts.eye_bins_x < 4 || opts.eye_bins_y < 4 {
        return Err(SpectralError::InvalidParameter {
            message: "eye_bins_x and eye_bins_y must be at least 4".into(),
        });
    }

    if let Some(th) = opts.threshold
        && !th.is_finite()
    {
        return Err(SpectralError::InvalidParameter {
            message: "threshold must be finite".into(),
        });
    }

    Ok(())
}
