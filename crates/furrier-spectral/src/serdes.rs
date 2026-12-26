//! High-speed SerDes eye diagram folding, Clock–Data Recovery (CDR), Dual-Dirac & Q-scale
//! tail-fitted jitter decomposition (`RJ`, `DJ`, `DCD`, `PJ`, `ISI`, `TJ @ BER = 1e-12`),
//! horizontal/vertical bathtub curves, eye mask margins, and bounded-RAM streaming accumulation
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`).

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::SQRT_2;

use broomstick_core::special::{erfc as broomstick_erfc, normal_inv_cdf};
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
#[inline]
pub fn erfc_exact(x: f64) -> f64 {
    broomstick_erfc(x)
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

    Ok(-normal_inv_cdf(ber))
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
    cached_inv_ui: f64,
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
            cached_inv_ui: opts.bit_rate_bps,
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
                let mut phase = (t_now - t0) * self.cached_inv_ui;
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
        self.cached_inv_ui = 1.0 / self.current_ui_estimate();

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

// ============================================================================
// PAM-4 Multi-Level SerDes Eye & IEEE 802.3bs / 802.3ck Sign-Off (`RLM`, `VEC`, `TDECQ`)
// ============================================================================

/// Configuration for PAM-4 multi-level SerDes eye, `RLM`, `VEC`, and `TDECQ` analysis.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Pam4EyeOptions {
    /// Waveform sampling frequency in Hz (`> 2 * symbol_rate_hz`).
    pub sample_rate_hz: f64,

    /// Nominal PAM-4 baud / symbol rate in symbols per second (`UI = 1 / symbol_rate_hz`).
    pub symbol_rate_hz: f64,

    /// Optional explicit ordered nominal voltage levels `[V0, V1, V2, V3]` (`V0 < V1 < V2 < V3`).
    /// When `None`, estimated automatically from the waveform via 4-cluster 1D k-means.
    pub levels: Option<[f64; 4]>,

    /// Target Symbol/Bit Error Rate for per-eye opening, `VEC`, and Dual-Dirac `TJ` extrapolation
    /// (default `1e-12`).
    pub target_ber: f64,

    /// Pre-FEC target PAM-4 Symbol Error Rate used for IEEE 802.3bs `TDECQ` penalty computation
    /// (default `4.8e-4`, KP4-FEC threshold where `Q_t = Q(2/3 * SER) ≈ 3.414`).
    pub tdecq_target_ser: f64,

    /// Horizontal phase resolution of the folded eye histogram across `[0, 1) UI` (default `64`).
    pub eye_bins_x: usize,

    /// Vertical amplitude resolution of the folded eye histogram (default `64`).
    pub eye_bins_y: usize,

    /// Refine exact symbol UI via CDR regression over middle-threshold crossings (default `true`).
    pub cdr_track_rate: bool,
}

impl Pam4EyeOptions {
    /// Create PAM-4 eye & sign-off defaults for `sample_rate_hz` and `symbol_rate_hz` (baud).
    #[must_use]
    pub const fn new(sample_rate_hz: f64, symbol_rate_hz: f64) -> Self {
        Self {
            sample_rate_hz,
            symbol_rate_hz,
            levels: None,
            target_ber: 1e-12,
            tdecq_target_ser: 4.8e-4,
            eye_bins_x: 64,
            eye_bins_y: 64,
            cdr_track_rate: true,
        }
    }

    /// Provide explicit ordered PAM-4 nominal levels `[V0, V1, V2, V3]`.
    #[must_use]
    #[inline]
    pub const fn with_levels(mut self, levels: [f64; 4]) -> Self {
        self.levels = Some(levels);
        self
    }

    /// Set the target BER used for eye height, eye width, `VEC`, and Dual-Dirac `TJ`.
    #[must_use]
    #[inline]
    pub const fn with_target_ber(mut self, target_ber: f64) -> Self {
        self.target_ber = target_ber;
        self
    }

    /// Set the target PAM-4 SER used for `TDECQ` (IEEE 802.3bs default `4.8e-4`).
    #[must_use]
    #[inline]
    pub const fn with_tdecq_target_ser(mut self, ser: f64) -> Self {
        self.tdecq_target_ser = ser;
        self
    }

    /// Set the `(eye_bins_x, eye_bins_y)` dimensions of the folded eye histogram.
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

/// Metrics for one of the three stacked PAM-4 eyes (`0 = lower 0<->1`, `1 = middle 1<->2`,
/// `2 = upper 2<->3`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Pam4SubEyeReport {
    /// Slicing decision threshold between the lower and upper adjacent levels (Volts).
    pub threshold: f64,

    /// Mean level separation `AV = V_{e+1} - V_e` (Volts).
    pub amplitude_v: f64,

    /// Extrapolated vertical eye height at `target_ber` (Volts).
    pub eye_height_v: f64,

    /// IEEE 802.3ck Vertical Eye Closure `VEC = 20 * log10(AV / eye_height_v)` in dB
    /// (`f64::INFINITY` if the eye is closed at `target_ber`).
    pub vec_db: f64,

    /// Extrapolated horizontal eye width at `target_ber` in `UI`.
    pub eye_width_ui: f64,

    /// Extrapolated horizontal eye width at `target_ber` in seconds.
    pub eye_width_s: f64,

    /// Dual-Dirac jitter decomposition measured across this sub-eye's threshold crossings.
    pub jitter: JitterDecomposition,

    /// Horizontal bathtub curve `BER(phase_ui)` across `[0, 1] UI` for this sub-eye.
    pub horizontal_bathtub: Vec<BathtubPoint>,
}

/// Complete PAM-4 SerDes eye, linearity (`RLM`, `ES1`, `ES2`), `VEC`, and `TDECQ` report.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Pam4EyeReport {
    /// Recovered PAM-4 symbol unit interval `T_UI` in seconds.
    pub ui_s: f64,

    /// Measured eye-center mean voltages `[V0, V1, V2, V3]` (ascending order).
    pub levels: [f64; 4],

    /// Measured eye-center RMS noise/ISI standard deviations `[sigma0, sigma1, sigma2, sigma3]`.
    pub level_sigmas: [f64; 4],

    /// Outer Optical Modulation Amplitude / peak-to-peak outer level span `V3 - V0` (Volts).
    pub oma_outer_v: f64,

    /// IEEE 802.3bs lower inner-level symmetry ratio `ES1 = (V1 - Vmid) / (V0 - Vmid)` (`1/3` ideal).
    pub es1: f64,

    /// IEEE 802.3bs upper inner-level symmetry ratio `ES2 = (V2 - Vmid) / (V3 - Vmid)` (`1/3` ideal).
    pub es2: f64,

    /// IEEE 802.3bs Ratio of Level Mismatch `RLM = min(3*ES1, 3*ES2, 2 - 3*ES1, 2 - 3*ES2)`
    /// (`1.0` for perfectly linear PAM-4 levels).
    pub rlm: f64,

    /// Three stacked sub-eye reports `[lower (0<->1), middle (1<->2), upper (2<->3)]`.
    pub eyes: [Pam4SubEyeReport; 3],

    /// Worst-case (minimum) vertical eye height across the 3 sub-eyes (Volts).
    pub worst_eye_height_v: f64,

    /// Worst-case (minimum) horizontal eye width across the 3 sub-eyes (`UI`).
    pub worst_eye_width_ui: f64,

    /// Worst-case (maximum) Vertical Eye Closure (`VEC`) across the 3 sub-eyes (dB).
    pub worst_vec_db: f64,

    /// IEEE 802.3bs Transmitter and Dispersion Eye Closure Quaternary (`TDECQ`) penalty in dB
    /// (`0.0 dB` for a noiseless ideal linear PAM-4 transmitter; `f64::INFINITY` if eye cannot
    /// meet `tdecq_target_ser` even with zero added noise).
    pub tdecq_db: f64,

    /// Row-major (`eye_bins_y * eye_bins_x`) folded 3-eye density histogram.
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

fn validate_pam4_options(opts: &Pam4EyeOptions) -> Result<(), SpectralError> {
    if !opts.sample_rate_hz.is_finite() || opts.sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be finite and strictly positive".into(),
        });
    }

    if !opts.symbol_rate_hz.is_finite()
        || opts.symbol_rate_hz <= 0.0
        || opts.sample_rate_hz <= 2.0 * opts.symbol_rate_hz
    {
        return Err(SpectralError::InvalidParameter {
            message: "require 0 < 2 * symbol_rate_hz < sample_rate_hz".into(),
        });
    }

    if !opts.target_ber.is_finite() || opts.target_ber <= 0.0 || opts.target_ber >= 0.5 {
        return Err(SpectralError::InvalidParameter {
            message: "target_ber must lie strictly inside (0, 0.5)".into(),
        });
    }

    if !opts.tdecq_target_ser.is_finite()
        || opts.tdecq_target_ser <= 0.0
        || opts.tdecq_target_ser >= 0.5
    {
        return Err(SpectralError::InvalidParameter {
            message: "tdecq_target_ser must lie strictly inside (0, 0.5)".into(),
        });
    }

    if opts.eye_bins_x < 4 || opts.eye_bins_y < 4 {
        return Err(SpectralError::InvalidParameter {
            message: "eye_bins_x and eye_bins_y must be at least 4".into(),
        });
    }

    if let Some(lvls) = opts.levels {
        for &v in &lvls {
            if !v.is_finite() {
                return Err(SpectralError::InvalidParameter {
                    message: "PAM-4 levels must be finite".into(),
                });
            }
        }
        if !(lvls[0] < lvls[1] && lvls[1] < lvls[2] && lvls[2] < lvls[3]) {
            return Err(SpectralError::InvalidParameter {
                message: "PAM-4 levels must be strictly increasing (V0 < V1 < V2 < V3)".into(),
            });
        }
    }

    Ok(())
}

/// Deterministic 1D 4-means level clustering initialized at `[v_min, v_max]` interior quarters.
fn estimate_pam4_levels<F: Float>(samples: &[F], v_min: f64, v_max: f64) -> [f64; 4] {
    let span = v_max - v_min;
    let mut centers = [
        v_min + 0.125 * span,
        v_min + 0.375 * span,
        v_min + 0.625 * span,
        v_min + 0.875 * span,
    ];

    for _ in 0..12 {
        let b0 = f64::midpoint(centers[0], centers[1]);
        let b1 = f64::midpoint(centers[1], centers[2]);
        let b2 = f64::midpoint(centers[2], centers[3]);

        let mut sums = [0.0_f64; 4];
        let mut counts = [0u64; 4];

        for &s in samples {
            let v = s.to_f64();
            let idx = if v < b0 {
                0
            } else if v < b1 {
                1
            } else if v < b2 {
                2
            } else {
                3
            };
            sums[idx] += v;
            counts[idx] += 1;
        }

        let mut moved = 0.0_f64;
        for j in 0..4 {
            if counts[j] > 0 {
                let next = sums[j] / (counts[j] as f64);
                moved = moved.max((next - centers[j]).abs());
                centers[j] = next;
            }
        }

        if moved <= 1e-12 * span.max(1.0) {
            break;
        }
    }

    centers
}

/// Evaluate PAM-4 symbol error rate with additive Gaussian noise `sigma_add` across the 3 slicing
/// thresholds `thresholds` and 4 Gaussian level distributions `(levels, sigmas)`.
#[inline]
fn pam4_ser_with_added_noise(
    levels: [f64; 4],
    sigmas: [f64; 4],
    thresholds: [f64; 3],
    sigma_add: f64,
) -> f64 {
    let mut sum_err = 0.0_f64;

    for e in 0..3 {
        let th = thresholds[e];
        let s_lo = Elementary::sqrt(sigmas[e] * sigmas[e] + sigma_add * sigma_add);
        let s_hi = Elementary::sqrt(sigmas[e + 1] * sigmas[e + 1] + sigma_add * sigma_add);

        let err_lo = if s_lo > 1e-30 {
            ber_from_q_factor((th - levels[e]) / s_lo)
        } else if th > levels[e] {
            0.0
        } else {
            1.0
        };

        let err_hi = if s_hi > 1e-30 {
            ber_from_q_factor((levels[e + 1] - th) / s_hi)
        } else if levels[e + 1] > th {
            0.0
        } else {
            1.0
        };

        sum_err += err_lo + err_hi;
    }

    0.25 * sum_err
}

/// Compute IEEE 802.3bs `TDECQ` penalty in dB (`10 * log10(OMA_outer / (6 * Q_t * R))`).
fn compute_pam4_tdecq_db(
    levels: [f64; 4],
    sigmas: [f64; 4],
    thresholds: [f64; 3],
    target_ser: f64,
) -> f64 {
    let oma = levels[3] - levels[0];
    if oma <= 0.0 {
        return f64::INFINITY;
    }

    let Ok(q_t) = q_factor_from_ber((2.0 / 3.0) * target_ser) else {
        return f64::INFINITY;
    };
    let sigma_ideal = oma / (6.0 * q_t);

    // If native channel noise/ISI already exceeds `target_ser`, eye cannot meet TDECQ budget.
    if pam4_ser_with_added_noise(levels, sigmas, thresholds, 0.0) >= target_ser {
        return f64::INFINITY;
    }

    let mut lo = 0.0_f64;
    let mut hi = sigma_ideal * 2.0;

    while pam4_ser_with_added_noise(levels, sigmas, thresholds, hi) < target_ser {
        hi *= 2.0;
        if hi > oma * 1e6 {
            break;
        }
    }

    for _ in 0..64 {
        let mid = f64::midpoint(lo, hi);
        if pam4_ser_with_added_noise(levels, sigmas, thresholds, mid) < target_ser {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let r = f64::midpoint(lo, hi);
    if r <= 1e-30 {
        return f64::INFINITY;
    }

    (10.0 * Elementary::log10(sigma_ideal / r)).max(0.0)
}

/// Bounded-memory streaming PAM-4 SerDes eye, `RLM`, `VEC`, and `TDECQ` accumulator.
#[derive(Clone, Debug)]
pub struct Pam4EyeAccumulator {
    opts: Pam4EyeOptions,
    thresholds: [f64; 3],
    v_min: f64,
    v_max: f64,
    dt: f64,
    nominal_ui: f64,
    cached_inv_ui: f64,
    sample_index: u64,
    prev_sample: Option<f64>,
    // Shared CDR anchored on middle-eye crossings (threshold `thresholds[1]`)
    first_crossing_s: Option<f64>,
    last_crossing_s: f64,
    last_ui_index: i64,
    cdr_count: u64,
    cdr_sum_n: f64,
    cdr_sum_t: f64,
    cdr_sum_nn: f64,
    cdr_sum_nt: f64,
    // Per-sub-eye crossing reservoirs `(t_rel_s, is_rising)`
    sub_crossings: [Vec<(f64, bool)>; 3],
    sub_totals: [usize; 3],
    sub_rising: [usize; 3],
    sub_falling: [usize; 3],
    max_stored_crossings: usize,
    rng_state: u64,
    // Eye histogram and 4-level eye-center Welford accumulators
    eye_histogram: Vec<u32>,
    lvl_count: [u64; 4],
    lvl_mean: [f64; 4],
    lvl_m2: [f64; 4],
}

impl Pam4EyeAccumulator {
    /// Construct a streaming PAM-4 eye accumulator with nominal `levels` (`V0 < V1 < V2 < V3`)
    /// and histogram voltage bounds `[v_min, v_max]`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `opts`, `levels`, or `[v_min, v_max]` is
    /// invalid.
    pub fn new(
        opts: &Pam4EyeOptions,
        levels: [f64; 4],
        v_min: f64,
        v_max: f64,
    ) -> Result<Self, SpectralError> {
        validate_pam4_options(opts)?;

        if !(levels[0] < levels[1] && levels[1] < levels[2] && levels[2] < levels[3])
            || !levels.iter().all(|v| v.is_finite())
        {
            return Err(SpectralError::InvalidParameter {
                message: "PAM-4 levels must be finite and strictly increasing".into(),
            });
        }

        if !v_min.is_finite() || !v_max.is_finite() || v_max <= v_min {
            return Err(SpectralError::InvalidParameter {
                message: "Pam4EyeAccumulator requires finite v_min < v_max".into(),
            });
        }

        let hist_len = opts
            .eye_bins_x
            .checked_mul(opts.eye_bins_y)
            .ok_or(furrier_core::FftError::SizeOverflow)?;

        let thresholds = [
            f64::midpoint(levels[0], levels[1]),
            f64::midpoint(levels[1], levels[2]),
            f64::midpoint(levels[2], levels[3]),
        ];

        Ok(Self {
            opts: opts.clone(),
            thresholds,
            v_min,
            v_max,
            dt: 1.0 / opts.sample_rate_hz,
            nominal_ui: 1.0 / opts.symbol_rate_hz,
            cached_inv_ui: opts.symbol_rate_hz,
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
            sub_crossings: [Vec::new(), Vec::new(), Vec::new()],
            sub_totals: [0; 3],
            sub_rising: [0; 3],
            sub_falling: [0; 3],
            max_stored_crossings: 32_768,
            rng_state: 0x5041_4D34_0001_u64,
            eye_histogram: vec![0u32; hist_len],
            lvl_count: [0; 4],
            lvl_mean: [0.0; 4],
            lvl_m2: [0.0; 4],
        })
    }

    /// Cap each sub-eye's crossing reservoir length (default `32_768`).
    #[must_use]
    pub fn with_max_stored_crossings(mut self, max_stored_crossings: usize) -> Self {
        self.max_stored_crossings = max_stored_crossings.max(256);
        self
    }

    /// Total waveform samples ingested so far.
    #[must_use]
    #[inline]
    pub const fn samples_seen(&self) -> u64 {
        self.sample_index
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

    fn push_sub_crossing(&mut self, eye: usize, t_rel: f64, is_rising: bool) {
        self.sub_totals[eye] += 1;
        if is_rising {
            self.sub_rising[eye] += 1;
        } else {
            self.sub_falling[eye] += 1;
        }

        if self.sub_crossings[eye].len() < self.max_stored_crossings {
            self.sub_crossings[eye].push((t_rel, is_rising));
        } else {
            self.rng_state = self
                .rng_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let slot = (self.rng_state as usize) % self.sub_totals[eye];
            if slot < self.max_stored_crossings {
                self.sub_crossings[eye][slot] = (t_rel, is_rising);
            }
        }
    }

    /// Ingest the next contiguous chunk of PAM-4 waveform samples.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if any sample is non-finite.
    pub fn push_chunk<F: Float>(&mut self, chunk: &[F]) -> Result<(), SpectralError> {
        let inv_span_v = 1.0 / (self.v_max - self.v_min);
        let nx = self.opts.eye_bins_x;
        let ny = self.opts.eye_bins_y;
        let thresholds = self.thresholds;

        for &sample in chunk {
            let v = sample.to_f64();
            if !v.is_finite() {
                return Err(SpectralError::InvalidParameter {
                    message: "PAM-4 waveform chunk contains non-finite samples".into(),
                });
            }

            let t_now = (self.sample_index as f64) * self.dt;

            if let Some(prev) = self.prev_sample {
                // First track middle-eye crossings (`thresholds[1]`) for primary CDR lock.
                let th_mid = thresholds[1];
                let dm0 = prev - th_mid;
                let dm1 = v - th_mid;
                let mid_rise = dm0 <= 0.0 && dm1 > 0.0;
                let mid_fall = dm0 >= 0.0 && dm1 < 0.0;

                if mid_rise || mid_fall {
                    let frac = if (dm1 - dm0).abs() > 1e-30 {
                        (-dm0 / (dm1 - dm0)).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let t_cross = (((self.sample_index - 1) as f64) + frac) * self.dt;

                    let accepted = if self.first_crossing_s.is_some() {
                        let ui_est = self.current_ui_estimate();
                        let delta_ui =
                            Float::round((t_cross - self.last_crossing_s) / ui_est) as i64;
                        if delta_ui > 0 {
                            self.last_ui_index += delta_ui;
                            self.last_crossing_s = t_cross;
                            true
                        } else {
                            false
                        }
                    } else {
                        self.first_crossing_s = Some(t_cross);
                        self.last_crossing_s = t_cross;
                        self.last_ui_index = 0;
                        true
                    };

                    if accepted {
                        let t_rel = t_cross - self.first_crossing_s.unwrap_or(0.0);
                        let nf = self.last_ui_index as f64;
                        self.cdr_count += 1;
                        self.cdr_sum_n += nf;
                        self.cdr_sum_t += t_rel;
                        self.cdr_sum_nn += nf * nf;
                        self.cdr_sum_nt += nf * t_rel;
                        self.cached_inv_ui = 1.0 / self.current_ui_estimate();
                        self.push_sub_crossing(1, t_rel, mid_rise);
                    }
                }

                // Also record lower (`0`) and upper (`2`) sub-eye crossings relative to CDR origin.
                if let Some(t0) = self.first_crossing_s {
                    for eye in [0usize, 2usize] {
                        let th = thresholds[eye];
                        let d0 = prev - th;
                        let d1 = v - th;
                        let rise = d0 <= 0.0 && d1 > 0.0;
                        let fall = d0 >= 0.0 && d1 < 0.0;
                        if rise || fall {
                            let frac = if (d1 - d0).abs() > 1e-30 {
                                (-d0 / (d1 - d0)).clamp(0.0, 1.0)
                            } else {
                                0.5
                            };
                            let t_cross = (((self.sample_index - 1) as f64) + frac) * self.dt;
                            self.push_sub_crossing(eye, t_cross - t0, rise);
                        }
                    }
                }
            }

            if let Some(t0) = self.first_crossing_s {
                let mut phase = (t_now - t0) * self.cached_inv_ui;
                phase -= Float::floor(phase);

                let ix = ((phase * (nx as f64)) as usize).min(nx - 1);
                let norm_v = ((v - self.v_min) * inv_span_v).clamp(0.0, 1.0);
                let iy = ((norm_v * ((ny - 1) as f64)) as usize).min(ny - 1);

                let slot = &mut self.eye_histogram[iy * nx + ix];
                *slot = slot.saturating_add(1);

                // Accumulate per-level eye-center voltage distributions inside `[0.45, 0.55] UI`.
                if (0.45..=0.55).contains(&phase) {
                    let lvl = if v < thresholds[0] {
                        0
                    } else if v < thresholds[1] {
                        1
                    } else if v < thresholds[2] {
                        2
                    } else {
                        3
                    };
                    self.lvl_count[lvl] += 1;
                    let delta = v - self.lvl_mean[lvl];
                    self.lvl_mean[lvl] += delta / (self.lvl_count[lvl] as f64);
                    let delta2 = v - self.lvl_mean[lvl];
                    self.lvl_m2[lvl] += delta * delta2;
                }
            }

            self.prev_sample = Some(v);
            self.sample_index += 1;
        }

        Ok(())
    }

    /// Finalize accumulated PAM-4 statistics and compute the complete [`Pam4EyeReport`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if fewer than 16 middle-eye crossings or
    /// insufficient level samples were observed.
    pub fn finish(self) -> Result<Pam4EyeReport, SpectralError> {
        if self.cdr_count < 16 || self.sub_crossings[1].len() < 16 {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "PAM-4 eye analysis requires at least 16 middle-eye crossings, found {}",
                    self.cdr_count
                ),
            });
        }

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

        // Recover measured eye-center level means and RMS standard deviations.
        let mut levels = [0.0_f64; 4];
        let mut level_sigmas = [0.0_f64; 4];

        for j in 0..4 {
            if self.lvl_count[j] == 0 {
                return Err(SpectralError::InvalidParameter {
                    message: format!("PAM-4 eye center missing samples for symbol level {j}"),
                });
            }
            levels[j] = self.lvl_mean[j];
            level_sigmas[j] = if self.lvl_count[j] > 1 {
                Elementary::sqrt(self.lvl_m2[j] / ((self.lvl_count[j] - 1) as f64))
            } else {
                0.0
            };
        }

        if !(levels[0] < levels[1] && levels[1] < levels[2] && levels[2] < levels[3]) {
            return Err(SpectralError::InvalidParameter {
                message: "PAM-4 eye-center levels collapsed or crossed out of order".into(),
            });
        }

        // IEEE 802.3bs RLM, ES1, ES2, and outer OMA.
        let oma_outer_v = levels[3] - levels[0];
        let v_mid = f64::midpoint(levels[0], levels[3]);
        let es1 = (levels[1] - v_mid) / (levels[0] - v_mid);
        let es2 = (levels[2] - v_mid) / (levels[3] - v_mid);
        let rlm = (3.0 * es1)
            .min(3.0 * es2)
            .min(2.0 - 3.0 * es1)
            .min(2.0 - 3.0 * es2);

        let q_factor = q_factor_from_ber(self.opts.target_ber)?;
        let opt_thresholds = [
            f64::midpoint(levels[0], levels[1]),
            f64::midpoint(levels[1], levels[2]),
            f64::midpoint(levels[2], levels[3]),
        ];

        // Helper to decompose Dual-Dirac jitter + horizontal bathtub for one sub-eye.
        let build_sub_jitter = |eye: usize,
                                fallback: Option<&JitterDecomposition>|
         -> Result<
            (JitterDecomposition, Vec<BathtubPoint>),
            SpectralError,
        > {
            let raw = &self.sub_crossings[eye];
            if raw.len() < 16
                && let Some(fb) = fallback
            {
                let jitter = fb.clone();
                let bathtub = build_horizontal_bathtub(
                    jitter.mu_left_s,
                    jitter.mu_right_s,
                    jitter.rj_rms_s,
                    ui_s,
                );
                return Ok((jitter, bathtub));
            }

            let mut tie_all = Vec::with_capacity(raw.len());
            let mut rise_sum = 0.0_f64;
            let mut rise_cnt = 0usize;
            let mut fall_sum = 0.0_f64;
            let mut fall_cnt = 0usize;

            for &(t_rel, is_rising) in raw {
                let shifted = t_rel - t_offset;
                let nearest = Float::round(shifted / ui_s);
                let tie = shifted - nearest * ui_s;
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

            let tie_no_dcd: Vec<f64> = tie_all
                .iter()
                .zip(raw.iter())
                .map(|(&tie, &(_, is_rising))| tie - if is_rising { rise_mean } else { fall_mean })
                .collect();

            let pj_pp_s = estimate_periodic_jitter_pp(&tie_no_dcd);
            let (mu_left_s, mu_right_s, rj_rms_s) = fit_dual_dirac_q_scale(&tie_all)?;
            let dj_dd_s = (mu_right_s - mu_left_s).max(0.0);
            let isi_pp_s = (dj_dd_s - dcd_s - pj_pp_s).max(0.0);
            let tj_at_ber_s = dj_dd_s + 2.0 * q_factor * rj_rms_s;

            let jitter = JitterDecomposition {
                rj_rms_s,
                rj_rms_ui: rj_rms_s / ui_s,
                dj_dd_s,
                dj_dd_ui: dj_dd_s / ui_s,
                dcd_s,
                pj_pp_s,
                isi_pp_s,
                tj_at_ber_s,
                tj_at_ber_ui: tj_at_ber_s / ui_s,
                target_ber: self.opts.target_ber,
                q_factor,
                mu_left_s,
                mu_right_s,
                num_crossings: self.sub_totals[eye],
                rising_crossings: self.sub_rising[eye],
                falling_crossings: self.sub_falling[eye],
            };
            let bathtub = build_horizontal_bathtub(mu_left_s, mu_right_s, rj_rms_s, ui_s);

            Ok((jitter, bathtub))
        };

        // Compute middle eye first so outer eyes have a valid fallback on short captures.
        let (mid_jitter, mid_bathtub) = build_sub_jitter(1, None)?;
        let (low_jitter, low_bathtub) = build_sub_jitter(0, Some(&mid_jitter))?;
        let (high_jitter, high_bathtub) = build_sub_jitter(2, Some(&mid_jitter))?;

        let make_sub_eye = |e: usize,
                            jitter: JitterDecomposition,
                            horizontal_bathtub: Vec<BathtubPoint>|
         -> Pam4SubEyeReport {
            let amplitude_v = levels[e + 1] - levels[e];
            let eye_height_v =
                (amplitude_v - q_factor * (level_sigmas[e] + level_sigmas[e + 1])).max(0.0);
            let vec_db = if eye_height_v > 1e-30 {
                20.0 * Elementary::log10(amplitude_v / eye_height_v)
            } else {
                f64::INFINITY
            };
            let eye_width_ui = (1.0 - jitter.tj_at_ber_ui).max(0.0);

            Pam4SubEyeReport {
                threshold: opt_thresholds[e],
                amplitude_v,
                eye_height_v,
                vec_db,
                eye_width_ui,
                eye_width_s: eye_width_ui * ui_s,
                jitter,
                horizontal_bathtub,
            }
        };

        let eyes = [
            make_sub_eye(0, low_jitter, low_bathtub),
            make_sub_eye(1, mid_jitter, mid_bathtub),
            make_sub_eye(2, high_jitter, high_bathtub),
        ];

        let worst_eye_height_v = eyes[0]
            .eye_height_v
            .min(eyes[1].eye_height_v)
            .min(eyes[2].eye_height_v);
        let worst_eye_width_ui = eyes[0]
            .eye_width_ui
            .min(eyes[1].eye_width_ui)
            .min(eyes[2].eye_width_ui);
        let worst_vec_db = eyes[0].vec_db.max(eyes[1].vec_db).max(eyes[2].vec_db);
        let tdecq_db = compute_pam4_tdecq_db(
            levels,
            level_sigmas,
            opt_thresholds,
            self.opts.tdecq_target_ser,
        );

        Ok(Pam4EyeReport {
            ui_s,
            levels,
            level_sigmas,
            oma_outer_v,
            es1,
            es2,
            rlm,
            eyes,
            worst_eye_height_v,
            worst_eye_width_ui,
            worst_vec_db,
            tdecq_db,
            eye_histogram: self.eye_histogram,
            eye_bins_x: self.opts.eye_bins_x,
            eye_bins_y: self.opts.eye_bins_y,
            v_min: self.v_min,
            v_max: self.v_max,
        })
    }
}

fn build_horizontal_bathtub(
    mu_left_s: f64,
    mu_right_s: f64,
    rj_rms_s: f64,
    ui_s: f64,
) -> Vec<BathtubPoint> {
    let mu_r_ui = mu_right_s / ui_s;
    let mu_l_ui = mu_left_s / ui_s;
    let rj_ui = rj_rms_s / ui_s;
    let n_pts = 101usize;
    let mut bathtub = Vec::with_capacity(n_pts);

    for i in 0..n_pts {
        let pos = (i as f64) / ((n_pts - 1) as f64);
        let ber = if rj_ui > 1e-15 {
            let b_left = ber_from_q_factor((pos - mu_r_ui) / rj_ui);
            let b_right = ber_from_q_factor(((1.0 + mu_l_ui) - pos) / rj_ui);
            (b_left + b_right).clamp(0.0, 0.5)
        } else if pos > mu_r_ui && pos < 1.0 + mu_l_ui {
            0.0
        } else {
            0.5
        };
        bathtub.push(BathtubPoint { position: pos, ber });
    }

    bathtub
}

/// Analyze a real-valued PAM-4 SerDes transient waveform, extracting the 4 voltage levels,
/// IEEE 802.3bs `RLM` / `ES1` / `ES2`, all 3 stacked sub-eyes (`eye_height_v`, `VEC`, Dual-Dirac
/// jitter, horizontal bathtubs), and IEEE 802.3bs `TDECQ` penalty.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `samples` is too short or non-finite, options
/// are invalid, levels cannot be separated, or fewer than 16 middle-eye crossings are present.
pub fn analyze_pam4_eye<F: Float>(
    samples: &[F],
    opts: &Pam4EyeOptions,
) -> Result<Pam4EyeReport, SpectralError> {
    validate_pam4_options(opts)?;

    if samples.len() < 32 {
        return Err(SpectralError::InvalidParameter {
            message: "analyze_pam4_eye requires at least 32 samples".into(),
        });
    }

    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;

    for &s in samples {
        let v = s.to_f64();
        if !v.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "PAM-4 waveform contains non-finite samples".into(),
            });
        }
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }

    if (v_max - v_min).abs() <= 1e-15 {
        return Err(SpectralError::InvalidParameter {
            message: "PAM-4 waveform is flat (zero swing)".into(),
        });
    }

    let levels = match opts.levels {
        Some(l) => l,
        None => estimate_pam4_levels(samples, v_min, v_max),
    };

    let mut acc = Pam4EyeAccumulator::new(opts, levels, v_min, v_max)?;
    acc.push_chunk(samples)?;
    acc.finish()
}
