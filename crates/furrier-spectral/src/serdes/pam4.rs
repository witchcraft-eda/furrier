//! PAM-4 multi-level SerDes eye diagram, IEEE 802.3bs / 802.3ck linearity (`RLM`, `ES1`, `ES2`),
//! Vertical Eye Closure (`VEC`), and `TDECQ` sign-off analysis.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::{Elementary, Float};

use crate::SpectralError;

use super::jitter::{
    BathtubPoint, JitterDecomposition, ber_from_q_factor, build_horizontal_bathtub,
    estimate_periodic_jitter_pp, fit_dual_dirac_q_scale, q_factor_from_ber,
};

/// Configuration for PAM-4 multi-level SerDes eye, `RLM`, `VEC`, and `TDECQ` analysis.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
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
            opts: *opts,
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
