//! Dual-Dirac & Q-scale jitter decomposition, BER/Q-factor conversions, eye masks,
//! and bathtub curves.

use alloc::format;
use alloc::vec::Vec;
use core::f64::consts::SQRT_2;

use broomstick_core::special::{erfc as broomstick_erfc, normal_inv_cdf};
use broomstick_core::{Elementary, Float};

use crate::SpectralError;
use crate::psd::{Detrend, SpectrumScaling, WelchOptions, welch};
use crate::window::Window;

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
pub(super) fn estimate_periodic_jitter_pp(tie: &[f64]) -> f64 {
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

pub(super) fn build_horizontal_bathtub(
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
