//! Lomb–Scargle periodogram for unevenly sampled time series.
//!
//! Implements both the generalized floating-mean Lomb–Scargle periodogram (Zechmeister &
//! Kürster 2009) when `fit_mean` is `true` and Townsend's (2010) classical formulation when
//! `fit_mean` is `false`. Directly analyzes adaptive-timestep transient waveforms (such as
//! SPICE outputs) without uniform-grid resampling artifacts.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};

use crate::SpectralError;

/// Normalization convention for [`lomb_scargle`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LombScargleNorm {
    /// Dimensionless variance-normalized periodogram in `[0, 1]` (Astropy / SciPy `standard`):
    /// `P(f) = (chi^2_0 - chi^2(f)) / chi^2_0`.
    #[default]
    Standard,

    /// Unnormalized power spectral density `0.5 * (chi^2_0 - chi^2(f))` (SciPy `lombscargle` default).
    Psd,

    /// Sine-wave amplitude spectrum `sqrt(4 * P_psd / N)` recovering peak amplitude `A` of a
    /// pure sinusoid `A * cos(2*pi*f*t + phi)`.
    Amplitude,
}

/// Output of [`lomb_scargle`] evaluated on an arbitrary set of query frequencies.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LombScargleReport<F> {
    /// Query frequencies in Hz matching the caller's `freqs_hz`.
    pub freqs: Vec<F>,

    /// Periodogram values under the requested [`LombScargleNorm`].
    pub power: Vec<F>,
}

/// Compute the Lomb–Scargle periodogram of an unevenly sampled signal `(times, values)` at
/// arbitrary query frequencies `freqs_hz` (in Hz).
///
/// When `fit_mean` is `true`, uses the Zechmeister & Kürster (2009) generalized floating-mean
/// formulation (`a cos(omega t) + b sin(omega t) + c`), which eliminates DC-offset bias and
/// low-frequency leakage on non-uniform adaptive-timestep traces. When `fit_mean` is `false`,
/// uses Townsend's (2010) classical zero-mean formulation (`a cos(omega t) + b sin(omega t)`).
/// All sums use Neumaier compensated accumulation.
///
/// ```rust
/// use furrier_spectral::{LombScargleNorm, lomb_scargle};
///
/// // Unevenly spaced timestamps sampling a DC-biased 10 Hz unit-amplitude cosine.
/// let times: Vec<f64> = (0..128)
///     .map(|i| (i as f64) * 0.004 + 0.0007 * ((i as f64) * 1.3).sin())
///     .collect();
/// let values: Vec<f64> = times
///     .iter()
///     .map(|&t| 1.5 + (core::f64::consts::TAU * 10.0 * t + 0.4).cos())
///     .collect();
/// let freqs = [5.0_f64, 10.0, 15.0];
/// let rep = lomb_scargle(&times, &values, &freqs, true, LombScargleNorm::Standard).unwrap();
/// assert!((rep.power[1] - 1.0).abs() < 1e-12);
/// ```
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `times.len() != values.len()`, or
/// [`SpectralError::InvalidParameter`] if fewer than 2 samples are provided or any frequency
/// is non-finite or negative.
pub fn lomb_scargle<F: Float>(
    times: &[F],
    values: &[F],
    freqs_hz: &[F],
    fit_mean: bool,
    norm: LombScargleNorm,
) -> Result<LombScargleReport<F>, SpectralError> {
    if times.len() != values.len() {
        return Err(SpectralError::LengthMismatch {
            expected: times.len(),
            actual: values.len(),
        });
    }

    let n = times.len();
    if n < 2 {
        return Err(SpectralError::InvalidParameter {
            message: "lomb_scargle requires at least 2 samples".into(),
        });
    }

    for &f in freqs_hz {
        let fv = f.to_f64();
        if !fv.is_finite() || fv < 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "lomb_scargle frequencies must be finite and non-negative".into(),
            });
        }
    }

    let mut mean_acc = Accumulator::<f64, Neumaier>::new();
    if fit_mean {
        for &v in values {
            mean_acc.add(v.to_f64());
        }
    }

    let mean = if fit_mean {
        mean_acc.total() / (n as f64)
    } else {
        0.0
    };

    let mut y = Vec::with_capacity(n);
    let mut yy_acc = Accumulator::<f64, Neumaier>::new();
    for &v in values {
        let yi = v.to_f64() - mean;
        y.push(yi);
        yy_acc.add_product(yi, yi);
    }

    let yy = yy_acc.total();
    let inv_n = 1.0 / (n as f64);
    let denom_floor = 1e-13 * (n as f64);

    let t64: Vec<f64> = times.iter().map(|v| v.to_f64()).collect();
    let mut power = vec![F::ZERO; freqs_hz.len()];

    if yy <= 0.0 {
        return Ok(LombScargleReport {
            freqs: freqs_hz.to_vec(),
            power,
        });
    }

    for (idx, &f_hz) in freqs_hz.iter().enumerate() {
        let freq = f_hz.to_f64();
        if freq == 0.0 {
            if fit_mean {
                power[idx] = F::ZERO;
            } else {
                let mut sum_y = Accumulator::<f64, Neumaier>::new();
                for &yi in &y {
                    sum_y.add(yi);
                }

                let sy = sum_y.total();
                let p_psd = 0.5 * (sy * sy) * inv_n;
                power[idx] = F::from_f64(scale_lomb(p_psd, yy, n, norm));
            }
            continue;
        }

        let omega = core::f64::consts::TAU * freq;
        let mut yc = Accumulator::<f64, Neumaier>::new();
        let mut ys = Accumulator::<f64, Neumaier>::new();
        let mut cc = Accumulator::<f64, Neumaier>::new();
        let mut cs = Accumulator::<f64, Neumaier>::new();
        let mut c_sum = Accumulator::<f64, Neumaier>::new();
        let mut s_sum = Accumulator::<f64, Neumaier>::new();

        for (&ti, &yi) in t64.iter().zip(y.iter()) {
            let arg = omega * ti;
            let (s, c) = arg.sin_cos();

            yc.add_product(yi, c);
            ys.add_product(yi, s);
            cc.add_product(c, c);
            cs.add_product(c, s);

            if fit_mean {
                c_sum.add(c);
                s_sum.add(s);
            }
        }

        let yc_v = yc.total();
        let ys_v = ys.total();
        let cc_raw = cc.total();
        let ss_raw = (n as f64) - cc_raw;
        let cs_raw = cs.total();

        let (cc_v, ss_v, cs_v) = if fit_mean {
            let cv = c_sum.total();
            let sv = s_sum.total();
            (
                cc_raw - cv * cv * inv_n,
                ss_raw - sv * sv * inv_n,
                cs_raw - cv * sv * inv_n,
            )
        } else {
            (cc_raw, ss_raw, cs_raw)
        };

        // Diagonalizing time shift: tan(2 * omega * tau) = 2 * CS / (CC - SS)
        let two_wt = (2.0 * cs_v).atan2(cc_v - ss_v);
        let wt = 0.5 * two_wt;
        let (st, ct) = wt.sin_cos();

        let yc_tau = ct * yc_v + st * ys_v;
        let ys_tau = ct * ys_v - st * yc_v;

        let c2 = ct * ct;
        let s2 = st * st;
        let two_sc = 2.0 * st * ct;

        let cc_tau = c2 * cc_v + two_sc * cs_v + s2 * ss_v;
        let ss_tau = c2 * ss_v - two_sc * cs_v + s2 * cc_v;

        let term_c = if cc_tau > denom_floor {
            (yc_tau * yc_tau) / cc_tau
        } else {
            0.0
        };
        let term_s = if ss_tau > denom_floor {
            (ys_tau * ys_tau) / ss_tau
        } else {
            0.0
        };

        let p_psd = 0.5 * (term_c + term_s);
        power[idx] = F::from_f64(scale_lomb(p_psd, yy, n, norm));
    }

    Ok(LombScargleReport {
        freqs: freqs_hz.to_vec(),
        power,
    })
}

#[inline]
fn scale_lomb(p_psd: f64, yy: f64, n: usize, norm: LombScargleNorm) -> f64 {
    match norm {
        LombScargleNorm::Standard => (2.0 * p_psd / yy).clamp(0.0, 1.0),
        LombScargleNorm::Psd => p_psd.max(0.0),
        LombScargleNorm::Amplitude => (4.0 * p_psd / (n as f64)).max(0.0).sqrt(),
    }
}
