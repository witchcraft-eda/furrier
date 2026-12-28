//! Autoregressive (`AR`) parametric spectral estimation via Burg's lattice method
//! and Yule–Walker / Levinson–Durbin recursion.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex64;
use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};

use crate::SpectralError;

/// Strict upper bound on reflection coefficient magnitude `|k_m| < 1` to keep
/// noiseless deterministic signals strictly minimum-phase.
const MAX_REFLECTION: f64 = 1.0 - 1e-12;

/// Fitted autoregressive `AR(p)` all-pole model returned by [`ar_burg`] and
/// [`ar_yule_walker`].
///
/// Follows the standard DSP denominator convention
/// `A(z) = 1 + sum_{k=1}^p a_k z^{-k}`, where `coeffs = [1, a_1, ..., a_p]`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ArModel<F> {
    /// Autoregressive polynomial coefficients `[1, a_1, ..., a_p]` of length `order + 1`.
    pub coeffs: Vec<F>,

    /// Lattice reflection (PARCOR) coefficients `[k_1, ..., k_p]` of length `order`,
    /// satisfying `|k_m| < 1` for strictly stable minimum-phase models.
    pub reflection: Vec<F>,

    /// Estimated white-noise driving (prediction-error) variance `sigma^2 >= 0`.
    pub variance: F,

    /// Autoregressive model order `p`.
    pub order: usize,
}

/// Parametric autoregressive power spectral density evaluated by [`ar_psd`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ArPsdReport<F> {
    /// Query frequencies in Hz matching the caller's `freqs_hz`.
    pub freqs: Vec<F>,

    /// Two-sided parametric PSD `sigma^2 / (fs * |A(e^{i 2*pi*f/fs})|^2)` in `unit^2 / Hz`.
    pub psd: Vec<F>,
}

/// Fit an `AR(order)` all-pole model to a real signal using Burg's lattice method.
///
/// At each stage `m = 1..=order`, chooses the reflection coefficient `k_m` to minimize
/// the sum of forward and backward linear prediction error energies, updating the AR
/// polynomial via the Levinson recursion. Because `|k_m| < 1` at every stage, the
/// resulting denominator polynomial `A(z) = 1 + sum_{k=1}^p a_k z^{-k}` is guaranteed
/// to be strictly minimum-phase (all poles strictly inside the unit circle).
///
/// ```rust
/// use furrier_spectral::subspace::{ar_burg, ar_psd};
///
/// let fs = 1000.0_f64;
/// let sig: Vec<f64> = (0..128)
///     .map(|n| (core::f64::consts::TAU * 125.0 * (n as f64) / fs).cos())
///     .collect();
/// let model = ar_burg(&sig, 4).unwrap();
/// assert_eq!(model.order, 4);
/// assert!(model.reflection.iter().all(|&k| k.abs() < 1.0));
///
/// let report = ar_psd(&model, &[50.0, 125.0, 250.0], fs).unwrap();
/// assert!(report.psd[1] > report.psd[0] * 1e4);
/// ```
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `order == 0`, `order >= signal.len()`,
/// or any sample in `signal` is non-finite.
pub fn ar_burg<F: Float>(signal: &[F], order: usize) -> Result<ArModel<F>, SpectralError> {
    let n = signal.len();

    if order == 0 || order >= n {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "ar_burg order ({order}) must satisfy 1 <= order < signal.len() ({n})"
            ),
        });
    }

    let mut ef = Vec::with_capacity(n);
    let mut energy_acc = Accumulator::<f64, Neumaier>::new();

    for &sample in signal {
        let v = sample.to_f64();

        if !v.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "ar_burg signal must contain only finite samples".into(),
            });
        }

        ef.push(v);
        energy_acc.add_product(v, v);
    }

    let mut variance = energy_acc.total() / (n as f64);

    if variance <= 0.0 {
        let mut coeffs = vec![F::ZERO; order + 1];
        coeffs[0] = F::ONE;

        return Ok(ArModel {
            coeffs,
            reflection: vec![F::ZERO; order],
            variance: F::ZERO,
            order,
        });
    }

    let mut eb = ef.clone();
    let mut a = vec![0.0_f64; order + 1];
    let mut a_prev = vec![0.0_f64; order + 1];
    let mut reflection = Vec::with_capacity(order);
    a[0] = 1.0;

    for m in 1..=order {
        let mut num = Accumulator::<f64, Neumaier>::new();
        let mut den = Accumulator::<f64, Neumaier>::new();

        for idx in m..n {
            let f = ef[idx];
            let b = eb[idx - 1];
            num.add_product(f, b);
            den.add_product(f, f);
            den.add_product(b, b);
        }

        let den_val = den.total();
        let k_m = if den_val > f64::MIN_POSITIVE {
            (-2.0 * num.total() / den_val).clamp(-MAX_REFLECTION, MAX_REFLECTION)
        } else {
            0.0
        };

        a_prev[..m].copy_from_slice(&a[..m]);

        for j in 1..m {
            a[j] = a_prev[j] + k_m * a_prev[m - j];
        }
        a[m] = k_m;

        // Update forward and backward prediction errors in reverse order so
        // `eb[idx - 1]` is always read before it is overwritten.
        for idx in (m..n).rev() {
            let f_prev = ef[idx];
            let b_prev = eb[idx - 1];
            ef[idx] = f_prev + k_m * b_prev;
            eb[idx] = b_prev + k_m * f_prev;
        }

        variance *= (1.0 - k_m) * (1.0 + k_m);
        reflection.push(F::from_f64(k_m));
    }

    let coeffs = a.into_iter().map(F::from_f64).collect();

    Ok(ArModel {
        coeffs,
        reflection,
        variance: F::from_f64(variance.max(0.0)),
        order,
    })
}

/// Fit an `AR(order)` all-pole model to a real signal using the Yule–Walker method.
///
/// Computes the biased sample autocorrelation lags `r[0..=order]` (whose Toeplitz matrix
/// is guaranteed positive semidefinite) and solves the Yule–Walker normal equations via
/// exact Levinson–Durbin recursion, producing stable AR coefficients `[1, a_1, ..., a_p]`,
/// reflection coefficients `[k_1, ..., k_p]`, and prediction-error variance `sigma^2`.
///
/// ```rust
/// use furrier_spectral::subspace::{ar_psd, ar_yule_walker};
///
/// let fs = 1000.0_f64;
/// let sig: Vec<f64> = (0..256)
///     .map(|n| (core::f64::consts::TAU * 200.0 * (n as f64) / fs).cos())
///     .collect();
/// let model = ar_yule_walker(&sig, 4).unwrap();
/// assert_eq!(model.coeffs.len(), 5);
/// assert!((model.coeffs[0] - 1.0).abs() < 1e-15);
///
/// let report = ar_psd(&model, &[100.0, 200.0, 300.0], fs).unwrap();
/// assert!(report.psd[1] > report.psd[0] * 100.0);
/// ```
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `order == 0`, `order >= signal.len()`,
/// or any sample in `signal` is non-finite.
pub fn ar_yule_walker<F: Float>(signal: &[F], order: usize) -> Result<ArModel<F>, SpectralError> {
    let n = signal.len();

    if order == 0 || order >= n {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "ar_yule_walker order ({order}) must satisfy 1 <= order < signal.len() ({n})"
            ),
        });
    }

    let mut x = Vec::with_capacity(n);

    for &sample in signal {
        let v = sample.to_f64();

        if !v.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "ar_yule_walker signal must contain only finite samples".into(),
            });
        }

        x.push(v);
    }

    let inv_n = 1.0 / (n as f64);
    let mut r = Vec::with_capacity(order + 1);

    for lag in 0..=order {
        let mut acc = Accumulator::<f64, Neumaier>::new();

        for idx in 0..(n - lag) {
            acc.add_product(x[idx], x[idx + lag]);
        }

        r.push(acc.total() * inv_n);
    }

    if r[0] <= 0.0 {
        let mut coeffs = vec![F::ZERO; order + 1];
        coeffs[0] = F::ONE;

        return Ok(ArModel {
            coeffs,
            reflection: vec![F::ZERO; order],
            variance: F::ZERO,
            order,
        });
    }

    let mut a = vec![0.0_f64; order + 1];
    let mut a_prev = vec![0.0_f64; order + 1];
    let mut reflection = Vec::with_capacity(order);
    let mut err = r[0];
    a[0] = 1.0;

    for m in 1..=order {
        let mut delta = Accumulator::<f64, Neumaier>::new();
        delta.add(r[m]);

        for j in 1..m {
            delta.add_product(a[j], r[m - j]);
        }

        let k_m = if err > f64::MIN_POSITIVE {
            (-delta.total() / err).clamp(-MAX_REFLECTION, MAX_REFLECTION)
        } else {
            0.0
        };

        a_prev[..m].copy_from_slice(&a[..m]);

        for j in 1..m {
            a[j] = a_prev[j] + k_m * a_prev[m - j];
        }
        a[m] = k_m;

        err *= (1.0 - k_m) * (1.0 + k_m);
        reflection.push(F::from_f64(k_m));
    }

    let coeffs = a.into_iter().map(F::from_f64).collect();

    Ok(ArModel {
        coeffs,
        reflection,
        variance: F::from_f64(err.max(0.0)),
        order,
    })
}

/// Evaluate the two-sided parametric autoregressive power spectral density (`unit^2 / Hz`)
/// of `model` at every query frequency in `freqs_hz`.
///
/// Uses the standard two-sided convention (Stoica & Moses; MATLAB `pburg`/`pyulear`
/// two-sided):
///
/// `S_AR(f) = (sigma^2 / fs) / |a_0 + sum_{k=1}^p a_k e^{-i 2*pi*k*f/fs}|^2`
///
/// Integrating `S_AR(f)` over `[-fs / 2, fs / 2]` recovers the modeled signal variance.
/// For a one-sided density on `[0, fs / 2]`, double interior frequencies `0 < f < fs / 2`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or
/// non-finite, `model.coeffs.len() != model.order + 1`, `model.coeffs` contains non-finite
/// values or `model.coeffs[0] == 0`, `model.variance` is negative or non-finite, or any
/// entry of `freqs_hz` is non-finite.
pub fn ar_psd<F: Float>(
    model: &ArModel<F>,
    freqs_hz: &[F],
    sample_rate_hz: F,
) -> Result<ArPsdReport<F>, SpectralError> {
    let fs = sample_rate_hz.to_f64();

    if !fs.is_finite() || fs <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "ar_psd sample_rate_hz must be positive and finite".into(),
        });
    }

    if model.order.checked_add(1) != Some(model.coeffs.len()) {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "ar_psd model.coeffs length ({}) must equal model.order + 1",
                model.coeffs.len()
            ),
        });
    }

    let variance = model.variance.to_f64();

    if !variance.is_finite() || variance < 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "ar_psd model.variance must be finite and non-negative".into(),
        });
    }

    let mut coeffs_f64 = Vec::with_capacity(model.coeffs.len());

    for &c in &model.coeffs {
        let v = c.to_f64();

        if !v.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "ar_psd model.coeffs must be finite".into(),
            });
        }

        coeffs_f64.push(v);
    }

    if coeffs_f64[0] == 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "ar_psd model.coeffs[0] must be non-zero".into(),
        });
    }

    let mut psd = Vec::with_capacity(freqs_hz.len());
    let num = variance / fs;
    let max_out = F::MAX.to_f64();

    for &f in freqs_hz {
        let freq = f.to_f64();

        if !freq.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "ar_psd query frequencies must be finite".into(),
            });
        }

        if variance == 0.0 {
            psd.push(F::ZERO);
            continue;
        }

        // Evaluate A(e^{i omega}) = sum_{k=0}^p a_k z^{-k} via Horner's rule.
        let (sin_w, cos_w) = Float::sin_cos_pi(2.0 * freq / fs);
        let z_inv = Complex64::new(cos_w, -sin_w);
        let mut acc = Complex64::ZERO;

        for &ak in coeffs_f64.iter().rev() {
            acc = acc * z_inv + Complex64::new(ak, 0.0);
        }

        let denom = acc.norm_sqr().max(f64::MIN_POSITIVE);
        psd.push(F::from_f64((num / denom).min(max_out)));
    }

    Ok(ArPsdReport {
        freqs: freqs_hz.to_vec(),
        psd,
    })
}
