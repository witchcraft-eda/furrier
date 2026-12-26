//! Parametric autoregressive (`AR`) spectral estimation and super-resolution
//! subspace frequency estimators (`MUSIC` and `ESPRIT`).
//!
//! This module complements non-parametric Fourier estimators (Welch, multitaper,
//! Lomb–Scargle) with high-resolution parametric and eigenstructure methods:
//!
//! - **Autoregressive (AR) spectral estimation:**
//!   - [`ar_burg`]: Exact Burg lattice estimator minimizing forward + backward
//!     prediction error energy at every stage, guaranteeing `|k_m| < 1` and a
//!     strictly stable minimum-phase all-pole model.
//!   - [`ar_yule_walker`]: Biased sample autocorrelation (guaranteed positive
//!     semidefinite Toeplitz) solved via exact Levinson–Durbin recursion.
//!   - [`ar_psd`]: Evaluates the exact two-sided parametric power spectral density
//!     `sigma^2 / (fs * |1 + sum_{k=1}^p a_k e^{-i 2*pi*k*f/fs}|^2)` at arbitrary
//!     query frequencies.
//! - **Subspace super-resolution frequency estimation:**
//!   - [`music_pseudospectrum`] / [`music_pseudospectrum_complex`]: Forward–backward
//!     smoothed covariance eigendecomposition + noise-subspace projection
//!     pseudospectrum `P_MUSIC(f) = 1 / ||E_n^H a(f)||_2^2` with sub-grid peak
//!     refinement.
//!   - [`esprit`] / [`esprit_complex`]: Shift-invariance rotational operator
//!     `Phi = (U_{s,1}^H U_{s,1})^{-1} U_{s,1}^H U_{s,2}` solved via complex
//!     Householder Hessenberg reduction and Wilkinson-shifted implicit QR
//!     iteration, resolving closely spaced tones well below the Rayleigh `fs / N`
//!     FFT resolution limit.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{PI, TAU};

use broomstick_complex::{Complex, Complex64};
use broomstick_core::{Elementary, Float};
use broomstick_sum::{Accumulator, Neumaier};

use crate::SpectralError;

/// Strict upper bound on reflection coefficient magnitude `|k_m| < 1` to keep
/// noiseless deterministic signals strictly minimum-phase.
const MAX_REFLECTION: f64 = 1.0 - 1e-12;

/// Maximum cap for the default covariance subspace dimension `M`.
const DEFAULT_MAX_SUBSPACE_DIM: usize = 48;

/// Maximum cyclic sweeps for Hermitian Jacobi eigendecomposition.
const JACOBI_MAX_SWEEPS: usize = 100;

/// Relative off-diagonal convergence tolerance for Hermitian Jacobi rotations.
const JACOBI_TOL: f64 = 1e-14;

/// Relative subdiagonal deflation tolerance for shifted complex QR iteration.
const QR_DEFLATION_TOL: f64 = 1e-14;

/// Floor on `||E_n^H a(f)||_2^2` preventing infinity/overflow (including in `f32`).
const MUSIC_DENOM_FLOOR: f64 = 1e-30;

/// Angular margin around `0` and `pi` when separating positive-frequency poles
/// in real-signal [`esprit`].
const REAL_POLE_ANGLE_EPS: f64 = 1e-12;

// ---------------------------------------------------------------------------
// Autoregressive (AR) Parametric Spectral Estimation
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Super-Resolution Subspace Estimators (MUSIC & ESPRIT)
// ---------------------------------------------------------------------------

/// Output of [`music_pseudospectrum`] and [`music_pseudospectrum_complex`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MusicReport<F> {
    /// Query frequencies in Hz matching the caller's `freqs_hz`.
    pub freqs: Vec<F>,

    /// MUSIC pseudospectrum `P_MUSIC(f) = 1 / ||E_n^H a(f)||_2^2` evaluated at `freqs`.
    pub pseudospectrum: Vec<F>,

    /// Detected peak frequencies in Hz (up to `num_signals` / `num_tones`), sorted ascending.
    pub peak_freqs: Vec<F>,

    /// Forward–backward covariance eigenvalues sorted in descending order
    /// `lambda_0 >= lambda_1 >= ... >= lambda_{M-1}`.
    pub eigenvalues: Vec<F>,
}

/// Output of [`esprit`] and [`esprit_complex`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EspritReport<F> {
    /// Estimated tone frequencies in Hz, sorted ascending.
    pub freqs_hz: Vec<F>,

    /// Complex signal poles `mu_k = r_k * exp(i * 2 * pi * f_k / fs)` ordered to match `freqs_hz`.
    pub poles: Vec<Complex<F>>,

    /// Forward–backward covariance eigenvalues sorted in descending order
    /// `lambda_0 >= lambda_1 >= ... >= lambda_{M-1}`.
    pub eigenvalues: Vec<F>,
}

/// Compute the MUSIC (MUltiple SIgnal Classification) pseudospectrum for a complex I/Q signal.
///
/// Forms the forward–backward smoothed `M x M` covariance matrix (with `M` defaulting to
/// `min(N / 3, 48).max(num_signals + 2)`), separates the `num_signals`-dimensional signal
/// subspace from the `(M - num_signals)`-dimensional noise subspace `E_n` via cyclic
/// complex Jacobi eigendecomposition, and evaluates `P_MUSIC(f) = 1 / ||E_n^H a(f)||_2^2`
/// at every frequency in `freqs_hz`. Local maxima are refined parabolically on the smooth
/// denominator `||E_n^H a(f)||_2^2` and returned sorted ascending in `peak_freqs`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `num_signals == 0`, `sample_rate_hz` is
/// non-positive or non-finite, `signal` or `freqs_hz` contains non-finite values, or
/// `subspace_dim` / `signal.len()` cannot support the requested signal subspace rank.
pub fn music_pseudospectrum_complex<F: Float>(
    signal: &[Complex<F>],
    num_signals: usize,
    subspace_dim: Option<usize>,
    freqs_hz: &[F],
    sample_rate_hz: F,
) -> Result<MusicReport<F>, SpectralError> {
    if num_signals == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "music_pseudospectrum_complex num_signals must be at least 1".into(),
        });
    }

    let fs = validate_sample_rate(sample_rate_hz, "music_pseudospectrum_complex")?;
    let sig_c64 = complex_slice_to_f64(signal, "music_pseudospectrum_complex")?;
    let freqs_f64 = validate_freqs(freqs_hz, "music_pseudospectrum_complex")?;

    let decomp = subspace_eigen_decomp(&sig_c64, num_signals, subspace_dim)?;
    let (pseudospectrum_f64, denom_f64) = evaluate_music_core(&decomp, num_signals, &freqs_f64, fs);

    let peak_freqs_f64 = extract_music_peaks(
        &freqs_f64,
        &pseudospectrum_f64,
        &denom_f64,
        num_signals,
        None,
    );

    Ok(MusicReport {
        freqs: freqs_hz.to_vec(),
        pseudospectrum: pseudospectrum_f64.into_iter().map(F::from_f64).collect(),
        peak_freqs: peak_freqs_f64.into_iter().map(F::from_f64).collect(),
        eigenvalues: decomp.eigenvalues.into_iter().map(F::from_f64).collect(),
    })
}

/// Compute the MUSIC (MUltiple SIgnal Classification) pseudospectrum for a real signal.
///
/// Each real sinusoid `cos(omega n + phi)` spans two complex exponential dimensions
/// (`e^{+i omega n}` and `e^{-i omega n}`), so the signal subspace rank is set internally
/// to `2 * num_tones`. Extracts up to `num_tones` positive-frequency local maxima in
/// `(0, fs / 2)` sorted ascending in `peak_freqs`.
///
/// ```rust
/// use furrier_spectral::subspace::music_pseudospectrum;
///
/// let fs = 1000.0_f64;
/// let sig: Vec<f64> = (0..128)
///     .map(|n| {
///         let t = (n as f64) / fs;
///         (core::f64::consts::TAU * 100.0 * t).cos()
///             + (core::f64::consts::TAU * 102.5 * t + 0.4).cos()
///     })
///     .collect();
/// let freqs: Vec<f64> = (1..200).map(|k| 80.0 + (k as f64) * 0.25).collect();
/// let rep = music_pseudospectrum(&sig, 2, None, &freqs, fs).unwrap();
/// assert_eq!(rep.peak_freqs.len(), 2);
/// assert!((rep.peak_freqs[0] - 100.0).abs() < 0.25);
/// assert!((rep.peak_freqs[1] - 102.5).abs() < 0.25);
/// ```
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `num_tones == 0`, `2 * num_tones`
/// overflows, `sample_rate_hz` is non-positive or non-finite, `signal` or `freqs_hz`
/// contains non-finite values, or `subspace_dim` / `signal.len()` cannot support rank
/// `2 * num_tones`.
pub fn music_pseudospectrum<F: Float>(
    signal: &[F],
    num_tones: usize,
    subspace_dim: Option<usize>,
    freqs_hz: &[F],
    sample_rate_hz: F,
) -> Result<MusicReport<F>, SpectralError> {
    if num_tones == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "music_pseudospectrum num_tones must be at least 1".into(),
        });
    }

    let rank = num_tones
        .checked_mul(2)
        .ok_or_else(|| SpectralError::InvalidParameter {
            message: "music_pseudospectrum 2 * num_tones overflows usize".into(),
        })?;

    let fs = validate_sample_rate(sample_rate_hz, "music_pseudospectrum")?;
    let sig_c64 = real_slice_to_complex_f64(signal, "music_pseudospectrum")?;
    let freqs_f64 = validate_freqs(freqs_hz, "music_pseudospectrum")?;

    let decomp = subspace_eigen_decomp(&sig_c64, rank, subspace_dim)?;
    let (pseudospectrum_f64, denom_f64) = evaluate_music_core(&decomp, rank, &freqs_f64, fs);

    let peak_freqs_f64 = extract_music_peaks(
        &freqs_f64,
        &pseudospectrum_f64,
        &denom_f64,
        num_tones,
        Some(0.5 * fs),
    );

    Ok(MusicReport {
        freqs: freqs_hz.to_vec(),
        pseudospectrum: pseudospectrum_f64.into_iter().map(F::from_f64).collect(),
        peak_freqs: peak_freqs_f64.into_iter().map(F::from_f64).collect(),
        eigenvalues: decomp.eigenvalues.into_iter().map(F::from_f64).collect(),
    })
}

/// Estimate complex exponential frequencies directly via ESPRIT (Estimation of Signal
/// Parameters via Rotational Invariance Techniques).
///
/// Builds the forward–backward smoothed covariance matrix, extracts the `num_signals`-column
/// signal subspace `U_s`, solves the shift-invariance operator
/// `Phi = (U_{s,1}^H U_{s,1})^{-1} U_{s,1}^H U_{s,2}`, and computes all `num_signals`
/// complex poles `mu_k = r_k e^{i 2*pi*f_k/fs}` via Householder Hessenberg reduction and
/// Wilkinson-shifted implicit QR iteration. Returns frequencies in `[-fs / 2, fs / 2)`
/// sorted ascending alongside their matching complex poles.
///
/// ```rust
/// use furrier_core::Complex;
/// use furrier_spectral::subspace::esprit_complex;
///
/// let fs = 1000.0_f64;
/// let sig: Vec<Complex<f64>> = (0..128)
///     .map(|n| {
///         let t = (n as f64) / fs;
///         Complex::cis(core::f64::consts::TAU * (-120.0) * t)
///             + Complex::cis(core::f64::consts::TAU * 150.0 * t + 0.5)
///     })
///     .collect();
/// let rep = esprit_complex(&sig, 2, None, fs).unwrap();
/// assert!((rep.freqs_hz[0] - (-120.0)).abs() < 1e-6);
/// assert!((rep.freqs_hz[1] - 150.0).abs() < 1e-6);
/// ```
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `num_signals == 0`, `sample_rate_hz` is
/// non-positive or non-finite, `signal` contains non-finite values, `subspace_dim` /
/// `signal.len()` cannot support `num_signals`, or `U_{s,1}^H U_{s,1}` is numerically
/// rank-deficient.
pub fn esprit_complex<F: Float>(
    signal: &[Complex<F>],
    num_signals: usize,
    subspace_dim: Option<usize>,
    sample_rate_hz: F,
) -> Result<EspritReport<F>, SpectralError> {
    if num_signals == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "esprit_complex num_signals must be at least 1".into(),
        });
    }

    let fs = validate_sample_rate(sample_rate_hz, "esprit_complex")?;
    let sig_c64 = complex_slice_to_f64(signal, "esprit_complex")?;

    let (raw_poles, eigenvalues) = esprit_poles(&sig_c64, num_signals, subspace_dim)?;
    let half_fs = 0.5 * fs;

    let mut pairs: Vec<(f64, Complex64)> = raw_poles
        .into_iter()
        .map(|pole| {
            let mut freq = (pole.arg() / TAU) * fs;

            if freq >= half_fs {
                freq -= fs;
            } else if freq < -half_fs {
                freq += fs;
            }

            let freq = if freq == 0.0 { 0.0 } else { freq };

            (freq, pole)
        })
        .collect();

    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut freqs_hz = Vec::with_capacity(pairs.len());
    let mut poles = Vec::with_capacity(pairs.len());

    for (freq, pole) in pairs {
        freqs_hz.push(F::from_f64(freq));
        poles.push(Complex::new(F::from_f64(pole.re), F::from_f64(pole.im)));
    }

    Ok(EspritReport {
        freqs_hz,
        poles,
        eigenvalues: eigenvalues.into_iter().map(F::from_f64).collect(),
    })
}

/// Estimate real sinusoid frequencies directly via ESPRIT, resolving closely spaced tones
/// well below the Rayleigh `fs / N` FFT bin resolution limit.
///
/// Uses signal subspace rank `2 * num_tones` (matching conjugate exponential pairs
/// `e^{+i omega n}` and `e^{-i omega n}`), extracts the `num_tones` positive-frequency
/// poles with `arg(mu_k) in (0, pi)`, and returns `num_tones` frequencies in `(0, fs / 2)`
/// sorted ascending alongside their complex poles.
///
/// ```rust
/// use furrier_spectral::subspace::esprit;
///
/// // Two tones separated by 0.25 * fs / N (4x finer than one FFT bin).
/// let fs = 1000.0_f64;
/// let n = 128usize;
/// let df_fft = fs / (n as f64);
/// let f1 = 150.0;
/// let f2 = f1 + 0.25 * df_fft;
/// let sig: Vec<f64> = (0..n)
///     .map(|i| {
///         let t = (i as f64) / fs;
///         (core::f64::consts::TAU * f1 * t).cos()
///             + (core::f64::consts::TAU * f2 * t + 0.7).cos()
///     })
///     .collect();
/// let rep = esprit(&sig, 2, None, fs).unwrap();
/// assert!((rep.freqs_hz[0] - f1).abs() < 1e-6);
/// assert!((rep.freqs_hz[1] - f2).abs() < 1e-6);
/// ```
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `num_tones == 0`, `2 * num_tones`
/// overflows, `sample_rate_hz` is non-positive or non-finite, `signal` contains non-finite
/// values, `subspace_dim` / `signal.len()` cannot support rank `2 * num_tones`, or
/// `U_{s,1}^H U_{s,1}` is numerically rank-deficient.
pub fn esprit<F: Float>(
    signal: &[F],
    num_tones: usize,
    subspace_dim: Option<usize>,
    sample_rate_hz: F,
) -> Result<EspritReport<F>, SpectralError> {
    if num_tones == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "esprit num_tones must be at least 1".into(),
        });
    }

    let rank = num_tones
        .checked_mul(2)
        .ok_or_else(|| SpectralError::InvalidParameter {
            message: "esprit 2 * num_tones overflows usize".into(),
        })?;

    let fs = validate_sample_rate(sample_rate_hz, "esprit")?;
    let sig_c64 = real_slice_to_complex_f64(signal, "esprit")?;

    let (raw_poles, eigenvalues) = esprit_poles(&sig_c64, rank, subspace_dim)?;
    let selected = select_real_positive_poles(&raw_poles, num_tones, fs);

    let mut freqs_hz = Vec::with_capacity(selected.len());
    let mut poles = Vec::with_capacity(selected.len());

    for (freq, pole) in selected {
        freqs_hz.push(F::from_f64(freq));
        poles.push(Complex::new(F::from_f64(pole.re), F::from_f64(pole.im)));
    }

    Ok(EspritReport {
        freqs_hz,
        poles,
        eigenvalues: eigenvalues.into_iter().map(F::from_f64).collect(),
    })
}

// ---------------------------------------------------------------------------
// Input Validation & Shared Subspace Building Blocks
// ---------------------------------------------------------------------------

fn validate_sample_rate<F: Float>(sample_rate_hz: F, caller: &str) -> Result<f64, SpectralError> {
    let fs = sample_rate_hz.to_f64();

    if !fs.is_finite() || fs <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: format!("{caller} sample_rate_hz must be positive and finite"),
        });
    }

    Ok(fs)
}

fn validate_freqs<F: Float>(freqs_hz: &[F], caller: &str) -> Result<Vec<f64>, SpectralError> {
    let mut out = Vec::with_capacity(freqs_hz.len());

    for &f in freqs_hz {
        let v = f.to_f64();
        if !v.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: format!("{caller} query frequencies must be finite"),
            });
        }

        out.push(v);
    }

    Ok(out)
}

fn complex_slice_to_f64<F: Float>(
    signal: &[Complex<F>],
    caller: &str,
) -> Result<Vec<Complex64>, SpectralError> {
    let mut out = Vec::with_capacity(signal.len());

    for &z in signal {
        let c = Complex64::new(z.re.to_f64(), z.im.to_f64());
        if !c.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: format!("{caller} signal must contain only finite samples"),
            });
        }

        out.push(c);
    }

    Ok(out)
}

fn real_slice_to_complex_f64<F: Float>(
    signal: &[F],
    caller: &str,
) -> Result<Vec<Complex64>, SpectralError> {
    let mut out = Vec::with_capacity(signal.len());

    for &x in signal {
        let v = x.to_f64();
        if !v.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: format!("{caller} signal must contain only finite samples"),
            });
        }

        out.push(Complex64::new(v, 0.0));
    }

    Ok(out)
}

/// Resolve and validate the covariance subspace dimension `M`.
fn resolve_subspace_dim(
    n: usize,
    rank: usize,
    subspace_dim: Option<usize>,
) -> Result<usize, SpectralError> {
    let min_snapshots = rank.div_ceil(2).max(2);
    let max_m = n.saturating_add(1).saturating_sub(min_snapshots);

    match subspace_dim {
        Some(m) => {
            if m <= rank {
                return Err(SpectralError::InvalidParameter {
                    message: format!(
                        "subspace_dim ({m}) must strictly exceed signal subspace rank ({rank})"
                    ),
                });
            }

            if m >= n {
                return Err(SpectralError::InvalidParameter {
                    message: format!(
                        "subspace_dim ({m}) must be strictly less than signal length ({n})"
                    ),
                });
            }

            let snapshots = n - m + 1;
            if snapshots.saturating_mul(2) < rank {
                return Err(SpectralError::InvalidParameter {
                    message: format!(
                        "insufficient snapshots ({snapshots}) for signal subspace rank ({rank})"
                    ),
                });
            }

            Ok(m)
        }
        None => {
            if max_m <= rank {
                return Err(SpectralError::InvalidParameter {
                    message: format!(
                        "signal length ({n}) is too short for signal subspace rank ({rank})"
                    ),
                });
            }

            let default_m = (n / 3)
                .min(DEFAULT_MAX_SUBSPACE_DIM)
                .max(rank + 2)
                .min(max_m);

            Ok(default_m)
        }
    }
}

/// Build the `m x m` forward–backward smoothed Hermitian covariance matrix
/// `R_fb = 0.5 * (R_f + J R_f^* J)` stored row-major in `O(m * n)` time using shift-invariance
/// along every diagonal with ~106-bit `DoubleDouble` compensated updates so extreme dynamic-range
/// spikes never suffer subtractive cancellation.
fn forward_backward_covariance(signal: &[Complex64], m: usize) -> Vec<Complex64> {
    use broomstick_core::DoubleDouble;

    #[inline]
    fn dd_add_prod(acc: DoubleDouble, a: f64, b: f64) -> DoubleDouble {
        acc + DoubleDouble::new(a, 0.0) * DoubleDouble::new(b, 0.0)
    }

    let n = signal.len();
    let num_snapshots = n - m + 1;
    let inv_l = 1.0 / (num_snapshots as f64);

    let mut rf = vec![Complex64::ZERO; m * m];

    for lag in 0..m {
        // Compute top-of-diagonal entry `R_f[0, lag] = (1/L) sum_{t=0}^{L-1} x[t] * conj(x[t + lag])`.
        let mut re_sum = DoubleDouble::new(0.0, 0.0);
        let mut im_sum = DoubleDouble::new(0.0, 0.0);

        for t in 0..num_snapshots {
            let a = signal[t];
            let b = signal[t + lag];
            re_sum = dd_add_prod(re_sum, a.re, b.re);
            re_sum = dd_add_prod(re_sum, a.im, b.im);

            if lag != 0 {
                im_sum = dd_add_prod(im_sum, a.im, b.re);
                im_sum = dd_add_prod(im_sum, -a.re, b.im);
            }
        }

        let entry0 = if lag == 0 {
            Complex64::new(re_sum.rounded() * inv_l, 0.0)
        } else {
            Complex64::new(re_sum.rounded() * inv_l, im_sum.rounded() * inv_l)
        };
        rf[lag] = entry0;
        if lag != 0 {
            rf[lag * m] = entry0.conj();
        }

        // Shift down the diagonal `(i, i + lag)` in `O(1)` per entry:
        // `S(i) = S(i - 1) - x[i - 1] * conj(x[i - 1 + lag]) + x[i - 1 + L] * conj(x[i - 1 + L + lag])`.
        for i in 1..(m - lag) {
            let j = i + lag;
            let old_a = signal[i - 1];
            let old_b = signal[j - 1];
            let new_a = signal[i - 1 + num_snapshots];
            let new_b = signal[j - 1 + num_snapshots];

            re_sum = dd_add_prod(re_sum, -old_a.re, old_b.re);
            re_sum = dd_add_prod(re_sum, -old_a.im, old_b.im);
            re_sum = dd_add_prod(re_sum, new_a.re, new_b.re);
            re_sum = dd_add_prod(re_sum, new_a.im, new_b.im);

            if lag != 0 {
                im_sum = dd_add_prod(im_sum, -old_a.im, old_b.re);
                im_sum = dd_add_prod(im_sum, old_a.re, old_b.im);
                im_sum = dd_add_prod(im_sum, new_a.im, new_b.re);
                im_sum = dd_add_prod(im_sum, -new_a.re, new_b.im);
            }

            let entry = if lag == 0 {
                Complex64::new(re_sum.rounded() * inv_l, 0.0)
            } else {
                Complex64::new(re_sum.rounded() * inv_l, im_sum.rounded() * inv_l)
            };

            rf[i * m + j] = entry;
            if lag != 0 {
                rf[j * m + i] = entry.conj();
            }
        }
    }

    let mut r_fb = vec![Complex64::ZERO; m * m];

    for i in 0..m {
        let rev_i = m - 1 - i;

        for j in i..m {
            let rev_j = m - 1 - j;
            let fwd = rf[i * m + j];
            let bwd = rf[rev_i * m + rev_j].conj();

            let avg = if i == j {
                Complex64::new(f64::midpoint(fwd.re, bwd.re), 0.0)
            } else {
                Complex64::new(f64::midpoint(fwd.re, bwd.re), f64::midpoint(fwd.im, bwd.im))
            };

            r_fb[i * m + j] = avg;
            if i != j {
                r_fb[j * m + i] = avg.conj();
            }
        }
    }

    r_fb
}

struct SubspaceDecomp {
    dim: usize,
    eigenvalues: Vec<f64>,
    /// Row-major `dim x dim` unitary eigenvector matrix (columns ordered by descending eigenvalue).
    eigenvectors: Vec<Complex64>,
}

/// Compute the forward–backward covariance matrix and its descending eigendecomposition.
fn subspace_eigen_decomp(
    signal: &[Complex64],
    rank: usize,
    subspace_dim: Option<usize>,
) -> Result<SubspaceDecomp, SpectralError> {
    let dim = resolve_subspace_dim(signal.len(), rank, subspace_dim)?;
    let cov = forward_backward_covariance(signal, dim);
    let (mut eigenvalues, eigenvectors) = jacobi_hermitian_eigen(&cov, dim);

    for ev in &mut eigenvalues {
        *ev = ev.max(0.0);
    }

    Ok(SubspaceDecomp {
        dim,
        eigenvalues,
        eigenvectors,
    })
}

/// Exact Hermitian eigendecomposition `A = U Lambda U^H` via cyclic complex Jacobi rotations.
///
/// Returns `(eigenvalues, eigenvectors)` with eigenvalues sorted descending
/// (`lambda_0 >= ... >= lambda_{m-1}`) and orthonormal eigenvector columns stored row-major.
fn jacobi_hermitian_eigen(matrix: &[Complex64], m: usize) -> (Vec<f64>, Vec<Complex64>) {
    let mut a = matrix.to_vec();
    let mut u = vec![Complex64::ZERO; m * m];

    for i in 0..m {
        u[i * m + i] = Complex64::ONE;
    }

    let mut scale = 0.0_f64;

    for &entry in &a {
        scale = scale.max(entry.norm());
    }

    if scale == 0.0 {
        return (vec![0.0_f64; m], u);
    }

    let tol = JACOBI_TOL * scale;
    let skip_tol = 0.1 * tol;

    for _sweep in 0..JACOBI_MAX_SWEEPS {
        let mut max_off = 0.0_f64;

        for p in 0..m {
            for q in (p + 1)..m {
                let r = a[p * m + q].norm();
                if r > max_off {
                    max_off = r;
                }
            }
        }

        if max_off <= tol {
            break;
        }

        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];
                let r = apq.norm();

                if r <= skip_tol {
                    continue;
                }

                let a_pp = a[p * m + p].re;
                let a_qq = a[q * m + q].re;
                let w = apq / r;

                let tau = (a_qq - a_pp) / (2.0 * r);
                let denom = tau.abs() + Float::hypot(1.0, tau);
                let t = if tau >= 0.0 {
                    1.0 / denom
                } else {
                    -1.0 / denom
                };

                let c = 1.0 / Float::hypot(1.0, t);
                let s = t * c;
                let sw = w * s;
                let sw_conj = sw.conj();

                for k in 0..m {
                    if k == p || k == q {
                        continue;
                    }

                    let akp = a[k * m + p];
                    let akq = a[k * m + q];

                    let new_akp = akp * c - akq * sw_conj;
                    let new_akq = akp * sw + akq * c;

                    a[k * m + p] = new_akp;
                    a[p * m + k] = new_akp.conj();
                    a[k * m + q] = new_akq;
                    a[q * m + k] = new_akq.conj();
                }

                a[p * m + p] = Complex64::new(a_pp - t * r, 0.0);
                a[q * m + q] = Complex64::new(a_qq + t * r, 0.0);
                a[p * m + q] = Complex64::ZERO;
                a[q * m + p] = Complex64::ZERO;

                for k in 0..m {
                    let ukp = u[k * m + p];
                    let ukq = u[k * m + q];

                    u[k * m + p] = ukp * c - ukq * sw_conj;
                    u[k * m + q] = ukp * sw + ukq * c;
                }
            }
        }
    }

    let mut order: Vec<(f64, usize)> = (0..m).map(|i| (a[i * m + i].re, i)).collect();
    order.sort_by(|x, y| y.0.total_cmp(&x.0));

    let eigenvalues: Vec<f64> = order.iter().map(|&(ev, _)| ev).collect();
    let mut sorted_u = vec![Complex64::ZERO; m * m];

    for (new_col, &(_, old_col)) in order.iter().enumerate() {
        for row in 0..m {
            sorted_u[row * m + new_col] = u[row * m + old_col];
        }
    }

    (eigenvalues, sorted_u)
}

// ---------------------------------------------------------------------------
// MUSIC Evaluation & Sub-Grid Peak Extraction
// ---------------------------------------------------------------------------

/// Evaluate `P_MUSIC(f) = 1 / ||E_n^H a(f)||_2^2` and raw denominator `||E_n^H a(f)||_2^2`.
fn evaluate_music_core(
    decomp: &SubspaceDecomp,
    rank: usize,
    freqs_hz: &[f64],
    fs: f64,
) -> (Vec<f64>, Vec<f64>) {
    let m = decomp.dim;
    let noise_dim = m - rank;

    // Store conjugated noise eigenvectors row-major (`noise_dim x m`) for contiguous dots.
    let mut noise_conj = Vec::with_capacity(noise_dim * m);

    for col in rank..m {
        for row in 0..m {
            noise_conj.push(decomp.eigenvectors[row * m + col].conj());
        }
    }

    let mut steering = vec![Complex64::ZERO; m];
    let mut pseudospectrum = Vec::with_capacity(freqs_hz.len());
    let mut denoms = Vec::with_capacity(freqs_hz.len());

    for &freq in freqs_hz {
        let two_f_over_fs = 2.0 * freq / fs;
        let (sin_w, cos_w) = Float::sin_cos_pi(two_f_over_fs);
        let step = Complex64::new(cos_w, sin_w);
        let mut cur = Complex64::ONE;

        for (k, slot) in steering.iter_mut().enumerate() {
            *slot = cur;

            if m > 64 && (k + 1).is_multiple_of(64) {
                let (sk, ck) = Float::sin_cos_pi(((k + 1) as f64) * two_f_over_fs);
                cur = Complex64::new(ck, sk);
            } else {
                cur *= step;
            }
        }

        let mut proj_sq = 0.0_f64;

        for n_idx in 0..noise_dim {
            let row = &noise_conj[n_idx * m..(n_idx + 1) * m];
            let mut dot_re = 0.0_f64;
            let mut dot_im = 0.0_f64;

            for (&u_conj, &a_k) in row.iter().zip(steering.iter()) {
                dot_re += u_conj.re * a_k.re - u_conj.im * a_k.im;
                dot_im += u_conj.re * a_k.im + u_conj.im * a_k.re;
            }

            proj_sq += dot_re * dot_re + dot_im * dot_im;
        }

        denoms.push(proj_sq);
        pseudospectrum.push(1.0 / proj_sq.max(MUSIC_DENOM_FLOOR));
    }

    (pseudospectrum, denoms)
}

/// Extract up to `target_peaks` local maxima from the MUSIC pseudospectrum.
///
/// When `positive_nyquist_hz` is `Some(nyq)`, restricts candidates to `(0, nyq)` for
/// real-valued signals. Uses exact 3-point parabolic refinement on the smooth denominator
/// `D(f) = ||E_n^H a(f)||_2^2` around strict interior maxima.
fn extract_music_peaks(
    freqs: &[f64],
    pseudospectrum: &[f64],
    denoms: &[f64],
    target_peaks: usize,
    positive_nyquist_hz: Option<f64>,
) -> Vec<f64> {
    if freqs.is_empty() || target_peaks == 0 {
        return Vec::new();
    }

    let mut order: Vec<usize> = (0..freqs.len())
        .filter(|&i| match positive_nyquist_hz {
            Some(nyq) => freqs[i] > 0.0 && freqs[i] < nyq,
            None => true,
        })
        .collect();

    if order.is_empty() {
        return Vec::new();
    }

    order.sort_by(|&a, &b| freqs[a].total_cmp(&freqs[b]));

    let m = order.len();

    if m == 1 {
        return vec![freqs[order[0]]];
    }

    let mut interior_peaks: Vec<(f64, f64)> = Vec::new();
    let mut boundary_peaks: Vec<(f64, f64)> = Vec::new();

    let mut i = 0usize;

    while i < m {
        let val = pseudospectrum[order[i]];
        let mut j = i;

        while j + 1 < m && pseudospectrum[order[j + 1]] == val {
            j += 1;
        }

        let left_lower = i > 0 && val > pseudospectrum[order[i - 1]];
        let right_lower = j + 1 < m && val > pseudospectrum[order[j + 1]];

        if left_lower && right_lower {
            let peak_f = if i == j {
                let i0 = order[i - 1];
                let i1 = order[i];
                let i2 = order[i + 1];
                refine_parabolic_min(
                    freqs[i0], denoms[i0], freqs[i1], denoms[i1], freqs[i2], denoms[i2],
                )
            } else {
                f64::midpoint(freqs[order[i]], freqs[order[j]])
            };

            interior_peaks.push((peak_f, val));
        } else if (i == 0 && right_lower) || (j + 1 == m && left_lower) {
            let peak_f = f64::midpoint(freqs[order[i]], freqs[order[j]]);
            boundary_peaks.push((peak_f, val));
        }

        i = j + 1;
    }

    interior_peaks.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut chosen: Vec<f64> = interior_peaks
        .iter()
        .take(target_peaks)
        .map(|&(f, _)| f)
        .collect();

    if chosen.len() < target_peaks && !boundary_peaks.is_empty() {
        boundary_peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
        let remaining = target_peaks - chosen.len();

        for &(f, _) in boundary_peaks.iter().take(remaining) {
            chosen.push(f);
        }
    }

    chosen.sort_by(|a, b| a.total_cmp(b));
    chosen
}

/// Exact 3-point quadratic minimum vertex for non-uniform `(x0, y0), (x1, y1), (x2, y2)`.
#[inline]
fn refine_parabolic_min(x0: f64, y0: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    let h0 = x1 - x0;
    let h1 = x2 - x1;

    if h0 <= 0.0 || h1 <= 0.0 {
        return x1;
    }

    let d0 = (y1 - y0) / h0;
    let d1 = (y2 - y1) / h1;

    if d0 >= 0.0 || d1 <= 0.0 {
        return x1;
    }

    let denom = 2.0 * (d1 - d0);

    if denom <= 0.0 || !denom.is_finite() {
        return x1;
    }

    let shift = -(h1 * d0 + h0 * d1) / denom;
    let refined = x1 + shift;

    if refined.is_finite() && refined > x0 && refined < x2 {
        refined
    } else {
        x1
    }
}

// ---------------------------------------------------------------------------
// ESPRIT Shift-Invariance & Complex Eigenvalue Solver
// ---------------------------------------------------------------------------

/// Compute the `rank` complex ESPRIT poles and covariance eigenvalues.
fn esprit_poles(
    signal: &[Complex64],
    rank: usize,
    subspace_dim: Option<usize>,
) -> Result<(Vec<Complex64>, Vec<f64>), SpectralError> {
    let decomp = subspace_eigen_decomp(signal, rank, subspace_dim)?;
    let m = decomp.dim;
    let rows = m - 1;

    // Form G = U_{s,1}^H U_{s,1} and B = U_{s,1}^H U_{s,2} (`rank x rank`).
    let mut gram = vec![Complex64::ZERO; rank * rank];
    let mut cross = vec![Complex64::ZERO; rank * rank];

    for i in 0..rank {
        for j in 0..rank {
            let mut g_re = Accumulator::<f64, Neumaier>::new();
            let mut g_im = Accumulator::<f64, Neumaier>::new();
            let mut b_re = Accumulator::<f64, Neumaier>::new();
            let mut b_im = Accumulator::<f64, Neumaier>::new();

            for r in 0..rows {
                let u1_i = decomp.eigenvectors[r * m + i];
                let u1_j = decomp.eigenvectors[r * m + j];
                let u2_j = decomp.eigenvectors[(r + 1) * m + j];

                // conj(u1_i) * u1_j
                g_re.add_product(u1_i.re, u1_j.re);
                g_re.add_product(u1_i.im, u1_j.im);
                g_im.add_product(u1_i.re, u1_j.im);
                g_im.add_product(-u1_i.im, u1_j.re);

                // conj(u1_i) * u2_j
                b_re.add_product(u1_i.re, u2_j.re);
                b_re.add_product(u1_i.im, u2_j.im);
                b_im.add_product(u1_i.re, u2_j.im);
                b_im.add_product(-u1_i.im, u2_j.re);
            }

            gram[i * rank + j] = Complex64::new(g_re.total(), g_im.total());
            cross[i * rank + j] = Complex64::new(b_re.total(), b_im.total());
        }
    }

    let phi = solve_complex_linear_multi(&gram, &cross, rank)?;
    let poles = complex_qr_eigenvalues(&phi, rank);

    Ok((poles, decomp.eigenvalues))
}

/// Select `num_tones` positive-frequency `(freq_hz, pole)` pairs for real-signal [`esprit`].
fn select_real_positive_poles(
    raw_poles: &[Complex64],
    num_tones: usize,
    fs: f64,
) -> Vec<(f64, Complex64)> {
    let mut upper: Vec<(f64, Complex64)> = Vec::new();
    let mut near_real: Vec<(f64, Complex64)> = Vec::new();
    let mut lower: Vec<(f64, Complex64)> = Vec::new();

    for &pole in raw_poles {
        let omega = pole.arg();

        if omega > REAL_POLE_ANGLE_EPS && omega < PI - REAL_POLE_ANGLE_EPS {
            upper.push(((omega / TAU) * fs, pole));
        } else if omega < -REAL_POLE_ANGLE_EPS && omega > -(PI - REAL_POLE_ANGLE_EPS) {
            lower.push(((-omega / TAU) * fs, pole.conj()));
        } else {
            near_real.push(((omega.abs() / TAU) * fs, pole));
        }
    }

    if upper.len() > num_tones {
        upper.sort_by(|a, b| {
            let da = (a.1.norm() - 1.0).abs();
            let db = (b.1.norm() - 1.0).abs();
            da.total_cmp(&db)
        });
        upper.truncate(num_tones);
    } else if upper.len() < num_tones {
        near_real.sort_by(|a, b| {
            let da = (a.1.norm() - 1.0).abs();
            let db = (b.1.norm() - 1.0).abs();
            da.total_cmp(&db)
        });

        let need_real = num_tones - upper.len();
        upper.extend(near_real.into_iter().take(need_real));

        if upper.len() < num_tones {
            lower.sort_by(|a, b| {
                let da = (a.1.norm() - 1.0).abs();
                let db = (b.1.norm() - 1.0).abs();
                da.total_cmp(&db)
            });

            let need_lower = num_tones - upper.len();
            upper.extend(lower.into_iter().take(need_lower));
        }
    }

    upper.sort_by(|a, b| a.0.total_cmp(&b.0));
    upper
}

/// Solve `A X = B` for `p x p` complex matrices via partial-pivoted Gaussian elimination.
fn solve_complex_linear_multi(
    a: &[Complex64],
    b: &[Complex64],
    p: usize,
) -> Result<Vec<Complex64>, SpectralError> {
    let mut lu = a.to_vec();
    let mut rhs = b.to_vec();

    let mut max_norm_sq = 0.0_f64;

    for &entry in &lu {
        max_norm_sq = max_norm_sq.max(entry.norm_sqr());
    }

    if max_norm_sq <= f64::MIN_POSITIVE || !max_norm_sq.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "ESPRIT signal subspace matrix U_{s,1}^H U_{s,1} is singular".into(),
        });
    }

    let singular_tol = 1e-28 * max_norm_sq;

    for col in 0..p {
        let mut piv_row = col;
        let mut piv_norm_sq = lu[col * p + col].norm_sqr();

        for row in (col + 1)..p {
            let ns = lu[row * p + col].norm_sqr();
            if ns > piv_norm_sq {
                piv_norm_sq = ns;
                piv_row = row;
            }
        }

        if piv_norm_sq <= singular_tol || !piv_norm_sq.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "ESPRIT signal subspace matrix U_{s,1}^H U_{s,1} is rank-deficient".into(),
            });
        }

        if piv_row != col {
            for k in col..p {
                lu.swap(col * p + k, piv_row * p + k);
            }

            for k in 0..p {
                rhs.swap(col * p + k, piv_row * p + k);
            }
        }

        let pivot = lu[col * p + col];

        for row in (col + 1)..p {
            let factor = lu[row * p + col] / pivot;
            lu[row * p + col] = Complex64::ZERO;

            for k in (col + 1)..p {
                let val = lu[col * p + k];
                lu[row * p + k] -= factor * val;
            }

            for k in 0..p {
                let val = rhs[col * p + k];
                rhs[row * p + k] -= factor * val;
            }
        }
    }

    for row in (0..p).rev() {
        let pivot = lu[row * p + row];

        for col in 0..p {
            let mut sum = rhs[row * p + col];

            for k in (row + 1)..p {
                sum -= lu[row * p + k] * rhs[k * p + col];
            }

            rhs[row * p + col] = sum / pivot;
        }
    }

    Ok(rhs)
}

/// Reduce a `p x p` complex matrix in-place to upper Hessenberg form via unitary
/// Householder reflections `H <- P H P`.
fn hessenberg_reduce(h: &mut [Complex64], p: usize) {
    if p <= 2 {
        return;
    }

    let mut v = vec![Complex64::ZERO; p];

    for k in 0..(p - 2) {
        let len = p - 1 - k;
        let mut max_abs = 0.0_f64;

        for i in 0..len {
            let entry = h[(k + 1 + i) * p + k];
            max_abs = max_abs.max(entry.re.abs().max(entry.im.abs()));
        }

        if max_abs <= f64::MIN_POSITIVE {
            for i in (k + 2)..p {
                h[i * p + k] = Complex64::ZERO;
            }
            continue;
        }

        let mut sigma_sq = 0.0_f64;

        for i in 0..len {
            let scaled = h[(k + 1 + i) * p + k] / max_abs;
            v[i] = scaled;
            sigma_sq += scaled.norm_sqr();
        }

        let sigma = Elementary::sqrt(sigma_sq);
        let r0 = v[0].norm();

        let alpha_scaled = if r0 > 0.0 {
            -(v[0] * (sigma / r0))
        } else {
            Complex64::new(-sigma, 0.0)
        };

        v[0] -= alpha_scaled;

        let mut v_norm_sq = 0.0_f64;

        for vi in &v[..len] {
            v_norm_sq += vi.norm_sqr();
        }

        if v_norm_sq <= f64::MIN_POSITIVE {
            continue;
        }

        let beta = 2.0 / v_norm_sq;

        // Column `k` transforms analytically to `alpha * e_0`.
        h[(k + 1) * p + k] = alpha_scaled * max_abs;

        for i in (k + 2)..p {
            h[i * p + k] = Complex64::ZERO;
        }

        // Left-apply `P = I - beta v v^H` to columns `(k + 1)..p`.
        for j in (k + 1)..p {
            let mut dot = Complex64::ZERO;

            for i in 0..len {
                dot += v[i].conj() * h[(k + 1 + i) * p + j];
            }

            let s = dot * beta;

            for i in 0..len {
                h[(k + 1 + i) * p + j] -= v[i] * s;
            }
        }

        // Right-apply `P = I - beta v v^H` to rows `0..p`.
        for i in 0..p {
            let mut dot = Complex64::ZERO;

            for j in 0..len {
                dot += h[i * p + (k + 1 + j)] * v[j];
            }

            let s = dot * beta;

            for j in 0..len {
                h[i * p + (k + 1 + j)] -= s * v[j].conj();
            }
        }
    }
}

/// Complex unitary Givens rotation `(c, s)` with `c >= 0` and `c^2 + |s|^2 = 1`
/// satisfying `-conj(s) * a + c * b = 0`.
#[inline]
fn complex_givens(a: Complex64, b: Complex64) -> (f64, Complex64) {
    let nb = b.norm();

    if nb == 0.0 {
        return (1.0, Complex64::ZERO);
    }

    let na = a.norm();

    if na == 0.0 {
        return (0.0, b.conj() / nb);
    }

    let r = Float::hypot(na, nb);
    let c = na / r;
    let s = (a / na) * (b.conj() / r);

    (c, s)
}

/// Exact eigenvalues of a `2 x 2` complex matrix `[[a, b], [c, d]]`.
#[inline]
fn eig_2x2(a: Complex64, b: Complex64, c: Complex64, d: Complex64) -> (Complex64, Complex64) {
    if (b.re == 0.0 && b.im == 0.0) || (c.re == 0.0 && c.im == 0.0) {
        return (a, d);
    }

    let scale = a.norm().max(b.norm()).max(c.norm()).max(d.norm());

    if scale == 0.0 {
        return (Complex64::ZERO, Complex64::ZERO);
    }

    let (sa, sb, sc, sd, rescale) = if !(1e-100..=1e100).contains(&scale) {
        (a / scale, b / scale, c / scale, d / scale, scale)
    } else {
        (a, b, c, d, 1.0)
    };

    let mid = Complex64::new(f64::midpoint(sa.re, sd.re), f64::midpoint(sa.im, sd.im));
    let half_diff = Complex64::new(0.5 * (sa.re - sd.re), 0.5 * (sa.im - sd.im));
    let delta = (half_diff * half_diff + sb * sc).sqrt();

    let align = mid.re * delta.re + mid.im * delta.im;
    let s = if align >= 0.0 { delta } else { -delta };
    let lam1 = mid + s;
    let lam2_direct = mid - s;

    let det = sa * sd - sb * sc;
    let det_ref = (sa.norm() * sd.norm()).max(sb.norm() * sc.norm());

    let lam2 = if lam1.norm_sqr() > 0.0
        && lam2_direct.norm_sqr() < 0.25 * lam1.norm_sqr()
        && det.norm() >= 0.25 * det_ref
    {
        det / lam1
    } else {
        lam2_direct
    };

    (lam1 * rescale, lam2 * rescale)
}

/// Compute all `p` complex eigenvalues of a general `p x p` complex matrix via
/// Householder Hessenberg reduction and implicit Wilkinson-shifted QR iteration.
fn complex_qr_eigenvalues(matrix: &[Complex64], p: usize) -> Vec<Complex64> {
    if p == 0 {
        return Vec::new();
    }

    if p == 1 {
        return vec![matrix[0]];
    }

    if p == 2 {
        let (l1, l2) = eig_2x2(matrix[0], matrix[1], matrix[2], matrix[3]);
        return vec![l1, l2];
    }

    let mut h = matrix.to_vec();
    let mut h_norm = 0.0_f64;

    for &entry in &h {
        h_norm = h_norm.max(entry.norm());
    }

    if h_norm == 0.0 {
        return vec![Complex64::ZERO; p];
    }

    hessenberg_reduce(&mut h, p);

    let max_iters = 60usize.saturating_mul(p);
    let mut total_iters = 0usize;
    let mut since_deflation = 0usize;
    let mut hi = p - 1;
    let mut eigs = Vec::with_capacity(p);

    while eigs.len() < p {
        if hi == 0 {
            eigs.push(h[0]);
            break;
        }

        // Deflate negligible subdiagonal entries from bottom upward.
        let mut lo = 0usize;

        for l in (1..=hi).rev() {
            let diag_scale = h[(l - 1) * p + (l - 1)].norm() + h[l * p + l].norm();
            let threshold = QR_DEFLATION_TOL * if diag_scale > 0.0 { diag_scale } else { h_norm };

            if h[l * p + (l - 1)].norm() <= threshold {
                h[l * p + (l - 1)] = Complex64::ZERO;
                lo = l;
                break;
            }
        }

        if lo == hi {
            eigs.push(h[hi * p + hi]);
            hi -= 1;
            since_deflation = 0;
            continue;
        }

        if lo + 1 == hi {
            let (l1, l2) = eig_2x2(
                h[lo * p + lo],
                h[lo * p + hi],
                h[hi * p + lo],
                h[hi * p + hi],
            );
            eigs.push(l1);
            eigs.push(l2);
            since_deflation = 0;

            if lo == 0 {
                break;
            }

            hi = lo - 1;
            continue;
        }

        if total_iters >= max_iters {
            for k in 0..=hi {
                eigs.push(h[k * p + k]);
            }
            break;
        }

        total_iters += 1;
        since_deflation += 1;

        let sigma = if since_deflation.is_multiple_of(10) {
            // Exceptional shift to break cyclic/permutation symmetry.
            let sub = h[hi * p + (hi - 1)].norm() + h[(hi - 1) * p + (hi - 2)].norm();
            let shift_mag = if sub > 0.0 { sub } else { h_norm };
            let angle = ((since_deflation / 10) as f64) * 1.1 + 0.5;
            h[hi * p + hi] + Complex64::cis(angle) * shift_mag
        } else {
            // Wilkinson shift: eigenvalue of trailing 2 x 2 block closest to H[hi, hi].
            let a = h[(hi - 1) * p + (hi - 1)];
            let b = h[(hi - 1) * p + hi];
            let c = h[hi * p + (hi - 1)];
            let d = h[hi * p + hi];
            let (w1, w2) = eig_2x2(a, b, c, d);

            if (w1 - d).norm_sqr() <= (w2 - d).norm_sqr() {
                w1
            } else {
                w2
            }
        };

        // Implicit single-shift Francis QR bulge chase on active block `lo..=hi`.
        let (c0, s0) = complex_givens(h[lo * p + lo] - sigma, h[(lo + 1) * p + lo]);
        let s0_conj = s0.conj();

        for j in lo..=hi {
            let x = h[lo * p + j];
            let y = h[(lo + 1) * p + j];
            h[lo * p + j] = x * c0 + s0 * y;
            h[(lo + 1) * p + j] = y * c0 - s0_conj * x;
        }

        let row_end0 = (lo + 2).min(hi);

        for i in lo..=row_end0 {
            let x = h[i * p + lo];
            let y = h[i * p + lo + 1];
            h[i * p + lo] = x * c0 + y * s0_conj;
            h[i * p + lo + 1] = y * c0 - x * s0;
        }

        for k in (lo + 1)..hi {
            let (ck, sk) = complex_givens(h[k * p + (k - 1)], h[(k + 1) * p + (k - 1)]);
            let sk_conj = sk.conj();

            for j in (k - 1)..=hi {
                let x = h[k * p + j];
                let y = h[(k + 1) * p + j];
                h[k * p + j] = x * ck + sk * y;
                h[(k + 1) * p + j] = y * ck - sk_conj * x;
            }

            h[(k + 1) * p + (k - 1)] = Complex64::ZERO;

            let row_end = (k + 2).min(hi);

            for i in lo..=row_end {
                let x = h[i * p + k];
                let y = h[i * p + k + 1];
                h[i * p + k] = x * ck + y * sk_conj;
                h[i * p + k + 1] = y * ck - x * sk;
            }
        }
    }

    eigs
}
