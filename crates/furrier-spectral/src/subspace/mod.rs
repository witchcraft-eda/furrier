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

mod ar;
mod eigen;
mod esprit;
mod music;

#[cfg(test)]
mod tests;

pub use ar::{ArModel, ArPsdReport, ar_burg, ar_psd, ar_yule_walker};
pub use esprit::{EspritReport, esprit, esprit_complex};
pub use music::{MusicReport, music_pseudospectrum, music_pseudospectrum_complex};

use alloc::format;
use alloc::vec::Vec;

use broomstick_complex::{Complex, Complex64};
use broomstick_core::Float;

use crate::SpectralError;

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
