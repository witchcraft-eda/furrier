//! FFT-based analytic Continuous Wavelet Transform (`CWT`) supporting Morlet,
//! Lilly–Olhede Generalized Morse, and Paul mother wavelets.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use broomstick_complex::{Complex, Complex64};
use broomstick_core::{Elementary, Float};
use dyn_stack::{MemBuffer, MemStack};
use furrier_core::FftPlan;

use crate::SpectralError;

/// Analytic mother wavelet choices for the Continuous Wavelet Transform ([`cwt`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CwtWavelet {
    /// Analytic Morlet wavelet with dimensionless carrier frequency `omega0 > 0` (commonly `6.0`).
    Morlet {
        /// Central angular frequency parameter (`omega0 > 0`).
        omega0: f64,
    },
    /// Lilly–Olhede Generalized Morse wavelet parameterized by symmetry `gamma > 0` and
    /// compactness `beta > 0` (Airy Morse default is `gamma = 3.0, beta = 20.0`).
    GeneralizedMorse {
        /// Symmetry/family exponent (`gamma > 0`).
        gamma: f64,
        /// Time-bandwidth/decay exponent (`beta > 0`).
        beta: f64,
    },
    /// Analytic Paul wavelet of integer order `order >= 1` (commonly `4`).
    Paul {
        /// Wavelet order (`order >= 1`).
        order: usize,
    },
}

/// Continuous Wavelet Transform scalogram produced by [`cwt`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CwtReport<F> {
    /// Positive dimensionless scales evaluated (length `num_scales`).
    pub scales: Vec<F>,
    /// Equivalent physical peak frequencies in Hz corresponding to each scale (length `num_scales`).
    pub freqs_hz: Vec<F>,
    /// Row-major complex CWT coefficients (`num_scales * signal_len`).
    pub coefficients: Vec<Complex<F>>,
    /// Number of scales (rows).
    pub num_scales: usize,
    /// Input signal length in samples (columns).
    pub signal_len: usize,
}

impl<F> CwtReport<F> {
    /// Borrow the complex CWT coefficient row for scale index `idx` (`0 <= idx < self.num_scales`).
    #[must_use]
    #[inline]
    pub fn scale_row(&self, idx: usize) -> &[Complex<F>] {
        let off = idx * self.signal_len;
        &self.coefficients[off..off + self.signal_len]
    }
}

/// Find the exact peak angular frequency of the admissibility-corrected analytic Morlet wavelet
/// `exp(-0.5 * (u - omega0)^2) * (1 - exp(-u * omega0))` by solving `u * (1 - exp(-u * omega0)) = omega0`.
fn morlet_peak_omega(omega0: f64) -> f64 {
    if omega0 >= 7.0 {
        return omega0;
    }

    let mut u = if omega0 > 1.0 { omega0 } else { 1.0 };

    for _ in 0..16 {
        let p = u * omega0;
        let e = Elementary::exp(-p);
        let f = u * (1.0 - e) - omega0;
        let df = 1.0 + (p - 1.0) * e;

        if df == 0.0 {
            break;
        }

        let step = f / df;
        u -= step;

        if step.abs() <= 1e-15 * u.abs().max(1.0) {
            break;
        }
    }

    u
}

/// Evaluate the admissibility-corrected analytic Morlet frequency response normalized to peak `2.0`.
#[inline]
fn eval_morlet(u: f64, omega0: f64, peak_inv: f64) -> f64 {
    if u <= 0.0 {
        return 0.0;
    }

    let diff = u - omega0;
    let gauss = Elementary::exp(-0.5 * diff * diff);
    let adm = -Elementary::exp_m1(-u * omega0);

    2.0 * gauss * adm * peak_inv
}

/// Evaluate the Lilly–Olhede Generalized Morse (or Paul when `gamma = 1`, `beta = order`)
/// frequency response in log-space, normalized to exact peak `2.0` at `u = omega_peak`.
#[inline]
fn eval_morse(u: f64, gamma: f64, beta: f64, omega_peak: f64) -> f64 {
    if u <= 0.0 {
        return 0.0;
    }

    let ln_r = Elementary::ln(u / omega_peak);
    let gamma_ln_r = gamma * ln_r;

    if gamma_ln_r > 700.0 {
        return 0.0;
    }

    let y_minus_1 = Elementary::exp_m1(gamma_ln_r);
    let exponent = beta * ln_r - (beta / gamma) * y_minus_1;

    if exponent < -750.0 {
        0.0
    } else {
        2.0 * Elementary::exp(exponent)
    }
}

/// Compute the Continuous Wavelet Transform (`CWT`) of `signal` over `scales` via FFT.
///
/// Evaluates the analytic frequency-domain daughter wavelets `psi_hat*(s * omega)` using the
/// Lilly–Olhede L1 convention (peak frequency response `2.0` so a real cosine `A cos(2*pi*f*t)`
/// yields analytic ridge magnitude `A` without scale bias) and maps each scale `s` to its
/// equivalent peak frequency `omega_peak / (2 * pi * s) * sample_rate_hz`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` or `scales` is empty,
/// `sample_rate_hz` is non-positive or non-finite, any scale is non-positive or non-finite,
/// or any [`CwtWavelet`] parameter is out of domain, or [`SpectralError::Fft`] if the
/// underlying FFT fails.
pub fn cwt<F: Float>(
    signal: &[F],
    scales: &[F],
    sample_rate_hz: F,
    wavelet: CwtWavelet,
) -> Result<CwtReport<F>, SpectralError> {
    if signal.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "cwt requires a non-empty input signal".into(),
        });
    }

    if scales.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "cwt requires at least one scale".into(),
        });
    }

    let fs = sample_rate_hz.to_f64();

    if !fs.is_finite() || fs <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "cwt sample_rate_hz must be positive and finite".into(),
        });
    }

    let mut scales64 = Vec::with_capacity(scales.len());

    for &s in scales {
        let sv = s.to_f64();

        if !sv.is_finite() || sv <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "cwt scales must all be positive and finite".into(),
            });
        }

        scales64.push(sv);
    }

    let (omega_peak, morlet_peak_inv) = match wavelet {
        CwtWavelet::Morlet { omega0 } => {
            if !omega0.is_finite() || omega0 <= 0.0 {
                return Err(SpectralError::InvalidParameter {
                    message: "Morlet omega0 must be positive and finite".into(),
                });
            }

            let u_peak = morlet_peak_omega(omega0);
            let diff = u_peak - omega0;
            let raw_peak =
                Elementary::exp(-0.5 * diff * diff) * (-Elementary::exp_m1(-u_peak * omega0));

            (u_peak, 1.0 / raw_peak)
        }
        CwtWavelet::GeneralizedMorse { gamma, beta } => {
            if !gamma.is_finite() || gamma <= 0.0 || !beta.is_finite() || beta <= 0.0 {
                return Err(SpectralError::InvalidParameter {
                    message: "GeneralizedMorse gamma and beta must be positive and finite".into(),
                });
            }

            (Elementary::powf(beta / gamma, 1.0 / gamma), 1.0)
        }
        CwtWavelet::Paul { order } => {
            if order == 0 {
                return Err(SpectralError::InvalidParameter {
                    message: "Paul wavelet order must be at least 1".into(),
                });
            }

            (order as f64, 1.0)
        }
    };

    let n = signal.len();
    let num_scales = scales.len();
    let plan = FftPlan::<f64>::new(n)?;
    let mut mem = MemBuffer::new(plan.scratch_req());

    let mut signal_fft: Vec<Complex64> = signal
        .iter()
        .map(|v| Complex64::new(v.to_f64(), 0.0))
        .collect();
    plan.forward_with_stack(&mut signal_fft, MemStack::new(&mut mem))?;

    let pos_end = n / 2;
    let d_omega = TAU / (n as f64);

    let mut freqs_hz = Vec::with_capacity(num_scales);
    let mut coefficients = Vec::with_capacity(num_scales * n);
    let mut work = vec![Complex64::ZERO; n];

    for &s in &scales64 {
        freqs_hz.push(F::from_f64(omega_peak / (TAU * s) * fs));

        work[0] = Complex64::ZERO;

        for (k, (dst, &xk)) in work
            .iter_mut()
            .zip(signal_fft.iter())
            .enumerate()
            .skip(1)
            .take(pos_end)
        {
            let u = s * (k as f64) * d_omega;
            let psi = match wavelet {
                CwtWavelet::Morlet { omega0 } => eval_morlet(u, omega0, morlet_peak_inv),
                CwtWavelet::GeneralizedMorse { gamma, beta } => {
                    eval_morse(u, gamma, beta, omega_peak)
                }
                CwtWavelet::Paul { order } => eval_morse(u, 1.0, order as f64, omega_peak),
            };

            *dst = Complex64::new(xk.re * psi, xk.im * psi);
        }

        if pos_end + 1 < n {
            work[pos_end + 1..].fill(Complex64::ZERO);
        }

        plan.inverse_normalized_with_stack(&mut work, MemStack::new(&mut mem))?;

        for &z in &work {
            coefficients.push(Complex::new(F::from_f64(z.re), F::from_f64(z.im)));
        }
    }

    Ok(CwtReport {
        scales: scales.to_vec(),
        freqs_hz,
        coefficients,
        num_scales,
        signal_len: n,
    })
}
