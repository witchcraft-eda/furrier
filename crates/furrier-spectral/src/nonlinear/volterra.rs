//! Truncated 1st + 3rd-order symmetric complex baseband Volterra series behavioral modeling.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;

use crate::SpectralError;

use super::linalg::{nmse_db, solve_complex_ls_qr};

/// Configuration for [`VolterraModel::fit`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VolterraConfig {
    /// First-order linear memory length `M1 >= 1` (`x[n - l1]`, `l1 = 0..M1`).
    pub linear_memory: usize,

    /// Third-order baseband Volterra memory length `M3` (`x[n - l1] x[n - l2] conj(x[n - l3])`
    /// with `0 <= l1 <= l2 < M3`, `0 <= l3 < M3`; `0` disables 3rd-order terms).
    pub cubic_memory: usize,

    /// Tikhonov ridge regularization parameter `>= 0.0` (default `1e-12`).
    pub ridge_lambda: f64,
}

impl VolterraConfig {
    /// Construct a 1st + 3rd-order complex baseband Volterra configuration.
    #[must_use]
    pub const fn new(linear_memory: usize, cubic_memory: usize) -> Self {
        Self {
            linear_memory,
            cubic_memory,
            ridge_lambda: 1e-12,
        }
    }

    /// Override Tikhonov ridge regularization strength (`>= 0.0`).
    #[must_use]
    #[inline]
    pub const fn with_ridge_lambda(mut self, ridge_lambda: f64) -> Self {
        self.ridge_lambda = ridge_lambda;
        self
    }
}

/// Single complex baseband Volterra kernel term.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VolterraTerm {
    /// Linear memory tap `x[n - lag]`.
    Linear {
        /// Tap delay `lag >= 0`.
        lag: usize,
    },

    /// Symmetric 3rd-order baseband tap `x[n - l1] * x[n - l2] * conj(x[n - l3])` (`l1 <= l2`).
    Cubic {
        /// First non-conjugate delay `l1`.
        l1: usize,
        /// Second non-conjugate delay `l2 >= l1`.
        l2: usize,
        /// Conjugate delay `l3`.
        l3: usize,
    },
}

/// Fitted truncated 1st + 3rd-order complex baseband Volterra series model.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VolterraModel<F: Float> {
    terms: Vec<VolterraTerm>,
    coeffs: Vec<Complex<F>>,
    max_lag: usize,
}

/// Fit diagnostics returned by [`VolterraModel::fit`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VolterraFitReport<F: Float> {
    /// Fitted Volterra behavioral model.
    pub model: VolterraModel<F>,

    /// Training Normalized Mean-Square Error in dB over valid interior samples.
    pub train_nmse_db: f64,

    /// Number of valid interior training samples used in regression.
    pub valid_samples: usize,
}

#[inline]
fn eval_volterra_term<F: Float>(
    input: &[Complex<F>],
    n: usize,
    term: VolterraTerm,
) -> Complex<f64> {
    match term {
        VolterraTerm::Linear { lag } => {
            if n < lag {
                Complex::new(0.0, 0.0)
            } else {
                let c = input[n - lag];
                Complex::new(c.re.to_f64(), c.im.to_f64())
            }
        }
        VolterraTerm::Cubic { l1, l2, l3 } => {
            if n < l1 || n < l2 || n < l3 {
                Complex::new(0.0, 0.0)
            } else {
                let c1 = input[n - l1];
                let c2 = input[n - l2];
                let c3 = input[n - l3];
                let x1 = Complex::new(c1.re.to_f64(), c1.im.to_f64());
                let x2 = Complex::new(c2.re.to_f64(), c2.im.to_f64());
                let x3 = Complex::new(c3.re.to_f64(), c3.im.to_f64());
                x1 * x2 * x3.conj()
            }
        }
    }
}

impl<F: Float> VolterraModel<F> {
    /// Fit a truncated 1st + 3rd-order baseband Volterra model mapping `input` to `output`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != output.len()`, or
    /// [`SpectralError::InvalidParameter`] if configuration is invalid or waveforms are non-finite
    /// or shorter than the configured memory depth.
    pub fn fit(
        input: &[Complex<F>],
        output: &[Complex<F>],
        cfg: &VolterraConfig,
    ) -> Result<VolterraFitReport<F>, SpectralError> {
        if input.len() != output.len() {
            return Err(SpectralError::LengthMismatch {
                expected: input.len(),
                actual: output.len(),
            });
        }

        if cfg.linear_memory == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "Volterra linear_memory must be >= 1".into(),
            });
        }

        if !cfg.ridge_lambda.is_finite() || cfg.ridge_lambda < 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "Volterra ridge_lambda must be finite and >= 0, got {}",
                    cfg.ridge_lambda
                ),
            });
        }

        let mut terms = Vec::new();

        for lag in 0..cfg.linear_memory {
            terms.push(VolterraTerm::Linear { lag });
        }

        for l1 in 0..cfg.cubic_memory {
            for l2 in l1..cfg.cubic_memory {
                for l3 in 0..cfg.cubic_memory {
                    terms.push(VolterraTerm::Cubic { l1, l2, l3 });
                }
            }
        }

        let max_lag = cfg
            .linear_memory
            .saturating_sub(1)
            .max(cfg.cubic_memory.saturating_sub(1));

        if input.len() <= max_lag {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "Volterra fit requires > {max_lag} samples, got {}",
                    input.len()
                ),
            });
        }

        for (&x, &y) in input.iter().zip(output.iter()) {
            if !x.re.to_f64().is_finite()
                || !x.im.to_f64().is_finite()
                || !y.re.to_f64().is_finite()
                || !y.im.to_f64().is_finite()
            {
                return Err(SpectralError::InvalidParameter {
                    message: "Volterra fit inputs must be finite".into(),
                });
            }
        }

        let start = max_lag;
        let valid_samples = input.len() - start;
        let mut cols = vec![vec![Complex::new(0.0, 0.0); valid_samples]; terms.len()];

        for (j, &term) in terms.iter().enumerate() {
            for (row, slot) in cols[j].iter_mut().enumerate() {
                *slot = eval_volterra_term(input, start + row, term);
            }
        }

        let rhs: Vec<Complex<f64>> = (start..input.len())
            .map(|n| Complex::new(output[n].re.to_f64(), output[n].im.to_f64()))
            .collect();

        let coeffs_f64 = solve_complex_ls_qr(&cols, &rhs, cfg.ridge_lambda)?;
        let coeffs: Vec<Complex<F>> = coeffs_f64
            .iter()
            .map(|c| Complex::new(F::from_f64(c.re), F::from_f64(c.im)))
            .collect();

        let model = Self {
            terms,
            coeffs,
            max_lag,
        };

        let mut pred = vec![Complex::new(F::ZERO, F::ZERO); input.len()];
        model.apply_into(input, &mut pred)?;
        let train_nmse_db = nmse_db(&pred[start..], &output[start..])?;

        Ok(VolterraFitReport {
            model,
            train_nmse_db,
            valid_samples,
        })
    }

    /// Number of Volterra kernel basis terms.
    #[must_use]
    #[inline]
    pub fn num_terms(&self) -> usize {
        self.terms.len()
    }

    /// Borrow the Volterra kernel descriptors.
    #[must_use]
    #[inline]
    pub fn terms(&self) -> &[VolterraTerm] {
        &self.terms
    }

    /// Borrow the fitted complex kernel weights.
    #[must_use]
    #[inline]
    pub fn coeffs(&self) -> &[Complex<F>] {
        &self.coeffs
    }

    /// Maximum lag in samples.
    #[must_use]
    #[inline]
    pub const fn max_lag(&self) -> usize {
        self.max_lag
    }

    /// Evaluate the Volterra series into `output` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `output.len() != input.len()`.
    pub fn apply_into(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
    ) -> Result<(), SpectralError> {
        if output.len() != input.len() {
            return Err(SpectralError::LengthMismatch {
                expected: input.len(),
                actual: output.len(),
            });
        }

        for (n, out_slot) in output.iter_mut().enumerate() {
            let mut acc_re = 0.0_f64;
            let mut acc_im = 0.0_f64;

            for (&term, &coeff) in self.terms.iter().zip(self.coeffs.iter()) {
                let phi = eval_volterra_term(input, n, term);
                let cr = coeff.re.to_f64();
                let ci = coeff.im.to_f64();

                acc_re += cr * phi.re - ci * phi.im;
                acc_im += cr * phi.im + ci * phi.re;
            }

            *out_slot = Complex::new(F::from_f64(acc_re), F::from_f64(acc_im));
        }

        Ok(())
    }

    /// Evaluate the Volterra series and return the predicted complex waveform.
    #[must_use]
    pub fn apply(&self, input: &[Complex<F>]) -> Vec<Complex<F>> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); input.len()];
        let _ = self.apply_into(input, &mut out);
        out
    }
}
