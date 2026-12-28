//! Generalized Memory Polynomial (`GMP`) behavioral modeling and Indirect Learning Architecture
//! (`ILA`) Digital Pre-Distortion (`DPD`).

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;

use crate::SpectralError;

use super::linalg::{nmse_db, solve_complex_ls_qr};

/// Configuration for [`GmpModel::fit`] and [`extract_dpd_ila`] (Morgan et al., 2006).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GmpConfig {
    /// Maximum aligned polynomial nonlinearity order `K_a >= 1`.
    pub aligned_order: usize,

    /// Aligned memory depth `L_a >= 1` (`l = 0..L_a`).
    pub aligned_memory: usize,

    /// Maximum lagging cross-term order `K_b` (`0` disables lagging cross-terms).
    pub lagging_order: usize,

    /// Lagging cross-term signal memory depth `L_b`.
    pub lagging_memory: usize,

    /// Lagging envelope cross-delay depth `M_b` (`m = 1..=M_b`, evaluating `|x[n - l - m]|`).
    pub lagging_cross_depth: usize,

    /// Maximum leading cross-term order `K_c` (`0` disables leading cross-terms).
    pub leading_order: usize,

    /// Leading cross-term signal memory depth `L_c`.
    pub leading_memory: usize,

    /// Leading envelope cross-lead depth `M_c` (`m = 1..=M_c`, evaluating `|x[n - l + m]|`).
    pub leading_cross_depth: usize,

    /// When `true`, include only odd polynomial orders `k = 1, 3, 5, ...` (default `false`,
    /// using all integer envelope orders `k = 1, 2, 3, ...` for tighter complex baseband PA fit).
    pub odd_orders_only: bool,

    /// Tikhonov ridge regularization parameter `>= 0.0` applied in column-normalized coordinates
    /// (default `1e-12`).
    pub ridge_lambda: f64,
}

impl GmpConfig {
    /// Create a memory-polynomial configuration with aligned order `order` and memory depth
    /// `memory` (no lagging/leading cross-terms).
    #[must_use]
    pub const fn memory_polynomial(order: usize, memory: usize) -> Self {
        Self {
            aligned_order: order,
            aligned_memory: memory,
            lagging_order: 0,
            lagging_memory: 0,
            lagging_cross_depth: 0,
            leading_order: 0,
            leading_memory: 0,
            leading_cross_depth: 0,
            odd_orders_only: false,
            ridge_lambda: 1e-12,
        }
    }

    /// Configure lagging envelope cross-terms `x[n - l] |x[n - l - m]|^(k - 1)`.
    #[must_use]
    #[inline]
    pub const fn with_lagging_cross(mut self, order: usize, memory: usize, depth: usize) -> Self {
        self.lagging_order = order;
        self.lagging_memory = memory;
        self.lagging_cross_depth = depth;
        self
    }

    /// Configure leading envelope cross-terms `x[n - l] |x[n - l + m]|^(k - 1)`.
    #[must_use]
    #[inline]
    pub const fn with_leading_cross(mut self, order: usize, memory: usize, depth: usize) -> Self {
        self.leading_order = order;
        self.leading_memory = memory;
        self.leading_cross_depth = depth;
        self
    }

    /// Restrict basis functions to odd polynomial orders (`1, 3, 5, ...`).
    #[must_use]
    #[inline]
    pub const fn with_odd_orders_only(mut self, odd_only: bool) -> Self {
        self.odd_orders_only = odd_only;
        self
    }

    /// Override Tikhonov ridge regularization strength (`>= 0.0`).
    #[must_use]
    #[inline]
    pub const fn with_ridge_lambda(mut self, ridge_lambda: f64) -> Self {
        self.ridge_lambda = ridge_lambda;
        self
    }
}

/// Single basis descriptor $x[n - \text{signal\_lag}] \, |x[n - \text{signal\_lag} - \text{envelope\_offset}]|^{\text{order} - 1}$.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GmpTerm {
    /// Polynomial order `k >= 1` (envelope exponent is `k - 1`).
    pub order: usize,

    /// Signal delay `l >= 0` (`x[n - l]`).
    pub signal_lag: usize,

    /// Signed offset relative to `signal_lag`: `0` aligned, `+m` lagging (`n - l - m`),
    /// `-m` leading (`n - l + m`).
    pub envelope_offset: isize,
}

/// Fitted Generalized Memory Polynomial (`GMP`) complex baseband RF PA / DPD behavioral model.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GmpModel<F: Float> {
    terms: Vec<GmpTerm>,
    coeffs: Vec<Complex<F>>,
    max_lag: usize,
    max_lead: usize,
}

/// Fit diagnostics returned by [`GmpModel::fit`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GmpFitReport<F: Float> {
    /// Fitted GMP behavioral model.
    pub model: GmpModel<F>,

    /// Training Normalized Mean-Square Error in dB over valid interior samples.
    pub train_nmse_db: f64,

    /// Number of valid interior training samples used in the least-squares regression.
    pub valid_samples: usize,
}

/// Result of Indirect Learning Architecture (`ILA`) Digital Pre-Distortion (`DPD`) extraction.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DpdReport<F: Float> {
    /// Extracted pre-distorter [`GmpModel`] mapping desired baseband input `x[n]` to pre-distorted
    /// PA drive `u[n]`.
    pub predistorter: GmpModel<F>,

    /// Target complex linear PA gain `G` used to normalize the post-distorter input `y[n] / G`.
    pub target_gain: Complex<F>,

    /// Post-distorter inversion fit NMSE in dB (`||PD(y / G) - x||^2 / ||x||^2`).
    pub inverse_nmse_db: f64,
}

fn build_gmp_terms(cfg: &GmpConfig) -> Result<(Vec<GmpTerm>, usize, usize), SpectralError> {
    if cfg.aligned_order == 0 || cfg.aligned_memory == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "GMP aligned_order and aligned_memory must both be >= 1".into(),
        });
    }

    if !cfg.ridge_lambda.is_finite() || cfg.ridge_lambda < 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "GMP ridge_lambda must be finite and >= 0, got {}",
                cfg.ridge_lambda
            ),
        });
    }

    let step = if cfg.odd_orders_only { 2 } else { 1 };
    let mut terms = Vec::new();
    let mut max_lag = 0_usize;
    let mut max_lead = 0_usize;

    let mut push_term = |order: usize, signal_lag: usize, envelope_offset: isize| {
        let env_lag = (signal_lag as isize) + envelope_offset;

        if env_lag >= 0 {
            max_lag = max_lag.max(signal_lag).max(env_lag as usize);
        } else {
            max_lag = max_lag.max(signal_lag);
            max_lead = max_lead.max((-env_lag) as usize);
        }

        terms.push(GmpTerm {
            order,
            signal_lag,
            envelope_offset,
        });
    };

    // 1. Aligned memory polynomial terms: x[n - l] |x[n - l]|^(k - 1).
    let mut k = 1_usize;

    while k <= cfg.aligned_order {
        for l in 0..cfg.aligned_memory {
            push_term(k, l, 0);
        }

        k += step;
    }

    // 2. Lagging envelope cross-terms: x[n - l] |x[n - l - m]|^(k - 1), k >= 2.
    if cfg.lagging_order >= 2 && cfg.lagging_memory > 0 && cfg.lagging_cross_depth > 0 {
        let mut kb = if cfg.odd_orders_only { 3 } else { 2 };

        while kb <= cfg.lagging_order {
            for l in 0..cfg.lagging_memory {
                for m in 1..=cfg.lagging_cross_depth {
                    push_term(kb, l, m as isize);
                }
            }

            kb += step;
        }
    }

    // 3. Leading envelope cross-terms: x[n - l] |x[n - l + m]|^(k - 1), k >= 2.
    if cfg.leading_order >= 2 && cfg.leading_memory > 0 && cfg.leading_cross_depth > 0 {
        let mut kc = if cfg.odd_orders_only { 3 } else { 2 };

        while kc <= cfg.leading_order {
            for l in 0..cfg.leading_memory {
                for m in 1..=cfg.leading_cross_depth {
                    push_term(kc, l, -(m as isize));
                }
            }

            kc += step;
        }
    }

    Ok((terms, max_lag, max_lead))
}

#[inline]
fn eval_gmp_basis_sample<F: Float>(input: &[Complex<F>], n: usize, term: GmpTerm) -> Complex<f64> {
    let sig_idx = (n as isize) - (term.signal_lag as isize);
    let env_idx = sig_idx - term.envelope_offset;
    let len = input.len() as isize;

    if sig_idx < 0 || sig_idx >= len || env_idx < 0 || env_idx >= len {
        return Complex::new(0.0, 0.0);
    }

    let x_sig = input[sig_idx as usize];
    let xr = x_sig.re.to_f64();
    let xi = x_sig.im.to_f64();

    if term.order == 1 {
        return Complex::new(xr, xi);
    }

    let x_env = input[env_idx as usize];
    let er = x_env.re.to_f64();
    let ei = x_env.im.to_f64();
    let mag_sq = er * er + ei * ei;
    let pow = term.order - 1;

    // Exact integer power of |x_env|^(k - 1) via mag_sq^(pow / 2) * (sqrt(mag_sq) if odd).
    let mut env_factor = 1.0_f64;
    let mut base = mag_sq;
    let mut exp = pow / 2;

    while exp > 0 {
        if (exp & 1) == 1 {
            env_factor *= base;
        }

        base *= base;
        exp >>= 1;
    }

    if (pow & 1) == 1 {
        env_factor *= mag_sq.sqrt();
    }

    Complex::new(xr * env_factor, xi * env_factor)
}

impl<F: Float> GmpModel<F> {
    /// Fit a [`GmpModel`] mapping complex baseband `input` to `output` using column-scaled
    /// complex Householder QR least squares.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != output.len()`, or
    /// [`SpectralError::InvalidParameter`] if configuration is invalid, waveforms contain
    /// non-finite samples, or too few valid interior samples exist to fit the model.
    pub fn fit(
        input: &[Complex<F>],
        output: &[Complex<F>],
        cfg: &GmpConfig,
    ) -> Result<GmpFitReport<F>, SpectralError> {
        if input.len() != output.len() {
            return Err(SpectralError::LengthMismatch {
                expected: input.len(),
                actual: output.len(),
            });
        }

        let (terms, max_lag, max_lead) = build_gmp_terms(cfg)?;

        if input.len() <= max_lag + max_lead {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "GMP fit requires > {} samples for configured memory/lead, got {}",
                    max_lag + max_lead,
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
                    message: "GMP fit inputs must be finite".into(),
                });
            }
        }

        let start = max_lag;
        let end = input.len() - max_lead;
        let valid_samples = end - start;

        let mut cols = vec![vec![Complex::new(0.0, 0.0); valid_samples]; terms.len()];

        for (j, &term) in terms.iter().enumerate() {
            for (row, slot) in cols[j].iter_mut().enumerate() {
                *slot = eval_gmp_basis_sample(input, start + row, term);
            }
        }

        let rhs: Vec<Complex<f64>> = (start..end)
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
            max_lead,
        };

        let mut pred = vec![Complex::new(F::ZERO, F::ZERO); input.len()];
        model.apply_into(input, &mut pred)?;
        let train_nmse_db = nmse_db(&pred[start..end], &output[start..end])?;

        Ok(GmpFitReport {
            model,
            train_nmse_db,
            valid_samples,
        })
    }

    /// Number of basis terms in this GMP model.
    #[must_use]
    #[inline]
    pub fn num_terms(&self) -> usize {
        self.terms.len()
    }

    /// Borrow the GMP basis term descriptors.
    #[must_use]
    #[inline]
    pub fn terms(&self) -> &[GmpTerm] {
        &self.terms
    }

    /// Borrow the fitted complex coefficients matching [`Self::terms`].
    #[must_use]
    #[inline]
    pub fn coeffs(&self) -> &[Complex<F>] {
        &self.coeffs
    }

    /// Maximum past sample lag required before steady-state validity.
    #[must_use]
    #[inline]
    pub const fn max_lag(&self) -> usize {
        self.max_lag
    }

    /// Maximum future sample lead required for leading cross-terms (`0` when causal).
    #[must_use]
    #[inline]
    pub const fn max_lead(&self) -> usize {
        self.max_lead
    }

    /// Evaluate the GMP model on `input`, writing predictions into `output` with zero heap
    /// allocations.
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
                let phi = eval_gmp_basis_sample(input, n, term);
                let cr = coeff.re.to_f64();
                let ci = coeff.im.to_f64();

                acc_re += cr * phi.re - ci * phi.im;
                acc_im += cr * phi.im + ci * phi.re;
            }

            *out_slot = Complex::new(F::from_f64(acc_re), F::from_f64(acc_im));
        }

        Ok(())
    }

    /// Evaluate the GMP model on `input`, allocating and returning the predicted waveform.
    #[must_use]
    pub fn apply(&self, input: &[Complex<F>]) -> Vec<Complex<F>> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); input.len()];
        let _ = self.apply_into(input, &mut out);
        out
    }
}

/// Extract an Indirect Learning Architecture (`ILA`) Digital Pre-Distortion (`DPD`) [`GmpModel`]
/// from measured complex baseband PA input `pa_in` and PA output `pa_out`.
///
/// When `target_gain` is `None`, the linear complex gain $G = \langle y, x \rangle / \|x\|_2^2$
/// is estimated directly from the measured waveform pair. The post-distorter is then fitted from
/// `y[n] / G -> x[n]` and copied directly as the pre-distorter.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `pa_in.len() != pa_out.len()`, or
/// [`SpectralError::InvalidParameter`] if waveforms are empty, non-finite, zero-energy, or
/// `target_gain` is zero/non-finite.
pub fn extract_dpd_ila<F: Float>(
    pa_in: &[Complex<F>],
    pa_out: &[Complex<F>],
    cfg: &GmpConfig,
    target_gain: Option<Complex<F>>,
) -> Result<DpdReport<F>, SpectralError> {
    if pa_in.len() != pa_out.len() {
        return Err(SpectralError::LengthMismatch {
            expected: pa_in.len(),
            actual: pa_out.len(),
        });
    }

    if pa_in.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "extract_dpd_ila requires non-empty PA waveforms".into(),
        });
    }

    let gain = if let Some(g) = target_gain {
        let gr = g.re.to_f64();
        let gi = g.im.to_f64();

        if !gr.is_finite() || !gi.is_finite() || (gr * gr + gi * gi) <= 1e-30 {
            return Err(SpectralError::InvalidParameter {
                message: "target_gain must be finite and non-zero".into(),
            });
        }

        Complex::new(gr, gi)
    } else {
        let mut cross = Complex::new(0.0, 0.0);
        let mut power = 0.0_f64;

        for (&x, &y) in pa_in.iter().zip(pa_out.iter()) {
            let xc = Complex::new(x.re.to_f64(), x.im.to_f64());
            let yc = Complex::new(y.re.to_f64(), y.im.to_f64());

            if !xc.re.is_finite() || !xc.im.is_finite() || !yc.re.is_finite() || !yc.im.is_finite()
            {
                return Err(SpectralError::InvalidParameter {
                    message: "extract_dpd_ila waveforms must be finite".into(),
                });
            }

            cross += yc * xc.conj();
            power += xc.norm_sqr();
        }

        if power <= 1e-30 || cross.norm_sqr() <= 1e-30 {
            return Err(SpectralError::InvalidParameter {
                message: "extract_dpd_ila requires non-zero correlated PA waveforms".into(),
            });
        }

        Complex::new(cross.re / power, cross.im / power)
    };

    let gain_mag_sq = gain.norm_sqr();
    let inv_gain = Complex::new(gain.re / gain_mag_sq, -gain.im / gain_mag_sq);

    let normalized_out: Vec<Complex<F>> = pa_out
        .iter()
        .map(|&y| {
            let yc = Complex::new(y.re.to_f64(), y.im.to_f64());
            let z = yc * inv_gain;
            Complex::new(F::from_f64(z.re), F::from_f64(z.im))
        })
        .collect();

    let fit = GmpModel::fit(&normalized_out, pa_in, cfg)?;

    Ok(DpdReport {
        predistorter: fit.model,
        target_gain: Complex::new(F::from_f64(gain.re), F::from_f64(gain.im)),
        inverse_nmse_db: fit.train_nmse_db,
    })
}
