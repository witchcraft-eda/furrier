//! Zero-allocation adaptive filters (`LMS`, `NLMS`, `RLS`), SerDes `FFE`+`DFE` equalizers, and
//! Joseph-form scalar/block Kalman state estimators in `#![no_std]` + `alloc` with
//! `#![forbid(unsafe_code)]`.
//!
//! All per-sample and per-block adaptation methods (`step`, `process_block`, `train_symbol`,
//! `equalize_symbol`, `predict`, `update`) operate strictly in pre-allocated buffers with zero
//! heap allocations.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::Float;

use crate::SpectralError;

// ============================================================================
// LMS & NLMS Adaptive FIR Filters
// ============================================================================

/// Zero-allocation Least Mean Squares (`LMS`) adaptive FIR filter with optional weight leakage.
#[derive(Clone, Debug)]
pub struct LmsFilter<F: Float> {
    weights: Vec<F>,
    delay_line: Vec<F>,
    head: usize,
    step_size: f64,
    leakage: f64,
}

impl<F: Float> LmsFilter<F> {
    /// Create an `LMS` adaptive FIR filter with `num_taps >= 1` and adaptation step size
    /// `step_size > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `num_taps == 0` or `step_size <= 0`.
    pub fn new(num_taps: usize, step_size: f64) -> Result<Self, SpectralError> {
        if num_taps == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "LmsFilter num_taps must be >= 1".into(),
            });
        }

        if !step_size.is_finite() || step_size <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "LmsFilter step_size must be finite and positive, got {step_size}"
                ),
            });
        }

        Ok(Self {
            weights: vec![F::ZERO; num_taps],
            delay_line: vec![F::ZERO; num_taps],
            head: 0,
            step_size,
            leakage: 0.0,
        })
    }

    /// Set leaky-LMS regularization factor `leakage ∈ [0.0, 1.0)` (`w <- (1 - leakage) w + mu e x`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `leakage` is not in `[0.0, 1.0)`.
    pub fn with_leakage(mut self, leakage: f64) -> Result<Self, SpectralError> {
        if !leakage.is_finite() || !(0.0..1.0).contains(&leakage) {
            return Err(SpectralError::InvalidParameter {
                message: format!("LmsFilter leakage must lie in [0, 1), got {leakage}"),
            });
        }

        self.leakage = leakage;
        Ok(self)
    }

    /// Borrow the current adaptive FIR tap weights.
    #[must_use]
    #[inline]
    pub fn weights(&self) -> &[F] {
        &self.weights
    }

    /// Reset tap weights and delay line to zero.
    pub fn reset(&mut self) {
        self.weights.fill(F::ZERO);
        self.delay_line.fill(F::ZERO);
        self.head = 0;
    }

    /// Process one `(input, desired)` sample pair, returning `(output, error)` with zero heap
    /// allocations.
    #[inline]
    pub fn step(&mut self, input: F, desired: F) -> (F, F) {
        let n = self.weights.len();
        self.delay_line[self.head] = input;

        let mut y = 0.0_f64;
        let mut idx = self.head;

        for w in &self.weights {
            y += w.to_f64() * self.delay_line[idx].to_f64();
            idx = if idx == 0 { n - 1 } else { idx - 1 };
        }

        let err = desired.to_f64() - y;
        let mu_err = self.step_size * err;
        let decay = 1.0 - self.leakage;
        idx = self.head;

        for w in &mut self.weights {
            let next = decay * w.to_f64() + mu_err * self.delay_line[idx].to_f64();
            *w = F::from_f64(next);
            idx = if idx == 0 { n - 1 } else { idx - 1 };
        }

        self.head = (self.head + 1) % n;
        (F::from_f64(y), F::from_f64(err))
    }

    /// Process a block of `(input, desired)` samples into `output` and `error` with zero heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if any slice length differs from `input.len()`.
    pub fn process_block(
        &mut self,
        input: &[F],
        desired: &[F],
        output: &mut [F],
        error: &mut [F],
    ) -> Result<(), SpectralError> {
        let len = input.len();

        if desired.len() != len {
            return Err(SpectralError::LengthMismatch {
                expected: len,
                actual: desired.len(),
            });
        }

        if output.len() != len {
            return Err(SpectralError::LengthMismatch {
                expected: len,
                actual: output.len(),
            });
        }

        if error.len() != len {
            return Err(SpectralError::LengthMismatch {
                expected: len,
                actual: error.len(),
            });
        }

        for i in 0..len {
            let (y, e) = self.step(input[i], desired[i]);
            output[i] = y;
            error[i] = e;
        }

        Ok(())
    }
}

/// Zero-allocation Normalized Least Mean Squares (`NLMS`) adaptive FIR filter.
#[derive(Clone, Debug)]
pub struct NlmsFilter<F: Float> {
    weights: Vec<F>,
    delay_line: Vec<F>,
    head: usize,
    step_size: f64,
    eps: f64,
    leakage: f64,
}

impl<F: Float> NlmsFilter<F> {
    /// Create an `NLMS` adaptive FIR filter with `num_taps >= 1`, normalized step size
    /// `step_size ∈ (0, 2)`, and denominator stabilization `eps > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if parameters violate stability bounds.
    pub fn new(num_taps: usize, step_size: f64, eps: f64) -> Result<Self, SpectralError> {
        if num_taps == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "NlmsFilter num_taps must be >= 1".into(),
            });
        }

        if !step_size.is_finite() || step_size <= 0.0 || step_size >= 2.0 {
            return Err(SpectralError::InvalidParameter {
                message: format!("NlmsFilter step_size must lie in (0, 2), got {step_size}"),
            });
        }

        if !eps.is_finite() || eps <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: format!("NlmsFilter eps must be finite and positive, got {eps}"),
            });
        }

        Ok(Self {
            weights: vec![F::ZERO; num_taps],
            delay_line: vec![F::ZERO; num_taps],
            head: 0,
            step_size,
            eps,
            leakage: 0.0,
        })
    }

    /// Configure leaky-NLMS factor `leakage ∈ [0, 1)`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `leakage` is not in `[0, 1)`.
    pub fn with_leakage(mut self, leakage: f64) -> Result<Self, SpectralError> {
        if !leakage.is_finite() || !(0.0..1.0).contains(&leakage) {
            return Err(SpectralError::InvalidParameter {
                message: format!("NlmsFilter leakage must lie in [0, 1), got {leakage}"),
            });
        }

        self.leakage = leakage;
        Ok(self)
    }

    /// Borrow the current adaptive tap weights.
    #[must_use]
    #[inline]
    pub fn weights(&self) -> &[F] {
        &self.weights
    }

    /// Reset tap weights and delay line to zero.
    pub fn reset(&mut self) {
        self.weights.fill(F::ZERO);
        self.delay_line.fill(F::ZERO);
        self.head = 0;
    }

    /// Process one `(input, desired)` sample pair, returning `(output, error)` with zero heap
    /// allocations.
    #[inline]
    pub fn step(&mut self, input: F, desired: F) -> (F, F) {
        let n = self.weights.len();
        self.delay_line[self.head] = input;

        let mut y = 0.0_f64;
        let mut x_norm_sq = 0.0_f64;
        let mut idx = self.head;

        for w in &self.weights {
            let x = self.delay_line[idx].to_f64();
            y += w.to_f64() * x;
            x_norm_sq += x * x;
            idx = if idx == 0 { n - 1 } else { idx - 1 };
        }

        let err = desired.to_f64() - y;
        let scale = self.step_size * err / (x_norm_sq + self.eps);
        let decay = 1.0 - self.leakage;
        idx = self.head;

        for w in &mut self.weights {
            let next = decay * w.to_f64() + scale * self.delay_line[idx].to_f64();
            *w = F::from_f64(next);
            idx = if idx == 0 { n - 1 } else { idx - 1 };
        }

        self.head = (self.head + 1) % n;
        (F::from_f64(y), F::from_f64(err))
    }

    /// Process a block of samples into `output` and `error` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if slice lengths do not match.
    pub fn process_block(
        &mut self,
        input: &[F],
        desired: &[F],
        output: &mut [F],
        error: &mut [F],
    ) -> Result<(), SpectralError> {
        let len = input.len();

        if desired.len() != len || output.len() != len || error.len() != len {
            return Err(SpectralError::LengthMismatch {
                expected: len,
                actual: desired.len().min(output.len()).min(error.len()),
            });
        }

        for i in 0..len {
            let (y, e) = self.step(input[i], desired[i]);
            output[i] = y;
            error[i] = e;
        }

        Ok(())
    }
}

// ============================================================================
// RLS Adaptive FIR Filter (Symmetry-Preserving Inverse-Covariance Update)
// ============================================================================

/// Zero-allocation Recursive Least Squares (`RLS`) adaptive FIR filter.
///
/// Pre-allocates the inverse correlation matrix $P \in \mathbb{R}^{N \times N}$ and gain scratch
/// vectors once at construction and symmetrizes $P$ after each update to preserve positive
/// definiteness across long streams.
#[derive(Clone, Debug)]
pub struct RlsFilter<F: Float> {
    weights: Vec<F>,
    delay_line: Vec<F>,
    head: usize,
    forgetting_factor: f64,
    inv_lambda: f64,
    delta: f64,
    /// Inverse correlation matrix `P` (row-major `N x N`, stored in `f64`).
    p_mat: Vec<f64>,
    /// Pre-allocated regressor vector `x` (`len == N`).
    x_vec: Vec<f64>,
    /// Pre-allocated `P * x` scratch (`len == N`).
    px_vec: Vec<f64>,
    /// Pre-allocated Kalman gain vector `k` (`len == N`).
    k_vec: Vec<f64>,
}

impl<F: Float> RlsFilter<F> {
    /// Construct an `RLS` adaptive filter with `num_taps >= 1`, forgetting factor
    /// `forgetting_factor ∈ (0, 1]` (typically `0.98..=0.9999`), and initial regularization
    /// `delta > 0` (`P_0 = (1 / delta) * I`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if parameters are invalid.
    pub fn new(num_taps: usize, forgetting_factor: f64, delta: f64) -> Result<Self, SpectralError> {
        if num_taps == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "RlsFilter num_taps must be >= 1".into(),
            });
        }

        if !forgetting_factor.is_finite() || forgetting_factor <= 0.0 || forgetting_factor > 1.0 {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "RlsFilter forgetting_factor must lie in (0, 1], got {forgetting_factor}"
                ),
            });
        }

        if !delta.is_finite() || delta <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: format!("RlsFilter delta must be finite and positive, got {delta}"),
            });
        }

        let mut p_mat = vec![0.0_f64; num_taps * num_taps];
        let inv_delta = 1.0 / delta;

        for i in 0..num_taps {
            p_mat[i * num_taps + i] = inv_delta;
        }

        Ok(Self {
            weights: vec![F::ZERO; num_taps],
            delay_line: vec![F::ZERO; num_taps],
            head: 0,
            forgetting_factor,
            inv_lambda: 1.0 / forgetting_factor,
            delta,
            p_mat,
            x_vec: vec![0.0_f64; num_taps],
            px_vec: vec![0.0_f64; num_taps],
            k_vec: vec![0.0_f64; num_taps],
        })
    }

    /// Borrow the current adaptive tap weights.
    #[must_use]
    #[inline]
    pub fn weights(&self) -> &[F] {
        &self.weights
    }

    /// Reset tap weights, delay line, and inverse correlation matrix `P_0 = (1 / delta) * I`.
    pub fn reset(&mut self) {
        let n = self.weights.len();
        self.weights.fill(F::ZERO);
        self.delay_line.fill(F::ZERO);
        self.head = 0;
        self.p_mat.fill(0.0);
        let inv_delta = 1.0 / self.delta;

        for i in 0..n {
            self.p_mat[i * n + i] = inv_delta;
        }
    }

    /// Process one `(input, desired)` sample pair, returning `(a_priori_output, a_priori_error)`
    /// with zero heap allocations.
    pub fn step(&mut self, input: F, desired: F) -> (F, F) {
        let n = self.weights.len();
        self.delay_line[self.head] = input;

        let mut idx = self.head;

        for slot in &mut self.x_vec {
            *slot = self.delay_line[idx].to_f64();
            idx = if idx == 0 { n - 1 } else { idx - 1 };
        }

        let mut y = 0.0_f64;

        for (w, &x) in self.weights.iter().zip(self.x_vec.iter()) {
            y += w.to_f64() * x;
        }

        let err = desired.to_f64() - y;

        // px = P * x, denom = lambda + x^T * P * x.
        let mut xpx = 0.0_f64;

        for i in 0..n {
            let row = &self.p_mat[i * n..(i + 1) * n];
            let mut sum = 0.0_f64;

            for j in 0..n {
                sum += row[j] * self.x_vec[j];
            }

            self.px_vec[i] = sum;
            xpx += self.x_vec[i] * sum;
        }

        let denom = self.forgetting_factor + xpx;

        if denom > 1e-30 {
            let inv_den = 1.0 / denom;

            for i in 0..n {
                self.k_vec[i] = self.px_vec[i] * inv_den;
                let next_w = self.weights[i].to_f64() + self.k_vec[i] * err;
                self.weights[i] = F::from_f64(next_w);
            }

            // Update P <- (1 / lambda) * (P - k * (Px)^T), enforcing exact symmetry.
            for i in 0..n {
                let ki = self.k_vec[i];

                for j in i..n {
                    let updated = (self.p_mat[i * n + j] - ki * self.px_vec[j]) * self.inv_lambda;
                    self.p_mat[i * n + j] = updated;
                    self.p_mat[j * n + i] = updated;
                }
            }
        }

        self.head = (self.head + 1) % n;
        (F::from_f64(y), F::from_f64(err))
    }

    /// Process a block of samples into `output` and `error` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if slice lengths do not match.
    pub fn process_block(
        &mut self,
        input: &[F],
        desired: &[F],
        output: &mut [F],
        error: &mut [F],
    ) -> Result<(), SpectralError> {
        let len = input.len();

        if desired.len() != len || output.len() != len || error.len() != len {
            return Err(SpectralError::LengthMismatch {
                expected: len,
                actual: desired.len().min(output.len()).min(error.len()),
            });
        }

        for i in 0..len {
            let (y, e) = self.step(input[i], desired[i]);
            output[i] = y;
            error[i] = e;
        }

        Ok(())
    }
}

// ============================================================================
// Adaptive SerDes Feed-Forward + Decision-Feedback Equalizer (FFE + DFE)
// ============================================================================

/// Symbol slicer alphabet used by [`DecisionFeedbackEqualizer`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EqualizerModulation {
    /// Binary NRZ (`{-1.0, +1.0}`).
    Nrz,

    /// Four-level PAM-4 with sorted nominal target levels (e.g. `[-3.0, -1.0, 1.0, 3.0]` or
    /// `[-1.0, -1.0/3.0, 1.0/3.0, 1.0]`).
    Pam4([f64; 4]),
}

impl EqualizerModulation {
    /// Slice scalar equalizer output `v` to the nearest target constellation level.
    #[must_use]
    #[inline]
    pub fn slice(self, v: f64) -> f64 {
        match self {
            Self::Nrz => {
                if v >= 0.0 {
                    1.0
                } else {
                    -1.0
                }
            }
            Self::Pam4(levels) => {
                let mut best = levels[0];
                let mut best_d = (v - best).abs();

                for &lvl in &levels[1..] {
                    let d = (v - lvl).abs();

                    if d < best_d {
                        best_d = d;
                        best = lvl;
                    }
                }

                best
            }
        }
    }
}

/// Adaptation algorithm for [`DecisionFeedbackEqualizer`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DfeAlgorithm {
    /// Standard LMS tap update.
    Lms {
        /// Adaptation step size `mu > 0`.
        step_size: f64,
    },

    /// Normalized LMS tap update.
    Nlms {
        /// Normalized step size `mu ∈ (0, 2)`.
        step_size: f64,
        /// Denominator regularization `eps > 0`.
        eps: f64,
    },

    /// Joint FFE+DFE Recursive Least Squares (fastest eye opening on heavily attenuated links).
    Rls {
        /// Exponential forgetting factor `lambda ∈ (0, 1]`.
        forgetting_factor: f64,
        /// Initial covariance regularization `delta > 0`.
        delta: f64,
    },
}

/// Configuration for [`DecisionFeedbackEqualizer`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DfeConfig {
    /// Number of symbol-spaced feed-forward equalizer (`FFE`) taps (`>= 1`).
    pub ff_taps: usize,

    /// Number of post-cursor decision-feedback (`DFE`) taps (`>= 0`).
    pub fb_taps: usize,

    /// Main-cursor index within the `FFE` delay line (`0 <= cursor_tap < ff_taps`, initialized to
    /// `1.0` so decision-directed startup passes the received cursor directly).
    pub cursor_tap: usize,

    /// Constellation slicer (`Nrz` or `Pam4`).
    pub modulation: EqualizerModulation,

    /// Joint adaptation update algorithm (`Lms`, `Nlms`, or `Rls`).
    pub algorithm: DfeAlgorithm,
}

impl DfeConfig {
    /// Construct a default RLS-adapted FFE+DFE equalizer configuration.
    #[must_use]
    pub const fn rls(ff_taps: usize, fb_taps: usize, modulation: EqualizerModulation) -> Self {
        Self {
            ff_taps,
            fb_taps,
            cursor_tap: ff_taps / 2,
            modulation,
            algorithm: DfeAlgorithm::Rls {
                forgetting_factor: 0.995,
                delta: 0.05,
            },
        }
    }

    /// Override the initial main-cursor FFE tap position (`< ff_taps`).
    #[must_use]
    #[inline]
    pub const fn with_cursor_tap(mut self, cursor_tap: usize) -> Self {
        self.cursor_tap = cursor_tap;
        self
    }

    /// Override the adaptation algorithm (`Lms`, `Nlms`, or `Rls`).
    #[must_use]
    #[inline]
    pub const fn with_algorithm(mut self, algorithm: DfeAlgorithm) -> Self {
        self.algorithm = algorithm;
        self
    }
}

/// Zero-allocation joint Feed-Forward + Decision-Feedback Equalizer (`FFE` + `DFE`) for
/// high-speed SerDes links (`NRZ` and `PAM-4`, supporting `LMS`, `NLMS`, and `RLS` adaptation).
#[derive(Clone, Debug)]
pub struct DecisionFeedbackEqualizer<F: Float> {
    ff_taps: usize,
    fb_taps: usize,
    cursor_tap: usize,
    modulation: EqualizerModulation,
    algorithm: DfeAlgorithm,
    /// Joint weight vector `[w_ff[0..ff_taps], w_fb[0..fb_taps]]`.
    weights: Vec<F>,
    /// Feed-forward circular delay line (`len == ff_taps`).
    ff_buf: Vec<f64>,
    ff_head: usize,
    /// Feedback circular delay line of past decisions (`len == fb_taps.max(1)`).
    fb_buf: Vec<f64>,
    fb_head: usize,
    /// Pre-allocated joint regressor `z` (`len == ff_taps + fb_taps`).
    z_vec: Vec<f64>,
    /// Pre-allocated RLS state (`len == total * total` when `Rls`, empty otherwise).
    p_mat: Vec<f64>,
    px_vec: Vec<f64>,
    k_vec: Vec<f64>,
}

impl<F: Float> DecisionFeedbackEqualizer<F> {
    /// Construct a [`DecisionFeedbackEqualizer`] from `cfg`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if tap counts, cursor index, or algorithm
    /// parameters are invalid.
    pub fn new(cfg: DfeConfig) -> Result<Self, SpectralError> {
        if cfg.ff_taps == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "DFE ff_taps must be >= 1".into(),
            });
        }

        if cfg.cursor_tap >= cfg.ff_taps {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "DFE cursor_tap ({}) must be < ff_taps ({})",
                    cfg.cursor_tap, cfg.ff_taps
                ),
            });
        }

        match cfg.algorithm {
            DfeAlgorithm::Lms { step_size } => {
                if !step_size.is_finite() || step_size <= 0.0 {
                    return Err(SpectralError::InvalidParameter {
                        message: "DFE LMS step_size must be finite and positive".into(),
                    });
                }
            }
            DfeAlgorithm::Nlms { step_size, eps } => {
                if !step_size.is_finite()
                    || step_size <= 0.0
                    || step_size >= 2.0
                    || !eps.is_finite()
                    || eps <= 0.0
                {
                    return Err(SpectralError::InvalidParameter {
                        message: "DFE NLMS parameters invalid".into(),
                    });
                }
            }
            DfeAlgorithm::Rls {
                forgetting_factor,
                delta,
            } => {
                if !forgetting_factor.is_finite()
                    || forgetting_factor <= 0.0
                    || forgetting_factor > 1.0
                    || !delta.is_finite()
                    || delta <= 0.0
                {
                    return Err(SpectralError::InvalidParameter {
                        message: "DFE RLS parameters invalid".into(),
                    });
                }
            }
        }

        let total = cfg.ff_taps + cfg.fb_taps;
        let mut weights = vec![F::ZERO; total];
        weights[cfg.cursor_tap] = F::ONE;

        let (p_mat, px_vec, k_vec) = match cfg.algorithm {
            DfeAlgorithm::Rls { delta, .. } => {
                let mut p = vec![0.0_f64; total * total];
                let inv_d = 1.0 / delta;

                for i in 0..total {
                    p[i * total + i] = inv_d;
                }

                (p, vec![0.0_f64; total], vec![0.0_f64; total])
            }
            _ => (Vec::new(), Vec::new(), Vec::new()),
        };

        Ok(Self {
            ff_taps: cfg.ff_taps,
            fb_taps: cfg.fb_taps,
            cursor_tap: cfg.cursor_tap,
            modulation: cfg.modulation,
            algorithm: cfg.algorithm,
            weights,
            ff_buf: vec![0.0_f64; cfg.ff_taps],
            ff_head: 0,
            fb_buf: vec![0.0_f64; cfg.fb_taps.max(1)],
            fb_head: 0,
            z_vec: vec![0.0_f64; total],
            p_mat,
            px_vec,
            k_vec,
        })
    }

    /// Borrow the feed-forward (`FFE`) tap weights.
    #[must_use]
    #[inline]
    pub fn ff_weights(&self) -> &[F] {
        &self.weights[..self.ff_taps]
    }

    /// Borrow the decision-feedback (`DFE`) tap weights.
    #[must_use]
    #[inline]
    pub fn fb_weights(&self) -> &[F] {
        &self.weights[self.ff_taps..]
    }

    /// Reset delay lines and weights (re-initializing `w_ff[cursor_tap] = 1.0`).
    pub fn reset(&mut self) {
        let total = self.ff_taps + self.fb_taps;
        self.weights.fill(F::ZERO);
        self.weights[self.cursor_tap] = F::ONE;
        self.ff_buf.fill(0.0);
        self.ff_head = 0;
        self.fb_buf.fill(0.0);
        self.fb_head = 0;

        if let DfeAlgorithm::Rls { delta, .. } = self.algorithm {
            self.p_mat.fill(0.0);
            let inv_d = 1.0 / delta;

            for i in 0..total {
                self.p_mat[i * total + i] = inv_d;
            }
        }
    }

    fn build_regressor(&mut self, rx_sample: F) -> f64 {
        self.ff_buf[self.ff_head] = rx_sample.to_f64();

        let mut idx = self.ff_head;

        for k in 0..self.ff_taps {
            self.z_vec[k] = self.ff_buf[idx];
            idx = if idx == 0 { self.ff_taps - 1 } else { idx - 1 };
        }

        if self.fb_taps > 0 {
            let mut fidx = if self.fb_head == 0 {
                self.fb_taps - 1
            } else {
                self.fb_head - 1
            };

            for k in 0..self.fb_taps {
                self.z_vec[self.ff_taps + k] = self.fb_buf[fidx];
                fidx = if fidx == 0 {
                    self.fb_taps - 1
                } else {
                    fidx - 1
                };
            }
        }

        let mut y = 0.0_f64;

        for (w, &z) in self.weights.iter().zip(self.z_vec.iter()) {
            y += w.to_f64() * z;
        }

        y
    }

    fn adapt_weights(&mut self, err: f64) {
        let total = self.weights.len();

        match self.algorithm {
            DfeAlgorithm::Lms { step_size } => {
                let mu_e = step_size * err;

                for (w, &z) in self.weights.iter_mut().zip(self.z_vec.iter()) {
                    *w = F::from_f64(w.to_f64() + mu_e * z);
                }
            }
            DfeAlgorithm::Nlms { step_size, eps } => {
                let norm_sq: f64 = self.z_vec.iter().map(|z| z * z).sum();
                let scale = step_size * err / (norm_sq + eps);

                for (w, &z) in self.weights.iter_mut().zip(self.z_vec.iter()) {
                    *w = F::from_f64(w.to_f64() + scale * z);
                }
            }
            DfeAlgorithm::Rls {
                forgetting_factor, ..
            } => {
                let inv_lambda = 1.0 / forgetting_factor;
                let mut zpz = 0.0_f64;

                for i in 0..total {
                    let row = &self.p_mat[i * total..(i + 1) * total];
                    let mut sum = 0.0_f64;

                    for j in 0..total {
                        sum += row[j] * self.z_vec[j];
                    }

                    self.px_vec[i] = sum;
                    zpz += self.z_vec[i] * sum;
                }

                let denom = forgetting_factor + zpz;

                if denom > 1e-30 {
                    let inv_den = 1.0 / denom;

                    for i in 0..total {
                        self.k_vec[i] = self.px_vec[i] * inv_den;
                        let next_w = self.weights[i].to_f64() + self.k_vec[i] * err;
                        self.weights[i] = F::from_f64(next_w);
                    }

                    for i in 0..total {
                        let ki = self.k_vec[i];

                        for j in i..total {
                            let updated =
                                (self.p_mat[i * total + j] - ki * self.px_vec[j]) * inv_lambda;
                            self.p_mat[i * total + j] = updated;
                            self.p_mat[j * total + i] = updated;
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn advance_lines(&mut self, feedback_symbol: f64) {
        self.ff_head = (self.ff_head + 1) % self.ff_taps;

        if self.fb_taps > 0 {
            self.fb_buf[self.fb_head] = feedback_symbol;
            self.fb_head = (self.fb_head + 1) % self.fb_taps;
        }
    }

    /// Process one training symbol with known ground-truth symbol `known_symbol` (updating both
    /// FFE and DFE taps and feeding `known_symbol` into the DFE feedback register) with zero heap
    /// allocations.
    ///
    /// Returns `(equalized_sample, error)`.
    pub fn train_symbol(&mut self, rx_sample: F, known_symbol: F) -> (F, F) {
        let y = self.build_regressor(rx_sample);
        let d = known_symbol.to_f64();
        let err = d - y;

        self.adapt_weights(err);
        self.advance_lines(d);

        (F::from_f64(y), F::from_f64(err))
    }

    /// Equalize one symbol in decision-directed mode (optionally adapting weights when `adapt` is
    /// `true`) with zero heap allocations.
    ///
    /// Returns `(equalized_sample, decided_symbol, decision_error)`.
    pub fn equalize_symbol(&mut self, rx_sample: F, adapt: bool) -> (F, F, F) {
        let y = self.build_regressor(rx_sample);
        let dec = self.modulation.slice(y);
        let err = dec - y;

        if adapt {
            self.adapt_weights(err);
        }

        self.advance_lines(dec);

        (F::from_f64(y), F::from_f64(dec), F::from_f64(err))
    }

    /// Equalize a block of symbol-spaced samples in decision-directed mode with zero heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if output slice lengths differ from `rx.len()`.
    pub fn equalize_block(
        &mut self,
        rx: &[F],
        adapt: bool,
        eq_out: &mut [F],
        decided_out: &mut [F],
    ) -> Result<(), SpectralError> {
        let len = rx.len();

        if eq_out.len() != len {
            return Err(SpectralError::LengthMismatch {
                expected: len,
                actual: eq_out.len(),
            });
        }

        if decided_out.len() != len {
            return Err(SpectralError::LengthMismatch {
                expected: len,
                actual: decided_out.len(),
            });
        }

        for i in 0..len {
            let (y, dec, _) = self.equalize_symbol(rx[i], adapt);
            eq_out[i] = y;
            decided_out[i] = dec;
        }

        Ok(())
    }
}

// ============================================================================
// Scalar & Block Joseph-Form Kalman Filters (Zero-Alloc)
// ============================================================================

/// Zero-allocation scalar (`1D`) discrete-time Kalman filter with Joseph-form variance update.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ScalarKalmanFilter<F: Float> {
    f_coeff: f64,
    h_coeff: f64,
    q_var: f64,
    r_var: f64,
    state: f64,
    variance: f64,
    _marker: core::marker::PhantomData<F>,
}

impl<F: Float> ScalarKalmanFilter<F> {
    /// Construct a scalar Kalman filter for $x_k = f x_{k-1} + w_k$ ($\text{Var}(w) = q$) and
    /// $z_k = h x_k + v_k$ ($\text{Var}(v) = r$).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if variances are negative or non-finite.
    pub fn new(
        f_coeff: f64,
        h_coeff: f64,
        q_var: f64,
        r_var: f64,
        initial_state: F,
        initial_variance: f64,
    ) -> Result<Self, SpectralError> {
        if !f_coeff.is_finite()
            || !h_coeff.is_finite()
            || !q_var.is_finite()
            || q_var < 0.0
            || !r_var.is_finite()
            || r_var <= 0.0
            || !initial_variance.is_finite()
            || initial_variance < 0.0
        {
            return Err(SpectralError::InvalidParameter {
                message: "ScalarKalmanFilter parameters must be finite with q >= 0, r > 0, P0 >= 0"
                    .into(),
            });
        }

        Ok(Self {
            f_coeff,
            h_coeff,
            q_var,
            r_var,
            state: initial_state.to_f64(),
            variance: initial_variance,
            _marker: core::marker::PhantomData,
        })
    }

    /// Current posterior state estimate.
    #[must_use]
    #[inline]
    pub fn state(&self) -> F {
        F::from_f64(self.state)
    }

    /// Current posterior state error variance.
    #[must_use]
    #[inline]
    pub const fn variance(&self) -> f64 {
        self.variance
    }

    /// Propagate state and error variance one step forward.
    #[inline]
    pub fn predict(&mut self) {
        self.state *= self.f_coeff;
        self.variance = self.f_coeff * self.f_coeff * self.variance + self.q_var;
    }

    /// Incorporate scalar observation `measurement` using the Joseph-form variance update,
    /// returning `(updated_state, innovation)`.
    #[inline]
    pub fn update(&mut self, measurement: F) -> (F, F) {
        let innov = measurement.to_f64() - self.h_coeff * self.state;
        let s = self.h_coeff * self.h_coeff * self.variance + self.r_var;
        let k = (self.variance * self.h_coeff) / s;

        self.state += k * innov;
        let one_minus_kh = 1.0 - k * self.h_coeff;
        self.variance = one_minus_kh * one_minus_kh * self.variance + k * k * self.r_var;

        (F::from_f64(self.state), F::from_f64(innov))
    }

    /// Run one combined predict + update cycle, returning `(updated_state, innovation)`.
    #[inline]
    pub fn step(&mut self, measurement: F) -> (F, F) {
        self.predict();
        self.update(measurement)
    }
}

/// Zero-allocation multi-dimensional (`n`-state, `m`-measurement) linear Kalman filter with
/// stabilized **Joseph-form** covariance update $P = (I - K H) P (I - K H)^T + K R K^T$.
#[derive(Clone, Debug)]
pub struct BlockKalmanFilter<F: Float> {
    n: usize,
    m: usize,
    f_mat: Vec<f64>,
    h_mat: Vec<f64>,
    q_mat: Vec<f64>,
    r_mat: Vec<f64>,
    x: Vec<f64>,
    p: Vec<f64>,
    // Pre-allocated scratch buffers so predict/update perform zero heap allocations.
    x_tmp: Vec<f64>,
    fp: Vec<f64>,
    ph_t: Vec<f64>,
    s_mat: Vec<f64>,
    s_inv: Vec<f64>,
    k_mat: Vec<f64>,
    i_kh: Vec<f64>,
    tmp_nn: Vec<f64>,
    tmp_nm: Vec<f64>,
    innov: Vec<f64>,
    _marker: core::marker::PhantomData<F>,
}

impl<F: Float> BlockKalmanFilter<F> {
    /// Construct a multi-dimensional linear Kalman filter from row-major matrices:
    /// - `f_mat`: `n × n` state transition matrix
    /// - `h_mat`: `m × n` observation matrix
    /// - `q_mat`: `n × n` process noise covariance
    /// - `r_mat`: `m × m` positive-definite measurement noise covariance
    /// - `x0`: initial `n`-vector state
    /// - `p0`: initial `n × n` state covariance
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if dimensions are zero or non-finite, or
    /// [`SpectralError::LengthMismatch`] if any matrix/vector length disagrees with `(n, m)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        state_dim: usize,
        meas_dim: usize,
        f_mat: &[f64],
        h_mat: &[f64],
        q_mat: &[f64],
        r_mat: &[f64],
        x0: &[F],
        p0: &[f64],
    ) -> Result<Self, SpectralError> {
        let n = state_dim;
        let m = meas_dim;

        if n == 0 || m == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "BlockKalmanFilter state_dim and meas_dim must both be >= 1".into(),
            });
        }

        let check_len = |slice: &[f64], expected: usize| -> Result<(), SpectralError> {
            if slice.len() != expected {
                return Err(SpectralError::LengthMismatch {
                    expected,
                    actual: slice.len(),
                });
            }

            if slice.iter().any(|v| !v.is_finite()) {
                return Err(SpectralError::InvalidParameter {
                    message: "BlockKalmanFilter matrices must be finite".into(),
                });
            }

            Ok(())
        };

        check_len(f_mat, n * n)?;
        check_len(h_mat, m * n)?;
        check_len(q_mat, n * n)?;
        check_len(r_mat, m * m)?;
        check_len(p0, n * n)?;

        if x0.len() != n {
            return Err(SpectralError::LengthMismatch {
                expected: n,
                actual: x0.len(),
            });
        }

        let x: Vec<f64> = x0.iter().map(|v| v.to_f64()).collect();

        if x.iter().any(|v| !v.is_finite()) {
            return Err(SpectralError::InvalidParameter {
                message: "BlockKalmanFilter initial state x0 must be finite".into(),
            });
        }

        Ok(Self {
            n,
            m,
            f_mat: f_mat.to_vec(),
            h_mat: h_mat.to_vec(),
            q_mat: q_mat.to_vec(),
            r_mat: r_mat.to_vec(),
            x,
            p: p0.to_vec(),
            x_tmp: vec![0.0_f64; n],
            fp: vec![0.0_f64; n * n],
            ph_t: vec![0.0_f64; n * m],
            s_mat: vec![0.0_f64; m * m],
            s_inv: vec![0.0_f64; m * m],
            k_mat: vec![0.0_f64; n * m],
            i_kh: vec![0.0_f64; n * n],
            tmp_nn: vec![0.0_f64; n * n],
            tmp_nm: vec![0.0_f64; n * m],
            innov: vec![0.0_f64; m],
            _marker: core::marker::PhantomData,
        })
    }

    /// State dimension `n`.
    #[must_use]
    #[inline]
    pub const fn state_dim(&self) -> usize {
        self.n
    }

    /// Measurement dimension `m`.
    #[must_use]
    #[inline]
    pub const fn meas_dim(&self) -> usize {
        self.m
    }

    /// Borrow the current posterior state vector (in `f64`).
    #[must_use]
    #[inline]
    pub fn state(&self) -> &[f64] {
        &self.x
    }

    /// Borrow the current row-major `n × n` posterior error covariance matrix `P`.
    #[must_use]
    #[inline]
    pub fn covariance(&self) -> &[f64] {
        &self.p
    }

    /// Propagate state `x <- F x` and covariance `P <- F P F^T + Q` with zero heap allocations.
    pub fn predict(&mut self) {
        let n = self.n;

        // x_tmp = F * x.
        for i in 0..n {
            let mut sum = 0.0_f64;

            for j in 0..n {
                sum += self.f_mat[i * n + j] * self.x[j];
            }

            self.x_tmp[i] = sum;
        }

        self.x.copy_from_slice(&self.x_tmp);

        // fp = F * P.
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0_f64;

                for k in 0..n {
                    sum += self.f_mat[i * n + k] * self.p[k * n + j];
                }

                self.fp[i * n + j] = sum;
            }
        }

        // P = fp * F^T + Q (symmetrized).
        for i in 0..n {
            for j in i..n {
                let mut sum = self.q_mat[i * n + j];

                for k in 0..n {
                    sum += self.fp[i * n + k] * self.f_mat[j * n + k];
                }

                self.p[i * n + j] = sum;
                self.p[j * n + i] = sum;
            }
        }
    }

    /// Incorporate measurement vector `z` (`len == m`) using the stabilized Joseph-form covariance
    /// update with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `z.len() != self.meas_dim()`, or
    /// [`SpectralError::InvalidParameter`] if innovation covariance `S = H P H^T + R` is singular.
    pub fn update(&mut self, z: &[F]) -> Result<(), SpectralError> {
        let n = self.n;
        let m = self.m;

        if z.len() != m {
            return Err(SpectralError::LengthMismatch {
                expected: m,
                actual: z.len(),
            });
        }

        // 1. Innovation: y = z - H * x.
        for i in 0..m {
            let mut hx = 0.0_f64;

            for j in 0..n {
                hx += self.h_mat[i * n + j] * self.x[j];
            }

            self.innov[i] = z[i].to_f64() - hx;
        }

        // 2. ph_t = P * H^T (n x m).
        for i in 0..n {
            for j in 0..m {
                let mut sum = 0.0_f64;

                for k in 0..n {
                    sum += self.p[i * n + k] * self.h_mat[j * n + k];
                }

                self.ph_t[i * m + j] = sum;
            }
        }

        // 3. Innovation covariance S = H * (P H^T) + R (m x m).
        for i in 0..m {
            for j in 0..m {
                let mut sum = self.r_mat[i * m + j];

                for k in 0..n {
                    sum += self.h_mat[i * n + k] * self.ph_t[k * m + j];
                }

                self.s_mat[i * m + j] = sum;
            }
        }

        // 4. Invert m x m innovation covariance S into s_inv via Gauss–Jordan with partial pivoting.
        invert_small_matrix_in_place(m, &mut self.s_mat, &mut self.s_inv)?;

        // 5. Kalman gain K = (P H^T) * S^{-1} (n x m).
        for i in 0..n {
            for j in 0..m {
                let mut sum = 0.0_f64;

                for k in 0..m {
                    sum += self.ph_t[i * m + k] * self.s_inv[k * m + j];
                }

                self.k_mat[i * m + j] = sum;
            }
        }

        // 6. Posterior state x <- x + K * innov.
        for i in 0..n {
            let mut dx = 0.0_f64;

            for j in 0..m {
                dx += self.k_mat[i * m + j] * self.innov[j];
            }

            self.x[i] += dx;
        }

        // 7. Stabilized Joseph-form covariance update: P <- (I - K H) P (I - K H)^T + K R K^T.
        for i in 0..n {
            for j in 0..n {
                let mut kh = 0.0_f64;

                for k in 0..m {
                    kh += self.k_mat[i * m + k] * self.h_mat[k * n + j];
                }

                self.i_kh[i * n + j] = if i == j { 1.0 - kh } else { -kh };
            }
        }

        // tmp_nn = (I - K H) * P.
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0_f64;

                for k in 0..n {
                    sum += self.i_kh[i * n + k] * self.p[k * n + j];
                }

                self.tmp_nn[i * n + j] = sum;
            }
        }

        // tmp_nm = K * R.
        for i in 0..n {
            for j in 0..m {
                let mut sum = 0.0_f64;

                for k in 0..m {
                    sum += self.k_mat[i * m + k] * self.r_mat[k * m + j];
                }

                self.tmp_nm[i * m + j] = sum;
            }
        }

        // P = tmp_nn * (I - K H)^T + tmp_nm * K^T (symmetrized).
        for i in 0..n {
            for j in i..n {
                let mut sum = 0.0_f64;

                for k in 0..n {
                    sum += self.tmp_nn[i * n + k] * self.i_kh[j * n + k];
                }

                for k in 0..m {
                    sum += self.tmp_nm[i * m + k] * self.k_mat[j * m + k];
                }

                self.p[i * n + j] = sum;
                self.p[j * n + i] = sum;
            }
        }

        Ok(())
    }

    /// Run a combined predict + update cycle with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::update`].
    pub fn step(&mut self, z: &[F]) -> Result<(), SpectralError> {
        self.predict();
        self.update(z)
    }
}

fn invert_small_matrix_in_place(
    m: usize,
    a: &mut [f64],
    inv: &mut [f64],
) -> Result<(), SpectralError> {
    inv.fill(0.0);

    for i in 0..m {
        inv[i * m + i] = 1.0;
    }

    for col in 0..m {
        let mut pivot_row = col;
        let mut pivot_abs = a[col * m + col].abs();

        for row in (col + 1)..m {
            let cand = a[row * m + col].abs();

            if cand > pivot_abs {
                pivot_abs = cand;
                pivot_row = row;
            }
        }

        if !pivot_abs.is_finite() || pivot_abs <= 1e-18 {
            return Err(SpectralError::InvalidParameter {
                message: "BlockKalmanFilter innovation covariance S is singular".into(),
            });
        }

        if pivot_row != col {
            for j in 0..m {
                a.swap(col * m + j, pivot_row * m + j);
                inv.swap(col * m + j, pivot_row * m + j);
            }
        }

        let inv_pivot = 1.0 / a[col * m + col];

        for j in 0..m {
            a[col * m + j] *= inv_pivot;
            inv[col * m + j] *= inv_pivot;
        }

        for row in 0..m {
            if row == col {
                continue;
            }

            let factor = a[row * m + col];

            if factor != 0.0 {
                for j in 0..m {
                    a[row * m + j] -= factor * a[col * m + j];
                    inv[row * m + j] -= factor * inv[col * m + j];
                }
            }
        }
    }

    Ok(())
}
