//! Conditioned Almost-Periodic Fourier Transforms (`APFT`) and diamond / hyperbolic-cross
//! multi-tone harmonic indexing for SpectreRF-class `HB` and `QPSS` simulation
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`).
//!
//! Standard box-truncated tensor-product tori grow as `prod_d (2*K_d + 1)`, becoming intractable
//! for 3–5 incommensurate RF tones (LO + RF + blockers + IF). [`ApftPlan`] builds compact
//! diamond (`L1`-norm) or hyperbolic-cross harmonic sets and selects well-conditioned time
//! samples via Kundert–Sorkin–Sangiovanni-Vincentelli (1988) column-pivoted Modified Gram–Schmidt
//! orthogonalization, maintaining condition number `κ(Γ) < 2.5` and `< 1e-13` round-trip accuracy
//! with zero warm heap allocations (`MemStack` / `FftWorkspace`).

mod linalg;
mod plan;
mod selection;

use alloc::vec::Vec;

use broomstick_core::Float;

use crate::SpectralError;

pub use plan::ApftPlan;

/// `sqrt(2)` normalization making `cos` / `sin` APFT columns unit-RMS orthonormal in time average.
pub(super) const SQRT_2: f64 = core::f64::consts::SQRT_2;

/// `1 / sqrt(2)` scaling converting real orthonormal coefficients back to canonical complex tones.
pub(super) const FRAC_1_SQRT_2: f64 = core::f64::consts::FRAC_1_SQRT_2;

/// Multi-tone harmonic index truncation rule for [`ApftPlan`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ApftTruncation {
    /// Diamond (`L1`-norm) truncation: `sum_d |k_d| / K_d <= 1`.
    ///
    /// Cuts total harmonic count by `3x–20x` vs. box truncation for 3–5 RF tones while preserving
    /// every single-tone harmonic `|k_d| <= K_d`.
    #[default]
    Diamond,

    /// Hyperbolic-cross truncation: `prod_d (1 + |k_d| / K_d) <= 2`.
    ///
    /// Preserves all single-tone harmonics `|k_d| <= K_d` and low-order intermodulation products
    /// while pruning high-order mixed products even more aggressively than [`Self::Diamond`].
    HyperbolicCross,

    /// Total intermodulation order truncation: `sum_d |k_d| <= max_order` with `|k_d| <= K_d`.
    MaxOrder(usize),

    /// Full rectangular box truncation: `|k_d| <= K_d` independently along every tone axis.
    Box,
}

/// Configuration for [`ApftPlan`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ApftConfig {
    /// Fundamental frequencies `(f_1, ..., f_D)` in Hz (all finite and strictly positive).
    pub freqs_hz: Vec<f64>,
    /// Maximum harmonic orders `(K_1, ..., K_D)` (all `>= 1`, same length as `freqs_hz`).
    pub harmonics: Vec<usize>,
    /// Multi-tone harmonic index truncation rule (default: [`ApftTruncation::Diamond`]).
    pub truncation: ApftTruncation,
    /// Time-sample oversampling multiplier (`>= 1`, default `2` = `2 * (2*H - 1)` near-orthogonal
    /// samples giving `κ(Γ) < 2.0` and nonlinear HB anti-aliasing; `1` selects a minimal square
    /// `N_s = 2*H - 1` collocation set).
    pub oversample: usize,
    /// Candidate pool multiplier for Kundert pivoted Gram–Schmidt selection (default `8`).
    pub candidate_factor: usize,
    /// Minimum relative frequency separation tolerance for rejecting exact tone collisions
    /// (default `1e-12`).
    pub collision_rel_tol: f64,
}

impl ApftConfig {
    /// Construct an APFT configuration for `freqs_hz`, per-tone `harmonics`, and `truncation`.
    #[must_use]
    pub fn new(freqs_hz: Vec<f64>, harmonics: Vec<usize>, truncation: ApftTruncation) -> Self {
        Self {
            freqs_hz,
            harmonics,
            truncation,
            oversample: 2,
            candidate_factor: 8,
            collision_rel_tol: 1e-12,
        }
    }

    /// Set the time-sample oversampling multiplier (`>= 1`).
    #[must_use]
    #[inline]
    pub const fn with_oversample(mut self, oversample: usize) -> Self {
        self.oversample = oversample;
        self
    }

    /// Set the candidate pool size multiplier (`>= 2`, typically `6..=12`) for QR point selection.
    #[must_use]
    #[inline]
    pub const fn with_candidate_factor(mut self, candidate_factor: usize) -> Self {
        self.candidate_factor = candidate_factor;
        self
    }

    /// Set the relative frequency collision tolerance.
    #[must_use]
    #[inline]
    pub const fn with_collision_rel_tol(mut self, collision_rel_tol: f64) -> Self {
        self.collision_rel_tol = collision_rel_tol;
        self
    }
}

/// Diagnostic metadata describing a single canonical frequency bin in an [`ApftPlan`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ApftToneInfo {
    /// Canonical tone index (`0` is DC).
    pub index: usize,
    /// Integer harmonic multiplier vector `[k_1, ..., k_D]`.
    pub harmonics: Vec<i32>,
    /// Total intermodulation order `sum_d |k_d|`.
    pub im_order: usize,
    /// Physical frequency `sum_d k_d * f_d >= 0` in Hz.
    pub freq_hz: f64,
    /// Angular frequency `2 * pi * freq_hz` in rad/s.
    pub omega: f64,
    /// Nearest distinct tone index in frequency (if `num_tones >= 2`).
    pub nearest_neighbor: Option<usize>,
    /// Absolute frequency separation to the nearest distinct tone in Hz (if `num_tones >= 2`).
    pub nearest_spacing_hz: Option<f64>,
}

/// Conditioning, truncation compression, and spectral-aliasing diagnostic report for [`ApftPlan`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ApftAliasingReport {
    /// Spectral 2-norm condition number `κ(Γ) = σ_max(Γ) / σ_min(Γ)`.
    pub condition_number: f64,
    /// Largest singular value `σ_max(Γ)`.
    pub sigma_max: f64,
    /// Smallest singular value `σ_min(Γ)`.
    pub sigma_min: f64,
    /// Maximum off-diagonal entry of the normalized Gram matrix `(1 / N_s) Γ^T Γ`.
    pub max_gram_off_diagonal: f64,
    /// Worst-case basis orthogonality margin `-20 * log10(max_gram_off_diagonal)` in dB.
    pub orthogonality_margin_db: f64,
    /// Smallest frequency spacing between any two distinct canonical tones (Hz).
    pub min_frequency_spacing_hz: f64,
    /// Indices `(a, b)` of the two closest canonical tones in frequency.
    pub closest_tone_pair: Option<(usize, usize)>,
    /// Ratio `num_samples / num_real_coeffs` (`>= 1.0`).
    pub oversample_ratio: f64,
    /// Active canonical tone count under the configured truncation.
    pub num_tones: usize,
    /// Equivalent canonical tone count under full rectangular box truncation.
    pub box_tone_count: usize,
    /// Compression ratio `box_tone_count / num_tones` (`>= 1.0`).
    pub compression_ratio: f64,
}

/// Map an arbitrary real RF frequency `freq_hz` into the first Nyquist zone `[0, fs / 2]`
/// for sample rate `sample_rate_hz > 0`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `freq_hz` is non-finite or `sample_rate_hz`
/// is non-finite or `<= 0`.
pub fn folded_frequency_hz(freq_hz: f64, sample_rate_hz: f64) -> Result<f64, SpectralError> {
    if !freq_hz.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "freq_hz must be finite".into(),
        });
    }

    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be finite and positive".into(),
        });
    }

    let abs_f = freq_hz.abs();
    let rem = abs_f - Float::floor(abs_f / sample_rate_hz) * sample_rate_hz;
    let nyq = 0.5 * sample_rate_hz;

    Ok(if rem <= nyq {
        rem
    } else {
        sample_rate_hz - rem
    })
}
