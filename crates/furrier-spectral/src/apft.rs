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

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use broomstick_complex::{Complex, Complex64};
use broomstick_core::{DoubleDouble, Elementary, Float};
use dyn_stack::{MemBuffer, MemStack, StackReq};
use furrier_core::FftWorkspace;

use crate::{SpectralError, check_stack};

/// `sqrt(2)` normalization making `cos` / `sin` APFT columns unit-RMS orthonormal in time average.
const SQRT_2: f64 = core::f64::consts::SQRT_2;
/// `1 / sqrt(2)` scaling converting real orthonormal coefficients back to canonical complex tones.
const FRAC_1_SQRT_2: f64 = core::f64::consts::FRAC_1_SQRT_2;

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

/// Deterministic SplitMix64 uniform pseudo-random number in `(0, 1)`.
#[inline]
fn splitmix64_unit(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;

    (((z >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
}

/// Evaluate `(cos(2π * f * t), sin(2π * f * t))` with ~106-bit `DoubleDouble` cycle reduction
/// so high RF carrier-to-beat ratios (`f_max / df_min` up to `10^14`) retain full `f64` phase accuracy.
#[inline]
fn exact_phase_cos_sin(freq_hz: f64, time_s: f64) -> (f64, f64) {
    let cycles = DoubleDouble::from(freq_hz) * DoubleDouble::from(time_s);
    let whole = DoubleDouble::from(Float::floor(cycles.rounded()));
    let mut frac = (cycles - whole).rounded();

    if frac < 0.0 {
        frac += 1.0;
    } else if frac >= 1.0 {
        frac -= 1.0;
    }

    let (s, c) = Elementary::sin_cos(TAU * frac);
    (c, s)
}

/// Recursively enumerate canonical non-negative multi-tone harmonic vectors under `truncation`.
#[allow(clippy::too_many_arguments)]
fn enumerate_apft_tones(
    dim: usize,
    freqs_hz: &[f64],
    harmonics: &[i32],
    truncation: ApftTruncation,
    eps: f64,
    l1_acc: f64,
    hc_acc: f64,
    order_acc: usize,
    current: &mut Vec<i32>,
    out: &mut Vec<(f64, Vec<i32>)>,
) {
    let num_dims = freqs_hz.len();
    if dim == num_dims {
        if current.iter().all(|&k| k == 0) {
            return;
        }

        let f: f64 = current
            .iter()
            .zip(freqs_hz.iter())
            .map(|(&k, &f_i)| (k as f64) * f_i)
            .sum();

        let keep = if f > eps {
            true
        } else if f < -eps {
            false
        } else {
            current.iter().find(|&&k| k != 0).is_some_and(|&k| k > 0)
        };

        if keep {
            out.push((f.max(0.0), current.clone()));
        }

        return;
    }

    let h = harmonics[dim];
    let inv_h = 1.0 / (h as f64);

    for k in -h..=h {
        let ka = k.unsigned_abs() as usize;
        let frac = (ka as f64) * inv_h;
        let next_l1 = l1_acc + frac;
        let next_hc = hc_acc * (1.0 + frac);
        let next_order = order_acc + ka;

        match truncation {
            ApftTruncation::Diamond if next_l1 > 1.0 + 1e-12 => continue,
            ApftTruncation::HyperbolicCross if next_hc > 2.0 + 1e-12 => continue,
            ApftTruncation::MaxOrder(max_ord) if next_order > max_ord => continue,
            _ => {}
        }

        current.push(k);
        enumerate_apft_tones(
            dim + 1,
            freqs_hz,
            harmonics,
            truncation,
            eps,
            next_l1,
            next_hc,
            next_order,
            current,
            out,
        );
        current.pop();
    }
}

/// Evaluate one normalized APFT basis row `v(t) ∈ R^M` (`M = 2*H - 1`) at time `t`.
fn eval_basis_row(freqs_hz: &[f64], t: f64, row_out: &mut [f64]) {
    let h = freqs_hz.len();
    debug_assert_eq!(row_out.len(), 2 * h - 1);

    row_out[0] = 1.0;

    for m in 1..h {
        let (c, s) = exact_phase_cos_sin(freqs_hz[m], t);
        row_out[2 * m - 1] = SQRT_2 * c;
        row_out[2 * m] = -SQRT_2 * s;
    }
}

/// Select `num_samples` (`>= m`) well-conditioned sample times from `candidates`:
///
/// 1. Select an initial full-rank `m`-row basis via Kundert column-pivoted, reorthogonalized
///    Modified Gram–Schmidt.
/// 2. Refine the `m x m` base submatrix via Goreinov–Oseledets `maxvol` Sherman–Morrison row
///    swaps to maximize `|det(Γ_base)|` and suppress `κ(Γ_base)`.
/// 3. For oversampled plans (`num_samples > m`), greedily append `num_samples - m` A-optimal
///    candidates maximizing `||P v_c||_2^2 / (1 + v_c^T P v_c)` (`P = (Γ^T Γ)^{-1}`),
///    directly minimizing `sum_i σ_i^{-2}` and suppressing `κ(Γ)`.
fn select_kundert_samples(
    freqs_hz: &[f64],
    candidates: &[f64],
    num_samples: usize,
) -> Result<Vec<f64>, SpectralError> {
    let m = 2 * freqs_hz.len() - 1;
    let n_cand = candidates.len();
    debug_assert!(n_cand >= num_samples && num_samples >= m);

    // Precompute candidate basis vectors (`n_cand` rows in `R^m`).
    let mut cand_vecs = vec![0.0_f64; n_cand * m];
    for (c, &t) in candidates.iter().enumerate() {
        eval_basis_row(freqs_hz, t, &mut cand_vecs[c * m..(c + 1) * m]);
    }

    // Phase 1: Initial `m` rows via Kundert column-pivoted reorthogonalized MGS.
    let mut used = vec![false; n_cand];
    let mut selected_idx = Vec::with_capacity(num_samples);
    let mut residual = cand_vecs.clone();
    let mut norms2: Vec<f64> = (0..n_cand)
        .map(|c| {
            cand_vecs[c * m..(c + 1) * m]
                .iter()
                .map(|&v| v * v)
                .sum::<f64>()
        })
        .collect();
    let mut q_basis = vec![0.0_f64; m * m];

    for j in 0..m {
        let mut best_c = None;
        let mut best_norm2 = -1.0_f64;

        for (c, &n2) in norms2.iter().enumerate() {
            if !used[c] && n2 > best_norm2 {
                best_norm2 = n2;
                best_c = Some(c);
            }
        }

        let c_star = best_c.ok_or_else(|| SpectralError::InvalidParameter {
            message: "APFT candidate pool exhausted during Gram-Schmidt selection".into(),
        })?;

        if best_norm2 <= 1e-24 {
            return Err(SpectralError::InvalidParameter {
                message: "APFT basis is numerically rank-deficient (near-colliding tones)".into(),
            });
        }

        used[c_star] = true;
        selected_idx.push(c_star);

        let inv_norm = 1.0 / Elementary::sqrt(best_norm2);
        let q_j = &mut q_basis[j * m..(j + 1) * m];
        for (dst, &src) in q_j
            .iter_mut()
            .zip(residual[c_star * m..(c_star + 1) * m].iter())
        {
            *dst = src * inv_norm;
        }

        for prev in 0..j {
            let mut dot = 0.0_f64;
            for k in 0..m {
                dot += q_basis[prev * m + k] * q_basis[j * m + k];
            }
            for k in 0..m {
                q_basis[j * m + k] -= dot * q_basis[prev * m + k];
            }
        }

        let q_norm = Elementary::sqrt(
            q_basis[j * m..(j + 1) * m]
                .iter()
                .map(|&v| v * v)
                .sum::<f64>(),
        );
        if q_norm <= 1e-15 {
            return Err(SpectralError::InvalidParameter {
                message: "APFT Gram-Schmidt pivot lost rank (colliding harmonics)".into(),
            });
        }
        for k in 0..m {
            q_basis[j * m + k] /= q_norm;
        }

        for c in 0..n_cand {
            if used[c] {
                continue;
            }

            let r_c = &mut residual[c * m..(c + 1) * m];
            for _ in 0..2 {
                let mut proj = 0.0_f64;
                for k in 0..m {
                    proj += q_basis[j * m + k] * r_c[k];
                }
                for k in 0..m {
                    r_c[k] -= proj * q_basis[j * m + k];
                }
            }

            norms2[c] = r_c.iter().map(|&v| v * v).sum();
        }
    }

    // Phase 2: MaxVol row-exchange refinement on the `m x m` square base submatrix.
    let mut base_mat = vec![0.0_f64; m * m];
    for (row, &c_idx) in selected_idx.iter().enumerate() {
        base_mat[row * m..(row + 1) * m].copy_from_slice(&cand_vecs[c_idx * m..(c_idx + 1) * m]);
    }

    let (base_inv, _) = householder_qr_pinv(&base_mat, m, m)?;

    // Coefficient matrix `C = V_cand * base_inv` (`n_cand x m`, row-major).
    let mut coeff = vec![0.0_f64; n_cand * m];
    for c in 0..n_cand {
        let v_c = &cand_vecs[c * m..(c + 1) * m];
        let c_row = &mut coeff[c * m..(c + 1) * m];
        for col in 0..m {
            let mut acc = 0.0_f64;
            for k in 0..m {
                acc += v_c[k] * base_inv[k * m + col];
            }
            c_row[col] = acc;
        }
    }

    let max_swaps = (4 * m).max(32);
    let mut r_row = vec![0.0_f64; m];
    let mut col_vec = vec![0.0_f64; n_cand];

    for _ in 0..max_swaps {
        let mut best_abs = 1.02_f64;
        let mut best_pair = None;

        for c in 0..n_cand {
            if used[c] {
                continue;
            }
            let row = &coeff[c * m..(c + 1) * m];
            for (slot, &val) in row.iter().enumerate() {
                let av = val.abs();
                if av > best_abs {
                    best_abs = av;
                    best_pair = Some((c, slot));
                }
            }
        }

        let Some((c_in, slot)) = best_pair else {
            break;
        };

        let c_out = selected_idx[slot];
        let pivot = coeff[c_in * m + slot];
        let inv_pivot = 1.0 / pivot;

        r_row.copy_from_slice(&coeff[c_in * m..(c_in + 1) * m]);
        r_row[slot] -= 1.0;

        for (c, dst) in col_vec.iter_mut().enumerate() {
            *dst = coeff[c * m + slot] * inv_pivot;
        }

        for c in 0..n_cand {
            let scale = col_vec[c];
            if scale == 0.0 {
                continue;
            }
            let dst = &mut coeff[c * m..(c + 1) * m];
            for j in 0..m {
                dst[j] -= scale * r_row[j];
            }
        }

        used[c_out] = false;
        used[c_in] = true;
        selected_idx[slot] = c_in;
    }

    // Phase 3: For oversampled plans (`num_samples > m`), append isotropy-balancing candidates
    // maximizing `(||P v||_2^2 / (1 + v^T P v)) / (v^T G v)` where `G = Γ^T Γ` and `P = G^{-1}`,
    // simultaneously lifting `σ_min(Γ)` (A-optimal gain) and suppressing `σ_max(Γ)` (frame potential).
    if num_samples > m {
        for (row, &c_idx) in selected_idx.iter().enumerate() {
            base_mat[row * m..(row + 1) * m]
                .copy_from_slice(&cand_vecs[c_idx * m..(c_idx + 1) * m]);
        }

        let (inv_now, _) = householder_qr_pinv(&base_mat, m, m)?;
        let mut p_mat = vec![0.0_f64; m * m];
        let mut g_mat = vec![0.0_f64; m * m];

        // P = inv_now * inv_now^T = (Γ^T Γ)^{-1},  G = base_mat^T * base_mat = Γ^T Γ
        for i in 0..m {
            for j in i..m {
                let mut p_acc = 0.0_f64;
                let mut g_acc = 0.0_f64;
                for k in 0..m {
                    p_acc += inv_now[i * m + k] * inv_now[j * m + k];
                    g_acc += base_mat[k * m + i] * base_mat[k * m + j];
                }
                p_mat[i * m + j] = p_acc;
                p_mat[j * m + i] = p_acc;
                g_mat[i * m + j] = g_acc;
                g_mat[j * m + i] = g_acc;
            }
        }

        let mut pv = vec![0.0_f64; m];

        while selected_idx.len() < num_samples {
            let mut tr_p = 0.0_f64;
            let mut g_frob2 = 0.0_f64;

            for i in 0..m {
                tr_p += p_mat[i * m + i];
                for j in 0..m {
                    let gij = g_mat[i * m + j];
                    g_frob2 += gij * gij;
                }
            }

            let n_cur = selected_idx.len() as f64;
            let inv_tr_p = 1.0 / tr_p.max(1e-30);
            let upper_scale = 1.0 / ((n_cur + (m as f64)) * g_frob2.max(1e-30));

            let mut best_c = None;
            let mut best_score = f64::NEG_INFINITY;

            for c in 0..n_cand {
                if used[c] {
                    continue;
                }
                let v_c = &cand_vecs[c * m..(c + 1) * m];
                let mut lev = 0.0_f64;
                let mut pv_norm2 = 0.0_f64;
                let mut gv_norm2 = 0.0_f64;

                for i in 0..m {
                    let mut p_acc = 0.0_f64;
                    let mut g_acc = 0.0_f64;
                    let p_row = &p_mat[i * m..(i + 1) * m];
                    let g_row = &g_mat[i * m..(i + 1) * m];
                    for k in 0..m {
                        let vk = v_c[k];
                        p_acc += p_row[k] * vk;
                        g_acc += g_row[k] * vk;
                    }
                    let vi = v_c[i];
                    lev += vi * p_acc;
                    pv_norm2 += p_acc * p_acc;
                    gv_norm2 += g_acc * g_acc;
                }

                // Dual spectral barrier: lift `λ_min(G)` via `||P v||^2 / ((1 + v^T P v) tr(P))`
                // while suppressing `λ_max(G)` via `||G v||^2 / ((N_cur + m) ||G||_F^2)`.
                let delta_lower = (pv_norm2 / (1.0 + lev.max(0.0))) * inv_tr_p;
                let delta_upper = gv_norm2 * upper_scale;
                let score = delta_lower - delta_upper;

                if score > best_score {
                    best_score = score;
                    best_c = Some(c);
                }
            }

            let c_star = best_c.ok_or_else(|| SpectralError::InvalidParameter {
                message: "APFT candidate pool exhausted during A-optimal oversampling".into(),
            })?;

            used[c_star] = true;
            selected_idx.push(c_star);

            // Rank-1 updates: G <- G + v v^T,  P <- P - (P v)(P v)^T / (1 + v^T P v)
            let v_s = &cand_vecs[c_star * m..(c_star + 1) * m];
            let mut lev_s = 0.0_f64;

            for i in 0..m {
                let mut acc = 0.0_f64;
                let p_row = &p_mat[i * m..(i + 1) * m];
                for k in 0..m {
                    acc += p_row[k] * v_s[k];
                }
                pv[i] = acc;
                lev_s += v_s[i] * acc;
            }

            let denom = 1.0 / (1.0 + lev_s);
            for i in 0..m {
                let pvi = pv[i] * denom;
                let vsi = v_s[i];
                for j in i..m {
                    let p_up = p_mat[i * m + j] - pvi * pv[j];
                    p_mat[i * m + j] = p_up;
                    p_mat[j * m + i] = p_up;

                    let g_up = g_mat[i * m + j] + vsi * v_s[j];
                    g_mat[i * m + j] = g_up;
                    g_mat[j * m + i] = g_up;
                }
            }
        }

        // Phase 4: Fedorov 1-row exchange refinement removing the most upper-heavy /
        // lower-redundant selected row and replacing it with the best candidate.
        let swap_budget = (num_samples / 4).clamp(4, 24);

        for _ in 0..swap_budget {
            let mut tr_p = 0.0_f64;
            let mut g_frob2 = 0.0_f64;

            for i in 0..m {
                tr_p += p_mat[i * m + i];
                for j in 0..m {
                    let gij = g_mat[i * m + j];
                    g_frob2 += gij * gij;
                }
            }

            let inv_tr_p = 1.0 / tr_p.max(1e-30);
            let upper_scale = 1.0 / (((num_samples as f64) + (m as f64)) * g_frob2.max(1e-30));

            // Find the selected row whose removal yields the best net barrier improvement.
            let mut worst_slot = None;
            let mut best_drop_score = f64::NEG_INFINITY;

            for (slot, &c_idx) in selected_idx.iter().enumerate() {
                let v_s = &cand_vecs[c_idx * m..(c_idx + 1) * m];
                let mut lev = 0.0_f64;
                let mut pv_norm2 = 0.0_f64;
                let mut gv_norm2 = 0.0_f64;

                for i in 0..m {
                    let mut p_acc = 0.0_f64;
                    let mut g_acc = 0.0_f64;
                    let p_row = &p_mat[i * m..(i + 1) * m];
                    let g_row = &g_mat[i * m..(i + 1) * m];
                    for k in 0..m {
                        let vk = v_s[k];
                        p_acc += p_row[k] * vk;
                        g_acc += g_row[k] * vk;
                    }
                    let vi = v_s[i];
                    lev += vi * p_acc;
                    pv_norm2 += p_acc * p_acc;
                    gv_norm2 += g_acc * g_acc;
                }

                if 1.0 - lev <= 1e-3 {
                    continue;
                }

                let lower_cost = (pv_norm2 / (1.0 - lev)) * inv_tr_p;
                let upper_gain = gv_norm2 * upper_scale;
                let drop_score = upper_gain - lower_cost;

                if drop_score > best_drop_score {
                    best_drop_score = drop_score;
                    worst_slot = Some(slot);
                }
            }

            let Some(slot) = worst_slot else {
                break;
            };

            let c_out = selected_idx[slot];
            let v_out = &cand_vecs[c_out * m..(c_out + 1) * m];
            let mut lev_out = 0.0_f64;

            for i in 0..m {
                let mut acc = 0.0_f64;
                let p_row = &p_mat[i * m..(i + 1) * m];
                for k in 0..m {
                    acc += p_row[k] * v_out[k];
                }
                pv[i] = acc;
                lev_out += v_out[i] * acc;
            }

            if 1.0 - lev_out <= 1e-3 {
                break;
            }

            // Temporarily downdate G and P by removing `c_out`.
            let down_denom = 1.0 / (1.0 - lev_out);
            for i in 0..m {
                let pvi = pv[i] * down_denom;
                let voi = v_out[i];
                for j in i..m {
                    let p_dn = p_mat[i * m + j] + pvi * pv[j];
                    p_mat[i * m + j] = p_dn;
                    p_mat[j * m + i] = p_dn;

                    let g_dn = g_mat[i * m + j] - voi * v_out[j];
                    g_mat[i * m + j] = g_dn;
                    g_mat[j * m + i] = g_dn;
                }
            }
            used[c_out] = false;

            // Recompute barrier normalization after downdate and pick the best replacement.
            let mut tr_p2 = 0.0_f64;
            let mut g_frob2_2 = 0.0_f64;
            for i in 0..m {
                tr_p2 += p_mat[i * m + i];
                for j in 0..m {
                    let gij = g_mat[i * m + j];
                    g_frob2_2 += gij * gij;
                }
            }

            let inv_tr_p2 = 1.0 / tr_p2.max(1e-30);
            let upper_scale2 =
                1.0 / ((((num_samples - 1) as f64) + (m as f64)) * g_frob2_2.max(1e-30));

            let mut best_c = c_out;
            let mut best_in_score = f64::NEG_INFINITY;

            for c in 0..n_cand {
                if used[c] {
                    continue;
                }
                let v_c = &cand_vecs[c * m..(c + 1) * m];
                let mut lev = 0.0_f64;
                let mut pv_norm2 = 0.0_f64;
                let mut gv_norm2 = 0.0_f64;

                for i in 0..m {
                    let mut p_acc = 0.0_f64;
                    let mut g_acc = 0.0_f64;
                    let p_row = &p_mat[i * m..(i + 1) * m];
                    let g_row = &g_mat[i * m..(i + 1) * m];
                    for k in 0..m {
                        let vk = v_c[k];
                        p_acc += p_row[k] * vk;
                        g_acc += g_row[k] * vk;
                    }
                    let vi = v_c[i];
                    lev += vi * p_acc;
                    pv_norm2 += p_acc * p_acc;
                    gv_norm2 += g_acc * g_acc;
                }

                let score = (pv_norm2 / (1.0 + lev.max(0.0))) * inv_tr_p2 - gv_norm2 * upper_scale2;
                if score > best_in_score {
                    best_in_score = score;
                    best_c = c;
                }
            }

            used[best_c] = true;
            selected_idx[slot] = best_c;

            // Update G and P with `best_c`.
            let v_in = &cand_vecs[best_c * m..(best_c + 1) * m];
            let mut lev_in = 0.0_f64;
            for i in 0..m {
                let mut acc = 0.0_f64;
                let p_row = &p_mat[i * m..(i + 1) * m];
                for k in 0..m {
                    acc += p_row[k] * v_in[k];
                }
                pv[i] = acc;
                lev_in += v_in[i] * acc;
            }

            let up_denom = 1.0 / (1.0 + lev_in);
            for i in 0..m {
                let pvi = pv[i] * up_denom;
                let vii = v_in[i];
                for j in i..m {
                    let p_up = p_mat[i * m + j] - pvi * pv[j];
                    p_mat[i * m + j] = p_up;
                    p_mat[j * m + i] = p_up;

                    let g_up = g_mat[i * m + j] + vii * v_in[j];
                    g_mat[i * m + j] = g_up;
                    g_mat[j * m + i] = g_up;
                }
            }

            if best_c == c_out {
                break;
            }
        }
    }

    let mut selected: Vec<f64> = selected_idx.iter().map(|&c| candidates[c]).collect();
    selected.sort_by(f64::total_cmp);

    Ok(selected)
}

/// Thin Householder QR factorization of `gamma` (`n_rows x n_cols`, row-major, `n_rows >= n_cols`)
/// producing the explicit pseudoinverse `pinv = R^{-1} Q^T` (`n_cols x n_rows`, row-major) and
/// upper-triangular `R` (`n_cols x n_cols`, row-major).
fn householder_qr_pinv(
    gamma: &[f64],
    n_rows: usize,
    n_cols: usize,
) -> Result<(Vec<f64>, Vec<f64>), SpectralError> {
    let mut a = gamma.to_vec();
    let mut betas = vec![0.0_f64; n_cols];
    let mut vs = vec![0.0_f64; n_cols * n_rows];

    // Householder reduction `A -> R`.
    for j in 0..n_cols {
        let mut norm2 = 0.0_f64;
        for i in j..n_rows {
            let v = a[i * n_cols + j];
            norm2 += v * v;
        }

        let norm = Elementary::sqrt(norm2);
        if norm <= 1e-14 {
            return Err(SpectralError::InvalidParameter {
                message: "APFT matrix is singular during Householder QR".into(),
            });
        }

        let x0 = a[j * n_cols + j];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;

        let v_col = &mut vs[j * n_rows..(j + 1) * n_rows];
        v_col[j] = 1.0;

        let mut v_norm2 = 1.0_f64;
        for i in (j + 1)..n_rows {
            let vi = a[i * n_cols + j] / v0;
            v_col[i] = vi;
            v_norm2 += vi * vi;
        }

        let beta = 2.0 / v_norm2;
        betas[j] = beta;

        a[j * n_cols + j] = alpha;
        for i in (j + 1)..n_rows {
            a[i * n_cols + j] = 0.0;
        }

        // Apply reflector `I - beta * v * v^T` to trailing columns `j+1 .. n_cols`.
        for col in (j + 1)..n_cols {
            let mut dot = 0.0_f64;
            for i in j..n_rows {
                dot += v_col[i] * a[i * n_cols + col];
            }
            let scale = beta * dot;
            for i in j..n_rows {
                a[i * n_cols + col] -= scale * v_col[i];
            }
        }
    }

    // Extract upper-triangular `R` (`n_cols x n_cols`).
    let mut r_mat = vec![0.0_f64; n_cols * n_cols];
    for i in 0..n_cols {
        for j in i..n_cols {
            r_mat[i * n_cols + j] = a[i * n_cols + j];
        }
    }

    // Form `Q^T` (`n_cols x n_rows`) by applying reflectors `H_0, ..., H_{n_cols-1}` to `I_{n_rows}`'s
    // columns (equivalently: for each canonical column `e_col` in `R^{n_rows}`, compute `Q^T e_col`).
    let mut qt = vec![0.0_f64; n_cols * n_rows];
    let mut work = vec![0.0_f64; n_rows];

    for col in 0..n_rows {
        work.fill(0.0);
        work[col] = 1.0;

        for j in 0..n_cols {
            let v_col = &vs[j * n_rows..(j + 1) * n_rows];
            let mut dot = 0.0_f64;
            for i in j..n_rows {
                dot += v_col[i] * work[i];
            }
            let scale = betas[j] * dot;
            for i in j..n_rows {
                work[i] -= scale * v_col[i];
            }
        }

        for i in 0..n_cols {
            qt[i * n_rows + col] = work[i];
        }
    }

    // Solve `R * pinv = Q^T` via back-substitution for each column `0..n_rows`.
    let mut pinv = vec![0.0_f64; n_cols * n_rows];
    for col in 0..n_rows {
        for i in (0..n_cols).rev() {
            let mut sum = qt[i * n_rows + col];
            for k in (i + 1)..n_cols {
                sum -= r_mat[i * n_cols + k] * pinv[k * n_rows + col];
            }

            let diag = r_mat[i * n_cols + i];
            if diag.abs() <= 1e-14 {
                return Err(SpectralError::InvalidParameter {
                    message: "APFT R factor has near-zero diagonal".into(),
                });
            }

            pinv[i * n_rows + col] = sum / diag;
        }
    }

    Ok((pinv, r_mat))
}

/// Compute `(sigma_max, sigma_min)` of an upper-triangular `m x m` matrix `R` via power iteration
/// on `R^T R` and inverse iteration via exact triangular solves on `R` and `R^T`.
fn triangular_singular_extrema(r_mat: &[f64], m: usize) -> (f64, f64) {
    if m == 1 {
        let s = r_mat[0].abs();
        return (s, s);
    }

    let mut seed = 0x51A6_0001_u64;
    let mut v: Vec<f64> = (0..m).map(|_| splitmix64_unit(&mut seed) - 0.5).collect();
    let v_norm: f64 = Elementary::sqrt(v.iter().map(|&x| x * x).sum::<f64>());
    for x in &mut v {
        *x /= v_norm.max(1e-30);
    }

    let mut w = vec![0.0_f64; m];
    let mut sigma_max = 1.0_f64;

    // Power iteration on R^T R for sigma_max.
    for _ in 0..48 {
        // w = R * v
        for i in 0..m {
            let mut acc = 0.0_f64;
            for j in i..m {
                acc += r_mat[i * m + j] * v[j];
            }
            w[i] = acc;
        }

        sigma_max = Elementary::sqrt(w.iter().map(|&x| x * x).sum::<f64>());

        // v = R^T * w
        v.fill(0.0);
        for i in 0..m {
            let wi = w[i];
            for j in i..m {
                v[j] += r_mat[i * m + j] * wi;
            }
        }

        let vn: f64 = Elementary::sqrt(v.iter().map(|&x| x * x).sum::<f64>());
        if vn == 0.0 {
            break;
        }
        for x in &mut v {
            *x /= vn;
        }
    }

    // Inverse iteration on (R^T R)^{-1} = R^{-1} R^{-T} for sigma_min.
    for x in &mut v {
        *x = splitmix64_unit(&mut seed) - 0.5;
    }
    let v_norm2: f64 = Elementary::sqrt(v.iter().map(|&x| x * x).sum::<f64>());
    for x in &mut v {
        *x /= v_norm2.max(1e-30);
    }

    let mut inv_sigma_min = 1.0_f64;
    for _ in 0..48 {
        // Forward solve R^T * w = v
        for i in 0..m {
            let mut acc = v[i];
            for k in 0..i {
                acc -= r_mat[k * m + i] * w[k];
            }
            w[i] = acc / r_mat[i * m + i];
        }

        inv_sigma_min = Elementary::sqrt(w.iter().map(|&x| x * x).sum::<f64>());

        // Back solve R * v = w
        for i in (0..m).rev() {
            let mut acc = w[i];
            for k in (i + 1)..m {
                acc -= r_mat[i * m + k] * v[k];
            }
            v[i] = acc / r_mat[i * m + i];
        }

        let vn: f64 = Elementary::sqrt(v.iter().map(|&x| x * x).sum::<f64>());
        if vn == 0.0 {
            break;
        }
        for x in &mut v {
            *x /= vn;
        }
    }

    let sigma_min = if inv_sigma_min > 0.0 {
        1.0 / inv_sigma_min
    } else {
        0.0
    };

    (sigma_max, sigma_min)
}

/// Conditioned Almost-Periodic Fourier Transform (`APFT`) plan for real multi-tone RF waveforms
/// with arbitrary incommensurate fundamentals `(f_1, ..., f_D)`.
///
/// Maps canonical complex Fourier coefficients `spec[0..num_tones]` (`spec[0].im == 0` DC,
/// `x(t) = spec[0].re + sum_{m>=1} 2 Re(spec[m] exp(i * omega_m * t))`) to well-conditioned
/// real time samples `samples[0..num_samples]` ([`Self::freq_to_time`]) and back
/// ([`Self::time_to_freq`]) with zero warm heap allocations.
///
/// ```rust
/// use furrier_core::Complex64;
/// use furrier_spectral::{ApftConfig, ApftPlan, ApftTruncation};
///
/// let cfg = ApftConfig::new(
///     vec![1.0e9, 1.0073e9, 2.311e9],
///     vec![3, 2, 2],
///     ApftTruncation::Diamond,
/// );
/// let plan = ApftPlan::new(cfg).unwrap();
/// assert!(plan.condition_number() < 2.5);
///
/// let mut spec = vec![Complex64::new(0.0, 0.0); plan.num_tones()];
/// spec[0] = Complex64::new(0.5, 0.0);
/// spec[1] = Complex64::new(1.0, -0.25);
///
/// let samples = plan.freq_to_time(&spec).unwrap();
/// let back = plan.time_to_freq(&samples).unwrap();
/// assert!((back[1].re - 1.0).abs() < 1e-13);
/// assert!((back[1].im + 0.25).abs() < 1e-13);
/// ```
#[derive(Clone, Debug)]
pub struct ApftPlan {
    num_dims: usize,
    truncation: ApftTruncation,
    tones_flat: Vec<i32>,
    freqs_hz: Vec<f64>,
    omegas: Vec<f64>,
    sample_times: Vec<f64>,
    /// Row-major `(num_samples x num_real_coeffs)` synthesis matrix `Γ`.
    inverse_mat: Vec<f64>,
    /// Row-major `(num_real_coeffs x num_samples)` analysis pseudoinverse `Γ^+ = R^{-1} Q^T`.
    forward_mat: Vec<f64>,
    sigma_max: f64,
    sigma_min: f64,
    condition_number: f64,
    box_tone_count: usize,
}

impl ApftPlan {
    /// Construct a conditioned multi-tone APFT plan from `config`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if frequencies/harmonics are empty or invalid,
    /// `oversample == 0`, `candidate_factor < 2`, two distinct harmonic combinations collide to
    /// the same frequency, or the basis matrix loses numerical rank.
    pub fn new(config: ApftConfig) -> Result<Self, SpectralError> {
        let num_dims = config.freqs_hz.len();
        if num_dims == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "ApftConfig requires at least 1 fundamental frequency".into(),
            });
        }

        if config.harmonics.len() != num_dims {
            return Err(SpectralError::LengthMismatch {
                expected: num_dims,
                actual: config.harmonics.len(),
            });
        }

        if config.oversample == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "APFT oversample must be at least 1".into(),
            });
        }

        if config.candidate_factor < 2 {
            return Err(SpectralError::InvalidParameter {
                message: "APFT candidate_factor must be at least 2".into(),
            });
        }

        if !config.collision_rel_tol.is_finite() || config.collision_rel_tol < 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "APFT collision_rel_tol must be finite and non-negative".into(),
            });
        }

        let mut harms_i32 = Vec::with_capacity(num_dims);
        let mut f_scale = 0.0_f64;
        let mut box_total = 1usize;

        for (&f_hz, &h) in config.freqs_hz.iter().zip(config.harmonics.iter()) {
            if !f_hz.is_finite() || f_hz <= 0.0 {
                return Err(SpectralError::InvalidParameter {
                    message: "all APFT fundamental frequencies must be finite and positive".into(),
                });
            }

            if h == 0 {
                return Err(SpectralError::InvalidParameter {
                    message: "all APFT harmonic orders must be at least 1".into(),
                });
            }

            let hi = i32::try_from(h).map_err(|_| SpectralError::InvalidParameter {
                message: "harmonic order exceeds i32 range".into(),
            })?;
            harms_i32.push(hi);
            f_scale = f_scale.max(f_hz);
            box_total = box_total.saturating_mul(2 * h + 1);
        }

        let box_tone_count = box_total.div_ceil(2);
        let eps = config.collision_rel_tol.max(1e-15) * f_scale;

        let mut raw_tones = Vec::new();
        let mut scratch_k = Vec::with_capacity(num_dims);
        enumerate_apft_tones(
            0,
            &config.freqs_hz,
            &harms_i32,
            config.truncation,
            eps,
            0.0,
            1.0,
            0,
            &mut scratch_k,
            &mut raw_tones,
        );

        raw_tones.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let num_tones = 1 + raw_tones.len();
        let mut tones_flat = Vec::with_capacity(num_tones * num_dims);
        let mut freqs_hz = Vec::with_capacity(num_tones);
        let mut omegas = Vec::with_capacity(num_tones);

        tones_flat.resize(num_dims, 0);
        freqs_hz.push(0.0);
        omegas.push(0.0);

        for (f, kvec) in &raw_tones {
            tones_flat.extend_from_slice(kvec);
            freqs_hz.push(*f);
            omegas.push(TAU * *f);
        }

        // Reject exact/near-exact frequency collisions (linearly dependent Fourier columns).
        let mut min_df = f64::INFINITY;
        for i in 1..num_tones {
            let df = freqs_hz[i] - freqs_hz[i - 1];
            if df <= eps {
                return Err(SpectralError::InvalidParameter {
                    message: format!(
                        "APFT harmonic collision detected between tones {} and {} (df = {df:.3e} Hz)",
                        i - 1,
                        i
                    ),
                });
            }
            min_df = min_df.min(df);
        }

        let num_real = 2 * num_tones - 1;
        let num_samples = num_real
            .checked_mul(config.oversample)
            .ok_or(furrier_core::FftError::SizeOverflow)?;

        // Build stratified quasi-random candidate pool covering >= 6 beat periods of `min_df`.
        let n_cand = num_samples
            .checked_mul(config.candidate_factor)
            .ok_or(furrier_core::FftError::SizeOverflow)?
            .max(num_samples + 16);

        let t_span = if min_df.is_finite() && min_df > 0.0 {
            6.0 / min_df
        } else {
            1.0
        };

        let mut rng_state = 0xA9F7_2026_1101_u64 ^ ((num_tones as u64) << 16) ^ (num_dims as u64);
        let mut candidates = Vec::with_capacity(n_cand);
        let inv_cand = 1.0 / (n_cand as f64);

        for c in 0..n_cand {
            let u = splitmix64_unit(&mut rng_state);
            candidates.push((((c as f64) + u) * inv_cand) * t_span);
        }

        let sample_times = select_kundert_samples(&freqs_hz, &candidates, num_samples)?;

        // Assemble row-major synthesis matrix `Γ` (`num_samples x num_real`).
        let mut inverse_mat = vec![0.0_f64; num_samples * num_real];
        for (row_idx, &t) in sample_times.iter().enumerate() {
            eval_basis_row(
                &freqs_hz,
                t,
                &mut inverse_mat[row_idx * num_real..(row_idx + 1) * num_real],
            );
        }

        // Compute pseudoinverse `Γ^+ = R^{-1} Q^T` and exact condition number `κ(Γ)`.
        let (forward_mat, r_mat) = householder_qr_pinv(&inverse_mat, num_samples, num_real)?;
        let (sigma_max, sigma_min) = triangular_singular_extrema(&r_mat, num_real);
        let condition_number = if sigma_min > 0.0 {
            sigma_max / sigma_min
        } else {
            f64::INFINITY
        };

        Ok(Self {
            num_dims,
            truncation: config.truncation,
            tones_flat,
            freqs_hz,
            omegas,
            sample_times,
            inverse_mat,
            forward_mat,
            sigma_max,
            sigma_min,
            condition_number,
            box_tone_count,
        })
    }

    /// Number of fundamental tones `D`.
    #[must_use]
    #[inline]
    pub const fn num_dims(&self) -> usize {
        self.num_dims
    }

    /// Configured harmonic truncation rule.
    #[must_use]
    #[inline]
    pub const fn truncation(&self) -> ApftTruncation {
        self.truncation
    }

    /// Number of canonical non-negative complex tones `H` (including DC at index `0`).
    #[must_use]
    #[inline]
    pub fn num_tones(&self) -> usize {
        self.freqs_hz.len()
    }

    /// Number of real Fourier degrees of freedom `M = 2*H - 1`.
    #[must_use]
    #[inline]
    pub fn num_real_coeffs(&self) -> usize {
        2 * self.freqs_hz.len() - 1
    }

    /// Number of selected time-domain collocation samples `N_s >= 2*H - 1`.
    #[must_use]
    #[inline]
    pub fn num_samples(&self) -> usize {
        self.sample_times.len()
    }

    /// Borrow the integer harmonic index vector `[k_1, ..., k_D]` for tone `index`.
    #[must_use]
    #[inline]
    pub fn tone_indices(&self, index: usize) -> &[i32] {
        &self.tones_flat[index * self.num_dims..(index + 1) * self.num_dims]
    }

    /// Intermodulation order `sum_d |k_d|` of tone `index`.
    #[must_use]
    pub fn tone_im_order(&self, index: usize) -> usize {
        self.tone_indices(index)
            .iter()
            .map(|&k| k.unsigned_abs() as usize)
            .sum()
    }

    /// Physical frequencies `sum_d k_d * f_d >= 0` in Hz (`freqs_hz()[0] == 0.0`).
    #[must_use]
    #[inline]
    pub fn freqs_hz(&self) -> &[f64] {
        &self.freqs_hz
    }

    /// Angular frequencies `2 * pi * freqs_hz` in rad/s.
    #[must_use]
    #[inline]
    pub fn omegas(&self) -> &[f64] {
        &self.omegas
    }

    /// Selected Kundert near-orthogonal time sample instants `t_n` in seconds.
    #[must_use]
    #[inline]
    pub fn sample_times(&self) -> &[f64] {
        &self.sample_times
    }

    /// Spectral 2-norm condition number `κ(Γ) = σ_max(Γ) / σ_min(Γ)`.
    #[must_use]
    #[inline]
    pub const fn condition_number(&self) -> f64 {
        self.condition_number
    }

    /// Row-major `(num_samples x num_real_coeffs)` synthesis matrix `Γ` (`u -> x`).
    #[must_use]
    #[inline]
    pub fn inverse_matrix(&self) -> &[f64] {
        &self.inverse_mat
    }

    /// Row-major `(num_real_coeffs x num_samples)` analysis pseudoinverse `Γ^+` (`x -> u`).
    #[must_use]
    #[inline]
    pub fn forward_matrix(&self) -> &[f64] {
        &self.forward_mat
    }

    /// Inspect detailed metadata and nearest-neighbor frequency spacing for canonical tone `index`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `index >= self.num_tones()`.
    pub fn tone_info(&self, index: usize) -> Result<ApftToneInfo, SpectralError> {
        let h = self.num_tones();
        if index >= h {
            return Err(SpectralError::InvalidParameter {
                message: format!("tone index {index} out of range for {h} tones"),
            });
        }

        let (nearest_neighbor, nearest_spacing_hz) = if h < 2 {
            (None, None)
        } else {
            let f = self.freqs_hz[index];
            let left = index
                .checked_sub(1)
                .map(|j| (j, (f - self.freqs_hz[j]).abs()));
            let right = (index + 1 < h).then(|| (index + 1, (self.freqs_hz[index + 1] - f).abs()));

            match (left, right) {
                (Some((il, dl)), Some((ir, dr))) => {
                    if dl <= dr {
                        (Some(il), Some(dl))
                    } else {
                        (Some(ir), Some(dr))
                    }
                }
                (Some((i, d)), None) | (None, Some((i, d))) => (Some(i), Some(d)),
                (None, None) => (None, None),
            }
        };

        Ok(ApftToneInfo {
            index,
            harmonics: self.tone_indices(index).to_vec(),
            im_order: self.tone_im_order(index),
            freq_hz: self.freqs_hz[index],
            omega: self.omegas[index],
            nearest_neighbor,
            nearest_spacing_hz,
        })
    }

    /// Compute full conditioning, Gram-matrix orthogonality, frequency-spacing, and truncation
    /// compression diagnostics for this APFT plan.
    #[must_use]
    pub fn aliasing_report(&self) -> ApftAliasingReport {
        let m = self.num_real_coeffs();
        let ns = self.num_samples();
        let inv_ns = 1.0 / (ns as f64);

        let mut max_off = 0.0_f64;
        for p in 0..m {
            for q in (p + 1)..m {
                let mut dot = 0.0_f64;
                for r in 0..ns {
                    dot += self.inverse_mat[r * m + p] * self.inverse_mat[r * m + q];
                }
                max_off = max_off.max((dot * inv_ns).abs());
            }
        }

        let orthogonality_margin_db = if max_off > 0.0 {
            -20.0 * Elementary::log10(max_off)
        } else {
            f64::INFINITY
        };

        let mut min_df = f64::INFINITY;
        let mut closest_pair = None;
        for i in 1..self.num_tones() {
            let df = self.freqs_hz[i] - self.freqs_hz[i - 1];
            if df < min_df {
                min_df = df;
                closest_pair = Some((i - 1, i));
            }
        }

        if closest_pair.is_none() {
            min_df = 0.0;
        }

        ApftAliasingReport {
            condition_number: self.condition_number,
            sigma_max: self.sigma_max,
            sigma_min: self.sigma_min,
            max_gram_off_diagonal: max_off,
            orthogonality_margin_db,
            min_frequency_spacing_hz: min_df,
            closest_tone_pair: closest_pair,
            oversample_ratio: (ns as f64) / (m as f64),
            num_tones: self.num_tones(),
            box_tone_count: self.box_tone_count,
            compression_ratio: (self.box_tone_count as f64) / (self.num_tones() as f64),
        }
    }

    /// Minimum `dyn-stack` scratch requirement for [`Self::freq_to_time_with_stack`] and
    /// [`Self::time_to_freq_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        StackReq::new::<f64>(self.num_real_coeffs())
    }

    /// Zero-allocation synthesis (`freq -> time`) using caller-provided `MemStack`.
    ///
    /// Evaluates `samples_out[n] = spec[0].re + sum_{m=1}^{H-1} 2 Re(spec[m] exp(i * omega_m * t_n))`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `spec` or `samples_out` has wrong length, or
    /// [`SpectralError::Fft`] (`ScratchTooSmall`) if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn freq_to_time_with_stack<F: Float>(
        &self,
        spec: &[Complex<F>],
        samples_out: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        let h = self.num_tones();
        let m = self.num_real_coeffs();
        let ns = self.num_samples();

        if spec.len() != h {
            return Err(SpectralError::LengthMismatch {
                expected: h,
                actual: spec.len(),
            });
        }

        if samples_out.len() != ns {
            return Err(SpectralError::LengthMismatch {
                expected: ns,
                actual: samples_out.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;
        let (mut u, _) = stack.make_with(m, |_| 0.0_f64);

        u[0] = spec[0].re.to_f64();
        for k in 1..h {
            u[2 * k - 1] = SQRT_2 * spec[k].re.to_f64();
            u[2 * k] = SQRT_2 * spec[k].im.to_f64();
        }

        for (n, dst) in samples_out.iter_mut().enumerate() {
            let row = &self.inverse_mat[n * m..(n + 1) * m];
            let mut acc = 0.0_f64;
            for (a, b) in row.iter().zip(u.iter()) {
                acc += a * b;
            }
            *dst = F::from_f64(acc);
        }

        Ok(())
    }

    /// Zero-allocation synthesis (`freq -> time`) reusing a pooled [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if slice lengths do not match the plan.
    pub fn freq_to_time_with<F: Float>(
        &self,
        spec: &[Complex<F>],
        samples_out: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.freq_to_time_with_stack(spec, samples_out, stack)
    }

    /// Allocating synthesis (`freq -> time`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `spec.len() != self.num_tones()`.
    pub fn freq_to_time<F: Float>(&self, spec: &[Complex<F>]) -> Result<Vec<F>, SpectralError> {
        let mut out = vec![F::ZERO; self.num_samples()];
        let mut mem = MemBuffer::new(self.scratch_req());
        self.freq_to_time_with_stack(spec, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }

    /// Zero-allocation analysis (`time -> freq`) using caller-provided `MemStack`.
    ///
    /// Solves `min ||Γ u - samples||_2` via the precomputed Householder QR pseudoinverse `Γ^+`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `samples` or `spec_out` has wrong length, or
    /// [`SpectralError::Fft`] (`ScratchTooSmall`) if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn time_to_freq_with_stack<F: Float>(
        &self,
        samples: &[F],
        spec_out: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        let h = self.num_tones();
        let m = self.num_real_coeffs();
        let ns = self.num_samples();

        if samples.len() != ns {
            return Err(SpectralError::LengthMismatch {
                expected: ns,
                actual: samples.len(),
            });
        }

        if spec_out.len() != h {
            return Err(SpectralError::LengthMismatch {
                expected: h,
                actual: spec_out.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;
        let (mut u, _) = stack.make_with(m, |_| 0.0_f64);

        for (r, dst) in u.iter_mut().enumerate() {
            let row = &self.forward_mat[r * ns..(r + 1) * ns];
            let mut acc = 0.0_f64;
            for (a, &x) in row.iter().zip(samples.iter()) {
                acc += a * x.to_f64();
            }
            *dst = acc;
        }

        spec_out[0] = Complex::new(F::from_f64(u[0]), F::ZERO);
        for k in 1..h {
            spec_out[k] = Complex::new(
                F::from_f64(FRAC_1_SQRT_2 * u[2 * k - 1]),
                F::from_f64(FRAC_1_SQRT_2 * u[2 * k]),
            );
        }

        Ok(())
    }

    /// Zero-allocation analysis (`time -> freq`) reusing a pooled [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if slice lengths do not match the plan.
    pub fn time_to_freq_with<F: Float>(
        &self,
        samples: &[F],
        spec_out: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.time_to_freq_with_stack(samples, spec_out, stack)
    }

    /// Allocating analysis (`time -> freq`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `samples.len() != self.num_samples()`.
    pub fn time_to_freq<F: Float>(&self, samples: &[F]) -> Result<Vec<Complex<F>>, SpectralError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.num_tones()];
        let mut mem = MemBuffer::new(self.scratch_req());
        self.time_to_freq_with_stack(samples, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }

    /// Zero-allocation batched synthesis (`specs.len() == batch * num_tones`,
    /// `samples_out.len() == batch * num_samples`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if batch slice lengths are inconsistent.
    pub fn freq_to_time_batch_with<F: Float>(
        &self,
        specs: &[Complex<F>],
        samples_out: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let h = self.num_tones();
        let ns = self.num_samples();

        if !specs.len().is_multiple_of(h) {
            return Err(SpectralError::LengthMismatch {
                expected: (specs.len() / h + 1) * h,
                actual: specs.len(),
            });
        }

        let batch = specs.len() / h;
        let expected_out = batch * ns;
        if samples_out.len() != expected_out {
            return Err(SpectralError::LengthMismatch {
                expected: expected_out,
                actual: samples_out.len(),
            });
        }

        let stack = workspace.stack_for(self.scratch_req());
        for b in 0..batch {
            self.freq_to_time_with_stack(
                &specs[b * h..(b + 1) * h],
                &mut samples_out[b * ns..(b + 1) * ns],
                stack,
            )?;
        }

        Ok(())
    }

    /// Zero-allocation batched analysis (`samples.len() == batch * num_samples`,
    /// `specs_out.len() == batch * num_tones`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if batch slice lengths are inconsistent.
    pub fn time_to_freq_batch_with<F: Float>(
        &self,
        samples: &[F],
        specs_out: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let h = self.num_tones();
        let ns = self.num_samples();

        if !samples.len().is_multiple_of(ns) {
            return Err(SpectralError::LengthMismatch {
                expected: (samples.len() / ns + 1) * ns,
                actual: samples.len(),
            });
        }

        let batch = samples.len() / ns;
        let expected_out = batch * h;
        if specs_out.len() != expected_out {
            return Err(SpectralError::LengthMismatch {
                expected: expected_out,
                actual: specs_out.len(),
            });
        }

        let stack = workspace.stack_for(self.scratch_req());
        for b in 0..batch {
            self.time_to_freq_with_stack(
                &samples[b * ns..(b + 1) * ns],
                &mut specs_out[b * h..(b + 1) * h],
                stack,
            )?;
        }

        Ok(())
    }

    /// Apply exact analytical time differentiation `d/dt <-> j * omega_k` to `spec`, writing into
    /// `dspec_out` (zero allocations).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if either slice does not match [`Self::num_tones`].
    pub fn differentiate_into<F: Float>(
        &self,
        spec: &[Complex<F>],
        dspec_out: &mut [Complex<F>],
    ) -> Result<(), SpectralError> {
        let h = self.num_tones();
        if spec.len() != h {
            return Err(SpectralError::LengthMismatch {
                expected: h,
                actual: spec.len(),
            });
        }

        if dspec_out.len() != h {
            return Err(SpectralError::LengthMismatch {
                expected: h,
                actual: dspec_out.len(),
            });
        }

        dspec_out[0] = Complex::new(F::ZERO, F::ZERO);

        for k in 1..h {
            let w = self.omegas[k];
            let z = spec[k];
            dspec_out[k] = Complex::new(
                F::from_f64(-w * z.im.to_f64()),
                F::from_f64(w * z.re.to_f64()),
            );
        }

        Ok(())
    }

    /// Apply exact analytical `order`-th time differentiation `(d/dt)^order <-> (j * omega_k)^order`
    /// in place (zero allocations).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `spec.len() != self.num_tones()`.
    pub fn differentiate_nth_in_place<F: Float>(
        &self,
        spec: &mut [Complex<F>],
        order: usize,
    ) -> Result<(), SpectralError> {
        let h = self.num_tones();
        if spec.len() != h {
            return Err(SpectralError::LengthMismatch {
                expected: h,
                actual: spec.len(),
            });
        }

        if order == 0 {
            return Ok(());
        }

        spec[0] = Complex::new(F::ZERO, F::ZERO);
        let phase_mod = order % 4;

        for k in 1..h {
            let w_pow = Elementary::powi(self.omegas[k], order as i32);
            let re = spec[k].re.to_f64();
            let im = spec[k].im.to_f64();

            let (n_re, n_im) = match phase_mod {
                0 => (w_pow * re, w_pow * im),
                1 => (-w_pow * im, w_pow * re),
                2 => (-w_pow * re, -w_pow * im),
                _ => (w_pow * im, -w_pow * re),
            };

            spec[k] = Complex::new(F::from_f64(n_re), F::from_f64(n_im));
        }

        Ok(())
    }

    /// Apply exact analytical first time differentiation `d/dt <-> j * omega_k` in place.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `spec.len() != self.num_tones()`.
    pub fn differentiate_in_place<F: Float>(
        &self,
        spec: &mut [Complex<F>],
    ) -> Result<(), SpectralError> {
        self.differentiate_nth_in_place(spec, 1)
    }

    /// Evaluate the exact quasi-periodic waveform represented by `spec` at an arbitrary scalar
    /// time `t_s` (using ~106-bit phase reduction).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `spec.len() != self.num_tones()`.
    pub fn eval_at(&self, spec: &[Complex64], t_s: f64) -> Result<f64, SpectralError> {
        let h = self.num_tones();
        if spec.len() != h {
            return Err(SpectralError::LengthMismatch {
                expected: h,
                actual: spec.len(),
            });
        }

        let mut acc = spec[0].re;
        for m in 1..h {
            let (c, s) = exact_phase_cos_sin(self.freqs_hz[m], t_s);
            acc += 2.0 * (spec[m].re * c - spec[m].im * s);
        }

        Ok(acc)
    }
}
