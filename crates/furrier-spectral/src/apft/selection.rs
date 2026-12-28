//! Multi-tone harmonic enumeration and Kundert–MaxVol–Fedorov near-orthogonal sample selection.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::Elementary;

use crate::SpectralError;

use super::ApftTruncation;
use super::linalg::{eval_basis_row, householder_qr_pinv};

/// Shared immutable context for recursive multi-tone harmonic enumeration.
#[derive(Clone, Copy)]
pub(super) struct ToneEnumCtx<'a> {
    pub(super) freqs_hz: &'a [f64],
    pub(super) harmonics: &'a [i32],
    pub(super) truncation: ApftTruncation,
    pub(super) eps: f64,
}

/// Running truncation-bound accumulators during recursive multi-tone enumeration.
#[derive(Clone, Copy)]
pub(super) struct ToneEnumAcc {
    pub(super) l1: f64,
    pub(super) hc: f64,
    pub(super) order: usize,
}

/// Recursively enumerate canonical non-negative multi-tone harmonic vectors under `ctx.truncation`.
pub(super) fn enumerate_apft_tones(
    dim: usize,
    ctx: ToneEnumCtx<'_>,
    acc: ToneEnumAcc,
    current: &mut Vec<i32>,
    out: &mut Vec<(f64, Vec<i32>)>,
) {
    let num_dims = ctx.freqs_hz.len();

    if dim == num_dims {
        if current.iter().all(|&k| k == 0) {
            return;
        }

        let f: f64 = current
            .iter()
            .zip(ctx.freqs_hz.iter())
            .map(|(&k, &f_i)| (k as f64) * f_i)
            .sum();

        let keep = if f > ctx.eps {
            true
        } else if f < -ctx.eps {
            false
        } else {
            current.iter().find(|&&k| k != 0).is_some_and(|&k| k > 0)
        };

        if keep {
            out.push((f.max(0.0), current.clone()));
        }

        return;
    }

    let h = ctx.harmonics[dim];
    let inv_h = 1.0 / (h as f64);

    for k in -h..=h {
        let ka = k.unsigned_abs() as usize;
        let frac = (ka as f64) * inv_h;
        let next = ToneEnumAcc {
            l1: acc.l1 + frac,
            hc: acc.hc * (1.0 + frac),
            order: acc.order + ka,
        };

        match ctx.truncation {
            ApftTruncation::Diamond if next.l1 > 1.0 + 1e-12 => continue,
            ApftTruncation::HyperbolicCross if next.hc > 2.0 + 1e-12 => continue,
            ApftTruncation::MaxOrder(max_ord) if next.order > max_ord => continue,
            _ => {}
        }

        current.push(k);
        enumerate_apft_tones(dim + 1, ctx, next, current, out);
        current.pop();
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
pub(super) fn select_kundert_samples(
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

        // Precompute `P v_c` and `G v_c` for every candidate once (`O(n_cand * m^2)`), then
        // maintain them across rank-1 Sherman–Morrison updates/downdates in `O(n_cand * m)` per
        // step (`O(M^3)` total instead of `O(M^4)`).
        let mut tr_p = 0.0_f64;
        let mut g_frob2 = 0.0_f64;
        for i in 0..m {
            tr_p += p_mat[i * m + i];
            for j in 0..m {
                let gij = g_mat[i * m + j];
                g_frob2 += gij * gij;
            }
        }

        let mut pv_cache = vec![0.0_f64; n_cand * m];
        let mut gv_cache = vec![0.0_f64; n_cand * m];
        let mut lev_cache = vec![0.0_f64; n_cand];
        let mut pv_norm2_cache = vec![0.0_f64; n_cand];
        let mut gv_norm2_cache = vec![0.0_f64; n_cand];

        for c in 0..n_cand {
            let v_c = &cand_vecs[c * m..(c + 1) * m];
            let pv_c = &mut pv_cache[c * m..(c + 1) * m];
            let gv_c = &mut gv_cache[c * m..(c + 1) * m];
            let mut lev = 0.0_f64;
            let mut pvn2 = 0.0_f64;
            let mut gvn2 = 0.0_f64;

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

                pv_c[i] = p_acc;
                gv_c[i] = g_acc;
                lev += v_c[i] * p_acc;
                pvn2 += p_acc * p_acc;
                gvn2 += g_acc * g_acc;
            }

            lev_cache[c] = lev;
            pv_norm2_cache[c] = pvn2;
            gv_norm2_cache[c] = gvn2;
        }

        let mut ps_buf = vec![0.0_f64; m];

        // Apply a rank-1 update (`sign = +1.0`: append candidate `c_idx`, `G += v v^T`,
        // `P -= (Pv)(Pv)^T / (1 + lev)`) or downdate (`sign = -1.0`: remove `c_idx`,
        // `G -= v v^T`, `P += (Pv)(Pv)^T / (1 - lev)`) to all cached vectors in `O(n_cand * m)`.
        let apply_rank1 = |c_idx: usize,
                           sign: f64,
                           tr_p: &mut f64,
                           g_frob2: &mut f64,
                           pv_cache: &mut [f64],
                           gv_cache: &mut [f64],
                           lev_cache: &mut [f64],
                           pv_norm2_cache: &mut [f64],
                           gv_norm2_cache: &mut [f64],
                           ps_buf: &mut [f64]| {
            let v_s = &cand_vecs[c_idx * m..(c_idx + 1) * m];
            ps_buf.copy_from_slice(&pv_cache[c_idx * m..(c_idx + 1) * m]);
            let gs_slice = &gv_cache[c_idx * m..(c_idx + 1) * m];

            let lev_s = lev_cache[c_idx];
            let p_factor = -sign / (1.0 + sign * lev_s);

            let mut vs_norm2 = 0.0_f64;
            let mut vs_g_vs = 0.0_f64;
            for i in 0..m {
                vs_norm2 += v_s[i] * v_s[i];
                vs_g_vs += v_s[i] * gs_slice[i];
            }

            *tr_p += p_factor * pv_norm2_cache[c_idx];
            *g_frob2 = (*g_frob2 + 2.0 * sign * vs_g_vs + vs_norm2 * vs_norm2).max(0.0);

            for c in 0..n_cand {
                let v_c = &cand_vecs[c * m..(c + 1) * m];
                let mut beta = 0.0_f64;
                let mut gamma = 0.0_f64;
                for i in 0..m {
                    let vci = v_c[i];
                    beta += vci * ps_buf[i];
                    gamma += vci * v_s[i];
                }

                let p_scale = p_factor * beta;
                let g_scale = sign * gamma;
                let pv_c = &mut pv_cache[c * m..(c + 1) * m];
                let gv_c = &mut gv_cache[c * m..(c + 1) * m];

                let mut lev = 0.0_f64;
                let mut pvn2 = 0.0_f64;
                let mut gvn2 = 0.0_f64;
                for i in 0..m {
                    let p_new = pv_c[i] + p_scale * ps_buf[i];
                    let g_new = gv_c[i] + g_scale * v_s[i];
                    pv_c[i] = p_new;
                    gv_c[i] = g_new;
                    lev += v_c[i] * p_new;
                    pvn2 += p_new * p_new;
                    gvn2 += g_new * g_new;
                }

                lev_cache[c] = lev;
                pv_norm2_cache[c] = pvn2;
                gv_norm2_cache[c] = gvn2;
            }
        };

        while selected_idx.len() < num_samples {
            let n_cur = selected_idx.len() as f64;
            let inv_tr_p = 1.0 / tr_p.max(1e-30);
            let upper_scale = 1.0 / ((n_cur + (m as f64)) * g_frob2.max(1e-30));

            let mut best_c = None;
            let mut best_score = f64::NEG_INFINITY;

            for c in 0..n_cand {
                if used[c] {
                    continue;
                }

                // Dual spectral barrier: lift `λ_min(G)` via `||P v||^2 / ((1 + v^T P v) tr(P))`
                // while suppressing `λ_max(G)` via `||G v||^2 / ((N_cur + m) ||G||_F^2)`.
                let delta_lower = (pv_norm2_cache[c] / (1.0 + lev_cache[c].max(0.0))) * inv_tr_p;
                let delta_upper = gv_norm2_cache[c] * upper_scale;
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

            apply_rank1(
                c_star,
                1.0,
                &mut tr_p,
                &mut g_frob2,
                &mut pv_cache,
                &mut gv_cache,
                &mut lev_cache,
                &mut pv_norm2_cache,
                &mut gv_norm2_cache,
                &mut ps_buf,
            );
        }

        // Phase 4: Fedorov 1-row exchange refinement removing the most upper-heavy /
        // lower-redundant selected row and replacing it with the best candidate.
        let swap_budget = (num_samples / 4).clamp(4, 24);

        for _ in 0..swap_budget {
            let inv_tr_p = 1.0 / tr_p.max(1e-30);
            let upper_scale = 1.0 / (((num_samples as f64) + (m as f64)) * g_frob2.max(1e-30));

            // Find the selected row whose removal yields the best net barrier improvement.
            let mut worst_slot = None;
            let mut best_drop_score = f64::NEG_INFINITY;

            for (slot, &c_idx) in selected_idx.iter().enumerate() {
                let lev = lev_cache[c_idx];
                if 1.0 - lev <= 1e-3 {
                    continue;
                }

                let lower_cost = (pv_norm2_cache[c_idx] / (1.0 - lev)) * inv_tr_p;
                let upper_gain = gv_norm2_cache[c_idx] * upper_scale;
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
            if 1.0 - lev_cache[c_out] <= 1e-3 {
                break;
            }

            // Temporarily downdate G and P by removing `c_out`.
            apply_rank1(
                c_out,
                -1.0,
                &mut tr_p,
                &mut g_frob2,
                &mut pv_cache,
                &mut gv_cache,
                &mut lev_cache,
                &mut pv_norm2_cache,
                &mut gv_norm2_cache,
                &mut ps_buf,
            );
            used[c_out] = false;

            let inv_tr_p2 = 1.0 / tr_p.max(1e-30);
            let upper_scale2 =
                1.0 / ((((num_samples - 1) as f64) + (m as f64)) * g_frob2.max(1e-30));

            let mut best_c = c_out;
            let mut best_in_score = f64::NEG_INFINITY;

            for c in 0..n_cand {
                if used[c] {
                    continue;
                }

                let score = (pv_norm2_cache[c] / (1.0 + lev_cache[c].max(0.0))) * inv_tr_p2
                    - gv_norm2_cache[c] * upper_scale2;
                if score > best_in_score {
                    best_in_score = score;
                    best_c = c;
                }
            }

            used[best_c] = true;
            selected_idx[slot] = best_c;

            // Update G and P with `best_c`.
            apply_rank1(
                best_c,
                1.0,
                &mut tr_p,
                &mut g_frob2,
                &mut pv_cache,
                &mut gv_cache,
                &mut lev_cache,
                &mut pv_norm2_cache,
                &mut gv_norm2_cache,
                &mut ps_buf,
            );

            if best_c == c_out {
                break;
            }
        }
    }

    let mut selected: Vec<f64> = selected_idx.iter().map(|&c| candidates[c]).collect();
    selected.sort_by(f64::total_cmp);

    Ok(selected)
}
