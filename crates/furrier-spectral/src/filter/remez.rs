//! Parks–McClellan (Remez exchange) equiripple linear-phase FIR filter design.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::{Elementary, Float};

use crate::SpectralError;

/// Frequency-band specification for Parks–McClellan equiripple FIR synthesis via [`remez_fir`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RemezBand {
    /// Lower band edge in Hz (`0 <= low_hz <= high_hz <= sample_rate_hz / 2`).
    pub low_hz: f64,
    /// Upper band edge in Hz (`low_hz <= high_hz <= sample_rate_hz / 2`).
    pub high_hz: f64,
    /// Target zero-phase amplitude response across this band.
    pub desired: f64,
    /// Positive relative error weight for this band (`> 0`).
    pub weight: f64,
}

/// Design a linear-phase symmetric equiripple FIR filter of length `num_taps` using the
/// Parks–McClellan (Remez exchange) algorithm.
///
/// Supports both odd `num_taps` (Type-I symmetric) and even `num_taps` (Type-II symmetric)
/// impulse responses, guaranteeing exact symmetry `h[k] == h[num_taps - 1 - k]`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `num_taps == 0`, `bands` is empty,
/// `sample_rate_hz` is non-positive or non-finite, any band has non-finite fields, non-positive
/// weight, inverted edges, out-of-range edges outside `[0, sample_rate_hz / 2]`, overlapping or
/// touching bands, or insufficient distinct frequency points to determine the minimax polynomial.
pub fn remez_fir<F: Float>(
    num_taps: usize,
    bands: &[RemezBand],
    sample_rate_hz: f64,
) -> Result<Vec<F>, SpectralError> {
    const GRID_DENSITY: usize = 16;
    const MAX_ITERS: usize = 64;

    if num_taps == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "remez_fir requires num_taps >= 1".into(),
        });
    }

    if bands.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "remez_fir requires at least one frequency band".into(),
        });
    }

    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be positive and finite".into(),
        });
    }

    let nyq = 0.5 * sample_rate_hz;
    let is_even = num_taps.is_multiple_of(2);

    for (i, b) in bands.iter().enumerate() {
        if !b.low_hz.is_finite()
            || !b.high_hz.is_finite()
            || !b.desired.is_finite()
            || !b.weight.is_finite()
        {
            return Err(SpectralError::InvalidParameter {
                message: format!("Remez band {i} contains non-finite values"),
            });
        }

        if b.weight <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: format!("Remez band {i} weight must be positive"),
            });
        }

        if b.low_hz < 0.0 || b.low_hz > b.high_hz || b.high_hz > nyq {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "Remez band {i} edges [{}, {}] must satisfy 0 <= low_hz <= high_hz <= {nyq}",
                    b.low_hz, b.high_hz
                ),
            });
        }

        if i > 0 && b.low_hz <= bands[i - 1].high_hz {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "Remez bands must be strictly increasing and separated (band {i} overlaps or touches band {})",
                    i - 1
                ),
            });
        }

        if is_even && (b.low_hz / sample_rate_hz) >= 0.5 - 1e-12 {
            return Err(SpectralError::InvalidParameter {
                message:
                    "even-length (Type-II) symmetric FIR cannot place a band exclusively at Nyquist"
                        .into(),
            });
        }
    }

    let num_basis = num_taps.div_ceil(2);
    let num_ext = num_basis + 1;

    // Build dense frequency grid with adaptive refinement for narrow bands.
    let total_width: f64 = bands
        .iter()
        .map(|b| (b.high_hz - b.low_hz) / sample_rate_hz)
        .sum();
    let base_df = 0.5 / ((GRID_DENSITY * num_basis) as f64);
    let df = if total_width > 0.0 {
        base_df.min(total_width / ((8 * num_ext) as f64))
    } else {
        base_df
    };

    let mut grid_f = Vec::new();
    let mut grid_x = Vec::new();
    let mut grid_d = Vec::new();
    let mut grid_w = Vec::new();
    let mut band_ranges: Vec<(usize, usize)> = Vec::with_capacity(bands.len());

    for b in bands {
        let f_lo = b.low_hz / sample_rate_hz;
        let mut f_hi = b.high_hz / sample_rate_hz;

        if is_even && f_hi >= 0.5 - 1e-12 {
            f_hi = (0.5 - 0.5 * df).max(f_lo);
        }

        let start = grid_f.len();
        let width = f_hi - f_lo;

        let n_pts = if width <= 1e-15 {
            1
        } else {
            (Float::round(width / df) as usize).max(2)
        };

        for j in 0..n_pts {
            let f = if n_pts == 1 {
                f_lo
            } else {
                f_lo + width * (j as f64) / ((n_pts - 1) as f64)
            };

            let q = if is_even { Float::cos_pi(f) } else { 1.0 };

            grid_f.push(f);
            grid_x.push(Float::cos_pi(2.0 * f));
            grid_d.push(b.desired / q);
            grid_w.push(b.weight * q);
        }

        band_ranges.push((start, grid_f.len()));
    }

    let grid_len = grid_f.len();

    if grid_len < num_ext {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "dense grid has only {grid_len} frequency points; need at least {num_ext}"
            ),
        });
    }

    // Initialize extremal indices uniformly across the dense grid.
    let mut ext: Vec<usize> = (0..num_ext)
        .map(|k| k * (grid_len - 1) / num_basis)
        .collect();
    let mut prev_ext = vec![usize::MAX; num_ext];
    let mut best_ext = ext.clone();
    let mut best_spread = f64::INFINITY;

    let mut nodes_x = vec![0.0_f64; num_ext];
    let mut bary_w = vec![0.0_f64; num_ext];
    let mut values_y = vec![0.0_f64; num_ext];
    let mut errors = vec![0.0_f64; grid_len];

    for _ in 0..MAX_ITERS {
        let delta = solve_remez_interpolation(
            &ext,
            &grid_x,
            &grid_d,
            &grid_w,
            &mut nodes_x,
            &mut bary_w,
            &mut values_y,
        );

        let mut ext_cursor = 0_usize;
        let mut max_err = 0.0_f64;

        for i in 0..grid_len {
            let err = if ext_cursor < num_ext && i == ext[ext_cursor] {
                let sign = if ext_cursor.is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                ext_cursor += 1;
                sign * delta
            } else {
                let p_val = barycentric_eval(grid_x[i], &nodes_x, &bary_w, &values_y);
                grid_w[i] * (grid_d[i] - p_val)
            };

            errors[i] = err;
            let ae = err.abs();
            if ae > max_err {
                max_err = ae;
            }
        }

        let abs_delta = delta.abs();
        let spread = if max_err > 1e-15 {
            (max_err - abs_delta) / max_err
        } else {
            0.0
        };

        if spread < best_spread {
            best_spread = spread;
            best_ext.clone_from(&ext);
        }

        if max_err <= 1e-13 || spread <= 1e-10 {
            break;
        }

        let next_ext = exchange_extrema(&errors, &band_ranges, &ext, num_ext);

        if next_ext == ext || next_ext == prev_ext {
            break;
        }

        prev_ext.clone_from(&ext);
        ext = next_ext;
    }

    // Recompute final barycentric interpolant on the converged/best extremal set.
    solve_remez_interpolation(
        &best_ext,
        &grid_x,
        &grid_d,
        &grid_w,
        &mut nodes_x,
        &mut bary_w,
        &mut values_y,
    );

    // Sample the converged zero-phase amplitude response and invert exactly via real IDFT.
    let mut amp = Vec::with_capacity(num_basis);
    let n_f64 = num_taps as f64;

    for m in 0..num_basis {
        let f_m = (m as f64) / n_f64;
        let x_m = Float::cos_pi(2.0 * f_m);
        let q_m = if is_even { Float::cos_pi(f_m) } else { 1.0 };
        amp.push(q_m * barycentric_eval(x_m, &nodes_x, &bary_w, &values_y));
    }

    let mut taps = vec![F::ZERO; num_taps];

    if is_even {
        let half = num_taps / 2;

        for n in 0..half {
            let mut sum = amp[0];
            let shift = (n as f64) + 0.5;

            for (m, &am) in amp.iter().enumerate().skip(1) {
                sum += 2.0 * am * Float::cos_pi(2.0 * (m as f64) * shift / n_f64);
            }

            let val = F::from_f64(sum / n_f64);
            taps[half - 1 - n] = val;
            taps[half + n] = val;
        }
    } else {
        let mid = num_taps / 2;

        for n in 0..=mid {
            let mut sum = amp[0];

            for (m, &am) in amp.iter().enumerate().skip(1) {
                sum += 2.0 * am * Float::cos_pi(2.0 * (m as f64) * (n as f64) / n_f64);
            }

            let val = F::from_f64(sum / n_f64);
            taps[mid - n] = val;
            taps[mid + n] = val;
        }
    }

    Ok(taps)
}

/// Compute overflow-free barycentric weights, analytic equiripple deviation `delta`,
/// and extremal target values `y_k = D_k - (-1)^k * delta / W_k`.
fn solve_remez_interpolation(
    ext: &[usize],
    grid_x: &[f64],
    grid_d: &[f64],
    grid_w: &[f64],
    nodes_x: &mut [f64],
    bary_w: &mut [f64],
    values_y: &mut [f64],
) -> f64 {
    let m = ext.len();

    for (k, &idx) in ext.iter().enumerate() {
        nodes_x[k] = grid_x[idx];
    }

    // Log-domain barycentric weights keep max(|b_k|) == 1.0 even for very long FIR filters.
    let mut log_abs = vec![0.0_f64; m];
    let mut max_log = f64::NEG_INFINITY;

    for k in 0..m {
        let xk = nodes_x[k];
        let mut acc = 0.0_f64;

        for (j, &xj) in nodes_x.iter().enumerate() {
            if j != k {
                acc -= Elementary::ln((xk - xj).abs().max(1e-300));
            }
        }

        log_abs[k] = acc;
        if acc > max_log {
            max_log = acc;
        }
    }

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for k in 0..m {
        let sign = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
        let mag = Elementary::exp(log_abs[k] - max_log);
        let bk = sign * mag;

        bary_w[k] = bk;

        let idx = ext[k];
        num += bk * grid_d[idx];
        den += mag / grid_w[idx];
    }

    let delta = num / den;

    for k in 0..m {
        let sign = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
        let idx = ext[k];
        values_y[k] = grid_d[idx] - sign * delta / grid_w[idx];
    }

    delta
}

#[inline]
fn barycentric_eval(x: f64, nodes_x: &[f64], bary_w: &[f64], values_y: &[f64]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for ((&xk, &bk), &yk) in nodes_x.iter().zip(bary_w.iter()).zip(values_y.iter()) {
        let diff = x - xk;

        if diff.abs() <= 1e-14 {
            return yk;
        }

        let term = bk / diff;
        num += term * yk;
        den += term;
    }

    num / den
}

/// Multi-extremum Remez exchange step returning exactly `num_ext` sorted grid indices.
fn exchange_extrema(
    errors: &[f64],
    band_ranges: &[(usize, usize)],
    current_ext: &[usize],
    num_ext: usize,
) -> Vec<usize> {
    let mut candidates = Vec::new();

    for &(start, end) in band_ranges {
        let len = end - start;
        if len == 0 {
            continue;
        }

        if len == 1 {
            if errors[start] != 0.0 {
                candidates.push(start);
            }
            continue;
        }

        let e0 = errors[start];
        let e1 = errors[start + 1];
        if (e0 > 0.0 && e0 >= e1) || (e0 < 0.0 && e0 <= e1) {
            candidates.push(start);
        }

        for i in (start + 1)..(end - 1) {
            let prev = errors[i - 1];
            let cur = errors[i];
            let next = errors[i + 1];

            let is_pos_peak = cur > 0.0 && cur >= prev && cur > next;
            let is_neg_trough = cur < 0.0 && cur <= prev && cur < next;

            if is_pos_peak || is_neg_trough {
                candidates.push(i);
            }
        }

        let e_last = errors[end - 1];
        let e_prev = errors[end - 2];
        if (e_last > 0.0 && e_last >= e_prev) || (e_last < 0.0 && e_last <= e_prev) {
            candidates.push(end - 1);
        }
    }

    // Enforce strict sign alternation, keeping the largest |E| within same-sign runs.
    let mut alt: Vec<usize> = Vec::with_capacity(candidates.len());

    for idx in candidates {
        if let Some(&last) = alt.last() {
            let same_sign = (errors[idx] > 0.0) == (errors[last] > 0.0);
            if !same_sign {
                alt.push(idx);
            } else if errors[idx].abs() > errors[last].abs() {
                let last_pos = alt.len() - 1;
                alt[last_pos] = idx;
            }
        } else {
            alt.push(idx);
        }
    }

    // Fallback: include general local slope-change extrema if strict sign peaks are too few.
    if alt.len() < num_ext {
        let mut general = Vec::new();

        for &(start, end) in band_ranges {
            let len = end - start;
            if len == 1 {
                general.push(start);
                continue;
            }

            general.push(start);

            for i in (start + 1)..(end - 1) {
                let prev = errors[i - 1];
                let cur = errors[i];
                let next = errors[i + 1];

                if (cur >= prev && cur > next) || (cur <= prev && cur < next) {
                    general.push(i);
                }
            }

            general.push(end - 1);
        }

        alt = general;
    }

    // Prune surplus alternating extrema while preserving strict alternation.
    while alt.len() > num_ext {
        let extra = alt.len() - num_ext;
        let first_err = errors[alt[0]].abs();
        let last_err = errors[alt[alt.len() - 1]].abs();

        if extra == 1 {
            if first_err <= last_err {
                alt.remove(0);
            } else {
                alt.pop();
            }
        } else {
            let mut best_pair_idx = 0;
            let mut best_pair_cost = f64::INFINITY;

            for j in 0..(alt.len() - 1) {
                let cost = errors[alt[j]].abs().max(errors[alt[j + 1]].abs());
                if cost < best_pair_cost {
                    best_pair_cost = cost;
                    best_pair_idx = j;
                }
            }

            let min_end = first_err.min(last_err);

            if min_end <= best_pair_cost {
                if first_err <= last_err {
                    alt.remove(0);
                } else {
                    alt.pop();
                }
            } else {
                alt.remove(best_pair_idx + 1);
                alt.remove(best_pair_idx);
            }
        }
    }

    // Final safeguard if degenerate inputs still leave fewer than `num_ext` points.
    if alt.len() < num_ext {
        let mut pool: Vec<usize> = (0..errors.len()).collect();
        pool.sort_by(|&a, &b| errors[b].abs().total_cmp(&errors[a].abs()));

        for &idx in current_ext {
            if alt.len() >= num_ext {
                break;
            }
            if !alt.contains(&idx) {
                alt.push(idx);
            }
        }

        for idx in pool {
            if alt.len() >= num_ext {
                break;
            }
            if !alt.contains(&idx) {
                alt.push(idx);
            }
        }

        alt.sort_unstable();
    }

    alt
}
