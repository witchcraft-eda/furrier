//! High-precision APFT basis evaluation, Householder QR pseudoinverse, and singular-value extrema.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use broomstick_core::{DoubleDouble, Elementary, Float};

use crate::SpectralError;

use super::SQRT_2;

/// Deterministic SplitMix64 uniform pseudo-random number in `(0, 1)`.
#[inline]
pub(super) fn splitmix64_unit(state: &mut u64) -> f64 {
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
pub(super) fn exact_phase_cos_sin(freq_hz: f64, time_s: f64) -> (f64, f64) {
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

/// Evaluate one normalized APFT basis row `v(t) ∈ R^M` (`M = 2*H - 1`) at time `t`.
pub(super) fn eval_basis_row(freqs_hz: &[f64], t: f64, row_out: &mut [f64]) {
    let h = freqs_hz.len();
    debug_assert_eq!(row_out.len(), 2 * h - 1);

    row_out[0] = 1.0;

    for m in 1..h {
        let (c, s) = exact_phase_cos_sin(freqs_hz[m], t);
        row_out[2 * m - 1] = SQRT_2 * c;
        row_out[2 * m] = -SQRT_2 * s;
    }
}

/// Thin Householder QR factorization of `gamma` (`n_rows x n_cols`, row-major, `n_rows >= n_cols`)
/// producing the explicit pseudoinverse `pinv = R^{-1} Q^T` (`n_cols x n_rows`, row-major) and
/// upper-triangular `R` (`n_cols x n_cols`, row-major).
pub(super) fn householder_qr_pinv(
    gamma: &[f64],
    n_rows: usize,
    n_cols: usize,
) -> Result<(Vec<f64>, Vec<f64>), SpectralError> {
    let mut a = gamma.to_vec();
    let mut betas = vec![0.0_f64; n_cols];
    let mut vs = vec![0.0_f64; n_cols * n_rows];
    let mut dots = vec![0.0_f64; n_cols];

    // Householder reduction `A -> R` using row-major unit-stride trailing-matrix updates.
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

        // Apply reflector `I - beta * v * v^T` to trailing columns `j+1 .. n_cols`
        // with unit-stride row-major access (`dots = v^T * A[j.., j+1..]`).
        let trail = n_cols - (j + 1);
        if trail > 0 {
            let d = &mut dots[..trail];
            d.fill(0.0);

            for i in j..n_rows {
                let vi = v_col[i];
                let row = &a[i * n_cols + (j + 1)..(i + 1) * n_cols];

                for (acc, &val) in d.iter_mut().zip(row.iter()) {
                    *acc += vi * val;
                }
            }

            for acc in d.iter_mut() {
                *acc *= beta;
            }

            for i in j..n_rows {
                let vi = v_col[i];
                let row = &mut a[i * n_cols + (j + 1)..(i + 1) * n_cols];

                for (val, &scaled) in row.iter_mut().zip(d.iter()) {
                    *val -= vi * scaled;
                }
            }
        }
    }

    // Extract upper-triangular `R` (`n_cols x n_cols`).
    let mut r_mat = vec![0.0_f64; n_cols * n_cols];
    for i in 0..n_cols {
        r_mat[i * n_cols + i..(i + 1) * n_cols]
            .copy_from_slice(&a[i * n_cols + i..(i + 1) * n_cols]);
    }

    // Form `Q^T = [I_{n_cols}, 0] H_{n_cols-1} ... H_0` via backward unit-stride right updates:
    // at step `j`, rows `0..j` have zero overlap with `v_j[j..n_rows]`, so only rows `j..n_cols`
    // touch contiguous tail slices `qt[r * n_rows + j .. (r + 1) * n_rows]`.
    let mut qt = vec![0.0_f64; n_cols * n_rows];
    for r in 0..n_cols {
        qt[r * n_rows + r] = 1.0;
    }

    for j in (0..n_cols).rev() {
        let beta = betas[j];
        let v_tail = &vs[j * n_rows + j..(j + 1) * n_rows];

        for r in j..n_cols {
            let row_tail = &mut qt[r * n_rows + j..(r + 1) * n_rows];
            let mut dot = 0.0_f64;

            for (&q_val, &v_val) in row_tail.iter().zip(v_tail.iter()) {
                dot += q_val * v_val;
            }

            let scale = beta * dot;
            for (q_val, &v_val) in row_tail.iter_mut().zip(v_tail.iter()) {
                *q_val -= scale * v_val;
            }
        }
    }

    // Solve `R * pinv = Q^T` in place via unit-stride row-major back-substitution.
    for i in (0..n_cols).rev() {
        let diag = r_mat[i * n_cols + i];
        if diag.abs() <= 1e-14 {
            return Err(SpectralError::InvalidParameter {
                message: "APFT R factor has near-zero diagonal".into(),
            });
        }

        let (top, bottom) = qt.split_at_mut((i + 1) * n_rows);
        let row_i = &mut top[i * n_rows..(i + 1) * n_rows];

        for k in (i + 1)..n_cols {
            let rik = r_mat[i * n_cols + k];
            let row_k = &bottom[(k - (i + 1)) * n_rows..(k - i) * n_rows];

            for (dst, &src) in row_i.iter_mut().zip(row_k.iter()) {
                *dst -= rik * src;
            }
        }

        let inv_diag = 1.0 / diag;
        for dst in row_i.iter_mut() {
            *dst *= inv_diag;
        }
    }

    Ok((qt, r_mat))
}

/// Compute `(sigma_max, sigma_min)` of an upper-triangular `m x m` matrix `R` via power iteration
/// on `R^T R` and inverse iteration via exact triangular solves on `R` and `R^T`.
pub(super) fn triangular_singular_extrema(r_mat: &[f64], m: usize) -> (f64, f64) {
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
    let mut prev_sigma = 0.0_f64;

    // Power iteration on R^T R for sigma_max with relative-change convergence early exit.
    for iter in 0..48 {
        // w = R * v
        for i in 0..m {
            let mut acc = 0.0_f64;
            for j in i..m {
                acc += r_mat[i * m + j] * v[j];
            }
            w[i] = acc;
        }

        sigma_max = Elementary::sqrt(w.iter().map(|&x| x * x).sum::<f64>());

        if iter >= 2 && (sigma_max - prev_sigma).abs() <= 1e-12 * sigma_max.max(1e-30) {
            break;
        }

        prev_sigma = sigma_max;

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
    let mut prev_inv_sigma = 0.0_f64;

    for iter in 0..48 {
        // Forward solve R^T * w = v
        for i in 0..m {
            let mut acc = v[i];
            for k in 0..i {
                acc -= r_mat[k * m + i] * w[k];
            }
            w[i] = acc / r_mat[i * m + i];
        }

        inv_sigma_min = Elementary::sqrt(w.iter().map(|&x| x * x).sum::<f64>());

        if iter >= 2 && (inv_sigma_min - prev_inv_sigma).abs() <= 1e-12 * inv_sigma_min.max(1e-30) {
            break;
        }

        prev_inv_sigma = inv_sigma_min;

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn householder_qr_pinv_backward_qt_matches_identity_and_extrema() {
        let n_rows = 48usize;
        let n_cols = 15usize;
        let mut gamma = vec![0.0_f64; n_rows * n_cols];
        let mut seed = 0xA9F7_0042_u64;

        for r in 0..n_rows {
            let t = (r as f64) * 0.137;
            gamma[r * n_cols] = 1.0;

            for k in 1..=7 {
                let w = (k as f64) * 1.13 + 0.05 * splitmix64_unit(&mut seed);
                let (s, c) = (w * t).sin_cos();
                gamma[r * n_cols + 2 * k - 1] = c;
                gamma[r * n_cols + 2 * k] = s;
            }
        }

        let (pinv, r_mat) = householder_qr_pinv(&gamma, n_rows, n_cols).expect("qr pinv");
        let (sigma_max, sigma_min) = triangular_singular_extrema(&r_mat, n_cols);

        let mut max_id_err = 0.0_f64;

        for i in 0..n_cols {
            for j in 0..n_cols {
                let mut acc = 0.0_f64;
                for k in 0..n_rows {
                    acc += pinv[i * n_rows + k] * gamma[k * n_cols + j];
                }

                let expected = if i == j { 1.0 } else { 0.0 };
                max_id_err = max_id_err.max((acc - expected).abs());
            }
        }

        assert!(
            max_id_err < 1e-13,
            "pinv * gamma deviated from identity by {max_id_err:.3e}"
        );
        assert!(sigma_max >= sigma_min && sigma_min > 0.0);
        assert!((sigma_max / sigma_min).is_finite());
    }
}
