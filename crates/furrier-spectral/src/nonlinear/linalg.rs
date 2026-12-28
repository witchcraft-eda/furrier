//! Column-scaled complex Householder QR least-squares solver and NMSE metric.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;

use crate::SpectralError;

/// Solve `min_c || A c - b ||_2^2 + ridge_lambda * || D c ||_2^2` where `cols[j]` holds column `j`
/// of `A ∈ C^{m × p}` and `D` normalizes each column to unit Euclidean norm.
pub(crate) fn solve_complex_ls_qr(
    cols: &[Vec<Complex<f64>>],
    rhs: &[Complex<f64>],
    ridge_lambda: f64,
) -> Result<Vec<Complex<f64>>, SpectralError> {
    let p = cols.len();
    let m = rhs.len();

    if p == 0 || m == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "complex least-squares solve requires non-empty matrix and RHS".into(),
        });
    }

    for col in cols {
        if col.len() != m {
            return Err(SpectralError::LengthMismatch {
                expected: m,
                actual: col.len(),
            });
        }
    }

    let use_ridge = ridge_lambda > 0.0;
    let rows = if use_ridge { m + p } else { m };
    let sqrt_lambda = if use_ridge { ridge_lambda.sqrt() } else { 0.0 };

    // Copy and column-normalize A into column-major augmented storage.
    let mut a = vec![vec![Complex::new(0.0, 0.0); rows]; p];
    let mut col_scales = vec![1.0_f64; p];

    for j in 0..p {
        let norm_sq: f64 = cols[j].iter().map(|c| c.norm_sqr()).sum();
        let scale = norm_sq.sqrt();
        col_scales[j] = scale;

        if scale > 1e-30 {
            let inv = 1.0 / scale;

            for i in 0..m {
                let c = cols[j][i];
                a[j][i] = Complex::new(c.re * inv, c.im * inv);
            }
        }

        if use_ridge {
            a[j][m + j] = Complex::new(sqrt_lambda, 0.0);
        }
    }

    let mut b = vec![Complex::new(0.0, 0.0); rows];
    b[..m].copy_from_slice(rhs);

    let mut r_diag = vec![Complex::new(0.0, 0.0); p];
    let mut v = vec![Complex::new(0.0, 0.0); rows];

    for j in 0..p {
        if j >= rows {
            break;
        }

        let mut col_norm_sq = 0.0_f64;

        for entry in &a[j][j..rows] {
            col_norm_sq += entry.norm_sqr();
        }

        let col_norm = col_norm_sq.sqrt();

        if col_norm <= 1e-30 {
            r_diag[j] = Complex::new(0.0, 0.0);
            continue;
        }

        let x0 = a[j][j];
        let x0_abs = x0.norm_sqr().sqrt();
        let alpha = if x0_abs > 1e-30 {
            Complex::new(-col_norm * x0.re / x0_abs, -col_norm * x0.im / x0_abs)
        } else {
            Complex::new(-col_norm, 0.0)
        };

        v[j] = x0 - alpha;
        v[(j + 1)..rows].copy_from_slice(&a[j][(j + 1)..rows]);

        let mut v_norm_sq = 0.0_f64;

        for vi in &v[j..rows] {
            v_norm_sq += vi.norm_sqr();
        }

        if v_norm_sq <= 1e-30 {
            r_diag[j] = alpha;
            continue;
        }

        let beta = 2.0 / v_norm_sq;
        r_diag[j] = alpha;

        // Apply reflection to trailing columns j+1..p.
        for col in a.iter_mut().take(p).skip(j + 1) {
            let mut dot = Complex::new(0.0, 0.0);

            for i in j..rows {
                dot += v[i].conj() * col[i];
            }

            let tau = Complex::new(dot.re * beta, dot.im * beta);

            for i in j..rows {
                col[i] -= tau * v[i];
            }
        }

        // Apply reflection to RHS vector b.
        let mut b_dot = Complex::new(0.0, 0.0);

        for i in j..rows {
            b_dot += v[i].conj() * b[i];
        }

        let b_tau = Complex::new(b_dot.re * beta, b_dot.im * beta);

        for i in j..rows {
            b[i] -= b_tau * v[i];
        }
    }

    let max_diag = r_diag
        .iter()
        .map(|d| d.norm_sqr().sqrt())
        .fold(0.0_f64, f64::max);
    let diag_tol = max_diag * 1e-14;

    let mut coeff_scaled = vec![Complex::new(0.0, 0.0); p];

    for j in (0..p).rev() {
        let diag = r_diag[j];
        let diag_mag_sq = diag.norm_sqr();

        if diag_mag_sq.sqrt() <= diag_tol {
            coeff_scaled[j] = Complex::new(0.0, 0.0);
            continue;
        }

        let mut sum = b[j];

        for k in (j + 1)..p {
            sum -= a[k][j] * coeff_scaled[k];
        }

        // Complex division sum / diag.
        coeff_scaled[j] = Complex::new(
            (sum.re * diag.re + sum.im * diag.im) / diag_mag_sq,
            (sum.im * diag.re - sum.re * diag.im) / diag_mag_sq,
        );
    }

    let mut coeffs = Vec::with_capacity(p);

    for j in 0..p {
        if col_scales[j] > 1e-30 {
            let inv = 1.0 / col_scales[j];
            coeffs.push(Complex::new(
                coeff_scaled[j].re * inv,
                coeff_scaled[j].im * inv,
            ));
        } else {
            coeffs.push(Complex::new(0.0, 0.0));
        }
    }

    Ok(coeffs)
}

/// Compute Normalized Mean-Square Error (`NMSE`) in dB between `predicted` and `reference`
/// complex baseband envelopes: $10 \log_{10}(\|y - \hat{y}\|_2^2 / \|y\|_2^2)$.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if slices differ in length, or
/// [`SpectralError::InvalidParameter`] if slices are empty, contain non-finite samples, or
/// `reference` has zero power.
pub fn nmse_db<F: Float>(
    predicted: &[Complex<F>],
    reference: &[Complex<F>],
) -> Result<f64, SpectralError> {
    if predicted.len() != reference.len() {
        return Err(SpectralError::LengthMismatch {
            expected: reference.len(),
            actual: predicted.len(),
        });
    }

    if predicted.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "nmse_db requires non-empty slices".into(),
        });
    }

    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for (&p, &r) in predicted.iter().zip(reference.iter()) {
        let pr = p.re.to_f64();
        let pi = p.im.to_f64();
        let rr = r.re.to_f64();
        let ri = r.im.to_f64();

        if !pr.is_finite() || !pi.is_finite() || !rr.is_finite() || !ri.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "nmse_db inputs must be finite".into(),
            });
        }

        let dr = pr - rr;
        let di = pi - ri;
        err_sq += dr * dr + di * di;
        ref_sq += rr * rr + ri * ri;
    }

    if ref_sq <= 1e-30 {
        return Err(SpectralError::InvalidParameter {
            message: "nmse_db reference waveform has zero power".into(),
        });
    }

    let ratio = (err_sq / ref_sq).max(1e-30);

    Ok(10.0 * ratio.log10())
}
