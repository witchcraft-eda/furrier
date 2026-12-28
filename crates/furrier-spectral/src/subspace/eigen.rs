//! Forward–backward smoothed covariance estimation and exact Hermitian eigendecomposition
//! shared by MUSIC and ESPRIT subspace estimators.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex64;
use broomstick_core::{DoubleDouble, Elementary, Float};

use crate::SpectralError;

/// Maximum cap for the default covariance subspace dimension `M`.
const DEFAULT_MAX_SUBSPACE_DIM: usize = 48;

/// Subspace dimension threshold at or above which Hermitian Householder
/// tridiagonalization + Wilkinson-shifted symmetric tridiagonal QR replaces
/// cyclic complex Jacobi.
const HERMITIAN_TRIDIAG_THRESHOLD: usize = 12;

/// Maximum cyclic sweeps for small-`M` Hermitian Jacobi eigendecomposition.
const JACOBI_MAX_SWEEPS: usize = 100;

/// Relative off-diagonal convergence tolerance for Hermitian Jacobi rotations.
const JACOBI_TOL: f64 = 1e-14;

/// Relative subdiagonal deflation tolerance for real symmetric tridiagonal QR.
const SYM_QR_DEFLATION_TOL: f64 = 1e-15;

/// Forward–backward covariance eigendecomposition sorted by descending eigenvalue.
pub(super) struct SubspaceDecomp {
    pub(super) dim: usize,
    pub(super) eigenvalues: Vec<f64>,
    /// Row-major `dim x dim` unitary eigenvector matrix (columns ordered by descending eigenvalue).
    pub(super) eigenvectors: Vec<Complex64>,
}

/// Resolve and validate the covariance subspace dimension `M`.
fn resolve_subspace_dim(
    n: usize,
    rank: usize,
    subspace_dim: Option<usize>,
) -> Result<usize, SpectralError> {
    let min_snapshots = rank.div_ceil(2).max(2);
    let max_m = n.saturating_add(1).saturating_sub(min_snapshots);

    match subspace_dim {
        Some(m) => {
            if m <= rank {
                return Err(SpectralError::InvalidParameter {
                    message: format!(
                        "subspace_dim ({m}) must strictly exceed signal subspace rank ({rank})"
                    ),
                });
            }

            if m >= n {
                return Err(SpectralError::InvalidParameter {
                    message: format!(
                        "subspace_dim ({m}) must be strictly less than signal length ({n})"
                    ),
                });
            }

            let snapshots = n - m + 1;

            if snapshots.saturating_mul(2) < rank {
                return Err(SpectralError::InvalidParameter {
                    message: format!(
                        "insufficient snapshots ({snapshots}) for signal subspace rank ({rank})"
                    ),
                });
            }

            Ok(m)
        }
        None => {
            if max_m <= rank {
                return Err(SpectralError::InvalidParameter {
                    message: format!(
                        "signal length ({n}) is too short for signal subspace rank ({rank})"
                    ),
                });
            }

            let default_m = (n / 3)
                .min(DEFAULT_MAX_SUBSPACE_DIM)
                .max(rank + 2)
                .min(max_m);

            Ok(default_m)
        }
    }
}

/// Build the `m x m` forward–backward smoothed Hermitian covariance matrix
/// `R_fb = 0.5 * (R_f + J R_f^* J)` stored row-major in `O(m * n)` time using shift-invariance
/// along every diagonal with ~106-bit `DoubleDouble` compensated updates so extreme dynamic-range
/// spikes never suffer subtractive cancellation.
pub(super) fn forward_backward_covariance(signal: &[Complex64], m: usize) -> Vec<Complex64> {
    #[inline]
    fn dd_add_prod(acc: DoubleDouble, a: f64, b: f64) -> DoubleDouble {
        acc + DoubleDouble::new(a, 0.0) * DoubleDouble::new(b, 0.0)
    }

    let n = signal.len();
    let num_snapshots = n - m + 1;
    let inv_l = 1.0 / (num_snapshots as f64);

    let mut rf = vec![Complex64::ZERO; m * m];

    for lag in 0..m {
        // Compute top-of-diagonal entry `R_f[0, lag] = (1/L) sum_{t=0}^{L-1} x[t] * conj(x[t + lag])`.
        let mut re_sum = DoubleDouble::new(0.0, 0.0);
        let mut im_sum = DoubleDouble::new(0.0, 0.0);

        for t in 0..num_snapshots {
            let a = signal[t];
            let b = signal[t + lag];
            re_sum = dd_add_prod(re_sum, a.re, b.re);
            re_sum = dd_add_prod(re_sum, a.im, b.im);

            if lag != 0 {
                im_sum = dd_add_prod(im_sum, a.im, b.re);
                im_sum = dd_add_prod(im_sum, -a.re, b.im);
            }
        }

        let entry0 = if lag == 0 {
            Complex64::new(re_sum.rounded() * inv_l, 0.0)
        } else {
            Complex64::new(re_sum.rounded() * inv_l, im_sum.rounded() * inv_l)
        };
        rf[lag] = entry0;

        if lag != 0 {
            rf[lag * m] = entry0.conj();
        }

        // Shift down the diagonal `(i, i + lag)` in `O(1)` per entry:
        // `S(i) = S(i - 1) - x[i - 1] * conj(x[i - 1 + lag]) + x[i - 1 + L] * conj(x[i - 1 + L + lag])`.
        for i in 1..(m - lag) {
            let j = i + lag;
            let old_a = signal[i - 1];
            let old_b = signal[j - 1];
            let new_a = signal[i - 1 + num_snapshots];
            let new_b = signal[j - 1 + num_snapshots];

            re_sum = dd_add_prod(re_sum, -old_a.re, old_b.re);
            re_sum = dd_add_prod(re_sum, -old_a.im, old_b.im);
            re_sum = dd_add_prod(re_sum, new_a.re, new_b.re);
            re_sum = dd_add_prod(re_sum, new_a.im, new_b.im);

            if lag != 0 {
                im_sum = dd_add_prod(im_sum, -old_a.im, old_b.re);
                im_sum = dd_add_prod(im_sum, old_a.re, old_b.im);
                im_sum = dd_add_prod(im_sum, new_a.im, new_b.re);
                im_sum = dd_add_prod(im_sum, -new_a.re, new_b.im);
            }

            let entry = if lag == 0 {
                Complex64::new(re_sum.rounded() * inv_l, 0.0)
            } else {
                Complex64::new(re_sum.rounded() * inv_l, im_sum.rounded() * inv_l)
            };

            rf[i * m + j] = entry;

            if lag != 0 {
                rf[j * m + i] = entry.conj();
            }
        }
    }

    let mut r_fb = vec![Complex64::ZERO; m * m];

    for i in 0..m {
        let rev_i = m - 1 - i;

        for j in i..m {
            let rev_j = m - 1 - j;
            let fwd = rf[i * m + j];
            let bwd = rf[rev_i * m + rev_j].conj();

            let avg = if i == j {
                Complex64::new(f64::midpoint(fwd.re, bwd.re), 0.0)
            } else {
                Complex64::new(f64::midpoint(fwd.re, bwd.re), f64::midpoint(fwd.im, bwd.im))
            };

            r_fb[i * m + j] = avg;

            if i != j {
                r_fb[j * m + i] = avg.conj();
            }
        }
    }

    r_fb
}

/// Compute the forward–backward covariance matrix and its descending eigendecomposition.
pub(super) fn subspace_eigen_decomp(
    signal: &[Complex64],
    rank: usize,
    subspace_dim: Option<usize>,
) -> Result<SubspaceDecomp, SpectralError> {
    let dim = resolve_subspace_dim(signal.len(), rank, subspace_dim)?;
    let cov = forward_backward_covariance(signal, dim);
    let (mut eigenvalues, eigenvectors) = hermitian_eigen(&cov, dim);

    for ev in &mut eigenvalues {
        *ev = ev.max(0.0);
    }

    Ok(SubspaceDecomp {
        dim,
        eigenvalues,
        eigenvectors,
    })
}

/// Exact Hermitian eigendecomposition `A = U Lambda U^H` with descending eigenvalues.
///
/// Uses Hermitian Householder tridiagonalization + Wilkinson-shifted symmetric tridiagonal QR
/// for `m >= 12` (`O(m^3)` with low constant) and cyclic complex Jacobi for `m < 12`.
fn hermitian_eigen(matrix: &[Complex64], m: usize) -> (Vec<f64>, Vec<Complex64>) {
    if m >= HERMITIAN_TRIDIAG_THRESHOLD {
        householder_tridiag_qr_hermitian_eigen(matrix, m)
    } else {
        jacobi_hermitian_eigen(matrix, m)
    }
}

/// Exact Hermitian eigendecomposition `A = U Lambda U^H` via Hermitian Householder
/// tridiagonalization, diagonal phase realification, and implicit Wilkinson-shifted
/// symmetric tridiagonal QR iteration.
pub(super) fn householder_tridiag_qr_hermitian_eigen(
    matrix: &[Complex64],
    m: usize,
) -> (Vec<f64>, Vec<Complex64>) {
    if m == 0 {
        return (Vec::new(), Vec::new());
    }

    if m == 1 {
        return (vec![matrix[0].re], vec![Complex64::ONE]);
    }

    let mut scale = 0.0_f64;

    for &entry in matrix {
        scale = scale.max(entry.norm());
    }

    if scale == 0.0 {
        let mut eye = vec![Complex64::ZERO; m * m];

        for i in 0..m {
            eye[i * m + i] = Complex64::ONE;
        }

        return (vec![0.0_f64; m], eye);
    }

    // Step 1: Hermitian Householder tridiagonalization (`Q^H A Q = T_complex`).
    let mut a = matrix.to_vec();
    let mut v_store = vec![Complex64::ZERO; m * m];
    let mut betas = vec![0.0_f64; m];
    let mut subdiag = vec![Complex64::ZERO; m - 1];
    let mut p_vec = vec![Complex64::ZERO; m];
    let mut w_vec = vec![Complex64::ZERO; m];

    for k in 0..(m - 2) {
        let len = m - 1 - k;
        let mut max_abs = 0.0_f64;

        for i in 0..len {
            let entry = a[(k + 1 + i) * m + k];
            max_abs = max_abs.max(entry.re.abs().max(entry.im.abs()));
        }

        if max_abs <= f64::MIN_POSITIVE {
            subdiag[k] = Complex64::ZERO;
            betas[k] = 0.0;
            continue;
        }

        let v_base = k * m;
        let mut sigma_sq = 0.0_f64;

        for i in 0..len {
            let scaled = a[(k + 1 + i) * m + k] / max_abs;
            v_store[v_base + i] = scaled;
            sigma_sq += scaled.norm_sqr();
        }

        let sigma = Elementary::sqrt(sigma_sq);
        let v0 = v_store[v_base];
        let r0 = v0.norm();

        let alpha_scaled = if r0 > 0.0 {
            -(v0 * (sigma / r0))
        } else {
            Complex64::new(-sigma, 0.0)
        };

        subdiag[k] = alpha_scaled * max_abs;
        v_store[v_base] = v0 - alpha_scaled;

        let mut v_norm_sq = 0.0_f64;

        for vi in &v_store[v_base..v_base + len] {
            v_norm_sq += vi.norm_sqr();
        }

        if v_norm_sq <= f64::MIN_POSITIVE {
            betas[k] = 0.0;
            continue;
        }

        let beta = 2.0 / v_norm_sq;
        betas[k] = beta;

        let v = &v_store[v_base..v_base + len];

        // Compute `p = beta * A_sub * v`.
        for (i, p_slot) in p_vec.iter_mut().enumerate().take(len) {
            let row_off = (k + 1 + i) * m + (k + 1);
            let mut sum_re = 0.0_f64;
            let mut sum_im = 0.0_f64;

            for (&aij, &vj) in a[row_off..row_off + len].iter().zip(v.iter()) {
                sum_re += aij.re * vj.re - aij.im * vj.im;
                sum_im += aij.re * vj.im + aij.im * vj.re;
            }

            *p_slot = Complex64::new(sum_re * beta, sum_im * beta);
        }

        // `mu = 0.5 * beta * Re(v^H p)` (exact real since `A_sub` is Hermitian).
        let mut v_dot_p = 0.0_f64;

        for (&vi, &pi) in v.iter().zip(p_vec[..len].iter()) {
            v_dot_p += vi.re * pi.re + vi.im * pi.im;
        }

        let mu = 0.5 * beta * v_dot_p;

        for ((w_slot, &pi), &vi) in w_vec[..len]
            .iter_mut()
            .zip(p_vec[..len].iter())
            .zip(v.iter())
        {
            *w_slot = pi - vi * mu;
        }

        // Symmetric Hermitian rank-2 update `A_sub <- A_sub - v w^H - w v^H`.
        for i in 0..len {
            let row = k + 1 + i;
            let vi = v[i];
            let wi = w_vec[i];
            let diag_delta = 2.0 * (vi.re * wi.re + vi.im * wi.im);
            a[row * m + row] = Complex64::new(a[row * m + row].re - diag_delta, 0.0);

            for j in (i + 1)..len {
                let col = k + 1 + j;
                let vj = v[j];
                let wj = w_vec[j];

                let delta_re = (vi.re * wj.re + vi.im * wj.im) + (wi.re * vj.re + wi.im * vj.im);
                let delta_im = (vi.im * wj.re - vi.re * wj.im) + (wi.im * vj.re - wi.re * vj.im);
                let prev = a[row * m + col];
                let updated = Complex64::new(prev.re - delta_re, prev.im - delta_im);

                a[row * m + col] = updated;
                a[col * m + row] = updated.conj();
            }
        }
    }

    subdiag[m - 2] = a[(m - 1) * m + (m - 2)];

    let mut d: Vec<f64> = (0..m).map(|i| a[i * m + i].re).collect();

    // Step 2: Accumulate `Q = H_0 ... H_{m-3}` column-major (`q_cols[col * m + row]`)
    // so both Householder applications and Givens rotations operate on contiguous slices.
    let mut q_cols = vec![Complex64::ZERO; m * m];

    for i in 0..m {
        q_cols[i * m + i] = Complex64::ONE;
    }

    for k in (0..(m - 2)).rev() {
        let beta = betas[k];

        if beta == 0.0 {
            continue;
        }

        let len = m - 1 - k;
        let v = &v_store[k * m..k * m + len];

        for col in (k + 1)..m {
            let col_slice = &mut q_cols[col * m + (k + 1)..col * m + m];
            let mut dot_re = 0.0_f64;
            let mut dot_im = 0.0_f64;

            for (&vi, &qi) in v.iter().zip(col_slice.iter()) {
                dot_re += vi.re * qi.re + vi.im * qi.im;
                dot_im += vi.re * qi.im - vi.im * qi.re;
            }

            let s = Complex64::new(dot_re * beta, dot_im * beta);

            for (qi, &vi) in col_slice.iter_mut().zip(v.iter()) {
                *qi -= vi * s;
            }
        }
    }

    // Apply unitary diagonal phase scaling `D` so `(Q D)^H A (Q D) = T_real` has
    // real nonnegative subdiagonal `e[k] = |subdiag[k]|`.
    let mut e = vec![0.0_f64; m - 1];
    let mut phase = Complex64::ONE;

    for k in 0..(m - 1) {
        let mag = subdiag[k].norm();
        e[k] = mag;

        if mag > 0.0 {
            phase *= subdiag[k] / mag;
            let pn = phase.norm();

            if pn > 0.0 {
                phase /= pn;
            }
        }

        for z in &mut q_cols[(k + 1) * m..(k + 2) * m] {
            *z *= phase;
        }
    }

    // Step 3: Implicit Wilkinson-shifted symmetric tridiagonal QR iteration.
    let mut norm_scale = 0.0_f64;

    for &di in &d {
        norm_scale = norm_scale.max(di.abs());
    }

    for &ei in &e {
        norm_scale = norm_scale.max(ei.abs());
    }

    let max_iters = 60usize.saturating_mul(m);
    let mut total_iters = 0usize;
    let mut since_deflation = 0usize;
    let mut hi = m - 1;

    while hi > 0 {
        let mut lo = 0usize;

        for l in (1..=hi).rev() {
            let pair_scale = d[l - 1].abs() + d[l].abs();
            let threshold = SYM_QR_DEFLATION_TOL
                * if pair_scale > 0.0 {
                    pair_scale
                } else {
                    norm_scale
                };

            if e[l - 1].abs() <= threshold {
                e[l - 1] = 0.0;
                lo = l;
                break;
            }
        }

        if lo == hi {
            hi -= 1;
            since_deflation = 0;
            continue;
        }

        if total_iters >= max_iters {
            break;
        }

        total_iters += 1;
        since_deflation += 1;

        let mu = if since_deflation.is_multiple_of(10) {
            let step = e[hi - 1].abs() * 0.75 + norm_scale * 1e-12;

            if (since_deflation / 10).is_multiple_of(2) {
                d[hi] + step
            } else {
                d[hi] - step
            }
        } else {
            let delta = 0.5 * (d[hi - 1] - d[hi]);
            let ek = e[hi - 1];
            let r = Float::hypot(delta, ek);
            let denom = if delta >= 0.0 { delta + r } else { delta - r };

            if denom.abs() > 0.0 {
                d[hi] - (ek * ek) / denom
            } else {
                d[hi] - ek.abs()
            }
        };

        let mut x = d[lo] - mu;
        let mut z = e[lo];

        for k in lo..hi {
            let r = Float::hypot(x, z);
            let (c, s) = if r > 0.0 { (x / r, z / r) } else { (1.0, 0.0) };

            if k > lo {
                e[k - 1] = r;
            }

            let dk = d[k];
            let dk1 = d[k + 1];
            let ek = e[k];

            let t1 = c * dk + s * ek;
            let t2 = c * ek + s * dk1;
            let t3 = -s * dk + c * ek;
            let t4 = -s * ek + c * dk1;

            d[k] = t1 * c + t2 * s;
            e[k] = -t1 * s + t2 * c;
            d[k + 1] = -t3 * s + t4 * c;

            if k + 1 < hi {
                let ek1 = e[k + 1];
                x = e[k];
                z = s * ek1;
                e[k + 1] = c * ek1;
            }

            let (left, right) = q_cols.split_at_mut((k + 1) * m);
            let col_k = &mut left[k * m..(k + 1) * m];
            let col_k1 = &mut right[..m];

            for (uk, uk1) in col_k.iter_mut().zip(col_k1.iter_mut()) {
                let a_val = *uk;
                let b_val = *uk1;
                *uk = Complex64::new(c * a_val.re + s * b_val.re, c * a_val.im + s * b_val.im);
                *uk1 = Complex64::new(-s * a_val.re + c * b_val.re, -s * a_val.im + c * b_val.im);
            }
        }
    }

    // Step 4: Sort descending by eigenvalue and materialize row-major eigenvectors.
    let mut order: Vec<(f64, usize)> = d.into_iter().enumerate().map(|(i, ev)| (ev, i)).collect();
    order.sort_by(|a, b| b.0.total_cmp(&a.0));

    let eigenvalues: Vec<f64> = order.iter().map(|&(ev, _)| ev).collect();
    let mut sorted_u = vec![Complex64::ZERO; m * m];

    for (new_col, &(_, old_col)) in order.iter().enumerate() {
        let src_col = &q_cols[old_col * m..(old_col + 1) * m];

        for (row, &val) in src_col.iter().enumerate() {
            sorted_u[row * m + new_col] = val;
        }
    }

    (eigenvalues, sorted_u)
}

/// Exact Hermitian eigendecomposition `A = U Lambda U^H` via cyclic complex Jacobi rotations.
///
/// Returns `(eigenvalues, eigenvectors)` with eigenvalues sorted descending
/// (`lambda_0 >= ... >= lambda_{m-1}`) and orthonormal eigenvector columns stored row-major.
pub(super) fn jacobi_hermitian_eigen(matrix: &[Complex64], m: usize) -> (Vec<f64>, Vec<Complex64>) {
    let mut a = matrix.to_vec();
    let mut u = vec![Complex64::ZERO; m * m];

    for i in 0..m {
        u[i * m + i] = Complex64::ONE;
    }

    let mut scale = 0.0_f64;

    for &entry in &a {
        scale = scale.max(entry.norm());
    }

    if scale == 0.0 {
        return (vec![0.0_f64; m], u);
    }

    let tol = JACOBI_TOL * scale;
    let skip_tol = 0.1 * tol;

    for _sweep in 0..JACOBI_MAX_SWEEPS {
        let mut max_off = 0.0_f64;

        for p in 0..m {
            for q in (p + 1)..m {
                let r = a[p * m + q].norm();

                if r > max_off {
                    max_off = r;
                }
            }
        }

        if max_off <= tol {
            break;
        }

        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];
                let r = apq.norm();

                if r <= skip_tol {
                    continue;
                }

                let a_pp = a[p * m + p].re;
                let a_qq = a[q * m + q].re;
                let w = apq / r;

                let tau = (a_qq - a_pp) / (2.0 * r);
                let denom = tau.abs() + Float::hypot(1.0, tau);
                let t = if tau >= 0.0 {
                    1.0 / denom
                } else {
                    -1.0 / denom
                };

                let c = 1.0 / Float::hypot(1.0, t);
                let s = t * c;
                let sw = w * s;
                let sw_conj = sw.conj();

                for k in 0..m {
                    if k == p || k == q {
                        continue;
                    }

                    let akp = a[k * m + p];
                    let akq = a[k * m + q];

                    let new_akp = akp * c - akq * sw_conj;
                    let new_akq = akp * sw + akq * c;

                    a[k * m + p] = new_akp;
                    a[p * m + k] = new_akp.conj();
                    a[k * m + q] = new_akq;
                    a[q * m + k] = new_akq.conj();
                }

                a[p * m + p] = Complex64::new(a_pp - t * r, 0.0);
                a[q * m + q] = Complex64::new(a_qq + t * r, 0.0);
                a[p * m + q] = Complex64::ZERO;
                a[q * m + p] = Complex64::ZERO;

                for k in 0..m {
                    let ukp = u[k * m + p];
                    let ukq = u[k * m + q];

                    u[k * m + p] = ukp * c - ukq * sw_conj;
                    u[k * m + q] = ukp * sw + ukq * c;
                }
            }
        }
    }

    let mut order: Vec<(f64, usize)> = (0..m).map(|i| (a[i * m + i].re, i)).collect();
    order.sort_by(|x, y| y.0.total_cmp(&x.0));

    let eigenvalues: Vec<f64> = order.iter().map(|&(ev, _)| ev).collect();
    let mut sorted_u = vec![Complex64::ZERO; m * m];

    for (new_col, &(_, old_col)) in order.iter().enumerate() {
        for row in 0..m {
            sorted_u[row * m + new_col] = u[row * m + old_col];
        }
    }

    (eigenvalues, sorted_u)
}
