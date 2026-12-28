//! ESPRIT (Estimation of Signal Parameters via Rotational Invariance Techniques)
//! shift-invariance solver and complex Hessenberg QR eigenvalue extraction.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{PI, TAU};

use broomstick_complex::{Complex, Complex64};
use broomstick_core::{Elementary, Float};
use broomstick_sum::{Accumulator, Neumaier};

use crate::SpectralError;

use super::eigen::subspace_eigen_decomp;
use super::{complex_slice_to_f64, real_slice_to_complex_f64, validate_sample_rate};

/// Relative subdiagonal deflation tolerance for shifted complex QR iteration.
const QR_DEFLATION_TOL: f64 = 1e-14;

/// Angular margin around `0` and `pi` when separating positive-frequency poles
/// in real-signal [`esprit`].
const REAL_POLE_ANGLE_EPS: f64 = 1e-12;

/// Output of [`esprit`] and [`esprit_complex`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EspritReport<F> {
    /// Estimated tone frequencies in Hz, sorted ascending.
    pub freqs_hz: Vec<F>,

    /// Complex signal poles `mu_k = r_k * exp(i * 2 * pi * f_k / fs)` ordered to match `freqs_hz`.
    pub poles: Vec<Complex<F>>,

    /// Forward–backward covariance eigenvalues sorted in descending order
    /// `lambda_0 >= lambda_1 >= ... >= lambda_{M-1}`.
    pub eigenvalues: Vec<F>,
}

/// Estimate complex exponential frequencies directly via ESPRIT (Estimation of Signal
/// Parameters via Rotational Invariance Techniques).
///
/// Builds the forward–backward smoothed covariance matrix, extracts the `num_signals`-column
/// signal subspace `U_s`, solves the shift-invariance operator
/// `Phi = (U_{s,1}^H U_{s,1})^{-1} U_{s,1}^H U_{s,2}`, and computes all `num_signals`
/// complex poles `mu_k = r_k e^{i 2*pi*f_k/fs}` via Householder Hessenberg reduction and
/// Wilkinson-shifted implicit QR iteration. Returns frequencies in `[-fs / 2, fs / 2)`
/// sorted ascending alongside their matching complex poles.
///
/// ```rust
/// use furrier_core::Complex;
/// use furrier_spectral::subspace::esprit_complex;
///
/// let fs = 1000.0_f64;
/// let sig: Vec<Complex<f64>> = (0..128)
///     .map(|n| {
///         let t = (n as f64) / fs;
///         Complex::cis(core::f64::consts::TAU * (-120.0) * t)
///             + Complex::cis(core::f64::consts::TAU * 150.0 * t + 0.5)
///     })
///     .collect();
/// let rep = esprit_complex(&sig, 2, None, fs).unwrap();
/// assert!((rep.freqs_hz[0] - (-120.0)).abs() < 1e-6);
/// assert!((rep.freqs_hz[1] - 150.0).abs() < 1e-6);
/// ```
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `num_signals == 0`, `sample_rate_hz` is
/// non-positive or non-finite, `signal` contains non-finite values, `subspace_dim` /
/// `signal.len()` cannot support `num_signals`, or `U_{s,1}^H U_{s,1}` is numerically
/// rank-deficient.
pub fn esprit_complex<F: Float>(
    signal: &[Complex<F>],
    num_signals: usize,
    subspace_dim: Option<usize>,
    sample_rate_hz: F,
) -> Result<EspritReport<F>, SpectralError> {
    if num_signals == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "esprit_complex num_signals must be at least 1".into(),
        });
    }

    let fs = validate_sample_rate(sample_rate_hz, "esprit_complex")?;
    let sig_c64 = complex_slice_to_f64(signal, "esprit_complex")?;

    let (raw_poles, eigenvalues) = esprit_poles(&sig_c64, num_signals, subspace_dim)?;
    let half_fs = 0.5 * fs;

    let mut pairs: Vec<(f64, Complex64)> = raw_poles
        .into_iter()
        .map(|pole| {
            let mut freq = (pole.arg() / TAU) * fs;

            if freq >= half_fs {
                freq -= fs;
            } else if freq < -half_fs {
                freq += fs;
            }

            let freq = if freq == 0.0 { 0.0 } else { freq };

            (freq, pole)
        })
        .collect();

    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut freqs_hz = Vec::with_capacity(pairs.len());
    let mut poles = Vec::with_capacity(pairs.len());

    for (freq, pole) in pairs {
        freqs_hz.push(F::from_f64(freq));
        poles.push(Complex::new(F::from_f64(pole.re), F::from_f64(pole.im)));
    }

    Ok(EspritReport {
        freqs_hz,
        poles,
        eigenvalues: eigenvalues.into_iter().map(F::from_f64).collect(),
    })
}

/// Estimate real sinusoid frequencies directly via ESPRIT, resolving closely spaced tones
/// well below the Rayleigh `fs / N` FFT bin resolution limit.
///
/// Uses signal subspace rank `2 * num_tones` (matching conjugate exponential pairs
/// `e^{+i omega n}` and `e^{-i omega n}`), extracts the `num_tones` positive-frequency
/// poles with `arg(mu_k) in (0, pi)`, and returns `num_tones` frequencies in `(0, fs / 2)`
/// sorted ascending alongside their complex poles.
///
/// ```rust
/// use furrier_spectral::subspace::esprit;
///
/// // Two tones separated by 0.25 * fs / N (4x finer than one FFT bin).
/// let fs = 1000.0_f64;
/// let n = 128usize;
/// let df_fft = fs / (n as f64);
/// let f1 = 150.0;
/// let f2 = f1 + 0.25 * df_fft;
/// let sig: Vec<f64> = (0..n)
///     .map(|i| {
///         let t = (i as f64) / fs;
///         (core::f64::consts::TAU * f1 * t).cos()
///             + (core::f64::consts::TAU * f2 * t + 0.7).cos()
///     })
///     .collect();
/// let rep = esprit(&sig, 2, None, fs).unwrap();
/// assert!((rep.freqs_hz[0] - f1).abs() < 1e-6);
/// assert!((rep.freqs_hz[1] - f2).abs() < 1e-6);
/// ```
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `num_tones == 0`, `2 * num_tones`
/// overflows, `sample_rate_hz` is non-positive or non-finite, `signal` contains non-finite
/// values, `subspace_dim` / `signal.len()` cannot support rank `2 * num_tones`, or
/// `U_{s,1}^H U_{s,1}` is numerically rank-deficient.
pub fn esprit<F: Float>(
    signal: &[F],
    num_tones: usize,
    subspace_dim: Option<usize>,
    sample_rate_hz: F,
) -> Result<EspritReport<F>, SpectralError> {
    if num_tones == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "esprit num_tones must be at least 1".into(),
        });
    }

    let rank = num_tones
        .checked_mul(2)
        .ok_or_else(|| SpectralError::InvalidParameter {
            message: "esprit 2 * num_tones overflows usize".into(),
        })?;

    let fs = validate_sample_rate(sample_rate_hz, "esprit")?;
    let sig_c64 = real_slice_to_complex_f64(signal, "esprit")?;

    let (raw_poles, eigenvalues) = esprit_poles(&sig_c64, rank, subspace_dim)?;
    let selected = select_real_positive_poles(&raw_poles, num_tones, fs);

    let mut freqs_hz = Vec::with_capacity(selected.len());
    let mut poles = Vec::with_capacity(selected.len());

    for (freq, pole) in selected {
        freqs_hz.push(F::from_f64(freq));
        poles.push(Complex::new(F::from_f64(pole.re), F::from_f64(pole.im)));
    }

    Ok(EspritReport {
        freqs_hz,
        poles,
        eigenvalues: eigenvalues.into_iter().map(F::from_f64).collect(),
    })
}

/// Compute the `rank` complex ESPRIT poles and covariance eigenvalues.
fn esprit_poles(
    signal: &[Complex64],
    rank: usize,
    subspace_dim: Option<usize>,
) -> Result<(Vec<Complex64>, Vec<f64>), SpectralError> {
    let decomp = subspace_eigen_decomp(signal, rank, subspace_dim)?;
    let m = decomp.dim;
    let rows = m - 1;

    // Form G = U_{s,1}^H U_{s,1} and B = U_{s,1}^H U_{s,2} (`rank x rank`).
    let mut gram = vec![Complex64::ZERO; rank * rank];
    let mut cross = vec![Complex64::ZERO; rank * rank];

    for i in 0..rank {
        for j in 0..rank {
            let mut g_re = Accumulator::<f64, Neumaier>::new();
            let mut g_im = Accumulator::<f64, Neumaier>::new();
            let mut b_re = Accumulator::<f64, Neumaier>::new();
            let mut b_im = Accumulator::<f64, Neumaier>::new();

            for r in 0..rows {
                let u1_i = decomp.eigenvectors[r * m + i];
                let u1_j = decomp.eigenvectors[r * m + j];
                let u2_j = decomp.eigenvectors[(r + 1) * m + j];

                // conj(u1_i) * u1_j
                g_re.add_product(u1_i.re, u1_j.re);
                g_re.add_product(u1_i.im, u1_j.im);
                g_im.add_product(u1_i.re, u1_j.im);
                g_im.add_product(-u1_i.im, u1_j.re);

                // conj(u1_i) * u2_j
                b_re.add_product(u1_i.re, u2_j.re);
                b_re.add_product(u1_i.im, u2_j.im);
                b_im.add_product(u1_i.re, u2_j.im);
                b_im.add_product(-u1_i.im, u2_j.re);
            }

            gram[i * rank + j] = Complex64::new(g_re.total(), g_im.total());
            cross[i * rank + j] = Complex64::new(b_re.total(), b_im.total());
        }
    }

    let phi = solve_complex_linear_multi(&gram, &cross, rank)?;
    let poles = complex_qr_eigenvalues(&phi, rank);

    Ok((poles, decomp.eigenvalues))
}

/// Select `num_tones` positive-frequency `(freq_hz, pole)` pairs for real-signal [`esprit`].
fn select_real_positive_poles(
    raw_poles: &[Complex64],
    num_tones: usize,
    fs: f64,
) -> Vec<(f64, Complex64)> {
    let mut upper: Vec<(f64, Complex64)> = Vec::new();
    let mut near_real: Vec<(f64, Complex64)> = Vec::new();
    let mut lower: Vec<(f64, Complex64)> = Vec::new();

    for &pole in raw_poles {
        let omega = pole.arg();

        if omega > REAL_POLE_ANGLE_EPS && omega < PI - REAL_POLE_ANGLE_EPS {
            upper.push(((omega / TAU) * fs, pole));
        } else if omega < -REAL_POLE_ANGLE_EPS && omega > -(PI - REAL_POLE_ANGLE_EPS) {
            lower.push(((-omega / TAU) * fs, pole.conj()));
        } else {
            near_real.push(((omega.abs() / TAU) * fs, pole));
        }
    }

    if upper.len() > num_tones {
        upper.sort_by(|a, b| {
            let da = (a.1.norm() - 1.0).abs();
            let db = (b.1.norm() - 1.0).abs();
            da.total_cmp(&db)
        });
        upper.truncate(num_tones);
    } else if upper.len() < num_tones {
        near_real.sort_by(|a, b| {
            let da = (a.1.norm() - 1.0).abs();
            let db = (b.1.norm() - 1.0).abs();
            da.total_cmp(&db)
        });

        let need_real = num_tones - upper.len();
        upper.extend(near_real.into_iter().take(need_real));

        if upper.len() < num_tones {
            lower.sort_by(|a, b| {
                let da = (a.1.norm() - 1.0).abs();
                let db = (b.1.norm() - 1.0).abs();
                da.total_cmp(&db)
            });

            let need_lower = num_tones - upper.len();
            upper.extend(lower.into_iter().take(need_lower));
        }
    }

    upper.sort_by(|a, b| a.0.total_cmp(&b.0));
    upper
}

/// Solve `A X = B` for `p x p` complex matrices via partial-pivoted Gaussian elimination.
fn solve_complex_linear_multi(
    a: &[Complex64],
    b: &[Complex64],
    p: usize,
) -> Result<Vec<Complex64>, SpectralError> {
    let mut lu = a.to_vec();
    let mut rhs = b.to_vec();

    let mut max_norm_sq = 0.0_f64;

    for &entry in &lu {
        max_norm_sq = max_norm_sq.max(entry.norm_sqr());
    }

    if max_norm_sq <= f64::MIN_POSITIVE || !max_norm_sq.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "ESPRIT signal subspace matrix U_{s,1}^H U_{s,1} is singular".into(),
        });
    }

    let singular_tol = 1e-28 * max_norm_sq;

    for col in 0..p {
        let mut piv_row = col;
        let mut piv_norm_sq = lu[col * p + col].norm_sqr();

        for row in (col + 1)..p {
            let ns = lu[row * p + col].norm_sqr();

            if ns > piv_norm_sq {
                piv_norm_sq = ns;
                piv_row = row;
            }
        }

        if piv_norm_sq <= singular_tol || !piv_norm_sq.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "ESPRIT signal subspace matrix U_{s,1}^H U_{s,1} is rank-deficient".into(),
            });
        }

        if piv_row != col {
            for k in col..p {
                lu.swap(col * p + k, piv_row * p + k);
            }

            for k in 0..p {
                rhs.swap(col * p + k, piv_row * p + k);
            }
        }

        let pivot = lu[col * p + col];

        for row in (col + 1)..p {
            let factor = lu[row * p + col] / pivot;
            lu[row * p + col] = Complex64::ZERO;

            for k in (col + 1)..p {
                let val = lu[col * p + k];
                lu[row * p + k] -= factor * val;
            }

            for k in 0..p {
                let val = rhs[col * p + k];
                rhs[row * p + k] -= factor * val;
            }
        }
    }

    for row in (0..p).rev() {
        let pivot = lu[row * p + row];

        for col in 0..p {
            let mut sum = rhs[row * p + col];

            for k in (row + 1)..p {
                sum -= lu[row * p + k] * rhs[k * p + col];
            }

            rhs[row * p + col] = sum / pivot;
        }
    }

    Ok(rhs)
}

/// Reduce a `p x p` complex matrix in-place to upper Hessenberg form via unitary
/// Householder reflections `H <- P H P`.
fn hessenberg_reduce(h: &mut [Complex64], p: usize) {
    if p <= 2 {
        return;
    }

    let mut v = vec![Complex64::ZERO; p];

    for k in 0..(p - 2) {
        let len = p - 1 - k;
        let mut max_abs = 0.0_f64;

        for i in 0..len {
            let entry = h[(k + 1 + i) * p + k];
            max_abs = max_abs.max(entry.re.abs().max(entry.im.abs()));
        }

        if max_abs <= f64::MIN_POSITIVE {
            for i in (k + 2)..p {
                h[i * p + k] = Complex64::ZERO;
            }
            continue;
        }

        let mut sigma_sq = 0.0_f64;

        for i in 0..len {
            let scaled = h[(k + 1 + i) * p + k] / max_abs;
            v[i] = scaled;
            sigma_sq += scaled.norm_sqr();
        }

        let sigma = Elementary::sqrt(sigma_sq);
        let r0 = v[0].norm();

        let alpha_scaled = if r0 > 0.0 {
            -(v[0] * (sigma / r0))
        } else {
            Complex64::new(-sigma, 0.0)
        };

        v[0] -= alpha_scaled;

        let mut v_norm_sq = 0.0_f64;

        for vi in &v[..len] {
            v_norm_sq += vi.norm_sqr();
        }

        if v_norm_sq <= f64::MIN_POSITIVE {
            continue;
        }

        let beta = 2.0 / v_norm_sq;

        // Column `k` transforms analytically to `alpha * e_0`.
        h[(k + 1) * p + k] = alpha_scaled * max_abs;

        for i in (k + 2)..p {
            h[i * p + k] = Complex64::ZERO;
        }

        // Left-apply `P = I - beta v v^H` to columns `(k + 1)..p`.
        for j in (k + 1)..p {
            let mut dot = Complex64::ZERO;

            for i in 0..len {
                dot += v[i].conj() * h[(k + 1 + i) * p + j];
            }

            let s = dot * beta;

            for i in 0..len {
                h[(k + 1 + i) * p + j] -= v[i] * s;
            }
        }

        // Right-apply `P = I - beta v v^H` to rows `0..p`.
        for i in 0..p {
            let mut dot = Complex64::ZERO;

            for j in 0..len {
                dot += h[i * p + (k + 1 + j)] * v[j];
            }

            let s = dot * beta;

            for j in 0..len {
                h[i * p + (k + 1 + j)] -= s * v[j].conj();
            }
        }
    }
}

/// Complex unitary Givens rotation `(c, s)` with `c >= 0` and `c^2 + |s|^2 = 1`
/// satisfying `-conj(s) * a + c * b = 0`.
#[inline]
fn complex_givens(a: Complex64, b: Complex64) -> (f64, Complex64) {
    let nb = b.norm();

    if nb == 0.0 {
        return (1.0, Complex64::ZERO);
    }

    let na = a.norm();

    if na == 0.0 {
        return (0.0, b.conj() / nb);
    }

    let r = Float::hypot(na, nb);
    let c = na / r;
    let s = (a / na) * (b.conj() / r);

    (c, s)
}

/// Exact eigenvalues of a `2 x 2` complex matrix `[[a, b], [c, d]]`.
#[inline]
fn eig_2x2(a: Complex64, b: Complex64, c: Complex64, d: Complex64) -> (Complex64, Complex64) {
    if (b.re == 0.0 && b.im == 0.0) || (c.re == 0.0 && c.im == 0.0) {
        return (a, d);
    }

    let scale = a.norm().max(b.norm()).max(c.norm()).max(d.norm());

    if scale == 0.0 {
        return (Complex64::ZERO, Complex64::ZERO);
    }

    let (sa, sb, sc, sd, rescale) = if !(1e-100..=1e100).contains(&scale) {
        (a / scale, b / scale, c / scale, d / scale, scale)
    } else {
        (a, b, c, d, 1.0)
    };

    let mid = Complex64::new(f64::midpoint(sa.re, sd.re), f64::midpoint(sa.im, sd.im));
    let half_diff = Complex64::new(0.5 * (sa.re - sd.re), 0.5 * (sa.im - sd.im));
    let delta = (half_diff * half_diff + sb * sc).sqrt();

    let align = mid.re * delta.re + mid.im * delta.im;
    let s = if align >= 0.0 { delta } else { -delta };
    let lam1 = mid + s;
    let lam2_direct = mid - s;

    let det = sa * sd - sb * sc;
    let det_ref = (sa.norm() * sd.norm()).max(sb.norm() * sc.norm());

    let lam2 = if lam1.norm_sqr() > 0.0
        && lam2_direct.norm_sqr() < 0.25 * lam1.norm_sqr()
        && det.norm() >= 0.25 * det_ref
    {
        det / lam1
    } else {
        lam2_direct
    };

    (lam1 * rescale, lam2 * rescale)
}

/// Compute all `p` complex eigenvalues of a general `p x p` complex matrix via
/// Householder Hessenberg reduction and implicit Wilkinson-shifted QR iteration.
fn complex_qr_eigenvalues(matrix: &[Complex64], p: usize) -> Vec<Complex64> {
    if p == 0 {
        return Vec::new();
    }

    if p == 1 {
        return vec![matrix[0]];
    }

    if p == 2 {
        let (l1, l2) = eig_2x2(matrix[0], matrix[1], matrix[2], matrix[3]);
        return vec![l1, l2];
    }

    let mut h = matrix.to_vec();
    let mut h_norm = 0.0_f64;

    for &entry in &h {
        h_norm = h_norm.max(entry.norm());
    }

    if h_norm == 0.0 {
        return vec![Complex64::ZERO; p];
    }

    hessenberg_reduce(&mut h, p);

    let max_iters = 60usize.saturating_mul(p);
    let mut total_iters = 0usize;
    let mut since_deflation = 0usize;
    let mut hi = p - 1;
    let mut eigs = Vec::with_capacity(p);

    while eigs.len() < p {
        if hi == 0 {
            eigs.push(h[0]);
            break;
        }

        // Deflate negligible subdiagonal entries from bottom upward.
        let mut lo = 0usize;

        for l in (1..=hi).rev() {
            let diag_scale = h[(l - 1) * p + (l - 1)].norm() + h[l * p + l].norm();
            let threshold = QR_DEFLATION_TOL * if diag_scale > 0.0 { diag_scale } else { h_norm };

            if h[l * p + (l - 1)].norm() <= threshold {
                h[l * p + (l - 1)] = Complex64::ZERO;
                lo = l;
                break;
            }
        }

        if lo == hi {
            eigs.push(h[hi * p + hi]);
            hi -= 1;
            since_deflation = 0;
            continue;
        }

        if lo + 1 == hi {
            let (l1, l2) = eig_2x2(
                h[lo * p + lo],
                h[lo * p + hi],
                h[hi * p + lo],
                h[hi * p + hi],
            );
            eigs.push(l1);
            eigs.push(l2);
            since_deflation = 0;

            if lo == 0 {
                break;
            }

            hi = lo - 1;
            continue;
        }

        if total_iters >= max_iters {
            for k in 0..=hi {
                eigs.push(h[k * p + k]);
            }
            break;
        }

        total_iters += 1;
        since_deflation += 1;

        let sigma = if since_deflation.is_multiple_of(10) {
            // Exceptional shift to break cyclic/permutation symmetry.
            let sub = h[hi * p + (hi - 1)].norm() + h[(hi - 1) * p + (hi - 2)].norm();
            let shift_mag = if sub > 0.0 { sub } else { h_norm };
            let angle = ((since_deflation / 10) as f64) * 1.1 + 0.5;
            h[hi * p + hi] + Complex64::cis(angle) * shift_mag
        } else {
            // Wilkinson shift: eigenvalue of trailing 2 x 2 block closest to H[hi, hi].
            let a = h[(hi - 1) * p + (hi - 1)];
            let b = h[(hi - 1) * p + hi];
            let c = h[hi * p + (hi - 1)];
            let d = h[hi * p + hi];
            let (w1, w2) = eig_2x2(a, b, c, d);

            if (w1 - d).norm_sqr() <= (w2 - d).norm_sqr() {
                w1
            } else {
                w2
            }
        };

        // Implicit single-shift Francis QR bulge chase on active block `lo..=hi`.
        let (c0, s0) = complex_givens(h[lo * p + lo] - sigma, h[(lo + 1) * p + lo]);
        let s0_conj = s0.conj();

        for j in lo..=hi {
            let x = h[lo * p + j];
            let y = h[(lo + 1) * p + j];
            h[lo * p + j] = x * c0 + s0 * y;
            h[(lo + 1) * p + j] = y * c0 - s0_conj * x;
        }

        let row_end0 = (lo + 2).min(hi);

        for i in lo..=row_end0 {
            let x = h[i * p + lo];
            let y = h[i * p + lo + 1];
            h[i * p + lo] = x * c0 + y * s0_conj;
            h[i * p + lo + 1] = y * c0 - x * s0;
        }

        for k in (lo + 1)..hi {
            let (ck, sk) = complex_givens(h[k * p + (k - 1)], h[(k + 1) * p + (k - 1)]);
            let sk_conj = sk.conj();

            for j in (k - 1)..=hi {
                let x = h[k * p + j];
                let y = h[(k + 1) * p + j];
                h[k * p + j] = x * ck + sk * y;
                h[(k + 1) * p + j] = y * ck - sk_conj * x;
            }

            h[(k + 1) * p + (k - 1)] = Complex64::ZERO;

            let row_end = (k + 2).min(hi);

            for i in lo..=row_end {
                let x = h[i * p + k];
                let y = h[i * p + k + 1];
                h[i * p + k] = x * ck + y * sk_conj;
                h[i * p + k + 1] = y * ck - x * sk;
            }
        }
    }

    eigs
}
