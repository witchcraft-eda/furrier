//! MUSIC (MUltiple SIgnal Classification) pseudospectrum evaluation and sub-grid
//! peak extraction with analytic Newton polishing.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use broomstick_complex::{Complex, Complex64};
use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};

use crate::SpectralError;

use super::eigen::{SubspaceDecomp, subspace_eigen_decomp};
use super::{
    complex_slice_to_f64, real_slice_to_complex_f64, validate_freqs, validate_sample_rate,
};

/// Number of analytic Newton polishing steps applied to each detected MUSIC peak.
const MUSIC_NEWTON_STEPS: usize = 3;

/// Floor on `||E_n^H a(f)||_2^2` preventing infinity/overflow (including in `f32`).
const MUSIC_DENOM_FLOOR: f64 = 1e-30;

/// Output of [`music_pseudospectrum`] and [`music_pseudospectrum_complex`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MusicReport<F> {
    /// Query frequencies in Hz matching the caller's `freqs_hz`.
    pub freqs: Vec<F>,

    /// MUSIC pseudospectrum `P_MUSIC(f) = 1 / ||E_n^H a(f)||_2^2` evaluated at `freqs`.
    pub pseudospectrum: Vec<F>,

    /// Detected peak frequencies in Hz (up to `num_signals` / `num_tones`), sorted ascending.
    pub peak_freqs: Vec<F>,

    /// Forward–backward covariance eigenvalues sorted in descending order
    /// `lambda_0 >= lambda_1 >= ... >= lambda_{M-1}`.
    pub eigenvalues: Vec<F>,
}

/// Compute the MUSIC (MUltiple SIgnal Classification) pseudospectrum for a complex I/Q signal.
///
/// Forms the forward–backward smoothed `M x M` covariance matrix (with `M` defaulting to
/// `min(N / 3, 48).max(num_signals + 2)`), separates the `num_signals`-dimensional signal
/// subspace from the `(M - num_signals)`-dimensional noise subspace `E_n` via Hermitian
/// Householder tridiagonalization + Wilkinson-shifted QR (falling back to cyclic complex Jacobi
/// for `M < 12`), precomputes the `M` Hermitian-Toeplitz diagonal sums of `I - E_s E_s^H`, and
/// evaluates `P_MUSIC(f) = 1 / ||E_n^H a(f)||_2^2` in `O(M)` Horner steps per frequency in
/// `freqs_hz`. Local maxima are refined parabolically and polished with analytic Newton steps on
/// the exact denominator derivative `D'(omega) = 0`, then returned sorted ascending in `peak_freqs`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `num_signals == 0`, `sample_rate_hz` is
/// non-positive or non-finite, `signal` or `freqs_hz` contains non-finite values, or
/// `subspace_dim` / `signal.len()` cannot support the requested signal subspace rank.
pub fn music_pseudospectrum_complex<F: Float>(
    signal: &[Complex<F>],
    num_signals: usize,
    subspace_dim: Option<usize>,
    freqs_hz: &[F],
    sample_rate_hz: F,
) -> Result<MusicReport<F>, SpectralError> {
    if num_signals == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "music_pseudospectrum_complex num_signals must be at least 1".into(),
        });
    }

    let fs = validate_sample_rate(sample_rate_hz, "music_pseudospectrum_complex")?;
    let sig_c64 = complex_slice_to_f64(signal, "music_pseudospectrum_complex")?;
    let freqs_f64 = validate_freqs(freqs_hz, "music_pseudospectrum_complex")?;

    let decomp = subspace_eigen_decomp(&sig_c64, num_signals, subspace_dim)?;
    let (pseudospectrum_f64, denom_f64, noise_poly) =
        evaluate_music_core(&decomp, num_signals, &freqs_f64, fs);

    let peak_freqs_f64 = extract_music_peaks(
        &freqs_f64,
        &pseudospectrum_f64,
        &denom_f64,
        &noise_poly,
        fs,
        num_signals,
        None,
    );

    Ok(MusicReport {
        freqs: freqs_hz.to_vec(),
        pseudospectrum: pseudospectrum_f64.into_iter().map(F::from_f64).collect(),
        peak_freqs: peak_freqs_f64.into_iter().map(F::from_f64).collect(),
        eigenvalues: decomp.eigenvalues.into_iter().map(F::from_f64).collect(),
    })
}

/// Compute the MUSIC (MUltiple SIgnal Classification) pseudospectrum for a real signal.
///
/// Each real sinusoid `cos(omega n + phi)` spans two complex exponential dimensions
/// (`e^{+i omega n}` and `e^{-i omega n}`), so the signal subspace rank is set internally
/// to `2 * num_tones`. Extracts up to `num_tones` positive-frequency local maxima in
/// `(0, fs / 2)` sorted ascending in `peak_freqs`.
///
/// ```rust
/// use furrier_spectral::subspace::music_pseudospectrum;
///
/// let fs = 1000.0_f64;
/// let sig: Vec<f64> = (0..128)
///     .map(|n| {
///         let t = (n as f64) / fs;
///         (core::f64::consts::TAU * 100.0 * t).cos()
///             + (core::f64::consts::TAU * 102.5 * t + 0.4).cos()
///     })
///     .collect();
/// let freqs: Vec<f64> = (1..200).map(|k| 80.0 + (k as f64) * 0.25).collect();
/// let rep = music_pseudospectrum(&sig, 2, None, &freqs, fs).unwrap();
/// assert_eq!(rep.peak_freqs.len(), 2);
/// assert!((rep.peak_freqs[0] - 100.0).abs() < 0.25);
/// assert!((rep.peak_freqs[1] - 102.5).abs() < 0.25);
/// ```
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `num_tones == 0`, `2 * num_tones`
/// overflows, `sample_rate_hz` is non-positive or non-finite, `signal` or `freqs_hz`
/// contains non-finite values, or `subspace_dim` / `signal.len()` cannot support rank
/// `2 * num_tones`.
pub fn music_pseudospectrum<F: Float>(
    signal: &[F],
    num_tones: usize,
    subspace_dim: Option<usize>,
    freqs_hz: &[F],
    sample_rate_hz: F,
) -> Result<MusicReport<F>, SpectralError> {
    if num_tones == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "music_pseudospectrum num_tones must be at least 1".into(),
        });
    }

    let rank = num_tones
        .checked_mul(2)
        .ok_or_else(|| SpectralError::InvalidParameter {
            message: "music_pseudospectrum 2 * num_tones overflows usize".into(),
        })?;

    let fs = validate_sample_rate(sample_rate_hz, "music_pseudospectrum")?;
    let sig_c64 = real_slice_to_complex_f64(signal, "music_pseudospectrum")?;
    let freqs_f64 = validate_freqs(freqs_hz, "music_pseudospectrum")?;

    let decomp = subspace_eigen_decomp(&sig_c64, rank, subspace_dim)?;
    let (pseudospectrum_f64, denom_f64, noise_poly) =
        evaluate_music_core(&decomp, rank, &freqs_f64, fs);

    let peak_freqs_f64 = extract_music_peaks(
        &freqs_f64,
        &pseudospectrum_f64,
        &denom_f64,
        &noise_poly,
        fs,
        num_tones,
        Some(0.5 * fs),
    );

    Ok(MusicReport {
        freqs: freqs_hz.to_vec(),
        pseudospectrum: pseudospectrum_f64.into_iter().map(F::from_f64).collect(),
        peak_freqs: peak_freqs_f64.into_iter().map(F::from_f64).collect(),
        eigenvalues: decomp.eigenvalues.into_iter().map(F::from_f64).collect(),
    })
}

/// Precomputed Hermitian-Toeplitz diagonal sums `c_d` of the noise-subspace projector
/// `P_n = E_n E_n^H = I - E_s E_s^H`, enabling `O(M)` Horner evaluation of the MUSIC
/// denominator `D(omega) = a(omega)^H P_n a(omega) = c_0 + 2 Re(sum_{d=1}^{M-1} c_d e^{i d omega})`
/// and its exact angular derivatives `D'(omega)` and `D''(omega)`.
pub(super) struct MusicNoisePoly {
    c0: f64,
    /// Diagonal sums `c[d] = sum_{p=0}^{M-1-d} P_n[p, p + d]` for `d in 0..M`.
    c: Vec<Complex64>,
}

impl MusicNoisePoly {
    pub(super) fn from_decomp(decomp: &SubspaceDecomp, rank: usize) -> Self {
        let m = decomp.dim;
        let noise_dim = m - rank;
        let mut c = vec![Complex64::ZERO; m];

        // Choose whichever subspace has fewer columns (`O(M^2 * min(rank, M - rank))`).
        let use_signal = rank <= noise_dim;
        let (col_start, col_end) = if use_signal { (0, rank) } else { (rank, m) };

        let mut d0_acc = Accumulator::<f64, Neumaier>::new();

        for p in 0..m {
            let row_off = p * m;

            for col in col_start..col_end {
                let v = decomp.eigenvectors[row_off + col];
                d0_acc.add_product(v.re, v.re);
                d0_acc.add_product(v.im, v.im);
            }
        }

        let c0 = if use_signal {
            (m as f64) - d0_acc.total()
        } else {
            d0_acc.total()
        };

        c[0] = Complex64::new(c0, 0.0);

        for (d, slot) in c.iter_mut().enumerate().skip(1) {
            let mut re_acc = Accumulator::<f64, Neumaier>::new();
            let mut im_acc = Accumulator::<f64, Neumaier>::new();

            for p in 0..(m - d) {
                let row_p = p * m;
                let row_q = (p + d) * m;

                for col in col_start..col_end {
                    let vp = decomp.eigenvectors[row_p + col];
                    let vq = decomp.eigenvectors[row_q + col];

                    // `vp * conj(vq)`
                    re_acc.add_product(vp.re, vq.re);
                    re_acc.add_product(vp.im, vq.im);
                    im_acc.add_product(vp.im, vq.re);
                    im_acc.add_product(-vp.re, vq.im);
                }
            }

            *slot = if use_signal {
                Complex64::new(-re_acc.total(), -im_acc.total())
            } else {
                Complex64::new(re_acc.total(), im_acc.total())
            };
        }

        Self { c0, c }
    }

    /// Evaluate `D(omega) = ||E_n^H a(f)||_2^2` in `O(M)` using 2-way even/odd Horner
    /// splitting (`z^2`) to halve the loop-carried FMA dependency chain.
    #[inline]
    pub(super) fn eval_denom_hz(&self, freq_hz: f64, fs: f64) -> f64 {
        let (sin_w, cos_w) = Float::sin_cos_pi(2.0 * freq_hz / fs);
        let m = self.c.len();

        if m <= 1 {
            return self.c0.max(0.0);
        }

        // `z2 = z^2 = (cos^2 - sin^2) + i (2 sin cos)`.
        let z2_re = cos_w * cos_w - sin_w * sin_w;
        let z2_im = 2.0 * sin_w * cos_w;

        let mut even_re = 0.0_f64;
        let mut even_im = 0.0_f64;
        let mut odd_re = 0.0_f64;
        let mut odd_im = 0.0_f64;

        let mut d = m - 1;

        if !d.is_multiple_of(2) {
            let cd = self.c[d];
            odd_re = cd.re;
            odd_im = cd.im;
            d -= 1;
        }

        while d >= 2 {
            let ce = self.c[d];
            let co = self.c[d - 1];

            let ne_re = even_re.mul_add(z2_re, -even_im * z2_im) + ce.re;
            let ne_im = even_re.mul_add(z2_im, even_im * z2_re) + ce.im;
            even_re = ne_re;
            even_im = ne_im;

            let no_re = odd_re.mul_add(z2_re, -odd_im * z2_im) + co.re;
            let no_im = odd_re.mul_add(z2_im, odd_im * z2_re) + co.im;
            odd_re = no_re;
            odd_im = no_im;

            d -= 2;
        }

        if d == 1 {
            let co = self.c[1];
            let no_re = odd_re.mul_add(z2_re, -odd_im * z2_im) + co.re;
            let no_im = odd_re.mul_add(z2_im, odd_im * z2_re) + co.im;
            odd_re = no_re;
            odd_im = no_im;
        }

        // `sum_{d=1}^{m-1} c_d z^d = z * (odd + z * even)` -> we only need its real part:
        // `Re(z * odd) + Re(z^2 * even)`.
        let sum_re =
            (odd_re.mul_add(cos_w, -odd_im * sin_w)) + (even_re.mul_add(z2_re, -even_im * z2_im));

        (self.c0 + 2.0 * sum_re).max(0.0)
    }

    /// Evaluate `(D'(omega), D''(omega))` simultaneously in a single `O(M)` Horner sweep.
    #[inline]
    fn eval_derivs_hz(&self, freq_hz: f64, fs: f64) -> (f64, f64) {
        let (sin_w, cos_w) = Float::sin_cos_pi(2.0 * freq_hz / fs);
        let z = Complex64::new(cos_w, sin_w);
        let mut s1 = Complex64::ZERO;
        let mut s2 = Complex64::ZERO;

        for d in (1..self.c.len()).rev() {
            let cd = self.c[d];
            let df = d as f64;
            let d2f = df * df;

            s1 = s1 * z + Complex64::new(cd.re * df, cd.im * df);
            s2 = s2 * z + Complex64::new(cd.re * d2f, cd.im * d2f);
        }

        s1 *= z;
        s2 *= z;

        (-2.0 * s1.im, -2.0 * s2.re)
    }
}

/// Evaluate `P_MUSIC(f) = 1 / ||E_n^H a(f)||_2^2` and raw denominator `||E_n^H a(f)||_2^2`
/// in `O(M)` per query frequency using precomputed Toeplitz diagonal sums `c_d`.
fn evaluate_music_core(
    decomp: &SubspaceDecomp,
    rank: usize,
    freqs_hz: &[f64],
    fs: f64,
) -> (Vec<f64>, Vec<f64>, MusicNoisePoly) {
    let poly = MusicNoisePoly::from_decomp(decomp, rank);
    let mut pseudospectrum = Vec::with_capacity(freqs_hz.len());
    let mut denoms = Vec::with_capacity(freqs_hz.len());

    for &freq in freqs_hz {
        let proj_sq = poly.eval_denom_hz(freq, fs);
        denoms.push(proj_sq);
        pseudospectrum.push(1.0 / proj_sq.max(MUSIC_DENOM_FLOOR));
    }

    (pseudospectrum, denoms, poly)
}

/// Polish a detected MUSIC peak frequency using analytic Newton iterations on `D'(omega) = 0`,
/// staying strictly inside the bracketing grid interval `(lo_f, hi_f)`.
fn polish_music_peak(poly: &MusicNoisePoly, f_init: f64, lo_f: f64, hi_f: f64, fs: f64) -> f64 {
    let mut f = f_init;
    let inv_tau = 1.0 / TAU;

    for _ in 0..MUSIC_NEWTON_STEPS {
        let (d1, d2) = poly.eval_derivs_hz(f, fs);

        if !d1.is_finite() || !d2.is_finite() || d2 <= 0.0 {
            break;
        }

        let delta_omega = d1 / d2;
        let f_next = f - delta_omega * fs * inv_tau;

        if !f_next.is_finite() || f_next <= lo_f || f_next >= hi_f {
            break;
        }

        f = f_next;

        if delta_omega.abs() <= 1e-15 {
            break;
        }
    }

    f
}

/// Extract up to `target_peaks` local maxima from the MUSIC pseudospectrum.
///
/// When `positive_nyquist_hz` is `Some(nyq)`, restricts candidates to `(0, nyq)` for
/// real-valued signals. Refines strict interior maxima with 3-point parabolic interpolation
/// on the smooth denominator `D(f) = ||E_n^H a(f)||_2^2` followed by 3 analytic Newton
/// polishing steps on `D'(omega) = 0`.
fn extract_music_peaks(
    freqs: &[f64],
    pseudospectrum: &[f64],
    denoms: &[f64],
    noise_poly: &MusicNoisePoly,
    fs: f64,
    target_peaks: usize,
    positive_nyquist_hz: Option<f64>,
) -> Vec<f64> {
    if freqs.is_empty() || target_peaks == 0 {
        return Vec::new();
    }

    let mut order: Vec<usize> = (0..freqs.len())
        .filter(|&i| match positive_nyquist_hz {
            Some(nyq) => freqs[i] > 0.0 && freqs[i] < nyq,
            None => true,
        })
        .collect();

    if order.is_empty() {
        return Vec::new();
    }

    order.sort_by(|&a, &b| freqs[a].total_cmp(&freqs[b]));

    let m = order.len();

    if m == 1 {
        return vec![freqs[order[0]]];
    }

    let mut interior_peaks: Vec<(f64, f64)> = Vec::new();
    let mut boundary_peaks: Vec<(f64, f64)> = Vec::new();

    let mut i = 0usize;

    while i < m {
        let val = pseudospectrum[order[i]];
        let mut j = i;

        while j + 1 < m && pseudospectrum[order[j + 1]] == val {
            j += 1;
        }

        let left_lower = i > 0 && val > pseudospectrum[order[i - 1]];
        let right_lower = j + 1 < m && val > pseudospectrum[order[j + 1]];

        if left_lower && right_lower {
            let lo_f = freqs[order[i - 1]];
            let hi_f = freqs[order[j + 1]];

            let f_init = if i == j {
                let i0 = order[i - 1];
                let i1 = order[i];
                let i2 = order[i + 1];
                refine_parabolic_min(
                    freqs[i0], denoms[i0], freqs[i1], denoms[i1], freqs[i2], denoms[i2],
                )
            } else {
                f64::midpoint(freqs[order[i]], freqs[order[j]])
            };

            let peak_f = polish_music_peak(noise_poly, f_init, lo_f, hi_f, fs);
            interior_peaks.push((peak_f, val));
        } else if (i == 0 && right_lower) || (j + 1 == m && left_lower) {
            let peak_f = f64::midpoint(freqs[order[i]], freqs[order[j]]);
            boundary_peaks.push((peak_f, val));
        }

        i = j + 1;
    }

    interior_peaks.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut chosen: Vec<f64> = interior_peaks
        .iter()
        .take(target_peaks)
        .map(|&(f, _)| f)
        .collect();

    if chosen.len() < target_peaks && !boundary_peaks.is_empty() {
        boundary_peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
        let remaining = target_peaks - chosen.len();

        for &(f, _) in boundary_peaks.iter().take(remaining) {
            chosen.push(f);
        }
    }

    chosen.sort_by(|a, b| a.total_cmp(b));
    chosen
}

/// Exact 3-point quadratic minimum vertex for non-uniform `(x0, y0), (x1, y1), (x2, y2)`.
#[inline]
fn refine_parabolic_min(x0: f64, y0: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    let h0 = x1 - x0;
    let h1 = x2 - x1;

    if h0 <= 0.0 || h1 <= 0.0 {
        return x1;
    }

    let d0 = (y1 - y0) / h0;
    let d1 = (y2 - y1) / h1;

    if d0 >= 0.0 || d1 <= 0.0 {
        return x1;
    }

    let denom = 2.0 * (d1 - d0);

    if denom <= 0.0 || !denom.is_finite() {
        return x1;
    }

    let shift = -(h1 * d0 + h0 * d1) / denom;
    let refined = x1 + shift;

    if refined.is_finite() && refined > x0 && refined < x2 {
        refined
    } else {
        x1
    }
}
