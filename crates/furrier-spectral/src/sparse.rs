//! Compressed sensing and off-grid sparse spectral super-resolution (`#![no_std]` + `alloc`,
//! `#![forbid(unsafe_code)]`) for severely under-sampled, short-window, or bursty non-uniform
//! transient and lab captures.
//!
//! - [`sparse_omp_spectrum`] / [`sparse_omp_spectrum_real`]: **Newtonized Orthogonal Matching
//!   Pursuit (`NOMP`)** combining oversampled coarse atom search, continuous off-grid
//!   Newton–Raphson peak ascent, exact column-scaled complex Householder QR amplitude projection,
//!   and cyclic multi-tone coordinate refinement capable of resolving sub-Rayleigh tones
//!   ($\Delta f < 1/T$) from `20%` non-uniform samples to `< 0.05` Rayleigh bins.
//! - [`sparse_fista_lasso`]: Beck–Teboulle **FISTA** with O'Donoghue–Candès adaptive gradient
//!   restart solving complex Basis Pursuit Denoising / `LASSO`
//!   $\min_x \frac{1}{2}\|Ax - y\|_2^2 + \lambda\|x\|_1$ over arbitrary non-uniform sample times.
//! - [`sparse_reweighted_l1`]: Candès–Wakin–Boyd **Iteratively Reweighted $\ell_1$** sparse
//!   recovery (a fast convex atomic-norm proxy) followed by continuous off-grid Newton & QR
//!   debiasing.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use broomstick_complex::Complex;
use broomstick_core::Float;
use furrier_core::{Direction, FftWorkspace, NufftOptions, NufftPlan1D};

use crate::SpectralError;
use crate::nonlinear::solve_complex_ls_qr;

/// Matrix-free oversampled uniform-frequency dictionary operator `A` (`M x G`) backed by a
/// 1D Type-1 / Type-2 NUFFT adjoint pair.
///
/// For `grid[idx] = f_min + idx * step` (`idx = 0..G`) and shifted timestamps `tau[j]`,
/// `A[j, idx] = exp(+i * 2π * grid[idx] * tau[j])` factors around `f_center = grid[G / 2]` as:
///
/// `A[j, idx] = exp(+i * 2π * f_center * tau[j]) * exp(+i * k_mode(idx) * x[j])`,
///
/// where `k_mode(idx) = idx - (G / 2)` matches [`NufftPlan1D`] mode ordering and
/// `x[j] = 2π * step * tau[j]`.
struct SparseNufftOperator {
    plan: NufftPlan1D<f64>,
    x: Vec<f64>,
    center_phase: Vec<Complex<f64>>,
    demod: Vec<Complex<f64>>,
    num_samples: usize,
    num_grid: usize,
}

impl SparseNufftOperator {
    fn new(tau: &[f64], grid: &[f64]) -> Result<Self, SpectralError> {
        let num_samples = tau.len();
        let num_grid = grid.len();
        let step = if num_grid >= 2 {
            grid[1] - grid[0]
        } else {
            0.0
        };
        let f_center = grid[num_grid / 2];

        let plan = NufftPlan1D::<f64>::new(num_grid, NufftOptions::new(1e-12))?;

        let mut x = Vec::with_capacity(num_samples);
        let mut center_phase = Vec::with_capacity(num_samples);
        let omega_step = TAU * step;
        let omega_center = TAU * f_center;

        for &t in tau {
            x.push(omega_step * t);
            let (s, c) = (omega_center * t).sin_cos();
            center_phase.push(Complex::new(c, s));
        }

        let demod = vec![Complex::new(0.0, 0.0); num_samples];

        Ok(Self {
            plan,
            x,
            center_phase,
            demod,
            num_samples,
            num_grid,
        })
    }

    /// Forward multiply `out = A * coeff` (`G -> M`) in `O(M + G log G)`.
    fn forward(
        &self,
        coeff: &[Complex<f64>],
        out: &mut [Complex<f64>],
        ws: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        self.plan
            .type2_with(&self.x, coeff, out, Direction::Inverse, ws)?;

        for (dst, &ph) in out.iter_mut().zip(self.center_phase.iter()) {
            *dst *= ph;
        }

        Ok(())
    }

    /// Adjoint multiply `out = A^H * r` (`M -> G`) in `O(M + G log G)`.
    fn adjoint(
        &mut self,
        r: &[Complex<f64>],
        out: &mut [Complex<f64>],
        ws: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        for ((dst, &rv), &ph) in self
            .demod
            .iter_mut()
            .zip(r.iter())
            .zip(self.center_phase.iter())
        {
            *dst = rv * ph.conj();
        }

        self.plan
            .type1_with(&self.x, &self.demod, out, Direction::Forward, ws)?;

        Ok(())
    }
}

// ============================================================================
// Common Result Types
// ============================================================================

/// Single recovered continuous-frequency sinusoidal component.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SparseTone<F: Float> {
    /// Continuous recovered frequency in Hz.
    pub freq_hz: f64,

    /// Complex amplitude `c_k` of the exponential `c_k * exp(j * 2*pi * f_k * (t - t_ref))`
    /// (for real-signal recovery, the positive-frequency single-sided phasor `A_k * exp(j phi_k)`
    /// such that `y(t) ≈ sum_k Re(c_k * exp(j * 2*pi * f_k * (t - t_ref)))`).
    pub amplitude: Complex<F>,

    /// Linear component power `|amplitude|^2` (or `|amplitude|^2 / 2` for real cosines).
    pub power: f64,
}

/// Output of off-grid sparse spectral recovery (`NOMP`, `FISTA`/`LASSO`, or reweighted-L1).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SparseRecoveryReport<F: Float> {
    /// Recovered off-grid tones sorted by ascending `freq_hz`.
    pub tones: Vec<SparseTone<F>>,

    /// Reference origin `t_ref = min(times)` subtracted from sample times so phase conditioning
    /// remains accurate on long-offset timestamps.
    pub time_origin_s: f64,

    /// Relative residual RMS `||y - y_hat||_2 / ||y||_2`.
    pub relative_residual: f64,

    /// Number of outer solver iterations executed.
    pub iterations: usize,

    /// `true` when the solver reached its convergence criterion before hitting `max_iterations`.
    pub converged: bool,
}

/// Output of grid-based [`sparse_fista_lasso`] containing both the dense oversampled LASSO
/// coefficient spectrum and off-grid debiased [`SparseTone`] detections.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FistaLassoReport<F: Float> {
    /// Oversampled frequency search grid in Hz.
    pub grid_freqs_hz: Vec<f64>,

    /// Sparse complex LASSO coefficients on `grid_freqs_hz`.
    pub grid_coeffs: Vec<Complex<F>>,

    /// Extracted and off-grid refined tones sorted by ascending `freq_hz`.
    pub recovery: SparseRecoveryReport<F>,
}

// ============================================================================
// Internal Shared Utilities (Validation, Vandermonde Atoms, Newton Ascent)
// ============================================================================

fn validate_nonuniform_times(times: &[f64]) -> Result<(f64, f64, Vec<f64>), SpectralError> {
    if times.len() < 4 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "sparse spectral recovery requires at least 4 samples, got {}",
                times.len()
            ),
        });
    }

    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;

    for &t in times {
        if !t.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "sample timestamps must be finite".into(),
            });
        }

        t_min = t_min.min(t);
        t_max = t_max.max(t);
    }

    let span = t_max - t_min;

    if span <= 1e-30 {
        return Err(SpectralError::InvalidParameter {
            message: "sample timestamps must span a positive duration".into(),
        });
    }

    let tau: Vec<f64> = times.iter().map(|&t| t - t_min).collect();
    Ok((t_min, span, tau))
}

fn build_freq_grid(
    freq_min_hz: f64,
    freq_max_hz: f64,
    span_s: f64,
    oversample: usize,
) -> Result<Vec<f64>, SpectralError> {
    if !freq_min_hz.is_finite() || !freq_max_hz.is_finite() || freq_max_hz <= freq_min_hz {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "frequency search band must satisfy finite freq_min_hz < freq_max_hz, got [{freq_min_hz}, {freq_max_hz}]"
            ),
        });
    }

    if oversample == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "oversample factor must be >= 1".into(),
        });
    }

    let df = 1.0 / (span_s * (oversample as f64));
    let count = (((freq_max_hz - freq_min_hz) / df).ceil() as usize).clamp(2, 131_072);
    let step = (freq_max_hz - freq_min_hz) / ((count - 1) as f64);

    Ok((0..count)
        .map(|i| freq_min_hz + (i as f64) * step)
        .collect())
}

#[inline]
fn eval_atom_col(tau: &[f64], freq_hz: f64) -> Vec<Complex<f64>> {
    let omega = TAU * freq_hz;

    tau.iter()
        .map(|&t| {
            let (s, c) = (omega * t).sin_cos();
            Complex::new(c, s)
        })
        .collect()
}

/// Evaluate correlation score `|sum_m r_m * exp(-j omega tau_m)|^2` and its 1st/2nd derivatives
/// with respect to `omega = 2*pi*f`.
fn eval_correlation_derivs(tau: &[f64], residual: &[Complex<f64>], omega: f64) -> (f64, f64, f64) {
    let mut z_re = 0.0_f64;
    let mut z_im = 0.0_f64;
    let mut dz_re = 0.0_f64;
    let mut dz_im = 0.0_f64;
    let mut d2z_re = 0.0_f64;
    let mut d2z_im = 0.0_f64;

    for (&t, &r) in tau.iter().zip(residual.iter()) {
        let (sn, cs) = (omega * t).sin_cos();
        // term = r * exp(-j omega t) = (r.re*cs + r.im*sn) + j(r.im*cs - r.re*sn)
        let tr = r.re * cs + r.im * sn;
        let ti = r.im * cs - r.re * sn;

        z_re += tr;
        z_im += ti;

        // d/dw [r exp(-j w t)] = -j t * term = (t * ti) + j(-t * tr)
        dz_re += t * ti;
        dz_im -= t * tr;

        // d^2/dw^2 [r exp(-j w t)] = -t^2 * term
        let t2 = t * t;
        d2z_re -= t2 * tr;
        d2z_im -= t2 * ti;
    }

    let score = z_re * z_re + z_im * z_im;
    let d1 = 2.0 * (z_re * dz_re + z_im * dz_im);
    let d2 = 2.0 * (dz_re * dz_re + dz_im * dz_im + z_re * d2z_re + z_im * d2z_im);

    (score, d1, d2)
}

/// Safeguarded 1D Newton–Raphson continuous frequency ascent maximizing
/// `|<residual, exp(j 2*pi f tau)>|^2` within `[freq_min_hz, freq_max_hz]`.
fn refine_single_freq_newton(
    tau: &[f64],
    residual: &[Complex<f64>],
    mut freq_hz: f64,
    freq_min_hz: f64,
    freq_max_hz: f64,
    span_s: f64,
    steps: usize,
) -> f64 {
    let max_step_omega = TAU / (4.0 * span_s);
    let mut omega = TAU * freq_hz;

    for _ in 0..steps {
        let (score, d1, d2) = eval_correlation_derivs(tau, residual, omega);

        let raw_step = if d2 < -1e-18 {
            (-d1 / d2).clamp(-max_step_omega, max_step_omega)
        } else if d1.abs() > 1e-18 {
            // Fall back to small guarded gradient ascent step if locally non-concave.
            (d1.signum()) * (max_step_omega * 0.1)
        } else {
            break;
        };

        let mut alpha = 1.0_f64;
        let mut improved = false;

        for _ in 0..6 {
            let cand_omega = (omega + alpha * raw_step).clamp(TAU * freq_min_hz, TAU * freq_max_hz);
            let (cand_score, _, _) = eval_correlation_derivs(tau, residual, cand_omega);

            if cand_score > score {
                omega = cand_omega;
                improved = true;
                break;
            }

            alpha *= 0.5;
        }

        if !improved || (alpha * raw_step).abs() < 1e-12 / span_s {
            break;
        }
    }

    freq_hz = (omega / TAU).clamp(freq_min_hz, freq_max_hz);
    freq_hz
}

type CoeffsAndResidual = (Vec<Complex<f64>>, Vec<Complex<f64>>);

fn solve_complex_tones_ls(
    tau: &[f64],
    y: &[Complex<f64>],
    freqs_hz: &[f64],
) -> Result<CoeffsAndResidual, SpectralError> {
    if freqs_hz.is_empty() {
        return Ok((Vec::new(), y.to_vec()));
    }

    let cols: Vec<Vec<Complex<f64>>> = freqs_hz.iter().map(|&f| eval_atom_col(tau, f)).collect();
    let coeffs = solve_complex_ls_qr(&cols, y, 1e-14)?;
    let mut residual = y.to_vec();

    for (col, &c) in cols.iter().zip(coeffs.iter()) {
        for (r, &a) in residual.iter_mut().zip(col.iter()) {
            *r -= c * a;
        }
    }

    Ok((coeffs, residual))
}

fn solve_real_tones_ls(
    tau: &[f64],
    y: &[Complex<f64>],
    freqs_hz: &[f64],
) -> Result<CoeffsAndResidual, SpectralError> {
    if freqs_hz.is_empty() {
        return Ok((Vec::new(), y.to_vec()));
    }

    // Include both +f and -f conjugate columns so low-frequency / near-DC real cosines cancel
    // conjugate cross-interference exactly.
    let mut cols = Vec::with_capacity(freqs_hz.len() * 2);

    for &f in freqs_hz {
        cols.push(eval_atom_col(tau, f));
        cols.push(eval_atom_col(tau, -f));
    }

    let raw_coeffs = solve_complex_ls_qr(&cols, y, 1e-14)?;
    let mut residual = y.to_vec();

    for (col, &c) in cols.iter().zip(raw_coeffs.iter()) {
        for (r, &a) in residual.iter_mut().zip(col.iter()) {
            *r -= c * a;
        }
    }

    // Positive-frequency single-sided phasor = c(+f) + conj(c(-f)) so Re(phasor * exp(j w t)) == y.
    let mut phasors = Vec::with_capacity(freqs_hz.len());

    for k in 0..freqs_hz.len() {
        let c_pos = raw_coeffs[2 * k];
        let c_neg = raw_coeffs[2 * k + 1];
        phasors.push(c_pos + c_neg.conj());
    }

    Ok((phasors, residual))
}

/// Parameters for cyclic multi-tone off-grid NOMP Newton refinement.
#[derive(Clone, Copy)]
struct NompRefineConfig {
    freq_min_hz: f64,
    freq_max_hz: f64,
    span_s: f64,
    rounds: usize,
    newton_steps: usize,
    real_mode: bool,
}

fn cyclic_nomp_refine(
    tau: &[f64],
    y: &[Complex<f64>],
    freqs_hz: &mut [f64],
    cfg: NompRefineConfig,
) -> Result<CoeffsAndResidual, SpectralError> {
    let NompRefineConfig {
        freq_min_hz,
        freq_max_hz,
        span_s,
        rounds,
        newton_steps,
        real_mode,
    } = cfg;
    let (mut coeffs, mut residual) = if real_mode {
        solve_real_tones_ls(tau, y, freqs_hz)?
    } else {
        solve_complex_tones_ls(tau, y, freqs_hz)?
    };

    if freqs_hz.is_empty() || rounds == 0 {
        return Ok((coeffs, residual));
    }

    let mut partial = vec![Complex::new(0.0, 0.0); tau.len()];
    let stop_tol_hz = 1e-9 / span_s;

    for _ in 0..rounds {
        let mut max_shift = 0.0_f64;

        for j in 0..freqs_hz.len() {
            // Add tone j back into residual to isolate its continuous peak from neighbors.
            let old_f = freqs_hz[j];
            let omega_j = TAU * old_f;
            let cj = coeffs[j];

            if real_mode {
                for m in 0..tau.len() {
                    let (sn, cs) = (omega_j * tau[m]).sin_cos();
                    let val = cj.re * cs - cj.im * sn;
                    partial[m] = Complex::new(residual[m].re + val, residual[m].im);
                }
            } else {
                for m in 0..tau.len() {
                    let (sn, cs) = (omega_j * tau[m]).sin_cos();
                    let a = Complex::new(cs, sn);
                    partial[m] = residual[m] + cj * a;
                }
            }

            freqs_hz[j] = refine_single_freq_newton(
                tau,
                &partial,
                old_f,
                freq_min_hz,
                freq_max_hz,
                span_s,
                newton_steps,
            );
            max_shift = max_shift.max((freqs_hz[j] - old_f).abs());

            let (next_c, next_r) = if real_mode {
                solve_real_tones_ls(tau, y, freqs_hz)?
            } else {
                solve_complex_tones_ls(tau, y, freqs_hz)?
            };
            coeffs = next_c;
            residual = next_r;
        }

        if max_shift <= stop_tol_hz {
            break;
        }
    }

    Ok((coeffs, residual))
}

// ============================================================================
// Newtonized Orthogonal Matching Pursuit (NOMP)
// ============================================================================

/// Configuration for [`sparse_omp_spectrum`] and [`sparse_omp_spectrum_real`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OmpOptions {
    /// Maximum number of sparse sinusoidal components to recover (`>= 1`).
    pub max_tones: usize,

    /// Lower frequency search bound in Hz.
    pub freq_min_hz: f64,

    /// Upper frequency search bound in Hz (`> freq_min_hz`).
    pub freq_max_hz: f64,

    /// Coarse dictionary oversampling factor relative to Rayleigh bin width `1 / T` (default `8`).
    pub oversample: usize,

    /// Stop early when relative residual `||r||_2 / ||y||_2 <= residual_tol` (default `1e-3`).
    pub residual_tol: f64,

    /// Number of cyclic joint off-grid Newton refinement passes after each atom insertion
    /// (default `6`, essential for resolving sub-Rayleigh closely spaced tones).
    pub cyclic_refinement_rounds: usize,

    /// Safeguarded Newton–Raphson iterations per single-frequency refinement (default `6`).
    pub newton_steps: usize,
}

impl OmpOptions {
    /// Construct NOMP defaults over `[freq_min_hz, freq_max_hz]` targeting up to `max_tones`.
    #[must_use]
    pub const fn new(max_tones: usize, freq_min_hz: f64, freq_max_hz: f64) -> Self {
        Self {
            max_tones,
            freq_min_hz,
            freq_max_hz,
            oversample: 8,
            residual_tol: 1e-3,
            cyclic_refinement_rounds: 6,
            newton_steps: 6,
        }
    }

    /// Override coarse dictionary oversampling factor (`>= 1`).
    #[must_use]
    #[inline]
    pub const fn with_oversample(mut self, oversample: usize) -> Self {
        self.oversample = oversample;
        self
    }

    /// Override early-stopping relative residual tolerance (`>= 0`).
    #[must_use]
    #[inline]
    pub const fn with_residual_tol(mut self, residual_tol: f64) -> Self {
        self.residual_tol = residual_tol;
        self
    }

    /// Override the number of cyclic joint Newton refinement rounds.
    #[must_use]
    #[inline]
    pub const fn with_cyclic_refinement_rounds(mut self, rounds: usize) -> Self {
        self.cyclic_refinement_rounds = rounds;
        self
    }

    /// Override the number of Newton steps per refinement.
    #[must_use]
    #[inline]
    pub const fn with_newton_steps(mut self, steps: usize) -> Self {
        self.newton_steps = steps;
        self
    }
}

fn run_nomp<F: Float>(
    times: &[f64],
    y: &[Complex<f64>],
    opts: &OmpOptions,
    real_mode: bool,
) -> Result<SparseRecoveryReport<F>, SpectralError> {
    if opts.max_tones == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "OmpOptions::max_tones must be >= 1".into(),
        });
    }

    if !opts.residual_tol.is_finite() || opts.residual_tol < 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "OmpOptions::residual_tol must be finite and >= 0, got {}",
                opts.residual_tol
            ),
        });
    }

    let (t_origin, span_s, tau) = validate_nonuniform_times(times)?;
    let grid = build_freq_grid(opts.freq_min_hz, opts.freq_max_hz, span_s, opts.oversample)?;
    let y_norm = y.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();

    if y_norm <= 1e-30 {
        return Ok(SparseRecoveryReport {
            tones: Vec::new(),
            time_origin_s: t_origin,
            relative_residual: 0.0,
            iterations: 0,
            converged: true,
        });
    }

    let mut freqs_hz: Vec<f64> = Vec::with_capacity(opts.max_tones);
    let mut coeffs: Vec<Complex<f64>> = Vec::new();
    let mut residual = y.to_vec();
    let mut iterations = 0_usize;
    let mut converged = false;

    let mut nufft_op = SparseNufftOperator::new(&tau, &grid)?;
    let mut corr = vec![Complex::new(0.0, 0.0); grid.len()];
    let mut ws = FftWorkspace::new();

    for iter in 0..opts.max_tones {
        let rel_res = residual.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt() / y_norm;

        if rel_res <= opts.residual_tol {
            converged = true;
            break;
        }

        // 1. Coarse search over oversampled grid via O(M + G log G) NUFFT Type-1 correlation.
        nufft_op.adjoint(&residual, &mut corr, &mut ws)?;

        let mut best_f = grid[0];
        let mut best_score = -1.0_f64;

        for (&f, &c) in grid.iter().zip(corr.iter()) {
            let score = c.norm_sqr();

            if score > best_score {
                best_score = score;
                best_f = f;
            }
        }

        // 2. Single-tone off-grid Newton refinement before adding to active support.
        let refined_f = refine_single_freq_newton(
            &tau,
            &residual,
            best_f,
            opts.freq_min_hz,
            opts.freq_max_hz,
            span_s,
            opts.newton_steps,
        );

        freqs_hz.push(refined_f);
        iterations = iter + 1;

        // 3. Joint Householder-QR projection + cyclic multi-tone Newton refinement.
        let (next_c, next_r) = cyclic_nomp_refine(
            &tau,
            y,
            &mut freqs_hz,
            NompRefineConfig {
                freq_min_hz: opts.freq_min_hz,
                freq_max_hz: opts.freq_max_hz,
                span_s,
                rounds: opts.cyclic_refinement_rounds,
                newton_steps: opts.newton_steps,
                real_mode,
            },
        )?;
        coeffs = next_c;
        residual = next_r;
    }

    let final_rel = residual.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt() / y_norm;

    if final_rel <= opts.residual_tol {
        converged = true;
    }

    let mut tones: Vec<SparseTone<F>> = freqs_hz
        .into_iter()
        .zip(coeffs)
        .map(|(freq_hz, c)| {
            let pwr = if real_mode {
                0.5 * c.norm_sqr()
            } else {
                c.norm_sqr()
            };
            SparseTone {
                freq_hz,
                amplitude: Complex::new(F::from_f64(c.re), F::from_f64(c.im)),
                power: pwr,
            }
        })
        .collect();

    tones.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));

    Ok(SparseRecoveryReport {
        tones,
        time_origin_s: t_origin,
        relative_residual: final_rel,
        iterations,
        converged,
    })
}

/// Recover continuous off-grid complex sinusoids from arbitrarily sampled (possibly severely
/// under-sampled non-uniform) complex observations `(times, samples)` via **Newtonized Orthogonal
/// Matching Pursuit (`NOMP`)**.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `times.len() != samples.len()`, or
/// [`SpectralError::InvalidParameter`] if samples/timestamps are non-finite or options are invalid.
pub fn sparse_omp_spectrum<F: Float>(
    times: &[f64],
    samples: &[Complex<F>],
    opts: &OmpOptions,
) -> Result<SparseRecoveryReport<F>, SpectralError> {
    if times.len() != samples.len() {
        return Err(SpectralError::LengthMismatch {
            expected: times.len(),
            actual: samples.len(),
        });
    }

    let mut y = Vec::with_capacity(samples.len());

    for &s in samples {
        let re = s.re.to_f64();
        let im = s.im.to_f64();

        if !re.is_finite() || !im.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "sparse_omp_spectrum samples must be finite".into(),
            });
        }

        y.push(Complex::new(re, im));
    }

    run_nomp(times, &y, opts, false)
}

/// Recover continuous off-grid real sinusoids from non-uniform real observations
/// `(times, samples)` via conjugate-paired **Newtonized Orthogonal Matching Pursuit (`NOMP`)**.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `times.len() != samples.len()`, or
/// [`SpectralError::InvalidParameter`] if `opts.freq_min_hz < 0` or inputs are non-finite.
pub fn sparse_omp_spectrum_real<F: Float>(
    times: &[f64],
    samples: &[F],
    opts: &OmpOptions,
) -> Result<SparseRecoveryReport<F>, SpectralError> {
    if times.len() != samples.len() {
        return Err(SpectralError::LengthMismatch {
            expected: times.len(),
            actual: samples.len(),
        });
    }

    if opts.freq_min_hz < 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "sparse_omp_spectrum_real requires freq_min_hz >= 0, got {}",
                opts.freq_min_hz
            ),
        });
    }

    let mut y = Vec::with_capacity(samples.len());

    for &s in samples {
        let re = s.to_f64();

        if !re.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "sparse_omp_spectrum_real samples must be finite".into(),
            });
        }

        y.push(Complex::new(re, 0.0));
    }

    run_nomp(times, &y, opts, true)
}

// ============================================================================
// FISTA / LASSO & Iteratively Reweighted L1 (Atomic-Norm Proxy)
// ============================================================================

/// Configuration for [`sparse_fista_lasso`] and [`sparse_reweighted_l1`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FistaOptions {
    /// Lower frequency search bound in Hz.
    pub freq_min_hz: f64,

    /// Upper frequency search bound in Hz (`> freq_min_hz`).
    pub freq_max_hz: f64,

    /// Oversampling factor for the Fourier dictionary relative to `1 / T` (default `8`).
    pub oversample: usize,

    /// $\ell_1$ penalty scale relative to `||A^H y||_inf` (`lambda_ratio ∈ (0, 1)`; default `0.05`).
    pub lambda_ratio: f64,

    /// Maximum FISTA iterations per solve (default `400`).
    pub max_iterations: usize,

    /// Relative iterate change stopping threshold `||x_{k+1} - x_k||_2 / ||x_{k+1}||_2`
    /// (default `1e-5`).
    pub tol: f64,

    /// Minimum extracted tone amplitude relative to strongest recovered peak (default `0.05`).
    pub peak_threshold_ratio: f64,

    /// Perform continuous off-grid cyclic Newton + QR debiasing on extracted support peaks
    /// (default `true`).
    pub refine_off_grid: bool,
}

impl FistaOptions {
    /// Construct FISTA / LASSO defaults over `[freq_min_hz, freq_max_hz]`.
    #[must_use]
    pub const fn new(freq_min_hz: f64, freq_max_hz: f64) -> Self {
        Self {
            freq_min_hz,
            freq_max_hz,
            oversample: 8,
            lambda_ratio: 0.05,
            max_iterations: 400,
            tol: 1e-5,
            peak_threshold_ratio: 0.05,
            refine_off_grid: true,
        }
    }

    /// Override dictionary oversampling factor (`>= 1`).
    #[must_use]
    #[inline]
    pub const fn with_oversample(mut self, oversample: usize) -> Self {
        self.oversample = oversample;
        self
    }

    /// Override relative $\ell_1$ regularization strength `lambda_ratio ∈ (0, 1)`.
    #[must_use]
    #[inline]
    pub const fn with_lambda_ratio(mut self, lambda_ratio: f64) -> Self {
        self.lambda_ratio = lambda_ratio;
        self
    }

    /// Override maximum FISTA iterations (`>= 1`).
    #[must_use]
    #[inline]
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Override relative convergence tolerance (`> 0`).
    #[must_use]
    #[inline]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Override minimum extracted tone amplitude ratio (`in [0, 1)`).
    #[must_use]
    #[inline]
    pub const fn with_peak_threshold_ratio(mut self, ratio: f64) -> Self {
        self.peak_threshold_ratio = ratio;
        self
    }

    /// Enable or disable continuous off-grid Newton + QR debiasing of extracted LASSO peaks.
    #[must_use]
    #[inline]
    pub const fn with_refine_off_grid(mut self, refine: bool) -> Self {
        self.refine_off_grid = refine;
        self
    }
}

/// Configuration for Candès–Wakin–Boyd iteratively reweighted $\ell_1$ sparse spectral recovery.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReweightedL1Options {
    /// Underlying FISTA solver options used at each reweighting round.
    pub fista: FistaOptions,

    /// Number of iteratively reweighted $\ell_1$ rounds (`>= 1`, default `4`).
    pub rounds: usize,

    /// Stability damping `epsilon_ratio > 0` relative to max coefficient magnitude when computing
    /// inverse weights `w_g = 1 / (|x_g| + eps)` (default `0.05`).
    pub epsilon_ratio: f64,
}

impl ReweightedL1Options {
    /// Construct defaults for iteratively reweighted $\ell_1$ recovery (`4` rounds).
    #[must_use]
    pub const fn new(freq_min_hz: f64, freq_max_hz: f64) -> Self {
        Self {
            fista: FistaOptions::new(freq_min_hz, freq_max_hz),
            rounds: 4,
            epsilon_ratio: 0.05,
        }
    }

    /// Replace the inner [`FistaOptions`].
    #[must_use]
    #[inline]
    pub const fn with_fista(mut self, fista: FistaOptions) -> Self {
        self.fista = fista;
        self
    }

    /// Override the number of reweighting rounds (`>= 1`).
    #[must_use]
    #[inline]
    pub const fn with_rounds(mut self, rounds: usize) -> Self {
        self.rounds = rounds;
        self
    }

    /// Override the reweighting damping ratio (`> 0`).
    #[must_use]
    #[inline]
    pub const fn with_epsilon_ratio(mut self, epsilon_ratio: f64) -> Self {
        self.epsilon_ratio = epsilon_ratio;
        self
    }
}

fn validate_fista_options(opts: &FistaOptions) -> Result<(), SpectralError> {
    if !opts.lambda_ratio.is_finite() || opts.lambda_ratio <= 0.0 || opts.lambda_ratio >= 1.0 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "FistaOptions::lambda_ratio must lie in (0, 1), got {}",
                opts.lambda_ratio
            ),
        });
    }

    if opts.max_iterations == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "FistaOptions::max_iterations must be >= 1".into(),
        });
    }

    if !opts.tol.is_finite() || opts.tol <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "FistaOptions::tol must be finite and positive, got {}",
                opts.tol
            ),
        });
    }

    if !opts.peak_threshold_ratio.is_finite() || !(0.0..1.0).contains(&opts.peak_threshold_ratio) {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "FistaOptions::peak_threshold_ratio must lie in [0, 1), got {}",
                opts.peak_threshold_ratio
            ),
        });
    }

    Ok(())
}

/// Estimate spectral norm squared `L = ||A||_2^2` via matrix-free power iteration on `A^H A`.
fn estimate_lipschitz(
    op: &mut SparseNufftOperator,
    ws: &mut FftWorkspace,
) -> Result<f64, SpectralError> {
    let g = op.num_grid;
    let m = op.num_samples;
    let mut v = vec![Complex::new(1.0 / (g as f64).sqrt(), 0.0); g];
    let mut av = vec![Complex::new(0.0, 0.0); m];
    let mut next_v = vec![Complex::new(0.0, 0.0); g];
    let mut norm_sq = 1.0_f64;

    for _ in 0..20 {
        op.forward(&v, &mut av, ws)?;
        op.adjoint(&av, &mut next_v, ws)?;

        norm_sq = next_v.iter().map(|c| c.norm_sqr()).sum::<f64>();
        let norm = norm_sq.sqrt();

        if norm <= 1e-30 {
            return Ok(1.0);
        }

        let inv = 1.0 / norm;

        for j in 0..g {
            v[j] = Complex::new(next_v[j].re * inv, next_v[j].im * inv);
        }
    }

    Ok(norm_sq.sqrt() * 1.03)
}

/// Scalar solver hyperparameters for weighted FISTA with adaptive restart.
#[derive(Clone, Copy)]
struct FistaSolveParams {
    lambda: f64,
    lipschitz: f64,
    max_iterations: usize,
    tol: f64,
}

/// Core matrix-free weighted complex FISTA with O'Donoghue–Candès adaptive gradient restart.
fn solve_weighted_fista(
    op: &mut SparseNufftOperator,
    y: &[Complex<f64>],
    weights: &[f64],
    params: FistaSolveParams,
    init_x: Option<&[Complex<f64>]>,
    ws: &mut FftWorkspace,
) -> Result<(Vec<Complex<f64>>, usize, bool), SpectralError> {
    let FistaSolveParams {
        lambda,
        lipschitz,
        max_iterations,
        tol,
    } = params;
    let m = y.len();
    let g = op.num_grid;
    let step = 1.0 / lipschitz;

    let mut x = match init_x {
        Some(prev) => prev.to_vec(),
        None => vec![Complex::new(0.0, 0.0); g],
    };
    let mut x_prev = x.clone();
    let mut z = x.clone();
    let mut az = vec![Complex::new(0.0, 0.0); m];
    let mut grad = vec![Complex::new(0.0, 0.0); g];

    let mut t_nesterov = 1.0_f64;
    let mut iterations = 0_usize;
    let mut converged = false;

    for iter in 0..max_iterations {
        // Compute residual r = A * z - y via O(M + G log G) NUFFT Type-2.
        op.forward(&z, &mut az, ws)?;

        for (dst, &yi) in az.iter_mut().zip(y.iter()) {
            *dst = Complex::new(dst.re - yi.re, dst.im - yi.im);
        }

        // Gradient g = A^H (A z - y) via O(M + G log G) NUFFT Type-1.
        op.adjoint(&az, &mut grad, ws)?;

        let mut diff_norm_sq = 0.0_f64;
        let mut x_norm_sq = 0.0_f64;
        let mut restart_dot = 0.0_f64;

        for j in 0..g {
            let gj = grad[j];
            let u = Complex::new(z[j].re - step * gj.re, z[j].im - step * gj.im);
            let u_mag = u.norm_sqr().sqrt();
            let thresh = step * lambda * weights[j];

            let next_xj = if u_mag > thresh {
                let shrink = 1.0 - thresh / u_mag;
                Complex::new(u.re * shrink, u.im * shrink)
            } else {
                Complex::new(0.0, 0.0)
            };

            let dx = next_xj - x[j];
            diff_norm_sq += dx.norm_sqr();
            x_norm_sq += next_xj.norm_sqr();
            // O'Donoghue–Candès restart criterion: Re<z - x_next, x_next - x_prev> > 0.
            let z_minus_x = z[j] - next_xj;
            restart_dot += z_minus_x.re * dx.re + z_minus_x.im * dx.im;

            x_prev[j] = x[j];
            x[j] = next_xj;
        }

        iterations = iter + 1;

        if diff_norm_sq.sqrt() <= tol * x_norm_sq.sqrt().max(1e-12) {
            converged = true;
            break;
        }

        if restart_dot > 0.0 {
            t_nesterov = 1.0;
            z.copy_from_slice(&x);
        } else {
            let t_next = f64::midpoint(1.0, (1.0 + 4.0 * t_nesterov * t_nesterov).sqrt());
            let beta = (t_nesterov - 1.0) / t_next;

            for j in 0..g {
                z[j] = Complex::new(
                    x[j].re + beta * (x[j].re - x_prev[j].re),
                    x[j].im + beta * (x[j].im - x_prev[j].im),
                );
            }

            t_nesterov = t_next;
        }
    }

    Ok((x, iterations, converged))
}

/// Time-axis and convergence metadata for post-FISTA peak extraction and debiasing.
#[derive(Clone, Copy)]
struct DebiasRunMeta {
    t_origin: f64,
    span_s: f64,
    iterations: usize,
    converged: bool,
}

/// Extract distinct peak clusters from a sparse oversampled grid spectrum using power-weighted
/// centroids, then optionally refine off-grid via cyclic NOMP + QR debiasing.
fn extract_peaks_and_debias<F: Float>(
    grid_freqs: &[f64],
    grid_x: &[Complex<f64>],
    tau: &[f64],
    y: &[Complex<f64>],
    opts: &FistaOptions,
    meta: DebiasRunMeta,
) -> Result<FistaLassoReport<F>, SpectralError> {
    let DebiasRunMeta {
        t_origin,
        span_s,
        iterations,
        converged,
    } = meta;
    let mags: Vec<f64> = grid_x.iter().map(|c| c.norm_sqr().sqrt()).collect();
    let max_mag = mags.iter().copied().fold(0.0_f64, f64::max);
    let thresh = max_mag * opts.peak_threshold_ratio;

    // Group contiguous above-threshold dictionary bins into single frequency centroids.
    let mut peak_freqs = Vec::new();
    let mut idx = 0_usize;

    while idx < mags.len() {
        if mags[idx] <= thresh {
            idx += 1;
            continue;
        }

        let start = idx;

        while idx < mags.len() && mags[idx] > thresh {
            idx += 1;
        }

        // Split multi-modal contiguous clusters at local minima so closely spaced sub-Rayleigh
        // peaks within one wide LASSO cluster stay separated.
        let mut sub_start = start;

        for pos in (start + 1)..idx.saturating_sub(1) {
            if mags[pos] < mags[pos - 1] && mags[pos] <= mags[pos + 1] {
                peak_freqs.push(cluster_centroid(grid_freqs, &mags, sub_start, pos + 1));
                sub_start = pos + 1;
            }
        }

        peak_freqs.push(cluster_centroid(grid_freqs, &mags, sub_start, idx));
    }

    let (coeffs, residual) = if opts.refine_off_grid && !peak_freqs.is_empty() {
        cyclic_nomp_refine(
            tau,
            y,
            &mut peak_freqs,
            NompRefineConfig {
                freq_min_hz: opts.freq_min_hz,
                freq_max_hz: opts.freq_max_hz,
                span_s,
                rounds: 8,
                newton_steps: 6,
                real_mode: false,
            },
        )?
    } else {
        solve_complex_tones_ls(tau, y, &peak_freqs)?
    };

    let y_norm = y.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
    let rel_res = if y_norm > 1e-30 {
        residual.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt() / y_norm
    } else {
        0.0
    };

    let mut tones: Vec<SparseTone<F>> = peak_freqs
        .into_iter()
        .zip(coeffs)
        .map(|(freq_hz, c)| SparseTone {
            freq_hz,
            amplitude: Complex::new(F::from_f64(c.re), F::from_f64(c.im)),
            power: c.norm_sqr(),
        })
        .collect();
    tones.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));

    let grid_coeffs = grid_x
        .iter()
        .map(|c| Complex::new(F::from_f64(c.re), F::from_f64(c.im)))
        .collect();

    Ok(FistaLassoReport {
        grid_freqs_hz: grid_freqs.to_vec(),
        grid_coeffs,
        recovery: SparseRecoveryReport {
            tones,
            time_origin_s: t_origin,
            relative_residual: rel_res,
            iterations,
            converged,
        },
    })
}

fn cluster_centroid(freqs: &[f64], mags: &[f64], start: usize, end: usize) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for i in start..end {
        let w = mags[i];
        num += freqs[i] * w;
        den += w;
    }

    if den > 1e-30 { num / den } else { freqs[start] }
}

/// Solve complex Basis Pursuit Denoising / `LASSO` over an oversampled Fourier dictionary via
/// **FISTA** with adaptive gradient restart and optional off-grid Newton debiasing.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `times.len() != samples.len()`, or
/// [`SpectralError::InvalidParameter`] if options or inputs are invalid.
pub fn sparse_fista_lasso<F: Float>(
    times: &[f64],
    samples: &[Complex<F>],
    opts: &FistaOptions,
) -> Result<FistaLassoReport<F>, SpectralError> {
    if times.len() != samples.len() {
        return Err(SpectralError::LengthMismatch {
            expected: times.len(),
            actual: samples.len(),
        });
    }

    validate_fista_options(opts)?;
    let (t_origin, span_s, tau) = validate_nonuniform_times(times)?;
    let grid = build_freq_grid(opts.freq_min_hz, opts.freq_max_hz, span_s, opts.oversample)?;

    let mut y = Vec::with_capacity(samples.len());

    for &s in samples {
        let re = s.re.to_f64();
        let im = s.im.to_f64();

        if !re.is_finite() || !im.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "sparse_fista_lasso samples must be finite".into(),
            });
        }

        y.push(Complex::new(re, im));
    }

    let mut op = SparseNufftOperator::new(&tau, &grid)?;
    let mut ws = FftWorkspace::new();
    let mut init_corr = vec![Complex::new(0.0, 0.0); grid.len()];
    op.adjoint(&y, &mut init_corr, &mut ws)?;

    let max_corr = init_corr
        .iter()
        .map(|c| c.norm_sqr().sqrt())
        .fold(0.0_f64, f64::max);

    if max_corr <= 1e-30 {
        return Ok(FistaLassoReport {
            grid_freqs_hz: grid.clone(),
            grid_coeffs: vec![Complex::new(F::ZERO, F::ZERO); grid.len()],
            recovery: SparseRecoveryReport {
                tones: Vec::new(),
                time_origin_s: t_origin,
                relative_residual: 0.0,
                iterations: 0,
                converged: true,
            },
        });
    }

    let lambda = opts.lambda_ratio * max_corr;
    let lipschitz = estimate_lipschitz(&mut op, &mut ws)?;
    let weights = vec![1.0_f64; grid.len()];
    let (x, iterations, converged) = solve_weighted_fista(
        &mut op,
        &y,
        &weights,
        FistaSolveParams {
            lambda,
            lipschitz,
            max_iterations: opts.max_iterations,
            tol: opts.tol,
        },
        None,
        &mut ws,
    )?;

    extract_peaks_and_debias(
        &grid,
        &x,
        &tau,
        &y,
        opts,
        DebiasRunMeta {
            t_origin,
            span_s,
            iterations,
            converged,
        },
    )
}

/// Perform Candès–Wakin–Boyd **Iteratively Reweighted $\ell_1$** sparse spectral recovery (a fast
/// atomic-norm proxy that collapses on-grid LASSO basis-mismatch doublets) followed by continuous
/// off-grid Newton & Householder-QR debiasing.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `times.len() != samples.len()`, or
/// [`SpectralError::InvalidParameter`] if options or inputs are invalid.
pub fn sparse_reweighted_l1<F: Float>(
    times: &[f64],
    samples: &[Complex<F>],
    opts: &ReweightedL1Options,
) -> Result<FistaLassoReport<F>, SpectralError> {
    if times.len() != samples.len() {
        return Err(SpectralError::LengthMismatch {
            expected: times.len(),
            actual: samples.len(),
        });
    }

    validate_fista_options(&opts.fista)?;

    if opts.rounds == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "ReweightedL1Options::rounds must be >= 1".into(),
        });
    }

    if !opts.epsilon_ratio.is_finite() || opts.epsilon_ratio <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "ReweightedL1Options::epsilon_ratio must be finite and positive, got {}",
                opts.epsilon_ratio
            ),
        });
    }

    let (t_origin, span_s, tau) = validate_nonuniform_times(times)?;
    let grid = build_freq_grid(
        opts.fista.freq_min_hz,
        opts.fista.freq_max_hz,
        span_s,
        opts.fista.oversample,
    )?;

    let mut y = Vec::with_capacity(samples.len());

    for &s in samples {
        let re = s.re.to_f64();
        let im = s.im.to_f64();

        if !re.is_finite() || !im.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "sparse_reweighted_l1 samples must be finite".into(),
            });
        }

        y.push(Complex::new(re, im));
    }

    let mut op = SparseNufftOperator::new(&tau, &grid)?;
    let mut ws = FftWorkspace::new();
    let mut init_corr = vec![Complex::new(0.0, 0.0); grid.len()];
    op.adjoint(&y, &mut init_corr, &mut ws)?;

    let max_corr = init_corr
        .iter()
        .map(|c| c.norm_sqr().sqrt())
        .fold(0.0_f64, f64::max);

    if max_corr <= 1e-30 {
        return Ok(FistaLassoReport {
            grid_freqs_hz: grid.clone(),
            grid_coeffs: vec![Complex::new(F::ZERO, F::ZERO); grid.len()],
            recovery: SparseRecoveryReport {
                tones: Vec::new(),
                time_origin_s: t_origin,
                relative_residual: 0.0,
                iterations: 0,
                converged: true,
            },
        });
    }

    let lambda = opts.fista.lambda_ratio * max_corr;
    let lipschitz = estimate_lipschitz(&mut op, &mut ws)?;
    let mut weights = vec![1.0_f64; grid.len()];
    let mut x = vec![Complex::new(0.0, 0.0); grid.len()];
    let mut total_iters = 0_usize;
    let mut last_converged = false;

    for round in 0..opts.rounds {
        let init = if round == 0 { None } else { Some(x.as_slice()) };
        let (next_x, iters, conv) = solve_weighted_fista(
            &mut op,
            &y,
            &weights,
            FistaSolveParams {
                lambda,
                lipschitz,
                max_iterations: opts.fista.max_iterations,
                tol: opts.fista.tol,
            },
            init,
            &mut ws,
        )?;

        x = next_x;
        total_iters += iters;
        last_converged = conv;

        let max_mag = x
            .iter()
            .map(|c| c.norm_sqr().sqrt())
            .fold(0.0_f64, f64::max);

        if max_mag <= 1e-30 {
            break;
        }

        let eps = (max_mag * opts.epsilon_ratio).max(1e-12);

        for (w, c) in weights.iter_mut().zip(x.iter()) {
            let mag = c.norm_sqr().sqrt();
            *w = eps / (mag + eps);
        }
    }

    extract_peaks_and_debias(
        &grid,
        &x,
        &tau,
        &y,
        &opts.fista,
        DebiasRunMeta {
            t_origin,
            span_s,
            iterations: total_iters,
            converged: last_converged,
        },
    )
}
