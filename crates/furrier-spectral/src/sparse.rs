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

// ============================================================================
// Sublinear Uniform-Grid Sparse FFT (`SparseFftPlan` / `sFFT`, O(k log N))
// ============================================================================

/// Configuration for the Hassanieh–Indyk–Katabi–Price (HIKP) sublinear uniform-grid Sparse FFT
/// ([`SparseFftPlan`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SparseFftConfig {
    /// Expected maximum number of nonzero frequency bins `k` (`>= 1`).
    pub sparsity: usize,

    /// Number of independent randomized modular-permutation hash rounds (default `5`).
    pub num_rounds: usize,

    /// Bucket oversampling factor `B / k` rounded up to a power of two (default `8`, minimum `64`
    /// buckets in sublinear mode).
    pub bucket_oversample: usize,

    /// Dolph–Chebyshev flat-window stopband attenuation in dB (default `220.0`, `< 1e-11` leakage).
    pub sidelobe_db: f64,

    /// Relative magnitude detection floor compared to the strongest aliased bucket (default `1e-9`).
    pub threshold_ratio: f64,

    /// Deterministic PRNG seed controlling randomized modular permutations `(sigma_r, tau_r)`.
    pub seed: u64,
}

impl SparseFftConfig {
    /// Construct sublinear HIKP `sFFT` defaults targeting up to `sparsity` nonzero DFT bins.
    #[must_use]
    pub const fn new(sparsity: usize) -> Self {
        Self {
            sparsity,
            num_rounds: 6,
            bucket_oversample: 8,
            sidelobe_db: 220.0,
            threshold_ratio: 1e-9,
            seed: 0x5F37_59DF_CAFE_BABE,
        }
    }

    /// Override the number of independent randomized hash rounds (`>= 1`).
    #[must_use]
    #[inline]
    pub const fn with_num_rounds(mut self, num_rounds: usize) -> Self {
        self.num_rounds = num_rounds;
        self
    }

    /// Override the bucket oversampling factor (`>= 2`).
    #[must_use]
    #[inline]
    pub const fn with_bucket_oversample(mut self, bucket_oversample: usize) -> Self {
        self.bucket_oversample = bucket_oversample;
        self
    }

    /// Override Dolph–Chebyshev flat-window stopband attenuation in dB (must be in `60.0..=300.0`).
    #[must_use]
    #[inline]
    pub const fn with_sidelobe_db(mut self, sidelobe_db: f64) -> Self {
        self.sidelobe_db = sidelobe_db;
        self
    }

    /// Override the relative detection threshold ratio (`> 0.0 && < 1.0`).
    #[must_use]
    #[inline]
    pub const fn with_threshold_ratio(mut self, threshold_ratio: f64) -> Self {
        self.threshold_ratio = threshold_ratio;
        self
    }

    /// Override the deterministic PRNG seed for randomized modular permutations.
    #[must_use]
    #[inline]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Recovered uniform-grid DFT bin from [`SparseFftPlan`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SparseFftBin<F: Float> {
    /// Exact integer DFT bin index in `0..N`.
    pub index: usize,

    /// Complex DFT coefficient `X[index] = sum_{n=0}^{N-1} x[n] * exp(-i * 2*pi * index * n / N)`.
    pub value: Complex<F>,
}

/// Deterministic `no_std` SplitMix64 generator for randomized modular permutations.
#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn f64_acosh(x: f64) -> f64 {
    let disc = (x * x - 1.0).max(0.0).sqrt();
    (x + disc).ln()
}

#[inline]
fn f64_cosh(x: f64) -> f64 {
    f64::midpoint(x.exp(), (-x).exp())
}

#[inline]
fn f64_acos(x: f64) -> f64 {
    let clamped = x.clamp(-1.0, 1.0);
    (1.0 - clamped * clamped).max(0.0).sqrt().atan2(clamped)
}

/// Build an exact even-length Dolph–Chebyshev windowed sinc flat-top time-domain filter `g[0..W]`
/// (`W = mult * B`, symmetric around `u0 = (W - 1) / 2`, normalized to `sum g[u] = 1.0`) and its
/// high-precision (`< 1e-14`) real frequency-response lookup table `G_real(delta)`.
fn build_dolph_chebyshev_flat_filter(
    bucket_count: usize,
    window_mult: usize,
    sidelobe_db: f64,
) -> Result<(Vec<f64>, Vec<f64>, usize), SpectralError> {
    let w_len = bucket_count * window_mult;
    let w_f64 = w_len as f64;
    let wm1 = (w_len - 1) as f64;

    // 1. Exact Dolph–Chebyshev frequency-sampled window `w_dc[0..w_len]` centered at `(W - 1) / 2`.
    let beta = 10.0_f64.powf(sidelobe_db / 20.0);
    let acosh_beta = f64_acosh(beta);
    let alpha = f64_cosh(acosh_beta / wm1);

    let mut dc_spec = vec![Complex::new(0.0_f64, 0.0_f64); w_len];
    for (k, slot) in dc_spec.iter_mut().enumerate() {
        let arg = alpha * (core::f64::consts::PI * (k as f64) / w_f64).cos();
        let cheb = if arg > 1.0 {
            f64_cosh(wm1 * f64_acosh(arg))
        } else if arg < -1.0 {
            // `w_len` is even => `w_len - 1` is odd => T_{W-1}(-z) = -T_{W-1}(z).
            -f64_cosh(wm1 * f64_acosh(-arg))
        } else {
            (wm1 * f64_acos(arg)).cos()
        };

        let mag = cheb / beta;
        let phase_pi = -((k as f64) * wm1) / w_f64;
        let (s, c) = phase_pi.sin_cos_pi();
        *slot = Complex::new(mag * c, mag * s);
    }

    let plan_w = furrier_core::FftPlan::<f64>::new(w_len)?;
    let mut ws = FftWorkspace::new();
    plan_w.inverse_normalized_with(&mut dc_spec, &mut ws)?;

    let mut w_dc: Vec<f64> = dc_spec.iter().map(|z| z.re).collect();
    // Enforce exact even symmetry to eliminate floating-point asymmetry.
    for i in 0..w_len / 2 {
        let avg = f64::midpoint(w_dc[i], w_dc[w_len - 1 - i]);
        w_dc[i] = avg;
        w_dc[w_len - 1 - i] = avg;
    }

    // 2. Multiply by ideal lowpass sinc with cutoff `fc` balancing strong home-bucket gain
    //    (`|G(±0.5/B)| >= 0.75`) with a compact 3-bucket footprint (`|G(±1.55/B)| <= 1e-10`).
    let mainlobe_half = acosh_beta / (core::f64::consts::PI * w_f64);
    let fc = (0.50 / (bucket_count as f64)) + 0.28 * mainlobe_half;
    let u0 = 0.5 * wm1;

    let mut g = vec![0.0_f64; w_len];
    let mut g_sum = 0.0_f64;
    for (u, (&wdc, slot)) in w_dc.iter().zip(g.iter_mut()).enumerate() {
        let d = (u as f64) - u0;
        let sinc = if d.abs() < 1e-12 {
            2.0 * fc
        } else {
            (TAU * fc * d).sin() / (core::f64::consts::PI * d)
        };
        let val = wdc * sinc;
        *slot = val;
        g_sum += val;
    }

    let inv_sum = 1.0 / g_sum;
    for v in &mut g {
        *v *= inv_sum;
    }

    // 3. Precompute dense `G_real(m / n_lut)` LUT via one zero-padded RFFT (`n_lut >= 16 * W`)
    //    so 6-point Lagrange interpolation evaluates `G(delta)` to `< 1e-14` in O(1) time.
    let n_lut = (16 * w_len).next_power_of_two();
    let rfft_lut = furrier_core::RfftPlan::<f64>::new(n_lut)?;
    let mut padded = vec![0.0_f64; n_lut];
    padded[..w_len].copy_from_slice(&g);

    let mut lut_spec = vec![Complex::new(0.0_f64, 0.0_f64); rfft_lut.spectrum_len()];
    rfft_lut.forward_with(&padded, &mut lut_spec, &mut ws)?;

    let lut_len =
        (((3.0 * (n_lut as f64)) / (bucket_count as f64)).ceil() as usize + 8).min(lut_spec.len());
    let mut g_real_lut = Vec::with_capacity(lut_len);
    for (m, &spec_m) in lut_spec.iter().enumerate().take(lut_len) {
        // `spec_m = sum g[u] exp(-i 2pi u m / n_lut) => conj(spec_m) = G(+m / n_lut)`.
        // Remove linear phase `exp(+i 2pi u0 m / n_lut)` to extract purely real even `G_real`.
        let phase_pi = (-2.0 * u0 * (m as f64)) / (n_lut as f64);
        let (s, c) = phase_pi.sin_cos_pi();
        let g_pos = spec_m.conj();
        g_real_lut.push(g_pos.re * c - g_pos.im * s);
    }

    Ok((g, g_real_lut, n_lut))
}

#[inline]
fn bucket_and_delta(freq: usize, sigma: usize, n: usize, b_cnt: usize) -> (usize, f64) {
    let mask = n - 1;
    let d = n / b_cnt;
    let h = (freq.wrapping_mul(sigma)) & mask;
    let b = ((h + (d >> 1)) / d) & (b_cnt - 1);
    let center = b * d;
    let diff_u = h.wrapping_sub(center) & mask;
    let signed_diff = if diff_u >= (n >> 1) {
        (diff_u as isize) - (n as isize)
    } else {
        diff_u as isize
    };

    (b, (signed_diff as f64) / (n as f64))
}

#[inline]
fn exp_pos_phase(freq: usize, tau: usize, n: usize) -> Complex<f64> {
    let km = (freq.wrapping_mul(tau)) & (n - 1);
    let angle_pi = (2.0 * (km as f64)) / (n as f64);
    let (s, c) = angle_pi.sin_cos_pi();
    Complex::new(c, s)
}

enum SparseFftInner<F: Float> {
    /// Sublinear HIKP `sFFT` (`O(k log N)` sample complexity via modular permutation +
    /// Dolph–Chebyshev flat-window frequency aliasing + multi-round peeling & polishing).
    Sublinear {
        bucket_count: usize,
        window: Vec<f64>,
        u0: f64,
        g_real_lut: Vec<f64>,
        n_lut: usize,
        sigmas: Vec<usize>,
        taus: Vec<usize>,
        fft_b: furrier_core::FftPlan<f64>,
        peel_radius: usize,
        max_found: usize,
        threshold_ratio: f64,
    },

    /// Exact full-FFT fallback when `N` is small relative to `B * W`.
    FullFallback {
        full_plan: furrier_core::FftPlan<F>,
        threshold_ratio: f64,
    },
}

/// Sublinear uniform-grid Sparse FFT plan (`sFFT`, $O(k \log N)$) implementing the
/// Hassanieh–Indyk–Katabi–Price (HIKP) architecture:
///
/// 1. **Randomized modular permutation** $x[(\sigma_r u + \tau_r) \bmod N]$ hashing sparse
///    frequencies pseudo-randomly across $B = O(k)$ buckets.
/// 2. **Dolph–Chebyshev flat-window frequency aliasing** (`W = C * B << N` taps, `>= 220 dB`
///    stopband attenuation) folded modulo $B$ into cache-resident length-$B$ FFTs for paired
///    adjacent time shifts $(\tau_r, \tau_r + 1)$ on the same CPU cache line.
/// 3. **Multi-bin iterative peeling & cyclic amplitude polishing** recovering exact integer
///    frequencies and `<= 1e-10` complex DFT coefficients in `0` warm-loop heap allocations.
pub struct SparseFftPlan<F: Float> {
    len: usize,
    sparsity: usize,
    inner: SparseFftInner<F>,
}

impl<F: Float> core::fmt::Debug for SparseFftPlan<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SparseFftPlan")
            .field("len", &self.len)
            .field("sparsity", &self.sparsity)
            .field("is_sublinear", &self.is_sublinear())
            .finish()
    }
}

impl<F: Float> SparseFftPlan<F> {
    /// Construct a reusable sublinear Sparse FFT plan for power-of-two length `len` and `config`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `len == 0`, `len` is not a power of two,
    /// `config.sparsity == 0`, `config.num_rounds == 0`, `config.bucket_oversample < 2`,
    /// `config.sidelobe_db` is outside `60.0..=300.0`, or `config.threshold_ratio` is outside
    /// `(0.0, 1.0)`.
    pub fn new(len: usize, config: SparseFftConfig) -> Result<Self, SpectralError> {
        if len == 0 || !len.is_power_of_two() {
            return Err(SpectralError::InvalidParameter {
                message: format!("SparseFftPlan requires a power-of-two length, got {len}"),
            });
        }

        if config.sparsity == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "SparseFftConfig::sparsity must be >= 1".into(),
            });
        }

        if config.num_rounds == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "SparseFftConfig::num_rounds must be >= 1".into(),
            });
        }

        if config.bucket_oversample < 2 {
            return Err(SpectralError::InvalidParameter {
                message: "SparseFftConfig::bucket_oversample must be >= 2".into(),
            });
        }

        if !config.sidelobe_db.is_finite() || !(60.0..=300.0).contains(&config.sidelobe_db) {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "SparseFftConfig::sidelobe_db must be in 60.0..=300.0, got {}",
                    config.sidelobe_db
                ),
            });
        }

        if !config.threshold_ratio.is_finite()
            || config.threshold_ratio <= 0.0
            || config.threshold_ratio >= 1.0
        {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "SparseFftConfig::threshold_ratio must be in (0, 1), got {}",
                    config.threshold_ratio
                ),
            });
        }

        let sparsity = config.sparsity.min(len);
        let window_mult = if config.sidelobe_db >= 200.0 {
            10usize
        } else {
            8usize
        };
        let target_b = sparsity
            .saturating_mul(config.bucket_oversample)
            .next_power_of_two()
            .max(64);
        let w_len = target_b.saturating_mul(window_mult);

        // Engage sublinear HIKP mode whenever total sampled taps are strictly sublinear vs `N`.
        let total_taps = w_len.saturating_mul(config.num_rounds);
        if len >= 4096 && target_b <= len / 16 && total_taps * 2 < len {
            let (window, g_real_lut, n_lut) =
                build_dolph_chebyshev_flat_filter(target_b, window_mult, config.sidelobe_db)?;
            let u0 = 0.5 * ((window.len() - 1) as f64);

            let mask = (len - 1) as u64;
            let mut rng = config.seed;
            let mut sigmas = Vec::with_capacity(config.num_rounds);
            let mut taus = Vec::with_capacity(config.num_rounds);

            for _ in 0..config.num_rounds {
                let mut sigma = ((splitmix64_next(&mut rng) | 1) & mask) as usize;
                let mut tries = 0usize;
                while (sigma == 1 || sigmas.contains(&sigma)) && tries < 32 {
                    sigma = ((splitmix64_next(&mut rng) | 1) & mask) as usize;
                    tries += 1;
                }
                let tau = (splitmix64_next(&mut rng) & mask) as usize;
                sigmas.push(sigma);
                taus.push(tau);
            }

            let fft_b = furrier_core::FftPlan::<f64>::new(target_b)?;
            let max_found = (sparsity.saturating_mul(4)).clamp(16, len);

            Ok(Self {
                len,
                sparsity,
                inner: SparseFftInner::Sublinear {
                    bucket_count: target_b,
                    window,
                    u0,
                    g_real_lut,
                    n_lut,
                    sigmas,
                    taus,
                    fft_b,
                    peel_radius: 2,
                    max_found,
                    threshold_ratio: config.threshold_ratio,
                },
            })
        } else {
            let full_plan = furrier_core::FftPlan::<F>::new(len)?;
            Ok(Self {
                len,
                sparsity,
                inner: SparseFftInner::FullFallback {
                    full_plan,
                    threshold_ratio: config.threshold_ratio,
                },
            })
        }
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Configured target sparsity `k`.
    #[must_use]
    #[inline]
    pub const fn sparsity(&self) -> usize {
        self.sparsity
    }

    /// Returns `true` when this plan executes in sublinear $O(k \log N)$ HIKP `sFFT` mode rather
    /// than the small-$N$ exact full-FFT fallback.
    #[must_use]
    #[inline]
    pub const fn is_sublinear(&self) -> bool {
        matches!(self.inner, SparseFftInner::Sublinear { .. })
    }

    /// Number of hash buckets `B` used in sublinear mode (or `len` in full-FFT fallback).
    #[must_use]
    #[inline]
    pub const fn bucket_count(&self) -> usize {
        match &self.inner {
            SparseFftInner::Sublinear { bucket_count, .. } => *bucket_count,
            SparseFftInner::FullFallback { .. } => self.len,
        }
    }

    /// Dolph–Chebyshev flat-window time support `W` (or `len` in full-FFT fallback).
    #[must_use]
    #[inline]
    pub fn window_len(&self) -> usize {
        match &self.inner {
            SparseFftInner::Sublinear { window, .. } => window.len(),
            SparseFftInner::FullFallback { .. } => self.len,
        }
    }

    /// Number of randomized modular-permutation hash rounds (or `1` in full-FFT fallback).
    #[must_use]
    #[inline]
    pub fn num_rounds(&self) -> usize {
        match &self.inner {
            SparseFftInner::Sublinear { sigmas, .. } => sigmas.len(),
            SparseFftInner::FullFallback { .. } => 1,
        }
    }

    /// Scratch memory requirement for strictly zero-allocation execution via
    /// [`Self::forward_into_with_stack`] and [`Self::forward_real_into_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> dyn_stack::StackReq {
        use dyn_stack::StackReq;

        match &self.inner {
            SparseFftInner::Sublinear {
                bucket_count,
                sigmas,
                fft_b,
                max_found,
                ..
            } => {
                let r = sigmas.len();
                let rb = r * *bucket_count;

                StackReq::new::<Complex<f64>>(rb)
                    .and(StackReq::new::<Complex<f64>>(rb))
                    .and(StackReq::new::<Complex<f64>>(*bucket_count))
                    .and(StackReq::new::<Complex<f64>>(*bucket_count))
                    .and(StackReq::new::<(usize, usize, f64)>(rb))
                    .and(StackReq::new::<usize>(*max_found))
                    .and(StackReq::new::<Complex<f64>>(*max_found))
                    .and(fft_b.scratch_req())
            }
            SparseFftInner::FullFallback { full_plan, .. } => StackReq::new::<Complex<F>>(self.len)
                .and(StackReq::new::<(usize, f64)>(self.len))
                .and(full_plan.scratch_req()),
        }
    }

    /// Evaluate the exact complex Dolph–Chebyshev flat-window frequency response `G(delta)` to
    /// `< 1e-14` using 6-point Lagrange interpolation over the precomputed `G_real` LUT.
    #[inline]
    fn eval_filter(g_real_lut: &[f64], n_lut: usize, u0: f64, delta: f64) -> Complex<f64> {
        let x = delta.abs() * (n_lut as f64);
        let len = g_real_lut.len();

        if len < 6 || x >= ((len - 3) as f64) {
            return Complex::new(0.0, 0.0);
        }

        let base = ((x as isize) - 2).clamp(0, (len - 6) as isize) as usize;
        let t = x - (base as f64);

        // 6-point uniform-grid Lagrange basis at nodes 0, 1, 2, 3, 4, 5.
        let t0 = t;
        let t1 = t - 1.0;
        let t2 = t - 2.0;
        let t3 = t - 3.0;
        let t4 = t - 4.0;
        let t5 = t - 5.0;

        let l0 = (t1 * t2 * t3 * t4 * t5) * (-1.0 / 120.0);
        let l1 = (t0 * t2 * t3 * t4 * t5) * (1.0 / 24.0);
        let l2 = (t0 * t1 * t3 * t4 * t5) * (-1.0 / 12.0);
        let l3 = (t0 * t1 * t2 * t4 * t5) * (1.0 / 12.0);
        let l4 = (t0 * t1 * t2 * t3 * t5) * (-1.0 / 24.0);
        let l5 = (t0 * t1 * t2 * t3 * t4) * (1.0 / 120.0);

        let g_re = g_real_lut[base] * l0
            + g_real_lut[base + 1] * l1
            + g_real_lut[base + 2] * l2
            + g_real_lut[base + 3] * l3
            + g_real_lut[base + 4] * l4
            + g_real_lut[base + 5] * l5;

        let phase_pi = 2.0 * u0 * delta;
        let (s, c) = phase_pi.sin_cos_pi();
        Complex::new(g_re * c, g_re * s)
    }

    #[allow(clippy::too_many_arguments)]
    fn peel_tone(
        f_hat: usize,
        delta_x: Complex<f64>,
        n: usize,
        b_cnt: usize,
        peel_radius: usize,
        sigmas: &[usize],
        taus: &[usize],
        g_real_lut: &[f64],
        n_lut: usize,
        u0: f64,
        y0: &mut [Complex<f64>],
        y1: &mut [Complex<f64>],
    ) {
        let inv_n = 1.0 / (n as f64);
        let b_mask = b_cnt - 1;
        let b_f64 = b_cnt as f64;
        let step_phase = exp_pos_phase(f_hat, 1, n);
        let rad = peel_radius as isize;

        for (rr, (&sigma, &tau)) in sigmas.iter().zip(taus.iter()).enumerate() {
            let (hb, delta0) = bucket_and_delta(f_hat, sigma, n, b_cnt);
            let ph0 = exp_pos_phase(f_hat, tau, n);
            let base_c0 = delta_x * ph0 * inv_n;
            let base_c1 = base_c0 * step_phase;
            let row = rr * b_cnt;

            for db in -rad..=rad {
                let bb = ((hb as isize + db) as usize) & b_mask;
                let delta_b = delta0 - (db as f64) / b_f64;
                let gv = Self::eval_filter(g_real_lut, n_lut, u0, delta_b);

                y0[row + bb] -= base_c0 * gv;
                y1[row + bb] -= base_c1 * gv;
            }
        }
    }

    fn execute_sublinear_core(
        &self,
        mut sample_at: impl FnMut(usize) -> Complex<f64>,
        out_bins: &mut [SparseFftBin<F>],
        stack: &mut dyn_stack::MemStack,
    ) -> Result<usize, SpectralError> {
        let SparseFftInner::Sublinear {
            bucket_count,
            window,
            u0,
            g_real_lut,
            n_lut,
            sigmas,
            taus,
            fft_b,
            peel_radius,
            max_found,
            threshold_ratio,
        } = &self.inner
        else {
            unreachable!("execute_sublinear_core called only in Sublinear mode");
        };

        let n = self.len;
        let b_cnt = *bucket_count;
        let r_cnt = sigmas.len();
        let rb = r_cnt * b_cnt;
        let mask = n - 1;
        let b_mask = b_cnt - 1;
        let zero = Complex::new(0.0_f64, 0.0_f64);

        let (mut y0, stack) = stack.make_with(rb, |_| zero);
        let (mut y1, stack) = stack.make_with(rb, |_| zero);
        let (mut fold0, stack) = stack.make_with(b_cnt, |_| zero);
        let (mut fold1, stack) = stack.make_with(b_cnt, |_| zero);
        let (mut cands, stack) = stack.make_with(rb, |_| (0usize, 0usize, 0.0_f64));
        let (mut found_idx, stack) = stack.make_with(*max_found, |_| 0usize);
        let (mut found_val, sub_stack) = stack.make_with(*max_found, |_| zero);

        // 1. Sublinear modular permutation + Dolph–Chebyshev flat-window folding + B-point FFTs.
        for r in 0..r_cnt {
            fold0.fill(zero);
            fold1.fill(zero);

            let sigma = sigmas[r];
            let mut idx = taus[r];

            for (u, &gu) in window.iter().enumerate() {
                let idx1 = (idx + 1) & mask;
                let m = u & b_mask;
                let x0 = sample_at(idx);
                let x1 = sample_at(idx1);

                fold0[m].re += gu * x0.re;
                fold0[m].im += gu * x0.im;
                fold1[m].re += gu * x1.re;
                fold1[m].im += gu * x1.im;

                idx = (idx + sigma) & mask;
            }

            fft_b.forward_with_stack(&mut fold0[..b_cnt], sub_stack)?;
            fft_b.forward_with_stack(&mut fold1[..b_cnt], sub_stack)?;

            y0[r * b_cnt..(r + 1) * b_cnt].copy_from_slice(&fold0[..b_cnt]);
            y1[r * b_cnt..(r + 1) * b_cnt].copy_from_slice(&fold1[..b_cnt]);
        }

        let mut peak_mag2 = 0.0_f64;
        for &v in y0.iter() {
            peak_mag2 = peak_mag2.max(v.norm_sqr());
        }

        if peak_mag2 <= 1e-60 {
            return Ok(0);
        }

        let peak_mag = peak_mag2.sqrt();
        let abs_thresh = peak_mag * *threshold_ratio;
        let abs_thresh2 = abs_thresh * abs_thresh;
        let n_f64 = n as f64;
        let inv_n = 1.0 / n_f64;
        let mut found = 0usize;

        // 2. Iterative multi-bin singleton location, cross-round verification, and peeling.
        //    Runs strict cross-round consensus (`>= 2` agreeing rounds) first, and falls back to
        //    a tight single-round singleton check (`ratio_tol = 0.005`) whenever strict peeling
        //    stalls on a remaining collision cycle.
        let mut relaxed = false;

        for _sweep in 0..32usize {
            let mut n_cands = 0usize;
            for rr in 0..r_cnt {
                let row = rr * b_cnt;
                for bb in 0..b_cnt {
                    let m2 = y0[row + bb].norm_sqr();
                    if m2 >= abs_thresh2 {
                        cands[n_cands] = (rr, bb, m2);
                        n_cands += 1;
                    }
                }
            }

            if n_cands == 0 {
                break;
            }

            cands[..n_cands].sort_unstable_by(|a, b| b.2.total_cmp(&a.2));

            let mut progress = false;
            let ratio_tol = if relaxed { 0.005 } else { 0.06 };

            for &(rr, bb, _) in &cands[..n_cands] {
                let v0 = y0[rr * b_cnt + bb];
                let v1 = y1[rr * b_cnt + bb];
                let m0 = v0.norm_sqr().sqrt();
                let m1 = v1.norm_sqr().sqrt();

                if m0 < abs_thresh || (m1 - m0).abs() > ratio_tol * m0 {
                    continue;
                }

                // Exact integer frequency location from adjacent-shift phase ratio `Y1 / Y0 = e^{+i 2pi f / N}`.
                let prod_re = v1.re * v0.re + v1.im * v0.im;
                let prod_im = v1.im * v0.re - v1.re * v0.im;
                let angle = prod_im.atan2(prod_re);
                let f_signed = ((angle / TAU) * n_f64).round() as i64;
                let f_hat = f_signed.rem_euclid(n as i64) as usize;

                // Must hash back into this exact peak home bucket `bb`.
                let (hb, delta) = bucket_and_delta(f_hat, sigmas[rr], n, b_cnt);
                if hb != bb {
                    continue;
                }

                let gv = Self::eval_filter(g_real_lut, *n_lut, *u0, delta);
                let gv_n2 = gv.norm_sqr();
                if gv_n2 < 0.20 {
                    continue;
                }

                let ph0 = exp_pos_phase(f_hat, taus[rr], n);
                let denom = gv * ph0;
                let x_hat = (v0 * n_f64) / denom;

                // Cross-round consistency & energy reduction verification (rejects collision phantoms).
                let step_ph = exp_pos_phase(f_hat, 1, n);
                let mut agree_rounds = 0usize;
                let mut energy_before = 0.0_f64;
                let mut energy_after = 0.0_f64;

                for (r_chk, (&sig_c, &tau_c)) in sigmas.iter().zip(taus.iter()).enumerate() {
                    let (hb_c, d_c) = bucket_and_delta(f_hat, sig_c, n, b_cnt);
                    let gv_c = Self::eval_filter(g_real_lut, *n_lut, *u0, d_c);
                    let p0 = x_hat * exp_pos_phase(f_hat, tau_c, n) * gv_c * inv_n;
                    let p1 = p0 * step_ph;

                    let cur0 = y0[r_chk * b_cnt + hb_c];
                    let cur1 = y1[r_chk * b_cnt + hb_c];
                    let rem0 = cur0 - p0;
                    let rem1 = cur1 - p1;

                    let p_e = p0.norm_sqr() + p1.norm_sqr();
                    let rem_e = rem0.norm_sqr() + rem1.norm_sqr();
                    let cur_e = cur0.norm_sqr() + cur1.norm_sqr();

                    energy_before += cur_e;
                    energy_after += rem_e;

                    if rem_e <= 0.30 * p_e {
                        agree_rounds += 1;
                    }
                }

                let min_agree = if r_cnt >= 2 { 2 } else { 1 };
                let accepted = if !relaxed {
                    agree_rounds >= min_agree && energy_after < 0.90 * energy_before
                } else {
                    agree_rounds >= 1 && energy_after < 0.85 * energy_before
                };

                if !accepted {
                    continue;
                }

                // Merge into found set (or insert) and peel from all R hash rounds.
                if let Some(pos) = found_idx[..found].iter().position(|&idx| idx == f_hat) {
                    found_val[pos] += x_hat;
                } else if found < *max_found {
                    found_idx[found] = f_hat;
                    found_val[found] = x_hat;
                    found += 1;
                } else {
                    continue;
                }

                Self::peel_tone(
                    f_hat,
                    x_hat,
                    n,
                    b_cnt,
                    *peel_radius,
                    sigmas,
                    taus,
                    g_real_lut,
                    *n_lut,
                    *u0,
                    &mut y0[..rb],
                    &mut y1[..rb],
                );
                progress = true;
            }

            if progress {
                relaxed = false;
            } else if !relaxed {
                relaxed = true;
            } else {
                break;
            }
        }

        // 3. Cyclic residual polishing across all R rounds -> drives amplitude error to `<= 1e-13`.
        if found > 0 {
            let inv_r = 1.0 / (r_cnt as f64);

            for _ in 0..3 {
                let mut max_delta2 = 0.0_f64;

                for j in 0..found {
                    let f_j = found_idx[j];
                    let mut delta_sum = zero;

                    for (rr, (&sig, &tau)) in sigmas.iter().zip(taus.iter()).enumerate() {
                        let (hb, d) = bucket_and_delta(f_j, sig, n, b_cnt);
                        let gv = Self::eval_filter(g_real_lut, *n_lut, *u0, d);
                        let denom = gv * exp_pos_phase(f_j, tau, n);
                        let residual_est = (y0[rr * b_cnt + hb] * n_f64) / denom;
                        delta_sum += residual_est;
                    }

                    let delta_x = delta_sum * inv_r;
                    max_delta2 = max_delta2.max(delta_x.norm_sqr());

                    if delta_x.norm_sqr() > 0.0 {
                        found_val[j] += delta_x;
                        Self::peel_tone(
                            f_j,
                            delta_x,
                            n,
                            b_cnt,
                            *peel_radius,
                            sigmas,
                            taus,
                            g_real_lut,
                            *n_lut,
                            *u0,
                            &mut y0[..rb],
                            &mut y1[..rb],
                        );
                    }
                }

                if max_delta2 <= 1e-28 * peak_mag2 * n_f64 * n_f64 {
                    break;
                }
            }
        }

        // 4. Prune sub-threshold tones, keep strongest `<= out_bins.len()`, sort by ascending bin index.
        let mut keep_n = 0usize;
        let final_thresh = peak_mag * n_f64 * *threshold_ratio * 0.5;
        let final_thresh2 = final_thresh * final_thresh;

        for j in 0..found {
            if found_val[j].norm_sqr() >= final_thresh2 {
                found_idx[keep_n] = found_idx[j];
                found_val[keep_n] = found_val[j];
                keep_n += 1;
            }
        }

        let out_cap = out_bins.len();
        if keep_n <= out_cap {
            for i in 0..keep_n {
                out_bins[i] = SparseFftBin {
                    index: found_idx[i],
                    value: Complex::new(F::from_f64(found_val[i].re), F::from_f64(found_val[i].im)),
                };
            }
            out_bins[..keep_n].sort_unstable_by_key(|b| b.index);
            Ok(keep_n)
        } else {
            // Retain top `out_cap` strongest bins without heap allocation using `cands` scratch.
            for i in 0..keep_n {
                cands[i] = (found_idx[i], i, found_val[i].norm_sqr());
            }
            cands[..keep_n].sort_unstable_by(|a, b| b.2.total_cmp(&a.2));

            for i in 0..out_cap {
                let src = cands[i].1;
                out_bins[i] = SparseFftBin {
                    index: found_idx[src],
                    value: Complex::new(
                        F::from_f64(found_val[src].re),
                        F::from_f64(found_val[src].im),
                    ),
                };
            }
            out_bins[..out_cap].sort_unstable_by_key(|b| b.index);
            Ok(out_cap)
        }
    }

    /// Execute sublinear Sparse FFT on a complex uniform-grid signal `input` (`len == self.len()`),
    /// writing recovered bins sorted by ascending `index` into `out_bins` using `stack` with
    /// strictly **zero heap allocations**. Returns the number of recovered bins written.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.len()`, or
    /// [`SpectralError::Fft`] (`ScratchTooSmall`) if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn forward_into_with_stack(
        &self,
        input: &[Complex<F>],
        out_bins: &mut [SparseFftBin<F>],
        stack: &mut dyn_stack::MemStack,
    ) -> Result<usize, SpectralError> {
        if input.len() != self.len {
            return Err(SpectralError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        crate::check_stack(stack, self.scratch_req())?;

        if out_bins.is_empty() {
            return Ok(0);
        }

        match &self.inner {
            SparseFftInner::Sublinear { .. } => self.execute_sublinear_core(
                |idx| Complex::new(input[idx].re.to_f64(), input[idx].im.to_f64()),
                out_bins,
                stack,
            ),
            SparseFftInner::FullFallback {
                full_plan,
                threshold_ratio,
            } => {
                let (mut work, stack) = stack.make_with(self.len, |i| input[i]);
                let (mut ranked, sub_stack) = stack.make_with(self.len, |_| (0usize, 0.0_f64));
                full_plan.forward_with_stack(&mut work[..self.len], sub_stack)?;

                let mut peak2 = 0.0_f64;
                for (i, &z) in work.iter().enumerate() {
                    let re = z.re.to_f64();
                    let im = z.im.to_f64();
                    let m2 = re * re + im * im;
                    peak2 = peak2.max(m2);
                    ranked[i] = (i, m2);
                }

                if peak2 <= 1e-60 {
                    return Ok(0);
                }

                let floor2 = peak2 * (*threshold_ratio) * (*threshold_ratio);
                let mut count = 0usize;
                for i in 0..self.len {
                    if ranked[i].1 >= floor2 {
                        ranked[count] = ranked[i];
                        count += 1;
                    }
                }

                ranked[..count].sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                let keep = count.min(self.sparsity).min(out_bins.len());

                for i in 0..keep {
                    let idx = ranked[i].0;
                    out_bins[i] = SparseFftBin {
                        index: idx,
                        value: work[idx],
                    };
                }
                out_bins[..keep].sort_unstable_by_key(|b| b.index);
                Ok(keep)
            }
        }
    }

    /// Execute sublinear Sparse FFT on a complex uniform-grid signal `input` reusing `ws`
    /// (zero warm-loop heap allocations).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward_into_with(
        &self,
        input: &[Complex<F>],
        out_bins: &mut [SparseFftBin<F>],
        ws: &mut FftWorkspace,
    ) -> Result<usize, SpectralError> {
        let stack = ws.stack_for(self.scratch_req());
        self.forward_into_with_stack(input, out_bins, stack)
    }

    /// Execute sublinear Sparse FFT on a real uniform-grid signal `input` (`len == self.len()`)
    /// using `stack` with strictly zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.len()`, or
    /// [`SpectralError::Fft`] (`ScratchTooSmall`) if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn forward_real_into_with_stack(
        &self,
        input: &[F],
        out_bins: &mut [SparseFftBin<F>],
        stack: &mut dyn_stack::MemStack,
    ) -> Result<usize, SpectralError> {
        if input.len() != self.len {
            return Err(SpectralError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        crate::check_stack(stack, self.scratch_req())?;

        if out_bins.is_empty() {
            return Ok(0);
        }

        match &self.inner {
            SparseFftInner::Sublinear { .. } => self.execute_sublinear_core(
                |idx| Complex::new(input[idx].to_f64(), 0.0),
                out_bins,
                stack,
            ),
            SparseFftInner::FullFallback {
                full_plan,
                threshold_ratio,
            } => {
                let (mut work, stack) =
                    stack.make_with(self.len, |i| Complex::new(input[i], F::ZERO));
                let (mut ranked, sub_stack) = stack.make_with(self.len, |_| (0usize, 0.0_f64));
                full_plan.forward_with_stack(&mut work[..self.len], sub_stack)?;

                let mut peak2 = 0.0_f64;
                for (i, &z) in work.iter().enumerate() {
                    let re = z.re.to_f64();
                    let im = z.im.to_f64();
                    let m2 = re * re + im * im;
                    peak2 = peak2.max(m2);
                    ranked[i] = (i, m2);
                }

                if peak2 <= 1e-60 {
                    return Ok(0);
                }

                let floor2 = peak2 * (*threshold_ratio) * (*threshold_ratio);
                let mut count = 0usize;
                for i in 0..self.len {
                    if ranked[i].1 >= floor2 {
                        ranked[count] = ranked[i];
                        count += 1;
                    }
                }

                ranked[..count].sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                let keep = count.min(self.sparsity).min(out_bins.len());

                for i in 0..keep {
                    let idx = ranked[i].0;
                    out_bins[i] = SparseFftBin {
                        index: idx,
                        value: work[idx],
                    };
                }
                out_bins[..keep].sort_unstable_by_key(|b| b.index);
                Ok(keep)
            }
        }
    }

    /// Execute sublinear Sparse FFT on a real uniform-grid signal reusing `ws` (zero warm allocs).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward_real_into_with(
        &self,
        input: &[F],
        out_bins: &mut [SparseFftBin<F>],
        ws: &mut FftWorkspace,
    ) -> Result<usize, SpectralError> {
        let stack = ws.stack_for(self.scratch_req());
        self.forward_real_into_with_stack(input, out_bins, stack)
    }

    /// Convenience allocating Sparse FFT returning recovered [`SparseFftBin`]s sorted by ascending
    /// bin index.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward_with(
        &self,
        input: &[Complex<F>],
        ws: &mut FftWorkspace,
    ) -> Result<Vec<SparseFftBin<F>>, SpectralError> {
        let cap = (self.sparsity * 2).min(self.len);
        let mut out = vec![
            SparseFftBin {
                index: 0,
                value: Complex::new(F::ZERO, F::ZERO),
            };
            cap
        ];
        let found = self.forward_into_with(input, &mut out, ws)?;
        out.truncate(found);
        Ok(out)
    }

    /// Convenience allocating Sparse FFT on complex input.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward(&self, input: &[Complex<F>]) -> Result<Vec<SparseFftBin<F>>, SpectralError> {
        let mut ws = FftWorkspace::new();
        self.forward_with(input, &mut ws)
    }

    /// Convenience allocating Sparse FFT on real input.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward_real(&self, input: &[F]) -> Result<Vec<SparseFftBin<F>>, SpectralError> {
        let cap = (self.sparsity * 2).min(self.len);
        let mut out = vec![
            SparseFftBin {
                index: 0,
                value: Complex::new(F::ZERO, F::ZERO),
            };
            cap
        ];
        let mut ws = FftWorkspace::new();
        let found = self.forward_real_into_with(input, &mut out, &mut ws)?;
        out.truncate(found);
        Ok(out)
    }
}

#[cfg(test)]
mod sfft_tests {
    use super::*;
    use furrier_core::{Complex64, FftPlan};

    fn synth_k_sparse(n: usize, tones: &[(usize, Complex64)]) -> Vec<Complex64> {
        let inv_n = 1.0 / (n as f64);
        let mut x = vec![Complex64::new(0.0, 0.0); n];

        for (idx, slot) in x.iter_mut().enumerate() {
            let mut acc = Complex64::new(0.0, 0.0);
            for &(f, amp) in tones {
                let km = (f.wrapping_mul(idx)) & (n - 1);
                let angle_pi = (2.0 * (km as f64)) / (n as f64);
                let (s, c) = angle_pi.sin_cos_pi();
                acc += amp * Complex64::new(c, s);
            }
            *slot = acc * inv_n;
        }

        x
    }

    #[test]
    fn sparse_fft_dolph_chebyshev_recovers_gt_99_9_percent_tones_to_sub_1e10() {
        let n = 65_536usize;
        let k = 16usize;
        let trials = 100usize;
        let plan = SparseFftPlan::<f64>::new(n, SparseFftConfig::new(k)).unwrap();
        assert!(plan.is_sublinear());

        let mut ws = FftWorkspace::new();
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut total_tones = 0usize;
        let mut recovered_exact = 0usize;
        let mut max_amp_err = 0.0_f64;

        // Fast synthetic generation using inverse FftPlan for 100 trials at N = 65536!
        let ifft = FftPlan::<f64>::new(n).unwrap();
        let mut spec = vec![Complex64::new(0.0, 0.0); n];
        let mut out_bins = vec![
            SparseFftBin {
                index: 0,
                value: Complex64::new(0.0, 0.0),
            };
            k * 2
        ];

        for _ in 0..trials {
            spec.fill(Complex64::new(0.0, 0.0));
            let mut truth: Vec<(usize, Complex64)> = Vec::with_capacity(k);

            while truth.len() < k {
                let f = (splitmix64_next(&mut rng) as usize) & (n - 1);
                if truth.iter().any(|&(tf, _)| tf == f) {
                    continue;
                }
                let u1 = ((splitmix64_next(&mut rng) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                let u2 = ((splitmix64_next(&mut rng) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                let mag = 0.25 + 1.75 * u1;
                let (s, c) = (2.0 * u2).sin_cos_pi();
                let amp = Complex64::new(mag * c * (n as f64), mag * s * (n as f64));
                spec[f] = amp;
                truth.push((f, amp));
            }
            truth.sort_by_key(|t| t.0);

            ifft.inverse_normalized_with(&mut spec, &mut ws).unwrap();
            let got_n = plan
                .forward_into_with(&spec, &mut out_bins, &mut ws)
                .unwrap();

            for &(tf, tamp) in &truth {
                total_tones += 1;
                if let Some(found) = out_bins[..got_n].iter().find(|b| b.index == tf) {
                    let rel = (found.value - tamp).norm() / tamp.norm();
                    max_amp_err = max_amp_err.max(rel);
                    if rel <= 1e-10 {
                        recovered_exact += 1;
                    }
                }
            }
        }

        let rate = (recovered_exact as f64) / (total_tones as f64);
        assert!(
            rate > 0.999,
            "sFFT recovery rate {:.4}% ({recovered_exact}/{total_tones}) <= 99.9%",
            rate * 100.0
        );
        assert!(
            max_amp_err <= 1e-10,
            "sFFT max relative amplitude error {max_amp_err:.3e} > 1e-10"
        );

        // Verify k = 32 sparse recovery at N = 2^18 (262,144) across randomized trials (> 99.9%).
        let n18 = 1usize << 18;
        let k32 = 32usize;
        let plan18 = SparseFftPlan::<f64>::new(n18, SparseFftConfig::new(k32)).unwrap();
        assert!(plan18.is_sublinear());

        let ifft18 = FftPlan::<f64>::new(n18).unwrap();
        let mut spec18 = vec![Complex64::new(0.0, 0.0); n18];
        let mut out32 = vec![
            SparseFftBin {
                index: 0,
                value: Complex64::new(0.0, 0.0),
            };
            k32 * 2
        ];

        let mut total32 = 0usize;
        let mut exact32 = 0usize;
        let mut max_err32 = 0.0_f64;

        for _ in 0..32usize {
            spec18.fill(Complex64::new(0.0, 0.0));
            let mut truth: Vec<(usize, Complex64)> = Vec::with_capacity(k32);

            while truth.len() < k32 {
                let f = (splitmix64_next(&mut rng) as usize) & (n18 - 1);
                if truth.iter().any(|&(tf, _)| tf == f) {
                    continue;
                }
                let u1 = ((splitmix64_next(&mut rng) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                let u2 = ((splitmix64_next(&mut rng) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                let mag = 0.2 + 2.0 * u1;
                let (s, c) = (2.0 * u2).sin_cos_pi();
                let amp = Complex64::new(mag * c * (n18 as f64), mag * s * (n18 as f64));
                spec18[f] = amp;
                truth.push((f, amp));
            }

            ifft18
                .inverse_normalized_with(&mut spec18, &mut ws)
                .unwrap();
            let got_n = plan18
                .forward_into_with(&spec18, &mut out32, &mut ws)
                .unwrap();

            for &(tf, tamp) in &truth {
                total32 += 1;
                if let Some(found) = out32[..got_n].iter().find(|b| b.index == tf) {
                    let rel = (found.value - tamp).norm() / tamp.norm();
                    max_err32 = max_err32.max(rel);
                    if rel <= 1e-10 {
                        exact32 += 1;
                    }
                }
            }
        }

        let rate32 = (exact32 as f64) / (total32 as f64);
        assert!(
            rate32 > 0.999,
            "sFFT (N=2^18, k=32) recovery rate {:.4}% ({exact32}/{total32}) <= 99.9%",
            rate32 * 100.0
        );
        assert!(
            max_err32 <= 1e-10,
            "sFFT (N=2^18, k=32) max amp error {max_err32:.3e} > 1e-10"
        );

        // Also check real-signal & small-N fallback paths.
        let small_plan = SparseFftPlan::<f64>::new(256, SparseFftConfig::new(4)).unwrap();
        assert!(!small_plan.is_sublinear());
        let small_tones = [
            (7usize, Complex64::new(128.0, -64.0)),
            (193, Complex64::new(-80.0, 40.0)),
        ];
        let small_x = synth_k_sparse(256, &small_tones);
        let small_got = small_plan.forward(&small_x).unwrap();
        assert_eq!(small_got.len(), 2);
        for (&g, &(tf, tamp)) in small_got.iter().zip(small_tones.iter()) {
            assert_eq!(g.index, tf);
            assert!((g.value - tamp).norm() / tamp.norm() < 1e-13);
        }

        // Real cosine capture at N = 65536.
        let f_cos = 12_345usize;
        let real_x: Vec<f64> = (0..n)
            .map(|i| {
                let km = (f_cos * i) & (n - 1);
                let (s, c) = ((2.0 * (km as f64)) / (n as f64)).sin_cos_pi();
                let _ = s;
                2.5 * c
            })
            .collect();
        let real_got = plan.forward_real(&real_x).unwrap();
        assert_eq!(real_got.len(), 2);
        assert_eq!(real_got[0].index, f_cos);
        assert_eq!(real_got[1].index, n - f_cos);
        let expected_amp = 1.25 * (n as f64);
        assert!((real_got[0].value.re - expected_amp).abs() / expected_amp < 1e-11);
        assert!((real_got[1].value.re - expected_amp).abs() / expected_amp < 1e-11);
    }

    #[cfg(feature = "std")]
    #[test]
    #[ignore = "manual release benchmark comparing sublinear SparseFftPlan vs full FftPlan<f64>"]
    fn bench_sparse_fft_vs_full_fft() {
        extern crate std;
        use std::time::Instant;

        fn median_ms(iters: usize, mut f: impl FnMut()) -> f64 {
            for _ in 0..2 {
                f();
            }

            let mut times = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                for _ in 0..iters {
                    f();
                }
                times.push(t0.elapsed().as_secs_f64() * 1e3 / (iters as f64));
            }
            times.sort_by(f64::total_cmp);
            times[3]
        }

        let mut ws = FftWorkspace::new();

        for &(log2_n, k) in &[(18usize, 16usize), (18, 32), (20, 16), (20, 32)] {
            let n = 1usize << log2_n;
            let full_plan = FftPlan::<f64>::new(n).unwrap();
            let sfft_plan = SparseFftPlan::<f64>::new(n, SparseFftConfig::new(k)).unwrap();
            assert!(sfft_plan.is_sublinear());

            let mut rng = 0xDEAD_BEEF_1234_5678u64 ^ (n as u64);
            let mut signal = vec![Complex64::new(0.0, 0.0); n];
            let mut truth = Vec::with_capacity(k);
            while truth.len() < k {
                let f = (splitmix64_next(&mut rng) as usize) & (n - 1);
                if truth.iter().any(|&(tf, _)| tf == f) {
                    continue;
                }
                let amp = Complex64::new((n as f64) * 1.1, -(n as f64) * 0.4);
                signal[f] = amp;
                truth.push((f, amp));
            }
            full_plan
                .inverse_normalized_with(&mut signal, &mut ws)
                .unwrap();

            let mut full_work = signal.clone();
            let mut out_bins = vec![
                SparseFftBin {
                    index: 0,
                    value: Complex64::new(0.0, 0.0),
                };
                k * 2
            ];

            let found = sfft_plan
                .forward_into_with(&signal, &mut out_bins, &mut ws)
                .unwrap();
            assert_eq!(found, k, "expected exact {k} tones at N=2^{log2_n}");

            let full_iters = if log2_n >= 20 { 3 } else { 8 };
            let sfft_iters = 20;
            let full_ms = median_ms(full_iters, || {
                full_work.copy_from_slice(&signal);
                full_plan.forward_with(&mut full_work, &mut ws).unwrap();
            });
            let sfft_ms = median_ms(sfft_iters, || {
                let _ = sfft_plan
                    .forward_into_with(&signal, &mut out_bins, &mut ws)
                    .unwrap();
            });

            std::println!(
                "sFFT N=2^{log2_n} (k={k:2}, B={:3}, W={:4}): full={full_ms:7.3}ms  sFFT={sfft_ms:6.3}ms  speedup={:5.1}x",
                sfft_plan.bucket_count(),
                sfft_plan.window_len(),
                full_ms / sfft_ms
            );
        }
    }
}
