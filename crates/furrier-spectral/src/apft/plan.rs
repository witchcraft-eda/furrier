//! Conditioned Almost-Periodic Fourier Transform (`ApftPlan`) implementation.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use broomstick_complex::{Complex, Complex64};
use broomstick_core::{Elementary, Float};
use dyn_stack::{MemBuffer, MemStack, StackReq};
use furrier_core::FftWorkspace;

use crate::{SpectralError, check_stack};

use super::linalg::{
    eval_basis_row, exact_phase_cos_sin, householder_qr_pinv, splitmix64_unit,
    triangular_singular_extrema,
};
use super::selection::{ToneEnumAcc, ToneEnumCtx, enumerate_apft_tones, select_kundert_samples};
use super::{ApftAliasingReport, ApftConfig, ApftToneInfo, ApftTruncation, FRAC_1_SQRT_2, SQRT_2};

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
            ToneEnumCtx {
                freqs_hz: &config.freqs_hz,
                harmonics: &harms_i32,
                truncation: config.truncation,
                eps,
            },
            ToneEnumAcc {
                l1: 0.0,
                hc: 1.0,
                order: 0,
            },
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
        const BLOCK: usize = 8;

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

        if batch == 0 {
            return Ok(());
        }

        let m = self.num_real_coeffs();
        let req = StackReq::new::<f64>(m * BLOCK);
        let stack = workspace.stack_for(req);
        let (mut u_blk, _) = stack.make_with(m * BLOCK, |_| 0.0_f64);

        let mut b0 = 0usize;

        while b0 < batch {
            let lanes = (batch - b0).min(BLOCK);

            for l in 0..lanes {
                let sp = &specs[(b0 + l) * h..(b0 + l + 1) * h];
                let u = &mut u_blk[l * m..(l + 1) * m];
                u[0] = sp[0].re.to_f64();
                for k in 1..h {
                    u[2 * k - 1] = SQRT_2 * sp[k].re.to_f64();
                    u[2 * k] = SQRT_2 * sp[k].im.to_f64();
                }
            }

            if lanes == BLOCK {
                for n in 0..ns {
                    let row = &self.inverse_mat[n * m..(n + 1) * m];
                    let mut acc = [0.0_f64; BLOCK];

                    for (k, &a) in row.iter().enumerate() {
                        for l in 0..BLOCK {
                            acc[l] += a * u_blk[l * m + k];
                        }
                    }

                    for l in 0..BLOCK {
                        samples_out[(b0 + l) * ns + n] = F::from_f64(acc[l]);
                    }
                }
            } else {
                for n in 0..ns {
                    let row = &self.inverse_mat[n * m..(n + 1) * m];
                    for l in 0..lanes {
                        let u = &u_blk[l * m..(l + 1) * m];
                        let mut acc = 0.0_f64;
                        for (&a, &uk) in row.iter().zip(u.iter()) {
                            acc += a * uk;
                        }
                        samples_out[(b0 + l) * ns + n] = F::from_f64(acc);
                    }
                }
            }

            b0 += lanes;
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
        const BLOCK: usize = 8;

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

        if batch == 0 {
            return Ok(());
        }

        let req = StackReq::new::<f64>(ns * BLOCK);
        let stack = workspace.stack_for(req);
        let (mut x_blk, _) = stack.make_with(ns * BLOCK, |_| 0.0_f64);

        let mut b0 = 0usize;

        while b0 < batch {
            let lanes = (batch - b0).min(BLOCK);

            for l in 0..lanes {
                let src = &samples[(b0 + l) * ns..(b0 + l + 1) * ns];
                let dst = &mut x_blk[l * ns..(l + 1) * ns];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = s.to_f64();
                }
            }

            // DC row `r = 0`.
            let row0 = &self.forward_mat[..ns];
            for l in 0..lanes {
                let xl = &x_blk[l * ns..(l + 1) * ns];
                let mut acc = 0.0_f64;
                for (&a, &x) in row0.iter().zip(xl.iter()) {
                    acc += a * x;
                }
                specs_out[(b0 + l) * h] = Complex::new(F::from_f64(acc), F::ZERO);
            }

            // Positive harmonic pairs `(2k-1, 2k)`.
            for k in 1..h {
                let row_re = &self.forward_mat[(2 * k - 1) * ns..(2 * k) * ns];
                let row_im = &self.forward_mat[(2 * k) * ns..(2 * k + 1) * ns];

                if lanes == BLOCK {
                    let mut acc_re = [0.0_f64; BLOCK];
                    let mut acc_im = [0.0_f64; BLOCK];

                    for j in 0..ns {
                        let ar = row_re[j];
                        let ai = row_im[j];
                        for l in 0..BLOCK {
                            let xj = x_blk[l * ns + j];
                            acc_re[l] += ar * xj;
                            acc_im[l] += ai * xj;
                        }
                    }

                    for l in 0..BLOCK {
                        specs_out[(b0 + l) * h + k] = Complex::new(
                            F::from_f64(FRAC_1_SQRT_2 * acc_re[l]),
                            F::from_f64(FRAC_1_SQRT_2 * acc_im[l]),
                        );
                    }
                } else {
                    for l in 0..lanes {
                        let xl = &x_blk[l * ns..(l + 1) * ns];
                        let mut acc_re = 0.0_f64;
                        let mut acc_im = 0.0_f64;
                        for j in 0..ns {
                            let xj = xl[j];
                            acc_re += row_re[j] * xj;
                            acc_im += row_im[j] * xj;
                        }
                        specs_out[(b0 + l) * h + k] = Complex::new(
                            F::from_f64(FRAC_1_SQRT_2 * acc_re),
                            F::from_f64(FRAC_1_SQRT_2 * acc_im),
                        );
                    }
                }
            }

            b0 += lanes;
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
