//! AMD HIP GPU Almost-Periodic Fourier Transform ([`HipApftPlan`]) implementing the
//! Kundert–White–Sangiovanni-Vincentelli near-orthogonal APFT for widely spaced multi-tone
//! RF Harmonic Balance and Quasi-Periodic Steady-State (QPSS) simulations.
//!
//! Uses pure-Rust `f64` pivoted Modified Gram-Schmidt time-point selection and Householder QR
//! pseudoinverse (zero `gemmstone*` dependencies) on setup, stores coalesced column-major
//! transform matrices in GPU VRAM, and supports VRAM-resident [`HipCapturedPlan`] (`HipGraphExec`)
//! replay as well as 3-stream [`cauldrun_hip::HipTripleBufferedPipeline`] pinned-host streaming.
#![deny(unsafe_op_in_unsafe_fn)]

use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2, TAU};
use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::Complex;
use cauldrun_hip::{HipBuffer, HipContext, HipError, HipFlight, HipPipelineTelemetry};
use furrier_core::FftError;
use furrier_spectral::SpectralError;

use crate::HipFftError;
use crate::graph::{DispatchTarget, HipCapturedPlan};
use crate::kernels::{ApftBatchParams, GpuPrecision, PrecisionKernels};
use crate::plan1d::to_u32;
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

/// Golden-ratio conjugate `(sqrt(5) - 1) / 2` for deterministic low-discrepancy candidate times.
const PHI_INV: f64 = 0.618_033_988_749_894_9;

#[inline]
fn reduced_sin_cos(freq_hz: f64, t: f64) -> (f64, f64) {
    let cycles = freq_hz * t;
    let frac = cycles - cycles.round();
    (TAU * frac).sin_cos()
}

fn validate_frequencies(frequencies_hz: &[f64]) -> Result<(), HipFftError> {
    if frequencies_hz.is_empty() {
        return Err(FftError::ZeroLength.into());
    }
    if !frequencies_hz[0].is_finite() || frequencies_hz[0] != 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "frequencies_hz[0] (must be DC 0.0 Hz)".into(),
        }
        .into());
    }
    for i in 1..frequencies_hz.len() {
        let fi = frequencies_hz[i];
        if !fi.is_finite() || fi <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "frequencies_hz (positive finite frequencies required for tones k >= 1)"
                    .into(),
            }
            .into());
        }
        for &fj in &frequencies_hz[1..i] {
            if (fi - fj).abs() <= 1e-12 * fi.max(fj) {
                return Err(SpectralError::InvalidParameter {
                    message: "frequencies_hz (duplicate tone frequency)".into(),
                }
                .into());
            }
        }
    }
    Ok(())
}

fn fill_synthesis_row(frequencies_hz: &[f64], t: f64, row: &mut [f64]) {
    row[0] = 1.0;
    for (k, &fk) in frequencies_hz.iter().enumerate().skip(1) {
        let (s, c) = reduced_sin_cos(fk, t);
        row[2 * k - 1] = 2.0 * c;
        row[2 * k] = -2.0 * s;
    }
}

fn build_orthonormal_candidate_row(frequencies_hz: &[f64], t: f64) -> Vec<f64> {
    let m = 2 * frequencies_hz.len() - 1;
    let mut row = vec![0.0_f64; m];
    row[0] = 1.0;
    for (k, &fk) in frequencies_hz.iter().enumerate().skip(1) {
        let (s, c) = reduced_sin_cos(fk, t);
        row[2 * k - 1] = SQRT_2 * c;
        row[2 * k] = -SQRT_2 * s;
    }
    row
}

fn select_near_orthogonal_times(frequencies_hz: &[f64]) -> Vec<f64> {
    let k = frequencies_hz.len();
    let m = 2 * k - 1;
    if m == 1 {
        return vec![0.0];
    }

    let mut f_min = f64::INFINITY;
    let mut df_min = f64::INFINITY;
    for i in 1..k {
        f_min = f_min.min(frequencies_hz[i]);
        for j in (i + 1)..k {
            let df = (frequencies_hz[i] - frequencies_hz[j]).abs();
            if df > 0.0 {
                df_min = df_min.min(df);
            }
        }
    }
    let span = (4.0 / f_min).max(if df_min.is_finite() {
        4.0 / df_min
    } else {
        0.0
    });

    let n_cand = (12 * m).clamp(96, 4096);
    let mut cand_t = Vec::with_capacity(n_cand);
    let mut cand_rows: Vec<Vec<f64>> = Vec::with_capacity(n_cand);
    cand_t.push(0.0);
    cand_rows.push(build_orthonormal_candidate_row(frequencies_hz, 0.0));
    for i in 1..n_cand {
        let frac = ((i as f64) * PHI_INV).fract();
        let t = span * frac;
        cand_t.push(t);
        cand_rows.push(build_orthonormal_candidate_row(frequencies_hz, t));
    }

    let mut used = vec![false; n_cand];
    let mut selected_times = Vec::with_capacity(m);
    let mut q_basis: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut resid_norm2: Vec<f64> = cand_rows
        .iter()
        .map(|r| r.iter().map(|&v| v * v).sum::<f64>())
        .collect();

    for _step in 0..m {
        let mut best_idx = 0usize;
        let mut best_n2 = -1.0_f64;
        for idx in 0..n_cand {
            if !used[idx] && resid_norm2[idx] > best_n2 {
                best_n2 = resid_norm2[idx];
                best_idx = idx;
            }
        }
        used[best_idx] = true;
        selected_times.push(cand_t[best_idx]);

        let mut q = cand_rows[best_idx].clone();
        for _pass in 0..2 {
            for qb in &q_basis {
                let dot: f64 = q.iter().zip(qb.iter()).map(|(&a, &b)| a * b).sum();
                for (dst, &src) in q.iter_mut().zip(qb.iter()) {
                    *dst -= dot * src;
                }
            }
        }
        let nrm = q.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if nrm > 0.0 {
            let inv = 1.0 / nrm;
            for v in &mut q {
                *v *= inv;
            }
        }

        for idx in 0..n_cand {
            if !used[idx] {
                let r = &mut cand_rows[idx];
                let dot: f64 = r.iter().zip(q.iter()).map(|(&a, &b)| a * b).sum();
                let mut n2 = 0.0_f64;
                for (dst, &src) in r.iter_mut().zip(q.iter()) {
                    *dst -= dot * src;
                    n2 += *dst * *dst;
                }
                resid_norm2[idx] = n2;
            }
        }
        q_basis.push(q);
    }

    selected_times.sort_by(f64::total_cmp);
    selected_times
}

fn householder_qr_pseudoinverse(
    synth: &[f64],
    n: usize,
    m: usize,
) -> Result<(Vec<f64>, f64), HipFftError> {
    debug_assert_eq!(synth.len(), n * m);
    debug_assert!(n >= m && m >= 1);

    let mut r = vec![0.0_f64; n * m];
    for row in 0..n {
        for col in 0..m {
            r[col * n + row] = synth[row * m + col];
        }
    }

    let mut vs: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut taus: Vec<f64> = Vec::with_capacity(m);

    for k in 0..m {
        let mut norm2 = 0.0_f64;
        for row in k..n {
            let val = r[k * n + row];
            norm2 += val * val;
        }
        let norm = norm2.sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "sample_times (singular or rank-deficient APFT basis)".into(),
            }
            .into());
        }
        let x0 = r[k * n + k];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let mut v = vec![0.0_f64; n - k];
        v[0] = x0 - alpha;
        for row in (k + 1)..n {
            v[row - k] = r[k * n + row];
        }
        let v_norm2: f64 = v.iter().map(|&val| val * val).sum();
        let tau = if v_norm2 > 0.0 { 2.0 / v_norm2 } else { 0.0 };

        for col in k..m {
            let mut dot = 0.0_f64;
            for i in 0..(n - k) {
                dot += v[i] * r[col * n + k + i];
            }
            let s = tau * dot;
            for i in 0..(n - k) {
                r[col * n + k + i] -= s * v[i];
            }
        }
        vs.push(v);
        taus.push(tau);
    }

    let mut max_diag = 0.0_f64;
    let mut min_diag = f64::INFINITY;
    for k in 0..m {
        let d = r[k * n + k].abs();
        max_diag = max_diag.max(d);
        min_diag = min_diag.min(d);
    }
    if !max_diag.is_finite() || max_diag == 0.0 || min_diag <= 1e-12 * max_diag {
        return Err(SpectralError::InvalidParameter {
            message: "sample_times (ill-conditioned or rank-deficient APFT basis)".into(),
        }
        .into());
    }

    let mut analysis = vec![0.0_f64; m * n];
    let mut work = vec![0.0_f64; n];
    for j in 0..n {
        work.fill(0.0);
        work[j] = 1.0;
        for k in 0..m {
            let v = &vs[k];
            let tau = taus[k];
            let mut dot = 0.0_f64;
            for i in 0..(n - k) {
                dot += v[i] * work[k + i];
            }
            let s = tau * dot;
            for i in 0..(n - k) {
                work[k + i] -= s * v[i];
            }
        }
        for row in (0..m).rev() {
            let mut rhs = work[row];
            for col in (row + 1)..m {
                rhs -= r[col * n + row] * analysis[col * n + j];
            }
            analysis[row * n + j] = rhs / r[row * n + row];
        }
    }

    let mut s_norm1 = 0.0_f64;
    for col in 0..m {
        let mut col_sum = 0.0_f64;
        for row in 0..n {
            col_sum += synth[row * m + col].abs();
        }
        s_norm1 = s_norm1.max(col_sum);
    }
    let mut a_norm1 = 0.0_f64;
    for col in 0..n {
        let mut col_sum = 0.0_f64;
        for row in 0..m {
            col_sum += analysis[row * n + col].abs();
        }
        a_norm1 = a_norm1.max(col_sum);
    }
    let cond = s_norm1 * a_norm1;

    Ok((analysis, cond))
}

/// AMD HIP GPU Almost-Periodic Fourier Transform (APFT) plan for arbitrary multi-tone
/// incommensurate RF spectra.
///
/// Maps between a single-sided complex multi-tone spectrum `spec[0..K]` (with `spec[0]` DC real
/// and `x(t) = Re(spec[0]) + 2 * Re(sum_{k=1..K} spec[k] * exp(+i * 2*pi*f_k*t))`) and `N >= 2K - 1`
/// real time samples `samples[0..N]` at sample times `t_0, ..., t_{N-1}`.
pub struct HipApftPlan<S: HipScalar> {
    ctx: &'static HipContext,
    prec: GpuPrecision,
    frequencies_hz: Vec<f64>,
    sample_times: Vec<f64>,
    condition_number: f64,
    /// Coalesced `num_dof x num_samples` synthesis matrix in VRAM.
    dev_synth: HipBuffer,
    /// Coalesced `num_samples x num_dof` analysis matrix in VRAM.
    dev_analysis: HipBuffer,
    _marker: PhantomData<S>,
}

impl<S: HipScalar> fmt::Debug for HipApftPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipApftPlan")
            .field("scalar", &S::LABEL)
            .field("precision", &self.prec)
            .field("num_tones", &self.frequencies_hz.len())
            .field("num_samples", &self.sample_times.len())
            .field("condition_number", &self.condition_number)
            .finish()
    }
}

impl<S: HipScalar> HipApftPlan<S> {
    /// Construct an AMD HIP GPU APFT plan for `frequencies_hz` (`frequencies_hz[0] == 0.0`,
    /// followed by strictly positive distinct frequencies) using Kundert–White–Sangiovanni-Vincentelli
    /// near-orthogonal time-point selection and [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::Spectral`], [`HipFftError::ExceedsGpuLimit`],
    /// or [`HipFftError::Hip`].
    pub fn new(frequencies_hz: &[f64]) -> Result<Self, HipFftError> {
        Self::with_precision(frequencies_hz, HipFftPrecision::Auto)
    }

    /// Construct an AMD HIP GPU APFT plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(
        frequencies_hz: &[f64],
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, frequencies_hz, precision)
    }

    /// Construct an AMD HIP GPU APFT plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        frequencies_hz: &[f64],
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        validate_frequencies(frequencies_hz)?;
        let sample_times = select_near_orthogonal_times(frequencies_hz);
        Self::with_context_and_sample_times(ctx, frequencies_hz, &sample_times, precision)
    }

    /// Construct an AMD HIP GPU APFT plan with explicit caller-supplied `sample_times`
    /// (`sample_times.len() >= 2 * frequencies_hz.len() - 1`, using Householder QR least-squares
    /// analysis when oversampled).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] if `sample_times` has too few points, non-finite values,
    /// or produces an ill-conditioned / rank-deficient basis; or [`HipFftError::Hip`] if GPU setup
    /// fails.
    pub fn from_sample_times(
        frequencies_hz: &[f64],
        sample_times: &[f64],
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_sample_times(ctx, frequencies_hz, sample_times, precision)
    }

    /// Construct an AMD HIP GPU APFT plan bound to `ctx` with explicit `sample_times` and
    /// `precision`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::from_sample_times`].
    pub fn with_context_and_sample_times(
        ctx: &'static HipContext,
        frequencies_hz: &[f64],
        sample_times: &[f64],
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        validate_frequencies(frequencies_hz)?;
        let k = frequencies_hz.len();
        let m = 2 * k - 1;
        let n = sample_times.len();
        if n < m || sample_times.iter().any(|t| !t.is_finite()) {
            return Err(SpectralError::InvalidParameter {
                message: "sample_times (must be finite with length >= 2*K - 1)".into(),
            }
            .into());
        }
        let _ = to_u32(n)?;
        let _ = to_u32(m)?;
        let _ = to_u32(k)?;

        let mut synth = vec![0.0_f64; n * m];
        for (row_idx, &t) in sample_times.iter().enumerate() {
            fill_synthesis_row(
                frequencies_hz,
                t,
                &mut synth[row_idx * m..(row_idx + 1) * m],
            );
        }
        let (analysis, condition_number) = householder_qr_pseudoinverse(&synth, n, m)?;

        // Store coalesced column-major layouts in VRAM:
        // - synth_cm:    (m x n) so `apft_inverse_batch` reads `synth_cm[col * n + sample]` unit-stride
        // - analysis_cm: (n x m) so `apft_forward_batch` reads `analysis_cm[sample * m + dof]` coalesced
        let mut synth_cm = vec![0.0_f64; m * n];
        for row in 0..n {
            for col in 0..m {
                synth_cm[col * n + row] = synth[row * m + col];
            }
        }
        let mut analysis_cm = vec![0.0_f64; n * m];
        for dof in 0..m {
            for sample in 0..n {
                analysis_cm[sample * m + dof] = analysis[dof * n + sample];
            }
        }

        let prec = S::resolve_precision(ctx, precision);
        let _ = PrecisionKernels::for_precision(prec)?;
        let dev_synth = S::upload_real_table(ctx, prec, &synth_cm)?;
        let dev_analysis = S::upload_real_table(ctx, prec, &analysis_cm)?;

        Ok(Self {
            ctx,
            prec,
            frequencies_hz: frequencies_hz.to_vec(),
            sample_times: sample_times.to_vec(),
            condition_number,
            dev_synth,
            dev_analysis,
            _marker: PhantomData,
        })
    }

    /// Upload pre-computed orthonormal APFT synthesis matrix `inverse_matrix`
    /// (`num_samples x (2*num_tones - 1)`, row-major, from `ApftPlan::inverse_matrix()`) and
    /// analysis pseudoinverse `forward_matrix` (`(2*num_tones - 1) x num_samples`, row-major, from
    /// `ApftPlan::forward_matrix()`) directly onto VRAM without re-running Householder QR.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::Spectral`], [`HipFftError::ExceedsGpuLimit`],
    /// or [`HipFftError::Hip`].
    pub fn from_matrices(
        frequencies_hz: &[f64],
        sample_times: &[f64],
        inverse_matrix: &[f64],
        forward_matrix: &[f64],
        condition_number: f64,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_matrices(
            ctx,
            frequencies_hz,
            sample_times,
            inverse_matrix,
            forward_matrix,
            condition_number,
            precision,
        )
    }

    /// Upload pre-computed `ApftPlan` matrices bound to `ctx` and `precision` without re-running
    /// Householder QR.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::from_matrices`].
    #[allow(clippy::too_many_arguments)]
    pub fn with_context_and_matrices(
        ctx: &'static HipContext,
        frequencies_hz: &[f64],
        sample_times: &[f64],
        inverse_matrix: &[f64],
        forward_matrix: &[f64],
        condition_number: f64,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        validate_frequencies(frequencies_hz)?;

        let k = frequencies_hz.len();
        let m = 2 * k - 1;
        let n = sample_times.len();

        if n < m || sample_times.iter().any(|t| !t.is_finite()) {
            return Err(SpectralError::InvalidParameter {
                message: "sample_times (must be finite with length >= 2*K - 1)".into(),
            }
            .into());
        }

        let mat_len = n.checked_mul(m).ok_or(FftError::SizeOverflow)?;

        if inverse_matrix.len() != mat_len {
            return Err(FftError::LengthMismatch {
                expected: mat_len,
                actual: inverse_matrix.len(),
            }
            .into());
        }

        if forward_matrix.len() != mat_len {
            return Err(FftError::LengthMismatch {
                expected: mat_len,
                actual: forward_matrix.len(),
            }
            .into());
        }

        let _ = to_u32(n)?;
        let _ = to_u32(m)?;
        let _ = to_u32(k)?;

        // Pre-absorb `sqrt(2)` / `1/sqrt(2)` basis scaling and store coalesced layouts in VRAM.
        let mut synth_cm = vec![0.0_f64; m * n];
        for col in 0..m {
            let scale = if col == 0 { 1.0 } else { SQRT_2 };
            for row in 0..n {
                synth_cm[col * n + row] = inverse_matrix[row * m + col] * scale;
            }
        }

        let mut analysis_cm = vec![0.0_f64; n * m];
        for dof in 0..m {
            let scale = if dof == 0 { 1.0 } else { FRAC_1_SQRT_2 };
            for sample in 0..n {
                analysis_cm[sample * m + dof] = forward_matrix[dof * n + sample] * scale;
            }
        }

        let prec = S::resolve_precision(ctx, precision);
        let _ = PrecisionKernels::for_precision(prec)?;
        let dev_synth = S::upload_real_table(ctx, prec, &synth_cm)?;
        let dev_analysis = S::upload_real_table(ctx, prec, &analysis_cm)?;

        Ok(Self {
            ctx,
            prec,
            frequencies_hz: frequencies_hz.to_vec(),
            sample_times: sample_times.to_vec(),
            condition_number,
            dev_synth,
            dev_analysis,
            _marker: PhantomData,
        })
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.ctx
    }

    /// Number of single-sided frequency bins `K` (including DC at index `0`).
    #[must_use]
    #[inline]
    pub fn num_tones(&self) -> usize {
        self.frequencies_hz.len()
    }

    /// Number of real Fourier degrees of freedom `M = 2*K - 1`.
    #[must_use]
    #[inline]
    pub fn num_dof(&self) -> usize {
        2 * self.frequencies_hz.len() - 1
    }

    /// Number of real time-domain collocation samples `N >= M`.
    #[must_use]
    #[inline]
    pub fn num_samples(&self) -> usize {
        self.sample_times.len()
    }

    /// Configured tone frequencies in hertz (`frequencies_hz()[0] == 0.0`).
    #[must_use]
    #[inline]
    pub fn frequencies_hz(&self) -> &[f64] {
        &self.frequencies_hz
    }

    /// Time-domain collocation sample instants in seconds.
    #[must_use]
    #[inline]
    pub fn sample_times(&self) -> &[f64] {
        &self.sample_times
    }

    /// Estimated 1-norm condition number `||Gamma^{-1}||_1 * ||Gamma||_1` of the APFT basis.
    #[must_use]
    #[inline]
    pub fn condition_number(&self) -> f64 {
        self.condition_number
    }

    fn validate_device_io(
        &self,
        dev_spec: &HipBuffer,
        dev_samples: &HipBuffer,
        batch: usize,
        op: &str,
    ) -> Result<(), HipFftError> {
        let need_spec = batch
            .checked_mul(self.num_tones())
            .and_then(|v| v.checked_mul(self.prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_samp = batch
            .checked_mul(self.num_samples())
            .and_then(|v| v.checked_mul(self.prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        if dev_spec.logical_bytes() < need_spec {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipApftPlan::{op} spec buffer too small ({} < {need_spec})",
                    dev_spec.logical_bytes()
                ),
            }
            .into());
        }
        if dev_samples.logical_bytes() < need_samp {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipApftPlan::{op} samples buffer too small ({} < {need_samp})",
                    dev_samples.logical_bytes()
                ),
            }
            .into());
        }
        Ok(())
    }

    /// Execute batched inverse APFT directly on VRAM-resident buffers (zero PCIe DMA).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or execution fails.
    pub fn inverse_real_batch_device(
        &self,
        dev_spec: &HipBuffer,
        dev_samples: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }
        self.validate_device_io(dev_spec, dev_samples, batch, "inverse_real_batch_device")?;
        let kernels = PrecisionKernels::for_precision(self.prec)?;
        let n = self.num_samples();
        let params = ApftBatchParams {
            num_samples: to_u32(n)?,
            num_tones: to_u32(self.num_tones())?,
            num_dof: to_u32(self.num_dof())?,
            batch: to_u32(batch)?,
        };
        let total = batch.checked_mul(n).ok_or(FftError::SizeOverflow)?;
        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            target.launch_1d(
                &kernels.apft_inverse_batch,
                &[(&self.dev_synth, 0), (dev_spec, 0), (dev_samples, 0)],
                &params,
                total,
            )?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Execute batched forward APFT directly on VRAM-resident buffers (zero PCIe DMA).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or execution fails.
    pub fn forward_real_batch_device(
        &self,
        dev_samples: &HipBuffer,
        dev_spec: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }
        self.validate_device_io(dev_spec, dev_samples, batch, "forward_real_batch_device")?;
        let kernels = PrecisionKernels::for_precision(self.prec)?;
        let k = self.num_tones();
        let params = ApftBatchParams {
            num_samples: to_u32(self.num_samples())?,
            num_tones: to_u32(k)?,
            num_dof: to_u32(self.num_dof())?,
            batch: to_u32(batch)?,
        };
        let total = batch.checked_mul(k).ok_or(FftError::SizeOverflow)?;
        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            target.launch_1d(
                &kernels.apft_forward_batch,
                &[(&self.dev_analysis, 0), (dev_samples, 0), (dev_spec, 0)],
                &params,
                total,
            )?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Capture batched inverse APFT over persistent VRAM buffers into a [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or capture fails.
    pub fn capture_inverse_graph(
        &self,
        dev_spec: &HipBuffer,
        dev_samples: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(dev_spec, dev_samples, batch, "capture_inverse_graph")?;
        let kernels = PrecisionKernels::for_precision(self.prec)?;
        let n = self.num_samples();
        let params = ApftBatchParams {
            num_samples: to_u32(n)?,
            num_tones: to_u32(self.num_tones())?,
            num_dof: to_u32(self.num_dof())?,
            batch: to_u32(batch)?,
        };
        let total = batch.checked_mul(n).ok_or(FftError::SizeOverflow)?;
        HipCapturedPlan::capture(self.ctx, |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                target.launch_1d(
                    &kernels.apft_inverse_batch,
                    &[(&self.dev_synth, 0), (dev_spec, 0), (dev_samples, 0)],
                    &params,
                    total,
                )?;
            }
            Ok(())
        })
    }

    /// Capture batched forward APFT over persistent VRAM buffers into a [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or capture fails.
    pub fn capture_forward_graph(
        &self,
        dev_samples: &HipBuffer,
        dev_spec: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(dev_spec, dev_samples, batch, "capture_forward_graph")?;
        let kernels = PrecisionKernels::for_precision(self.prec)?;
        let k = self.num_tones();
        let params = ApftBatchParams {
            num_samples: to_u32(self.num_samples())?,
            num_tones: to_u32(k)?,
            num_dof: to_u32(self.num_dof())?,
            batch: to_u32(batch)?,
        };
        let total = batch.checked_mul(k).ok_or(FftError::SizeOverflow)?;
        HipCapturedPlan::capture(self.ctx, |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                target.launch_1d(
                    &kernels.apft_forward_batch,
                    &[(&self.dev_analysis, 0), (dev_samples, 0), (dev_spec, 0)],
                    &params,
                    total,
                )?;
            }
            Ok(())
        })
    }

    /// Inverse APFT (`spectrum -> real time samples`) for a single signal using a reusable
    /// [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on mismatched lengths, or [`HipFftError::Hip`].
    pub fn inverse_real_with(
        &self,
        spec: &[Complex<S>],
        out_samples: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if spec.len() != self.num_tones() {
            return Err(SpectralError::LengthMismatch {
                expected: self.num_tones(),
                actual: spec.len(),
            }
            .into());
        }
        if out_samples.len() != self.num_samples() {
            return Err(SpectralError::LengthMismatch {
                expected: self.num_samples(),
                actual: out_samples.len(),
            }
            .into());
        }
        self.inverse_real_batch_with(spec, out_samples, ws)
    }

    /// Batched inverse APFT (`batch * K` complex spectra -> `batch * N` real time samples) inside
    /// a single asynchronous [`cauldrun_hip::HipFlight`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] / [`HipFftError::Spectral`] on batch mismatch, or
    /// [`HipFftError::Hip`].
    pub fn inverse_real_batch_with(
        &self,
        spec_batch: &[Complex<S>],
        out_samples: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        let k = self.num_tones();
        let n = self.num_samples();
        if !spec_batch.len().is_multiple_of(k) {
            return Err(FftError::BatchLengthMismatch {
                stride: k,
                actual: spec_batch.len(),
            }
            .into());
        }
        let batch = spec_batch.len() / k;
        let expected_out = batch.checked_mul(n).ok_or(FftError::SizeOverflow)?;
        if out_samples.len() != expected_out {
            return Err(SpectralError::LengthMismatch {
                expected: expected_out,
                actual: out_samples.len(),
            }
            .into());
        }
        if batch == 0 {
            return Ok(());
        }

        let in_bytes = spec_batch
            .len()
            .checked_mul(self.prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = out_samples
            .len()
            .checked_mul(self.prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let kernels = PrecisionKernels::for_precision(self.prec)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, _) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, 0)?;
        S::pack_complex_pinned(self.prec, spec_batch, pin_in);

        let params = ApftBatchParams {
            num_samples: to_u32(n)?,
            num_tones: to_u32(k)?,
            num_dof: to_u32(self.num_dof())?,
            batch: to_u32(batch)?,
        };

        flight.record_start()?;
        // SAFETY: Pooled device and pinned buffers cover `in_bytes`/`out_bytes` and remain alive
        // until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            target.launch_1d(
                &kernels.apft_inverse_batch,
                &[(&self.dev_synth, 0), (dev_in, 0), (dev_out, 0)],
                &params,
                expected_out,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_real_pinned(self.prec, pin_out, out_samples);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Forward APFT (`real time samples -> single-sided complex spectrum`) for a single signal
    /// using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on mismatched lengths, or [`HipFftError::Hip`].
    pub fn forward_real_with(
        &self,
        samples: &[S],
        out_spec: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if samples.len() != self.num_samples() {
            return Err(SpectralError::LengthMismatch {
                expected: self.num_samples(),
                actual: samples.len(),
            }
            .into());
        }
        if out_spec.len() != self.num_tones() {
            return Err(SpectralError::LengthMismatch {
                expected: self.num_tones(),
                actual: out_spec.len(),
            }
            .into());
        }
        self.forward_real_batch_with(samples, out_spec, ws)
    }

    /// Batched forward APFT (`batch * N` real time samples -> `batch * K` complex spectra) inside
    /// a single asynchronous [`cauldrun_hip::HipFlight`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] / [`HipFftError::Spectral`] on batch mismatch, or
    /// [`HipFftError::Hip`].
    pub fn forward_real_batch_with(
        &self,
        samples_batch: &[S],
        out_spec: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        let k = self.num_tones();
        let n = self.num_samples();
        if !samples_batch.len().is_multiple_of(n) {
            return Err(FftError::BatchLengthMismatch {
                stride: n,
                actual: samples_batch.len(),
            }
            .into());
        }
        let batch = samples_batch.len() / n;
        let expected_out = batch.checked_mul(k).ok_or(FftError::SizeOverflow)?;
        if out_spec.len() != expected_out {
            return Err(SpectralError::LengthMismatch {
                expected: expected_out,
                actual: out_spec.len(),
            }
            .into());
        }
        if batch == 0 {
            return Ok(());
        }

        let in_bytes = samples_batch
            .len()
            .checked_mul(self.prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = out_spec
            .len()
            .checked_mul(self.prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let kernels = PrecisionKernels::for_precision(self.prec)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, _) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, 0)?;
        S::pack_real_pinned(self.prec, samples_batch, pin_in);

        let params = ApftBatchParams {
            num_samples: to_u32(n)?,
            num_tones: to_u32(k)?,
            num_dof: to_u32(self.num_dof())?,
            batch: to_u32(batch)?,
        };

        flight.record_start()?;
        // SAFETY: Pooled device and pinned buffers cover `in_bytes`/`out_bytes` and remain alive
        // until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            target.launch_1d(
                &kernels.apft_forward_batch,
                &[(&self.dev_analysis, 0), (dev_in, 0), (dev_out, 0)],
                &params,
                expected_out,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(self.prec, pin_out, out_spec);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Triple-buffered 3-stream [`cauldrun_hip::HipTripleBufferedPipeline`] batched forward APFT pooled in `ws`,
    /// overlapping host packing/unpacking with asynchronous GPU H2D, compute, and D2H across
    /// chunks of `chunk_batch` signals, returning [`HipPipelineTelemetry`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::Spectral`], or [`HipFftError::Hip`].
    pub fn forward_real_batch_streaming_with(
        &self,
        samples_batch: &[S],
        out_spec: &mut [Complex<S>],
        chunk_batch: usize,
        ws: &mut HipWorkspace,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        let k = self.num_tones();
        let n = self.num_samples();
        if !samples_batch.len().is_multiple_of(n) {
            return Err(FftError::BatchLengthMismatch {
                stride: n,
                actual: samples_batch.len(),
            }
            .into());
        }
        let total_batch = samples_batch.len() / n;
        let expected_out = total_batch.checked_mul(k).ok_or(FftError::SizeOverflow)?;
        if out_spec.len() != expected_out {
            return Err(SpectralError::LengthMismatch {
                expected: expected_out,
                actual: out_spec.len(),
            }
            .into());
        }
        if total_batch == 0 {
            return Ok(HipPipelineTelemetry::default());
        }

        let chunk = chunk_batch.max(1).min(total_batch);
        let num_chunks = total_batch.div_ceil(chunk);
        let rbytes = self.prec.real_bytes();
        let cbytes = self.prec.complex_bytes();
        let max_in_bytes = chunk
            .checked_mul(n)
            .and_then(|v| v.checked_mul(rbytes))
            .ok_or(FftError::SizeOverflow)?;
        let max_out_bytes = chunk
            .checked_mul(k)
            .and_then(|v| v.checked_mul(cbytes))
            .ok_or(FftError::SizeOverflow)?;
        let kernels = PrecisionKernels::for_precision(self.prec)?;
        let (pipe, _) = ws.acquire_streaming(max_in_bytes, max_out_bytes, 0)?;
        let num_dof_u32 = to_u32(self.num_dof())?;
        let n_u32 = to_u32(n)?;
        let k_u32 = to_u32(k)?;

        let telemetry = pipe.run_batches(
            num_chunks,
            |c_idx, pin_in| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                S::pack_real_pinned(self.prec, &samples_batch[b0 * n..(b0 + cur_b) * n], pin_in);
                Ok(cur_b * n * rbytes)
            },
            |c_idx, compute_flight, dev_in, dev_out| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                let params = ApftBatchParams {
                    num_samples: n_u32,
                    num_tones: k_u32,
                    num_dof: num_dof_u32,
                    batch: cur_b as u32,
                };
                // SAFETY: Pipeline owns disjoint `dev_in`/`dev_out`; `self.dev_analysis` stays live.
                unsafe {
                    let mut target = DispatchTarget::Flight(compute_flight);
                    target.launch_1d(
                        &kernels.apft_forward_batch,
                        &[(&self.dev_analysis, 0), (dev_in, 0), (dev_out, 0)],
                        &params,
                        cur_b * k,
                    )?;
                }
                Ok(cur_b * k * cbytes)
            },
            |c_idx, pin_out, _out_bytes| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                S::unpack_complex_pinned(
                    self.prec,
                    pin_out,
                    &mut out_spec[b0 * k..(b0 + cur_b) * k],
                );
                Ok(())
            },
        )?;
        Ok(telemetry)
    }

    /// Triple-buffered 3-stream [`cauldrun_hip::HipTripleBufferedPipeline`] batched forward APFT (convenience
    /// wrapper allocating a temporary workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::Spectral`], or [`HipFftError::Hip`].
    pub fn forward_real_batch_streaming(
        &self,
        samples_batch: &[S],
        out_spec: &mut [Complex<S>],
        chunk_batch: usize,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.forward_real_batch_streaming_with(samples_batch, out_spec, chunk_batch, &mut ws)
    }

    /// Triple-buffered 3-stream [`cauldrun_hip::HipTripleBufferedPipeline`] batched inverse APFT pooled in `ws`,
    /// overlapping host packing/unpacking with asynchronous GPU H2D, compute, and D2H across
    /// chunks of `chunk_batch` signals, returning [`HipPipelineTelemetry`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::Spectral`], or [`HipFftError::Hip`].
    pub fn inverse_real_batch_streaming_with(
        &self,
        spec_batch: &[Complex<S>],
        out_samples: &mut [S],
        chunk_batch: usize,
        ws: &mut HipWorkspace,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        let k = self.num_tones();
        let n = self.num_samples();
        if !spec_batch.len().is_multiple_of(k) {
            return Err(FftError::BatchLengthMismatch {
                stride: k,
                actual: spec_batch.len(),
            }
            .into());
        }
        let total_batch = spec_batch.len() / k;
        let expected_out = total_batch.checked_mul(n).ok_or(FftError::SizeOverflow)?;
        if out_samples.len() != expected_out {
            return Err(SpectralError::LengthMismatch {
                expected: expected_out,
                actual: out_samples.len(),
            }
            .into());
        }
        if total_batch == 0 {
            return Ok(HipPipelineTelemetry::default());
        }

        let chunk = chunk_batch.max(1).min(total_batch);
        let num_chunks = total_batch.div_ceil(chunk);
        let rbytes = self.prec.real_bytes();
        let cbytes = self.prec.complex_bytes();
        let max_in_bytes = chunk
            .checked_mul(k)
            .and_then(|v| v.checked_mul(cbytes))
            .ok_or(FftError::SizeOverflow)?;
        let max_out_bytes = chunk
            .checked_mul(n)
            .and_then(|v| v.checked_mul(rbytes))
            .ok_or(FftError::SizeOverflow)?;
        let kernels = PrecisionKernels::for_precision(self.prec)?;
        let (pipe, _) = ws.acquire_streaming(max_in_bytes, max_out_bytes, 0)?;
        let num_dof_u32 = to_u32(self.num_dof())?;
        let n_u32 = to_u32(n)?;
        let k_u32 = to_u32(k)?;

        let telemetry = pipe.run_batches(
            num_chunks,
            |c_idx, pin_in| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                S::pack_complex_pinned(self.prec, &spec_batch[b0 * k..(b0 + cur_b) * k], pin_in);
                Ok(cur_b * k * cbytes)
            },
            |c_idx, compute_flight, dev_in, dev_out| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                let params = ApftBatchParams {
                    num_samples: n_u32,
                    num_tones: k_u32,
                    num_dof: num_dof_u32,
                    batch: cur_b as u32,
                };
                // SAFETY: Pipeline owns disjoint `dev_in`/`dev_out`; `self.dev_synth` stays live.
                unsafe {
                    let mut target = DispatchTarget::Flight(compute_flight);
                    target.launch_1d(
                        &kernels.apft_inverse_batch,
                        &[(&self.dev_synth, 0), (dev_in, 0), (dev_out, 0)],
                        &params,
                        cur_b * n,
                    )?;
                }
                Ok(cur_b * n * rbytes)
            },
            |c_idx, pin_out, _out_bytes| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                S::unpack_real_pinned(
                    self.prec,
                    pin_out,
                    &mut out_samples[b0 * n..(b0 + cur_b) * n],
                );
                Ok(())
            },
        )?;
        Ok(telemetry)
    }

    /// Triple-buffered 3-stream [`cauldrun_hip::HipTripleBufferedPipeline`] batched inverse APFT (convenience
    /// wrapper allocating a temporary workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::Spectral`], or [`HipFftError::Hip`].
    pub fn inverse_real_batch_streaming(
        &self,
        spec_batch: &[Complex<S>],
        out_samples: &mut [S],
        chunk_batch: usize,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_real_batch_streaming_with(spec_batch, out_samples, chunk_batch, &mut ws)
    }

    /// Triple-buffered [`cauldrun_hip::HipTripleBufferedPipeline`] pinned-host pipelined batched forward APFT
    /// overlapping host packing/unpacking with asynchronous GPU H2D/compute/D2H across chunks
    /// of `chunk_batch` signals.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::Spectral`], or [`HipFftError::Hip`].
    pub fn forward_real_batch_pipelined(
        &self,
        samples_batch: &[S],
        out_spec: &mut [Complex<S>],
        chunk_batch: usize,
    ) -> Result<(), HipFftError> {
        self.forward_real_batch_streaming(samples_batch, out_spec, chunk_batch)?;
        Ok(())
    }

    /// Triple-buffered [`cauldrun_hip::HipTripleBufferedPipeline`] pinned-host pipelined batched inverse APFT
    /// overlapping host packing/unpacking with asynchronous GPU H2D/compute/D2H across chunks
    /// of `chunk_batch` signals.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::Spectral`], or [`HipFftError::Hip`].
    pub fn inverse_real_batch_pipelined(
        &self,
        spec_batch: &[Complex<S>],
        out_samples: &mut [S],
        chunk_batch: usize,
    ) -> Result<(), HipFftError> {
        self.inverse_real_batch_streaming(spec_batch, out_samples, chunk_batch)?;
        Ok(())
    }

    /// Convenience allocating inverse APFT (`spectrum -> real time samples`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn inverse_real(&self, spec: &[Complex<S>]) -> Result<Vec<S>, HipFftError> {
        let mut out = vec![S::ZERO; self.num_samples()];
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_real_with(spec, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Convenience allocating forward APFT (`real time samples -> single-sided complex spectrum`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn forward_real(&self, samples: &[S]) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.num_tones()];
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.forward_real_with(samples, &mut out, &mut ws)?;
        Ok(out)
    }
}
