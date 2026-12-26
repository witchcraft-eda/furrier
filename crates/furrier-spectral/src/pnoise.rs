//! Cyclostationary spectral correlation, harmonic sideband-folding covariance matrices,
//! Linear Periodic Time-Varying (LPTV) noise folding, and carrier AM/PM noise decomposition
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`).
//!
//! Designed for RF periodic/quasi-periodic steady-state noise verification (`PNOISE` / `QPNOISE`),
//! mixer/sampler noise folding, and oscillator AM-vs-PM sideband correlation analysis.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use broomstick_complex::Complex;
use broomstick_core::{Elementary, Float};
use broomstick_sum::{Accumulator, Neumaier};
use dyn_stack::{MemBuffer, MemStack, StackReq};
use furrier_core::{FftPlan, FftWorkspace};

use crate::psd::{
    Detrend, SpectrumScaling, SpectrumSides, build_psd_freqs, segment_detrend_params,
};
use crate::window::{Window, WindowCoefficients, WindowSymmetry};
use crate::{SpectralError, check_stack};

/// Configuration for [`CyclostationaryPlan`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CyclostationaryOptions {
    /// Samples per overlapped segment (`>= 2`).
    pub segment_len: usize,
    /// Overlap between consecutive segments (`0 <= overlap < segment_len`).
    pub overlap: usize,
    /// Optional zero-padded FFT length (`>= segment_len`).
    pub nfft: Option<usize>,
    /// Analysis window applied to each segment (periodic symmetry; default [`Window::Hann`]).
    pub window: Window,
    /// Per-segment detrending prior to windowing (default [`Detrend::Constant`]).
    pub detrend: Detrend,
    /// Spectral normalization (`Density` in `V^2/Hz` or `Power` in `V^2`).
    pub scaling: SpectrumScaling,
}

impl CyclostationaryOptions {
    /// Construct defaults for `segment_len` with 50% overlap, Hann window, constant detrending,
    /// and two-sided spectral density (`V^2/Hz`) scaling.
    #[must_use]
    pub const fn new(segment_len: usize) -> Self {
        Self {
            segment_len,
            overlap: segment_len / 2,
            nfft: None,
            window: Window::Hann,
            detrend: Detrend::Constant,
            scaling: SpectrumScaling::Density,
        }
    }

    /// Set segment overlap (`0 <= overlap < segment_len`).
    #[must_use]
    #[inline]
    pub const fn with_overlap(mut self, overlap: usize) -> Self {
        self.overlap = overlap;
        self
    }

    /// Set zero-padded FFT length (`>= segment_len`).
    #[must_use]
    #[inline]
    pub const fn with_nfft(mut self, nfft: usize) -> Self {
        self.nfft = Some(nfft);
        self
    }

    /// Set analysis window.
    #[must_use]
    #[inline]
    pub const fn with_window(mut self, window: Window) -> Self {
        self.window = window;
        self
    }

    /// Set per-segment detrending mode.
    #[must_use]
    #[inline]
    pub const fn with_detrend(mut self, detrend: Detrend) -> Self {
        self.detrend = detrend;
        self
    }

    /// Set spectral normalization (`Density` vs `Power`).
    #[must_use]
    #[inline]
    pub const fn with_scaling(mut self, scaling: SpectrumScaling) -> Self {
        self.scaling = scaling;
        self
    }

    #[inline]
    const fn effective_nfft(&self) -> usize {
        match self.nfft {
            Some(n) => n,
            None => self.segment_len,
        }
    }
}

/// Cyclic Spectral Density `S_x^alpha(f) = E[X(f + alpha) * conj(X(f))]` evaluated at one
/// integer cycle-frequency bin shift `alpha_bin`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CyclicPsdReport<F> {
    /// Two-sided frequency grid `[0, df, ..., -df]` (length `nfft`).
    pub freqs: Vec<F>,
    /// Complex cyclic spectral density values `S_x^alpha(f_k)` (length `nfft`).
    pub values: Vec<Complex<F>>,
    /// Integer cycle-frequency shift bin `alpha_bin`.
    pub alpha_bin: isize,
    /// Cycle frequency `alpha = alpha_bin * df` in Hz.
    pub alpha_hz: F,
    /// Frequency bin spacing `df = fs / nfft` in Hz.
    pub df: F,
    /// Number of phase-aligned overlapped segments averaged.
    pub segments: usize,
}

/// Hermitian positive semi-definite harmonic sideband-folding covariance matrix
/// `C[p, q] = E[X(p * f_lo + f_off) * conj(X(q * f_lo + f_off))]` across sideband indices
/// `p, q in -max_harmonic..=max_harmonic`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SidebandCorrelationReport<F> {
    /// Sideband harmonic indices `[-max_harmonic, ..., 0, ..., +max_harmonic]`.
    pub harmonic_indices: Vec<isize>,
    /// Row-major `M x M` Hermitian covariance matrix (`M = 2 * max_harmonic + 1`).
    pub matrix: Vec<Complex<F>>,
    /// Matrix dimension `M = 2 * max_harmonic + 1`.
    pub dim: usize,
    /// Fundamental LO frequency `lo_bin * df` in Hz.
    pub lo_freq_hz: F,
    /// Offset frequency `offset_bin * df` in Hz.
    pub offset_freq_hz: F,
    /// Number of phase-aligned overlapped segments averaged.
    pub segments: usize,
}

impl<F: Copy> SidebandCorrelationReport<F> {
    /// Read entry `(row, col)` (`0 <= row, col < self.dim`) of the sideband covariance matrix.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Complex<F> {
        self.matrix[row * self.dim + col]
    }
}

/// Reusable zero-warm-allocation cyclostationary spectral correlation and sideband-folding
/// covariance plan (`#![forbid(unsafe_code)]`, `no_std + alloc`).
#[derive(Clone, Debug)]
pub struct CyclostationaryPlan<F: Float> {
    opts: CyclostationaryOptions,
    nfft: usize,
    step: usize,
    window: WindowCoefficients<F>,
    fft: FftPlan<F>,
}

impl<F: Float> CyclostationaryPlan<F> {
    /// Construct a reusable cyclostationary noise estimator plan.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `segment_len < 2`, `overlap >= segment_len`,
    /// `nfft < segment_len`, or window parameters are invalid.
    pub fn new(opts: CyclostationaryOptions) -> Result<Self, SpectralError> {
        if opts.segment_len < 2 {
            return Err(SpectralError::InvalidParameter {
                message: "segment_len must be at least 2".into(),
            });
        }

        if opts.overlap >= opts.segment_len {
            return Err(SpectralError::InvalidParameter {
                message: "overlap must be strictly less than segment_len".into(),
            });
        }

        let nfft = opts.effective_nfft();
        if nfft < opts.segment_len {
            return Err(SpectralError::InvalidParameter {
                message: "nfft must be greater than or equal to segment_len".into(),
            });
        }

        let window = WindowCoefficients::<F>::generate(
            opts.window,
            opts.segment_len,
            WindowSymmetry::Periodic,
        )?;
        let fft = FftPlan::<F>::new(nfft)?;

        Ok(Self {
            opts,
            nfft,
            step: opts.segment_len - opts.overlap,
            window,
            fft,
        })
    }

    /// Borrow the configured [`CyclostationaryOptions`].
    #[must_use]
    #[inline]
    pub fn options(&self) -> CyclostationaryOptions {
        self.opts
    }

    /// Effective FFT size `nfft`.
    #[must_use]
    #[inline]
    pub fn nfft(&self) -> usize {
        self.nfft
    }

    /// Scratch requirement for [`Self::cyclic_psd_into_with_stack`].
    #[must_use]
    pub fn cyclic_psd_scratch_req(&self) -> StackReq {
        StackReq::new::<Complex<F>>(self.nfft)
            .and(StackReq::new::<Accumulator<f64, Neumaier>>(self.nfft))
            .and(StackReq::new::<Accumulator<f64, Neumaier>>(self.nfft))
            .and(self.fft.scratch_req())
    }

    /// Scratch requirement for [`Self::sideband_correlation_into_with_stack`] with `max_harmonic`.
    #[must_use]
    pub fn sideband_scratch_req(&self, max_harmonic: usize) -> StackReq {
        let dim = 2 * max_harmonic + 1;
        let mat = dim * dim;

        StackReq::new::<Complex<F>>(self.nfft)
            .and(StackReq::new::<Complex<f64>>(dim))
            .and(StackReq::new::<Accumulator<f64, Neumaier>>(mat))
            .and(StackReq::new::<Accumulator<f64, Neumaier>>(mat))
            .and(self.fft.scratch_req())
    }

    #[inline]
    fn norm_factor(&self, sample_rate_hz: f64) -> f64 {
        match self.opts.scaling {
            SpectrumScaling::Density => sample_rate_hz * self.window.power_sum(),
            SpectrumScaling::Power => {
                let s = self.window.sum();
                s * s
            }
        }
    }

    /// Compute the phase-aligned cyclic spectral density `S_x^alpha(f_k) = E[X(k + alpha_bin) * conj(X(k))]`
    /// directly into `out_values` (length `self.nfft()`) with zero warm heap allocations,
    /// returning the number of averaged segments.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `out_values.len() != self.nfft()`,
    /// [`SpectralError::InvalidParameter`] if `sample_rate_hz <= 0` or `samples.len() < segment_len`,
    /// or [`SpectralError::Fft`] if `stack` is undersized.
    pub fn cyclic_psd_into_with_stack(
        &self,
        samples: &[F],
        sample_rate_hz: F,
        alpha_bin: isize,
        out_values: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<usize, SpectralError> {
        let fs = sample_rate_hz.to_f64();
        if !fs.is_finite() || fs <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "sample_rate_hz must be finite and positive".into(),
            });
        }

        if samples.len() < self.opts.segment_len {
            return Err(SpectralError::InvalidParameter {
                message: "samples.len() must be at least segment_len".into(),
            });
        }

        if out_values.len() != self.nfft {
            return Err(SpectralError::LengthMismatch {
                expected: self.nfft,
                actual: out_values.len(),
            });
        }

        check_stack(stack, self.cyclic_psd_scratch_req())?;

        let n_seg = self.opts.segment_len;
        let n_segments = (samples.len() - self.opts.overlap) / self.step;
        let nfft = self.nfft;
        let shift = alpha_bin.rem_euclid(nfft as isize) as usize;
        let win = self.window.as_slice();

        let (mut buf, rest) = stack.make_with(nfft, |_| Complex::new(F::ZERO, F::ZERO));
        let (mut acc_re, rest) = rest.make_with(nfft, |_| Accumulator::<f64, Neumaier>::new());
        let (mut acc_im, rest) = rest.make_with(nfft, |_| Accumulator::<f64, Neumaier>::new());

        for s in 0..n_segments {
            let start = s * self.step;
            let seg = &samples[start..start + n_seg];
            let (mean, slope, center) = segment_detrend_params(seg, self.opts.detrend);

            for i in 0..n_seg {
                let x = seg[i].to_f64() - (mean + slope * ((i as f64) - center));
                buf[i] = Complex::new(F::from_f64(x * win[i].to_f64()), F::ZERO);
            }
            for slot in &mut buf[n_seg..nfft] {
                *slot = Complex::new(F::ZERO, F::ZERO);
            }

            self.fft.forward_with_stack(&mut buf, rest)?;

            // Coherent segment phase de-rotation: `exp(-j * 2*pi * alpha_bin * start / nfft)`.
            let phase = -TAU * ((alpha_bin as f64) * (start as f64)) / (nfft as f64);
            let (rot_im, rot_re) = Elementary::sin_cos(phase);

            for k in 0..nfft {
                let kp = (k + shift) % nfft;
                let a = buf[kp];
                let b = buf[k];
                let ar = a.re.to_f64();
                let ai = a.im.to_f64();
                let br = b.re.to_f64();
                let bi = b.im.to_f64();

                // a * conj(b)
                let pr = ar * br + ai * bi;
                let pi = ai * br - ar * bi;

                // Multiply by de-rotation phasor `(rot_re + j * rot_im)`
                acc_re[k].add(pr * rot_re - pi * rot_im);
                acc_im[k].add(pr * rot_im + pi * rot_re);
            }
        }

        let inv_scale = 1.0 / (self.norm_factor(fs) * (n_segments as f64));
        for k in 0..nfft {
            out_values[k] = Complex::new(
                F::from_f64(acc_re[k].total() * inv_scale),
                F::from_f64(acc_im[k].total() * inv_scale),
            );
        }

        Ok(n_segments)
    }

    /// Compute cyclic spectral density into `out_values` reusing [`FftWorkspace`] with zero warm
    /// heap allocations.
    ///
    /// # Errors
    ///
    /// Propagates validation and FFT errors from [`Self::cyclic_psd_into_with_stack`].
    #[inline]
    pub fn cyclic_psd_into_with(
        &self,
        samples: &[F],
        sample_rate_hz: F,
        alpha_bin: isize,
        out_values: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<usize, SpectralError> {
        let stack = workspace.stack_for(self.cyclic_psd_scratch_req());
        self.cyclic_psd_into_with_stack(samples, sample_rate_hz, alpha_bin, out_values, stack)
    }

    /// Compute the cyclic spectral density [`CyclicPsdReport`] at integer cycle bin `alpha_bin`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::cyclic_psd_into_with_stack`].
    pub fn cyclic_psd(
        &self,
        samples: &[F],
        sample_rate_hz: F,
        alpha_bin: isize,
    ) -> Result<CyclicPsdReport<F>, SpectralError> {
        let mut values = vec![Complex::new(F::ZERO, F::ZERO); self.nfft];
        let mut mem = MemBuffer::new(self.cyclic_psd_scratch_req());
        let segments = self.cyclic_psd_into_with_stack(
            samples,
            sample_rate_hz,
            alpha_bin,
            &mut values,
            MemStack::new(&mut mem),
        )?;

        let fs = sample_rate_hz.to_f64();
        let df = fs / (self.nfft as f64);
        let freqs = build_psd_freqs(self.nfft, sample_rate_hz, SpectrumSides::TwoSided);

        Ok(CyclicPsdReport {
            freqs,
            values,
            alpha_bin,
            alpha_hz: F::from_f64((alpha_bin as f64) * df),
            df: F::from_f64(df),
            segments,
        })
    }

    /// Estimate the `(2 * max_harmonic + 1) x (2 * max_harmonic + 1)` Hermitian sideband-folding
    /// covariance matrix `C[p, q] = E[X(p * lo_bin + offset_bin) * conj(X(q * lo_bin + offset_bin))]`
    /// directly into row-major `out_matrix` with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz <= 0`, `lo_bin == 0`,
    /// `samples.len() < segment_len`, [`SpectralError::LengthMismatch`] if
    /// `out_matrix.len() != (2 * max_harmonic + 1)^2`, or [`SpectralError::Fft`] if `stack` is
    /// undersized.
    #[allow(clippy::too_many_arguments)]
    pub fn sideband_correlation_into_with_stack(
        &self,
        samples: &[F],
        sample_rate_hz: F,
        lo_bin: usize,
        offset_bin: isize,
        max_harmonic: usize,
        out_matrix: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<usize, SpectralError> {
        let fs = sample_rate_hz.to_f64();
        if !fs.is_finite() || fs <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "sample_rate_hz must be finite and positive".into(),
            });
        }

        if lo_bin == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "lo_bin must be at least 1".into(),
            });
        }

        if samples.len() < self.opts.segment_len {
            return Err(SpectralError::InvalidParameter {
                message: "samples.len() must be at least segment_len".into(),
            });
        }

        let dim = 2 * max_harmonic + 1;
        let expected = dim * dim;
        if out_matrix.len() != expected {
            return Err(SpectralError::LengthMismatch {
                expected,
                actual: out_matrix.len(),
            });
        }

        check_stack(stack, self.sideband_scratch_req(max_harmonic))?;

        let n_seg = self.opts.segment_len;
        let n_segments = (samples.len() - self.opts.overlap) / self.step;
        let nfft = self.nfft;
        let nfft_i = nfft as isize;
        let lo_i = lo_bin as isize;
        let max_h_i = max_harmonic as isize;
        let win = self.window.as_slice();

        let (mut buf, rest) = stack.make_with(nfft, |_| Complex::new(F::ZERO, F::ZERO));
        let (mut sb_vec, rest) = rest.make_with(dim, |_| Complex::new(0.0_f64, 0.0_f64));
        let (mut acc_re, rest) = rest.make_with(expected, |_| Accumulator::<f64, Neumaier>::new());
        let (mut acc_im, rest) = rest.make_with(expected, |_| Accumulator::<f64, Neumaier>::new());

        for s in 0..n_segments {
            let start = s * self.step;
            let seg = &samples[start..start + n_seg];
            let (mean, slope, center) = segment_detrend_params(seg, self.opts.detrend);

            for i in 0..n_seg {
                let x = seg[i].to_f64() - (mean + slope * ((i as f64) - center));
                buf[i] = Complex::new(F::from_f64(x * win[i].to_f64()), F::ZERO);
            }
            for slot in &mut buf[n_seg..nfft] {
                *slot = Complex::new(F::ZERO, F::ZERO);
            }

            self.fft.forward_with_stack(&mut buf, rest)?;

            // Reference every sideband phasor back to `t = 0`: `v_s[p] = X_s[b_p] * exp(-j 2*pi b_p start / nfft)`.
            for r in 0..dim {
                let p = (r as isize) - max_h_i;
                let signed_bin = p * lo_i + offset_bin;
                let bin = signed_bin.rem_euclid(nfft_i) as usize;
                let x = buf[bin];
                let phase = -TAU * ((signed_bin as f64) * (start as f64)) / (nfft as f64);
                let (si, co) = Elementary::sin_cos(phase);
                let xr = x.re.to_f64();
                let xi = x.im.to_f64();
                sb_vec[r] = Complex::new(xr * co - xi * si, xr * si + xi * co);
            }

            // Accumulate outer product `v_s * v_s^H` (Hermitian positive semi-definite).
            for r in 0..dim {
                let vr = sb_vec[r];
                for c in 0..dim {
                    let vc = sb_vec[c];
                    let idx = r * dim + c;
                    acc_re[idx].add(vr.re * vc.re + vr.im * vc.im);
                    acc_im[idx].add(vr.im * vc.re - vr.re * vc.im);
                }
            }
        }

        let inv_scale = 1.0 / (self.norm_factor(fs) * (n_segments as f64));
        for idx in 0..expected {
            out_matrix[idx] = Complex::new(
                F::from_f64(acc_re[idx].total() * inv_scale),
                F::from_f64(acc_im[idx].total() * inv_scale),
            );
        }

        Ok(n_segments)
    }

    /// Estimate the sideband-folding covariance matrix into `out_matrix` reusing [`FftWorkspace`]
    /// with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::sideband_correlation_into_with_stack`].
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn sideband_correlation_into_with(
        &self,
        samples: &[F],
        sample_rate_hz: F,
        lo_bin: usize,
        offset_bin: isize,
        max_harmonic: usize,
        out_matrix: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<usize, SpectralError> {
        let stack = workspace.stack_for(self.sideband_scratch_req(max_harmonic));
        self.sideband_correlation_into_with_stack(
            samples,
            sample_rate_hz,
            lo_bin,
            offset_bin,
            max_harmonic,
            out_matrix,
            stack,
        )
    }

    /// Compute the full [`SidebandCorrelationReport`] for fundamental bin `lo_bin`, offset bin
    /// `offset_bin`, and sidebands `-max_harmonic..=max_harmonic`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::sideband_correlation_into_with_stack`].
    pub fn sideband_correlation_matrix(
        &self,
        samples: &[F],
        sample_rate_hz: F,
        lo_bin: usize,
        offset_bin: isize,
        max_harmonic: usize,
    ) -> Result<SidebandCorrelationReport<F>, SpectralError> {
        let dim = 2 * max_harmonic + 1;
        let mut matrix = vec![Complex::new(F::ZERO, F::ZERO); dim * dim];
        let mut mem = MemBuffer::new(self.sideband_scratch_req(max_harmonic));
        let segments = self.sideband_correlation_into_with_stack(
            samples,
            sample_rate_hz,
            lo_bin,
            offset_bin,
            max_harmonic,
            &mut matrix,
            MemStack::new(&mut mem),
        )?;

        let fs = sample_rate_hz.to_f64();
        let df = fs / (self.nfft as f64);
        let max_h_i = max_harmonic as isize;
        let harmonic_indices = (-max_h_i..=max_h_i).collect();

        Ok(SidebandCorrelationReport {
            harmonic_indices,
            matrix,
            dim,
            lo_freq_hz: F::from_f64((lo_bin as f64) * df),
            offset_freq_hz: F::from_f64((offset_bin as f64) * df),
            segments,
        })
    }
}

/// Output of analytical Linear Periodic Time-Varying (LPTV) sideband noise folding.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LptvFoldingReport<F> {
    /// Total folded output noise PSD `S_out(f_off) = sum_k |H_k|^2 * S_in(k)` (or quadratic form
    /// `Re(H^H C_in H)` when input sidebands are cyclostationarily correlated).
    pub total_psd: F,
    /// Per-sideband direct power contributions `|H_k|^2 * S_in(k)` (same ordering as `conversion_gains`).
    pub sideband_contributions: Vec<F>,
}

/// Fold stationary (uncorrelated across sidebands) input noise PSD `input_sideband_psd[k]` through
/// complex LPTV harmonic conversion gains `conversion_gains[k]`:
///
/// $$S_{\text{out}}(f_{\text{off}}) = \sum_k |H_k(f_{\text{off}})|^2 \, S_{\text{in}}(k f_{\text{lo}} + f_{\text{off}})$$
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if slices differ in length, or
/// [`SpectralError::InvalidParameter`] if empty or containing non-finite/negative PSD entries.
pub fn fold_lptv_sideband_noise<F: Float>(
    conversion_gains: &[Complex<F>],
    input_sideband_psd: &[F],
) -> Result<LptvFoldingReport<F>, SpectralError> {
    if conversion_gains.len() != input_sideband_psd.len() {
        return Err(SpectralError::LengthMismatch {
            expected: conversion_gains.len(),
            actual: input_sideband_psd.len(),
        });
    }

    if conversion_gains.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "conversion_gains must be non-empty".into(),
        });
    }

    let mut total = Accumulator::<f64, Neumaier>::new();
    let mut contributions = Vec::with_capacity(conversion_gains.len());

    for (h, &s) in conversion_gains.iter().zip(input_sideband_psd.iter()) {
        let hr = h.re.to_f64();
        let hi = h.im.to_f64();
        let sf = s.to_f64();
        if !hr.is_finite() || !hi.is_finite() || !sf.is_finite() || sf < 0.0 {
            return Err(SpectralError::InvalidParameter {
                message:
                    "conversion_gains must be finite and input_sideband_psd must be finite and >= 0"
                        .into(),
            });
        }

        let contrib = (hr * hr + hi * hi) * sf;
        total.add(contrib);
        contributions.push(F::from_f64(contrib));
    }

    Ok(LptvFoldingReport {
        total_psd: F::from_f64(total.total()),
        sideband_contributions: contributions,
    })
}

/// Fold cyclostationarily correlated input sideband noise covariance matrix `input_cov`
/// (row-major `M x M`, `M = conversion_gains.len()`) through LPTV harmonic conversion gains `H`:
///
/// $$S_{\text{out}}(f_{\text{off}}) = \operatorname{Re}\!\left(\sum_{p=0}^{M-1} \sum_{q=0}^{M-1} H_p \, C^{\text{in}}_{p,q} \, H_q^*\right)$$
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `input_cov.len() != M * M`, or
/// [`SpectralError::InvalidParameter`] if `conversion_gains` is empty or any entry is non-finite.
pub fn fold_lptv_correlated_noise<F: Float>(
    conversion_gains: &[Complex<F>],
    input_cov: &[Complex<F>],
) -> Result<F, SpectralError> {
    let m = conversion_gains.len();
    if m == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "conversion_gains must be non-empty".into(),
        });
    }

    if input_cov.len() != m * m {
        return Err(SpectralError::LengthMismatch {
            expected: m * m,
            actual: input_cov.len(),
        });
    }

    for h in conversion_gains {
        if !h.re.is_finite() || !h.im.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "conversion_gains must be finite".into(),
            });
        }
    }

    let mut total = Accumulator::<f64, Neumaier>::new();

    for p in 0..m {
        let hp_r = conversion_gains[p].re.to_f64();
        let hp_i = conversion_gains[p].im.to_f64();

        for q in 0..m {
            let hq_r = conversion_gains[q].re.to_f64();
            let hq_i = conversion_gains[q].im.to_f64();
            let c = input_cov[p * m + q];
            let cr = c.re.to_f64();
            let ci = c.im.to_f64();

            if !cr.is_finite() || !ci.is_finite() {
                return Err(SpectralError::InvalidParameter {
                    message: "input_cov entries must be finite".into(),
                });
            }

            // (hp * conj(hq)) * c -> real part
            let w_r = hp_r * hq_r + hp_i * hq_i;
            let w_i = hp_i * hq_r - hp_r * hq_i;
            total.add(w_r * cr - w_i * ci);
        }
    }

    Ok(F::from_f64(total.total().max(0.0)))
}

/// Carrier-referenced Amplitude-Modulation (`AM`), Phase-Modulation (`PM`), and `AM-PM`
/// cross-correlation noise decomposition returned by [`am_pm_decomposition`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AmPmNoiseReport<F> {
    /// Two-sided relative AM noise PSD `S_a(f_off)` (`1 / Hz`).
    pub am_psd: F,
    /// Two-sided PM noise PSD `S_phi(f_off)` (`rad^2 / Hz`).
    pub pm_psd: F,
    /// Single-sideband phase noise `L(f_off) = 10 * log10(S_phi_two_sided(f_off))` in `dBc/Hz`
    /// (since `L(f) = 0.5 * S_phi_one_sided(f) = S_phi_two_sided(f)`).
    pub pm_dbc_hz: F,
    /// Single-sideband AM noise `10 * log10(S_a_two_sided(f_off))` in `dBc/Hz`.
    pub am_dbc_hz: F,
    /// Complex AM–PM cross-spectral density `E[A(f_off) * conj(Phi(f_off))]`.
    pub am_pm_cross: Complex<F>,
}

/// Decompose upper/lower sideband noise around a carrier into relative Amplitude Modulation (`AM`),
/// Phase Modulation (`PM`), and `AM-PM` cross-correlation noise.
///
/// Takes:
/// - `carrier_phasor`: complex carrier peak phasor `A_c * exp(j * theta_c)` (`|carrier_phasor| > 0`),
/// - `usb_psd`: upper-sideband two-sided PSD `E[|X(f_c + f_off)|^2] >= 0`,
/// - `lsb_psd`: lower-sideband two-sided PSD `E[|X(f_c - f_off)|^2] >= 0`,
/// - `usb_lsb_cyclic`: cyclic cross-spectrum `E[X(f_c + f_off) * X(f_c - f_off)]` (note: equal to
///   `S_x^{+2 f_c}(f_off - f_c)` since `X(f_c - f_off) = conj(X(f_off - f_c))` for real signals!).
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `carrier_phasor` has zero/non-finite magnitude,
/// or any PSD/cyclic input is non-finite or negative.
pub fn am_pm_decomposition<F: Float>(
    carrier_phasor: Complex<F>,
    usb_psd: F,
    lsb_psd: F,
    usb_lsb_cyclic: Complex<F>,
) -> Result<AmPmNoiseReport<F>, SpectralError> {
    let cr = carrier_phasor.re.to_f64();
    let ci = carrier_phasor.im.to_f64();
    let c_sq = cr * cr + ci * ci;
    let c_pp = usb_psd.to_f64();
    let c_mm = lsb_psd.to_f64();
    let xr = usb_lsb_cyclic.re.to_f64();
    let xi = usb_lsb_cyclic.im.to_f64();

    if !c_sq.is_finite()
        || c_sq <= 1e-300
        || !c_pp.is_finite()
        || !c_mm.is_finite()
        || c_pp < 0.0
        || c_mm < 0.0
        || !xr.is_finite()
        || !xi.is_finite()
    {
        return Err(SpectralError::InvalidParameter {
            message: "am_pm_decomposition requires non-zero finite carrier and non-negative finite sideband PSDs".into(),
        });
    }

    // Rotate cyclic term into carrier phase frame: `exp(-j 2 theta_c) = conj(carrier)^2 / |carrier|^2`.
    let rot_r = (cr * cr - ci * ci) / c_sq;
    let rot_i = (-2.0 * cr * ci) / c_sq;
    let cyc_r = xr * rot_r - xi * rot_i;
    let cyc_i = xr * rot_i + xi * rot_r;

    let inv_a2 = 1.0 / c_sq;
    let am_psd = ((c_pp + c_mm + 2.0 * cyc_r) * inv_a2).max(0.0);
    let pm_psd = ((c_pp + c_mm - 2.0 * cyc_r) * inv_a2).max(0.0);
    let am_pm_re = (2.0 * cyc_i) * inv_a2;
    let am_pm_im = -(c_pp - c_mm) * inv_a2;

    let am_dbc_hz = 10.0 * Elementary::log10(am_psd.max(1e-300));
    let pm_dbc_hz = 10.0 * Elementary::log10(pm_psd.max(1e-300));

    Ok(AmPmNoiseReport {
        am_psd: F::from_f64(am_psd),
        pm_psd: F::from_f64(pm_psd),
        pm_dbc_hz: F::from_f64(pm_dbc_hz),
        am_dbc_hz: F::from_f64(am_dbc_hz),
        am_pm_cross: Complex::new(F::from_f64(am_pm_re), F::from_f64(am_pm_im)),
    })
}
