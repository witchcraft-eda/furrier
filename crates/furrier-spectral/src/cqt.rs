//! Zero-warm-allocation sparse-kernel FFT Constant-Q Transform ([`CqtPlan`]) and VCO/PLL
//! instantaneous-frequency lock-trajectory extraction ([`vco_lock_profile`]).
//!
//! Implements the Schörkhuber–Klapuri (2010) sparse spectral-kernel formulation accelerated by
//! real-to-complex FFTs (`RfftPlan`) with compact CSR frequency-domain kernels, delivering
//! constant logarithmic frequency resolution ($\Delta f / f = \text{const}$) across multiple
//! octaves with zero heap allocations on warm frames.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use broomstick_complex::Complex;
use broomstick_core::{Elementary, Float};
use dyn_stack::{MemBuffer, MemStack, StackReq};
use furrier_core::{FftPlan, FftWorkspace, RfftPlan, next_fast_len};

use crate::SpectralError;
use crate::check_stack;
use crate::metrics::{PeakScale, refine_peak_parabolic};
use crate::window::{Window, WindowCoefficients, WindowSymmetry};

/// Configuration for [`CqtPlan`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CqtOptions {
    /// Input waveform sample rate in Hz (`> 0`).
    pub sample_rate_hz: f64,
    /// Lowest CQT center frequency `f_min` in Hz (`> 0`).
    pub f_min_hz: f64,
    /// Logarithmic frequency bins per octave `B >= 1` (e.g., `12`, `24`, or `48`).
    pub bins_per_octave: usize,
    /// Total number of logarithmic frequency bins `K >= 1`.
    pub num_bins: usize,
    /// Frame hop step in samples (`>= 1`).
    pub hop_len: usize,
    /// Window applied to each constant-Q analysis atom (default [`Window::Hann`]).
    pub window: Window,
    /// Relative sparsity threshold in `[0, 1)` pruning frequency-domain kernel weights smaller
    /// than `sparsity_threshold * max_m |G_k[m]|` (default `1e-4`).
    pub sparsity_threshold: f64,
    /// Center-pad input signals by `nfft / 2` on both ends so frame `t` is centered at sample
    /// `t * hop_len` (default `true`, matching `StftOptions`).
    pub center: bool,
    /// Optional quality-factor multiplier `q_scale > 0` (`Q = q_scale / (2^(1/B) - 1)`,
    /// default `1.0`).
    pub q_scale: f64,
}

impl CqtOptions {
    /// Construct CQT options for `sample_rate_hz`, lowest bin `f_min_hz`, `bins_per_octave`,
    /// `num_bins`, and `hop_len`.
    #[must_use]
    pub const fn new(
        sample_rate_hz: f64,
        f_min_hz: f64,
        bins_per_octave: usize,
        num_bins: usize,
        hop_len: usize,
    ) -> Self {
        Self {
            sample_rate_hz,
            f_min_hz,
            bins_per_octave,
            num_bins,
            hop_len,
            window: Window::Hann,
            sparsity_threshold: 1e-4,
            center: true,
            q_scale: 1.0,
        }
    }

    /// Set the analysis window for each CQT atom.
    #[must_use]
    #[inline]
    pub const fn with_window(mut self, window: Window) -> Self {
        self.window = window;
        self
    }

    /// Set the spectral-kernel pruning threshold (`0.0` retains dense kernels; default `1e-4`).
    #[must_use]
    #[inline]
    pub const fn with_sparsity_threshold(mut self, threshold: f64) -> Self {
        self.sparsity_threshold = threshold;
        self
    }

    /// Enable or disable center zero-padding (`nfft / 2` on both ends).
    #[must_use]
    #[inline]
    pub const fn with_center(mut self, center: bool) -> Self {
        self.center = center;
        self
    }

    /// Scale the constant-Q factor (`Q = q_scale / (2^(1/B) - 1)`).
    #[must_use]
    #[inline]
    pub const fn with_q_scale(mut self, q_scale: f64) -> Self {
        self.q_scale = q_scale;
        self
    }
}

/// Complex Constant-Q Transform time-frequency spectrogram returned by [`CqtPlan::cqt`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CqtReport<F> {
    /// Logarithmically spaced center frequencies `f_k = f_min * 2^(k / B)` in Hz.
    pub freqs_hz: Vec<F>,
    /// Frame center timestamps in seconds (`len == num_frames`).
    pub times_s: Vec<F>,
    /// Row-major complex CQT coefficients (`num_frames * num_bins`, frame `t` at
    /// `frames[t * num_bins..(t + 1) * num_bins]`).
    pub frames: Vec<Complex<F>>,
    /// Number of time frames.
    pub num_frames: usize,
    /// Number of logarithmic frequency bins per frame.
    pub num_bins: usize,
    /// Bins per octave `B`.
    pub bins_per_octave: usize,
    /// Lowest center frequency `f_min` in Hz.
    pub f_min_hz: F,
}

impl<F> CqtReport<F> {
    /// Borrow the `frame`-th CQT frequency slice (length `self.num_bins`).
    #[must_use]
    #[inline]
    pub fn frame(&self, frame: usize) -> &[Complex<F>] {
        let off = frame * self.num_bins;
        &self.frames[off..off + self.num_bins]
    }
}

/// Contiguous run of non-zero spectral kernel bins (`spec[start_col..start_col + len]`).
#[derive(Clone, Copy, Debug)]
struct KernelRun {
    start_col: usize,
    weight_offset: usize,
    len: usize,
}

/// Contiguous-run SoA spectral kernel rows for fast SIMD-friendly inner products against
/// Hermitian `RfftPlan` spectra `X[0..nfft/2 + 1]`.
#[derive(Clone, Debug)]
struct BandedKernel<F: Float> {
    row_run_offsets: Vec<usize>,
    runs: Vec<KernelRun>,
    weights_re: Vec<F>,
    weights_im: Vec<F>,
}

impl<F: Float> BandedKernel<F> {
    fn from_row_entries(num_rows: usize, rows: &[Vec<(usize, F, F)>]) -> Self {
        let mut row_run_offsets = Vec::with_capacity(num_rows + 1);
        let mut runs = Vec::with_capacity(num_rows);
        let mut weights_re = Vec::new();
        let mut weights_im = Vec::new();

        row_run_offsets.push(0);

        for entries in rows {
            let mut idx = 0usize;
            while idx < entries.len() {
                let start_col = entries[idx].0;
                let weight_offset = weights_re.len();
                let mut prev_col = start_col;

                weights_re.push(entries[idx].1);
                weights_im.push(entries[idx].2);
                idx += 1;

                while idx < entries.len() && entries[idx].0 == prev_col + 1 {
                    prev_col = entries[idx].0;
                    weights_re.push(entries[idx].1);
                    weights_im.push(entries[idx].2);
                    idx += 1;
                }

                runs.push(KernelRun {
                    start_col,
                    weight_offset,
                    len: weights_re.len() - weight_offset,
                });
            }

            row_run_offsets.push(runs.len());
        }

        Self {
            row_run_offsets,
            runs,
            weights_re,
            weights_im,
        }
    }
}

/// Reusable sparse-kernel FFT Constant-Q Transform plan (`#![forbid(unsafe_code)]`,
/// `no_std + alloc`, zero warm heap allocations).
#[derive(Clone, Debug)]
pub struct CqtPlan<F: Float> {
    opts: CqtOptions,
    q_factor: f64,
    nfft: usize,
    freqs_hz: Vec<F>,
    rfft: RfftPlan<F>,
    pos_kernel: BandedKernel<F>,
    neg_kernel: BandedKernel<F>,
}

impl<F: Float> CqtPlan<F> {
    /// Construct a sparse-kernel Constant-Q Transform plan.
    ///
    /// Precomputes Parseval-calibrated sparse frequency-domain atoms so each warm frame costs
    /// one real FFT of length `nfft` plus a sparse dot product with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if sample rate, `f_min_hz`, `bins_per_octave`,
    /// `num_bins`, `hop_len`, `q_scale`, or `sparsity_threshold` are invalid, or if the highest
    /// bin frequency reaches or exceeds Nyquist (`sample_rate_hz / 2`).
    pub fn new(opts: CqtOptions) -> Result<Self, SpectralError> {
        if !opts.sample_rate_hz.is_finite() || opts.sample_rate_hz <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "sample_rate_hz must be finite and positive".into(),
            });
        }

        if !opts.f_min_hz.is_finite() || opts.f_min_hz <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "f_min_hz must be finite and positive".into(),
            });
        }

        if opts.bins_per_octave == 0 || opts.num_bins == 0 || opts.hop_len == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "bins_per_octave, num_bins, and hop_len must all be >= 1".into(),
            });
        }

        if !opts.q_scale.is_finite() || opts.q_scale <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "q_scale must be finite and positive".into(),
            });
        }

        if !opts.sparsity_threshold.is_finite()
            || opts.sparsity_threshold < 0.0
            || opts.sparsity_threshold >= 1.0
        {
            return Err(SpectralError::InvalidParameter {
                message: "sparsity_threshold must lie in [0, 1)".into(),
            });
        }

        let b_f = opts.bins_per_octave as f64;
        let f_max = opts.f_min_hz * Elementary::powf(2.0, ((opts.num_bins - 1) as f64) / b_f);
        let nyquist = 0.5 * opts.sample_rate_hz;

        if !f_max.is_finite() || f_max >= nyquist {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "highest CQT bin ({f_max:.3} Hz) must lie strictly below Nyquist ({nyquist:.3} Hz)"
                ),
            });
        }

        let q_factor = opts.q_scale / (Elementary::powf(2.0, 1.0 / b_f) - 1.0);
        let max_atom_len_f = (q_factor * opts.sample_rate_hz / opts.f_min_hz).ceil();

        if !max_atom_len_f.is_finite() || max_atom_len_f > (1usize << 24) as f64 {
            return Err(SpectralError::InvalidParameter {
                message: "lowest-frequency CQT atom length exceeds practical FFT limits".into(),
            });
        }

        let max_atom_len = (max_atom_len_f as usize).max(4);
        let nfft = next_fast_len(max_atom_len);
        let rfft = RfftPlan::<F>::new(nfft)?;
        let cfft = FftPlan::<f64>::new(nfft)?;
        let mut ws = FftWorkspace::new();

        let half = nfft / 2;
        let inv_nfft = 1.0 / (nfft as f64);

        let mut freqs_hz = Vec::with_capacity(opts.num_bins);
        let mut pos_rows: Vec<Vec<(usize, F, F)>> = Vec::with_capacity(opts.num_bins);
        let mut neg_rows: Vec<Vec<(usize, F, F)>> = Vec::with_capacity(opts.num_bins);
        let mut atom = vec![Complex::new(0.0_f64, 0.0_f64); nfft];

        for k in 0..opts.num_bins {
            let fk = opts.f_min_hz * Elementary::powf(2.0, (k as f64) / b_f);
            freqs_hz.push(F::from_f64(fk));

            let nk = ((q_factor * opts.sample_rate_hz / fk).round() as usize).clamp(2, nfft);
            let win =
                WindowCoefficients::<f64>::generate(opts.window, nk, WindowSymmetry::Periodic)?;
            let inv_wsum = 1.0 / win.sum();
            let start = (nfft - nk) / 2;
            let center = 0.5 * (nfft as f64);
            let omega = TAU * fk / opts.sample_rate_hz;

            atom.fill(Complex::new(0.0, 0.0));
            for (n, &wn) in win.as_slice().iter().enumerate() {
                let idx = start + n;
                let phase = omega * ((idx as f64) - center);
                let (s, c) = Elementary::sin_cos(phase);
                let amp = wn * inv_wsum;
                atom[idx] = Complex::new(amp * c, amp * s);
            }

            cfft.forward_with(&mut atom, &mut ws)?;

            // Find peak spectral magnitude for relative pruning.
            let mut peak_sq = 0.0_f64;
            for &g in &atom {
                let mag_sq = g.re * g.re + g.im * g.im;
                if mag_sq > peak_sq {
                    peak_sq = mag_sq;
                }
            }
            let thresh_sq = (opts.sparsity_threshold * opts.sparsity_threshold) * peak_sq;

            // Positive-frequency bins `m in 0..=half`: inner product uses `conj(G_k[m]) / N_fft`.
            let mut p_row = Vec::new();
            for (m, &g) in atom.iter().enumerate().take(half + 1) {
                if g.re * g.re + g.im * g.im > thresh_sq {
                    p_row.push((
                        m,
                        F::from_f64(g.re * inv_nfft),
                        F::from_f64(-g.im * inv_nfft),
                    ));
                }
            }
            pos_rows.push(p_row);

            // Negative-frequency bins in ascending `sym_bin = nfft - m` order so runs stay
            // contiguous (`X[m] = conj(X[sym_bin])`).
            let mut n_row = Vec::new();
            for m in ((half + 1)..nfft).rev() {
                let g = atom[m];
                if g.re * g.re + g.im * g.im > thresh_sq {
                    let sym_bin = nfft - m;
                    n_row.push((
                        sym_bin,
                        F::from_f64(g.re * inv_nfft),
                        F::from_f64(-g.im * inv_nfft),
                    ));
                }
            }
            neg_rows.push(n_row);
        }

        let pos_kernel = BandedKernel::from_row_entries(opts.num_bins, &pos_rows);
        let neg_kernel = BandedKernel::from_row_entries(opts.num_bins, &neg_rows);

        Ok(Self {
            opts,
            q_factor,
            nfft,
            freqs_hz,
            rfft,
            pos_kernel,
            neg_kernel,
        })
    }

    /// Borrow the configured [`CqtOptions`].
    #[must_use]
    #[inline]
    pub fn options(&self) -> CqtOptions {
        self.opts
    }

    /// Effective constant quality factor `Q = q_scale / (2^(1/B) - 1)`.
    #[must_use]
    #[inline]
    pub fn q_factor(&self) -> f64 {
        self.q_factor
    }

    /// Common analysis FFT length `N_fft` covering the lowest-frequency atom.
    #[must_use]
    #[inline]
    pub fn nfft(&self) -> usize {
        self.nfft
    }

    /// Number of logarithmic frequency bins per frame.
    #[must_use]
    #[inline]
    pub fn num_bins(&self) -> usize {
        self.opts.num_bins
    }

    /// Borrow the logarithmically spaced center frequencies (Hz).
    #[must_use]
    #[inline]
    pub fn freqs_hz(&self) -> &[F] {
        &self.freqs_hz
    }

    /// Total non-zero sparse spectral kernel entries stored across all bins.
    #[must_use]
    #[inline]
    pub fn kernel_nnz(&self) -> usize {
        self.pos_kernel.weights_re.len() + self.neg_kernel.weights_re.len()
    }

    /// Number of CQT frames produced for a signal of length `signal_len`.
    #[must_use]
    pub fn frame_count(&self, signal_len: usize) -> usize {
        if signal_len == 0 {
            return 0;
        }

        if self.opts.center {
            (signal_len - 1) / self.opts.hop_len + 1
        } else if signal_len < self.nfft {
            0
        } else {
            (signal_len - self.nfft) / self.opts.hop_len + 1
        }
    }

    /// Caller scratch requirement for [`Self::cqt_frame_into_with_stack`] and
    /// [`Self::cqt_into_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        let spec_len = self.rfft.spectrum_len();

        StackReq::new::<F>(self.nfft)
            .and(StackReq::new::<Complex<F>>(spec_len))
            .and(StackReq::new::<F>(spec_len))
            .and(StackReq::new::<F>(spec_len))
            .and(self.rfft.forward_scratch_req())
    }

    /// Evaluate the sparse spectral kernel inner product for one pre-packed length-`nfft` real
    /// frame directly into `out_bins` (length `self.num_bins()`) with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `frame_samples.len() != self.nfft()` or
    /// `out_bins.len() != self.num_bins()`, or [`SpectralError::Fft`] if `stack` is smaller than
    /// [`Self::scratch_req`].
    pub fn cqt_frame_into_with_stack(
        &self,
        frame_samples: &[F],
        out_bins: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        if frame_samples.len() != self.nfft {
            return Err(SpectralError::LengthMismatch {
                expected: self.nfft,
                actual: frame_samples.len(),
            });
        }

        if out_bins.len() != self.opts.num_bins {
            return Err(SpectralError::LengthMismatch {
                expected: self.opts.num_bins,
                actual: out_bins.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let spec_len = self.rfft.spectrum_len();
        let (mut spec, rest) = stack.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
        let (mut spec_re, rest) = rest.make_with(spec_len, |_| F::ZERO);
        let (mut spec_im, rest) = rest.make_with(spec_len, |_| F::ZERO);

        self.rfft
            .forward_with_stack(frame_samples, &mut spec, rest)?;

        self.apply_sparse_kernel(&spec, &mut spec_re, &mut spec_im, out_bins);
        Ok(())
    }

    /// Evaluate a single length-`nfft` real frame into `out_bins` reusing [`FftWorkspace`]
    /// with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Propagates length and FFT errors from [`Self::cqt_frame_into_with_stack`].
    #[inline]
    pub fn cqt_frame_into_with(
        &self,
        frame_samples: &[F],
        out_bins: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.cqt_frame_into_with_stack(frame_samples, out_bins, stack)
    }

    /// Compute the full CQT spectrogram of `samples` into row-major `out_frames`
    /// (`frame_count(samples.len()) * num_bins`) with zero warm heap allocations, returning
    /// the number of frames written.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `frame_count(samples.len()) == 0`,
    /// [`SpectralError::LengthMismatch`] if `out_frames.len() != num_frames * self.num_bins()`,
    /// or [`SpectralError::Fft`] if `stack` is smaller than [`Self::scratch_req`].
    pub fn cqt_into_with_stack(
        &self,
        samples: &[F],
        out_frames: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<usize, SpectralError> {
        let num_frames = self.frame_count(samples.len());
        if num_frames == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "signal is too short to produce at least one CQT frame".into(),
            });
        }

        let expected = num_frames * self.opts.num_bins;
        if out_frames.len() != expected {
            return Err(SpectralError::LengthMismatch {
                expected,
                actual: out_frames.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let spec_len = self.rfft.spectrum_len();
        let (mut frame_buf, rest) = stack.make_with(self.nfft, |_| F::ZERO);
        let (mut spec, rest) = rest.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
        let (mut spec_re, rest) = rest.make_with(spec_len, |_| F::ZERO);
        let (mut spec_im, rest) = rest.make_with(spec_len, |_| F::ZERO);
        let half = self.nfft / 2;
        let sig_len = samples.len();

        for t in 0..num_frames {
            let frame_slice: &[F] = if !self.opts.center {
                let src_start = t * self.opts.hop_len;
                &samples[src_start..src_start + self.nfft]
            } else {
                let center_idx = t * self.opts.hop_len;
                if center_idx >= half && (center_idx - half) + self.nfft <= sig_len {
                    // Interior frame: pass directly to RFFT with zero copy and zero memset.
                    let src_start = center_idx - half;
                    &samples[src_start..src_start + self.nfft]
                } else {
                    // Boundary frame: zero only out-of-bounds margins and copy interior slice.
                    let left_zero = half.saturating_sub(center_idx);
                    let src_start = center_idx.saturating_sub(half);
                    let copy_len = (self.nfft - left_zero).min(sig_len.saturating_sub(src_start));
                    let right_start = left_zero + copy_len;

                    if left_zero > 0 {
                        frame_buf[..left_zero].fill(F::ZERO);
                    }

                    frame_buf[left_zero..right_start]
                        .copy_from_slice(&samples[src_start..src_start + copy_len]);

                    if right_start < self.nfft {
                        frame_buf[right_start..self.nfft].fill(F::ZERO);
                    }

                    &frame_buf[..self.nfft]
                }
            };

            self.rfft.forward_with_stack(frame_slice, &mut spec, rest)?;

            let dst_off = t * self.opts.num_bins;
            self.apply_sparse_kernel(
                &spec,
                &mut spec_re,
                &mut spec_im,
                &mut out_frames[dst_off..dst_off + self.opts.num_bins],
            );
        }

        Ok(num_frames)
    }

    /// Compute the full CQT spectrogram into `out_frames` reusing [`FftWorkspace`] with zero
    /// warm heap allocations.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::cqt_into_with_stack`].
    #[inline]
    pub fn cqt_into_with(
        &self,
        samples: &[F],
        out_frames: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<usize, SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.cqt_into_with_stack(samples, out_frames, stack)
    }

    /// Compute the Constant-Q Transform spectrogram of `samples`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `samples` is too short or non-finite, or
    /// [`SpectralError::Fft`] if an FFT error occurs.
    pub fn cqt(&self, samples: &[F]) -> Result<CqtReport<F>, SpectralError> {
        let num_frames = self.frame_count(samples.len());
        if num_frames == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "signal is too short to produce at least one CQT frame".into(),
            });
        }

        let mut frames = vec![Complex::new(F::ZERO, F::ZERO); num_frames * self.opts.num_bins];
        let mut mem = MemBuffer::new(self.scratch_req());
        let _ = self.cqt_into_with_stack(samples, &mut frames, MemStack::new(&mut mem))?;

        let inv_fs = 1.0 / self.opts.sample_rate_hz;
        let half = 0.5 * (self.nfft as f64);
        let times_s: Vec<F> = (0..num_frames)
            .map(|t| {
                let sample_pos = if self.opts.center {
                    (t * self.opts.hop_len) as f64
                } else {
                    ((t * self.opts.hop_len) as f64) + half
                };
                F::from_f64(sample_pos * inv_fs)
            })
            .collect();

        Ok(CqtReport {
            freqs_hz: self.freqs_hz.clone(),
            times_s,
            frames,
            num_frames,
            num_bins: self.opts.num_bins,
            bins_per_octave: self.opts.bins_per_octave,
            f_min_hz: F::from_f64(self.opts.f_min_hz),
        })
    }

    #[inline]
    fn apply_sparse_kernel(
        &self,
        spec: &[Complex<F>],
        spec_re: &mut [F],
        spec_im: &mut [F],
        out_bins: &mut [Complex<F>],
    ) {
        // Deinterleave Hermitian spectrum once per frame so all `num_bins` contiguous runs execute
        // pure SoA SIMD FMA dot products in native `F` without indirect gathers or `f64` casts.
        for ((sr, si), &z) in spec_re.iter_mut().zip(spec_im.iter_mut()).zip(spec.iter()) {
            *sr = z.re;
            *si = z.im;
        }

        let has_neg = !self.neg_kernel.runs.is_empty();
        let pos_re = &self.pos_kernel.weights_re;
        let pos_im = &self.pos_kernel.weights_im;
        let neg_re = &self.neg_kernel.weights_re;
        let neg_im = &self.neg_kernel.weights_im;

        for (k, out) in out_bins.iter_mut().enumerate() {
            let mut acc_re = F::ZERO;
            let mut acc_im = F::ZERO;

            let p_run_start = self.pos_kernel.row_run_offsets[k];
            let p_run_end = self.pos_kernel.row_run_offsets[k + 1];

            for run in &self.pos_kernel.runs[p_run_start..p_run_end] {
                let xr = &spec_re[run.start_col..run.start_col + run.len];
                let xi = &spec_im[run.start_col..run.start_col + run.len];
                let wr = &pos_re[run.weight_offset..run.weight_offset + run.len];
                let wi = &pos_im[run.weight_offset..run.weight_offset + run.len];

                let (r, i) = dot_complex_soa(xr, xi, wr, wi);
                acc_re += r;
                acc_im += i;
            }

            if has_neg {
                let n_run_start = self.neg_kernel.row_run_offsets[k];
                let n_run_end = self.neg_kernel.row_run_offsets[k + 1];

                for run in &self.neg_kernel.runs[n_run_start..n_run_end] {
                    let xr = &spec_re[run.start_col..run.start_col + run.len];
                    let xi = &spec_im[run.start_col..run.start_col + run.len];
                    let wr = &neg_re[run.weight_offset..run.weight_offset + run.len];
                    let wi = &neg_im[run.weight_offset..run.weight_offset + run.len];

                    // Hermitian negative bin: conj(X[bin]) * w = (xr - i*xi)(wr + i*wi).
                    let (r, i) = dot_conj_complex_soa(xr, xi, wr, wi);
                    acc_re += r;
                    acc_im += i;
                }
            }

            *out = Complex::new(acc_re, acc_im);
        }
    }
}

/// Contiguous SoA complex inner product `sum (xr + i*xi) * (wr + i*wi)` with 4-way FMA unrolling.
#[inline(always)]
fn dot_complex_soa<F: Float>(xr: &[F], xi: &[F], wr: &[F], wi: &[F]) -> (F, F) {
    let mut r0 = F::ZERO;
    let mut r1 = F::ZERO;
    let mut r2 = F::ZERO;
    let mut r3 = F::ZERO;
    let mut i0 = F::ZERO;
    let mut i1 = F::ZERO;
    let mut i2 = F::ZERO;
    let mut i3 = F::ZERO;

    let (xr4, xr_rem) = xr.as_chunks::<4>();
    let (xi4, xi_rem) = xi.as_chunks::<4>();
    let (wr4, wr_rem) = wr.as_chunks::<4>();
    let (wi4, wi_rem) = wi.as_chunks::<4>();

    for (((a, b), c), d) in xr4.iter().zip(xi4).zip(wr4).zip(wi4) {
        r0 = a[0].mul_add(c[0], r0) - b[0] * d[0];
        i0 = a[0].mul_add(d[0], i0) + b[0] * c[0];

        r1 = a[1].mul_add(c[1], r1) - b[1] * d[1];
        i1 = a[1].mul_add(d[1], i1) + b[1] * c[1];

        r2 = a[2].mul_add(c[2], r2) - b[2] * d[2];
        i2 = a[2].mul_add(d[2], i2) + b[2] * c[2];

        r3 = a[3].mul_add(c[3], r3) - b[3] * d[3];
        i3 = a[3].mul_add(d[3], i3) + b[3] * c[3];
    }

    let mut re = (r0 + r1) + (r2 + r3);
    let mut im = (i0 + i1) + (i2 + i3);

    for (((&a, &b), &c), &d) in xr_rem.iter().zip(xi_rem).zip(wr_rem).zip(wi_rem) {
        re = a.mul_add(c, re) - b * d;
        im = a.mul_add(d, im) + b * c;
    }

    (re, im)
}

/// Contiguous SoA conjugated inner product `sum (xr - i*xi) * (wr + i*wi)`.
#[inline(always)]
fn dot_conj_complex_soa<F: Float>(xr: &[F], xi: &[F], wr: &[F], wi: &[F]) -> (F, F) {
    let mut re = F::ZERO;
    let mut im = F::ZERO;

    for (((&a, &b), &c), &d) in xr.iter().zip(xi).zip(wr).zip(wi) {
        re = a.mul_add(c, re) + b * d;
        im = a.mul_add(d, im) - b * c;
    }

    (re, im)
}

/// VCO / PLL instantaneous-frequency startup and lock-settling profile returned by
/// [`vco_lock_profile`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VcoLockReport<F> {
    /// Frame center timestamps in seconds.
    pub times_s: Vec<F>,
    /// Parabolic-refined instantaneous ridge frequency `f(t)` in Hz per frame.
    pub inst_freq_hz: Vec<F>,
    /// Peak CQT magnitude per frame.
    pub peak_magnitudes: Vec<F>,
    /// Target steady-state lock frequency in Hz.
    pub target_freq_hz: F,
    /// Frequency lock tolerance band `+/- lock_tolerance_hz` in Hz.
    pub lock_tolerance_hz: F,
    /// Earliest timestamp (seconds) from which `|f(t) - target_freq_hz| <= lock_tolerance_hz`
    /// continuously through the end of the capture (`None` if the oscillator never stays locked).
    pub lock_time_s: Option<F>,
    /// Peak frequency overshoot beyond `target_freq_hz` along the step direction (Hz, `>= 0`).
    pub max_overshoot_hz: F,
    /// Peak frequency overshoot as a percentage of the initial frequency step (or target when
    /// initial step is zero).
    pub max_overshoot_pct: F,
    /// Final steady-state frequency error `inst_freq_hz.last() - target_freq_hz` in Hz.
    pub final_freq_error_hz: F,
}

/// Track a VCO/PLL instantaneous-frequency ridge across a [`CqtReport`] using log-magnitude
/// parabolic sub-bin refinement and extract lock settle time and overshoot metrics.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `report` has zero frames or bins, or if
/// `target_freq_hz` or `lock_tolerance_hz` is non-positive or non-finite.
pub fn vco_lock_profile<F: Float>(
    report: &CqtReport<F>,
    target_freq_hz: F,
    lock_tolerance_hz: F,
) -> Result<VcoLockReport<F>, SpectralError> {
    if report.num_frames == 0 || report.num_bins == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "CqtReport must contain at least one frame and one frequency bin".into(),
        });
    }

    let target = target_freq_hz.to_f64();
    let tol = lock_tolerance_hz.to_f64();

    if !target.is_finite() || target <= 0.0 || !tol.is_finite() || tol <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "target_freq_hz and lock_tolerance_hz must be finite and positive".into(),
        });
    }

    let f_min = report.f_min_hz.to_f64();
    let inv_b = 1.0 / (report.bins_per_octave as f64);

    let mut inst_freq_hz = Vec::with_capacity(report.num_frames);
    let mut peak_magnitudes = Vec::with_capacity(report.num_frames);

    for t in 0..report.num_frames {
        let frame = report.frame(t);
        let mut peak_bin = 0usize;
        let mut peak_sq = -1.0_f64;

        for (k, c) in frame.iter().enumerate() {
            let re = c.re.to_f64();
            let im = c.im.to_f64();
            let sq = re * re + im * im;
            if sq > peak_sq {
                peak_sq = sq;
                peak_bin = k;
            }
        }

        let peak_mag = frame[peak_bin]
            .re
            .to_f64()
            .hypot(frame[peak_bin].im.to_f64());

        let refined_bin = if peak_bin > 0 && peak_bin + 1 < report.num_bins && peak_mag > 0.0 {
            let m_prev = frame[peak_bin - 1]
                .re
                .to_f64()
                .hypot(frame[peak_bin - 1].im.to_f64());
            let m_next = frame[peak_bin + 1]
                .re
                .to_f64()
                .hypot(frame[peak_bin + 1].im.to_f64());

            if m_prev > 0.0 && m_next > 0.0 {
                let triplet = [m_prev, peak_mag, m_next];
                refine_peak_parabolic(&triplet, 1, PeakScale::Log)
                    .map(|p| (peak_bin as f64) + (p.bin - 1.0))
                    .unwrap_or(peak_bin as f64)
            } else {
                peak_bin as f64
            }
        } else {
            peak_bin as f64
        };

        let f_inst = f_min * Elementary::powf(2.0, refined_bin * inv_b);
        inst_freq_hz.push(F::from_f64(f_inst));
        peak_magnitudes.push(F::from_f64(peak_mag.max(0.0)));
    }

    // Earliest index after which frequency remains within `+/- tol` continuously to the end.
    let mut lock_idx: Option<usize> = None;
    for t in (0..report.num_frames).rev() {
        let err = (inst_freq_hz[t].to_f64() - target).abs();
        if err <= tol {
            lock_idx = Some(t);
        } else {
            break;
        }
    }

    let f_init = inst_freq_hz[0].to_f64();
    let step_up = target >= f_init;
    let mut max_overshoot_hz = 0.0_f64;

    for &f in &inst_freq_hz {
        let fv = f.to_f64();
        let over = if step_up { fv - target } else { target - fv };
        if over > max_overshoot_hz {
            max_overshoot_hz = over;
        }
    }

    let step_span = (target - f_init).abs();
    let ref_span = if step_span > 1e-9 * target {
        step_span
    } else {
        target
    };
    let max_overshoot_pct = 100.0 * max_overshoot_hz / ref_span;
    let final_freq_error_hz = inst_freq_hz[report.num_frames - 1].to_f64() - target;

    Ok(VcoLockReport {
        times_s: report.times_s.clone(),
        inst_freq_hz,
        peak_magnitudes,
        target_freq_hz,
        lock_tolerance_hz,
        lock_time_s: lock_idx.map(|i| report.times_s[i]),
        max_overshoot_hz: F::from_f64(max_overshoot_hz),
        max_overshoot_pct: F::from_f64(max_overshoot_pct),
        final_freq_error_hz: F::from_f64(final_freq_error_hz),
    })
}
