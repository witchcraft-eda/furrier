//! Short-Time Fourier Transform (`STFT`) and weighted overlap-add inverse (`ISTFT`)
//! with both Constant Overlap-Add (`COLA`) and Non-zero Overlap-Add (`NOLA`) verification.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use broomstick_views::MatrixView;
use dyn_stack::{MemBuffer, MemStack, StackReq};
use furrier_core::{FftWorkspace, RfftPlan};

use crate::window::{Window, WindowCoefficients, WindowSymmetry};
use crate::{SpectralError, check_stack};

/// Configuration for [`StftPlan`] (`STFT` / `ISTFT`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StftOptions {
    /// Analysis/synthesis window length in samples (`>= 1`).
    pub window_len: usize,
    /// Hop size (step between consecutive frames) in samples (`1 <= hop_len <= window_len`).
    pub hop_len: usize,
    /// Optional zero-padded FFT length (`>= window_len`). Defaults to `window_len` when `None`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub nfft: Option<usize>,
    /// Periodic analysis/synthesis window.
    pub window: Window,
    /// When `true` (default), zero-pads `window_len / 2` samples on both ends so frame `0`
    /// is centered at sample `0` and NOLA/COLA holds up to signal boundaries.
    pub center: bool,
}

impl StftOptions {
    /// Construct default STFT options for `window_len` and `hop_len` (Hann window,
    /// no zero-padding, centered framing).
    #[must_use]
    pub fn new(window_len: usize, hop_len: usize) -> Self {
        Self {
            window_len,
            hop_len,
            nfft: None,
            window: Window::Hann,
            center: true,
        }
    }

    /// Resolve effective FFT length (`nfft.unwrap_or(window_len)`).
    #[must_use]
    #[inline]
    pub fn effective_nfft(&self) -> usize {
        self.nfft.unwrap_or(self.window_len)
    }

    /// Set zero-padded FFT length (`nfft >= window_len`).
    #[must_use]
    #[inline]
    pub const fn with_nfft(mut self, nfft: usize) -> Self {
        self.nfft = Some(nfft);
        self
    }

    /// Set analysis/synthesis window.
    #[must_use]
    #[inline]
    pub const fn with_window(mut self, window: Window) -> Self {
        self.window = window;
        self
    }

    /// Enable or disable centered framing (`window_len / 2` zero-padding on both ends).
    #[must_use]
    #[inline]
    pub const fn with_center(mut self, center: bool) -> Self {
        self.center = center;
        self
    }
}

/// Time-frequency STFT spectrogram produced by [`StftPlan::stft`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StftReport<F> {
    /// Non-negative bin frequencies in Hz (length `freq_bins = nfft / 2 + 1`).
    pub freqs: Vec<F>,
    /// Center time of each frame in seconds (length `num_frames`).
    pub times: Vec<F>,
    /// Row-major complex spectrogram (`num_frames * freq_bins`).
    pub frames: Vec<Complex<F>>,
    /// Number of time frames.
    pub num_frames: usize,
    /// Number of Hermitian frequency bins per frame (`nfft / 2 + 1`).
    pub freq_bins: usize,
    /// Original time-domain signal length in samples.
    pub signal_len: usize,
}

impl<F> StftReport<F> {
    /// Borrow the complex spectrum of frame `frame_idx` (`0 <= frame_idx < self.num_frames`).
    #[must_use]
    #[inline]
    pub fn frame(&self, frame_idx: usize) -> &[Complex<F>] {
        let off = frame_idx * self.freq_bins;
        &self.frames[off..off + self.freq_bins]
    }

    /// Borrow the spectrogram as a row-major `num_frames x freq_bins` [`MatrixView`].
    pub fn as_matrix_view(&self) -> MatrixView<'_, Complex<F>> {
        MatrixView::from_row_major(&self.frames, self.num_frames, self.freq_bins)
            .expect("StftReport frames length matches num_frames * freq_bins")
    }
}

/// Reusable Short-Time Fourier Transform (`STFT` / `ISTFT`) plan.
#[derive(Clone, Debug)]
pub struct StftPlan<F: Float> {
    opts: StftOptions,
    nfft: usize,
    window: WindowCoefficients<F>,
    rfft: RfftPlan<F>,
    nola_ok: bool,
}

impl<F: Float> StftPlan<F> {
    /// Construct a reusable STFT/ISTFT plan.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `window_len == 0`,
    /// `hop_len == 0 || hop_len > window_len`, `nfft < window_len`, or the window
    /// parameters are invalid.
    pub fn new(opts: StftOptions) -> Result<Self, SpectralError> {
        if opts.window_len == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "STFT window_len must be at least 1".into(),
            });
        }

        if opts.hop_len == 0 || opts.hop_len > opts.window_len {
            return Err(SpectralError::InvalidParameter {
                message: "STFT hop_len must satisfy 1 <= hop_len <= window_len".into(),
            });
        }

        let nfft = opts.effective_nfft();
        if nfft < opts.window_len {
            return Err(SpectralError::InvalidParameter {
                message: "STFT nfft must be >= window_len".into(),
            });
        }

        let window = WindowCoefficients::<F>::generate(
            opts.window,
            opts.window_len,
            WindowSymmetry::Periodic,
        )?;
        let rfft = RfftPlan::<F>::new(nfft)?;

        let mut plan = Self {
            opts,
            nfft,
            window,
            rfft,
            nola_ok: false,
        };
        plan.nola_ok = plan.check_nola();

        Ok(plan)
    }

    /// Borrow the STFT configuration.
    #[must_use]
    #[inline]
    pub fn options(&self) -> StftOptions {
        self.opts
    }

    /// Effective FFT length (`nfft`).
    #[must_use]
    #[inline]
    pub fn nfft(&self) -> usize {
        self.nfft
    }

    /// Borrow the precomputed analysis/synthesis window.
    #[must_use]
    #[inline]
    pub fn window(&self) -> &WindowCoefficients<F> {
        &self.window
    }

    /// Borrow the underlying real-to-complex FFT plan.
    #[must_use]
    #[inline]
    pub fn rfft(&self) -> &RfftPlan<F> {
        &self.rfft
    }

    /// Number of Hermitian frequency bins per frame (`nfft / 2 + 1`).
    #[must_use]
    #[inline]
    pub fn freq_bins(&self) -> usize {
        self.rfft.spectrum_len()
    }

    /// Compute the number of STFT frames produced for a signal of length `signal_len`.
    #[must_use]
    #[inline]
    pub fn frame_count(&self, signal_len: usize) -> usize {
        let win_len = self.opts.window_len;
        let hop = self.opts.hop_len;
        let pad = if self.opts.center { win_len / 2 } else { 0 };
        let padded_len = signal_len + 2 * pad;

        if padded_len <= win_len {
            1
        } else {
            (padded_len - win_len).div_ceil(hop) + 1
        }
    }

    /// Compute the Constant Overlap-Add (`COLA`) linear window envelope ratio:
    /// `min_r (sum_m w[r + m*H]) / max_r (sum_m w[r + m*H])` over one hop period `0..hop_len`.
    ///
    /// A value of `1.0` indicates exact COLA (for example, periodic Hann at 50% overlap).
    #[must_use]
    pub fn cola_ratio(&self) -> f64 {
        let h = self.opts.hop_len;
        let w = self.window.as_slice();
        let mut min_env = f64::INFINITY;
        let mut max_env = 0.0_f64;

        for r in 0..h {
            let mut sum = 0.0_f64;
            let mut idx = r;
            while idx < w.len() {
                sum += w[idx].to_f64();
                idx += h;
            }

            if sum < min_env {
                min_env = sum;
            }
            if sum > max_env {
                max_env = sum;
            }
        }

        if max_env <= 0.0 {
            0.0
        } else {
            min_env / max_env
        }
    }

    /// Return `true` when the linear overlap-add window sum is constant within `1e-6`
    /// (`1.0 - cola_ratio() < 1e-6`), satisfying the strict Constant Overlap-Add (`COLA`) condition.
    #[must_use]
    #[inline]
    pub fn check_cola(&self) -> bool {
        let r = self.cola_ratio();
        r > 0.0 && (1.0 - r).abs() < 1e-6
    }

    /// Compute the weighted overlap-add (`WOLA` / `NOLA`) squared-window envelope ratio:
    /// `min_r (sum_m w[r + m*H]^2) / max_r (sum_m w[r + m*H]^2)` over one hop period `0..hop_len`.
    ///
    /// Any strictly positive value (`> 1e-10`) indicates lossless weighted overlap-add synthesis
    /// via [`Self::istft`]; `1.0` indicates constant squared-window overlap (e.g. Hann at 75% overlap).
    #[must_use]
    pub fn nola_ratio(&self) -> f64 {
        let h = self.opts.hop_len;
        let w = self.window.as_slice();
        let mut min_env = f64::INFINITY;
        let mut max_env = 0.0_f64;

        for r in 0..h {
            let mut sum = 0.0_f64;
            let mut idx = r;
            while idx < w.len() {
                let v = w[idx].to_f64();
                sum += v * v;
                idx += h;
            }

            if sum < min_env {
                min_env = sum;
            }
            if sum > max_env {
                max_env = sum;
            }
        }

        if max_env <= 0.0 {
            0.0
        } else {
            min_env / max_env
        }
    }

    /// Return `true` when the squared-window overlap envelope is strictly positive everywhere
    /// (`nola_ratio() > 1e-10`), guaranteeing lossless weighted overlap-add [`Self::istft`].
    #[must_use]
    #[inline]
    pub fn check_nola(&self) -> bool {
        self.nola_ratio() > 1e-10
    }

    /// Scratch requirement for [`Self::stft_into_with_stack`].
    #[must_use]
    pub fn stft_scratch_req(&self) -> StackReq {
        StackReq::new::<F>(self.nfft).and(self.rfft.forward_scratch_req())
    }

    /// Compute the forward STFT spectrogram directly into row-major `out_frames`
    /// (length `self.frame_count(signal.len()) * self.freq_bins()`) using caller-owned scratch
    /// with zero heap allocations, returning `num_frames`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `signal` is empty,
    /// [`SpectralError::LengthMismatch`] if
    /// `out_frames.len() != self.frame_count(signal.len()) * self.freq_bins()`, or
    /// [`SpectralError::Fft`] if `stack` is smaller than [`Self::stft_scratch_req`]
    /// (`FftError::ScratchTooSmall`) or an underlying FFT fails.
    pub fn stft_into_with_stack(
        &self,
        signal: &[F],
        out_frames: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<usize, SpectralError> {
        if signal.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "STFT input signal must be non-empty".into(),
            });
        }

        let num_frames = self.frame_count(signal.len());
        let freq_bins = self.freq_bins();
        let expected_len = num_frames * freq_bins;

        if out_frames.len() != expected_len {
            return Err(SpectralError::LengthMismatch {
                expected: expected_len,
                actual: out_frames.len(),
            });
        }

        check_stack(stack, self.stft_scratch_req())?;

        let win_len = self.opts.window_len;
        let hop = self.opts.hop_len;
        let pad = if self.opts.center { win_len / 2 } else { 0 };
        let w = self.window.as_slice();
        let sig_len = signal.len();
        let (mut frame_buf, rest) = stack.make_with(self.nfft, |_| F::ZERO);

        for f in 0..num_frames {
            let start = f * hop;

            if start >= pad && (start - pad) + win_len <= sig_len {
                // Interior frame: branchless SIMD-friendly window multiply; tail `win_len..nfft`
                // stays zeroed across all frames.
                let seg = &signal[(start - pad)..(start - pad) + win_len];
                for (dst, (&x, &wi)) in frame_buf[..win_len]
                    .iter_mut()
                    .zip(seg.iter().zip(w.iter()))
                {
                    *dst = x * wi;
                }
            } else {
                let left_zero = pad.saturating_sub(start).min(win_len);
                let src_start = start.saturating_sub(pad);
                let copy_len = (win_len - left_zero).min(sig_len.saturating_sub(src_start));
                let right_start = left_zero + copy_len;

                if left_zero > 0 {
                    frame_buf[..left_zero].fill(F::ZERO);
                }

                for (dst, (&x, &wi)) in frame_buf[left_zero..right_start].iter_mut().zip(
                    signal[src_start..src_start + copy_len]
                        .iter()
                        .zip(w[left_zero..right_start].iter()),
                ) {
                    *dst = x * wi;
                }

                if right_start < win_len {
                    frame_buf[right_start..win_len].fill(F::ZERO);
                }
            }

            let out = &mut out_frames[f * freq_bins..(f + 1) * freq_bins];
            self.rfft.forward_with_stack(&frame_buf, out, rest)?;
        }

        Ok(num_frames)
    }

    /// Compute the forward STFT spectrogram into `out_frames` reusing a growable [`FftWorkspace`]
    /// with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `signal` is empty,
    /// [`SpectralError::LengthMismatch`] if
    /// `out_frames.len() != self.frame_count(signal.len()) * self.freq_bins()`, or
    /// [`SpectralError::Fft`] if an underlying FFT fails.
    #[inline]
    pub fn stft_into_with(
        &self,
        signal: &[F],
        out_frames: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<usize, SpectralError> {
        let stack = workspace.stack_for(self.stft_scratch_req());
        self.stft_into_with_stack(signal, out_frames, stack)
    }

    /// Compute the forward Short-Time Fourier Transform of `signal`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or
    /// non-finite, or `signal` is empty, or [`SpectralError::Fft`] if an underlying FFT fails.
    pub fn stft(&self, signal: &[F], sample_rate_hz: F) -> Result<StftReport<F>, SpectralError> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= F::ZERO {
            return Err(SpectralError::InvalidParameter {
                message: "sample_rate_hz must be positive and finite".into(),
            });
        }

        if signal.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "STFT input signal must be non-empty".into(),
            });
        }

        let win_len = self.opts.window_len;
        let hop = self.opts.hop_len;
        let pad = if self.opts.center { win_len / 2 } else { 0 };
        let num_frames = self.frame_count(signal.len());
        let freq_bins = self.freq_bins();

        let mut frames = vec![Complex::new(F::ZERO, F::ZERO); num_frames * freq_bins];
        let mut mem = MemBuffer::new(self.stft_scratch_req());
        self.stft_into_with_stack(signal, &mut frames, MemStack::new(&mut mem))?;

        let fs = sample_rate_hz.to_f64();
        let times: Vec<F> = (0..num_frames)
            .map(|f| {
                let center_sample = ((f * hop) as f64) + 0.5 * (win_len as f64) - (pad as f64);
                F::from_f64(center_sample / fs)
            })
            .collect();

        let df = fs / (self.nfft as f64);
        let freqs: Vec<F> = (0..freq_bins)
            .map(|k| F::from_f64((k as f64) * df))
            .collect();

        Ok(StftReport {
            freqs,
            times,
            frames,
            num_frames,
            freq_bins,
            signal_len: signal.len(),
        })
    }

    /// Scratch requirement for [`Self::istft_into_with_stack`] given `num_frames` spectrogram frames.
    #[must_use]
    pub fn istft_scratch_req(&self, num_frames: usize) -> StackReq {
        if num_frames == 0 {
            return StackReq::EMPTY;
        }

        let total_padded = (num_frames - 1) * self.opts.hop_len + self.opts.window_len;

        StackReq::new::<f64>(total_padded)
            .and(StackReq::new::<f64>(total_padded))
            .and(StackReq::new::<F>(self.nfft))
            .and(self.rfft.inverse_scratch_req())
    }

    /// Reconstruct a time-domain signal directly into `out_signal` from row-major `frames`
    /// (`num_frames * self.freq_bins()`) using caller scratch with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `frames.len() != num_frames * self.freq_bins()`,
    /// [`SpectralError::InvalidParameter`] if `num_frames > 0` and the window/hop pair violates
    /// NOLA, or [`SpectralError::Fft`] if `stack` is smaller than [`Self::istft_scratch_req`]
    /// (`FftError::ScratchTooSmall`) or an underlying inverse FFT fails.
    pub fn istft_into_with_stack(
        &self,
        frames: &[Complex<F>],
        num_frames: usize,
        out_signal: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        let freq_bins = self.freq_bins();
        let expected_frames_len = num_frames * freq_bins;

        if frames.len() != expected_frames_len {
            return Err(SpectralError::LengthMismatch {
                expected: expected_frames_len,
                actual: frames.len(),
            });
        }

        if num_frames == 0 {
            out_signal.fill(F::ZERO);
            return Ok(());
        }

        if !self.nola_ok {
            return Err(SpectralError::InvalidParameter {
                message: "STFT window and hop_len violate NOLA (zero squared overlap-add envelope)"
                    .into(),
            });
        }

        check_stack(stack, self.istft_scratch_req(num_frames))?;

        let win_len = self.opts.window_len;
        let hop = self.opts.hop_len;
        let pad = if self.opts.center { win_len / 2 } else { 0 };
        let total_padded = (num_frames - 1) * hop + win_len;

        let (mut acc, rest) = stack.make_with(total_padded, |_| 0.0_f64);
        let (mut norm, rest) = rest.make_with(total_padded, |_| 0.0_f64);
        let (mut frame_time, fft_stack) = rest.make_with(self.nfft, |_| F::ZERO);
        let w = self.window.as_slice();

        for f in 0..num_frames {
            let spec = &frames[f * freq_bins..(f + 1) * freq_bins];
            self.rfft
                .inverse_normalized_with_stack(spec, &mut frame_time, fft_stack)?;

            let start = f * hop;
            for i in 0..win_len {
                let wi = w[i].to_f64();
                acc[start + i] += frame_time[i].to_f64() * wi;
                norm[start + i] += wi * wi;
            }
        }

        let max_norm = norm.iter().copied().fold(0.0_f64, f64::max);
        let floor = max_norm * 1e-12;

        for (a, &n) in acc.iter_mut().zip(norm.iter()) {
            if n > floor {
                *a /= n;
            } else {
                *a = 0.0;
            }
        }

        let target_len = out_signal.len();
        let end = (pad + target_len).min(total_padded);
        let copy_start = pad.min(end);
        let copy_len = end - copy_start;

        for (dst, &v) in out_signal[..copy_len]
            .iter_mut()
            .zip(acc[copy_start..end].iter())
        {
            *dst = F::from_f64(v);
        }

        out_signal[copy_len..].fill(F::ZERO);
        Ok(())
    }

    /// Reconstruct a time-domain signal directly into `out_signal` reusing a growable
    /// [`FftWorkspace`] with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `frames.len() != num_frames * self.freq_bins()`,
    /// [`SpectralError::InvalidParameter`] if `num_frames > 0` and the window/hop pair violates
    /// NOLA, or [`SpectralError::Fft`] if an underlying inverse FFT fails.
    #[inline]
    pub fn istft_into_with(
        &self,
        frames: &[Complex<F>],
        num_frames: usize,
        out_signal: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let stack = workspace.stack_for(self.istft_scratch_req(num_frames));
        self.istft_into_with_stack(frames, num_frames, out_signal, stack)
    }

    /// Reconstruct a time-domain signal from `report` via weighted overlap-add (`ISTFT`).
    ///
    /// Pass `expected_len = None` to recover `report.signal_len` samples.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `report` dimensions do not match this
    /// plan or if the window/hop pair fails the NOLA non-vanishing squared-envelope check.
    pub fn istft(
        &self,
        report: &StftReport<F>,
        expected_len: Option<usize>,
    ) -> Result<Vec<F>, SpectralError> {
        if report.freq_bins != self.freq_bins() {
            return Err(SpectralError::LengthMismatch {
                expected: self.freq_bins(),
                actual: report.freq_bins,
            });
        }

        if report.frames.len() != report.num_frames * report.freq_bins {
            return Err(SpectralError::LengthMismatch {
                expected: report.num_frames * report.freq_bins,
                actual: report.frames.len(),
            });
        }

        if report.num_frames == 0 {
            return Ok(Vec::new());
        }

        let target_len = expected_len.unwrap_or(report.signal_len);
        let mut out = vec![F::ZERO; target_len];
        let mut mem = MemBuffer::new(self.istft_scratch_req(report.num_frames));
        self.istft_into_with_stack(
            &report.frames,
            report.num_frames,
            &mut out,
            MemStack::new(&mut mem),
        )?;

        Ok(out)
    }
}
