//! AMD HIP GPU Short-Time Fourier Transform ([`HipStftPlan`]) matching
//! [`furrier_spectral::StftPlan`] with GPU framing/windowing and batched GPU RFFT/IRFFT.
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;

use broomstick_complex::Complex;
use cauldrun_hip::{Dim3, HipBuffer, HipContext, HipError};
use furrier_core::FftError;
use furrier_spectral::{
    SpectralError, StftOptions, StftReport, WindowCoefficients, WindowSymmetry,
};

use crate::HipFftError;
use crate::kernels::{WindowFrameParams, launch_explicit};
use crate::plan1d::{SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use crate::rfft::HipRfftPlan;
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

/// Reusable AMD HIP GPU Short-Time Fourier Transform (`STFT` / `ISTFT`) plan matching
/// [`furrier_spectral::StftPlan`].
pub struct HipStftPlan<S: HipScalar> {
    opts: StftOptions,
    nfft: usize,
    window: WindowCoefficients<S>,
    dev_window: HipBuffer,
    rfft: HipRfftPlan<S>,
}

impl<S: HipScalar> fmt::Debug for HipStftPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipStftPlan")
            .field("scalar", &S::LABEL)
            .field("opts", &self.opts)
            .field("nfft", &self.nfft)
            .finish()
    }
}

impl<S: HipScalar> HipStftPlan<S> {
    /// Construct a GPU STFT/ISTFT plan from `opts` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on invalid options, or [`HipFftError::Hip`].
    pub fn new(opts: StftOptions) -> Result<Self, HipFftError> {
        Self::with_precision(opts, HipFftPrecision::Auto)
    }

    /// Construct a GPU STFT/ISTFT plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`], [`HipFftError::Fft`], or [`HipFftError::Hip`].
    pub fn with_precision(
        opts: StftOptions,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, opts, precision)
    }

    /// Construct a GPU STFT/ISTFT plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`], [`HipFftError::Fft`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        opts: StftOptions,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if opts.window_len == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "STFT window_len must be at least 1".into(),
            }
            .into());
        }
        if opts.hop_len == 0 || opts.hop_len > opts.window_len {
            return Err(SpectralError::InvalidParameter {
                message: "STFT hop_len must satisfy 1 <= hop_len <= window_len".into(),
            }
            .into());
        }
        let nfft = opts.effective_nfft();
        if nfft < opts.window_len {
            return Err(SpectralError::InvalidParameter {
                message: "STFT nfft must be >= window_len".into(),
            }
            .into());
        }

        let window = WindowCoefficients::<S>::generate(
            opts.window,
            opts.window_len,
            WindowSymmetry::Periodic,
        )?;
        let rfft = HipRfftPlan::<S>::with_context_and_precision(ctx, nfft, precision)?;
        let win_f64: Vec<f64> = window.as_slice().iter().map(|v| v.to_f64()).collect();
        let dev_window = S::upload_real_table(ctx, rfft.gpu_precision(), &win_f64)?;

        Ok(Self {
            opts,
            nfft,
            window,
            dev_window,
            rfft,
        })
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
    pub fn window(&self) -> &WindowCoefficients<S> {
        &self.window
    }

    /// Number of Hermitian frequency bins per frame (`nfft / 2 + 1`).
    #[must_use]
    #[inline]
    pub fn freq_bins(&self) -> usize {
        self.rfft.spectrum_len()
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.rfft.context()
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

    /// Compute the Constant Overlap-Add (`COLA`) linear window envelope ratio.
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
            min_env = min_env.min(sum);
            max_env = max_env.max(sum);
        }
        if max_env <= 0.0 {
            0.0
        } else {
            min_env / max_env
        }
    }

    /// Return `true` when the linear overlap-add envelope satisfies strict COLA (`1 - ratio < 1e-6`).
    #[must_use]
    #[inline]
    pub fn check_cola(&self) -> bool {
        let r = self.cola_ratio();
        r > 0.0 && (1.0 - r).abs() < 1e-6
    }

    /// Compute the weighted overlap-add (`NOLA`) squared-window envelope ratio.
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
            min_env = min_env.min(sum);
            max_env = max_env.max(sum);
        }
        if max_env <= 0.0 {
            0.0
        } else {
            min_env / max_env
        }
    }

    /// Return `true` when the squared-window overlap envelope satisfies NOLA (`ratio > 1e-10`).
    #[must_use]
    #[inline]
    pub fn check_nola(&self) -> bool {
        self.nola_ratio() > 1e-10
    }

    /// Compute the forward STFT on GPU using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on invalid `sample_rate_hz` or empty `signal`, or
    /// [`HipFftError::Hip`].
    pub fn stft_with(
        &self,
        signal: &[S],
        sample_rate_hz: S,
        ws: &mut HipWorkspace,
    ) -> Result<StftReport<S>, HipFftError> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= S::ZERO {
            return Err(SpectralError::InvalidParameter {
                message: "sample_rate_hz must be positive and finite".into(),
            }
            .into());
        }
        if signal.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "STFT input signal must be non-empty".into(),
            }
            .into());
        }

        let win_len = self.opts.window_len;
        let hop = self.opts.hop_len;
        let pad = if self.opts.center { win_len / 2 } else { 0 };
        let num_frames = self.frame_count(signal.len());
        let freq_bins = self.freq_bins();
        let prec = self.rfft.gpu_precision();
        let kernels = self.rfft.kernels();

        let sig_bytes = signal
            .len()
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let sig_span =
            checked_align_up(sig_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let frames_elems = num_frames
            .checked_mul(self.nfft)
            .ok_or(FftError::SizeOverflow)?;
        let frames_bytes = frames_elems
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let dev_p_bytes = sig_span
            .checked_add(frames_bytes)
            .ok_or(FftError::SizeOverflow)?;
        let out_elems = num_frames
            .checked_mul(freq_bins)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = out_elems
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.rfft.checked_scratch_bytes(num_frames)?;

        let (flight, pin_in, pin_out, dev_p, dev_spec, scratch) =
            ws.acquire_io(sig_bytes, out_bytes, dev_p_bytes, out_bytes, scratch_bytes)?;
        S::pack_real_pinned(prec, signal, pin_in);

        let frame_params = WindowFrameParams {
            sig_len: to_u32(signal.len())?,
            seg_len: to_u32(win_len)?,
            hop_len: to_u32(hop)?,
            nfft: to_u32(self.nfft)?,
            num_frames: to_u32(num_frames)?,
            pad_left: to_u32(pad)?,
            detrend_mode: 0,
            _pad: 0,
        };
        let block_x = kernels
            .window_frame_real
            .recommended_1d_block_size(self.nfft);

        flight.record_start()?;
        // SAFETY: `dev_p[0..sig_bytes]` and `dev_p[sig_span..]` are disjoint; all buffers stay
        // alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_p, sig_bytes)?;
            launch_explicit(
                flight,
                &kernels.window_frame_real,
                &[(dev_p, 0), (&self.dev_window, 0), (dev_p, sig_span)],
                &frame_params,
                Dim3::new_1d(to_u32(num_frames)?),
                Dim3::new_1d(block_x),
                0,
            )?;
            self.rfft.encode_forward(
                flight,
                dev_p,
                sig_span,
                dev_spec,
                0,
                scratch.as_deref(),
                0,
                num_frames,
            )?;
            flight.download_async(dev_spec, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        let mut frames = vec![Complex::new(S::ZERO, S::ZERO); out_elems];
        S::unpack_complex_pinned(prec, pin_out, &mut frames);
        ws.set_last_gpu_ms(elapsed);

        let fs = sample_rate_hz.to_f64();
        let df = fs / (self.nfft as f64);
        let freqs: Vec<S> = (0..freq_bins)
            .map(|k| S::from_f64((k as f64) * df))
            .collect();
        let times: Vec<S> = (0..num_frames)
            .map(|f| {
                let center_sample = ((f * hop) as f64) + 0.5 * (win_len as f64) - (pad as f64);
                S::from_f64(center_sample / fs)
            })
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

    /// Compute the forward STFT on GPU (allocating a temporary workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn stft(&self, signal: &[S], sample_rate_hz: S) -> Result<StftReport<S>, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.stft_with(signal, sample_rate_hz, &mut ws)
    }

    /// Reconstruct a time-domain signal from `report` via batched GPU IRFFT + weighted overlap-add.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on shape mismatch or NOLA violation, or [`HipFftError::Hip`].
    pub fn istft_with(
        &self,
        report: &StftReport<S>,
        expected_len: Option<usize>,
        ws: &mut HipWorkspace,
    ) -> Result<Vec<S>, HipFftError> {
        if report.freq_bins != self.freq_bins() {
            return Err(SpectralError::LengthMismatch {
                expected: self.freq_bins(),
                actual: report.freq_bins,
            }
            .into());
        }
        if report.frames.len() != report.num_frames * report.freq_bins {
            return Err(SpectralError::LengthMismatch {
                expected: report.num_frames * report.freq_bins,
                actual: report.frames.len(),
            }
            .into());
        }
        if report.num_frames == 0 {
            return Ok(Vec::new());
        }
        if !self.check_nola() {
            return Err(SpectralError::InvalidParameter {
                message: "STFT window and hop_len violate NOLA (zero squared overlap-add envelope)"
                    .into(),
            }
            .into());
        }

        let mut all_frames = vec![S::ZERO; report.num_frames * self.nfft];
        self.rfft
            .inverse_normalized_batch_with(&report.frames, &mut all_frames, ws)?;

        let win_len = self.opts.window_len;
        let hop = self.opts.hop_len;
        let pad = if self.opts.center { win_len / 2 } else { 0 };
        let total_padded = (report.num_frames - 1) * hop + win_len;
        let mut acc = vec![0.0_f64; total_padded];
        let mut norm = vec![0.0_f64; total_padded];
        let w = self.window.as_slice();

        for f in 0..report.num_frames {
            let frame_time = &all_frames[f * self.nfft..f * self.nfft + win_len];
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

        let target_len = expected_len.unwrap_or(report.signal_len);
        let end = (pad + target_len).min(total_padded);
        let mut out = Vec::with_capacity(target_len);
        for &v in &acc[pad.min(end)..end] {
            out.push(S::from_f64(v));
        }
        while out.len() < target_len {
            out.push(S::ZERO);
        }
        Ok(out)
    }

    /// Reconstruct a time-domain signal from `report` (allocating a temporary workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn istft(
        &self,
        report: &StftReport<S>,
        expected_len: Option<usize>,
    ) -> Result<Vec<S>, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.istft_with(report, expected_len, &mut ws)
    }
}
