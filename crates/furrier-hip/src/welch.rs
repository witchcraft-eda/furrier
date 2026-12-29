//! AMD HIP GPU Welch Power Spectral Density ([`HipWelchPlan`]) matching
//! [`furrier_spectral::WelchPlan`] with GPU detrending/windowing, batched RFFT, and FP64 PSD accumulation.
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;

use cauldrun_hip::{Dim3, HipBuffer, HipContext, HipError};
use furrier_core::FftError;
use furrier_spectral::__internal::build_psd_freqs;
use furrier_spectral::{
    Detrend, PsdReport, SpectralError, SpectrumScaling, SpectrumSides, WelchOptions,
    WindowCoefficients, WindowSymmetry,
};

use crate::HipFftError;
use crate::graph::{DispatchTarget, HipFftGraph, HipGraphBuffer, HipGraphScratch};
use crate::kernels::{PsdAccumParams, WindowFrameParams};
use crate::plan1d::{SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use crate::rfft::HipRfftPlan;
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

/// Reusable AMD HIP GPU Welch PSD plan matching [`furrier_spectral::WelchPlan`].
pub struct HipWelchPlan<S: HipScalar> {
    opts: WelchOptions,
    nfft: usize,
    step: usize,
    window: WindowCoefficients<S>,
    dev_window: HipBuffer,
    rfft: HipRfftPlan<S>,
}

impl<S: HipScalar> fmt::Debug for HipWelchPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipWelchPlan")
            .field("scalar", &S::LABEL)
            .field("opts", &self.opts)
            .field("nfft", &self.nfft)
            .finish()
    }
}

impl<S: HipScalar> HipWelchPlan<S> {
    /// Construct a GPU Welch PSD plan from `opts` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on invalid options, or [`HipFftError::Hip`].
    pub fn new(opts: WelchOptions) -> Result<Self, HipFftError> {
        Self::with_precision(opts, HipFftPrecision::Auto)
    }

    /// Construct a GPU Welch PSD plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`], [`HipFftError::Fft`], or [`HipFftError::Hip`].
    pub fn with_precision(
        opts: WelchOptions,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, opts, precision)
    }

    /// Construct a GPU Welch PSD plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`], [`HipFftError::Fft`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        opts: WelchOptions,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if opts.segment_len == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "segment_len must be at least 1".into(),
            }
            .into());
        }
        if opts.overlap >= opts.segment_len {
            return Err(SpectralError::InvalidParameter {
                message: "overlap must be strictly less than segment_len".into(),
            }
            .into());
        }
        let nfft = opts.effective_nfft();
        if nfft < opts.segment_len {
            return Err(SpectralError::InvalidParameter {
                message: "nfft must be greater than or equal to segment_len".into(),
            }
            .into());
        }
        let step = opts.segment_len - opts.overlap;
        let window = WindowCoefficients::<S>::generate(
            opts.window,
            opts.segment_len,
            WindowSymmetry::Periodic,
        )?;
        let rfft = HipRfftPlan::<S>::with_context_and_precision(ctx, nfft, precision)?;
        let win_f64: Vec<f64> = window.as_slice().iter().map(|v| v.to_f64()).collect();
        let dev_window = S::upload_real_table(ctx, rfft.gpu_precision(), &win_f64)?;

        Ok(Self {
            opts,
            nfft,
            step,
            window,
            dev_window,
            rfft,
        })
    }

    /// Borrow the Welch configuration.
    #[must_use]
    #[inline]
    pub fn options(&self) -> WelchOptions {
        self.opts
    }

    /// Effective FFT length (`nfft`).
    #[must_use]
    #[inline]
    pub fn nfft(&self) -> usize {
        self.nfft
    }

    /// Number of output spectral bins.
    #[must_use]
    #[inline]
    pub fn bins(&self) -> usize {
        match self.opts.sides {
            SpectrumSides::OneSided => self.rfft.spectrum_len(),
            SpectrumSides::TwoSided => self.nfft,
        }
    }

    /// Borrow the precomputed window coefficients.
    #[must_use]
    #[inline]
    pub fn window(&self) -> &WindowCoefficients<S> {
        &self.window
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.rfft.context()
    }

    fn checked_welch_scratch_layout(
        &self,
        signal_len: usize,
    ) -> Result<(usize, usize, usize, usize, usize), HipFftError> {
        let n_seg = self.opts.segment_len;
        if n_seg > signal_len {
            return Err(SpectralError::InvalidParameter {
                message: "segment_len must satisfy 1 <= segment_len <= samples.len()".into(),
            }
            .into());
        }

        let n_segments = (signal_len - self.opts.overlap) / self.step;
        let spec_len = self.rfft.spectrum_len();
        let prec = self.rfft.gpu_precision();

        let frames_bytes = n_segments
            .checked_mul(self.nfft)
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let frames_span =
            checked_align_up(frames_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let spec_bytes = n_segments
            .checked_mul(spec_len)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let spec_span =
            checked_align_up(spec_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let rfft_scr = self.rfft.checked_scratch_bytes(n_segments)?;
        let total = frames_span
            .checked_add(spec_span)
            .and_then(|v| v.checked_add(rfft_scr))
            .ok_or(FftError::SizeOverflow)?;

        Ok((n_segments, frames_span, spec_span, rfft_scr, total))
    }

    /// Required VRAM scratch buffer size in bytes for [`Self::encode_welch_device`] on a signal
    /// of length `signal_len`.
    #[must_use]
    pub fn device_scratch_bytes(&self, signal_len: usize) -> usize {
        self.checked_welch_scratch_layout(signal_len)
            .map_or(usize::MAX, |(_, _, _, _, total)| total)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_welch_target(
        &self,
        target: &mut DispatchTarget<'_>,
        dev_signal: (&HipBuffer, usize),
        dev_psd_f64_out: (&HipBuffer, usize),
        frames_buf: (&HipBuffer, usize),
        spec_buf: (&HipBuffer, usize),
        rfft_scratch: Option<(&HipBuffer, usize)>,
        signal_len: usize,
        sample_rate_hz: f64,
    ) -> Result<usize, HipFftError> {
        let n_seg = self.opts.segment_len;
        let n_segments = (signal_len - self.opts.overlap) / self.step;
        let spec_len = self.rfft.spectrum_len();
        let kernels = self.rfft.kernels();

        let norm = match self.opts.scaling {
            SpectrumScaling::Density => sample_rate_hz * self.window.power_sum(),
            SpectrumScaling::Power => self.window.sum() * self.window.sum(),
        };
        let inv_scale = 1.0 / (norm * (n_segments as f64));

        let detrend_mode = match self.opts.detrend {
            Detrend::None => 0u32,
            Detrend::Constant => 1u32,
            Detrend::Linear => 2u32,
        };
        let frame_params = WindowFrameParams {
            sig_len: to_u32(signal_len)?,
            seg_len: to_u32(n_seg)?,
            hop_len: to_u32(self.step)?,
            nfft: to_u32(self.nfft)?,
            num_frames: to_u32(n_segments)?,
            pad_left: 0,
            detrend_mode,
            _pad: 0,
        };
        let psd_params = PsdAccumParams {
            spec_len: to_u32(spec_len)?,
            num_segments: to_u32(n_segments)?,
            one_sided: u32::from(self.opts.sides == SpectrumSides::OneSided),
            nfft: to_u32(self.nfft)?,
            scale_f64: inv_scale,
        };
        let block_x = kernels
            .window_frame_real
            .recommended_1d_block_size(self.nfft);
        let (r_scr, r_off) = match rfft_scratch {
            Some((b, o)) => (Some(b), o),
            None => (None, 0),
        };

        // SAFETY: Caller guarantees non-overlapping active stages and validated buffer bounds.
        unsafe {
            target.launch_explicit(
                &kernels.window_frame_real,
                &[dev_signal, (&self.dev_window, 0), frames_buf],
                &frame_params,
                Dim3::new_1d(to_u32(n_segments)?),
                Dim3::new_1d(block_x),
                0,
            )?;
            self.rfft.encode_forward_target(
                target,
                frames_buf.0,
                frames_buf.1,
                spec_buf.0,
                spec_buf.1,
                r_scr,
                r_off,
                n_segments,
            )?;
            target.launch_1d(
                &kernels.psd_accum_real,
                &[spec_buf, dev_psd_f64_out],
                &psd_params,
                spec_len,
            )?;
        }

        Ok(n_segments)
    }

    /// Record a GPU Welch PSD pass (writing `nfft / 2 + 1` FP64 PSD bins into `psd_f64_out`) into
    /// a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] if `sample_rate_hz` is invalid or `signal_len < segment_len`,
    /// [`HipFftError::Fft`] on overflow, or [`HipFftError::Hip`] if buffers are undersized.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_welch_device<'b>(
        &'b self,
        signal: impl Into<HipGraphBuffer<'b>>,
        psd_f64_out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        signal_len: usize,
        sample_rate_hz: S,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        let fs = sample_rate_hz.to_f64();
        if !fs.is_finite() || fs <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "sample_rate_hz must be positive and finite".into(),
            }
            .into());
        }

        let sig_buf = signal.into();
        let out_buf = psd_f64_out.into();
        graph.validate_buffer(sig_buf)?;
        graph.validate_buffer(out_buf)?;

        let prec = self.rfft.gpu_precision();
        let spec_len = self.rfft.spectrum_len();
        let need_sig = signal_len
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let need_out = spec_len
            .checked_mul(size_of::<f64>())
            .ok_or(FftError::SizeOverflow)?;

        if sig_buf.logical_bytes() < need_sig || out_buf.logical_bytes() < need_out {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipWelchPlan IO".into(),
            }
            .into());
        }

        let (_, frames_span, spec_span, rfft_scr, need_scr) =
            self.checked_welch_scratch_layout(signal_len)?;
        let scr_buf = graph
            .resolve_scratch(
                scratch.into(),
                need_scr,
                &[sig_buf, out_buf],
                "HipWelchPlan",
            )?
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipWelchPlan requires scratch buffer".into(),
            })?;

        let ops = [sig_buf, out_buf, scr_buf];
        graph.push_step(&ops, move |target, arena, offsets| {
            let sig = sig_buf.resolve(arena, offsets)?;
            let out = out_buf.resolve(arena, offsets)?;
            let (sb, so) = scr_buf.resolve(arena, offsets)?;
            let spec_off = so.checked_add(frames_span).ok_or(FftError::SizeOverflow)?;
            let rfft_off = spec_off
                .checked_add(spec_span)
                .ok_or(FftError::SizeOverflow)?;
            let r_scr = (rfft_scr > 0).then_some((sb, rfft_off));

            // SAFETY: Graph lifetime `'b` guarantees `self`, external buffers, and arena stay alive.
            unsafe {
                let _ = self.encode_welch_target(
                    target,
                    sig,
                    out,
                    (sb, so),
                    (sb, spec_off),
                    r_scr,
                    signal_len,
                    fs,
                )?;
            }

            Ok(())
        });

        Ok(())
    }

    /// Compute Welch's averaged modified periodogram on GPU using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on invalid `sample_rate_hz` or too-short `samples`,
    /// or [`HipFftError::Hip`].
    pub fn welch_with(
        &self,
        samples: &[S],
        sample_rate_hz: S,
        ws: &mut HipWorkspace,
    ) -> Result<PsdReport<S>, HipFftError> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= S::ZERO {
            return Err(SpectralError::InvalidParameter {
                message: "sample_rate_hz must be positive and finite".into(),
            }
            .into());
        }
        let n_seg = self.opts.segment_len;
        if n_seg > samples.len() {
            return Err(SpectralError::InvalidParameter {
                message: "segment_len must satisfy 1 <= segment_len <= samples.len()".into(),
            }
            .into());
        }
        let n_segments = (samples.len() - self.opts.overlap) / self.step;
        let spec_len = self.rfft.spectrum_len();
        let prec = self.rfft.gpu_precision();
        let fs = sample_rate_hz.to_f64();

        let sig_bytes = samples
            .len()
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let sig_span =
            checked_align_up(sig_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let frames_bytes = n_segments
            .checked_mul(self.nfft)
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let psd_bytes = spec_len
            .checked_mul(size_of::<f64>())
            .ok_or(FftError::SizeOverflow)?;
        let dev_p_bytes = sig_span
            .checked_add(frames_bytes)
            .ok_or(FftError::SizeOverflow)?
            .max(psd_bytes);
        let spec_bytes = n_segments
            .checked_mul(spec_len)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.rfft.checked_scratch_bytes(n_segments)?;

        let (flight, pin_in, pin_out, dev_p, dev_spec, scratch) =
            ws.acquire_io(sig_bytes, psd_bytes, dev_p_bytes, spec_bytes, scratch_bytes)?;
        S::pack_real_pinned(prec, samples, pin_in);
        let rfft_scr = scratch.as_deref().map(|b| (b, 0));

        flight.record_start()?;
        // SAFETY: `dev_p` sub-regions are disjoint during framing and `dev_p[0..psd_bytes]` is
        // only written after `encode_forward` finishes reading `dev_p[sig_span..]`.
        unsafe {
            flight.upload_async(pin_in, dev_p, sig_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            let _ = self.encode_welch_target(
                &mut target,
                (dev_p, 0),
                (dev_p, 0),
                (dev_p, sig_span),
                (dev_spec, 0),
                rfft_scr,
                samples.len(),
                fs,
            )?;
            flight.download_async(dev_p, pin_out, psd_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        let half_psd = pin_out.as_slice::<f64>(spec_len);

        let values: Vec<S> = match self.opts.sides {
            SpectrumSides::OneSided => half_psd.iter().map(|&v| S::from_f64(v)).collect(),
            SpectrumSides::TwoSided => {
                let mut out = vec![S::ZERO; self.nfft];
                for (k, &v) in half_psd.iter().enumerate() {
                    out[k] = S::from_f64(v);
                }
                let mirror_end = self.nfft.div_ceil(2);
                for k in 1..mirror_end {
                    out[self.nfft - k] = out[k];
                }
                out
            }
        };
        ws.set_last_gpu_ms(elapsed);

        let freqs = build_psd_freqs(self.nfft, sample_rate_hz, self.opts.sides);
        let df = fs / (self.nfft as f64);
        let df_win = fs / (n_seg as f64);

        Ok(PsdReport {
            freqs,
            values,
            df: S::from_f64(df),
            enbw_hz: S::from_f64(self.window.enbw() * df_win),
            segments: n_segments,
            nfft: self.nfft,
            scaling: self.opts.scaling,
            sides: self.opts.sides,
        })
    }

    /// Compute Welch's PSD on GPU (allocating a temporary workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn welch(&self, samples: &[S], sample_rate_hz: S) -> Result<PsdReport<S>, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.welch_with(samples, sample_rate_hz, &mut ws)
    }
}
