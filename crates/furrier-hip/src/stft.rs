//! AMD HIP GPU Short-Time Fourier Transform ([`HipStftPlan`]) matching
//! [`furrier_spectral::StftPlan`] with GPU framing/windowing, fused batched GPU RFFT/IRFFT,
//! GPU weighted overlap-add synthesis, VRAM-resident [`HipCapturedPlan`] (`HipGraphExec`) replay,
//! and 3-stream [`cauldrun_hip::HipTripleBufferedPipeline`] streaming.
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;

use broomstick_complex::Complex;
use cauldrun_hip::{Dim3, HipBuffer, HipContext, HipError, HipFlight, HipPipelineTelemetry};
use furrier_core::FftError;
use furrier_spectral::{
    SpectralError, StftOptions, StftReport, WindowCoefficients, WindowSymmetry,
};

use crate::HipFftError;
use crate::graph::{
    DispatchTarget, GraphCacheKey, HipCapturedPlan, HipFftGraph, HipGraphBuffer, HipGraphScratch,
    PlanGraphCache,
};
use crate::kernels::{IstftOverlapParams, WindowFrameParams};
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
    graph_cache: PlanGraphCache,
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
            graph_cache: PlanGraphCache::new(),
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

    fn checked_stft_scratch_layout(
        &self,
        signal_len: usize,
    ) -> Result<(usize, usize, usize), HipFftError> {
        let num_frames = self.frame_count(signal_len);
        let prec = self.rfft.gpu_precision();
        let frames_bytes = num_frames
            .checked_mul(self.nfft)
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let frames_span =
            checked_align_up(frames_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let rfft_scr = self.rfft.checked_scratch_bytes(num_frames)?;
        let total = frames_span
            .checked_add(rfft_scr)
            .ok_or(FftError::SizeOverflow)?;
        Ok((frames_span, rfft_scr, total))
    }

    /// Required VRAM scratch buffer size in bytes for [`Self::stft_device`] and
    /// [`Self::capture_stft_graph`] on a signal of length `signal_len`.
    #[must_use]
    pub fn stft_scratch_bytes(&self, signal_len: usize) -> usize {
        if signal_len == 0 {
            return 0;
        }
        self.checked_stft_scratch_layout(signal_len)
            .map_or(usize::MAX, |(_, _, total)| total)
    }

    /// Required VRAM scratch buffer size in bytes for [`Self::istft_device`] and
    /// [`Self::capture_istft_graph`] on `num_frames` spectral frames.
    #[must_use]
    pub fn istft_scratch_bytes(&self, num_frames: usize) -> usize {
        if num_frames == 0 {
            return 0;
        }
        let prec = self.rfft.gpu_precision();
        let Ok(frames_bytes) = num_frames
            .checked_mul(self.nfft)
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)
        else {
            return usize::MAX;
        };
        let Some(frames_span) = checked_align_up(frames_bytes, SUB_BUFFER_ALIGN) else {
            return usize::MAX;
        };
        let Ok(rfft_scr) = self.rfft.checked_scratch_bytes(num_frames) else {
            return usize::MAX;
        };
        frames_span.saturating_add(rfft_scr)
    }

    unsafe fn encode_stft_target(
        &self,
        target: &mut DispatchTarget<'_>,
        io: [(&HipBuffer, usize); 3],
        signal_len: usize,
        pad_left: usize,
        num_frames: usize,
    ) -> Result<(), HipFftError> {
        let [
            (dev_signal, sig_offset),
            (dev_spec_out, spec_offset),
            (scratch, scratch_offset),
        ] = io;
        let kernels = self.rfft.kernels();
        let prec = self.rfft.gpu_precision();
        let frames_bytes = num_frames
            .checked_mul(self.nfft)
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let frames_span =
            checked_align_up(frames_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_off = scratch_offset
            .checked_add(frames_span)
            .ok_or(FftError::SizeOverflow)?;
        let rfft_scr = self.rfft.checked_scratch_bytes(num_frames)?;
        let inner_scr = (rfft_scr > 0).then_some(scratch);

        let frame_params = WindowFrameParams {
            sig_len: to_u32(signal_len)?,
            seg_len: to_u32(self.opts.window_len)?,
            hop_len: to_u32(self.opts.hop_len)?,
            nfft: to_u32(self.nfft)?,
            num_frames: to_u32(num_frames)?,
            pad_left: to_u32(pad_left)?,
            detrend_mode: 0,
            _pad: 0,
        };
        let block_x = kernels
            .window_frame_real
            .recommended_1d_block_size(self.nfft);

        // SAFETY: `scratch[scratch_offset..inner_off]` and `scratch[inner_off..]` are disjoint
        // from `dev_signal` and `dev_spec_out`.
        unsafe {
            target.launch_explicit(
                &kernels.window_frame_real,
                &[
                    (dev_signal, sig_offset),
                    (&self.dev_window, 0),
                    (scratch, scratch_offset),
                ],
                &frame_params,
                Dim3::new_1d(to_u32(num_frames)?),
                Dim3::new_1d(block_x),
                0,
            )?;
            self.rfft.encode_forward_target(
                target,
                scratch,
                scratch_offset,
                dev_spec_out,
                spec_offset,
                inner_scr,
                inner_off,
                num_frames,
            )?;
        }
        Ok(())
    }

    unsafe fn encode_istft_target(
        &self,
        target: &mut DispatchTarget<'_>,
        io: [(&HipBuffer, usize); 3],
        num_frames: usize,
        target_len: usize,
    ) -> Result<(), HipFftError> {
        let [
            (dev_spec, spec_offset),
            (dev_out, out_offset),
            (scratch, scratch_offset),
        ] = io;
        let kernels = self.rfft.kernels();
        let prec = self.rfft.gpu_precision();
        let frames_bytes = num_frames
            .checked_mul(self.nfft)
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let frames_span =
            checked_align_up(frames_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_off = scratch_offset
            .checked_add(frames_span)
            .ok_or(FftError::SizeOverflow)?;
        let rfft_scr = self.rfft.checked_scratch_bytes(num_frames)?;
        let inner_scr = (rfft_scr > 0).then_some(scratch);
        let pad = if self.opts.center {
            self.opts.window_len / 2
        } else {
            0
        };
        let inv_nfft = 1.0 / (self.nfft as f64);

        let ola_params = IstftOverlapParams {
            target_len: to_u32(target_len)?,
            win_len: to_u32(self.opts.window_len)?,
            hop_len: to_u32(self.opts.hop_len)?,
            nfft: to_u32(self.nfft)?,
            num_frames: to_u32(num_frames)?,
            pad_left: to_u32(pad)?,
        };

        // SAFETY: `scratch[scratch_offset..inner_off]` holds time frames; `inner_off..` holds IRFFT scratch.
        unsafe {
            self.rfft.encode_inverse_scaled_target(
                target,
                dev_spec,
                spec_offset,
                scratch,
                scratch_offset,
                inner_scr,
                inner_off,
                num_frames,
                inv_nfft,
            )?;
            target.launch_1d(
                &kernels.stft_istft_overlap_add,
                &[
                    (scratch, scratch_offset),
                    (&self.dev_window, 0),
                    (dev_out, out_offset),
                ],
                &ola_params,
                target_len,
            )?;
        }
        Ok(())
    }

    fn validate_stft_device(
        &self,
        dev_signal: &HipBuffer,
        signal_len: usize,
        dev_spec_out: &HipBuffer,
        scratch: &HipBuffer,
        op: &str,
    ) -> Result<(), HipFftError> {
        if signal_len == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "STFT input signal must be non-empty".into(),
            }
            .into());
        }
        let prec = self.rfft.gpu_precision();
        let num_frames = self.frame_count(signal_len);
        let need_in = signal_len
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let need_out = num_frames
            .checked_mul(self.freq_bins())
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let (_, _, need_scr) = self.checked_stft_scratch_layout(signal_len)?;

        if dev_signal.logical_bytes() < need_in {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipStftPlan::{op} signal buffer too small ({} < {need_in})",
                    dev_signal.logical_bytes()
                ),
            }
            .into());
        }
        if dev_spec_out.logical_bytes() < need_out {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipStftPlan::{op} output buffer too small ({} < {need_out})",
                    dev_spec_out.logical_bytes()
                ),
            }
            .into());
        }
        if scratch.logical_bytes() < need_scr {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipStftPlan::{op} scratch buffer too small ({} < {need_scr})",
                    scratch.logical_bytes()
                ),
            }
            .into());
        }
        Ok(())
    }

    /// Record forward STFT into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] if `signal_len == 0`, [`HipFftError::Fft`] on overflow,
    /// or [`HipFftError::Hip`] if buffer capacities are insufficient.
    pub fn encode_stft_device<'b>(
        &'b self,
        signal: impl Into<HipGraphBuffer<'b>>,
        spec_out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        signal_len: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if signal_len == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "STFT input signal must be non-empty".into(),
            }
            .into());
        }

        let sig_buf = signal.into();
        let out_buf = spec_out.into();
        graph.validate_buffer(sig_buf)?;
        graph.validate_buffer(out_buf)?;

        let prec = self.rfft.gpu_precision();
        let num_frames = self.frame_count(signal_len);
        let pad = if self.opts.center {
            self.opts.window_len / 2
        } else {
            0
        };
        let need_in = signal_len
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let need_out = num_frames
            .checked_mul(self.freq_bins())
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;

        if sig_buf.logical_bytes() < need_in || out_buf.logical_bytes() < need_out {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipStftPlan IO".into(),
            }
            .into());
        }

        let (_, _, need_scr) = self.checked_stft_scratch_layout(signal_len)?;
        let scr_buf = graph
            .resolve_scratch(scratch.into(), need_scr, &[sig_buf, out_buf], "HipStftPlan")?
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipStftPlan requires scratch buffer".into(),
            })?;

        let ops = [sig_buf, out_buf, scr_buf];
        graph.push_step(&ops, move |target, arena, offsets| {
            let sb = sig_buf.resolve(arena, offsets)?;
            let ob = out_buf.resolve(arena, offsets)?;
            let sc = scr_buf.resolve(arena, offsets)?;

            // SAFETY: Graph lifetime `'b` guarantees `self`, external buffers, and arena stay alive.
            unsafe { self.encode_stft_target(target, [sb, ob, sc], signal_len, pad, num_frames) }
        });

        Ok(())
    }

    /// Record inverse STFT (batched GPU IRFFT + weighted overlap-add) into a composable
    /// [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on NOLA violation, [`HipFftError::Fft`] on overflow, or
    /// [`HipFftError::Hip`] if buffer capacities are insufficient.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_istft_device<'b>(
        &'b self,
        spec: impl Into<HipGraphBuffer<'b>>,
        out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        num_frames: usize,
        target_len: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if num_frames == 0 || target_len == 0 {
            return Ok(());
        }

        if !self.check_nola() {
            return Err(SpectralError::InvalidParameter {
                message: "STFT window and hop_len violate NOLA (zero squared overlap-add envelope)"
                    .into(),
            }
            .into());
        }

        let spec_buf = spec.into();
        let out_buf = out.into();
        graph.validate_buffer(spec_buf)?;
        graph.validate_buffer(out_buf)?;

        let prec = self.rfft.gpu_precision();
        let need_spec = num_frames
            .checked_mul(self.freq_bins())
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_out = target_len
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;

        if spec_buf.logical_bytes() < need_spec || out_buf.logical_bytes() < need_out {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipStftPlan ISTFT IO".into(),
            }
            .into());
        }

        let need_scr = self.istft_scratch_bytes(num_frames);
        let scr_buf = graph
            .resolve_scratch(
                scratch.into(),
                need_scr,
                &[spec_buf, out_buf],
                "HipStftPlan",
            )?
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipStftPlan ISTFT requires scratch buffer".into(),
            })?;

        let ops = [spec_buf, out_buf, scr_buf];
        graph.push_step(&ops, move |target, arena, offsets| {
            let sp = spec_buf.resolve(arena, offsets)?;
            let ob = out_buf.resolve(arena, offsets)?;
            let sc = scr_buf.resolve(arena, offsets)?;

            // SAFETY: Graph lifetime `'b` guarantees `self`, external buffers, and arena stay alive.
            unsafe { self.encode_istft_target(target, [sp, ob, sc], num_frames, target_len) }
        });

        Ok(())
    }

    /// Execute forward STFT end-to-end on VRAM-resident buffers (zero PCIe DMA),
    /// automatically caching the multi-kernel DAG in a `HipGraphExec` when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn stft_device(
        &self,
        dev_signal: &HipBuffer,
        signal_len: usize,
        dev_spec_out: &mut HipBuffer,
        scratch: &mut HipBuffer,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        self.validate_stft_device(dev_signal, signal_len, dev_spec_out, scratch, "stft_device")?;
        let num_frames = self.frame_count(signal_len);
        let pad = if self.opts.center {
            self.opts.window_len / 2
        } else {
            0
        };
        let key = GraphCacheKey::from_3(
            1,
            signal_len,
            dev_signal.device_addr(),
            dev_spec_out.device_addr(),
            scratch.device_addr(),
            0,
        );
        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_stft_target(
                        &mut target,
                        [(dev_signal, 0), (dev_spec_out, 0), (scratch, 0)],
                        signal_len,
                        pad,
                        num_frames,
                    )
                })?
        } {
            return Ok(ms);
        }

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_stft_target(
                &mut target,
                [(dev_signal, 0), (dev_spec_out, 0), (scratch, 0)],
                signal_len,
                pad,
                num_frames,
            )?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Capture forward STFT over persistent VRAM buffers into a replayable [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn capture_stft_graph(
        &self,
        dev_signal: &HipBuffer,
        signal_len: usize,
        dev_spec_out: &HipBuffer,
        scratch: &HipBuffer,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_stft_device(
            dev_signal,
            signal_len,
            dev_spec_out,
            scratch,
            "capture_stft_graph",
        )?;
        let num_frames = self.frame_count(signal_len);
        let pad = if self.opts.center {
            self.opts.window_len / 2
        } else {
            0
        };
        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_stft_target(
                    target,
                    [(dev_signal, 0), (dev_spec_out, 0), (scratch, 0)],
                    signal_len,
                    pad,
                    num_frames,
                )
            }
        })
    }

    /// Execute inverse STFT (batched GPU IRFFT + GPU weighted overlap-add) end-to-end on
    /// VRAM-resident buffers (zero PCIe DMA).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on NOLA violation, or [`HipFftError::Hip`].
    pub fn istft_device(
        &self,
        dev_spec: &HipBuffer,
        num_frames: usize,
        dev_out: &mut HipBuffer,
        target_len: usize,
        scratch: &mut HipBuffer,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if num_frames == 0 || target_len == 0 {
            return Ok(Some(0.0));
        }
        if !self.check_nola() {
            return Err(SpectralError::InvalidParameter {
                message: "STFT window and hop_len violate NOLA (zero squared overlap-add envelope)"
                    .into(),
            }
            .into());
        }
        let prec = self.rfft.gpu_precision();
        let need_spec = num_frames
            .checked_mul(self.freq_bins())
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_out = target_len
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let need_scr = self.istft_scratch_bytes(num_frames);
        if dev_spec.logical_bytes() < need_spec
            || dev_out.logical_bytes() < need_out
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: "HipStftPlan::istft_device buffer capacity too small".into(),
            }
            .into());
        }

        let key = GraphCacheKey::from_3(
            2,
            num_frames,
            dev_spec.device_addr(),
            dev_out.device_addr(),
            scratch.device_addr(),
            target_len as u64,
        );
        // SAFETY: Borrowed buffers remain live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_istft_target(
                        &mut target,
                        [(dev_spec, 0), (dev_out, 0), (scratch, 0)],
                        num_frames,
                        target_len,
                    )
                })?
        } {
            return Ok(ms);
        }

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_istft_target(
                &mut target,
                [(dev_spec, 0), (dev_out, 0), (scratch, 0)],
                num_frames,
                target_len,
            )?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Capture inverse STFT synthesis over persistent VRAM buffers into a replayable
    /// [`HipCapturedPlan`] (`HipGraphExec` with automatic non-graph fallback).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on NOLA violation or [`HipFftError::Hip`].
    pub fn capture_istft_graph(
        &self,
        dev_spec: &HipBuffer,
        num_frames: usize,
        dev_out: &HipBuffer,
        target_len: usize,
        scratch: &HipBuffer,
    ) -> Result<HipCapturedPlan, HipFftError> {
        if !self.check_nola() {
            return Err(SpectralError::InvalidParameter {
                message: "STFT window and hop_len violate NOLA (zero squared overlap-add envelope)"
                    .into(),
            }
            .into());
        }
        let prec = self.rfft.gpu_precision();
        let need_spec = num_frames
            .checked_mul(self.freq_bins())
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_out = target_len
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let need_scr = self.istft_scratch_bytes(num_frames);
        if dev_spec.logical_bytes() < need_spec
            || dev_out.logical_bytes() < need_out
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: "HipStftPlan::capture_istft_graph buffer capacity too small".into(),
            }
            .into());
        }
        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_istft_target(
                    target,
                    [(dev_spec, 0), (dev_out, 0), (scratch, 0)],
                    num_frames,
                    target_len,
                )
            }
        })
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
        let pad = if self.opts.center { win_len / 2 } else { 0 };
        let num_frames = self.frame_count(signal.len());
        let freq_bins = self.freq_bins();
        let prec = self.rfft.gpu_precision();

        let sig_bytes = signal
            .len()
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_elems = num_frames
            .checked_mul(freq_bins)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = out_elems
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let (_, _, scratch_bytes) = self.checked_stft_scratch_layout(signal.len())?;

        let (flight, pin_in, pin_out, dev_sig, dev_spec, scratch) =
            ws.acquire_io(sig_bytes, out_bytes, sig_bytes, out_bytes, scratch_bytes)?;
        let scratch = scratch.expect("STFT scratch");
        S::pack_real_pinned(prec, signal, pin_in);

        flight.record_start()?;
        // SAFETY: Disjoint pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_sig, sig_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_stft_target(
                &mut target,
                [(dev_sig, 0), (dev_spec, 0), (scratch, 0)],
                signal.len(),
                pad,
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

        Ok(self.build_report(signal.len(), sample_rate_hz, num_frames, frames))
    }

    fn build_report(
        &self,
        signal_len: usize,
        sample_rate_hz: S,
        num_frames: usize,
        frames: Vec<Complex<S>>,
    ) -> StftReport<S> {
        let win_len = self.opts.window_len;
        let hop = self.opts.hop_len;
        let pad = if self.opts.center { win_len / 2 } else { 0 };
        let freq_bins = self.freq_bins();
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
        StftReport {
            freqs,
            times,
            frames,
            num_frames,
            freq_bins,
            signal_len,
        }
    }

    /// Compute the forward STFT over a long signal using a 3-stream triple-buffered pinned-host
    /// [`cauldrun_hip::HipTripleBufferedPipeline`] pooled in `ws`, overlapping H2D signal chunk uploads, GPU
    /// framing+RFFT, and D2H spectrogram downloads in chunks of `chunk_frames` STFT frames.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn stft_streaming_with(
        &self,
        signal: &[S],
        sample_rate_hz: S,
        chunk_frames: usize,
        ws: &mut HipWorkspace,
    ) -> Result<(StftReport<S>, HipPipelineTelemetry), HipFftError> {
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
        let total_frames = self.frame_count(signal.len());
        let freq_bins = self.freq_bins();
        let chunk = chunk_frames.max(1).min(total_frames);
        let num_chunks = total_frames.div_ceil(chunk);

        let prec = self.rfft.gpu_precision();
        let rbytes = prec.real_bytes();
        let cbytes = prec.complex_bytes();
        let max_chunk_sig_elems = (chunk - 1) * hop + win_len;
        let max_in_bytes = max_chunk_sig_elems
            .checked_mul(rbytes)
            .ok_or(FftError::SizeOverflow)?;
        let max_out_bytes = chunk
            .checked_mul(freq_bins)
            .and_then(|v| v.checked_mul(cbytes))
            .ok_or(FftError::SizeOverflow)?;
        let frames_bytes = chunk
            .checked_mul(self.nfft)
            .and_then(|v| v.checked_mul(rbytes))
            .ok_or(FftError::SizeOverflow)?;
        let frames_span =
            checked_align_up(frames_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let rfft_scr = self.rfft.checked_scratch_bytes(chunk)?;

        let (pipe, scratch) =
            ws.acquire_streaming(max_in_bytes, max_out_bytes, frames_span + rfft_scr)?;
        let scratch = scratch.expect("STFT streaming scratch");
        let mut frames = vec![Complex::new(S::ZERO, S::ZERO); total_frames * freq_bins];
        let mut chunk_meta: Vec<(usize, usize)> = vec![(0, 0); num_chunks];

        for (c_idx, meta) in chunk_meta.iter_mut().enumerate() {
            let f0 = c_idx * chunk;
            let cur_f = (total_frames - f0).min(chunk);
            let global_start = (f0 * hop) as isize - (pad as isize);
            let global_end = ((f0 + cur_f - 1) * hop + win_len) as isize - (pad as isize);
            let sig_start = global_start.max(0) as usize;
            let sig_end = (global_end.max(0) as usize).min(signal.len());
            let local_pad = (sig_start as isize - global_start) as usize;
            *meta = (sig_end.saturating_sub(sig_start), local_pad);
        }

        let telemetry = pipe.run_batches(
            num_chunks,
            |c_idx, pin_in| {
                let f0 = c_idx * chunk;
                let global_start = (f0 * hop) as isize - (pad as isize);
                let sig_start = global_start.max(0) as usize;
                let (sig_len_local, _) = chunk_meta[c_idx];
                if sig_len_local > 0 {
                    S::pack_real_pinned(
                        prec,
                        &signal[sig_start..sig_start + sig_len_local],
                        pin_in,
                    );
                }
                Ok(sig_len_local * rbytes)
            },
            |c_idx, compute_flight, dev_in, dev_out| {
                let f0 = c_idx * chunk;
                let cur_f = (total_frames - f0).min(chunk);
                let (sig_len_local, local_pad) = chunk_meta[c_idx];
                // SAFETY: Pipeline owns disjoint `dev_in` and `dev_out`; `scratch` outlives pipeline.
                unsafe {
                    let mut target = DispatchTarget::Flight(compute_flight);
                    self.encode_stft_target(
                        &mut target,
                        [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                        sig_len_local,
                        local_pad,
                        cur_f,
                    )
                    .map_err(|e| match e {
                        HipFftError::Hip(h) => h,
                        other => HipError::InvalidArgument {
                            message: other.to_string(),
                        },
                    })?;
                }
                Ok(cur_f * freq_bins * cbytes)
            },
            |c_idx, pin_out, _out_bytes| {
                let f0 = c_idx * chunk;
                let cur_f = (total_frames - f0).min(chunk);
                S::unpack_complex_pinned(
                    prec,
                    pin_out,
                    &mut frames[f0 * freq_bins..(f0 + cur_f) * freq_bins],
                );
                Ok(())
            },
        )?;

        Ok((
            self.build_report(signal.len(), sample_rate_hz, total_frames, frames),
            telemetry,
        ))
    }

    /// Compute the forward STFT over a long signal using a 3-stream triple-buffered pinned-host
    /// [`cauldrun_hip::HipTripleBufferedPipeline`] (convenience wrapper allocating a temporary workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn stft_streaming(
        &self,
        signal: &[S],
        sample_rate_hz: S,
        chunk_frames: usize,
    ) -> Result<(StftReport<S>, HipPipelineTelemetry), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.stft_streaming_with(signal, sample_rate_hz, chunk_frames, &mut ws)
    }

    /// Compute the forward STFT on GPU (allocating an arena-backed workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn stft(&self, signal: &[S], sample_rate_hz: S) -> Result<StftReport<S>, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.stft_with(signal, sample_rate_hz, &mut ws)
    }

    /// Reconstruct a time-domain signal from `report` via batched GPU IRFFT + GPU weighted
    /// overlap-add synthesis in a single [`HipFlight`].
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

        let target_len = expected_len.unwrap_or(report.signal_len);
        if target_len == 0 {
            return Ok(Vec::new());
        }

        let prec = self.rfft.gpu_precision();
        let in_bytes = report
            .frames
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = target_len
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.istft_scratch_bytes(report.num_frames);

        let (flight, pin_in, pin_out, dev_spec, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scratch_bytes)?;
        let scratch = scratch.expect("ISTFT scratch");
        S::pack_complex_pinned(prec, &report.frames, pin_in);

        flight.record_start()?;
        // SAFETY: Pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_spec, in_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_istft_target(
                &mut target,
                [(dev_spec, 0), (dev_out, 0), (scratch, 0)],
                report.num_frames,
                target_len,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        let mut out = vec![S::ZERO; target_len];
        S::unpack_real_pinned(prec, pin_out, &mut out);
        ws.set_last_gpu_ms(elapsed);
        Ok(out)
    }

    /// Reconstruct a time-domain signal from `report` (allocating an arena-backed workspace).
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
