//! AMD HIP GPU DFT-modulated Polyphase Analysis/Synthesis Channelizer ([`HipChannelizer`],
//! `DDC` & `DUC`) matching [`furrier_spectral::PolyphaseChannelizer`] and
//! [`furrier_spectral::PolyphaseSynthesizer`].
//!
//! Combines a GPU $M$-path polyphase FIR filterbank with a batched $M$-point [`HipFftPlan`]
//! IFFT and optional tiled `[frames][M] -> [M][frames]` channel-major transpose inside a single
//! [`HipFlight`], [`HipCapturedPlan`], or composable [`HipFftGraph`].

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::Complex;
use cauldrun_hip::{HipBuffer, HipContext, HipError, HipFlight};
use furrier_core::FftError;
use furrier_spectral::{ChannelizerConfig, SpectralError, design_channelizer_prototype};

use crate::HipFftError;
use crate::graph::{
    DispatchTarget, GraphCacheKey, HipCapturedPlan, HipFftGraph, HipGraphBuffer, HipGraphScratch,
    PlanGraphCache,
};
use crate::kernels::{ChannelizerParams, ScaleCopyParams};
use crate::plan1d::{
    HipFftPlan, SUB_BUFFER_ALIGN, checked_align_up, encode_transpose_target, to_u32,
};
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

/// AMD HIP GPU DFT-modulated $M$-channel Polyphase Analysis/Synthesis Channelizer (`DDC` & `DUC`).
pub struct HipChannelizer<S: HipScalar> {
    num_channels: usize,
    taps_per_channel: usize,
    analysis_branches: HipBuffer,
    synthesis_branches: HipBuffer,
    fft: HipFftPlan<S>,
    graph_cache: PlanGraphCache,
    _scalar: PhantomData<S>,
}

impl<S: HipScalar> fmt::Debug for HipChannelizer<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipChannelizer")
            .field("scalar", &S::LABEL)
            .field("num_channels", &self.num_channels)
            .field("taps_per_channel", &self.taps_per_channel)
            .finish()
    }
}

impl<S: HipScalar> HipChannelizer<S> {
    /// Construct an $M$-channel GPU polyphase channelizer from `config` using
    /// [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on invalid `config`, [`HipFftError::ExceedsGpuLimit`] if
    /// dimensions exceed `u32::MAX`, or [`HipFftError::Hip`] if no HIP GPU is available.
    pub fn new(config: ChannelizerConfig) -> Result<Self, HipFftError> {
        Self::with_precision(config, HipFftPrecision::Auto)
    }

    /// Construct an $M$-channel GPU polyphase channelizer from `config` with explicit `precision`.
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn with_precision(
        config: ChannelizerConfig,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let prototype = design_channelizer_prototype::<S>(&config)?;
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_prototype(ctx, config.num_channels, &prototype, precision)
    }

    /// Construct an $M$-channel GPU polyphase channelizer from caller-supplied prototype FIR
    /// coefficients `prototype` (zero-padded to a multiple of `num_channels`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on invalid `num_channels` or prototype, or
    /// [`HipFftError::Hip`] if no HIP GPU is available.
    pub fn with_prototype(num_channels: usize, prototype: &[S]) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_prototype(ctx, num_channels, prototype, HipFftPrecision::Auto)
    }

    /// Construct an $M$-channel GPU polyphase channelizer bound to `ctx`, `prototype`, and
    /// `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`], [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`],
    /// or [`HipFftError::Hip`].
    pub fn with_context_and_prototype(
        ctx: &'static HipContext,
        num_channels: usize,
        prototype: &[S],
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if num_channels < 2 {
            return Err(SpectralError::InvalidParameter {
                message: format!("num_channels must be >= 2, got {num_channels}"),
            }
            .into());
        }

        if prototype.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "channelizer prototype filter must be non-empty".into(),
            }
            .into());
        }

        if prototype.iter().any(|h| !h.is_finite()) {
            return Err(SpectralError::InvalidParameter {
                message: "channelizer prototype filter must be finite".into(),
            }
            .into());
        }

        let taps_per_channel = prototype.len().div_ceil(num_channels);
        let _ = to_u32(num_channels)?;
        let _ = to_u32(taps_per_channel)?;

        let total_taps = num_channels
            .checked_mul(taps_per_channel)
            .ok_or(FftError::SizeOverflow)?;
        let gain = num_channels as f64;

        let mut analysis = vec![0.0_f64; total_taps];
        let mut synthesis = vec![0.0_f64; total_taps];

        for m in 0..num_channels {
            for tap in 0..taps_per_channel {
                let src = m + tap * num_channels;
                if src < prototype.len() {
                    let h = prototype[src].to_f64();
                    analysis[m * taps_per_channel + tap] = h;
                    synthesis[m * taps_per_channel + tap] = h * gain;
                }
            }
        }

        let fft = HipFftPlan::<S>::with_context_and_precision(ctx, num_channels, precision)?;
        let prec = fft.gpu_precision();
        let analysis_branches = S::upload_real_table(ctx, prec, &analysis)?;
        let synthesis_branches = S::upload_real_table(ctx, prec, &synthesis)?;

        Ok(Self {
            num_channels,
            taps_per_channel,
            analysis_branches,
            synthesis_branches,
            fft,
            graph_cache: PlanGraphCache::new(),
            _scalar: PhantomData,
        })
    }

    /// Number of uniform frequency channels `M`.
    #[must_use]
    #[inline]
    pub const fn num_channels(&self) -> usize {
        self.num_channels
    }

    /// Number of polyphase FIR taps per branch `P`.
    #[must_use]
    #[inline]
    pub const fn taps_per_channel(&self) -> usize {
        self.taps_per_channel
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.fft.context()
    }

    fn checked_analyze_scratch_bytes(
        &self,
        num_frames: usize,
        channel_major: bool,
    ) -> Result<usize, HipFftError> {
        if num_frames == 0 {
            return Ok(0);
        }

        let fft_sb = self.fft.checked_scratch_bytes(num_frames)?;
        if !channel_major {
            return Ok(fft_sb);
        }

        let prec = self.fft.gpu_precision();
        let frame_raw = num_frames
            .checked_mul(self.num_channels)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let frame_span =
            checked_align_up(frame_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        frame_span
            .checked_add(fft_sb)
            .ok_or(FftError::SizeOverflow.into())
    }

    fn checked_synthesize_scratch_bytes(&self, num_frames: usize) -> Result<usize, HipFftError> {
        if num_frames == 0 {
            return Ok(0);
        }

        let prec = self.fft.gpu_precision();
        let frame_raw = num_frames
            .checked_mul(self.num_channels)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let frame_span =
            checked_align_up(frame_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let fft_sb = self.fft.checked_scratch_bytes(num_frames)?;

        frame_span
            .checked_add(fft_sb)
            .ok_or(FftError::SizeOverflow.into())
    }

    /// Required VRAM scratch size in bytes for frame-major DDC analysis.
    #[must_use]
    pub fn analyze_scratch_bytes(&self, num_frames: usize) -> usize {
        self.checked_analyze_scratch_bytes(num_frames, false)
            .unwrap_or(usize::MAX)
    }

    /// Required VRAM scratch size in bytes for channel-major (`[M][num_frames]`) DDC analysis.
    #[must_use]
    pub fn analyze_channel_major_scratch_bytes(&self, num_frames: usize) -> usize {
        self.checked_analyze_scratch_bytes(num_frames, true)
            .unwrap_or(usize::MAX)
    }

    /// Required VRAM scratch size in bytes for DUC synthesis.
    #[must_use]
    pub fn synthesize_scratch_bytes(&self, num_frames: usize) -> usize {
        self.checked_synthesize_scratch_bytes(num_frames)
            .unwrap_or(usize::MAX)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_analyze_target(
        &self,
        target: &mut DispatchTarget<'_>,
        dev_in: (&HipBuffer, usize),
        dev_out: (&HipBuffer, usize),
        scratch: Option<(&HipBuffer, usize)>,
        num_frames: usize,
        real_input: bool,
        channel_major: bool,
    ) -> Result<(), HipFftError> {
        if num_frames == 0 {
            return Ok(());
        }

        let total = num_frames
            .checked_mul(self.num_channels)
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;

        let kernels = self.fft.kernels();
        let params = ChannelizerParams {
            num_channels: to_u32(self.num_channels)?,
            taps_per_channel: to_u32(self.taps_per_channel)?,
            num_frames: to_u32(num_frames)?,
            _pad0: 0,
        };
        let fir_pipe = if real_input {
            &kernels.channelizer_analyze_fir_real
        } else {
            &kernels.channelizer_analyze_fir_complex
        };

        if !channel_major {
            let (scr_buf, scr_off) = match scratch {
                Some((b, o)) => (Some(b), o),
                None => (None, 0),
            };

            // SAFETY: Caller guarantees validated disjoint buffers alive across execution.
            unsafe {
                target.launch_1d(
                    fir_pipe,
                    &[dev_in, (&self.analysis_branches, 0), dev_out],
                    &params,
                    total,
                )?;
                self.fft.encode_passes_target(
                    target, dev_out.0, dev_out.1, scr_buf, scr_off, num_frames, true, 1.0,
                )?;
            }

            return Ok(());
        }

        let (scr, scr_off) = scratch.ok_or_else(|| HipError::InvalidArgument {
            message: "HipChannelizer channel-major analysis requires scratch".into(),
        })?;
        let prec = self.fft.gpu_precision();
        let frame_raw = total
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let frame_span =
            checked_align_up(frame_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_off = scr_off
            .checked_add(frame_span)
            .ok_or(FftError::SizeOverflow)?;
        let fft_sb = self.fft.checked_scratch_bytes(num_frames)?;
        let inner_scr = (fft_sb > 0).then_some(scr);

        // SAFETY: Scratch sub-regions `[scr_off..inner_off]` and `[inner_off..]` are disjoint.
        unsafe {
            target.launch_1d(
                fir_pipe,
                &[dev_in, (&self.analysis_branches, 0), (scr, scr_off)],
                &params,
                total,
            )?;
            self.fft.encode_passes_target(
                target, scr, scr_off, inner_scr, inner_off, num_frames, true, 1.0,
            )?;
            encode_transpose_target(
                target,
                kernels,
                scr,
                scr_off,
                dev_out.0,
                dev_out.1,
                num_frames,
                self.num_channels,
                1,
            )?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_synthesize_target(
        &self,
        target: &mut DispatchTarget<'_>,
        dev_in: (&HipBuffer, usize),
        dev_out: (&HipBuffer, usize),
        scratch: (&HipBuffer, usize),
        num_frames: usize,
        channel_major: bool,
    ) -> Result<(), HipFftError> {
        if num_frames == 0 {
            return Ok(());
        }

        let total = num_frames
            .checked_mul(self.num_channels)
            .ok_or(FftError::SizeOverflow)?;
        let total_u32 = to_u32(total)?;
        let prec = self.fft.gpu_precision();
        let frame_raw = total
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let frame_span =
            checked_align_up(frame_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_off = scratch
            .1
            .checked_add(frame_span)
            .ok_or(FftError::SizeOverflow)?;
        let fft_sb = self.fft.checked_scratch_bytes(num_frames)?;
        let inner_scr = (fft_sb > 0).then_some(scratch.0);
        let kernels = self.fft.kernels();

        let params = ChannelizerParams {
            num_channels: to_u32(self.num_channels)?,
            taps_per_channel: to_u32(self.taps_per_channel)?,
            num_frames: to_u32(num_frames)?,
            _pad0: 0,
        };

        // SAFETY: Caller guarantees validated disjoint scratch and IO buffers alive across execution.
        unsafe {
            if channel_major {
                encode_transpose_target(
                    target,
                    kernels,
                    dev_in.0,
                    dev_in.1,
                    scratch.0,
                    scratch.1,
                    self.num_channels,
                    num_frames,
                    1,
                )?;
            } else {
                target.launch_1d(
                    &kernels.scale_copy,
                    &[dev_in, scratch],
                    &ScaleCopyParams {
                        count: total_u32,
                        _pad0: 0,
                        scale_hi: 1.0,
                        scale_lo: 0.0,
                        scale_f64: 1.0,
                    },
                    total,
                )?;
            }

            self.fft.encode_passes_target(
                target, scratch.0, scratch.1, inner_scr, inner_off, num_frames, true, 1.0,
            )?;

            target.launch_1d(
                &kernels.channelizer_synthesize_fir_complex,
                &[scratch, (&self.synthesis_branches, 0), dev_out],
                &params,
                total,
            )?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_analyze_graph_impl<'b>(
        &'b self,
        in_buf: HipGraphBuffer<'b>,
        out_buf: HipGraphBuffer<'b>,
        scratch: HipGraphScratch<'b>,
        num_frames: usize,
        real_input: bool,
        channel_major: bool,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if num_frames == 0 {
            return Ok(());
        }

        graph.validate_buffer(in_buf)?;
        graph.validate_buffer(out_buf)?;

        if in_buf.same_backing(out_buf) {
            return Err(HipError::InvalidArgument {
                message: "HipChannelizer input and output buffers must be distinct".into(),
            }
            .into());
        }

        let prec = self.fft.gpu_precision();
        let total = num_frames
            .checked_mul(self.num_channels)
            .ok_or(FftError::SizeOverflow)?;
        let in_elem = if real_input {
            prec.real_bytes()
        } else {
            prec.complex_bytes()
        };
        let need_in = total.checked_mul(in_elem).ok_or(FftError::SizeOverflow)?;
        let need_out = total
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;

        if in_buf.logical_bytes() < need_in || out_buf.logical_bytes() < need_out {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipChannelizer IO".into(),
            }
            .into());
        }

        let need_scr = self.checked_analyze_scratch_bytes(num_frames, channel_major)?;
        let scr_buf =
            graph.resolve_scratch(scratch, need_scr, &[in_buf, out_buf], "HipChannelizer")?;

        let mut ops = [in_buf, out_buf, in_buf];
        let ops_slice = if let Some(sb) = scr_buf {
            ops[2] = sb;
            &ops[..3]
        } else {
            &ops[..2]
        };

        graph.push_step(ops_slice, move |target, arena, offsets| {
            let ib = in_buf.resolve(arena, offsets)?;
            let ob = out_buf.resolve(arena, offsets)?;
            let sb = match scr_buf {
                Some(s) => Some(s.resolve(arena, offsets)?),
                None => None,
            };

            // SAFETY: Graph lifetime `'b` guarantees `self`, external buffers, and arena stay alive.
            unsafe {
                self.encode_analyze_target(
                    target,
                    ib,
                    ob,
                    sb,
                    num_frames,
                    real_input,
                    channel_major,
                )
            }
        });

        Ok(())
    }

    /// Record complex-input frame-major (`[num_frames][M]`) GPU DDC analysis into `graph`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on overflow, [`HipFftError::ExceedsGpuLimit`] if frame counts
    /// exceed `u32::MAX`, or [`HipFftError::Hip`] if buffers are undersized or alias.
    pub fn encode_analyze_device<'b>(
        &'b self,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        num_frames: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        self.encode_analyze_graph_impl(
            input.into(),
            output.into(),
            scratch.into(),
            num_frames,
            false,
            false,
            graph,
        )
    }

    /// Record real-input frame-major (`[num_frames][M]`) GPU DDC analysis into `graph`.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_analyze_device`].
    pub fn encode_analyze_real_device<'b>(
        &'b self,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        num_frames: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        self.encode_analyze_graph_impl(
            input.into(),
            output.into(),
            scratch.into(),
            num_frames,
            true,
            false,
            graph,
        )
    }

    /// Record complex-input channel-major (`[M][num_frames]`) GPU DDC analysis into `graph`.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_analyze_device`].
    pub fn encode_analyze_channel_major_device<'b>(
        &'b self,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        num_frames: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        self.encode_analyze_graph_impl(
            input.into(),
            output.into(),
            scratch.into(),
            num_frames,
            false,
            true,
            graph,
        )
    }

    /// Record real-input channel-major (`[M][num_frames]`) GPU DDC analysis into `graph`.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_analyze_device`].
    pub fn encode_analyze_real_channel_major_device<'b>(
        &'b self,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        num_frames: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        self.encode_analyze_graph_impl(
            input.into(),
            output.into(),
            scratch.into(),
            num_frames,
            true,
            true,
            graph,
        )
    }

    /// Record frame-major (`[num_frames][M]`) GPU polyphase DUC synthesis into `graph`.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_analyze_device`].
    pub fn encode_synthesize_device<'b>(
        &'b self,
        channels_in: impl Into<HipGraphBuffer<'b>>,
        wideband_out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        num_frames: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        self.encode_synth_graph_impl(
            channels_in.into(),
            wideband_out.into(),
            scratch.into(),
            num_frames,
            false,
            graph,
        )
    }

    /// Record channel-major (`[M][num_frames]`) GPU polyphase DUC synthesis into `graph`.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_analyze_device`].
    pub fn encode_synthesize_channel_major_device<'b>(
        &'b self,
        channels_in: impl Into<HipGraphBuffer<'b>>,
        wideband_out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        num_frames: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        self.encode_synth_graph_impl(
            channels_in.into(),
            wideband_out.into(),
            scratch.into(),
            num_frames,
            true,
            graph,
        )
    }

    fn encode_synth_graph_impl<'b>(
        &'b self,
        in_buf: HipGraphBuffer<'b>,
        out_buf: HipGraphBuffer<'b>,
        scratch: HipGraphScratch<'b>,
        num_frames: usize,
        channel_major: bool,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if num_frames == 0 {
            return Ok(());
        }

        graph.validate_buffer(in_buf)?;
        graph.validate_buffer(out_buf)?;

        if in_buf.same_backing(out_buf) {
            return Err(HipError::InvalidArgument {
                message: "HipChannelizer input and output buffers must be distinct".into(),
            }
            .into());
        }

        let prec = self.fft.gpu_precision();
        let total = num_frames
            .checked_mul(self.num_channels)
            .ok_or(FftError::SizeOverflow)?;
        let need_bytes = total
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;

        if in_buf.logical_bytes() < need_bytes || out_buf.logical_bytes() < need_bytes {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipChannelizer synthesis IO".into(),
            }
            .into());
        }

        let need_scr = self.checked_synthesize_scratch_bytes(num_frames)?;
        let scr_buf = graph
            .resolve_scratch(scratch, need_scr, &[in_buf, out_buf], "HipChannelizer")?
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipChannelizer synthesis requires scratch buffer".into(),
            })?;

        let ops = [in_buf, out_buf, scr_buf];
        graph.push_step(&ops, move |target, arena, offsets| {
            let ib = in_buf.resolve(arena, offsets)?;
            let ob = out_buf.resolve(arena, offsets)?;
            let sb = scr_buf.resolve(arena, offsets)?;

            // SAFETY: Graph lifetime `'b` guarantees `self`, external buffers, and arena stay alive.
            unsafe { self.encode_synthesize_target(target, ib, ob, sb, num_frames, channel_major) }
        });

        Ok(())
    }

    /// Capture complex-input GPU DDC analysis over persistent VRAM buffers into a replayable
    /// [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffer capacities are insufficient or capture fails.
    pub fn capture_analyze_graph(
        &self,
        dev_in: &HipBuffer,
        dev_out: &HipBuffer,
        scratch: Option<&HipBuffer>,
        num_frames: usize,
        channel_major: bool,
    ) -> Result<HipCapturedPlan, HipFftError> {
        let prec = self.fft.gpu_precision();
        let total = num_frames
            .checked_mul(self.num_channels)
            .ok_or(FftError::SizeOverflow)?;
        let need_bytes = total
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let need_scr = self.checked_analyze_scratch_bytes(num_frames, channel_major)?;

        if dev_in.logical_bytes() < need_bytes
            || dev_out.logical_bytes() < need_bytes
            || (need_scr > 0 && scratch.map_or(0, HipBuffer::logical_bytes) < need_scr)
        {
            return Err(HipError::InvalidArgument {
                message: "HipChannelizer::capture_analyze_graph buffer capacity too small".into(),
            }
            .into());
        }

        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_analyze_target(
                    target,
                    (dev_in, 0),
                    (dev_out, 0),
                    scratch.map(|s| (s, 0)),
                    num_frames,
                    false,
                    channel_major,
                )
            }
        })
    }

    /// Execute complex-input GPU DDC analysis directly on VRAM-resident buffers (zero PCIe DMA).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are undersized or execution fails.
    pub fn analyze_device(
        &self,
        dev_in: &HipBuffer,
        dev_out: &mut HipBuffer,
        scratch: Option<&mut HipBuffer>,
        num_frames: usize,
        channel_major: bool,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if num_frames == 0 {
            return Ok(Some(0.0));
        }

        let prec = self.fft.gpu_precision();
        let total = num_frames
            .checked_mul(self.num_channels)
            .ok_or(FftError::SizeOverflow)?;
        let need_bytes = total
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let need_scr = self.checked_analyze_scratch_bytes(num_frames, channel_major)?;
        let scratch_ref = scratch.as_deref();

        if dev_in.logical_bytes() < need_bytes
            || dev_out.logical_bytes() < need_bytes
            || (need_scr > 0 && scratch_ref.map_or(0, HipBuffer::logical_bytes) < need_scr)
        {
            return Err(HipError::InvalidArgument {
                message: "HipChannelizer::analyze_device buffer capacity too small".into(),
            }
            .into());
        }

        let key = GraphCacheKey::from_3(
            1,
            num_frames,
            dev_in.device_addr(),
            dev_out.device_addr(),
            scratch_ref.map_or(0, HipBuffer::device_addr),
            u64::from(channel_major),
        );

        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_analyze_target(
                        &mut target,
                        (dev_in, 0),
                        (dev_out, 0),
                        scratch_ref.map(|s| (s, 0)),
                        num_frames,
                        false,
                        channel_major,
                    )
                })?
        } {
            return Ok(ms);
        }

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);

        // SAFETY: Validated buffers remain live through `flight.synchronize()`.
        unsafe {
            self.encode_analyze_target(
                &mut target,
                (dev_in, 0),
                (dev_out, 0),
                scratch_ref.map(|s| (s, 0)),
                num_frames,
                false,
                channel_major,
            )?;
        }

        flight.record_end()?;
        flight.synchronize()?;

        Ok(flight.elapsed_ms().ok())
    }

    /// Analyze a wideband complex signal (`input.len() % num_channels() == 0`) into frame-major
    /// subband frames `[num_frames][num_channels]` using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on mismatched lengths or overflow, or [`HipFftError::Hip`].
    pub fn analyze_with(
        &self,
        input: &[Complex<S>],
        output: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.analyze_host_impl(input, output, false, ws)
    }

    /// Analyze a wideband complex signal into channel-major subbands `[num_channels][num_frames]`
    /// using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on mismatched lengths or overflow, or [`HipFftError::Hip`].
    pub fn analyze_channel_major_with(
        &self,
        input: &[Complex<S>],
        output: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.analyze_host_impl(input, output, true, ws)
    }

    fn analyze_host_impl(
        &self,
        input: &[Complex<S>],
        output: &mut [Complex<S>],
        channel_major: bool,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if !input.len().is_multiple_of(self.num_channels) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.num_channels,
                actual: input.len(),
            }
            .into());
        }

        if output.len() != input.len() {
            return Err(FftError::LengthMismatch {
                expected: input.len(),
                actual: output.len(),
            }
            .into());
        }

        if input.is_empty() {
            return Ok(());
        }

        let num_frames = input.len() / self.num_channels;
        let prec = self.fft.gpu_precision();
        let bytes = input
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scr_bytes = self.checked_analyze_scratch_bytes(num_frames, channel_major)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(bytes, bytes, bytes, bytes, scr_bytes)?;
        S::pack_complex_pinned(prec, input, pin_in);

        flight.record_start()?;

        // SAFETY: Pooled buffers are disjoint and live through `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_analyze_target(
                &mut target,
                (dev_in, 0),
                (dev_out, 0),
                scratch.as_deref().map(|s| (s, 0)),
                num_frames,
                false,
                channel_major,
            )?;
            flight.download_async(dev_out, pin_out, bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;

        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(prec, pin_out, output);
        ws.set_last_gpu_ms(elapsed);

        Ok(())
    }

    /// Analyze a wideband real signal (`input.len() % num_channels() == 0`) into frame-major
    /// complex subband frames using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on mismatched lengths or overflow, or [`HipFftError::Hip`].
    pub fn analyze_real_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if !input.len().is_multiple_of(self.num_channels) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.num_channels,
                actual: input.len(),
            }
            .into());
        }

        if output.len() != input.len() {
            return Err(FftError::LengthMismatch {
                expected: input.len(),
                actual: output.len(),
            }
            .into());
        }

        if input.is_empty() {
            return Ok(());
        }

        let num_frames = input.len() / self.num_channels;
        let prec = self.fft.gpu_precision();
        let in_bytes = input
            .len()
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scr_bytes = self.checked_analyze_scratch_bytes(num_frames, false)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scr_bytes)?;
        S::pack_real_pinned(prec, input, pin_in);

        flight.record_start()?;

        // SAFETY: Pooled buffers are disjoint and live through `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_analyze_target(
                &mut target,
                (dev_in, 0),
                (dev_out, 0),
                scratch.as_deref().map(|s| (s, 0)),
                num_frames,
                true,
                false,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;

        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(prec, pin_out, output);
        ws.set_last_gpu_ms(elapsed);

        Ok(())
    }

    /// Synthesize frame-major subband frames (`channels_in.len() % num_channels() == 0`) back into
    /// a wideband complex stream (DUC) using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on mismatched lengths or overflow, or [`HipFftError::Hip`].
    pub fn synthesize_with(
        &self,
        channels_in: &[Complex<S>],
        wideband_out: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if !channels_in.len().is_multiple_of(self.num_channels) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.num_channels,
                actual: channels_in.len(),
            }
            .into());
        }

        if wideband_out.len() != channels_in.len() {
            return Err(FftError::LengthMismatch {
                expected: channels_in.len(),
                actual: wideband_out.len(),
            }
            .into());
        }

        if channels_in.is_empty() {
            return Ok(());
        }

        let num_frames = channels_in.len() / self.num_channels;
        let prec = self.fft.gpu_precision();
        let bytes = channels_in
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scr_bytes = self.checked_synthesize_scratch_bytes(num_frames)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(bytes, bytes, bytes, bytes, scr_bytes)?;
        let scratch = scratch.ok_or_else(|| HipError::InvalidArgument {
            message: "HipChannelizer synthesis scratch missing".into(),
        })?;
        S::pack_complex_pinned(prec, channels_in, pin_in);

        flight.record_start()?;

        // SAFETY: Pooled buffers are disjoint and live through `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_synthesize_target(
                &mut target,
                (dev_in, 0),
                (dev_out, 0),
                (scratch, 0),
                num_frames,
                false,
            )?;
            flight.download_async(dev_out, pin_out, bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;

        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(prec, pin_out, wideband_out);
        ws.set_last_gpu_ms(elapsed);

        Ok(())
    }

    /// Convenience allocating frame-major complex DDC analysis.
    ///
    /// # Errors
    ///
    /// See [`Self::analyze_with`].
    pub fn analyze(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); input.len()];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.analyze_with(input, &mut out, &mut ws)?;

        Ok(out)
    }

    /// Convenience allocating frame-major real DDC analysis.
    ///
    /// # Errors
    ///
    /// See [`Self::analyze_real_with`].
    pub fn analyze_real(&self, input: &[S]) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); input.len()];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.analyze_real_with(input, &mut out, &mut ws)?;

        Ok(out)
    }

    /// Convenience allocating frame-major DUC synthesis.
    ///
    /// # Errors
    ///
    /// See [`Self::synthesize_with`].
    pub fn synthesize(&self, channels_in: &[Complex<S>]) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); channels_in.len()];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.synthesize_with(channels_in, &mut out, &mut ws)?;

        Ok(out)
    }
}
