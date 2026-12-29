//! Apple Silicon Metal GPU DFT-modulated Polyphase Analysis/Synthesis Channelizer
//! (`MetalChannelizer<S>`, DDC & DUC) for FP32 (`f32`) and ~48-bit double-single (`f64`).
//!
//! Combines a GPU $M$-path polyphase FIR filterbank with a batched $M$-point Metal IFFT
//! (and optional tiled `[frames][M] -> [M][frames]` channel-major transpose for direct chaining
//! into [`crate::MetalCztPlan`], [`crate::MetalNufftPlan1D`], [`crate::MetalWelchPlan`], and
//! [`crate::MetalStftPlan`] inside a single [`MetalFftGraph`]).

#![deny(unsafe_op_in_unsafe_fn)]

use std::f64::consts::PI;
use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::Complex;
use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use furrier_core::FftError;

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph, PreparedMetalGraph};
use crate::msl::{ChannelizerParams, MetalFftKernels, ScaleCopyParams};
use crate::plan1d::{
    MetalFftPlan, ParamBox, PassBufferBinding, PassRecorder, SUB_BUFFER_ALIGN, checked_align_up,
    encode_transpose, to_u32,
};
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

/// Modified Bessel function of the first kind, order 0 (`I_0(x)`), matching
/// `furrier_spectral::bessel_i0` to machine precision for Kaiser prototype design.
fn bessel_i0(x: f64) -> f64 {
    let ax = x.abs();
    let half_x = 0.5 * ax;
    let half_x2 = half_x * half_x;

    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;

    for k in 1..=64 {
        let kf = k as f64;
        term *= half_x2 / (kf * kf);
        sum += term;
        if term <= sum * 1e-16 {
            break;
        }
    }

    sum
}

fn design_kaiser_prototype<S: MetalScalar>(
    num_channels: usize,
    taps_per_channel: usize,
    stopband_attenuation_db: f64,
    cutoff_scale: f64,
) -> Result<Vec<S>, MetalFftError> {
    if num_channels < 2 {
        return Err(FftError::InvalidParameter {
            message: format!("channelizer num_channels must be >= 2, got {num_channels}"),
        }
        .into());
    }

    if taps_per_channel < 4 {
        return Err(FftError::InvalidParameter {
            message: format!("channelizer taps_per_channel must be >= 4, got {taps_per_channel}"),
        }
        .into());
    }

    if !stopband_attenuation_db.is_finite() || stopband_attenuation_db < 21.0 {
        return Err(FftError::InvalidParameter {
            message: format!(
                "stopband_attenuation_db must be finite and >= 21, got {stopband_attenuation_db}"
            ),
        }
        .into());
    }

    if !cutoff_scale.is_finite() || cutoff_scale <= 0.1 || cutoff_scale > 1.0 {
        return Err(FftError::InvalidParameter {
            message: format!("cutoff_scale must lie in (0.1, 1.0], got {cutoff_scale}"),
        }
        .into());
    }

    let len = num_channels
        .checked_mul(taps_per_channel)
        .ok_or(FftError::SizeOverflow)?;
    let a = stopband_attenuation_db;
    let beta = if a > 50.0 {
        0.1102 * (a - 8.7)
    } else {
        0.5842 * (a - 21.0).powf(0.4) + 0.07886 * (a - 21.0)
    };
    let inv_i0_beta = 1.0 / bessel_i0(beta);
    let fc = cutoff_scale / (2.0 * (num_channels as f64));
    let center = 0.5 * ((len - 1) as f64);

    let mut taps = Vec::with_capacity(len);
    let mut dc_sum = 0.0_f64;

    for i in 0..len {
        let x = (i as f64) - center;
        let sinc = if x.abs() < 1e-12 {
            2.0 * fc
        } else {
            (2.0 * PI * fc * x).sin() / (PI * x)
        };
        let norm_pos = if len > 1 {
            (2.0 * (i as f64) / ((len - 1) as f64)) - 1.0
        } else {
            0.0
        };
        let arg = (1.0 - norm_pos * norm_pos).max(0.0).sqrt();
        let val = sinc * bessel_i0(beta * arg) * inv_i0_beta;
        taps.push(val);
        dc_sum += val;
    }

    let inv_dc = 1.0 / dc_sum;
    Ok(taps.into_iter().map(|v| S::from_f64(v * inv_dc)).collect())
}

/// Apple Silicon Metal GPU DFT-modulated $M$-channel Polyphase Analysis/Synthesis Channelizer
/// (`DDC` & `DUC`) matching `furrier_spectral::PolyphaseChannelizer` and
/// `furrier_spectral::PolyphaseSynthesizer`.
///
/// Supports both frame-major (`[num_frames][M]`) and channel-major (`[M][num_frames]`) output
/// layouts, executing the polyphase FIR filterbank, batched $M$-point IFFT, and optional tiled
/// transpose inside a single `MTLCommandBuffer` or composable [`MetalFftGraph`].
///
/// ```rust
/// use furrier_core::Complex32;
/// use furrier_metal::{MetalChannelizer, MetalContext};
///
/// if MetalContext::global().is_some() {
///     let chan = MetalChannelizer::<f32>::new(8, 12, 100.0, 0.85).unwrap();
///     let wideband = vec![Complex32::new(1.0, 0.0); 16 * 8];
///     let subbands = chan.analyze(&wideband).unwrap();
///     assert_eq!(subbands.len(), wideband.len());
/// }
/// ```
pub struct MetalChannelizer<S: MetalScalar> {
    num_channels: usize,
    taps_per_channel: usize,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    analysis_branches: Box<SharedMetalBuffer>,
    synthesis_branches: Box<SharedMetalBuffer>,
    fft: MetalFftPlan<S>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalChannelizer<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalChannelizer")
            .field("scalar", &S::LABEL)
            .field("num_channels", &self.num_channels)
            .field("taps_per_channel", &self.taps_per_channel)
            .finish()
    }
}

impl<S: MetalScalar> MetalChannelizer<S> {
    /// Construct an $M$-channel GPU polyphase channelizer with an automatically designed
    /// Kaiser-windowed sinc prototype filter matching `furrier_spectral::ChannelizerConfig`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on invalid parameters or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if Metal initialization fails.
    pub fn new(
        num_channels: usize,
        taps_per_channel: usize,
        stopband_attenuation_db: f64,
        cutoff_scale: f64,
    ) -> Result<Self, MetalFftError> {
        let prototype = design_kaiser_prototype::<S>(
            num_channels,
            taps_per_channel,
            stopband_attenuation_db,
            cutoff_scale,
        )?;
        Self::with_prototype(num_channels, &prototype)
    }

    /// Construct an $M$-channel GPU polyphase channelizer from caller-supplied prototype FIR
    /// coefficients `prototype` (zero-padded to a multiple of `num_channels`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `num_channels < 2`, `prototype` is empty, or any tap is
    /// non-finite, or [`MetalFftError::Metal`] if Metal initialization fails.
    pub fn with_prototype(num_channels: usize, prototype: &[S]) -> Result<Self, MetalFftError> {
        if num_channels < 2 {
            return Err(FftError::InvalidParameter {
                message: format!("num_channels must be >= 2, got {num_channels}"),
            }
            .into());
        }

        if prototype.is_empty() {
            return Err(FftError::InvalidParameter {
                message: "channelizer prototype filter must be non-empty".into(),
            }
            .into());
        }

        if prototype.iter().any(|h| !h.is_finite()) {
            return Err(FftError::InvalidParameter {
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

        let mut analysis = vec![S::ZERO; total_taps];
        let mut synthesis = vec![S::ZERO; total_taps];

        for m in 0..num_channels {
            for tap in 0..taps_per_channel {
                let src = m + tap * num_channels;
                if src < prototype.len() {
                    let h = prototype[src];
                    analysis[m * taps_per_channel + tap] = h;
                    synthesis[m * taps_per_channel + tap] = S::from_f64(h.to_f64() * gain);
                }
            }
        }

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_core(kernels)?;
        let _ = S::ensure_extra(kernels)?;
        let fft = MetalFftPlan::<S>::new(num_channels)?;

        let analysis_branches = Box::new(S::alloc_real_table(ctx, &analysis)?);
        let synthesis_branches = Box::new(S::alloc_real_table(ctx, &synthesis)?);

        Ok(Self {
            num_channels,
            taps_per_channel,
            ctx,
            kernels,
            analysis_branches,
            synthesis_branches,
            fft,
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

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub const fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    fn checked_analyze_scratch_bytes(
        &self,
        num_frames: usize,
        channel_major: bool,
    ) -> Result<usize, MetalFftError> {
        if num_frames == 0 {
            return Ok(0);
        }

        let fft_sb = self.fft.checked_scratch_bytes(num_frames)?;
        if !channel_major {
            return Ok(fft_sb);
        }

        let frame_raw = num_frames
            .checked_mul(self.num_channels)
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let frame_bytes =
            checked_align_up(frame_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        frame_bytes
            .checked_add(fft_sb)
            .ok_or(FftError::SizeOverflow.into())
    }

    fn checked_synthesize_scratch_bytes(&self, num_frames: usize) -> Result<usize, MetalFftError> {
        if num_frames == 0 {
            return Ok(0);
        }

        let frame_raw = num_frames
            .checked_mul(self.num_channels)
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let frame_bytes =
            checked_align_up(frame_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let fft_sb = self.fft.checked_scratch_bytes(num_frames)?;

        frame_bytes
            .checked_add(fft_sb)
            .ok_or(FftError::SizeOverflow.into())
    }

    /// Required scratch buffer size in bytes for frame-major DDC analysis (`0` when `M` uses a
    /// single-pass SRAM FFT).
    #[must_use]
    pub fn analyze_scratch_bytes(&self, num_frames: usize) -> usize {
        self.checked_analyze_scratch_bytes(num_frames, false)
            .unwrap_or(usize::MAX)
    }

    /// Required scratch buffer size in bytes for channel-major (`[M][num_frames]`) DDC analysis.
    #[must_use]
    pub fn analyze_channel_major_scratch_bytes(&self, num_frames: usize) -> usize {
        self.checked_analyze_scratch_bytes(num_frames, true)
            .unwrap_or(usize::MAX)
    }

    /// Required scratch buffer size in bytes for DUC synthesis.
    #[must_use]
    pub fn synthesize_scratch_bytes(&self, num_frames: usize) -> usize {
        self.checked_synthesize_scratch_bytes(num_frames)
            .unwrap_or(usize::MAX)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_analyze_passes<'b>(
        &'b self,
        input: GraphBuffer<'b>,
        output: GraphBuffer<'b>,
        scratch: Option<GraphBuffer<'b>>,
        num_frames: usize,
        real_input: bool,
        channel_major: bool,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        if num_frames == 0 {
            return Ok(());
        }

        let total = num_frames
            .checked_mul(self.num_channels)
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;

        let params = ChannelizerParams {
            num_channels: to_u32(self.num_channels)?,
            taps_per_channel: to_u32(self.taps_per_channel)?,
            num_frames: to_u32(num_frames)?,
            _pad0: 0,
        };

        let fir_pipe = if real_input {
            S::pipe_channelizer_analyze_fir_real(self.kernels)
        } else {
            S::pipe_channelizer_analyze_fir_complex(self.kernels)
        };

        if !channel_major {
            rec.push_1d(
                fir_pipe,
                &[
                    PassBufferBinding::new(0, input),
                    PassBufferBinding::new(1, self.analysis_branches.as_ref()),
                    PassBufferBinding::new(2, output),
                ],
                3,
                ParamBox::Channelizer(params),
                total,
            );

            self.fft
                .encode_passes(output, 0, scratch, 0, num_frames, true, S::ONE_SCALE, rec)?;

            return Ok(());
        }

        let scr = scratch.expect("channel-major MetalChannelizer requires scratch");
        let frame_raw = total
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let frame_bytes =
            checked_align_up(frame_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let fft_sb = self.fft.checked_scratch_bytes(num_frames)?;
        let inner_buf = (fft_sb > 0).then_some(scr);

        rec.push_1d(
            fir_pipe,
            &[
                PassBufferBinding::new(0, input),
                PassBufferBinding::new(1, self.analysis_branches.as_ref()),
                PassBufferBinding::with_offset(2, scr, 0),
            ],
            3,
            ParamBox::Channelizer(params),
            total,
        );

        self.fft.encode_passes(
            scr,
            0,
            inner_buf,
            frame_bytes,
            num_frames,
            true,
            S::ONE_SCALE,
            rec,
        )?;

        encode_transpose(
            S::pipe_transpose_2d(self.kernels),
            scr,
            0,
            output,
            0,
            num_frames,
            self.num_channels,
            1,
            rec,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_synthesize_passes<'b>(
        &'b self,
        channels_in: GraphBuffer<'b>,
        wideband_out: GraphBuffer<'b>,
        scratch: GraphBuffer<'b>,
        num_frames: usize,
        channel_major: bool,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        if num_frames == 0 {
            return Ok(());
        }

        let total = num_frames
            .checked_mul(self.num_channels)
            .ok_or(FftError::SizeOverflow)?;
        let total_u32 = to_u32(total)?;
        let frame_raw = total
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let frame_bytes =
            checked_align_up(frame_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let fft_sb = self.fft.checked_scratch_bytes(num_frames)?;
        let inner_buf = (fft_sb > 0).then_some(scratch);

        if channel_major {
            encode_transpose(
                S::pipe_transpose_2d(self.kernels),
                channels_in,
                0,
                scratch,
                0,
                self.num_channels,
                num_frames,
                1,
                rec,
            )?;
        } else {
            rec.push_1d(
                S::pipe_scale_copy(self.kernels),
                &[
                    PassBufferBinding::new(0, channels_in),
                    PassBufferBinding::with_offset(1, scratch, 0),
                ],
                2,
                ParamBox::ScaleCopy(ScaleCopyParams {
                    count: total_u32,
                    scale_hi: 1.0,
                    scale_lo: 0.0,
                    _pad: 0,
                }),
                total,
            );
        }

        self.fft.encode_passes(
            scratch,
            0,
            inner_buf,
            frame_bytes,
            num_frames,
            true,
            S::ONE_SCALE,
            rec,
        )?;

        let params = ChannelizerParams {
            num_channels: to_u32(self.num_channels)?,
            taps_per_channel: to_u32(self.taps_per_channel)?,
            num_frames: to_u32(num_frames)?,
            _pad0: 0,
        };

        rec.push_1d(
            S::pipe_channelizer_synthesize_fir_complex(self.kernels),
            &[
                PassBufferBinding::with_offset(0, scratch, 0),
                PassBufferBinding::new(1, self.synthesis_branches.as_ref()),
                PassBufferBinding::new(2, wideband_out),
            ],
            3,
            ParamBox::Channelizer(params),
            total,
        );

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_analyze_impl<'b>(
        &'b self,
        in_buf: GraphBuffer<'b>,
        out_buf: GraphBuffer<'b>,
        scratch: GraphScratch<'b>,
        num_frames: usize,
        real_input: bool,
        channel_major: bool,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if num_frames == 0 {
            return Ok(());
        }

        graph.validate_buffer(in_buf)?;
        graph.validate_buffer(out_buf)?;

        if in_buf.same_backing(out_buf) {
            return Err(MetalError::InvalidArgument {
                message: "MetalChannelizer input and output buffers must be distinct".into(),
            }
            .into());
        }

        let total = num_frames
            .checked_mul(self.num_channels)
            .ok_or(FftError::SizeOverflow)?;
        let in_elem = if real_input {
            S::REAL_BYTES
        } else {
            S::COMPLEX_BYTES
        };
        let need_in = total.checked_mul(in_elem).ok_or(FftError::SizeOverflow)?;
        let need_out = total
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if in_buf.logical_bytes() < need_in || out_buf.logical_bytes() < need_out {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalChannelizer IO".into(),
            }
            .into());
        }

        let need_scratch = self.checked_analyze_scratch_bytes(num_frames, channel_major)?;
        let scratch_buf = graph.resolve_scratch(
            scratch,
            need_scratch,
            &[in_buf, out_buf],
            "MetalChannelizer",
        )?;

        self.encode_analyze_passes(
            in_buf,
            out_buf,
            scratch_buf,
            num_frames,
            real_input,
            channel_major,
            graph.recorder_mut(),
        )
    }

    /// Record a complex-input frame-major (`[num_frames][M]`) GPU polyphase DDC analysis into
    /// `graph`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on overflow, [`MetalFftError::ExceedsGpuLimit`] if frame
    /// counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers are undersized or alias.
    pub fn encode_analyze_shared<'b>(
        &'b self,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        num_frames: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.encode_analyze_impl(
            input.into(),
            output.into(),
            scratch.into(),
            num_frames,
            false,
            false,
            graph,
        )
    }

    /// Record a real-input frame-major (`[num_frames][M]`) GPU polyphase DDC analysis into `graph`.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_analyze_shared`].
    pub fn encode_analyze_real_shared<'b>(
        &'b self,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        num_frames: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.encode_analyze_impl(
            input.into(),
            output.into(),
            scratch.into(),
            num_frames,
            true,
            false,
            graph,
        )
    }

    /// Record a complex-input channel-major (`[M][num_frames]`) GPU polyphase DDC analysis into
    /// `graph`, ready for direct zero-copy chaining into [`crate::MetalCztPlan`],
    /// [`crate::MetalNufftPlan1D`], [`crate::MetalWelchPlan`], or [`crate::MetalStftPlan`].
    ///
    /// # Errors
    ///
    /// See [`Self::encode_analyze_shared`].
    pub fn encode_analyze_channel_major_shared<'b>(
        &'b self,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        num_frames: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.encode_analyze_impl(
            input.into(),
            output.into(),
            scratch.into(),
            num_frames,
            false,
            true,
            graph,
        )
    }

    /// Record a real-input channel-major (`[M][num_frames]`) GPU polyphase DDC analysis into
    /// `graph`.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_analyze_shared`].
    pub fn encode_analyze_real_channel_major_shared<'b>(
        &'b self,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        num_frames: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.encode_analyze_impl(
            input.into(),
            output.into(),
            scratch.into(),
            num_frames,
            true,
            true,
            graph,
        )
    }

    /// Record a frame-major (`[num_frames][M]`) GPU polyphase DUC synthesis into `graph`.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_analyze_shared`].
    pub fn encode_synthesize_shared<'b>(
        &'b self,
        channels_in: impl Into<GraphBuffer<'b>>,
        wideband_out: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        num_frames: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.encode_synth_impl(
            channels_in.into(),
            wideband_out.into(),
            scratch.into(),
            num_frames,
            false,
            graph,
        )
    }

    /// Record a channel-major (`[M][num_frames]`) GPU polyphase DUC synthesis into `graph`.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_analyze_shared`].
    pub fn encode_synthesize_channel_major_shared<'b>(
        &'b self,
        channels_in: impl Into<GraphBuffer<'b>>,
        wideband_out: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        num_frames: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.encode_synth_impl(
            channels_in.into(),
            wideband_out.into(),
            scratch.into(),
            num_frames,
            true,
            graph,
        )
    }

    fn encode_synth_impl<'b>(
        &'b self,
        in_buf: GraphBuffer<'b>,
        out_buf: GraphBuffer<'b>,
        scratch: GraphScratch<'b>,
        num_frames: usize,
        channel_major: bool,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if num_frames == 0 {
            return Ok(());
        }

        graph.validate_buffer(in_buf)?;
        graph.validate_buffer(out_buf)?;

        if in_buf.same_backing(out_buf) {
            return Err(MetalError::InvalidArgument {
                message: "MetalChannelizer input and output buffers must be distinct".into(),
            }
            .into());
        }

        let total = num_frames
            .checked_mul(self.num_channels)
            .ok_or(FftError::SizeOverflow)?;
        let need_bytes = total
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if in_buf.logical_bytes() < need_bytes || out_buf.logical_bytes() < need_bytes {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalChannelizer synthesis IO".into(),
            }
            .into());
        }

        let need_scratch = self.checked_synthesize_scratch_bytes(num_frames)?;
        let scratch_buf = graph
            .resolve_scratch(
                scratch,
                need_scratch,
                &[in_buf, out_buf],
                "MetalChannelizer",
            )?
            .expect("MetalChannelizer synthesis requires scratch for num_frames > 0");

        self.encode_synthesize_passes(
            in_buf,
            out_buf,
            scratch_buf,
            num_frames,
            channel_major,
            graph.recorder_mut(),
        )
    }

    /// Pre-encode a frame-major complex DDC analysis over caller-owned UMA buffers into a
    /// replayable [`PreparedMetalGraph`].
    ///
    /// # Errors
    ///
    /// See [`Self::encode_analyze_shared`].
    pub fn prepare_analyze_shared<'b>(
        &'b self,
        input: &'b SharedMetalBuffer,
        output: &'b SharedMetalBuffer,
        scratch: Option<&'b SharedMetalBuffer>,
        num_frames: usize,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        let mut rec = PassRecorder::new();

        if num_frames > 0 {
            if std::ptr::eq(input, output) {
                return Err(MetalError::InvalidArgument {
                    message: "MetalChannelizer input and output buffers must be distinct".into(),
                }
                .into());
            }

            let total = num_frames
                .checked_mul(self.num_channels)
                .ok_or(FftError::SizeOverflow)?;
            let need_bytes = total
                .checked_mul(S::COMPLEX_BYTES)
                .ok_or(FftError::SizeOverflow)?;

            if input.logical_bytes() < need_bytes || output.logical_bytes() < need_bytes {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalChannelizer IO".into(),
                }
                .into());
            }

            let need_scratch = self.checked_analyze_scratch_bytes(num_frames, false)?;
            let scratch_ref = if need_scratch > 0 {
                let Some(sb) = scratch else {
                    return Err(MetalError::InvalidArgument {
                        message: "MetalChannelizer requires a scratch SharedMetalBuffer".into(),
                    }
                    .into());
                };

                if std::ptr::eq(sb, input) || std::ptr::eq(sb, output) {
                    return Err(MetalError::InvalidArgument {
                        message: "MetalChannelizer scratch buffer must be distinct from IO buffers"
                            .into(),
                    }
                    .into());
                }

                if sb.logical_bytes() < need_scratch {
                    return Err(MetalError::InvalidArgument {
                        message: "SharedMetalBuffer too small for MetalChannelizer scratch".into(),
                    }
                    .into());
                }

                Some(GraphBuffer::External(sb))
            } else {
                None
            };

            self.encode_analyze_passes(
                GraphBuffer::External(input),
                GraphBuffer::External(output),
                scratch_ref,
                num_frames,
                false,
                false,
                &mut rec,
            )?;
        }

        let passes = rec.prepare_with_arena(self.ctx, None)?;
        Ok(PreparedMetalGraph::from_passes(passes))
    }

    /// Execute frame-major complex DDC directly on caller-owned UMA [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_analyze_shared`].
    pub fn analyze_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        num_frames: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_analyze_shared(input, &*output, scratch.as_deref(), num_frames, &mut graph)?;

        // SAFETY: Buffers are validated and `output`/`scratch` are exclusively borrowed here.
        unsafe { graph.execute() }
    }

    /// Execute channel-major (`[M][num_frames]`) complex DDC directly on caller-owned UMA
    /// [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_analyze_channel_major_shared`].
    pub fn analyze_channel_major_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        num_frames: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_analyze_channel_major_shared(
            input, &*output, &*scratch, num_frames, &mut graph,
        )?;

        // SAFETY: Buffers are validated and `output`/`scratch` are exclusively borrowed here.
        unsafe { graph.execute() }
    }

    /// Execute complex DDC directly on caller-owned UMA [`SharedMetalBuffer`]s using pooled
    /// scratch from `workspace`.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_analyze_shared`].
    pub fn analyze_shared_with(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        num_frames: usize,
        channel_major: bool,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if num_frames == 0 {
            return Ok(());
        }

        let sb = self.checked_analyze_scratch_bytes(num_frames, channel_major)?;

        if channel_major {
            let scratch = workspace.ensure_scratch(sb)?;
            self.analyze_channel_major_shared(input, output, scratch, num_frames)
        } else if sb > 0 {
            let scratch = workspace.ensure_scratch(sb)?;
            self.analyze_shared(input, output, Some(scratch), num_frames)
        } else {
            self.analyze_shared(input, output, None, num_frames)
        }
    }

    /// Execute frame-major complex DUC directly on caller-owned UMA [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_synthesize_shared`].
    pub fn synthesize_shared(
        &self,
        channels_in: &SharedMetalBuffer,
        wideband_out: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        num_frames: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_synthesize_shared(
            channels_in,
            &*wideband_out,
            &*scratch,
            num_frames,
            &mut graph,
        )?;

        // SAFETY: Buffers are validated and `wideband_out`/`scratch` are exclusively borrowed.
        unsafe { graph.execute() }
    }

    /// Execute frame-major complex DDC analysis on host slices reusing pooled buffers in
    /// `workspace` (`input.len()` and `output.len()` must equal `num_frames * num_channels()`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on mismatched lengths or overflow, or
    /// [`MetalFftError::Metal`] if GPU allocation or execution fails.
    pub fn analyze_with(
        &self,
        input: &[Complex<S>],
        output: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.analyze_host_impl(input, output, false, workspace)
    }

    /// Execute channel-major (`[M][num_frames]`) complex DDC analysis on host slices reusing
    /// pooled buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// See [`Self::analyze_with`].
    pub fn analyze_channel_major_with(
        &self,
        input: &[Complex<S>],
        output: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.analyze_host_impl(input, output, true, workspace)
    }

    fn analyze_host_impl(
        &self,
        input: &[Complex<S>],
        output: &mut [Complex<S>],
        channel_major: bool,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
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

        let num_frames = input.len() / self.num_channels;
        if num_frames == 0 {
            return Ok(());
        }

        let bytes = input
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_analyze_scratch_bytes(num_frames, channel_major)?;
        let (in_buf, out_buf, scratch_opt) = workspace.acquire_io_and_scratch(bytes, bytes, sb)?;

        S::upload_complex(input, in_buf);

        let mut rec = PassRecorder::new();
        self.encode_analyze_passes(
            GraphBuffer::External(in_buf),
            GraphBuffer::External(out_buf),
            scratch_opt.as_deref().map(GraphBuffer::External),
            num_frames,
            false,
            channel_major,
            &mut rec,
        )?;

        // SAFETY: All pooled buffers are disjoint and exclusively owned by `workspace`.
        unsafe { rec.execute(self.ctx)? };

        S::download_complex(out_buf, output);
        Ok(())
    }

    /// Execute frame-major real-input DDC analysis on host slices reusing pooled buffers in
    /// `workspace`.
    ///
    /// # Errors
    ///
    /// See [`Self::analyze_with`].
    pub fn analyze_real_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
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

        let num_frames = input.len() / self.num_channels;
        if num_frames == 0 {
            return Ok(());
        }

        let in_bytes = input
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_analyze_scratch_bytes(num_frames, false)?;
        let (in_buf, out_buf, scratch_opt) =
            workspace.acquire_io_and_scratch(in_bytes, out_bytes, sb)?;

        S::upload_real(input, in_buf);

        let mut rec = PassRecorder::new();
        self.encode_analyze_passes(
            GraphBuffer::External(in_buf),
            GraphBuffer::External(out_buf),
            scratch_opt.as_deref().map(GraphBuffer::External),
            num_frames,
            true,
            false,
            &mut rec,
        )?;

        // SAFETY: All pooled buffers are disjoint and exclusively owned by `workspace`.
        unsafe { rec.execute(self.ctx)? };

        S::download_complex(out_buf, output);
        Ok(())
    }

    /// Execute frame-major complex DUC synthesis on host slices reusing pooled buffers in
    /// `workspace`.
    ///
    /// # Errors
    ///
    /// See [`Self::analyze_with`].
    pub fn synthesize_with(
        &self,
        channels_in: &[Complex<S>],
        wideband_out: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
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

        let num_frames = channels_in.len() / self.num_channels;
        if num_frames == 0 {
            return Ok(());
        }

        let bytes = channels_in
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_synthesize_scratch_bytes(num_frames)?;
        let (in_buf, out_buf, scratch_opt) = workspace.acquire_io_and_scratch(bytes, bytes, sb)?;
        let scratch = scratch_opt.expect("MetalChannelizer synthesis requires scratch");

        S::upload_complex(channels_in, in_buf);

        let mut rec = PassRecorder::new();
        self.encode_synthesize_passes(
            GraphBuffer::External(in_buf),
            GraphBuffer::External(out_buf),
            GraphBuffer::External(scratch),
            num_frames,
            false,
            &mut rec,
        )?;

        // SAFETY: All pooled buffers are disjoint and exclusively owned by `workspace`.
        unsafe { rec.execute(self.ctx)? };

        S::download_complex(out_buf, wideband_out);
        Ok(())
    }

    /// Convenience allocating complex DDC analysis returning frame-major `[num_frames][M]`.
    ///
    /// # Errors
    ///
    /// See [`Self::analyze_with`].
    pub fn analyze(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); input.len()];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.analyze_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Convenience allocating real-input DDC analysis returning frame-major `[num_frames][M]`.
    ///
    /// # Errors
    ///
    /// See [`Self::analyze_real_with`].
    pub fn analyze_real(&self, input: &[S]) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); input.len()];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.analyze_real_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Convenience allocating complex DUC synthesis returning wideband `[num_frames * M]`.
    ///
    /// # Errors
    ///
    /// See [`Self::synthesize_with`].
    pub fn synthesize(&self, channels_in: &[Complex<S>]) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); channels_in.len()];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.synthesize_with(channels_in, &mut out, &mut ws)?;
        Ok(out)
    }
}
