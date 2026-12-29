//! Apple Silicon Metal GPU batched FFT linear convolver, single-pass fused threadgroup-SRAM
//! overlap-add convolver, and matched-filter correlator (`MetalConvolver<S>`) for FP32 (`f32`)
//! and ~48-bit double-single (`f64`).

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use broomstick_core::Float;
use cauldrun_metal::{MetalContext, MetalError, MtlSize, SharedMetalBuffer};
use furrier_core::{FftError, next_fast_len};

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph, double_buffer_metal_stream};
use crate::msl::{
    CmulBroadcastParams, Conv1dTgParams, MAX_TG_HIGH_RADIX_STAGES, MetalFftKernels, ZeroFillParams,
};
use crate::plan1d::{
    ParamBox, PassBufferBinding, PassRecorder, SUB_BUFFER_ALIGN, checked_align_up,
    factor_high_radix_pow2, high_radix_tg_size, to_u32, twiddle_f64,
};
use crate::rfft::MetalRfftPlan;
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

const CONV_TG_FLAG_HAS_WINDOW: u32 = 1;
const CONV_TG_FLAG_DIRECT_FULL_WRITE: u32 = 2;

/// Private double-buffered GPU staging slot for [`MetalConvolver`] streaming.
struct ConvSlot {
    io_buf: SharedMetalBuffer,
    scratch_buf: SharedMetalBuffer,
}

/// Precomputed twiddles and radix schedule for single-pass fused threadgroup-SRAM convolution
/// (`32 <= nfft <= 8192` FP32, `32 <= nfft <= 4096` DS).
struct FusedSramState {
    half: usize,
    log2_half: u32,
    radices: [u32; MAX_TG_HIGH_RADIX_STAGES],
    num_stages: usize,
    fft_twiddles: SharedMetalBuffer,
    half_twiddles: SharedMetalBuffer,
    dummy_window: SharedMetalBuffer,
}

/// Reusable Apple Silicon Metal GPU batched FFT linear convolver and matched-filter correlator.
///
/// Pre-transforms a fixed real kernel (and its time-reversed counterpart for linear
/// cross-correlation) onto GPU Unified Memory once, then processes arbitrary batches of signals
/// or windowed overlap-add streams in one `MTLCommandBuffer` per call.
///
/// When the transform size fits in on-chip Apple Silicon threadgroup SRAM (`32 <= nfft <= 8192`
/// for `f32`, `32 <= nfft <= 4096` for `f64` double-single), `pad/window -> RFFT -> complex kernel
/// multiply -> IRFFT -> write/overlap-add` executes in a **single fused threadgroup-SRAM kernel**
/// with zero intermediate spectrum DRAM round-trips and zero global scratch bytes.
///
/// ```rust
/// use furrier_metal::{MetalContext, MetalConvolver};
///
/// if MetalContext::global().is_some() {
///     let conv = MetalConvolver::<f64>::new(4, &[1.0, 2.0]).unwrap();
///     let y = conv.convolve(&[1.0, 0.0, 0.0, 0.0]).unwrap();
///     assert!((y[0] - 1.0).abs() < 1e-10 && (y[1] - 2.0).abs() < 1e-10);
/// }
/// ```
pub struct MetalConvolver<S: MetalScalar> {
    signal_len: usize,
    kernel_len: usize,
    output_len: usize,
    nfft: usize,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    rfft: MetalRfftPlan<S>,
    kernel_spec: SharedMetalBuffer,
    corr_spec: SharedMetalBuffer,
    fused_sram: Option<FusedSramState>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalConvolver<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalConvolver")
            .field("scalar", &S::LABEL)
            .field("signal_len", &self.signal_len)
            .field("kernel_len", &self.kernel_len)
            .field("nfft", &self.nfft)
            .field("fused_sram", &self.fused_sram.is_some())
            .finish()
    }
}

/// Choose the optimal GPU FFT length for `output_len`, preferring a power-of-two size when the
/// block fits inside the single-pass fused on-chip SRAM kernel (`<= 4096` FP32 / `<= 2048` DS).
#[inline]
fn choose_convolver_nfft<S: MetalScalar>(output_len: usize) -> usize {
    let fused_prefer_max = if S::IS_DS { 2048 } else { 4096 };

    if output_len >= 17 && output_len <= fused_prefer_max {
        return output_len.next_power_of_two().max(32);
    }

    next_fast_len(output_len)
}

impl<S: MetalScalar> MetalConvolver<S> {
    /// Construct a GPU linear convolver for signals of length `signal_len` and impulse response
    /// `kernel`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `signal_len == 0` or `kernel.is_empty()`.
    pub fn new(signal_len: usize, kernel: &[S]) -> Result<Self, MetalFftError> {
        if signal_len == 0 || kernel.is_empty() {
            return Err(FftError::ZeroLength.into());
        }

        let kernel_len = kernel.len();
        let output_len = signal_len
            .checked_add(kernel_len - 1)
            .ok_or(FftError::SizeOverflow)?;
        let nfft = choose_convolver_nfft::<S>(output_len);
        let _ = to_u32(nfft)?;

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_core(kernels)?;
        let _ = S::ensure_extra(kernels)?;
        let rfft = MetalRfftPlan::<S>::new(nfft)?;
        let spec_len = rfft.spectrum_len();

        let real_bytes = nfft
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes = spec_len
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = rfft.checked_scratch_bytes(1)?;

        let mut real_fwd = ctx.alloc_shared_bytes(real_bytes.max(1))?;
        let mut real_rev = ctx.alloc_shared_bytes(real_bytes.max(1))?;
        let kernel_spec = ctx.alloc_shared_bytes(spec_bytes.max(1))?;
        let corr_spec = ctx.alloc_shared_bytes(spec_bytes.max(1))?;
        let scratch_buf = if sb > 0 {
            Some(ctx.alloc_shared_bytes(sb.max(1))?)
        } else {
            None
        };

        S::upload_real_strided_zero_padded(kernel, kernel_len, nfft, 1, &mut real_fwd);

        let rev_kernel: Vec<S> = kernel.iter().rev().copied().collect();
        S::upload_real_strided_zero_padded(&rev_kernel, kernel_len, nfft, 1, &mut real_rev);

        // Compute both kernel spectra in a single command buffer without host round-trips.
        let scratch_ref = scratch_buf.as_ref().map(GraphBuffer::External);
        let mut rec = PassRecorder::new();

        rfft.encode_forward(
            GraphBuffer::External(&real_fwd),
            GraphBuffer::External(&kernel_spec),
            scratch_ref,
            0,
            1,
            &mut rec,
        )?;
        rfft.encode_forward(
            GraphBuffer::External(&real_rev),
            GraphBuffer::External(&corr_spec),
            scratch_ref,
            0,
            1,
            &mut rec,
        )?;

        // SAFETY: All temporary buffers and output kernel spectra are exclusively owned here.
        unsafe { rec.execute(ctx)? };

        let fused_sram = if nfft.is_multiple_of(2)
            && (nfft / 2) <= S::TG_HIGH_RADIX_MAX_LEN
            && let Some((log2_half, radices, num_stages)) =
                factor_high_radix_pow2(nfft / 2, !S::IS_DS)
        {
            let half = nfft / 2;
            let fft_tw_host: Vec<(f64, f64)> = (0..half).map(|k| twiddle_f64(k, half)).collect();
            let half_tw_host: Vec<(f64, f64)> = (0..half)
                .map(|k| {
                    let angle_pi = (k as f64) / (half as f64);
                    let (s, c) = angle_pi.sin_cos_pi();
                    (c, -s)
                })
                .collect();

            let fft_twiddles = S::alloc_complex_table(ctx, &fft_tw_host)?;
            let half_twiddles = S::alloc_complex_table(ctx, &half_tw_host)?;
            let dummy_window = S::alloc_real_table(ctx, &[S::ONE])?;

            Some(FusedSramState {
                half,
                log2_half,
                radices,
                num_stages,
                fft_twiddles,
                half_twiddles,
                dummy_window,
            })
        } else {
            None
        };

        Ok(Self {
            signal_len,
            kernel_len,
            output_len,
            nfft,
            ctx,
            kernels,
            rfft,
            kernel_spec,
            corr_spec,
            fused_sram,
            _scalar: PhantomData,
        })
    }

    /// Expected length of each input signal (or per-block frame length for overlap-add).
    #[must_use]
    #[inline]
    pub fn signal_len(&self) -> usize {
        self.signal_len
    }

    /// Length of the pre-transformed impulse response.
    #[must_use]
    #[inline]
    pub fn kernel_len(&self) -> usize {
        self.kernel_len
    }

    /// Full linear convolution/correlation output length `signal_len + kernel_len - 1`.
    #[must_use]
    #[inline]
    pub fn output_len(&self) -> usize {
        self.output_len
    }

    /// Padded FFT length used on GPU.
    #[must_use]
    #[inline]
    pub fn nfft(&self) -> usize {
        self.nfft
    }

    /// Returns `true` when this convolver executes in a single fused on-chip threadgroup-SRAM
    /// kernel (eliminating intermediate spectrum DRAM round-trips and global scratch).
    #[must_use]
    #[inline]
    pub fn is_fused_sram(&self) -> bool {
        self.fused_sram.is_some()
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    fn checked_shared_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 || self.fused_sram.is_some() {
            return Ok(0);
        }

        let spec_raw = batch
            .checked_mul(self.rfft.spectrum_len())
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes =
            checked_align_up(spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner = self.rfft.checked_scratch_bytes(batch)?;

        spec_bytes
            .checked_add(inner)
            .ok_or(FftError::SizeOverflow.into())
    }

    /// Required scratch buffer size in bytes for [`Self::convolve_shared`] and
    /// [`Self::correlate_shared`]. Returns `0` when [`Self::is_fused_sram`] is `true`.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_shared_scratch_bytes(batch)
            .unwrap_or(usize::MAX)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_fused_direct<'b>(
        &'b self,
        sram: &'b FusedSramState,
        src: GraphBuffer<'b>,
        dst: GraphBuffer<'b>,
        spec_buf_kernel: &'b SharedMetalBuffer,
        window: Option<GraphBuffer<'b>>,
        src_len: usize,
        src_stride: usize,
        total_src: usize,
        out_len: usize,
        out_stride: usize,
        total_out: usize,
        batch: usize,
        direct_full_write: bool,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        let pipe = S::pipe_conv1d_tg_fused(self.kernels);
        let shared_bytes = S::tg_high_radix_sram_bytes(sram.half);
        let tg_size = high_radix_tg_size(sram.half, &sram.radices, sram.num_stages, pipe);
        let inv_n = S::scale_from_f64(1.0 / (self.nfft as f64));

        let mut flags = 0u32;
        if window.is_some() {
            flags |= CONV_TG_FLAG_HAS_WINDOW;
        }
        if direct_full_write {
            flags |= CONV_TG_FLAG_DIRECT_FULL_WRITE;
        }

        let win_buf = window.unwrap_or(GraphBuffer::External(&sram.dummy_window));

        rec.push_threadgroups(
            pipe,
            &[
                PassBufferBinding::new(0, src),
                PassBufferBinding::new(1, dst),
                PassBufferBinding::new(2, spec_buf_kernel),
                PassBufferBinding::new(3, &sram.fft_twiddles),
                PassBufferBinding::new(4, &sram.half_twiddles),
                PassBufferBinding::new(5, win_buf),
            ],
            6,
            ParamBox::Conv1dTg(Conv1dTgParams {
                half_n: to_u32(sram.half)?,
                log2_half: sram.log2_half,
                num_stages: sram.num_stages as u32,
                src_len: to_u32(src_len)?,
                src_stride: to_u32(src_stride)?,
                total_src: to_u32(total_src)?,
                out_len: to_u32(out_len)?,
                out_stride: to_u32(out_stride)?,
                total_out: to_u32(total_out)?,
                flags,
                frame_offset: 0,
                frame_step: 1,
                inv_n_hi: inv_n[0],
                inv_n_lo: inv_n[1],
                _pad0: 0,
                _pad1: 0,
                radices: sram.radices,
                _pad2: 0,
                _pad3: 0,
            }),
            Some((0, shared_bytes)),
            MtlSize::new_1d(batch),
            MtlSize::new_1d(tg_size),
        );

        Ok(())
    }

    fn encode_shared_with_kernel<'b>(
        &'b self,
        padded_io: GraphBuffer<'b>,
        scratch: GraphScratch<'b>,
        spec_buf_kernel: &'b SharedMetalBuffer,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let total_real = batch.checked_mul(self.nfft).ok_or(FftError::SizeOverflow)?;
        let real_bytes = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if padded_io.logical_bytes() < real_bytes {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalConvolver padded IO".into(),
            }
            .into());
        }

        if let Some(sram) = &self.fused_sram {
            let _ = graph.resolve_scratch(scratch, 0, &[padded_io], "MetalConvolver")?;
            let _ = to_u32(batch)?;
            let _ = to_u32(total_real)?;

            return self.encode_fused_direct(
                sram,
                padded_io,
                padded_io,
                spec_buf_kernel,
                None,
                self.nfft,
                self.nfft,
                total_real,
                self.nfft,
                self.nfft,
                total_real,
                batch,
                true,
                graph.recorder_mut(),
            );
        }

        let spec_len = self.rfft.spectrum_len();
        let total_spec = batch.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;
        let total_spec_u32 = to_u32(total_spec)?;
        let spec_u32 = to_u32(spec_len)?;

        let spec_raw = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes =
            checked_align_up(spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_shared_scratch_bytes(batch)?;

        let scratch_buf = graph
            .resolve_scratch(scratch, need_scratch, &[padded_io], "MetalConvolver")?
            .expect("non-SRAM MetalConvolver requires scratch for batch > 0");

        let inner_buf = (need_scratch > spec_bytes).then_some(scratch_buf);
        let inv_scale = S::scale_from_f64(1.0 / (self.nfft as f64));
        let rec = graph.recorder_mut();

        self.rfft.encode_forward_at(
            (padded_io, 0),
            (scratch_buf, 0),
            (inner_buf, spec_bytes),
            batch,
            rec,
        )?;

        rec.push_1d(
            S::pipe_cmul_broadcast(self.kernels),
            &[
                PassBufferBinding::with_offset(0, scratch_buf, 0),
                PassBufferBinding::new(1, spec_buf_kernel),
            ],
            2,
            ParamBox::CmulBroadcast(CmulBroadcastParams {
                total: total_spec_u32,
                spec_len: spec_u32,
                conjugate: 0,
                _pad: 0,
            }),
            total_spec,
        );

        self.rfft.encode_inverse_at(
            (scratch_buf, 0),
            (padded_io, 0),
            (inner_buf, spec_bytes),
            batch,
            inv_scale,
            rec,
        )?;

        Ok(())
    }

    /// Record a batched in-place GPU linear convolution into `graph` for deferred
    /// single-command-buffer execution.
    ///
    /// When [`Self::is_fused_sram`] is `true`, records a **single** threadgroup-SRAM pass and
    /// accepts `None` or [`GraphScratch::Auto`] with zero scratch allocation.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if `padded_io` or `scratch` is too small, aliases another buffer,
    /// belongs to a different graph, or required scratch is missing.
    pub fn encode_convolve_shared<'b>(
        &'b self,
        padded_io: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.encode_shared_with_kernel(
            padded_io.into(),
            scratch.into(),
            &self.kernel_spec,
            batch,
            graph,
        )
    }

    /// Record a batched in-place GPU linear cross-correlation into `graph` for deferred
    /// single-command-buffer execution.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if `padded_io` or `scratch` is too small, aliases another buffer,
    /// belongs to a different graph, or required scratch is missing.
    pub fn encode_correlate_shared<'b>(
        &'b self,
        padded_io: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.encode_shared_with_kernel(
            padded_io.into(),
            scratch.into(),
            &self.corr_spec,
            batch,
            graph,
        )
    }

    /// Execute batched GPU linear convolution in place on zero-padded Unified-Memory buffers
    /// (`padded_io` holds `batch * nfft` real samples with `[signal_len..nfft]` zero-padded per lane;
    /// upon return each lane's `[0..output_len]` contains the linear convolution result).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// batch dimensions exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers are too small
    /// or Metal command-buffer execution fails.
    pub fn convolve_shared(
        &self,
        padded_io: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_convolve_shared(padded_io, scratch, batch, &mut graph)?;

        // SAFETY: Buffers are exclusively borrowed and bounds-checked above.
        unsafe { graph.execute() }
    }

    /// Execute batched GPU linear cross-correlation in place on zero-padded Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// batch dimensions exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers are too small
    /// or Metal command-buffer execution fails.
    pub fn correlate_shared(
        &self,
        padded_io: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_correlate_shared(padded_io, scratch, batch, &mut graph)?;

        // SAFETY: Buffers are exclusively borrowed and bounds-checked above.
        unsafe { graph.execute() }
    }

    /// Compute the overlap-add output length for an input signal of `total_input_len` samples
    /// processed in blocks of `self.signal_len()` with step `hop_len`.
    ///
    /// Returns `0` if `total_input_len == 0` or `hop_len == 0`.
    #[must_use]
    pub fn overlap_add_output_len(&self, total_input_len: usize, hop_len: usize) -> usize {
        if total_input_len == 0 || hop_len == 0 {
            return 0;
        }

        if hop_len == self.signal_len {
            return total_input_len.saturating_add(self.kernel_len - 1);
        }

        let num_frames = total_input_len.div_ceil(hop_len);
        (num_frames - 1)
            .saturating_mul(hop_len)
            .saturating_add(self.output_len)
    }

    /// Record a single-pass fused on-chip SRAM overlap-add convolution (`pad/window -> RFFT ->
    /// complex kernel multiply -> IRFFT -> overlap-add`) into `graph`.
    ///
    /// `input` holds `total_input_len` real samples, `output` holds at least
    /// [`Self::overlap_add_output_len`] real samples (zeroed on GPU before accumulation), and
    /// optional `window` holds `self.signal_len()` real weights multiplied per frame before padding.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::UnsupportedTransform`] if [`Self::is_fused_sram`] is `false`,
    /// [`MetalFftError::Fft`] if `hop_len == 0` or sizes overflow, [`MetalFftError::ExceedsGpuLimit`]
    /// if dimensions exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers are undersized,
    /// alias one another, or belong to another graph.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_overlap_add_shared<'b>(
        &'b self,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        window: Option<GraphBuffer<'b>>,
        total_input_len: usize,
        hop_len: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        let Some(sram) = &self.fused_sram else {
            return Err(MetalFftError::UnsupportedTransform {
                message: format!(
                    "single-pass fused overlap-add requires SRAM-resident nfft (got nfft={})",
                    self.nfft
                ),
            });
        };

        if hop_len == 0 {
            return Err(FftError::ZeroStride.into());
        }

        if total_input_len == 0 {
            return Ok(());
        }

        let in_buf = input.into();
        let out_buf = output.into();
        graph.validate_buffer(in_buf)?;
        graph.validate_buffer(out_buf)?;

        if in_buf.same_backing(out_buf) {
            return Err(MetalError::InvalidArgument {
                message: "MetalConvolver overlap-add input and output buffers must be distinct"
                    .into(),
            }
            .into());
        }

        if let Some(wbuf) = window {
            graph.validate_buffer(wbuf)?;
            let need_win = self
                .signal_len
                .checked_mul(S::REAL_BYTES)
                .ok_or(FftError::SizeOverflow)?;
            if wbuf.logical_bytes() < need_win {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for overlap-add window".into(),
                }
                .into());
            }
        }

        let total_out_len = self.overlap_add_output_len(total_input_len, hop_len);
        let need_in = total_input_len
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_out = total_out_len
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if in_buf.logical_bytes() < need_in || out_buf.logical_bytes() < need_out {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalConvolver overlap-add".into(),
            }
            .into());
        }

        let num_frames = total_input_len.div_ceil(hop_len);
        let _ = to_u32(num_frames)?;
        let total_in_u32 = to_u32(total_input_len)?;
        let total_out_u32 = to_u32(total_out_len)?;

        let rec = graph.recorder_mut();
        rec.push_1d(
            S::pipe_zero_real(self.kernels),
            &[PassBufferBinding::new(0, out_buf)],
            1,
            ParamBox::ZeroFill(ZeroFillParams {
                count: total_out_u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            }),
            total_out_len,
        );

        let pipe = S::pipe_conv1d_tg_ola(self.kernels);
        let shared_bytes = S::tg_high_radix_sram_bytes(sram.half);
        let tg_size = high_radix_tg_size(sram.half, &sram.radices, sram.num_stages, pipe);
        let inv_n = S::scale_from_f64(1.0 / (self.nfft as f64));
        let flags = if window.is_some() {
            CONV_TG_FLAG_HAS_WINDOW
        } else {
            0
        };
        let win_buf = window.unwrap_or(GraphBuffer::External(&sram.dummy_window));

        if !S::IS_DS {
            // FP32: single fused kernel using lock-free atomic float accumulation.
            rec.push_threadgroups(
                pipe,
                &[
                    PassBufferBinding::new(0, in_buf),
                    PassBufferBinding::new(1, out_buf),
                    PassBufferBinding::new(2, &self.kernel_spec),
                    PassBufferBinding::new(3, &sram.fft_twiddles),
                    PassBufferBinding::new(4, &sram.half_twiddles),
                    PassBufferBinding::new(5, win_buf),
                ],
                6,
                ParamBox::Conv1dTg(Conv1dTgParams {
                    half_n: to_u32(sram.half)?,
                    log2_half: sram.log2_half,
                    num_stages: sram.num_stages as u32,
                    src_len: to_u32(self.signal_len)?,
                    src_stride: to_u32(hop_len)?,
                    total_src: total_in_u32,
                    out_len: to_u32(self.output_len)?,
                    out_stride: to_u32(hop_len)?,
                    total_out: total_out_u32,
                    flags,
                    frame_offset: 0,
                    frame_step: 1,
                    inv_n_hi: inv_n[0],
                    inv_n_lo: inv_n[1],
                    _pad0: 0,
                    _pad1: 0,
                    radices: sram.radices,
                    _pad2: 0,
                    _pad3: 0,
                }),
                Some((0, shared_bytes)),
                MtlSize::new_1d(num_frames),
                MtlSize::new_1d(tg_size),
            );
        } else {
            // Double-single (`f64`): exact race-free color-strided accumulation (zero atomics).
            let colors = self.output_len.div_ceil(hop_len).max(1);

            for color in 0..colors {
                if color >= num_frames {
                    break;
                }

                let frames_in_color = (num_frames - color).div_ceil(colors);

                rec.push_threadgroups(
                    pipe,
                    &[
                        PassBufferBinding::new(0, in_buf),
                        PassBufferBinding::new(1, out_buf),
                        PassBufferBinding::new(2, &self.kernel_spec),
                        PassBufferBinding::new(3, &sram.fft_twiddles),
                        PassBufferBinding::new(4, &sram.half_twiddles),
                        PassBufferBinding::new(5, win_buf),
                    ],
                    6,
                    ParamBox::Conv1dTg(Conv1dTgParams {
                        half_n: to_u32(sram.half)?,
                        log2_half: sram.log2_half,
                        num_stages: sram.num_stages as u32,
                        src_len: to_u32(self.signal_len)?,
                        src_stride: to_u32(hop_len)?,
                        total_src: total_in_u32,
                        out_len: to_u32(self.output_len)?,
                        out_stride: to_u32(hop_len)?,
                        total_out: total_out_u32,
                        flags,
                        frame_offset: to_u32(color)?,
                        frame_step: to_u32(colors)?,
                        inv_n_hi: inv_n[0],
                        inv_n_lo: inv_n[1],
                        _pad0: 0,
                        _pad1: 0,
                        radices: sram.radices,
                        _pad2: 0,
                        _pad3: 0,
                    }),
                    Some((0, shared_bytes)),
                    MtlSize::new_1d(frames_in_color),
                    MtlSize::new_1d(tg_size),
                );
            }
        }

        Ok(())
    }

    /// Execute overlap-add linear convolution (with optional per-block `window` of length
    /// `self.signal_len()`) over an arbitrary-length `signal`, writing the result into `output`
    /// (`output.len() == self.overlap_add_output_len(signal.len(), hop_len)`) and reusing
    /// pooled Unified-Memory buffers in `workspace`.
    ///
    /// When `hop_len == self.signal_len()` and `window.is_none()`, computes the exact full linear
    /// convolution of `signal` with `kernel` in one fused GPU SRAM pass per block.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `hop_len == 0`, `window` length does not match
    /// `self.signal_len()`, or `output.len()` does not match [`Self::overlap_add_output_len`],
    /// or [`MetalFftError::Metal`] if GPU allocation or execution fails.
    pub fn convolve_overlap_add_with(
        &self,
        signal: &[S],
        hop_len: usize,
        window: Option<&[S]>,
        output: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if hop_len == 0 {
            return Err(FftError::ZeroStride.into());
        }

        if let Some(win) = window
            && win.len() != self.signal_len
        {
            return Err(FftError::LengthMismatch {
                expected: self.signal_len,
                actual: win.len(),
            }
            .into());
        }

        let expected_out = self.overlap_add_output_len(signal.len(), hop_len);
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        if signal.is_empty() {
            return Ok(());
        }

        if self.fused_sram.is_some() {
            let in_bytes = signal
                .len()
                .checked_mul(S::REAL_BYTES)
                .ok_or(FftError::SizeOverflow)?;
            let out_bytes = expected_out
                .checked_mul(S::REAL_BYTES)
                .ok_or(FftError::SizeOverflow)?;
            let win_bytes = if window.is_some() {
                self.signal_len
                    .checked_mul(S::REAL_BYTES)
                    .ok_or(FftError::SizeOverflow)?
            } else {
                0
            };

            let (in_buf, out_buf, mut win_opt) =
                workspace.acquire_io_and_scratch(in_bytes, out_bytes, win_bytes)?;

            S::upload_real(signal, in_buf);
            if let (Some(win), Some(wbuf)) = (window, win_opt.as_deref_mut()) {
                S::upload_real(win, wbuf);
            }

            let win_ref = win_opt.as_deref().map(GraphBuffer::External);
            let mut graph = MetalFftGraph::with_context(self.ctx);
            self.encode_overlap_add_shared(
                &*in_buf,
                &*out_buf,
                win_ref,
                signal.len(),
                hop_len,
                &mut graph,
            )?;

            // SAFETY: Buffers are exclusively borrowed via `&mut workspace` and verified above.
            unsafe { graph.execute()? };

            S::download_real(out_buf, output);
            return Ok(());
        }

        // General fallback for non-SRAM block lengths (> 8192 FP32 / > 4096 DS).
        output.fill(S::ZERO);
        let num_frames = signal.len().div_ceil(hop_len);
        let mut frame = vec![S::ZERO; self.signal_len];
        let mut block_out = vec![S::ZERO; self.output_len];

        for f in 0..num_frames {
            let start = f * hop_len;
            let avail = (signal.len() - start).min(self.signal_len);

            frame[..avail].copy_from_slice(&signal[start..start + avail]);
            frame[avail..].fill(S::ZERO);

            if let Some(win) = window {
                for (dst, &w) in frame[..avail].iter_mut().zip(win[..avail].iter()) {
                    *dst *= w;
                }
            }

            self.convolve_batch_with(&frame, &mut block_out, workspace)?;

            let out_avail = (expected_out - start).min(self.output_len);
            for (dst, &v) in output[start..start + out_avail]
                .iter_mut()
                .zip(block_out[..out_avail].iter())
            {
                *dst += v;
            }
        }

        Ok(())
    }

    /// Execute overlap-add linear convolution returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// See [`Self::convolve_overlap_add_with`].
    pub fn convolve_overlap_add(
        &self,
        signal: &[S],
        hop_len: usize,
        window: Option<&[S]>,
    ) -> Result<Vec<S>, MetalFftError> {
        let out_len = self.overlap_add_output_len(signal.len(), hop_len);
        let mut out = vec![S::ZERO; out_len];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.convolve_overlap_add_with(signal, hop_len, window, &mut out, &mut ws)?;
        Ok(out)
    }

    fn execute_batch_with(
        &self,
        signals: &[S],
        outputs: &mut [S],
        spec_buf_kernel: &SharedMetalBuffer,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if !signals.len().is_multiple_of(self.signal_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.signal_len,
                actual: signals.len(),
            }
            .into());
        }

        let batch = signals.len() / self.signal_len;
        let expected_out = batch
            .checked_mul(self.output_len)
            .ok_or(FftError::SizeOverflow)?;

        if outputs.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: outputs.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        if let Some(sram) = &self.fused_sram {
            let in_bytes = signals
                .len()
                .checked_mul(S::REAL_BYTES)
                .ok_or(FftError::SizeOverflow)?;
            let out_bytes = outputs
                .len()
                .checked_mul(S::REAL_BYTES)
                .ok_or(FftError::SizeOverflow)?;

            let (in_buf, out_buf, _) = workspace.acquire_io_and_scratch(in_bytes, out_bytes, 0)?;

            S::upload_real(signals, in_buf);

            let mut rec = PassRecorder::new();
            self.encode_fused_direct(
                sram,
                GraphBuffer::External(in_buf),
                GraphBuffer::External(out_buf),
                spec_buf_kernel,
                None,
                self.signal_len,
                self.signal_len,
                signals.len(),
                self.output_len,
                self.output_len,
                outputs.len(),
                batch,
                false,
                &mut rec,
            )?;

            // SAFETY: `in_buf` and `out_buf` are disjoint pooled buffers exclusively owned here.
            unsafe { rec.execute(self.ctx)? };

            S::download_real(out_buf, outputs);
            return Ok(());
        }

        let spec_len = self.rfft.spectrum_len();
        let total_real = batch.checked_mul(self.nfft).ok_or(FftError::SizeOverflow)?;
        let total_spec = batch.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;
        let total_spec_u32 = to_u32(total_spec)?;
        let spec_u32 = to_u32(spec_len)?;

        let real_bytes = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.rfft.checked_scratch_bytes(batch)?;

        let (real_buf, spec_buf, scratch_opt) =
            workspace.acquire_io_and_scratch(real_bytes, spec_bytes, sb)?;

        // Stage zero-padded batch signals directly into Unified Memory (zero host staging Vec).
        S::upload_real_strided_zero_padded(signals, self.signal_len, self.nfft, batch, real_buf);

        let inv_scale = S::scale_from_f64(1.0 / (self.nfft as f64));
        let scratch_ref = scratch_opt.as_deref().map(GraphBuffer::External);
        let mut rec = PassRecorder::new();

        self.rfft.encode_forward(
            GraphBuffer::External(real_buf),
            GraphBuffer::External(spec_buf),
            scratch_ref,
            0,
            batch,
            &mut rec,
        )?;

        rec.push_1d(
            S::pipe_cmul_broadcast(self.kernels),
            &[
                PassBufferBinding::new(0, &*spec_buf),
                PassBufferBinding::new(1, spec_buf_kernel),
            ],
            2,
            ParamBox::CmulBroadcast(CmulBroadcastParams {
                total: total_spec_u32,
                spec_len: spec_u32,
                conjugate: 0,
                _pad: 0,
            }),
            total_spec,
        );

        self.rfft.encode_inverse(
            GraphBuffer::External(spec_buf),
            GraphBuffer::External(real_buf),
            (scratch_ref, 0),
            batch,
            inv_scale,
            &mut rec,
        )?;

        // SAFETY: All buffers are exclusively borrowed and verified large enough.
        unsafe { rec.execute(self.ctx)? };

        S::download_real_strided(real_buf, self.nfft, self.output_len, batch, outputs);

        Ok(())
    }

    /// Execute batched full linear convolution (`signals.len() == batch * signal_len`,
    /// `outputs.len() == batch * output_len`) reusing pooled buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `signals.len()` is not a multiple of `signal_len`,
    /// `outputs.len()` does not match `batch * output_len`, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn convolve_batch_with(
        &self,
        signals: &[S],
        outputs: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.execute_batch_with(signals, outputs, &self.kernel_spec, workspace)
    }

    /// Execute batched full linear convolution.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `signals` or `outputs` lengths are mismatched or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn convolve_batch(&self, signals: &[S], outputs: &mut [S]) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.convolve_batch_with(signals, outputs, &mut ws)
    }

    /// Execute a single full linear convolution returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `signal.len() != self.signal_len()` or on size overflow,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn convolve(&self, signal: &[S]) -> Result<Vec<S>, MetalFftError> {
        if signal.len() != self.signal_len {
            return Err(FftError::LengthMismatch {
                expected: self.signal_len,
                actual: signal.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; self.output_len];
        self.convolve_batch(signal, &mut out)?;
        Ok(out)
    }

    /// Execute batched full linear cross-correlation (matched filter) reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `signals.len()` is not a multiple of `signal_len`,
    /// `outputs.len()` does not match `batch * output_len`, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn correlate_batch_with(
        &self,
        signals: &[S],
        outputs: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.execute_batch_with(signals, outputs, &self.corr_spec, workspace)
    }

    /// Execute batched full linear cross-correlation.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `signals` or `outputs` lengths are mismatched or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn correlate_batch(&self, signals: &[S], outputs: &mut [S]) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.correlate_batch_with(signals, outputs, &mut ws)
    }

    /// Execute a single full linear cross-correlation returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `signal.len() != self.signal_len()` or on size overflow,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn correlate(&self, signal: &[S]) -> Result<Vec<S>, MetalFftError> {
        if signal.len() != self.signal_len {
            return Err(FftError::LengthMismatch {
                expected: self.signal_len,
                actual: signal.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; self.output_len];
        self.correlate_batch(signal, &mut out)?;
        Ok(out)
    }

    fn stream_into_with_kernel(
        &self,
        signals: &[&[S]],
        outputs: &mut [&mut [S]],
        spec_buf_kernel: &SharedMetalBuffer,
    ) -> Result<(), MetalFftError> {
        if signals.len() != outputs.len() {
            return Err(FftError::LengthMismatch {
                expected: signals.len(),
                actual: outputs.len(),
            }
            .into());
        }

        if signals.is_empty() {
            return Ok(());
        }

        for (&sig, out) in signals.iter().zip(outputs.iter()) {
            if sig.len() != self.signal_len {
                return Err(FftError::LengthMismatch {
                    expected: self.signal_len,
                    actual: sig.len(),
                }
                .into());
            }

            if out.len() != self.output_len {
                return Err(FftError::LengthMismatch {
                    expected: self.output_len,
                    actual: out.len(),
                }
                .into());
            }
        }

        let io_bytes = self
            .nfft
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_shared_scratch_bytes(1)?;

        let mut slot0 = ConvSlot {
            io_buf: self.ctx.alloc_shared_bytes(io_bytes.max(1))?,
            scratch_buf: self.ctx.alloc_shared_bytes(scratch_bytes.max(16))?,
        };
        let mut slot1 = ConvSlot {
            io_buf: self.ctx.alloc_shared_bytes(io_bytes.max(1))?,
            scratch_buf: self.ctx.alloc_shared_bytes(scratch_bytes.max(16))?,
        };

        double_buffer_metal_stream! {
            ctx = self.ctx,
            count = signals.len(),
            slot0 = slot0,
            slot1 = slot1,
            upload = |slot, idx| {
                S::upload_real_strided_zero_padded(
                    signals[idx],
                    self.signal_len,
                    self.nfft,
                    1,
                    &mut slot.io_buf,
                );
            },
            encode = |slot, _idx, graph| {
                self.encode_shared_with_kernel(
                    GraphBuffer::External(&slot.io_buf),
                    GraphScratch::Buffer(GraphBuffer::External(&slot.scratch_buf)),
                    spec_buf_kernel,
                    1,
                    graph,
                )?;
            },
            download = |slot, idx| {
                S::download_real_strided(&slot.io_buf, self.nfft, self.output_len, 1, outputs[idx]);
            },
        };

        Ok(())
    }

    /// Stream multiple full linear convolutions into caller-owned output slices with double-buffered
    /// asynchronous [`cauldrun_metal::MetalFlight`] CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if chunk counts or lengths mismatch, or
    /// [`MetalFftError::Metal`] if GPU allocation or asynchronous execution fails.
    pub fn convolve_stream_into(
        &self,
        signals: &[&[S]],
        outputs: &mut [&mut [S]],
    ) -> Result<(), MetalFftError> {
        self.stream_into_with_kernel(signals, outputs, &self.kernel_spec)
    }

    /// Stream multiple full linear convolutions with double-buffered asynchronous
    /// [`cauldrun_metal::MetalFlight`] CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// See [`Self::convolve_stream_into`].
    pub fn convolve_stream(&self, signals: &[&[S]]) -> Result<Vec<Vec<S>>, MetalFftError> {
        let mut outs = vec![vec![S::ZERO; self.output_len]; signals.len()];
        let mut slices: Vec<&mut [S]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
        self.convolve_stream_into(signals, &mut slices)?;
        Ok(outs)
    }

    /// Stream multiple full linear cross-correlations into caller-owned output slices with
    /// double-buffered asynchronous [`cauldrun_metal::MetalFlight`] CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if chunk counts or lengths mismatch, or
    /// [`MetalFftError::Metal`] if GPU allocation or asynchronous execution fails.
    pub fn correlate_stream_into(
        &self,
        signals: &[&[S]],
        outputs: &mut [&mut [S]],
    ) -> Result<(), MetalFftError> {
        self.stream_into_with_kernel(signals, outputs, &self.corr_spec)
    }

    /// Stream multiple full linear cross-correlations with double-buffered asynchronous
    /// [`cauldrun_metal::MetalFlight`] CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// See [`Self::correlate_stream_into`].
    pub fn correlate_stream(&self, signals: &[&[S]]) -> Result<Vec<Vec<S>>, MetalFftError> {
        let mut outs = vec![vec![S::ZERO; self.output_len]; signals.len()];
        let mut slices: Vec<&mut [S]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
        self.correlate_stream_into(signals, &mut slices)?;
        Ok(outs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use furrier_core::Normalization;

    #[test]
    #[ignore = "manual live-Metal GPU benchmark comparing 1-pass fused SRAM vs 3-pass RFFT+cmul+IRFFT"]
    fn bench_metal_conv1d_fused_sram_vs_multipass() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };

        for &(nfft, batch) in &[
            (512usize, 8192usize),
            (1024, 4096),
            (2048, 2048),
            (4096, 1024),
        ] {
            let sig_len = (nfft * 3) / 4;
            let ker_len = nfft - sig_len;
            let kernel: Vec<f32> = (0..ker_len)
                .map(|i| ((i as f32) * 0.13).cos() / (ker_len as f32))
                .collect();

            let conv = MetalConvolver::<f32>::new(sig_len, &kernel).unwrap();
            assert_eq!(conv.nfft(), nfft);
            assert!(conv.is_fused_sram());

            let mut io_fused = ctx.alloc_shared::<f32>(batch * nfft).unwrap();
            let mut io_multi = ctx.alloc_shared::<f32>(batch * nfft).unwrap();
            for (i, slot) in io_fused
                .as_mut_slice::<f32>(batch * nfft)
                .iter_mut()
                .enumerate()
            {
                let v = if (i % nfft) < sig_len {
                    ((i as f32) * 0.017).sin()
                } else {
                    0.0
                };
                *slot = v;
            }
            io_multi
                .as_mut_slice::<f32>(batch * nfft)
                .copy_from_slice(io_fused.as_slice::<f32>(batch * nfft));

            // 1-pass fused SRAM graph (8 back-to-back convolutions for clean GPU timer resolution)
            let mut g_fused = MetalFftGraph::with_context(ctx);
            for _ in 0..8 {
                conv.encode_convolve_shared(&io_fused, None, batch, &mut g_fused)
                    .unwrap();
            }
            assert_eq!(g_fused.pass_count(), 8);
            let p_fused = g_fused.prepare().unwrap();

            // 3-pass unfused baseline (RFFT -> cmul_broadcast -> IRFFT) x 8
            let spec_len = conv.rfft.spectrum_len();
            let spec_buf = ctx.alloc_shared::<[f32; 2]>(batch * spec_len).unwrap();
            let total_spec = batch * spec_len;
            let mut g_multi = MetalFftGraph::with_context(ctx);
            for _ in 0..8 {
                conv.rfft
                    .encode_forward_shared(&io_multi, &spec_buf, None, batch, &mut g_multi)
                    .unwrap();
                g_multi.recorder_mut().push_1d(
                    f32::pipe_cmul_broadcast(conv.kernels),
                    &[
                        PassBufferBinding::new(0, &spec_buf),
                        PassBufferBinding::new(1, &conv.kernel_spec),
                    ],
                    2,
                    ParamBox::CmulBroadcast(CmulBroadcastParams {
                        total: total_spec as u32,
                        spec_len: spec_len as u32,
                        conjugate: 0,
                        _pad: 0,
                    }),
                    total_spec,
                );
                conv.rfft
                    .encode_inverse_shared(
                        &spec_buf,
                        &io_multi,
                        None,
                        batch,
                        Normalization::Normalized,
                        &mut g_multi,
                    )
                    .unwrap();
            }
            assert_eq!(g_multi.pass_count(), 24);
            let p_multi = g_multi.prepare().unwrap();

            // Warmup
            for _ in 0..3 {
                // SAFETY: Buffers are exclusively owned here.
                unsafe {
                    p_fused.execute().unwrap();
                    p_multi.execute().unwrap();
                }
            }

            let mut t_fused = Vec::with_capacity(9);
            let mut t_multi = Vec::with_capacity(9);
            for _ in 0..9 {
                // SAFETY: Buffers are exclusively owned here.
                let rf = unsafe { p_fused.execute_timed().unwrap() };
                // SAFETY: Buffers are exclusively owned here.
                let rm = unsafe { p_multi.execute_timed().unwrap() };
                let rf_us = if rf.gpu_end_s > rf.gpu_start_s {
                    (rf.gpu_end_s - rf.gpu_start_s) * 1e6
                } else {
                    rf.wall_elapsed_us as f64
                };
                let rm_us = if rm.gpu_end_s > rm.gpu_start_s {
                    (rm.gpu_end_s - rm.gpu_start_s) * 1e6
                } else {
                    rm.wall_elapsed_us as f64
                };
                t_fused.push(rf_us / 8.0);
                t_multi.push(rm_us / 8.0);
            }
            t_fused.sort_by(f64::total_cmp);
            t_multi.sort_by(f64::total_cmp);

            let fused_us = t_fused[4];
            let multi_us = t_multi[4];
            let speedup = multi_us / fused_us;
            println!(
                "Conv1D N={nfft:4} batch={batch:4}: 3-pass={multi_us:7.2}us  1-pass-SRAM={fused_us:7.2}us  speedup={speedup:.2}x"
            );
        }
    }
}
