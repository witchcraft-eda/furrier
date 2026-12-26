//! Apple Silicon Metal GPU batched FFT linear convolver and matched-filter correlator
//! (`MetalConvolver<S>`) for FP32 (`f32`) and ~48-bit double-single (`f64`).

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use furrier_core::{FftError, next_fast_len};

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph, double_buffer_metal_stream};
use crate::msl::{CmulBroadcastParams, MetalFftKernels};
use crate::plan1d::{
    ParamBox, PassBufferBinding, PassRecorder, SUB_BUFFER_ALIGN, checked_align_up, to_u32,
};
use crate::rfft::MetalRfftPlan;
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

/// Private double-buffered GPU staging slot for [`MetalConvolver`] streaming.
struct ConvSlot {
    io_buf: SharedMetalBuffer,
    scratch_buf: SharedMetalBuffer,
}

/// Reusable Apple Silicon Metal GPU batched FFT linear convolver and matched-filter correlator.
///
/// Pre-transforms a fixed real kernel (and its time-reversed counterpart for linear
/// cross-correlation) onto GPU Unified Memory once, then processes arbitrary batches of signals
/// in one `MTLCommandBuffer` per call (forward RFFT -> broadcast spectrum multiply -> normalized
/// inverse RFFT).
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
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalConvolver<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalConvolver")
            .field("scalar", &S::LABEL)
            .field("signal_len", &self.signal_len)
            .field("kernel_len", &self.kernel_len)
            .field("nfft", &self.nfft)
            .finish()
    }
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
        let nfft = next_fast_len(output_len);
        let _ = to_u32(nfft)?;

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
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
            _scalar: PhantomData,
        })
    }

    /// Expected length of each input signal.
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

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    fn checked_shared_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 {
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

    /// Required scratch buffer size in bytes for [`Self::convolve_shared`] and [`Self::correlate_shared`].
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_shared_scratch_bytes(batch)
            .unwrap_or(usize::MAX)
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

        let spec_len = self.rfft.spectrum_len();
        let total_real = batch.checked_mul(self.nfft).ok_or(FftError::SizeOverflow)?;
        let total_spec = batch.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;
        let total_spec_u32 = to_u32(total_spec)?;
        let spec_u32 = to_u32(spec_len)?;

        let real_bytes = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_raw = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes =
            checked_align_up(spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_shared_scratch_bytes(batch)?;

        if padded_io.logical_bytes() < real_bytes {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalConvolver padded IO".into(),
            }
            .into());
        }

        let scratch_buf = graph
            .resolve_scratch(scratch, need_scratch, &[padded_io], "MetalConvolver")?
            .expect("MetalConvolver requires scratch for batch > 0");

        let inner_buf = (need_scratch > spec_bytes).then_some(scratch_buf);
        let inv_scale = S::scale_from_f64(1.0 / (self.nfft as f64));
        let rec = graph.recorder_mut();

        self.rfft.encode_forward_at(
            padded_io,
            0,
            scratch_buf,
            0,
            inner_buf,
            spec_bytes,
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
            scratch_buf,
            0,
            padded_io,
            0,
            inner_buf,
            spec_bytes,
            batch,
            inv_scale,
            rec,
        )?;

        Ok(())
    }

    /// Record a batched in-place GPU linear convolution into `graph` for deferred
    /// single-command-buffer execution.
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
            scratch_ref,
            0,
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
            scratch_buf: self.ctx.alloc_shared_bytes(scratch_bytes.max(1))?,
        };
        let mut slot1 = ConvSlot {
            io_buf: self.ctx.alloc_shared_bytes(io_bytes.max(1))?,
            scratch_buf: self.ctx.alloc_shared_bytes(scratch_bytes.max(1))?,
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
