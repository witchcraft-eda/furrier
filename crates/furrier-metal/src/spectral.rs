//! Apple Silicon Metal GPU batched Short-Time Fourier Transform (`MetalStftPlan<S>`)
//! and Welch Power Spectral Density (`MetalWelchPlan<S>`) plans for FP32 (`f32`) and
//! ~48-bit double-single (`f64`).

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::Complex;
use cauldrun_metal::{MetalContext, MetalError, MtlSize, SharedMetalBuffer};
use furrier_core::FftError;

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph, double_buffer_metal_stream};
use crate::msl::{MetalFftKernels, StftFrameParams, WelchAccumParams};
use crate::plan1d::{
    ParamBox, PassBufferBinding, PassRecorder, SUB_BUFFER_ALIGN, checked_align_up, to_u32,
};
use crate::rfft::MetalRfftPlan;
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

/// Private double-buffered GPU staging slot for [`MetalStftPlan`] streaming.
struct StftSlot {
    in_buf: SharedMetalBuffer,
    out_buf: SharedMetalBuffer,
    scratch_buf: SharedMetalBuffer,
}

/// Apple Silicon Metal GPU batched Short-Time Fourier Transform plan (`STFT`).
///
/// Performs GPU framing + optional center zero-padding + window multiplication + zero-padded
/// real FFT across one or more channels inside a single `MTLCommandBuffer`. Matches
/// `furrier_spectral::StftPlan` frame-count and bin conventions.
///
/// ```rust
/// use furrier_metal::{MetalContext, MetalStftPlan};
///
/// if MetalContext::global().is_some() {
///     let win = vec![1.0_f32; 64];
///     let stft = MetalStftPlan::<f32>::new(&win, 32, 64, true).unwrap();
///     let sig = vec![1.0_f32; 256];
///     let spec = stft.stft(&sig).unwrap();
///     assert_eq!(spec.len(), stft.frame_count(sig.len()) * stft.freq_bins());
/// }
/// ```
pub struct MetalStftPlan<S: MetalScalar> {
    win_len: usize,
    hop_len: usize,
    nfft: usize,
    center: bool,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    rfft: MetalRfftPlan<S>,
    window_buf: SharedMetalBuffer,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalStftPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalStftPlan")
            .field("scalar", &S::LABEL)
            .field("win_len", &self.win_len)
            .field("hop_len", &self.hop_len)
            .field("nfft", &self.nfft)
            .field("center", &self.center)
            .finish()
    }
}

impl<S: MetalScalar> MetalStftPlan<S> {
    /// Construct a GPU STFT plan with precomputed real `window` coefficients, `hop_len`,
    /// FFT size `nfft >= window.len()`, and optional `center` zero-padding (`window.len() / 2`
    /// on both ends).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `window` is empty, `hop_len == 0`, `nfft < window.len()`,
    /// any window coefficient is non-finite, or internal size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `window.len()`, `hop_len`, `nfft`, or an internal
    /// FFT length exceeds `u32::MAX`, or [`MetalFftError::Metal`] if the Metal device, compute
    /// pipelines, or window buffer are unavailable or fail to initialize.
    pub fn new(
        window: &[S],
        hop_len: usize,
        nfft: usize,
        center: bool,
    ) -> Result<Self, MetalFftError> {
        let win_len = window.len();
        if win_len == 0 {
            return Err(FftError::ZeroLength.into());
        }

        if hop_len == 0 {
            return Err(FftError::InvalidParameter {
                message: "STFT hop_len must be >= 1".into(),
            }
            .into());
        }

        if nfft < win_len {
            return Err(FftError::InvalidParameter {
                message: "STFT nfft must be >= window.len()".into(),
            }
            .into());
        }

        if !window.iter().all(|w| w.is_finite()) {
            return Err(FftError::InvalidParameter {
                message: "STFT window coefficients must be finite".into(),
            }
            .into());
        }

        let _ = to_u32(win_len)?;
        let _ = to_u32(hop_len)?;
        let _ = to_u32(nfft)?;

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_extra(kernels)?;
        let rfft = MetalRfftPlan::<S>::new(nfft)?;
        let window_buf = S::alloc_real_table(ctx, window)?;

        Ok(Self {
            win_len,
            hop_len,
            nfft,
            center,
            ctx,
            kernels,
            rfft,
            window_buf,
            _scalar: PhantomData,
        })
    }

    /// Analysis window length in samples.
    #[must_use]
    #[inline]
    pub fn window_len(&self) -> usize {
        self.win_len
    }

    /// Frame hop step in samples.
    #[must_use]
    #[inline]
    pub fn hop_len(&self) -> usize {
        self.hop_len
    }

    /// Zero-padded FFT length per frame.
    #[must_use]
    #[inline]
    pub fn nfft(&self) -> usize {
        self.nfft
    }

    /// Hermitian complex frequency bins per frame (`nfft / 2 + 1`).
    #[must_use]
    #[inline]
    pub fn freq_bins(&self) -> usize {
        self.rfft.spectrum_len()
    }

    /// Whether input signals are center-padded by `window_len / 2` on both ends.
    #[must_use]
    #[inline]
    pub fn center(&self) -> bool {
        self.center
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    /// Number of STFT frames produced for a signal of length `signal_len`.
    #[must_use]
    pub fn frame_count(&self, signal_len: usize) -> usize {
        if signal_len == 0 {
            return 0;
        }

        let pad = if self.center { self.win_len / 2 } else { 0 };
        let padded = signal_len.saturating_add(2 * pad);
        if padded < self.win_len {
            0
        } else {
            (padded - self.win_len) / self.hop_len + 1
        }
    }

    fn checked_scratch_bytes(
        &self,
        signal_len: usize,
        batch: usize,
    ) -> Result<usize, MetalFftError> {
        let num_frames = self.frame_count(signal_len);
        if batch == 0 || num_frames == 0 {
            return Ok(0);
        }

        let total_frames = batch
            .checked_mul(num_frames)
            .ok_or(FftError::SizeOverflow)?;
        let frame_raw = total_frames
            .checked_mul(self.nfft)
            .and_then(|v| v.checked_mul(S::REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let frame_bytes =
            checked_align_up(frame_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let rfft_sb = self.rfft.checked_scratch_bytes(total_frames)?;

        frame_bytes
            .checked_add(rfft_sb)
            .ok_or(FftError::SizeOverflow.into())
    }

    /// Required scratch buffer size in bytes for [`Self::stft_shared`].
    #[must_use]
    pub fn scratch_bytes(&self, signal_len: usize, batch: usize) -> usize {
        self.checked_scratch_bytes(signal_len, batch)
            .unwrap_or(usize::MAX)
    }

    fn encode_stft<'b>(
        &'b self,
        signal: GraphBuffer<'b>,
        output: GraphBuffer<'b>,
        scratch: GraphBuffer<'b>,
        signal_len: usize,
        batch: usize,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        let num_frames = self.frame_count(signal_len);
        if batch == 0 || num_frames == 0 {
            return Ok(());
        }

        let total_frames = batch
            .checked_mul(num_frames)
            .ok_or(FftError::SizeOverflow)?;
        let total_frame_samples = total_frames
            .checked_mul(self.nfft)
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_frame_samples)?;
        let _ = to_u32(
            batch
                .checked_mul(signal_len)
                .ok_or(FftError::SizeOverflow)?,
        )?;

        let frame_raw = total_frame_samples
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let frame_bytes =
            checked_align_up(frame_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let rfft_sb = self.rfft.checked_scratch_bytes(total_frames)?;
        let inner_buf = (rfft_sb > 0).then_some(scratch);

        let pad = if self.center { self.win_len / 2 } else { 0 };
        let params = StftFrameParams {
            signal_len: to_u32(signal_len)?,
            win_len: to_u32(self.win_len)?,
            hop_len: to_u32(self.hop_len)?,
            nfft: to_u32(self.nfft)?,
            pad_or_detrend: to_u32(pad)?,
            num_frames: to_u32(num_frames)?,
            batch: to_u32(batch)?,
            _pad0: 0,
            inv_win_hi: 0.0,
            inv_win_lo: 0.0,
            _pad1: 0,
            _pad2: 0,
        };

        rec.push_1d(
            S::pipe_stft_frame_window(self.kernels),
            &[
                PassBufferBinding::new(0, signal),
                PassBufferBinding::new(1, &self.window_buf),
                PassBufferBinding::with_offset(2, scratch, 0),
            ],
            3,
            ParamBox::StftFrame(params),
            total_frame_samples,
        );

        self.rfft.encode_forward_at(
            scratch,
            0,
            output,
            0,
            inner_buf,
            frame_bytes,
            total_frames,
            rec,
        )?;

        Ok(())
    }

    /// Record a batched GPU STFT into `graph` for deferred single-command-buffer execution.
    ///
    /// `signal` must hold `batch * signal_len` GPU reals; `output` must hold
    /// `batch * frame_count(signal_len) * freq_bins()` GPU complex values; `scratch` must be
    /// distinct from `signal` and `output` and hold at least `scratch_bytes(signal_len, batch)` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `batch > 0` and `signal_len` is too short to produce any
    /// frame or on size overflow, [`MetalFftError::ExceedsGpuLimit`] if batch, frame, or sample
    /// counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers are too small, `scratch`
    /// aliases `signal` or `output`, a buffer belongs to a different graph, or required scratch is
    /// missing.
    pub fn encode_stft_shared<'b>(
        &'b self,
        signal: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        signal_len: usize,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        let num_frames = self.frame_count(signal_len);
        if batch == 0 {
            return Ok(());
        }

        if num_frames == 0 {
            return Err(FftError::InvalidParameter {
                message: "STFT signal_len is too short to produce any frame".into(),
            }
            .into());
        }

        let sig_buf = signal.into();
        let out_buf = output.into();

        let in_bytes = batch
            .checked_mul(signal_len)
            .and_then(|v| v.checked_mul(S::REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = batch
            .checked_mul(num_frames)
            .and_then(|v| v.checked_mul(self.freq_bins()))
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(signal_len, batch)?;

        if sig_buf.logical_bytes() < in_bytes || out_buf.logical_bytes() < out_bytes {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalStftPlan IO".into(),
            }
            .into());
        }

        let scratch_buf = graph
            .resolve_scratch(
                scratch.into(),
                need_scratch,
                &[sig_buf, out_buf],
                "MetalStftPlan",
            )?
            .expect("MetalStftPlan requires scratch for non-empty STFT");

        self.encode_stft(
            sig_buf,
            out_buf,
            scratch_buf,
            signal_len,
            batch,
            graph.recorder_mut(),
        )
    }

    /// Execute batched GPU STFT directly on caller-owned Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// `signal` must hold `batch * signal_len` GPU reals; `output` must hold
    /// `batch * frame_count(signal_len) * freq_bins()` GPU complex values; `scratch` must hold
    /// at least `scratch_bytes(signal_len, batch)` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `batch > 0` and `signal_len` is too short to produce any
    /// frame or on size overflow, [`MetalFftError::ExceedsGpuLimit`] if batch, frame, or sample
    /// counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers are too small or Metal
    /// command-buffer execution fails.
    pub fn stft_shared(
        &self,
        signal: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        signal_len: usize,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_stft_shared(signal, output, scratch, signal_len, batch, &mut graph)?;

        // SAFETY: Buffers are verified large enough and exclusively borrowed for `output`/`scratch`.
        unsafe { graph.execute() }
    }

    /// Execute batched GPU STFT over `batch` contiguous length-`signal_len` real signals
    /// reusing pooled GPU buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `signal_len == 0`, `signals.len()` is not a multiple of
    /// `signal_len`, `batch > 0` and `signal_len` produces zero frames, `output.len()` does not
    /// match `batch * frame_count(signal_len) * freq_bins()`, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch, frame, or sample counts exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn stft_batch_with(
        &self,
        signals: &[S],
        output: &mut [Complex<S>],
        signal_len: usize,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if signal_len == 0 {
            return Err(FftError::ZeroLength.into());
        }

        if !signals.len().is_multiple_of(signal_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: signal_len,
                actual: signals.len(),
            }
            .into());
        }

        let batch = signals.len() / signal_len;
        let num_frames = self.frame_count(signal_len);
        if batch > 0 && num_frames == 0 {
            return Err(FftError::InvalidParameter {
                message: "STFT signal_len is too short to produce any frame".into(),
            }
            .into());
        }

        let expected_out = batch
            .checked_mul(num_frames)
            .and_then(|v| v.checked_mul(self.freq_bins()))
            .ok_or(FftError::SizeOverflow)?;
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let in_bytes = signals
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(signal_len, batch)?;

        let (in_buf, out_buf, scratch_opt) =
            workspace.acquire_io_and_scratch(in_bytes, out_bytes, sb)?;
        let scratch = scratch_opt.expect("checked_scratch_bytes > 0 for non-empty STFT");

        S::upload_real(signals, in_buf);

        let mut rec = PassRecorder::new();
        self.encode_stft(
            GraphBuffer::External(in_buf),
            GraphBuffer::External(out_buf),
            GraphBuffer::External(scratch),
            signal_len,
            batch,
            &mut rec,
        )?;

        // SAFETY: All buffers are exclusively owned by `workspace` and bounds-checked above.
        unsafe { rec.execute(self.ctx)? };

        S::download_complex(out_buf, output);
        Ok(())
    }

    /// Execute single-channel GPU STFT reusing pooled GPU buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `signal` is empty, too short to produce any frame,
    /// `output.len()` does not match `frame_count(signal.len()) * freq_bins()`, or size
    /// calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if frame or sample counts exceed
    /// `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn stft_with(
        &self,
        signal: &[S],
        output: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.stft_batch_with(signal, output, signal.len(), workspace)
    }

    /// Convenience allocating single-channel GPU STFT returning flattened `[num_frames * freq_bins]`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `signal` is empty, too short to produce any frame, or
    /// size calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if frame or sample counts
    /// exceed `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn stft(&self, signal: &[S]) -> Result<Vec<Complex<S>>, MetalFftError> {
        let num_frames = self.frame_count(signal.len());
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); num_frames * self.freq_bins()];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.stft_with(signal, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Execute a stream of STFT chunks into caller-owned output slices using double-buffered
    /// asynchronous [`cauldrun_metal::MetalFlight`] overlap between CPU staging and GPU compute.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `signals.len() != outputs.len()`, any chunk is empty or
    /// too short to produce a frame, any output slice length does not match
    /// `frame_count(chunk.len()) * freq_bins()`, or sizes overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if chunk dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU allocation or asynchronous execution fails.
    pub fn stft_stream_into(
        &self,
        signals: &[&[S]],
        outputs: &mut [&mut [Complex<S>]],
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

        let mut max_in_bytes = 1usize;
        let mut max_out_bytes = 1usize;
        let mut max_scratch_bytes = 1usize;

        for (&sig, out) in signals.iter().zip(outputs.iter()) {
            if sig.is_empty() {
                return Err(FftError::ZeroLength.into());
            }

            let num_frames = self.frame_count(sig.len());
            if num_frames == 0 {
                return Err(FftError::InvalidParameter {
                    message: "STFT signal_len is too short to produce any frame".into(),
                }
                .into());
            }

            let expected_out = num_frames
                .checked_mul(self.freq_bins())
                .ok_or(FftError::SizeOverflow)?;
            if out.len() != expected_out {
                return Err(FftError::LengthMismatch {
                    expected: expected_out,
                    actual: out.len(),
                }
                .into());
            }

            max_in_bytes = max_in_bytes.max(
                sig.len()
                    .checked_mul(S::REAL_BYTES)
                    .ok_or(FftError::SizeOverflow)?,
            );
            max_out_bytes = max_out_bytes.max(
                expected_out
                    .checked_mul(S::COMPLEX_BYTES)
                    .ok_or(FftError::SizeOverflow)?,
            );
            max_scratch_bytes = max_scratch_bytes.max(self.checked_scratch_bytes(sig.len(), 1)?);
        }

        let mut slot0 = StftSlot {
            in_buf: self.ctx.alloc_shared_bytes(max_in_bytes)?,
            out_buf: self.ctx.alloc_shared_bytes(max_out_bytes)?,
            scratch_buf: self.ctx.alloc_shared_bytes(max_scratch_bytes)?,
        };
        let mut slot1 = StftSlot {
            in_buf: self.ctx.alloc_shared_bytes(max_in_bytes)?,
            out_buf: self.ctx.alloc_shared_bytes(max_out_bytes)?,
            scratch_buf: self.ctx.alloc_shared_bytes(max_scratch_bytes)?,
        };

        double_buffer_metal_stream! {
            ctx = self.ctx,
            count = signals.len(),
            slot0 = slot0,
            slot1 = slot1,
            upload = |slot, idx| {
                S::upload_real(signals[idx], &mut slot.in_buf);
            },
            encode = |slot, idx, graph| {
                self.encode_stft_shared(
                    &slot.in_buf,
                    &slot.out_buf,
                    &slot.scratch_buf,
                    signals[idx].len(),
                    1,
                    graph,
                )?;
            },
            download = |slot, idx| {
                S::download_complex(&slot.out_buf, outputs[idx]);
            },
        };

        Ok(())
    }

    /// Execute a stream of STFT chunks using double-buffered asynchronous
    /// [`cauldrun_metal::MetalFlight`] overlap, returning one flattened `[frames * freq_bins]`
    /// spectrum per input chunk.
    ///
    /// # Errors
    ///
    /// See [`Self::stft_stream_into`].
    pub fn stft_stream(&self, signals: &[&[S]]) -> Result<Vec<Vec<Complex<S>>>, MetalFftError> {
        let mut outs: Vec<Vec<Complex<S>>> = Vec::with_capacity(signals.len());

        for &sig in signals {
            if sig.is_empty() {
                return Err(FftError::ZeroLength.into());
            }

            let num_frames = self.frame_count(sig.len());
            if num_frames == 0 {
                return Err(FftError::InvalidParameter {
                    message: "STFT signal_len is too short to produce any frame".into(),
                }
                .into());
            }

            let expected = num_frames
                .checked_mul(self.freq_bins())
                .ok_or(FftError::SizeOverflow)?;
            outs.push(vec![Complex::new(S::ZERO, S::ZERO); expected]);
        }

        let mut slices: Vec<&mut [Complex<S>]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
        self.stft_stream_into(signals, &mut slices)?;

        Ok(outs)
    }
}

/// Apple Silicon Metal GPU batched Welch Power Spectral Density (`PSD`) plan.
///
/// Performs GPU segment framing (with optional constant mean removal), window multiplication,
/// zero-padded real FFT, and per-bin power accumulation across all segments and batch channels
/// inside a single `MTLCommandBuffer`. Matches `furrier_spectral::WelchPlan` scaling for
/// both density (`V^2/Hz`) and power (`V^2`), one-sided and two-sided spectra.
///
/// ```rust
/// use furrier_metal::{MetalContext, MetalWelchPlan};
///
/// if MetalContext::global().is_some() {
///     let win = vec![1.0_f64; 128];
///     let welch = MetalWelchPlan::<f64>::new(&win, 64, 128, false, true).unwrap();
///     let sig: Vec<f64> = (0..512)
///         .map(|i| (core::f64::consts::TAU * 16.0 * (i as f64) / 128.0).cos())
///         .collect();
///     let psd = welch.psd(&sig, 128.0, false).unwrap();
///     assert!((psd[16] - 0.5).abs() < 1e-10);
/// }
/// ```
pub struct MetalWelchPlan<S: MetalScalar> {
    seg_len: usize,
    overlap: usize,
    nfft: usize,
    detrend_mean: bool,
    one_sided: bool,
    win_sum: f64,
    win_power_sum: f64,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    rfft: MetalRfftPlan<S>,
    window_buf: SharedMetalBuffer,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalWelchPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalWelchPlan")
            .field("scalar", &S::LABEL)
            .field("seg_len", &self.seg_len)
            .field("overlap", &self.overlap)
            .field("nfft", &self.nfft)
            .field("detrend_mean", &self.detrend_mean)
            .field("one_sided", &self.one_sided)
            .finish()
    }
}

impl<S: MetalScalar> MetalWelchPlan<S> {
    /// Construct a GPU Welch PSD plan with `window`, `overlap < window.len()`,
    /// `nfft >= window.len()`, optional constant-mean detrending (`detrend_mean`),
    /// and one-sided (`nfft / 2 + 1` bins) or two-sided (`nfft` bins) output.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `window` is empty, `overlap >= window.len()`,
    /// `nfft < window.len()`, any window coefficient is non-finite, window energy is non-positive,
    /// or internal size calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `window.len()`, `nfft`, or an internal FFT length exceeds `u32::MAX`, or
    /// [`MetalFftError::Metal`] if the Metal device, compute pipelines, or window buffer are
    /// unavailable or fail to initialize.
    pub fn new(
        window: &[S],
        overlap: usize,
        nfft: usize,
        detrend_mean: bool,
        one_sided: bool,
    ) -> Result<Self, MetalFftError> {
        let seg_len = window.len();
        if seg_len == 0 {
            return Err(FftError::ZeroLength.into());
        }

        if overlap >= seg_len {
            return Err(FftError::InvalidParameter {
                message: "Welch overlap must be strictly less than window.len()".into(),
            }
            .into());
        }

        if nfft < seg_len {
            return Err(FftError::InvalidParameter {
                message: "Welch nfft must be >= window.len()".into(),
            }
            .into());
        }

        let mut win_sum = 0.0_f64;
        let mut win_power_sum = 0.0_f64;
        for &w in window {
            let v = w.to_f64();
            if !v.is_finite() {
                return Err(FftError::InvalidParameter {
                    message: "Welch window coefficients must be finite".into(),
                }
                .into());
            }
            win_sum += v;
            win_power_sum += v * v;
        }

        if win_power_sum <= 0.0 {
            return Err(FftError::InvalidParameter {
                message: "Welch window energy must be positive".into(),
            }
            .into());
        }

        let _ = to_u32(seg_len)?;
        let _ = to_u32(nfft)?;

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_extra(kernels)?;
        let rfft = MetalRfftPlan::<S>::new(nfft)?;
        let window_buf = S::alloc_real_table(ctx, window)?;

        Ok(Self {
            seg_len,
            overlap,
            nfft,
            detrend_mean,
            one_sided,
            win_sum,
            win_power_sum,
            ctx,
            kernels,
            rfft,
            window_buf,
            _scalar: PhantomData,
        })
    }

    /// Segment length in samples.
    #[must_use]
    #[inline]
    pub fn segment_len(&self) -> usize {
        self.seg_len
    }

    /// Overlap between adjacent segments in samples.
    #[must_use]
    #[inline]
    pub fn overlap(&self) -> usize {
        self.overlap
    }

    /// Zero-padded FFT length per segment.
    #[must_use]
    #[inline]
    pub fn nfft(&self) -> usize {
        self.nfft
    }

    /// Output spectral bin count (`nfft / 2 + 1` for one-sided, `nfft` for two-sided).
    #[must_use]
    #[inline]
    pub fn bins(&self) -> usize {
        if self.one_sided {
            self.rfft.spectrum_len()
        } else {
            self.nfft
        }
    }

    /// Whether per-segment mean removal is enabled.
    #[must_use]
    #[inline]
    pub fn detrend_mean(&self) -> bool {
        self.detrend_mean
    }

    /// Whether output spectra are one-sided (`true`) or two-sided (`false`).
    #[must_use]
    #[inline]
    pub fn one_sided(&self) -> bool {
        self.one_sided
    }

    /// Sum of window coefficients `sum(w_i)`.
    #[must_use]
    #[inline]
    pub fn window_sum(&self) -> f64 {
        self.win_sum
    }

    /// Sum of squared window coefficients `sum(w_i^2)`.
    #[must_use]
    #[inline]
    pub fn window_power_sum(&self) -> f64 {
        self.win_power_sum
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    /// Number of overlapping Welch segments extracted from a signal of length `signal_len`.
    #[must_use]
    pub fn segment_count(&self, signal_len: usize) -> usize {
        if signal_len < self.seg_len {
            0
        } else {
            let step = self.seg_len - self.overlap;
            (signal_len - self.overlap) / step
        }
    }

    fn checked_scratch_bytes(
        &self,
        signal_len: usize,
        batch: usize,
    ) -> Result<usize, MetalFftError> {
        let num_segs = self.segment_count(signal_len);
        if batch == 0 || num_segs == 0 {
            return Ok(0);
        }

        let total_segs = batch.checked_mul(num_segs).ok_or(FftError::SizeOverflow)?;
        let frame_raw = total_segs
            .checked_mul(self.nfft)
            .and_then(|v| v.checked_mul(S::REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let frame_bytes =
            checked_align_up(frame_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let spec_raw = total_segs
            .checked_mul(self.rfft.spectrum_len())
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes =
            checked_align_up(spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let rfft_sb = self.rfft.checked_scratch_bytes(total_segs)?;

        frame_bytes
            .checked_add(spec_bytes)
            .and_then(|v| v.checked_add(rfft_sb))
            .ok_or(FftError::SizeOverflow.into())
    }

    /// Required scratch buffer size in bytes for [`Self::psd_shared`].
    #[must_use]
    pub fn scratch_bytes(&self, signal_len: usize, batch: usize) -> usize {
        self.checked_scratch_bytes(signal_len, batch)
            .unwrap_or(usize::MAX)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_welch<'b>(
        &'b self,
        signal: GraphBuffer<'b>,
        output: GraphBuffer<'b>,
        scratch: GraphBuffer<'b>,
        signal_len: usize,
        batch: usize,
        sample_rate_hz: f64,
        density: bool,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err(FftError::InvalidParameter {
                message: "sample_rate_hz must be finite and positive".into(),
            }
            .into());
        }

        let num_segs = self.segment_count(signal_len);
        if batch == 0 || num_segs == 0 {
            return Ok(());
        }

        let total_segs = batch.checked_mul(num_segs).ok_or(FftError::SizeOverflow)?;
        let spec_len = self.rfft.spectrum_len();
        let out_bins = self.bins();
        let total_out = batch.checked_mul(out_bins).ok_or(FftError::SizeOverflow)?;

        let _ = to_u32(total_segs)?;
        let _ = to_u32(total_out)?;
        let _ = to_u32(
            batch
                .checked_mul(signal_len)
                .ok_or(FftError::SizeOverflow)?,
        )?;
        let _ = to_u32(
            total_segs
                .checked_mul(self.nfft)
                .ok_or(FftError::SizeOverflow)?,
        )?;
        let _ = to_u32(
            total_segs
                .checked_mul(spec_len)
                .ok_or(FftError::SizeOverflow)?,
        )?;

        let frame_raw = total_segs
            .checked_mul(self.nfft)
            .and_then(|v| v.checked_mul(S::REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let frame_bytes =
            checked_align_up(frame_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let spec_raw = total_segs
            .checked_mul(spec_len)
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes =
            checked_align_up(spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let spec_off = frame_bytes;
        let inner_off = frame_bytes
            .checked_add(spec_bytes)
            .ok_or(FftError::SizeOverflow)?;
        let rfft_sb = self.rfft.checked_scratch_bytes(total_segs)?;
        let inner_buf = (rfft_sb > 0).then_some(scratch);

        let inv_win = S::scale_from_f64(1.0 / (self.seg_len as f64));
        let frame_params = StftFrameParams {
            signal_len: to_u32(signal_len)?,
            win_len: to_u32(self.seg_len)?,
            hop_len: to_u32(self.seg_len - self.overlap)?,
            nfft: to_u32(self.nfft)?,
            pad_or_detrend: u32::from(self.detrend_mean),
            num_frames: to_u32(num_segs)?,
            batch: to_u32(batch)?,
            _pad0: 0,
            inv_win_hi: inv_win[0],
            inv_win_lo: inv_win[1],
            _pad1: 0,
            _pad2: 0,
        };

        rec.push_threadgroups(
            S::pipe_welch_frame_window(self.kernels),
            &[
                PassBufferBinding::new(0, signal),
                PassBufferBinding::new(1, &self.window_buf),
                PassBufferBinding::with_offset(2, scratch, 0),
            ],
            3,
            ParamBox::StftFrame(frame_params),
            None,
            MtlSize::new_1d(total_segs),
            MtlSize::new_1d(256),
        );

        self.rfft.encode_forward_at(
            scratch, 0, scratch, spec_off, inner_buf, inner_off, total_segs, rec,
        )?;

        let norm = if density {
            sample_rate_hz * self.win_power_sum
        } else {
            self.win_sum * self.win_sum
        };
        if norm <= 0.0 || !norm.is_finite() {
            return Err(FftError::InvalidParameter {
                message: "Welch normalization factor must be positive and finite".into(),
            }
            .into());
        }

        let inv_scale = S::scale_from_f64(1.0 / (norm * (num_segs as f64)));
        let mut flags = 0u32;
        if self.one_sided {
            flags |= 1;
        }
        if self.nfft.is_multiple_of(2) {
            flags |= 2;
        }

        let accum_params = WelchAccumParams {
            nfft: to_u32(self.nfft)?,
            spec_len: to_u32(spec_len)?,
            out_bins: to_u32(out_bins)?,
            num_segments: to_u32(num_segs)?,
            batch: to_u32(batch)?,
            flags,
            inv_scale_hi: inv_scale[0],
            inv_scale_lo: inv_scale[1],
        };

        rec.push_1d(
            S::pipe_welch_power_accum(self.kernels),
            &[
                PassBufferBinding::with_offset(0, scratch, spec_off),
                PassBufferBinding::new(1, output),
            ],
            2,
            ParamBox::WelchAccum(accum_params),
            total_out,
        );

        Ok(())
    }

    /// Record a batched GPU Welch PSD computation into `graph` for deferred
    /// single-command-buffer execution.
    ///
    /// When `density` is `true`, computes spectral density (`V^2/Hz`); when `false`, computes
    /// power spectrum (`V^2`). `scratch` must be distinct from `signal` and `output`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `batch > 0` and `signal_len < segment_len`,
    /// `sample_rate_hz` is non-finite or non-positive, the normalization factor is invalid, or
    /// size calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if batch, segment, or
    /// sample counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers are too small,
    /// `scratch` aliases `signal` or `output`, a buffer belongs to a different graph, or required
    /// scratch is missing.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_psd_shared<'b>(
        &'b self,
        signal: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        signal_len: usize,
        batch: usize,
        sample_rate_hz: S,
        density: bool,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        let num_segs = self.segment_count(signal_len);
        if batch == 0 {
            return Ok(());
        }

        if num_segs == 0 {
            return Err(FftError::InvalidParameter {
                message: "Welch signal_len must be >= segment_len".into(),
            }
            .into());
        }

        let sig_buf = signal.into();
        let out_buf = output.into();

        let in_bytes = batch
            .checked_mul(signal_len)
            .and_then(|v| v.checked_mul(S::REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = batch
            .checked_mul(self.bins())
            .and_then(|v| v.checked_mul(S::REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(signal_len, batch)?;

        if sig_buf.logical_bytes() < in_bytes || out_buf.logical_bytes() < out_bytes {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalWelchPlan IO".into(),
            }
            .into());
        }

        let scratch_buf = graph
            .resolve_scratch(
                scratch.into(),
                need_scratch,
                &[sig_buf, out_buf],
                "MetalWelchPlan",
            )?
            .expect("MetalWelchPlan requires scratch for non-empty Welch");

        self.encode_welch(
            sig_buf,
            out_buf,
            scratch_buf,
            signal_len,
            batch,
            sample_rate_hz.to_f64(),
            density,
            graph.recorder_mut(),
        )
    }

    /// Execute batched GPU Welch PSD directly on caller-owned Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// When `density` is `true`, computes spectral density (`V^2/Hz`); when `false`, computes
    /// power spectrum (`V^2`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `batch > 0` and `signal_len < segment_len`,
    /// `sample_rate_hz` is non-finite or non-positive, the normalization factor is invalid, or
    /// size calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if batch, segment, or
    /// sample counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers are too small or
    /// Metal command-buffer execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn psd_shared(
        &self,
        signal: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        signal_len: usize,
        batch: usize,
        sample_rate_hz: S,
        density: bool,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_psd_shared(
            signal,
            output,
            scratch,
            signal_len,
            batch,
            sample_rate_hz,
            density,
            &mut graph,
        )?;

        // SAFETY: Buffers are verified large enough and exclusively borrowed for `output`/`scratch`.
        unsafe { graph.execute() }
    }

    /// Execute batched GPU Welch PSD across `batch` contiguous length-`signal_len` real signals
    /// reusing pooled GPU buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `signal_len == 0`, `signals.len()` is not a multiple of
    /// `signal_len`, `batch > 0` and `signal_len < segment_len`, `output.len()` does not match
    /// `batch * bins()`, `sample_rate_hz` is non-finite or non-positive, the normalization factor
    /// is invalid, or size calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if batch,
    /// segment, or sample counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer
    /// allocation or execution fails.
    pub fn psd_batch_with(
        &self,
        signals: &[S],
        output: &mut [S],
        signal_len: usize,
        sample_rate_hz: S,
        density: bool,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if signal_len == 0 {
            return Err(FftError::ZeroLength.into());
        }

        if !signals.len().is_multiple_of(signal_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: signal_len,
                actual: signals.len(),
            }
            .into());
        }

        let batch = signals.len() / signal_len;
        let num_segs = self.segment_count(signal_len);
        if batch > 0 && num_segs == 0 {
            return Err(FftError::InvalidParameter {
                message: "Welch signal_len must be >= segment_len".into(),
            }
            .into());
        }

        let expected_out = batch
            .checked_mul(self.bins())
            .ok_or(FftError::SizeOverflow)?;
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let in_bytes = signals
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(signal_len, batch)?;

        let (in_buf, out_buf, scratch_opt) =
            workspace.acquire_io_and_scratch(in_bytes, out_bytes, sb)?;
        let scratch = scratch_opt.expect("checked_scratch_bytes > 0 for non-empty Welch");

        S::upload_real(signals, in_buf);

        let mut rec = PassRecorder::new();
        self.encode_welch(
            GraphBuffer::External(in_buf),
            GraphBuffer::External(out_buf),
            GraphBuffer::External(scratch),
            signal_len,
            batch,
            sample_rate_hz.to_f64(),
            density,
            &mut rec,
        )?;

        // SAFETY: All buffers are exclusively owned by `workspace` and bounds-checked above.
        unsafe { rec.execute(self.ctx)? };

        S::download_real(out_buf, output);
        Ok(())
    }

    /// Execute single-channel GPU Welch PSD reusing pooled GPU buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `signal` is empty or shorter than `segment_len`,
    /// `output.len() != bins()`, `sample_rate_hz` is non-finite or non-positive, the
    /// normalization factor is invalid, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if segment or sample counts exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn psd_with(
        &self,
        signal: &[S],
        output: &mut [S],
        sample_rate_hz: S,
        density: bool,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.psd_batch_with(
            signal,
            output,
            signal.len(),
            sample_rate_hz,
            density,
            workspace,
        )
    }

    /// Convenience allocating single-channel GPU Welch PSD returning `[bins()]`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `signal` is empty or shorter than `segment_len`,
    /// `sample_rate_hz` is non-finite or non-positive, the normalization factor is invalid, or
    /// size calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if segment or sample counts
    /// exceed `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn psd(
        &self,
        signal: &[S],
        sample_rate_hz: S,
        density: bool,
    ) -> Result<Vec<S>, MetalFftError> {
        let mut out = vec![S::ZERO; self.bins()];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.psd_with(signal, &mut out, sample_rate_hz, density, &mut ws)?;
        Ok(out)
    }
}
