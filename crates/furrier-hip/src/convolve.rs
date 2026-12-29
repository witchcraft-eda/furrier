//! AMD HIP GPU overlap-add real FIR convolver ([`HipConvolver`]) with VRAM-cached kernel
//! spectrum, GPU block framing & overlap-add accumulation, VRAM-resident [`HipCapturedPlan`]
//! (`HipGraphExec`) replay, and 3-stream [`cauldrun_hip::HipTripleBufferedPipeline`] streaming.
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;

use broomstick_complex::Complex64;
use cauldrun_hip::{HipBuffer, HipContext, HipError, HipFlight, HipPipelineTelemetry};
use furrier_core::{FftError, RfftPlan, next_fast_len};
use furrier_spectral::{ConvolveMode, SpectralError};

use crate::HipFftError;
use crate::graph::{
    DispatchTarget, GraphCacheKey, HipCapturedPlan, HipFftGraph, HipGraphBuffer, HipGraphScratch,
    PlanGraphCache,
};
use crate::kernels::{ConvolveBlocksParams, PointwiseMulParams};
use crate::plan1d::{SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use crate::rfft::HipRfftPlan;
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

/// Maximum blocks launched per single HIP flight to stay well below Windows TDR limits.
const MAX_BLOCKS_PER_FLIGHT: usize = 512;

#[inline]
fn mode_range(na: usize, nb: usize, mode: ConvolveMode) -> (usize, usize) {
    let full = na + nb - 1;
    match mode {
        ConvolveMode::Full => (0, full),
        ConvolveMode::Same => {
            let start = (nb - 1) / 2;
            (start, start + na)
        }
        ConvolveMode::Valid => {
            let min_len = na.min(nb);
            let max_len = na.max(nb);
            let start = min_len - 1;
            let len = max_len - min_len + 1;
            (start, start + len)
        }
    }
}

/// Reusable AMD HIP GPU overlap-add FIR convolver matching [`furrier_spectral::FftConvolver`].
///
/// Pre-transforms the FIR kernel once and caches its Hermitian spectrum in GPU VRAM.
/// Supports GPU framing + RFFT + spectral multiply + IRFFT + GPU overlap-add in a single
/// [`HipFlight`] / [`HipCapturedPlan`], as well as 3-stream triple-buffered streaming via
/// [`Self::convolve_streaming`].
pub struct HipConvolver<S: HipScalar> {
    kernel_len: usize,
    block_len: usize,
    fft_len: usize,
    rfft: HipRfftPlan<S>,
    kernel_spec: HipBuffer,
    graph_cache: PlanGraphCache,
}

impl<S: HipScalar> fmt::Debug for HipConvolver<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipConvolver")
            .field("scalar", &S::LABEL)
            .field("kernel_len", &self.kernel_len)
            .field("block_len", &self.block_len)
            .field("fft_len", &self.fft_len)
            .finish()
    }
}

impl<S: HipScalar> HipConvolver<S> {
    /// Construct a GPU overlap-add convolver for real FIR `kernel` using [`HipFftPrecision::Auto`].
    ///
    /// Pass `block_len = None` to automatically choose a balanced 7-smooth block size.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] if `kernel` is empty or `block_len == Some(0)`, or
    /// [`HipFftError::Hip`] if no HIP GPU is available.
    pub fn new(kernel: &[S], block_len: Option<usize>) -> Result<Self, HipFftError> {
        Self::with_precision(kernel, block_len, HipFftPrecision::Auto)
    }

    /// Construct a GPU overlap-add convolver with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`], [`HipFftError::Fft`], or [`HipFftError::Hip`].
    pub fn with_precision(
        kernel: &[S],
        block_len: Option<usize>,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, kernel, block_len, precision)
    }

    /// Construct a GPU overlap-add convolver bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`], [`HipFftError::Fft`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        kernel: &[S],
        block_len: Option<usize>,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if kernel.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "HipConvolver kernel must be non-empty".into(),
            }
            .into());
        }
        let m = kernel.len();
        let step = match block_len {
            Some(0) => {
                return Err(SpectralError::InvalidParameter {
                    message: "overlap-add block_len must be at least 1".into(),
                }
                .into());
            }
            Some(b) => b,
            None => {
                let target_fft = (4 * m).clamp(256, 8192).max(m.saturating_mul(2));
                let fast = next_fast_len(target_fft);
                if fast < target_fft || fast == usize::MAX {
                    return Err(FftError::SizeOverflow.into());
                }
                fast.saturating_sub(m - 1).max(1)
            }
        };

        let min_fft = step
            .checked_add(m)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;
        let fft_len = next_fast_len(min_fft);
        if fft_len < min_fft || fft_len == usize::MAX {
            return Err(FftError::SizeOverflow.into());
        }

        let rfft = HipRfftPlan::<S>::with_context_and_precision(ctx, fft_len, precision)?;
        let prec = rfft.gpu_precision();

        let cpu_rfft = RfftPlan::<f64>::new(fft_len)?;
        let mut padded = vec![0.0_f64; fft_len];
        for (dst, &v) in padded.iter_mut().zip(kernel.iter()) {
            *dst = v.to_f64();
        }
        let mut spec_c64 = vec![Complex64::new(0.0, 0.0); cpu_rfft.spectrum_len()];
        let mut mem = furrier_core::MemBuffer::new(cpu_rfft.forward_scratch_req());
        cpu_rfft.forward_with_stack(
            &padded,
            &mut spec_c64,
            furrier_core::MemStack::new(&mut mem),
        )?;
        let spec_pairs: Vec<(f64, f64)> = spec_c64.iter().map(|z| (z.re, z.im)).collect();
        let kernel_spec = S::upload_complex_table(ctx, prec, &spec_pairs)?;

        Ok(Self {
            kernel_len: m,
            block_len: step,
            fft_len,
            rfft,
            kernel_spec,
            graph_cache: PlanGraphCache::new(),
        })
    }

    /// Length of the pre-transformed FIR kernel.
    #[must_use]
    #[inline]
    pub fn kernel_len(&self) -> usize {
        self.kernel_len
    }

    /// Processing block length per overlap-add step.
    #[must_use]
    #[inline]
    pub fn block_len(&self) -> usize {
        self.block_len
    }

    /// Underlying real FFT length.
    #[must_use]
    #[inline]
    pub fn fft_len(&self) -> usize {
        self.fft_len
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.rfft.context()
    }

    fn checked_device_scratch_layout(
        &self,
        signal_len: usize,
    ) -> Result<(usize, usize, usize, usize), HipFftError> {
        let num_blocks = signal_len.div_ceil(self.block_len);
        let prec = self.rfft.gpu_precision();
        let spec_len = self.rfft.spectrum_len();
        let blocks_bytes = num_blocks
            .checked_mul(self.fft_len)
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let blocks_span =
            checked_align_up(blocks_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let spec_bytes = num_blocks
            .checked_mul(spec_len)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let spec_span =
            checked_align_up(spec_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let rfft_scratch = self.rfft.checked_scratch_bytes(num_blocks)?;
        let total = blocks_span
            .checked_add(spec_span)
            .and_then(|v| v.checked_add(rfft_scratch))
            .ok_or(FftError::SizeOverflow)?;
        Ok((blocks_span, spec_span, rfft_scratch, total))
    }

    /// Required VRAM scratch buffer size in bytes for [`Self::convolve_full_device`] and
    /// [`Self::capture_convolve_graph`] on a signal of length `signal_len`.
    #[must_use]
    pub fn device_scratch_bytes(&self, signal_len: usize) -> usize {
        if signal_len == 0 {
            return 0;
        }
        self.checked_device_scratch_layout(signal_len)
            .map_or(usize::MAX, |(_, _, _, total)| total)
    }

    unsafe fn encode_full_device_target(
        &self,
        target: &mut DispatchTarget<'_>,
        io: [(&HipBuffer, usize); 3],
        signal_len: usize,
    ) -> Result<(), HipFftError> {
        let [
            (dev_signal, sig_offset),
            (dev_out, out_offset),
            (scratch, scratch_offset),
        ] = io;
        let full_len = signal_len
            .checked_add(self.kernel_len)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;
        let num_blocks = signal_len.div_ceil(self.block_len);
        let (blocks_span, spec_span, rfft_scratch, _) =
            self.checked_device_scratch_layout(signal_len)?;

        let blocks_off = scratch_offset;
        let spec_off = blocks_off
            .checked_add(blocks_span)
            .ok_or(FftError::SizeOverflow)?;
        let inner_off = spec_off
            .checked_add(spec_span)
            .ok_or(FftError::SizeOverflow)?;
        let inner_scr = (rfft_scratch > 0).then_some(scratch);

        let kernels = self.rfft.kernels();
        let spec_len = self.rfft.spectrum_len();
        let total_block_elems = num_blocks
            .checked_mul(self.fft_len)
            .ok_or(FftError::SizeOverflow)?;
        let total_spec_elems = num_blocks
            .checked_mul(spec_len)
            .ok_or(FftError::SizeOverflow)?;
        let inv_fft_len = 1.0 / (self.fft_len as f64);

        let blk_params = ConvolveBlocksParams {
            sig_len: to_u32(signal_len)?,
            full_len: to_u32(full_len)?,
            block_len: to_u32(self.block_len)?,
            fft_len: to_u32(self.fft_len)?,
            num_blocks: to_u32(num_blocks)?,
            _pad: 0,
        };
        let mul_params = PointwiseMulParams {
            spec_len: to_u32(spec_len)?,
            batch: to_u32(num_blocks)?,
        };

        // SAFETY: All scratch sub-ranges (`blocks_off`, `spec_off`, `inner_off`) are disjoint and
        // sized per `checked_device_scratch_layout`.
        unsafe {
            target.launch_1d(
                &kernels.convolve_pad_blocks,
                &[(dev_signal, sig_offset), (scratch, blocks_off)],
                &blk_params,
                total_block_elems,
            )?;
            self.rfft.encode_forward_target(
                target, scratch, blocks_off, scratch, spec_off, inner_scr, inner_off, num_blocks,
            )?;
            target.launch_1d(
                &kernels.convolve_pointwise_mul,
                &[(scratch, spec_off), (&self.kernel_spec, 0)],
                &mul_params,
                total_spec_elems,
            )?;
            self.rfft.encode_inverse_scaled_target(
                target,
                scratch,
                spec_off,
                scratch,
                blocks_off,
                inner_scr,
                inner_off,
                num_blocks,
                inv_fft_len,
            )?;
            target.launch_1d(
                &kernels.convolve_overlap_add,
                &[(scratch, blocks_off), (dev_out, out_offset)],
                &blk_params,
                full_len,
            )?;
        }
        Ok(())
    }

    fn validate_device_io(
        &self,
        dev_signal: &HipBuffer,
        signal_len: usize,
        dev_out: &HipBuffer,
        scratch: &HipBuffer,
        op: &str,
    ) -> Result<(), HipFftError> {
        if signal_len == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "HipConvolver input signal must be non-empty".into(),
            }
            .into());
        }
        let prec = self.rfft.gpu_precision();
        let full_len = signal_len
            .checked_add(self.kernel_len)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;
        let need_in = signal_len
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let need_out = full_len
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let (_, _, _, need_scr) = self.checked_device_scratch_layout(signal_len)?;

        if dev_signal.logical_bytes() < need_in {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipConvolver::{op} input buffer too small ({} < {need_in})",
                    dev_signal.logical_bytes()
                ),
            }
            .into());
        }
        if dev_out.logical_bytes() < need_out {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipConvolver::{op} output buffer too small ({} < {need_out})",
                    dev_out.logical_bytes()
                ),
            }
            .into());
        }
        if scratch.logical_bytes() < need_scr {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipConvolver::{op} scratch buffer too small ({} < {need_scr})",
                    scratch.logical_bytes()
                ),
            }
            .into());
        }
        Ok(())
    }

    /// Record full linear overlap-add FIR convolution into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] if `signal_len == 0`, [`HipFftError::Fft`] on overflow,
    /// or [`HipFftError::Hip`] if buffer capacities are insufficient.
    pub fn encode_convolve_device<'b>(
        &'b self,
        signal: impl Into<HipGraphBuffer<'b>>,
        out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        signal_len: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if signal_len == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "HipConvolver input signal must be non-empty".into(),
            }
            .into());
        }

        let sig_buf = signal.into();
        let out_buf = out.into();
        graph.validate_buffer(sig_buf)?;
        graph.validate_buffer(out_buf)?;

        let prec = self.rfft.gpu_precision();
        let full_len = signal_len
            .checked_add(self.kernel_len)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;
        let need_in = signal_len
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let need_out = full_len
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;

        if sig_buf.logical_bytes() < need_in || out_buf.logical_bytes() < need_out {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipConvolver IO".into(),
            }
            .into());
        }

        let (_, _, _, need_scr) = self.checked_device_scratch_layout(signal_len)?;
        let scr_buf = graph
            .resolve_scratch(
                scratch.into(),
                need_scr,
                &[sig_buf, out_buf],
                "HipConvolver",
            )?
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipConvolver requires scratch buffer".into(),
            })?;

        let ops = [sig_buf, out_buf, scr_buf];
        graph.push_step(&ops, move |target, arena, offsets| {
            let sb = sig_buf.resolve(arena, offsets)?;
            let ob = out_buf.resolve(arena, offsets)?;
            let sc = scr_buf.resolve(arena, offsets)?;

            // SAFETY: Graph lifetime `'b` guarantees `self`, external buffers, and arena stay alive.
            unsafe { self.encode_full_device_target(target, [sb, ob, sc], signal_len) }
        });

        Ok(())
    }

    /// Execute full linear overlap-add convolution end-to-end on VRAM-resident buffers (zero
    /// PCIe DMA), automatically caching the multi-kernel DAG in a `HipGraphExec` when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] if `signal_len == 0`, or [`HipFftError::Hip`] if buffers
    /// are too small or execution fails.
    pub fn convolve_full_device(
        &self,
        dev_signal: &HipBuffer,
        signal_len: usize,
        dev_out: &mut HipBuffer,
        scratch: &mut HipBuffer,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        self.validate_device_io(
            dev_signal,
            signal_len,
            dev_out,
            scratch,
            "convolve_full_device",
        )?;
        let key = GraphCacheKey::from_3(
            1,
            signal_len,
            dev_signal.device_addr(),
            dev_out.device_addr(),
            scratch.device_addr(),
            0,
        );
        // SAFETY: Borrowed buffers remain live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_full_device_target(
                        &mut target,
                        [(dev_signal, 0), (dev_out, 0), (scratch, 0)],
                        signal_len,
                    )
                })?
        } {
            return Ok(ms);
        }

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers remain live through `flight.synchronize()`.
        unsafe {
            self.encode_full_device_target(
                &mut target,
                [(dev_signal, 0), (dev_out, 0), (scratch, 0)],
                signal_len,
            )?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Capture full linear overlap-add convolution over persistent VRAM buffers into a replayable
    /// [`HipCapturedPlan`] (`HipGraphExec` with automatic non-graph fallback).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn capture_convolve_graph(
        &self,
        dev_signal: &HipBuffer,
        signal_len: usize,
        dev_out: &HipBuffer,
        scratch: &HipBuffer,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(
            dev_signal,
            signal_len,
            dev_out,
            scratch,
            "capture_convolve_graph",
        )?;
        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_full_device_target(
                    target,
                    [(dev_signal, 0), (dev_out, 0), (scratch, 0)],
                    signal_len,
                )
            }
        })
    }

    /// Convolve `signal` with the cached kernel, writing the full linear convolution of length
    /// `signal.len() + kernel_len() - 1` into `out` using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on empty `signal` or length mismatch, or [`HipFftError::Hip`].
    pub fn convolve_full_into_with(
        &self,
        signal: &[S],
        out: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if signal.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "HipConvolver input signal must be non-empty".into(),
            }
            .into());
        }
        let n = signal.len();
        let m = self.kernel_len;
        let full_len = n
            .checked_add(m)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;
        if out.len() != full_len {
            return Err(SpectralError::LengthMismatch {
                expected: full_len,
                actual: out.len(),
            }
            .into());
        }

        let prec = self.rfft.gpu_precision();
        let total_blocks = n.div_ceil(self.block_len);

        // Fast single-flight GPU pad + RFFT + mul + IRFFT + GPU OLA path (zero CPU scratch Vecs!)
        if total_blocks <= MAX_BLOCKS_PER_FLIGHT {
            let in_bytes = n
                .checked_mul(prec.real_bytes())
                .ok_or(FftError::SizeOverflow)?;
            let out_bytes = full_len
                .checked_mul(prec.real_bytes())
                .ok_or(FftError::SizeOverflow)?;
            let (_, _, _, scr_bytes) = self.checked_device_scratch_layout(n)?;
            let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
                ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scr_bytes)?;
            let scratch = scratch.expect("convolver scratch");
            S::pack_real_pinned(prec, signal, pin_in);

            flight.record_start()?;
            // SAFETY: Pooled buffers remain alive until `flight.synchronize()`.
            unsafe {
                flight.upload_async(pin_in, dev_in, in_bytes)?;
                let mut target = DispatchTarget::Flight(flight);
                self.encode_full_device_target(
                    &mut target,
                    [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                    n,
                )?;
                flight.download_async(dev_out, pin_out, out_bytes)?;
            }
            flight.record_end()?;
            flight.synchronize()?;
            let elapsed = flight.elapsed_ms().ok();
            S::unpack_real_pinned(prec, pin_out, out);
            ws.set_last_gpu_ms(elapsed);
            return Ok(());
        }

        // Partition very long signals into TDR-safe chunks with GPU OLA per chunk.
        out.fill(S::ZERO);
        let max_chunk_samples = MAX_BLOCKS_PER_FLIGHT * self.block_len;
        let mut sig_off = 0usize;
        let mut chunk_out = Vec::new();
        while sig_off < n {
            let cur_n = (n - sig_off).min(max_chunk_samples);
            let cur_full = cur_n + m - 1;
            chunk_out.resize(cur_full, S::ZERO);

            let in_bytes = cur_n * prec.real_bytes();
            let out_bytes = cur_full * prec.real_bytes();
            let (_, _, _, scr_bytes) = self.checked_device_scratch_layout(cur_n)?;
            let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
                ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scr_bytes)?;
            let scratch = scratch.expect("convolver scratch");
            S::pack_real_pinned(prec, &signal[sig_off..sig_off + cur_n], pin_in);

            flight.record_start()?;
            // SAFETY: Pooled buffers remain alive until `flight.synchronize()`.
            unsafe {
                flight.upload_async(pin_in, dev_in, in_bytes)?;
                let mut target = DispatchTarget::Flight(flight);
                self.encode_full_device_target(
                    &mut target,
                    [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                    cur_n,
                )?;
                flight.download_async(dev_out, pin_out, out_bytes)?;
            }
            flight.record_end()?;
            flight.synchronize()?;
            let elapsed = flight.elapsed_ms().ok();
            S::unpack_real_pinned(prec, pin_out, &mut chunk_out);
            ws.set_last_gpu_ms(elapsed);

            for (dst, &val) in out[sig_off..sig_off + cur_full]
                .iter_mut()
                .zip(chunk_out.iter())
            {
                *dst += val;
            }
            sig_off += cur_n;
        }
        Ok(())
    }

    /// Convolve a long signal using a 3-stream triple-buffered pinned-host
    /// [`cauldrun_hip::HipTripleBufferedPipeline`] pooled in `ws`, overlapping chunk H2D upload, GPU
    /// overlap-add convolution, D2H download, and host chunk stitching.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn convolve_streaming_with(
        &self,
        signal: &[S],
        mode: ConvolveMode,
        chunk_blocks: usize,
        ws: &mut HipWorkspace,
    ) -> Result<(Vec<S>, HipPipelineTelemetry), HipFftError> {
        if signal.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "HipConvolver input signal must be non-empty".into(),
            }
            .into());
        }
        let n = signal.len();
        let m = self.kernel_len;
        let full_len = n
            .checked_add(m)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;

        let blk_per_chunk = chunk_blocks.clamp(1, MAX_BLOCKS_PER_FLIGHT);
        let chunk_samples = blk_per_chunk
            .checked_mul(self.block_len)
            .ok_or(FftError::SizeOverflow)?;
        let num_chunks = n.div_ceil(chunk_samples);
        let prec = self.rfft.gpu_precision();
        let rbytes = prec.real_bytes();
        let max_in_samples = n.min(chunk_samples);
        let max_out_samples = max_in_samples + m - 1;
        let max_in_bytes = max_in_samples
            .checked_mul(rbytes)
            .ok_or(FftError::SizeOverflow)?;
        let max_out_bytes = max_out_samples
            .checked_mul(rbytes)
            .ok_or(FftError::SizeOverflow)?;
        let (_, _, _, scr_bytes) = self.checked_device_scratch_layout(max_in_samples)?;

        let (pipe, scratch) = ws.acquire_streaming(max_in_bytes, max_out_bytes, scr_bytes)?;
        let scratch = scratch.expect("convolve streaming scratch");
        let mut full = vec![S::ZERO; full_len];
        let mut tmp_chunk = vec![S::ZERO; max_out_samples];

        let telemetry = pipe.run_batches(
            num_chunks,
            |c_idx, pin_in| {
                let off = c_idx * chunk_samples;
                let cur_n = (n - off).min(chunk_samples);
                S::pack_real_pinned(prec, &signal[off..off + cur_n], pin_in);
                Ok(cur_n * rbytes)
            },
            |c_idx, compute_flight, dev_in, dev_out| {
                let off = c_idx * chunk_samples;
                let cur_n = (n - off).min(chunk_samples);
                let cur_full = cur_n + m - 1;
                // SAFETY: Pipeline owns disjoint `dev_in` and `dev_out`; `scratch` outlives pipeline.
                unsafe {
                    let mut target = DispatchTarget::Flight(compute_flight);
                    self.encode_full_device_target(
                        &mut target,
                        [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                        cur_n,
                    )
                    .map_err(|e| match e {
                        HipFftError::Hip(h) => h,
                        other => HipError::InvalidArgument {
                            message: other.to_string(),
                        },
                    })?;
                }
                Ok(cur_full * rbytes)
            },
            |c_idx, pin_out, out_bytes| {
                let off = c_idx * chunk_samples;
                let cur_full = out_bytes / rbytes;
                let slice = &mut tmp_chunk[..cur_full];
                S::unpack_real_pinned(prec, pin_out, slice);
                for (dst, &val) in full[off..off + cur_full].iter_mut().zip(slice.iter()) {
                    *dst += val;
                }
                Ok(())
            },
        )?;

        let (start, end) = mode_range(n, m, mode);
        let out = if start == 0 && end == full_len {
            full
        } else {
            full[start..end].to_vec()
        };
        Ok((out, telemetry))
    }

    /// Convolve a long signal using a 3-stream triple-buffered pinned-host
    /// [`cauldrun_hip::HipTripleBufferedPipeline`] (convenience wrapper allocating a temporary workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn convolve_streaming(
        &self,
        signal: &[S],
        mode: ConvolveMode,
        chunk_blocks: usize,
    ) -> Result<(Vec<S>, HipPipelineTelemetry), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.convolve_streaming_with(signal, mode, chunk_blocks, &mut ws)
    }

    /// Convolve `signal` with the cached kernel under `mode` using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn convolve_with(
        &self,
        signal: &[S],
        mode: ConvolveMode,
        ws: &mut HipWorkspace,
    ) -> Result<Vec<S>, HipFftError> {
        if signal.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "HipConvolver input signal must be non-empty".into(),
            }
            .into());
        }
        let full_len = signal
            .len()
            .checked_add(self.kernel_len)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;
        let mut full = vec![S::ZERO; full_len];
        self.convolve_full_into_with(signal, &mut full, ws)?;
        let (start, end) = mode_range(signal.len(), self.kernel_len, mode);
        if start == 0 && end == full_len {
            Ok(full)
        } else {
            Ok(full[start..end].to_vec())
        }
    }

    /// Convolve `signal` with the cached kernel under `mode` (allocating an arena-backed workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn convolve(&self, signal: &[S], mode: ConvolveMode) -> Result<Vec<S>, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.convolve_with(signal, mode, &mut ws)
    }
}
