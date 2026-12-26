//! AMD HIP GPU overlap-add real FIR convolver ([`HipConvolver`]) with VRAM-cached
//! kernel spectrum and pinned-host [`cauldrun_hip::HipFlight`] pipelining.
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;

use broomstick_complex::Complex64;
use cauldrun_hip::{HipBuffer, HipContext, HipError};
use furrier_core::{FftError, RfftPlan, next_fast_len};
use furrier_spectral::{ConvolveMode, SpectralError};

use crate::HipFftError;
use crate::kernels::{PointwiseMulParams, launch_1d};
use crate::plan1d::to_u32;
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
/// Long signals are automatically partitioned into batched overlap-add chunks pipelined
/// over a single [`cauldrun_hip::HipFlight`] per chunk.
pub struct HipConvolver<S: HipScalar> {
    kernel_len: usize,
    block_len: usize,
    fft_len: usize,
    rfft: HipRfftPlan<S>,
    kernel_spec: HipBuffer,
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

        // Precompute the FIR kernel spectrum in f64 on CPU for maximal reference precision.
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

        out.fill(S::ZERO);
        let prec = self.rfft.gpu_precision();
        let kernels = self.rfft.kernels();
        let spec_len = self.rfft.spectrum_len();
        let total_blocks = n.div_ceil(self.block_len);
        let max_chunk = total_blocks.min(MAX_BLOCKS_PER_FLIGHT);
        let mut host_blocks = vec![S::ZERO; max_chunk * self.fft_len];
        let mut host_out = vec![S::ZERO; max_chunk * self.fft_len];
        let inv_fft_len = 1.0 / (self.fft_len as f64);

        let mut block_start = 0usize;
        while block_start < total_blocks {
            let chunk = (total_blocks - block_start).min(max_chunk);
            let time_elems = chunk
                .checked_mul(self.fft_len)
                .ok_or(FftError::SizeOverflow)?;
            let spec_elems = chunk.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;

            let time_slice = &mut host_blocks[..time_elems];
            time_slice.fill(S::ZERO);
            for c in 0..chunk {
                let sig_off = (block_start + c) * self.block_len;
                let copy_len = self.block_len.min(n - sig_off);
                let dst_off = c * self.fft_len;
                time_slice[dst_off..dst_off + copy_len]
                    .copy_from_slice(&signal[sig_off..sig_off + copy_len]);
            }

            let time_bytes = time_elems
                .checked_mul(prec.real_bytes())
                .ok_or(FftError::SizeOverflow)?;
            let spec_bytes = spec_elems
                .checked_mul(prec.complex_bytes())
                .ok_or(FftError::SizeOverflow)?;
            let scratch_bytes = self.rfft.checked_scratch_bytes(chunk)?;

            let (flight, pin_in, pin_out, dev_time, dev_spec, scratch) = ws.acquire_io(
                time_bytes,
                time_bytes,
                time_bytes,
                spec_bytes,
                scratch_bytes,
            )?;
            S::pack_real_pinned(prec, time_slice, pin_in);

            let mul_params = PointwiseMulParams {
                spec_len: to_u32(spec_len)?,
                batch: to_u32(chunk)?,
            };

            flight.record_start()?;
            // SAFETY: Disjoint pooled buffers remain alive until `flight.synchronize()`.
            unsafe {
                flight.upload_async(pin_in, dev_time, time_bytes)?;
                self.rfft.encode_forward(
                    flight,
                    dev_time,
                    0,
                    dev_spec,
                    0,
                    scratch.as_deref(),
                    0,
                    chunk,
                )?;
                launch_1d(
                    flight,
                    &kernels.convolve_pointwise_mul,
                    &[(dev_spec, 0), (&self.kernel_spec, 0)],
                    &mul_params,
                    spec_elems,
                )?;
                self.rfft.encode_inverse_scaled(
                    flight,
                    dev_spec,
                    0,
                    dev_time,
                    0,
                    scratch.as_deref(),
                    0,
                    chunk,
                    inv_fft_len,
                )?;
                flight.download_async(dev_time, pin_out, time_bytes)?;
            }
            flight.record_end()?;
            flight.synchronize()?;
            let elapsed = flight.elapsed_ms().ok();
            let out_slice = &mut host_out[..time_elems];
            S::unpack_real_pinned(prec, pin_out, out_slice);
            ws.set_last_gpu_ms(elapsed);

            for c in 0..chunk {
                let sig_off = (block_start + c) * self.block_len;
                let len = self.block_len.min(n - sig_off);
                let write_len = (len + m - 1).min(full_len - sig_off);
                let src = &out_slice[c * self.fft_len..c * self.fft_len + write_len];
                for (dst, &val) in out[sig_off..sig_off + write_len].iter_mut().zip(src.iter()) {
                    *dst += val;
                }
            }

            block_start += chunk;
        }
        Ok(())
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

    /// Convolve `signal` with the cached kernel under `mode` (allocating a temporary workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn convolve(&self, signal: &[S], mode: ConvolveMode) -> Result<Vec<S>, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.convolve_with(signal, mode, &mut ws)
    }
}
