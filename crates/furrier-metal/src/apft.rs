//! Apple Silicon Metal GPU batched Almost-Periodic Fourier Transform (`MetalApftPlan<S>`) for
//! multi-corner / multi-node Harmonic Balance (`HB`) and Quasi-Periodic Steady-State (`QPSS`)
//! simulation in native FP32 (`f32`) and ~48-bit double-single (`f64`).
//!
//! Directly accelerates `furrier_spectral::ApftPlan` matrices on Unified Memory with zero
//! scratch buffers, [`MetalFftGraph`] single-command-buffer composability, and double-buffered
//! [`cauldrun_metal::MetalFlight`] async streaming.

#![deny(unsafe_op_in_unsafe_fn)]

use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};
use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::Complex;
use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use furrier_core::FftError;

use crate::MetalFftError;
use crate::graph::{GraphBuffer, MetalFftGraph, double_buffer_metal_stream};
use crate::msl::{ApftParams, MetalFftKernels};
use crate::plan1d::{ParamBox, PassBufferBinding, PassRecorder, to_u32};
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

/// GPU batched Almost-Periodic Fourier Transform plan (`MetalApftPlan<f32>` for FP32,
/// `MetalApftPlan<f64>` for ~48-bit double-single).
///
/// Maps canonical multi-tone complex spectra `spec[batch, num_tones]` (`spec[0].im == 0`) to
/// real collocation samples `samples[batch, num_samples]` (`freq_to_time`) and back
/// (`time_to_freq`) using pre-conditioned `Γ` and `Γ^+` matrices uploaded directly to Unified
/// Memory.
pub struct MetalApftPlan<S: MetalScalar> {
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    num_tones: usize,
    num_real: usize,
    num_samples: usize,
    inv_mat_buf: SharedMetalBuffer,
    fwd_mat_buf: SharedMetalBuffer,
    _marker: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalApftPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalApftPlan")
            .field("scalar", &S::LABEL)
            .field("num_tones", &self.num_tones)
            .field("num_samples", &self.num_samples)
            .finish()
    }
}

impl<S: MetalScalar> MetalApftPlan<S> {
    /// Upload pre-computed APFT matrices onto the default system Metal GPU.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] (`MetalError::Unavailable`) if no Metal GPU is available;
    /// see [`Self::with_context`] for matrix validation errors.
    pub fn new(
        num_tones: usize,
        num_samples: usize,
        inverse_matrix: &[f64],
        forward_matrix: &[f64],
    ) -> Result<Self, MetalFftError> {
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        Self::with_context(ctx, num_tones, num_samples, inverse_matrix, forward_matrix)
    }

    /// Upload pre-computed APFT synthesis matrix `inverse_matrix` (`num_samples x (2*num_tones - 1)`,
    /// row-major, from `ApftPlan::inverse_matrix()`) and analysis pseudoinverse `forward_matrix`
    /// (`(2*num_tones - 1) x num_samples`, row-major, from `ApftPlan::forward_matrix()`) onto an
    /// explicit [`MetalContext`].
    ///
    /// Pre-absorbs the `sqrt(2)` / `1/sqrt(2)` orthonormal tone basis scalings into the uploaded
    /// matrices so both GPU kernels execute in a single fused pass with zero scratch memory.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `num_tones == 0`, `num_samples < 2 * num_tones - 1`, or
    /// either matrix slice has mismatched length; [`MetalFftError::ExceedsGpuLimit`] if dimensions
    /// overflow `u32`; or [`MetalFftError::Metal`] if GPU allocation or pipeline init fails.
    pub fn with_context(
        ctx: &'static MetalContext,
        num_tones: usize,
        num_samples: usize,
        inverse_matrix: &[f64],
        forward_matrix: &[f64],
    ) -> Result<Self, MetalFftError> {
        if num_tones == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let num_real = num_tones
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;

        if num_samples < num_real {
            return Err(FftError::LengthTooSmall {
                min: num_real,
                actual: num_samples,
            }
            .into());
        }

        let mat_len = num_samples
            .checked_mul(num_real)
            .ok_or(FftError::SizeOverflow)?;

        if inverse_matrix.len() != mat_len {
            return Err(FftError::LengthMismatch {
                expected: mat_len,
                actual: inverse_matrix.len(),
            }
            .into());
        }

        if forward_matrix.len() != mat_len {
            return Err(FftError::LengthMismatch {
                expected: mat_len,
                actual: forward_matrix.len(),
            }
            .into());
        }

        let _ = to_u32(num_tones)?;
        let _ = to_u32(num_real)?;
        let _ = to_u32(num_samples)?;

        // Pre-scale and transpose into coalesced GPU layouts:
        // - `inv_scaled`: column-major `(num_real x num_samples)` with cols `1..num_real` scaled by `sqrt(2)`.
        // - `fwd_scaled`: two `(num_samples x num_tones)` planes (`fwd_re` then `fwd_im`) with `m >= 1` scaled by `1/sqrt(2)`.
        let mut inv_scaled = Vec::with_capacity(mat_len);
        for col in 0..num_real {
            let scale = if col == 0 { 1.0 } else { SQRT_2 };
            for row in 0..num_samples {
                inv_scaled.push(S::from_f64(inverse_matrix[row * num_real + col] * scale));
            }
        }

        let fwd_plane_len = num_samples
            .checked_mul(num_tones)
            .ok_or(FftError::SizeOverflow)?;
        let fwd_total = fwd_plane_len.checked_mul(2).ok_or(FftError::SizeOverflow)?;
        let mut fwd_scaled = vec![S::ZERO; fwd_total];

        for n in 0..num_samples {
            let row_base = n * num_tones;
            fwd_scaled[row_base] = S::from_f64(forward_matrix[n]);

            for m in 1..num_tones {
                let re_val = forward_matrix[(2 * m - 1) * num_samples + n] * FRAC_1_SQRT_2;
                let im_val = forward_matrix[(2 * m) * num_samples + n] * FRAC_1_SQRT_2;
                fwd_scaled[row_base + m] = S::from_f64(re_val);
                fwd_scaled[fwd_plane_len + row_base + m] = S::from_f64(im_val);
            }
        }

        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_extra(kernels)?;
        let inv_mat_buf = S::alloc_real_table(ctx, &inv_scaled)?;
        let fwd_mat_buf = S::alloc_real_table(ctx, &fwd_scaled)?;

        Ok(Self {
            ctx,
            kernels,
            num_tones,
            num_real,
            num_samples,
            inv_mat_buf,
            fwd_mat_buf,
            _marker: PhantomData,
        })
    }

    /// Number of canonical non-negative complex tones `H`.
    #[must_use]
    #[inline]
    pub const fn num_tones(&self) -> usize {
        self.num_tones
    }

    /// Number of selected real time collocation samples `N_s >= 2*H - 1`.
    #[must_use]
    #[inline]
    pub const fn num_samples(&self) -> usize {
        self.num_samples
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub const fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    /// Encode a batched GPU APFT synthesis (`spec_buf` -> `samples_buf`) into `graph`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::ExceedsGpuLimit`] on `u32` overflow, or [`MetalFftError::Metal`]
    /// if either buffer is too small or belongs to a different graph.
    pub fn encode_freq_to_time_shared<'b>(
        &'b self,
        spec_buf: impl Into<GraphBuffer<'b>>,
        samples_buf: impl Into<GraphBuffer<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        let sbuf = spec_buf.into();
        let xbuf = samples_buf.into();
        graph.recorder_mut().validate_buffer(sbuf)?;
        graph.recorder_mut().validate_buffer(xbuf)?;

        if batch == 0 {
            return Ok(());
        }

        let total_spec = batch
            .checked_mul(self.num_tones)
            .ok_or(FftError::SizeOverflow)?;
        let total_samp = batch
            .checked_mul(self.num_samples)
            .ok_or(FftError::SizeOverflow)?;

        let req_spec = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let req_samp = total_samp
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if sbuf.logical_bytes() < req_spec || xbuf.logical_bytes() < req_samp {
            return Err(MetalError::InvalidArgument {
                message: "MetalApftPlan freq_to_time buffer too small".into(),
            }
            .into());
        }

        let _ = to_u32(total_samp)?;
        self.encode_freq_to_time_passes(sbuf, xbuf, batch, graph.recorder_mut())
    }

    /// Encode a batched GPU APFT analysis (`samples_buf` -> `spec_buf`) into `graph`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::ExceedsGpuLimit`] on `u32` overflow, or [`MetalFftError::Metal`]
    /// if either buffer is too small or belongs to a different graph.
    pub fn encode_time_to_freq_shared<'b>(
        &'b self,
        samples_buf: impl Into<GraphBuffer<'b>>,
        spec_buf: impl Into<GraphBuffer<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        let xbuf = samples_buf.into();
        let sbuf = spec_buf.into();
        graph.recorder_mut().validate_buffer(xbuf)?;
        graph.recorder_mut().validate_buffer(sbuf)?;

        if batch == 0 {
            return Ok(());
        }

        let total_spec = batch
            .checked_mul(self.num_tones)
            .ok_or(FftError::SizeOverflow)?;
        let total_samp = batch
            .checked_mul(self.num_samples)
            .ok_or(FftError::SizeOverflow)?;

        let req_spec = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let req_samp = total_samp
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if sbuf.logical_bytes() < req_spec || xbuf.logical_bytes() < req_samp {
            return Err(MetalError::InvalidArgument {
                message: "MetalApftPlan time_to_freq buffer too small".into(),
            }
            .into());
        }

        let _ = to_u32(total_spec)?;
        self.encode_time_to_freq_passes(xbuf, sbuf, batch, graph.recorder_mut())
    }

    fn encode_freq_to_time_passes<'b>(
        &'b self,
        spec_buf: GraphBuffer<'b>,
        samples_buf: GraphBuffer<'b>,
        batch: usize,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        let total_threads = batch
            .checked_mul(self.num_samples)
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_threads)?;

        rec.push_1d(
            S::pipe_apft_freq_to_time(self.kernels),
            &[
                PassBufferBinding::new(0, spec_buf),
                PassBufferBinding::new(1, samples_buf),
                PassBufferBinding::new(2, &self.inv_mat_buf),
            ],
            3,
            ParamBox::Apft(ApftParams {
                num_tones: to_u32(self.num_tones)?,
                num_real: to_u32(self.num_real)?,
                num_samples: to_u32(self.num_samples)?,
                batch: to_u32(batch)?,
            }),
            total_threads,
        );

        Ok(())
    }

    fn encode_time_to_freq_passes<'b>(
        &'b self,
        samples_buf: GraphBuffer<'b>,
        spec_buf: GraphBuffer<'b>,
        batch: usize,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        let total_threads = batch
            .checked_mul(self.num_tones)
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_threads)?;

        rec.push_1d(
            S::pipe_apft_time_to_freq(self.kernels),
            &[
                PassBufferBinding::new(0, samples_buf),
                PassBufferBinding::new(1, spec_buf),
                PassBufferBinding::new(2, &self.fwd_mat_buf),
            ],
            3,
            ParamBox::Apft(ApftParams {
                num_tones: to_u32(self.num_tones)?,
                num_real: to_u32(self.num_real)?,
                num_samples: to_u32(self.num_samples)?,
                batch: to_u32(batch)?,
            }),
            total_threads,
        );

        Ok(())
    }

    /// Execute batched GPU APFT synthesis (`spec` -> `samples`) directly on caller-owned
    /// Unified-Memory [`SharedMetalBuffer`]s with zero host copies.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::ExceedsGpuLimit`] on `u32` overflow, or [`MetalFftError::Metal`]
    /// if either buffer is undersized or GPU execution fails.
    pub fn freq_to_time_shared(
        &self,
        spec: &SharedMetalBuffer,
        samples: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_freq_to_time_shared(spec, samples, batch, &mut graph)?;

        // SAFETY: `samples` is exclusively borrowed and `spec` is read-only for the synchronized
        // command buffer execution.
        unsafe { graph.execute() }
    }

    /// Execute batched GPU APFT analysis (`samples` -> `spec`) directly on caller-owned
    /// Unified-Memory [`SharedMetalBuffer`]s with zero host copies.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::ExceedsGpuLimit`] on `u32` overflow, or [`MetalFftError::Metal`]
    /// if either buffer is undersized or GPU execution fails.
    pub fn time_to_freq_shared(
        &self,
        samples: &SharedMetalBuffer,
        spec: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_time_to_freq_shared(samples, spec, batch, &mut graph)?;

        // SAFETY: `spec` is exclusively borrowed and `samples` is read-only for the synchronized
        // command buffer execution.
        unsafe { graph.execute() }
    }

    /// Execute batched GPU APFT synthesis (`spectra[batch, num_tones]` ->
    /// `samples[batch, num_samples]`) reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on length mismatch or [`MetalFftError::Metal`] on GPU error.
    pub fn freq_to_time_batch(
        &self,
        spectra: &[Complex<S>],
        samples: &mut [S],
        batch: usize,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let total_spec = batch
            .checked_mul(self.num_tones)
            .ok_or(FftError::SizeOverflow)?;
        let total_samp = batch
            .checked_mul(self.num_samples)
            .ok_or(FftError::SizeOverflow)?;

        if spectra.len() != total_spec {
            return Err(FftError::LengthMismatch {
                expected: total_spec,
                actual: spectra.len(),
            }
            .into());
        }

        if samples.len() != total_samp {
            return Err(FftError::LengthMismatch {
                expected: total_samp,
                actual: samples.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let spec_bytes = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let samp_bytes = total_samp
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        let (spec_buf, samp_buf, _) = ws.acquire_io_and_scratch(spec_bytes, samp_bytes, 0)?;
        S::upload_complex(spectra, spec_buf);

        let mut rec = PassRecorder::new();
        self.encode_freq_to_time_passes(
            GraphBuffer::External(spec_buf),
            GraphBuffer::External(samp_buf),
            batch,
            &mut rec,
        )?;

        // SAFETY: `spec_buf` and `samp_buf` are exclusively owned by `&mut ws`.
        unsafe { rec.execute(self.ctx)? };

        S::download_real(samp_buf, samples);

        Ok(())
    }

    /// Execute batched GPU APFT analysis (`samples[batch, num_samples]` ->
    /// `spectra[batch, num_tones]`) reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on length mismatch or [`MetalFftError::Metal`] on GPU error.
    pub fn time_to_freq_batch(
        &self,
        samples: &[S],
        spectra: &mut [Complex<S>],
        batch: usize,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let total_samp = batch
            .checked_mul(self.num_samples)
            .ok_or(FftError::SizeOverflow)?;
        let total_spec = batch
            .checked_mul(self.num_tones)
            .ok_or(FftError::SizeOverflow)?;

        if samples.len() != total_samp {
            return Err(FftError::LengthMismatch {
                expected: total_samp,
                actual: samples.len(),
            }
            .into());
        }

        if spectra.len() != total_spec {
            return Err(FftError::LengthMismatch {
                expected: total_spec,
                actual: spectra.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let samp_bytes = total_samp
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        let (samp_buf, spec_buf, _) = ws.acquire_io_and_scratch(samp_bytes, spec_bytes, 0)?;
        S::upload_real(samples, samp_buf);

        let mut rec = PassRecorder::new();
        self.encode_time_to_freq_passes(
            GraphBuffer::External(samp_buf),
            GraphBuffer::External(spec_buf),
            batch,
            &mut rec,
        )?;

        // SAFETY: `samp_buf` and `spec_buf` are exclusively owned by `&mut ws`.
        unsafe { rec.execute(self.ctx)? };

        S::download_complex(spec_buf, spectra);

        Ok(())
    }

    /// Stream batched APFT synthesis (`spectra` -> `samples`) over double-buffered asynchronous
    /// [`cauldrun_metal::MetalFlight`] command buffers (`chunk_batch` lanes per flight).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on length mismatch or [`MetalFftError::Metal`] on GPU error.
    pub fn freq_to_time_stream(
        &self,
        spectra: &[Complex<S>],
        samples: &mut [S],
        chunk_batch: usize,
    ) -> Result<(), MetalFftError> {
        if chunk_batch == 0 {
            return Err(MetalError::InvalidArgument {
                message: "chunk_batch must be at least 1".into(),
            }
            .into());
        }

        if !spectra.len().is_multiple_of(self.num_tones) {
            return Err(FftError::LengthMismatch {
                expected: (spectra.len() / self.num_tones + 1) * self.num_tones,
                actual: spectra.len(),
            }
            .into());
        }

        let total_batches = spectra.len() / self.num_tones;
        let expected_samp = total_batches
            .checked_mul(self.num_samples)
            .ok_or(FftError::SizeOverflow)?;

        if samples.len() != expected_samp {
            return Err(FftError::LengthMismatch {
                expected: expected_samp,
                actual: samples.len(),
            }
            .into());
        }

        if total_batches == 0 {
            return Ok(());
        }

        let max_b = chunk_batch.min(total_batches);
        let spec_bytes = max_b * self.num_tones * S::COMPLEX_BYTES;
        let samp_bytes = max_b * self.num_samples * S::REAL_BYTES;

        let mut slot0 = (
            self.ctx.alloc_shared_bytes(spec_bytes)?,
            self.ctx.alloc_shared_bytes(samp_bytes)?,
        );
        let mut slot1 = (
            self.ctx.alloc_shared_bytes(spec_bytes)?,
            self.ctx.alloc_shared_bytes(samp_bytes)?,
        );

        let n_chunks = total_batches.div_ceil(chunk_batch);
        let spec_stride = chunk_batch * self.num_tones;
        let samp_stride = chunk_batch * self.num_samples;

        double_buffer_metal_stream!(
            ctx = self.ctx,
            count = n_chunks,
            slot0 = slot0,
            slot1 = slot1,
            upload = |slot, idx| {
                let s0 = idx * spec_stride;
                let s1 = (s0 + spec_stride).min(spectra.len());
                S::upload_complex(&spectra[s0..s1], &mut slot.0);
            },
            encode = |slot, idx, graph| {
                let b0 = idx * chunk_batch;
                let cur_b = (total_batches - b0).min(chunk_batch);
                self.encode_freq_to_time_shared(&slot.0, &slot.1, cur_b, graph)?;
            },
            download = |slot, idx| {
                let x0 = idx * samp_stride;
                let x1 = (x0 + samp_stride).min(samples.len());
                S::download_real(&slot.1, &mut samples[x0..x1]);
            },
        );

        Ok(())
    }

    /// Stream batched APFT analysis (`samples` -> `spectra`) over double-buffered asynchronous
    /// [`cauldrun_metal::MetalFlight`] command buffers (`chunk_batch` lanes per flight).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on length mismatch or [`MetalFftError::Metal`] on GPU error.
    pub fn time_to_freq_stream(
        &self,
        samples: &[S],
        spectra: &mut [Complex<S>],
        chunk_batch: usize,
    ) -> Result<(), MetalFftError> {
        if chunk_batch == 0 {
            return Err(MetalError::InvalidArgument {
                message: "chunk_batch must be at least 1".into(),
            }
            .into());
        }

        if !samples.len().is_multiple_of(self.num_samples) {
            return Err(FftError::LengthMismatch {
                expected: (samples.len() / self.num_samples + 1) * self.num_samples,
                actual: samples.len(),
            }
            .into());
        }

        let total_batches = samples.len() / self.num_samples;
        let expected_spec = total_batches
            .checked_mul(self.num_tones)
            .ok_or(FftError::SizeOverflow)?;

        if spectra.len() != expected_spec {
            return Err(FftError::LengthMismatch {
                expected: expected_spec,
                actual: spectra.len(),
            }
            .into());
        }

        if total_batches == 0 {
            return Ok(());
        }

        let max_b = chunk_batch.min(total_batches);
        let samp_bytes = max_b * self.num_samples * S::REAL_BYTES;
        let spec_bytes = max_b * self.num_tones * S::COMPLEX_BYTES;

        let mut slot0 = (
            self.ctx.alloc_shared_bytes(samp_bytes)?,
            self.ctx.alloc_shared_bytes(spec_bytes)?,
        );
        let mut slot1 = (
            self.ctx.alloc_shared_bytes(samp_bytes)?,
            self.ctx.alloc_shared_bytes(spec_bytes)?,
        );

        let n_chunks = total_batches.div_ceil(chunk_batch);
        let samp_stride = chunk_batch * self.num_samples;
        let spec_stride = chunk_batch * self.num_tones;

        double_buffer_metal_stream!(
            ctx = self.ctx,
            count = n_chunks,
            slot0 = slot0,
            slot1 = slot1,
            upload = |slot, idx| {
                let x0 = idx * samp_stride;
                let x1 = (x0 + samp_stride).min(samples.len());
                S::upload_real(&samples[x0..x1], &mut slot.0);
            },
            encode = |slot, idx, graph| {
                let b0 = idx * chunk_batch;
                let cur_b = (total_batches - b0).min(chunk_batch);
                self.encode_time_to_freq_shared(&slot.0, &slot.1, cur_b, graph)?;
            },
            download = |slot, idx| {
                let s0 = idx * spec_stride;
                let s1 = (s0 + spec_stride).min(spectra.len());
                S::download_complex(&slot.1, &mut spectra[s0..s1]);
            },
        );

        Ok(())
    }
}
