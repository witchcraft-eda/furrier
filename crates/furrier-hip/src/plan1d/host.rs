//! Host-memory single, batched, and triple-buffered streaming execution for [`HipFftPlan`].

use broomstick_complex::Complex;
use cauldrun_hip::{HipError, HipPipelineTelemetry};
use furrier_core::{Direction, FftError, Normalization};

use crate::HipFftError;
use crate::scalar::HipScalar;
use crate::workspace::HipWorkspace;

use super::HipFftPlan;

impl<S: HipScalar> HipFftPlan<S> {
    fn execute_batch_internal(
        &self,
        data: &mut [Complex<S>],
        dir: Direction,
        norm: Normalization,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if data.is_empty() {
            return Ok(());
        }
        if !data.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: data.len(),
            }
            .into());
        }
        let batch = data.len() / self.len;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);
        let data_bytes = data
            .len()
            .checked_mul(self.prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(batch)?;

        let (flight, pin, dev, scratch) = ws.acquire_inplace(data_bytes, scratch_bytes)?;
        S::pack_complex_pinned(self.prec, data, pin);

        flight.record_start()?;
        // SAFETY: `pin`, `dev`, and `scratch` live across the synchronized flight below.
        unsafe {
            flight.upload_async(pin, dev, data_bytes)?;
            self.encode_passes(flight, dev, 0, scratch.as_deref(), 0, batch, inverse, scale)?;
            flight.download_async(dev, pin, data_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(self.prec, pin, data);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Execute a single in-place forward 1D FFT using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::LengthMismatch`) if `buf.len() != self.len()`,
    /// or [`HipFftError::Hip`] on HIP execution failure.
    pub fn forward_with(
        &self,
        buf: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if buf.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buf.len(),
            }
            .into());
        }
        self.execute_batch_internal(buf, Direction::Forward, Normalization::Unnormalized, ws)
    }

    /// Execute a single in-place unnormalized inverse 1D FFT using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `buf.len() != self.len()`, or [`HipFftError::Hip`].
    pub fn inverse_with(
        &self,
        buf: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if buf.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buf.len(),
            }
            .into());
        }
        self.execute_batch_internal(buf, Direction::Inverse, Normalization::Unnormalized, ws)
    }

    /// Execute a single in-place normalized (`1 / N`) inverse 1D FFT using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `buf.len() != self.len()`, or [`HipFftError::Hip`].
    pub fn inverse_normalized_with(
        &self,
        buf: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if buf.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buf.len(),
            }
            .into());
        }
        self.execute_batch_internal(buf, Direction::Inverse, Normalization::Normalized, ws)
    }

    /// Execute a single allocating forward 1D FFT returning a new `Vec<Complex<S>>`
    /// (matching [`furrier_core::FftPlan::forward`] and `MetalFftPlan::forward`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `input.len() != self.len()`, or [`HipFftError::Hip`].
    pub fn forward(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, HipFftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            }
            .into());
        }

        let mut out = input.to_vec();
        self.forward_in_place(&mut out)?;
        Ok(out)
    }

    /// Execute a single allocating unnormalized inverse 1D FFT returning a new `Vec<Complex<S>>`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `input.len() != self.len()`, or [`HipFftError::Hip`].
    pub fn inverse(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, HipFftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            }
            .into());
        }

        let mut out = input.to_vec();
        self.inverse_in_place(&mut out)?;
        Ok(out)
    }

    /// Execute a single allocating normalized (`1 / N`) inverse 1D FFT returning a new `Vec<Complex<S>>`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `input.len() != self.len()`, or [`HipFftError::Hip`].
    pub fn inverse_normalized(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, HipFftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            }
            .into());
        }

        let mut out = input.to_vec();
        self.inverse_normalized_in_place(&mut out)?;
        Ok(out)
    }

    /// Execute a single in-place forward 1D FFT (allocating a temporary arena-backed workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_in_place(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.forward_with(buf, &mut ws)
    }

    /// Execute a single in-place unnormalized inverse 1D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_in_place(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_with(buf, &mut ws)
    }

    /// Execute a single in-place normalized (`1 / N`) inverse 1D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_in_place(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_normalized_with(buf, &mut ws)
    }

    /// Execute a contiguous batch of 1D FFTs in-place with explicit [`Direction`] and
    /// [`Normalization`] using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::BatchLengthMismatch`) if `batch_data.len()` is
    /// not a multiple of `self.len()`, or [`HipFftError::Hip`].
    pub fn process_batch_with(
        &self,
        batch_data: &mut [Complex<S>],
        dir: Direction,
        norm: Normalization,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.execute_batch_internal(batch_data, dir, norm, ws)
    }

    /// Execute a contiguous batch of forward 1D FFTs in-place using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::BatchLengthMismatch`) if `batch_data.len()` is
    /// not a multiple of `self.len()`, or [`HipFftError::Hip`].
    pub fn forward_batch_with(
        &self,
        batch_data: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.execute_batch_internal(
            batch_data,
            Direction::Forward,
            Normalization::Unnormalized,
            ws,
        )
    }

    /// Execute a contiguous batch of unnormalized inverse 1D FFTs in-place using a [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_batch_with(
        &self,
        batch_data: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.execute_batch_internal(
            batch_data,
            Direction::Inverse,
            Normalization::Unnormalized,
            ws,
        )
    }

    /// Execute a contiguous batch of normalized (`1 / N`) inverse 1D FFTs in-place using a [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_batch_with(
        &self,
        batch_data: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.execute_batch_internal(
            batch_data,
            Direction::Inverse,
            Normalization::Normalized,
            ws,
        )
    }

    /// Execute a contiguous batch of forward 1D FFTs in-place.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_batch(&self, batch_data: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.forward_batch_with(batch_data, &mut ws)
    }

    /// Execute a contiguous batch of unnormalized inverse 1D FFTs in-place.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_batch(&self, batch_data: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_batch_with(batch_data, &mut ws)
    }

    /// Execute a contiguous batch of normalized (`1 / N`) inverse 1D FFTs in-place.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_batch(
        &self,
        batch_data: &mut [Complex<S>],
    ) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_normalized_batch_with(batch_data, &mut ws)
    }

    /// Execute a large batch of 1D FFTs via a 3-stream triple-buffered pinned-host
    /// [`cauldrun_hip::HipTripleBufferedPipeline`] pooled in `ws`, overlapping H2D upload, GPU compute, D2H
    /// download, and host packing/unpacking across chunks of `chunk_batch` transforms.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_batch_streaming_with(
        &self,
        batch_data: &mut [Complex<S>],
        chunk_batch: usize,
        ws: &mut HipWorkspace,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        self.execute_batch_streaming_with(
            batch_data,
            Direction::Forward,
            Normalization::Unnormalized,
            chunk_batch,
            ws,
        )
    }

    /// Execute a large batch of normalized inverse 1D FFTs via a 3-stream triple-buffered
    /// pinned-host [`cauldrun_hip::HipTripleBufferedPipeline`] pooled in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_batch_streaming_with(
        &self,
        batch_data: &mut [Complex<S>],
        chunk_batch: usize,
        ws: &mut HipWorkspace,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        self.execute_batch_streaming_with(
            batch_data,
            Direction::Inverse,
            Normalization::Normalized,
            chunk_batch,
            ws,
        )
    }

    /// Execute a large batch of 1D FFTs via a 3-stream triple-buffered pinned-host
    /// [`cauldrun_hip::HipTripleBufferedPipeline`] (convenience wrapper allocating a temporary workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_batch_streaming(
        &self,
        batch_data: &mut [Complex<S>],
        chunk_batch: usize,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.forward_batch_streaming_with(batch_data, chunk_batch, &mut ws)
    }

    /// Execute a large batch of normalized inverse 1D FFTs via a 3-stream triple-buffered
    /// pinned-host [`cauldrun_hip::HipTripleBufferedPipeline`] (convenience wrapper allocating a workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_batch_streaming(
        &self,
        batch_data: &mut [Complex<S>],
        chunk_batch: usize,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_normalized_batch_streaming_with(batch_data, chunk_batch, &mut ws)
    }

    fn execute_batch_streaming_with(
        &self,
        batch_data: &mut [Complex<S>],
        dir: Direction,
        norm: Normalization,
        chunk_batch: usize,
        ws: &mut HipWorkspace,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        if batch_data.is_empty() {
            return Ok(HipPipelineTelemetry::default());
        }
        if !batch_data.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: batch_data.len(),
            }
            .into());
        }
        let total_batch = batch_data.len() / self.len;
        let chunk = chunk_batch.max(1).min(total_batch);
        let num_chunks = total_batch.div_ceil(chunk);
        let cbytes = self.prec.complex_bytes();
        let max_bytes = chunk
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(cbytes))
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(chunk)?;

        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);

        let (pipe, scratch) = ws.acquire_streaming(max_bytes, max_bytes, scratch_bytes)?;
        let len = self.len;
        let prec = self.prec;
        let data_ptr = batch_data.as_mut_ptr();
        let data_len = batch_data.len();

        let telemetry = pipe.run_batches(
            num_chunks,
            |c_idx, pin_in| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                let off = b0 * len;
                let elems = cur_b * len;
                debug_assert!(off + elems <= data_len);
                // SAFETY: `run_batches` invokes `fill_input` and `consume_output` sequentially on
                // the calling thread in strict FIFO order (`fill_input(c)` completes before
                // `consume_output(c)` begins), and chunks `[off..off+elems]` are pairwise disjoint.
                let src = unsafe { std::slice::from_raw_parts(data_ptr.add(off), elems) };
                S::pack_complex_pinned(prec, src, pin_in);
                Ok(elems * cbytes)
            },
            |c_idx, compute_flight, dev_in, dev_out| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                let bytes = cur_b * len * cbytes;
                // SAFETY: `dev_in`, `dev_out`, and `scratch` are disjoint and live across the
                // compute stream until `HipTripleBufferedPipeline` drains all slots.
                unsafe {
                    compute_flight.copy_device_async(dev_in, dev_out, bytes)?;
                    self.encode_passes(
                        compute_flight,
                        dev_out,
                        0,
                        scratch.as_deref(),
                        0,
                        cur_b,
                        inverse,
                        scale,
                    )
                    .map_err(|e| match e {
                        HipFftError::Hip(h) => h,
                        other => HipError::InvalidArgument {
                            message: other.to_string(),
                        },
                    })?;
                }
                Ok(bytes)
            },
            |c_idx, pin_out, out_bytes| {
                let b0 = c_idx * chunk;
                let off = b0 * len;
                let elems = out_bytes / cbytes;
                debug_assert!(off + elems <= data_len);
                // SAFETY: `fill_input(c_idx)` already finished copying chunk `c_idx` into pinned
                // staging; no other reference aliases `[off..off+elems]`.
                let dst = unsafe { std::slice::from_raw_parts_mut(data_ptr.add(off), elems) };
                S::unpack_complex_pinned(prec, pin_out, dst);
                Ok(())
            },
        )?;
        Ok(telemetry)
    }
}
