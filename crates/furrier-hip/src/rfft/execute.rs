//! Device execution, graph capture, streaming, and host convenience methods for [`HipRfftPlan`].

use super::*;

impl<S: HipScalar> HipRfftPlan<S> {
    fn validate_device_io(
        &self,
        dev_real: &HipBuffer,
        dev_spec: &HipBuffer,
        scratch: Option<&HipBuffer>,
        batch: usize,
        op: &str,
    ) -> Result<(), HipFftError> {
        let need_real = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(self.prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_spec = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(self.prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        if dev_real.logical_bytes() < need_real {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipRfftPlan::{op} real buffer too small ({} < {need_real})",
                    dev_real.logical_bytes()
                ),
            }
            .into());
        }
        if dev_spec.logical_bytes() < need_spec {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipRfftPlan::{op} spec buffer too small ({} < {need_spec})",
                    dev_spec.logical_bytes()
                ),
            }
            .into());
        }
        let need_scratch = self.checked_scratch_bytes(batch)?;
        if need_scratch > 0 {
            let avail = scratch.map_or(0, HipBuffer::logical_bytes);
            if avail < need_scratch {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipRfftPlan::{op} scratch buffer too small ({avail} < {need_scratch})"
                    ),
                }
                .into());
            }
        }
        Ok(())
    }

    /// Asynchronously enqueue `batch` forward RFFTs (`dev_real` -> `dev_spec`) onto `flight`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffer capacities are insufficient or launch fails.
    ///
    /// # Safety
    /// Caller must keep `self`, `dev_real`, `dev_spec`, and `scratch` alive and race-free until
    /// `flight` completes.
    pub unsafe fn enqueue_forward_device(
        &self,
        dev_real: &HipBuffer,
        dev_spec: &mut HipBuffer,
        scratch: Option<&mut HipBuffer>,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        self.validate_device_io(
            dev_real,
            dev_spec,
            scratch.as_deref(),
            batch,
            "enqueue_forward_device",
        )?;
        // SAFETY: Caller guarantees buffer lifetimes through `flight` completion.
        unsafe {
            self.encode_forward(
                flight,
                dev_real,
                0,
                dev_spec,
                0,
                scratch.as_deref(),
                0,
                batch,
            )
        }
    }

    /// Asynchronously enqueue `batch` inverse IRFFTs (`dev_spec` -> `dev_real`) onto `flight`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffer capacities are insufficient or launch fails.
    ///
    /// # Safety
    /// Caller must keep `self`, `dev_spec`, `dev_real`, and `scratch` alive and race-free until
    /// `flight` completes.
    pub unsafe fn enqueue_inverse_device(
        &self,
        dev_spec: &HipBuffer,
        dev_real: &mut HipBuffer,
        scratch: Option<&mut HipBuffer>,
        batch: usize,
        norm: Normalization,
        flight: &HipFlight,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        self.validate_device_io(
            dev_real,
            dev_spec,
            scratch.as_deref(),
            batch,
            "enqueue_inverse_device",
        )?;
        let scale = norm
            .scale_factor(Direction::Inverse, self.len)
            .unwrap_or(1.0);
        // SAFETY: Caller guarantees buffer lifetimes through `flight` completion.
        unsafe {
            self.encode_inverse_scaled(
                flight,
                dev_spec,
                0,
                dev_real,
                0,
                scratch.as_deref(),
                0,
                batch,
                scale,
            )
        }
    }

    /// Execute `batch` forward RFFTs directly on VRAM-resident buffers (zero PCIe DMA),
    /// auto-caching multi-pass dispatches in `HipGraphExec` when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffer capacities are insufficient or execution fails.
    pub fn forward_device(
        &self,
        dev_real: &HipBuffer,
        dev_spec: &mut HipBuffer,
        scratch: Option<&mut HipBuffer>,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }
        self.validate_device_io(
            dev_real,
            dev_spec,
            scratch.as_deref(),
            batch,
            "forward_device",
        )?;
        let scratch_ref = scratch.as_deref();
        if !self.uses_fused_lds() && self.len > 1 {
            let key = GraphCacheKey::from_3(
                1,
                batch,
                dev_real.device_addr(),
                dev_spec.device_addr(),
                scratch_ref.map_or(0, HipBuffer::device_addr),
                0,
            );
            // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
            if let Some(ms) = unsafe {
                self.graph_cache
                    .launch_or_capture_sync(self.ctx, flight, key, |cap_flight| {
                        self.encode_forward(
                            cap_flight,
                            dev_real,
                            0,
                            dev_spec,
                            0,
                            scratch_ref,
                            0,
                            batch,
                        )
                    })?
            } {
                return Ok(ms);
            }
        }
        flight.record_start()?;
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_forward(flight, dev_real, 0, dev_spec, 0, scratch_ref, 0, batch)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Execute `batch` inverse IRFFTs directly on VRAM-resident buffers (zero PCIe DMA),
    /// auto-caching multi-pass dispatches in `HipGraphExec` when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffer capacities are insufficient or execution fails.
    pub fn inverse_device(
        &self,
        dev_spec: &HipBuffer,
        dev_real: &mut HipBuffer,
        scratch: Option<&mut HipBuffer>,
        batch: usize,
        norm: Normalization,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }
        self.validate_device_io(
            dev_real,
            dev_spec,
            scratch.as_deref(),
            batch,
            "inverse_device",
        )?;
        let scale = norm
            .scale_factor(Direction::Inverse, self.len)
            .unwrap_or(1.0);
        let scratch_ref = scratch.as_deref();
        if !self.uses_fused_lds() && self.len > 1 {
            let key = GraphCacheKey::from_3(
                2,
                batch,
                dev_spec.device_addr(),
                dev_real.device_addr(),
                scratch_ref.map_or(0, HipBuffer::device_addr),
                crate::graph::norm_tag(norm),
            );
            // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
            if let Some(ms) = unsafe {
                self.graph_cache
                    .launch_or_capture_sync(self.ctx, flight, key, |cap_flight| {
                        self.encode_inverse_scaled(
                            cap_flight,
                            dev_spec,
                            0,
                            dev_real,
                            0,
                            scratch_ref,
                            0,
                            batch,
                            scale,
                        )
                    })?
            } {
                return Ok(ms);
            }
        }
        flight.record_start()?;
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_inverse_scaled(
                flight,
                dev_spec,
                0,
                dev_real,
                0,
                scratch_ref,
                0,
                batch,
                scale,
            )?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Record `batch` forward RFFTs (`dev_real` -> `dev_spec`) into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`] on size mismatch or aliasing errors.
    pub fn encode_forward_device<'b>(
        &'b self,
        dev_real: impl Into<HipGraphBuffer<'b>>,
        dev_spec: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let real_buf = dev_real.into();
        let spec_buf = dev_spec.into();
        graph.validate_buffer(real_buf)?;
        graph.validate_buffer(spec_buf)?;
        if real_buf.same_backing(spec_buf) {
            return Err(HipError::InvalidArgument {
                message: "HipRfftPlan::encode_forward_device requires disjoint input/output".into(),
            }
            .into());
        }
        let need_real = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(self.prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_spec = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(self.prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        if real_buf.logical_bytes() < need_real || spec_buf.logical_bytes() < need_spec {
            return Err(HipError::InvalidArgument {
                message: "HipRfftPlan::encode_forward_device buffer too small".into(),
            }
            .into());
        }
        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_buf = graph.resolve_scratch(
            scratch.into(),
            need_scratch,
            &[real_buf, spec_buf],
            "HipRfftPlan",
        )?;
        let mut ops = [real_buf, spec_buf, spec_buf];
        let ops_slice = if let Some(sb) = scratch_buf {
            ops[2] = sb;
            &ops[..3]
        } else {
            &ops[..2]
        };
        graph.push_step(ops_slice, move |target, arena, offsets| {
            let (r_buf, r_off) = real_buf.resolve(arena, offsets)?;
            let (sp_buf, sp_off) = spec_buf.resolve(arena, offsets)?;
            let (sc_buf, sc_off) = match scratch_buf {
                Some(sb) => {
                    let (b, o) = sb.resolve(arena, offsets)?;
                    (Some(b), o)
                }
                None => (None, 0),
            };
            // SAFETY: Graph lifetime `'b` guarantees plan and buffers stay alive across replay.
            unsafe {
                self.encode_forward_target(
                    target, r_buf, r_off, sp_buf, sp_off, sc_buf, sc_off, batch,
                )
            }
        });
        Ok(())
    }

    /// Record `batch` inverse IRFFTs (`dev_spec` -> `dev_real`) into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`] on size mismatch or aliasing errors.
    pub fn encode_inverse_device<'b>(
        &'b self,
        dev_spec: impl Into<HipGraphBuffer<'b>>,
        dev_real: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
        norm: Normalization,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let spec_buf = dev_spec.into();
        let real_buf = dev_real.into();
        graph.validate_buffer(spec_buf)?;
        graph.validate_buffer(real_buf)?;
        if spec_buf.same_backing(real_buf) {
            return Err(HipError::InvalidArgument {
                message: "HipRfftPlan::encode_inverse_device requires disjoint input/output".into(),
            }
            .into());
        }
        let need_real = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(self.prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_spec = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(self.prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        if real_buf.logical_bytes() < need_real || spec_buf.logical_bytes() < need_spec {
            return Err(HipError::InvalidArgument {
                message: "HipRfftPlan::encode_inverse_device buffer too small".into(),
            }
            .into());
        }
        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_buf = graph.resolve_scratch(
            scratch.into(),
            need_scratch,
            &[spec_buf, real_buf],
            "HipRfftPlan",
        )?;
        let scale = norm
            .scale_factor(Direction::Inverse, self.len)
            .unwrap_or(1.0);
        let mut ops = [spec_buf, real_buf, real_buf];
        let ops_slice = if let Some(sb) = scratch_buf {
            ops[2] = sb;
            &ops[..3]
        } else {
            &ops[..2]
        };
        graph.push_step(ops_slice, move |target, arena, offsets| {
            let (sp_buf, sp_off) = spec_buf.resolve(arena, offsets)?;
            let (r_buf, r_off) = real_buf.resolve(arena, offsets)?;
            let (sc_buf, sc_off) = match scratch_buf {
                Some(sb) => {
                    let (b, o) = sb.resolve(arena, offsets)?;
                    (Some(b), o)
                }
                None => (None, 0),
            };
            // SAFETY: Graph lifetime `'b` guarantees plan and buffers stay alive across replay.
            unsafe {
                self.encode_inverse_scaled_target(
                    target, sp_buf, sp_off, r_buf, r_off, sc_buf, sc_off, batch, scale,
                )
            }
        });
        Ok(())
    }

    /// Capture forward RFFT (`dev_real` -> `dev_spec`) into a replayable [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] on insufficient buffer sizes or capture failure.
    pub fn capture_forward_graph(
        &self,
        dev_real: &HipBuffer,
        dev_spec: &HipBuffer,
        scratch: Option<&HipBuffer>,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(dev_real, dev_spec, scratch, batch, "capture_forward_graph")?;
        HipCapturedPlan::capture(self.ctx, |target| {
            // SAFETY: Caller upholds plan and buffer lifetimes across replays of the returned graph.
            unsafe {
                self.encode_forward_target(target, dev_real, 0, dev_spec, 0, scratch, 0, batch)
            }
        })
    }

    /// Capture inverse IRFFT (`dev_spec` -> `dev_real`) into a replayable [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] on insufficient buffer sizes or capture failure.
    pub fn capture_inverse_graph(
        &self,
        dev_spec: &HipBuffer,
        dev_real: &HipBuffer,
        scratch: Option<&HipBuffer>,
        batch: usize,
        norm: Normalization,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(dev_real, dev_spec, scratch, batch, "capture_inverse_graph")?;
        let scale = norm
            .scale_factor(Direction::Inverse, self.len)
            .unwrap_or(1.0);
        HipCapturedPlan::capture(self.ctx, |target| {
            // SAFETY: Caller upholds plan and buffer lifetimes across replays of the returned graph.
            unsafe {
                self.encode_inverse_scaled_target(
                    target, dev_spec, 0, dev_real, 0, scratch, 0, batch, scale,
                )
            }
        })
    }

    /// Execute a large batch of forward RFFTs via a 3-stream triple-buffered pinned-host
    /// [`cauldrun_hip::HipTripleBufferedPipeline`] overlapping H2D, GPU compute, and D2H across `chunk_batch` chunks.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    /// Execute a large batch of forward RFFTs via a 3-stream triple-buffered pinned-host
    /// [`cauldrun_hip::HipTripleBufferedPipeline`] pooled in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_batch_streaming_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        chunk_batch: usize,
        ws: &mut HipWorkspace,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        if input.is_empty() && output.is_empty() {
            return Ok(HipPipelineTelemetry::default());
        }
        if !input.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: input.len(),
            }
            .into());
        }
        let total_batch = input.len() / self.len;
        let spec_len = self.spectrum_len();
        let expected_out = total_batch
            .checked_mul(spec_len)
            .ok_or(FftError::SizeOverflow)?;
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let chunk = chunk_batch.max(1).min(total_batch);
        let num_chunks = total_batch.div_ceil(chunk);
        let rbytes = self.prec.real_bytes();
        let cbytes = self.prec.complex_bytes();
        let max_in = chunk
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(rbytes))
            .ok_or(FftError::SizeOverflow)?;
        let max_out = chunk
            .checked_mul(spec_len)
            .and_then(|v| v.checked_mul(cbytes))
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(chunk)?;

        let (pipe, scratch) = ws.acquire_streaming(max_in, max_out, scratch_bytes)?;
        let len = self.len;
        let prec = self.prec;

        let telemetry = pipe.run_batches(
            num_chunks,
            |c_idx, pin_in| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                S::pack_real_pinned(prec, &input[b0 * len..(b0 + cur_b) * len], pin_in);
                Ok(cur_b * len * rbytes)
            },
            |c_idx, compute_flight, dev_in, dev_out| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                // SAFETY: Pipeline owns disjoint `dev_in` and `dev_out`; `scratch` outlives pipeline.
                unsafe {
                    self.encode_forward(
                        compute_flight,
                        dev_in,
                        0,
                        dev_out,
                        0,
                        scratch.as_deref(),
                        0,
                        cur_b,
                    )
                    .map_err(|e| match e {
                        HipFftError::Hip(h) => h,
                        other => HipError::InvalidArgument {
                            message: other.to_string(),
                        },
                    })?;
                }
                Ok(cur_b * spec_len * cbytes)
            },
            |c_idx, pin_out, _out_bytes| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                S::unpack_complex_pinned(
                    prec,
                    pin_out,
                    &mut output[b0 * spec_len..(b0 + cur_b) * spec_len],
                );
                Ok(())
            },
        )?;
        Ok(telemetry)
    }

    /// Execute a large batch of forward RFFTs via a 3-stream triple-buffered pinned-host
    /// [`cauldrun_hip::HipTripleBufferedPipeline`] (convenience wrapper allocating a temporary workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_batch_streaming(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        chunk_batch: usize,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.forward_batch_streaming_with(input, output, chunk_batch, &mut ws)
    }

    /// Execute a large batch of normalized inverse IRFFTs via a 3-stream triple-buffered
    /// pinned-host [`cauldrun_hip::HipTripleBufferedPipeline`] pooled in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_batch_streaming_with(
        &self,
        input: &[Complex<S>],
        output: &mut [S],
        chunk_batch: usize,
        ws: &mut HipWorkspace,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        if input.is_empty() && output.is_empty() {
            return Ok(HipPipelineTelemetry::default());
        }
        let spec_len = self.spectrum_len();
        if !input.len().is_multiple_of(spec_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: spec_len,
                actual: input.len(),
            }
            .into());
        }
        let total_batch = input.len() / spec_len;
        let expected_out = total_batch
            .checked_mul(self.len)
            .ok_or(FftError::SizeOverflow)?;
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let chunk = chunk_batch.max(1).min(total_batch);
        let num_chunks = total_batch.div_ceil(chunk);
        let rbytes = self.prec.real_bytes();
        let cbytes = self.prec.complex_bytes();
        let max_in = chunk
            .checked_mul(spec_len)
            .and_then(|v| v.checked_mul(cbytes))
            .ok_or(FftError::SizeOverflow)?;
        let max_out = chunk
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(rbytes))
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(chunk)?;

        let (pipe, scratch) = ws.acquire_streaming(max_in, max_out, scratch_bytes)?;
        let len = self.len;
        let prec = self.prec;
        let scale = 1.0 / (len as f64);

        let telemetry = pipe.run_batches(
            num_chunks,
            |c_idx, pin_in| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                S::pack_complex_pinned(
                    prec,
                    &input[b0 * spec_len..(b0 + cur_b) * spec_len],
                    pin_in,
                );
                Ok(cur_b * spec_len * cbytes)
            },
            |c_idx, compute_flight, dev_in, dev_out| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                // SAFETY: Disjoint pipeline slot buffers; `scratch` outlives pipeline.
                unsafe {
                    self.encode_inverse_scaled(
                        compute_flight,
                        dev_in,
                        0,
                        dev_out,
                        0,
                        scratch.as_deref(),
                        0,
                        cur_b,
                        scale,
                    )
                    .map_err(|e| match e {
                        HipFftError::Hip(h) => h,
                        other => HipError::InvalidArgument {
                            message: other.to_string(),
                        },
                    })?;
                }
                Ok(cur_b * len * rbytes)
            },
            |c_idx, pin_out, _out_bytes| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                S::unpack_real_pinned(prec, pin_out, &mut output[b0 * len..(b0 + cur_b) * len]);
                Ok(())
            },
        )?;
        Ok(telemetry)
    }

    /// Execute a large batch of normalized inverse IRFFTs via a 3-stream triple-buffered
    /// pinned-host [`cauldrun_hip::HipTripleBufferedPipeline`] (convenience wrapper allocating a workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_batch_streaming(
        &self,
        input: &[Complex<S>],
        output: &mut [S],
        chunk_batch: usize,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_normalized_batch_streaming_with(input, output, chunk_batch, &mut ws)
    }

    fn forward_batch_internal(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if input.is_empty() && output.is_empty() {
            return Ok(());
        }
        if !input.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: input.len(),
            }
            .into());
        }
        let batch = input.len() / self.len;
        let expected_out = batch
            .checked_mul(self.spectrum_len())
            .ok_or(FftError::SizeOverflow)?;
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let in_bytes = input
            .len()
            .checked_mul(self.prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(self.prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(batch)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scratch_bytes)?;
        S::pack_real_pinned(self.prec, input, pin_in);

        flight.record_start()?;
        // SAFETY: All pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            self.encode_forward(flight, dev_in, 0, dev_out, 0, scratch.as_deref(), 0, batch)?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(self.prec, pin_out, output);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    fn inverse_batch_internal(
        &self,
        input: &[Complex<S>],
        output: &mut [S],
        norm: Normalization,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if input.is_empty() && output.is_empty() {
            return Ok(());
        }
        let spec_len = self.spectrum_len();
        if !input.len().is_multiple_of(spec_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: spec_len,
                actual: input.len(),
            }
            .into());
        }
        let batch = input.len() / spec_len;
        let expected_out = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let in_bytes = input
            .len()
            .checked_mul(self.prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(self.prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(batch)?;
        let scale = norm
            .scale_factor(Direction::Inverse, self.len)
            .unwrap_or(1.0);

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scratch_bytes)?;
        S::pack_complex_pinned(self.prec, input, pin_in);

        flight.record_start()?;
        // SAFETY: All pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            self.encode_inverse_scaled(
                flight,
                dev_in,
                0,
                dev_out,
                0,
                scratch.as_deref(),
                0,
                batch,
                scale,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_real_pinned(self.prec, pin_out, output);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Execute a single forward RFFT into `output` using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on mismatched lengths or [`HipFftError::Hip`].
    pub fn forward_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            }
            .into());
        }
        self.forward_batch_internal(input, output, ws)
    }

    /// Execute a single allocating forward RFFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward(&self, input: &[S]) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.spectrum_len()];
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.forward_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Execute a single unnormalized inverse IRFFT into `output` using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_with(
        &self,
        input: &[Complex<S>],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if input.len() != self.spectrum_len() {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len(),
                actual: input.len(),
            }
            .into());
        }
        self.inverse_batch_internal(input, output, Normalization::Unnormalized, ws)
    }

    /// Execute a single normalized (`1 / N`) inverse IRFFT into `output` using a [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_with(
        &self,
        input: &[Complex<S>],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if input.len() != self.spectrum_len() {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len(),
                actual: input.len(),
            }
            .into());
        }
        self.inverse_batch_internal(input, output, Normalization::Normalized, ws)
    }

    /// Execute a single allocating unnormalized inverse IRFFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse(&self, input: &[Complex<S>]) -> Result<Vec<S>, HipFftError> {
        let mut out = vec![S::ZERO; self.len];
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Execute a single allocating normalized (`1 / N`) inverse IRFFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized(&self, input: &[Complex<S>]) -> Result<Vec<S>, HipFftError> {
        let mut out = vec![S::ZERO; self.len];
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_normalized_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Execute a contiguous batch of forward RFFTs using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_batch_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.forward_batch_internal(input, output, ws)
    }

    /// Execute a contiguous batch of unnormalized inverse IRFFTs using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_batch_with(
        &self,
        input: &[Complex<S>],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.inverse_batch_internal(input, output, Normalization::Unnormalized, ws)
    }

    /// Execute a contiguous batch of inverse IRFFTs with explicit [`Normalization`] using a
    /// reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_batch_with_norm(
        &self,
        input: &[Complex<S>],
        output: &mut [S],
        norm: Normalization,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.inverse_batch_internal(input, output, norm, ws)
    }

    /// Execute a contiguous batch of normalized (`1 / N`) inverse IRFFTs using a [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_batch_with(
        &self,
        input: &[Complex<S>],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.inverse_batch_internal(input, output, Normalization::Normalized, ws)
    }
}
