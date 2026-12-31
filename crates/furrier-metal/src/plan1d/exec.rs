//! Public execution, graph-encoding, ICB-preparation, and host convenience methods on
//! [`MetalFftPlan`].

use broomstick_complex::Complex;
use cauldrun_metal::{MetalDispatchReceipt, MetalError, MetalQueueKind, SharedMetalBuffer};
use furrier_core::{Direction, FftError, Normalization};

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph, PreparedMetalGraph};
use crate::scalar::MetalScalar;
use crate::workspace::MetalWorkspace;

use super::icb_cache::OwnedIcbKey;
use super::params::norm_tag;
use super::plan::MetalFftPlan;
use super::recorder::PassRecorder;

impl<S: MetalScalar> MetalFftPlan<S> {
    /// Record an in-place batched 1D GPU FFT into `graph` for deferred single-command-buffer
    /// execution.
    ///
    /// `data` may be either an external `&SharedMetalBuffer` or a [`crate::TransientBuffer`] holding at
    /// least `batch * self.len()` GPU complex elements (`[f32; 2]` for `f32`, `[f32; 4]` packed
    /// `(re_hi, re_lo, im_hi, im_lo)` for `f64`).
    /// `scratch` may be `None`, `Some(&buf)`, a [`crate::TransientBuffer`], or [`GraphScratch::Auto`]
    /// for automatic graph-aliased transient scratch.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if `data` or `scratch` is too small, aliases another buffer,
    /// belongs to a different graph, or required scratch is missing.
    pub fn encode_shared<'b>(
        &'b self,
        data: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let data_buf = data.into();
        let need_data = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if data_buf.logical_bytes() < need_data {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalFftPlan data".into(),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_ref =
            graph.resolve_scratch(scratch.into(), need_scratch, &[data_buf], "MetalFftPlan")?;

        let inverse = direction == Direction::Inverse;
        let scale = normalization
            .scale_factor(direction, self.len)
            .map(S::scale_from_f64)
            .unwrap_or(S::ONE_SCALE);

        self.encode_passes(
            data_buf,
            0,
            scratch_ref,
            0,
            batch,
            inverse,
            scale,
            graph.recorder_mut(),
        )
    }

    /// Pre-encode this batched 1D GPU FFT over caller-owned [`SharedMetalBuffer`]s into a
    /// lifetime-checked [`PreparedMetalGraph`] backed by a hardware `MTLIndirectCommandBuffer`
    /// for `< 5 µs` zero-allocation repeated replay.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small, required scratch is missing, or Metal ICB encoding fails.
    pub fn prepare_shared<'b>(
        &'b self,
        data: &'b SharedMetalBuffer,
        scratch: Option<&'b SharedMetalBuffer>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        let mut rec = PassRecorder::new();

        if batch > 0 {
            let need_data = batch
                .checked_mul(self.len)
                .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
                .ok_or(FftError::SizeOverflow)?;

            if data.logical_bytes() < need_data {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalFftPlan data".into(),
                }
                .into());
            }

            let need_scratch = self.checked_scratch_bytes(batch)?;
            let scratch_ref = if need_scratch > 0 {
                let Some(sb) = scratch else {
                    return Err(MetalError::InvalidArgument {
                        message: "MetalFftPlan requires a scratch SharedMetalBuffer".into(),
                    }
                    .into());
                };

                if sb.logical_bytes() < need_scratch {
                    return Err(MetalError::InvalidArgument {
                        message: "SharedMetalBuffer too small for MetalFftPlan scratch".into(),
                    }
                    .into());
                }

                Some(sb)
            } else {
                None
            };

            let inverse = direction == Direction::Inverse;
            let scale = normalization
                .scale_factor(direction, self.len)
                .map(S::scale_from_f64)
                .unwrap_or(S::ONE_SCALE);

            self.encode_passes(
                GraphBuffer::External(data),
                0,
                scratch_ref.map(GraphBuffer::External),
                0,
                batch,
                inverse,
                scale,
                &mut rec,
            )?;
        }

        let passes = rec.prepare_with_arena(self.ctx, None)?;
        Ok(PreparedMetalGraph::from_passes(passes))
    }

    /// Execute in place directly on caller-owned Unified-Memory [`SharedMetalBuffer`]s (zero copy).
    ///
    /// `data` must hold at least `batch * self.len()` GPU complex elements (`[f32; 2]` for `f32`,
    /// `[f32; 4]` packed `(re_hi, re_lo, im_hi, im_lo)` for `f64`).
    /// `scratch` must hold at least `self.scratch_bytes(batch)` bytes (may be `None` when `0`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small, required scratch is missing, or Metal command-buffer execution fails.
    pub fn process_shared(
        &self,
        data: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        let _ = self.process_shared_timed(data, scratch, batch, direction, normalization)?;
        Ok(())
    }

    /// Execute in place directly on caller-owned Unified-Memory [`SharedMetalBuffer`]s and return
    /// hardware GPU + wall-clock timing telemetry ([`MetalDispatchReceipt`]).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small, required scratch is missing, or Metal command-buffer execution fails.
    pub fn process_shared_timed(
        &self,
        data: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
    ) -> Result<MetalDispatchReceipt, MetalFftError> {
        self.process_shared_internal(data, scratch, batch, direction, normalization, None)
    }

    /// Execute in place directly on caller-owned Unified-Memory [`SharedMetalBuffer`]s on an
    /// explicit dedicated hardware command queue ([`MetalQueueKind::Interactive`] or
    /// [`MetalQueueKind::Batch`]) and return hardware GPU timing telemetry.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small, required scratch is missing, or Metal command-buffer execution fails.
    pub fn process_shared_on_queue(
        &self,
        data: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
        queue_kind: MetalQueueKind,
    ) -> Result<MetalDispatchReceipt, MetalFftError> {
        self.process_shared_internal(
            data,
            scratch,
            batch,
            direction,
            normalization,
            Some(queue_kind),
        )
    }

    fn process_shared_internal(
        &self,
        data: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
        queue_kind: Option<MetalQueueKind>,
    ) -> Result<MetalDispatchReceipt, MetalFftError> {
        if batch == 0 {
            return Ok(MetalDispatchReceipt::default());
        }

        let need_data = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if data.logical_bytes() < need_data {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalFftPlan data".into(),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_ref: Option<&SharedMetalBuffer> = if need_scratch > 0 {
            let Some(sb) = scratch.as_deref() else {
                return Err(MetalError::InvalidArgument {
                    message: "MetalFftPlan requires a scratch SharedMetalBuffer".into(),
                }
                .into());
            };

            if sb.logical_bytes() < need_scratch {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalFftPlan scratch".into(),
                }
                .into());
            }

            Some(sb)
        } else {
            None
        };

        let inverse = direction == Direction::Inverse;
        let scale = normalization
            .scale_factor(direction, self.len)
            .map(S::scale_from_f64)
            .unwrap_or(S::ONE_SCALE);
        let data_ref: &SharedMetalBuffer = &*data;

        let mut rec = PassRecorder::new();
        self.encode_passes(
            GraphBuffer::External(data_ref),
            0,
            scratch_ref.map(GraphBuffer::External),
            0,
            batch,
            inverse,
            scale,
            &mut rec,
        )?;

        // SAFETY: `data` and `scratch` are exclusively borrowed and verified in-bounds above.
        match queue_kind {
            Some(kind) => unsafe {
                rec.execute_with_arena_on_queue_and_plan(self.ctx, None, None, kind)
            },
            None => unsafe { rec.execute_with_arena_timed(self.ctx, None) },
        }
    }

    /// Execute a batched GPU FFT on host memory reusing pooled Unified-Memory buffers in `workspace`.
    ///
    /// Honors [`MetalWorkspace::queue_kind`] when explicitly configured and stores the resulting
    /// [`MetalDispatchReceipt`] in `workspace` (queryable via [`MetalWorkspace::last_gpu_elapsed_ns`]).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len()` is not a multiple of `self.len()` or size
    /// calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element
    /// counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or
    /// execution fails.
    pub fn process_batch_with(
        &self,
        data: &mut [Complex<S>],
        direction: Direction,
        normalization: Normalization,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if !data.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: data.len(),
            }
            .into());
        }

        let batch = data.len() / self.len;
        if batch == 0 {
            return Ok(());
        }

        let data_bytes = data
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let queue_kind = workspace.queue_kind();
        let (gpu_data, scratch) = workspace.acquire_primary_and_scratch(data_bytes, sb)?;

        S::upload_complex(data, gpu_data);
        let receipt = self.process_shared_internal(
            gpu_data,
            scratch,
            batch,
            direction,
            normalization,
            queue_kind,
        )?;
        S::download_complex(gpu_data, data);
        workspace.record_receipt(receipt);

        Ok(())
    }

    /// Execute a single in-place forward GPU FFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len() != self.len()` or on size overflow, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn forward_in_place_with(
        &self,
        data: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if data.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: data.len(),
            }
            .into());
        }

        self.process_batch_with(
            data,
            Direction::Forward,
            Normalization::Unnormalized,
            workspace,
        )
    }

    /// Execute a single unnormalized in-place inverse GPU FFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len() != self.len()` or on size overflow, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_in_place_with(
        &self,
        data: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if data.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: data.len(),
            }
            .into());
        }

        self.process_batch_with(
            data,
            Direction::Inverse,
            Normalization::Unnormalized,
            workspace,
        )
    }

    /// Execute a single `1 / N`-scaled in-place inverse GPU FFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len() != self.len()` or on size overflow, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_normalized_in_place_with(
        &self,
        data: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if data.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: data.len(),
            }
            .into());
        }

        self.process_batch_with(
            data,
            Direction::Inverse,
            Normalization::Normalized,
            workspace,
        )
    }

    /// Execute a batched GPU FFT on host memory (`data.len()` must be a multiple of `self.len()`).
    ///
    /// Replays a plan-cached hardware `MTLIndirectCommandBuffer` backed by heap-pinned Unified
    /// Memory staging buffers for zero steady-state GPU or host heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len()` is not a multiple of `self.len()` or size
    /// calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element
    /// counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or
    /// execution fails.
    pub fn process_batch(
        &self,
        data: &mut [Complex<S>],
        direction: Direction,
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        if !data.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: data.len(),
            }
            .into());
        }

        let batch = data.len() / self.len;
        if batch == 0 {
            return Ok(());
        }

        let data_bytes = data
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let inverse = direction == Direction::Inverse;
        let scale = normalization
            .scale_factor(direction, self.len)
            .map(S::scale_from_f64)
            .unwrap_or(S::ONE_SCALE);

        let key = OwnedIcbKey {
            op_tag: u32::from(inverse),
            batch,
            flags: norm_tag(normalization),
        };

        // SAFETY: `self.icb_cache` is declared FIRST in `MetalFftPlan`, and every plan-owned
        // constant buffer in `self.kind` (and any nested sub-plans) is heap-pinned in `Box`.
        unsafe {
            let mut host_data = data;
            self.icb_cache.execute_owned(
                self.ctx,
                key,
                [data_bytes, sb, 0],
                &mut host_data,
                |bufs, rec| {
                    let data_buf = bufs[0].expect("allocated data buffer");
                    self.encode_passes(
                        GraphBuffer::External(data_buf),
                        0,
                        bufs[1].map(GraphBuffer::External),
                        0,
                        batch,
                        inverse,
                        scale,
                        rec,
                    )
                },
                |host, bufs| {
                    S::upload_complex(host, bufs[0].as_deref_mut().expect("data buffer"));
                },
                |host, bufs| {
                    S::download_complex(bufs[0].as_deref().expect("data buffer"), host);
                },
            )
        }
    }

    /// Execute a single in-place forward GPU FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len() != self.len()` or on size overflow, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn forward_in_place(&self, data: &mut [Complex<S>]) -> Result<(), MetalFftError> {
        if data.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: data.len(),
            }
            .into());
        }

        self.process_batch(data, Direction::Forward, Normalization::Unnormalized)
    }

    /// Execute a single unnormalized in-place inverse GPU FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len() != self.len()` or on size overflow, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_in_place(&self, data: &mut [Complex<S>]) -> Result<(), MetalFftError> {
        if data.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: data.len(),
            }
            .into());
        }

        self.process_batch(data, Direction::Inverse, Normalization::Unnormalized)
    }

    /// Execute a single `1 / N`-scaled in-place inverse GPU FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len() != self.len()` or on size overflow, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_normalized_in_place(
        &self,
        data: &mut [Complex<S>],
    ) -> Result<(), MetalFftError> {
        if data.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: data.len(),
            }
            .into());
        }

        self.process_batch(data, Direction::Inverse, Normalization::Normalized)
    }

    /// Convenience allocating forward GPU FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len() != self.len()` or on size overflow, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn forward(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = input.to_vec();
        self.forward_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience allocating unnormalized inverse GPU FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len() != self.len()` or on size overflow, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = input.to_vec();
        self.inverse_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience allocating `1 / N`-scaled inverse GPU FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len() != self.len()` or on size overflow, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_normalized(
        &self,
        input: &[Complex<S>],
    ) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = input.to_vec();
        self.inverse_normalized_in_place(&mut out)?;
        Ok(out)
    }
}
