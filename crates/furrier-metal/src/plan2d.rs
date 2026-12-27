//! Generic 2D complex-to-complex (`MetalFftPlan2D<S>`) and real-to-complex
//! (`MetalRfftPlan2D<S>`) Apple Silicon Metal GPU FFT plans for FP32 (`f32`) and
//! ~48-bit double-single (`f64`).

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::Complex;
use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use furrier_core::{Direction, FftError, Normalization};

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph, PreparedMetalGraph};
use crate::msl::MetalFftKernels;
use crate::plan1d::{
    MetalFftPlan, OwnedIcbKey, PassRecorder, PlanIcbCache, SUB_BUFFER_ALIGN, checked_align_up,
    encode_transpose, norm_tag, to_u32,
};
use crate::rfft::MetalRfftPlan;
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

/// Apple Silicon Metal GPU 2D complex-to-complex FFT plan.
///
/// Generic over [`MetalScalar`] (`f32` native FP32 or `f64` ~48-bit double-single).
/// Runs row FFTs, tiled shared-memory 2D transpose, column FFTs, and final transpose
/// inside a single `MTLCommandBuffer`.
pub struct MetalFftPlan2D<S: MetalScalar> {
    /// Declared FIRST so cached hardware ICBs drop before plan-owned subplan buffers.
    icb_cache: PlanIcbCache,
    rows: usize,
    cols: usize,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    row_plan: MetalFftPlan<S>,
    col_plan: MetalFftPlan<S>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalFftPlan2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalFftPlan2D")
            .field("scalar", &S::LABEL)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .finish()
    }
}

impl<S: MetalScalar> MetalFftPlan2D<S> {
    /// Construct a 2D GPU FFT plan for `rows >= 1, cols >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `rows == 0`, `cols == 0`, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `rows * cols` (or an internal FFT length) exceeds
    /// `u32::MAX`, or [`MetalFftError::Metal`] if the Metal device, compute pipelines, or
    /// twiddle buffers are unavailable or fail to initialize.
    pub fn new(rows: usize, cols: usize) -> Result<Self, MetalFftError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let total = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_core(kernels)?;
        let row_plan = MetalFftPlan::<S>::new(cols)?;
        let col_plan = MetalFftPlan::<S>::new(rows)?;

        Ok(Self {
            icb_cache: PlanIcbCache::new(),
            rows,
            cols,
            ctx,
            kernels,
            row_plan,
            col_plan,
            _scalar: PhantomData,
        })
    }

    /// Returns `true` when this 2D plan replays via a hardware Metal Indirect Command Buffer.
    #[must_use]
    #[inline]
    pub fn uses_indirect_command_buffer(&self) -> bool {
        if self.rows == 1 {
            return self.row_plan.uses_indirect_command_buffer();
        }

        if self.cols == 1 {
            return self.col_plan.uses_indirect_command_buffer();
        }

        self.icb_cache.uses_indirect_command_buffer(self.kernels)
    }

    /// Grid dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 {
            return Ok(0);
        }

        if self.rows == 1 {
            return self.row_plan.checked_scratch_bytes(batch);
        }

        if self.cols == 1 {
            return self.col_plan.checked_scratch_bytes(batch);
        }

        let raw = batch
            .checked_mul(self.rows)
            .and_then(|v| v.checked_mul(self.cols))
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let trans_bytes = checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let row_b = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
        let col_b = batch.checked_mul(self.cols).ok_or(FftError::SizeOverflow)?;
        let inner = self
            .row_plan
            .checked_scratch_bytes(row_b)?
            .max(self.col_plan.checked_scratch_bytes(col_b)?);

        trans_bytes
            .checked_add(inner)
            .ok_or(FftError::SizeOverflow.into())
    }

    /// Required scratch buffer size in bytes for [`Self::process_shared`] on `batch` grids.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Record an in-place batched 2D complex GPU FFT into `graph` for deferred
    /// single-command-buffer execution.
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

        if self.rows == 1 {
            return self.row_plan.encode_shared(
                data,
                scratch,
                batch,
                direction,
                normalization,
                graph,
            );
        }

        if self.cols == 1 {
            return self.col_plan.encode_shared(
                data,
                scratch,
                batch,
                direction,
                normalization,
                graph,
            );
        }

        let data_buf = data.into();
        let mat_len = self.rows * self.cols;
        let total = batch.checked_mul(mat_len).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let need_data = total
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if data_buf.logical_bytes() < need_data {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalFftPlan2D data".into(),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_buf = graph
            .resolve_scratch(scratch.into(), need_scratch, &[data_buf], "MetalFftPlan2D")?
            .expect("MetalFftPlan2D with rows > 1 && cols > 1 requires scratch");

        let trans_bytes =
            checked_align_up(need_data, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_off = trans_bytes;
        let inner_buf = (need_scratch > trans_bytes).then_some(scratch_buf);

        let inverse = direction == Direction::Inverse;
        let col_scale = normalization
            .scale_factor(direction, mat_len)
            .map(S::scale_from_f64)
            .unwrap_or(S::ONE_SCALE);
        let trans_pipe = S::pipe_transpose_2d(self.kernels);
        let rec = graph.recorder_mut();

        self.row_plan.encode_passes(
            data_buf,
            0,
            inner_buf,
            inner_off,
            batch * self.rows,
            inverse,
            S::ONE_SCALE,
            rec,
        )?;

        encode_transpose(
            trans_pipe,
            data_buf,
            0,
            scratch_buf,
            0,
            self.rows,
            self.cols,
            batch,
            rec,
        )?;

        self.col_plan.encode_passes(
            scratch_buf,
            0,
            inner_buf,
            inner_off,
            batch * self.cols,
            inverse,
            col_scale,
            rec,
        )?;

        encode_transpose(
            trans_pipe,
            scratch_buf,
            0,
            data_buf,
            0,
            self.cols,
            self.rows,
            batch,
            rec,
        )?;

        Ok(())
    }

    /// Pre-encode this batched 2D complex FFT over caller-owned [`SharedMetalBuffer`]s into a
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
        if self.rows == 1 {
            return self
                .row_plan
                .prepare_shared(data, scratch, batch, direction, normalization);
        }

        if self.cols == 1 {
            return self
                .col_plan
                .prepare_shared(data, scratch, batch, direction, normalization);
        }

        let mut rec = PassRecorder::new();

        if batch > 0 {
            let mat_len = self.rows * self.cols;
            let total = batch.checked_mul(mat_len).ok_or(FftError::SizeOverflow)?;
            let _ = to_u32(total)?;
            let need_data = total
                .checked_mul(S::COMPLEX_BYTES)
                .ok_or(FftError::SizeOverflow)?;

            if data.logical_bytes() < need_data {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalFftPlan2D data".into(),
                }
                .into());
            }

            let need_scratch = self.checked_scratch_bytes(batch)?;
            let Some(scratch_ref) = scratch else {
                return Err(MetalError::InvalidArgument {
                    message: "MetalFftPlan2D requires a scratch SharedMetalBuffer".into(),
                }
                .into());
            };

            if scratch_ref.logical_bytes() < need_scratch {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalFftPlan2D scratch".into(),
                }
                .into());
            }

            let trans_bytes =
                checked_align_up(need_data, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
            let inner_off = trans_bytes;
            let data_buf = GraphBuffer::External(data);
            let scratch_buf = GraphBuffer::External(scratch_ref);
            let inner_buf = (need_scratch > trans_bytes).then_some(scratch_buf);

            let inverse = direction == Direction::Inverse;
            let col_scale = normalization
                .scale_factor(direction, mat_len)
                .map(S::scale_from_f64)
                .unwrap_or(S::ONE_SCALE);
            let trans_pipe = S::pipe_transpose_2d(self.kernels);

            self.row_plan.encode_passes(
                data_buf,
                0,
                inner_buf,
                inner_off,
                batch * self.rows,
                inverse,
                S::ONE_SCALE,
                &mut rec,
            )?;

            encode_transpose(
                trans_pipe,
                data_buf,
                0,
                scratch_buf,
                0,
                self.rows,
                self.cols,
                batch,
                &mut rec,
            )?;

            self.col_plan.encode_passes(
                scratch_buf,
                0,
                inner_buf,
                inner_off,
                batch * self.cols,
                inverse,
                col_scale,
                &mut rec,
            )?;

            encode_transpose(
                trans_pipe,
                scratch_buf,
                0,
                data_buf,
                0,
                self.cols,
                self.rows,
                batch,
                &mut rec,
            )?;
        }

        let passes = rec.prepare_with_arena(self.ctx, None)?;
        Ok(PreparedMetalGraph::from_passes(passes))
    }

    /// Execute a batched 2D complex FFT in place directly on Unified-Memory [`SharedMetalBuffer`]s.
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
        if batch == 0 {
            return Ok(());
        }

        if self.rows == 1 {
            return self
                .row_plan
                .process_shared(data, scratch, batch, direction, normalization);
        }

        if self.cols == 1 {
            return self
                .col_plan
                .process_shared(data, scratch, batch, direction, normalization);
        }

        let mat_len = self.rows * self.cols;
        let total = batch.checked_mul(mat_len).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let need_data = total
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if data.logical_bytes() < need_data {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalFftPlan2D data".into(),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let Some(scratch_ref) = scratch.as_deref() else {
            return Err(MetalError::InvalidArgument {
                message: "MetalFftPlan2D requires a scratch SharedMetalBuffer".into(),
            }
            .into());
        };

        if scratch_ref.logical_bytes() < need_scratch {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalFftPlan2D scratch".into(),
            }
            .into());
        }

        let trans_bytes =
            checked_align_up(need_data, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_off = trans_bytes;
        let data_ref: &SharedMetalBuffer = &*data;
        let data_buf = GraphBuffer::External(data_ref);
        let scratch_buf = GraphBuffer::External(scratch_ref);
        let inner_buf = (need_scratch > trans_bytes).then_some(scratch_buf);

        let inverse = direction == Direction::Inverse;
        let col_scale = normalization
            .scale_factor(direction, mat_len)
            .map(S::scale_from_f64)
            .unwrap_or(S::ONE_SCALE);
        let trans_pipe = S::pipe_transpose_2d(self.kernels);

        let mut rec = PassRecorder::new();

        self.row_plan.encode_passes(
            data_buf,
            0,
            inner_buf,
            inner_off,
            batch * self.rows,
            inverse,
            S::ONE_SCALE,
            &mut rec,
        )?;

        encode_transpose(
            trans_pipe,
            data_buf,
            0,
            scratch_buf,
            0,
            self.rows,
            self.cols,
            batch,
            &mut rec,
        )?;

        self.col_plan.encode_passes(
            scratch_buf,
            0,
            inner_buf,
            inner_off,
            batch * self.cols,
            inverse,
            col_scale,
            &mut rec,
        )?;

        encode_transpose(
            trans_pipe,
            scratch_buf,
            0,
            data_buf,
            0,
            self.cols,
            self.rows,
            batch,
            &mut rec,
        )?;

        // SAFETY: `data` and `scratch` are exclusively borrowed and verified large enough.
        unsafe { rec.execute(self.ctx)? };
        Ok(())
    }

    /// Execute a batched 2D complex FFT reusing pooled Unified-Memory buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len()` is not a multiple of `rows * cols` or size
    /// calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed
    /// `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process_batch_with(
        &self,
        data: &mut [Complex<S>],
        direction: Direction,
        normalization: Normalization,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let mat_len = self.rows * self.cols;
        if !data.len().is_multiple_of(mat_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: mat_len,
                actual: data.len(),
            }
            .into());
        }

        let batch = data.len() / mat_len;
        if batch == 0 {
            return Ok(());
        }

        let data_bytes = data
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let (gpu_data, scratch) = workspace.acquire_primary_and_scratch(data_bytes, sb)?;

        S::upload_complex(data, gpu_data);
        self.process_shared(gpu_data, scratch, batch, direction, normalization)?;
        S::download_complex(gpu_data, data);

        Ok(())
    }

    /// Execute a single in-place forward 2D GPU FFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len() != rows * cols` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn forward_in_place_with(
        &self,
        data: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let mat_len = self.rows * self.cols;
        if data.len() != mat_len {
            return Err(FftError::LengthMismatch {
                expected: mat_len,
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

    /// Execute a single unnormalized in-place inverse 2D GPU FFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len() != rows * cols` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_in_place_with(
        &self,
        data: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let mat_len = self.rows * self.cols;
        if data.len() != mat_len {
            return Err(FftError::LengthMismatch {
                expected: mat_len,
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

    /// Execute a single `1 / (rows * cols)`-scaled in-place inverse 2D GPU FFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len() != rows * cols` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_normalized_in_place_with(
        &self,
        data: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let mat_len = self.rows * self.cols;
        if data.len() != mat_len {
            return Err(FftError::LengthMismatch {
                expected: mat_len,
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

    /// Execute a batched 2D complex FFT (`data.len()` must be a multiple of `rows * cols`).
    ///
    /// Replays a plan-cached hardware `MTLIndirectCommandBuffer` backed by heap-pinned Unified
    /// Memory staging buffers for zero steady-state GPU or host heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len()` is not a multiple of `rows * cols` or size
    /// calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed
    /// `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process_batch(
        &self,
        data: &mut [Complex<S>],
        direction: Direction,
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        if self.rows == 1 {
            return self.row_plan.process_batch(data, direction, normalization);
        }

        if self.cols == 1 {
            return self.col_plan.process_batch(data, direction, normalization);
        }

        let mat_len = self.rows * self.cols;
        if !data.len().is_multiple_of(mat_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: mat_len,
                actual: data.len(),
            }
            .into());
        }

        let batch = data.len() / mat_len;
        if batch == 0 {
            return Ok(());
        }

        let total = batch.checked_mul(mat_len).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let data_bytes = total
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;
        let trans_bytes =
            checked_align_up(data_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_off = trans_bytes;

        let inverse = direction == Direction::Inverse;
        let col_scale = normalization
            .scale_factor(direction, mat_len)
            .map(S::scale_from_f64)
            .unwrap_or(S::ONE_SCALE);
        let trans_pipe = S::pipe_transpose_2d(self.kernels);

        let key = OwnedIcbKey {
            op_tag: u32::from(inverse),
            batch,
            flags: norm_tag(normalization),
        };

        // SAFETY: `self.icb_cache` is declared FIRST in `MetalFftPlan2D`, and every constant GPU
        // buffer inside `self.row_plan` and `self.col_plan` is heap-pinned in `Box`.
        unsafe {
            let mut host_data = data;
            self.icb_cache.execute_owned(
                self.ctx,
                key,
                [data_bytes, need_scratch, 0],
                &mut host_data,
                |bufs, rec| {
                    let data_buf = GraphBuffer::External(bufs[0].expect("allocated data buffer"));
                    let scratch_buf =
                        GraphBuffer::External(bufs[1].expect("allocated scratch buffer"));
                    let inner_buf = (need_scratch > trans_bytes).then_some(scratch_buf);

                    self.row_plan.encode_passes(
                        data_buf,
                        0,
                        inner_buf,
                        inner_off,
                        batch * self.rows,
                        inverse,
                        S::ONE_SCALE,
                        rec,
                    )?;

                    encode_transpose(
                        trans_pipe,
                        data_buf,
                        0,
                        scratch_buf,
                        0,
                        self.rows,
                        self.cols,
                        batch,
                        rec,
                    )?;

                    self.col_plan.encode_passes(
                        scratch_buf,
                        0,
                        inner_buf,
                        inner_off,
                        batch * self.cols,
                        inverse,
                        col_scale,
                        rec,
                    )?;

                    encode_transpose(
                        trans_pipe,
                        scratch_buf,
                        0,
                        data_buf,
                        0,
                        self.cols,
                        self.rows,
                        batch,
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

    /// Execute a single in-place forward 2D GPU FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len() != rows * cols` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn forward_in_place(&self, data: &mut [Complex<S>]) -> Result<(), MetalFftError> {
        let mat_len = self.rows * self.cols;
        if data.len() != mat_len {
            return Err(FftError::LengthMismatch {
                expected: mat_len,
                actual: data.len(),
            }
            .into());
        }

        self.process_batch(data, Direction::Forward, Normalization::Unnormalized)
    }

    /// Execute a single unnormalized in-place inverse 2D GPU FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len() != rows * cols` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_in_place(&self, data: &mut [Complex<S>]) -> Result<(), MetalFftError> {
        let mat_len = self.rows * self.cols;
        if data.len() != mat_len {
            return Err(FftError::LengthMismatch {
                expected: mat_len,
                actual: data.len(),
            }
            .into());
        }

        self.process_batch(data, Direction::Inverse, Normalization::Unnormalized)
    }

    /// Execute a single `1 / (rows * cols)`-scaled in-place inverse 2D GPU FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len() != rows * cols` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_normalized_in_place(
        &self,
        data: &mut [Complex<S>],
    ) -> Result<(), MetalFftError> {
        let mat_len = self.rows * self.cols;
        if data.len() != mat_len {
            return Err(FftError::LengthMismatch {
                expected: mat_len,
                actual: data.len(),
            }
            .into());
        }

        self.process_batch(data, Direction::Inverse, Normalization::Normalized)
    }

    /// Convenience allocating forward 2D GPU FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len() != rows * cols` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn forward(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = input.to_vec();
        self.forward_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience allocating unnormalized inverse 2D GPU FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len() != rows * cols` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = input.to_vec();
        self.inverse_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience allocating `1 / (rows * cols)`-scaled inverse 2D GPU FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len() != rows * cols` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_normalized(
        &self,
        input: &[Complex<S>],
    ) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = input.to_vec();
        self.inverse_normalized_in_place(&mut out)?;
        Ok(out)
    }
}

/// Apple Silicon Metal GPU 2D & batched real-to-complex FFT plan.
///
/// Generic over [`MetalScalar`] (`f32` native FP32 or `f64` ~48-bit double-single).
/// Transforms row-major `batch x rows x cols` real inputs to `batch x rows x (cols / 2 + 1)`
/// Hermitian complex spectra (and back) in a single `MTLCommandBuffer`.
pub struct MetalRfftPlan2D<S: MetalScalar> {
    rows: usize,
    cols: usize,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    row_plan: MetalRfftPlan<S>,
    col_plan: MetalFftPlan<S>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalRfftPlan2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalRfftPlan2D")
            .field("scalar", &S::LABEL)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .finish()
    }
}

impl<S: MetalScalar> MetalRfftPlan2D<S> {
    /// Construct a 2D GPU real-to-complex FFT plan for `rows >= 1, cols >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `rows == 0`, `cols == 0`, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `rows * cols` (or an internal FFT length) exceeds
    /// `u32::MAX`, or [`MetalFftError::Metal`] if the Metal device, compute pipelines, or
    /// twiddle buffers are unavailable or fail to initialize.
    pub fn new(rows: usize, cols: usize) -> Result<Self, MetalFftError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let total = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_core(kernels)?;
        let row_plan = MetalRfftPlan::<S>::new(cols)?;
        let col_plan = MetalFftPlan::<S>::new(rows)?;

        Ok(Self {
            rows,
            cols,
            ctx,
            kernels,
            row_plan,
            col_plan,
            _scalar: PhantomData,
        })
    }

    /// Spatial real dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Complex spectrum dimensions `(rows, cols / 2 + 1)`.
    #[must_use]
    #[inline]
    pub fn spectrum_shape(&self) -> (usize, usize) {
        (self.rows, self.row_plan.spectrum_len())
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 {
            return Ok(0);
        }

        if self.rows == 1 {
            return self.row_plan.checked_scratch_bytes(batch);
        }

        let spec_cols = self.row_plan.spectrum_len();
        let raw = batch
            .checked_mul(self.rows)
            .and_then(|v| v.checked_mul(spec_cols))
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let trans_bytes = checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let row_b = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
        let col_b = batch.checked_mul(spec_cols).ok_or(FftError::SizeOverflow)?;
        let inner = self
            .row_plan
            .checked_scratch_bytes(row_b)?
            .max(self.col_plan.checked_scratch_bytes(col_b)?);

        trans_bytes
            .checked_add(inner)
            .ok_or(FftError::SizeOverflow.into())
    }

    /// Required scratch buffer size in bytes for [`Self::forward_shared`] and
    /// [`Self::inverse_shared`] on `batch` grids.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Encode batched forward 2D RFFT passes with explicit byte offsets on all buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_forward_at<'b>(
        &'b self,
        real_work: GraphBuffer<'b>,
        real_offset: usize,
        spectrum: GraphBuffer<'b>,
        spec_offset: usize,
        scratch: Option<GraphBuffer<'b>>,
        scratch_offset: usize,
        batch: usize,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        if self.rows == 1 {
            return self.row_plan.encode_forward_at(
                real_work,
                real_offset,
                spectrum,
                spec_offset,
                scratch,
                scratch_offset,
                batch,
                rec,
            );
        }

        let real_len = self.rows * self.cols;
        let spec_cols = self.row_plan.spectrum_len();
        let spec_len = self.rows * spec_cols;
        let total_real = batch.checked_mul(real_len).ok_or(FftError::SizeOverflow)?;
        let total_spec = batch.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_real)?;
        let _ = to_u32(total_spec)?;

        let need_spec = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_buf = scratch.ok_or_else(|| MetalError::InvalidArgument {
            message: "MetalRfftPlan2D requires a scratch SharedMetalBuffer".into(),
        })?;

        let trans_bytes =
            checked_align_up(need_spec, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_off = scratch_offset
            .checked_add(trans_bytes)
            .ok_or(FftError::SizeOverflow)?;
        let inner_buf = (need_scratch > trans_bytes).then_some(scratch_buf);
        let trans_pipe = S::pipe_transpose_2d(self.kernels);

        self.row_plan.encode_forward_at(
            real_work,
            real_offset,
            spectrum,
            spec_offset,
            inner_buf,
            inner_off,
            batch * self.rows,
            rec,
        )?;

        encode_transpose(
            trans_pipe,
            spectrum,
            spec_offset,
            scratch_buf,
            scratch_offset,
            self.rows,
            spec_cols,
            batch,
            rec,
        )?;

        self.col_plan.encode_passes(
            scratch_buf,
            scratch_offset,
            inner_buf,
            inner_off,
            batch * spec_cols,
            false,
            S::ONE_SCALE,
            rec,
        )?;

        encode_transpose(
            trans_pipe,
            scratch_buf,
            scratch_offset,
            spectrum,
            spec_offset,
            spec_cols,
            self.rows,
            batch,
            rec,
        )?;

        Ok(())
    }

    /// Encode batched inverse 2D RFFT passes with explicit byte offsets on all buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_inverse_at<'b>(
        &'b self,
        spectrum_work: GraphBuffer<'b>,
        spec_offset: usize,
        real_out: GraphBuffer<'b>,
        real_offset: usize,
        scratch: Option<GraphBuffer<'b>>,
        scratch_offset: usize,
        batch: usize,
        scale: [f32; 2],
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        if self.rows == 1 {
            return self.row_plan.encode_inverse_at(
                spectrum_work,
                spec_offset,
                real_out,
                real_offset,
                scratch,
                scratch_offset,
                batch,
                scale,
                rec,
            );
        }

        let real_len = self.rows * self.cols;
        let spec_cols = self.row_plan.spectrum_len();
        let spec_len = self.rows * spec_cols;
        let total_real = batch.checked_mul(real_len).ok_or(FftError::SizeOverflow)?;
        let total_spec = batch.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_real)?;
        let _ = to_u32(total_spec)?;

        let need_spec = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_buf = scratch.ok_or_else(|| MetalError::InvalidArgument {
            message: "MetalRfftPlan2D requires a scratch SharedMetalBuffer".into(),
        })?;

        let trans_bytes =
            checked_align_up(need_spec, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_off = scratch_offset
            .checked_add(trans_bytes)
            .ok_or(FftError::SizeOverflow)?;
        let inner_buf = (need_scratch > trans_bytes).then_some(scratch_buf);
        let trans_pipe = S::pipe_transpose_2d(self.kernels);

        encode_transpose(
            trans_pipe,
            spectrum_work,
            spec_offset,
            scratch_buf,
            scratch_offset,
            self.rows,
            spec_cols,
            batch,
            rec,
        )?;

        self.col_plan.encode_passes(
            scratch_buf,
            scratch_offset,
            inner_buf,
            inner_off,
            batch * spec_cols,
            true,
            S::ONE_SCALE,
            rec,
        )?;

        encode_transpose(
            trans_pipe,
            scratch_buf,
            scratch_offset,
            spectrum_work,
            spec_offset,
            spec_cols,
            self.rows,
            batch,
            rec,
        )?;

        self.row_plan.encode_inverse_at(
            spectrum_work,
            spec_offset,
            real_out,
            real_offset,
            inner_buf,
            inner_off,
            batch * self.rows,
            scale,
            rec,
        )?;

        Ok(())
    }

    /// Record a batched forward 2D GPU RFFT into `graph` for deferred single-command-buffer
    /// execution.
    ///
    /// For non-SRAM even `cols`, `real_work` is overwritten in place during row RFFTs.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers alias, are too small, belong to a different graph,
    /// or required scratch is missing.
    pub fn encode_forward_shared<'b>(
        &'b self,
        real_work: impl Into<GraphBuffer<'b>>,
        spectrum: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        if self.rows == 1 {
            return self
                .row_plan
                .encode_forward_shared(real_work, spectrum, scratch, batch, graph);
        }

        let real_buf = real_work.into();
        let spec_buf = spectrum.into();

        if real_buf.same_backing(spec_buf) {
            return Err(MetalError::InvalidArgument {
                message: "MetalRfftPlan2D real_work and spectrum buffers must be distinct".into(),
            }
            .into());
        }

        let real_len = self.rows * self.cols;
        let spec_cols = self.row_plan.spectrum_len();
        let spec_len = self.rows * spec_cols;
        let total_real = batch.checked_mul(real_len).ok_or(FftError::SizeOverflow)?;
        let total_spec = batch.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;

        let need_real = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_spec = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if real_buf.logical_bytes() < need_real {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalRfftPlan2D real input".into(),
            }
            .into());
        }

        if spec_buf.logical_bytes() < need_spec {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalRfftPlan2D spectrum".into(),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_buf = graph
            .resolve_scratch(
                scratch.into(),
                need_scratch,
                &[real_buf, spec_buf],
                "MetalRfftPlan2D",
            )?
            .expect("MetalRfftPlan2D with rows > 1 requires scratch");

        self.encode_forward_at(
            real_buf,
            0,
            spec_buf,
            0,
            Some(scratch_buf),
            0,
            batch,
            graph.recorder_mut(),
        )
    }

    /// Record a batched inverse 2D GPU complex-to-real FFT into `graph` for deferred
    /// single-command-buffer execution.
    ///
    /// `spectrum_work` is overwritten in place during column transforms when `rows > 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers alias, are too small, belong to a different graph,
    /// or required scratch is missing.
    pub fn encode_inverse_shared<'b>(
        &'b self,
        spectrum_work: impl Into<GraphBuffer<'b>>,
        real_out: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        normalization: Normalization,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        if self.rows == 1 {
            return self.row_plan.encode_inverse_shared(
                spectrum_work,
                real_out,
                scratch,
                batch,
                normalization,
                graph,
            );
        }

        let spec_buf = spectrum_work.into();
        let real_buf = real_out.into();

        if spec_buf.same_backing(real_buf) {
            return Err(MetalError::InvalidArgument {
                message: "MetalRfftPlan2D spectrum_work and real_out buffers must be distinct"
                    .into(),
            }
            .into());
        }

        let real_len = self.rows * self.cols;
        let spec_cols = self.row_plan.spectrum_len();
        let spec_len = self.rows * spec_cols;
        let total_real = batch.checked_mul(real_len).ok_or(FftError::SizeOverflow)?;
        let total_spec = batch.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;

        let need_spec = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_real = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if spec_buf.logical_bytes() < need_spec {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalRfftPlan2D spectrum input".into(),
            }
            .into());
        }

        if real_buf.logical_bytes() < need_real {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalRfftPlan2D real output".into(),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_buf = graph
            .resolve_scratch(
                scratch.into(),
                need_scratch,
                &[spec_buf, real_buf],
                "MetalRfftPlan2D",
            )?
            .expect("MetalRfftPlan2D with rows > 1 requires scratch");

        let scale = normalization
            .scale_factor(Direction::Inverse, real_len)
            .map(S::scale_from_f64)
            .unwrap_or(S::ONE_SCALE);

        self.encode_inverse_at(
            spec_buf,
            0,
            real_buf,
            0,
            Some(scratch_buf),
            0,
            batch,
            scale,
            graph.recorder_mut(),
        )
    }

    /// Batched forward 2D GPU RFFT directly on Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small, required scratch is missing, or Metal command-buffer execution fails.
    pub fn forward_shared(
        &self,
        real_work: &mut SharedMetalBuffer,
        spectrum: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_forward_shared(real_work, spectrum, scratch.as_deref(), batch, &mut graph)?;

        // SAFETY: Buffers are exclusively borrowed and verified large enough.
        unsafe { graph.execute() }
    }

    /// Batched inverse 2D GPU complex-to-real FFT directly on Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small, required scratch is missing, or Metal command-buffer execution fails.
    pub fn inverse_shared(
        &self,
        spectrum_work: &mut SharedMetalBuffer,
        real_out: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_inverse_shared(
            spectrum_work,
            real_out,
            scratch.as_deref(),
            batch,
            normalization,
            &mut graph,
        )?;

        // SAFETY: Buffers are exclusively borrowed and verified large enough.
        unsafe { graph.execute() }
    }

    /// Batched forward 2D GPU RFFT reusing pooled Unified-Memory buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len()` is not a multiple of `rows * cols`,
    /// `output.len()` does not match `batch * rows * (cols / 2 + 1)`, or size calculations
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn forward_batch_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let real_len = self.rows * self.cols;
        let spec_len = self.rows * self.row_plan.spectrum_len();

        if !input.len().is_multiple_of(real_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: real_len,
                actual: input.len(),
            }
            .into());
        }

        let batch = input.len() / real_len;
        let expected_out = batch.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;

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

        let real_bytes = input
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes = output
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let (real_buf, spec_buf, scratch) =
            workspace.acquire_io_and_scratch(real_bytes, spec_bytes, sb)?;

        S::upload_real(input, real_buf);
        self.forward_shared(real_buf, spec_buf, scratch, batch)?;
        S::download_complex(spec_buf, output);

        Ok(())
    }

    /// Batched inverse 2D GPU complex-to-real FFT reusing pooled buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `spectra.len()` is not a multiple of
    /// `rows * (cols / 2 + 1)`, `output.len()` does not match `batch * rows * cols`, or size
    /// calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed
    /// `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_batch_with(
        &self,
        spectra: &[Complex<S>],
        output: &mut [S],
        normalization: Normalization,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let real_len = self.rows * self.cols;
        let spec_len = self.rows * self.row_plan.spectrum_len();

        if !spectra.len().is_multiple_of(spec_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: spec_len,
                actual: spectra.len(),
            }
            .into());
        }

        let batch = spectra.len() / spec_len;
        let expected_out = batch.checked_mul(real_len).ok_or(FftError::SizeOverflow)?;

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

        let spec_bytes = spectra
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let real_bytes = output
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let (spec_buf, real_buf, scratch) =
            workspace.acquire_io_and_scratch(spec_bytes, real_bytes, sb)?;

        S::upload_complex(spectra, spec_buf);
        self.inverse_shared(spec_buf, real_buf, scratch, batch, normalization)?;
        S::download_real(real_buf, output);

        Ok(())
    }

    /// Batched forward 2D GPU real-to-complex FFT (`input.len() == batch * rows * cols`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input` or `output` lengths are mismatched or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn forward_batch(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
    ) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.forward_batch_with(input, output, &mut ws)
    }

    /// Batched inverse 2D GPU complex-to-real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `spectra` or `output` lengths are mismatched or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_batch(
        &self,
        spectra: &[Complex<S>],
        output: &mut [S],
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.inverse_batch_with(spectra, output, normalization, &mut ws)
    }

    /// Forward 2D GPU real-to-complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len() != rows * cols` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn forward(&self, input: &[S]) -> Result<Vec<Complex<S>>, MetalFftError> {
        let real_len = self.rows * self.cols;
        let spec_len = self.rows * self.row_plan.spectrum_len();

        if input.len() != real_len {
            return Err(FftError::LengthMismatch {
                expected: real_len,
                actual: input.len(),
            }
            .into());
        }

        let mut out = vec![Complex::new(S::ZERO, S::ZERO); spec_len];
        self.forward_batch(input, &mut out)?;
        Ok(out)
    }

    /// Unnormalized inverse 2D GPU complex-to-real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `spectrum.len() != rows * (cols / 2 + 1)` or on size
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed
    /// `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse(&self, spectrum: &[Complex<S>]) -> Result<Vec<S>, MetalFftError> {
        let real_len = self.rows * self.cols;
        let spec_len = self.rows * self.row_plan.spectrum_len();

        if spectrum.len() != spec_len {
            return Err(FftError::LengthMismatch {
                expected: spec_len,
                actual: spectrum.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; real_len];
        self.inverse_batch(spectrum, &mut out, Normalization::Unnormalized)?;
        Ok(out)
    }

    /// Normalized (`1 / (rows * cols)`) inverse 2D GPU complex-to-real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `spectrum.len() != rows * (cols / 2 + 1)` or on size
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed
    /// `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_normalized(&self, spectrum: &[Complex<S>]) -> Result<Vec<S>, MetalFftError> {
        let real_len = self.rows * self.cols;
        let spec_len = self.rows * self.row_plan.spectrum_len();

        if spectrum.len() != spec_len {
            return Err(FftError::LengthMismatch {
                expected: spec_len,
                actual: spectrum.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; real_len];
        self.inverse_batch(spectrum, &mut out, Normalization::Normalized)?;
        Ok(out)
    }
}
