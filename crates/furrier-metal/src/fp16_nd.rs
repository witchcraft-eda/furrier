//! Apple Silicon Metal GPU 2D and 3D `FP16` (`half2`) complex FFT plans
//! ([`MetalFftPlan2dF16`] and [`MetalFftPlan3dF16`]).
//!
//! Composes single-pass 32 KiB threadgroup-SRAM `FP16` 1D FFTs (`MetalFftPlanF16`, power-of-two
//! axes up to `8192`) with bank-conflict-free 16×16 tiled `half2` transposes inside a single
//! `MTLCommandBuffer` (or pre-encoded hardware `MTLIndirectCommandBuffer` via
//! [`MetalFftPlan2dF16::prepare_shared`] / [`MetalFftPlan3dF16::prepare_shared`]).

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;

use broomstick_complex::Complex32;
use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use furrier_core::{Direction, FftError, Normalization};

use crate::MetalFftError;
use crate::fp16::{ComplexF16, METAL_FP16_MAX_FFT_LEN, MetalFftPlanF16};
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph, PreparedMetalGraph};
use crate::msl::{MetalFftKernels, ScaleCopyParams};
use crate::plan1d::{
    ParamBox, PassBufferBinding, PassRecorder, SUB_BUFFER_ALIGN, checked_align_up,
    encode_transpose, to_u32,
};
use crate::workspace::MetalWorkspace;

fn validate_fp16_axis(dim: usize, label: &str) -> Result<(), MetalFftError> {
    if dim == 0 {
        return Err(FftError::ZeroLength.into());
    }

    if !dim.is_power_of_two() || dim > METAL_FP16_MAX_FFT_LEN {
        return Err(MetalFftError::UnsupportedTransform {
            message: format!(
                "{label} requires power-of-two axis in 1..={METAL_FP16_MAX_FFT_LEN}, got {dim}"
            ),
        });
    }

    Ok(())
}

// ============================================================================
// MetalFftPlan2dF16: 2D & Batched FP16 (`half2`) Complex FFT
// ============================================================================

/// Apple Silicon Metal GPU 2D & batched `FP16` (`half2`) complex-to-complex FFT plan over
/// row-major `(rows, cols)` matrices with power-of-two axes in `1..=8192`.
///
/// Computes butterflies in FP32 registers while storing complex samples as 4-byte `half2` in
/// threadgroup SRAM and Unified Memory, doubling bandwidth relative to FP32.
pub struct MetalFftPlan2dF16 {
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    rows: usize,
    cols: usize,
    row_plan: Option<MetalFftPlanF16>,
    col_plan: Option<MetalFftPlanF16>,
}

impl fmt::Debug for MetalFftPlan2dF16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalFftPlan2dF16")
            .field("shape", &(self.rows, self.cols))
            .finish()
    }
}

impl MetalFftPlan2dF16 {
    /// Construct a 2D `FP16` complex GPU FFT plan on the default system Metal GPU for power-of-two
    /// `(rows, cols)` with `1 <= rows, cols <= 8192`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on zero/overflow dimensions,
    /// [`MetalFftError::UnsupportedTransform`] if either axis is not a power of two in `1..=8192`,
    /// [`MetalFftError::ExceedsGpuLimit`] if `rows * cols > u32::MAX`, or [`MetalFftError::Metal`]
    /// if Metal initialization fails.
    pub fn new(rows: usize, cols: usize) -> Result<Self, MetalFftError> {
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        Self::with_context(ctx, rows, cols)
    }

    /// Construct a 2D `FP16` complex GPU FFT plan on an explicit [`MetalContext`].
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn with_context(
        ctx: &'static MetalContext,
        rows: usize,
        cols: usize,
    ) -> Result<Self, MetalFftError> {
        validate_fp16_axis(rows, "MetalFftPlan2dF16")?;
        validate_fp16_axis(cols, "MetalFftPlan2dF16")?;

        let total = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;

        let kernels = MetalFftKernels::global()?;
        let _ = kernels.fp16()?;

        let row_plan = if cols > 1 {
            Some(MetalFftPlanF16::with_context(ctx, cols)?)
        } else {
            None
        };
        let col_plan = if rows > 1 {
            Some(MetalFftPlanF16::with_context(ctx, rows)?)
        } else {
            None
        };

        Ok(Self {
            ctx,
            kernels,
            rows,
            cols,
            row_plan,
            col_plan,
        })
    }

    /// Matrix dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Total elements per 2D plane (`rows * cols`).
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub const fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    #[inline]
    const fn needs_transpose(&self) -> bool {
        self.rows > 1 && self.cols > 1
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 || !self.needs_transpose() {
            return Ok(0);
        }

        let raw = batch
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(size_of::<ComplexF16>()))
            .ok_or(FftError::SizeOverflow)?;

        checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow.into())
    }

    /// Required scratch buffer size in bytes for [`Self::encode_shared`], [`Self::prepare_shared`],
    /// and [`Self::process_shared`] on `batch` planes.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    fn encode_2d_passes<'b>(
        &'b self,
        data_buf: GraphBuffer<'b>,
        scratch_buf: Option<GraphBuffer<'b>>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        let plane = self.len();
        if batch == 0 || plane == 1 {
            return Ok(());
        }

        let final_scale = normalization
            .scale_factor(direction, plane)
            .map(|s| s as f32)
            .unwrap_or(1.0_f32);

        let trans_pipe = &self.kernels.fp16_cached().transpose_2d_f16;

        if let Some(ref rp) = self.row_plan {
            let row_scale = if self.col_plan.is_none() {
                final_scale
            } else {
                1.0_f32
            };
            let b_rows = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
            let _ = to_u32(b_rows)?;

            rp.encode_passes_scaled(data_buf, 0, b_rows, direction, row_scale, rec)?;
        }

        if let Some(ref cp) = self.col_plan {
            if self.cols > 1 {
                let Some(scr) = scratch_buf else {
                    return Err(MetalError::InvalidArgument {
                        message: "MetalFftPlan2dF16 requires a scratch SharedMetalBuffer".into(),
                    }
                    .into());
                };
                let b_cols = batch.checked_mul(self.cols).ok_or(FftError::SizeOverflow)?;
                let _ = to_u32(b_cols)?;

                encode_transpose(
                    trans_pipe, data_buf, 0, scr, 0, self.rows, self.cols, batch, rec,
                )?;
                cp.encode_passes_scaled(scr, 0, b_cols, direction, final_scale, rec)?;
                encode_transpose(
                    trans_pipe, scr, 0, data_buf, 0, self.cols, self.rows, batch, rec,
                )?;
            } else {
                let _ = to_u32(batch)?;
                cp.encode_passes_scaled(data_buf, 0, batch, direction, final_scale, rec)?;
            }
        }

        Ok(())
    }

    /// Record an in-place batched 2D `FP16` complex FFT into `graph`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on overflow, [`MetalFftError::ExceedsGpuLimit`] if batch
    /// dimensions exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers are undersized, alias,
    /// or belong to another graph.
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
        let total = batch
            .checked_mul(self.len())
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let need_data = total
            .checked_mul(size_of::<ComplexF16>())
            .ok_or(FftError::SizeOverflow)?;

        if data_buf.logical_bytes() < need_data {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalFftPlan2dF16 data".into(),
            }
            .into());
        }

        if self.len() == 1 {
            graph.validate_buffer(data_buf)?;
            return Ok(());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_ref = graph.resolve_scratch(
            scratch.into(),
            need_scratch,
            &[data_buf],
            "MetalFftPlan2dF16",
        )?;

        self.encode_2d_passes(
            data_buf,
            scratch_ref,
            batch,
            direction,
            normalization,
            graph.recorder_mut(),
        )
    }

    /// Pre-encode this batched 2D `FP16` FFT over caller-owned [`SharedMetalBuffer`]s into a
    /// lifetime-checked [`PreparedMetalGraph`] backed by a hardware `MTLIndirectCommandBuffer`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on overflow, [`MetalFftError::ExceedsGpuLimit`] if batch
    /// dimensions exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers are undersized or ICB
    /// encoding fails.
    pub fn prepare_shared<'b>(
        &'b self,
        data: &'b SharedMetalBuffer,
        scratch: Option<&'b SharedMetalBuffer>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        let mut rec = PassRecorder::new();

        if batch > 0 && self.len() > 1 {
            let total = batch
                .checked_mul(self.len())
                .ok_or(FftError::SizeOverflow)?;
            let _ = to_u32(total)?;
            let need_data = total
                .checked_mul(size_of::<ComplexF16>())
                .ok_or(FftError::SizeOverflow)?;

            if data.logical_bytes() < need_data {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalFftPlan2dF16 data".into(),
                }
                .into());
            }

            let need_scratch = self.checked_scratch_bytes(batch)?;
            let scratch_gb = if need_scratch > 0 {
                let Some(sb) = scratch else {
                    return Err(MetalError::InvalidArgument {
                        message: "MetalFftPlan2dF16 requires a scratch SharedMetalBuffer".into(),
                    }
                    .into());
                };

                if sb.logical_bytes() < need_scratch {
                    return Err(MetalError::InvalidArgument {
                        message: "SharedMetalBuffer too small for MetalFftPlan2dF16 scratch".into(),
                    }
                    .into());
                }

                Some(GraphBuffer::External(sb))
            } else {
                None
            };

            self.encode_2d_passes(
                GraphBuffer::External(data),
                scratch_gb,
                batch,
                direction,
                normalization,
                &mut rec,
            )?;
        }

        let passes = rec.prepare_with_arena(self.ctx, None)?;
        Ok(PreparedMetalGraph::from_passes(passes))
    }

    /// Execute an in-place batched 2D `FP16` FFT directly on Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::prepare_shared`].
    pub fn process_shared(
        &self,
        data: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        if batch == 0 || self.len() == 1 {
            return Ok(());
        }

        let total = batch
            .checked_mul(self.len())
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let need_data = total
            .checked_mul(size_of::<ComplexF16>())
            .ok_or(FftError::SizeOverflow)?;

        if data.logical_bytes() < need_data {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalFftPlan2dF16 data".into(),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_gb = if need_scratch > 0 {
            let Some(sb) = scratch.as_deref() else {
                return Err(MetalError::InvalidArgument {
                    message: "MetalFftPlan2dF16 requires a scratch SharedMetalBuffer".into(),
                }
                .into());
            };

            if sb.logical_bytes() < need_scratch {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalFftPlan2dF16 scratch".into(),
                }
                .into());
            }

            Some(GraphBuffer::External(sb))
        } else {
            None
        };

        let data_ref: &SharedMetalBuffer = &*data;
        let mut rec = PassRecorder::new();
        self.encode_2d_passes(
            GraphBuffer::External(data_ref),
            scratch_gb,
            batch,
            direction,
            normalization,
            &mut rec,
        )?;

        // SAFETY: `data` and `scratch` are exclusively borrowed and verified large enough.
        unsafe { rec.execute(self.ctx)? };
        Ok(())
    }

    /// Execute an in-place batched 2D `FP16` FFT on packed [`ComplexF16`] host data.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on slice length mismatch or [`MetalFftError::Metal`] on GPU
    /// allocation / dispatch failure.
    pub fn transform_batch_f16(
        &self,
        data: &mut [ComplexF16],
        batch: usize,
        direction: Direction,
        normalization: Normalization,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let total = batch
            .checked_mul(self.len())
            .ok_or(FftError::SizeOverflow)?;

        if data.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: data.len(),
            }
            .into());
        }

        if batch == 0 || self.len() == 1 {
            return Ok(());
        }

        let bytes = total
            .checked_mul(size_of::<ComplexF16>())
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let (gpu_buf, scratch) = ws.acquire_primary_and_scratch(bytes, sb)?;

        gpu_buf
            .as_mut_slice::<ComplexF16>(total)
            .copy_from_slice(data);
        self.process_shared(gpu_buf, scratch, batch, direction, normalization)?;
        data.copy_from_slice(gpu_buf.as_slice::<ComplexF16>(total));

        Ok(())
    }

    /// Execute an in-place forward batched 2D `FP16` FFT on packed [`ComplexF16`] host data.
    ///
    /// # Errors
    ///
    /// See [`Self::transform_batch_f16`].
    pub fn forward_batch_f16(
        &self,
        data: &mut [ComplexF16],
        batch: usize,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.transform_batch_f16(
            data,
            batch,
            Direction::Forward,
            Normalization::Unnormalized,
            ws,
        )
    }

    /// Execute an in-place normalized (`1 / (rows * cols)`) inverse batched 2D `FP16` FFT.
    ///
    /// # Errors
    ///
    /// See [`Self::transform_batch_f16`].
    pub fn inverse_normalized_batch_f16(
        &self,
        data: &mut [ComplexF16],
        batch: usize,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.transform_batch_f16(
            data,
            batch,
            Direction::Inverse,
            Normalization::Normalized,
            ws,
        )
    }

    /// Execute an in-place batched 2D `FP16` FFT converting [`Complex32`] slices to/from `half2`
    /// during unified-memory staging.
    ///
    /// # Errors
    ///
    /// See [`Self::transform_batch_f16`].
    pub fn transform_batch_f32(
        &self,
        data: &mut [Complex32],
        batch: usize,
        direction: Direction,
        normalization: Normalization,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let total = batch
            .checked_mul(self.len())
            .ok_or(FftError::SizeOverflow)?;

        if data.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: data.len(),
            }
            .into());
        }

        if batch == 0 || self.len() == 1 {
            return Ok(());
        }

        let bytes = total
            .checked_mul(size_of::<ComplexF16>())
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let (gpu_buf, scratch) = ws.acquire_primary_and_scratch(bytes, sb)?;

        let dst = gpu_buf.as_mut_slice::<ComplexF16>(total);
        for (d, &s) in dst.iter_mut().zip(data.iter()) {
            *d = ComplexF16::from_complex32(s);
        }

        self.process_shared(gpu_buf, scratch, batch, direction, normalization)?;

        let src = gpu_buf.as_slice::<ComplexF16>(total);
        for (d, &s) in data.iter_mut().zip(src.iter()) {
            *d = s.to_complex32();
        }

        Ok(())
    }
}

// ============================================================================
// MetalFftPlan3dF16: 3D & Batched FP16 (`half2`) Complex FFT
// ============================================================================

/// Apple Silicon Metal GPU 3D & batched `FP16` (`half2`) complex-to-complex FFT plan over
/// row-major `(d0, d1, d2)` volumes with power-of-two axes in `1..=8192`.
///
/// Uses a fast 3-cyclic-transpose + fused `scale_copy_f16` pipeline when all three axes `> 1`,
/// executing entirely inside one `MTLCommandBuffer` or hardware `MTLIndirectCommandBuffer`.
pub struct MetalFftPlan3dF16 {
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    d0: usize,
    d1: usize,
    d2: usize,
    plan_d0: Option<MetalFftPlanF16>,
    plan_d1: Option<MetalFftPlanF16>,
    plan_d2: Option<MetalFftPlanF16>,
}

impl fmt::Debug for MetalFftPlan3dF16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalFftPlan3dF16")
            .field("shape", &(self.d0, self.d1, self.d2))
            .finish()
    }
}

impl MetalFftPlan3dF16 {
    /// Construct a 3D `FP16` complex GPU FFT plan on the default system Metal GPU for power-of-two
    /// `(d0, d1, d2)` with `1 <= d0, d1, d2 <= 8192`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on zero/overflow dimensions,
    /// [`MetalFftError::UnsupportedTransform`] if any axis is not a power of two in `1..=8192`,
    /// [`MetalFftError::ExceedsGpuLimit`] if `d0 * d1 * d2 > u32::MAX`, or
    /// [`MetalFftError::Metal`] if Metal initialization fails.
    pub fn new(d0: usize, d1: usize, d2: usize) -> Result<Self, MetalFftError> {
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        Self::with_context(ctx, d0, d1, d2)
    }

    /// Construct a 3D `FP16` complex GPU FFT plan on an explicit [`MetalContext`].
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn with_context(
        ctx: &'static MetalContext,
        d0: usize,
        d1: usize,
        d2: usize,
    ) -> Result<Self, MetalFftError> {
        validate_fp16_axis(d0, "MetalFftPlan3dF16")?;
        validate_fp16_axis(d1, "MetalFftPlan3dF16")?;
        validate_fp16_axis(d2, "MetalFftPlan3dF16")?;

        let total = d0
            .checked_mul(d1)
            .and_then(|v| v.checked_mul(d2))
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;

        let kernels = MetalFftKernels::global()?;
        let _ = kernels.fp16()?;

        let plan_d0 = if d0 > 1 {
            Some(MetalFftPlanF16::with_context(ctx, d0)?)
        } else {
            None
        };
        let plan_d1 = if d1 > 1 {
            Some(MetalFftPlanF16::with_context(ctx, d1)?)
        } else {
            None
        };
        let plan_d2 = if d2 > 1 {
            Some(MetalFftPlanF16::with_context(ctx, d2)?)
        } else {
            None
        };

        Ok(Self {
            ctx,
            kernels,
            d0,
            d1,
            d2,
            plan_d0,
            plan_d1,
            plan_d2,
        })
    }

    /// Volume dimensions `(d0, d1, d2)`.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> (usize, usize, usize) {
        (self.d0, self.d1, self.d2)
    }

    /// Total elements per 3D volume (`d0 * d1 * d2`).
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.d0 * self.d1 * self.d2
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub const fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    #[inline]
    const fn needs_transpose(&self) -> bool {
        (self.d1 > 1 && self.d2 > 1) || (self.d0 > 1 && self.d1 * self.d2 > 1)
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 || !self.needs_transpose() {
            return Ok(0);
        }

        let raw = batch
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(size_of::<ComplexF16>()))
            .ok_or(FftError::SizeOverflow)?;

        checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow.into())
    }

    /// Required scratch buffer size in bytes for [`Self::encode_shared`], [`Self::prepare_shared`],
    /// and [`Self::process_shared`] on `batch` volumes.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    fn encode_3d_passes<'b>(
        &'b self,
        data_buf: GraphBuffer<'b>,
        scratch_buf: Option<GraphBuffer<'b>>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        let vol = self.len();
        if batch == 0 || vol == 1 {
            return Ok(());
        }

        let total = batch.checked_mul(vol).ok_or(FftError::SizeOverflow)?;
        let total_u32 = to_u32(total)?;
        let final_scale = normalization
            .scale_factor(direction, vol)
            .map(|s| s as f32)
            .unwrap_or(1.0_f32);
        let fp16_k = self.kernels.fp16_cached();
        let trans_pipe = &fp16_k.transpose_2d_f16;

        // Fast 3-cyclic-transpose path + fused `scale_copy_f16` when all three axes > 1.
        if let (Some(p0), Some(p1), Some(p2)) = (&self.plan_d0, &self.plan_d1, &self.plan_d2) {
            let Some(scr) = scratch_buf else {
                return Err(MetalError::InvalidArgument {
                    message: "MetalFftPlan3dF16 requires a scratch SharedMetalBuffer".into(),
                }
                .into());
            };

            let b2 = batch
                .checked_mul(self.d0 * self.d1)
                .ok_or(FftError::SizeOverflow)?;
            let b1 = batch
                .checked_mul(self.d2 * self.d0)
                .ok_or(FftError::SizeOverflow)?;
            let b0 = batch
                .checked_mul(self.d1 * self.d2)
                .ok_or(FftError::SizeOverflow)?;

            p2.encode_passes_scaled(data_buf, 0, b2, direction, 1.0_f32, rec)?;
            encode_transpose(
                trans_pipe,
                data_buf,
                0,
                scr,
                0,
                self.d0 * self.d1,
                self.d2,
                batch,
                rec,
            )?;

            p1.encode_passes_scaled(scr, 0, b1, direction, 1.0_f32, rec)?;
            encode_transpose(
                trans_pipe,
                scr,
                0,
                data_buf,
                0,
                self.d2 * self.d0,
                self.d1,
                batch,
                rec,
            )?;

            p0.encode_passes_scaled(data_buf, 0, b0, direction, 1.0_f32, rec)?;
            encode_transpose(
                trans_pipe,
                data_buf,
                0,
                scr,
                0,
                self.d1 * self.d2,
                self.d0,
                batch,
                rec,
            )?;

            rec.push_1d(
                &fp16_k.scale_copy_f16,
                &[
                    PassBufferBinding::new(0, scr),
                    PassBufferBinding::new(1, data_buf),
                ],
                2,
                ParamBox::ScaleCopy(ScaleCopyParams {
                    count: total_u32,
                    scale_hi: final_scale,
                    scale_lo: 0.0,
                    _pad: 0,
                }),
                total,
            );

            return Ok(());
        }

        let scale_d0 = if self.d0 > 1 { final_scale } else { 1.0_f32 };
        let scale_d1 = if self.d0 == 1 && self.d1 > 1 {
            final_scale
        } else {
            1.0_f32
        };
        let scale_d2 = if self.d0 == 1 && self.d1 == 1 {
            final_scale
        } else {
            1.0_f32
        };

        if let Some(ref p2) = self.plan_d2 {
            let b2 = batch
                .checked_mul(self.d0 * self.d1)
                .ok_or(FftError::SizeOverflow)?;
            p2.encode_passes_scaled(data_buf, 0, b2, direction, scale_d2, rec)?;
        }

        if let Some(ref p1) = self.plan_d1 {
            if self.d2 > 1 {
                let Some(scr) = scratch_buf else {
                    return Err(MetalError::InvalidArgument {
                        message: "MetalFftPlan3dF16 requires a scratch SharedMetalBuffer".into(),
                    }
                    .into());
                };
                let b1 = batch
                    .checked_mul(self.d0 * self.d2)
                    .ok_or(FftError::SizeOverflow)?;

                encode_transpose(
                    trans_pipe,
                    data_buf,
                    0,
                    scr,
                    0,
                    self.d1,
                    self.d2,
                    batch * self.d0,
                    rec,
                )?;
                p1.encode_passes_scaled(scr, 0, b1, direction, scale_d1, rec)?;
                encode_transpose(
                    trans_pipe,
                    scr,
                    0,
                    data_buf,
                    0,
                    self.d2,
                    self.d1,
                    batch * self.d0,
                    rec,
                )?;
            } else {
                let b1 = batch.checked_mul(self.d0).ok_or(FftError::SizeOverflow)?;
                p1.encode_passes_scaled(data_buf, 0, b1, direction, scale_d1, rec)?;
            }
        }

        if let Some(ref p0) = self.plan_d0 {
            let plane = self.d1 * self.d2;

            if plane > 1 {
                let Some(scr) = scratch_buf else {
                    return Err(MetalError::InvalidArgument {
                        message: "MetalFftPlan3dF16 requires a scratch SharedMetalBuffer".into(),
                    }
                    .into());
                };
                let b0 = batch.checked_mul(plane).ok_or(FftError::SizeOverflow)?;

                encode_transpose(trans_pipe, data_buf, 0, scr, 0, self.d0, plane, batch, rec)?;
                p0.encode_passes_scaled(scr, 0, b0, direction, scale_d0, rec)?;
                encode_transpose(trans_pipe, scr, 0, data_buf, 0, plane, self.d0, batch, rec)?;
            } else {
                p0.encode_passes_scaled(data_buf, 0, batch, direction, scale_d0, rec)?;
            }
        }

        Ok(())
    }

    /// Record an in-place batched 3D `FP16` complex FFT into `graph`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on overflow, [`MetalFftError::ExceedsGpuLimit`] if batch
    /// dimensions exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers are undersized, alias,
    /// or belong to another graph.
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
        let total = batch
            .checked_mul(self.len())
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let need_data = total
            .checked_mul(size_of::<ComplexF16>())
            .ok_or(FftError::SizeOverflow)?;

        if data_buf.logical_bytes() < need_data {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalFftPlan3dF16 data".into(),
            }
            .into());
        }

        if self.len() == 1 {
            graph.validate_buffer(data_buf)?;
            return Ok(());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_ref = graph.resolve_scratch(
            scratch.into(),
            need_scratch,
            &[data_buf],
            "MetalFftPlan3dF16",
        )?;

        self.encode_3d_passes(
            data_buf,
            scratch_ref,
            batch,
            direction,
            normalization,
            graph.recorder_mut(),
        )
    }

    /// Pre-encode this batched 3D `FP16` FFT over caller-owned [`SharedMetalBuffer`]s into a
    /// lifetime-checked [`PreparedMetalGraph`] backed by a hardware `MTLIndirectCommandBuffer`.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_shared`].
    pub fn prepare_shared<'b>(
        &'b self,
        data: &'b SharedMetalBuffer,
        scratch: Option<&'b SharedMetalBuffer>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        let mut rec = PassRecorder::new();

        if batch > 0 && self.len() > 1 {
            let total = batch
                .checked_mul(self.len())
                .ok_or(FftError::SizeOverflow)?;
            let _ = to_u32(total)?;
            let need_data = total
                .checked_mul(size_of::<ComplexF16>())
                .ok_or(FftError::SizeOverflow)?;

            if data.logical_bytes() < need_data {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalFftPlan3dF16 data".into(),
                }
                .into());
            }

            let need_scratch = self.checked_scratch_bytes(batch)?;
            let scratch_gb = if need_scratch > 0 {
                let Some(sb) = scratch else {
                    return Err(MetalError::InvalidArgument {
                        message: "MetalFftPlan3dF16 requires a scratch SharedMetalBuffer".into(),
                    }
                    .into());
                };

                if sb.logical_bytes() < need_scratch {
                    return Err(MetalError::InvalidArgument {
                        message: "SharedMetalBuffer too small for MetalFftPlan3dF16 scratch".into(),
                    }
                    .into());
                }

                Some(GraphBuffer::External(sb))
            } else {
                None
            };

            self.encode_3d_passes(
                GraphBuffer::External(data),
                scratch_gb,
                batch,
                direction,
                normalization,
                &mut rec,
            )?;
        }

        let passes = rec.prepare_with_arena(self.ctx, None)?;
        Ok(PreparedMetalGraph::from_passes(passes))
    }

    /// Execute an in-place batched 3D `FP16` FFT directly on Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::prepare_shared`].
    pub fn process_shared(
        &self,
        data: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        if batch == 0 || self.len() == 1 {
            return Ok(());
        }

        let total = batch
            .checked_mul(self.len())
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let need_data = total
            .checked_mul(size_of::<ComplexF16>())
            .ok_or(FftError::SizeOverflow)?;

        if data.logical_bytes() < need_data {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalFftPlan3dF16 data".into(),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_gb = if need_scratch > 0 {
            let Some(sb) = scratch.as_deref() else {
                return Err(MetalError::InvalidArgument {
                    message: "MetalFftPlan3dF16 requires a scratch SharedMetalBuffer".into(),
                }
                .into());
            };

            if sb.logical_bytes() < need_scratch {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalFftPlan3dF16 scratch".into(),
                }
                .into());
            }

            Some(GraphBuffer::External(sb))
        } else {
            None
        };

        let data_ref: &SharedMetalBuffer = &*data;
        let mut rec = PassRecorder::new();
        self.encode_3d_passes(
            GraphBuffer::External(data_ref),
            scratch_gb,
            batch,
            direction,
            normalization,
            &mut rec,
        )?;

        // SAFETY: `data` and `scratch` are exclusively borrowed and verified large enough.
        unsafe { rec.execute(self.ctx)? };
        Ok(())
    }

    /// Execute an in-place batched 3D `FP16` FFT on packed [`ComplexF16`] host data.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on slice length mismatch or [`MetalFftError::Metal`] on GPU
    /// allocation / dispatch failure.
    pub fn transform_batch_f16(
        &self,
        data: &mut [ComplexF16],
        batch: usize,
        direction: Direction,
        normalization: Normalization,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let total = batch
            .checked_mul(self.len())
            .ok_or(FftError::SizeOverflow)?;

        if data.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: data.len(),
            }
            .into());
        }

        if batch == 0 || self.len() == 1 {
            return Ok(());
        }

        let bytes = total
            .checked_mul(size_of::<ComplexF16>())
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let (gpu_buf, scratch) = ws.acquire_primary_and_scratch(bytes, sb)?;

        gpu_buf
            .as_mut_slice::<ComplexF16>(total)
            .copy_from_slice(data);
        self.process_shared(gpu_buf, scratch, batch, direction, normalization)?;
        data.copy_from_slice(gpu_buf.as_slice::<ComplexF16>(total));

        Ok(())
    }

    /// Execute an in-place forward batched 3D `FP16` FFT on packed [`ComplexF16`] host data.
    ///
    /// # Errors
    ///
    /// See [`Self::transform_batch_f16`].
    pub fn forward_batch_f16(
        &self,
        data: &mut [ComplexF16],
        batch: usize,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.transform_batch_f16(
            data,
            batch,
            Direction::Forward,
            Normalization::Unnormalized,
            ws,
        )
    }

    /// Execute an in-place normalized (`1 / (d0 * d1 * d2)`) inverse batched 3D `FP16` FFT.
    ///
    /// # Errors
    ///
    /// See [`Self::transform_batch_f16`].
    pub fn inverse_normalized_batch_f16(
        &self,
        data: &mut [ComplexF16],
        batch: usize,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.transform_batch_f16(
            data,
            batch,
            Direction::Inverse,
            Normalization::Normalized,
            ws,
        )
    }

    /// Execute an in-place batched 3D `FP16` FFT converting [`Complex32`] slices to/from `half2`
    /// during unified-memory staging.
    ///
    /// # Errors
    ///
    /// See [`Self::transform_batch_f16`].
    pub fn transform_batch_f32(
        &self,
        data: &mut [Complex32],
        batch: usize,
        direction: Direction,
        normalization: Normalization,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let total = batch
            .checked_mul(self.len())
            .ok_or(FftError::SizeOverflow)?;

        if data.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: data.len(),
            }
            .into());
        }

        if batch == 0 || self.len() == 1 {
            return Ok(());
        }

        let bytes = total
            .checked_mul(size_of::<ComplexF16>())
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let (gpu_buf, scratch) = ws.acquire_primary_and_scratch(bytes, sb)?;

        let dst = gpu_buf.as_mut_slice::<ComplexF16>(total);
        for (d, &s) in dst.iter_mut().zip(data.iter()) {
            *d = ComplexF16::from_complex32(s);
        }

        self.process_shared(gpu_buf, scratch, batch, direction, normalization)?;

        let src = gpu_buf.as_slice::<ComplexF16>(total);
        for (d, &s) in data.iter_mut().zip(src.iter()) {
            *d = s.to_complex32();
        }

        Ok(())
    }
}
