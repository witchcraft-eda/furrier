//! 2D & batched AMD HIP GPU complex FFT ([`HipFftPlan2D`]) and real-to-complex FFT
//! ([`HipRfftPlan2D`]), executing row FFT -> bank-conflict-free 32x32 SoA LDS transpose ->
//! column FFT -> transpose inside one [`cauldrun_hip::HipFlight`] or replayable
//! [`crate::HipCapturedPlan`] (`HipGraphExec`).
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::sync::Arc;

use broomstick_complex::Complex;
use cauldrun_hip::{Dim3, HipBuffer, HipContext, HipError, HipFlight, HipPipeline};
use furrier_core::{Direction, FftError, Normalization};

use crate::HipFftError;
use crate::graph::{
    DispatchTarget, GraphCacheKey, HipCapturedPlan, HipFftGraph, HipGraphBuffer, HipGraphScratch,
    PlanGraphCache,
};
use crate::kernels::{Fft2dLdsParams, FourStepPassParams, GpuPrecision, lds_padded_cap};
use crate::plan1d::{
    HipFftPlan, SUB_BUFFER_ALIGN, checked_align_up, encode_transpose_target, fs_pass2_pipeline,
    fs_tile_block_pcap, is_unit_scale, to_u32,
};
use crate::rfft::HipRfftPlan;
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

enum ColPass2D {
    SinglePassLds {
        pipeline: Arc<HipPipeline>,
        block_x: u32,
        p_cap: u32,
        smem_bytes: usize,
    },
    ZeroTranspose {
        pipeline: Arc<HipPipeline>,
        tile: usize,
        block_x: u32,
        p_cap: u32,
        smem_bytes: usize,
    },
    Transpose,
}

/// AMD HIP GPU 2D complex FFT plan (`rows x cols` row-major, single or batched).
pub struct HipFftPlan2D<S: HipScalar> {
    rows: usize,
    cols: usize,
    row_plan: HipFftPlan<S>,
    col_plan: HipFftPlan<S>,
    col_mode: ColPass2D,
    graph_cache: PlanGraphCache,
}

impl<S: HipScalar> fmt::Debug for HipFftPlan2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipFftPlan2D")
            .field("scalar", &S::LABEL)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .finish()
    }
}

impl<S: HipScalar> HipFftPlan2D<S> {
    /// Construct a 2D complex GPU FFT plan for `(rows, cols)` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::ZeroLength` or `SizeOverflow`),
    /// [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn new(rows: usize, cols: usize) -> Result<Self, HipFftError> {
        Self::with_precision(rows, cols, HipFftPrecision::Auto)
    }

    /// Construct a 2D complex GPU FFT plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(
        rows: usize,
        cols: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, rows, cols, precision)
    }

    /// Construct a 2D complex GPU FFT plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        rows: usize,
        cols: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength.into());
        }
        let total = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let row_plan = HipFftPlan::<S>::with_context_and_precision(ctx, cols, precision)?;
        let col_plan = HipFftPlan::<S>::with_context_and_precision(ctx, rows, precision)?;
        let prec = row_plan.gpu_precision();
        let kernels = row_plan.kernels();
        let max_smem = ctx.info().shared_mem_per_block;

        let col_mode = match (rows, cols, prec) {
            (32, 32, _) => {
                let p_cap = if ctx.info().is_rdna4() {
                    1024
                } else {
                    lds_padded_cap(1024)
                };
                let smem_bytes = p_cap * prec.complex_bytes();
                if max_smem == 0 || smem_bytes <= max_smem {
                    ColPass2D::SinglePassLds {
                        pipeline: Arc::clone(&kernels.fft_2d_lds_32x32),
                        block_x: 256,
                        p_cap: to_u32(p_cap)?,
                        smem_bytes,
                    }
                } else {
                    ColPass2D::Transpose
                }
            }
            (64, 64, GpuPrecision::Fp32) if kernels.fft_2d_lds_64x64.is_some() => {
                let p_cap = lds_padded_cap(4096);
                let smem_bytes = p_cap * prec.complex_bytes();
                if max_smem == 0 || smem_bytes <= max_smem {
                    ColPass2D::SinglePassLds {
                        pipeline: Arc::clone(kernels.fft_2d_lds_64x64.as_ref().expect("checked")),
                        block_x: 512,
                        p_cap: to_u32(p_cap)?,
                        smem_bytes,
                    }
                } else {
                    ColPass2D::Transpose
                }
            }
            _ => {
                if let Some(pipeline) = fs_pass2_pipeline(kernels, rows) {
                    let (tile, block_x, p_cap) = fs_tile_block_pcap(ctx, rows, prec);
                    let smem_bytes = p_cap * prec.complex_bytes();
                    if max_smem == 0 || smem_bytes <= max_smem {
                        ColPass2D::ZeroTranspose {
                            pipeline,
                            tile,
                            block_x,
                            p_cap: to_u32(p_cap)?,
                            smem_bytes,
                        }
                    } else {
                        ColPass2D::Transpose
                    }
                } else {
                    ColPass2D::Transpose
                }
            }
        };

        Ok(Self {
            rows,
            cols,
            row_plan,
            col_plan,
            col_mode,
            graph_cache: PlanGraphCache::new(),
        })
    }

    /// Matrix dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Total elements per 2D plane (`rows * cols`).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows == 0 || self.cols == 0
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.row_plan.context()
    }

    #[inline]
    pub(crate) fn gpu_precision(&self) -> GpuPrecision {
        self.row_plan.gpu_precision()
    }

    /// Required VRAM scratch buffer size in bytes for `batch` 2D transforms.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, HipFftError> {
        if batch == 0 {
            return Ok(0);
        }
        match self.col_mode {
            ColPass2D::SinglePassLds { .. } => Ok(0),
            ColPass2D::ZeroTranspose { .. } => {
                let b_rows = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
                self.row_plan.checked_scratch_bytes(b_rows)
            }
            ColPass2D::Transpose => {
                let cbytes = self.row_plan.gpu_precision().complex_bytes();
                let trans_raw = batch
                    .checked_mul(self.len())
                    .and_then(|v| v.checked_mul(cbytes))
                    .ok_or(FftError::SizeOverflow)?;
                let trans_span =
                    checked_align_up(trans_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let b_rows = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
                let b_cols = batch.checked_mul(self.cols).ok_or(FftError::SizeOverflow)?;
                let inner = self
                    .row_plan
                    .checked_scratch_bytes(b_rows)?
                    .max(self.col_plan.checked_scratch_bytes(b_cols)?);
                trans_span
                    .checked_add(inner)
                    .ok_or(FftError::SizeOverflow.into())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_passes_target_opt(
        &self,
        target: &mut DispatchTarget<'_>,
        data_buf: &HipBuffer,
        data_offset: usize,
        scratch: Option<&HipBuffer>,
        scratch_offset: usize,
        batch: usize,
        inverse: bool,
        scale: f64,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let batch_u32 = to_u32(batch)?;
        let inv_u32 = u32::from(inverse);
        let need_scale = !is_unit_scale(scale);
        let (scale_hi, scale_lo, scale_f64) = S::scale_components(scale);

        match &self.col_mode {
            ColPass2D::SinglePassLds {
                pipeline,
                block_x,
                p_cap,
                smem_bytes,
            } => {
                let params = Fft2dLdsParams {
                    batch: batch_u32,
                    inverse: inv_u32,
                    p_cap: *p_cap,
                    need_scale: u32::from(need_scale),
                    scale_hi,
                    scale_lo,
                    scale_f64,
                };
                // SAFETY: Caller guarantees `data_buf` capacity and lifetime.
                unsafe {
                    target.launch_explicit(
                        pipeline,
                        &[(data_buf, data_offset)],
                        &params,
                        Dim3::new_1d(batch_u32),
                        Dim3::new_1d(*block_x),
                        *smem_bytes,
                    )?;
                }
                Ok(())
            }
            ColPass2D::ZeroTranspose {
                pipeline,
                tile,
                block_x,
                p_cap,
                smem_bytes,
            } => {
                let b_rows = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
                let gx = to_u32(self.cols.div_ceil(*tile))?;
                let p2_params = FourStepPassParams {
                    n1: to_u32(self.cols)?,
                    n2: to_u32(self.rows)?,
                    batch: batch_u32,
                    inverse: inv_u32,
                    p_cap: *p_cap,
                    need_scale: u32::from(need_scale),
                    scale_hi,
                    scale_lo,
                    scale_f64,
                };
                // SAFETY: Pass 1 runs row FFTs in-place; Pass 2 (`fft_fs_p2_*`) transforms
                // disjoint column tiles safely in-place (`src == dst`) with zero transposes.
                unsafe {
                    self.row_plan.encode_passes_target(
                        target,
                        data_buf,
                        data_offset,
                        scratch,
                        scratch_offset,
                        b_rows,
                        inverse,
                        1.0,
                    )?;
                    target.launch_explicit(
                        pipeline,
                        &[(data_buf, data_offset), (data_buf, data_offset)],
                        &p2_params,
                        Dim3::new_2d(gx, batch_u32),
                        Dim3::new_1d(*block_x),
                        *smem_bytes,
                    )?;
                }
                Ok(())
            }
            ColPass2D::Transpose => {
                let scratch = scratch.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch for transposed HipFftPlan2D".into(),
                    })
                })?;
                let prec = self.row_plan.gpu_precision();
                let kernels = self.row_plan.kernels();
                let trans_raw = batch
                    .checked_mul(self.len())
                    .and_then(|v| v.checked_mul(prec.complex_bytes()))
                    .ok_or(FftError::SizeOverflow)?;
                let trans_span =
                    checked_align_up(trans_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_off = scratch_offset
                    .checked_add(trans_span)
                    .ok_or(FftError::SizeOverflow)?;

                let b_rows = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
                let b_cols = batch.checked_mul(self.cols).ok_or(FftError::SizeOverflow)?;

                // Fast paths when one dimension is 1: skip both 2D transposes.
                if self.rows == 1 {
                    // SAFETY: Caller guarantees validated disjoint buffers.
                    unsafe {
                        self.row_plan.encode_passes_target(
                            target,
                            data_buf,
                            data_offset,
                            Some(scratch),
                            inner_off,
                            b_rows,
                            inverse,
                            scale,
                        )?;
                    }
                    return Ok(());
                }

                if self.cols == 1 {
                    // SAFETY: Caller guarantees validated disjoint buffers.
                    unsafe {
                        self.col_plan.encode_passes_target(
                            target,
                            data_buf,
                            data_offset,
                            Some(scratch),
                            inner_off,
                            b_cols,
                            inverse,
                            scale,
                        )?;
                    }
                    return Ok(());
                }

                // SAFETY: `scratch[scratch_offset..inner_off]` and `scratch[inner_off..]` are disjoint
                // from each other and from `data_buf`.
                unsafe {
                    self.row_plan.encode_passes_target(
                        target,
                        data_buf,
                        data_offset,
                        Some(scratch),
                        inner_off,
                        b_rows,
                        inverse,
                        1.0,
                    )?;
                    encode_transpose_target(
                        target,
                        kernels,
                        data_buf,
                        data_offset,
                        scratch,
                        scratch_offset,
                        self.rows,
                        self.cols,
                        batch,
                    )?;
                    self.col_plan.encode_passes_target(
                        target,
                        scratch,
                        scratch_offset,
                        Some(scratch),
                        inner_off,
                        b_cols,
                        inverse,
                        scale,
                    )?;
                    encode_transpose_target(
                        target,
                        kernels,
                        scratch,
                        scratch_offset,
                        data_buf,
                        data_offset,
                        self.cols,
                        self.rows,
                        batch,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Enqueue batched 2D complex FFT passes in-place on `data_buf` onto `target`.
    ///
    /// # Safety
    /// Buffers must be disjoint, sufficiently sized, and kept alive until completion.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_passes_target(
        &self,
        target: &mut DispatchTarget<'_>,
        data_buf: &HipBuffer,
        data_offset: usize,
        scratch: &HipBuffer,
        scratch_offset: usize,
        batch: usize,
        inverse: bool,
        scale: f64,
    ) -> Result<(), HipFftError> {
        // SAFETY: Caller guarantees buffer bounds and lifetimes.
        unsafe {
            self.encode_passes_target_opt(
                target,
                data_buf,
                data_offset,
                Some(scratch),
                scratch_offset,
                batch,
                inverse,
                scale,
            )
        }
    }

    /// Enqueue batched 2D complex FFT passes in-place on `data_buf` onto `flight`.
    ///
    /// # Safety
    /// Buffers must be disjoint, sufficiently sized, and kept alive until `flight.synchronize()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_passes(
        &self,
        flight: &HipFlight,
        data_buf: &HipBuffer,
        data_offset: usize,
        scratch: Option<&HipBuffer>,
        scratch_offset: usize,
        batch: usize,
        inverse: bool,
        scale: f64,
    ) -> Result<(), HipFftError> {
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Caller guarantees buffer bounds and lifetimes through `flight.synchronize()`.
        unsafe {
            self.encode_passes_target_opt(
                &mut target,
                data_buf,
                data_offset,
                scratch,
                scratch_offset,
                batch,
                inverse,
                scale,
            )
        }
    }

    fn validate_device_buffers(
        &self,
        data: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
        op: &str,
    ) -> Result<(), HipFftError> {
        let need_data = batch
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(self.gpu_precision().complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        if data.logical_bytes() < need_data {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipFftPlan2D::{op} data buffer too small ({} < {need_data})",
                    data.logical_bytes()
                ),
            }
            .into());
        }
        let need_scratch = self.checked_scratch_bytes(batch)?;
        if scratch.logical_bytes() < need_scratch {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipFftPlan2D::{op} scratch buffer too small ({} < {need_scratch})",
                    scratch.logical_bytes()
                ),
            }
            .into());
        }
        Ok(())
    }

    /// Asynchronously enqueue `batch` 2D complex FFTs in-place on `data` onto `flight`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or launch fails.
    ///
    /// # Safety
    /// Caller must keep `self`, `data`, and `scratch` alive and race-free until `flight` syncs.
    pub unsafe fn enqueue_device(
        &self,
        data: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        dir: Direction,
        norm: Normalization,
        flight: &HipFlight,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        self.validate_device_buffers(data, scratch, batch, "enqueue_device")?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len()).unwrap_or(1.0);
        // SAFETY: Caller guarantees buffer lifetimes through `flight` completion.
        unsafe { self.encode_passes(flight, data, 0, Some(scratch), 0, batch, inverse, scale) }
    }

    /// Execute `batch` 2D complex FFTs directly on VRAM-resident `data` (zero PCIe DMA),
    /// automatically caching the 4-pass DAG in a `HipGraphExec` when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or execution fails.
    pub fn process_device(
        &self,
        data: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        dir: Direction,
        norm: Normalization,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }
        self.validate_device_buffers(data, scratch, batch, "process_device")?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len()).unwrap_or(1.0);
        if matches!(self.col_mode, ColPass2D::Transpose) {
            let key = GraphCacheKey::from_3(
                1,
                batch,
                data.device_addr(),
                scratch.device_addr(),
                0,
                (u64::from(inverse) << 2) | crate::graph::norm_tag(norm),
            );
            // SAFETY: `self`, `data`, and `scratch` are exclusively borrowed across synchronous replay.
            if let Some(ms) = unsafe {
                self.graph_cache.launch_or_capture_sync(
                    self.context(),
                    flight,
                    key,
                    |cap_flight| {
                        self.encode_passes(
                            cap_flight,
                            data,
                            0,
                            Some(scratch),
                            0,
                            batch,
                            inverse,
                            scale,
                        )
                    },
                )?
            } {
                return Ok(ms);
            }
        }

        flight.record_start()?;
        // SAFETY: Validated disjoint buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_passes(flight, data, 0, Some(scratch), 0, batch, inverse, scale)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Record `batch` in-place 2D complex FFTs into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`] on size mismatch or aliasing errors.
    pub fn encode_device<'b>(
        &'b self,
        data: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
        dir: Direction,
        norm: Normalization,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let data_buf = data.into();
        graph.validate_buffer(data_buf)?;
        let need_data = batch
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(self.gpu_precision().complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        if data_buf.logical_bytes() < need_data {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipFftPlan2D::encode_device data buffer too small ({} < {need_data})",
                    data_buf.logical_bytes()
                ),
            }
            .into());
        }
        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_buf =
            graph.resolve_scratch(scratch.into(), need_scratch, &[data_buf], "HipFftPlan2D")?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len()).unwrap_or(1.0);
        let mut ops = [data_buf, data_buf];
        let ops_slice = if let Some(sb) = scratch_buf {
            ops[1] = sb;
            &ops[..2]
        } else {
            &ops[..1]
        };
        graph.push_step(ops_slice, move |target, arena, offsets| {
            let (d_buf, d_off) = data_buf.resolve(arena, offsets)?;
            let (s_buf, s_off) = match scratch_buf {
                Some(sb) => {
                    let (b, o) = sb.resolve(arena, offsets)?;
                    (Some(b), o)
                }
                None => (None, 0),
            };
            // SAFETY: Graph lifetime `'b` guarantees plan and buffers stay alive across replay.
            unsafe {
                self.encode_passes_target_opt(
                    target, d_buf, d_off, s_buf, s_off, batch, inverse, scale,
                )
            }
        });
        Ok(())
    }

    /// Capture the full 2D multi-pass FFT DAG over persistent VRAM buffers into a replayable
    /// [`HipCapturedPlan`] (`HipGraphExec` with automatic fallback).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or capture fails.
    pub fn capture_device_graph(
        &self,
        data: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
        dir: Direction,
        norm: Normalization,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_buffers(data, scratch, batch, "capture_device_graph")?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len()).unwrap_or(1.0);
        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self`, `data`, and `scratch` outlive all launches.
            unsafe { self.encode_passes_target(target, data, 0, scratch, 0, batch, inverse, scale) }
        })
    }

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
        let plane = self.len();
        if !data.len().is_multiple_of(plane) {
            return Err(FftError::BatchLengthMismatch {
                stride: plane,
                actual: data.len(),
            }
            .into());
        }
        let batch = data.len() / plane;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, plane).unwrap_or(1.0);
        let prec = self.row_plan.gpu_precision();
        let data_bytes = data
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(batch)?;

        let (flight, pin, dev, scratch) = ws.acquire_inplace(data_bytes, scratch_bytes)?;
        S::pack_complex_pinned(prec, data, pin);

        flight.record_start()?;
        // SAFETY: Pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin, dev, data_bytes)?;
            self.encode_passes(flight, dev, 0, scratch.as_deref(), 0, batch, inverse, scale)?;
            flight.download_async(dev, pin, data_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(prec, pin, data);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Execute a single in-place forward 2D FFT using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_with(
        &self,
        buf: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if buf.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: buf.len(),
            }
            .into());
        }
        self.execute_batch_internal(buf, Direction::Forward, Normalization::Unnormalized, ws)
    }

    /// Execute a single in-place unnormalized inverse 2D FFT using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_with(
        &self,
        buf: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if buf.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: buf.len(),
            }
            .into());
        }
        self.execute_batch_internal(buf, Direction::Inverse, Normalization::Unnormalized, ws)
    }

    /// Execute a single in-place normalized (`1 / (rows * cols)`) inverse 2D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_with(
        &self,
        buf: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if buf.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: buf.len(),
            }
            .into());
        }
        self.execute_batch_internal(buf, Direction::Inverse, Normalization::Normalized, ws)
    }

    /// Execute a single allocating forward 2D FFT returning a new `Vec<Complex<S>>`
    /// (matching [`furrier_core::FftPlan2D::forward`] and `MetalFftPlan2D::forward`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, HipFftError> {
        if input.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: input.len(),
            }
            .into());
        }

        let mut out = input.to_vec();
        self.forward_in_place(&mut out)?;
        Ok(out)
    }

    /// Execute a single allocating unnormalized inverse 2D FFT returning a new `Vec<Complex<S>>`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, HipFftError> {
        if input.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: input.len(),
            }
            .into());
        }

        let mut out = input.to_vec();
        self.inverse_in_place(&mut out)?;
        Ok(out)
    }

    /// Execute a single allocating normalized (`1 / (rows * cols)`) inverse 2D FFT returning a
    /// new `Vec<Complex<S>>`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, HipFftError> {
        if input.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: input.len(),
            }
            .into());
        }

        let mut out = input.to_vec();
        self.inverse_normalized_in_place(&mut out)?;
        Ok(out)
    }

    /// Execute a single in-place forward 2D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_in_place(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.forward_with(buf, &mut ws)
    }

    /// Execute a single in-place unnormalized inverse 2D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_in_place(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.inverse_with(buf, &mut ws)
    }

    /// Execute a single in-place normalized (`1 / (rows * cols)`) inverse 2D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_in_place(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.inverse_normalized_with(buf, &mut ws)
    }

    /// Execute a contiguous batch of 2D FFTs in-place with explicit [`Direction`] and
    /// [`Normalization`] using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process_batch_with(
        &self,
        batch_data: &mut [Complex<S>],
        dir: Direction,
        norm: Normalization,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.execute_batch_internal(batch_data, dir, norm, ws)
    }

    /// Execute a contiguous batch of forward 2D FFTs in-place using a [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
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

    /// Execute a contiguous batch of unnormalized inverse 2D FFTs in-place using a [`HipWorkspace`].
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

    /// Execute a contiguous batch of normalized inverse 2D FFTs in-place using a [`HipWorkspace`].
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
}

/// AMD HIP GPU 2D real-to-complex (`RFFT2D`) and complex-to-real (`IRFFT2D`) plan.
///
/// Maps `rows x cols` real matrices to `rows x (cols / 2 + 1)` Hermitian complex spectra
/// (and back), supporting single-plane, batched, VRAM-resident, and `HipGraph`-captured execution.
pub struct HipRfftPlan2D<S: HipScalar> {
    rows: usize,
    cols: usize,
    row_rfft: HipRfftPlan<S>,
    col_fft: HipFftPlan<S>,
    col_zt: Option<(Arc<HipPipeline>, usize, u32, u32, usize)>,
    graph_cache: PlanGraphCache,
}

impl<S: HipScalar> fmt::Debug for HipRfftPlan2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipRfftPlan2D")
            .field("scalar", &S::LABEL)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("spectrum_shape", &self.spectrum_shape())
            .finish()
    }
}

impl<S: HipScalar> HipRfftPlan2D<S> {
    /// Construct a 2D real-to-complex GPU FFT plan for `(rows, cols)` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn new(rows: usize, cols: usize) -> Result<Self, HipFftError> {
        Self::with_precision(rows, cols, HipFftPrecision::Auto)
    }

    /// Construct a 2D real-to-complex GPU FFT plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(
        rows: usize,
        cols: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, rows, cols, precision)
    }

    /// Construct a 2D real-to-complex GPU FFT plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        rows: usize,
        cols: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength.into());
        }
        let total = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let row_rfft = HipRfftPlan::<S>::with_context_and_precision(ctx, cols, precision)?;
        let col_fft = HipFftPlan::<S>::with_context_and_precision(ctx, rows, precision)?;
        let prec = row_rfft.gpu_precision();
        let kernels = row_rfft.kernels();
        let max_smem = ctx.info().shared_mem_per_block;
        let col_zt = if let Some(pipeline) = fs_pass2_pipeline(kernels, rows) {
            let (tile, block_x, p_cap) = fs_tile_block_pcap(ctx, rows, prec);
            let smem_bytes = p_cap * prec.complex_bytes();
            if max_smem == 0 || smem_bytes <= max_smem {
                Some((pipeline, tile, block_x, to_u32(p_cap)?, smem_bytes))
            } else {
                None
            }
        } else {
            None
        };
        Ok(Self {
            rows,
            cols,
            row_rfft,
            col_fft,
            col_zt,
            graph_cache: PlanGraphCache::new(),
        })
    }

    /// Real matrix dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Complex half-spectrum dimensions `(rows, cols / 2 + 1)`.
    #[must_use]
    #[inline]
    pub fn spectrum_shape(&self) -> (usize, usize) {
        (self.rows, self.row_rfft.spectrum_len())
    }

    /// Number of real elements per plane (`rows * cols`).
    #[must_use]
    #[inline]
    pub fn real_len(&self) -> usize {
        self.rows * self.cols
    }

    /// Number of complex elements per half-spectrum plane (`rows * (cols / 2 + 1)`).
    #[must_use]
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.rows * self.row_rfft.spectrum_len()
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.row_rfft.context()
    }

    #[inline]
    pub(crate) fn gpu_precision(&self) -> GpuPrecision {
        self.row_rfft.gpu_precision()
    }

    #[inline]
    pub(crate) fn kernels(&self) -> &'static crate::kernels::PrecisionKernels {
        self.row_rfft.kernels()
    }

    /// Required VRAM scratch buffer size in bytes for `batch` 2D RFFT/IRFFT transforms.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch, true)
            .unwrap_or(usize::MAX)
    }

    pub(crate) fn checked_scratch_bytes(
        &self,
        batch: usize,
        inverse: bool,
    ) -> Result<usize, HipFftError> {
        if batch == 0 {
            return Ok(0);
        }
        let cbytes = self.row_rfft.gpu_precision().complex_bytes();
        let spec_raw = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(cbytes))
            .ok_or(FftError::SizeOverflow)?;
        let spec_span =
            checked_align_up(spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let b_rows = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;

        if self.col_zt.is_some() {
            let row_s = self.row_rfft.checked_scratch_bytes(b_rows)?;
            return if inverse {
                spec_span
                    .checked_add(row_s)
                    .ok_or(FftError::SizeOverflow.into())
            } else {
                Ok(row_s)
            };
        }

        let b_sc = batch
            .checked_mul(self.row_rfft.spectrum_len())
            .ok_or(FftError::SizeOverflow)?;
        let inner = self
            .row_rfft
            .checked_scratch_bytes(b_rows)?
            .max(self.col_fft.checked_scratch_bytes(b_sc)?);
        let prefix = if inverse {
            spec_span.checked_mul(2).ok_or(FftError::SizeOverflow)?
        } else {
            spec_span
        };
        prefix
            .checked_add(inner)
            .ok_or(FftError::SizeOverflow.into())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_forward_target_opt(
        &self,
        target: &mut DispatchTarget<'_>,
        dev_real: &HipBuffer,
        real_offset: usize,
        dev_spec: &HipBuffer,
        spec_offset: usize,
        scratch: Option<&HipBuffer>,
        scratch_offset: usize,
        batch: usize,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let sc = self.row_rfft.spectrum_len();
        let b_rows = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;

        if let Some((pipeline, tile, block_x, p_cap, smem_bytes)) = &self.col_zt {
            let gx = to_u32(sc.div_ceil(*tile))?;
            let p2_params = FourStepPassParams {
                n1: to_u32(sc)?,
                n2: to_u32(self.rows)?,
                batch: to_u32(batch)?,
                inverse: 0,
                p_cap: *p_cap,
                need_scale: 0,
                scale_hi: 1.0,
                scale_lo: 0.0,
                scale_f64: 1.0,
            };
            // SAFETY: Pass 1 writes `dev_spec`; Pass 2 transforms columns in-place with zero transposes.
            unsafe {
                self.row_rfft.encode_forward_target(
                    target,
                    dev_real,
                    real_offset,
                    dev_spec,
                    spec_offset,
                    scratch,
                    scratch_offset,
                    b_rows,
                )?;
                target.launch_explicit(
                    pipeline,
                    &[(dev_spec, spec_offset), (dev_spec, spec_offset)],
                    &p2_params,
                    Dim3::new_2d(gx, to_u32(batch)?),
                    Dim3::new_1d(*block_x),
                    *smem_bytes,
                )?;
            }
            return Ok(());
        }

        let scratch = scratch.ok_or_else(|| {
            HipFftError::Hip(HipError::InvalidArgument {
                message: "missing VRAM scratch for HipRfftPlan2D::encode_forward".into(),
            })
        })?;
        let prec = self.row_rfft.gpu_precision();
        let kernels = self.row_rfft.kernels();
        let out_bytes = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let spec_span =
            checked_align_up(out_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_off = scratch_offset
            .checked_add(spec_span)
            .ok_or(FftError::SizeOverflow)?;
        let b_sc = batch.checked_mul(sc).ok_or(FftError::SizeOverflow)?;

        // SAFETY: Caller guarantees disjoint buffers covering verified byte sizes.
        unsafe {
            self.row_rfft.encode_forward_target(
                target,
                dev_real,
                real_offset,
                dev_spec,
                spec_offset,
                Some(scratch),
                inner_off,
                b_rows,
            )?;
            encode_transpose_target(
                target,
                kernels,
                dev_spec,
                spec_offset,
                scratch,
                scratch_offset,
                self.rows,
                sc,
                batch,
            )?;
            self.col_fft.encode_passes_target(
                target,
                scratch,
                scratch_offset,
                Some(scratch),
                inner_off,
                b_sc,
                false,
                1.0,
            )?;
            encode_transpose_target(
                target,
                kernels,
                scratch,
                scratch_offset,
                dev_spec,
                spec_offset,
                sc,
                self.rows,
                batch,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_forward_target(
        &self,
        target: &mut DispatchTarget<'_>,
        dev_real: &HipBuffer,
        real_offset: usize,
        dev_spec: &HipBuffer,
        spec_offset: usize,
        scratch: &HipBuffer,
        scratch_offset: usize,
        batch: usize,
    ) -> Result<(), HipFftError> {
        // SAFETY: Caller guarantees buffer bounds and lifetimes.
        unsafe {
            self.encode_forward_target_opt(
                target,
                dev_real,
                real_offset,
                dev_spec,
                spec_offset,
                Some(scratch),
                scratch_offset,
                batch,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_inverse_scaled_target(
        &self,
        target: &mut DispatchTarget<'_>,
        dev_spec: &HipBuffer,
        spec_offset: usize,
        dev_real: &HipBuffer,
        real_offset: usize,
        scratch: &HipBuffer,
        scratch_offset: usize,
        batch: usize,
        scale: f64,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let prec = self.row_rfft.gpu_precision();
        let sc = self.row_rfft.spectrum_len();
        let in_bytes = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let spec_span =
            checked_align_up(in_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let b_rows = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;

        if let Some((pipeline, tile, block_x, p_cap, smem_bytes)) = &self.col_zt {
            let inner_off = scratch_offset
                .checked_add(spec_span)
                .ok_or(FftError::SizeOverflow)?;
            let gx = to_u32(sc.div_ceil(*tile))?;
            let p2_params = FourStepPassParams {
                n1: to_u32(sc)?,
                n2: to_u32(self.rows)?,
                batch: to_u32(batch)?,
                inverse: 1,
                p_cap: *p_cap,
                need_scale: 0,
                scale_hi: 1.0,
                scale_lo: 0.0,
                scale_f64: 1.0,
            };
            // SAFETY: Out-of-place column IFFT keeps `dev_spec` read-only and writes `scratch`;
            // row IRFFT reads `scratch` and writes `dev_real` with `scale`.
            unsafe {
                target.launch_explicit(
                    pipeline,
                    &[(dev_spec, spec_offset), (scratch, scratch_offset)],
                    &p2_params,
                    Dim3::new_2d(gx, to_u32(batch)?),
                    Dim3::new_1d(*block_x),
                    *smem_bytes,
                )?;
                self.row_rfft.encode_inverse_scaled_target(
                    target,
                    scratch,
                    scratch_offset,
                    dev_real,
                    real_offset,
                    Some(scratch),
                    inner_off,
                    b_rows,
                    scale,
                )?;
            }
            return Ok(());
        }

        let kernels = self.row_rfft.kernels();
        let spec_b_off = scratch_offset
            .checked_add(spec_span)
            .ok_or(FftError::SizeOverflow)?;
        let inner_off = spec_b_off
            .checked_add(spec_span)
            .ok_or(FftError::SizeOverflow)?;
        let b_sc = batch.checked_mul(sc).ok_or(FftError::SizeOverflow)?;

        // SAFETY: Disjoint scratch sub-ranges `[scratch_offset..spec_b_off]`,
        // `[spec_b_off..inner_off]`, and `[inner_off..]`.
        unsafe {
            encode_transpose_target(
                target,
                kernels,
                dev_spec,
                spec_offset,
                scratch,
                scratch_offset,
                self.rows,
                sc,
                batch,
            )?;
            self.col_fft.encode_passes_target(
                target,
                scratch,
                scratch_offset,
                Some(scratch),
                inner_off,
                b_sc,
                true,
                1.0,
            )?;
            encode_transpose_target(
                target,
                kernels,
                scratch,
                scratch_offset,
                scratch,
                spec_b_off,
                sc,
                self.rows,
                batch,
            )?;
            self.row_rfft.encode_inverse_scaled_target(
                target,
                scratch,
                spec_b_off,
                dev_real,
                real_offset,
                Some(scratch),
                inner_off,
                b_rows,
                scale,
            )?;
        }
        Ok(())
    }

    fn validate_device_io(
        &self,
        dev_real: &HipBuffer,
        dev_spec: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
        inverse: bool,
        op: &str,
    ) -> Result<(), HipFftError> {
        let prec = self.gpu_precision();
        let need_real = batch
            .checked_mul(self.real_len())
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_spec = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch, inverse)?;
        if dev_real.logical_bytes() < need_real {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipRfftPlan2D::{op} real buffer too small ({} < {need_real})",
                    dev_real.logical_bytes()
                ),
            }
            .into());
        }
        if dev_spec.logical_bytes() < need_spec {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipRfftPlan2D::{op} spec buffer too small ({} < {need_spec})",
                    dev_spec.logical_bytes()
                ),
            }
            .into());
        }
        if scratch.logical_bytes() < need_scratch {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipRfftPlan2D::{op} scratch buffer too small ({} < {need_scratch})",
                    scratch.logical_bytes()
                ),
            }
            .into());
        }
        Ok(())
    }

    /// Execute `batch` forward 2D RFFTs directly on VRAM-resident buffers (zero PCIe DMA),
    /// auto-caching the multi-pass DAG in a `HipGraphExec` when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or execution fails.
    pub fn forward_device(
        &self,
        dev_real: &HipBuffer,
        dev_spec: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }
        self.validate_device_io(dev_real, dev_spec, scratch, batch, false, "forward_device")?;
        let key = GraphCacheKey::from_3(
            1,
            batch,
            dev_real.device_addr(),
            dev_spec.device_addr(),
            scratch.device_addr(),
            0,
        );
        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_forward_target(
                        &mut target,
                        dev_real,
                        0,
                        dev_spec,
                        0,
                        scratch,
                        0,
                        batch,
                    )
                })?
        } {
            return Ok(ms);
        }
        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_forward_target(&mut target, dev_real, 0, dev_spec, 0, scratch, 0, batch)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Execute `batch` inverse 2D IRFFTs directly on VRAM-resident buffers (zero PCIe DMA),
    /// auto-caching the multi-pass DAG in a `HipGraphExec` when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or execution fails.
    pub fn inverse_device(
        &self,
        dev_spec: &HipBuffer,
        dev_real: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        norm: Normalization,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }
        self.validate_device_io(dev_real, dev_spec, scratch, batch, true, "inverse_device")?;
        let scale = norm
            .scale_factor(Direction::Inverse, self.real_len())
            .unwrap_or(1.0);
        let key = GraphCacheKey::from_3(
            2,
            batch,
            dev_spec.device_addr(),
            dev_real.device_addr(),
            scratch.device_addr(),
            crate::graph::norm_tag(norm),
        );
        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_inverse_scaled_target(
                        &mut target,
                        dev_spec,
                        0,
                        dev_real,
                        0,
                        scratch,
                        0,
                        batch,
                        scale,
                    )
                })?
        } {
            return Ok(ms);
        }
        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_inverse_scaled_target(
                &mut target,
                dev_spec,
                0,
                dev_real,
                0,
                scratch,
                0,
                batch,
                scale,
            )?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Capture forward 2D RFFT (`dev_real` -> `dev_spec`) into a replayable [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or capture fails.
    pub fn capture_forward_graph(
        &self,
        dev_real: &HipBuffer,
        dev_spec: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(
            dev_real,
            dev_spec,
            scratch,
            batch,
            false,
            "capture_forward_graph",
        )?;
        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_forward_target(target, dev_real, 0, dev_spec, 0, scratch, 0, batch)
            }
        })
    }

    /// Capture inverse 2D IRFFT (`dev_spec` -> `dev_real`) into a replayable [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or capture fails.
    pub fn capture_inverse_graph(
        &self,
        dev_spec: &HipBuffer,
        dev_real: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
        norm: Normalization,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(
            dev_real,
            dev_spec,
            scratch,
            batch,
            true,
            "capture_inverse_graph",
        )?;
        let scale = norm
            .scale_factor(Direction::Inverse, self.real_len())
            .unwrap_or(1.0);
        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_inverse_scaled_target(
                    target, dev_spec, 0, dev_real, 0, scratch, 0, batch, scale,
                )
            }
        })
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
        let r_plane = self.real_len();
        let s_plane = self.spectrum_len();
        if !input.len().is_multiple_of(r_plane) {
            return Err(FftError::BatchLengthMismatch {
                stride: r_plane,
                actual: input.len(),
            }
            .into());
        }
        let batch = input.len() / r_plane;
        let expected_out = batch.checked_mul(s_plane).ok_or(FftError::SizeOverflow)?;
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let prec = self.row_rfft.gpu_precision();
        let in_bytes = input
            .len()
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(batch, false)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scratch_bytes)?;
        S::pack_real_pinned(prec, input, pin_in);

        flight.record_start()?;
        // SAFETY: All pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_forward_target_opt(
                &mut target,
                dev_in,
                0,
                dev_out,
                0,
                scratch.as_deref(),
                0,
                batch,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(prec, pin_out, output);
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
        let s_plane = self.spectrum_len();
        let r_plane = self.real_len();
        if !input.len().is_multiple_of(s_plane) {
            return Err(FftError::BatchLengthMismatch {
                stride: s_plane,
                actual: input.len(),
            }
            .into());
        }
        let batch = input.len() / s_plane;
        let expected_out = batch.checked_mul(r_plane).ok_or(FftError::SizeOverflow)?;
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let prec = self.row_rfft.gpu_precision();
        let in_bytes = input
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(batch, true)?;
        let scale = norm
            .scale_factor(Direction::Inverse, r_plane)
            .unwrap_or(1.0);

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scratch_bytes)?;
        let scratch = scratch.expect("2D IRFFT requires transpose scratch");
        S::pack_complex_pinned(prec, input, pin_in);

        flight.record_start()?;
        // SAFETY: All pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_inverse_scaled_target(
                &mut target,
                dev_in,
                0,
                dev_out,
                0,
                scratch,
                0,
                batch,
                scale,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_real_pinned(prec, pin_out, output);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Execute a single forward 2D RFFT using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if input.len() != self.real_len() {
            return Err(FftError::LengthMismatch {
                expected: self.real_len(),
                actual: input.len(),
            }
            .into());
        }
        self.forward_batch_internal(input, output, ws)
    }

    /// Execute a single allocating forward 2D RFFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward(&self, input: &[S]) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.spectrum_len()];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.forward_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Execute a single unnormalized inverse 2D IRFFT using a reusable [`HipWorkspace`].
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

    /// Execute a single normalized (`1 / (rows * cols)`) inverse 2D IRFFT using a [`HipWorkspace`].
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

    /// Execute a single allocating unnormalized inverse 2D IRFFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse(&self, input: &[Complex<S>]) -> Result<Vec<S>, HipFftError> {
        let mut out = vec![S::ZERO; self.real_len()];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.inverse_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Execute a single allocating normalized (`1 / (rows * cols)`) inverse 2D IRFFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized(&self, input: &[Complex<S>]) -> Result<Vec<S>, HipFftError> {
        let mut out = vec![S::ZERO; self.real_len()];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.inverse_normalized_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Execute a contiguous batch of forward 2D RFFTs using a reusable [`HipWorkspace`].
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

    /// Execute a contiguous batch of unnormalized inverse 2D IRFFTs using a [`HipWorkspace`].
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

    /// Execute a contiguous batch of normalized inverse 2D IRFFTs using a [`HipWorkspace`].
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
