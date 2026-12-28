//! 3D & batched AMD HIP GPU complex FFT ([`HipFftPlan3D`]) and real-to-complex FFT
//! ([`HipRfftPlan3D`]) over row-major `(nx, ny, nz)` volumes inside a single
//! [`cauldrun_hip::HipFlight`] or replayable [`crate::HipCapturedPlan`] (`HipGraphExec`).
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
use crate::kernels::{FourStepPassParams, GpuPrecision, ScaleCopyParams};
use crate::plan1d::{
    HipFftPlan, SUB_BUFFER_ALIGN, checked_align_up, encode_transpose_target, fs_pass2_pipeline,
    fs_tile_block_pcap, is_unit_scale, to_u32,
};
use crate::rfft::HipRfftPlan;
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

struct ZtAxis {
    pipeline: Arc<HipPipeline>,
    tile: usize,
    block_x: u32,
    p_cap: u32,
    smem_bytes: usize,
}

fn try_zt_axis(
    ctx: &HipContext,
    kernels: &crate::kernels::PrecisionKernels,
    len: usize,
    prec: GpuPrecision,
    max_smem: usize,
) -> Result<Option<ZtAxis>, HipFftError> {
    if let Some(pipeline) = fs_pass2_pipeline(kernels, len) {
        let (tile, block_x, p_cap) = fs_tile_block_pcap(ctx, len, prec);
        let smem_bytes = p_cap * prec.complex_bytes();
        if max_smem == 0 || smem_bytes <= max_smem {
            return Ok(Some(ZtAxis {
                pipeline,
                tile,
                block_x,
                p_cap: to_u32(p_cap)?,
                smem_bytes,
            }));
        }
    }
    Ok(None)
}

/// AMD HIP GPU 3D complex FFT plan over row-major `(nx, ny, nz)` volumes (`nz` contiguous).
pub struct HipFftPlan3D<S: HipScalar> {
    nx: usize,
    ny: usize,
    nz: usize,
    plan_x: HipFftPlan<S>,
    plan_y: HipFftPlan<S>,
    plan_z: HipFftPlan<S>,
    zt_xy: Option<(ZtAxis, ZtAxis)>,
    graph_cache: PlanGraphCache,
}

impl<S: HipScalar> fmt::Debug for HipFftPlan3D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipFftPlan3D")
            .field("scalar", &S::LABEL)
            .field("shape", &(self.nx, self.ny, self.nz))
            .finish()
    }
}

impl<S: HipScalar> HipFftPlan3D<S> {
    /// Construct a 3D complex GPU FFT plan for `(nx, ny, nz)` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn new(nx: usize, ny: usize, nz: usize) -> Result<Self, HipFftError> {
        Self::with_precision(nx, ny, nz, HipFftPrecision::Auto)
    }

    /// Construct a 3D complex GPU FFT plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(
        nx: usize,
        ny: usize,
        nz: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, nx, ny, nz, precision)
    }

    /// Construct a 3D complex GPU FFT plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        nx: usize,
        ny: usize,
        nz: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(FftError::ZeroLength.into());
        }
        let total = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let plan_x = HipFftPlan::<S>::with_context_and_precision(ctx, nx, precision)?;
        let plan_y = HipFftPlan::<S>::with_context_and_precision(ctx, ny, precision)?;
        let plan_z = HipFftPlan::<S>::with_context_and_precision(ctx, nz, precision)?;
        let prec = plan_z.gpu_precision();
        let kernels = plan_z.kernels();
        let max_smem = ctx.info().shared_mem_per_block;
        let zt_xy = match (
            try_zt_axis(ctx, kernels, nx, prec, max_smem)?,
            try_zt_axis(ctx, kernels, ny, prec, max_smem)?,
        ) {
            (Some(ax), Some(ay)) => Some((ax, ay)),
            _ => None,
        };
        Ok(Self {
            nx,
            ny,
            nz,
            plan_x,
            plan_y,
            plan_z,
            zt_xy,
            graph_cache: PlanGraphCache::new(),
        })
    }

    /// Volume dimensions `(nx, ny, nz)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.nz)
    }

    /// Total complex elements per volume (`nx * ny * nz`).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nx == 0 || self.ny == 0 || self.nz == 0
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.plan_z.context()
    }

    #[inline]
    pub(crate) fn gpu_precision(&self) -> GpuPrecision {
        self.plan_z.gpu_precision()
    }

    /// Required VRAM scratch buffer size in bytes for `batch` 3D complex transforms.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, HipFftError> {
        if batch == 0 {
            return Ok(0);
        }
        let bz = batch
            .checked_mul(self.nx)
            .and_then(|v| v.checked_mul(self.ny))
            .ok_or(FftError::SizeOverflow)?;
        if self.zt_xy.is_some() {
            return self.plan_z.checked_scratch_bytes(bz);
        }
        let cbytes = self.plan_z.gpu_precision().complex_bytes();
        let vol_raw = batch
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(cbytes))
            .ok_or(FftError::SizeOverflow)?;
        let vol_span = checked_align_up(vol_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let bx = batch
            .checked_mul(self.ny)
            .and_then(|v| v.checked_mul(self.nz))
            .ok_or(FftError::SizeOverflow)?;
        let by = batch
            .checked_mul(self.nx)
            .and_then(|v| v.checked_mul(self.nz))
            .ok_or(FftError::SizeOverflow)?;
        let inner = self
            .plan_x
            .checked_scratch_bytes(bx)?
            .max(self.plan_y.checked_scratch_bytes(by)?)
            .max(self.plan_z.checked_scratch_bytes(bz)?);
        vol_span
            .checked_add(inner)
            .ok_or(FftError::SizeOverflow.into())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_passes_target_opt(
        &self,
        target: &mut DispatchTarget<'_>,
        dev: &HipBuffer,
        dev_off: usize,
        scratch: Option<&HipBuffer>,
        scratch_off: usize,
        batch: usize,
        inverse: bool,
        scale: f64,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let b_nx = batch.checked_mul(self.nx).ok_or(FftError::SizeOverflow)?;
        let ny_nz = self.ny.checked_mul(self.nz).ok_or(FftError::SizeOverflow)?;
        let bz = b_nx.checked_mul(self.ny).ok_or(FftError::SizeOverflow)?;

        if let Some((ax, ay)) = &self.zt_xy {
            let inv_u32 = u32::from(inverse);
            let need_scale = !is_unit_scale(scale);
            let (scale_hi, scale_lo, scale_f64) = S::scale_components(scale);

            let py_params = FourStepPassParams {
                n1: to_u32(self.nz)?,
                n2: to_u32(self.ny)?,
                batch: to_u32(b_nx)?,
                inverse: inv_u32,
                p_cap: ay.p_cap,
                need_scale: 0,
                scale_hi: 1.0,
                scale_lo: 0.0,
                scale_f64: 1.0,
            };
            let px_params = FourStepPassParams {
                n1: to_u32(ny_nz)?,
                n2: to_u32(self.nx)?,
                batch: to_u32(batch)?,
                inverse: inv_u32,
                p_cap: ax.p_cap,
                need_scale: u32::from(need_scale),
                scale_hi,
                scale_lo,
                scale_f64,
            };
            let gxy = to_u32(self.nz.div_ceil(ay.tile))?;
            let gxx = to_u32(ny_nz.div_ceil(ax.tile))?;

            // SAFETY: 3-pass zero-transpose 3D FFT: Z in-place -> Y in-place -> X in-place.
            unsafe {
                self.plan_z.encode_passes_target(
                    target,
                    dev,
                    dev_off,
                    scratch,
                    scratch_off,
                    bz,
                    inverse,
                    1.0,
                )?;
                target.launch_explicit(
                    &ay.pipeline,
                    &[(dev, dev_off), (dev, dev_off)],
                    &py_params,
                    Dim3::new_2d(gxy, to_u32(b_nx)?),
                    Dim3::new_1d(ay.block_x),
                    ay.smem_bytes,
                )?;
                target.launch_explicit(
                    &ax.pipeline,
                    &[(dev, dev_off), (dev, dev_off)],
                    &px_params,
                    Dim3::new_2d(gxx, to_u32(batch)?),
                    Dim3::new_1d(ax.block_x),
                    ax.smem_bytes,
                )?;
            }
            return Ok(());
        }

        let scratch = scratch.ok_or_else(|| {
            HipFftError::Hip(HipError::InvalidArgument {
                message: "missing VRAM scratch for transposed HipFftPlan3D".into(),
            })
        })?;
        let prec = self.plan_z.gpu_precision();
        let kernels = self.plan_z.kernels();
        let data_bytes = batch
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let vol_span =
            checked_align_up(data_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_off = scratch_off
            .checked_add(vol_span)
            .ok_or(FftError::SizeOverflow)?;

        let bx = batch.checked_mul(ny_nz).ok_or(FftError::SizeOverflow)?;
        let by = b_nx.checked_mul(self.nz).ok_or(FftError::SizeOverflow)?;

        // SAFETY: Caller guarantees `dev[dev_off..]` and `scratch[scratch_off..]` are disjoint
        // and sized for `batch` volumes + inner 1D scratch until completion.
        unsafe {
            if self.nx > 1 && self.ny > 1 && self.nz > 1 {
                // 3-cyclic-transpose path: replaces the 4th tiled 2D transpose with a linear
                // contiguous `scale_copy` that also fuses final normalization.
                let total = batch
                    .checked_mul(self.len())
                    .ok_or(FftError::SizeOverflow)?;
                let total_u32 = to_u32(total)?;
                let (scale_hi, scale_lo, scale_f64) = S::scale_components(scale);

                // 1. Axis z on `dev` `(nx, ny, nz)`
                self.plan_z.encode_passes_target(
                    target,
                    dev,
                    dev_off,
                    Some(scratch),
                    inner_off,
                    bz,
                    inverse,
                    1.0,
                )?;

                // T1: `(nx*ny, nz)` -> `(nz, nx, ny)` in `scratch`
                encode_transpose_target(
                    target,
                    kernels,
                    dev,
                    dev_off,
                    scratch,
                    scratch_off,
                    self.nx * self.ny,
                    self.nz,
                    batch,
                )?;

                // 2. Axis y on `scratch` `(nz, nx, ny)`
                self.plan_y.encode_passes_target(
                    target,
                    scratch,
                    scratch_off,
                    Some(scratch),
                    inner_off,
                    by,
                    inverse,
                    1.0,
                )?;

                // T2: `(nz*nx, ny)` -> `(ny, nz, nx)` in `dev`
                encode_transpose_target(
                    target,
                    kernels,
                    scratch,
                    scratch_off,
                    dev,
                    dev_off,
                    self.nz * self.nx,
                    self.ny,
                    batch,
                )?;

                // 3. Axis x on `dev` `(ny, nz, nx)`
                self.plan_x.encode_passes_target(
                    target,
                    dev,
                    dev_off,
                    Some(scratch),
                    inner_off,
                    bx,
                    inverse,
                    1.0,
                )?;

                // T3: `(ny*nz, nx)` -> `(nx, ny, nz)` in `scratch`
                encode_transpose_target(
                    target,
                    kernels,
                    dev,
                    dev_off,
                    scratch,
                    scratch_off,
                    ny_nz,
                    self.nx,
                    batch,
                )?;

                // Contiguous linear copy + fused normalization back to `dev`.
                let copy_params = ScaleCopyParams {
                    count: total_u32,
                    _pad0: 0,
                    scale_hi,
                    scale_lo,
                    scale_f64,
                };
                target.launch_1d(
                    &kernels.scale_copy,
                    &[(scratch, scratch_off), (dev, dev_off)],
                    &copy_params,
                    total,
                )?;

                return Ok(());
            }

            // Degenerate 3D cases (`nx == 1`, `ny == 1`, or `nz == 1`): skip trivial axes and
            // redundant transposes.
            let scale_x = if self.nx > 1 { scale } else { 1.0 };
            let scale_y = if self.nx == 1 && self.ny > 1 {
                scale
            } else {
                1.0
            };
            let scale_z = if self.nx == 1 && self.ny == 1 {
                scale
            } else {
                1.0
            };

            if self.nz > 1 || (self.nx == 1 && self.ny == 1) {
                self.plan_z.encode_passes_target(
                    target,
                    dev,
                    dev_off,
                    Some(scratch),
                    inner_off,
                    bz,
                    inverse,
                    scale_z,
                )?;
            }

            if self.ny > 1 {
                if self.nz > 1 {
                    encode_transpose_target(
                        target,
                        kernels,
                        dev,
                        dev_off,
                        scratch,
                        scratch_off,
                        self.ny,
                        self.nz,
                        b_nx,
                    )?;
                    self.plan_y.encode_passes_target(
                        target,
                        scratch,
                        scratch_off,
                        Some(scratch),
                        inner_off,
                        by,
                        inverse,
                        scale_y,
                    )?;
                    encode_transpose_target(
                        target,
                        kernels,
                        scratch,
                        scratch_off,
                        dev,
                        dev_off,
                        self.nz,
                        self.ny,
                        b_nx,
                    )?;
                } else {
                    self.plan_y.encode_passes_target(
                        target,
                        dev,
                        dev_off,
                        Some(scratch),
                        inner_off,
                        by,
                        inverse,
                        scale_y,
                    )?;
                }
            }

            if self.nx > 1 {
                if ny_nz > 1 {
                    encode_transpose_target(
                        target,
                        kernels,
                        dev,
                        dev_off,
                        scratch,
                        scratch_off,
                        self.nx,
                        ny_nz,
                        batch,
                    )?;
                    self.plan_x.encode_passes_target(
                        target,
                        scratch,
                        scratch_off,
                        Some(scratch),
                        inner_off,
                        bx,
                        inverse,
                        scale_x,
                    )?;
                    encode_transpose_target(
                        target,
                        kernels,
                        scratch,
                        scratch_off,
                        dev,
                        dev_off,
                        ny_nz,
                        self.nx,
                        batch,
                    )?;
                } else {
                    self.plan_x.encode_passes_target(
                        target,
                        dev,
                        dev_off,
                        Some(scratch),
                        inner_off,
                        bx,
                        inverse,
                        scale_x,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Encode in-place 3D FFT passes onto `target`.
    ///
    /// # Safety
    /// Buffers must be disjoint, sized for `batch` volumes + scratch, and alive until completion.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_passes_target(
        &self,
        target: &mut DispatchTarget<'_>,
        dev: &HipBuffer,
        dev_off: usize,
        scratch: &HipBuffer,
        scratch_off: usize,
        batch: usize,
        inverse: bool,
        scale: f64,
    ) -> Result<(), HipFftError> {
        // SAFETY: Caller guarantees buffer bounds and lifetimes.
        unsafe {
            self.encode_passes_target_opt(
                target,
                dev,
                dev_off,
                Some(scratch),
                scratch_off,
                batch,
                inverse,
                scale,
            )
        }
    }

    /// Encode in-place 3D FFT passes onto `flight`.
    ///
    /// # Safety
    /// Buffers must be disjoint, sufficiently sized, and alive until `flight.synchronize()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_passes(
        &self,
        flight: &HipFlight,
        dev: &HipBuffer,
        dev_off: usize,
        scratch: Option<&HipBuffer>,
        scratch_off: usize,
        batch: usize,
        inverse: bool,
        scale: f64,
    ) -> Result<(), HipFftError> {
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Caller guarantees buffer bounds and lifetimes through `flight.synchronize()`.
        unsafe {
            self.encode_passes_target_opt(
                &mut target,
                dev,
                dev_off,
                scratch,
                scratch_off,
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
                    "HipFftPlan3D::{op} data buffer too small ({} < {need_data})",
                    data.logical_bytes()
                ),
            }
            .into());
        }
        let need_scratch = self.checked_scratch_bytes(batch)?;
        if scratch.logical_bytes() < need_scratch {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipFftPlan3D::{op} scratch buffer too small ({} < {need_scratch})",
                    scratch.logical_bytes()
                ),
            }
            .into());
        }
        Ok(())
    }

    /// Asynchronously enqueue `batch` 3D complex FFTs in-place on `data` onto `flight`.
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

    /// Execute `batch` 3D complex FFTs directly on VRAM-resident `data` (zero PCIe DMA),
    /// auto-caching the 7-pass DAG in a `HipGraphExec` when supported.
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
        if self.zt_xy.is_none() {
            let key = GraphCacheKey::from_3(
                1,
                batch,
                data.device_addr(),
                scratch.device_addr(),
                0,
                (u64::from(inverse) << 2) | crate::graph::norm_tag(norm),
            );
            // SAFETY: `self`, `data`, and `scratch` remain live and exclusive through synchronous replay.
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

    /// Record `batch` in-place 3D complex FFTs into a composable [`HipFftGraph`].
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
                    "HipFftPlan3D::encode_device data buffer too small ({} < {need_data})",
                    data_buf.logical_bytes()
                ),
            }
            .into());
        }
        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_buf =
            graph.resolve_scratch(scratch.into(), need_scratch, &[data_buf], "HipFftPlan3D")?;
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

    /// Capture the full 3D multi-pass FFT DAG over persistent VRAM buffers into a replayable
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
        let vol = self.len();
        if !data.len().is_multiple_of(vol) {
            return Err(FftError::BatchLengthMismatch {
                stride: vol,
                actual: data.len(),
            }
            .into());
        }
        let batch = data.len() / vol;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, vol).unwrap_or(1.0);
        let prec = self.plan_z.gpu_precision();
        let data_bytes = data
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(batch)?;

        let (flight, pin, dev, scratch) = ws.acquire_inplace(data_bytes, scratch_bytes)?;
        S::pack_complex_pinned(prec, data, pin);

        flight.record_start()?;
        // SAFETY: `scratch` and `dev` are disjoint pooled allocations alive until synchronization.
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

    /// Execute a single in-place forward 3D FFT using a reusable [`HipWorkspace`].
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

    /// Execute a single in-place unnormalized inverse 3D FFT using a reusable [`HipWorkspace`].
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

    /// Execute a single in-place normalized (`1 / (nx * ny * nz)`) inverse 3D FFT.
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

    /// Execute a single allocating forward 3D FFT returning a new `Vec<Complex<S>>`
    /// (matching [`furrier_core::FftPlan3D::forward`] and `MetalFftPlan3D::forward`).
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

    /// Execute a single allocating unnormalized inverse 3D FFT returning a new `Vec<Complex<S>>`.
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

    /// Execute a single allocating normalized (`1 / (nx * ny * nz)`) inverse 3D FFT returning a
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

    /// Execute a single in-place forward 3D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_in_place(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.forward_with(buf, &mut ws)
    }

    /// Execute a single in-place unnormalized inverse 3D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_in_place(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.inverse_with(buf, &mut ws)
    }

    /// Execute a single in-place normalized inverse 3D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_in_place(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.inverse_normalized_with(buf, &mut ws)
    }

    /// Execute a contiguous batch of 3D FFTs in-place with explicit [`Direction`] and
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
}

mod rfft;

pub use rfft::HipRfftPlan3D;
