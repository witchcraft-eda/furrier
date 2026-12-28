//! 3D real-to-complex AMD HIP GPU FFT plan (`HipRfftPlan3D`).

use super::*;

/// AMD HIP GPU 3D real-to-complex (`RFFT3D`) and complex-to-real (`IRFFT3D`) plan.
///
/// Maps real `(nx, ny, nz)` volumes to Hermitian complex `(nx, ny, nz / 2 + 1)` spectra (and back).
pub struct HipRfftPlan3D<S: HipScalar> {
    nx: usize,
    ny: usize,
    nz: usize,
    plan_x: HipFftPlan<S>,
    plan_y: HipFftPlan<S>,
    rfft_z: HipRfftPlan<S>,
    zt_xy: Option<(ZtAxis, ZtAxis)>,
    graph_cache: PlanGraphCache,
}

impl<S: HipScalar> fmt::Debug for HipRfftPlan3D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipRfftPlan3D")
            .field("scalar", &S::LABEL)
            .field("shape", &(self.nx, self.ny, self.nz))
            .field("spectrum_shape", &self.spectrum_shape())
            .finish()
    }
}

impl<S: HipScalar> HipRfftPlan3D<S> {
    /// Construct a 3D real-to-complex GPU FFT plan for `(nx, ny, nz)` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn new(nx: usize, ny: usize, nz: usize) -> Result<Self, HipFftError> {
        Self::with_precision(nx, ny, nz, HipFftPrecision::Auto)
    }

    /// Construct a 3D real-to-complex GPU FFT plan with an explicit [`HipFftPrecision`].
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

    /// Construct a 3D real-to-complex GPU FFT plan bound to `ctx` and `precision`.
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
        let rfft_z = HipRfftPlan::<S>::with_context_and_precision(ctx, nz, precision)?;
        let prec = rfft_z.gpu_precision();
        let kernels = rfft_z.kernels();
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
            rfft_z,
            zt_xy,
            graph_cache: PlanGraphCache::new(),
        })
    }

    /// Real volume dimensions `(nx, ny, nz)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.nz)
    }

    /// Complex half-spectrum dimensions `(nx, ny, nz / 2 + 1)`.
    #[must_use]
    #[inline]
    pub fn spectrum_shape(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.rfft_z.spectrum_len())
    }

    /// Number of real elements per volume (`nx * ny * nz`).
    #[must_use]
    #[inline]
    pub fn real_len(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    /// Number of complex elements per half-spectrum volume (`nx * ny * (nz / 2 + 1)`).
    #[must_use]
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.nx * self.ny * self.rfft_z.spectrum_len()
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.rfft_z.context()
    }

    #[inline]
    pub(crate) fn gpu_precision(&self) -> GpuPrecision {
        self.rfft_z.gpu_precision()
    }

    #[inline]
    pub(crate) fn kernels(&self) -> &'static crate::kernels::PrecisionKernels {
        self.rfft_z.kernels()
    }

    /// Required VRAM scratch buffer size in bytes for `batch` 3D RFFT/IRFFT transforms.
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
        let cbytes = self.rfft_z.gpu_precision().complex_bytes();
        let sz = self.rfft_z.spectrum_len();
        let spec_raw = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(cbytes))
            .ok_or(FftError::SizeOverflow)?;
        let spec_span =
            checked_align_up(spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let b_nx = batch.checked_mul(self.nx).ok_or(FftError::SizeOverflow)?;
        let bz = b_nx.checked_mul(self.ny).ok_or(FftError::SizeOverflow)?;

        if self.zt_xy.is_some() {
            let z_s = self.rfft_z.checked_scratch_bytes(bz)?;
            return if inverse {
                spec_span
                    .checked_add(z_s)
                    .ok_or(FftError::SizeOverflow.into())
            } else {
                Ok(z_s)
            };
        }

        let bx = batch
            .checked_mul(self.ny)
            .and_then(|v| v.checked_mul(sz))
            .ok_or(FftError::SizeOverflow)?;
        let by = b_nx.checked_mul(sz).ok_or(FftError::SizeOverflow)?;
        let inner = self
            .plan_x
            .checked_scratch_bytes(bx)?
            .max(self.plan_y.checked_scratch_bytes(by)?)
            .max(self.rfft_z.checked_scratch_bytes(bz)?);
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
        let sz = self.rfft_z.spectrum_len();
        let b_nx = batch.checked_mul(self.nx).ok_or(FftError::SizeOverflow)?;
        let ny_sz = self.ny.checked_mul(sz).ok_or(FftError::SizeOverflow)?;
        let bz = b_nx.checked_mul(self.ny).ok_or(FftError::SizeOverflow)?;

        if let Some((ax, ay)) = &self.zt_xy {
            let py_params = FourStepPassParams {
                n1: to_u32(sz)?,
                n2: to_u32(self.ny)?,
                batch: to_u32(b_nx)?,
                inverse: 0,
                p_cap: ay.p_cap,
                need_scale: 0,
                scale_hi: 1.0,
                scale_lo: 0.0,
                scale_f64: 1.0,
            };
            let px_params = FourStepPassParams {
                n1: to_u32(ny_sz)?,
                n2: to_u32(self.nx)?,
                batch: to_u32(batch)?,
                inverse: 0,
                p_cap: ax.p_cap,
                need_scale: 0,
                scale_hi: 1.0,
                scale_lo: 0.0,
                scale_f64: 1.0,
            };
            let gxy = to_u32(sz.div_ceil(ay.tile))?;
            let gxx = to_u32(ny_sz.div_ceil(ax.tile))?;
            // SAFETY: 3-pass zero-transpose 3D RFFT: RFFT(z) -> in-place Y -> in-place X.
            unsafe {
                self.rfft_z.encode_forward_target(
                    target,
                    dev_real,
                    real_offset,
                    dev_spec,
                    spec_offset,
                    scratch,
                    scratch_offset,
                    bz,
                )?;
                target.launch_explicit(
                    &ay.pipeline,
                    &[(dev_spec, spec_offset), (dev_spec, spec_offset)],
                    &py_params,
                    Dim3::new_2d(gxy, to_u32(b_nx)?),
                    Dim3::new_1d(ay.block_x),
                    ay.smem_bytes,
                )?;
                target.launch_explicit(
                    &ax.pipeline,
                    &[(dev_spec, spec_offset), (dev_spec, spec_offset)],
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
                message: "missing VRAM scratch for HipRfftPlan3D::encode_forward".into(),
            })
        })?;
        let prec = self.rfft_z.gpu_precision();
        let kernels = self.rfft_z.kernels();
        let out_bytes = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let spec_span =
            checked_align_up(out_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_off = scratch_offset
            .checked_add(spec_span)
            .ok_or(FftError::SizeOverflow)?;

        let sz_ny = sz.checked_mul(self.ny).ok_or(FftError::SizeOverflow)?;
        let bx = batch.checked_mul(sz_ny).ok_or(FftError::SizeOverflow)?;
        let by = b_nx.checked_mul(sz).ok_or(FftError::SizeOverflow)?;

        // SAFETY: Caller guarantees disjoint buffers sized for `batch` volumes + scratch.
        unsafe {
            if self.nx > 1 && self.ny > 1 && sz > 1 {
                // 3-cyclic-transpose zero-extra-copy path:
                // rfft_z (`real -> scratch`), T1 (`scratch -> spec`), fft_y (`spec`),
                // T2 (`spec -> scratch`), fft_x (`scratch`), T3 (`scratch -> spec`).
                self.rfft_z.encode_forward_target(
                    target,
                    dev_real,
                    real_offset,
                    scratch,
                    scratch_offset,
                    Some(scratch),
                    inner_off,
                    bz,
                )?;
                encode_transpose_target(
                    target,
                    kernels,
                    scratch,
                    scratch_offset,
                    dev_spec,
                    spec_offset,
                    self.nx * self.ny,
                    sz,
                    batch,
                )?;
                self.plan_y.encode_passes_target(
                    target,
                    dev_spec,
                    spec_offset,
                    Some(scratch),
                    inner_off,
                    by,
                    false,
                    1.0,
                )?;
                encode_transpose_target(
                    target,
                    kernels,
                    dev_spec,
                    spec_offset,
                    scratch,
                    scratch_offset,
                    sz * self.nx,
                    self.ny,
                    batch,
                )?;
                self.plan_x.encode_passes_target(
                    target,
                    scratch,
                    scratch_offset,
                    Some(scratch),
                    inner_off,
                    bx,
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
                    sz_ny,
                    self.nx,
                    batch,
                )?;
                return Ok(());
            }

            self.rfft_z.encode_forward_target(
                target,
                dev_real,
                real_offset,
                dev_spec,
                spec_offset,
                Some(scratch),
                inner_off,
                bz,
            )?;

            if self.ny > 1 {
                if sz > 1 {
                    encode_transpose_target(
                        target,
                        kernels,
                        dev_spec,
                        spec_offset,
                        scratch,
                        scratch_offset,
                        self.ny,
                        sz,
                        b_nx,
                    )?;
                    self.plan_y.encode_passes_target(
                        target,
                        scratch,
                        scratch_offset,
                        Some(scratch),
                        inner_off,
                        by,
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
                        sz,
                        self.ny,
                        b_nx,
                    )?;
                } else {
                    self.plan_y.encode_passes_target(
                        target,
                        dev_spec,
                        spec_offset,
                        Some(scratch),
                        inner_off,
                        by,
                        false,
                        1.0,
                    )?;
                }
            }

            if self.nx > 1 {
                if sz_ny > 1 {
                    encode_transpose_target(
                        target,
                        kernels,
                        dev_spec,
                        spec_offset,
                        scratch,
                        scratch_offset,
                        self.nx,
                        sz_ny,
                        batch,
                    )?;
                    self.plan_x.encode_passes_target(
                        target,
                        scratch,
                        scratch_offset,
                        Some(scratch),
                        inner_off,
                        bx,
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
                        sz_ny,
                        self.nx,
                        batch,
                    )?;
                } else {
                    self.plan_x.encode_passes_target(
                        target,
                        dev_spec,
                        spec_offset,
                        Some(scratch),
                        inner_off,
                        bx,
                        false,
                        1.0,
                    )?;
                }
            }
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
        let prec = self.rfft_z.gpu_precision();
        let sz = self.rfft_z.spectrum_len();
        let in_bytes = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let spec_span =
            checked_align_up(in_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let b_nx = batch.checked_mul(self.nx).ok_or(FftError::SizeOverflow)?;
        let ny_sz = self.ny.checked_mul(sz).ok_or(FftError::SizeOverflow)?;
        let bz = b_nx.checked_mul(self.ny).ok_or(FftError::SizeOverflow)?;

        if let Some((ax, ay)) = &self.zt_xy {
            let inner_off = scratch_offset
                .checked_add(spec_span)
                .ok_or(FftError::SizeOverflow)?;
            let px_params = FourStepPassParams {
                n1: to_u32(ny_sz)?,
                n2: to_u32(self.nx)?,
                batch: to_u32(batch)?,
                inverse: 1,
                p_cap: ax.p_cap,
                need_scale: 0,
                scale_hi: 1.0,
                scale_lo: 0.0,
                scale_f64: 1.0,
            };
            let py_params = FourStepPassParams {
                n1: to_u32(sz)?,
                n2: to_u32(self.ny)?,
                batch: to_u32(b_nx)?,
                inverse: 1,
                p_cap: ay.p_cap,
                need_scale: 0,
                scale_hi: 1.0,
                scale_lo: 0.0,
                scale_f64: 1.0,
            };
            let gxx = to_u32(ny_sz.div_ceil(ax.tile))?;
            let gxy = to_u32(sz.div_ceil(ay.tile))?;
            // SAFETY: 3-pass zero-transpose 3D IRFFT keeping `dev_spec` read-only.
            unsafe {
                target.launch_explicit(
                    &ax.pipeline,
                    &[(dev_spec, spec_offset), (scratch, scratch_offset)],
                    &px_params,
                    Dim3::new_2d(gxx, to_u32(batch)?),
                    Dim3::new_1d(ax.block_x),
                    ax.smem_bytes,
                )?;
                target.launch_explicit(
                    &ay.pipeline,
                    &[(scratch, scratch_offset), (scratch, scratch_offset)],
                    &py_params,
                    Dim3::new_2d(gxy, to_u32(b_nx)?),
                    Dim3::new_1d(ay.block_x),
                    ay.smem_bytes,
                )?;
                self.rfft_z.encode_inverse_scaled_target(
                    target,
                    scratch,
                    scratch_offset,
                    dev_real,
                    real_offset,
                    Some(scratch),
                    inner_off,
                    bz,
                    scale,
                )?;
            }
            return Ok(());
        }

        let kernels = self.rfft_z.kernels();
        let spec_b_off = scratch_offset
            .checked_add(spec_span)
            .ok_or(FftError::SizeOverflow)?;
        let inner_off = spec_b_off
            .checked_add(spec_span)
            .ok_or(FftError::SizeOverflow)?;

        let sz_ny = sz.checked_mul(self.ny).ok_or(FftError::SizeOverflow)?;
        let bx = batch.checked_mul(sz_ny).ok_or(FftError::SizeOverflow)?;
        let by = b_nx.checked_mul(sz).ok_or(FftError::SizeOverflow)?;

        // SAFETY: Disjoint scratch sub-ranges `[scratch_offset..spec_b_off]`,
        // `[spec_b_off..inner_off]`, and `[inner_off..]`.
        unsafe {
            if self.nx > 1 && self.ny > 1 && sz > 1 {
                // 3-cyclic-transpose zero-extra-copy path (leaving `dev_spec` read-only):
                // T1 (`dev_spec -> scratch_a`: (nx, ny*sz) -> (ny, sz, nx)), ifft_x (`scratch_a`),
                // T2 (`scratch_a -> scratch_b`: (ny, sz*nx) -> (sz, nx, ny)), ifft_y (`scratch_b`),
                // T3 (`scratch_b -> scratch_a`: (sz, nx*ny) -> (nx, ny, sz)), irfft_z (`scratch_a -> dev_real`).
                encode_transpose_target(
                    target,
                    kernels,
                    dev_spec,
                    spec_offset,
                    scratch,
                    scratch_offset,
                    self.nx,
                    sz_ny,
                    batch,
                )?;
                self.plan_x.encode_passes_target(
                    target,
                    scratch,
                    scratch_offset,
                    Some(scratch),
                    inner_off,
                    bx,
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
                    self.ny,
                    sz * self.nx,
                    batch,
                )?;
                self.plan_y.encode_passes_target(
                    target,
                    scratch,
                    spec_b_off,
                    Some(scratch),
                    inner_off,
                    by,
                    true,
                    1.0,
                )?;
                encode_transpose_target(
                    target,
                    kernels,
                    scratch,
                    spec_b_off,
                    scratch,
                    scratch_offset,
                    sz,
                    self.nx * self.ny,
                    batch,
                )?;
                self.rfft_z.encode_inverse_scaled_target(
                    target,
                    scratch,
                    scratch_offset,
                    dev_real,
                    real_offset,
                    Some(scratch),
                    inner_off,
                    bz,
                    scale,
                )?;
                return Ok(());
            }

            // Degenerate 3D cases (at least one axis == 1).
            encode_transpose_target(
                target,
                kernels,
                dev_spec,
                spec_offset,
                scratch,
                scratch_offset,
                self.ny,
                sz,
                b_nx,
            )?;
            encode_transpose_target(
                target,
                kernels,
                scratch,
                scratch_offset,
                scratch,
                spec_b_off,
                self.nx,
                sz_ny,
                batch,
            )?;
            self.plan_x.encode_passes_target(
                target,
                scratch,
                spec_b_off,
                Some(scratch),
                inner_off,
                bx,
                true,
                1.0,
            )?;
            encode_transpose_target(
                target,
                kernels,
                scratch,
                spec_b_off,
                scratch,
                scratch_offset,
                sz_ny,
                self.nx,
                batch,
            )?;
            self.plan_y.encode_passes_target(
                target,
                scratch,
                scratch_offset,
                Some(scratch),
                inner_off,
                by,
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
                sz,
                self.ny,
                b_nx,
            )?;
            self.rfft_z.encode_inverse_scaled_target(
                target,
                scratch,
                spec_b_off,
                dev_real,
                real_offset,
                Some(scratch),
                inner_off,
                bz,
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
                    "HipRfftPlan3D::{op} real buffer too small ({} < {need_real})",
                    dev_real.logical_bytes()
                ),
            }
            .into());
        }
        if dev_spec.logical_bytes() < need_spec {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipRfftPlan3D::{op} spec buffer too small ({} < {need_spec})",
                    dev_spec.logical_bytes()
                ),
            }
            .into());
        }
        if scratch.logical_bytes() < need_scratch {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipRfftPlan3D::{op} scratch buffer too small ({} < {need_scratch})",
                    scratch.logical_bytes()
                ),
            }
            .into());
        }
        Ok(())
    }

    /// Execute `batch` forward 3D RFFTs directly on VRAM-resident buffers (zero PCIe DMA),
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

    /// Execute `batch` inverse 3D IRFFTs directly on VRAM-resident buffers (zero PCIe DMA),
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

    /// Capture forward 3D RFFT into a replayable [`HipCapturedPlan`].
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

    /// Capture inverse 3D IRFFT into a replayable [`HipCapturedPlan`].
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
        let r_vol = self.real_len();
        let s_vol = self.spectrum_len();
        if !input.len().is_multiple_of(r_vol) {
            return Err(FftError::BatchLengthMismatch {
                stride: r_vol,
                actual: input.len(),
            }
            .into());
        }
        let batch = input.len() / r_vol;
        let expected_out = batch.checked_mul(s_vol).ok_or(FftError::SizeOverflow)?;
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let prec = self.rfft_z.gpu_precision();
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
        let s_vol = self.spectrum_len();
        let r_vol = self.real_len();
        if !input.len().is_multiple_of(s_vol) {
            return Err(FftError::BatchLengthMismatch {
                stride: s_vol,
                actual: input.len(),
            }
            .into());
        }
        let batch = input.len() / s_vol;
        let expected_out = batch.checked_mul(r_vol).ok_or(FftError::SizeOverflow)?;
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let prec = self.rfft_z.gpu_precision();
        let in_bytes = input
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(batch, true)?;
        let scale = norm.scale_factor(Direction::Inverse, r_vol).unwrap_or(1.0);

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scratch_bytes)?;
        let scratch = scratch.expect("3D IRFFT requires transpose scratch");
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

    /// Execute a single forward 3D RFFT using a reusable [`HipWorkspace`].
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

    /// Execute a single allocating forward 3D RFFT.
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

    /// Execute a single unnormalized inverse 3D IRFFT using a reusable [`HipWorkspace`].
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

    /// Execute a single normalized (`1 / (nx * ny * nz)`) inverse 3D IRFFT using a [`HipWorkspace`].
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

    /// Execute a single allocating normalized inverse 3D IRFFT.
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

    /// Execute a contiguous batch of forward 3D RFFTs using a reusable [`HipWorkspace`].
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

    /// Execute a contiguous batch of unnormalized inverse 3D IRFFTs using a [`HipWorkspace`].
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

    /// Execute a contiguous batch of normalized inverse 3D IRFFTs using a [`HipWorkspace`].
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
