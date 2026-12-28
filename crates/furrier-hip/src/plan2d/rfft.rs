//! 2D real-to-complex AMD HIP GPU FFT plan (`HipRfftPlan2D`).

use super::*;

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
