//! 2D AMD HIP GPU DCT and DST plans (`HipDctPlan2D`, `HipDstPlan2D`).

use super::*;

struct HipTrigCore2D<S: HipScalar> {
    rows: usize,
    cols: usize,
    row_core: HipTrigCore<S>,
    col_core: HipTrigCore<S>,
    graph_cache: PlanGraphCache,
}

impl<S: HipScalar> HipTrigCore2D<S> {
    fn new(
        ctx: &'static HipContext,
        rows: usize,
        cols: usize,
        kind: GpuTrigKind,
        is_dst: bool,
        norm: DctNorm,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength.into());
        }
        let total = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let row_core = HipTrigCore::new(ctx, cols, kind, is_dst, norm, precision)?;
        let col_core = HipTrigCore::new(ctx, rows, kind, is_dst, norm, precision)?;
        Ok(Self {
            rows,
            cols,
            row_core,
            col_core,
            graph_cache: PlanGraphCache::new(),
        })
    }

    fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, HipFftError> {
        if batch == 0 {
            return Ok(0);
        }
        let total = batch
            .checked_mul(self.rows)
            .and_then(|v| v.checked_mul(self.cols))
            .ok_or(FftError::SizeOverflow)?;
        let mat_raw = total
            .checked_mul(self.row_core.prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let mat_bytes =
            checked_align_up(mat_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let row_batch = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
        let col_batch = batch.checked_mul(self.cols).ok_or(FftError::SizeOverflow)?;
        let inner = self
            .row_core
            .checked_scratch_bytes(row_batch)?
            .max(self.col_core.checked_scratch_bytes(col_batch)?);
        mat_bytes
            .checked_mul(2)
            .and_then(|v| v.checked_add(inner))
            .ok_or(FftError::SizeOverflow.into())
    }

    unsafe fn encode_target(
        &self,
        target: &mut DispatchTarget<'_>,
        io: HipTrigIo<'_>,
        batch: usize,
    ) -> Result<(), HipFftError> {
        let HipTrigIo {
            input,
            in_offset,
            output,
            out_offset,
            scratch,
            scratch_offset,
        } = io;
        if batch == 0 {
            return Ok(());
        }
        let total = batch
            .checked_mul(self.rows)
            .and_then(|v| v.checked_mul(self.cols))
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let mat_raw = total
            .checked_mul(self.row_core.prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let mat_bytes =
            checked_align_up(mat_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let tmp_a_off = scratch_offset;
        let tmp_b_off = scratch_offset
            .checked_add(mat_bytes)
            .ok_or(FftError::SizeOverflow)?;
        let inner_off = tmp_b_off
            .checked_add(mat_bytes)
            .ok_or(FftError::SizeOverflow)?;

        let row_batch = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
        let col_batch = batch.checked_mul(self.cols).ok_or(FftError::SizeOverflow)?;
        let kernels = self.row_core.kernels;

        // SAFETY: `scratch` holds disjoint `tmp_a`, `tmp_b`, and `inner` regions; caller
        // guarantees `scratch` is distinct from `input`/`output` and lives through completion.
        unsafe {
            self.row_core.encode_target(
                target,
                HipTrigIo {
                    input,
                    in_offset,
                    output: scratch,
                    out_offset: tmp_a_off,
                    scratch,
                    scratch_offset: inner_off,
                },
                row_batch,
            )?;
            encode_transpose_real_target(
                target,
                kernels,
                (scratch, tmp_a_off),
                (scratch, tmp_b_off),
                self.rows,
                self.cols,
                batch,
            )?;
            self.col_core.encode_target(
                target,
                HipTrigIo {
                    input: scratch,
                    in_offset: tmp_b_off,
                    output: scratch,
                    out_offset: tmp_a_off,
                    scratch,
                    scratch_offset: inner_off,
                },
                col_batch,
            )?;
            encode_transpose_real_target(
                target,
                kernels,
                (scratch, tmp_a_off),
                (output, out_offset),
                self.cols,
                self.rows,
                batch,
            )?;
        }
        Ok(())
    }

    fn validate_device_io(
        &self,
        input: &HipBuffer,
        output: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
        op: &str,
    ) -> Result<(), HipFftError> {
        let need_io = batch
            .checked_mul(self.rows)
            .and_then(|v| v.checked_mul(self.cols))
            .and_then(|v| v.checked_mul(self.row_core.prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;
        if input.logical_bytes() < need_io || output.logical_bytes() < need_io {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipDctPlan2D/HipDstPlan2D::{op} IO buffer too small (< {need_io})"
                ),
            }
            .into());
        }
        if scratch.logical_bytes() < need_scratch {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipDctPlan2D/HipDstPlan2D::{op} scratch buffer too small ({} < {need_scratch})",
                    scratch.logical_bytes()
                ),
            }
            .into());
        }
        if scratch.device_addr() == input.device_addr()
            || scratch.device_addr() == output.device_addr()
        {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipDctPlan2D/HipDstPlan2D::{op} scratch buffer must be distinct from IO buffers"
                ),
            }
            .into());
        }
        Ok(())
    }

    fn encode_device<'b>(
        &'b self,
        input: HipGraphBuffer<'b>,
        output: HipGraphBuffer<'b>,
        scratch: HipGraphScratch<'b>,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        graph.validate_buffer(input)?;
        graph.validate_buffer(output)?;
        let need_io = batch
            .checked_mul(self.rows)
            .and_then(|v| v.checked_mul(self.cols))
            .and_then(|v| v.checked_mul(self.row_core.prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        if input.logical_bytes() < need_io || output.logical_bytes() < need_io {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipDctPlan2D/HipDstPlan2D IO".into(),
            }
            .into());
        }
        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_buf = graph
            .resolve_scratch(
                scratch,
                need_scratch,
                &[input, output],
                "HipDctPlan2D/HipDstPlan2D",
            )?
            .expect("HipDctPlan2D/HipDstPlan2D requires scratch for batch > 0");
        graph.push_step(
            &[input, output, scratch_buf],
            move |target, arena, offsets| {
                let (in_b, in_o) = input.resolve(arena, offsets)?;
                let (out_b, out_o) = output.resolve(arena, offsets)?;
                let (sc_b, sc_o) = scratch_buf.resolve(arena, offsets)?;
                // SAFETY: Graph lifetime `'b` guarantees plan and buffers stay alive across replay.
                unsafe {
                    self.encode_target(
                        target,
                        HipTrigIo {
                            input: in_b,
                            in_offset: in_o,
                            output: out_b,
                            out_offset: out_o,
                            scratch: sc_b,
                            scratch_offset: sc_o,
                        },
                        batch,
                    )
                }
            },
        );
        Ok(())
    }

    fn process_device(
        &self,
        input: &HipBuffer,
        output: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }
        self.validate_device_io(input, output, scratch, batch, "process_device")?;
        let key = GraphCacheKey::from_3(
            1,
            batch,
            input.device_addr(),
            output.device_addr(),
            scratch.device_addr(),
            0,
        );
        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache.launch_or_capture_sync(
                self.row_core.ctx,
                flight,
                key,
                |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_target(
                        &mut target,
                        HipTrigIo {
                            input,
                            in_offset: 0,
                            output,
                            out_offset: 0,
                            scratch,
                            scratch_offset: 0,
                        },
                        batch,
                    )
                },
            )?
        } {
            return Ok(ms);
        }
        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_target(
                &mut target,
                HipTrigIo {
                    input,
                    in_offset: 0,
                    output,
                    out_offset: 0,
                    scratch,
                    scratch_offset: 0,
                },
                batch,
            )?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    fn capture_device_graph(
        &self,
        input: &HipBuffer,
        output: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(input, output, scratch, batch, "capture_device_graph")?;
        HipCapturedPlan::capture(self.row_core.ctx, |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_target(
                    target,
                    HipTrigIo {
                        input,
                        in_offset: 0,
                        output,
                        out_offset: 0,
                        scratch,
                        scratch_offset: 0,
                    },
                    batch,
                )
            }
        })
    }

    fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        let grid_len = self.rows * self.cols;
        if !input.len().is_multiple_of(grid_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: grid_len,
                actual: input.len(),
            }
            .into());
        }
        if output.len() != input.len() {
            return Err(FftError::LengthMismatch {
                expected: input.len(),
                actual: output.len(),
            }
            .into());
        }
        let batch = input.len() / grid_len;
        if batch == 0 {
            return Ok(());
        }
        let mat_raw = input
            .len()
            .checked_mul(self.row_core.prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(mat_raw, mat_raw, mat_raw, mat_raw, sb)?;
        let scratch = scratch.expect("2D DCT/DST always requires scratch for batch > 0");
        S::pack_real_pinned(self.row_core.prec, input, pin_in);

        flight.record_start()?;
        // SAFETY: Pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, mat_raw)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_target(
                &mut target,
                HipTrigIo {
                    input: dev_in,
                    in_offset: 0,
                    output: dev_out,
                    out_offset: 0,
                    scratch,
                    scratch_offset: 0,
                },
                batch,
            )?;
            flight.download_async(dev_out, pin_out, mat_raw)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_real_pinned(self.row_core.prec, pin_out, output);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }
}

/// AMD HIP/ROCm GPU separable 2D Discrete Cosine Transform plan (DCT Types I–IV).
///
/// Executes rows -> 32x32 bank-conflict-free real transpose -> columns -> real transpose on GPU
/// in native `FP32` (`f32`), ~48-bit `ds_float2` (`f64` default on RDNA), or native `FP64`.
pub struct HipDctPlan2D<S: HipScalar> {
    dct_type: DctType,
    core: HipTrigCore2D<S>,
}

impl<S: HipScalar> fmt::Debug for HipDctPlan2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipDctPlan2D")
            .field("scalar", &S::LABEL)
            .field("precision", &self.core.row_core.prec)
            .field("shape", &(self.core.rows, self.core.cols))
            .field("dct_type", &self.dct_type)
            .field("norm", &self.core.row_core.norm)
            .finish()
    }
}

impl<S: HipScalar> HipDctPlan2D<S> {
    /// Construct a GPU 2D DCT plan of shape `(rows, cols)` for `dct_type` (`Type1`–`Type4`)
    /// using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn new(
        rows: usize,
        cols: usize,
        dct_type: DctType,
        norm: DctNorm,
    ) -> Result<Self, HipFftError> {
        Self::with_precision(rows, cols, dct_type, norm, HipFftPrecision::Auto)
    }

    /// Construct a GPU 2D DCT plan with an explicit [`HipFftPrecision`] override.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(
        rows: usize,
        cols: usize,
        dct_type: DctType,
        norm: DctNorm,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, rows, cols, dct_type, norm, precision)
    }

    /// Construct a GPU 2D DCT plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        rows: usize,
        cols: usize,
        dct_type: DctType,
        norm: DctNorm,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let kind = match dct_type {
            DctType::Type1 => GpuTrigKind::Type1,
            DctType::Type2 => GpuTrigKind::Type2,
            DctType::Type3 => GpuTrigKind::Type3,
            DctType::Type4 => GpuTrigKind::Type4,
        };
        let core = HipTrigCore2D::new(ctx, rows, cols, kind, false, norm, precision)?;
        Ok(Self { dct_type, core })
    }

    /// Grid dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.core.rows, self.core.cols)
    }

    /// Total elements per 2D grid (`rows * cols`).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.core.rows * self.core.cols
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// DCT variant (`Type1`–`Type4`).
    #[must_use]
    #[inline]
    pub fn dct_type(&self) -> DctType {
        self.dct_type
    }

    /// Normalization convention ([`DctNorm::Unnormalized`] or [`DctNorm::Ortho`]).
    #[must_use]
    #[inline]
    pub fn norm(&self) -> DctNorm {
        self.core.row_core.norm
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.core.row_core.ctx
    }

    /// Return `true` if this plan executes in ~48-bit `ds_float2` precision.
    #[must_use]
    #[inline]
    pub fn uses_double_single(&self) -> bool {
        self.core.row_core.prec == GpuPrecision::DoubleSingle
    }

    /// Return `true` if this plan executes in native IEEE-754 `FP64` precision.
    #[must_use]
    #[inline]
    pub fn uses_native_fp64(&self) -> bool {
        self.core.row_core.prec == GpuPrecision::Fp64
    }

    /// Required VRAM scratch buffer size in bytes for `batch` 2D grids.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Record a batched 2D GPU DCT into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`] on size mismatch or aliasing errors.
    pub fn encode_device<'b>(
        &'b self,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        self.core
            .encode_device(input.into(), output.into(), scratch.into(), batch, graph)
    }

    /// Execute a batched 2D GPU DCT directly on VRAM-resident [`HipBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or execution fails.
    pub fn process_device(
        &self,
        input: &HipBuffer,
        output: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        self.core
            .process_device(input, output, scratch, batch, flight)
    }

    /// Capture the full 2D DCT DAG over persistent VRAM buffers into a replayable
    /// [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or capture fails.
    pub fn capture_device_graph(
        &self,
        input: &HipBuffer,
        output: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.core
            .capture_device_graph(input, output, scratch, batch)
    }

    /// Execute a batched 2D GPU DCT reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.core.process_batch_with(input, output, ws)
    }

    /// Execute a batched 2D GPU DCT (`input.len() == batch * rows * cols`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process_batch(&self, input: &[S], output: &mut [S]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.core.row_core.ctx)?;
        self.process_batch_with(input, output, &mut ws)
    }

    /// Execute a single 2D GPU DCT returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process(&self, input: &[S]) -> Result<Vec<S>, HipFftError> {
        if input.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: input.len(),
            }
            .into());
        }
        let mut out = vec![S::ZERO; self.len()];
        self.process_batch(input, &mut out)?;
        Ok(out)
    }
}

/// AMD HIP/ROCm GPU separable 2D Discrete Sine Transform plan (DST Types I–IV).
///
/// Executes rows -> 32x32 bank-conflict-free real transpose -> columns -> real transpose on GPU
/// in native `FP32` (`f32`), ~48-bit `ds_float2` (`f64` default on RDNA), or native `FP64`.
pub struct HipDstPlan2D<S: HipScalar> {
    dst_type: DstType,
    core: HipTrigCore2D<S>,
}

impl<S: HipScalar> fmt::Debug for HipDstPlan2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipDstPlan2D")
            .field("scalar", &S::LABEL)
            .field("precision", &self.core.row_core.prec)
            .field("shape", &(self.core.rows, self.core.cols))
            .field("dst_type", &self.dst_type)
            .field("norm", &self.core.row_core.norm)
            .finish()
    }
}

impl<S: HipScalar> HipDstPlan2D<S> {
    /// Construct a GPU 2D DST plan of shape `(rows, cols)` for `dst_type` (`Type1`–`Type4`)
    /// using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn new(
        rows: usize,
        cols: usize,
        dst_type: DstType,
        norm: DctNorm,
    ) -> Result<Self, HipFftError> {
        Self::with_precision(rows, cols, dst_type, norm, HipFftPrecision::Auto)
    }

    /// Construct a GPU 2D DST plan with an explicit [`HipFftPrecision`] override.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(
        rows: usize,
        cols: usize,
        dst_type: DstType,
        norm: DctNorm,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, rows, cols, dst_type, norm, precision)
    }

    /// Construct a GPU 2D DST plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        rows: usize,
        cols: usize,
        dst_type: DstType,
        norm: DctNorm,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let kind = match dst_type {
            DstType::Type1 => GpuTrigKind::Type1,
            DstType::Type2 => GpuTrigKind::Type2,
            DstType::Type3 => GpuTrigKind::Type3,
            DstType::Type4 => GpuTrigKind::Type4,
        };
        let core = HipTrigCore2D::new(ctx, rows, cols, kind, true, norm, precision)?;
        Ok(Self { dst_type, core })
    }

    /// Grid dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.core.rows, self.core.cols)
    }

    /// Total elements per 2D grid (`rows * cols`).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.core.rows * self.core.cols
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// DST variant (`Type1`–`Type4`).
    #[must_use]
    #[inline]
    pub fn dst_type(&self) -> DstType {
        self.dst_type
    }

    /// Normalization convention ([`DctNorm::Unnormalized`] or [`DctNorm::Ortho`]).
    #[must_use]
    #[inline]
    pub fn norm(&self) -> DctNorm {
        self.core.row_core.norm
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.core.row_core.ctx
    }

    /// Return `true` if this plan executes in ~48-bit `ds_float2` precision.
    #[must_use]
    #[inline]
    pub fn uses_double_single(&self) -> bool {
        self.core.row_core.prec == GpuPrecision::DoubleSingle
    }

    /// Return `true` if this plan executes in native IEEE-754 `FP64` precision.
    #[must_use]
    #[inline]
    pub fn uses_native_fp64(&self) -> bool {
        self.core.row_core.prec == GpuPrecision::Fp64
    }

    /// Required VRAM scratch buffer size in bytes for `batch` 2D grids.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Record a batched 2D GPU DST into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`] on size mismatch or aliasing errors.
    pub fn encode_device<'b>(
        &'b self,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        self.core
            .encode_device(input.into(), output.into(), scratch.into(), batch, graph)
    }

    /// Execute a batched 2D GPU DST directly on VRAM-resident [`HipBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or execution fails.
    pub fn process_device(
        &self,
        input: &HipBuffer,
        output: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        self.core
            .process_device(input, output, scratch, batch, flight)
    }

    /// Capture the full 2D DST DAG over persistent VRAM buffers into a replayable
    /// [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or capture fails.
    pub fn capture_device_graph(
        &self,
        input: &HipBuffer,
        output: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.core
            .capture_device_graph(input, output, scratch, batch)
    }

    /// Execute a batched 2D GPU DST reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.core.process_batch_with(input, output, ws)
    }

    /// Execute a batched 2D GPU DST (`input.len() == batch * rows * cols`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process_batch(&self, input: &[S], output: &mut [S]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.core.row_core.ctx)?;
        self.process_batch_with(input, output, &mut ws)
    }

    /// Execute a single 2D GPU DST returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process(&self, input: &[S]) -> Result<Vec<S>, HipFftError> {
        if input.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: input.len(),
            }
            .into());
        }
        let mut out = vec![S::ZERO; self.len()];
        self.process_batch(input, &mut out)?;
        Ok(out)
    }
}
