//! 2D Metal GPU DCT and DST plans (`MetalDctPlan2D`, `MetalDstPlan2D`).

use super::*;

struct MetalTrigCore2D<S: MetalScalar> {
    rows: usize,
    cols: usize,
    row_core: MetalTrigCore<S>,
    col_core: MetalTrigCore<S>,
}

impl<S: MetalScalar> MetalTrigCore2D<S> {
    fn new(
        rows: usize,
        cols: usize,
        kind: GpuTrigKind,
        is_dst: bool,
        norm: DctNorm,
    ) -> Result<Self, MetalFftError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let total = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;

        let row_core = MetalTrigCore::new(cols, kind, is_dst, norm)?;
        let col_core = MetalTrigCore::new(rows, kind, is_dst, norm)?;

        Ok(Self {
            rows,
            cols,
            row_core,
            col_core,
        })
    }

    fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 {
            return Ok(0);
        }

        let total = batch
            .checked_mul(self.rows)
            .and_then(|v| v.checked_mul(self.cols))
            .ok_or(FftError::SizeOverflow)?;
        let mat_raw = total
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let mat_bytes =
            checked_align_up(mat_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let row_batch = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
        let col_batch = batch.checked_mul(self.cols).ok_or(FftError::SizeOverflow)?;

        let row_sb = self.row_core.checked_shared_scratch_bytes(row_batch)?;
        let col_sb = self.col_core.checked_shared_scratch_bytes(col_batch)?;
        let inner = row_sb.max(col_sb);

        mat_bytes
            .checked_mul(2)
            .and_then(|v| v.checked_add(inner))
            .ok_or(FftError::SizeOverflow.into())
    }

    fn encode_2d<'b>(
        &'b self,
        input: GraphBuffer<'b>,
        output: GraphBuffer<'b>,
        scratch: GraphBuffer<'b>,
        batch: usize,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let total = batch
            .checked_mul(self.rows)
            .and_then(|v| v.checked_mul(self.cols))
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;

        let mat_raw = total
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let mat_bytes =
            checked_align_up(mat_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let tmp_a_off = 0usize;
        let tmp_b_off = mat_bytes;
        let inner_off = mat_bytes.checked_mul(2).ok_or(FftError::SizeOverflow)?;

        let row_batch = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
        let col_batch = batch.checked_mul(self.cols).ok_or(FftError::SizeOverflow)?;
        let pipe_tr = S::pipe_transpose_real_2d(self.row_core.kernels);

        // 1. Transform all rows into `tmp_a` (`rows x cols`).
        self.row_core.encode_at(
            TrigIo {
                input,
                in_offset: 0,
                output: scratch,
                out_offset: tmp_a_off,
                scratch,
                scratch_offset: inner_off,
            },
            row_batch,
            rec,
        )?;

        // 2. Transpose `rows x cols -> cols x rows` into `tmp_b`.
        encode_transpose(
            pipe_tr, scratch, tmp_a_off, scratch, tmp_b_off, self.rows, self.cols, batch, rec,
        )?;

        // 3. Transform all columns into `tmp_a` (`cols x rows`).
        self.col_core.encode_at(
            TrigIo {
                input: scratch,
                in_offset: tmp_b_off,
                output: scratch,
                out_offset: tmp_a_off,
                scratch,
                scratch_offset: inner_off,
            },
            col_batch,
            rec,
        )?;

        // 4. Transpose `cols x rows -> rows x cols` directly into `output`.
        encode_transpose(
            pipe_tr, scratch, tmp_a_off, output, 0, self.cols, self.rows, batch, rec,
        )?;

        Ok(())
    }

    fn encode_shared<'b>(
        &'b self,
        input: GraphBuffer<'b>,
        output: GraphBuffer<'b>,
        scratch: GraphScratch<'b>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let mat_raw = batch
            .checked_mul(self.rows)
            .and_then(|v| v.checked_mul(self.cols))
            .and_then(|v| v.checked_mul(S::REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;

        if input.logical_bytes() < mat_raw || output.logical_bytes() < mat_raw {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalDctPlan2D/MetalDstPlan2D IO".into(),
            }
            .into());
        }

        let scratch_buf = graph
            .resolve_scratch(
                scratch,
                need_scratch,
                &[input, output],
                "MetalDctPlan2D/MetalDstPlan2D",
            )?
            .expect("MetalDctPlan2D/MetalDstPlan2D requires scratch for batch > 0");

        self.encode_2d(input, output, scratch_buf, batch, graph.recorder_mut())
    }

    fn process_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.row_core.ctx);
        self.encode_shared(
            input.into(),
            (&*output).into(),
            (&*scratch).into(),
            batch,
            &mut graph,
        )?;

        // SAFETY: All buffers are verified large enough and exclusively borrowed for `output`/`scratch`.
        unsafe { graph.execute() }
    }

    fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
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
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;

        let (in_buf, out_buf, scratch_opt) =
            workspace.acquire_io_and_scratch(mat_raw, mat_raw, sb)?;
        let scratch = scratch_opt.expect("checked_scratch_bytes > 0 for batch > 0");

        S::upload_real(input, in_buf);

        let mut rec = PassRecorder::new();
        self.encode_2d(
            GraphBuffer::External(in_buf),
            GraphBuffer::External(out_buf),
            GraphBuffer::External(scratch),
            batch,
            &mut rec,
        )?;

        // SAFETY: All buffers are exclusively owned by `workspace` and bounds-checked above.
        unsafe { rec.execute(self.row_core.ctx)? };

        S::download_real(out_buf, output);
        Ok(())
    }
}

/// Apple Silicon Metal GPU separable 2D Discrete Cosine Transform plan (DCT Types I–IV).
///
/// Executes rows -> tiled real transpose -> columns -> tiled real transpose inside a single
/// `MTLCommandBuffer` in native FP32 (`f32`) or ~48-bit double-single (`f64`).
pub struct MetalDctPlan2D<S: MetalScalar> {
    dct_type: DctType,
    core: MetalTrigCore2D<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalDctPlan2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalDctPlan2D")
            .field("scalar", &S::LABEL)
            .field("shape", &(self.core.rows, self.core.cols))
            .field("dct_type", &self.dct_type)
            .field("norm", &self.core.row_core.norm)
            .finish()
    }
}

impl<S: MetalScalar> MetalDctPlan2D<S> {
    /// Construct a GPU 2D DCT plan of shape `(rows, cols)` for `dct_type` (`Type1`–`Type4`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `rows == 0`, `cols == 0`, `dct_type == DctType::Type1`
    /// with `rows < 2` or `cols < 2`, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `rows * cols` (or an internal FFT length) exceeds
    /// `u32::MAX`, or [`MetalFftError::Metal`] if the Metal device, compute pipelines, or
    /// twiddle buffers are unavailable or fail to initialize.
    pub fn new(
        rows: usize,
        cols: usize,
        dct_type: DctType,
        norm: DctNorm,
    ) -> Result<Self, MetalFftError> {
        let kind = match dct_type {
            DctType::Type1 => GpuTrigKind::Type1,
            DctType::Type2 => GpuTrigKind::Type2,
            DctType::Type3 => GpuTrigKind::Type3,
            DctType::Type4 => GpuTrigKind::Type4,
        };

        let core = MetalTrigCore2D::new(rows, cols, kind, false, norm)?;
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

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.core.row_core.ctx
    }

    /// Required scratch buffer size in bytes for [`Self::process_shared`] on `batch` 2D grids.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Record a batched 2D GPU DCT into `graph` for deferred single-command-buffer execution.
    ///
    /// `input` and `output` may alias for in-place chaining; `scratch` must be distinct from both.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers are too small, `scratch` aliases `input` or
    /// `output`, a buffer belongs to a different graph, or required scratch is missing.
    pub fn encode_shared<'b>(
        &'b self,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.core
            .encode_shared(input.into(), output.into(), scratch.into(), batch, graph)
    }

    /// Execute a batched 2D GPU DCT directly on caller-owned Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal command-buffer execution fails.
    pub fn process_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        self.core.process_shared(input, output, scratch, batch)
    }

    /// Execute a batched 2D GPU DCT reusing pooled buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len()` is not a multiple of `rows * cols`,
    /// `output.len() != input.len()`, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.core.process_batch_with(input, output, workspace)
    }

    /// Execute a batched 2D GPU DCT (`input.len() == batch * rows * cols`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input` or `output` lengths are mismatched or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process_batch(&self, input: &[S], output: &mut [S]) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.core.row_core.ctx);
        self.process_batch_with(input, output, &mut ws)
    }

    /// Execute a single 2D GPU DCT returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len() != self.len()` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process(&self, input: &[S]) -> Result<Vec<S>, MetalFftError> {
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

/// Apple Silicon Metal GPU separable 2D Discrete Sine Transform plan (DST Types I–IV).
///
/// Executes rows -> tiled real transpose -> columns -> tiled real transpose inside a single
/// `MTLCommandBuffer` in native FP32 (`f32`) or ~48-bit double-single (`f64`).
pub struct MetalDstPlan2D<S: MetalScalar> {
    dst_type: DstType,
    core: MetalTrigCore2D<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalDstPlan2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalDstPlan2D")
            .field("scalar", &S::LABEL)
            .field("shape", &(self.core.rows, self.core.cols))
            .field("dst_type", &self.dst_type)
            .field("norm", &self.core.row_core.norm)
            .finish()
    }
}

impl<S: MetalScalar> MetalDstPlan2D<S> {
    /// Construct a GPU 2D DST plan of shape `(rows, cols)` for `dst_type` (`Type1`–`Type4`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `rows == 0`, `cols == 0`, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `rows * cols` (or an internal FFT length) exceeds
    /// `u32::MAX`, or [`MetalFftError::Metal`] if the Metal device, compute pipelines, or
    /// twiddle buffers are unavailable or fail to initialize.
    pub fn new(
        rows: usize,
        cols: usize,
        dst_type: DstType,
        norm: DctNorm,
    ) -> Result<Self, MetalFftError> {
        let kind = match dst_type {
            DstType::Type1 => GpuTrigKind::Type1,
            DstType::Type2 => GpuTrigKind::Type2,
            DstType::Type3 => GpuTrigKind::Type3,
            DstType::Type4 => GpuTrigKind::Type4,
        };

        let core = MetalTrigCore2D::new(rows, cols, kind, true, norm)?;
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

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.core.row_core.ctx
    }

    /// Required scratch buffer size in bytes for [`Self::process_shared`] on `batch` 2D grids.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Record a batched 2D GPU DST into `graph` for deferred single-command-buffer execution.
    ///
    /// `input` and `output` may alias for in-place chaining; `scratch` must be distinct from both.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers are too small, `scratch` aliases `input` or
    /// `output`, a buffer belongs to a different graph, or required scratch is missing.
    pub fn encode_shared<'b>(
        &'b self,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.core
            .encode_shared(input.into(), output.into(), scratch.into(), batch, graph)
    }

    /// Execute a batched 2D GPU DST directly on caller-owned Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal command-buffer execution fails.
    pub fn process_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        self.core.process_shared(input, output, scratch, batch)
    }

    /// Execute a batched 2D GPU DST reusing pooled buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len()` is not a multiple of `rows * cols`,
    /// `output.len() != input.len()`, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.core.process_batch_with(input, output, workspace)
    }

    /// Execute a batched 2D GPU DST (`input.len() == batch * rows * cols`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input` or `output` lengths are mismatched or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process_batch(&self, input: &[S], output: &mut [S]) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.core.row_core.ctx);
        self.process_batch_with(input, output, &mut ws)
    }

    /// Execute a single 2D GPU DST returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len() != self.len()` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process(&self, input: &[S]) -> Result<Vec<S>, MetalFftError> {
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
