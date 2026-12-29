//! Apple Silicon Metal GPU 2D tiled overlap-save spectral convolver (`MetalConvolver2D<S>`)
//! for FP32 (`f32`) and ~48-bit double-single (`f64`).
//!
//! Tiles arbitrary-sized 2D images (and batches of 2D images) into SRAM-friendly power-of-two
//! patches on GPU, executes batched 2D RFFT (`MetalRfftPlan2D<S>`), multiplies every tile's 2D
//! spectrum by the pre-transformed 2D kernel spectrum, runs batched normalized 2D IRFFT, and
//! scatters the exact linear overlap-save interior into the output image — all inside a single
//! `MTLCommandBuffer` with zero atomics and zero warm-loop heap allocations.

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use furrier_core::FftError;

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph};
use crate::msl::{CmulBroadcastParams, Conv2dOlsParams, MetalFftKernels};
use crate::plan1d::{ParamBox, PassBufferBinding, SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use crate::plan2d::MetalRfftPlan2D;
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

/// Output cropping mode for [`MetalConvolver2D`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MetalConvolve2DMode {
    /// Full linear 2D convolution of shape `(in_rows + k_rows - 1, in_cols + k_cols - 1)`.
    #[default]
    Full,
    /// Center-cropped 2D convolution matching input shape `(in_rows, in_cols)`.
    Same,
    /// Interior 2D convolution without zero-padded borders `(in_rows - k_rows + 1, in_cols - k_cols + 1)`.
    Valid,
}

/// Reusable Apple Silicon Metal GPU 2D tiled overlap-save spectral convolver.
///
/// Generic over [`MetalScalar`] (`f32` native FP32 or `f64` ~48-bit double-single).
/// Pre-transforms the zero-padded 2D kernel onto GPU Unified Memory once, then processes single
/// or batched 2D images inside a single `MTLCommandBuffer` (and composes cleanly with
/// [`MetalFftGraph`] and [`crate::PreparedMetalGraph`] hardware ICB replay).
pub struct MetalConvolver2D<S: MetalScalar> {
    in_rows: usize,
    in_cols: usize,
    k_rows: usize,
    k_cols: usize,
    out_rows: usize,
    out_cols: usize,
    out_y0: usize,
    out_x0: usize,
    tile_h: usize,
    tile_w: usize,
    valid_h: usize,
    valid_w: usize,
    tiles_y: usize,
    tiles_x: usize,
    mode: MetalConvolve2DMode,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    rfft2d: MetalRfftPlan2D<S>,
    kernel_spec: SharedMetalBuffer,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalConvolver2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalConvolver2D")
            .field("scalar", &S::LABEL)
            .field("input_shape", &(self.in_rows, self.in_cols))
            .field("kernel_shape", &(self.k_rows, self.k_cols))
            .field("output_shape", &(self.out_rows, self.out_cols))
            .field("tile_shape", &(self.tile_h, self.tile_w))
            .field("tile_grid", &(self.tiles_y, self.tiles_x))
            .field("mode", &self.mode)
            .finish()
    }
}

#[inline]
fn choose_ols_tile_dim<S: MetalScalar>(full_dim: usize, k_dim: usize) -> usize {
    let max_tile = if S::IS_DS { 256 } else { 512 };

    if full_dim <= 256 {
        return full_dim.next_power_of_two().max(16);
    }

    let min_legal = k_dim.saturating_add(1).next_power_of_two().max(16);
    let target = k_dim
        .saturating_mul(4)
        .next_power_of_two()
        .clamp(128, max_tile)
        .max(k_dim.saturating_mul(2).next_power_of_two())
        .max(min_legal);

    target.min(full_dim.next_power_of_two().max(min_legal))
}

impl<S: MetalScalar> MetalConvolver2D<S> {
    /// Construct a 2D tiled overlap-save GPU convolver for row-major `(in_rows, in_cols)` images
    /// and a row-major `(k_rows, k_cols)` real kernel under `mode`, automatically selecting
    /// SRAM-friendly power-of-two tile dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if any dimension is zero, `kernel.len() != k_rows * k_cols`,
    /// `mode == Valid` with an image smaller than the kernel, or dimensions overflow;
    /// [`MetalFftError::ExceedsGpuLimit`] if dimensions exceed `u32::MAX`; or
    /// [`MetalFftError::Metal`] if Metal GPU setup fails.
    pub fn new(
        in_rows: usize,
        in_cols: usize,
        kernel: &[S],
        k_rows: usize,
        k_cols: usize,
        mode: MetalConvolve2DMode,
    ) -> Result<Self, MetalFftError> {
        if in_rows == 0 || in_cols == 0 || k_rows == 0 || k_cols == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let full_h = in_rows
            .checked_add(k_rows - 1)
            .ok_or(FftError::SizeOverflow)?;
        let full_w = in_cols
            .checked_add(k_cols - 1)
            .ok_or(FftError::SizeOverflow)?;

        let tile_h = choose_ols_tile_dim::<S>(full_h, k_rows);
        let tile_w = choose_ols_tile_dim::<S>(full_w, k_cols);

        Self::with_tile_shape(
            in_rows, in_cols, kernel, k_rows, k_cols, mode, tile_h, tile_w,
        )
    }

    /// Construct a 2D tiled overlap-save GPU convolver with explicit tile FFT shape
    /// `(tile_h, tile_w)` (must satisfy `tile_h >= k_rows` and `tile_w >= k_cols`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on zero/mismatched dimensions, `tile_h < k_rows`,
    /// `tile_w < k_cols`, or `Valid` mode with image smaller than kernel;
    /// [`MetalFftError::ExceedsGpuLimit`] if dimensions exceed `u32::MAX`; or
    /// [`MetalFftError::Metal`] if Metal GPU setup fails.
    #[allow(clippy::too_many_arguments)]
    pub fn with_tile_shape(
        in_rows: usize,
        in_cols: usize,
        kernel: &[S],
        k_rows: usize,
        k_cols: usize,
        mode: MetalConvolve2DMode,
        tile_h: usize,
        tile_w: usize,
    ) -> Result<Self, MetalFftError> {
        if in_rows == 0 || in_cols == 0 || k_rows == 0 || k_cols == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let k_elems = k_rows.checked_mul(k_cols).ok_or(FftError::SizeOverflow)?;
        if kernel.len() != k_elems {
            return Err(FftError::LengthMismatch {
                expected: k_elems,
                actual: kernel.len(),
            }
            .into());
        }

        if tile_h < k_rows || tile_w < k_cols {
            return Err(FftError::InvalidParameter {
                message: format!(
                    "2D overlap-save tile ({tile_h}x{tile_w}) must be >= kernel ({k_rows}x{k_cols})"
                ),
            }
            .into());
        }

        let (out_rows, out_cols, out_y0, out_x0) = match mode {
            MetalConvolve2DMode::Full => (
                in_rows
                    .checked_add(k_rows - 1)
                    .ok_or(FftError::SizeOverflow)?,
                in_cols
                    .checked_add(k_cols - 1)
                    .ok_or(FftError::SizeOverflow)?,
                0,
                0,
            ),
            MetalConvolve2DMode::Same => (in_rows, in_cols, (k_rows - 1) / 2, (k_cols - 1) / 2),
            MetalConvolve2DMode::Valid => {
                if in_rows < k_rows || in_cols < k_cols {
                    return Err(FftError::InvalidParameter {
                        message: format!(
                            "Valid 2D convolution requires input ({in_rows}x{in_cols}) >= kernel ({k_rows}x{k_cols})"
                        ),
                    }
                    .into());
                }

                (
                    in_rows - k_rows + 1,
                    in_cols - k_cols + 1,
                    k_rows - 1,
                    k_cols - 1,
                )
            }
        };

        let valid_h = tile_h - (k_rows - 1);
        let valid_w = tile_w - (k_cols - 1);
        let tiles_y = out_rows.div_ceil(valid_h);
        let tiles_x = out_cols.div_ceil(valid_w);

        let _ = to_u32(in_rows)?;
        let _ = to_u32(in_cols)?;
        let _ = to_u32(out_rows)?;
        let _ = to_u32(out_cols)?;
        let _ = to_u32(tile_h)?;
        let _ = to_u32(tile_w)?;

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_core(kernels)?;
        let _ = S::ensure_extra(kernels)?;
        let rfft2d = MetalRfftPlan2D::<S>::new(tile_h, tile_w)?;

        let (_, spec_cols) = rfft2d.spectrum_shape();
        let tile_real_elems = tile_h.checked_mul(tile_w).ok_or(FftError::SizeOverflow)?;
        let tile_spec_elems = tile_h
            .checked_mul(spec_cols)
            .ok_or(FftError::SizeOverflow)?;

        let real_bytes = tile_real_elems
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes = tile_spec_elems
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let rfft_sb = rfft2d.checked_scratch_bytes(1)?;

        let mut padded_k = vec![S::ZERO; tile_real_elems];
        for r in 0..k_rows {
            padded_k[r * tile_w..r * tile_w + k_cols]
                .copy_from_slice(&kernel[r * k_cols..(r + 1) * k_cols]);
        }

        let mut k_real_buf = ctx.alloc_shared_bytes(real_bytes.max(1))?;
        let mut kernel_spec = ctx.alloc_shared_bytes(spec_bytes.max(1))?;
        let mut k_scratch = if rfft_sb > 0 {
            Some(ctx.alloc_shared_bytes(rfft_sb.max(1))?)
        } else {
            None
        };

        S::upload_real(&padded_k, &mut k_real_buf);
        rfft2d.forward_shared(&mut k_real_buf, &mut kernel_spec, k_scratch.as_mut(), 1)?;

        Ok(Self {
            in_rows,
            in_cols,
            k_rows,
            k_cols,
            out_rows,
            out_cols,
            out_y0,
            out_x0,
            tile_h,
            tile_w,
            valid_h,
            valid_w,
            tiles_y,
            tiles_x,
            mode,
            ctx,
            kernels,
            rfft2d,
            kernel_spec,
            _scalar: PhantomData,
        })
    }

    /// Expected input image dimensions `(in_rows, in_cols)`.
    #[must_use]
    #[inline]
    pub const fn input_shape(&self) -> (usize, usize) {
        (self.in_rows, self.in_cols)
    }

    /// Pre-transformed kernel dimensions `(k_rows, k_cols)`.
    #[must_use]
    #[inline]
    pub const fn kernel_shape(&self) -> (usize, usize) {
        (self.k_rows, self.k_cols)
    }

    /// Output image dimensions `(out_rows, out_cols)` for [`Self::mode`].
    #[must_use]
    #[inline]
    pub const fn output_shape(&self) -> (usize, usize) {
        (self.out_rows, self.out_cols)
    }

    /// GPU FFT tile dimensions `(tile_h, tile_w)`.
    #[must_use]
    #[inline]
    pub const fn tile_shape(&self) -> (usize, usize) {
        (self.tile_h, self.tile_w)
    }

    /// Number of overlap-save tiles `(tiles_y, tiles_x)` covering each output image.
    #[must_use]
    #[inline]
    pub const fn tile_grid(&self) -> (usize, usize) {
        (self.tiles_y, self.tiles_x)
    }

    /// Active output cropping mode.
    #[must_use]
    #[inline]
    pub const fn mode(&self) -> MetalConvolve2DMode {
        self.mode
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub const fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    fn scratch_layout(&self, batch: usize) -> Result<(usize, usize, usize), MetalFftError> {
        if batch == 0 {
            return Ok((0, 0, 0));
        }

        let tiles_per_img = self
            .tiles_y
            .checked_mul(self.tiles_x)
            .ok_or(FftError::SizeOverflow)?;
        let total_tiles = batch
            .checked_mul(tiles_per_img)
            .ok_or(FftError::SizeOverflow)?;

        let (_, spec_cols) = self.rfft2d.spectrum_shape();
        let tiles_real_raw = total_tiles
            .checked_mul(self.tile_h)
            .and_then(|v| v.checked_mul(self.tile_w))
            .and_then(|v| v.checked_mul(S::REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let tiles_real_bytes =
            checked_align_up(tiles_real_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let tiles_spec_raw = total_tiles
            .checked_mul(self.tile_h)
            .and_then(|v| v.checked_mul(spec_cols))
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let tiles_spec_bytes =
            checked_align_up(tiles_spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let off_spec = tiles_real_bytes;
        let off_rfft = off_spec
            .checked_add(tiles_spec_bytes)
            .ok_or(FftError::SizeOverflow)?;
        let rfft_sb = self.rfft2d.checked_scratch_bytes(total_tiles)?;
        let total_bytes = off_rfft
            .checked_add(rfft_sb)
            .ok_or(FftError::SizeOverflow)?;

        Ok((off_spec, off_rfft, total_bytes))
    }

    /// Required scratch buffer size in bytes for [`Self::encode_convolve_shared`] and
    /// [`Self::convolve_shared`] on `batch` 2D images.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.scratch_layout(batch).map_or(usize::MAX, |(_, _, t)| t)
    }

    /// Record a batched 2D tiled overlap-save spectral convolution (`input`: `batch * in_rows *
    /// in_cols` reals -> `output`: `batch * out_rows * out_cols` reals) into `graph` for
    /// single-command-buffer execution or hardware ICB preparation.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// batch dimensions exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers alias, are too
    /// small, belong to another graph, or required scratch is missing.
    pub fn encode_convolve_shared<'b>(
        &'b self,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let in_buf = input.into();
        let out_buf = output.into();

        if in_buf.same_backing(out_buf) {
            return Err(MetalError::InvalidArgument {
                message: "MetalConvolver2D input and output buffers must be distinct".into(),
            }
            .into());
        }

        let in_elems = self.in_rows * self.in_cols;
        let out_elems = self.out_rows * self.out_cols;
        let total_in = batch.checked_mul(in_elems).ok_or(FftError::SizeOverflow)?;
        let total_out = batch.checked_mul(out_elems).ok_or(FftError::SizeOverflow)?;
        let need_in = total_in
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_out = total_out
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if in_buf.logical_bytes() < need_in {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalConvolver2D input".into(),
            }
            .into());
        }

        if out_buf.logical_bytes() < need_out {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalConvolver2D output".into(),
            }
            .into());
        }

        let tiles_per_img = self
            .tiles_y
            .checked_mul(self.tiles_x)
            .ok_or(FftError::SizeOverflow)?;
        let total_tiles = batch
            .checked_mul(tiles_per_img)
            .ok_or(FftError::SizeOverflow)?;
        let tile_real_elems = self.tile_h * self.tile_w;
        let total_tile_real = total_tiles
            .checked_mul(tile_real_elems)
            .ok_or(FftError::SizeOverflow)?;

        let (_, spec_cols) = self.rfft2d.spectrum_shape();
        let tile_spec_elems = self.tile_h * spec_cols;
        let total_tile_spec = total_tiles
            .checked_mul(tile_spec_elems)
            .ok_or(FftError::SizeOverflow)?;

        let _ = to_u32(total_tile_real)?;
        let total_spec_u32 = to_u32(total_tile_spec)?;
        let tile_spec_u32 = to_u32(tile_spec_elems)?;
        let _ = to_u32(total_out)?;

        let (off_spec, off_rfft, need_scratch) = self.scratch_layout(batch)?;
        let scratch_buf = graph
            .resolve_scratch(
                scratch.into(),
                need_scratch,
                &[in_buf, out_buf],
                "MetalConvolver2D",
            )?
            .expect("MetalConvolver2D requires scratch for batch > 0");

        let ols_params = Conv2dOlsParams {
            in_rows: to_u32(self.in_rows)?,
            in_cols: to_u32(self.in_cols)?,
            out_rows: to_u32(self.out_rows)?,
            out_cols: to_u32(self.out_cols)?,
            k_rows: to_u32(self.k_rows)?,
            k_cols: to_u32(self.k_cols)?,
            tile_h: to_u32(self.tile_h)?,
            tile_w: to_u32(self.tile_w)?,
            valid_h: to_u32(self.valid_h)?,
            valid_w: to_u32(self.valid_w)?,
            tiles_y: to_u32(self.tiles_y)?,
            tiles_x: to_u32(self.tiles_x)?,
            out_y0: to_u32(self.out_y0)?,
            out_x0: to_u32(self.out_x0)?,
            batch: to_u32(batch)?,
            _pad0: 0,
        };

        let rfft_inner_buf = (need_scratch > off_rfft).then_some(scratch_buf);
        let inv_scale = S::scale_from_f64(1.0 / (tile_real_elems as f64));
        let rec = graph.recorder_mut();

        // 1. Gather overlapping zero-padded `(tile_h x tile_w)` tiles from `input`.
        rec.push_1d(
            S::pipe_conv2d_ols_gather(self.kernels),
            &[
                PassBufferBinding::new(0, in_buf),
                PassBufferBinding::with_offset(1, scratch_buf, 0),
            ],
            2,
            ParamBox::Conv2dOls(ols_params),
            total_tile_real,
        );

        // 2. Batched 2D forward RFFT over all `total_tiles` tiles.
        self.rfft2d.encode_forward_at(
            (scratch_buf, 0),
            (scratch_buf, off_spec),
            (rfft_inner_buf, off_rfft),
            total_tiles,
            rec,
        )?;

        // 3. Broadcast multiply every tile's 2D spectrum by pre-transformed kernel spectrum.
        rec.push_1d(
            S::pipe_cmul_broadcast(self.kernels),
            &[
                PassBufferBinding::with_offset(0, scratch_buf, off_spec),
                PassBufferBinding::new(1, &self.kernel_spec),
            ],
            2,
            ParamBox::CmulBroadcast(CmulBroadcastParams {
                total: total_spec_u32,
                spec_len: tile_spec_u32,
                conjugate: 0,
                _pad: 0,
            }),
            total_tile_spec,
        );

        // 4. Batched normalized 2D inverse RFFT back to spatial tiles.
        self.rfft2d.encode_inverse_at(
            (scratch_buf, off_spec),
            (scratch_buf, 0),
            (rfft_inner_buf, off_rfft),
            total_tiles,
            inv_scale,
            rec,
        )?;

        // 5. Race-free overlap-save scatter of valid interiors into `output`.
        rec.push_1d(
            S::pipe_conv2d_ols_scatter(self.kernels),
            &[
                PassBufferBinding::with_offset(0, scratch_buf, 0),
                PassBufferBinding::new(1, out_buf),
            ],
            2,
            ParamBox::Conv2dOls(ols_params),
            total_out,
        );

        Ok(())
    }

    /// Execute batched 2D tiled overlap-save convolution directly on Unified-Memory
    /// [`SharedMetalBuffer`]s inside a single `MTLCommandBuffer`.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_convolve_shared`].
    pub fn convolve_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_convolve_shared(input, output, scratch, batch, &mut graph)?;

        // SAFETY: Buffers are exclusively borrowed and verified above.
        unsafe { graph.execute() }
    }

    /// Execute batched 2D convolution (`images.len() == batch * in_rows * in_cols`,
    /// `outputs.len() == batch * out_rows * out_cols`) reusing pooled buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on slice length mismatches or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU allocation or execution fails.
    pub fn convolve_batch_with(
        &self,
        images: &[S],
        outputs: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let in_elems = self.in_rows * self.in_cols;
        let out_elems = self.out_rows * self.out_cols;

        if !images.len().is_multiple_of(in_elems) {
            return Err(FftError::BatchLengthMismatch {
                stride: in_elems,
                actual: images.len(),
            }
            .into());
        }

        let batch = images.len() / in_elems;
        let expected_out = batch.checked_mul(out_elems).ok_or(FftError::SizeOverflow)?;

        if outputs.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: outputs.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let in_bytes = images
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = outputs
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let (_, _, sb) = self.scratch_layout(batch)?;

        let (in_buf, out_buf, scratch_opt) =
            workspace.acquire_io_and_scratch(in_bytes, out_bytes, sb)?;
        let scratch = scratch_opt.expect("MetalConvolver2D scratch allocated for batch > 0");

        S::upload_real(images, in_buf);
        self.convolve_shared(in_buf, out_buf, scratch, batch)?;
        S::download_real(out_buf, outputs);

        Ok(())
    }

    /// Execute batched 2D convolution.
    ///
    /// # Errors
    ///
    /// See [`Self::convolve_batch_with`].
    pub fn convolve_batch(&self, images: &[S], outputs: &mut [S]) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.convolve_batch_with(images, outputs, &mut ws)
    }

    /// Execute a single 2D tiled overlap-save convolution returning a row-major `Vec` of shape
    /// [`Self::output_shape`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `image.len() != in_rows * in_cols`, or
    /// [`MetalFftError::Metal`] if GPU allocation or execution fails.
    pub fn convolve(&self, image: &[S]) -> Result<Vec<S>, MetalFftError> {
        let in_elems = self.in_rows * self.in_cols;
        if image.len() != in_elems {
            return Err(FftError::LengthMismatch {
                expected: in_elems,
                actual: image.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; self.out_rows * self.out_cols];
        self.convolve_batch(image, &mut out)?;
        Ok(out)
    }
}
