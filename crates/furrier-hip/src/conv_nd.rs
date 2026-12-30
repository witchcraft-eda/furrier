//! AMD HIP GPU 2D and 3D tiled overlap-save spectral convolvers
//! ([`HipConvolver2D`] and [`HipConvolver3D`]) for FP32, ~48-bit `ds_float2`, and native CDNA
//! `FP64`.
//!
//! Tiles arbitrary-sized 2D images and 3D volumes into SRAM/LDS-friendly power-of-two blocks on
//! GPU, runs batched 2D/3D RFFT (`HipRfftPlan2D` / `HipRfftPlan3D`), multiplies every tile's
//! spectrum by the VRAM-cached kernel spectrum (`convolve_pointwise_mul`), runs batched normalized
//! 2D/3D IRFFT, and scatters the exact linear overlap-save interior race-free into the output
//! buffer — composable with [`HipFftGraph`] and replayable via [`HipCapturedPlan`] (`HipGraphExec`).
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;

use broomstick_complex::Complex64;
use cauldrun_hip::{HipBuffer, HipContext, HipError, HipFlight};
use furrier_core::{FftError, MemBuffer, MemStack, RfftPlan2D, RfftPlan3D};
use furrier_spectral::ConvolveMode;

use crate::HipFftError;
use crate::graph::{
    DispatchTarget, GraphCacheKey, HipCapturedPlan, HipFftGraph, HipGraphBuffer, HipGraphScratch,
    PlanGraphCache,
};
use crate::kernels::{Conv2dOlsParams, Conv3dOlsParams, GpuPrecision, PointwiseMulParams};
use crate::plan1d::{SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use crate::plan2d::HipRfftPlan2D;
use crate::plan3d::HipRfftPlan3D;
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

type Shape2D = (usize, usize);
type Shape3D = (usize, usize, usize);

#[inline]
fn compute_2d_output_geometry(
    in_rows: usize,
    in_cols: usize,
    k_rows: usize,
    k_cols: usize,
    mode: ConvolveMode,
) -> Result<(Shape2D, Shape2D), HipFftError> {
    match mode {
        ConvolveMode::Full => {
            let oh = in_rows
                .checked_add(k_rows - 1)
                .ok_or(FftError::SizeOverflow)?;
            let ow = in_cols
                .checked_add(k_cols - 1)
                .ok_or(FftError::SizeOverflow)?;

            Ok(((oh, ow), (0, 0)))
        }
        ConvolveMode::Same => Ok(((in_rows, in_cols), ((k_rows - 1) / 2, (k_cols - 1) / 2))),
        ConvolveMode::Valid => {
            if in_rows < k_rows || in_cols < k_cols {
                return Err(FftError::InvalidParameter {
                    message: format!(
                        "Valid 2D convolution requires input ({in_rows}x{in_cols}) >= kernel ({k_rows}x{k_cols})"
                    ),
                }
                .into());
            }

            Ok((
                (in_rows - k_rows + 1, in_cols - k_cols + 1),
                (k_rows - 1, k_cols - 1),
            ))
        }
    }
}

#[inline]
fn compute_3d_output_geometry(
    input_shape: Shape3D,
    kernel_shape: Shape3D,
    mode: ConvolveMode,
) -> Result<(Shape3D, Shape3D), HipFftError> {
    let (in_d0, in_d1, in_d2) = input_shape;
    let (k_d0, k_d1, k_d2) = kernel_shape;

    match mode {
        ConvolveMode::Full => {
            let od0 = in_d0.checked_add(k_d0 - 1).ok_or(FftError::SizeOverflow)?;
            let od1 = in_d1.checked_add(k_d1 - 1).ok_or(FftError::SizeOverflow)?;
            let od2 = in_d2.checked_add(k_d2 - 1).ok_or(FftError::SizeOverflow)?;

            Ok(((od0, od1, od2), (0, 0, 0)))
        }
        ConvolveMode::Same => Ok((
            (in_d0, in_d1, in_d2),
            ((k_d0 - 1) / 2, (k_d1 - 1) / 2, (k_d2 - 1) / 2),
        )),
        ConvolveMode::Valid => {
            if in_d0 < k_d0 || in_d1 < k_d1 || in_d2 < k_d2 {
                return Err(FftError::InvalidParameter {
                    message: format!(
                        "Valid 3D convolution requires input ({in_d0}x{in_d1}x{in_d2}) >= kernel ({k_d0}x{k_d1}x{k_d2})"
                    ),
                }
                .into());
            }

            Ok((
                (in_d0 - k_d0 + 1, in_d1 - k_d1 + 1, in_d2 - k_d2 + 1),
                (k_d0 - 1, k_d1 - 1, k_d2 - 1),
            ))
        }
    }
}

#[inline]
fn choose_ols_tile_dim_2d(full_dim: usize, k_dim: usize, is_wide: bool) -> usize {
    let max_tile = if is_wide { 256 } else { 512 };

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

#[inline]
fn choose_ols_tile_dim_3d(out_dim: usize, full_dim: usize, k_dim: usize, is_wide: bool) -> usize {
    if full_dim < 32 {
        return full_dim.next_power_of_two().max(8);
    }

    let min_legal = k_dim.saturating_add(1).next_power_of_two().max(32);
    let max_tile = (if is_wide { 128 } else { 256 }).max(min_legal);

    let mut best_t = min_legal;
    let mut best_work = usize::MAX;
    let mut t = min_legal;

    while t <= max_tile {
        let valid = t - (k_dim - 1);
        let tiles = out_dim.div_ceil(valid);
        let work = tiles.saturating_mul(t);

        if work <= best_work {
            best_work = work;
            best_t = t;
        }

        match t.checked_mul(2) {
            Some(next) => t = next,
            None => break,
        }
    }

    best_t
}

// ============================================================================
// HipConvolver2D<S>: 2D Tiled Overlap-Save GPU Spectral Convolver
// ============================================================================

/// Reusable AMD HIP GPU 2D tiled overlap-save spectral convolver.
///
/// Generic over [`HipScalar`] (`f32` native FP32 or `f64` ~48-bit `ds_float2` / native CDNA
/// `FP64`). Pre-transforms the zero-padded 2D kernel onto GPU VRAM once, then processes single
/// or batched 2D images inside a single [`HipFlight`] / [`HipCapturedPlan`] (`HipGraphExec`).
pub struct HipConvolver2D<S: HipScalar> {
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
    mode: ConvolveMode,
    rfft2d: HipRfftPlan2D<S>,
    kernel_spec: HipBuffer,
    graph_cache: PlanGraphCache,
}

impl<S: HipScalar> fmt::Debug for HipConvolver2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipConvolver2D")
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

impl<S: HipScalar> HipConvolver2D<S> {
    /// Construct a 2D tiled overlap-save GPU convolver using [`HipFftPrecision::Auto`] and
    /// automatically selected LDS-friendly power-of-two tile dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on zero/mismatched dimensions, `Valid` mode with image
    /// smaller than kernel, or overflow; [`HipFftError::ExceedsGpuLimit`] if dimensions exceed
    /// `u32::MAX`; or [`HipFftError::Hip`] if no HIP GPU is available.
    pub fn new(
        in_rows: usize,
        in_cols: usize,
        kernel: &[S],
        k_rows: usize,
        k_cols: usize,
        mode: ConvolveMode,
    ) -> Result<Self, HipFftError> {
        Self::with_precision(
            in_rows,
            in_cols,
            kernel,
            k_rows,
            k_cols,
            mode,
            HipFftPrecision::Auto,
        )
    }

    /// Construct a 2D tiled overlap-save GPU convolver with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    #[allow(clippy::too_many_arguments)]
    pub fn with_precision(
        in_rows: usize,
        in_cols: usize,
        kernel: &[S],
        k_rows: usize,
        k_cols: usize,
        mode: ConvolveMode,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let prec = S::resolve_precision(ctx, precision);
        let is_wide = prec != GpuPrecision::Fp32;

        if in_rows == 0 || in_cols == 0 || k_rows == 0 || k_cols == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let full_h = in_rows
            .checked_add(k_rows - 1)
            .ok_or(FftError::SizeOverflow)?;
        let full_w = in_cols
            .checked_add(k_cols - 1)
            .ok_or(FftError::SizeOverflow)?;

        let tile_h = choose_ols_tile_dim_2d(full_h, k_rows, is_wide);
        let tile_w = choose_ols_tile_dim_2d(full_w, k_cols, is_wide);

        Self::with_context_and_tile_shape(
            ctx, in_rows, in_cols, kernel, k_rows, k_cols, mode, tile_h, tile_w, precision,
        )
    }

    /// Construct a 2D tiled overlap-save GPU convolver with explicit tile FFT shape
    /// `(tile_h, tile_w)` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `tile_h < k_rows` or `tile_w < k_cols`, or the same errors
    /// as [`Self::new`].
    #[allow(clippy::too_many_arguments)]
    pub fn with_tile_shape(
        in_rows: usize,
        in_cols: usize,
        kernel: &[S],
        k_rows: usize,
        k_cols: usize,
        mode: ConvolveMode,
        tile_h: usize,
        tile_w: usize,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;

        Self::with_context_and_tile_shape(
            ctx,
            in_rows,
            in_cols,
            kernel,
            k_rows,
            k_cols,
            mode,
            tile_h,
            tile_w,
            HipFftPrecision::Auto,
        )
    }

    /// Construct a 2D tiled overlap-save GPU convolver bound to `ctx`, `tile_h`/`tile_w`, and
    /// `precision`.
    ///
    /// # Errors
    ///
    /// See [`Self::with_tile_shape`].
    #[allow(clippy::too_many_arguments)]
    pub fn with_context_and_tile_shape(
        ctx: &'static HipContext,
        in_rows: usize,
        in_cols: usize,
        kernel: &[S],
        k_rows: usize,
        k_cols: usize,
        mode: ConvolveMode,
        tile_h: usize,
        tile_w: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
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

        let ((out_rows, out_cols), (out_y0, out_x0)) =
            compute_2d_output_geometry(in_rows, in_cols, k_rows, k_cols, mode)?;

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

        let rfft2d =
            HipRfftPlan2D::<S>::with_context_and_precision(ctx, tile_h, tile_w, precision)?;
        let prec = rfft2d.gpu_precision();

        // Pre-transform the zero-padded 2D kernel in full f64 precision on host, then upload once.
        let cpu_rfft = RfftPlan2D::<f64>::new(tile_h, tile_w)?;
        let tile_real_elems = tile_h.checked_mul(tile_w).ok_or(FftError::SizeOverflow)?;
        let mut padded = vec![0.0_f64; tile_real_elems];

        for r in 0..k_rows {
            for c in 0..k_cols {
                padded[r * tile_w + c] = kernel[r * k_cols + c].to_f64();
            }
        }

        let (_, spec_cols) = cpu_rfft.spectrum_shape();
        let mut spec_c64 = vec![Complex64::new(0.0, 0.0); tile_h * spec_cols];
        let mut mem = MemBuffer::new(cpu_rfft.forward_scratch_req());
        cpu_rfft.forward_with_stack(&padded, &mut spec_c64, MemStack::new(&mut mem))?;

        let spec_pairs: Vec<(f64, f64)> = spec_c64.iter().map(|z| (z.re, z.im)).collect();
        let kernel_spec = S::upload_complex_table(ctx, prec, &spec_pairs)?;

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
            rfft2d,
            kernel_spec,
            graph_cache: PlanGraphCache::new(),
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
    pub const fn mode(&self) -> ConvolveMode {
        self.mode
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.rfft2d.context()
    }

    fn scratch_layout(&self, batch: usize) -> Result<(usize, usize, usize), HipFftError> {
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
        let prec = self.rfft2d.gpu_precision();

        let tiles_real_raw = total_tiles
            .checked_mul(self.tile_h)
            .and_then(|v| v.checked_mul(self.tile_w))
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let tiles_real_span =
            checked_align_up(tiles_real_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let tiles_spec_raw = total_tiles
            .checked_mul(self.rfft2d.spectrum_len())
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let tiles_spec_span =
            checked_align_up(tiles_spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let off_spec = tiles_real_span;
        let off_rfft = off_spec
            .checked_add(tiles_spec_span)
            .ok_or(FftError::SizeOverflow)?;
        let rfft_sb = self.rfft2d.checked_scratch_bytes(total_tiles, true)?;
        let total = off_rfft
            .checked_add(rfft_sb)
            .ok_or(FftError::SizeOverflow)?;

        Ok((off_spec, off_rfft, total))
    }

    /// Required VRAM scratch buffer size in bytes for [`Self::encode_convolve_device`],
    /// [`Self::convolve_device`], and [`Self::capture_convolve_graph`] on `batch` 2D images.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.scratch_layout(batch).map_or(usize::MAX, |(_, _, t)| t)
    }

    unsafe fn encode_convolve_target(
        &self,
        target: &mut DispatchTarget<'_>,
        io: [(&HipBuffer, usize); 3],
        batch: usize,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }

        let [(dev_in, in_off), (dev_out, out_off), (scratch, scr_off)] = io;

        let out_elems = self.out_rows * self.out_cols;
        let total_out = batch.checked_mul(out_elems).ok_or(FftError::SizeOverflow)?;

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

        let tile_spec_elems = self.rfft2d.spectrum_len();
        let total_tile_spec = total_tiles
            .checked_mul(tile_spec_elems)
            .ok_or(FftError::SizeOverflow)?;

        let _ = to_u32(total_tile_real)?;
        let _ = to_u32(total_tile_spec)?;
        let _ = to_u32(total_out)?;

        let (off_spec_rel, off_rfft_rel, _) = self.scratch_layout(batch)?;
        let spec_off = scr_off
            .checked_add(off_spec_rel)
            .ok_or(FftError::SizeOverflow)?;
        let rfft_off = scr_off
            .checked_add(off_rfft_rel)
            .ok_or(FftError::SizeOverflow)?;

        let kernels = self.rfft2d.kernels();
        let inv_scale = 1.0 / (tile_real_elems as f64);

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
        let mul_params = PointwiseMulParams {
            spec_len: to_u32(tile_spec_elems)?,
            batch: to_u32(total_tiles)?,
        };

        // SAFETY: Disjoint scratch sub-ranges verified by `scratch_layout`, buffers kept alive by caller.
        unsafe {
            target.launch_1d(
                &kernels.conv2d_ols_gather,
                &[(dev_in, in_off), (scratch, scr_off)],
                &ols_params,
                total_tile_real,
            )?;
            self.rfft2d.encode_forward_target(
                target,
                scratch,
                scr_off,
                scratch,
                spec_off,
                scratch,
                rfft_off,
                total_tiles,
            )?;
            target.launch_1d(
                &kernels.convolve_pointwise_mul,
                &[(scratch, spec_off), (&self.kernel_spec, 0)],
                &mul_params,
                total_tile_spec,
            )?;
            self.rfft2d.encode_inverse_scaled_target(
                target,
                scratch,
                spec_off,
                scratch,
                scr_off,
                scratch,
                rfft_off,
                total_tiles,
                inv_scale,
            )?;
            target.launch_1d(
                &kernels.conv2d_ols_scatter,
                &[(scratch, scr_off), (dev_out, out_off)],
                &ols_params,
                total_out,
            )?;
        }

        Ok(())
    }

    fn validate_device_io(
        &self,
        dev_in: &HipBuffer,
        dev_out: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
        op: &str,
    ) -> Result<(), HipFftError> {
        let prec = self.rfft2d.gpu_precision();
        let need_in = batch
            .checked_mul(self.in_rows * self.in_cols)
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_out = batch
            .checked_mul(self.out_rows * self.out_cols)
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let (_, _, need_scr) = self.scratch_layout(batch)?;

        if dev_in.logical_bytes() < need_in {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipConvolver2D::{op} input buffer too small ({} < {need_in})",
                    dev_in.logical_bytes()
                ),
            }
            .into());
        }

        if dev_out.logical_bytes() < need_out {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipConvolver2D::{op} output buffer too small ({} < {need_out})",
                    dev_out.logical_bytes()
                ),
            }
            .into());
        }

        if scratch.logical_bytes() < need_scr {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipConvolver2D::{op} scratch buffer too small ({} < {need_scr})",
                    scratch.logical_bytes()
                ),
            }
            .into());
        }

        Ok(())
    }

    /// Record batched 2D tiled overlap-save convolution into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on overflow or [`HipFftError::Hip`] if buffers are undersized.
    pub fn encode_convolve_device<'b>(
        &'b self,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }

        let in_buf = input.into();
        let out_buf = output.into();
        graph.validate_buffer(in_buf)?;
        graph.validate_buffer(out_buf)?;

        let prec = self.rfft2d.gpu_precision();
        let need_in = batch
            .checked_mul(self.in_rows * self.in_cols)
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_out = batch
            .checked_mul(self.out_rows * self.out_cols)
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;

        if in_buf.logical_bytes() < need_in || out_buf.logical_bytes() < need_out {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipConvolver2D IO".into(),
            }
            .into());
        }

        let (_, _, need_scr) = self.scratch_layout(batch)?;
        let scr_buf = graph
            .resolve_scratch(
                scratch.into(),
                need_scr,
                &[in_buf, out_buf],
                "HipConvolver2D",
            )?
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipConvolver2D requires a scratch buffer".into(),
            })?;

        let ops = [in_buf, out_buf, scr_buf];
        graph.push_step(&ops, move |target, arena, offsets| {
            let ib = in_buf.resolve(arena, offsets)?;
            let ob = out_buf.resolve(arena, offsets)?;
            let sb = scr_buf.resolve(arena, offsets)?;

            // SAFETY: Graph lifetime `'b` keeps `self`, external buffers, and arena alive.
            unsafe { self.encode_convolve_target(target, [ib, ob, sb], batch) }
        });

        Ok(())
    }

    /// Execute batched 2D tiled overlap-save convolution end-to-end on VRAM-resident buffers
    /// (zero PCIe DMA), automatically caching the multi-kernel DAG in a `HipGraphExec`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are undersized or execution fails.
    pub fn convolve_device(
        &self,
        dev_in: &HipBuffer,
        dev_out: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }

        self.validate_device_io(dev_in, dev_out, scratch, batch, "convolve_device")?;
        let key = GraphCacheKey::from_3(
            0x2D,
            batch,
            dev_in.device_addr(),
            dev_out.device_addr(),
            scratch.device_addr(),
            0,
        );

        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_convolve_target(
                        &mut target,
                        [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                        batch,
                    )
                })?
        } {
            return Ok(ms);
        }

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);

        // SAFETY: Validated buffers remain live through `flight.synchronize()`.
        unsafe {
            self.encode_convolve_target(
                &mut target,
                [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                batch,
            )?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Capture batched 2D tiled overlap-save convolution over persistent VRAM buffers into a
    /// replayable [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are undersized or capture fails.
    pub fn capture_convolve_graph(
        &self,
        dev_in: &HipBuffer,
        dev_out: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(dev_in, dev_out, scratch, batch, "capture_convolve_graph")?;

        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_convolve_target(
                    target,
                    [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                    batch,
                )
            }
        })
    }

    /// Execute batched 2D convolution (`images.len() == batch * in_rows * in_cols`,
    /// `outputs.len() == batch * out_rows * out_cols`) reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on slice length mismatch or overflow, or [`HipFftError::Hip`].
    pub fn convolve_batch_with(
        &self,
        images: &[S],
        outputs: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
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

        let prec = self.rfft2d.gpu_precision();
        let in_bytes = images
            .len()
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = outputs
            .len()
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let (_, _, scr_bytes) = self.scratch_layout(batch)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch_opt) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scr_bytes)?;
        let Some(scratch) = scratch_opt else {
            return Err(HipError::InvalidArgument {
                message: "HipConvolver2D workspace failed to allocate scratch".into(),
            }
            .into());
        };

        S::pack_real_pinned(prec, images, pin_in);

        flight.record_start()?;

        // SAFETY: Pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_convolve_target(
                &mut target,
                [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                batch,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_real_pinned(prec, pin_out, outputs);
        ws.set_last_gpu_ms(elapsed);

        Ok(())
    }

    /// Execute batched 2D convolution allocating a temporary [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// See [`Self::convolve_batch_with`].
    pub fn convolve_batch(&self, images: &[S], outputs: &mut [S]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.convolve_batch_with(images, outputs, &mut ws)
    }

    /// Execute a single 2D tiled overlap-save convolution reusing `ws`.
    ///
    /// # Errors
    ///
    /// See [`Self::convolve_batch_with`].
    pub fn convolve_with(&self, image: &[S], ws: &mut HipWorkspace) -> Result<Vec<S>, HipFftError> {
        let in_elems = self.in_rows * self.in_cols;

        if image.len() != in_elems {
            return Err(FftError::LengthMismatch {
                expected: in_elems,
                actual: image.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; self.out_rows * self.out_cols];
        self.convolve_batch_with(image, &mut out, ws)?;
        Ok(out)
    }

    /// Execute a single 2D tiled overlap-save convolution returning a row-major `Vec` of shape
    /// [`Self::output_shape`].
    ///
    /// # Errors
    ///
    /// See [`Self::convolve_batch_with`].
    pub fn convolve(&self, image: &[S]) -> Result<Vec<S>, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.convolve_with(image, &mut ws)
    }
}

// ============================================================================
// HipConvolver3D<S>: 3D Tiled Overlap-Save GPU Spectral Convolver
// ============================================================================

/// Reusable AMD HIP GPU 3D tiled overlap-save spectral convolver.
///
/// Generic over [`HipScalar`] (`f32` native FP32 or `f64` ~48-bit `ds_float2` / native CDNA
/// `FP64`). Pre-transforms the zero-padded 3D kernel onto GPU VRAM once, then processes single
/// or batched 3D volumes inside a single [`HipFlight`] / [`HipCapturedPlan`] (`HipGraphExec`).
pub struct HipConvolver3D<S: HipScalar> {
    in_d0: usize,
    in_d1: usize,
    in_d2: usize,
    k_d0: usize,
    k_d1: usize,
    k_d2: usize,
    out_d0: usize,
    out_d1: usize,
    out_d2: usize,
    out_z0: usize,
    out_y0: usize,
    out_x0: usize,
    tile_d0: usize,
    tile_d1: usize,
    tile_d2: usize,
    valid_d0: usize,
    valid_d1: usize,
    valid_d2: usize,
    tiles_0: usize,
    tiles_1: usize,
    tiles_2: usize,
    mode: ConvolveMode,
    rfft3d: HipRfftPlan3D<S>,
    kernel_spec: HipBuffer,
    graph_cache: PlanGraphCache,
}

impl<S: HipScalar> fmt::Debug for HipConvolver3D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipConvolver3D")
            .field("scalar", &S::LABEL)
            .field("input_shape", &(self.in_d0, self.in_d1, self.in_d2))
            .field("kernel_shape", &(self.k_d0, self.k_d1, self.k_d2))
            .field("output_shape", &(self.out_d0, self.out_d1, self.out_d2))
            .field("tile_shape", &(self.tile_d0, self.tile_d1, self.tile_d2))
            .field("tile_grid", &(self.tiles_0, self.tiles_1, self.tiles_2))
            .field("mode", &self.mode)
            .finish()
    }
}

impl<S: HipScalar> HipConvolver3D<S> {
    /// Construct a 3D tiled overlap-save GPU convolver using [`HipFftPrecision::Auto`] and
    /// automatically selected LDS-friendly power-of-two tile dimensions minimizing total tile work.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on zero/mismatched dimensions, `Valid` mode with volume
    /// smaller than kernel, or overflow; [`HipFftError::ExceedsGpuLimit`] if dimensions exceed
    /// `u32::MAX`; or [`HipFftError::Hip`] if no HIP GPU is available.
    pub fn new(
        input_shape: (usize, usize, usize),
        kernel: &[S],
        kernel_shape: (usize, usize, usize),
        mode: ConvolveMode,
    ) -> Result<Self, HipFftError> {
        Self::with_precision(
            input_shape,
            kernel,
            kernel_shape,
            mode,
            HipFftPrecision::Auto,
        )
    }

    /// Construct a 3D tiled overlap-save GPU convolver with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn with_precision(
        input_shape: (usize, usize, usize),
        kernel: &[S],
        kernel_shape: (usize, usize, usize),
        mode: ConvolveMode,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let prec = S::resolve_precision(ctx, precision);
        let is_wide = prec != GpuPrecision::Fp32;
        let (in_d0, in_d1, in_d2) = input_shape;
        let (k_d0, k_d1, k_d2) = kernel_shape;

        if in_d0 == 0 || in_d1 == 0 || in_d2 == 0 || k_d0 == 0 || k_d1 == 0 || k_d2 == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let ((out_d0, out_d1, out_d2), _) =
            compute_3d_output_geometry(input_shape, kernel_shape, mode)?;

        let full_d0 = in_d0.checked_add(k_d0 - 1).ok_or(FftError::SizeOverflow)?;
        let full_d1 = in_d1.checked_add(k_d1 - 1).ok_or(FftError::SizeOverflow)?;
        let full_d2 = in_d2.checked_add(k_d2 - 1).ok_or(FftError::SizeOverflow)?;

        let tile_d0 = choose_ols_tile_dim_3d(out_d0, full_d0, k_d0, is_wide);
        let tile_d1 = choose_ols_tile_dim_3d(out_d1, full_d1, k_d1, is_wide);
        let tile_d2 = choose_ols_tile_dim_3d(out_d2, full_d2, k_d2, is_wide);

        Self::with_context_and_tile_shape(
            ctx,
            input_shape,
            kernel,
            kernel_shape,
            mode,
            (tile_d0, tile_d1, tile_d2),
            precision,
        )
    }

    /// Construct a 3D tiled overlap-save GPU convolver with explicit tile FFT shape
    /// `(tile_d0, tile_d1, tile_d2)` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `tile_di < k_di`, or the same errors as [`Self::new`].
    pub fn with_tile_shape(
        input_shape: (usize, usize, usize),
        kernel: &[S],
        kernel_shape: (usize, usize, usize),
        mode: ConvolveMode,
        tile_shape: (usize, usize, usize),
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;

        Self::with_context_and_tile_shape(
            ctx,
            input_shape,
            kernel,
            kernel_shape,
            mode,
            tile_shape,
            HipFftPrecision::Auto,
        )
    }

    /// Construct a 3D tiled overlap-save GPU convolver bound to `ctx`, `tile_shape`, and
    /// `precision`.
    ///
    /// # Errors
    ///
    /// See [`Self::with_tile_shape`].
    #[allow(clippy::too_many_arguments)]
    pub fn with_context_and_tile_shape(
        ctx: &'static HipContext,
        input_shape: (usize, usize, usize),
        kernel: &[S],
        kernel_shape: (usize, usize, usize),
        mode: ConvolveMode,
        tile_shape: (usize, usize, usize),
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let (in_d0, in_d1, in_d2) = input_shape;
        let (k_d0, k_d1, k_d2) = kernel_shape;
        let (tile_d0, tile_d1, tile_d2) = tile_shape;

        if in_d0 == 0 || in_d1 == 0 || in_d2 == 0 || k_d0 == 0 || k_d1 == 0 || k_d2 == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let k_elems = k_d0
            .checked_mul(k_d1)
            .and_then(|v| v.checked_mul(k_d2))
            .ok_or(FftError::SizeOverflow)?;

        if kernel.len() != k_elems {
            return Err(FftError::LengthMismatch {
                expected: k_elems,
                actual: kernel.len(),
            }
            .into());
        }

        if tile_d0 < k_d0 || tile_d1 < k_d1 || tile_d2 < k_d2 {
            return Err(FftError::InvalidParameter {
                message: format!(
                    "3D overlap-save tile ({tile_d0}x{tile_d1}x{tile_d2}) must be >= kernel ({k_d0}x{k_d1}x{k_d2})"
                ),
            }
            .into());
        }

        let ((out_d0, out_d1, out_d2), (out_z0, out_y0, out_x0)) =
            compute_3d_output_geometry(input_shape, kernel_shape, mode)?;

        let valid_d0 = tile_d0 - (k_d0 - 1);
        let valid_d1 = tile_d1 - (k_d1 - 1);
        let valid_d2 = tile_d2 - (k_d2 - 1);

        let tiles_0 = out_d0.div_ceil(valid_d0);
        let tiles_1 = out_d1.div_ceil(valid_d1);
        let tiles_2 = out_d2.div_ceil(valid_d2);

        let _ = to_u32(in_d0)?;
        let _ = to_u32(in_d1)?;
        let _ = to_u32(in_d2)?;
        let _ = to_u32(out_d0)?;
        let _ = to_u32(out_d1)?;
        let _ = to_u32(out_d2)?;
        let _ = to_u32(tile_d0)?;
        let _ = to_u32(tile_d1)?;
        let _ = to_u32(tile_d2)?;

        let rfft3d = HipRfftPlan3D::<S>::with_context_and_precision(
            ctx, tile_d0, tile_d1, tile_d2, precision,
        )?;
        let prec = rfft3d.gpu_precision();

        let cpu_rfft = RfftPlan3D::<f64>::new(tile_d0, tile_d1, tile_d2)?;
        let tile_real_elems = tile_d0
            .checked_mul(tile_d1)
            .and_then(|v| v.checked_mul(tile_d2))
            .ok_or(FftError::SizeOverflow)?;
        let mut padded = vec![0.0_f64; tile_real_elems];
        let tile_plane = tile_d1 * tile_d2;
        let k_plane = k_d1 * k_d2;

        for z in 0..k_d0 {
            for y in 0..k_d1 {
                for x in 0..k_d2 {
                    padded[z * tile_plane + y * tile_d2 + x] =
                        kernel[z * k_plane + y * k_d2 + x].to_f64();
                }
            }
        }

        let (_, _, spec_d2) = cpu_rfft.spectrum_shape();
        let mut spec_c64 = vec![Complex64::new(0.0, 0.0); tile_d0 * tile_d1 * spec_d2];
        let mut mem = MemBuffer::new(cpu_rfft.forward_scratch_req());
        cpu_rfft.forward_with_stack(&padded, &mut spec_c64, MemStack::new(&mut mem))?;

        let spec_pairs: Vec<(f64, f64)> = spec_c64.iter().map(|z| (z.re, z.im)).collect();
        let kernel_spec = S::upload_complex_table(ctx, prec, &spec_pairs)?;

        Ok(Self {
            in_d0,
            in_d1,
            in_d2,
            k_d0,
            k_d1,
            k_d2,
            out_d0,
            out_d1,
            out_d2,
            out_z0,
            out_y0,
            out_x0,
            tile_d0,
            tile_d1,
            tile_d2,
            valid_d0,
            valid_d1,
            valid_d2,
            tiles_0,
            tiles_1,
            tiles_2,
            mode,
            rfft3d,
            kernel_spec,
            graph_cache: PlanGraphCache::new(),
        })
    }

    /// Expected input volume dimensions `(in_d0, in_d1, in_d2)`.
    #[must_use]
    #[inline]
    pub const fn input_shape(&self) -> (usize, usize, usize) {
        (self.in_d0, self.in_d1, self.in_d2)
    }

    /// Pre-transformed kernel dimensions `(k_d0, k_d1, k_d2)`.
    #[must_use]
    #[inline]
    pub const fn kernel_shape(&self) -> (usize, usize, usize) {
        (self.k_d0, self.k_d1, self.k_d2)
    }

    /// Output volume dimensions `(out_d0, out_d1, out_d2)` for [`Self::mode`].
    #[must_use]
    #[inline]
    pub const fn output_shape(&self) -> (usize, usize, usize) {
        (self.out_d0, self.out_d1, self.out_d2)
    }

    /// GPU FFT tile dimensions `(tile_d0, tile_d1, tile_d2)`.
    #[must_use]
    #[inline]
    pub const fn tile_shape(&self) -> (usize, usize, usize) {
        (self.tile_d0, self.tile_d1, self.tile_d2)
    }

    /// Number of overlap-save tiles `(tiles_0, tiles_1, tiles_2)` covering each output volume.
    #[must_use]
    #[inline]
    pub const fn tile_grid(&self) -> (usize, usize, usize) {
        (self.tiles_0, self.tiles_1, self.tiles_2)
    }

    /// Active output cropping mode.
    #[must_use]
    #[inline]
    pub const fn mode(&self) -> ConvolveMode {
        self.mode
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.rfft3d.context()
    }

    fn scratch_layout(&self, batch: usize) -> Result<(usize, usize, usize), HipFftError> {
        if batch == 0 {
            return Ok((0, 0, 0));
        }

        let tiles_per_vol = self
            .tiles_0
            .checked_mul(self.tiles_1)
            .and_then(|v| v.checked_mul(self.tiles_2))
            .ok_or(FftError::SizeOverflow)?;
        let total_tiles = batch
            .checked_mul(tiles_per_vol)
            .ok_or(FftError::SizeOverflow)?;
        let prec = self.rfft3d.gpu_precision();

        let tiles_real_raw = total_tiles
            .checked_mul(self.tile_d0)
            .and_then(|v| v.checked_mul(self.tile_d1))
            .and_then(|v| v.checked_mul(self.tile_d2))
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let tiles_real_span =
            checked_align_up(tiles_real_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let tiles_spec_raw = total_tiles
            .checked_mul(self.rfft3d.spectrum_len())
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let tiles_spec_span =
            checked_align_up(tiles_spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let off_spec = tiles_real_span;
        let off_rfft = off_spec
            .checked_add(tiles_spec_span)
            .ok_or(FftError::SizeOverflow)?;
        let rfft_sb = self.rfft3d.checked_scratch_bytes(total_tiles, true)?;
        let total = off_rfft
            .checked_add(rfft_sb)
            .ok_or(FftError::SizeOverflow)?;

        Ok((off_spec, off_rfft, total))
    }

    /// Required VRAM scratch buffer size in bytes for [`Self::encode_convolve_device`],
    /// [`Self::convolve_device`], and [`Self::capture_convolve_graph`] on `batch` 3D volumes.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.scratch_layout(batch).map_or(usize::MAX, |(_, _, t)| t)
    }

    unsafe fn encode_convolve_target(
        &self,
        target: &mut DispatchTarget<'_>,
        io: [(&HipBuffer, usize); 3],
        batch: usize,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }

        let [(dev_in, in_off), (dev_out, out_off), (scratch, scr_off)] = io;

        let out_elems = self.out_d0 * self.out_d1 * self.out_d2;
        let total_out = batch.checked_mul(out_elems).ok_or(FftError::SizeOverflow)?;

        let tiles_per_vol = self
            .tiles_0
            .checked_mul(self.tiles_1)
            .and_then(|v| v.checked_mul(self.tiles_2))
            .ok_or(FftError::SizeOverflow)?;
        let total_tiles = batch
            .checked_mul(tiles_per_vol)
            .ok_or(FftError::SizeOverflow)?;

        let tile_real_elems = self.tile_d0 * self.tile_d1 * self.tile_d2;
        let total_tile_real = total_tiles
            .checked_mul(tile_real_elems)
            .ok_or(FftError::SizeOverflow)?;

        let tile_spec_elems = self.rfft3d.spectrum_len();
        let total_tile_spec = total_tiles
            .checked_mul(tile_spec_elems)
            .ok_or(FftError::SizeOverflow)?;

        let _ = to_u32(total_tile_real)?;
        let _ = to_u32(total_tile_spec)?;
        let _ = to_u32(total_out)?;

        let (off_spec_rel, off_rfft_rel, _) = self.scratch_layout(batch)?;
        let spec_off = scr_off
            .checked_add(off_spec_rel)
            .ok_or(FftError::SizeOverflow)?;
        let rfft_off = scr_off
            .checked_add(off_rfft_rel)
            .ok_or(FftError::SizeOverflow)?;

        let kernels = self.rfft3d.kernels();
        let inv_scale = 1.0 / (tile_real_elems as f64);

        let ols_params = Conv3dOlsParams {
            in_d0: to_u32(self.in_d0)?,
            in_d1: to_u32(self.in_d1)?,
            in_d2: to_u32(self.in_d2)?,
            out_d0: to_u32(self.out_d0)?,
            out_d1: to_u32(self.out_d1)?,
            out_d2: to_u32(self.out_d2)?,
            k_d0: to_u32(self.k_d0)?,
            k_d1: to_u32(self.k_d1)?,
            k_d2: to_u32(self.k_d2)?,
            tile_d0: to_u32(self.tile_d0)?,
            tile_d1: to_u32(self.tile_d1)?,
            tile_d2: to_u32(self.tile_d2)?,
            valid_d0: to_u32(self.valid_d0)?,
            valid_d1: to_u32(self.valid_d1)?,
            valid_d2: to_u32(self.valid_d2)?,
            tiles_0: to_u32(self.tiles_0)?,
            tiles_1: to_u32(self.tiles_1)?,
            tiles_2: to_u32(self.tiles_2)?,
            out_z0: to_u32(self.out_z0)?,
            out_y0: to_u32(self.out_y0)?,
            out_x0: to_u32(self.out_x0)?,
            batch: to_u32(batch)?,
            _pad0: 0,
            _pad1: 0,
        };
        let mul_params = PointwiseMulParams {
            spec_len: to_u32(tile_spec_elems)?,
            batch: to_u32(total_tiles)?,
        };

        // SAFETY: Disjoint scratch sub-ranges verified by `scratch_layout`, buffers kept alive by caller.
        unsafe {
            target.launch_1d(
                &kernels.conv3d_ols_gather,
                &[(dev_in, in_off), (scratch, scr_off)],
                &ols_params,
                total_tile_real,
            )?;
            self.rfft3d.encode_forward_target(
                target,
                scratch,
                scr_off,
                scratch,
                spec_off,
                scratch,
                rfft_off,
                total_tiles,
            )?;
            target.launch_1d(
                &kernels.convolve_pointwise_mul,
                &[(scratch, spec_off), (&self.kernel_spec, 0)],
                &mul_params,
                total_tile_spec,
            )?;
            self.rfft3d.encode_inverse_scaled_target(
                target,
                scratch,
                spec_off,
                scratch,
                scr_off,
                scratch,
                rfft_off,
                total_tiles,
                inv_scale,
            )?;
            target.launch_1d(
                &kernels.conv3d_ols_scatter,
                &[(scratch, scr_off), (dev_out, out_off)],
                &ols_params,
                total_out,
            )?;
        }

        Ok(())
    }

    fn validate_device_io(
        &self,
        dev_in: &HipBuffer,
        dev_out: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
        op: &str,
    ) -> Result<(), HipFftError> {
        let prec = self.rfft3d.gpu_precision();
        let need_in = batch
            .checked_mul(self.in_d0 * self.in_d1 * self.in_d2)
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_out = batch
            .checked_mul(self.out_d0 * self.out_d1 * self.out_d2)
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let (_, _, need_scr) = self.scratch_layout(batch)?;

        if dev_in.logical_bytes() < need_in {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipConvolver3D::{op} input buffer too small ({} < {need_in})",
                    dev_in.logical_bytes()
                ),
            }
            .into());
        }

        if dev_out.logical_bytes() < need_out {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipConvolver3D::{op} output buffer too small ({} < {need_out})",
                    dev_out.logical_bytes()
                ),
            }
            .into());
        }

        if scratch.logical_bytes() < need_scr {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipConvolver3D::{op} scratch buffer too small ({} < {need_scr})",
                    scratch.logical_bytes()
                ),
            }
            .into());
        }

        Ok(())
    }

    /// Record batched 3D tiled overlap-save convolution into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on overflow or [`HipFftError::Hip`] if buffers are undersized.
    pub fn encode_convolve_device<'b>(
        &'b self,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }

        let in_buf = input.into();
        let out_buf = output.into();
        graph.validate_buffer(in_buf)?;
        graph.validate_buffer(out_buf)?;

        let prec = self.rfft3d.gpu_precision();
        let need_in = batch
            .checked_mul(self.in_d0 * self.in_d1 * self.in_d2)
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_out = batch
            .checked_mul(self.out_d0 * self.out_d1 * self.out_d2)
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;

        if in_buf.logical_bytes() < need_in || out_buf.logical_bytes() < need_out {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipConvolver3D IO".into(),
            }
            .into());
        }

        let (_, _, need_scr) = self.scratch_layout(batch)?;
        let scr_buf = graph
            .resolve_scratch(
                scratch.into(),
                need_scr,
                &[in_buf, out_buf],
                "HipConvolver3D",
            )?
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipConvolver3D requires a scratch buffer".into(),
            })?;

        let ops = [in_buf, out_buf, scr_buf];
        graph.push_step(&ops, move |target, arena, offsets| {
            let ib = in_buf.resolve(arena, offsets)?;
            let ob = out_buf.resolve(arena, offsets)?;
            let sb = scr_buf.resolve(arena, offsets)?;

            // SAFETY: Graph lifetime `'b` keeps `self`, external buffers, and arena alive.
            unsafe { self.encode_convolve_target(target, [ib, ob, sb], batch) }
        });

        Ok(())
    }

    /// Execute batched 3D tiled overlap-save convolution end-to-end on VRAM-resident buffers
    /// (zero PCIe DMA), automatically caching the multi-kernel DAG in a `HipGraphExec`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are undersized or execution fails.
    pub fn convolve_device(
        &self,
        dev_in: &HipBuffer,
        dev_out: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }

        self.validate_device_io(dev_in, dev_out, scratch, batch, "convolve_device")?;
        let key = GraphCacheKey::from_3(
            0x3D,
            batch,
            dev_in.device_addr(),
            dev_out.device_addr(),
            scratch.device_addr(),
            0,
        );

        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_convolve_target(
                        &mut target,
                        [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                        batch,
                    )
                })?
        } {
            return Ok(ms);
        }

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);

        // SAFETY: Validated buffers remain live through `flight.synchronize()`.
        unsafe {
            self.encode_convolve_target(
                &mut target,
                [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                batch,
            )?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Capture batched 3D tiled overlap-save convolution over persistent VRAM buffers into a
    /// replayable [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are undersized or capture fails.
    pub fn capture_convolve_graph(
        &self,
        dev_in: &HipBuffer,
        dev_out: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(dev_in, dev_out, scratch, batch, "capture_convolve_graph")?;

        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_convolve_target(
                    target,
                    [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                    batch,
                )
            }
        })
    }

    /// Execute batched 3D convolution (`volumes.len() == batch * in_d0 * in_d1 * in_d2`,
    /// `outputs.len() == batch * out_d0 * out_d1 * out_d2`) reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on slice length mismatch or overflow, or [`HipFftError::Hip`].
    pub fn convolve_batch_with(
        &self,
        volumes: &[S],
        outputs: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        let in_elems = self.in_d0 * self.in_d1 * self.in_d2;
        let out_elems = self.out_d0 * self.out_d1 * self.out_d2;

        if !volumes.len().is_multiple_of(in_elems) {
            return Err(FftError::BatchLengthMismatch {
                stride: in_elems,
                actual: volumes.len(),
            }
            .into());
        }

        let batch = volumes.len() / in_elems;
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

        let prec = self.rfft3d.gpu_precision();
        let in_bytes = volumes
            .len()
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = outputs
            .len()
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let (_, _, scr_bytes) = self.scratch_layout(batch)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch_opt) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scr_bytes)?;
        let Some(scratch) = scratch_opt else {
            return Err(HipError::InvalidArgument {
                message: "HipConvolver3D workspace failed to allocate scratch".into(),
            }
            .into());
        };

        S::pack_real_pinned(prec, volumes, pin_in);

        flight.record_start()?;

        // SAFETY: Pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_convolve_target(
                &mut target,
                [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                batch,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_real_pinned(prec, pin_out, outputs);
        ws.set_last_gpu_ms(elapsed);

        Ok(())
    }

    /// Execute batched 3D convolution allocating a temporary [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// See [`Self::convolve_batch_with`].
    pub fn convolve_batch(&self, volumes: &[S], outputs: &mut [S]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.convolve_batch_with(volumes, outputs, &mut ws)
    }

    /// Execute a single 3D tiled overlap-save convolution reusing `ws`.
    ///
    /// # Errors
    ///
    /// See [`Self::convolve_batch_with`].
    pub fn convolve_with(
        &self,
        volume: &[S],
        ws: &mut HipWorkspace,
    ) -> Result<Vec<S>, HipFftError> {
        let in_elems = self.in_d0 * self.in_d1 * self.in_d2;

        if volume.len() != in_elems {
            return Err(FftError::LengthMismatch {
                expected: in_elems,
                actual: volume.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; self.out_d0 * self.out_d1 * self.out_d2];
        self.convolve_batch_with(volume, &mut out, ws)?;
        Ok(out)
    }

    /// Execute a single 3D tiled overlap-save convolution returning a row-major `Vec` of shape
    /// [`Self::output_shape`].
    ///
    /// # Errors
    ///
    /// See [`Self::convolve_batch_with`].
    pub fn convolve(&self, volume: &[S]) -> Result<Vec<S>, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.convolve_with(volume, &mut ws)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ols_param_layouts_and_tile_selection_invariants() {
        assert_eq!(size_of::<Conv2dOlsParams>(), 16 * size_of::<u32>());
        assert_eq!(size_of::<Conv3dOlsParams>(), 24 * size_of::<u32>());

        assert_eq!(choose_ols_tile_dim_2d(96, 5, false), 128);
        assert_eq!(choose_ols_tile_dim_3d(32, 36, 5, false), 64);
        assert_eq!(choose_ols_tile_dim_3d(64, 68, 5, false), 32);
        assert_eq!(choose_ols_tile_dim_3d(128, 132, 5, false), 32);
        assert_eq!(choose_ols_tile_dim_3d(128, 144, 17, false), 64);
    }

    #[test]
    fn ols_3d_gather_fft_scatter_math_matches_exact_spatial_3d() {
        let in_shape = (11usize, 13usize, 15usize);
        let k_shape = (3usize, 5usize, 3usize);
        let tile = (8usize, 8usize, 8usize);

        let vol: Vec<f64> = (0..in_shape.0 * in_shape.1 * in_shape.2)
            .map(|i| ((i as f64) * 0.13).sin())
            .collect();
        let ker: Vec<f64> = (0..k_shape.0 * k_shape.1 * k_shape.2)
            .map(|i| ((i as f64) * 0.27 - 0.3).cos() * 0.1)
            .collect();

        let rfft = RfftPlan3D::<f64>::new(tile.0, tile.1, tile.2).unwrap();
        let mut k_pad = vec![0.0_f64; tile.0 * tile.1 * tile.2];
        for z in 0..k_shape.0 {
            for y in 0..k_shape.1 {
                for x in 0..k_shape.2 {
                    k_pad[(z * tile.1 + y) * tile.2 + x] = ker[(z * k_shape.1 + y) * k_shape.2 + x];
                }
            }
        }
        let k_spec = rfft.forward(&k_pad).unwrap();

        for mode in [ConvolveMode::Full, ConvolveMode::Same, ConvolveMode::Valid] {
            let ((o0, o1, o2), (z0, y0, x0)) =
                compute_3d_output_geometry(in_shape, k_shape, mode).unwrap();

            let (v0, v1, v2) = (
                tile.0 - (k_shape.0 - 1),
                tile.1 - (k_shape.1 - 1),
                tile.2 - (k_shape.2 - 1),
            );
            let (t0, t1, t2) = (o0.div_ceil(v0), o1.div_ceil(v1), o2.div_ceil(v2));

            let mut out = vec![0.0_f64; o0 * o1 * o2];

            for bz in 0..t0 {
                for by in 0..t1 {
                    for bx in 0..t2 {
                        let mut tile_in = vec![0.0_f64; tile.0 * tile.1 * tile.2];

                        for tz in 0..tile.0 {
                            for ty in 0..tile.1 {
                                for tx in 0..tile.2 {
                                    let sz =
                                        (z0 + bz * v0 + tz) as isize - (k_shape.0 - 1) as isize;
                                    let sy =
                                        (y0 + by * v1 + ty) as isize - (k_shape.1 - 1) as isize;
                                    let sx =
                                        (x0 + bx * v2 + tx) as isize - (k_shape.2 - 1) as isize;

                                    if sz >= 0
                                        && (sz as usize) < in_shape.0
                                        && sy >= 0
                                        && (sy as usize) < in_shape.1
                                        && sx >= 0
                                        && (sx as usize) < in_shape.2
                                    {
                                        tile_in[(tz * tile.1 + ty) * tile.2 + tx] =
                                            vol[(sz as usize * in_shape.1 + sy as usize)
                                                * in_shape.2
                                                + sx as usize];
                                    }
                                }
                            }
                        }

                        let mut spec = rfft.forward(&tile_in).unwrap();
                        for (a, &b) in spec.iter_mut().zip(k_spec.iter()) {
                            *a *= b;
                        }
                        let tile_out = rfft.inverse_normalized(&spec).unwrap();

                        for lz in 0..v0 {
                            let oz = bz * v0 + lz;
                            if oz >= o0 {
                                continue;
                            }
                            for ly in 0..v1 {
                                let oy = by * v1 + ly;
                                if oy >= o1 {
                                    continue;
                                }
                                for lx in 0..v2 {
                                    let ox = bx * v2 + lx;
                                    if ox >= o2 {
                                        continue;
                                    }
                                    let tz = lz + (k_shape.0 - 1);
                                    let ty = ly + (k_shape.1 - 1);
                                    let tx = lx + (k_shape.2 - 1);
                                    out[(oz * o1 + oy) * o2 + ox] =
                                        tile_out[(tz * tile.1 + ty) * tile.2 + tx];
                                }
                            }
                        }
                    }
                }
            }

            // Direct spatial 3D convolution oracle.
            let (f0, f1, f2) = (
                in_shape.0 + k_shape.0 - 1,
                in_shape.1 + k_shape.1 - 1,
                in_shape.2 + k_shape.2 - 1,
            );
            let mut full = vec![0.0_f64; f0 * f1 * f2];
            for z in 0..in_shape.0 {
                for y in 0..in_shape.1 {
                    for x in 0..in_shape.2 {
                        let vv = vol[(z * in_shape.1 + y) * in_shape.2 + x];
                        for kz in 0..k_shape.0 {
                            for ky in 0..k_shape.1 {
                                for kx in 0..k_shape.2 {
                                    full[((z + kz) * f1 + (y + ky)) * f2 + (x + kx)] +=
                                        vv * ker[(kz * k_shape.1 + ky) * k_shape.2 + kx];
                                }
                            }
                        }
                    }
                }
            }

            let mut max_err = 0.0_f64;
            for oz in 0..o0 {
                for oy in 0..o1 {
                    for ox in 0..o2 {
                        let want = full[((z0 + oz) * f1 + (y0 + oy)) * f2 + (x0 + ox)];
                        let got = out[(oz * o1 + oy) * o2 + ox];
                        max_err = max_err.max((got - want).abs());
                    }
                }
            }

            assert!(max_err < 1e-13, "3D OLS {mode:?} max_err={max_err:.3e}");
        }
    }
}
