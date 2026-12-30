//! Apple Silicon Metal GPU 3D tiled overlap-save spectral convolver (`MetalConvolver3D<S>`)
//! for FP32 (`f32`) and ~48-bit double-single (`f64`).
//!
//! Tiles arbitrary-sized 3D volumes (and batches of 3D volumes) into SRAM-friendly power-of-two
//! 3D blocks on GPU, executes batched 3D RFFT (`MetalRfftPlan3D<S>`), multiplies every tile's 3D
//! spectrum by the pre-transformed 3D kernel spectrum, runs batched normalized 3D IRFFT, and
//! scatters the exact linear overlap-save interior into the output volume — all inside a single
//! `MTLCommandBuffer` (or pre-encoded hardware `MTLIndirectCommandBuffer`) with zero atomics and
//! zero warm-loop heap allocations.

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use furrier_core::FftError;

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph, PreparedMetalGraph};
use crate::msl::{CmulBroadcastParams, Conv3dOlsParams, MetalFftKernels};
use crate::plan1d::{
    OwnedIcbKey, ParamBox, PassBufferBinding, PassRecorder, PlanIcbCache, SUB_BUFFER_ALIGN,
    checked_align_up, to_u32,
};
use crate::plan3d::MetalRfftPlan3D;
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

/// Output cropping mode for [`MetalConvolver3D`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MetalConvolve3DMode {
    /// Full linear 3D convolution of shape `(in_d0 + k_d0 - 1, in_d1 + k_d1 - 1, in_d2 + k_d2 - 1)`.
    #[default]
    Full,
    /// Center-cropped 3D convolution matching input shape `(in_d0, in_d1, in_d2)`.
    Same,
    /// Interior 3D convolution without zero-padded borders
    /// `(in_d0 - k_d0 + 1, in_d1 - k_d1 + 1, in_d2 - k_d2 + 1)`.
    Valid,
}

/// Reusable Apple Silicon Metal GPU 3D tiled overlap-save spectral convolver.
///
/// Generic over [`MetalScalar`] (`f32` native FP32 or `f64` ~48-bit double-single).
/// Pre-transforms the zero-padded 3D kernel onto GPU Unified Memory once, then processes single
/// or batched 3D volumes inside a single `MTLCommandBuffer` (or pre-encoded hardware
/// `MTLIndirectCommandBuffer` via [`Self::prepare_shared`] and [`Self::convolve_batch`]) with
/// zero warm-loop Rust heap allocations.
pub struct MetalConvolver3D<S: MetalScalar> {
    /// Declared FIRST so cached hardware ICBs drop before heap-pinned GPU buffers.
    icb_cache: PlanIcbCache,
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
    mode: MetalConvolve3DMode,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    rfft3d: MetalRfftPlan3D<S>,
    kernel_spec: Box<SharedMetalBuffer>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalConvolver3D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalConvolver3D")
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

type Shape3D = (usize, usize, usize);

#[inline]
fn compute_3d_output_geometry(
    input_shape: Shape3D,
    kernel_shape: Shape3D,
    mode: MetalConvolve3DMode,
) -> Result<(Shape3D, Shape3D), MetalFftError> {
    let (in_d0, in_d1, in_d2) = input_shape;
    let (k_d0, k_d1, k_d2) = kernel_shape;

    match mode {
        MetalConvolve3DMode::Full => {
            let od0 = in_d0.checked_add(k_d0 - 1).ok_or(FftError::SizeOverflow)?;
            let od1 = in_d1.checked_add(k_d1 - 1).ok_or(FftError::SizeOverflow)?;
            let od2 = in_d2.checked_add(k_d2 - 1).ok_or(FftError::SizeOverflow)?;

            Ok(((od0, od1, od2), (0, 0, 0)))
        }
        MetalConvolve3DMode::Same => Ok((
            (in_d0, in_d1, in_d2),
            ((k_d0 - 1) / 2, (k_d1 - 1) / 2, (k_d2 - 1) / 2),
        )),
        MetalConvolve3DMode::Valid => {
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
fn choose_ols_tile_dim_3d<S: MetalScalar>(out_dim: usize, full_dim: usize, k_dim: usize) -> usize {
    if full_dim < 32 {
        return full_dim.next_power_of_two().max(8);
    }

    let min_legal = k_dim.saturating_add(1).next_power_of_two().max(32);
    let max_tile = (if S::IS_DS { 128 } else { 256 }).max(min_legal);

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

impl<S: MetalScalar> MetalConvolver3D<S> {
    /// Construct a 3D tiled overlap-save GPU convolver for row-major `(in_d0, in_d1, in_d2)`
    /// volumes and a row-major `(k_d0, k_d1, k_d2)` real kernel under `mode`, automatically
    /// selecting SRAM-friendly power-of-two tile dimensions minimizing total GPU tile work.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if any dimension is zero, `kernel.len() != k_d0 * k_d1 *
    /// k_d2`, `mode == Valid` with a volume smaller than the kernel, or dimensions overflow;
    /// [`MetalFftError::ExceedsGpuLimit`] if dimensions exceed `u32::MAX`; or
    /// [`MetalFftError::Metal`] if Metal GPU setup fails.
    pub fn new(
        input_shape: (usize, usize, usize),
        kernel: &[S],
        kernel_shape: (usize, usize, usize),
        mode: MetalConvolve3DMode,
    ) -> Result<Self, MetalFftError> {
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

        let tile_d0 = choose_ols_tile_dim_3d::<S>(out_d0, full_d0, k_d0);
        let tile_d1 = choose_ols_tile_dim_3d::<S>(out_d1, full_d1, k_d1);
        let tile_d2 = choose_ols_tile_dim_3d::<S>(out_d2, full_d2, k_d2);

        Self::with_tile_shape(
            input_shape,
            kernel,
            kernel_shape,
            mode,
            (tile_d0, tile_d1, tile_d2),
        )
    }

    /// Construct a 3D tiled overlap-save GPU convolver with explicit tile FFT shape
    /// `(tile_d0, tile_d1, tile_d2)` (must satisfy `tile_di >= k_di` for each axis).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on zero/mismatched dimensions, `tile_di < k_di`, or `Valid`
    /// mode with volume smaller than kernel; [`MetalFftError::ExceedsGpuLimit`] if dimensions
    /// exceed `u32::MAX`; or [`MetalFftError::Metal`] if Metal GPU setup fails.
    pub fn with_tile_shape(
        input_shape: (usize, usize, usize),
        kernel: &[S],
        kernel_shape: (usize, usize, usize),
        mode: MetalConvolve3DMode,
        tile_shape: (usize, usize, usize),
    ) -> Result<Self, MetalFftError> {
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

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_core(kernels)?;
        let _ = S::ensure_extra(kernels)?;
        let rfft3d = MetalRfftPlan3D::<S>::new(tile_d0, tile_d1, tile_d2)?;

        let (_, _, spec_d2) = rfft3d.spectrum_shape();
        let tile_real_elems = tile_d0
            .checked_mul(tile_d1)
            .and_then(|v| v.checked_mul(tile_d2))
            .ok_or(FftError::SizeOverflow)?;
        let tile_spec_elems = tile_d0
            .checked_mul(tile_d1)
            .and_then(|v| v.checked_mul(spec_d2))
            .ok_or(FftError::SizeOverflow)?;

        let real_bytes = tile_real_elems
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes = tile_spec_elems
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let rfft_sb = rfft3d.checked_scratch_bytes(1)?;

        let mut padded_k = vec![S::ZERO; tile_real_elems];
        let tile_plane = tile_d1 * tile_d2;
        let k_plane = k_d1 * k_d2;

        for z in 0..k_d0 {
            for y in 0..k_d1 {
                let dst_off = z * tile_plane + y * tile_d2;
                let src_off = z * k_plane + y * k_d2;
                padded_k[dst_off..dst_off + k_d2].copy_from_slice(&kernel[src_off..src_off + k_d2]);
            }
        }

        let mut k_real_buf = ctx.alloc_shared_bytes(real_bytes.max(1))?;
        let mut kernel_spec = Box::new(ctx.alloc_shared_bytes(spec_bytes.max(1))?);
        let mut k_scratch = if rfft_sb > 0 {
            Some(ctx.alloc_shared_bytes(rfft_sb.max(1))?)
        } else {
            None
        };

        S::upload_real(&padded_k, &mut k_real_buf);
        rfft3d.forward_shared(&mut k_real_buf, &mut kernel_spec, k_scratch.as_mut(), 1)?;

        Ok(Self {
            icb_cache: PlanIcbCache::new(),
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
            ctx,
            kernels,
            rfft3d,
            kernel_spec,
            _scalar: PhantomData,
        })
    }

    /// Returns `true` when this 3D convolver replays via a hardware Metal Indirect Command Buffer.
    #[must_use]
    #[inline]
    pub fn uses_indirect_command_buffer(&self) -> bool {
        self.icb_cache.uses_indirect_command_buffer(self.kernels)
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
    pub const fn mode(&self) -> MetalConvolve3DMode {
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

        let tiles_per_vol = self
            .tiles_0
            .checked_mul(self.tiles_1)
            .and_then(|v| v.checked_mul(self.tiles_2))
            .ok_or(FftError::SizeOverflow)?;
        let total_tiles = batch
            .checked_mul(tiles_per_vol)
            .ok_or(FftError::SizeOverflow)?;

        let (_, _, spec_d2) = self.rfft3d.spectrum_shape();
        let tiles_real_raw = total_tiles
            .checked_mul(self.tile_d0)
            .and_then(|v| v.checked_mul(self.tile_d1))
            .and_then(|v| v.checked_mul(self.tile_d2))
            .and_then(|v| v.checked_mul(S::REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let tiles_real_bytes =
            checked_align_up(tiles_real_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let tiles_spec_raw = total_tiles
            .checked_mul(self.tile_d0)
            .and_then(|v| v.checked_mul(self.tile_d1))
            .and_then(|v| v.checked_mul(spec_d2))
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let tiles_spec_bytes =
            checked_align_up(tiles_spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let off_spec = tiles_real_bytes;
        let off_rfft = off_spec
            .checked_add(tiles_spec_bytes)
            .ok_or(FftError::SizeOverflow)?;
        let rfft_sb = self.rfft3d.checked_scratch_bytes(total_tiles)?;
        let total_bytes = off_rfft
            .checked_add(rfft_sb)
            .ok_or(FftError::SizeOverflow)?;

        Ok((off_spec, off_rfft, total_bytes))
    }

    /// Required scratch buffer size in bytes for [`Self::encode_convolve_shared`],
    /// [`Self::prepare_shared`], and [`Self::convolve_shared`] on `batch` 3D volumes.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.scratch_layout(batch).map_or(usize::MAX, |(_, _, t)| t)
    }

    fn encode_3d_ols_passes<'b>(
        &'b self,
        in_buf: GraphBuffer<'b>,
        out_buf: GraphBuffer<'b>,
        scratch_buf: GraphBuffer<'b>,
        batch: usize,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        let out_elems = self
            .out_d0
            .checked_mul(self.out_d1)
            .and_then(|v| v.checked_mul(self.out_d2))
            .ok_or(FftError::SizeOverflow)?;
        let total_out = batch.checked_mul(out_elems).ok_or(FftError::SizeOverflow)?;

        let tiles_per_vol = self
            .tiles_0
            .checked_mul(self.tiles_1)
            .and_then(|v| v.checked_mul(self.tiles_2))
            .ok_or(FftError::SizeOverflow)?;
        let total_tiles = batch
            .checked_mul(tiles_per_vol)
            .ok_or(FftError::SizeOverflow)?;

        let tile_real_elems = self
            .tile_d0
            .checked_mul(self.tile_d1)
            .and_then(|v| v.checked_mul(self.tile_d2))
            .ok_or(FftError::SizeOverflow)?;
        let total_tile_real = total_tiles
            .checked_mul(tile_real_elems)
            .ok_or(FftError::SizeOverflow)?;

        let (_, _, spec_d2) = self.rfft3d.spectrum_shape();
        let tile_spec_elems = self
            .tile_d0
            .checked_mul(self.tile_d1)
            .and_then(|v| v.checked_mul(spec_d2))
            .ok_or(FftError::SizeOverflow)?;
        let total_tile_spec = total_tiles
            .checked_mul(tile_spec_elems)
            .ok_or(FftError::SizeOverflow)?;

        let _ = to_u32(total_tile_real)?;
        let total_spec_u32 = to_u32(total_tile_spec)?;
        let tile_spec_u32 = to_u32(tile_spec_elems)?;
        let _ = to_u32(total_out)?;

        let (off_spec, off_rfft, need_scratch) = self.scratch_layout(batch)?;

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

        let rfft_inner_buf = (need_scratch > off_rfft).then_some(scratch_buf);
        let inv_scale = S::scale_from_f64(1.0 / (tile_real_elems as f64));
        let kernel_spec_ref: &'b SharedMetalBuffer = &self.kernel_spec;

        // 1. Gather overlapping zero-padded `(tile_d0 x tile_d1 x tile_d2)` tiles from `input`.
        rec.push_1d(
            S::pipe_conv3d_ols_gather(self.kernels),
            &[
                PassBufferBinding::new(0, in_buf),
                PassBufferBinding::with_offset(1, scratch_buf, 0),
            ],
            2,
            ParamBox::Conv3dOls(ols_params),
            total_tile_real,
        );

        // 2. Batched 3D forward RFFT over all `total_tiles` tiles.
        self.rfft3d.encode_forward_at(
            (scratch_buf, 0),
            (scratch_buf, off_spec),
            (rfft_inner_buf, off_rfft),
            total_tiles,
            rec,
        )?;

        // 3. Broadcast multiply every tile's 3D spectrum by pre-transformed kernel spectrum.
        rec.push_1d(
            S::pipe_cmul_broadcast(self.kernels),
            &[
                PassBufferBinding::with_offset(0, scratch_buf, off_spec),
                PassBufferBinding::new(1, kernel_spec_ref),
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

        // 4. Batched normalized 3D inverse RFFT back to spatial tiles.
        self.rfft3d.encode_inverse_at(
            (scratch_buf, off_spec),
            (scratch_buf, 0),
            (rfft_inner_buf, off_rfft),
            total_tiles,
            inv_scale,
            rec,
        )?;

        // 5. Race-free overlap-save scatter of valid 3D interiors into `output`.
        rec.push_1d(
            S::pipe_conv3d_ols_scatter(self.kernels),
            &[
                PassBufferBinding::with_offset(0, scratch_buf, 0),
                PassBufferBinding::new(1, out_buf),
            ],
            2,
            ParamBox::Conv3dOls(ols_params),
            total_out,
        );

        Ok(())
    }

    fn validate_io_buffers(
        &self,
        in_buf: GraphBuffer<'_>,
        out_buf: GraphBuffer<'_>,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        if in_buf.same_backing(out_buf) {
            return Err(MetalError::InvalidArgument {
                message: "MetalConvolver3D input and output buffers must be distinct".into(),
            }
            .into());
        }

        let in_elems = self.in_d0 * self.in_d1 * self.in_d2;
        let out_elems = self.out_d0 * self.out_d1 * self.out_d2;
        let need_in = batch
            .checked_mul(in_elems)
            .and_then(|v| v.checked_mul(S::REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_out = batch
            .checked_mul(out_elems)
            .and_then(|v| v.checked_mul(S::REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if in_buf.logical_bytes() < need_in {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalConvolver3D input".into(),
            }
            .into());
        }

        if out_buf.logical_bytes() < need_out {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalConvolver3D output".into(),
            }
            .into());
        }

        Ok(())
    }

    /// Record a batched 3D tiled overlap-save spectral convolution (`input`: `batch * in_d0 *
    /// in_d1 * in_d2` reals -> `output`: `batch * out_d0 * out_d1 * out_d2` reals) into `graph`
    /// for single-command-buffer execution or hardware ICB preparation.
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
        self.validate_io_buffers(in_buf, out_buf, batch)?;

        let (_, _, need_scratch) = self.scratch_layout(batch)?;
        let Some(scratch_buf) = graph.resolve_scratch(
            scratch.into(),
            need_scratch,
            &[in_buf, out_buf],
            "MetalConvolver3D",
        )?
        else {
            return Err(MetalError::InvalidArgument {
                message: "MetalConvolver3D requires a scratch SharedMetalBuffer".into(),
            }
            .into());
        };

        self.encode_3d_ols_passes(in_buf, out_buf, scratch_buf, batch, graph.recorder_mut())
    }

    /// Pre-encode this batched 3D tiled overlap-save convolution over caller-owned
    /// [`SharedMetalBuffer`]s into a lifetime-checked [`PreparedMetalGraph`] backed by a hardware
    /// `MTLIndirectCommandBuffer` for zero-allocation repeated replay.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// batch dimensions exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers alias, are too
    /// small, or Metal ICB encoding fails.
    pub fn prepare_shared<'b>(
        &'b self,
        input: &'b SharedMetalBuffer,
        output: &'b SharedMetalBuffer,
        scratch: &'b SharedMetalBuffer,
        batch: usize,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        let mut rec = PassRecorder::new();

        if batch > 0 {
            let in_buf = GraphBuffer::External(input);
            let out_buf = GraphBuffer::External(output);
            let scratch_buf = GraphBuffer::External(scratch);

            self.validate_io_buffers(in_buf, out_buf, batch)?;

            if scratch_buf.same_backing(in_buf) || scratch_buf.same_backing(out_buf) {
                return Err(MetalError::InvalidArgument {
                    message: "MetalConvolver3D scratch must not alias input or output".into(),
                }
                .into());
            }

            let (_, _, need_scratch) = self.scratch_layout(batch)?;

            if scratch.logical_bytes() < need_scratch {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalConvolver3D scratch".into(),
                }
                .into());
            }

            self.encode_3d_ols_passes(in_buf, out_buf, scratch_buf, batch, &mut rec)?;
        }

        let passes = rec.prepare_with_arena(self.ctx, None)?;
        Ok(PreparedMetalGraph::from_passes(passes))
    }

    /// Execute batched 3D tiled overlap-save convolution directly on Unified-Memory
    /// [`SharedMetalBuffer`]s inside a single `MTLCommandBuffer` with zero Rust heap allocations.
    ///
    /// # Errors
    ///
    /// See [`Self::prepare_shared`].
    pub fn convolve_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let in_buf = GraphBuffer::External(input);
        let out_ref: &SharedMetalBuffer = &*output;
        let out_buf = GraphBuffer::External(out_ref);
        let scratch_ref: &SharedMetalBuffer = &*scratch;
        let scratch_buf = GraphBuffer::External(scratch_ref);

        self.validate_io_buffers(in_buf, out_buf, batch)?;

        if scratch_buf.same_backing(in_buf) || scratch_buf.same_backing(out_buf) {
            return Err(MetalError::InvalidArgument {
                message: "MetalConvolver3D scratch must not alias input or output".into(),
            }
            .into());
        }

        let (_, _, need_scratch) = self.scratch_layout(batch)?;

        if scratch_ref.logical_bytes() < need_scratch {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalConvolver3D scratch".into(),
            }
            .into());
        }

        let mut rec = PassRecorder::new();
        self.encode_3d_ols_passes(in_buf, out_buf, scratch_buf, batch, &mut rec)?;

        // SAFETY: `input`, `output`, and `scratch` are disjoint, exclusively borrowed, and
        // verified large enough for the duration of GPU execution.
        unsafe { rec.execute(self.ctx)? };
        Ok(())
    }

    /// Execute batched 3D convolution (`volumes.len() == batch * in_d0 * in_d1 * in_d2`,
    /// `outputs.len() == batch * out_d0 * out_d1 * out_d2`) reusing pooled buffers in `workspace`
    /// with zero warm-loop Rust heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on slice length mismatches or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU allocation or execution fails.
    pub fn convolve_batch_with(
        &self,
        volumes: &[S],
        outputs: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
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

        let in_bytes = volumes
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
        let Some(scratch) = scratch_opt else {
            return Err(MetalError::InvalidArgument {
                message: "MetalConvolver3D workspace failed to allocate scratch".into(),
            }
            .into());
        };

        S::upload_real(volumes, in_buf);
        self.convolve_shared(in_buf, out_buf, scratch, batch)?;
        S::download_real(out_buf, outputs);

        Ok(())
    }

    /// Execute batched 3D convolution replaying a plan-cached hardware `MTLIndirectCommandBuffer`
    /// backed by heap-pinned Unified-Memory buffers for zero steady-state heap or GPU allocations.
    ///
    /// # Errors
    ///
    /// See [`Self::convolve_batch_with`].
    pub fn convolve_batch(&self, volumes: &[S], outputs: &mut [S]) -> Result<(), MetalFftError> {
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

        let in_bytes = volumes
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = outputs
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let (_, _, sb) = self.scratch_layout(batch)?;

        let key = OwnedIcbKey {
            op_tag: 0x3D00,
            batch,
            flags: 0,
        };

        let mut io_state = (volumes, outputs);

        // SAFETY: `self.icb_cache` is declared FIRST in `MetalConvolver3D`, `self.kernel_spec` is
        // heap-pinned in `Box<SharedMetalBuffer>`, and every constant buffer inside `self.rfft3d`
        // is heap-pinned in `Box<SharedMetalBuffer>`.
        unsafe {
            self.icb_cache.execute_owned(
                self.ctx,
                key,
                [in_bytes, out_bytes, sb],
                &mut io_state,
                |bufs, rec| {
                    let Some(in_b) = bufs[0] else {
                        return Err(MetalError::InvalidArgument {
                            message: "missing ICB input buffer".into(),
                        }
                        .into());
                    };
                    let Some(out_b) = bufs[1] else {
                        return Err(MetalError::InvalidArgument {
                            message: "missing ICB output buffer".into(),
                        }
                        .into());
                    };
                    let Some(scr_b) = bufs[2] else {
                        return Err(MetalError::InvalidArgument {
                            message: "missing ICB scratch buffer".into(),
                        }
                        .into());
                    };

                    self.encode_3d_ols_passes(
                        GraphBuffer::External(in_b),
                        GraphBuffer::External(out_b),
                        GraphBuffer::External(scr_b),
                        batch,
                        rec,
                    )
                },
                |state, bufs| {
                    if let Some(in_b) = bufs[0].as_deref_mut() {
                        S::upload_real(state.0, in_b);
                    }
                },
                |state, bufs| {
                    if let Some(out_b) = bufs[1].as_deref() {
                        S::download_real(out_b, state.1);
                    }
                },
            )
        }
    }

    /// Execute a single 3D tiled overlap-save convolution returning a row-major `Vec` of shape
    /// [`Self::output_shape`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `volume.len() != in_d0 * in_d1 * in_d2`, or
    /// [`MetalFftError::Metal`] if GPU allocation or execution fails.
    pub fn convolve(&self, volume: &[S]) -> Result<Vec<S>, MetalFftError> {
        let in_elems = self.in_d0 * self.in_d1 * self.in_d2;

        if volume.len() != in_elems {
            return Err(FftError::LengthMismatch {
                expected: in_elems,
                actual: volume.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; self.out_d0 * self.out_d1 * self.out_d2];
        self.convolve_batch(volume, &mut out)?;
        Ok(out)
    }
}
