//! Apple Silicon Metal GPU 1D Non-Uniform FFT plan (Types 1 & 2) with 100% GPU-resident
//! coordinate folding, bin histogram, prefix-sum offsets, scatter bucketing, and batched
//! multi-channel execution sharing coordinates and ES weights across `B` channels.

use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::Complex;
use cauldrun_metal::{MetalContext, MetalError, MtlSize, SharedMetalBuffer};
use furrier_core::{Direction, FftError, Normalization, NufftOptions};

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph};
use crate::msl::{MetalFftKernels, NufftScanParams, ZeroFillParams};
use crate::plan1d::{
    MetalFftPlan, ParamBox, PassBufferBinding, PassRecorder, SUB_BUFFER_ALIGN, checked_align_up,
    to_u32,
};
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

use super::common::{
    BASE_BIN_1D, EsFourierQuad, build_deconv_table, choose_bin_grid, choose_es_params,
    choose_grid_len, make_nufft_params, make_nufft_params_batched, validate_finite,
    validate_options,
};

const SCAN_BLOCK_ELEMS: usize = 1024;
const SCAN_TG_SIZE: usize = 256;

/// Sub-buffer byte offsets inside a single arena for zero-allocation GPU-resident Type-1 NUFFT.
struct Type1ArenaLayout {
    u_folded_off: usize,
    point_bins_off: usize,
    point_local_pos_off: usize,
    bin_counts_off: usize,
    bin_offsets_off: usize,
    block_sums_off: usize,
    block_offsets_off: usize,
    u0_sorted_off: usize,
    perm_off: usize,
    fine_grid_off: usize,
    fft_scratch_off: usize,
    fft_scratch_bytes: usize,
    total_bytes: usize,
}

/// Sub-buffer byte offsets inside a single arena for zero-allocation GPU-resident Type-2 NUFFT.
struct Type2ArenaLayout {
    u_folded_off: usize,
    fine_grid_off: usize,
    fft_scratch_off: usize,
    fft_scratch_bytes: usize,
    total_bytes: usize,
}

#[inline]
fn align_next(cursor: &mut usize, bytes: usize) -> Result<usize, MetalFftError> {
    let off = *cursor;
    let span = checked_align_up(bytes.max(1), SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
    *cursor = cursor.checked_add(span).ok_or(FftError::SizeOverflow)?;
    Ok(off)
}

/// Apple Silicon Metal GPU 1D Non-Uniform FFT plan (Types 1 & 2) for FP32 (`f32`) and
/// ~48-bit double-single (`f64`).
///
/// Matches [`furrier_core::NufftPlan1D`] sign conventions (`Direction::Forward` uses `-i`,
/// `Direction::Inverse` uses `+i`) and centered integer mode ordering
/// `k ∈ [-(N / 2), (N - 1) / 2]`.
///
/// Coordinate folding, bin histogramming, exclusive prefix-sum offset scanning, and scatter
/// bucketing execute 100% on GPU with zero CPU sort/fold round-trips, and batched multi-channel
/// transforms share coordinate folding, bucket tables, and ES weights across all `B` channels.
///
/// ```rust
/// use furrier_core::{Complex64, Direction, NufftOptions};
/// use furrier_metal::{MetalContext, MetalNufftPlan1D};
///
/// if MetalContext::global().is_some() {
///     let plan = MetalNufftPlan1D::<f64>::new(32, NufftOptions::new(1e-10)).unwrap();
///     let x = [0.2_f64, 1.3, 4.1];
///     let c = [Complex64::new(1.0, 0.0); 3];
///     let modes = plan.type1(&x, &c, Direction::Forward).unwrap();
///     assert_eq!(modes.len(), 32);
/// }
/// ```
pub struct MetalNufftPlan1D<S: MetalScalar> {
    num_modes: usize,
    pub(super) grid_len: usize,
    kernel_width: usize,
    beta: f64,
    tol: f64,
    oversample: f64,
    bin_size: usize,
    num_bins: usize,
    pub(super) ctx: &'static MetalContext,
    pub(super) kernels: &'static MetalFftKernels,
    deconv0: SharedMetalBuffer,
    fft: MetalFftPlan<S>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalNufftPlan1D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalNufftPlan1D")
            .field("scalar", &S::LABEL)
            .field("num_modes", &self.num_modes)
            .field("grid_len", &self.grid_len)
            .field("kernel_width", &self.kernel_width)
            .field("tol", &self.tol)
            .finish()
    }
}

impl<S: MetalScalar> MetalNufftPlan1D<S> {
    /// Construct a reusable 1D GPU NUFFT plan for `num_modes >= 1` centered Fourier modes.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `num_modes == 0`, `options` is invalid, or dimensions
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if the fine grid exceeds `u32::MAX`, or
    /// [`MetalFftError::Metal`] if the Metal device, shaders, or buffers fail to initialize.
    pub fn new(num_modes: usize, options: NufftOptions) -> Result<Self, MetalFftError> {
        if num_modes == 0 {
            return Err(FftError::ZeroLength.into());
        }

        validate_options(options)?;
        let _ = to_u32(num_modes)?;

        let (kernel_width, beta) = choose_es_params(options.tol, options.oversample);
        let grid_len = choose_grid_len(num_modes, kernel_width, options.oversample)?;
        let (bin_size, num_bins) = choose_bin_grid(grid_len, kernel_width, BASE_BIN_1D);

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_core(kernels)?;
        let _ = S::ensure_extra(kernels)?;
        let fft = MetalFftPlan::<S>::new(grid_len)?;
        let quad = EsFourierQuad::new(beta);
        let deconv0 = build_deconv_table::<S>(ctx, num_modes, grid_len, kernel_width, &quad)?;

        Ok(Self {
            num_modes,
            grid_len,
            kernel_width,
            beta,
            tol: options.tol,
            oversample: options.oversample,
            bin_size,
            num_bins,
            ctx,
            kernels,
            deconv0,
            fft,
            _scalar: PhantomData,
        })
    }

    /// Number of centered integer Fourier modes `N`.
    #[must_use]
    #[inline]
    pub fn num_modes(&self) -> usize {
        self.num_modes
    }

    /// Oversampled 7-smooth fine FFT grid length `nf`.
    #[must_use]
    #[inline]
    pub fn grid_len(&self) -> usize {
        self.grid_len
    }

    /// ES spreading kernel support width `w` (in fine-grid cells).
    #[must_use]
    #[inline]
    pub fn kernel_width(&self) -> usize {
        self.kernel_width
    }

    /// Target relative error tolerance.
    #[must_use]
    #[inline]
    pub fn tol(&self) -> f64 {
        self.tol
    }

    /// Fine-grid oversampling ratio `σ_os`.
    #[must_use]
    #[inline]
    pub fn oversample(&self) -> f64 {
        self.oversample
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    #[inline]
    fn channel_tile_width() -> usize {
        if S::IS_DS { 4 } else { 8 }
    }

    fn type1_arena_layout(
        &self,
        num_points: usize,
        batch: usize,
    ) -> Result<Type1ArenaLayout, MetalFftError> {
        let mut cursor = 0usize;
        let real_pts_bytes = num_points
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let u32_pts_bytes = num_points
            .checked_mul(size_of::<u32>())
            .ok_or(FftError::SizeOverflow)?;
        let bin_counts_bytes = self
            .num_bins
            .checked_mul(size_of::<u32>())
            .ok_or(FftError::SizeOverflow)?;
        let bin_offsets_bytes = self
            .num_bins
            .checked_add(1)
            .and_then(|v| v.checked_mul(size_of::<u32>()))
            .ok_or(FftError::SizeOverflow)?;
        let num_scan_blocks = self.num_bins.div_ceil(SCAN_BLOCK_ELEMS);

        let u_folded_off = align_next(&mut cursor, real_pts_bytes)?;
        let point_bins_off = align_next(&mut cursor, u32_pts_bytes)?;
        let point_local_pos_off = align_next(&mut cursor, u32_pts_bytes)?;
        let bin_counts_off = align_next(&mut cursor, bin_counts_bytes)?;
        let bin_offsets_off = align_next(&mut cursor, bin_offsets_bytes)?;

        let (block_sums_off, block_offsets_off) = if num_scan_blocks > 1 {
            let sums_bytes = num_scan_blocks
                .checked_mul(size_of::<u32>())
                .ok_or(FftError::SizeOverflow)?;
            let offs_bytes = (num_scan_blocks + 1)
                .checked_mul(size_of::<u32>())
                .ok_or(FftError::SizeOverflow)?;
            (
                align_next(&mut cursor, sums_bytes)?,
                align_next(&mut cursor, offs_bytes)?,
            )
        } else {
            (bin_offsets_off, bin_offsets_off)
        };

        let u0_sorted_off = align_next(&mut cursor, real_pts_bytes)?;
        let perm_off = align_next(&mut cursor, u32_pts_bytes)?;
        let fine_bytes = batch
            .checked_mul(self.grid_len)
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let fine_grid_off = align_next(&mut cursor, fine_bytes)?;
        let fft_scratch_bytes = self.fft.checked_scratch_bytes(batch)?;
        let fft_scratch_off = if fft_scratch_bytes > 0 {
            align_next(&mut cursor, fft_scratch_bytes)?
        } else {
            cursor
        };

        Ok(Type1ArenaLayout {
            u_folded_off,
            point_bins_off,
            point_local_pos_off,
            bin_counts_off,
            bin_offsets_off,
            block_sums_off,
            block_offsets_off,
            u0_sorted_off,
            perm_off,
            fine_grid_off,
            fft_scratch_off,
            fft_scratch_bytes,
            total_bytes: cursor,
        })
    }

    fn type2_arena_layout(
        &self,
        num_points: usize,
        batch: usize,
    ) -> Result<Type2ArenaLayout, MetalFftError> {
        let mut cursor = 0usize;
        let real_pts_bytes = num_points
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let fine_bytes = batch
            .checked_mul(self.grid_len)
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        let u_folded_off = align_next(&mut cursor, real_pts_bytes)?;
        let fine_grid_off = align_next(&mut cursor, fine_bytes)?;
        let fft_scratch_bytes = self.fft.checked_scratch_bytes(batch)?;
        let fft_scratch_off = if fft_scratch_bytes > 0 {
            align_next(&mut cursor, fft_scratch_bytes)?
        } else {
            cursor
        };

        Ok(Type2ArenaLayout {
            u_folded_off,
            fine_grid_off,
            fft_scratch_off,
            fft_scratch_bytes,
            total_bytes: cursor,
        })
    }

    /// Required scratch arena size in bytes for GPU-resident batched 1D Type-1 NUFFT.
    #[must_use]
    pub fn type1_scratch_bytes(&self, num_points: usize, batch: usize) -> usize {
        if num_points == 0 || batch == 0 {
            return 0;
        }

        self.type1_arena_layout(num_points, batch)
            .map_or(usize::MAX, |l| l.total_bytes)
    }

    /// Required scratch arena size in bytes for GPU-resident batched 1D Type-2 NUFFT.
    #[must_use]
    pub fn type2_scratch_bytes(&self, num_points: usize, batch: usize) -> usize {
        if num_points == 0 || batch == 0 {
            return 0;
        }

        self.type2_arena_layout(num_points, batch)
            .map_or(usize::MAX, |l| l.total_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_type1_into_recorder<'b>(
        &'b self,
        x_buf: GraphBuffer<'b>,
        strengths_buf: GraphBuffer<'b>,
        modes_out_buf: GraphBuffer<'b>,
        arena: GraphBuffer<'b>,
        layout: &Type1ArenaLayout,
        num_points: usize,
        batch: usize,
        direction: Direction,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let total_modes = batch
            .checked_mul(self.num_modes)
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_modes)?;

        if num_points == 0 {
            let real_count = total_modes.checked_mul(2).ok_or(FftError::SizeOverflow)?;
            rec.push_1d(
                S::pipe_zero_real(self.kernels),
                &[PassBufferBinding::new(0, modes_out_buf)],
                1,
                ParamBox::ZeroFill(ZeroFillParams {
                    count: to_u32(real_count)?,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                real_count,
            );
            return Ok(());
        }

        let params = make_nufft_params_batched::<S>(
            [self.num_modes, 1, 1],
            [self.grid_len, 1, 1],
            [self.num_bins, 1, 1],
            [self.bin_size, 1, 1],
            num_points,
            self.kernel_width,
            self.beta,
            batch,
        )?;

        let nb_u32 = to_u32(self.num_bins)?;
        let num_scan_blocks = self.num_bins.div_ceil(SCAN_BLOCK_ELEMS);
        let num_scan_blocks_u32 = to_u32(num_scan_blocks)?;

        // 1. Zero bin histogram counts on GPU.
        rec.push_1d(
            S::pipe_nufft_zero_u32(self.kernels),
            &[PassBufferBinding::with_offset(
                0,
                arena,
                layout.bin_counts_off,
            )],
            1,
            ParamBox::ZeroFill(ZeroFillParams {
                count: nb_u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            }),
            self.num_bins,
        );

        // 2. Fold raw coordinates x -> u in [0, nf0), compute bin & per-bin local slot.
        rec.push_1d(
            S::pipe_nufft_fold_histogram_1d(self.kernels),
            &[
                PassBufferBinding::new(0, x_buf),
                PassBufferBinding::with_offset(1, arena, layout.u_folded_off),
                PassBufferBinding::with_offset(2, arena, layout.point_bins_off),
                PassBufferBinding::with_offset(3, arena, layout.point_local_pos_off),
                PassBufferBinding::with_offset(4, arena, layout.bin_counts_off),
            ],
            5,
            ParamBox::Nufft(params),
            num_points,
        );

        // 3. Exclusive prefix-sum scan over bin_counts -> bin_offsets[0..=num_bins].
        if num_scan_blocks == 1 {
            rec.push_threadgroups(
                S::pipe_nufft_scan_blocks(self.kernels),
                &[
                    PassBufferBinding::with_offset(0, arena, layout.bin_counts_off),
                    PassBufferBinding::with_offset(1, arena, layout.bin_offsets_off),
                    PassBufferBinding::with_offset(2, arena, layout.bin_offsets_off),
                ],
                3,
                ParamBox::NufftScan(NufftScanParams {
                    count: nb_u32,
                    num_blocks: 1,
                    write_total: 1,
                    _pad0: 0,
                }),
                None,
                MtlSize::new_1d(1),
                MtlSize::new_1d(SCAN_TG_SIZE),
            );
        } else {
            rec.push_threadgroups(
                S::pipe_nufft_scan_blocks(self.kernels),
                &[
                    PassBufferBinding::with_offset(0, arena, layout.bin_counts_off),
                    PassBufferBinding::with_offset(1, arena, layout.bin_offsets_off),
                    PassBufferBinding::with_offset(2, arena, layout.block_sums_off),
                ],
                3,
                ParamBox::NufftScan(NufftScanParams {
                    count: nb_u32,
                    num_blocks: num_scan_blocks_u32,
                    write_total: 0,
                    _pad0: 0,
                }),
                None,
                MtlSize::new_1d(num_scan_blocks),
                MtlSize::new_1d(SCAN_TG_SIZE),
            );

            rec.push_threadgroups(
                S::pipe_nufft_scan_blocks(self.kernels),
                &[
                    PassBufferBinding::with_offset(0, arena, layout.block_sums_off),
                    PassBufferBinding::with_offset(1, arena, layout.block_offsets_off),
                    PassBufferBinding::with_offset(2, arena, layout.block_offsets_off),
                ],
                3,
                ParamBox::NufftScan(NufftScanParams {
                    count: num_scan_blocks_u32,
                    num_blocks: 1,
                    write_total: 1,
                    _pad0: 0,
                }),
                None,
                MtlSize::new_1d(1),
                MtlSize::new_1d(SCAN_TG_SIZE),
            );

            rec.push_1d(
                S::pipe_nufft_scan_add_offsets(self.kernels),
                &[
                    PassBufferBinding::with_offset(0, arena, layout.bin_offsets_off),
                    PassBufferBinding::with_offset(1, arena, layout.block_offsets_off),
                ],
                2,
                ParamBox::NufftScan(NufftScanParams {
                    count: nb_u32,
                    num_blocks: num_scan_blocks_u32,
                    write_total: 1,
                    _pad0: 0,
                }),
                self.num_bins + 1,
            );
        }

        // 4. Scatter folded coordinates and permutation indices into CSR buckets (zero atomics).
        rec.push_1d(
            S::pipe_nufft_scatter_1d(self.kernels),
            &[
                PassBufferBinding::with_offset(0, arena, layout.u_folded_off),
                PassBufferBinding::with_offset(1, arena, layout.point_bins_off),
                PassBufferBinding::with_offset(2, arena, layout.point_local_pos_off),
                PassBufferBinding::with_offset(3, arena, layout.bin_offsets_off),
                PassBufferBinding::with_offset(4, arena, layout.u0_sorted_off),
                PassBufferBinding::with_offset(5, arena, layout.perm_off),
            ],
            6,
            ParamBox::Nufft(params),
            num_points,
        );

        // 5. Race-free voxel-centric ES spreading (sharing buckets & ES weights across B channels).
        if batch == 1 {
            rec.push_1d(
                S::pipe_nufft_spread_1d_indexed(self.kernels),
                &[
                    PassBufferBinding::with_offset(0, arena, layout.u0_sorted_off),
                    PassBufferBinding::new(1, strengths_buf),
                    PassBufferBinding::with_offset(2, arena, layout.perm_off),
                    PassBufferBinding::with_offset(3, arena, layout.bin_offsets_off),
                    PassBufferBinding::with_offset(4, arena, layout.fine_grid_off),
                ],
                5,
                ParamBox::Nufft(params),
                self.grid_len,
            );
        } else {
            let num_tiles = batch.div_ceil(Self::channel_tile_width());
            let spread_threads = num_tiles
                .checked_mul(self.grid_len)
                .ok_or(FftError::SizeOverflow)?;
            let _ = to_u32(spread_threads)?;

            rec.push_1d(
                S::pipe_nufft_spread_1d_batched(self.kernels),
                &[
                    PassBufferBinding::with_offset(0, arena, layout.u0_sorted_off),
                    PassBufferBinding::new(1, strengths_buf),
                    PassBufferBinding::with_offset(2, arena, layout.perm_off),
                    PassBufferBinding::with_offset(3, arena, layout.bin_offsets_off),
                    PassBufferBinding::with_offset(4, arena, layout.fine_grid_off),
                ],
                5,
                ParamBox::Nufft(params),
                spread_threads,
            );
        }

        // 6. Batched GPU FFT over all B oversampled fine grids.
        let inner_buf = (layout.fft_scratch_bytes > 0).then_some(arena);
        self.fft.encode_passes(
            arena,
            layout.fine_grid_off,
            inner_buf,
            layout.fft_scratch_off,
            batch,
            direction == Direction::Inverse,
            S::ONE_SCALE,
            rec,
        )?;

        // 7. Deconvolve & extract centered modes for all B channels.
        let deconv_pipe = if batch == 1 {
            S::pipe_nufft_deconv_extract_1d(self.kernels)
        } else {
            S::pipe_nufft_deconv_extract_1d_batched(self.kernels)
        };

        rec.push_1d(
            deconv_pipe,
            &[
                PassBufferBinding::with_offset(0, arena, layout.fine_grid_off),
                PassBufferBinding::new(1, modes_out_buf),
                PassBufferBinding::new(2, &self.deconv0),
            ],
            3,
            ParamBox::Nufft(params),
            total_modes,
        );

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_type2_into_recorder<'b>(
        &'b self,
        x_buf: GraphBuffer<'b>,
        modes_buf: GraphBuffer<'b>,
        out_buf: GraphBuffer<'b>,
        arena: GraphBuffer<'b>,
        layout: &Type2ArenaLayout,
        num_points: usize,
        batch: usize,
        direction: Direction,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 || num_points == 0 {
            return Ok(());
        }

        let total_fine = batch
            .checked_mul(self.grid_len)
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_fine)?;

        let params = make_nufft_params_batched::<S>(
            [self.num_modes, 1, 1],
            [self.grid_len, 1, 1],
            [self.num_bins, 1, 1],
            [self.bin_size, 1, 1],
            num_points,
            self.kernel_width,
            self.beta,
            batch,
        )?;

        // 1. Fold raw coordinates x -> u in [0, nf0) on GPU (shared across all B channels).
        rec.push_1d(
            S::pipe_nufft_fold_only_1d(self.kernels),
            &[
                PassBufferBinding::new(0, x_buf),
                PassBufferBinding::with_offset(1, arena, layout.u_folded_off),
            ],
            2,
            ParamBox::Nufft(params),
            num_points,
        );

        // 2. Deconvolve & zero-pad centered modes onto the oversampled fine grids.
        let pad_pipe = if batch == 1 {
            S::pipe_nufft_deconv_pad_1d(self.kernels)
        } else {
            S::pipe_nufft_deconv_pad_1d_batched(self.kernels)
        };

        rec.push_1d(
            pad_pipe,
            &[
                PassBufferBinding::new(0, modes_buf),
                PassBufferBinding::with_offset(1, arena, layout.fine_grid_off),
                PassBufferBinding::new(2, &self.deconv0),
            ],
            3,
            ParamBox::Nufft(params),
            total_fine,
        );

        // 3. Batched GPU FFT over all B oversampled fine grids.
        let inner_buf = (layout.fft_scratch_bytes > 0).then_some(arena);
        self.fft.encode_passes(
            arena,
            layout.fine_grid_off,
            inner_buf,
            layout.fft_scratch_off,
            batch,
            direction == Direction::Inverse,
            S::ONE_SCALE,
            rec,
        )?;

        // 4. Interpolate non-uniform target evaluations sharing folded coords & ES weights.
        if batch == 1 {
            rec.push_1d(
                S::pipe_nufft_interp_1d(self.kernels),
                &[
                    PassBufferBinding::with_offset(0, arena, layout.u_folded_off),
                    PassBufferBinding::with_offset(1, arena, layout.fine_grid_off),
                    PassBufferBinding::new(2, out_buf),
                ],
                3,
                ParamBox::Nufft(params),
                num_points,
            );
        } else {
            let num_tiles = batch.div_ceil(Self::channel_tile_width());
            let interp_threads = num_tiles
                .checked_mul(num_points)
                .ok_or(FftError::SizeOverflow)?;
            let _ = to_u32(interp_threads)?;

            rec.push_1d(
                S::pipe_nufft_interp_1d_batched(self.kernels),
                &[
                    PassBufferBinding::with_offset(0, arena, layout.u_folded_off),
                    PassBufferBinding::with_offset(1, arena, layout.fine_grid_off),
                    PassBufferBinding::new(2, out_buf),
                ],
                3,
                ParamBox::Nufft(params),
                interp_threads,
            );
        }

        Ok(())
    }

    fn validate_type1_buffers<'b>(
        &self,
        x_buf: GraphBuffer<'b>,
        strengths_buf: GraphBuffer<'b>,
        modes_out_buf: GraphBuffer<'b>,
        num_points: usize,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        let need_x = num_points
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_c = batch
            .checked_mul(num_points)
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_m = batch
            .checked_mul(self.num_modes)
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if x_buf.logical_bytes() < need_x
            || strengths_buf.logical_bytes() < need_c
            || modes_out_buf.logical_bytes() < need_m
        {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalNufftPlan1D Type-1 IO".into(),
            }
            .into());
        }

        Ok(())
    }

    fn validate_type2_buffers<'b>(
        &self,
        x_buf: GraphBuffer<'b>,
        modes_buf: GraphBuffer<'b>,
        out_buf: GraphBuffer<'b>,
        num_points: usize,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        let need_x = num_points
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_m = batch
            .checked_mul(self.num_modes)
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_out = batch
            .checked_mul(num_points)
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if x_buf.logical_bytes() < need_x
            || modes_buf.logical_bytes() < need_m
            || out_buf.logical_bytes() < need_out
        {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalNufftPlan1D Type-2 IO".into(),
            }
            .into());
        }

        Ok(())
    }

    /// Record a 100% GPU-resident 1D Type-1 NUFFT (single channel) into `graph`, executing
    /// on-device coordinate folding, bin histogram, prefix-sum scan, scatter bucketing, spreading,
    /// FFT, and deconvolution with zero host round-trips.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on overflow, [`MetalFftError::ExceedsGpuLimit`] if point
    /// counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers are undersized or invalid.
    pub fn encode_type1_shared<'b>(
        &'b self,
        x: impl Into<GraphBuffer<'b>>,
        strengths: impl Into<GraphBuffer<'b>>,
        modes_out: impl Into<GraphBuffer<'b>>,
        num_points: usize,
        direction: Direction,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.encode_type1_batched_shared(x, strengths, modes_out, num_points, 1, direction, graph)
    }

    /// Record a 100% GPU-resident batched multi-channel 1D Type-1 NUFFT into `graph`, sharing
    /// coordinate folding, CSR buckets, and ES kernel weights across all `batch` channels
    /// (`strengths` laid out channel-major `[batch][num_points]`, `modes_out` `[batch][num_modes]`).
    ///
    /// # Errors
    ///
    /// See [`Self::encode_type1_shared`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_type1_batched_shared<'b>(
        &'b self,
        x: impl Into<GraphBuffer<'b>>,
        strengths: impl Into<GraphBuffer<'b>>,
        modes_out: impl Into<GraphBuffer<'b>>,
        num_points: usize,
        batch: usize,
        direction: Direction,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let x_buf = x.into();
        let c_buf = strengths.into();
        let m_buf = modes_out.into();

        graph.validate_buffer(x_buf)?;
        graph.validate_buffer(c_buf)?;
        graph.validate_buffer(m_buf)?;
        self.validate_type1_buffers(x_buf, c_buf, m_buf, num_points, batch)?;

        if num_points == 0 {
            let layout = Type1ArenaLayout {
                u_folded_off: 0,
                point_bins_off: 0,
                point_local_pos_off: 0,
                bin_counts_off: 0,
                bin_offsets_off: 0,
                block_sums_off: 0,
                block_offsets_off: 0,
                u0_sorted_off: 0,
                perm_off: 0,
                fine_grid_off: 0,
                fft_scratch_off: 0,
                fft_scratch_bytes: 0,
                total_bytes: 0,
            };
            return self.encode_type1_into_recorder(
                x_buf,
                c_buf,
                m_buf,
                m_buf,
                &layout,
                0,
                batch,
                direction,
                graph.recorder_mut(),
            );
        }

        let layout = self.type1_arena_layout(num_points, batch)?;
        let scratch = graph.alloc_transient(layout.total_bytes)?;

        self.encode_type1_into_recorder(
            x_buf,
            c_buf,
            m_buf,
            GraphBuffer::Transient(scratch),
            &layout,
            num_points,
            batch,
            direction,
            graph.recorder_mut(),
        )
    }

    /// Record a 100% GPU-resident 1D Type-2 NUFFT (single channel) into `graph`, executing
    /// on-device coordinate folding, deconvolution, FFT, and interpolation with zero host
    /// round-trips.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_type1_shared`].
    pub fn encode_type2_shared<'b>(
        &'b self,
        x: impl Into<GraphBuffer<'b>>,
        modes: impl Into<GraphBuffer<'b>>,
        out: impl Into<GraphBuffer<'b>>,
        num_points: usize,
        direction: Direction,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.encode_type2_batched_shared(x, modes, out, num_points, 1, direction, graph)
    }

    /// Record a 100% GPU-resident batched multi-channel 1D Type-2 NUFFT into `graph`, sharing
    /// folded coordinates and ES kernel weights across all `batch` channels (`modes` laid out
    /// channel-major `[batch][num_modes]`, `out` `[batch][num_points]`).
    ///
    /// # Errors
    ///
    /// See [`Self::encode_type1_shared`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_type2_batched_shared<'b>(
        &'b self,
        x: impl Into<GraphBuffer<'b>>,
        modes: impl Into<GraphBuffer<'b>>,
        out: impl Into<GraphBuffer<'b>>,
        num_points: usize,
        batch: usize,
        direction: Direction,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 || num_points == 0 {
            return Ok(());
        }

        let x_buf = x.into();
        let m_buf = modes.into();
        let o_buf = out.into();

        graph.validate_buffer(x_buf)?;
        graph.validate_buffer(m_buf)?;
        graph.validate_buffer(o_buf)?;
        self.validate_type2_buffers(x_buf, m_buf, o_buf, num_points, batch)?;

        let layout = self.type2_arena_layout(num_points, batch)?;
        let scratch = graph.alloc_transient(layout.total_bytes)?;

        self.encode_type2_into_recorder(
            x_buf,
            m_buf,
            o_buf,
            GraphBuffer::Transient(scratch),
            &layout,
            num_points,
            batch,
            direction,
            graph.recorder_mut(),
        )
    }

    /// Execute a 100% GPU-resident batched multi-channel 1D Type-1 NUFFT directly on UMA
    /// [`SharedMetalBuffer`]s (`x`, `strengths`, `modes_out`) with zero CPU sort/fold round-trips
    /// and zero steady-state Rust heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on overflow, [`MetalFftError::ExceedsGpuLimit`] if point or
    /// batch counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers are undersized or
    /// GPU execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_type1_batched_shared(
        &self,
        x: &SharedMetalBuffer,
        strengths: &SharedMetalBuffer,
        modes_out: &mut SharedMetalBuffer,
        num_points: usize,
        batch: usize,
        direction: Direction,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let x_buf = GraphBuffer::External(x);
        let c_buf = GraphBuffer::External(strengths);
        let m_buf = GraphBuffer::External(&*modes_out);
        self.validate_type1_buffers(x_buf, c_buf, m_buf, num_points, batch)?;

        if num_points == 0 {
            let layout = Type1ArenaLayout {
                u_folded_off: 0,
                point_bins_off: 0,
                point_local_pos_off: 0,
                bin_counts_off: 0,
                bin_offsets_off: 0,
                block_sums_off: 0,
                block_offsets_off: 0,
                u0_sorted_off: 0,
                perm_off: 0,
                fine_grid_off: 0,
                fft_scratch_off: 0,
                fft_scratch_bytes: 0,
                total_bytes: 0,
            };
            let mut rec = PassRecorder::new();
            self.encode_type1_into_recorder(
                x_buf, c_buf, m_buf, m_buf, &layout, 0, batch, direction, &mut rec,
            )?;

            // SAFETY: `modes_out` is exclusively borrowed and validated above.
            unsafe { rec.execute(self.ctx)? };
            return Ok(());
        }

        let layout = self.type1_arena_layout(num_points, batch)?;
        let arena = workspace.ensure_scratch(layout.total_bytes)?;

        let mut rec = PassRecorder::new();
        self.encode_type1_into_recorder(
            x_buf,
            c_buf,
            m_buf,
            GraphBuffer::External(arena),
            &layout,
            num_points,
            batch,
            direction,
            &mut rec,
        )?;

        // SAFETY: `modes_out` and `arena` are disjoint, exclusively borrowed, and bounds-checked.
        unsafe { rec.execute(self.ctx)? };

        Ok(())
    }

    /// Execute a 100% GPU-resident batched multi-channel 1D Type-2 NUFFT directly on UMA
    /// [`SharedMetalBuffer`]s (`x`, `modes`, `out`) with zero CPU coordinate folding and zero
    /// steady-state Rust heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on overflow, [`MetalFftError::ExceedsGpuLimit`] if point or
    /// batch counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers are undersized or
    /// GPU execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_type2_batched_shared(
        &self,
        x: &SharedMetalBuffer,
        modes: &SharedMetalBuffer,
        out: &mut SharedMetalBuffer,
        num_points: usize,
        batch: usize,
        direction: Direction,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if batch == 0 || num_points == 0 {
            return Ok(());
        }

        let x_buf = GraphBuffer::External(x);
        let m_buf = GraphBuffer::External(modes);
        let o_buf = GraphBuffer::External(&*out);
        self.validate_type2_buffers(x_buf, m_buf, o_buf, num_points, batch)?;

        let layout = self.type2_arena_layout(num_points, batch)?;
        let arena = workspace.ensure_scratch(layout.total_bytes)?;

        let mut rec = PassRecorder::new();
        self.encode_type2_into_recorder(
            x_buf,
            m_buf,
            o_buf,
            GraphBuffer::External(arena),
            &layout,
            num_points,
            batch,
            direction,
            &mut rec,
        )?;

        // SAFETY: `out` and `arena` are disjoint, exclusively borrowed, and bounds-checked.
        unsafe { rec.execute(self.ctx)? };

        Ok(())
    }

    /// Execute batched multi-channel 1D Type-1 GPU NUFFT on host slices sharing coordinates `x`
    /// across `batch` channels (`strengths` len `batch * x.len()`, `modes_out` len
    /// `batch * num_modes`), reusing pooled GPU buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on mismatched lengths, non-finite coordinates, or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if counts exceed `u32::MAX`, or [`MetalFftError::Metal`]
    /// if GPU allocation or execution fails.
    pub fn type1_batched_with(
        &self,
        x: &[S],
        strengths: &[Complex<S>],
        modes_out: &mut [Complex<S>],
        batch: usize,
        direction: Direction,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let expected_c = batch.checked_mul(x.len()).ok_or(FftError::SizeOverflow)?;
        if strengths.len() != expected_c {
            return Err(FftError::LengthMismatch {
                expected: expected_c,
                actual: strengths.len(),
            }
            .into());
        }

        let expected_m = batch
            .checked_mul(self.num_modes)
            .ok_or(FftError::SizeOverflow)?;
        if modes_out.len() != expected_m {
            return Err(FftError::LengthMismatch {
                expected: expected_m,
                actual: modes_out.len(),
            }
            .into());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;

        if batch == 0 {
            return Ok(());
        }

        if x.is_empty() {
            modes_out.fill(Complex::new(S::ZERO, S::ZERO));
            return Ok(());
        }

        let _ = to_u32(x.len())?;
        let x_bytes = x
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let c_bytes = strengths
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = modes_out
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let layout = self.type1_arena_layout(x.len(), batch)?;

        let (x_buf, c_buf, out_buf, _unused, arena) = workspace.acquire_nufft_staging_and_arena(
            x_bytes,
            c_bytes,
            out_bytes,
            1,
            layout.total_bytes,
        )?;

        S::upload_real(x, x_buf);
        S::upload_complex(strengths, c_buf);

        let mut rec = PassRecorder::new();
        self.encode_type1_into_recorder(
            GraphBuffer::External(&*x_buf),
            GraphBuffer::External(&*c_buf),
            GraphBuffer::External(&*out_buf),
            GraphBuffer::External(&*arena),
            &layout,
            x.len(),
            batch,
            direction,
            &mut rec,
        )?;

        // SAFETY: All pooled staging buffers and arena are disjoint and exclusively borrowed here.
        unsafe { rec.execute(self.ctx)? };

        S::download_complex(out_buf, modes_out);
        Ok(())
    }

    /// Execute batched multi-channel 1D Type-1 GPU NUFFT returning a newly allocated
    /// channel-major `[batch * num_modes]` vector.
    ///
    /// # Errors
    ///
    /// See [`Self::type1_batched_with`].
    pub fn type1_batched(
        &self,
        x: &[S],
        strengths: &[Complex<S>],
        batch: usize,
        direction: Direction,
    ) -> Result<Vec<Complex<S>>, MetalFftError> {
        let total = batch
            .checked_mul(self.num_modes)
            .ok_or(FftError::SizeOverflow)?;
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); total];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.type1_batched_with(x, strengths, &mut out, batch, direction, &mut ws)?;
        Ok(out)
    }

    /// Execute batched multi-channel 1D Type-2 GPU NUFFT on host slices sharing coordinates `x`
    /// across `batch` channels (`modes` len `batch * num_modes`, `out` len `batch * x.len()`),
    /// reusing pooled GPU buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// See [`Self::type1_batched_with`].
    pub fn type2_batched_with(
        &self,
        x: &[S],
        modes: &[Complex<S>],
        out: &mut [Complex<S>],
        batch: usize,
        direction: Direction,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let expected_m = batch
            .checked_mul(self.num_modes)
            .ok_or(FftError::SizeOverflow)?;
        if modes.len() != expected_m {
            return Err(FftError::LengthMismatch {
                expected: expected_m,
                actual: modes.len(),
            }
            .into());
        }

        let expected_out = batch.checked_mul(x.len()).ok_or(FftError::SizeOverflow)?;
        if out.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: out.len(),
            }
            .into());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;

        if batch == 0 || x.is_empty() {
            return Ok(());
        }

        let _ = to_u32(x.len())?;
        let x_bytes = x
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let mode_bytes = modes
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = out
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let layout = self.type2_arena_layout(x.len(), batch)?;

        let (x_buf, modes_buf, out_buf, _unused, arena) = workspace
            .acquire_nufft_staging_and_arena(
                x_bytes,
                mode_bytes,
                out_bytes,
                1,
                layout.total_bytes,
            )?;

        S::upload_real(x, x_buf);
        S::upload_complex(modes, modes_buf);

        let mut rec = PassRecorder::new();
        self.encode_type2_into_recorder(
            GraphBuffer::External(&*x_buf),
            GraphBuffer::External(&*modes_buf),
            GraphBuffer::External(&*out_buf),
            GraphBuffer::External(&*arena),
            &layout,
            x.len(),
            batch,
            direction,
            &mut rec,
        )?;

        // SAFETY: All pooled staging buffers and arena are disjoint and exclusively borrowed here.
        unsafe { rec.execute(self.ctx)? };

        S::download_complex(out_buf, out);
        Ok(())
    }

    /// Execute batched multi-channel 1D Type-2 GPU NUFFT returning a newly allocated
    /// channel-major `[batch * x.len()]` vector.
    ///
    /// # Errors
    ///
    /// See [`Self::type2_batched_with`].
    pub fn type2_batched(
        &self,
        x: &[S],
        modes: &[Complex<S>],
        batch: usize,
        direction: Direction,
    ) -> Result<Vec<Complex<S>>, MetalFftError> {
        let total = batch.checked_mul(x.len()).ok_or(FftError::SizeOverflow)?;
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); total];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.type2_batched_with(x, modes, &mut out, batch, direction, &mut ws)?;
        Ok(out)
    }

    /// Execute 1D Type-1 GPU NUFFT (non-uniform points `x` -> centered modes `modes_out`),
    /// running folding, bucketing, spreading, FFT, and deconvolution 100% on GPU while reusing
    /// pooled GPU buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on mismatched lengths, non-finite coordinates, or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if point counts exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU allocation or command-buffer execution fails.
    pub fn type1_with(
        &self,
        x: &[S],
        strengths: &[Complex<S>],
        modes_out: &mut [Complex<S>],
        direction: Direction,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.type1_batched_with(x, strengths, modes_out, 1, direction, workspace)
    }

    /// Execute 1D Type-1 GPU NUFFT directly between caller-owned UMA [`SharedMetalBuffer`]s
    /// (`strengths` -> `modes_out`) with GPU-side coordinate folding/bucketing and zero CPU copy
    /// of `strengths` or `modes_out`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on non-finite coordinates or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if point counts exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if buffers are undersized or GPU execution fails.
    pub fn type1_shared_with(
        &self,
        x: &[S],
        strengths: &SharedMetalBuffer,
        modes_out: &mut SharedMetalBuffer,
        direction: Direction,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        validate_finite(x, "NUFFT coordinates must be finite")?;

        let x_bytes = x
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let in_bytes = x
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = self
            .num_modes
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if strengths.logical_bytes() < in_bytes {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalNufftPlan1D strengths".into(),
            }
            .into());
        }

        if modes_out.logical_bytes() < out_bytes {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalNufftPlan1D modes_out".into(),
            }
            .into());
        }

        if x.is_empty() {
            let real_count = self
                .num_modes
                .checked_mul(2)
                .ok_or(FftError::SizeOverflow)?;
            let mut rec = PassRecorder::new();
            rec.push_1d(
                S::pipe_zero_real(self.kernels),
                &[PassBufferBinding::new(0, &*modes_out)],
                1,
                ParamBox::ZeroFill(ZeroFillParams {
                    count: to_u32(real_count)?,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                real_count,
            );

            // SAFETY: `modes_out` is exclusively borrowed and verified large enough above.
            unsafe { rec.execute(self.ctx)? };
            return Ok(());
        }

        let _ = to_u32(x.len())?;
        let layout = self.type1_arena_layout(x.len(), 1)?;
        let (x_buf, _u1, _u2, _u3, arena) =
            workspace.acquire_nufft_staging_and_arena(x_bytes, 1, 1, 1, layout.total_bytes)?;
        S::upload_real(x, x_buf);

        let mut rec = PassRecorder::new();
        self.encode_type1_into_recorder(
            GraphBuffer::External(&*x_buf),
            GraphBuffer::External(strengths),
            GraphBuffer::External(&*modes_out),
            GraphBuffer::External(&*arena),
            &layout,
            x.len(),
            1,
            direction,
            &mut rec,
        )?;

        // SAFETY: All buffers are verified large enough and exclusively borrowed for `modes_out`.
        unsafe { rec.execute(self.ctx)? };

        Ok(())
    }

    /// Execute 1D Type-1 GPU NUFFT writing modes directly into a caller-owned UMA
    /// [`SharedMetalBuffer`] (`modes_out`) with zero host copy of `strengths` or `modes_out`.
    ///
    /// # Errors
    ///
    /// See [`Self::type1_shared_with`].
    pub fn type1_shared(
        &self,
        x: &[S],
        strengths: &SharedMetalBuffer,
        modes_out: &mut SharedMetalBuffer,
        direction: Direction,
    ) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.type1_shared_with(x, strengths, modes_out, direction, &mut ws)
    }

    /// Execute 1D Type-2 GPU NUFFT directly between caller-owned UMA [`SharedMetalBuffer`]s
    /// (`modes` -> `out`) with GPU-side coordinate folding and pooled scratch in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on non-finite coordinates or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if point counts exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if buffers are undersized or GPU execution fails.
    pub fn type2_shared_with(
        &self,
        x: &[S],
        modes: &SharedMetalBuffer,
        out: &mut SharedMetalBuffer,
        direction: Direction,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        validate_finite(x, "NUFFT coordinates must be finite")?;

        let mode_bytes = self
            .num_modes
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = x
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if modes.logical_bytes() < mode_bytes {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalNufftPlan1D modes".into(),
            }
            .into());
        }

        if out.logical_bytes() < out_bytes {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalNufftPlan1D output".into(),
            }
            .into());
        }

        if x.is_empty() {
            return Ok(());
        }

        let _ = to_u32(x.len())?;
        let x_bytes = x
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let layout = self.type2_arena_layout(x.len(), 1)?;
        let (x_buf, _u1, _u2, _u3, arena) =
            workspace.acquire_nufft_staging_and_arena(x_bytes, 1, 1, 1, layout.total_bytes)?;
        S::upload_real(x, x_buf);

        let mut rec = PassRecorder::new();
        self.encode_type2_into_recorder(
            GraphBuffer::External(&*x_buf),
            GraphBuffer::External(modes),
            GraphBuffer::External(&*out),
            GraphBuffer::External(&*arena),
            &layout,
            x.len(),
            1,
            direction,
            &mut rec,
        )?;

        // SAFETY: Buffers are verified large enough and exclusively borrowed for `out`.
        unsafe { rec.execute(self.ctx)? };

        Ok(())
    }

    /// Execute 1D Type-2 GPU NUFFT directly between caller-owned UMA [`SharedMetalBuffer`]s
    /// (`modes` -> `out`) with zero host copies of spectral modes or evaluations.
    ///
    /// # Errors
    ///
    /// See [`Self::type2_shared_with`].
    pub fn type2_shared(
        &self,
        x: &[S],
        modes: &SharedMetalBuffer,
        out: &mut SharedMetalBuffer,
        direction: Direction,
    ) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.type2_shared_with(x, modes, out, direction, &mut ws)
    }

    /// Execute 1D Type-1 GPU NUFFT returning a newly allocated mode vector.
    ///
    /// # Errors
    ///
    /// See [`Self::type1_with`].
    pub fn type1(
        &self,
        x: &[S],
        strengths: &[Complex<S>],
        direction: Direction,
    ) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.num_modes];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.type1_with(x, strengths, &mut out, direction, &mut ws)?;
        Ok(out)
    }

    pub(super) fn encode_type2_from_buf<'b>(
        &'b self,
        u0_buf: &'b SharedMetalBuffer,
        modes_buf: GraphBuffer<'b>,
        out_buf: &'b SharedMetalBuffer,
        num_points: usize,
        direction: Direction,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        let fine_bytes = self
            .grid_len
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let fine_grid = graph.alloc_transient(fine_bytes)?;

        let params = make_nufft_params::<S>(
            [self.num_modes, 1, 1],
            [self.grid_len, 1, 1],
            [self.num_bins, 1, 1],
            [self.bin_size, 1, 1],
            num_points,
            self.kernel_width,
            self.beta,
        )?;

        graph.recorder_mut().push_1d(
            S::pipe_nufft_deconv_pad_1d(self.kernels),
            &[
                PassBufferBinding::new(0, modes_buf),
                PassBufferBinding::new(1, fine_grid),
                PassBufferBinding::new(2, &self.deconv0),
            ],
            3,
            ParamBox::Nufft(params),
            self.grid_len,
        );

        self.fft.encode_shared(
            fine_grid,
            GraphScratch::Auto,
            1,
            direction,
            Normalization::Unnormalized,
            graph,
        )?;

        graph.recorder_mut().push_1d(
            S::pipe_nufft_interp_1d(self.kernels),
            &[
                PassBufferBinding::new(0, u0_buf),
                PassBufferBinding::new(1, fine_grid),
                PassBufferBinding::new(2, out_buf),
            ],
            3,
            ParamBox::Nufft(params),
            num_points,
        );

        Ok(())
    }

    /// Execute 1D Type-2 GPU NUFFT (centered modes -> non-uniform target evaluations `out`),
    /// reusing pooled GPU arena storage in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on mismatched lengths, non-finite coordinates, or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if point counts exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU allocation or command-buffer execution fails.
    pub fn type2_with(
        &self,
        x: &[S],
        modes: &[Complex<S>],
        out: &mut [Complex<S>],
        direction: Direction,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.type2_batched_with(x, modes, out, 1, direction, workspace)
    }

    /// Execute 1D Type-2 GPU NUFFT returning a newly allocated evaluation vector.
    ///
    /// # Errors
    ///
    /// See [`Self::type2_with`].
    pub fn type2(
        &self,
        x: &[S],
        modes: &[Complex<S>],
        direction: Direction,
    ) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); x.len()];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.type2_with(x, modes, &mut out, direction, &mut ws)?;
        Ok(out)
    }
}
