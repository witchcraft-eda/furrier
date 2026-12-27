//! Generic 1D & batched AMD HIP GPU complex FFT plan (`HipFftPlan<f32>` for FP32,
//! `HipFftPlan<f64>` for ~48-bit `ds_float2` on RDNA or native `FP64` on CDNA).
//!
//! Optimized for AMD RDNA 4 (`gfx1201`) with `wave32` `__shfl_xor`/`__shfl` intra-wavefront
//! butterflies, 32-bank conflict-free SoA `64 KiB` LDS padding (`pad32`), fused 2-pass 4-step
//! FFTs up to `N = 65536`, hardware `HipGraph` capture/replay for multi-pass plans, and
//! triple-buffered pinned-host streaming via [`cauldrun_hip::HipTripleBufferedPipeline`].
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use broomstick_complex::{Complex, Complex64};
use broomstick_core::Float;
use cauldrun_hip::{
    Dim3, HipBuffer, HipContext, HipError, HipFlight, HipPipeline, HipPipelineTelemetry,
};
use furrier_core::{Direction, FftError, Normalization, next_fast_len};

use crate::HipFftError;
use crate::graph::{
    DispatchTarget, GraphCacheKey, HipCapturedPlan, HipFftGraph, HipGraphBuffer, HipGraphScratch,
    PlanGraphCache,
};
use crate::kernels::{
    BluesteinParams, FourStepPassParams, FourStepTwiddleParams, GpuPrecision, LdsMixedParams,
    MAX_LDS_MIXED_STAGES, PrecisionKernels, ScaleCopyParams, StockhamParams, ThreeStepP1Params,
    ThreeStepP2Params, TransposeParams, Wave32FftParams, lds_padded_cap,
};
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

/// Sub-buffer alignment inside pooled VRAM scratch allocations.
pub(crate) const SUB_BUFFER_ALIGN: usize = 256;

#[inline]
pub(crate) fn checked_align_up(bytes: usize, align: usize) -> Option<usize> {
    bytes.checked_add(align - 1).map(|v| (v / align) * align)
}

#[inline]
pub(crate) fn to_u32(v: usize) -> Result<u32, HipFftError> {
    u32::try_from(v).map_err(|_| HipFftError::ExceedsGpuLimit)
}

#[inline]
pub(crate) fn is_unit_scale(scale: f64) -> bool {
    (scale - 1.0).abs() == 0.0
}

/// Encode a bank-conflict-free 32x32 SoA LDS batched 2D complex transpose onto `target`.
///
/// # Safety
/// Caller must ensure `src` (at `src_offset`) and `dst` (at `dst_offset`) do not alias,
/// cover `batch * rows * cols` complex elements, and remain alive until execution completes.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn encode_transpose_target(
    target: &mut DispatchTarget<'_>,
    kernels: &PrecisionKernels,
    src: &HipBuffer,
    src_offset: usize,
    dst: &HipBuffer,
    dst_offset: usize,
    rows: usize,
    cols: usize,
    batch: usize,
) -> Result<(), HipFftError> {
    if rows == 0 || cols == 0 || batch == 0 {
        return Ok(());
    }
    let r_u32 = to_u32(rows)?;
    let c_u32 = to_u32(cols)?;
    let b_u32 = to_u32(batch)?;
    let total = batch
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(cols))
        .ok_or(FftError::SizeOverflow)?;
    let _ = to_u32(total)?;

    let gx = to_u32(cols.div_ceil(32))?;
    let gy = to_u32(rows.div_ceil(32))?;
    let params = TransposeParams {
        rows: r_u32,
        cols: c_u32,
        batch: b_u32,
        _pad: 0,
    };

    // SAFETY: Caller guarantees non-overlapping, in-bounds buffers alive across execution.
    unsafe {
        target.launch_explicit(
            &kernels.transpose_2d,
            &[(src, src_offset), (dst, dst_offset)],
            &params,
            Dim3::new_3d(gx, gy, b_u32),
            Dim3::new_3d(32, 8, 1),
            0,
        )?;
    }
    Ok(())
}

/// Encode a bank-conflict-free 32x32 SoA LDS batched 2D real transpose onto `target`.
///
/// # Safety
/// Caller must ensure `src` (at `src_offset`) and `dst` (at `dst_offset`) do not alias,
/// cover `batch * rows * cols` real elements, and remain alive until execution completes.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn encode_transpose_real_target(
    target: &mut DispatchTarget<'_>,
    kernels: &PrecisionKernels,
    src: &HipBuffer,
    src_offset: usize,
    dst: &HipBuffer,
    dst_offset: usize,
    rows: usize,
    cols: usize,
    batch: usize,
) -> Result<(), HipFftError> {
    if rows == 0 || cols == 0 || batch == 0 {
        return Ok(());
    }
    let r_u32 = to_u32(rows)?;
    let c_u32 = to_u32(cols)?;
    let b_u32 = to_u32(batch)?;
    let total = batch
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(cols))
        .ok_or(FftError::SizeOverflow)?;
    let _ = to_u32(total)?;

    let gx = to_u32(cols.div_ceil(32))?;
    let gy = to_u32(rows.div_ceil(32))?;
    let params = TransposeParams {
        rows: r_u32,
        cols: c_u32,
        batch: b_u32,
        _pad: 0,
    };

    // SAFETY: Caller guarantees non-overlapping, in-bounds buffers alive across execution.
    unsafe {
        target.launch_explicit(
            &kernels.transpose_real_2d,
            &[(src, src_offset), (dst, dst_offset)],
            &params,
            Dim3::new_3d(gx, gy, b_u32),
            Dim3::new_3d(32, 8, 1),
            0,
        )?;
    }
    Ok(())
}

/// Encode a bank-conflict-free 32x32 SoA LDS batched 2D complex transpose onto `flight`.
///
/// # Safety
/// Caller must ensure `src` and `dst` do not alias, cover `batch * rows * cols` complex elements,
/// and remain alive until `flight.synchronize()`.
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) unsafe fn encode_transpose(
    flight: &HipFlight,
    kernels: &PrecisionKernels,
    src: &HipBuffer,
    src_offset: usize,
    dst: &HipBuffer,
    dst_offset: usize,
    rows: usize,
    cols: usize,
    batch: usize,
) -> Result<(), HipFftError> {
    let mut target = DispatchTarget::Flight(flight);
    // SAFETY: Caller guarantees non-overlapping, in-bounds buffers alive through `flight.synchronize()`.
    unsafe {
        encode_transpose_target(
            &mut target,
            kernels,
            src,
            src_offset,
            dst,
            dst_offset,
            rows,
            cols,
            batch,
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum GpuRadix {
    R2,
    R3,
    R4,
    R5,
    R7,
    R8,
}

impl GpuRadix {
    #[inline]
    pub(crate) const fn factor(self) -> usize {
        match self {
            Self::R2 => 2,
            Self::R3 => 3,
            Self::R4 => 4,
            Self::R5 => 5,
            Self::R7 => 7,
            Self::R8 => 8,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuStage {
    pub(crate) radix: GpuRadix,
    pub(crate) m: usize,
    pub(crate) q: usize,
    pub(crate) tw_offset: usize,
}

pub(crate) fn factor_7_smooth(mut n: usize) -> Option<Vec<GpuRadix>> {
    let mut out = Vec::new();
    while n.is_multiple_of(7) {
        out.push(GpuRadix::R7);
        n /= 7;
    }
    while n.is_multiple_of(5) {
        out.push(GpuRadix::R5);
        n /= 5;
    }
    while n.is_multiple_of(3) {
        out.push(GpuRadix::R3);
        n /= 3;
    }
    let mut pow2 = 0usize;
    while n.is_multiple_of(2) {
        pow2 += 1;
        n /= 2;
    }
    if n != 1 {
        return None;
    }
    match pow2 {
        0 => {}
        1 => out.push(GpuRadix::R2),
        2 => out.push(GpuRadix::R4),
        k => {
            let (r8_count, r4_count) = match k % 3 {
                0 => (k / 3, 0),
                1 => ((k - 4) / 3, 2),
                _ => ((k - 2) / 3, 1),
            };
            for _ in 0..r8_count {
                out.push(GpuRadix::R8);
            }
            for _ in 0..r4_count {
                out.push(GpuRadix::R4);
            }
        }
    }
    Some(out)
}

fn split_composite(n: usize) -> Option<(usize, usize)> {
    let mut smooth = 1usize;
    let mut rem = n;
    for f in [2usize, 3, 5, 7] {
        while rem.is_multiple_of(f) {
            smooth *= f;
            rem /= f;
        }
    }
    if smooth > 1 && rem > 1 {
        return Some((smooth, rem));
    }
    let mut d = 11usize;
    while d * d <= n {
        if n.is_multiple_of(d) {
            return Some((d, n / d));
        }
        d += 2;
    }
    None
}

#[inline]
pub(crate) fn twiddle_f64(k: usize, m: usize) -> (f64, f64) {
    let angle_pi = (2.0 * ((k % m) as f64)) / (m as f64);
    let (s, c) = angle_pi.sin_cos_pi();
    (c, -s)
}

#[inline]
fn bluestein_chirp_f64(n: usize, len: usize) -> (f64, f64) {
    let two_n = 2u128 * (len as u128);
    let sq_mod = ((n as u128) * (n as u128)) % two_n;
    let angle_pi = (sq_mod as f64) / (len as f64);
    let (s, c) = angle_pi.sin_cos_pi();
    (c, -s)
}

pub(crate) fn fs_tile_block_pcap(
    ctx: &HipContext,
    r: usize,
    prec: GpuPrecision,
) -> (usize, u32, usize) {
    let is_rdna4 = ctx.info().is_rdna4();
    match (r, prec, is_rdna4) {
        (32, GpuPrecision::Fp32, _) => (32, 256, lds_padded_cap(32 * 32)),
        (64, GpuPrecision::Fp32, true) => (16, 128, lds_padded_cap(16 * 64)),
        (64, GpuPrecision::Fp32, false) => (32, 256, lds_padded_cap(32 * 64)),
        (128, GpuPrecision::Fp32, true) => (16, 128, lds_padded_cap(16 * 128)),
        (128, GpuPrecision::Fp32, false) => (16, 128, lds_padded_cap(16 * 128)),
        // Exact-32 KiB / exact-64 KiB 0-conflict XOR-swizzled tiles (128B full cache-line coalescing!)
        (256, GpuPrecision::Fp32, true) => (16, 256, 16 * 256),
        (512, GpuPrecision::Fp32, true) => (16, 512, 16 * 512),
        (256, GpuPrecision::Fp32, false) => (8, 128, lds_padded_cap(8 * 256)),
        (512, GpuPrecision::Fp32, false) => (4, 256, lds_padded_cap(4 * 512)),
        (32, _, _) => (16, 128, lds_padded_cap(16 * 32)),
        (64, _, _) => (16, 128, lds_padded_cap(16 * 64)),
        (128, _, _) => (8, 128, lds_padded_cap(8 * 128)),
        (256, _, _) => (4, 128, lds_padded_cap(4 * 256)),
        (512, _, _) => (4, 256, lds_padded_cap(4 * 512)),
        _ => unreachable!(),
    }
}

pub(crate) fn fs_pass2_pipeline(kernels: &PrecisionKernels, r: usize) -> Option<Arc<HipPipeline>> {
    match r {
        32 => Some(Arc::clone(&kernels.fft_fs_p2_32)),
        64 => Some(Arc::clone(&kernels.fft_fs_p2_64)),
        128 => Some(Arc::clone(&kernels.fft_fs_p2_128)),
        256 => Some(Arc::clone(&kernels.fft_fs_p2_256)),
        512 => Some(Arc::clone(&kernels.fft_fs_p2_512)),
        _ => None,
    }
}

struct FourStepWave32Data {
    n1: usize,
    n2: usize,
    pass1: Arc<HipPipeline>,
    pass2: Arc<HipPipeline>,
    tile1: usize,
    tile2: usize,
    block1: u32,
    block2: u32,
    p_cap1: u32,
    p_cap2: u32,
    smem1: usize,
    smem2: usize,
    twiddles: HipBuffer,
}

struct ThreeStepData {
    n1: usize,
    n2: usize,
    n3: usize,
    pass1: Arc<HipPipeline>,
    pass2: Arc<HipPipeline>,
    pass3: Arc<HipPipeline>,
    tile1: usize,
    tile2: usize,
    tile3: usize,
    block1: u32,
    block2: u32,
    block3: u32,
    p_cap1: u32,
    p_cap2: u32,
    p_cap3: u32,
    smem1: usize,
    smem2: usize,
    smem3: usize,
    tw_a: HipBuffer,
    tw_b: HipBuffer,
    tw_c: HipBuffer,
}

enum PlanKind<S: HipScalar> {
    Trivial,
    Wave32Small {
        pipeline: Arc<HipPipeline>,
        ffts_per_blk: u32,
        block_x: u32,
        p_cap: u32,
        smem_bytes: usize,
    },
    Wave32Lds {
        pipeline: Arc<HipPipeline>,
        twiddles: HipBuffer,
        ffts_per_blk: u32,
        block_x: u32,
        p_cap: u32,
        smem_bytes: usize,
    },
    FourStepWave32(Box<FourStepWave32Data>),
    ThreeStep(Box<ThreeStepData>),
    LdsMixed {
        stages: Vec<GpuStage>,
        twiddles: HipBuffer,
        block_x: u32,
        smem_bytes: usize,
    },
    Stockham {
        stages: Vec<GpuStage>,
        twiddles: HipBuffer,
    },
    FourStep {
        n1: usize,
        n2: usize,
        plan1: Box<HipFftPlan<S>>,
        plan2: Box<HipFftPlan<S>>,
        twiddles: HipBuffer,
    },
    Bluestein {
        fft_len: usize,
        chirp: HipBuffer,
        kernel_fft_scaled: HipBuffer,
        inner: Box<HipFftPlan<S>>,
    },
}

/// AMD HIP GPU 1D & batched complex FFT plan for any length `N >= 1`.
///
/// Generic over [`HipScalar`]:
/// - `HipFftPlan<f32>`: native single-precision FP32 (`float2`).
/// - `HipFftPlan<f64>`: ~48-bit `ds_float2` by default on RDNA GPUs (`gfx10*`/`gfx11*`/`gfx12*`),
///   or native IEEE-754 `FP64` automatically on CDNA (`gfx9*`) GPUs (or when forced via
///   [`Self::with_precision`]).
///
/// Execution strategy (all passes enqueued asynchronously onto a single [`HipFlight`] or captured
/// into a replayable [`HipCapturedPlan`]):
/// - Power-of-2 `N = 32..256`: multi-FFT-per-block pure `wave32` shuffle butterflies (zero scratch).
/// - Power-of-2 `N = 512..4096` (`f32`) / `512..2048` (`f64`): single-pass 1x SoA `pad32` 64 KiB
///   LDS + `wave32` shuffle kernel (zero global scratch, zero bank conflicts).
/// - Power-of-2 `N = 4096` (`f64`) / `8192..65536`: 2-pass fused 4-step `wave32` + SoA LDS kernels
///   (only 2 kernel launches, fused twiddle & transpose, auto-captured into `HipGraph`).
/// - General 7-smooth `N <= 2048` (`f32`) / `<= 1024` (`f64`): 32-bank conflict-free SoA `pad32`
///   LDS mixed-radix `(8, 4, 2, 3, 5, 7)` kernel.
/// - Larger 7-smooth: global Stockham mixed-radix `(8, 4, 2, 3, 5, 7)` + `HipGraph` replay.
/// - Non-7-smooth composites: GPU 4-step Cooley-Tukey decomposition.
/// - Primes `>= 11`: GPU Bluestein chirp-z convolution over the next 7-smooth length `>= 2*N - 1`.
pub struct HipFftPlan<S: HipScalar> {
    len: usize,
    ctx: &'static HipContext,
    prec: GpuPrecision,
    kernels: &'static PrecisionKernels,
    kind: PlanKind<S>,
    graph_cache: PlanGraphCache,
    _scalar: PhantomData<S>,
}

impl<S: HipScalar> fmt::Debug for HipFftPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let strategy = match &self.kind {
            PlanKind::Trivial => "Trivial",
            PlanKind::Wave32Small { .. } => "Wave32Small",
            PlanKind::Wave32Lds { .. } => "Wave32Lds",
            PlanKind::FourStepWave32(_) => "FourStepWave32",
            PlanKind::ThreeStep(_) => "ThreeStep",
            PlanKind::LdsMixed { .. } => "LdsMixed",
            PlanKind::Stockham { .. } => "Stockham",
            PlanKind::FourStep { .. } => "FourStep",
            PlanKind::Bluestein { .. } => "Bluestein",
        };
        f.debug_struct("HipFftPlan")
            .field("scalar", &S::LABEL)
            .field("precision", &self.prec)
            .field("len", &self.len)
            .field("strategy", &strategy)
            .finish()
    }
}

impl<S: HipScalar> HipFftPlan<S> {
    /// Construct a GPU 1D complex FFT plan for length `len >= 1` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::ZeroLength`) if `len == 0`,
    /// [`HipFftError::ExceedsGpuLimit`] if `len > u32::MAX`, or [`HipFftError::Hip`] if no HIP
    /// GPU is available (`CAULDRUN_DISABLE_HIP=1` or missing runtime).
    pub fn new(len: usize) -> Result<Self, HipFftError> {
        Self::with_precision(len, HipFftPrecision::Auto)
    }

    /// Construct a GPU 1D complex FFT plan with an explicit [`HipFftPrecision`] override.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(len: usize, precision: HipFftPrecision) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, len, precision)
    }

    /// Construct a GPU 1D complex FFT plan on a specific [`HipContext`] and [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        len: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if len == 0 {
            return Err(FftError::ZeroLength.into());
        }
        let _ = to_u32(len)?;
        let prec = S::resolve_precision(ctx, precision);
        let kernels = PrecisionKernels::for_precision(prec)?;
        let max_smem = ctx.info().shared_mem_per_block;

        if len == 1 {
            return Ok(Self {
                len,
                ctx,
                prec,
                kernels,
                kind: PlanKind::Trivial,
                graph_cache: PlanGraphCache::new(),
                _scalar: PhantomData,
            });
        }

        // 1. Multi-FFT-per-block zero-LDS wave32 / Row-DPP kernels for N = 32..512
        //    (uses __constant__ TW512_TBL -> ZERO global twiddle loads, ZERO scratch!).
        let is_rdna4 = ctx.info().is_rdna4();
        if matches!(len, 32 | 64 | 128 | 256 | 512) {
            let (pipeline, ffts_per_blk, block_x, zero_lds) = match (len, prec, is_rdna4) {
                (32, _, _) => (Arc::clone(&kernels.fft_w32_32), 8u32, 256u32, true),
                (64, GpuPrecision::Fp32, true) => (Arc::clone(&kernels.fft_w32_64), 32, 256, true),
                (64, GpuPrecision::Fp32, false) => {
                    (Arc::clone(&kernels.fft_w32_64), 32, 256, false)
                }
                (64, _, _) => (Arc::clone(&kernels.fft_w32_64), 16, 128, false),
                (128, GpuPrecision::Fp32, true) => {
                    (Arc::clone(&kernels.fft_w32_128), 32, 256, true)
                }
                (128, GpuPrecision::Fp32, false) => {
                    (Arc::clone(&kernels.fft_w32_128), 16, 128, false)
                }
                (128, _, _) => (Arc::clone(&kernels.fft_w32_128), 8, 128, false),
                (256, GpuPrecision::Fp32, true) => {
                    (Arc::clone(&kernels.fft_w32_256), 16, 256, true)
                }
                (256, GpuPrecision::Fp32, false) => {
                    (Arc::clone(&kernels.fft_w32_256), 8, 128, false)
                }
                (256, _, _) => (Arc::clone(&kernels.fft_w32_256), 4, 128, false),
                (512, GpuPrecision::Fp32, true) => (Arc::clone(&kernels.fft_w32_512), 8, 256, true),
                (512, GpuPrecision::Fp32, false) => {
                    (Arc::clone(&kernels.fft_w32_512), 4, 256, false)
                }
                (512, _, _) => (Arc::clone(&kernels.fft_w32_512), 2, 128, false),
                _ => unreachable!(),
            };
            let p_cap = if zero_lds {
                0
            } else {
                lds_padded_cap((ffts_per_blk as usize) * len)
            };
            let smem_bytes = p_cap * prec.complex_bytes();
            if max_smem == 0 || smem_bytes <= max_smem {
                return Ok(Self {
                    len,
                    ctx,
                    prec,
                    kernels,
                    kind: PlanKind::Wave32Small {
                        pipeline,
                        ffts_per_blk,
                        block_x,
                        p_cap: to_u32(p_cap)?,
                        smem_bytes,
                    },
                    graph_cache: PlanGraphCache::new(),
                    _scalar: PhantomData,
                });
            }
        }

        // 2. Single-pass 1x SoA 64 KiB LDS kernels:
        //    N = 1024, 2048, 4096 (ALL precisions! DS/FP64 4096 uses exact 64 KiB swz4096!).
        if len == 1024 && prec == GpuPrecision::Fp32 && is_rdna4 {
            // RDNA 4 FP32 N=1024: 16x64 (bfly16 + fft64_dpp_8x8) via exact 32 KiB 0-conflict swz_16x64
            // (4 FFTs / 256-thr blk = 2 WGs/CU, 1 twiddle load + register recurrence!).
            let p_cap = 4 * 1024;
            let smem_bytes = p_cap * prec.complex_bytes();
            if max_smem == 0 || smem_bytes <= max_smem {
                let mut host_tw = Vec::with_capacity(64);
                for lt in 0..64usize {
                    host_tw.push(twiddle_f64(lt, 1024));
                }
                let twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;
                return Ok(Self {
                    len,
                    ctx,
                    prec,
                    kernels,
                    kind: PlanKind::Wave32Lds {
                        pipeline: Arc::clone(&kernels.fft_w32_1024),
                        twiddles,
                        ffts_per_blk: 4,
                        block_x: 256,
                        p_cap: to_u32(p_cap)?,
                        smem_bytes,
                    },
                    graph_cache: PlanGraphCache::new(),
                    _scalar: PhantomData,
                });
            }
        }
        let w32_lds_spec = match (len, prec, is_rdna4) {
            (1024, GpuPrecision::Fp32, _) => Some((
                8usize,
                128usize,
                2u32,
                128u32,
                lds_padded_cap(2 * 1024),
                Arc::clone(&kernels.fft_w32_1024),
            )),
            (1024, _, _) => Some((
                4,
                256,
                1,
                128,
                lds_padded_cap(1024),
                Arc::clone(&kernels.fft_w32_1024),
            )),
            (2048, GpuPrecision::Fp32, _) => Some((
                8,
                256,
                1,
                128,
                lds_padded_cap(2048),
                Arc::clone(&kernels.fft_w32_2048),
            )),
            (2048, _, _) => Some((
                4,
                512,
                1,
                256,
                lds_padded_cap(2048),
                Arc::clone(&kernels.fft_w32_2048),
            )),
            (4096, GpuPrecision::Fp32, _) => kernels
                .fft_w32_4096
                .as_ref()
                .map(|p| (16, 256, 1, 256, lds_padded_cap(4096), Arc::clone(p))),
            (4096, _, _) => kernels
                .fft_w32_4096
                .as_ref()
                .map(|p| (8, 512, 1, 512, 4096, Arc::clone(p))),
            _ => None,
        };
        if let Some((r_last, m_last, ffts_per_blk, block_x, p_cap, pipeline)) = w32_lds_spec {
            let smem_bytes = p_cap * prec.complex_bytes();
            if max_smem == 0 || smem_bytes <= max_smem {
                let mut host_tw = Vec::with_capacity((r_last - 1) * m_last);
                for e in 1..r_last {
                    for j in 0..m_last {
                        host_tw.push(twiddle_f64(e * j, len));
                    }
                }
                let twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;
                return Ok(Self {
                    len,
                    ctx,
                    prec,
                    kernels,
                    kind: PlanKind::Wave32Lds {
                        pipeline,
                        twiddles,
                        ffts_per_blk,
                        block_x,
                        p_cap: to_u32(p_cap)?,
                        smem_bytes,
                    },
                    graph_cache: PlanGraphCache::new(),
                    _scalar: PhantomData,
                });
            }
        }

        // 2b. Single-pass exact-64 KiB XOR-swizzled SoA LDS Stockham kernel for N = 8192 FP32
        //     (ZERO global scratch, half the VRAM traffic vs 2-pass 4-step!).
        if len == 8192
            && prec == GpuPrecision::Fp32
            && let Some(pipeline) = kernels.fft_w32_8192.as_ref()
        {
            let smem_bytes = 8192 * prec.complex_bytes();
            if max_smem == 0 || smem_bytes <= max_smem {
                let mut host_tw = Vec::with_capacity(7 * 256 + 3 * 2048);
                for e in 1..8usize {
                    for j in 0..256usize {
                        host_tw.push(twiddle_f64(e * j, 2048));
                    }
                }
                for e in 1..4usize {
                    for j in 0..2048usize {
                        host_tw.push(twiddle_f64(e * j, 8192));
                    }
                }
                let twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;
                return Ok(Self {
                    len,
                    ctx,
                    prec,
                    kernels,
                    kind: PlanKind::Wave32Lds {
                        pipeline: Arc::clone(pipeline),
                        twiddles,
                        ffts_per_blk: 1,
                        block_x: 512,
                        p_cap: 8192,
                        smem_bytes,
                    },
                    graph_cache: PlanGraphCache::new(),
                    _scalar: PhantomData,
                });
            }
        }

        // 3. Fused 2-pass 4-step Stockham LDS FFT for large powers of 2:
        //    4096 (DS/FP64), 8192 (DS/FP64), 16384..262144 (all precisions).
        //    FP32 prefers 512x64 (32K) and 512x128 (64K) for 78-VGPR 8-wave occupancy + 128B coalescing.
        let fs_spec = match (len, prec) {
            (4096, _) => Some((64usize, 64usize)),
            (8192, _) => Some((128, 64)),
            (16384, _) => Some((128, 128)),
            (32768, GpuPrecision::Fp32) => Some((512, 64)),
            (32768, _) => Some((256, 128)),
            (65536, GpuPrecision::Fp32) => Some((512, 128)),
            (65536, _) => Some((256, 256)),
            (131072, _) => Some((512, 256)),
            (262144, _) => Some((512, 512)),
            _ => None,
        };
        if let Some((n1, n2)) = fs_spec {
            let (tile1, block1, p_cap1) = fs_tile_block_pcap(ctx, n1, prec);
            let (tile2, block2, p_cap2) = fs_tile_block_pcap(ctx, n2, prec);
            let smem1 = p_cap1 * prec.complex_bytes();
            let smem2 = p_cap2 * prec.complex_bytes();
            if max_smem == 0 || (smem1 <= max_smem && smem2 <= max_smem) {
                let pass1 = match n1 {
                    64 => Arc::clone(&kernels.fft_fs_p1_64),
                    128 => Arc::clone(&kernels.fft_fs_p1_128),
                    256 => Arc::clone(&kernels.fft_fs_p1_256),
                    512 => Arc::clone(&kernels.fft_fs_p1_512),
                    _ => unreachable!(),
                };
                let pass2 = fs_pass2_pipeline(kernels, n2).expect("supported fs_p2 radix");
                let mut host_tw = Vec::with_capacity(len);
                for n2_i in 0..n2 {
                    for k1 in 0..n1 {
                        host_tw.push(twiddle_f64(n2_i * k1, len));
                    }
                }
                let twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;
                return Ok(Self {
                    len,
                    ctx,
                    prec,
                    kernels,
                    kind: PlanKind::FourStepWave32(Box::new(FourStepWave32Data {
                        n1,
                        n2,
                        pass1,
                        pass2,
                        tile1,
                        tile2,
                        block1,
                        block2,
                        p_cap1: to_u32(p_cap1)?,
                        p_cap2: to_u32(p_cap2)?,
                        smem1,
                        smem2,
                        twiddles,
                    })),
                    graph_cache: PlanGraphCache::new(),
                    _scalar: PhantomData,
                });
            }
        }

        // 3b. 3-pass 3D-factored Stockham LDS FFT for huge powers of 2 (512K..4M -> 3 global passes!).
        let ts_spec = match len {
            524_288 => Some((128usize, 64usize, 64usize)),
            1_048_576 => Some((128, 128, 64)),
            2_097_152 => Some((128, 128, 128)),
            4_194_304 => Some((256, 128, 128)),
            _ => None,
        };
        if let Some((n1, n2, n3)) = ts_spec {
            let (tile1, block1, p_cap1) = fs_tile_block_pcap(ctx, n1, prec);
            let (tile2, block2, p_cap2) = fs_tile_block_pcap(ctx, n2, prec);
            let (tile3, block3, p_cap3) = fs_tile_block_pcap(ctx, n3, prec);
            let smem1 = p_cap1 * prec.complex_bytes();
            let smem2 = p_cap2 * prec.complex_bytes();
            let smem3 = p_cap3 * prec.complex_bytes();
            if max_smem == 0 || (smem1 <= max_smem && smem2 <= max_smem && smem3 <= max_smem) {
                let pass1 = match n1 {
                    64 => Arc::clone(&kernels.fft_3step_p1_64),
                    128 => Arc::clone(&kernels.fft_3step_p1_128),
                    256 => Arc::clone(&kernels.fft_3step_p1_256),
                    _ => unreachable!(),
                };
                let pass2 = match n2 {
                    64 => Arc::clone(&kernels.fft_3step_p2_64),
                    128 => Arc::clone(&kernels.fft_3step_p2_128),
                    _ => unreachable!(),
                };
                let pass3 = fs_pass2_pipeline(kernels, n3).expect("supported 3-step p3 radix");
                let mut host_a = Vec::with_capacity(n2 * n1);
                for i2 in 0..n2 {
                    for k1 in 0..n1 {
                        host_a.push(twiddle_f64(i2 * k1, n1 * n2));
                    }
                }
                let mut host_b = Vec::with_capacity(n3 * n1);
                for i3 in 0..n3 {
                    for k1 in 0..n1 {
                        host_b.push(twiddle_f64(i3 * k1, len));
                    }
                }
                let mut host_c = Vec::with_capacity(n3 * n2);
                for i3 in 0..n3 {
                    for k2 in 0..n2 {
                        host_c.push(twiddle_f64(i3 * k2, n2 * n3));
                    }
                }
                let tw_a = S::upload_complex_table(ctx, prec, &host_a)?;
                let tw_b = S::upload_complex_table(ctx, prec, &host_b)?;
                let tw_c = S::upload_complex_table(ctx, prec, &host_c)?;
                return Ok(Self {
                    len,
                    ctx,
                    prec,
                    kernels,
                    kind: PlanKind::ThreeStep(Box::new(ThreeStepData {
                        n1,
                        n2,
                        n3,
                        pass1,
                        pass2,
                        pass3,
                        tile1,
                        tile2,
                        tile3,
                        block1,
                        block2,
                        block3,
                        p_cap1: to_u32(p_cap1)?,
                        p_cap2: to_u32(p_cap2)?,
                        p_cap3: to_u32(p_cap3)?,
                        smem1,
                        smem2,
                        smem3,
                        tw_a,
                        tw_b,
                        tw_c,
                    })),
                    graph_cache: PlanGraphCache::new(),
                    _scalar: PhantomData,
                });
            }
        }

        // 4. General 7-smooth lengths: 32-bank conflict-free SoA LDS mixed-radix or global Stockham.
        if let Some(radices) = factor_7_smooth(len) {
            let mut stages = Vec::with_capacity(radices.len());
            let mut host_tw: Vec<(f64, f64)> = Vec::new();
            let mut m = 1usize;

            for radix in radices {
                let r = radix.factor();
                let rm = r * m;
                let q = len / rm;
                let tw_offset = host_tw.len();
                for j in 0..m {
                    for t in 1..r {
                        host_tw.push(twiddle_f64(t * j, rm));
                    }
                }
                stages.push(GpuStage {
                    radix,
                    m,
                    q,
                    tw_offset,
                });
                m = rm;
            }

            let twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;
            let smem_bytes = lds_padded_cap(2 * len) * prec.complex_bytes();
            let wave = ctx.info().wavefront_size.max(32);
            let max_blk = kernels.fft_lds_mixed.max_threads_per_block().min(256) as u32;

            let kind = if len <= prec.lds_mixed_max_len()
                && stages.len() <= MAX_LDS_MIXED_STAGES
                && (max_smem == 0 || smem_bytes <= max_smem)
            {
                let max_bf = stages
                    .iter()
                    .map(|s| len / s.radix.factor())
                    .max()
                    .unwrap_or(1);
                let target = max_bf.min(max_blk as usize) as u32;
                let block_x = target.next_multiple_of(wave).clamp(wave, max_blk.max(wave));
                PlanKind::LdsMixed {
                    stages,
                    twiddles,
                    block_x,
                    smem_bytes,
                }
            } else {
                PlanKind::Stockham { stages, twiddles }
            };

            return Ok(Self {
                len,
                ctx,
                prec,
                kernels,
                kind,
                graph_cache: PlanGraphCache::new(),
                _scalar: PhantomData,
            });
        }

        // 5. Non-7-smooth composite lengths: 4-step Cooley-Tukey.
        if let Some((n1, n2)) = split_composite(len) {
            let plan1 = Box::new(Self::with_context_and_precision(ctx, n1, precision)?);
            let plan2 = Box::new(Self::with_context_and_precision(ctx, n2, precision)?);
            let mut host_tw = Vec::with_capacity(len);
            for i2 in 0..n2 {
                for k1 in 0..n1 {
                    host_tw.push(twiddle_f64(i2 * k1, len));
                }
            }
            let twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;
            return Ok(Self {
                len,
                ctx,
                prec,
                kernels,
                kind: PlanKind::FourStep {
                    n1,
                    n2,
                    plan1,
                    plan2,
                    twiddles,
                },
                graph_cache: PlanGraphCache::new(),
                _scalar: PhantomData,
            });
        }

        // 6. Prime >= 11: Bluestein over smallest 7-smooth length >= 2*len - 1.
        let min_conv = len
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;
        let fft_len = next_fast_len(min_conv);
        if fft_len < min_conv || fft_len == usize::MAX {
            return Err(FftError::SizeOverflow.into());
        }
        let _ = to_u32(fft_len)?;
        let inner = Box::new(Self::with_context_and_precision(ctx, fft_len, precision)?);

        let chirp_host: Vec<(f64, f64)> = (0..len).map(|i| bluestein_chirp_f64(i, len)).collect();
        let chirp = S::upload_complex_table(ctx, prec, &chirp_host)?;

        let cpu_inner = furrier_core::FftPlan::<f64>::new(fft_len)?;
        let mut kernel_c64 = vec![Complex64::new(0.0, 0.0); fft_len];
        kernel_c64[0] = Complex64::new(1.0, 0.0);
        for m in 1..len {
            let (re, im) = chirp_host[m];
            let c = Complex64::new(re, -im);
            kernel_c64[m] = c;
            kernel_c64[fft_len - m] = c;
        }
        cpu_inner.forward_in_place(&mut kernel_c64)?;
        let inv_m = 1.0 / (fft_len as f64);
        let kernel_host: Vec<(f64, f64)> = kernel_c64
            .iter()
            .map(|z| (z.re * inv_m, z.im * inv_m))
            .collect();
        let kernel_fft_scaled = S::upload_complex_table(ctx, prec, &kernel_host)?;

        Ok(Self {
            len,
            ctx,
            prec,
            kernels,
            kind: PlanKind::Bluestein {
                fft_len,
                chirp,
                kernel_fft_scaled,
                inner,
            },
            graph_cache: PlanGraphCache::new(),
            _scalar: PhantomData,
        })
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.ctx
    }

    /// Return `true` if this plan executes in ~48-bit `ds_float2` precision on the GPU.
    #[must_use]
    #[inline]
    pub fn uses_double_single(&self) -> bool {
        self.prec == GpuPrecision::DoubleSingle
    }

    /// Return `true` if this plan executes in native IEEE-754 `FP64` precision on the GPU.
    #[must_use]
    #[inline]
    pub fn uses_native_fp64(&self) -> bool {
        self.prec == GpuPrecision::Fp64
    }

    /// Return `true` if this plan uses multiple kernel launches (benefiting from `HipGraph` replay).
    #[must_use]
    #[inline]
    pub fn is_multi_pass(&self) -> bool {
        matches!(
            self.kind,
            PlanKind::FourStepWave32(_)
                | PlanKind::ThreeStep(_)
                | PlanKind::Stockham { .. }
                | PlanKind::FourStep { .. }
                | PlanKind::Bluestein { .. }
        )
    }

    #[inline]
    pub(crate) fn gpu_precision(&self) -> GpuPrecision {
        self.prec
    }

    #[inline]
    pub(crate) fn kernels(&self) -> &'static PrecisionKernels {
        self.kernels
    }

    /// If this plan uses `Wave32Lds` (`1024`, `2048`, or `4096` FP32), return its
    /// precomputed final-stage twiddle buffer for fused RFFT/IRFFT.
    pub(crate) fn wave32_lds_twiddles(&self) -> Option<&HipBuffer> {
        match &self.kind {
            PlanKind::Wave32Lds { twiddles, .. } => Some(twiddles),
            _ => None,
        }
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, HipFftError> {
        if batch == 0 {
            return Ok(0);
        }
        let cbytes = self.prec.complex_bytes();
        match &self.kind {
            PlanKind::Trivial
            | PlanKind::Wave32Small { .. }
            | PlanKind::Wave32Lds { .. }
            | PlanKind::LdsMixed { .. } => Ok(0),
            PlanKind::FourStepWave32(_) | PlanKind::ThreeStep(_) | PlanKind::Stockham { .. } => {
                let raw = batch
                    .checked_mul(self.len)
                    .and_then(|v| v.checked_mul(cbytes))
                    .ok_or(FftError::SizeOverflow)?;
                checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow.into())
            }
            PlanKind::FourStep {
                n1,
                n2,
                plan1,
                plan2,
                ..
            } => {
                let raw = batch
                    .checked_mul(self.len)
                    .and_then(|v| v.checked_mul(cbytes))
                    .ok_or(FftError::SizeOverflow)?;
                let trans =
                    checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let b1 = batch.checked_mul(*n2).ok_or(FftError::SizeOverflow)?;
                let b2 = batch.checked_mul(*n1).ok_or(FftError::SizeOverflow)?;
                let inner = plan1
                    .checked_scratch_bytes(b1)?
                    .max(plan2.checked_scratch_bytes(b2)?);
                trans
                    .checked_add(inner)
                    .ok_or(FftError::SizeOverflow.into())
            }
            PlanKind::Bluestein { fft_len, inner, .. } => {
                let raw = batch
                    .checked_mul(*fft_len)
                    .and_then(|v| v.checked_mul(cbytes))
                    .ok_or(FftError::SizeOverflow)?;
                let padded =
                    checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_bytes = inner.checked_scratch_bytes(batch)?;
                padded
                    .checked_add(inner_bytes)
                    .ok_or(FftError::SizeOverflow.into())
            }
        }
    }

    /// Required VRAM scratch buffer size in bytes for a batch of `batch` transforms.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Enqueue all GPU passes onto `target` (either a live [`HipFlight`] or fallback recorder).
    ///
    /// # Safety
    /// Caller must ensure `data_buf` and `scratch_buf` have sufficient capacity, do not overlap
    /// unlawfully, and remain alive until execution completes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_passes_target(
        &self,
        target: &mut DispatchTarget<'_>,
        data_buf: &HipBuffer,
        data_offset: usize,
        scratch_buf: Option<&HipBuffer>,
        scratch_offset: usize,
        batch: usize,
        inverse: bool,
        scale: f64,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let n_u32 = to_u32(self.len)?;
        let batch_u32 = to_u32(batch)?;
        let inv_u32 = u32::from(inverse);
        let total = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        let total_u32 = to_u32(total)?;
        let (scale_hi, scale_lo, scale_f64) = S::scale_components(scale);
        let need_scale = !is_unit_scale(scale);
        let cbytes = self.prec.complex_bytes();

        match &self.kind {
            PlanKind::Trivial => {
                if need_scale {
                    let params = ScaleCopyParams {
                        count: total_u32,
                        _pad0: 0,
                        scale_hi,
                        scale_lo,
                        scale_f64,
                    };
                    // SAFETY: Caller guarantees buffer bounds and lifetimes.
                    unsafe {
                        target.launch_1d(
                            &self.kernels.scale_copy,
                            &[(data_buf, data_offset), (data_buf, data_offset)],
                            &params,
                            total,
                        )?;
                    }
                }
                Ok(())
            }

            PlanKind::Wave32Small {
                pipeline,
                ffts_per_blk,
                block_x,
                p_cap,
                smem_bytes,
            } => {
                let grid_x = batch_u32.div_ceil(*ffts_per_blk);
                let params = Wave32FftParams {
                    n: n_u32,
                    batch: batch_u32,
                    inverse: inv_u32,
                    p_cap: *p_cap,
                    scale_hi,
                    scale_lo,
                    scale_f64,
                };
                // SAFETY: Caller guarantees buffer bounds and lifetimes.
                unsafe {
                    target.launch_explicit(
                        pipeline,
                        &[(data_buf, data_offset)],
                        &params,
                        Dim3::new_1d(grid_x),
                        Dim3::new_1d(*block_x),
                        *smem_bytes,
                    )?;
                }
                Ok(())
            }

            PlanKind::Wave32Lds {
                pipeline,
                twiddles,
                ffts_per_blk,
                block_x,
                p_cap,
                smem_bytes,
            } => {
                let grid_x = batch_u32.div_ceil(*ffts_per_blk);
                let params = Wave32FftParams {
                    n: n_u32,
                    batch: batch_u32,
                    inverse: inv_u32,
                    p_cap: *p_cap,
                    scale_hi,
                    scale_lo,
                    scale_f64,
                };
                // SAFETY: `twiddles` lives in `self`; `data_buf` and `smem_bytes` validated.
                unsafe {
                    target.launch_explicit(
                        pipeline,
                        &[(data_buf, data_offset), (twiddles, 0)],
                        &params,
                        Dim3::new_1d(grid_x),
                        Dim3::new_1d(*block_x),
                        *smem_bytes,
                    )?;
                }
                Ok(())
            }

            PlanKind::FourStepWave32(fs) => {
                let FourStepWave32Data {
                    n1,
                    n2,
                    pass1,
                    pass2,
                    tile1,
                    tile2,
                    block1,
                    block2,
                    p_cap1,
                    p_cap2,
                    smem1,
                    smem2,
                    twiddles,
                } = fs.as_ref();
                let scratch = scratch_buf.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch buffer for 2-pass 4-step FFT".into(),
                    })
                })?;
                let p1_params = FourStepPassParams {
                    n1: to_u32(*n1)?,
                    n2: to_u32(*n2)?,
                    batch: batch_u32,
                    inverse: inv_u32,
                    p_cap: *p_cap1,
                    need_scale: 0,
                    scale_hi: 1.0,
                    scale_lo: 0.0,
                    scale_f64: 1.0,
                };
                let p2_params = FourStepPassParams {
                    n1: to_u32(*n1)?,
                    n2: to_u32(*n2)?,
                    batch: batch_u32,
                    inverse: inv_u32,
                    p_cap: *p_cap2,
                    need_scale: u32::from(need_scale),
                    scale_hi,
                    scale_lo,
                    scale_f64,
                };
                let gx1 = to_u32(n2.div_ceil(*tile1))?;
                let gx2 = to_u32(n1.div_ceil(*tile2))?;
                // SAFETY: `data_buf` and `scratch` are disjoint, sized for `batch * len` complexes.
                unsafe {
                    target.launch_explicit(
                        pass1,
                        &[
                            (data_buf, data_offset),
                            (scratch, scratch_offset),
                            (twiddles, 0),
                        ],
                        &p1_params,
                        Dim3::new_2d(gx1, batch_u32),
                        Dim3::new_1d(*block1),
                        *smem1,
                    )?;
                    target.launch_explicit(
                        pass2,
                        &[(scratch, scratch_offset), (data_buf, data_offset)],
                        &p2_params,
                        Dim3::new_2d(gx2, batch_u32),
                        Dim3::new_1d(*block2),
                        *smem2,
                    )?;
                }
                Ok(())
            }

            PlanKind::ThreeStep(ts) => {
                let ThreeStepData {
                    n1,
                    n2,
                    n3,
                    pass1,
                    pass2,
                    pass3,
                    tile1,
                    tile2,
                    tile3,
                    block1,
                    block2,
                    block3,
                    p_cap1,
                    p_cap2,
                    p_cap3,
                    smem1,
                    smem2,
                    smem3,
                    tw_a,
                    tw_b,
                    tw_c,
                } = ts.as_ref();
                let scratch = scratch_buf.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch buffer for 3-step FFT".into(),
                    })
                })?;
                let n1_u32 = to_u32(*n1)?;
                let n2_u32 = to_u32(*n2)?;
                let n3_u32 = to_u32(*n3)?;
                let n23 = n2.checked_mul(*n3).ok_or(FftError::SizeOverflow)?;
                let n31 = n3.checked_mul(*n1).ok_or(FftError::SizeOverflow)?;
                let n12 = n1.checked_mul(*n2).ok_or(FftError::SizeOverflow)?;
                let p1_params = ThreeStepP1Params {
                    n1: n1_u32,
                    n2: n2_u32,
                    n3: n3_u32,
                    batch: batch_u32,
                    inverse: inv_u32,
                    p_cap: *p_cap1,
                };
                let p2_params = ThreeStepP2Params {
                    n1: n1_u32,
                    n2: n2_u32,
                    n3: n3_u32,
                    batch: batch_u32,
                    inverse: inv_u32,
                    p_cap: *p_cap2,
                };
                let p3_params = FourStepPassParams {
                    n1: to_u32(n12)?,
                    n2: n3_u32,
                    batch: batch_u32,
                    inverse: inv_u32,
                    p_cap: *p_cap3,
                    need_scale: u32::from(need_scale),
                    scale_hi,
                    scale_lo,
                    scale_f64,
                };
                let gx1 = to_u32(n23.div_ceil(*tile1))?;
                let gx2 = to_u32(n31.div_ceil(*tile2))?;
                let gx3 = to_u32(n12.div_ceil(*tile3))?;
                // SAFETY: `data_buf` and `scratch` are disjoint, sized for `batch * len` complexes;
                // Pass 3 (`fft_fs_p2_*`) reads and writes disjoint column tiles safely in-place.
                unsafe {
                    target.launch_explicit(
                        pass1,
                        &[
                            (data_buf, data_offset),
                            (scratch, scratch_offset),
                            (tw_a, 0),
                            (tw_b, 0),
                        ],
                        &p1_params,
                        Dim3::new_2d(gx1, batch_u32),
                        Dim3::new_1d(*block1),
                        *smem1,
                    )?;
                    target.launch_explicit(
                        pass2,
                        &[
                            (scratch, scratch_offset),
                            (data_buf, data_offset),
                            (tw_c, 0),
                        ],
                        &p2_params,
                        Dim3::new_2d(gx2, batch_u32),
                        Dim3::new_1d(*block2),
                        *smem2,
                    )?;
                    target.launch_explicit(
                        pass3,
                        &[(data_buf, data_offset), (data_buf, data_offset)],
                        &p3_params,
                        Dim3::new_2d(gx3, batch_u32),
                        Dim3::new_1d(*block3),
                        *smem3,
                    )?;
                }
                Ok(())
            }

            PlanKind::LdsMixed {
                stages,
                twiddles,
                block_x,
                smem_bytes,
            } => {
                let mut radices = [0u32; MAX_LDS_MIXED_STAGES];
                let mut ms = [0u32; MAX_LDS_MIXED_STAGES];
                let mut qs = [0u32; MAX_LDS_MIXED_STAGES];
                let mut tw_offsets = [0u32; MAX_LDS_MIXED_STAGES];
                for (i, st) in stages.iter().enumerate() {
                    radices[i] = st.radix.factor() as u32;
                    ms[i] = st.m as u32;
                    qs[i] = st.q as u32;
                    tw_offsets[i] = st.tw_offset as u32;
                }
                let params = LdsMixedParams {
                    n: n_u32,
                    num_stages: stages.len() as u32,
                    inverse: inv_u32,
                    batch: batch_u32,
                    scale_hi,
                    scale_lo,
                    scale_f64,
                    radices,
                    ms,
                    qs,
                    tw_offsets,
                };
                // SAFETY: `twiddles` lives in `self`; `data_buf` and `smem_bytes` are validated.
                unsafe {
                    target.launch_explicit(
                        &self.kernels.fft_lds_mixed,
                        &[(data_buf, data_offset), (twiddles, 0)],
                        &params,
                        Dim3::new_1d(batch_u32),
                        Dim3::new_1d(*block_x),
                        *smem_bytes,
                    )?;
                }
                Ok(())
            }

            PlanKind::Stockham { stages, twiddles } => {
                let scratch = scratch_buf.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch buffer for Stockham FFT".into(),
                    })
                })?;

                let mut src_is_data = true;
                for st in stages {
                    let pipe = match st.radix {
                        GpuRadix::R2 => &self.kernels.stockham_r2,
                        GpuRadix::R3 => &self.kernels.stockham_r3,
                        GpuRadix::R4 => &self.kernels.stockham_r4,
                        GpuRadix::R5 => &self.kernels.stockham_r5,
                        GpuRadix::R7 => &self.kernels.stockham_r7,
                        GpuRadix::R8 => &self.kernels.stockham_r8,
                    };
                    let (src_b, src_o, dst_b, dst_o) = if src_is_data {
                        (data_buf, data_offset, scratch, scratch_offset)
                    } else {
                        (scratch, scratch_offset, data_buf, data_offset)
                    };
                    let params = StockhamParams {
                        n: n_u32,
                        m: to_u32(st.m)?,
                        q: to_u32(st.q)?,
                        batch: batch_u32,
                        tw_offset: to_u32(st.tw_offset)?,
                        inverse: inv_u32,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    let threads = batch * (self.len / st.radix.factor());
                    // SAFETY: Non-overlapping ping-pong buffers; lifetimes held by caller.
                    unsafe {
                        target.launch_1d(
                            pipe,
                            &[(src_b, src_o), (dst_b, dst_o), (twiddles, 0)],
                            &params,
                            threads,
                        )?;
                    }
                    src_is_data = !src_is_data;
                }

                if !src_is_data {
                    let params = ScaleCopyParams {
                        count: total_u32,
                        _pad0: 0,
                        scale_hi,
                        scale_lo,
                        scale_f64,
                    };
                    // SAFETY: Disjoint buffers covering `total` complex elements.
                    unsafe {
                        target.launch_1d(
                            &self.kernels.scale_copy,
                            &[(scratch, scratch_offset), (data_buf, data_offset)],
                            &params,
                            total,
                        )?;
                    }
                } else if need_scale {
                    let params = ScaleCopyParams {
                        count: total_u32,
                        _pad0: 0,
                        scale_hi,
                        scale_lo,
                        scale_f64,
                    };
                    // SAFETY: Elementwise in-place scale on `data_buf`.
                    unsafe {
                        target.launch_1d(
                            &self.kernels.scale_copy,
                            &[(data_buf, data_offset), (data_buf, data_offset)],
                            &params,
                            total,
                        )?;
                    }
                }
                Ok(())
            }

            PlanKind::FourStep {
                n1,
                n2,
                plan1,
                plan2,
                twiddles,
            } => {
                let scratch = scratch_buf.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch buffer for 4-step FFT".into(),
                    })
                })?;
                let raw = total.checked_mul(cbytes).ok_or(FftError::SizeOverflow)?;
                let trans_span =
                    checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_off = scratch_offset
                    .checked_add(trans_span)
                    .ok_or(FftError::SizeOverflow)?;

                // SAFETY: `scratch[scratch_offset..inner_off]` is disjoint from `data` and
                // `scratch[inner_off..]`.
                unsafe {
                    encode_transpose_target(
                        target,
                        self.kernels,
                        data_buf,
                        data_offset,
                        scratch,
                        scratch_offset,
                        *n1,
                        *n2,
                        batch,
                    )?;
                    let b1 = batch.checked_mul(*n2).ok_or(FftError::SizeOverflow)?;
                    plan1.encode_passes_target(
                        target,
                        scratch,
                        scratch_offset,
                        Some(scratch),
                        inner_off,
                        b1,
                        inverse,
                        1.0,
                    )?;
                    let tw_params = FourStepTwiddleParams {
                        total: total_u32,
                        mat_len: n_u32,
                        inverse: inv_u32,
                        _pad0: 0,
                    };
                    target.launch_1d(
                        &self.kernels.four_step_twiddle,
                        &[(scratch, scratch_offset), (twiddles, 0)],
                        &tw_params,
                        total,
                    )?;
                    encode_transpose_target(
                        target,
                        self.kernels,
                        scratch,
                        scratch_offset,
                        data_buf,
                        data_offset,
                        *n2,
                        *n1,
                        batch,
                    )?;
                    let b2 = batch.checked_mul(*n1).ok_or(FftError::SizeOverflow)?;
                    plan2.encode_passes_target(
                        target,
                        data_buf,
                        data_offset,
                        Some(scratch),
                        inner_off,
                        b2,
                        inverse,
                        1.0,
                    )?;
                    encode_transpose_target(
                        target,
                        self.kernels,
                        data_buf,
                        data_offset,
                        scratch,
                        scratch_offset,
                        *n1,
                        *n2,
                        batch,
                    )?;
                    let sc_params = ScaleCopyParams {
                        count: total_u32,
                        _pad0: 0,
                        scale_hi,
                        scale_lo,
                        scale_f64,
                    };
                    target.launch_1d(
                        &self.kernels.scale_copy,
                        &[(scratch, scratch_offset), (data_buf, data_offset)],
                        &sc_params,
                        total,
                    )?;
                }
                Ok(())
            }

            PlanKind::Bluestein {
                fft_len,
                chirp,
                kernel_fft_scaled,
                inner,
            } => {
                let scratch = scratch_buf.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch buffer for Bluestein FFT".into(),
                    })
                })?;
                let m_u32 = to_u32(*fft_len)?;
                let total_m = batch.checked_mul(*fft_len).ok_or(FftError::SizeOverflow)?;
                let _ = to_u32(total_m)?;
                let raw_m = total_m.checked_mul(cbytes).ok_or(FftError::SizeOverflow)?;
                let padded_span =
                    checked_align_up(raw_m, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_off = scratch_offset
                    .checked_add(padded_span)
                    .ok_or(FftError::SizeOverflow)?;

                let b_params = BluesteinParams {
                    n: n_u32,
                    m: m_u32,
                    batch: batch_u32,
                    inverse: inv_u32,
                    scale_hi,
                    scale_lo,
                    scale_f64,
                };

                // SAFETY: `scratch[scratch_offset..inner_off]` holds the padded batch of length
                // `fft_len`, disjoint from `data` and `scratch[inner_off..]`.
                unsafe {
                    target.launch_1d(
                        &self.kernels.bluestein_prep,
                        &[
                            (data_buf, data_offset),
                            (scratch, scratch_offset),
                            (chirp, 0),
                        ],
                        &b_params,
                        total_m,
                    )?;
                    inner.encode_passes_target(
                        target,
                        scratch,
                        scratch_offset,
                        Some(scratch),
                        inner_off,
                        batch,
                        false,
                        1.0,
                    )?;
                    target.launch_1d(
                        &self.kernels.bluestein_mul,
                        &[(scratch, scratch_offset), (kernel_fft_scaled, 0)],
                        &b_params,
                        total_m,
                    )?;
                    inner.encode_passes_target(
                        target,
                        scratch,
                        scratch_offset,
                        Some(scratch),
                        inner_off,
                        batch,
                        true,
                        1.0,
                    )?;
                    target.launch_1d(
                        &self.kernels.bluestein_finish,
                        &[
                            (scratch, scratch_offset),
                            (data_buf, data_offset),
                            (chirp, 0),
                        ],
                        &b_params,
                        total,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Enqueue all GPU passes for `batch` transforms in-place on `data_buf[data_offset..]`
    /// onto `flight`.
    ///
    /// # Safety
    /// Caller must ensure `data_buf` and `scratch_buf` have sufficient capacity, do not overlap
    /// unlawfully, and remain alive until `flight.synchronize()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_passes(
        &self,
        flight: &HipFlight,
        data_buf: &HipBuffer,
        data_offset: usize,
        scratch_buf: Option<&HipBuffer>,
        scratch_offset: usize,
        batch: usize,
        inverse: bool,
        scale: f64,
    ) -> Result<(), HipFftError> {
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Caller guarantees buffer bounds and lifetimes through `flight.synchronize()`.
        unsafe {
            self.encode_passes_target(
                &mut target,
                data_buf,
                data_offset,
                scratch_buf,
                scratch_offset,
                batch,
                inverse,
                scale,
            )
        }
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
        if !data.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: data.len(),
            }
            .into());
        }
        let batch = data.len() / self.len;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);
        let data_bytes = data
            .len()
            .checked_mul(self.prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(batch)?;

        let (flight, pin, dev, scratch) = ws.acquire_inplace(data_bytes, scratch_bytes)?;
        S::pack_complex_pinned(self.prec, data, pin);

        flight.record_start()?;
        // SAFETY: `pin`, `dev`, and `scratch` live across the synchronized flight below.
        unsafe {
            flight.upload_async(pin, dev, data_bytes)?;
            self.encode_passes(flight, dev, 0, scratch.as_deref(), 0, batch, inverse, scale)?;
            flight.download_async(dev, pin, data_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(self.prec, pin, data);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Execute a single in-place forward 1D FFT using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::LengthMismatch`) if `buf.len() != self.len()`,
    /// or [`HipFftError::Hip`] on HIP execution failure.
    pub fn forward_with(
        &self,
        buf: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if buf.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buf.len(),
            }
            .into());
        }
        self.execute_batch_internal(buf, Direction::Forward, Normalization::Unnormalized, ws)
    }

    /// Execute a single in-place unnormalized inverse 1D FFT using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `buf.len() != self.len()`, or [`HipFftError::Hip`].
    pub fn inverse_with(
        &self,
        buf: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if buf.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buf.len(),
            }
            .into());
        }
        self.execute_batch_internal(buf, Direction::Inverse, Normalization::Unnormalized, ws)
    }

    /// Execute a single in-place normalized (`1 / N`) inverse 1D FFT using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `buf.len() != self.len()`, or [`HipFftError::Hip`].
    pub fn inverse_normalized_with(
        &self,
        buf: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if buf.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buf.len(),
            }
            .into());
        }
        self.execute_batch_internal(buf, Direction::Inverse, Normalization::Normalized, ws)
    }

    /// Execute a single allocating forward 1D FFT returning a new `Vec<Complex<S>>`
    /// (matching [`furrier_core::FftPlan::forward`] and `MetalFftPlan::forward`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `input.len() != self.len()`, or [`HipFftError::Hip`].
    pub fn forward(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, HipFftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            }
            .into());
        }

        let mut out = input.to_vec();
        self.forward_in_place(&mut out)?;
        Ok(out)
    }

    /// Execute a single allocating unnormalized inverse 1D FFT returning a new `Vec<Complex<S>>`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `input.len() != self.len()`, or [`HipFftError::Hip`].
    pub fn inverse(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, HipFftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            }
            .into());
        }

        let mut out = input.to_vec();
        self.inverse_in_place(&mut out)?;
        Ok(out)
    }

    /// Execute a single allocating normalized (`1 / N`) inverse 1D FFT returning a new `Vec<Complex<S>>`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `input.len() != self.len()`, or [`HipFftError::Hip`].
    pub fn inverse_normalized(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, HipFftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            }
            .into());
        }

        let mut out = input.to_vec();
        self.inverse_normalized_in_place(&mut out)?;
        Ok(out)
    }

    /// Execute a single in-place forward 1D FFT (allocating a temporary arena-backed workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_in_place(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.forward_with(buf, &mut ws)
    }

    /// Execute a single in-place unnormalized inverse 1D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_in_place(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_with(buf, &mut ws)
    }

    /// Execute a single in-place normalized (`1 / N`) inverse 1D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_in_place(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_normalized_with(buf, &mut ws)
    }

    /// Execute a contiguous batch of 1D FFTs in-place with explicit [`Direction`] and
    /// [`Normalization`] using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::BatchLengthMismatch`) if `batch_data.len()` is
    /// not a multiple of `self.len()`, or [`HipFftError::Hip`].
    pub fn process_batch_with(
        &self,
        batch_data: &mut [Complex<S>],
        dir: Direction,
        norm: Normalization,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.execute_batch_internal(batch_data, dir, norm, ws)
    }

    /// Execute a contiguous batch of forward 1D FFTs in-place using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::BatchLengthMismatch`) if `batch_data.len()` is
    /// not a multiple of `self.len()`, or [`HipFftError::Hip`].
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

    /// Execute a contiguous batch of unnormalized inverse 1D FFTs in-place using a [`HipWorkspace`].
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

    /// Execute a contiguous batch of normalized (`1 / N`) inverse 1D FFTs in-place using a [`HipWorkspace`].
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

    /// Execute a contiguous batch of forward 1D FFTs in-place.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_batch(&self, batch_data: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.forward_batch_with(batch_data, &mut ws)
    }

    /// Execute a contiguous batch of unnormalized inverse 1D FFTs in-place.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_batch(&self, batch_data: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_batch_with(batch_data, &mut ws)
    }

    /// Execute a contiguous batch of normalized (`1 / N`) inverse 1D FFTs in-place.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_batch(
        &self,
        batch_data: &mut [Complex<S>],
    ) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_normalized_batch_with(batch_data, &mut ws)
    }

    /// Execute a large batch of 1D FFTs via a 3-stream triple-buffered pinned-host
    /// [`cauldrun_hip::HipTripleBufferedPipeline`] pooled in `ws`, overlapping H2D upload, GPU compute, D2H
    /// download, and host packing/unpacking across chunks of `chunk_batch` transforms.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_batch_streaming_with(
        &self,
        batch_data: &mut [Complex<S>],
        chunk_batch: usize,
        ws: &mut HipWorkspace,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        self.execute_batch_streaming_with(
            batch_data,
            Direction::Forward,
            Normalization::Unnormalized,
            chunk_batch,
            ws,
        )
    }

    /// Execute a large batch of normalized inverse 1D FFTs via a 3-stream triple-buffered
    /// pinned-host [`cauldrun_hip::HipTripleBufferedPipeline`] pooled in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_batch_streaming_with(
        &self,
        batch_data: &mut [Complex<S>],
        chunk_batch: usize,
        ws: &mut HipWorkspace,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        self.execute_batch_streaming_with(
            batch_data,
            Direction::Inverse,
            Normalization::Normalized,
            chunk_batch,
            ws,
        )
    }

    /// Execute a large batch of 1D FFTs via a 3-stream triple-buffered pinned-host
    /// [`cauldrun_hip::HipTripleBufferedPipeline`] (convenience wrapper allocating a temporary workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_batch_streaming(
        &self,
        batch_data: &mut [Complex<S>],
        chunk_batch: usize,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.forward_batch_streaming_with(batch_data, chunk_batch, &mut ws)
    }

    /// Execute a large batch of normalized inverse 1D FFTs via a 3-stream triple-buffered
    /// pinned-host [`cauldrun_hip::HipTripleBufferedPipeline`] (convenience wrapper allocating a workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_batch_streaming(
        &self,
        batch_data: &mut [Complex<S>],
        chunk_batch: usize,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_normalized_batch_streaming_with(batch_data, chunk_batch, &mut ws)
    }

    fn execute_batch_streaming_with(
        &self,
        batch_data: &mut [Complex<S>],
        dir: Direction,
        norm: Normalization,
        chunk_batch: usize,
        ws: &mut HipWorkspace,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        if batch_data.is_empty() {
            return Ok(HipPipelineTelemetry::default());
        }
        if !batch_data.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: batch_data.len(),
            }
            .into());
        }
        let total_batch = batch_data.len() / self.len;
        let chunk = chunk_batch.max(1).min(total_batch);
        let num_chunks = total_batch.div_ceil(chunk);
        let cbytes = self.prec.complex_bytes();
        let max_bytes = chunk
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(cbytes))
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(chunk)?;

        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);

        let (pipe, scratch) = ws.acquire_streaming(max_bytes, max_bytes, scratch_bytes)?;
        let len = self.len;
        let prec = self.prec;
        let data_ptr = batch_data.as_mut_ptr();
        let data_len = batch_data.len();

        let telemetry = pipe.run_batches(
            num_chunks,
            |c_idx, pin_in| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                let off = b0 * len;
                let elems = cur_b * len;
                debug_assert!(off + elems <= data_len);
                // SAFETY: `run_batches` invokes `fill_input` and `consume_output` sequentially on
                // the calling thread in strict FIFO order (`fill_input(c)` completes before
                // `consume_output(c)` begins), and chunks `[off..off+elems]` are pairwise disjoint.
                let src = unsafe { std::slice::from_raw_parts(data_ptr.add(off), elems) };
                S::pack_complex_pinned(prec, src, pin_in);
                Ok(elems * cbytes)
            },
            |c_idx, compute_flight, dev_in, dev_out| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                let bytes = cur_b * len * cbytes;
                // SAFETY: `dev_in`, `dev_out`, and `scratch` are disjoint and live across the
                // compute stream until `HipTripleBufferedPipeline` drains all slots.
                unsafe {
                    compute_flight.copy_device_async(dev_in, dev_out, bytes)?;
                    self.encode_passes(
                        compute_flight,
                        dev_out,
                        0,
                        scratch.as_deref(),
                        0,
                        cur_b,
                        inverse,
                        scale,
                    )
                    .map_err(|e| match e {
                        HipFftError::Hip(h) => h,
                        other => HipError::InvalidArgument {
                            message: other.to_string(),
                        },
                    })?;
                }
                Ok(bytes)
            },
            |c_idx, pin_out, out_bytes| {
                let b0 = c_idx * chunk;
                let off = b0 * len;
                let elems = out_bytes / cbytes;
                debug_assert!(off + elems <= data_len);
                // SAFETY: `fill_input(c_idx)` already finished copying chunk `c_idx` into pinned
                // staging; no other reference aliases `[off..off+elems]`.
                let dst = unsafe { std::slice::from_raw_parts_mut(data_ptr.add(off), elems) };
                S::unpack_complex_pinned(prec, pin_out, dst);
                Ok(())
            },
        )?;
        Ok(telemetry)
    }

    fn validate_device_buffers(
        &self,
        data: &HipBuffer,
        scratch: Option<&HipBuffer>,
        batch: usize,
        op: &str,
    ) -> Result<(), HipFftError> {
        let need_data = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(self.prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        if data.logical_bytes() < need_data {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipFftPlan::{op} data buffer too small ({} < {need_data})",
                    data.logical_bytes()
                ),
            }
            .into());
        }
        let need_scratch = self.checked_scratch_bytes(batch)?;
        if need_scratch > 0 {
            let avail = scratch.map_or(0, HipBuffer::logical_bytes);
            if avail < need_scratch {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipFftPlan::{op} scratch buffer too small ({avail} < {need_scratch})"
                    ),
                }
                .into());
            }
        }
        Ok(())
    }

    /// Asynchronously enqueue `batch` transforms in-place on VRAM `data` onto `flight` without
    /// synchronizing.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if `data` or `scratch` is too small or launch fails.
    ///
    /// # Safety
    /// Caller must keep `self`, `data`, and `scratch` alive and race-free until `flight`
    /// synchronizes.
    pub unsafe fn enqueue_device(
        &self,
        data: &mut HipBuffer,
        scratch: Option<&mut HipBuffer>,
        batch: usize,
        dir: Direction,
        norm: Normalization,
        flight: &HipFlight,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        self.validate_device_buffers(data, scratch.as_deref(), batch, "enqueue_device")?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);
        // SAFETY: Caller guarantees buffer lifetimes through `flight` completion; sizes verified above.
        unsafe {
            self.encode_passes(
                flight,
                data,
                0,
                scratch.as_deref(),
                0,
                batch,
                inverse,
                scale,
            )
        }
    }

    /// Record `batch` in-place 1D complex FFTs into a composable [`HipFftGraph`], automatically
    /// aliasing transient scratch memory across graph steps when [`HipGraphScratch::Auto`] is used.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on overflow, or [`HipFftError::Hip`] if buffer sizes are
    /// insufficient or operands belong to a different graph.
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
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(self.prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        if data_buf.logical_bytes() < need_data {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipFftPlan::encode_device data buffer too small ({} < {need_data})",
                    data_buf.logical_bytes()
                ),
            }
            .into());
        }
        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_buf =
            graph.resolve_scratch(scratch.into(), need_scratch, &[data_buf], "HipFftPlan")?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);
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
            // SAFETY: Graph lifetime `'b` guarantees `self`, external buffers, and arena stay alive.
            unsafe {
                self.encode_passes_target(target, d_buf, d_off, s_buf, s_off, batch, inverse, scale)
            }
        });
        Ok(())
    }

    /// Capture the full GPU FFT dispatch DAG (single-pass or multi-pass) over persistent VRAM
    /// buffers into a replayable [`HipCapturedPlan`] (`HipGraphExec` with automatic non-graph
    /// fallback).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if `data` or `scratch` is too small or graph capture fails.
    pub fn capture_device_graph(
        &self,
        data: &HipBuffer,
        scratch: Option<&HipBuffer>,
        batch: usize,
        dir: Direction,
        norm: Normalization,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_buffers(data, scratch, batch, "capture_device_graph")?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);
        HipCapturedPlan::capture(self.ctx, |target| {
            // SAFETY: Caller upholds lifetime of `self`, `data`, and `scratch` across launches.
            unsafe { self.encode_passes_target(target, data, 0, scratch, 0, batch, inverse, scale) }
        })
    }

    /// Execute `batch` transforms directly in-place on device-resident VRAM `data` (zero PCIe DMA),
    /// automatically accelerating repeated multi-pass calls via an internal `HipGraphExec` cache
    /// when `ctx.supports_graphs()` is `true`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] (`HipError::InvalidArgument`) if `data` or `scratch` is too
    /// small for `batch`, or if kernel launch / synchronization fails.
    pub fn process_device(
        &self,
        data: &mut HipBuffer,
        scratch: Option<&mut HipBuffer>,
        batch: usize,
        dir: Direction,
        norm: Normalization,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }
        self.validate_device_buffers(data, scratch.as_deref(), batch, "process_device")?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);
        let scratch_ref = scratch.as_deref();

        // Auto-cache in HipGraphExec only for high-node-count plans (>= 4 launches: Stockham,
        // non-7-smooth FourStep, Bluestein); 1-3 pass fast paths launch directly on `flight` to
        // avoid ROCm per-graph AQL barrier overhead on short dispatches.
        if matches!(
            self.kind,
            PlanKind::Stockham { .. } | PlanKind::FourStep { .. } | PlanKind::Bluestein { .. }
        ) {
            let key = GraphCacheKey::from_3(
                1,
                batch,
                data.device_addr(),
                scratch_ref.map_or(0, HipBuffer::device_addr),
                0,
                (u64::from(inverse) << 2) | crate::graph::norm_tag(norm),
            );
            // SAFETY: `self`, `data`, and `scratch_ref` are actively borrowed and exclusively
            // held through `launch_or_capture_sync`'s internal `synchronize()`.
            if let Some(ms) = unsafe {
                self.graph_cache
                    .launch_or_capture_sync(self.ctx, flight, key, |cap_flight| {
                        self.encode_passes(
                            cap_flight,
                            data,
                            0,
                            scratch_ref,
                            0,
                            batch,
                            inverse,
                            scale,
                        )
                    })?
            } {
                return Ok(ms);
            }
        }

        flight.record_start()?;
        // SAFETY: `&mut HipBuffer` proofs guarantee exclusivity and disjointness; buffer sizes
        // were verified above and `flight.synchronize()` completes before returning.
        unsafe {
            self.encode_passes(flight, data, 0, scratch_ref, 0, batch, inverse, scale)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }
}
