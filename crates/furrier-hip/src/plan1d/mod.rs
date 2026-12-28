//! Generic 1D & batched AMD HIP GPU complex FFT plan (`HipFftPlan<f32>` for FP32,
//! `HipFftPlan<f64>` for ~48-bit `ds_float2` on RDNA or native `FP64` on CDNA).
//!
//! Optimized for AMD RDNA 4 (`gfx1201`) with `wave32` `__shfl_xor`/`__shfl` intra-wavefront
//! butterflies, 32-bank conflict-free SoA `64 KiB` LDS padding (`pad32`), fused 2-pass 4-step
//! FFTs up to `N = 65536`, hardware `HipGraph` capture/replay for multi-pass plans, and
//! triple-buffered pinned-host streaming via [`cauldrun_hip::HipTripleBufferedPipeline`].
#![deny(unsafe_op_in_unsafe_fn)]

mod build;
mod device;
mod encode;
mod helpers;
mod host;

pub(crate) use helpers::{
    GpuRadix, GpuStage, SUB_BUFFER_ALIGN, checked_align_up, encode_transpose_real_target,
    encode_transpose_target, factor_7_smooth, fs_pass2_pipeline, fs_tile_block_pcap, is_unit_scale,
    to_u32, twiddle_f64,
};

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use cauldrun_hip::{HipBuffer, HipContext, HipPipeline};
use furrier_core::FftError;

use crate::HipFftError;
use crate::graph::PlanGraphCache;
use crate::kernels::{GpuPrecision, PrecisionKernels};
use crate::scalar::HipScalar;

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
/// Execution strategy (all passes enqueued asynchronously onto a single [`cauldrun_hip::HipFlight`] or captured
/// into a replayable [`crate::HipCapturedPlan`]):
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
}
