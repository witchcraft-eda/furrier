//! Generic 1D & batched AMD HIP GPU real-to-complex (`RFFT`) and complex-to-real (`IRFFT`) plan.
//!
//! Even power-of-2 lengths `N = 1024..8192` (`f32`) / `1024..4096` (`f64`) run as a **single
//! fused `wave32` + 32-bank conflict-free SoA `64 KiB` LDS kernel** (zero global scratch, read-only
//! input). Larger even lengths use zero-copy `N/2`-complex packing with 2-pass 4-step FFTs and
//! `HipGraph` replay; odd lengths promote to length `N` and slice/expand on GPU.
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use broomstick_complex::Complex;
use broomstick_core::Float;
use cauldrun_hip::{
    Dim3, HipBuffer, HipContext, HipError, HipFlight, HipPipeline, HipPipelineTelemetry,
};
use furrier_core::{Direction, FftError, Normalization};

use crate::HipFftError;
use crate::graph::{
    DispatchTarget, GraphCacheKey, HipCapturedPlan, HipFftGraph, HipGraphBuffer, HipGraphScratch,
    PlanGraphCache,
};
use crate::kernels::{
    GpuPrecision, PrecisionKernels, RfftParams, RfftWave32Params, ScaleCopyParams, lds_padded_cap,
};
use crate::plan1d::{HipFftPlan, SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

struct FusedRfftSpec {
    pipeline: Arc<HipPipeline>,
    ffts_per_blk: u32,
    block_x: u32,
    p_cap: u32,
    smem_bytes: usize,
}

enum HipRfftInner<S: HipScalar> {
    Trivial,
    Even {
        half: usize,
        half_plan: HipFftPlan<S>,
        half_twiddles: HipBuffer,
        fused_fwd: Option<FusedRfftSpec>,
        fused_inv: Option<FusedRfftSpec>,
    },
    Odd {
        full_plan: HipFftPlan<S>,
    },
}

/// AMD HIP GPU 1D & batched real-to-complex (`RFFT`) and complex-to-real (`IRFFT`) plan.
///
/// Maps `batch * N` real samples to `batch * (N / 2 + 1)` Hermitian complex frequency bins
/// (and back). Generic over [`HipScalar`] (`f32` native FP32 or `f64` ~48-bit `ds_float2` /
/// auto-CDNA `FP64`).
pub struct HipRfftPlan<S: HipScalar> {
    len: usize,
    ctx: &'static HipContext,
    prec: GpuPrecision,
    kernels: &'static PrecisionKernels,
    inner: HipRfftInner<S>,
    graph_cache: PlanGraphCache,
    _scalar: PhantomData<S>,
}

impl<S: HipScalar> fmt::Debug for HipRfftPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipRfftPlan")
            .field("scalar", &S::LABEL)
            .field("precision", &self.prec)
            .field("len", &self.len)
            .field("spectrum_len", &self.spectrum_len())
            .finish()
    }
}

impl<S: HipScalar> HipRfftPlan<S> {
    /// Construct a GPU real-to-complex FFT plan for length `len >= 1` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::ZeroLength`) if `len == 0`,
    /// [`HipFftError::ExceedsGpuLimit`] if `len > u32::MAX`, or [`HipFftError::Hip`].
    pub fn new(len: usize) -> Result<Self, HipFftError> {
        Self::with_precision(len, HipFftPrecision::Auto)
    }

    /// Construct a GPU real-to-complex FFT plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(len: usize, precision: HipFftPrecision) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, len, precision)
    }

    /// Construct a GPU real-to-complex FFT plan on a specific [`HipContext`] and [`HipFftPrecision`].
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

        if len == 1 {
            return Ok(Self {
                len,
                ctx,
                prec,
                kernels,
                inner: HipRfftInner::Trivial,
                graph_cache: PlanGraphCache::new(),
                _scalar: PhantomData,
            });
        }

        if len.is_multiple_of(2) {
            let half = len / 2;
            let half_plan = HipFftPlan::<S>::with_context_and_precision(ctx, half, precision)?;
            let host_tw: Vec<(f64, f64)> = (0..half)
                .map(|k| {
                    let angle_pi = (k as f64) / (half as f64);
                    let (s, c) = angle_pi.sin_cos_pi();
                    (c, -s)
                })
                .collect();
            let half_twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;

            // Wire single-pass Stockham/DPP LDS fused RFFT/IRFFT for N = 64..8192 (ALL precisions!).
            let max_smem = ctx.info().shared_mem_per_block;
            let is_rdna4 = ctx.info().is_rdna4();
            let fused_pair = match (half, prec, is_rdna4) {
                (32, GpuPrecision::Fp32, true) => Some((
                    Arc::clone(&kernels.rfft_even_w32_32),
                    Arc::clone(&kernels.irfft_even_w32_32),
                    8u32,
                    256u32,
                    lds_padded_cap(8 * 32),
                )),
                (32, GpuPrecision::Fp32, false) => Some((
                    Arc::clone(&kernels.rfft_even_w32_32),
                    Arc::clone(&kernels.irfft_even_w32_32),
                    32u32,
                    256u32,
                    lds_padded_cap(32 * 32),
                )),
                (32, _, _) => Some((
                    Arc::clone(&kernels.rfft_even_w32_32),
                    Arc::clone(&kernels.irfft_even_w32_32),
                    16,
                    128,
                    lds_padded_cap(16 * 32),
                )),
                (64, GpuPrecision::Fp32, true) => Some((
                    Arc::clone(&kernels.rfft_even_w32_64),
                    Arc::clone(&kernels.irfft_even_w32_64),
                    8,
                    256,
                    lds_padded_cap(8 * 64),
                )),
                (64, GpuPrecision::Fp32, false) => Some((
                    Arc::clone(&kernels.rfft_even_w32_64),
                    Arc::clone(&kernels.irfft_even_w32_64),
                    32,
                    256,
                    lds_padded_cap(32 * 64),
                )),
                (64, _, _) => Some((
                    Arc::clone(&kernels.rfft_even_w32_64),
                    Arc::clone(&kernels.irfft_even_w32_64),
                    16,
                    128,
                    lds_padded_cap(16 * 64),
                )),
                (128, GpuPrecision::Fp32, true) => Some((
                    Arc::clone(&kernels.rfft_even_w32_128),
                    Arc::clone(&kernels.irfft_even_w32_128),
                    8,
                    256,
                    lds_padded_cap(8 * 128),
                )),
                (128, GpuPrecision::Fp32, false) => Some((
                    Arc::clone(&kernels.rfft_even_w32_128),
                    Arc::clone(&kernels.irfft_even_w32_128),
                    16,
                    128,
                    lds_padded_cap(16 * 128),
                )),
                (128, _, _) => Some((
                    Arc::clone(&kernels.rfft_even_w32_128),
                    Arc::clone(&kernels.irfft_even_w32_128),
                    8,
                    128,
                    lds_padded_cap(8 * 128),
                )),
                (256, GpuPrecision::Fp32, true) => Some((
                    Arc::clone(&kernels.rfft_even_w32_256),
                    Arc::clone(&kernels.irfft_even_w32_256),
                    8,
                    256,
                    lds_padded_cap(8 * 256),
                )),
                (256, GpuPrecision::Fp32, false) => Some((
                    Arc::clone(&kernels.rfft_even_w32_256),
                    Arc::clone(&kernels.irfft_even_w32_256),
                    8,
                    128,
                    lds_padded_cap(8 * 256),
                )),
                (256, _, _) => Some((
                    Arc::clone(&kernels.rfft_even_w32_256),
                    Arc::clone(&kernels.irfft_even_w32_256),
                    4,
                    128,
                    lds_padded_cap(4 * 256),
                )),
                (512, GpuPrecision::Fp32, true) => Some((
                    Arc::clone(&kernels.rfft_even_w32_512),
                    Arc::clone(&kernels.irfft_even_w32_512),
                    4,
                    128,
                    lds_padded_cap(4 * 512),
                )),
                (512, GpuPrecision::Fp32, false) => Some((
                    Arc::clone(&kernels.rfft_even_w32_512),
                    Arc::clone(&kernels.irfft_even_w32_512),
                    4,
                    256,
                    lds_padded_cap(4 * 512),
                )),
                (512, _, _) => Some((
                    Arc::clone(&kernels.rfft_even_w32_512),
                    Arc::clone(&kernels.irfft_even_w32_512),
                    2,
                    128,
                    lds_padded_cap(2 * 512),
                )),
                (1024, GpuPrecision::Fp32, _) if half_plan.wave32_lds_twiddles().is_some() => {
                    Some((
                        Arc::clone(&kernels.rfft_even_w32_1024),
                        Arc::clone(&kernels.irfft_even_w32_1024),
                        2,
                        128,
                        lds_padded_cap(2 * 1024),
                    ))
                }
                (1024, _, _) if half_plan.wave32_lds_twiddles().is_some() => Some((
                    Arc::clone(&kernels.rfft_even_w32_1024),
                    Arc::clone(&kernels.irfft_even_w32_1024),
                    1,
                    128,
                    lds_padded_cap(1024),
                )),
                (2048, GpuPrecision::Fp32, _) if half_plan.wave32_lds_twiddles().is_some() => {
                    Some((
                        Arc::clone(&kernels.rfft_even_w32_2048),
                        Arc::clone(&kernels.irfft_even_w32_2048),
                        1,
                        128,
                        lds_padded_cap(2048),
                    ))
                }
                (2048, _, _) if half_plan.wave32_lds_twiddles().is_some() => Some((
                    Arc::clone(&kernels.rfft_even_w32_2048),
                    Arc::clone(&kernels.irfft_even_w32_2048),
                    1,
                    256,
                    lds_padded_cap(2048),
                )),
                (4096, GpuPrecision::Fp32, _) if half_plan.wave32_lds_twiddles().is_some() => {
                    match (
                        kernels.rfft_even_w32_4096.as_ref(),
                        kernels.irfft_even_w32_4096.as_ref(),
                    ) {
                        (Some(f), Some(i)) => {
                            Some((Arc::clone(f), Arc::clone(i), 1, 256, lds_padded_cap(4096)))
                        }
                        _ => None,
                    }
                }
                (4096, _, _) if half_plan.wave32_lds_twiddles().is_some() => match (
                    kernels.rfft_even_w32_4096.as_ref(),
                    kernels.irfft_even_w32_4096.as_ref(),
                ) {
                    (Some(f), Some(i)) => Some((Arc::clone(f), Arc::clone(i), 1, 512, 4096)),
                    _ => None,
                },
                _ => None,
            };

            let (fused_fwd, fused_inv) =
                if let Some((fwd_p, inv_p, ffts_per_blk, block_x, p_cap)) = fused_pair {
                    let smem_bytes = p_cap * prec.complex_bytes();
                    if max_smem == 0 || smem_bytes <= max_smem {
                        let p_cap_u32 = to_u32(p_cap)?;
                        (
                            Some(FusedRfftSpec {
                                pipeline: fwd_p,
                                ffts_per_blk,
                                block_x,
                                p_cap: p_cap_u32,
                                smem_bytes,
                            }),
                            Some(FusedRfftSpec {
                                pipeline: inv_p,
                                ffts_per_blk,
                                block_x,
                                p_cap: p_cap_u32,
                                smem_bytes,
                            }),
                        )
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                };

            Ok(Self {
                len,
                ctx,
                prec,
                kernels,
                inner: HipRfftInner::Even {
                    half,
                    half_plan,
                    half_twiddles,
                    fused_fwd,
                    fused_inv,
                },
                graph_cache: PlanGraphCache::new(),
                _scalar: PhantomData,
            })
        } else {
            let full_plan = HipFftPlan::<S>::with_context_and_precision(ctx, len, precision)?;
            Ok(Self {
                len,
                ctx,
                prec,
                kernels,
                inner: HipRfftInner::Odd { full_plan },
                graph_cache: PlanGraphCache::new(),
                _scalar: PhantomData,
            })
        }
    }

    /// Real transform length `N`.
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

    /// Number of Hermitian complex frequency bins `N / 2 + 1`.
    #[must_use]
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.len / 2 + 1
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

    /// Return `true` if this plan executes forward/inverse RFFT in a single fused `wave32` LDS kernel.
    #[must_use]
    #[inline]
    pub fn uses_fused_lds(&self) -> bool {
        matches!(
            self.inner,
            HipRfftInner::Even {
                fused_fwd: Some(_),
                ..
            }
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

    /// Required VRAM scratch buffer size in bytes for a batch of `batch` RFFT/IRFFT transforms.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, HipFftError> {
        if batch == 0 {
            return Ok(0);
        }
        let cbytes = self.prec.complex_bytes();
        match &self.inner {
            HipRfftInner::Trivial => Ok(0),
            HipRfftInner::Even {
                half,
                half_plan,
                fused_fwd,
                ..
            } => {
                if fused_fwd.is_some() {
                    return Ok(0);
                }
                let z_raw = batch
                    .checked_mul(*half)
                    .and_then(|v| v.checked_mul(cbytes))
                    .ok_or(FftError::SizeOverflow)?;
                let z_span =
                    checked_align_up(z_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_s = half_plan.checked_scratch_bytes(batch)?;
                z_span
                    .checked_add(inner_s)
                    .ok_or(FftError::SizeOverflow.into())
            }
            HipRfftInner::Odd { full_plan } => {
                let c_raw = batch
                    .checked_mul(self.len)
                    .and_then(|v| v.checked_mul(cbytes))
                    .ok_or(FftError::SizeOverflow)?;
                let c_span =
                    checked_align_up(c_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_s = full_plan.checked_scratch_bytes(batch)?;
                c_span
                    .checked_add(inner_s)
                    .ok_or(FftError::SizeOverflow.into())
            }
        }
    }

    /// Encode forward RFFT (`dev_real` -> `dev_spec`) onto `target` without mutating `dev_real`.
    ///
    /// # Safety
    /// Buffers must be disjoint, in-bounds, and kept alive until execution completes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_forward_target(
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
        let n_u32 = to_u32(self.len)?;
        let spec_len = self.spectrum_len();
        let spec_u32 = to_u32(spec_len)?;
        let batch_u32 = to_u32(batch)?;
        let total_real = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        let total_spec = batch.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_real)?;
        let _ = to_u32(total_spec)?;
        let cbytes = self.prec.complex_bytes();

        let params = RfftParams {
            n: n_u32,
            half_n: n_u32 / 2,
            spec_len: spec_u32,
            batch: batch_u32,
            scale_hi: 1.0,
            scale_lo: 0.0,
            scale_f64: 1.0,
        };

        match &self.inner {
            HipRfftInner::Trivial => {
                // SAFETY: Caller guarantees buffer bounds and lifetimes.
                unsafe {
                    target.launch_1d(
                        &self.kernels.real_to_complex,
                        &[(dev_real, real_offset), (dev_spec, spec_offset)],
                        &params,
                        total_real,
                    )?;
                }
                Ok(())
            }
            HipRfftInner::Even {
                half,
                half_plan,
                half_twiddles,
                fused_fwd,
                ..
            } => {
                if let Some(spec) = fused_fwd {
                    let fft_tw = half_plan.wave32_lds_twiddles().unwrap_or(half_twiddles);
                    let w_params = RfftWave32Params {
                        half_n: to_u32(*half)?,
                        spec_len: spec_u32,
                        batch: batch_u32,
                        p_cap: spec.p_cap,
                        scale_hi: 1.0,
                        scale_lo: 0.0,
                        scale_f64: 1.0,
                    };
                    let grid_x = batch_u32.div_ceil(spec.ffts_per_blk);
                    // SAFETY: Single fused kernel reads `dev_real` read-only and writes `dev_spec`.
                    unsafe {
                        target.launch_explicit(
                            &spec.pipeline,
                            &[
                                (dev_real, real_offset),
                                (dev_spec, spec_offset),
                                (fft_tw, 0),
                                (half_twiddles, 0),
                            ],
                            &w_params,
                            Dim3::new_1d(grid_x),
                            Dim3::new_1d(spec.block_x),
                            spec.smem_bytes,
                        )?;
                    }
                    return Ok(());
                }

                let scr = scratch.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch for even HipRfftPlan::encode_forward".into(),
                    })
                })?;
                let total_half = batch.checked_mul(*half).ok_or(FftError::SizeOverflow)?;
                let z_raw = total_half
                    .checked_mul(cbytes)
                    .ok_or(FftError::SizeOverflow)?;
                let z_span =
                    checked_align_up(z_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_off = scratch_offset
                    .checked_add(z_span)
                    .ok_or(FftError::SizeOverflow)?;

                let copy_params = ScaleCopyParams {
                    count: to_u32(total_half)?,
                    _pad0: 0,
                    scale_hi: 1.0,
                    scale_lo: 0.0,
                    scale_f64: 1.0,
                };
                // SAFETY: `N` real elements match `N/2` complex elements identically for all 3 precisions.
                unsafe {
                    target.launch_1d(
                        &self.kernels.scale_copy,
                        &[(dev_real, real_offset), (scr, scratch_offset)],
                        &copy_params,
                        total_half,
                    )?;
                    half_plan.encode_passes_target(
                        target,
                        scr,
                        scratch_offset,
                        Some(scr),
                        inner_off,
                        batch,
                        false,
                        1.0,
                    )?;
                    target.launch_1d(
                        &self.kernels.rfft_unpack_even,
                        &[
                            (scr, scratch_offset),
                            (dev_spec, spec_offset),
                            (half_twiddles, 0),
                        ],
                        &params,
                        total_spec,
                    )?;
                }
                Ok(())
            }
            HipRfftInner::Odd { full_plan } => {
                let scr = scratch.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch for odd HipRfftPlan::encode_forward".into(),
                    })
                })?;
                let c_raw = total_real
                    .checked_mul(cbytes)
                    .ok_or(FftError::SizeOverflow)?;
                let c_span =
                    checked_align_up(c_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_off = scratch_offset
                    .checked_add(c_span)
                    .ok_or(FftError::SizeOverflow)?;

                // SAFETY: Disjoint scratch and I/O regions with verified lengths.
                unsafe {
                    target.launch_1d(
                        &self.kernels.real_to_complex,
                        &[(dev_real, real_offset), (scr, scratch_offset)],
                        &params,
                        total_real,
                    )?;
                    full_plan.encode_passes_target(
                        target,
                        scr,
                        scratch_offset,
                        Some(scr),
                        inner_off,
                        batch,
                        false,
                        1.0,
                    )?;
                    target.launch_1d(
                        &self.kernels.slice_spectrum,
                        &[(scr, scratch_offset), (dev_spec, spec_offset)],
                        &params,
                        total_spec,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Encode forward RFFT (`dev_real` -> `dev_spec`) onto `flight` without mutating `dev_real`.
    ///
    /// # Safety
    /// Buffers must be disjoint, in-bounds, and kept alive until `flight.synchronize()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_forward(
        &self,
        flight: &HipFlight,
        dev_real: &HipBuffer,
        real_offset: usize,
        dev_spec: &HipBuffer,
        spec_offset: usize,
        scratch: Option<&HipBuffer>,
        scratch_offset: usize,
        batch: usize,
    ) -> Result<(), HipFftError> {
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Caller guarantees buffer bounds and lifetimes through `flight.synchronize()`.
        unsafe {
            self.encode_forward_target(
                &mut target,
                dev_real,
                real_offset,
                dev_spec,
                spec_offset,
                scratch,
                scratch_offset,
                batch,
            )
        }
    }

    /// Encode inverse IRFFT (`dev_spec` -> `dev_real`) onto `target` with explicit `scale`.
    ///
    /// # Safety
    /// Buffers must be disjoint, in-bounds, and kept alive until execution completes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_inverse_scaled_target(
        &self,
        target: &mut DispatchTarget<'_>,
        dev_spec: &HipBuffer,
        spec_offset: usize,
        dev_real: &HipBuffer,
        real_offset: usize,
        scratch: Option<&HipBuffer>,
        scratch_offset: usize,
        batch: usize,
        scale: f64,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let n_u32 = to_u32(self.len)?;
        let spec_len = self.spectrum_len();
        let spec_u32 = to_u32(spec_len)?;
        let batch_u32 = to_u32(batch)?;
        let total_real = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_real)?;
        let (scale_hi, scale_lo, scale_f64) = S::scale_components(scale);
        let cbytes = self.prec.complex_bytes();

        let params = RfftParams {
            n: n_u32,
            half_n: n_u32 / 2,
            spec_len: spec_u32,
            batch: batch_u32,
            scale_hi,
            scale_lo,
            scale_f64,
        };

        match &self.inner {
            HipRfftInner::Trivial => {
                // SAFETY: Caller guarantees buffer bounds and lifetimes.
                unsafe {
                    target.launch_1d(
                        &self.kernels.complex_to_real,
                        &[(dev_spec, spec_offset), (dev_real, real_offset)],
                        &params,
                        total_real,
                    )?;
                }
                Ok(())
            }
            HipRfftInner::Even {
                half,
                half_plan,
                half_twiddles,
                fused_inv,
                ..
            } => {
                if let Some(spec) = fused_inv {
                    let fft_tw = half_plan.wave32_lds_twiddles().unwrap_or(half_twiddles);
                    let w_params = RfftWave32Params {
                        half_n: to_u32(*half)?,
                        spec_len: spec_u32,
                        batch: batch_u32,
                        p_cap: spec.p_cap,
                        scale_hi,
                        scale_lo,
                        scale_f64,
                    };
                    let grid_x = batch_u32.div_ceil(spec.ffts_per_blk);
                    // SAFETY: Single fused kernel reads `dev_spec` and writes `dev_real` with scale.
                    unsafe {
                        target.launch_explicit(
                            &spec.pipeline,
                            &[
                                (dev_spec, spec_offset),
                                (dev_real, real_offset),
                                (fft_tw, 0),
                                (half_twiddles, 0),
                            ],
                            &w_params,
                            Dim3::new_1d(grid_x),
                            Dim3::new_1d(spec.block_x),
                            spec.smem_bytes,
                        )?;
                    }
                    return Ok(());
                }

                let total_half = batch.checked_mul(*half).ok_or(FftError::SizeOverflow)?;
                // SAFETY: `batch * half` complexes have exact byte size `batch * len` reals.
                unsafe {
                    target.launch_1d(
                        &self.kernels.irfft_pack_even,
                        &[
                            (dev_spec, spec_offset),
                            (dev_real, real_offset),
                            (half_twiddles, 0),
                        ],
                        &params,
                        total_half,
                    )?;
                    half_plan.encode_passes_target(
                        target,
                        dev_real,
                        real_offset,
                        scratch,
                        scratch_offset,
                        batch,
                        true,
                        scale,
                    )?;
                }
                Ok(())
            }
            HipRfftInner::Odd { full_plan } => {
                let scr = scratch.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch for odd HipRfftPlan::encode_inverse".into(),
                    })
                })?;
                let c_raw = total_real
                    .checked_mul(cbytes)
                    .ok_or(FftError::SizeOverflow)?;
                let c_span =
                    checked_align_up(c_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_off = scratch_offset
                    .checked_add(c_span)
                    .ok_or(FftError::SizeOverflow)?;

                // SAFETY: Disjoint scratch and I/O regions with verified lengths.
                unsafe {
                    target.launch_1d(
                        &self.kernels.expand_hermitian,
                        &[(dev_spec, spec_offset), (scr, scratch_offset)],
                        &params,
                        total_real,
                    )?;
                    full_plan.encode_passes_target(
                        target,
                        scr,
                        scratch_offset,
                        Some(scr),
                        inner_off,
                        batch,
                        true,
                        1.0,
                    )?;
                    target.launch_1d(
                        &self.kernels.complex_to_real,
                        &[(scr, scratch_offset), (dev_real, real_offset)],
                        &params,
                        total_real,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Encode inverse IRFFT (`dev_spec` -> `dev_real`) onto `flight` with explicit `scale`.
    ///
    /// # Safety
    /// Buffers must be disjoint, in-bounds, and kept alive until `flight.synchronize()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_inverse_scaled(
        &self,
        flight: &HipFlight,
        dev_spec: &HipBuffer,
        spec_offset: usize,
        dev_real: &HipBuffer,
        real_offset: usize,
        scratch: Option<&HipBuffer>,
        scratch_offset: usize,
        batch: usize,
        scale: f64,
    ) -> Result<(), HipFftError> {
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Caller guarantees buffer bounds and lifetimes through `flight.synchronize()`.
        unsafe {
            self.encode_inverse_scaled_target(
                &mut target,
                dev_spec,
                spec_offset,
                dev_real,
                real_offset,
                scratch,
                scratch_offset,
                batch,
                scale,
            )
        }
    }
}

mod execute;
