//! AMD HIP GPU `FP16` (`_Float16` packed `half2` storage, `FP32` compute accumulation)
//! single-pass `64 KiB` LDS + `wave32` FFT plan ([`HipFftPlanF16`]) supporting lengths up to
//! `N = 8192` in a single LDS pass (`33 KiB <= 64 KiB`) with zero external `half` crate dependency.
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::sync::Arc;

use broomstick_complex::Complex32;
use cauldrun_hip::{
    Dim3, HipBuffer, HipContext, HipError, HipFlight, HipPipeline, HipPipelineTelemetry,
};
use furrier_core::{Direction, FftError, Normalization};

use crate::HipFftError;
use crate::graph::{DispatchTarget, HipCapturedPlan, HipFftGraph, HipGraphBuffer};
use crate::kernels::{
    Fp16Kernels, LdsMixedParams, MAX_LDS_MIXED_STAGES, ScaleCopyParams, Wave32FftParams,
    lds_padded_cap,
};
use crate::plan1d::{GpuRadix, GpuStage, factor_7_smooth, is_unit_scale, to_u32, twiddle_f64};
use crate::scalar::{complex32_to_f16_bits, f16_bits_to_complex32};
use crate::workspace::HipWorkspace;

/// Bytes per packed `FP16` complex element (`[u16; 2]` = 4 bytes).
const F16_COMPLEX_BYTES: usize = 4;

enum F16PlanKind {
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
    LdsMixed {
        stages: Vec<GpuStage>,
        twiddles: HipBuffer,
        block_x: u32,
        smem_bytes: usize,
    },
}

/// AMD HIP GPU `FP16` 1D & batched complex FFT plan (`half2` storage in VRAM/LDS with full
/// `FP32` compute accumulation and RDNA 4 `wave32` shuffle butterflies).
///
/// Supports:
/// - All power-of-2 lengths up to **`N = 8192`** (`32, 64, 128, 256, 512, 1024, 2048, 4096, 8192`)
///   in a single `64 KiB` LDS pass (`33 KiB` max for `N = 8192`, zero global scratch).
/// - All 7-smooth lengths `N <= 4096` in a single 32-bank conflict-free LDS pass.
///
/// Accepts packed IEEE-754 binary16 complex pairs `[u16; 2]` (`[re_bits, im_bits]`) so zero
/// external `half` crate dependency is required; see [`crate::f32_to_f16_bits`] and
/// [`crate::f16_bits_to_f32`].
pub struct HipFftPlanF16 {
    len: usize,
    ctx: &'static HipContext,
    kernels: &'static Fp16Kernels,
    kind: F16PlanKind,
}

impl fmt::Debug for HipFftPlanF16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let strategy = match &self.kind {
            F16PlanKind::Trivial => "Trivial",
            F16PlanKind::Wave32Small { .. } => "Wave32Small",
            F16PlanKind::Wave32Lds { .. } => "Wave32Lds",
            F16PlanKind::LdsMixed { .. } => "LdsMixed",
        };
        f.debug_struct("HipFftPlanF16")
            .field("len", &self.len)
            .field("strategy", &strategy)
            .finish()
    }
}

impl HipFftPlanF16 {
    /// Construct an `FP16` GPU 1D complex FFT plan on [`HipContext::global`].
    ///
    /// Supports all power-of-2 lengths `<= 8192` and all 7-smooth lengths `<= 4096`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `len == 0`, [`HipFftError::Hip`] (`HipError::Unavailable`)
    /// if HIP is unavailable, or `HipError::InvalidArgument` if `len` exceeds single-pass `FP16`
    /// LDS support (`> 8192` or non-7-smooth).
    pub fn new(len: usize) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context(ctx, len)
    }

    /// Construct an `FP16` GPU 1D complex FFT plan bound to `ctx`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_context(ctx: &'static HipContext, len: usize) -> Result<Self, HipFftError> {
        if len == 0 {
            return Err(FftError::ZeroLength.into());
        }
        let _ = to_u32(len)?;
        let kernels = Fp16Kernels::global()?;

        if len == 1 {
            return Ok(Self {
                len,
                ctx,
                kernels,
                kind: F16PlanKind::Trivial,
            });
        }

        // Fast zero-LDS wave32 / Row-DPP kernels with __constant__ TW512_TBL: N = 32..512
        let is_rdna4 = ctx.info().is_rdna4();
        if matches!(len, 32 | 64 | 128 | 256 | 512) {
            let (pipeline, ffts_per_blk, block_x, zero_lds) = match (len, is_rdna4) {
                (32, true) => (Arc::clone(&kernels.fft_f16_w32_32), 16u32, 256u32, true),
                (32, false) => (Arc::clone(&kernels.fft_f16_w32_32), 8u32, 256u32, true),
                (64, _) => (Arc::clone(&kernels.fft_f16_w32_64), 32, 256, false),
                (128, _) => (Arc::clone(&kernels.fft_f16_w32_128), 32, 256, false),
                (256, _) => (Arc::clone(&kernels.fft_f16_w32_256), 16, 256, false),
                (512, true) => (Arc::clone(&kernels.fft_f16_w32_512), 8, 256, true),
                (512, false) => (Arc::clone(&kernels.fft_f16_w32_512), 4, 256, false),
                _ => unreachable!(),
            };
            let p_cap = if zero_lds {
                0
            } else {
                lds_padded_cap((ffts_per_blk as usize) * len)
            };
            let smem_bytes = p_cap * F16_COMPLEX_BYTES;
            return Ok(Self {
                len,
                ctx,
                kernels,
                kind: F16PlanKind::Wave32Small {
                    pipeline,
                    ffts_per_blk,
                    block_x,
                    p_cap: to_u32(p_cap)?,
                    smem_bytes,
                },
            });
        }

        // Single-pass 1x LDS Stockham / DPP kernels: N = 1024, 2048, 4096, 8192
        if matches!(len, 1024 | 2048 | 4096 | 8192) {
            let (pipeline, ffts_per_blk, block_x, p_cap, host_tw) = match len {
                1024 => {
                    let mut tw = Vec::with_capacity(7 * 128);
                    for e in 1..8usize {
                        for j in 0..128usize {
                            let (re, im) = twiddle_f64(e * j, 1024);
                            tw.push([re as f32, im as f32]);
                        }
                    }
                    (
                        Arc::clone(&kernels.fft_f16_w32_1024),
                        4u32,
                        256u32,
                        lds_padded_cap(4 * 1024),
                        tw,
                    )
                }
                2048 => {
                    let mut tw = Vec::with_capacity(7 * 256);
                    for e in 1..8usize {
                        for j in 0..256usize {
                            let (re, im) = twiddle_f64(e * j, 2048);
                            tw.push([re as f32, im as f32]);
                        }
                    }
                    (
                        Arc::clone(&kernels.fft_f16_w32_2048),
                        2,
                        256,
                        lds_padded_cap(2 * 2048),
                        tw,
                    )
                }
                4096 => {
                    let mut tw = Vec::with_capacity(15 * 256);
                    for e in 1..16usize {
                        for j in 0..256usize {
                            let (re, im) = twiddle_f64(e * j, 4096);
                            tw.push([re as f32, im as f32]);
                        }
                    }
                    (
                        Arc::clone(&kernels.fft_f16_w32_4096),
                        1,
                        256,
                        lds_padded_cap(4096),
                        tw,
                    )
                }
                8192 => {
                    let mut tw = Vec::with_capacity(7 * 256 + 3 * 2048);
                    for e in 1..8usize {
                        for j in 0..256usize {
                            let (re, im) = twiddle_f64(e * j, 2048);
                            tw.push([re as f32, im as f32]);
                        }
                    }
                    for e in 1..4usize {
                        for j in 0..2048usize {
                            let (re, im) = twiddle_f64(e * j, 8192);
                            tw.push([re as f32, im as f32]);
                        }
                    }
                    (
                        Arc::clone(&kernels.fft_f16_w32_8192),
                        1,
                        512,
                        lds_padded_cap(8192),
                        tw,
                    )
                }
                _ => unreachable!(),
            };
            let twiddles = ctx.upload_device(&host_tw)?;
            let smem_bytes = p_cap * F16_COMPLEX_BYTES;
            return Ok(Self {
                len,
                ctx,
                kernels,
                kind: F16PlanKind::Wave32Lds {
                    pipeline,
                    twiddles,
                    ffts_per_blk,
                    block_x,
                    p_cap: to_u32(p_cap)?,
                    smem_bytes,
                },
            });
        }

        // General 7-smooth lengths <= 4096 via single-pass pad32 LDS mixed-radix
        if len <= 4096
            && let Some(radices) = factor_7_smooth(len)
            && radices.len() <= MAX_LDS_MIXED_STAGES
        {
            let mut stages = Vec::with_capacity(radices.len());
            let mut host_tw: Vec<[f32; 2]> = Vec::new();
            let mut m = 1usize;
            for radix in radices {
                let r = radix.factor();
                let rm = r * m;
                let q = len / rm;
                let tw_offset = host_tw.len();
                for j in 0..m {
                    for t in 1..r {
                        let (re, im) = twiddle_f64(t * j, rm);
                        host_tw.push([re as f32, im as f32]);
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
            if host_tw.is_empty() {
                host_tw.push([1.0, 0.0]);
            }
            let twiddles = ctx.upload_device(&host_tw)?;
            let smem_bytes = lds_padded_cap(2 * len) * F16_COMPLEX_BYTES;
            let wave = ctx.info().wavefront_size.max(32);
            let max_blk = kernels.fft_f16_lds_mixed.max_threads_per_block().min(256) as u32;
            let max_bf = stages
                .iter()
                .map(|s| len / s.radix.factor())
                .max()
                .unwrap_or(1);
            let target = max_bf.min(max_blk as usize) as u32;
            let block_x = target.next_multiple_of(wave).clamp(wave, max_blk.max(wave));

            return Ok(Self {
                len,
                ctx,
                kernels,
                kind: F16PlanKind::LdsMixed {
                    stages,
                    twiddles,
                    block_x,
                    smem_bytes,
                },
            });
        }

        Err(HipError::InvalidArgument {
            message: format!(
                "HipFftPlanF16 supports 7-smooth lengths <= 4096 and power-of-2 lengths up to 8192 (got {len})"
            ),
        }
        .into())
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

    /// Always `true` (all supported `HipFftPlanF16` lengths execute in a single `64 KiB` LDS pass).
    #[must_use]
    #[inline]
    pub fn uses_single_pass_lds(&self) -> bool {
        true
    }

    /// Required VRAM scratch bytes (`0` for all single-pass LDS `FP16` plans).
    #[must_use]
    #[inline]
    pub fn scratch_bytes(&self, _batch: usize) -> usize {
        0
    }

    #[inline]
    pub(crate) fn kernels(&self) -> &'static Fp16Kernels {
        self.kernels
    }

    pub(crate) unsafe fn encode_target(
        &self,
        target: &mut DispatchTarget<'_>,
        data_buf: &HipBuffer,
        data_offset: usize,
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
        let scale_f32 = scale as f32;

        match &self.kind {
            F16PlanKind::Trivial => {
                if !is_unit_scale(scale) {
                    let params = ScaleCopyParams {
                        count: batch_u32,
                        _pad0: 0,
                        scale_hi: scale_f32,
                        scale_lo: 0.0,
                        scale_f64: scale,
                    };
                    // SAFETY: Caller guarantees buffer bounds and lifetime.
                    unsafe {
                        target.launch_1d(
                            &self.kernels.scale_copy_f16,
                            &[(data_buf, data_offset), (data_buf, data_offset)],
                            &params,
                            batch,
                        )?;
                    }
                }
                Ok(())
            }
            F16PlanKind::Wave32Small {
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
                    scale_hi: scale_f32,
                    scale_lo: 0.0,
                    scale_f64: scale,
                };
                // SAFETY: Caller guarantees buffer bounds and lifetime.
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
            F16PlanKind::Wave32Lds {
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
                    scale_hi: scale_f32,
                    scale_lo: 0.0,
                    scale_f64: scale,
                };
                // SAFETY: Caller guarantees buffer bounds and lifetime; `twiddles` lives in `self`.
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
            F16PlanKind::LdsMixed {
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
                    radices[i] = match st.radix {
                        GpuRadix::R2 => 2,
                        GpuRadix::R3 => 3,
                        GpuRadix::R4 => 4,
                        GpuRadix::R5 => 5,
                        GpuRadix::R7 => 7,
                        GpuRadix::R8 => 8,
                    };
                    ms[i] = st.m as u32;
                    qs[i] = st.q as u32;
                    tw_offsets[i] = st.tw_offset as u32;
                }
                let params = LdsMixedParams {
                    n: n_u32,
                    num_stages: stages.len() as u32,
                    inverse: inv_u32,
                    batch: batch_u32,
                    scale_hi: scale_f32,
                    scale_lo: 0.0,
                    scale_f64: scale,
                    radices,
                    ms,
                    qs,
                    tw_offsets,
                };
                // SAFETY: Caller guarantees buffer bounds and lifetime; `twiddles` lives in `self`.
                unsafe {
                    target.launch_explicit(
                        &self.kernels.fft_f16_lds_mixed,
                        &[(data_buf, data_offset), (twiddles, 0)],
                        &params,
                        Dim3::new_1d(batch_u32),
                        Dim3::new_1d(*block_x),
                        *smem_bytes,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Asynchronously enqueue `batch` in-place `FP16` FFTs onto `flight` without synchronizing.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if `data` is too small or launch fails.
    ///
    /// # Safety
    /// Caller must keep `self` and `data` alive and race-free until `flight` completes.
    pub unsafe fn enqueue_f16_bits_device(
        &self,
        data: &mut HipBuffer,
        batch: usize,
        dir: Direction,
        norm: Normalization,
        flight: &HipFlight,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let need_bytes = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        if data.logical_bytes() < need_bytes {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipFftPlanF16::enqueue_f16_bits_device buffer too small ({} < {need_bytes})",
                    data.logical_bytes()
                ),
            }
            .into());
        }
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Buffer size validated above; caller keeps `self` and `data` live through sync.
        unsafe { self.encode_target(&mut target, data, 0, batch, inverse, scale) }
    }

    /// Execute `batch` in-place `FP16` FFTs directly on VRAM-resident packed `half2` data
    /// (`batch * len * 4` bytes, zero PCIe DMA), synchronizing `flight` and returning GPU elapsed ms.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if `data` is too small or kernel execution fails.
    pub fn execute_f16_bits_device(
        &self,
        data: &mut HipBuffer,
        batch: usize,
        dir: Direction,
        norm: Normalization,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }
        let need_bytes = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        if data.logical_bytes() < need_bytes {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipFftPlanF16::execute_f16_bits_device buffer too small ({} < {need_bytes})",
                    data.logical_bytes()
                ),
            }
            .into());
        }
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);
        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Buffer size validated above; `&mut HipBuffer` ensures exclusivity through sync.
        unsafe {
            self.encode_target(&mut target, data, 0, batch, inverse, scale)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Record `batch` in-place `FP16` FFTs into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`] if `data` is too small.
    pub fn encode_device<'b>(
        &'b self,
        data: impl Into<HipGraphBuffer<'b>>,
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
        let need_bytes = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        if data_buf.logical_bytes() < need_bytes {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipFftPlanF16::encode_device buffer too small ({} < {need_bytes})",
                    data_buf.logical_bytes()
                ),
            }
            .into());
        }
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);
        graph.push_step(&[data_buf], move |target, arena, offsets| {
            let (d_buf, d_off) = data_buf.resolve(arena, offsets)?;
            // SAFETY: Graph lifetime `'b` guarantees `self` and buffer stay alive across replay.
            unsafe { self.encode_target(target, d_buf, d_off, batch, inverse, scale) }
        });
        Ok(())
    }

    /// Capture an in-place VRAM-resident `FP16` FFT dispatch into a replayable [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if `data` is too small or graph capture fails.
    pub fn capture_device_graph(
        &self,
        data: &HipBuffer,
        batch: usize,
        dir: Direction,
        norm: Normalization,
    ) -> Result<HipCapturedPlan, HipFftError> {
        let need_bytes = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        if data.logical_bytes() < need_bytes {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipFftPlanF16::capture_device_graph buffer too small ({} < {need_bytes})",
                    data.logical_bytes()
                ),
            }
            .into());
        }
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);
        HipCapturedPlan::capture(self.ctx, |target| {
            // SAFETY: Caller guarantees `self` and `data` outlive all launches of the returned graph.
            unsafe { self.encode_target(target, data, 0, batch, inverse, scale) }
        })
    }

    fn execute_bits_batch_internal(
        &self,
        batch_data: &mut [[u16; 2]],
        dir: Direction,
        norm: Normalization,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if batch_data.is_empty() {
            return Ok(());
        }
        if !batch_data.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: batch_data.len(),
            }
            .into());
        }
        let batch = batch_data.len() / self.len;
        let data_bytes = batch_data
            .len()
            .checked_mul(F16_COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);

        let (flight, pin, dev, _) = ws.acquire_inplace(data_bytes, 0)?;
        pin.as_mut_slice::<[u16; 2]>(batch_data.len())
            .copy_from_slice(batch_data);

        flight.record_start()?;
        // SAFETY: Pooled pinned/device buffers stay alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin, dev, data_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_target(&mut target, dev, 0, batch, inverse, scale)?;
            flight.download_async(dev, pin, data_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        batch_data.copy_from_slice(pin.as_slice::<[u16; 2]>(batch_data.len()));
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Execute a contiguous batch of forward `FP16` FFTs on packed `[u16; 2]` complex pairs.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_bits_batch_with(
        &self,
        batch_data: &mut [[u16; 2]],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.execute_bits_batch_internal(
            batch_data,
            Direction::Forward,
            Normalization::Unnormalized,
            ws,
        )
    }

    /// Execute a contiguous batch of normalized (`1 / N`) inverse `FP16` FFTs on packed `[u16; 2]` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_bits_batch_with(
        &self,
        batch_data: &mut [[u16; 2]],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.execute_bits_batch_internal(
            batch_data,
            Direction::Inverse,
            Normalization::Normalized,
            ws,
        )
    }

    /// Execute a contiguous batch of forward `FP16` FFTs, converting [`Complex32`] to/from packed
    /// `FP16` directly in pinned host memory.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_f32_batch_with(
        &self,
        batch_data: &mut [Complex32],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.execute_f32_batch_internal(
            batch_data,
            Direction::Forward,
            Normalization::Unnormalized,
            ws,
        )
    }

    /// Execute a contiguous batch of normalized inverse `FP16` FFTs on [`Complex32`] buffers.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_f32_batch_with(
        &self,
        batch_data: &mut [Complex32],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.execute_f32_batch_internal(
            batch_data,
            Direction::Inverse,
            Normalization::Normalized,
            ws,
        )
    }

    fn execute_f32_batch_internal(
        &self,
        batch_data: &mut [Complex32],
        dir: Direction,
        norm: Normalization,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if batch_data.is_empty() {
            return Ok(());
        }
        if !batch_data.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: batch_data.len(),
            }
            .into());
        }
        let batch = batch_data.len() / self.len;
        let data_bytes = batch_data
            .len()
            .checked_mul(F16_COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);

        let (flight, pin, dev, _) = ws.acquire_inplace(data_bytes, 0)?;
        let pin_slice = pin.as_mut_slice::<[u16; 2]>(batch_data.len());
        for (dst, &z) in pin_slice.iter_mut().zip(batch_data.iter()) {
            *dst = complex32_to_f16_bits(z);
        }

        flight.record_start()?;
        // SAFETY: Pooled pinned/device buffers stay alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin, dev, data_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_target(&mut target, dev, 0, batch, inverse, scale)?;
            flight.download_async(dev, pin, data_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        let out_slice = pin.as_slice::<[u16; 2]>(batch_data.len());
        for (dst, &raw) in batch_data.iter_mut().zip(out_slice.iter()) {
            *dst = f16_bits_to_complex32(raw);
        }
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Execute a large batch of packed `FP16` FFTs using a 3-stream triple-buffered pinned-host
    /// [`cauldrun_hip::HipTripleBufferedPipeline`] pooled in `ws`, overlapping H2D upload, GPU compute, and D2H
    /// download across chunks of `chunk_batch` transforms.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_bits_batch_streaming_with(
        &self,
        batch_data: &mut [[u16; 2]],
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
        let max_bytes = chunk
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        let (pipe, _scratch) = ws.acquire_streaming(max_bytes, max_bytes, 0)?;
        let len = self.len;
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
                // the calling thread in strict FIFO order (`fill_input(c)` finishes before
                // `consume_output(c)` begins), and chunks `[off..off+elems]` are pairwise disjoint.
                let src = unsafe { std::slice::from_raw_parts(data_ptr.add(off), elems) };
                pin_in.as_mut_slice::<[u16; 2]>(elems).copy_from_slice(src);
                Ok(elems * F16_COMPLEX_BYTES)
            },
            |c_idx, compute_flight, dev_in, dev_out| {
                let b0 = c_idx * chunk;
                let cur_b = (total_batch - b0).min(chunk);
                let bytes = cur_b * len * F16_COMPLEX_BYTES;
                // SAFETY: `dev_in` and `dev_out` are distinct slot buffers managed by the pipeline.
                unsafe {
                    compute_flight.copy_device_async(dev_in, dev_out, bytes)?;
                    let mut target = DispatchTarget::Flight(compute_flight);
                    self.encode_target(&mut target, dev_out, 0, cur_b, false, 1.0)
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
                let elems = out_bytes / F16_COMPLEX_BYTES;
                debug_assert!(off + elems <= data_len);
                // SAFETY: `fill_input(c_idx)` already completed and copied chunk `c_idx` to pinned
                // staging; no other reference aliases `[off..off+elems]`.
                let dst = unsafe { std::slice::from_raw_parts_mut(data_ptr.add(off), elems) };
                dst.copy_from_slice(pin_out.as_slice::<[u16; 2]>(elems));
                Ok(())
            },
        )?;
        Ok(telemetry)
    }

    /// Execute a large batch of packed `FP16` FFTs using a 3-stream triple-buffered pinned-host
    /// [`cauldrun_hip::HipTripleBufferedPipeline`] (convenience wrapper allocating a temporary workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_bits_batch_streaming(
        &self,
        batch_data: &mut [[u16; 2]],
        chunk_batch: usize,
    ) -> Result<HipPipelineTelemetry, HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.forward_bits_batch_streaming_with(batch_data, chunk_batch, &mut ws)
    }
}
