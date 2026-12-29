//! Apple Silicon Metal GPU `BF16` (IEEE-754 `bfloat16` storage) + `FP32` compute 1D & batched
//! complex FFT plan ([`MetalBf16FftPlan`]).
//!
//! For power-of-two lengths `2 <= N <= 8192`, executes a **single-pass 32 KiB threadgroup-SRAM**
//! kernel storing packed `bfloat16` pairs (`4` bytes per complex sample = `2×` FP32 memory
//! bandwidth and `2×` SRAM capacity) while computing every radix-2/4/8/16 butterfly in `FP32`
//! registers with exact IEEE-754 round-to-nearest-even conversion — preserving the full `f32`
//! dynamic range (`~1e±38`) with zero overflow/NaN at `1e±30` (avoiding `FP16`'s `65504` ceiling).
//!
//! For arbitrary lengths (`N == 1`, non-power-of-two, or `N > 8192`), streams seamlessly through
//! `BF16 -> FP32 -> MetalFftPlan<f32> -> BF16` inside a single `MTLCommandBuffer`.

#![deny(unsafe_op_in_unsafe_fn)]

use std::f64::consts::TAU;
use std::fmt;

use broomstick_complex::Complex32;
use cauldrun_metal::{MetalContext, MetalError, MtlSize, SharedMetalBuffer};
use furrier_core::{ComplexBf16, Direction, FftError, Normalization};

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph};
use crate::msl::{Bf16ConvertParams, MAX_TG_HIGH_RADIX_STAGES, MetalFftKernels, TgHighRadixParams};
use crate::plan1d::{
    MetalFftPlan, ParamBox, PassBufferBinding, PassRecorder, SUB_BUFFER_ALIGN, checked_align_up,
    to_u32,
};
use crate::workspace::MetalWorkspace;

/// Maximum power-of-two complex transform length fitting in 32 KiB Apple Silicon threadgroup
/// SRAM using packed `bfloat16` pairs (`8192 * 4 = 32 KiB`).
pub const METAL_BF16_MAX_SRAM_FFT_LEN: usize = 8192;

#[inline]
const fn align_up_16(bytes: usize) -> usize {
    (bytes + 15) & !15
}

/// Decompose a power-of-two length `2 <= n <= 8192` into radix-16/8/4/2 stages fitting within
/// `MAX_TG_HIGH_RADIX_STAGES` (`<= 6`).
fn decompose_bf16_sram_radices(n: usize) -> Option<(u32, [u32; MAX_TG_HIGH_RADIX_STAGES], usize)> {
    if n < 2 || !n.is_power_of_two() || n > METAL_BF16_MAX_SRAM_FFT_LEN {
        return None;
    }

    let log2_n = n.trailing_zeros();
    let mut radices = [0u32; MAX_TG_HIGH_RADIX_STAGES];
    let mut num_stages = 0usize;
    let mut rem = log2_n;

    if rem == 1 {
        radices[0] = 2;
        return Some((1, radices, 1));
    }

    while rem > 0 {
        let r = if rem >= 4 && rem != 5 {
            rem -= 4;
            16u32
        } else if rem >= 3 && rem != 4 {
            rem -= 3;
            8u32
        } else if rem >= 2 {
            rem -= 2;
            4u32
        } else {
            rem -= 1;
            2u32
        };

        radices[num_stages] = r;
        num_stages += 1;
    }

    Some((log2_n, radices, num_stages))
}

#[inline]
fn bf16_sram_tg_size(
    n: usize,
    radices: &[u32; MAX_TG_HIGH_RADIX_STAGES],
    num_stages: usize,
    max_tg: usize,
) -> usize {
    let max_radix = radices[..num_stages].iter().copied().max().unwrap_or(2) as usize;
    let want = (n / max_radix).clamp(1, 256);

    want.min(max_tg).max(1)
}

fn alloc_f32_twiddles(ctx: &MetalContext, n: usize) -> Result<SharedMetalBuffer, MetalError> {
    let mut buf = ctx.alloc_shared::<[f32; 2]>(n)?;
    let dst = buf.as_mut_slice::<[f32; 2]>(n);
    let inv_n = 1.0 / (n as f64);

    for (k, slot) in dst.iter_mut().enumerate() {
        let angle = -TAU * (k as f64) * inv_n;
        let (s, c) = angle.sin_cos();
        *slot = [c as f32, s as f32];
    }

    Ok(buf)
}

/// Upload a slice of [`ComplexBf16`] values into a Unified-Memory [`SharedMetalBuffer`].
///
/// # Errors
///
/// Returns [`MetalFftError::Fft`] on byte-size overflow or [`MetalFftError::Metal`] if `dst` is
/// too small for `src`.
pub fn upload_bf16_shared(
    src: &[ComplexBf16],
    dst: &mut SharedMetalBuffer,
) -> Result<(), MetalFftError> {
    let need = src
        .len()
        .checked_mul(size_of::<ComplexBf16>())
        .ok_or(FftError::SizeOverflow)?;

    if dst.logical_bytes() < need {
        return Err(MetalError::InvalidArgument {
            message: format!(
                "SharedMetalBuffer too small for BF16 upload ({} < {need} bytes)",
                dst.logical_bytes()
            ),
        }
        .into());
    }

    if !src.is_empty() {
        let raw = dst.as_mut_slice::<u16>(src.len() * 2);
        let (pairs, _) = raw.as_chunks_mut::<2>();
        for (pair, &z) in pairs.iter_mut().zip(src.iter()) {
            *pair = z.to_bits();
        }
    }

    Ok(())
}

/// Download [`ComplexBf16`] values from a Unified-Memory [`SharedMetalBuffer`] into `dst`.
///
/// # Errors
///
/// Returns [`MetalFftError::Fft`] on byte-size overflow or [`MetalFftError::Metal`] if `src` is
/// too small for `dst`.
pub fn download_bf16_shared(
    src: &SharedMetalBuffer,
    dst: &mut [ComplexBf16],
) -> Result<(), MetalFftError> {
    let need = dst
        .len()
        .checked_mul(size_of::<ComplexBf16>())
        .ok_or(FftError::SizeOverflow)?;

    if src.logical_bytes() < need {
        return Err(MetalError::InvalidArgument {
            message: format!(
                "SharedMetalBuffer too small for BF16 download ({} < {need} bytes)",
                src.logical_bytes()
            ),
        }
        .into());
    }

    if !dst.is_empty() {
        let raw = src.as_slice::<u16>(dst.len() * 2);
        let (pairs, _) = raw.as_chunks::<2>();
        for (slot, &pair) in dst.iter_mut().zip(pairs.iter()) {
            *slot = ComplexBf16::from_bits(pair);
        }
    }

    Ok(())
}

enum MetalBf16Inner {
    /// Single-pass 32 KiB threadgroup-SRAM `BF16` storage + `FP32` compute (`2 <= N <= 8192`).
    Sram {
        log2_n: u32,
        radices: [u32; MAX_TG_HIGH_RADIX_STAGES],
        num_stages: usize,
        twiddles: SharedMetalBuffer,
    },
    /// Arbitrary-length streaming `BF16 -> FP32 -> MetalFftPlan<f32> -> BF16`.
    General { f32_plan: MetalFftPlan<f32> },
}

/// Apple Silicon Metal GPU `BF16` storage + `FP32` compute 1D & batched complex FFT plan.
///
/// Supports **every** length `N >= 1`:
/// - Power-of-two `2 <= N <= 8192`: single-pass 32 KiB threadgroup-SRAM kernel with zero global
///   scratch and `2×` FP32 memory bandwidth.
/// - Any other length (`N == 1`, non-power-of-two, or `N > 8192`): single-command-buffer
///   `BF16 -> FP32 -> MetalFftPlan<f32> -> BF16` pipeline.
///
/// Preserves the full IEEE-754 `f32` exponent range (`~1e±38`), handling high-dynamic-range
/// spectra (`1e±30`) with zero overflow, underflow, or NaN.
pub struct MetalBf16FftPlan {
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    len: usize,
    inner: MetalBf16Inner,
}

impl fmt::Debug for MetalBf16FftPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalBf16FftPlan")
            .field("len", &self.len)
            .field("is_sram", &self.is_sram())
            .finish()
    }
}

impl MetalBf16FftPlan {
    /// Construct a `BF16`-storage / `FP32`-compute GPU FFT plan on the default Metal device for
    /// arbitrary length `len >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `len == 0`, [`MetalFftError::ExceedsGpuLimit`] if `len`
    /// exceeds `u32::MAX`, or [`MetalFftError::Metal`] if Metal initialization fails.
    pub fn new(len: usize) -> Result<Self, MetalFftError> {
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        Self::with_context(ctx, len)
    }

    /// Construct a `BF16`-storage / `FP32`-compute GPU FFT plan on an explicit [`MetalContext`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `len == 0`, [`MetalFftError::ExceedsGpuLimit`] if `len`
    /// exceeds `u32::MAX`, or [`MetalFftError::Metal`] if Metal initialization fails.
    pub fn with_context(ctx: &'static MetalContext, len: usize) -> Result<Self, MetalFftError> {
        if len == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let _ = to_u32(len)?;
        let kernels = MetalFftKernels::global()?;
        let _ = kernels.bf16()?;

        let inner = if let Some((log2_n, radices, num_stages)) = decompose_bf16_sram_radices(len) {
            let twiddles = alloc_f32_twiddles(ctx, len)?;
            MetalBf16Inner::Sram {
                log2_n,
                radices,
                num_stages,
                twiddles,
            }
        } else {
            let f32_plan = MetalFftPlan::<f32>::new(len)?;
            MetalBf16Inner::General { f32_plan }
        };

        Ok(Self {
            ctx,
            kernels,
            len,
            inner,
        })
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` when this plan executes in a single 32 KiB threadgroup-SRAM pass with zero
    /// global scratch bytes.
    #[must_use]
    #[inline]
    pub const fn is_sram(&self) -> bool {
        matches!(self.inner, MetalBf16Inner::Sram { .. })
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub const fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 {
            return Ok(0);
        }

        match &self.inner {
            MetalBf16Inner::Sram { .. } => Ok(0),
            MetalBf16Inner::General { f32_plan } => {
                let f32_raw = batch
                    .checked_mul(self.len)
                    .and_then(|v| v.checked_mul(size_of::<[f32; 2]>()))
                    .ok_or(FftError::SizeOverflow)?;
                let f32_bytes =
                    checked_align_up(f32_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner = f32_plan.checked_scratch_bytes(batch)?;

                f32_bytes
                    .checked_add(inner)
                    .ok_or(FftError::SizeOverflow.into())
            }
        }
    }

    /// Required scratch buffer size in bytes for [`Self::encode_shared`] / [`Self::process_shared`].
    /// Returns `0` for all SRAM power-of-two lengths `2 <= N <= 8192`.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Record an in-place batched `BF16` FFT into `graph` on `data_buf` (`batch * self.len()`
    /// packed [`ComplexBf16`] elements = `batch * self.len() * 4` bytes).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// dimensions exceed `u32::MAX`, or [`MetalFftError::Metal`] if `data_buf` or `scratch` is
    /// too small, aliases another buffer, belongs to another graph, or required scratch is missing.
    pub fn encode_shared<'b>(
        &'b self,
        data_buf: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        direction: Direction,
        norm: Normalization,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let buf = data_buf.into();
        let total = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let _ = to_u32(batch)?;

        let req_bytes = total
            .checked_mul(size_of::<ComplexBf16>())
            .ok_or(FftError::SizeOverflow)?;

        if buf.logical_bytes() < req_bytes {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "BF16 FFT buffer too small: need {req_bytes} bytes, got {}",
                    buf.logical_bytes()
                ),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_buf =
            graph.resolve_scratch(scratch.into(), need_scratch, &[buf], "MetalBf16FftPlan")?;

        self.encode_passes(
            buf,
            scratch_buf,
            batch,
            direction,
            norm,
            graph.recorder_mut(),
        )
    }

    fn encode_passes<'b>(
        &'b self,
        data_buf: GraphBuffer<'b>,
        scratch_buf: Option<GraphBuffer<'b>>,
        batch: usize,
        direction: Direction,
        norm: Normalization,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        let inverse = direction == Direction::Inverse;
        let scale = norm
            .scale_factor(direction, self.len)
            .map(|s| s as f32)
            .unwrap_or(1.0_f32);
        let bf_k = self.kernels.bf16_cached();

        match &self.inner {
            MetalBf16Inner::Sram {
                log2_n,
                radices,
                num_stages,
                twiddles,
            } => {
                let pipe = &bf_k.fft_tg_high_radix_bf16;
                let shared_bytes = align_up_16(self.len * size_of::<ComplexBf16>());
                let tg_size = bf16_sram_tg_size(
                    self.len,
                    radices,
                    *num_stages,
                    pipe.max_threads_per_threadgroup(),
                );

                rec.push_threadgroups(
                    pipe,
                    &[
                        PassBufferBinding::new(0, data_buf),
                        PassBufferBinding::new(1, twiddles),
                    ],
                    2,
                    ParamBox::TgHighRadix(TgHighRadixParams {
                        n: to_u32(self.len)?,
                        log2_n: *log2_n,
                        num_stages: *num_stages as u32,
                        inverse: u32::from(inverse),
                        scale_hi: scale,
                        scale_lo: 0.0,
                        _pad0: 0,
                        _pad1: 0,
                        radices: *radices,
                        _pad2: 0,
                        _pad3: 0,
                    }),
                    Some((0, shared_bytes)),
                    MtlSize::new_1d(batch),
                    MtlSize::new_1d(tg_size),
                );
            }

            MetalBf16Inner::General { f32_plan } => {
                let scratch = scratch_buf.ok_or_else(|| MetalError::InvalidArgument {
                    message: "general-length MetalBf16FftPlan requires scratch".into(),
                })?;

                let total = batch * self.len;
                let total_u32 = to_u32(total)?;
                let f32_raw = total
                    .checked_mul(size_of::<[f32; 2]>())
                    .ok_or(FftError::SizeOverflow)?;
                let f32_bytes =
                    checked_align_up(f32_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_buf = (f32_plan.checked_scratch_bytes(batch)? > 0).then_some(scratch);

                rec.push_1d(
                    &bf_k.bf16_to_f32_complex,
                    &[
                        PassBufferBinding::new(0, data_buf),
                        PassBufferBinding::with_offset(1, scratch, 0),
                    ],
                    2,
                    ParamBox::Bf16Convert(Bf16ConvertParams {
                        count: total_u32,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    }),
                    total,
                );

                f32_plan.encode_passes(
                    scratch,
                    0,
                    inner_buf,
                    f32_bytes,
                    batch,
                    inverse,
                    [scale, 0.0],
                    rec,
                )?;

                rec.push_1d(
                    &bf_k.f32_to_bf16_complex,
                    &[
                        PassBufferBinding::with_offset(0, scratch, 0),
                        PassBufferBinding::new(1, data_buf),
                    ],
                    2,
                    ParamBox::Bf16Convert(Bf16ConvertParams {
                        count: total_u32,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    }),
                    total,
                );
            }
        }

        Ok(())
    }

    /// Execute an in-place batched `BF16` FFT directly on Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// dimensions exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers are undersized,
    /// required scratch is missing, or execution fails.
    pub fn process_shared(
        &self,
        data: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
        direction: Direction,
        norm: Normalization,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_shared(data, scratch.as_deref(), batch, direction, norm, &mut graph)?;

        // SAFETY: Buffers are exclusively borrowed and bounds-checked above.
        unsafe { graph.execute() }
    }

    /// Execute an in-place batched `BF16` FFT on packed [`ComplexBf16`] host data reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len() != batch * self.len()`, or
    /// [`MetalFftError::Metal`] if buffer allocation or GPU dispatch fails.
    pub fn transform_batch_bf16(
        &self,
        data: &mut [ComplexBf16],
        batch: usize,
        direction: Direction,
        norm: Normalization,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let total = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        if data.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: data.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let bytes = total
            .checked_mul(size_of::<ComplexBf16>())
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let (gpu_buf, scratch) = ws.acquire_primary_and_scratch(bytes, sb)?;

        upload_bf16_shared(data, gpu_buf)?;
        self.process_shared(gpu_buf, scratch, batch, direction, norm)?;
        download_bf16_shared(gpu_buf, data)?;

        Ok(())
    }

    /// Execute an in-place forward batched `BF16` FFT on [`ComplexBf16`] host data reusing `ws`.
    ///
    /// # Errors
    ///
    /// See [`Self::transform_batch_bf16`].
    pub fn forward_batch_bf16(
        &self,
        data: &mut [ComplexBf16],
        batch: usize,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.transform_batch_bf16(
            data,
            batch,
            Direction::Forward,
            Normalization::Unnormalized,
            ws,
        )
    }

    /// Execute an in-place normalized inverse batched `BF16` FFT on [`ComplexBf16`] host data
    /// reusing `ws`.
    ///
    /// # Errors
    ///
    /// See [`Self::transform_batch_bf16`].
    pub fn inverse_normalized_batch_bf16(
        &self,
        data: &mut [ComplexBf16],
        batch: usize,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.transform_batch_bf16(
            data,
            batch,
            Direction::Inverse,
            Normalization::Normalized,
            ws,
        )
    }

    /// Execute an in-place batched `BF16` FFT converting [`Complex32`] host slices to/from
    /// `bfloat16` during unified-memory staging.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len() != batch * self.len()`, or
    /// [`MetalFftError::Metal`] if buffer allocation or GPU dispatch fails.
    pub fn transform_batch_f32(
        &self,
        data: &mut [Complex32],
        batch: usize,
        direction: Direction,
        norm: Normalization,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let total = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        if data.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: data.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let bytes = total
            .checked_mul(size_of::<ComplexBf16>())
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let (gpu_buf, scratch) = ws.acquire_primary_and_scratch(bytes, sb)?;

        {
            let raw = gpu_buf.as_mut_slice::<u16>(total * 2);
            let (pairs, _) = raw.as_chunks_mut::<2>();
            for (pair, &z) in pairs.iter_mut().zip(data.iter()) {
                *pair = ComplexBf16::from_complex32(z).to_bits();
            }
        }

        self.process_shared(gpu_buf, scratch, batch, direction, norm)?;

        {
            let raw = gpu_buf.as_slice::<u16>(total * 2);
            let (pairs, _) = raw.as_chunks::<2>();
            for (dst, &pair) in data.iter_mut().zip(pairs.iter()) {
                *dst = ComplexBf16::from_bits(pair).to_complex32();
            }
        }

        Ok(())
    }
}
