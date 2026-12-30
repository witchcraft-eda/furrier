//! Apple Silicon Metal GPU `FP16` (IEEE-754 binary16 `half` / `half2`) single-pass 32 KiB
//! threadgroup-SRAM batched FFT ([`MetalFftPlanF16`], power-of-two `2 <= N <= 8192`) and fused
//! single-pass RFFT/IRFFT ([`MetalRfftPlanF16`], power-of-two `4 <= N <= 16384`), with pure-Rust
//! exact IEEE-754 `f16` conversion, [`MetalFftGraph`] composability, and [`cauldrun_metal::MetalFlight`]
//! double-buffered streaming.

#![deny(unsafe_op_in_unsafe_fn)]

use std::f64::consts::TAU;
use std::fmt;

use broomstick_complex::Complex32;
use cauldrun_metal::{MetalContext, MetalError, MetalPod, MtlSize, SharedMetalBuffer};
use furrier_core::{Direction, FftError, Normalization};
pub use furrier_core::{f16_bits_to_f32, f32_to_f16_bits};

use crate::MetalFftError;
use crate::graph::{GraphBuffer, MetalFftGraph, double_buffer_metal_stream};
use crate::msl::{MAX_TG_HIGH_RADIX_STAGES, MetalFftKernels, TgHighRadixParams};
use crate::plan1d::{ParamBox, PassBufferBinding, PassRecorder, to_u32};
use crate::workspace::MetalWorkspace;

/// Maximum complex power-of-two transform length fitting in 32 KiB Apple Silicon threadgroup SRAM
/// using `half2` (4 bytes per complex sample: `8192 * 4 = 32 KiB`).
pub const METAL_FP16_MAX_FFT_LEN: usize = 8192;

/// Maximum real power-of-two transform length fitting in 32 KiB Apple Silicon threadgroup SRAM
/// using fused `half2` RFFT/IRFFT (`half_n = 8192` complex `half2` = `32 KiB`).
pub const METAL_FP16_MAX_RFFT_LEN: usize = 16_384;

/// Packed IEEE-754 binary16 complex pair (`half2` in Metal, 4 bytes total).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ComplexF16 {
    /// Real component as IEEE-754 binary16 raw bits.
    pub re: u16,
    /// Imaginary component as IEEE-754 binary16 raw bits.
    pub im: u16,
}

// SAFETY: `#[repr(C)]` pair of `u16` fields matching MSL `half2` with zero padding.
unsafe impl MetalPod for ComplexF16 {}

impl ComplexF16 {
    /// Zero in IEEE-754 binary16 (`0.0 + 0.0i`).
    pub const ZERO: Self = Self { re: 0, im: 0 };

    /// Construct from `(re, im)` `f32` components via round-to-nearest-even.
    #[must_use]
    #[inline]
    pub fn from_f32(re: f32, im: f32) -> Self {
        Self {
            re: f32_to_f16_bits(re),
            im: f32_to_f16_bits(im),
        }
    }

    /// Construct from a [`Complex32`].
    #[must_use]
    #[inline]
    pub fn from_complex32(z: Complex32) -> Self {
        Self::from_f32(z.re, z.im)
    }

    /// Widen to exact [`Complex32`].
    #[inline]
    pub fn to_complex32(self) -> Complex32 {
        Complex32::new(f16_bits_to_f32(self.re), f16_bits_to_f32(self.im))
    }
}

/// Decompose a power-of-two length `2 <= n <= 8192` into radix-8 / radix-4 / radix-2 stages
/// fitting within `MAX_TG_HIGH_RADIX_STAGES` (`<= 6`).
fn decompose_fp16_radices(
    n: usize,
) -> Result<(u32, [u32; MAX_TG_HIGH_RADIX_STAGES], usize), MetalFftError> {
    if n < 2 || !n.is_power_of_two() || n > METAL_FP16_MAX_FFT_LEN {
        return Err(MetalFftError::UnsupportedTransform {
            message: format!(
                "MetalFftPlanF16 requires power-of-two length in 2..={METAL_FP16_MAX_FFT_LEN}, got {n}"
            ),
        });
    }

    let log2_n = n.trailing_zeros();
    let mut radices = [0u32; MAX_TG_HIGH_RADIX_STAGES];
    let mut num_stages = 0usize;
    let mut rem = log2_n;

    if rem == 1 {
        radices[0] = 2;
        return Ok((1, radices, 1));
    }

    while rem > 0 {
        let r = if rem >= 3 && rem != 4 {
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

    Ok((log2_n, radices, num_stages))
}

#[inline]
const fn align_up_16(bytes: usize) -> usize {
    (bytes + 15) & !15
}

#[inline]
fn fp16_tg_size(n: usize, max_tg: usize) -> usize {
    let want = if n <= 4 {
        1
    } else if n <= 16 {
        4
    } else {
        (n / 4).min(256)
    };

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

fn alloc_rfft_half_twiddles(
    ctx: &MetalContext,
    half_n: usize,
) -> Result<SharedMetalBuffer, MetalError> {
    let mut buf = ctx.alloc_shared::<[f32; 2]>(half_n)?;
    let dst = buf.as_mut_slice::<[f32; 2]>(half_n);
    let inv_n = 1.0 / ((2 * half_n) as f64);

    for (k, slot) in dst.iter_mut().enumerate() {
        let angle = -TAU * (k as f64) * inv_n;
        let (s, c) = angle.sin_cos();
        *slot = [c as f32, s as f32];
    }

    Ok(buf)
}

// ============================================================================
// MetalFftPlanF16: 1D / Batched FP16 (`half2`) SRAM FFT (`2 <= N <= 8192`)
// ============================================================================

/// Apple Silicon Metal GPU `FP16` (`half2`) single-pass 32 KiB threadgroup-SRAM 1D / batched
/// complex FFT plan supporting every power-of-two length `2 <= N <= 8192`.
///
/// Doubles GPU memory bandwidth and single-pass SRAM capacity compared to FP32 (`N = 8192` vs.
/// `N = 4096`) while computing butterfly arithmetic in FP32 registers to prevent intermediate
/// binary16 overflow.
pub struct MetalFftPlanF16 {
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    len: usize,
    log2_n: u32,
    radices: [u32; MAX_TG_HIGH_RADIX_STAGES],
    num_stages: usize,
    twiddles: SharedMetalBuffer,
}

impl fmt::Debug for MetalFftPlanF16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalFftPlanF16")
            .field("len", &self.len)
            .field("stages", &&self.radices[..self.num_stages])
            .finish()
    }
}

impl MetalFftPlanF16 {
    /// Construct an `FP16` SRAM FFT plan on the default system Metal GPU for power-of-two `len`
    /// (`2 <= len <= 8192`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] (`MetalError::Unavailable`) if no Metal GPU is available,
    /// [`MetalFftError::UnsupportedTransform`] if `len` is not a power of two in `2..=8192`, or
    /// [`MetalFftError::Metal`] if Metal device / pipeline setup fails.
    pub fn new(len: usize) -> Result<Self, MetalFftError> {
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        Self::with_context(ctx, len)
    }

    /// Construct an `FP16` SRAM FFT plan on an explicit [`MetalContext`] for power-of-two `len`
    /// (`2 <= len <= 8192`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::UnsupportedTransform`] if `len` is not a power of two in
    /// `2..=8192`, or [`MetalFftError::Metal`] if Metal device / pipeline setup fails.
    pub fn with_context(ctx: &'static MetalContext, len: usize) -> Result<Self, MetalFftError> {
        let (log2_n, radices, num_stages) = decompose_fp16_radices(len)?;
        let kernels = MetalFftKernels::global()?;
        let _ = kernels.fp16()?;
        let twiddles = alloc_f32_twiddles(ctx, len)?;

        Ok(Self {
            ctx,
            kernels,
            len,
            log2_n,
            radices,
            num_stages,
            twiddles,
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

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub const fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    /// Encode an in-place batched `FP16` (`ComplexF16` / `half2`) FFT into `graph` on `data_buf`
    /// (`batch * self.len()` elements = `batch * self.len() * 4` bytes).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::ExceedsGpuLimit`] if `batch` overflows 32-bit GPU indexing, or
    /// [`MetalFftError::Metal`] if `data_buf` is too small or belongs to another graph.
    pub fn encode_shared<'b>(
        &'b self,
        data_buf: impl Into<GraphBuffer<'b>>,
        batch: usize,
        direction: Direction,
        norm: Normalization,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        let buf = data_buf.into();
        graph.recorder_mut().validate_buffer(buf)?;

        if batch == 0 {
            return Ok(());
        }

        let total = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        let req_bytes = total
            .checked_mul(size_of::<ComplexF16>())
            .ok_or(FftError::SizeOverflow)?;

        if buf.logical_bytes() < req_bytes {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "FP16 FFT buffer too small: need {req_bytes} bytes, got {}",
                    buf.logical_bytes()
                ),
            }
            .into());
        }

        let _ = to_u32(batch)?;
        self.encode_passes(buf, 0, batch, direction, norm, graph.recorder_mut())
    }

    pub(crate) fn encode_passes<'b>(
        &'b self,
        data_buf: GraphBuffer<'b>,
        data_offset: usize,
        batch: usize,
        direction: Direction,
        norm: Normalization,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        let scale = norm
            .scale_factor(direction, self.len)
            .map(|s| s as f32)
            .unwrap_or(1.0_f32);

        self.encode_passes_scaled(data_buf, data_offset, batch, direction, scale, rec)
    }

    pub(crate) fn encode_passes_scaled<'b>(
        &'b self,
        data_buf: GraphBuffer<'b>,
        data_offset: usize,
        batch: usize,
        direction: Direction,
        scale: f32,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        let inverse = u32::from(direction == Direction::Inverse);

        let pipe = &self.kernels.fp16_cached().fft_tg_high_radix_f16;
        let shared_bytes = align_up_16(self.len * size_of::<ComplexF16>());
        let tg_size = fp16_tg_size(self.len, pipe.max_threads_per_threadgroup());

        rec.push_threadgroups(
            pipe,
            &[
                PassBufferBinding::with_offset(0, data_buf, data_offset),
                PassBufferBinding::new(1, &self.twiddles),
            ],
            2,
            ParamBox::TgHighRadix(TgHighRadixParams {
                n: to_u32(self.len)?,
                log2_n: self.log2_n,
                num_stages: self.num_stages as u32,
                inverse,
                scale_hi: scale,
                scale_lo: 0.0,
                _pad0: 0,
                _pad1: 0,
                radices: self.radices,
                _pad2: 0,
                _pad3: 0,
            }),
            Some((0, shared_bytes)),
            MtlSize::new_1d(batch),
            MtlSize::new_1d(tg_size),
        );

        Ok(())
    }

    /// Execute an in-place batched `FP16` FFT on packed [`ComplexF16`] host data.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `data.len() != batch * self.len()`, or
    /// [`MetalFftError::Metal`] if buffer allocation or GPU dispatch fails.
    pub fn transform_batch_f16(
        &self,
        data: &mut [ComplexF16],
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
            .checked_mul(size_of::<ComplexF16>())
            .ok_or(FftError::SizeOverflow)?;
        let (gpu_buf, _) = ws.acquire_primary_and_scratch(bytes, 0)?;
        gpu_buf
            .as_mut_slice::<ComplexF16>(total)
            .copy_from_slice(data);

        let mut rec = PassRecorder::new();
        self.encode_passes(
            GraphBuffer::External(gpu_buf),
            0,
            batch,
            direction,
            norm,
            &mut rec,
        )?;

        // SAFETY: `gpu_buf` is exclusively owned by `&mut ws` for the duration of GPU execution.
        unsafe { rec.execute(self.ctx)? };

        data.copy_from_slice(gpu_buf.as_slice::<ComplexF16>(total));

        Ok(())
    }

    /// Execute an in-place forward batched `FP16` FFT on [`ComplexF16`] host data.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::transform_batch_f16`].
    pub fn forward_batch_f16(
        &self,
        data: &mut [ComplexF16],
        batch: usize,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.transform_batch_f16(
            data,
            batch,
            Direction::Forward,
            Normalization::Unnormalized,
            ws,
        )
    }

    /// Execute an in-place normalized inverse batched `FP16` FFT on [`ComplexF16`] host data.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::transform_batch_f16`].
    pub fn inverse_normalized_batch_f16(
        &self,
        data: &mut [ComplexF16],
        batch: usize,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.transform_batch_f16(
            data,
            batch,
            Direction::Inverse,
            Normalization::Normalized,
            ws,
        )
    }

    /// Execute an in-place batched `FP16` FFT converting `Complex32` host slices to/from `half2`
    /// during unified-memory staging.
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
            .checked_mul(size_of::<ComplexF16>())
            .ok_or(FftError::SizeOverflow)?;
        let (gpu_buf, _) = ws.acquire_primary_and_scratch(bytes, 0)?;
        let dst = gpu_buf.as_mut_slice::<ComplexF16>(total);

        for (d, &s) in dst.iter_mut().zip(data.iter()) {
            *d = ComplexF16::from_complex32(s);
        }

        let mut rec = PassRecorder::new();
        self.encode_passes(
            GraphBuffer::External(gpu_buf),
            0,
            batch,
            direction,
            norm,
            &mut rec,
        )?;

        // SAFETY: `gpu_buf` is exclusively owned by `&mut ws` for the duration of GPU execution.
        unsafe { rec.execute(self.ctx)? };

        let src = gpu_buf.as_slice::<ComplexF16>(total);
        for (d, &s) in data.iter_mut().zip(src.iter()) {
            *d = s.to_complex32();
        }

        Ok(())
    }

    /// Stream an arbitrary slice of [`ComplexF16`] transforms across double-buffered async
    /// [`cauldrun_metal::MetalFlight`] command buffers (`chunk_batch` transforms per GPU flight),
    /// overlapping CPU staging with GPU execution.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `chunk_batch == 0` or `data.len()` is not a multiple of
    /// `self.len()`, or [`MetalFftError::Metal`] if Metal allocation or dispatch fails.
    pub fn transform_stream_f16(
        &self,
        data: &mut [ComplexF16],
        chunk_batch: usize,
        direction: Direction,
        norm: Normalization,
    ) -> Result<(), MetalFftError> {
        if chunk_batch == 0 {
            return Err(MetalError::InvalidArgument {
                message: "chunk_batch must be at least 1".into(),
            }
            .into());
        }

        if !data.len().is_multiple_of(self.len) {
            return Err(FftError::LengthMismatch {
                expected: (data.len() / self.len + 1) * self.len,
                actual: data.len(),
            }
            .into());
        }

        let total_batches = data.len() / self.len;
        if total_batches == 0 {
            return Ok(());
        }

        let max_elems = chunk_batch.min(total_batches) * self.len;
        let mut slot0 = self.ctx.alloc_shared::<ComplexF16>(max_elems)?;
        let mut slot1 = self.ctx.alloc_shared::<ComplexF16>(max_elems)?;

        let n_chunks = total_batches.div_ceil(chunk_batch);
        let elem_chunk = chunk_batch * self.len;

        double_buffer_metal_stream!(
            ctx = self.ctx,
            count = n_chunks,
            slot0 = slot0,
            slot1 = slot1,
            upload = |slot, idx| {
                let start = idx * elem_chunk;
                let end = (start + elem_chunk).min(data.len());
                let len = end - start;
                slot.as_mut_slice::<ComplexF16>(len)
                    .copy_from_slice(&data[start..end]);
            },
            encode = |slot, idx, graph| {
                let start_b = idx * chunk_batch;
                let cur_b = (total_batches - start_b).min(chunk_batch);
                self.encode_shared(slot, cur_b, direction, norm, graph)?;
            },
            download = |slot, idx| {
                let start = idx * elem_chunk;
                let end = (start + elem_chunk).min(data.len());
                let len = end - start;
                data[start..end].copy_from_slice(slot.as_slice::<ComplexF16>(len));
            },
        );

        Ok(())
    }
}

// ============================================================================
// MetalRfftPlanF16: Fused Single-Pass FP16 (`half2`) SRAM RFFT (`4 <= N <= 16384`)
// ============================================================================

/// Apple Silicon Metal GPU `FP16` (`half` / `half2`) fused single-pass 32 KiB threadgroup-SRAM
/// real-to-complex FFT plan supporting every even power-of-two length `4 <= N <= 16384`.
///
/// Packs `N` contiguous IEEE-754 binary16 real samples (`[u16; N]`) directly as `N / 2` `half2`
/// pairs in SRAM with zero separate packing pass, computing the `N / 2`-point complex FFT and
/// Hermitian unpack/pack inside one threadgroup dispatch.
pub struct MetalRfftPlanF16 {
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    len: usize,
    half_n: usize,
    log2_half: u32,
    radices: [u32; MAX_TG_HIGH_RADIX_STAGES],
    num_stages: usize,
    fft_twiddles: SharedMetalBuffer,
    half_twiddles: SharedMetalBuffer,
}

impl fmt::Debug for MetalRfftPlanF16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalRfftPlanF16")
            .field("len", &self.len)
            .field("half_stages", &&self.radices[..self.num_stages])
            .finish()
    }
}

impl MetalRfftPlanF16 {
    /// Construct a fused single-pass `FP16` SRAM RFFT plan on the default system Metal GPU for
    /// power-of-two `len` (`4 <= len <= 16384`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] (`MetalError::Unavailable`) if no Metal GPU is available,
    /// [`MetalFftError::UnsupportedTransform`] if `len` is not a power of two in `4..=16384`, or
    /// [`MetalFftError::Metal`] if Metal initialization fails.
    pub fn new(len: usize) -> Result<Self, MetalFftError> {
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        Self::with_context(ctx, len)
    }

    /// Construct a fused single-pass `FP16` SRAM RFFT plan on an explicit [`MetalContext`] for
    /// power-of-two `len` (`4 <= len <= 16384`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::UnsupportedTransform`] if `len` is not a power of two in
    /// `4..=16384`, or [`MetalFftError::Metal`] if Metal initialization fails.
    pub fn with_context(ctx: &'static MetalContext, len: usize) -> Result<Self, MetalFftError> {
        if len < 4 || !len.is_power_of_two() || len > METAL_FP16_MAX_RFFT_LEN {
            return Err(MetalFftError::UnsupportedTransform {
                message: format!(
                    "MetalRfftPlanF16 requires power-of-two length in 4..={METAL_FP16_MAX_RFFT_LEN}, got {len}"
                ),
            });
        }

        let half_n = len / 2;
        let (log2_half, radices, num_stages) = decompose_fp16_radices(half_n)?;
        let kernels = MetalFftKernels::global()?;
        let _ = kernels.fp16()?;
        let fft_twiddles = alloc_f32_twiddles(ctx, half_n)?;
        let half_twiddles = alloc_rfft_half_twiddles(ctx, half_n)?;

        Ok(Self {
            ctx,
            kernels,
            len,
            half_n,
            log2_half,
            radices,
            num_stages,
            fft_twiddles,
            half_twiddles,
        })
    }

    /// Real transform length `N`.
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

    /// Complex Hermitian half-spectrum length `N / 2 + 1`.
    #[must_use]
    #[inline]
    pub const fn spectrum_len(&self) -> usize {
        self.half_n + 1
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub const fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    /// Encode a batched forward `FP16` RFFT (`real_buf`: `batch * N` `u16` binary16 reals ->
    /// `spec_buf`: `batch * (N / 2 + 1)` [`ComplexF16`]) into `graph`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if buffers are undersized or belong to another graph, or
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` exceeds 32-bit GPU indexing.
    pub fn encode_forward_shared<'b>(
        &'b self,
        real_buf: impl Into<GraphBuffer<'b>>,
        spec_buf: impl Into<GraphBuffer<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        let rbuf = real_buf.into();
        let sbuf = spec_buf.into();
        graph.recorder_mut().validate_buffer(rbuf)?;
        graph.recorder_mut().validate_buffer(sbuf)?;

        if batch == 0 {
            return Ok(());
        }

        let req_real = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(size_of::<u16>()))
            .ok_or(FftError::SizeOverflow)?;
        let req_spec = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(size_of::<ComplexF16>()))
            .ok_or(FftError::SizeOverflow)?;

        if rbuf.logical_bytes() < req_real || sbuf.logical_bytes() < req_spec {
            return Err(MetalError::InvalidArgument {
                message: "FP16 RFFT input or spectrum buffer is too small".into(),
            }
            .into());
        }

        let _ = to_u32(batch)?;
        self.encode_forward_passes(rbuf, sbuf, batch, graph.recorder_mut())
    }

    /// Encode a batched inverse `FP16` IRFFT (`spec_buf`: `batch * (N / 2 + 1)` [`ComplexF16`] ->
    /// `real_buf`: `batch * N` `u16` binary16 reals) into `graph`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if buffers are undersized or belong to another graph, or
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` exceeds 32-bit GPU indexing.
    pub fn encode_inverse_shared<'b>(
        &'b self,
        spec_buf: impl Into<GraphBuffer<'b>>,
        real_buf: impl Into<GraphBuffer<'b>>,
        batch: usize,
        norm: Normalization,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        let sbuf = spec_buf.into();
        let rbuf = real_buf.into();
        graph.recorder_mut().validate_buffer(sbuf)?;
        graph.recorder_mut().validate_buffer(rbuf)?;

        if batch == 0 {
            return Ok(());
        }

        let req_real = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(size_of::<u16>()))
            .ok_or(FftError::SizeOverflow)?;
        let req_spec = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(size_of::<ComplexF16>()))
            .ok_or(FftError::SizeOverflow)?;

        if rbuf.logical_bytes() < req_real || sbuf.logical_bytes() < req_spec {
            return Err(MetalError::InvalidArgument {
                message: "FP16 IRFFT spectrum or output buffer is too small".into(),
            }
            .into());
        }

        let _ = to_u32(batch)?;
        self.encode_inverse_passes(sbuf, rbuf, batch, norm, graph.recorder_mut())
    }

    fn encode_forward_passes<'b>(
        &'b self,
        real_buf: GraphBuffer<'b>,
        spec_buf: GraphBuffer<'b>,
        batch: usize,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        let pipe = &self.kernels.fp16_cached().rfft_tg_even_f16;
        let shared_bytes = align_up_16(self.half_n * size_of::<ComplexF16>());
        let tg_size = fp16_tg_size(self.half_n, pipe.max_threads_per_threadgroup());

        rec.push_threadgroups(
            pipe,
            &[
                PassBufferBinding::new(0, real_buf),
                PassBufferBinding::new(1, spec_buf),
                PassBufferBinding::new(2, &self.fft_twiddles),
                PassBufferBinding::new(3, &self.half_twiddles),
            ],
            4,
            ParamBox::TgHighRadix(TgHighRadixParams {
                n: to_u32(self.half_n)?,
                log2_n: self.log2_half,
                num_stages: self.num_stages as u32,
                inverse: 0,
                scale_hi: 1.0,
                scale_lo: 0.0,
                _pad0: 0,
                _pad1: 0,
                radices: self.radices,
                _pad2: 0,
                _pad3: 0,
            }),
            Some((0, shared_bytes)),
            MtlSize::new_1d(batch),
            MtlSize::new_1d(tg_size),
        );

        Ok(())
    }

    fn encode_inverse_passes<'b>(
        &'b self,
        spec_buf: GraphBuffer<'b>,
        real_buf: GraphBuffer<'b>,
        batch: usize,
        norm: Normalization,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        let scale = norm
            .scale_factor(Direction::Inverse, self.len)
            .map(|s| s as f32)
            .unwrap_or(1.0_f32);

        let pipe = &self.kernels.fp16_cached().irfft_tg_even_f16;
        let shared_bytes = align_up_16(self.half_n * size_of::<ComplexF16>());
        let tg_size = fp16_tg_size(self.half_n, pipe.max_threads_per_threadgroup());

        rec.push_threadgroups(
            pipe,
            &[
                PassBufferBinding::new(0, spec_buf),
                PassBufferBinding::new(1, real_buf),
                PassBufferBinding::new(2, &self.fft_twiddles),
                PassBufferBinding::new(3, &self.half_twiddles),
            ],
            4,
            ParamBox::TgHighRadix(TgHighRadixParams {
                n: to_u32(self.half_n)?,
                log2_n: self.log2_half,
                num_stages: self.num_stages as u32,
                inverse: 1,
                scale_hi: scale,
                scale_lo: 0.0,
                _pad0: 0,
                _pad1: 0,
                radices: self.radices,
                _pad2: 0,
                _pad3: 0,
            }),
            Some((0, shared_bytes)),
            MtlSize::new_1d(batch),
            MtlSize::new_1d(tg_size),
        );

        Ok(())
    }

    /// Execute a forward batched `FP16` RFFT from `f32` real inputs to `Complex32` outputs
    /// (converting through IEEE-754 binary16 on GPU unified-memory staging).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on slice length mismatch or [`MetalFftError::Metal`] on
    /// GPU allocation / dispatch failure.
    pub fn forward_batch_f32(
        &self,
        input: &[f32],
        output: &mut [Complex32],
        batch: usize,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let total_in = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        let total_out = batch
            .checked_mul(self.spectrum_len())
            .ok_or(FftError::SizeOverflow)?;

        if input.len() != total_in {
            return Err(FftError::LengthMismatch {
                expected: total_in,
                actual: input.len(),
            }
            .into());
        }

        if output.len() != total_out {
            return Err(FftError::LengthMismatch {
                expected: total_out,
                actual: output.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let in_bytes = total_in
            .checked_mul(size_of::<u16>())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = total_out
            .checked_mul(size_of::<ComplexF16>())
            .ok_or(FftError::SizeOverflow)?;

        let (real_buf, spec_buf, _) = ws.acquire_io_and_scratch(in_bytes, out_bytes, 0)?;
        let rdst = real_buf.as_mut_slice::<u16>(total_in);
        for (d, &s) in rdst.iter_mut().zip(input.iter()) {
            *d = f32_to_f16_bits(s);
        }

        let mut rec = PassRecorder::new();
        self.encode_forward_passes(
            GraphBuffer::External(real_buf),
            GraphBuffer::External(spec_buf),
            batch,
            &mut rec,
        )?;

        // SAFETY: `real_buf` and `spec_buf` are exclusively owned by `&mut ws`.
        unsafe { rec.execute(self.ctx)? };

        let ssrc = spec_buf.as_slice::<ComplexF16>(total_out);
        for (d, &s) in output.iter_mut().zip(ssrc.iter()) {
            *d = s.to_complex32();
        }

        Ok(())
    }

    /// Execute a normalized inverse batched `FP16` IRFFT from `Complex32` spectra to `f32` real
    /// outputs.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on slice length mismatch or [`MetalFftError::Metal`] on
    /// GPU allocation / dispatch failure.
    pub fn inverse_normalized_batch_f32(
        &self,
        spectrum: &[Complex32],
        output: &mut [f32],
        batch: usize,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let total_spec = batch
            .checked_mul(self.spectrum_len())
            .ok_or(FftError::SizeOverflow)?;
        let total_out = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;

        if spectrum.len() != total_spec {
            return Err(FftError::LengthMismatch {
                expected: total_spec,
                actual: spectrum.len(),
            }
            .into());
        }

        if output.len() != total_out {
            return Err(FftError::LengthMismatch {
                expected: total_out,
                actual: output.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let spec_bytes = total_spec
            .checked_mul(size_of::<ComplexF16>())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = total_out
            .checked_mul(size_of::<u16>())
            .ok_or(FftError::SizeOverflow)?;

        let (spec_buf, real_buf, _) = ws.acquire_io_and_scratch(spec_bytes, out_bytes, 0)?;
        let sdst = spec_buf.as_mut_slice::<ComplexF16>(total_spec);
        for (d, &s) in sdst.iter_mut().zip(spectrum.iter()) {
            *d = ComplexF16::from_complex32(s);
        }

        let mut rec = PassRecorder::new();
        self.encode_inverse_passes(
            GraphBuffer::External(spec_buf),
            GraphBuffer::External(real_buf),
            batch,
            Normalization::Normalized,
            &mut rec,
        )?;

        // SAFETY: `spec_buf` and `real_buf` are exclusively owned by `&mut ws`.
        unsafe { rec.execute(self.ctx)? };

        let rsrc = real_buf.as_slice::<u16>(total_out);
        for (d, &s) in output.iter_mut().zip(rsrc.iter()) {
            *d = f16_bits_to_f32(s);
        }

        Ok(())
    }

    /// Execute a forward batched `FP16` RFFT directly on packed IEEE-754 binary16 host slices
    /// (`input`: `batch * N` `u16` reals -> `output`: `batch * (N / 2 + 1)` [`ComplexF16`]).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on slice length mismatch or [`MetalFftError::Metal`] on
    /// GPU allocation / dispatch failure.
    pub fn forward_batch_f16(
        &self,
        input: &[u16],
        output: &mut [ComplexF16],
        batch: usize,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let total_in = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        let total_out = batch
            .checked_mul(self.spectrum_len())
            .ok_or(FftError::SizeOverflow)?;

        if input.len() != total_in {
            return Err(FftError::LengthMismatch {
                expected: total_in,
                actual: input.len(),
            }
            .into());
        }

        if output.len() != total_out {
            return Err(FftError::LengthMismatch {
                expected: total_out,
                actual: output.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let in_bytes = total_in
            .checked_mul(size_of::<u16>())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = total_out
            .checked_mul(size_of::<ComplexF16>())
            .ok_or(FftError::SizeOverflow)?;

        let (real_buf, spec_buf, _) = ws.acquire_io_and_scratch(in_bytes, out_bytes, 0)?;
        real_buf
            .as_mut_slice::<u16>(total_in)
            .copy_from_slice(input);

        let mut rec = PassRecorder::new();
        self.encode_forward_passes(
            GraphBuffer::External(real_buf),
            GraphBuffer::External(spec_buf),
            batch,
            &mut rec,
        )?;

        // SAFETY: `real_buf` and `spec_buf` are exclusively owned by `&mut ws`.
        unsafe { rec.execute(self.ctx)? };

        output.copy_from_slice(spec_buf.as_slice::<ComplexF16>(total_out));

        Ok(())
    }

    /// Execute a normalized inverse batched `FP16` IRFFT directly on packed binary16 slices
    /// (`spectrum`: `batch * (N / 2 + 1)` [`ComplexF16`] -> `output`: `batch * N` `u16` reals).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on slice length mismatch or [`MetalFftError::Metal`] on
    /// GPU allocation / dispatch failure.
    pub fn inverse_normalized_batch_f16(
        &self,
        spectrum: &[ComplexF16],
        output: &mut [u16],
        batch: usize,
        ws: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let total_spec = batch
            .checked_mul(self.spectrum_len())
            .ok_or(FftError::SizeOverflow)?;
        let total_out = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;

        if spectrum.len() != total_spec {
            return Err(FftError::LengthMismatch {
                expected: total_spec,
                actual: spectrum.len(),
            }
            .into());
        }

        if output.len() != total_out {
            return Err(FftError::LengthMismatch {
                expected: total_out,
                actual: output.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let spec_bytes = total_spec
            .checked_mul(size_of::<ComplexF16>())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = total_out
            .checked_mul(size_of::<u16>())
            .ok_or(FftError::SizeOverflow)?;

        let (spec_buf, real_buf, _) = ws.acquire_io_and_scratch(spec_bytes, out_bytes, 0)?;
        spec_buf
            .as_mut_slice::<ComplexF16>(total_spec)
            .copy_from_slice(spectrum);

        let mut rec = PassRecorder::new();
        self.encode_inverse_passes(
            GraphBuffer::External(spec_buf),
            GraphBuffer::External(real_buf),
            batch,
            Normalization::Normalized,
            &mut rec,
        )?;

        // SAFETY: `spec_buf` and `real_buf` are exclusively owned by `&mut ws`.
        unsafe { rec.execute(self.ctx)? };

        output.copy_from_slice(real_buf.as_slice::<u16>(total_out));

        Ok(())
    }
}
