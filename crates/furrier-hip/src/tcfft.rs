//! RDNA 4 (`gfx1201`) `16x16x16` `FP16` / `BF16` WMMA radix-16 `tcFFT` plans
//! ([`HipTcFftPlanF16`] and [`HipTcFftPlanBf16`]) with LDS-resident staging (`N in {16, 256, 4096}`)
//! and clean scalar/LDS fallback for non-`gfx12` AMD GPUs.

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::sync::Arc;

use broomstick_complex::Complex32;
use cauldrun_hip::{Dim3, HipBuffer, HipContext, HipError, HipFlight, HipPipeline};
use furrier_core::{
    ComplexBf16, Direction, FftError, Float, Normalization, f32_to_bf16_bits, f32_to_f16_bits,
};

use crate::HipFftError;
use crate::graph::{DispatchTarget, HipFftGraph, HipGraphBuffer};
use crate::kernels::{TcFftKernels, TcFftParams};
use crate::plan1d::{to_u32, twiddle_f64};
use crate::scalar::{complex32_to_f16_bits, f16_bits_to_complex32};
use crate::workspace::HipWorkspace;

/// Bytes per packed 16-bit complex element (`[u16; 2]` = 4 bytes).
const TC_COMPLEX_BYTES: usize = 4;

/// Supported pure radix-16 `tcFFT` transform lengths (`16^1`, `16^2`, `16^3`).
pub const TCFFT_SUPPORTED_LENS: [usize; 3] = [16, 256, 4096];

/// Deterministic HIP launch geometry for a radix-16 `tcFFT` dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TcFftDispatchGeometry {
    /// Transform length (`16`, `256`, or `4096`).
    pub len: usize,
    /// Batch size (number of transforms).
    pub batch: usize,
    /// 1D grid block count (`gridDim.x`).
    pub grid_x: u32,
    /// 1D workgroup thread count (`blockDim.x`: `32` for `N=16, 256`, `128` for `N=4096`).
    pub block_x: u32,
    /// Static LDS footprint in bytes per workgroup (always `<= 64 KiB` on RDNA 4).
    pub lds_bytes: usize,
    /// Number of transforms computed per workgroup.
    pub ffts_per_block: usize,
    /// `true` when hardware RDNA 4 `gfx12` `16x16x16` WMMA builtins are active.
    pub uses_wmma_gfx12: bool,
}

/// Compute the HIP dispatch geometry and static LDS footprint for `(len, batch, is_rdna4)`.
///
/// # Errors
///
/// Returns [`HipFftError::Fft`] if `len` is not in `{16, 256, 4096}`, or
/// [`HipFftError::ExceedsGpuLimit`] if `grid_x` exceeds `u32::MAX`.
pub fn tcfft_dispatch_geometry(
    len: usize,
    batch: usize,
    is_rdna4: bool,
) -> Result<TcFftDispatchGeometry, HipFftError> {
    let (block_x, ffts_per_block, lds_bytes) = match len {
        // 4 x (16*17*2 B) + 2 x (16*17*4 B) = 4352 B
        16 => (32u32, 16usize, 4 * 16 * 17 * 2 + 2 * 16 * 17 * 4),
        // Same 16x16 LDS workspace (4352 B) for two-stage 16x16 radix-16
        256 => (32u32, 1usize, 4 * 16 * 17 * 2 + 2 * 16 * 17 * 4),
        // wr/wi (1088 B) + cube[4096] (16384 B) + 4 waves * 3264 B = 30528 B
        4096 => (
            128u32,
            1usize,
            2 * 16 * 17 * 2 + 4096 * 4 + 4 * (2 * 16 * 17 * 2 + 2 * 16 * 17 * 4),
        ),
        _ => {
            return Err(FftError::InvalidParameter {
                message: format!(
                    "tcFFT supports pure radix-16 lengths 16, 256, or 4096, got {len}"
                ),
            }
            .into());
        }
    };

    let grid_x = if batch == 0 {
        0
    } else {
        to_u32(batch.div_ceil(ffts_per_block))?
    };

    Ok(TcFftDispatchGeometry {
        len,
        batch,
        grid_x,
        block_x,
        lds_bytes,
        ffts_per_block,
        uses_wmma_gfx12: is_rdna4,
    })
}

/// Pack the `16x16` DFT matrix `(cos(2*pi*k*n/16), +sin(2*pi*k*n/16))` into IEEE-754 `FP16`
/// raw bit patterns (`[u16; 256]` each, row-major).
#[must_use]
pub fn tcfft_pack_dft16_f16() -> ([u16; 256], [u16; 256]) {
    let mut re = [0u16; 256];
    let mut im = [0u16; 256];

    for k in 0..16usize {
        for n in 0..16usize {
            let turns = 2.0 * (((k * n) % 16) as f64) / 16.0;
            let (s, c) = turns.sin_cos_pi();
            re[k * 16 + n] = f32_to_f16_bits(c as f32);
            im[k * 16 + n] = f32_to_f16_bits(s as f32);
        }
    }

    (re, im)
}

/// Pack the `16x16` DFT matrix `(cos(2*pi*k*n/16), +sin(2*pi*k*n/16))` into IEEE-754 `BF16`
/// raw bit patterns (`[u16; 256]` each, row-major).
#[must_use]
pub fn tcfft_pack_dft16_bf16() -> ([u16; 256], [u16; 256]) {
    let mut re = [0u16; 256];
    let mut im = [0u16; 256];

    for k in 0..16usize {
        for n in 0..16usize {
            let turns = 2.0 * (((k * n) % 16) as f64) / 16.0;
            let (s, c) = turns.sin_cos_pi();
            re[k * 16 + n] = f32_to_bf16_bits(c as f32);
            im[k * 16 + n] = f32_to_bf16_bits(s as f32);
        }
    }

    (re, im)
}

/// Pack forward inter-factor twiddles for `N = 256` (`W_256^(k1 * n2)` for `k1, n2 in 0..16`).
#[must_use]
pub fn tcfft_pack_twiddles_256() -> Vec<[f32; 2]> {
    let mut tw = Vec::with_capacity(256);

    for k1 in 0..16usize {
        for n2 in 0..16usize {
            let (re, im) = twiddle_f64(k1 * n2, 256);
            tw.push([re as f32, im as f32]);
        }
    }

    tw
}

/// Pack forward inter-factor twiddles for `N = 4096`: Stage-0 `W_4096^(k0 * (16*n1 + n2))`
/// (`[0..4096)`) followed by Stage-1 `W_256^(k1 * n2)` (`[4096..4352)`).
#[must_use]
pub fn tcfft_pack_twiddles_4096() -> Vec<[f32; 2]> {
    let mut tw = Vec::with_capacity(4096 + 256);

    for k0 in 0..16usize {
        for j in 0..256usize {
            let (re, im) = twiddle_f64(k0 * j, 4096);
            tw.push([re as f32, im as f32]);
        }
    }

    tw.extend(tcfft_pack_twiddles_256());
    tw
}

fn tcfft_twiddles_for(len: usize) -> Result<Vec<[f32; 2]>, HipFftError> {
    match len {
        16 => Ok(vec![[1.0_f32, 0.0_f32]]),
        256 => Ok(tcfft_pack_twiddles_256()),
        4096 => Ok(tcfft_pack_twiddles_4096()),
        _ => Err(FftError::InvalidParameter {
            message: format!("tcFFT supports pure radix-16 lengths 16, 256, or 4096, got {len}"),
        }
        .into()),
    }
}

// ============================================================================
// HipTcFftPlanF16: RDNA 4 gfx1201 FP16 WMMA Radix-16 tcFFT
// ============================================================================

/// RDNA 4 (`gfx1201`) `16x16x16` `FP16` WMMA LDS-resident radix-16 `tcFFT` plan
/// (`N in {16, 256, 4096}`) with automatic LDS fallback on non-`gfx12` AMD GPUs.
pub struct HipTcFftPlanF16 {
    len: usize,
    ctx: &'static HipContext,
    pipeline: Arc<HipPipeline>,
    dft16_re: HipBuffer,
    dft16_im: HipBuffer,
    twiddles: HipBuffer,
    uses_wmma: bool,
}

impl fmt::Debug for HipTcFftPlanF16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipTcFftPlanF16")
            .field("len", &self.len)
            .field("uses_wmma", &self.uses_wmma)
            .finish()
    }
}

impl HipTcFftPlanF16 {
    /// Construct an `FP16` radix-16 `tcFFT` plan on [`HipContext::global`] for
    /// `len in {16, 256, 4096}`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `len` is not in `{16, 256, 4096}`, or
    /// [`HipFftError::Hip`] if HIP is unavailable or shader compilation fails.
    pub fn new(len: usize) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context(ctx, len)
    }

    /// Construct an `FP16` radix-16 `tcFFT` plan bound to `ctx`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_context(ctx: &'static HipContext, len: usize) -> Result<Self, HipFftError> {
        let _ = tcfft_dispatch_geometry(len, 1, ctx.info().is_rdna4())?;
        let kernels = TcFftKernels::global()?;

        let pipeline = match len {
            16 => Arc::clone(&kernels.tcfft_r16_16_f16),
            256 => Arc::clone(&kernels.tcfft_r16_256_f16),
            4096 => Arc::clone(&kernels.tcfft_r16_4096_f16),
            _ => unreachable!("validated by tcfft_dispatch_geometry"),
        };

        let (re_tbl, im_tbl) = tcfft_pack_dft16_f16();
        let dft16_re = ctx.upload_device(&re_tbl)?;
        let dft16_im = ctx.upload_device(&im_tbl)?;
        let tw_host = tcfft_twiddles_for(len)?;
        let twiddles = ctx.upload_device(&tw_host)?;

        Ok(Self {
            len,
            ctx,
            pipeline,
            dft16_re,
            dft16_im,
            twiddles,
            uses_wmma: ctx.info().is_rdna4(),
        })
    }

    /// Transform length (`16`, `256`, or `4096`).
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

    /// Return `true` when hardware RDNA 4 `gfx12` `16x16x16` WMMA acceleration is active.
    #[must_use]
    #[inline]
    pub const fn uses_wmma(&self) -> bool {
        self.uses_wmma
    }

    /// Compute the HIP dispatch geometry for `batch` transforms.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::ExceedsGpuLimit`] if `grid_x` exceeds `u32::MAX`.
    pub fn dispatch_geometry(&self, batch: usize) -> Result<TcFftDispatchGeometry, HipFftError> {
        tcfft_dispatch_geometry(self.len, batch, self.uses_wmma)
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub const fn context(&self) -> &'static HipContext {
        self.ctx
    }

    unsafe fn encode_target(
        &self,
        target: &mut DispatchTarget<'_>,
        data_buf: &HipBuffer,
        data_offset: usize,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
    ) -> Result<(), HipFftError> {
        let geom = self.dispatch_geometry(batch)?;
        let scale = normalization
            .scale_factor(direction, self.len)
            .unwrap_or(1.0) as f32;
        let params = TcFftParams {
            n: to_u32(self.len)?,
            batch: to_u32(batch)?,
            inverse: u32::from(direction == Direction::Inverse),
            flags: u32::from(self.uses_wmma),
            scale,
            _pad0: 0,
        };

        // SAFETY: Caller guarantees `data_buf` bounds and lifetime; tables live in `self`.
        unsafe {
            target.launch_explicit(
                &self.pipeline,
                &[
                    (data_buf, data_offset),
                    (&self.dft16_re, 0),
                    (&self.dft16_im, 0),
                    (&self.twiddles, 0),
                ],
                &params,
                Dim3::new_1d(geom.grid_x),
                Dim3::new_1d(geom.block_x),
                0,
            )?;
        }

        Ok(())
    }

    /// Record an in-place batched `FP16` `tcFFT` into `graph`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn encode_device<'b>(
        &'b self,
        data: impl Into<HipGraphBuffer<'b>>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }

        let data_buf = data.into();
        graph.validate_buffer(data_buf)?;

        let need = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(TC_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if data_buf.logical_bytes() < need {
            return Err(HipError::InvalidArgument {
                message: "HipTcFftPlanF16 device buffer too small".into(),
            }
            .into());
        }

        graph.push_step(&[data_buf], move |target, arena, offsets| {
            let (d_buf, d_off) = data_buf.resolve(arena, offsets)?;
            // SAFETY: Graph lifetime `'b` guarantees `self` and buffer remain live across replay.
            unsafe { self.encode_target(target, d_buf, d_off, batch, direction, normalization) }
        });

        Ok(())
    }

    /// Execute an in-place batched `FP16` `tcFFT` directly on a VRAM [`HipBuffer`] of packed
    /// `[u16; 2]` complex pairs, synchronizing `flight` and returning GPU elapsed ms.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn execute_f16_bits_device(
        &self,
        dev_data: &mut HipBuffer,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }

        let need = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(TC_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if dev_data.logical_bytes() < need {
            return Err(HipError::InvalidArgument {
                message: "HipTcFftPlanF16 device buffer too small".into(),
            }
            .into());
        }

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);

        // SAFETY: `dev_data` capacity validated above; `&mut HipBuffer` ensures exclusivity.
        unsafe {
            self.encode_target(&mut target, dev_data, 0, batch, direction, normalization)?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Execute a batched in-place `FP16` `tcFFT` over host [`Complex32`] slices (converted to/from
    /// packed `FP16` in pinned staging memory), reusing pooled VRAM in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on batch mismatch or [`HipFftError::Hip`] on GPU failure.
    pub fn process_batch_with(
        &self,
        data: &mut [Complex32],
        direction: Direction,
        normalization: Normalization,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if !data.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: data.len(),
            }
            .into());
        }

        let batch = data.len() / self.len;
        if batch == 0 {
            return Ok(());
        }

        let data_bytes = data
            .len()
            .checked_mul(TC_COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let (flight, pin, dev, _) = ws.acquire_inplace(data_bytes, 0)?;

        for (dst, &src) in pin
            .as_mut_slice::<[u16; 2]>(data.len())
            .iter_mut()
            .zip(data.iter())
        {
            *dst = complex32_to_f16_bits(src);
        }

        flight.record_start()?;

        // SAFETY: Pooled pinned and device buffers remain live through `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin, dev, data_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_target(&mut target, dev, 0, batch, direction, normalization)?;
            flight.download_async(dev, pin, data_bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();

        let total = data.len();
        for (dst, &bits) in data.iter_mut().zip(pin.as_slice::<[u16; 2]>(total).iter()) {
            *dst = f16_bits_to_complex32(bits);
        }

        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }
}

// ============================================================================
// HipTcFftPlanBf16: RDNA 4 gfx1201 BF16 WMMA Radix-16 tcFFT
// ============================================================================

/// RDNA 4 (`gfx1201`) `16x16x16` `BF16` WMMA LDS-resident radix-16 `tcFFT` plan
/// (`N in {16, 256, 4096}`) preserving full IEEE-754 `FP32` exponent dynamic range (`~1e+-38`),
/// with automatic LDS fallback on non-`gfx12` AMD GPUs.
pub struct HipTcFftPlanBf16 {
    len: usize,
    ctx: &'static HipContext,
    pipeline: Arc<HipPipeline>,
    dft16_re: HipBuffer,
    dft16_im: HipBuffer,
    twiddles: HipBuffer,
    uses_wmma: bool,
}

impl fmt::Debug for HipTcFftPlanBf16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipTcFftPlanBf16")
            .field("len", &self.len)
            .field("uses_wmma", &self.uses_wmma)
            .finish()
    }
}

impl HipTcFftPlanBf16 {
    /// Construct a `BF16` radix-16 `tcFFT` plan on [`HipContext::global`] for
    /// `len in {16, 256, 4096}`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `len` is not in `{16, 256, 4096}`, or
    /// [`HipFftError::Hip`] if HIP is unavailable or shader compilation fails.
    pub fn new(len: usize) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context(ctx, len)
    }

    /// Construct a `BF16` radix-16 `tcFFT` plan bound to `ctx`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_context(ctx: &'static HipContext, len: usize) -> Result<Self, HipFftError> {
        let _ = tcfft_dispatch_geometry(len, 1, ctx.info().is_rdna4())?;
        let kernels = TcFftKernels::global()?;

        let pipeline = match len {
            16 => Arc::clone(&kernels.tcfft_r16_16_bf16),
            256 => Arc::clone(&kernels.tcfft_r16_256_bf16),
            4096 => Arc::clone(&kernels.tcfft_r16_4096_bf16),
            _ => unreachable!("validated by tcfft_dispatch_geometry"),
        };

        let (re_tbl, im_tbl) = tcfft_pack_dft16_bf16();
        let dft16_re = ctx.upload_device(&re_tbl)?;
        let dft16_im = ctx.upload_device(&im_tbl)?;
        let tw_host = tcfft_twiddles_for(len)?;
        let twiddles = ctx.upload_device(&tw_host)?;

        Ok(Self {
            len,
            ctx,
            pipeline,
            dft16_re,
            dft16_im,
            twiddles,
            uses_wmma: ctx.info().is_rdna4(),
        })
    }

    /// Transform length (`16`, `256`, or `4096`).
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

    /// Return `true` when hardware RDNA 4 `gfx12` `16x16x16` `BF16` WMMA acceleration is active.
    #[must_use]
    #[inline]
    pub const fn uses_wmma(&self) -> bool {
        self.uses_wmma
    }

    /// Compute the HIP dispatch geometry for `batch` transforms.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::ExceedsGpuLimit`] if `grid_x` exceeds `u32::MAX`.
    pub fn dispatch_geometry(&self, batch: usize) -> Result<TcFftDispatchGeometry, HipFftError> {
        tcfft_dispatch_geometry(self.len, batch, self.uses_wmma)
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub const fn context(&self) -> &'static HipContext {
        self.ctx
    }

    unsafe fn encode_target(
        &self,
        target: &mut DispatchTarget<'_>,
        data_buf: &HipBuffer,
        data_offset: usize,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
    ) -> Result<(), HipFftError> {
        let geom = self.dispatch_geometry(batch)?;
        let scale = normalization
            .scale_factor(direction, self.len)
            .unwrap_or(1.0) as f32;
        let params = TcFftParams {
            n: to_u32(self.len)?,
            batch: to_u32(batch)?,
            inverse: u32::from(direction == Direction::Inverse),
            flags: u32::from(self.uses_wmma),
            scale,
            _pad0: 0,
        };

        // SAFETY: Caller guarantees `data_buf` bounds and lifetime; tables live in `self`.
        unsafe {
            target.launch_explicit(
                &self.pipeline,
                &[
                    (data_buf, data_offset),
                    (&self.dft16_re, 0),
                    (&self.dft16_im, 0),
                    (&self.twiddles, 0),
                ],
                &params,
                Dim3::new_1d(geom.grid_x),
                Dim3::new_1d(geom.block_x),
                0,
            )?;
        }

        Ok(())
    }

    /// Record an in-place batched `BF16` `tcFFT` into `graph`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn encode_device<'b>(
        &'b self,
        data: impl Into<HipGraphBuffer<'b>>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }

        let data_buf = data.into();
        graph.validate_buffer(data_buf)?;

        let need = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(TC_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if data_buf.logical_bytes() < need {
            return Err(HipError::InvalidArgument {
                message: "HipTcFftPlanBf16 device buffer too small".into(),
            }
            .into());
        }

        graph.push_step(&[data_buf], move |target, arena, offsets| {
            let (d_buf, d_off) = data_buf.resolve(arena, offsets)?;
            // SAFETY: Graph lifetime `'b` guarantees `self` and buffer remain live across replay.
            unsafe { self.encode_target(target, d_buf, d_off, batch, direction, normalization) }
        });

        Ok(())
    }

    /// Execute an in-place batched `BF16` `tcFFT` directly on a VRAM [`HipBuffer`] of packed
    /// `[u16; 2]` `ComplexBf16` pairs, synchronizing `flight` and returning GPU elapsed ms.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn execute_bf16_bits_device(
        &self,
        dev_data: &mut HipBuffer,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }

        let need = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(TC_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if dev_data.logical_bytes() < need {
            return Err(HipError::InvalidArgument {
                message: "HipTcFftPlanBf16 device buffer too small".into(),
            }
            .into());
        }

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);

        // SAFETY: `dev_data` capacity validated above; `&mut HipBuffer` ensures exclusivity.
        unsafe {
            self.encode_target(&mut target, dev_data, 0, batch, direction, normalization)?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Execute a batched in-place `BF16` `tcFFT` over host [`ComplexBf16`] slices, reusing pooled
    /// VRAM in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on batch mismatch or [`HipFftError::Hip`] on GPU failure.
    pub fn process_batch_with(
        &self,
        data: &mut [ComplexBf16],
        direction: Direction,
        normalization: Normalization,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if !data.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: data.len(),
            }
            .into());
        }

        let batch = data.len() / self.len;
        if batch == 0 {
            return Ok(());
        }

        let data_bytes = data
            .len()
            .checked_mul(TC_COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let (flight, pin, dev, _) = ws.acquire_inplace(data_bytes, 0)?;

        for (dst, src) in pin
            .as_mut_slice::<[u16; 2]>(data.len())
            .iter_mut()
            .zip(data.iter())
        {
            *dst = src.to_bits();
        }

        flight.record_start()?;

        // SAFETY: Pooled pinned and device buffers remain live through `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin, dev, data_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_target(&mut target, dev, 0, batch, direction, normalization)?;
            flight.download_async(dev, pin, data_bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();

        let total = data.len();
        for (dst, &bits) in data.iter_mut().zip(pin.as_slice::<[u16; 2]>(total).iter()) {
            *dst = ComplexBf16::from_bits(bits);
        }

        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }
}

/// Pure-Rust reference simulator of the exact radix-16 WMMA `16x16x16` (`FP16` or `BF16` input,
/// `FP32` accumulation) algorithm executed by `tcfft_wmma.hip`, used to verify shader parity on
/// hosts without an AMD GPU.
#[cfg(test)]
fn tcfft_reference_exec(
    data: &mut [[u16; 2]],
    len: usize,
    inverse: bool,
    scale: f32,
    is_bf16: bool,
) {
    use furrier_core::{bf16_bits_to_f32, f16_bits_to_f32};

    let decode = if is_bf16 {
        bf16_bits_to_f32
    } else {
        f16_bits_to_f32
    };
    let encode = if is_bf16 {
        f32_to_bf16_bits
    } else {
        f32_to_f16_bits
    };
    let (wr_bits, wi_bits) = if is_bf16 {
        tcfft_pack_dft16_bf16()
    } else {
        tcfft_pack_dft16_f16()
    };

    let sgn = if inverse { 1.0_f32 } else { -1.0_f32 };
    let matmul_dft16 =
        |xr: &[u16; 256], xi: &[u16; 256], left_mul: bool| -> ([f32; 256], [f32; 256]) {
            let mut yr = [0.0_f32; 256];
            let mut yi = [0.0_f32; 256];

            for r in 0..16usize {
                for c in 0..16usize {
                    let mut ar = 0.0_f32;
                    let mut ai = 0.0_f32;

                    for k in 0..16usize {
                        let (wr, wi, xrv, xiv) = if left_mul {
                            (
                                decode(wr_bits[r * 16 + k]),
                                decode(wi_bits[r * 16 + k]),
                                decode(xr[k * 16 + c]),
                                decode(xi[k * 16 + c]),
                            )
                        } else {
                            (
                                decode(wr_bits[k * 16 + c]),
                                decode(wi_bits[k * 16 + c]),
                                decode(xr[r * 16 + k]),
                                decode(xi[r * 16 + k]),
                            )
                        };

                        ar = wr.mul_add(xrv, ar);
                        ar = (-sgn * wi).mul_add(xiv, ar);
                        ai = wr.mul_add(xiv, ai);
                        ai = (sgn * wi).mul_add(xrv, ai);
                    }

                    yr[r * 16 + c] = ar;
                    yi[r * 16 + c] = ai;
                }
            }

            (yr, yi)
        };

    match len {
        16 => {
            let batch = data.len() / 16;

            for b0 in (0..batch).step_by(16) {
                let tb = (batch - b0).min(16);
                let mut xr = [0u16; 256];
                let mut xi = [0u16; 256];

                for r in 0..tb {
                    for c in 0..16usize {
                        xr[r * 16 + c] = data[(b0 + r) * 16 + c][0];
                        xi[r * 16 + c] = data[(b0 + r) * 16 + c][1];
                    }
                }

                let (yr, yi) = matmul_dft16(&xr, &xi, false);

                for r in 0..tb {
                    for c in 0..16usize {
                        data[(b0 + r) * 16 + c] = [
                            encode(yr[r * 16 + c] * scale),
                            encode(yi[r * 16 + c] * scale),
                        ];
                    }
                }
            }
        }
        256 => {
            let tw = tcfft_pack_twiddles_256();

            for chunk in data.as_chunks_mut::<256>().0 {
                let mut xr = [0u16; 256];
                let mut xi = [0u16; 256];

                for i in 0..256usize {
                    xr[i] = chunk[i][0];
                    xi[i] = chunk[i][1];
                }

                let (ur, ui) = matmul_dft16(&xr, &xi, true);

                for i in 0..256usize {
                    let wr = tw[i][0];
                    let wi = if inverse { -tw[i][1] } else { tw[i][1] };
                    let vr = ur[i] * wr - ui[i] * wi;
                    let vi = ur[i] * wi + ui[i] * wr;
                    xr[i] = encode(vr);
                    xi[i] = encode(vi);
                }

                let (yr, yi) = matmul_dft16(&xr, &xi, false);

                for k1 in 0..16usize {
                    for k2 in 0..16usize {
                        chunk[k2 * 16 + k1] = [
                            encode(yr[k1 * 16 + k2] * scale),
                            encode(yi[k1 * 16 + k2] * scale),
                        ];
                    }
                }
            }
        }
        4096 => {
            let tw4096 = tcfft_pack_twiddles_4096();
            let tw256 = &tw4096[4096..];

            for chunk in data.as_chunks_mut::<4096>().0 {
                let mut cube = chunk.to_vec();

                for j in 0..16usize {
                    let mut xr = [0u16; 256];
                    let mut xi = [0u16; 256];

                    for n0 in 0..16usize {
                        for n2 in 0..16usize {
                            let [r, i] = cube[(n0 << 8) | (j << 4) | n2];
                            xr[n0 * 16 + n2] = r;
                            xi[n0 * 16 + n2] = i;
                        }
                    }

                    let (ur, ui) = matmul_dft16(&xr, &xi, true);

                    for k0 in 0..16usize {
                        for n2 in 0..16usize {
                            let idx = (k0 << 8) | (j << 4) | n2;
                            let wr = tw4096[idx][0];
                            let wi = if inverse {
                                -tw4096[idx][1]
                            } else {
                                tw4096[idx][1]
                            };
                            let vr = ur[k0 * 16 + n2] * wr - ui[k0 * 16 + n2] * wi;
                            let vi = ur[k0 * 16 + n2] * wi + ui[k0 * 16 + n2] * wr;
                            cube[idx] = [encode(vr), encode(vi)];
                        }
                    }
                }

                for k0 in 0..16usize {
                    let mut xr = [0u16; 256];
                    let mut xi = [0u16; 256];

                    for idx in 0..256usize {
                        xr[idx] = cube[(k0 << 8) | idx][0];
                        xi[idx] = cube[(k0 << 8) | idx][1];
                    }

                    let (ur, ui) = matmul_dft16(&xr, &xi, true);

                    for idx in 0..256usize {
                        let wr = tw256[idx][0];
                        let wi = if inverse {
                            -tw256[idx][1]
                        } else {
                            tw256[idx][1]
                        };
                        let vr = ur[idx] * wr - ui[idx] * wi;
                        let vi = ur[idx] * wi + ui[idx] * wr;
                        xr[idx] = encode(vr);
                        xi[idx] = encode(vi);
                    }

                    let (yr, yi) = matmul_dft16(&xr, &xi, false);

                    for k1 in 0..16usize {
                        for k2 in 0..16usize {
                            chunk[(k2 << 8) + (k1 << 4) + k0] = [
                                encode(yr[k1 * 16 + k2] * scale),
                                encode(yi[k1 * 16 + k2] * scale),
                            ];
                        }
                    }
                }
            }
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use broomstick_complex::Complex64;
    use furrier_core::{FftPlan, bf16_bits_to_f32, f16_bits_to_f32};

    use super::*;
    use crate::hip_src::source_tcfft;

    #[test]
    fn tcfft_shader_contains_gfx12_wmma_builtins_and_balanced_preprocessor() {
        let src = source_tcfft();

        assert!(src.contains("__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12"));
        assert!(src.contains("__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12"));

        for kernel in [
            "tcfft_r16_16_f16",
            "tcfft_r16_16_bf16",
            "tcfft_r16_256_f16",
            "tcfft_r16_256_bf16",
            "tcfft_r16_4096_f16",
            "tcfft_r16_4096_bf16",
        ] {
            assert!(src.contains(kernel), "missing tcFFT kernel `{kernel}`");
        }

        let mut depth = 0isize;

        for line in src.lines() {
            let trimmed = line.trim();

            if trimmed.starts_with("#if") {
                depth += 1;
            } else if trimmed.starts_with("#endif") {
                depth -= 1;
            }

            assert!(depth >= 0, "unmatched #endif in tcfft source");
        }

        assert_eq!(depth, 0, "unbalanced #if/#endif in tcfft source");
    }

    #[test]
    fn tcfft_dispatch_geometry_and_matrix_packing_are_valid() {
        let g16 = tcfft_dispatch_geometry(16, 50, true).unwrap();
        assert_eq!(g16.grid_x, 4);
        assert_eq!(g16.block_x, 32);
        assert_eq!(g16.ffts_per_block, 16);
        assert!(g16.lds_bytes <= 65_536);
        assert!(g16.uses_wmma_gfx12);

        let g256 = tcfft_dispatch_geometry(256, 7, true).unwrap();
        assert_eq!(g256.grid_x, 7);
        assert_eq!(g256.block_x, 32);
        assert!(g256.lds_bytes <= 65_536);

        let g4096 = tcfft_dispatch_geometry(4096, 3, false).unwrap();
        assert_eq!(g4096.grid_x, 3);
        assert_eq!(g4096.block_x, 128);
        assert!(g4096.lds_bytes <= 65_536);
        assert!(!g4096.uses_wmma_gfx12);

        assert!(tcfft_dispatch_geometry(128, 1, true).is_err());

        let (re_f16, im_f16) = tcfft_pack_dft16_f16();
        let (re_bf16, im_bf16) = tcfft_pack_dft16_bf16();

        for n in 0..16usize {
            assert_eq!(f16_bits_to_f32(re_f16[n]), 1.0);
            assert_eq!(f16_bits_to_f32(im_f16[n]), 0.0);
            assert_eq!(bf16_bits_to_f32(re_bf16[n]), 1.0);
            assert_eq!(bf16_bits_to_f32(im_bf16[n]), 0.0);
        }
    }

    #[test]
    fn tcfft_radix16_wmma_f16_and_bf16_match_cpu_f64_reference() {
        for &(len, batch) in &[(16usize, 20usize), (256, 2), (4096, 1)] {
            let cpu = FftPlan::<f64>::new(len).unwrap();
            let total = len * batch;

            let amp = 0.05 / (len as f64).sqrt();
            let orig64: Vec<Complex64> = (0..total)
                .map(|i| {
                    Complex64::new(
                        amp * ((i as f64) * 0.17).sin(),
                        amp * ((i as f64) * 0.31).cos(),
                    )
                })
                .collect();

            for inverse in [false, true] {
                let scale = if inverse {
                    1.0_f32 / (len as f32)
                } else {
                    1.0_f32
                };
                let mut ref64 = orig64.clone();

                for chunk in ref64.chunks_exact_mut(len) {
                    if inverse {
                        cpu.inverse_normalized_in_place(chunk).unwrap();
                    } else {
                        cpu.forward_in_place(chunk).unwrap();
                    }
                }

                let ref_norm: f64 = ref64.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();

                let mut buf_f16: Vec<[u16; 2]> = orig64
                    .iter()
                    .map(|z| [f32_to_f16_bits(z.re as f32), f32_to_f16_bits(z.im as f32)])
                    .collect();
                tcfft_reference_exec(&mut buf_f16, len, inverse, scale, false);

                let err_f16: f64 = buf_f16
                    .iter()
                    .zip(ref64.iter())
                    .map(|(&[rb, ib], r)| {
                        let g =
                            Complex64::new(f16_bits_to_f32(rb) as f64, f16_bits_to_f32(ib) as f64);
                        (g - *r).norm_sqr()
                    })
                    .sum::<f64>()
                    .sqrt()
                    / ref_norm;

                assert!(
                    err_f16 < 5e-3,
                    "tcFFT FP16 N={len} inv={inverse} rel_l2={err_f16:e}"
                );

                let mut buf_bf16: Vec<[u16; 2]> = orig64
                    .iter()
                    .map(|z| [f32_to_bf16_bits(z.re as f32), f32_to_bf16_bits(z.im as f32)])
                    .collect();
                tcfft_reference_exec(&mut buf_bf16, len, inverse, scale, true);

                let err_bf16: f64 = buf_bf16
                    .iter()
                    .zip(ref64.iter())
                    .map(|(&[rb, ib], r)| {
                        let g = Complex64::new(
                            bf16_bits_to_f32(rb) as f64,
                            bf16_bits_to_f32(ib) as f64,
                        );
                        (g - *r).norm_sqr()
                    })
                    .sum::<f64>()
                    .sqrt()
                    / ref_norm;

                assert!(
                    err_bf16 < 3e-2,
                    "tcFFT BF16 N={len} inv={inverse} rel_l2={err_bf16:e}"
                );
            }
        }
    }
}
