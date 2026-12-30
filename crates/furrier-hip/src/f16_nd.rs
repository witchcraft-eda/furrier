//! AMD HIP GPU `FP16` (`_Float16` / `half2` storage, `FP32` compute accumulation) real-to-complex
//! 1D RFFT ([`HipRfftPlanF16`]) and multi-dimensional complex 2D/3D FFT plans
//! ([`HipFftPlan2dF16`] and [`HipFftPlan3dF16`]).
//!
//! Composes single-pass `64 KiB` LDS [`HipFftPlanF16`] transforms with `FP16` Hermitian
//! unpack/pack kernels and bank-conflict-free 32×32 LDS `half2` transposes inside a single
//! [`HipFlight`] / [`HipFftGraph`] / [`HipCapturedPlan`].
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;

use broomstick_complex::Complex32;
use broomstick_core::Float;
use cauldrun_hip::{Dim3, HipBuffer, HipContext, HipError, HipFlight};
use furrier_core::{Direction, FftError, Normalization};

use crate::HipFftError;
use crate::f16::HipFftPlanF16;
use crate::graph::{DispatchTarget, HipCapturedPlan, HipFftGraph, HipGraphBuffer, HipGraphScratch};
use crate::kernels::{Fp16Kernels, RfftParams, ScaleCopyParams, TransposeParams};
use crate::plan1d::{SUB_BUFFER_ALIGN, checked_align_up, is_unit_scale, to_u32};
use crate::scalar::{
    complex32_to_f16_bits, f16_bits_to_complex32, f16_bits_to_f32, f32_to_f16_bits,
};
use crate::workspace::HipWorkspace;

/// Bytes per packed `FP16` real element (`u16` = 2 bytes).
const F16_REAL_BYTES: usize = 2;

/// Bytes per packed `FP16` complex element (`[u16; 2]` = 4 bytes).
const F16_COMPLEX_BYTES: usize = 4;

#[allow(clippy::too_many_arguments)]
unsafe fn encode_transpose_f16_target(
    target: &mut DispatchTarget<'_>,
    kernels: &Fp16Kernels,
    src: &HipBuffer,
    src_offset: usize,
    dst: &HipBuffer,
    dst_offset: usize,
    rows: usize,
    cols: usize,
    batch: usize,
) -> Result<(), HipFftError> {
    let params = TransposeParams {
        rows: to_u32(rows)?,
        cols: to_u32(cols)?,
        batch: to_u32(batch)?,
        _pad: 0,
    };
    let grid = Dim3::new_3d(
        to_u32(cols.div_ceil(32))?,
        to_u32(rows.div_ceil(32))?,
        to_u32(batch)?,
    );
    let block = Dim3::new_3d(32, 8, 1);

    // SAFETY: Caller guarantees disjoint buffers covering `batch * rows * cols * 4` bytes.
    unsafe {
        target.launch_explicit(
            &kernels.transpose_2d_f16,
            &[(src, src_offset), (dst, dst_offset)],
            &params,
            grid,
            block,
            0,
        )?;
    }

    Ok(())
}

// ============================================================================
// HipRfftPlanF16: 1D & Batched FP16 Real-to-Complex FFT
// ============================================================================

enum HipRfftF16Inner {
    Trivial,
    Even {
        half: usize,
        half_plan: HipFftPlanF16,
        half_twiddles: HipBuffer,
    },
    Odd {
        full_plan: HipFftPlanF16,
    },
}

/// AMD HIP GPU `FP16` (`_Float16` / `half2` storage, `FP32` compute accumulation) 1D & batched
/// real-to-complex (`RFFT`) and complex-to-real (`IRFFT`) plan.
///
/// Maps `batch * N` binary16 real samples (`u16` bits) to `batch * (N / 2 + 1)` packed binary16
/// Hermitian complex pairs (`[u16; 2]`) and back. Supports:
/// - All even power-of-two lengths up to **`N = 16384`** (`N / 2 <= 8192` single-pass LDS `FP16`
///   complex FFT + Hermitian unpack/pack).
/// - All even 7-smooth lengths up to `N = 8192` and odd 7-smooth lengths up to `N = 4096`.
pub struct HipRfftPlanF16 {
    len: usize,
    ctx: &'static HipContext,
    kernels: &'static Fp16Kernels,
    inner: HipRfftF16Inner,
}

impl fmt::Debug for HipRfftPlanF16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipRfftPlanF16")
            .field("len", &self.len)
            .field("spectrum_len", &self.spectrum_len())
            .finish()
    }
}

impl HipRfftPlanF16 {
    /// Construct an `FP16` 1D real-to-complex GPU FFT plan on [`HipContext::global`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `len == 0`, [`HipFftError::Hip`] (`HipError::Unavailable`)
    /// if HIP is unavailable, or `HipError::InvalidArgument` if `len` is not supported by
    /// single-pass `FP16` LDS plans.
    pub fn new(len: usize) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context(ctx, len)
    }

    /// Construct an `FP16` 1D real-to-complex GPU FFT plan bound to `ctx`.
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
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
                inner: HipRfftF16Inner::Trivial,
            });
        }

        if len.is_multiple_of(2) {
            let half = len / 2;
            let half_plan = HipFftPlanF16::with_context(ctx, half)?;
            let host_tw: Vec<[f32; 2]> = (0..half)
                .map(|k| {
                    let angle_pi = (k as f64) / (half as f64);
                    let (s, c) = angle_pi.sin_cos_pi();
                    [c as f32, (-s) as f32]
                })
                .collect();
            let half_twiddles = ctx.upload_device(&host_tw)?;

            Ok(Self {
                len,
                ctx,
                kernels,
                inner: HipRfftF16Inner::Even {
                    half,
                    half_plan,
                    half_twiddles,
                },
            })
        } else {
            let full_plan = HipFftPlanF16::with_context(ctx, len)?;

            Ok(Self {
                len,
                ctx,
                kernels,
                inner: HipRfftF16Inner::Odd { full_plan },
            })
        }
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

    /// Number of Hermitian complex frequency bins `N / 2 + 1`.
    #[must_use]
    #[inline]
    pub const fn spectrum_len(&self) -> usize {
        self.len / 2 + 1
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub const fn context(&self) -> &'static HipContext {
        self.ctx
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, HipFftError> {
        if batch == 0 {
            return Ok(0);
        }

        match &self.inner {
            HipRfftF16Inner::Trivial => Ok(0),
            HipRfftF16Inner::Even { half, .. } => {
                let raw = batch
                    .checked_mul(*half)
                    .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
                    .ok_or(FftError::SizeOverflow)?;

                checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow.into())
            }
            HipRfftF16Inner::Odd { .. } => {
                let raw = batch
                    .checked_mul(self.len)
                    .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
                    .ok_or(FftError::SizeOverflow)?;

                checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow.into())
            }
        }
    }

    /// Required VRAM scratch buffer size in bytes for `batch` `FP16` RFFT/IRFFT transforms.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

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
            HipRfftF16Inner::Trivial => {
                // SAFETY: Caller guarantees buffer bounds and lifetime.
                unsafe {
                    target.launch_1d(
                        &self.kernels.rfft_f16_real_to_complex,
                        &[(dev_real, real_offset), (dev_spec, spec_offset)],
                        &params,
                        total_real,
                    )?;
                }

                Ok(())
            }
            HipRfftF16Inner::Even {
                half,
                half_plan,
                half_twiddles,
            } => {
                let Some(scr) = scratch else {
                    return Err(HipError::InvalidArgument {
                        message: "missing VRAM scratch for even HipRfftPlanF16::encode_forward"
                            .into(),
                    }
                    .into());
                };
                let total_half = batch.checked_mul(*half).ok_or(FftError::SizeOverflow)?;
                let copy_params = ScaleCopyParams {
                    count: to_u32(total_half)?,
                    _pad0: 0,
                    scale_hi: 1.0,
                    scale_lo: 0.0,
                    scale_f64: 1.0,
                };

                // SAFETY: `N` packed `u16` binary16 reals match `N/2` packed `half2` pairs identically.
                unsafe {
                    target.launch_1d(
                        &self.kernels.scale_copy_f16,
                        &[(dev_real, real_offset), (scr, scratch_offset)],
                        &copy_params,
                        total_half,
                    )?;
                    half_plan.encode_target(target, scr, scratch_offset, batch, false, 1.0)?;
                    target.launch_1d(
                        &self.kernels.rfft_f16_unpack_even,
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
            HipRfftF16Inner::Odd { full_plan } => {
                let Some(scr) = scratch else {
                    return Err(HipError::InvalidArgument {
                        message: "missing VRAM scratch for odd HipRfftPlanF16::encode_forward"
                            .into(),
                    }
                    .into());
                };

                // SAFETY: Caller guarantees disjoint buffers covering verified lengths.
                unsafe {
                    target.launch_1d(
                        &self.kernels.rfft_f16_real_to_complex,
                        &[(dev_real, real_offset), (scr, scratch_offset)],
                        &params,
                        total_real,
                    )?;
                    full_plan.encode_target(target, scr, scratch_offset, batch, false, 1.0)?;
                    target.launch_1d(
                        &self.kernels.rfft_f16_slice_spectrum,
                        &[(scr, scratch_offset), (dev_spec, spec_offset)],
                        &params,
                        total_spec,
                    )?;
                }

                Ok(())
            }
        }
    }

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

        let params = RfftParams {
            n: n_u32,
            half_n: n_u32 / 2,
            spec_len: spec_u32,
            batch: batch_u32,
            scale_hi: scale as f32,
            scale_lo: 0.0,
            scale_f64: scale,
        };

        match &self.inner {
            HipRfftF16Inner::Trivial => {
                // SAFETY: Caller guarantees buffer bounds and lifetime.
                unsafe {
                    target.launch_1d(
                        &self.kernels.rfft_f16_complex_to_real,
                        &[(dev_spec, spec_offset), (dev_real, real_offset)],
                        &params,
                        total_real,
                    )?;
                }

                Ok(())
            }
            HipRfftF16Inner::Even {
                half,
                half_plan,
                half_twiddles,
            } => {
                let total_half = batch.checked_mul(*half).ok_or(FftError::SizeOverflow)?;

                // SAFETY: `batch * half` `half2` pairs occupy exact `batch * len` `u16` real bytes.
                unsafe {
                    target.launch_1d(
                        &self.kernels.irfft_f16_pack_even,
                        &[
                            (dev_spec, spec_offset),
                            (dev_real, real_offset),
                            (half_twiddles, 0),
                        ],
                        &params,
                        total_half,
                    )?;
                    half_plan.encode_target(target, dev_real, real_offset, batch, true, scale)?;
                }

                Ok(())
            }
            HipRfftF16Inner::Odd { full_plan } => {
                let Some(scr) = scratch else {
                    return Err(HipError::InvalidArgument {
                        message: "missing VRAM scratch for odd HipRfftPlanF16::encode_inverse"
                            .into(),
                    }
                    .into());
                };

                // SAFETY: Disjoint scratch and I/O buffers verified by caller.
                unsafe {
                    target.launch_1d(
                        &self.kernels.rfft_f16_expand_hermitian,
                        &[(dev_spec, spec_offset), (scr, scratch_offset)],
                        &params,
                        total_real,
                    )?;
                    full_plan.encode_target(target, scr, scratch_offset, batch, true, 1.0)?;
                    target.launch_1d(
                        &self.kernels.rfft_f16_complex_to_real,
                        &[(scr, scratch_offset), (dev_real, real_offset)],
                        &params,
                        total_real,
                    )?;
                }

                Ok(())
            }
        }
    }

    fn validate_device_io(
        &self,
        dev_real: &HipBuffer,
        dev_spec: &HipBuffer,
        scratch: Option<&HipBuffer>,
        batch: usize,
        op: &str,
    ) -> Result<(), HipFftError> {
        let need_real = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(F16_REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_spec = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_scr = self.checked_scratch_bytes(batch)?;

        if dev_real.logical_bytes() < need_real {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipRfftPlanF16::{op} real buffer too small ({} < {need_real})",
                    dev_real.logical_bytes()
                ),
            }
            .into());
        }

        if dev_spec.logical_bytes() < need_spec {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipRfftPlanF16::{op} spectrum buffer too small ({} < {need_spec})",
                    dev_spec.logical_bytes()
                ),
            }
            .into());
        }

        if need_scr > 0 {
            let Some(sb) = scratch else {
                return Err(HipError::InvalidArgument {
                    message: format!("HipRfftPlanF16::{op} requires a scratch HipBuffer"),
                }
                .into());
            };

            if sb.logical_bytes() < need_scr {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipRfftPlanF16::{op} scratch buffer too small ({} < {need_scr})",
                        sb.logical_bytes()
                    ),
                }
                .into());
            }
        }

        Ok(())
    }

    /// Record a batched forward `FP16` RFFT into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`] if buffers are undersized.
    pub fn encode_forward_device<'b>(
        &'b self,
        real_in: impl Into<HipGraphBuffer<'b>>,
        spec_out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }

        let rbuf = real_in.into();
        let sbuf = spec_out.into();
        graph.validate_buffer(rbuf)?;
        graph.validate_buffer(sbuf)?;

        let need_real = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(F16_REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_spec = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if rbuf.logical_bytes() < need_real || sbuf.logical_bytes() < need_spec {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipRfftPlanF16 forward IO".into(),
            }
            .into());
        }

        let need_scr = self.checked_scratch_bytes(batch)?;
        let scr_opt =
            graph.resolve_scratch(scratch.into(), need_scr, &[rbuf, sbuf], "HipRfftPlanF16")?;

        let mut ops = Vec::with_capacity(3);
        ops.push(rbuf);
        ops.push(sbuf);
        if let Some(sc) = scr_opt {
            ops.push(sc);
        }

        graph.push_step(&ops, move |target, arena, offsets| {
            let (rb, ro) = rbuf.resolve(arena, offsets)?;
            let (sb, so) = sbuf.resolve(arena, offsets)?;
            let sc = match scr_opt {
                Some(s) => Some(s.resolve(arena, offsets)?),
                None => None,
            };
            let (sc_buf, sc_off) = match sc {
                Some((b, o)) => (Some(b), o),
                None => (None, 0),
            };

            // SAFETY: Graph lifetime `'b` guarantees `self`, external buffers, and arena stay alive.
            unsafe { self.encode_forward_target(target, rb, ro, sb, so, sc_buf, sc_off, batch) }
        });

        Ok(())
    }

    /// Record a batched inverse `FP16` IRFFT into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`] if buffers are undersized.
    pub fn encode_inverse_device<'b>(
        &'b self,
        spec_in: impl Into<HipGraphBuffer<'b>>,
        real_out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
        norm: Normalization,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }

        let sbuf = spec_in.into();
        let rbuf = real_out.into();
        graph.validate_buffer(sbuf)?;
        graph.validate_buffer(rbuf)?;

        let need_real = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(F16_REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_spec = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if rbuf.logical_bytes() < need_real || sbuf.logical_bytes() < need_spec {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipRfftPlanF16 inverse IO".into(),
            }
            .into());
        }

        let need_scr = self.checked_scratch_bytes(batch)?;
        let scr_opt =
            graph.resolve_scratch(scratch.into(), need_scr, &[sbuf, rbuf], "HipRfftPlanF16")?;
        let scale = norm
            .scale_factor(Direction::Inverse, self.len)
            .unwrap_or(1.0);

        let mut ops = Vec::with_capacity(3);
        ops.push(sbuf);
        ops.push(rbuf);
        if let Some(sc) = scr_opt {
            ops.push(sc);
        }

        graph.push_step(&ops, move |target, arena, offsets| {
            let (sb, so) = sbuf.resolve(arena, offsets)?;
            let (rb, ro) = rbuf.resolve(arena, offsets)?;
            let sc = match scr_opt {
                Some(s) => Some(s.resolve(arena, offsets)?),
                None => None,
            };
            let (sc_buf, sc_off) = match sc {
                Some((b, o)) => (Some(b), o),
                None => (None, 0),
            };

            // SAFETY: Graph lifetime `'b` guarantees `self`, external buffers, and arena stay alive.
            unsafe {
                self.encode_inverse_scaled_target(
                    target, sb, so, rb, ro, sc_buf, sc_off, batch, scale,
                )
            }
        });

        Ok(())
    }

    /// Execute `batch` forward `FP16` RFFTs directly on VRAM-resident buffers (zero PCIe DMA).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are undersized or execution fails.
    pub fn forward_bits_device(
        &self,
        dev_real: &HipBuffer,
        dev_spec: &mut HipBuffer,
        scratch: Option<&mut HipBuffer>,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }

        self.validate_device_io(
            dev_real,
            dev_spec,
            scratch.as_deref(),
            batch,
            "forward_bits_device",
        )?;

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);

        // SAFETY: Validated buffers remain live and exclusive through `flight.synchronize()`.
        unsafe {
            self.encode_forward_target(
                &mut target,
                dev_real,
                0,
                dev_spec,
                0,
                scratch.as_deref(),
                0,
                batch,
            )?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Execute `batch` inverse `FP16` IRFFTs directly on VRAM-resident buffers (zero PCIe DMA).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are undersized or execution fails.
    pub fn inverse_bits_device(
        &self,
        dev_spec: &HipBuffer,
        dev_real: &mut HipBuffer,
        scratch: Option<&mut HipBuffer>,
        batch: usize,
        norm: Normalization,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }

        self.validate_device_io(
            dev_real,
            dev_spec,
            scratch.as_deref(),
            batch,
            "inverse_bits_device",
        )?;
        let scale = norm
            .scale_factor(Direction::Inverse, self.len)
            .unwrap_or(1.0);

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);

        // SAFETY: Validated buffers remain live and exclusive through `flight.synchronize()`.
        unsafe {
            self.encode_inverse_scaled_target(
                &mut target,
                dev_spec,
                0,
                dev_real,
                0,
                scratch.as_deref(),
                0,
                batch,
                scale,
            )?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Capture forward `FP16` RFFT over persistent VRAM buffers into a [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are undersized or capture fails.
    pub fn capture_forward_graph(
        &self,
        dev_real: &HipBuffer,
        dev_spec: &HipBuffer,
        scratch: Option<&HipBuffer>,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(dev_real, dev_spec, scratch, batch, "capture_forward_graph")?;

        HipCapturedPlan::capture(self.ctx, |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_forward_target(target, dev_real, 0, dev_spec, 0, scratch, 0, batch)
            }
        })
    }

    /// Capture inverse `FP16` IRFFT over persistent VRAM buffers into a [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are undersized or capture fails.
    pub fn capture_inverse_graph(
        &self,
        dev_spec: &HipBuffer,
        dev_real: &HipBuffer,
        scratch: Option<&HipBuffer>,
        batch: usize,
        norm: Normalization,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(dev_real, dev_spec, scratch, batch, "capture_inverse_graph")?;
        let scale = norm
            .scale_factor(Direction::Inverse, self.len)
            .unwrap_or(1.0);

        HipCapturedPlan::capture(self.ctx, |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_inverse_scaled_target(
                    target, dev_spec, 0, dev_real, 0, scratch, 0, batch, scale,
                )
            }
        })
    }

    /// Execute a contiguous batch of forward `FP16` RFFTs on packed binary16 slices
    /// (`input`: `batch * N` `u16` reals -> `output`: `batch * (N / 2 + 1)` `[u16; 2]` pairs).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on slice length mismatch or [`HipFftError::Hip`].
    pub fn forward_bits_batch_with(
        &self,
        input: &[u16],
        output: &mut [[u16; 2]],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if input.is_empty() && output.is_empty() {
            return Ok(());
        }

        if !input.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: input.len(),
            }
            .into());
        }

        let batch = input.len() / self.len;
        let expected_out = batch
            .checked_mul(self.spectrum_len())
            .ok_or(FftError::SizeOverflow)?;

        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let in_bytes = input
            .len()
            .checked_mul(F16_REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(F16_COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let scr_bytes = self.checked_scratch_bytes(batch)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scr_bytes)?;
        pin_in
            .as_mut_slice::<u16>(input.len())
            .copy_from_slice(input);

        flight.record_start()?;

        // SAFETY: Pooled buffers remain live until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_forward_target(
                &mut target,
                dev_in,
                0,
                dev_out,
                0,
                scratch.as_deref(),
                0,
                batch,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        output.copy_from_slice(pin_out.as_slice::<[u16; 2]>(output.len()));
        ws.set_last_gpu_ms(elapsed);

        Ok(())
    }

    /// Execute a contiguous batch of normalized (`1 / N`) inverse `FP16` IRFFTs on packed binary16
    /// slices (`spectrum`: `batch * (N / 2 + 1)` `[u16; 2]` -> `output`: `batch * N` `u16`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on slice length mismatch or [`HipFftError::Hip`].
    pub fn inverse_normalized_bits_batch_with(
        &self,
        spectrum: &[[u16; 2]],
        output: &mut [u16],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if spectrum.is_empty() && output.is_empty() {
            return Ok(());
        }

        let spec_len = self.spectrum_len();

        if !spectrum.len().is_multiple_of(spec_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: spec_len,
                actual: spectrum.len(),
            }
            .into());
        }

        let batch = spectrum.len() / spec_len;
        let expected_out = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;

        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let in_bytes = spectrum
            .len()
            .checked_mul(F16_COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(F16_REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let scr_bytes = self.checked_scratch_bytes(batch)?;
        let scale = 1.0 / (self.len as f64);

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scr_bytes)?;
        pin_in
            .as_mut_slice::<[u16; 2]>(spectrum.len())
            .copy_from_slice(spectrum);

        flight.record_start()?;

        // SAFETY: Pooled buffers remain live until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_inverse_scaled_target(
                &mut target,
                dev_in,
                0,
                dev_out,
                0,
                scratch.as_deref(),
                0,
                batch,
                scale,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        output.copy_from_slice(pin_out.as_slice::<u16>(output.len()));
        ws.set_last_gpu_ms(elapsed);

        Ok(())
    }

    /// Execute a forward batched `FP16` RFFT from `f32` inputs to [`Complex32`] outputs,
    /// converting directly inside pinned host memory.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_f32_batch_with(
        &self,
        input: &[f32],
        output: &mut [Complex32],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if input.is_empty() && output.is_empty() {
            return Ok(());
        }

        if !input.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: input.len(),
            }
            .into());
        }

        let batch = input.len() / self.len;
        let expected_out = batch
            .checked_mul(self.spectrum_len())
            .ok_or(FftError::SizeOverflow)?;

        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let in_bytes = input
            .len()
            .checked_mul(F16_REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(F16_COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let scr_bytes = self.checked_scratch_bytes(batch)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scr_bytes)?;

        for (dst, &v) in pin_in
            .as_mut_slice::<u16>(input.len())
            .iter_mut()
            .zip(input.iter())
        {
            *dst = f32_to_f16_bits(v);
        }

        flight.record_start()?;

        // SAFETY: Pooled buffers remain live until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_forward_target(
                &mut target,
                dev_in,
                0,
                dev_out,
                0,
                scratch.as_deref(),
                0,
                batch,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();

        let out_len = output.len();
        for (dst, &raw) in output
            .iter_mut()
            .zip(pin_out.as_slice::<[u16; 2]>(out_len).iter())
        {
            *dst = f16_bits_to_complex32(raw);
        }

        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Execute a normalized inverse batched `FP16` IRFFT from [`Complex32`] spectra to `f32`
    /// real outputs, converting directly inside pinned host memory.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_f32_batch_with(
        &self,
        spectrum: &[Complex32],
        output: &mut [f32],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if spectrum.is_empty() && output.is_empty() {
            return Ok(());
        }

        let spec_len = self.spectrum_len();

        if !spectrum.len().is_multiple_of(spec_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: spec_len,
                actual: spectrum.len(),
            }
            .into());
        }

        let batch = spectrum.len() / spec_len;
        let expected_out = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;

        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let in_bytes = spectrum
            .len()
            .checked_mul(F16_COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(F16_REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let scr_bytes = self.checked_scratch_bytes(batch)?;
        let scale = 1.0 / (self.len as f64);

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scr_bytes)?;

        for (dst, &z) in pin_in
            .as_mut_slice::<[u16; 2]>(spectrum.len())
            .iter_mut()
            .zip(spectrum.iter())
        {
            *dst = complex32_to_f16_bits(z);
        }

        flight.record_start()?;

        // SAFETY: Pooled buffers remain live until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_inverse_scaled_target(
                &mut target,
                dev_in,
                0,
                dev_out,
                0,
                scratch.as_deref(),
                0,
                batch,
                scale,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();

        let out_len = output.len();
        for (dst, &raw) in output
            .iter_mut()
            .zip(pin_out.as_slice::<u16>(out_len).iter())
        {
            *dst = f16_bits_to_f32(raw);
        }

        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Convenience single-vector forward `FP16` RFFT from `f32` to [`Complex32`].
    ///
    /// # Errors
    ///
    /// See [`Self::forward_f32_batch_with`].
    pub fn forward_f32(&self, input: &[f32]) -> Result<Vec<Complex32>, HipFftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            }
            .into());
        }

        let mut ws = HipWorkspace::with_context(self.ctx)?;
        let mut out = vec![Complex32::new(0.0, 0.0); self.spectrum_len()];
        self.forward_f32_batch_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Convenience single-vector normalized inverse `FP16` IRFFT from [`Complex32`] to `f32`.
    ///
    /// # Errors
    ///
    /// See [`Self::inverse_normalized_f32_batch_with`].
    pub fn inverse_normalized_f32(&self, spectrum: &[Complex32]) -> Result<Vec<f32>, HipFftError> {
        if spectrum.len() != self.spectrum_len() {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len(),
                actual: spectrum.len(),
            }
            .into());
        }

        let mut ws = HipWorkspace::with_context(self.ctx)?;
        let mut out = vec![0.0_f32; self.len];
        self.inverse_normalized_f32_batch_with(spectrum, &mut out, &mut ws)?;
        Ok(out)
    }
}

// ============================================================================
// HipFftPlan2dF16: 2D & Batched FP16 (`half2`) Complex FFT
// ============================================================================

/// AMD HIP GPU 2D & batched `FP16` (`half2` storage, `FP32` compute accumulation) complex FFT
/// plan over row-major `(rows, cols)` matrices.
///
/// Supports any `(rows, cols)` where each axis is supported by [`HipFftPlanF16`] (power-of-two
/// `<= 8192` or 7-smooth `<= 4096`).
pub struct HipFftPlan2dF16 {
    rows: usize,
    cols: usize,
    ctx: &'static HipContext,
    kernels: &'static Fp16Kernels,
    row_plan: HipFftPlanF16,
    col_plan: HipFftPlanF16,
}

impl fmt::Debug for HipFftPlan2dF16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipFftPlan2dF16")
            .field("shape", &(self.rows, self.cols))
            .finish()
    }
}

impl HipFftPlan2dF16 {
    /// Construct a 2D `FP16` complex GPU FFT plan on [`HipContext::global`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn new(rows: usize, cols: usize) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context(ctx, rows, cols)
    }

    /// Construct a 2D `FP16` complex GPU FFT plan bound to `ctx`.
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn with_context(
        ctx: &'static HipContext,
        rows: usize,
        cols: usize,
    ) -> Result<Self, HipFftError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let total = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;

        let row_plan = HipFftPlanF16::with_context(ctx, cols)?;
        let col_plan = HipFftPlanF16::with_context(ctx, rows)?;
        let kernels = row_plan.kernels();

        Ok(Self {
            rows,
            cols,
            ctx,
            kernels,
            row_plan,
            col_plan,
        })
    }

    /// Matrix dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Total complex elements per 2D plane (`rows * cols`).
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub const fn context(&self) -> &'static HipContext {
        self.ctx
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, HipFftError> {
        if batch == 0 || self.rows <= 1 || self.cols <= 1 {
            return Ok(0);
        }

        let raw = batch
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow.into())
    }

    /// Required VRAM scratch bytes for `batch` 2D `FP16` planes.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_target(
        &self,
        target: &mut DispatchTarget<'_>,
        data_buf: &HipBuffer,
        data_offset: usize,
        scratch: Option<&HipBuffer>,
        scratch_offset: usize,
        batch: usize,
        inverse: bool,
        scale: f64,
    ) -> Result<(), HipFftError> {
        if batch == 0 || self.len() == 1 {
            return Ok(());
        }

        let b_rows = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
        let b_cols = batch.checked_mul(self.cols).ok_or(FftError::SizeOverflow)?;

        // SAFETY: Caller guarantees buffer capacities, non-aliasing, and lifetimes.
        unsafe {
            if self.rows == 1 {
                return self.row_plan.encode_target(
                    target,
                    data_buf,
                    data_offset,
                    batch,
                    inverse,
                    scale,
                );
            }

            if self.cols == 1 {
                return self.col_plan.encode_target(
                    target,
                    data_buf,
                    data_offset,
                    batch,
                    inverse,
                    scale,
                );
            }

            let Some(scr) = scratch else {
                return Err(HipError::InvalidArgument {
                    message: "missing VRAM scratch for HipFftPlan2dF16".into(),
                }
                .into());
            };

            self.row_plan
                .encode_target(target, data_buf, data_offset, b_rows, inverse, 1.0)?;
            encode_transpose_f16_target(
                target,
                self.kernels,
                data_buf,
                data_offset,
                scr,
                scratch_offset,
                self.rows,
                self.cols,
                batch,
            )?;
            self.col_plan
                .encode_target(target, scr, scratch_offset, b_cols, inverse, scale)?;
            encode_transpose_f16_target(
                target,
                self.kernels,
                scr,
                scratch_offset,
                data_buf,
                data_offset,
                self.cols,
                self.rows,
                batch,
            )?;
        }

        Ok(())
    }

    /// Record `batch` in-place 2D `FP16` FFTs into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`] if buffers are undersized.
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
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if data_buf.logical_bytes() < need_data {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipFftPlan2dF16 data".into(),
            }
            .into());
        }

        let need_scr = self.checked_scratch_bytes(batch)?;
        let scr_opt =
            graph.resolve_scratch(scratch.into(), need_scr, &[data_buf], "HipFftPlan2dF16")?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len()).unwrap_or(1.0);

        let mut ops = Vec::with_capacity(2);
        ops.push(data_buf);
        if let Some(sc) = scr_opt {
            ops.push(sc);
        }

        graph.push_step(&ops, move |target, arena, offsets| {
            let (db, doff) = data_buf.resolve(arena, offsets)?;
            let sc = match scr_opt {
                Some(s) => Some(s.resolve(arena, offsets)?),
                None => None,
            };
            let (sb, soff) = match sc {
                Some((b, o)) => (Some(b), o),
                None => (None, 0),
            };

            // SAFETY: Graph lifetime `'b` guarantees `self` and buffers stay alive across replay.
            unsafe { self.encode_target(target, db, doff, sb, soff, batch, inverse, scale) }
        });

        Ok(())
    }

    /// Execute `batch` in-place 2D `FP16` FFTs directly on VRAM-resident buffers (zero PCIe DMA).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are undersized or execution fails.
    pub fn execute_f16_bits_device(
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

        let need_data = batch
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_scr = self.checked_scratch_bytes(batch)?;

        if data.logical_bytes() < need_data {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipFftPlan2dF16 data".into(),
            }
            .into());
        }

        if need_scr > 0
            && scratch
                .as_deref()
                .is_none_or(|b| b.logical_bytes() < need_scr)
        {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small or missing for HipFftPlan2dF16 scratch".into(),
            }
            .into());
        }

        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len()).unwrap_or(1.0);

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);

        // SAFETY: Validated buffers remain live and exclusive through `flight.synchronize()`.
        unsafe {
            self.encode_target(
                &mut target,
                data,
                0,
                scratch.as_deref(),
                0,
                batch,
                inverse,
                scale,
            )?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Capture an in-place VRAM-resident 2D `FP16` FFT into a [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are undersized or capture fails.
    pub fn capture_device_graph(
        &self,
        data: &HipBuffer,
        scratch: Option<&HipBuffer>,
        batch: usize,
        dir: Direction,
        norm: Normalization,
    ) -> Result<HipCapturedPlan, HipFftError> {
        let need_data = batch
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_scr = self.checked_scratch_bytes(batch)?;

        if data.logical_bytes() < need_data {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipFftPlan2dF16 data".into(),
            }
            .into());
        }

        if need_scr > 0 && scratch.is_none_or(|b| b.logical_bytes() < need_scr) {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small or missing for HipFftPlan2dF16 scratch".into(),
            }
            .into());
        }

        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len()).unwrap_or(1.0);

        HipCapturedPlan::capture(self.ctx, |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe { self.encode_target(target, data, 0, scratch, 0, batch, inverse, scale) }
        })
    }

    /// Execute a contiguous batch of 2D `FP16` FFTs on packed `[u16; 2]` pairs reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn transform_bits_batch_with(
        &self,
        batch_data: &mut [[u16; 2]],
        dir: Direction,
        norm: Normalization,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if batch_data.is_empty() {
            return Ok(());
        }

        let plane = self.len();

        if !batch_data.len().is_multiple_of(plane) {
            return Err(FftError::BatchLengthMismatch {
                stride: plane,
                actual: batch_data.len(),
            }
            .into());
        }

        let batch = batch_data.len() / plane;
        let data_bytes = batch_data
            .len()
            .checked_mul(F16_COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let scr_bytes = self.checked_scratch_bytes(batch)?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, plane).unwrap_or(1.0);

        let (flight, pin, dev, scratch) = ws.acquire_inplace(data_bytes, scr_bytes)?;
        pin.as_mut_slice::<[u16; 2]>(batch_data.len())
            .copy_from_slice(batch_data);

        flight.record_start()?;

        // SAFETY: Pooled buffers remain live until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin, dev, data_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_target(
                &mut target,
                dev,
                0,
                scratch.as_deref(),
                0,
                batch,
                inverse,
                scale,
            )?;
            flight.download_async(dev, pin, data_bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        batch_data.copy_from_slice(pin.as_slice::<[u16; 2]>(batch_data.len()));
        ws.set_last_gpu_ms(elapsed);

        Ok(())
    }

    /// Execute a contiguous batch of forward 2D `FP16` FFTs on packed `[u16; 2]` pairs.
    ///
    /// # Errors
    ///
    /// See [`Self::transform_bits_batch_with`].
    pub fn forward_bits_batch_with(
        &self,
        batch_data: &mut [[u16; 2]],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.transform_bits_batch_with(
            batch_data,
            Direction::Forward,
            Normalization::Unnormalized,
            ws,
        )
    }

    /// Execute a contiguous batch of normalized inverse 2D `FP16` FFTs on packed `[u16; 2]` pairs.
    ///
    /// # Errors
    ///
    /// See [`Self::transform_bits_batch_with`].
    pub fn inverse_normalized_bits_batch_with(
        &self,
        batch_data: &mut [[u16; 2]],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.transform_bits_batch_with(
            batch_data,
            Direction::Inverse,
            Normalization::Normalized,
            ws,
        )
    }

    /// Execute a contiguous batch of 2D `FP16` FFTs converting [`Complex32`] slices to/from packed
    /// `FP16` directly in pinned host memory.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn transform_f32_batch_with(
        &self,
        batch_data: &mut [Complex32],
        dir: Direction,
        norm: Normalization,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if batch_data.is_empty() {
            return Ok(());
        }

        let plane = self.len();

        if !batch_data.len().is_multiple_of(plane) {
            return Err(FftError::BatchLengthMismatch {
                stride: plane,
                actual: batch_data.len(),
            }
            .into());
        }

        let batch = batch_data.len() / plane;
        let data_bytes = batch_data
            .len()
            .checked_mul(F16_COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let scr_bytes = self.checked_scratch_bytes(batch)?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, plane).unwrap_or(1.0);

        let (flight, pin, dev, scratch) = ws.acquire_inplace(data_bytes, scr_bytes)?;

        for (dst, &z) in pin
            .as_mut_slice::<[u16; 2]>(batch_data.len())
            .iter_mut()
            .zip(batch_data.iter())
        {
            *dst = complex32_to_f16_bits(z);
        }

        flight.record_start()?;

        // SAFETY: Pooled buffers remain live until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin, dev, data_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_target(
                &mut target,
                dev,
                0,
                scratch.as_deref(),
                0,
                batch,
                inverse,
                scale,
            )?;
            flight.download_async(dev, pin, data_bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();

        let data_len = batch_data.len();
        for (dst, &raw) in batch_data
            .iter_mut()
            .zip(pin.as_slice::<[u16; 2]>(data_len).iter())
        {
            *dst = f16_bits_to_complex32(raw);
        }

        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Execute a contiguous batch of forward 2D `FP16` FFTs on [`Complex32`] buffers.
    ///
    /// # Errors
    ///
    /// See [`Self::transform_f32_batch_with`].
    pub fn forward_f32_batch_with(
        &self,
        batch_data: &mut [Complex32],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.transform_f32_batch_with(
            batch_data,
            Direction::Forward,
            Normalization::Unnormalized,
            ws,
        )
    }

    /// Execute a contiguous batch of normalized inverse 2D `FP16` FFTs on [`Complex32`] buffers.
    ///
    /// # Errors
    ///
    /// See [`Self::transform_f32_batch_with`].
    pub fn inverse_normalized_f32_batch_with(
        &self,
        batch_data: &mut [Complex32],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.transform_f32_batch_with(
            batch_data,
            Direction::Inverse,
            Normalization::Normalized,
            ws,
        )
    }
}

// ============================================================================
// HipFftPlan3dF16: 3D & Batched FP16 (`half2`) Complex FFT
// ============================================================================

/// AMD HIP GPU 3D & batched `FP16` (`half2` storage, `FP32` compute accumulation) complex FFT
/// plan over row-major `(d0, d1, d2)` volumes.
///
/// Supports any `(d0, d1, d2)` where each axis is supported by [`HipFftPlanF16`] (power-of-two
/// `<= 8192` or 7-smooth `<= 4096`), using a 3-cyclic-transpose + fused `scale_copy_f16` pipeline
/// when all three axes `> 1`.
pub struct HipFftPlan3dF16 {
    d0: usize,
    d1: usize,
    d2: usize,
    ctx: &'static HipContext,
    kernels: &'static Fp16Kernels,
    plan_d0: HipFftPlanF16,
    plan_d1: HipFftPlanF16,
    plan_d2: HipFftPlanF16,
}

impl fmt::Debug for HipFftPlan3dF16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipFftPlan3dF16")
            .field("shape", &(self.d0, self.d1, self.d2))
            .finish()
    }
}

impl HipFftPlan3dF16 {
    /// Construct a 3D `FP16` complex GPU FFT plan on [`HipContext::global`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn new(d0: usize, d1: usize, d2: usize) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context(ctx, d0, d1, d2)
    }

    /// Construct a 3D `FP16` complex GPU FFT plan bound to `ctx`.
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn with_context(
        ctx: &'static HipContext,
        d0: usize,
        d1: usize,
        d2: usize,
    ) -> Result<Self, HipFftError> {
        if d0 == 0 || d1 == 0 || d2 == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let total = d0
            .checked_mul(d1)
            .and_then(|v| v.checked_mul(d2))
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;

        let plan_d0 = HipFftPlanF16::with_context(ctx, d0)?;
        let plan_d1 = HipFftPlanF16::with_context(ctx, d1)?;
        let plan_d2 = HipFftPlanF16::with_context(ctx, d2)?;
        let kernels = plan_d0.kernels();

        Ok(Self {
            d0,
            d1,
            d2,
            ctx,
            kernels,
            plan_d0,
            plan_d1,
            plan_d2,
        })
    }

    /// Volume dimensions `(d0, d1, d2)`.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> (usize, usize, usize) {
        (self.d0, self.d1, self.d2)
    }

    /// Total complex elements per 3D volume (`d0 * d1 * d2`).
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.d0 * self.d1 * self.d2
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub const fn context(&self) -> &'static HipContext {
        self.ctx
    }

    #[inline]
    const fn needs_transpose(&self) -> bool {
        (self.d1 > 1 && self.d2 > 1) || (self.d0 > 1 && self.d1 * self.d2 > 1)
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, HipFftError> {
        if batch == 0 || !self.needs_transpose() {
            return Ok(0);
        }

        let raw = batch
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow.into())
    }

    /// Required VRAM scratch bytes for `batch` 3D `FP16` volumes.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_target(
        &self,
        target: &mut DispatchTarget<'_>,
        data_buf: &HipBuffer,
        data_offset: usize,
        scratch: Option<&HipBuffer>,
        scratch_offset: usize,
        batch: usize,
        inverse: bool,
        scale: f64,
    ) -> Result<(), HipFftError> {
        let vol = self.len();
        if batch == 0 || vol == 1 {
            return Ok(());
        }

        let total = batch.checked_mul(vol).ok_or(FftError::SizeOverflow)?;
        let total_u32 = to_u32(total)?;

        // SAFETY: Caller guarantees buffer capacities, non-aliasing, and lifetimes.
        unsafe {
            // Fast 3-cyclic-transpose + fused `scale_copy_f16` when all three axes > 1.
            if self.d0 > 1 && self.d1 > 1 && self.d2 > 1 {
                let Some(scr) = scratch else {
                    return Err(HipError::InvalidArgument {
                        message: "missing VRAM scratch for HipFftPlan3dF16".into(),
                    }
                    .into());
                };

                let b2 = batch
                    .checked_mul(self.d0 * self.d1)
                    .ok_or(FftError::SizeOverflow)?;
                let b1 = batch
                    .checked_mul(self.d2 * self.d0)
                    .ok_or(FftError::SizeOverflow)?;
                let b0 = batch
                    .checked_mul(self.d1 * self.d2)
                    .ok_or(FftError::SizeOverflow)?;

                self.plan_d2
                    .encode_target(target, data_buf, data_offset, b2, inverse, 1.0)?;
                encode_transpose_f16_target(
                    target,
                    self.kernels,
                    data_buf,
                    data_offset,
                    scr,
                    scratch_offset,
                    self.d0 * self.d1,
                    self.d2,
                    batch,
                )?;
                self.plan_d1
                    .encode_target(target, scr, scratch_offset, b1, inverse, 1.0)?;
                encode_transpose_f16_target(
                    target,
                    self.kernels,
                    scr,
                    scratch_offset,
                    data_buf,
                    data_offset,
                    self.d2 * self.d0,
                    self.d1,
                    batch,
                )?;
                self.plan_d0
                    .encode_target(target, data_buf, data_offset, b0, inverse, 1.0)?;
                encode_transpose_f16_target(
                    target,
                    self.kernels,
                    data_buf,
                    data_offset,
                    scr,
                    scratch_offset,
                    self.d1 * self.d2,
                    self.d0,
                    batch,
                )?;

                let copy_params = ScaleCopyParams {
                    count: total_u32,
                    _pad0: 0,
                    scale_hi: scale as f32,
                    scale_lo: 0.0,
                    scale_f64: scale,
                };
                target.launch_1d(
                    &self.kernels.scale_copy_f16,
                    &[(scr, scratch_offset), (data_buf, data_offset)],
                    &copy_params,
                    total,
                )?;

                return Ok(());
            }

            let scale_d0 = if self.d0 > 1 { scale } else { 1.0 };
            let scale_d1 = if self.d0 == 1 && self.d1 > 1 {
                scale
            } else {
                1.0
            };
            let scale_d2 = if self.d0 == 1 && self.d1 == 1 {
                scale
            } else {
                1.0
            };

            if self.d2 > 1 {
                let b2 = batch
                    .checked_mul(self.d0 * self.d1)
                    .ok_or(FftError::SizeOverflow)?;
                self.plan_d2
                    .encode_target(target, data_buf, data_offset, b2, inverse, scale_d2)?;
            }

            if self.d1 > 1 {
                if self.d2 > 1 {
                    let Some(scr) = scratch else {
                        return Err(HipError::InvalidArgument {
                            message: "missing VRAM scratch for HipFftPlan3dF16".into(),
                        }
                        .into());
                    };
                    let b1 = batch
                        .checked_mul(self.d0 * self.d2)
                        .ok_or(FftError::SizeOverflow)?;

                    encode_transpose_f16_target(
                        target,
                        self.kernels,
                        data_buf,
                        data_offset,
                        scr,
                        scratch_offset,
                        self.d1,
                        self.d2,
                        batch * self.d0,
                    )?;
                    self.plan_d1.encode_target(
                        target,
                        scr,
                        scratch_offset,
                        b1,
                        inverse,
                        scale_d1,
                    )?;
                    encode_transpose_f16_target(
                        target,
                        self.kernels,
                        scr,
                        scratch_offset,
                        data_buf,
                        data_offset,
                        self.d2,
                        self.d1,
                        batch * self.d0,
                    )?;
                } else {
                    let b1 = batch.checked_mul(self.d0).ok_or(FftError::SizeOverflow)?;
                    self.plan_d1.encode_target(
                        target,
                        data_buf,
                        data_offset,
                        b1,
                        inverse,
                        scale_d1,
                    )?;
                }
            }

            if self.d0 > 1 {
                let plane = self.d1 * self.d2;

                if plane > 1 {
                    let Some(scr) = scratch else {
                        return Err(HipError::InvalidArgument {
                            message: "missing VRAM scratch for HipFftPlan3dF16".into(),
                        }
                        .into());
                    };
                    let b0 = batch.checked_mul(plane).ok_or(FftError::SizeOverflow)?;

                    encode_transpose_f16_target(
                        target,
                        self.kernels,
                        data_buf,
                        data_offset,
                        scr,
                        scratch_offset,
                        self.d0,
                        plane,
                        batch,
                    )?;
                    self.plan_d0.encode_target(
                        target,
                        scr,
                        scratch_offset,
                        b0,
                        inverse,
                        scale_d0,
                    )?;
                    encode_transpose_f16_target(
                        target,
                        self.kernels,
                        scr,
                        scratch_offset,
                        data_buf,
                        data_offset,
                        plane,
                        self.d0,
                        batch,
                    )?;
                } else if !is_unit_scale(scale_d0) || self.d0 > 1 {
                    self.plan_d0.encode_target(
                        target,
                        data_buf,
                        data_offset,
                        batch,
                        inverse,
                        scale_d0,
                    )?;
                }
            }
        }

        Ok(())
    }

    /// Record `batch` in-place 3D `FP16` FFTs into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`] if buffers are undersized.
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
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if data_buf.logical_bytes() < need_data {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipFftPlan3dF16 data".into(),
            }
            .into());
        }

        let need_scr = self.checked_scratch_bytes(batch)?;
        let scr_opt =
            graph.resolve_scratch(scratch.into(), need_scr, &[data_buf], "HipFftPlan3dF16")?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len()).unwrap_or(1.0);

        let mut ops = Vec::with_capacity(2);
        ops.push(data_buf);
        if let Some(sc) = scr_opt {
            ops.push(sc);
        }

        graph.push_step(&ops, move |target, arena, offsets| {
            let (db, doff) = data_buf.resolve(arena, offsets)?;
            let sc = match scr_opt {
                Some(s) => Some(s.resolve(arena, offsets)?),
                None => None,
            };
            let (sb, soff) = match sc {
                Some((b, o)) => (Some(b), o),
                None => (None, 0),
            };

            // SAFETY: Graph lifetime `'b` guarantees `self` and buffers stay alive across replay.
            unsafe { self.encode_target(target, db, doff, sb, soff, batch, inverse, scale) }
        });

        Ok(())
    }

    /// Execute `batch` in-place 3D `FP16` FFTs directly on VRAM-resident buffers (zero PCIe DMA).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are undersized or execution fails.
    pub fn execute_f16_bits_device(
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

        let need_data = batch
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_scr = self.checked_scratch_bytes(batch)?;

        if data.logical_bytes() < need_data {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipFftPlan3dF16 data".into(),
            }
            .into());
        }

        if need_scr > 0
            && scratch
                .as_deref()
                .is_none_or(|b| b.logical_bytes() < need_scr)
        {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small or missing for HipFftPlan3dF16 scratch".into(),
            }
            .into());
        }

        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len()).unwrap_or(1.0);

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);

        // SAFETY: Validated buffers remain live and exclusive through `flight.synchronize()`.
        unsafe {
            self.encode_target(
                &mut target,
                data,
                0,
                scratch.as_deref(),
                0,
                batch,
                inverse,
                scale,
            )?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Capture an in-place VRAM-resident 3D `FP16` FFT into a [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are undersized or capture fails.
    pub fn capture_device_graph(
        &self,
        data: &HipBuffer,
        scratch: Option<&HipBuffer>,
        batch: usize,
        dir: Direction,
        norm: Normalization,
    ) -> Result<HipCapturedPlan, HipFftError> {
        let need_data = batch
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(F16_COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_scr = self.checked_scratch_bytes(batch)?;

        if data.logical_bytes() < need_data {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipFftPlan3dF16 data".into(),
            }
            .into());
        }

        if need_scr > 0 && scratch.is_none_or(|b| b.logical_bytes() < need_scr) {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small or missing for HipFftPlan3dF16 scratch".into(),
            }
            .into());
        }

        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len()).unwrap_or(1.0);

        HipCapturedPlan::capture(self.ctx, |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe { self.encode_target(target, data, 0, scratch, 0, batch, inverse, scale) }
        })
    }

    /// Execute a contiguous batch of 3D `FP16` FFTs on packed `[u16; 2]` pairs reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn transform_bits_batch_with(
        &self,
        batch_data: &mut [[u16; 2]],
        dir: Direction,
        norm: Normalization,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if batch_data.is_empty() {
            return Ok(());
        }

        let vol = self.len();

        if !batch_data.len().is_multiple_of(vol) {
            return Err(FftError::BatchLengthMismatch {
                stride: vol,
                actual: batch_data.len(),
            }
            .into());
        }

        let batch = batch_data.len() / vol;
        let data_bytes = batch_data
            .len()
            .checked_mul(F16_COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let scr_bytes = self.checked_scratch_bytes(batch)?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, vol).unwrap_or(1.0);

        let (flight, pin, dev, scratch) = ws.acquire_inplace(data_bytes, scr_bytes)?;
        pin.as_mut_slice::<[u16; 2]>(batch_data.len())
            .copy_from_slice(batch_data);

        flight.record_start()?;

        // SAFETY: Pooled buffers remain live until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin, dev, data_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_target(
                &mut target,
                dev,
                0,
                scratch.as_deref(),
                0,
                batch,
                inverse,
                scale,
            )?;
            flight.download_async(dev, pin, data_bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        batch_data.copy_from_slice(pin.as_slice::<[u16; 2]>(batch_data.len()));
        ws.set_last_gpu_ms(elapsed);

        Ok(())
    }

    /// Execute a contiguous batch of forward 3D `FP16` FFTs on packed `[u16; 2]` pairs.
    ///
    /// # Errors
    ///
    /// See [`Self::transform_bits_batch_with`].
    pub fn forward_bits_batch_with(
        &self,
        batch_data: &mut [[u16; 2]],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.transform_bits_batch_with(
            batch_data,
            Direction::Forward,
            Normalization::Unnormalized,
            ws,
        )
    }

    /// Execute a contiguous batch of normalized inverse 3D `FP16` FFTs on packed `[u16; 2]` pairs.
    ///
    /// # Errors
    ///
    /// See [`Self::transform_bits_batch_with`].
    pub fn inverse_normalized_bits_batch_with(
        &self,
        batch_data: &mut [[u16; 2]],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.transform_bits_batch_with(
            batch_data,
            Direction::Inverse,
            Normalization::Normalized,
            ws,
        )
    }

    /// Execute a contiguous batch of 3D `FP16` FFTs converting [`Complex32`] slices to/from packed
    /// `FP16` directly in pinned host memory.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn transform_f32_batch_with(
        &self,
        batch_data: &mut [Complex32],
        dir: Direction,
        norm: Normalization,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if batch_data.is_empty() {
            return Ok(());
        }

        let vol = self.len();

        if !batch_data.len().is_multiple_of(vol) {
            return Err(FftError::BatchLengthMismatch {
                stride: vol,
                actual: batch_data.len(),
            }
            .into());
        }

        let batch = batch_data.len() / vol;
        let data_bytes = batch_data
            .len()
            .checked_mul(F16_COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let scr_bytes = self.checked_scratch_bytes(batch)?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, vol).unwrap_or(1.0);

        let (flight, pin, dev, scratch) = ws.acquire_inplace(data_bytes, scr_bytes)?;

        for (dst, &z) in pin
            .as_mut_slice::<[u16; 2]>(batch_data.len())
            .iter_mut()
            .zip(batch_data.iter())
        {
            *dst = complex32_to_f16_bits(z);
        }

        flight.record_start()?;

        // SAFETY: Pooled buffers remain live until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin, dev, data_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_target(
                &mut target,
                dev,
                0,
                scratch.as_deref(),
                0,
                batch,
                inverse,
                scale,
            )?;
            flight.download_async(dev, pin, data_bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();

        let data_len = batch_data.len();
        for (dst, &raw) in batch_data
            .iter_mut()
            .zip(pin.as_slice::<[u16; 2]>(data_len).iter())
        {
            *dst = f16_bits_to_complex32(raw);
        }

        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Execute a contiguous batch of forward 3D `FP16` FFTs on [`Complex32`] buffers.
    ///
    /// # Errors
    ///
    /// See [`Self::transform_f32_batch_with`].
    pub fn forward_f32_batch_with(
        &self,
        batch_data: &mut [Complex32],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.transform_f32_batch_with(
            batch_data,
            Direction::Forward,
            Normalization::Unnormalized,
            ws,
        )
    }

    /// Execute a contiguous batch of normalized inverse 3D `FP16` FFTs on [`Complex32`] buffers.
    ///
    /// # Errors
    ///
    /// See [`Self::transform_f32_batch_with`].
    pub fn inverse_normalized_f32_batch_with(
        &self,
        batch_data: &mut [Complex32],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.transform_f32_batch_with(
            batch_data,
            Direction::Inverse,
            Normalization::Normalized,
            ws,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use furrier_core::{FftPlan, RfftPlan};

    #[test]
    fn fp16_even_rfft_unpack_pack_reference_matches_cpu_rfft() {
        for &n in &[16usize, 64, 256] {
            let half = n / 2;
            let spec_len = n / 2 + 1;
            let amp = 0.25 / (n as f32).sqrt();

            let real_bits: Vec<u16> = (0..n)
                .map(|i| f32_to_f16_bits(amp * ((i as f32) * 0.19 - 0.4).sin()))
                .collect();
            let real_f32: Vec<f32> = real_bits.iter().map(|&b| f16_bits_to_f32(b)).collect();

            let half_tw: Vec<Complex32> = (0..half)
                .map(|k| {
                    let (s, c) = ((k as f64) / (half as f64)).sin_cos_pi();
                    Complex32::new(c as f32, (-s) as f32)
                })
                .collect();

            // Simulate GPU even RFFT: reinterpret `N` binary16 reals as `N/2` half2 pairs -> FFT -> unpack.
            let mut z: Vec<Complex32> = (0..half)
                .map(|i| Complex32::new(real_f32[2 * i], real_f32[2 * i + 1]))
                .collect();
            let fft_half = FftPlan::<f32>::new(half).unwrap();
            fft_half.forward_in_place(&mut z).unwrap();
            for v in &mut z {
                *v = f16_bits_to_complex32(complex32_to_f16_bits(*v));
            }

            let mut spec = vec![Complex32::new(0.0, 0.0); spec_len];
            spec[0] = Complex32::new(z[0].re + z[0].im, 0.0);
            spec[half] = Complex32::new(z[0].re - z[0].im, 0.0);
            for k in 1..half {
                let a = z[k];
                let b = z[half - k].conj();
                let even = (a + b) * 0.5;
                let odd = Complex32::new(0.5 * (a.im - b.im), 0.5 * (b.re - a.re));
                spec[k] = f16_bits_to_complex32(complex32_to_f16_bits(even + odd * half_tw[k]));
            }

            let oracle = RfftPlan::<f32>::new(n).unwrap().forward(&real_f32).unwrap();
            let mut err2 = 0.0_f64;
            let mut ref2 = 0.0_f64;
            for (&g, &w) in spec.iter().zip(oracle.iter()) {
                let dr = f64::from(g.re - w.re);
                let di = f64::from(g.im - w.im);
                err2 += dr * dr + di * di;
                ref2 += f64::from(w.re) * f64::from(w.re) + f64::from(w.im) * f64::from(w.im);
            }
            let rel = (err2 / ref2.max(1e-30)).sqrt();
            assert!(rel < 4e-3, "FP16 even RFFT N={n} rel_err={rel:.3e}");

            // Simulate GPU even IRFFT: pack -> inverse half FFT with `scale = 1/N`.
            let mut z_inv = vec![Complex32::new(0.0, 0.0); half];
            z_inv[0] = Complex32::new(spec[0].re + spec[half].re, spec[0].re - spec[half].re);
            for k in 1..half {
                let a = spec[k];
                let b = spec[half - k].conj();
                let sum = a + b;
                let diff = a - b;
                let rot = diff * half_tw[k].conj();
                z_inv[k] = f16_bits_to_complex32(complex32_to_f16_bits(Complex32::new(
                    sum.re - rot.im,
                    sum.im + rot.re,
                )));
            }
            fft_half.inverse_in_place(&mut z_inv).unwrap();
            let inv_n = 1.0_f32 / (n as f32);
            let mut back = vec![0.0_f32; n];
            for i in 0..half {
                back[2 * i] = f16_bits_to_f32(f32_to_f16_bits(z_inv[i].re * inv_n));
                back[2 * i + 1] = f16_bits_to_f32(f32_to_f16_bits(z_inv[i].im * inv_n));
            }

            let mut rt_err2 = 0.0_f64;
            let mut orig2 = 0.0_f64;
            for (&g, &w) in back.iter().zip(real_f32.iter()) {
                let d = f64::from(g - w);
                rt_err2 += d * d;
                orig2 += f64::from(w) * f64::from(w);
            }
            let rt_rel = (rt_err2 / orig2.max(1e-30)).sqrt();
            assert!(rt_rel < 6e-3, "FP16 even IRFFT N={n} rt_rel={rt_rel:.3e}");
        }
    }
}
