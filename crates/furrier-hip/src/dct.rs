//! AMD HIP/ROCm GPU Discrete Cosine (`HipDctPlan<S>`, `HipDctPlan2D<S>`) and Discrete Sine
//! (`HipDstPlan<S>`, `HipDstPlan2D<S>`) plans (Types I–IV, unnormalized and orthonormal) for
//! native `FP32` (`f32`), ~48-bit `ds_float2` (`f64` default on RDNA), and native `FP64` (CDNA).
//!
//! Matches [`furrier_core::DctPlan`] / [`furrier_core::DstPlan`] conventions and supports host
//! slice execution, VRAM-resident [`cauldrun_hip::HipBuffer`] dispatch with automatic `HipGraphExec`
//! caching, explicit [`HipCapturedPlan`] capture, and composable [`HipFftGraph`] chaining.
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use broomstick_core::Float;
use cauldrun_hip::{HipBuffer, HipContext, HipError, HipFlight};
use furrier_core::{DctNorm, DctType, DstType, FftError};

use crate::HipFftError;
use crate::graph::{
    DispatchTarget, GraphCacheKey, HipCapturedPlan, HipFftGraph, HipGraphBuffer, HipGraphScratch,
    PlanGraphCache,
};
use crate::kernels::{DctParams, GpuPrecision, PrecisionKernels};
use crate::plan1d::{
    HipFftPlan, SUB_BUFFER_ALIGN, checked_align_up, encode_transpose_real_target, to_u32,
};
use crate::rfft::HipRfftPlan;
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuTrigKind {
    Type1,
    Type2,
    Type3,
    Type4,
}

enum GpuTrigInner<S: HipScalar> {
    Type1 {
        m2: usize,
        rfft: HipRfftPlan<S>,
    },
    Type23 {
        rfft: HipRfftPlan<S>,
        twiddles: HipBuffer,
    },
    Type4Even {
        half: usize,
        fft: HipFftPlan<S>,
        pre_twiddles: HipBuffer,
        post_twiddles: HipBuffer,
    },
    Type4Odd {
        two_n: usize,
        fft: HipFftPlan<S>,
        pre_twiddles: HipBuffer,
        post_twiddles: HipBuffer,
    },
}

struct HipTrigCore<S: HipScalar> {
    len: usize,
    kind: GpuTrigKind,
    is_dst: bool,
    norm: DctNorm,
    ctx: &'static HipContext,
    prec: GpuPrecision,
    kernels: &'static PrecisionKernels,
    inner: GpuTrigInner<S>,
    graph_cache: PlanGraphCache,
    _scalar: PhantomData<S>,
}

impl<S: HipScalar> HipTrigCore<S> {
    fn new(
        ctx: &'static HipContext,
        len: usize,
        kind: GpuTrigKind,
        is_dst: bool,
        norm: DctNorm,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if len == 0 {
            return Err(FftError::ZeroLength.into());
        }
        if kind == GpuTrigKind::Type1 && !is_dst && len < 2 {
            return Err(FftError::LengthTooSmall {
                min: 2,
                actual: len,
            }
            .into());
        }
        let _ = to_u32(len)?;
        let prec = S::resolve_precision(ctx, precision);
        let kernels = PrecisionKernels::for_precision(prec)?;

        let inner = match kind {
            GpuTrigKind::Type1 => {
                let m2 = if is_dst {
                    len.checked_add(1)
                        .and_then(|v| v.checked_mul(2))
                        .ok_or(FftError::SizeOverflow)?
                } else {
                    (len - 1).checked_mul(2).ok_or(FftError::SizeOverflow)?
                };
                let _ = to_u32(m2)?;
                let rfft = HipRfftPlan::<S>::with_context_and_precision(ctx, m2, precision)?;
                GpuTrigInner::Type1 { m2, rfft }
            }
            GpuTrigKind::Type2 | GpuTrigKind::Type3 => {
                let rfft = HipRfftPlan::<S>::with_context_and_precision(ctx, len, precision)?;
                let spec_len = rfft.spectrum_len();
                let sign = if kind == GpuTrigKind::Type2 {
                    -1.0_f64
                } else {
                    1.0_f64
                };
                let host_tw: Vec<(f64, f64)> = (0..spec_len)
                    .map(|k| {
                        let angle_pi = sign * (k as f64) / (2.0 * (len as f64));
                        let (s, c) = angle_pi.sin_cos_pi();
                        (c, s)
                    })
                    .collect();
                let twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;
                GpuTrigInner::Type23 { rfft, twiddles }
            }
            GpuTrigKind::Type4 => {
                if len.is_multiple_of(2) {
                    let half = len / 2;
                    let fft = HipFftPlan::<S>::with_context_and_precision(ctx, half, precision)?;
                    let pre_host: Vec<(f64, f64)> = (0..half)
                        .map(|m| {
                            let angle_pi = -((4 * m + 1) as f64) / (4.0 * (len as f64));
                            let (s, c) = angle_pi.sin_cos_pi();
                            (c, s)
                        })
                        .collect();
                    let post_host: Vec<(f64, f64)> = (0..half)
                        .map(|r| {
                            let angle_pi = -(r as f64) / (len as f64);
                            let (s, c) = angle_pi.sin_cos_pi();
                            (c, s)
                        })
                        .collect();
                    let pre_twiddles = S::upload_complex_table(ctx, prec, &pre_host)?;
                    let post_twiddles = S::upload_complex_table(ctx, prec, &post_host)?;
                    GpuTrigInner::Type4Even {
                        half,
                        fft,
                        pre_twiddles,
                        post_twiddles,
                    }
                } else {
                    let two_n = len.checked_mul(2).ok_or(FftError::SizeOverflow)?;
                    let _ = to_u32(two_n)?;
                    let fft = HipFftPlan::<S>::with_context_and_precision(ctx, two_n, precision)?;
                    let pre_host: Vec<(f64, f64)> = (0..len)
                        .map(|i| {
                            let angle_pi = -((2 * i + 1) as f64) / (4.0 * (len as f64));
                            let (s, c) = angle_pi.sin_cos_pi();
                            (c, s)
                        })
                        .collect();
                    let post_host: Vec<(f64, f64)> = (0..len)
                        .map(|k| {
                            let angle_pi = -(k as f64) / (2.0 * (len as f64));
                            let (s, c) = angle_pi.sin_cos_pi();
                            (c, s)
                        })
                        .collect();
                    let pre_twiddles = S::upload_complex_table(ctx, prec, &pre_host)?;
                    let post_twiddles = S::upload_complex_table(ctx, prec, &post_host)?;
                    GpuTrigInner::Type4Odd {
                        two_n,
                        fft,
                        pre_twiddles,
                        post_twiddles,
                    }
                }
            }
        };

        Ok(Self {
            len,
            kind,
            is_dst,
            norm,
            ctx,
            prec,
            kernels,
            inner,
            graph_cache: PlanGraphCache::new(),
            _scalar: PhantomData,
        })
    }

    fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, HipFftError> {
        if batch == 0 {
            return Ok(0);
        }
        let rbytes = self.prec.real_bytes();
        let cbytes = self.prec.complex_bytes();
        match &self.inner {
            GpuTrigInner::Type1 { m2, rfft } => {
                let work_raw = batch
                    .checked_mul(*m2)
                    .and_then(|v| v.checked_mul(rbytes))
                    .ok_or(FftError::SizeOverflow)?;
                let work_bytes =
                    checked_align_up(work_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let spec_raw = batch
                    .checked_mul(rfft.spectrum_len())
                    .and_then(|v| v.checked_mul(cbytes))
                    .ok_or(FftError::SizeOverflow)?;
                let spec_bytes =
                    checked_align_up(spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner = rfft.checked_scratch_bytes(batch)?;
                work_bytes
                    .checked_add(spec_bytes)
                    .and_then(|v| v.checked_add(inner))
                    .ok_or(FftError::SizeOverflow.into())
            }
            GpuTrigInner::Type23 { rfft, .. } => {
                let real_raw = batch
                    .checked_mul(self.len)
                    .and_then(|v| v.checked_mul(rbytes))
                    .ok_or(FftError::SizeOverflow)?;
                let real_bytes =
                    checked_align_up(real_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let spec_raw = batch
                    .checked_mul(rfft.spectrum_len())
                    .and_then(|v| v.checked_mul(cbytes))
                    .ok_or(FftError::SizeOverflow)?;
                let spec_bytes =
                    checked_align_up(spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner = rfft.checked_scratch_bytes(batch)?;
                real_bytes
                    .checked_add(spec_bytes)
                    .and_then(|v| v.checked_add(inner))
                    .ok_or(FftError::SizeOverflow.into())
            }
            GpuTrigInner::Type4Even { half, fft, .. } => {
                let c_raw = batch
                    .checked_mul(*half)
                    .and_then(|v| v.checked_mul(cbytes))
                    .ok_or(FftError::SizeOverflow)?;
                let c_bytes =
                    checked_align_up(c_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner = fft.checked_scratch_bytes(batch)?;
                c_bytes
                    .checked_add(inner)
                    .ok_or(FftError::SizeOverflow.into())
            }
            GpuTrigInner::Type4Odd { two_n, fft, .. } => {
                let c_raw = batch
                    .checked_mul(*two_n)
                    .and_then(|v| v.checked_mul(cbytes))
                    .ok_or(FftError::SizeOverflow)?;
                let c_bytes =
                    checked_align_up(c_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner = fft.checked_scratch_bytes(batch)?;
                c_bytes
                    .checked_add(inner)
                    .ok_or(FftError::SizeOverflow.into())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_target(
        &self,
        target: &mut DispatchTarget<'_>,
        input: &HipBuffer,
        in_offset: usize,
        output: &HipBuffer,
        out_offset: usize,
        scratch: &HipBuffer,
        scratch_offset: usize,
        batch: usize,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let n = self.len;
        let n_u32 = to_u32(n)?;
        let batch_u32 = to_u32(batch)?;
        let total_real = batch.checked_mul(n).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_real)?;
        let rbytes = self.prec.real_bytes();
        let cbytes = self.prec.complex_bytes();

        let ortho = self.norm == DctNorm::Ortho;
        let mut flags = 0u32;
        if self.is_dst {
            flags |= 1;
        }
        if ortho {
            flags |= 2;
        }

        match &self.inner {
            GpuTrigInner::Type1 { m2, rfft } => {
                let spec_len = rfft.spectrum_len();
                let spec_u32 = to_u32(spec_len)?;
                let work_raw = batch
                    .checked_mul(*m2)
                    .and_then(|v| v.checked_mul(rbytes))
                    .ok_or(FftError::SizeOverflow)?;
                let work_bytes =
                    checked_align_up(work_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let spec_raw = batch
                    .checked_mul(spec_len)
                    .and_then(|v| v.checked_mul(cbytes))
                    .ok_or(FftError::SizeOverflow)?;
                let spec_bytes =
                    checked_align_up(spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

                let work_off = scratch_offset;
                let spec_off = scratch_offset
                    .checked_add(work_bytes)
                    .ok_or(FftError::SizeOverflow)?;
                let inner_off = spec_off
                    .checked_add(spec_bytes)
                    .ok_or(FftError::SizeOverflow)?;
                let inner_bytes = rfft.checked_scratch_bytes(batch)?;
                let inner_buf = (inner_bytes > 0).then_some(scratch);
                let m2_f = *m2 as f64;

                if self.is_dst {
                    let (sc_hi, sc_lo, sc_f64) = if ortho {
                        S::scale_components(-1.0 / m2_f.sqrt())
                    } else {
                        S::scale_components(-1.0)
                    };
                    let params = DctParams {
                        n: n_u32,
                        spec_len: spec_u32,
                        batch: batch_u32,
                        flags,
                        scale0_hi: 1.0,
                        scale0_lo: 0.0,
                        scale_hi: sc_hi,
                        scale_lo: sc_lo,
                        scale0_f64: 1.0,
                        scale_f64: sc_f64,
                    };
                    // SAFETY: Caller guarantees buffer capacities, scratch disjointness, and lifetimes.
                    unsafe {
                        target.launch_1d(
                            &self.kernels.dst1_reflect,
                            &[(input, in_offset), (scratch, work_off)],
                            &params,
                            total_real,
                        )?;
                        rfft.encode_forward_target(
                            target, scratch, work_off, scratch, spec_off, inner_buf, inner_off,
                            batch,
                        )?;
                        target.launch_1d(
                            &self.kernels.dst1_extract,
                            &[(scratch, spec_off), (output, out_offset)],
                            &params,
                            total_real,
                        )?;
                    }
                } else {
                    let (ei_hi, ei_lo, ei_f64) = if ortho {
                        S::scale_components(std::f64::consts::SQRT_2)
                    } else {
                        S::scale_components(1.0)
                    };
                    let (eo_hi, eo_lo, eo_f64) = if ortho {
                        S::scale_components(1.0 / (2.0 * m2_f).sqrt())
                    } else {
                        S::scale_components(1.0)
                    };
                    let (mo_hi, mo_lo, mo_f64) = if ortho {
                        S::scale_components(1.0 / m2_f.sqrt())
                    } else {
                        S::scale_components(1.0)
                    };
                    let reflect_params = DctParams {
                        n: n_u32,
                        spec_len: spec_u32,
                        batch: batch_u32,
                        flags,
                        scale0_hi: ei_hi,
                        scale0_lo: ei_lo,
                        scale_hi: 1.0,
                        scale_lo: 0.0,
                        scale0_f64: ei_f64,
                        scale_f64: 1.0,
                    };
                    let extract_params = DctParams {
                        n: n_u32,
                        spec_len: spec_u32,
                        batch: batch_u32,
                        flags,
                        scale0_hi: eo_hi,
                        scale0_lo: eo_lo,
                        scale_hi: mo_hi,
                        scale_lo: mo_lo,
                        scale0_f64: eo_f64,
                        scale_f64: mo_f64,
                    };
                    // SAFETY: Caller guarantees buffer capacities, scratch disjointness, and lifetimes.
                    unsafe {
                        target.launch_1d(
                            &self.kernels.dct1_reflect,
                            &[(input, in_offset), (scratch, work_off)],
                            &reflect_params,
                            total_real,
                        )?;
                        rfft.encode_forward_target(
                            target, scratch, work_off, scratch, spec_off, inner_buf, inner_off,
                            batch,
                        )?;
                        target.launch_1d(
                            &self.kernels.dct1_extract,
                            &[(scratch, spec_off), (output, out_offset)],
                            &extract_params,
                            total_real,
                        )?;
                    }
                }
            }

            GpuTrigInner::Type23 { rfft, twiddles } => {
                let spec_len = rfft.spectrum_len();
                let spec_u32 = to_u32(spec_len)?;
                let total_spec = batch.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;
                let _ = to_u32(total_spec)?;

                let real_raw = total_real
                    .checked_mul(rbytes)
                    .ok_or(FftError::SizeOverflow)?;
                let real_bytes =
                    checked_align_up(real_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let spec_raw = total_spec
                    .checked_mul(cbytes)
                    .ok_or(FftError::SizeOverflow)?;
                let spec_bytes =
                    checked_align_up(spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

                let work_off = scratch_offset;
                let spec_off = scratch_offset
                    .checked_add(real_bytes)
                    .ok_or(FftError::SizeOverflow)?;
                let inner_off = spec_off
                    .checked_add(spec_bytes)
                    .ok_or(FftError::SizeOverflow)?;
                let inner_bytes = rfft.checked_scratch_bytes(batch)?;
                let inner_buf = (inner_bytes > 0).then_some(scratch);

                let nf = n as f64;
                let (s0, sc) = match self.kind {
                    GpuTrigKind::Type2 => {
                        if ortho {
                            (
                                S::scale_components(1.0 / (4.0 * nf).sqrt()),
                                S::scale_components(1.0 / (2.0 * nf).sqrt()),
                            )
                        } else {
                            (S::scale_components(1.0), S::scale_components(1.0))
                        }
                    }
                    GpuTrigKind::Type3 => {
                        if n == 1 {
                            (S::scale_components(1.0), S::scale_components(1.0))
                        } else if ortho {
                            (
                                S::scale_components(std::f64::consts::SQRT_2),
                                S::scale_components(1.0 / (2.0 * nf).sqrt()),
                            )
                        } else {
                            (S::scale_components(1.0), S::scale_components(1.0))
                        }
                    }
                    _ => unreachable!(),
                };

                let params = DctParams {
                    n: n_u32,
                    spec_len: spec_u32,
                    batch: batch_u32,
                    flags,
                    scale0_hi: s0.0,
                    scale0_lo: s0.1,
                    scale_hi: sc.0,
                    scale_lo: sc.1,
                    scale0_f64: s0.2,
                    scale_f64: sc.2,
                };

                match self.kind {
                    GpuTrigKind::Type2 => {
                        // SAFETY: Disjoint scratch sub-ranges; caller guarantees lifetimes.
                        unsafe {
                            target.launch_1d(
                                &self.kernels.dct2_reorder,
                                &[(input, in_offset), (scratch, work_off)],
                                &params,
                                total_real,
                            )?;
                            rfft.encode_forward_target(
                                target, scratch, work_off, scratch, spec_off, inner_buf, inner_off,
                                batch,
                            )?;
                            target.launch_1d(
                                &self.kernels.dct2_post,
                                &[(scratch, spec_off), (output, out_offset), (twiddles, 0)],
                                &params,
                                total_spec,
                            )?;
                        }
                    }
                    GpuTrigKind::Type3 => {
                        // SAFETY: Disjoint scratch sub-ranges; caller guarantees lifetimes.
                        unsafe {
                            target.launch_1d(
                                &self.kernels.dct3_pre,
                                &[(input, in_offset), (scratch, spec_off), (twiddles, 0)],
                                &params,
                                total_spec,
                            )?;
                            rfft.encode_inverse_scaled_target(
                                target, scratch, spec_off, scratch, work_off, inner_buf, inner_off,
                                batch, 1.0,
                            )?;
                            target.launch_1d(
                                &self.kernels.dct3_unreorder,
                                &[(scratch, work_off), (output, out_offset)],
                                &params,
                                total_real,
                            )?;
                        }
                    }
                    _ => unreachable!(),
                }
            }

            GpuTrigInner::Type4Even {
                half,
                fft,
                pre_twiddles,
                post_twiddles,
            } => {
                let half_u32 = to_u32(*half)?;
                let total_half = batch.checked_mul(*half).ok_or(FftError::SizeOverflow)?;
                let _ = to_u32(total_half)?;
                let c_raw = total_half
                    .checked_mul(cbytes)
                    .ok_or(FftError::SizeOverflow)?;
                let c_bytes =
                    checked_align_up(c_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let c_off = scratch_offset;
                let inner_off = scratch_offset
                    .checked_add(c_bytes)
                    .ok_or(FftError::SizeOverflow)?;
                let inner_bytes = fft.checked_scratch_bytes(batch)?;
                let inner_buf = (inner_bytes > 0).then_some(scratch);

                let sc = if ortho {
                    S::scale_components((2.0 / (n as f64)).sqrt())
                } else {
                    S::scale_components(2.0)
                };
                let params = DctParams {
                    n: n_u32,
                    spec_len: half_u32,
                    batch: batch_u32,
                    flags,
                    scale0_hi: 1.0,
                    scale0_lo: 0.0,
                    scale_hi: sc.0,
                    scale_lo: sc.1,
                    scale0_f64: 1.0,
                    scale_f64: sc.2,
                };
                // SAFETY: Disjoint scratch sub-ranges; caller guarantees lifetimes.
                unsafe {
                    target.launch_1d(
                        &self.kernels.dct4_even_pre,
                        &[(input, in_offset), (scratch, c_off), (pre_twiddles, 0)],
                        &params,
                        total_half,
                    )?;
                    fft.encode_passes_target(
                        target, scratch, c_off, inner_buf, inner_off, batch, false, 1.0,
                    )?;
                    target.launch_1d(
                        &self.kernels.dct4_even_post,
                        &[(scratch, c_off), (output, out_offset), (post_twiddles, 0)],
                        &params,
                        total_half,
                    )?;
                }
            }

            GpuTrigInner::Type4Odd {
                two_n,
                fft,
                pre_twiddles,
                post_twiddles,
            } => {
                let two_n_u32 = to_u32(*two_n)?;
                let total_two_n = batch.checked_mul(*two_n).ok_or(FftError::SizeOverflow)?;
                let _ = to_u32(total_two_n)?;
                let c_raw = total_two_n
                    .checked_mul(cbytes)
                    .ok_or(FftError::SizeOverflow)?;
                let c_bytes =
                    checked_align_up(c_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let c_off = scratch_offset;
                let inner_off = scratch_offset
                    .checked_add(c_bytes)
                    .ok_or(FftError::SizeOverflow)?;
                let inner_bytes = fft.checked_scratch_bytes(batch)?;
                let inner_buf = (inner_bytes > 0).then_some(scratch);

                let sc = if ortho {
                    S::scale_components((2.0 / (n as f64)).sqrt())
                } else {
                    S::scale_components(2.0)
                };
                let params = DctParams {
                    n: n_u32,
                    spec_len: two_n_u32,
                    batch: batch_u32,
                    flags,
                    scale0_hi: 1.0,
                    scale0_lo: 0.0,
                    scale_hi: sc.0,
                    scale_lo: sc.1,
                    scale0_f64: 1.0,
                    scale_f64: sc.2,
                };
                // SAFETY: Disjoint scratch sub-ranges; caller guarantees lifetimes.
                unsafe {
                    target.launch_1d(
                        &self.kernels.dct4_odd_pre,
                        &[(input, in_offset), (scratch, c_off), (pre_twiddles, 0)],
                        &params,
                        total_two_n,
                    )?;
                    fft.encode_passes_target(
                        target, scratch, c_off, inner_buf, inner_off, batch, false, 1.0,
                    )?;
                    target.launch_1d(
                        &self.kernels.dct4_odd_post,
                        &[(scratch, c_off), (output, out_offset), (post_twiddles, 0)],
                        &params,
                        total_real,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn validate_device_io(
        &self,
        input: &HipBuffer,
        output: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
        op: &str,
    ) -> Result<(), HipFftError> {
        let need_io = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(self.prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;
        if input.logical_bytes() < need_io || output.logical_bytes() < need_io {
            return Err(HipError::InvalidArgument {
                message: format!("HipDctPlan/HipDstPlan::{op} IO buffer too small (< {need_io})"),
            }
            .into());
        }
        if scratch.logical_bytes() < need_scratch {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipDctPlan/HipDstPlan::{op} scratch buffer too small ({} < {need_scratch})",
                    scratch.logical_bytes()
                ),
            }
            .into());
        }
        if scratch.device_addr() == input.device_addr()
            || scratch.device_addr() == output.device_addr()
        {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipDctPlan/HipDstPlan::{op} scratch buffer must be distinct from IO buffers"
                ),
            }
            .into());
        }
        Ok(())
    }

    fn encode_device<'b>(
        &'b self,
        input: HipGraphBuffer<'b>,
        output: HipGraphBuffer<'b>,
        scratch: HipGraphScratch<'b>,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        graph.validate_buffer(input)?;
        graph.validate_buffer(output)?;
        let need_io = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(self.prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        if input.logical_bytes() < need_io || output.logical_bytes() < need_io {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipDctPlan/HipDstPlan IO".into(),
            }
            .into());
        }
        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_buf = graph
            .resolve_scratch(
                scratch,
                need_scratch,
                &[input, output],
                "HipDctPlan/HipDstPlan",
            )?
            .expect("HipDctPlan/HipDstPlan requires scratch for batch > 0");
        graph.push_step(
            &[input, output, scratch_buf],
            move |target, arena, offsets| {
                let (in_b, in_o) = input.resolve(arena, offsets)?;
                let (out_b, out_o) = output.resolve(arena, offsets)?;
                let (sc_b, sc_o) = scratch_buf.resolve(arena, offsets)?;
                // SAFETY: Graph lifetime `'b` guarantees `self` and buffers stay alive across replay.
                unsafe { self.encode_target(target, in_b, in_o, out_b, out_o, sc_b, sc_o, batch) }
            },
        );
        Ok(())
    }

    fn process_device(
        &self,
        input: &HipBuffer,
        output: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }
        self.validate_device_io(input, output, scratch, batch, "process_device")?;
        let key = GraphCacheKey {
            op_tag: 1,
            batch,
            addr0: input.device_addr(),
            addr1: output.device_addr(),
            addr2: scratch.device_addr(),
            flags: 0,
        };
        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.ctx, flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_target(&mut target, input, 0, output, 0, scratch, 0, batch)
                })?
        } {
            return Ok(ms);
        }
        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_target(&mut target, input, 0, output, 0, scratch, 0, batch)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    fn capture_device_graph(
        &self,
        input: &HipBuffer,
        output: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(input, output, scratch, batch, "capture_device_graph")?;
        HipCapturedPlan::capture(self.ctx, |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe { self.encode_target(target, input, 0, output, 0, scratch, 0, batch) }
        })
    }

    fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if !input.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: input.len(),
            }
            .into());
        }
        if output.len() != input.len() {
            return Err(FftError::LengthMismatch {
                expected: input.len(),
                actual: output.len(),
            }
            .into());
        }
        let batch = input.len() / self.len;
        if batch == 0 {
            return Ok(());
        }
        let real_bytes = input
            .len()
            .checked_mul(self.prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(real_bytes, real_bytes, real_bytes, real_bytes, sb)?;
        let scratch = scratch.expect("DCT/DST always requires scratch for batch > 0");
        S::pack_real_pinned(self.prec, input, pin_in);

        flight.record_start()?;
        // SAFETY: Pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, real_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_target(&mut target, dev_in, 0, dev_out, 0, scratch, 0, batch)?;
            flight.download_async(dev_out, pin_out, real_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_real_pinned(self.prec, pin_out, output);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }
}

/// AMD HIP/ROCm GPU 1D & batched Discrete Cosine Transform plan (DCT Types I–IV).
///
/// Generic over [`HipScalar`] (`f32` native FP32 or `f64` ~48-bit `ds_float2` / CDNA `FP64`).
/// Matches [`furrier_core::DctPlan`] conventions for all four variants (`Type1`–`Type4`) and
/// both [`DctNorm::Unnormalized`] and [`DctNorm::Ortho`].
pub struct HipDctPlan<S: HipScalar> {
    dct_type: DctType,
    core: HipTrigCore<S>,
}

impl<S: HipScalar> fmt::Debug for HipDctPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipDctPlan")
            .field("scalar", &S::LABEL)
            .field("precision", &self.core.prec)
            .field("len", &self.core.len)
            .field("dct_type", &self.dct_type)
            .field("norm", &self.core.norm)
            .finish()
    }
}

impl<S: HipScalar> HipDctPlan<S> {
    /// Construct a GPU DCT plan of length `len` for `dct_type` (`Type1`–`Type4`) and `norm`
    /// using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::ZeroLength` or `LengthTooSmall` for `Type1` with
    /// `len < 2`), [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn new(len: usize, dct_type: DctType, norm: DctNorm) -> Result<Self, HipFftError> {
        Self::with_precision(len, dct_type, norm, HipFftPrecision::Auto)
    }

    /// Construct a GPU DCT plan with an explicit [`HipFftPrecision`] override.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(
        len: usize,
        dct_type: DctType,
        norm: DctNorm,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, len, dct_type, norm, precision)
    }

    /// Construct a GPU DCT plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        len: usize,
        dct_type: DctType,
        norm: DctNorm,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let kind = match dct_type {
            DctType::Type1 => GpuTrigKind::Type1,
            DctType::Type2 => GpuTrigKind::Type2,
            DctType::Type3 => GpuTrigKind::Type3,
            DctType::Type4 => GpuTrigKind::Type4,
        };
        let core = HipTrigCore::new(ctx, len, kind, false, norm, precision)?;
        Ok(Self { dct_type, core })
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.core.len
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.core.len == 0
    }

    /// DCT variant (`Type1`–`Type4`).
    #[must_use]
    #[inline]
    pub fn dct_type(&self) -> DctType {
        self.dct_type
    }

    /// Normalization convention ([`DctNorm::Unnormalized`] or [`DctNorm::Ortho`]).
    #[must_use]
    #[inline]
    pub fn norm(&self) -> DctNorm {
        self.core.norm
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.core.ctx
    }

    /// Return `true` if this plan executes in ~48-bit `ds_float2` precision.
    #[must_use]
    #[inline]
    pub fn uses_double_single(&self) -> bool {
        self.core.prec == GpuPrecision::DoubleSingle
    }

    /// Return `true` if this plan executes in native IEEE-754 `FP64` precision.
    #[must_use]
    #[inline]
    pub fn uses_native_fp64(&self) -> bool {
        self.core.prec == GpuPrecision::Fp64
    }

    /// Required VRAM scratch buffer size in bytes for `batch` vectors.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Record a batched GPU DCT into a composable [`HipFftGraph`].
    ///
    /// `input` and `output` may alias for in-place chaining; `scratch` must be distinct from both.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`] on size mismatch or aliasing errors.
    pub fn encode_device<'b>(
        &'b self,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        self.core
            .encode_device(input.into(), output.into(), scratch.into(), batch, graph)
    }

    /// Execute a batched GPU DCT directly on VRAM-resident [`HipBuffer`]s (zero PCIe DMA),
    /// automatically accelerating repeated calls via an internal `HipGraphExec` cache.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or execution fails.
    pub fn process_device(
        &self,
        input: &HipBuffer,
        output: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        self.core
            .process_device(input, output, scratch, batch, flight)
    }

    /// Capture the full multi-pass DCT DAG over persistent VRAM buffers into a replayable
    /// [`HipCapturedPlan`] (`HipGraphExec` with automatic fallback).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or capture fails.
    pub fn capture_device_graph(
        &self,
        input: &HipBuffer,
        output: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.core
            .capture_device_graph(input, output, scratch, batch)
    }

    /// Execute a batched GPU DCT reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.core.process_batch_with(input, output, ws)
    }

    /// Execute a batched GPU DCT (`input.len() == batch * len`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process_batch(&self, input: &[S], output: &mut [S]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.core.ctx)?;
        self.process_batch_with(input, output, &mut ws)
    }

    /// Execute a single GPU DCT returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process(&self, input: &[S]) -> Result<Vec<S>, HipFftError> {
        if input.len() != self.core.len {
            return Err(FftError::LengthMismatch {
                expected: self.core.len,
                actual: input.len(),
            }
            .into());
        }
        let mut out = vec![S::ZERO; self.core.len];
        self.process_batch(input, &mut out)?;
        Ok(out)
    }
}

/// AMD HIP/ROCm GPU 1D & batched Discrete Sine Transform plan (DST Types I–IV).
///
/// Generic over [`HipScalar`] (`f32` native FP32 or `f64` ~48-bit `ds_float2` / CDNA `FP64`).
/// Matches [`furrier_core::DstPlan`] conventions for all four variants (`Type1`–`Type4`) and
/// both [`DctNorm::Unnormalized`] and [`DctNorm::Ortho`].
pub struct HipDstPlan<S: HipScalar> {
    dst_type: DstType,
    core: HipTrigCore<S>,
}

impl<S: HipScalar> fmt::Debug for HipDstPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipDstPlan")
            .field("scalar", &S::LABEL)
            .field("precision", &self.core.prec)
            .field("len", &self.core.len)
            .field("dst_type", &self.dst_type)
            .field("norm", &self.core.norm)
            .finish()
    }
}

impl<S: HipScalar> HipDstPlan<S> {
    /// Construct a GPU DST plan of length `len >= 1` for `dst_type` (`Type1`–`Type4`) and `norm`
    /// using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn new(len: usize, dst_type: DstType, norm: DctNorm) -> Result<Self, HipFftError> {
        Self::with_precision(len, dst_type, norm, HipFftPrecision::Auto)
    }

    /// Construct a GPU DST plan with an explicit [`HipFftPrecision`] override.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(
        len: usize,
        dst_type: DstType,
        norm: DctNorm,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, len, dst_type, norm, precision)
    }

    /// Construct a GPU DST plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        len: usize,
        dst_type: DstType,
        norm: DctNorm,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let kind = match dst_type {
            DstType::Type1 => GpuTrigKind::Type1,
            DstType::Type2 => GpuTrigKind::Type2,
            DstType::Type3 => GpuTrigKind::Type3,
            DstType::Type4 => GpuTrigKind::Type4,
        };
        let core = HipTrigCore::new(ctx, len, kind, true, norm, precision)?;
        Ok(Self { dst_type, core })
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.core.len
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.core.len == 0
    }

    /// DST variant (`Type1`–`Type4`).
    #[must_use]
    #[inline]
    pub fn dst_type(&self) -> DstType {
        self.dst_type
    }

    /// Normalization convention ([`DctNorm::Unnormalized`] or [`DctNorm::Ortho`]).
    #[must_use]
    #[inline]
    pub fn norm(&self) -> DctNorm {
        self.core.norm
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.core.ctx
    }

    /// Return `true` if this plan executes in ~48-bit `ds_float2` precision.
    #[must_use]
    #[inline]
    pub fn uses_double_single(&self) -> bool {
        self.core.prec == GpuPrecision::DoubleSingle
    }

    /// Return `true` if this plan executes in native IEEE-754 `FP64` precision.
    #[must_use]
    #[inline]
    pub fn uses_native_fp64(&self) -> bool {
        self.core.prec == GpuPrecision::Fp64
    }

    /// Required VRAM scratch buffer size in bytes for `batch` vectors.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Record a batched GPU DST into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`] on size mismatch or aliasing errors.
    pub fn encode_device<'b>(
        &'b self,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        self.core
            .encode_device(input.into(), output.into(), scratch.into(), batch, graph)
    }

    /// Execute a batched GPU DST directly on VRAM-resident [`HipBuffer`]s (zero PCIe DMA).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or execution fails.
    pub fn process_device(
        &self,
        input: &HipBuffer,
        output: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        self.core
            .process_device(input, output, scratch, batch, flight)
    }

    /// Capture the full multi-pass DST DAG over persistent VRAM buffers into a replayable
    /// [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or capture fails.
    pub fn capture_device_graph(
        &self,
        input: &HipBuffer,
        output: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.core
            .capture_device_graph(input, output, scratch, batch)
    }

    /// Execute a batched GPU DST reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.core.process_batch_with(input, output, ws)
    }

    /// Execute a batched GPU DST (`input.len() == batch * len`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process_batch(&self, input: &[S], output: &mut [S]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.core.ctx)?;
        self.process_batch_with(input, output, &mut ws)
    }

    /// Execute a single GPU DST returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process(&self, input: &[S]) -> Result<Vec<S>, HipFftError> {
        if input.len() != self.core.len {
            return Err(FftError::LengthMismatch {
                expected: self.core.len,
                actual: input.len(),
            }
            .into());
        }
        let mut out = vec![S::ZERO; self.core.len];
        self.process_batch(input, &mut out)?;
        Ok(out)
    }
}

struct HipTrigCore2D<S: HipScalar> {
    rows: usize,
    cols: usize,
    row_core: HipTrigCore<S>,
    col_core: HipTrigCore<S>,
    graph_cache: PlanGraphCache,
}

impl<S: HipScalar> HipTrigCore2D<S> {
    fn new(
        ctx: &'static HipContext,
        rows: usize,
        cols: usize,
        kind: GpuTrigKind,
        is_dst: bool,
        norm: DctNorm,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength.into());
        }
        let total = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let row_core = HipTrigCore::new(ctx, cols, kind, is_dst, norm, precision)?;
        let col_core = HipTrigCore::new(ctx, rows, kind, is_dst, norm, precision)?;
        Ok(Self {
            rows,
            cols,
            row_core,
            col_core,
            graph_cache: PlanGraphCache::new(),
        })
    }

    fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, HipFftError> {
        if batch == 0 {
            return Ok(0);
        }
        let total = batch
            .checked_mul(self.rows)
            .and_then(|v| v.checked_mul(self.cols))
            .ok_or(FftError::SizeOverflow)?;
        let mat_raw = total
            .checked_mul(self.row_core.prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let mat_bytes =
            checked_align_up(mat_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let row_batch = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
        let col_batch = batch.checked_mul(self.cols).ok_or(FftError::SizeOverflow)?;
        let inner = self
            .row_core
            .checked_scratch_bytes(row_batch)?
            .max(self.col_core.checked_scratch_bytes(col_batch)?);
        mat_bytes
            .checked_mul(2)
            .and_then(|v| v.checked_add(inner))
            .ok_or(FftError::SizeOverflow.into())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_target(
        &self,
        target: &mut DispatchTarget<'_>,
        input: &HipBuffer,
        in_offset: usize,
        output: &HipBuffer,
        out_offset: usize,
        scratch: &HipBuffer,
        scratch_offset: usize,
        batch: usize,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let total = batch
            .checked_mul(self.rows)
            .and_then(|v| v.checked_mul(self.cols))
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let mat_raw = total
            .checked_mul(self.row_core.prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let mat_bytes =
            checked_align_up(mat_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let tmp_a_off = scratch_offset;
        let tmp_b_off = scratch_offset
            .checked_add(mat_bytes)
            .ok_or(FftError::SizeOverflow)?;
        let inner_off = tmp_b_off
            .checked_add(mat_bytes)
            .ok_or(FftError::SizeOverflow)?;

        let row_batch = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
        let col_batch = batch.checked_mul(self.cols).ok_or(FftError::SizeOverflow)?;
        let kernels = self.row_core.kernels;

        // SAFETY: `scratch` holds disjoint `tmp_a`, `tmp_b`, and `inner` regions; caller
        // guarantees `scratch` is distinct from `input`/`output` and lives through completion.
        unsafe {
            self.row_core.encode_target(
                target, input, in_offset, scratch, tmp_a_off, scratch, inner_off, row_batch,
            )?;
            encode_transpose_real_target(
                target, kernels, scratch, tmp_a_off, scratch, tmp_b_off, self.rows, self.cols,
                batch,
            )?;
            self.col_core.encode_target(
                target, scratch, tmp_b_off, scratch, tmp_a_off, scratch, inner_off, col_batch,
            )?;
            encode_transpose_real_target(
                target, kernels, scratch, tmp_a_off, output, out_offset, self.cols, self.rows,
                batch,
            )?;
        }
        Ok(())
    }

    fn validate_device_io(
        &self,
        input: &HipBuffer,
        output: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
        op: &str,
    ) -> Result<(), HipFftError> {
        let need_io = batch
            .checked_mul(self.rows)
            .and_then(|v| v.checked_mul(self.cols))
            .and_then(|v| v.checked_mul(self.row_core.prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;
        if input.logical_bytes() < need_io || output.logical_bytes() < need_io {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipDctPlan2D/HipDstPlan2D::{op} IO buffer too small (< {need_io})"
                ),
            }
            .into());
        }
        if scratch.logical_bytes() < need_scratch {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipDctPlan2D/HipDstPlan2D::{op} scratch buffer too small ({} < {need_scratch})",
                    scratch.logical_bytes()
                ),
            }
            .into());
        }
        if scratch.device_addr() == input.device_addr()
            || scratch.device_addr() == output.device_addr()
        {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipDctPlan2D/HipDstPlan2D::{op} scratch buffer must be distinct from IO buffers"
                ),
            }
            .into());
        }
        Ok(())
    }

    fn encode_device<'b>(
        &'b self,
        input: HipGraphBuffer<'b>,
        output: HipGraphBuffer<'b>,
        scratch: HipGraphScratch<'b>,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        graph.validate_buffer(input)?;
        graph.validate_buffer(output)?;
        let need_io = batch
            .checked_mul(self.rows)
            .and_then(|v| v.checked_mul(self.cols))
            .and_then(|v| v.checked_mul(self.row_core.prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        if input.logical_bytes() < need_io || output.logical_bytes() < need_io {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipDctPlan2D/HipDstPlan2D IO".into(),
            }
            .into());
        }
        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_buf = graph
            .resolve_scratch(
                scratch,
                need_scratch,
                &[input, output],
                "HipDctPlan2D/HipDstPlan2D",
            )?
            .expect("HipDctPlan2D/HipDstPlan2D requires scratch for batch > 0");
        graph.push_step(
            &[input, output, scratch_buf],
            move |target, arena, offsets| {
                let (in_b, in_o) = input.resolve(arena, offsets)?;
                let (out_b, out_o) = output.resolve(arena, offsets)?;
                let (sc_b, sc_o) = scratch_buf.resolve(arena, offsets)?;
                // SAFETY: Graph lifetime `'b` guarantees plan and buffers stay alive across replay.
                unsafe { self.encode_target(target, in_b, in_o, out_b, out_o, sc_b, sc_o, batch) }
            },
        );
        Ok(())
    }

    fn process_device(
        &self,
        input: &HipBuffer,
        output: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }
        self.validate_device_io(input, output, scratch, batch, "process_device")?;
        let key = GraphCacheKey {
            op_tag: 1,
            batch,
            addr0: input.device_addr(),
            addr1: output.device_addr(),
            addr2: scratch.device_addr(),
            flags: 0,
        };
        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache.launch_or_capture_sync(
                self.row_core.ctx,
                flight,
                key,
                |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_target(&mut target, input, 0, output, 0, scratch, 0, batch)
                },
            )?
        } {
            return Ok(ms);
        }
        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_target(&mut target, input, 0, output, 0, scratch, 0, batch)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    fn capture_device_graph(
        &self,
        input: &HipBuffer,
        output: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(input, output, scratch, batch, "capture_device_graph")?;
        HipCapturedPlan::capture(self.row_core.ctx, |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe { self.encode_target(target, input, 0, output, 0, scratch, 0, batch) }
        })
    }

    fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        let grid_len = self.rows * self.cols;
        if !input.len().is_multiple_of(grid_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: grid_len,
                actual: input.len(),
            }
            .into());
        }
        if output.len() != input.len() {
            return Err(FftError::LengthMismatch {
                expected: input.len(),
                actual: output.len(),
            }
            .into());
        }
        let batch = input.len() / grid_len;
        if batch == 0 {
            return Ok(());
        }
        let mat_raw = input
            .len()
            .checked_mul(self.row_core.prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(mat_raw, mat_raw, mat_raw, mat_raw, sb)?;
        let scratch = scratch.expect("2D DCT/DST always requires scratch for batch > 0");
        S::pack_real_pinned(self.row_core.prec, input, pin_in);

        flight.record_start()?;
        // SAFETY: Pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, mat_raw)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_target(&mut target, dev_in, 0, dev_out, 0, scratch, 0, batch)?;
            flight.download_async(dev_out, pin_out, mat_raw)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_real_pinned(self.row_core.prec, pin_out, output);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }
}

/// AMD HIP/ROCm GPU separable 2D Discrete Cosine Transform plan (DCT Types I–IV).
///
/// Executes rows -> 32x32 bank-conflict-free real transpose -> columns -> real transpose on GPU
/// in native `FP32` (`f32`), ~48-bit `ds_float2` (`f64` default on RDNA), or native `FP64`.
pub struct HipDctPlan2D<S: HipScalar> {
    dct_type: DctType,
    core: HipTrigCore2D<S>,
}

impl<S: HipScalar> fmt::Debug for HipDctPlan2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipDctPlan2D")
            .field("scalar", &S::LABEL)
            .field("precision", &self.core.row_core.prec)
            .field("shape", &(self.core.rows, self.core.cols))
            .field("dct_type", &self.dct_type)
            .field("norm", &self.core.row_core.norm)
            .finish()
    }
}

impl<S: HipScalar> HipDctPlan2D<S> {
    /// Construct a GPU 2D DCT plan of shape `(rows, cols)` for `dct_type` (`Type1`–`Type4`)
    /// using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn new(
        rows: usize,
        cols: usize,
        dct_type: DctType,
        norm: DctNorm,
    ) -> Result<Self, HipFftError> {
        Self::with_precision(rows, cols, dct_type, norm, HipFftPrecision::Auto)
    }

    /// Construct a GPU 2D DCT plan with an explicit [`HipFftPrecision`] override.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(
        rows: usize,
        cols: usize,
        dct_type: DctType,
        norm: DctNorm,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, rows, cols, dct_type, norm, precision)
    }

    /// Construct a GPU 2D DCT plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        rows: usize,
        cols: usize,
        dct_type: DctType,
        norm: DctNorm,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let kind = match dct_type {
            DctType::Type1 => GpuTrigKind::Type1,
            DctType::Type2 => GpuTrigKind::Type2,
            DctType::Type3 => GpuTrigKind::Type3,
            DctType::Type4 => GpuTrigKind::Type4,
        };
        let core = HipTrigCore2D::new(ctx, rows, cols, kind, false, norm, precision)?;
        Ok(Self { dct_type, core })
    }

    /// Grid dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.core.rows, self.core.cols)
    }

    /// Total elements per 2D grid (`rows * cols`).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.core.rows * self.core.cols
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// DCT variant (`Type1`–`Type4`).
    #[must_use]
    #[inline]
    pub fn dct_type(&self) -> DctType {
        self.dct_type
    }

    /// Normalization convention ([`DctNorm::Unnormalized`] or [`DctNorm::Ortho`]).
    #[must_use]
    #[inline]
    pub fn norm(&self) -> DctNorm {
        self.core.row_core.norm
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.core.row_core.ctx
    }

    /// Return `true` if this plan executes in ~48-bit `ds_float2` precision.
    #[must_use]
    #[inline]
    pub fn uses_double_single(&self) -> bool {
        self.core.row_core.prec == GpuPrecision::DoubleSingle
    }

    /// Return `true` if this plan executes in native IEEE-754 `FP64` precision.
    #[must_use]
    #[inline]
    pub fn uses_native_fp64(&self) -> bool {
        self.core.row_core.prec == GpuPrecision::Fp64
    }

    /// Required VRAM scratch buffer size in bytes for `batch` 2D grids.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Record a batched 2D GPU DCT into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`] on size mismatch or aliasing errors.
    pub fn encode_device<'b>(
        &'b self,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        self.core
            .encode_device(input.into(), output.into(), scratch.into(), batch, graph)
    }

    /// Execute a batched 2D GPU DCT directly on VRAM-resident [`HipBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or execution fails.
    pub fn process_device(
        &self,
        input: &HipBuffer,
        output: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        self.core
            .process_device(input, output, scratch, batch, flight)
    }

    /// Capture the full 2D DCT DAG over persistent VRAM buffers into a replayable
    /// [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or capture fails.
    pub fn capture_device_graph(
        &self,
        input: &HipBuffer,
        output: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.core
            .capture_device_graph(input, output, scratch, batch)
    }

    /// Execute a batched 2D GPU DCT reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.core.process_batch_with(input, output, ws)
    }

    /// Execute a batched 2D GPU DCT (`input.len() == batch * rows * cols`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process_batch(&self, input: &[S], output: &mut [S]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.core.row_core.ctx)?;
        self.process_batch_with(input, output, &mut ws)
    }

    /// Execute a single 2D GPU DCT returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process(&self, input: &[S]) -> Result<Vec<S>, HipFftError> {
        if input.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: input.len(),
            }
            .into());
        }
        let mut out = vec![S::ZERO; self.len()];
        self.process_batch(input, &mut out)?;
        Ok(out)
    }
}

/// AMD HIP/ROCm GPU separable 2D Discrete Sine Transform plan (DST Types I–IV).
///
/// Executes rows -> 32x32 bank-conflict-free real transpose -> columns -> real transpose on GPU
/// in native `FP32` (`f32`), ~48-bit `ds_float2` (`f64` default on RDNA), or native `FP64`.
pub struct HipDstPlan2D<S: HipScalar> {
    dst_type: DstType,
    core: HipTrigCore2D<S>,
}

impl<S: HipScalar> fmt::Debug for HipDstPlan2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipDstPlan2D")
            .field("scalar", &S::LABEL)
            .field("precision", &self.core.row_core.prec)
            .field("shape", &(self.core.rows, self.core.cols))
            .field("dst_type", &self.dst_type)
            .field("norm", &self.core.row_core.norm)
            .finish()
    }
}

impl<S: HipScalar> HipDstPlan2D<S> {
    /// Construct a GPU 2D DST plan of shape `(rows, cols)` for `dst_type` (`Type1`–`Type4`)
    /// using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn new(
        rows: usize,
        cols: usize,
        dst_type: DstType,
        norm: DctNorm,
    ) -> Result<Self, HipFftError> {
        Self::with_precision(rows, cols, dst_type, norm, HipFftPrecision::Auto)
    }

    /// Construct a GPU 2D DST plan with an explicit [`HipFftPrecision`] override.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(
        rows: usize,
        cols: usize,
        dst_type: DstType,
        norm: DctNorm,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, rows, cols, dst_type, norm, precision)
    }

    /// Construct a GPU 2D DST plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        rows: usize,
        cols: usize,
        dst_type: DstType,
        norm: DctNorm,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let kind = match dst_type {
            DstType::Type1 => GpuTrigKind::Type1,
            DstType::Type2 => GpuTrigKind::Type2,
            DstType::Type3 => GpuTrigKind::Type3,
            DstType::Type4 => GpuTrigKind::Type4,
        };
        let core = HipTrigCore2D::new(ctx, rows, cols, kind, true, norm, precision)?;
        Ok(Self { dst_type, core })
    }

    /// Grid dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.core.rows, self.core.cols)
    }

    /// Total elements per 2D grid (`rows * cols`).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.core.rows * self.core.cols
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// DST variant (`Type1`–`Type4`).
    #[must_use]
    #[inline]
    pub fn dst_type(&self) -> DstType {
        self.dst_type
    }

    /// Normalization convention ([`DctNorm::Unnormalized`] or [`DctNorm::Ortho`]).
    #[must_use]
    #[inline]
    pub fn norm(&self) -> DctNorm {
        self.core.row_core.norm
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.core.row_core.ctx
    }

    /// Return `true` if this plan executes in ~48-bit `ds_float2` precision.
    #[must_use]
    #[inline]
    pub fn uses_double_single(&self) -> bool {
        self.core.row_core.prec == GpuPrecision::DoubleSingle
    }

    /// Return `true` if this plan executes in native IEEE-754 `FP64` precision.
    #[must_use]
    #[inline]
    pub fn uses_native_fp64(&self) -> bool {
        self.core.row_core.prec == GpuPrecision::Fp64
    }

    /// Required VRAM scratch buffer size in bytes for `batch` 2D grids.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Record a batched 2D GPU DST into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`] on size mismatch or aliasing errors.
    pub fn encode_device<'b>(
        &'b self,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        self.core
            .encode_device(input.into(), output.into(), scratch.into(), batch, graph)
    }

    /// Execute a batched 2D GPU DST directly on VRAM-resident [`HipBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or execution fails.
    pub fn process_device(
        &self,
        input: &HipBuffer,
        output: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        self.core
            .process_device(input, output, scratch, batch, flight)
    }

    /// Capture the full 2D DST DAG over persistent VRAM buffers into a replayable
    /// [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or capture fails.
    pub fn capture_device_graph(
        &self,
        input: &HipBuffer,
        output: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.core
            .capture_device_graph(input, output, scratch, batch)
    }

    /// Execute a batched 2D GPU DST reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.core.process_batch_with(input, output, ws)
    }

    /// Execute a batched 2D GPU DST (`input.len() == batch * rows * cols`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process_batch(&self, input: &[S], output: &mut [S]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.core.row_core.ctx)?;
        self.process_batch_with(input, output, &mut ws)
    }

    /// Execute a single 2D GPU DST returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn process(&self, input: &[S]) -> Result<Vec<S>, HipFftError> {
        if input.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: input.len(),
            }
            .into());
        }
        let mut out = vec![S::ZERO; self.len()];
        self.process_batch(input, &mut out)?;
        Ok(out)
    }
}
