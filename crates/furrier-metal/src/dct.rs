//! Apple Silicon Metal GPU Discrete Cosine (`MetalDctPlan<S>`, `MetalDctPlan2D<S>`) and
//! Discrete Sine (`MetalDstPlan<S>`, `MetalDstPlan2D<S>`) plans (Types I–IV, unnormalized
//! and orthonormal) for FP32 (`f32`) and ~48-bit double-single (`f64`).

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use broomstick_core::Float;
use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use furrier_core::{DctNorm, DctType, DstType, FftError};

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph};
use crate::msl::{DctParams, MetalFftKernels};
use crate::plan1d::{
    MetalFftPlan, ParamBox, PassBufferBinding, PassRecorder, SUB_BUFFER_ALIGN, checked_align_up,
    encode_transpose, to_u32,
};
use crate::rfft::MetalRfftPlan;
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuTrigKind {
    Type1,
    Type2,
    Type3,
    Type4,
}

enum GpuTrigInner<S: MetalScalar> {
    Type1 {
        m2: usize,
        rfft: MetalRfftPlan<S>,
    },
    Type23 {
        rfft: MetalRfftPlan<S>,
        twiddles: SharedMetalBuffer,
    },
    Type4Even {
        half: usize,
        fft: MetalFftPlan<S>,
        pre_twiddles: SharedMetalBuffer,
        post_twiddles: SharedMetalBuffer,
    },
    Type4Odd {
        two_n: usize,
        fft: MetalFftPlan<S>,
        pre_twiddles: SharedMetalBuffer,
        post_twiddles: SharedMetalBuffer,
    },
}

struct MetalTrigCore<S: MetalScalar> {
    len: usize,
    kind: GpuTrigKind,
    is_dst: bool,
    norm: DctNorm,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    inner: GpuTrigInner<S>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> MetalTrigCore<S> {
    fn new(
        len: usize,
        kind: GpuTrigKind,
        is_dst: bool,
        norm: DctNorm,
    ) -> Result<Self, MetalFftError> {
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
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_extra(kernels)?;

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
                let rfft = MetalRfftPlan::<S>::new(m2)?;

                GpuTrigInner::Type1 { m2, rfft }
            }

            GpuTrigKind::Type2 | GpuTrigKind::Type3 => {
                let rfft = MetalRfftPlan::<S>::new(len)?;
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
                let twiddles = S::alloc_complex_table(ctx, &host_tw)?;

                GpuTrigInner::Type23 { rfft, twiddles }
            }

            GpuTrigKind::Type4 => {
                if len.is_multiple_of(2) {
                    let half = len / 2;
                    let fft = MetalFftPlan::<S>::new(half)?;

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

                    let pre_twiddles = S::alloc_complex_table(ctx, &pre_host)?;
                    let post_twiddles = S::alloc_complex_table(ctx, &post_host)?;

                    GpuTrigInner::Type4Even {
                        half,
                        fft,
                        pre_twiddles,
                        post_twiddles,
                    }
                } else {
                    let two_n = len.checked_mul(2).ok_or(FftError::SizeOverflow)?;
                    let _ = to_u32(two_n)?;
                    let fft = MetalFftPlan::<S>::new(two_n)?;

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

                    let pre_twiddles = S::alloc_complex_table(ctx, &pre_host)?;
                    let post_twiddles = S::alloc_complex_table(ctx, &post_host)?;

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
            kernels,
            inner,
            _scalar: PhantomData,
        })
    }

    fn checked_shared_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 {
            return Ok(0);
        }

        match &self.inner {
            GpuTrigInner::Type1 { m2, rfft } => {
                let work_raw = batch
                    .checked_mul(*m2)
                    .and_then(|v| v.checked_mul(S::REAL_BYTES))
                    .ok_or(FftError::SizeOverflow)?;
                let work_bytes =
                    checked_align_up(work_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

                let spec_raw = batch
                    .checked_mul(rfft.spectrum_len())
                    .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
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
                    .and_then(|v| v.checked_mul(S::REAL_BYTES))
                    .ok_or(FftError::SizeOverflow)?;
                let real_bytes =
                    checked_align_up(real_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

                let spec_raw = batch
                    .checked_mul(rfft.spectrum_len())
                    .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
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
                    .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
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
                    .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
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
    fn encode_at<'b>(
        &'b self,
        input: GraphBuffer<'b>,
        in_offset: usize,
        output: GraphBuffer<'b>,
        out_offset: usize,
        scratch: GraphBuffer<'b>,
        scratch_offset: usize,
        batch: usize,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let n = self.len;
        let n_u32 = to_u32(n)?;
        let batch_u32 = to_u32(batch)?;
        let total_real = batch.checked_mul(n).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_real)?;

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
                    .and_then(|v| v.checked_mul(S::REAL_BYTES))
                    .ok_or(FftError::SizeOverflow)?;
                let work_bytes =
                    checked_align_up(work_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let spec_raw = batch
                    .checked_mul(spec_len)
                    .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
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
                    let params = DctParams {
                        n: n_u32,
                        spec_len: spec_u32,
                        batch: batch_u32,
                        flags,
                        scale0_hi: 1.0,
                        scale0_lo: 0.0,
                        scale_hi: if ortho {
                            S::scale_from_f64(-1.0 / m2_f.sqrt())[0]
                        } else {
                            -1.0
                        },
                        scale_lo: if ortho {
                            S::scale_from_f64(-1.0 / m2_f.sqrt())[1]
                        } else {
                            0.0
                        },
                    };

                    rec.push_1d(
                        S::pipe_dst1_reflect(self.kernels),
                        &[
                            PassBufferBinding::with_offset(0, input, in_offset),
                            PassBufferBinding::with_offset(1, scratch, work_off),
                        ],
                        2,
                        ParamBox::Dct(params),
                        total_real,
                    );

                    rfft.encode_forward_at(
                        scratch, work_off, scratch, spec_off, inner_buf, inner_off, batch, rec,
                    )?;

                    rec.push_1d(
                        S::pipe_dst1_extract(self.kernels),
                        &[
                            PassBufferBinding::with_offset(0, scratch, spec_off),
                            PassBufferBinding::with_offset(1, output, out_offset),
                        ],
                        2,
                        ParamBox::Dct(params),
                        total_real,
                    );
                } else {
                    let end_in = if ortho {
                        S::scale_from_f64(std::f64::consts::SQRT_2)
                    } else {
                        S::ONE_SCALE
                    };
                    let end_out = if ortho {
                        S::scale_from_f64(1.0 / (2.0 * m2_f).sqrt())
                    } else {
                        S::ONE_SCALE
                    };
                    let mid_out = if ortho {
                        S::scale_from_f64(1.0 / m2_f.sqrt())
                    } else {
                        S::ONE_SCALE
                    };

                    let reflect_params = DctParams {
                        n: n_u32,
                        spec_len: spec_u32,
                        batch: batch_u32,
                        flags,
                        scale0_hi: end_in[0],
                        scale0_lo: end_in[1],
                        scale_hi: 1.0,
                        scale_lo: 0.0,
                    };
                    let extract_params = DctParams {
                        n: n_u32,
                        spec_len: spec_u32,
                        batch: batch_u32,
                        flags,
                        scale0_hi: end_out[0],
                        scale0_lo: end_out[1],
                        scale_hi: mid_out[0],
                        scale_lo: mid_out[1],
                    };

                    rec.push_1d(
                        S::pipe_dct1_reflect(self.kernels),
                        &[
                            PassBufferBinding::with_offset(0, input, in_offset),
                            PassBufferBinding::with_offset(1, scratch, work_off),
                        ],
                        2,
                        ParamBox::Dct(reflect_params),
                        total_real,
                    );

                    rfft.encode_forward_at(
                        scratch, work_off, scratch, spec_off, inner_buf, inner_off, batch, rec,
                    )?;

                    rec.push_1d(
                        S::pipe_dct1_extract(self.kernels),
                        &[
                            PassBufferBinding::with_offset(0, scratch, spec_off),
                            PassBufferBinding::with_offset(1, output, out_offset),
                        ],
                        2,
                        ParamBox::Dct(extract_params),
                        total_real,
                    );
                }
            }

            GpuTrigInner::Type23 { rfft, twiddles } => {
                let spec_len = rfft.spectrum_len();
                let spec_u32 = to_u32(spec_len)?;
                let total_spec = batch.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;
                let _ = to_u32(total_spec)?;

                let real_raw = total_real
                    .checked_mul(S::REAL_BYTES)
                    .ok_or(FftError::SizeOverflow)?;
                let real_bytes =
                    checked_align_up(real_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let spec_raw = total_spec
                    .checked_mul(S::COMPLEX_BYTES)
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
                                S::scale_from_f64(1.0 / (4.0 * nf).sqrt()),
                                S::scale_from_f64(1.0 / (2.0 * nf).sqrt()),
                            )
                        } else {
                            (S::ONE_SCALE, S::ONE_SCALE)
                        }
                    }
                    GpuTrigKind::Type3 => {
                        if n == 1 {
                            (S::ONE_SCALE, S::ONE_SCALE)
                        } else if ortho {
                            (
                                S::scale_from_f64(std::f64::consts::SQRT_2),
                                S::scale_from_f64(1.0 / (2.0 * nf).sqrt()),
                            )
                        } else {
                            (S::ONE_SCALE, S::ONE_SCALE)
                        }
                    }
                    _ => unreachable!(),
                };

                let params = DctParams {
                    n: n_u32,
                    spec_len: spec_u32,
                    batch: batch_u32,
                    flags,
                    scale0_hi: s0[0],
                    scale0_lo: s0[1],
                    scale_hi: sc[0],
                    scale_lo: sc[1],
                };

                match self.kind {
                    GpuTrigKind::Type2 => {
                        rec.push_1d(
                            S::pipe_dct2_reorder(self.kernels),
                            &[
                                PassBufferBinding::with_offset(0, input, in_offset),
                                PassBufferBinding::with_offset(1, scratch, work_off),
                            ],
                            2,
                            ParamBox::Dct(params),
                            total_real,
                        );

                        rfft.encode_forward_at(
                            scratch, work_off, scratch, spec_off, inner_buf, inner_off, batch, rec,
                        )?;

                        rec.push_1d(
                            S::pipe_dct2_post(self.kernels),
                            &[
                                PassBufferBinding::with_offset(0, scratch, spec_off),
                                PassBufferBinding::with_offset(1, output, out_offset),
                                PassBufferBinding::new(2, twiddles),
                            ],
                            3,
                            ParamBox::Dct(params),
                            total_spec,
                        );
                    }

                    GpuTrigKind::Type3 => {
                        rec.push_1d(
                            S::pipe_dct3_pre(self.kernels),
                            &[
                                PassBufferBinding::with_offset(0, input, in_offset),
                                PassBufferBinding::with_offset(1, scratch, spec_off),
                                PassBufferBinding::new(2, twiddles),
                            ],
                            3,
                            ParamBox::Dct(params),
                            total_spec,
                        );

                        rfft.encode_inverse_at(
                            scratch,
                            spec_off,
                            scratch,
                            work_off,
                            inner_buf,
                            inner_off,
                            batch,
                            S::ONE_SCALE,
                            rec,
                        )?;

                        rec.push_1d(
                            S::pipe_dct3_unreorder(self.kernels),
                            &[
                                PassBufferBinding::with_offset(0, scratch, work_off),
                                PassBufferBinding::with_offset(1, output, out_offset),
                            ],
                            2,
                            ParamBox::Dct(params),
                            total_real,
                        );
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
                    .checked_mul(S::COMPLEX_BYTES)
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
                    S::scale_from_f64((2.0 / (n as f64)).sqrt())
                } else {
                    S::scale_from_f64(2.0)
                };

                let params = DctParams {
                    n: n_u32,
                    spec_len: half_u32,
                    batch: batch_u32,
                    flags,
                    scale0_hi: 1.0,
                    scale0_lo: 0.0,
                    scale_hi: sc[0],
                    scale_lo: sc[1],
                };

                rec.push_1d(
                    S::pipe_dct4_even_pre(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, input, in_offset),
                        PassBufferBinding::with_offset(1, scratch, c_off),
                        PassBufferBinding::new(2, pre_twiddles),
                    ],
                    3,
                    ParamBox::Dct(params),
                    total_half,
                );

                fft.encode_passes(
                    scratch,
                    c_off,
                    inner_buf,
                    inner_off,
                    batch,
                    false,
                    S::ONE_SCALE,
                    rec,
                )?;

                rec.push_1d(
                    S::pipe_dct4_even_post(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, scratch, c_off),
                        PassBufferBinding::with_offset(1, output, out_offset),
                        PassBufferBinding::new(2, post_twiddles),
                    ],
                    3,
                    ParamBox::Dct(params),
                    total_half,
                );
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
                    .checked_mul(S::COMPLEX_BYTES)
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
                    S::scale_from_f64((2.0 / (n as f64)).sqrt())
                } else {
                    S::scale_from_f64(2.0)
                };

                let params = DctParams {
                    n: n_u32,
                    spec_len: two_n_u32,
                    batch: batch_u32,
                    flags,
                    scale0_hi: 1.0,
                    scale0_lo: 0.0,
                    scale_hi: sc[0],
                    scale_lo: sc[1],
                };

                rec.push_1d(
                    S::pipe_dct4_odd_pre(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, input, in_offset),
                        PassBufferBinding::with_offset(1, scratch, c_off),
                        PassBufferBinding::new(2, pre_twiddles),
                    ],
                    3,
                    ParamBox::Dct(params),
                    total_two_n,
                );

                fft.encode_passes(
                    scratch,
                    c_off,
                    inner_buf,
                    inner_off,
                    batch,
                    false,
                    S::ONE_SCALE,
                    rec,
                )?;

                rec.push_1d(
                    S::pipe_dct4_odd_post(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, scratch, c_off),
                        PassBufferBinding::with_offset(1, output, out_offset),
                        PassBufferBinding::new(2, post_twiddles),
                    ],
                    3,
                    ParamBox::Dct(params),
                    total_real,
                );
            }
        }

        Ok(())
    }

    fn encode_shared<'b>(
        &'b self,
        input: GraphBuffer<'b>,
        output: GraphBuffer<'b>,
        scratch: GraphScratch<'b>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let real_bytes_raw = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(S::REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_shared_scratch_bytes(batch)?;

        if input.logical_bytes() < real_bytes_raw || output.logical_bytes() < real_bytes_raw {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalDctPlan/MetalDstPlan IO".into(),
            }
            .into());
        }

        let scratch_buf = graph
            .resolve_scratch(
                scratch,
                need_scratch,
                &[input, output],
                "MetalDctPlan/MetalDstPlan",
            )?
            .expect("MetalDctPlan/MetalDstPlan requires scratch for batch > 0");

        self.encode_at(
            input,
            0,
            output,
            0,
            scratch_buf,
            0,
            batch,
            graph.recorder_mut(),
        )
    }

    fn process_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_shared(
            input.into(),
            (&*output).into(),
            (&*scratch).into(),
            batch,
            &mut graph,
        )?;

        // SAFETY: All buffers are verified large enough and exclusively borrowed for `output`/`scratch`.
        unsafe { graph.execute() }
    }

    fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let n = self.len;

        if !input.len().is_multiple_of(n) {
            return Err(FftError::BatchLengthMismatch {
                stride: n,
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

        let batch = input.len() / n;
        if batch == 0 {
            return Ok(());
        }

        let real_bytes = input
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_shared_scratch_bytes(batch)?;

        let (in_buf, out_buf, scratch_opt) =
            workspace.acquire_io_and_scratch(real_bytes, real_bytes, sb)?;
        let scratch = scratch_opt.expect("checked_shared_scratch_bytes > 0 for batch > 0");

        S::upload_real(input, in_buf);

        let mut rec = PassRecorder::new();
        self.encode_at(
            GraphBuffer::External(in_buf),
            0,
            GraphBuffer::External(out_buf),
            0,
            GraphBuffer::External(scratch),
            0,
            batch,
            &mut rec,
        )?;

        // SAFETY: All buffers are exclusively owned by `workspace` and bounds-checked above.
        unsafe { rec.execute(self.ctx)? };

        S::download_real(out_buf, output);
        Ok(())
    }
}

/// Apple Silicon Metal GPU 1D & batched Discrete Cosine Transform plan (DCT Types I–IV).
///
/// Generic over [`MetalScalar`] (`f32` native FP32 or `f64` ~48-bit double-single).
/// Runs entirely on GPU inside a single `MTLCommandBuffer`, matching [`furrier_core::DctPlan`]
/// conventions for all four variants (`Type1`–`Type4`) and both [`DctNorm::Unnormalized`] and
/// [`DctNorm::Ortho`].
///
/// ```rust
/// use furrier_core::{DctNorm, DctType};
/// use furrier_metal::{MetalContext, MetalDctPlan};
///
/// if MetalContext::global().is_some() {
///     let dct = MetalDctPlan::<f64>::new(16, DctType::Type2, DctNorm::Ortho).unwrap();
///     let idct = MetalDctPlan::<f64>::new(16, DctType::Type3, DctNorm::Ortho).unwrap();
///     let x: Vec<f64> = (0..16).map(|i| (i as f64) * 0.25).collect();
///     let y = dct.process(&x).unwrap();
///     let rt = idct.process(&y).unwrap();
///     assert!((rt[3] - x[3]).abs() < 1e-10);
/// }
/// ```
pub struct MetalDctPlan<S: MetalScalar> {
    dct_type: DctType,
    core: MetalTrigCore<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalDctPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalDctPlan")
            .field("scalar", &S::LABEL)
            .field("len", &self.core.len)
            .field("dct_type", &self.dct_type)
            .field("norm", &self.core.norm)
            .finish()
    }
}

impl<S: MetalScalar> MetalDctPlan<S> {
    /// Construct a GPU DCT plan of length `len` for `dct_type` (`Type1`–`Type4`) and `norm`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] when `len == 0`, or [`FftError::LengthTooSmall`] when
    /// `dct_type == DctType::Type1` and `len < 2`.
    pub fn new(len: usize, dct_type: DctType, norm: DctNorm) -> Result<Self, MetalFftError> {
        let kind = match dct_type {
            DctType::Type1 => GpuTrigKind::Type1,
            DctType::Type2 => GpuTrigKind::Type2,
            DctType::Type3 => GpuTrigKind::Type3,
            DctType::Type4 => GpuTrigKind::Type4,
        };

        let core = MetalTrigCore::new(len, kind, false, norm)?;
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

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.core.ctx
    }

    /// Required scratch buffer size in bytes for [`Self::process_shared`] on `batch` vectors.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core
            .checked_shared_scratch_bytes(batch)
            .unwrap_or(usize::MAX)
    }

    /// Record a batched GPU DCT into `graph` for deferred single-command-buffer execution.
    ///
    /// `input` and `output` may alias for in-place chaining; `scratch` must be distinct from both.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers are too small, `scratch` aliases `input` or
    /// `output`, a buffer belongs to a different graph, or required scratch is missing.
    pub fn encode_shared<'b>(
        &'b self,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.core
            .encode_shared(input.into(), output.into(), scratch.into(), batch, graph)
    }

    /// Execute a batched GPU DCT directly on caller-owned Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal command-buffer execution fails.
    pub fn process_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        self.core.process_shared(input, output, scratch, batch)
    }

    /// Execute a batched GPU DCT reusing pooled buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len()` is not a multiple of `self.len()`,
    /// `output.len() != input.len()`, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.core.process_batch_with(input, output, workspace)
    }

    /// Execute a batched GPU DCT (`input.len() == batch * len`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input` or `output` lengths are mismatched or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process_batch(&self, input: &[S], output: &mut [S]) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.core.ctx);
        self.process_batch_with(input, output, &mut ws)
    }

    /// Execute a single GPU DCT returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len() != self.len()` or on size overflow, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process(&self, input: &[S]) -> Result<Vec<S>, MetalFftError> {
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

/// Apple Silicon Metal GPU 1D & batched Discrete Sine Transform plan (DST Types I–IV).
///
/// Generic over [`MetalScalar`] (`f32` native FP32 or `f64` ~48-bit double-single).
/// Matches [`furrier_core::DstPlan`] conventions for all four variants (`Type1`–`Type4`)
/// and both [`DctNorm::Unnormalized`] and [`DctNorm::Ortho`] inside a single `MTLCommandBuffer`.
pub struct MetalDstPlan<S: MetalScalar> {
    dst_type: DstType,
    core: MetalTrigCore<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalDstPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalDstPlan")
            .field("scalar", &S::LABEL)
            .field("len", &self.core.len)
            .field("dst_type", &self.dst_type)
            .field("norm", &self.core.norm)
            .finish()
    }
}

impl<S: MetalScalar> MetalDstPlan<S> {
    /// Construct a GPU DST plan of length `len >= 1` for `dst_type` (`Type1`–`Type4`) and `norm`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `len == 0` or internal size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `len` (or an internal FFT length) exceeds `u32::MAX`,
    /// or [`MetalFftError::Metal`] if the Metal device, compute pipelines, or twiddle buffers are
    /// unavailable or fail to initialize.
    pub fn new(len: usize, dst_type: DstType, norm: DctNorm) -> Result<Self, MetalFftError> {
        let kind = match dst_type {
            DstType::Type1 => GpuTrigKind::Type1,
            DstType::Type2 => GpuTrigKind::Type2,
            DstType::Type3 => GpuTrigKind::Type3,
            DstType::Type4 => GpuTrigKind::Type4,
        };

        let core = MetalTrigCore::new(len, kind, true, norm)?;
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

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.core.ctx
    }

    /// Required scratch buffer size in bytes for [`Self::process_shared`] on `batch` vectors.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core
            .checked_shared_scratch_bytes(batch)
            .unwrap_or(usize::MAX)
    }

    /// Record a batched GPU DST into `graph` for deferred single-command-buffer execution.
    ///
    /// `input` and `output` may alias for in-place chaining; `scratch` must be distinct from both.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers are too small, `scratch` aliases `input` or
    /// `output`, a buffer belongs to a different graph, or required scratch is missing.
    pub fn encode_shared<'b>(
        &'b self,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.core
            .encode_shared(input.into(), output.into(), scratch.into(), batch, graph)
    }

    /// Execute a batched GPU DST directly on caller-owned Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal command-buffer execution fails.
    pub fn process_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        self.core.process_shared(input, output, scratch, batch)
    }

    /// Execute a batched GPU DST reusing pooled buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len()` is not a multiple of `self.len()`,
    /// `output.len() != input.len()`, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.core.process_batch_with(input, output, workspace)
    }

    /// Execute a batched GPU DST (`input.len() == batch * len`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input` or `output` lengths are mismatched or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process_batch(&self, input: &[S], output: &mut [S]) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.core.ctx);
        self.process_batch_with(input, output, &mut ws)
    }

    /// Execute a single GPU DST returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len() != self.len()` or on size overflow, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process(&self, input: &[S]) -> Result<Vec<S>, MetalFftError> {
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

struct MetalTrigCore2D<S: MetalScalar> {
    rows: usize,
    cols: usize,
    row_core: MetalTrigCore<S>,
    col_core: MetalTrigCore<S>,
}

impl<S: MetalScalar> MetalTrigCore2D<S> {
    fn new(
        rows: usize,
        cols: usize,
        kind: GpuTrigKind,
        is_dst: bool,
        norm: DctNorm,
    ) -> Result<Self, MetalFftError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let total = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;

        let row_core = MetalTrigCore::new(cols, kind, is_dst, norm)?;
        let col_core = MetalTrigCore::new(rows, kind, is_dst, norm)?;

        Ok(Self {
            rows,
            cols,
            row_core,
            col_core,
        })
    }

    fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 {
            return Ok(0);
        }

        let total = batch
            .checked_mul(self.rows)
            .and_then(|v| v.checked_mul(self.cols))
            .ok_or(FftError::SizeOverflow)?;
        let mat_raw = total
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let mat_bytes =
            checked_align_up(mat_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let row_batch = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
        let col_batch = batch.checked_mul(self.cols).ok_or(FftError::SizeOverflow)?;

        let row_sb = self.row_core.checked_shared_scratch_bytes(row_batch)?;
        let col_sb = self.col_core.checked_shared_scratch_bytes(col_batch)?;
        let inner = row_sb.max(col_sb);

        mat_bytes
            .checked_mul(2)
            .and_then(|v| v.checked_add(inner))
            .ok_or(FftError::SizeOverflow.into())
    }

    fn encode_2d<'b>(
        &'b self,
        input: GraphBuffer<'b>,
        output: GraphBuffer<'b>,
        scratch: GraphBuffer<'b>,
        batch: usize,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let total = batch
            .checked_mul(self.rows)
            .and_then(|v| v.checked_mul(self.cols))
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;

        let mat_raw = total
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let mat_bytes =
            checked_align_up(mat_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

        let tmp_a_off = 0usize;
        let tmp_b_off = mat_bytes;
        let inner_off = mat_bytes.checked_mul(2).ok_or(FftError::SizeOverflow)?;

        let row_batch = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
        let col_batch = batch.checked_mul(self.cols).ok_or(FftError::SizeOverflow)?;
        let pipe_tr = S::pipe_transpose_real_2d(self.row_core.kernels);

        // 1. Transform all rows into `tmp_a` (`rows x cols`).
        self.row_core.encode_at(
            input, 0, scratch, tmp_a_off, scratch, inner_off, row_batch, rec,
        )?;

        // 2. Transpose `rows x cols -> cols x rows` into `tmp_b`.
        encode_transpose(
            pipe_tr, scratch, tmp_a_off, scratch, tmp_b_off, self.rows, self.cols, batch, rec,
        )?;

        // 3. Transform all columns into `tmp_a` (`cols x rows`).
        self.col_core.encode_at(
            scratch, tmp_b_off, scratch, tmp_a_off, scratch, inner_off, col_batch, rec,
        )?;

        // 4. Transpose `cols x rows -> rows x cols` directly into `output`.
        encode_transpose(
            pipe_tr, scratch, tmp_a_off, output, 0, self.cols, self.rows, batch, rec,
        )?;

        Ok(())
    }

    fn encode_shared<'b>(
        &'b self,
        input: GraphBuffer<'b>,
        output: GraphBuffer<'b>,
        scratch: GraphScratch<'b>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let mat_raw = batch
            .checked_mul(self.rows)
            .and_then(|v| v.checked_mul(self.cols))
            .and_then(|v| v.checked_mul(S::REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;

        if input.logical_bytes() < mat_raw || output.logical_bytes() < mat_raw {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalDctPlan2D/MetalDstPlan2D IO".into(),
            }
            .into());
        }

        let scratch_buf = graph
            .resolve_scratch(
                scratch,
                need_scratch,
                &[input, output],
                "MetalDctPlan2D/MetalDstPlan2D",
            )?
            .expect("MetalDctPlan2D/MetalDstPlan2D requires scratch for batch > 0");

        self.encode_2d(input, output, scratch_buf, batch, graph.recorder_mut())
    }

    fn process_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.row_core.ctx);
        self.encode_shared(
            input.into(),
            (&*output).into(),
            (&*scratch).into(),
            batch,
            &mut graph,
        )?;

        // SAFETY: All buffers are verified large enough and exclusively borrowed for `output`/`scratch`.
        unsafe { graph.execute() }
    }

    fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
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
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;

        let (in_buf, out_buf, scratch_opt) =
            workspace.acquire_io_and_scratch(mat_raw, mat_raw, sb)?;
        let scratch = scratch_opt.expect("checked_scratch_bytes > 0 for batch > 0");

        S::upload_real(input, in_buf);

        let mut rec = PassRecorder::new();
        self.encode_2d(
            GraphBuffer::External(in_buf),
            GraphBuffer::External(out_buf),
            GraphBuffer::External(scratch),
            batch,
            &mut rec,
        )?;

        // SAFETY: All buffers are exclusively owned by `workspace` and bounds-checked above.
        unsafe { rec.execute(self.row_core.ctx)? };

        S::download_real(out_buf, output);
        Ok(())
    }
}

/// Apple Silicon Metal GPU separable 2D Discrete Cosine Transform plan (DCT Types I–IV).
///
/// Executes rows -> tiled real transpose -> columns -> tiled real transpose inside a single
/// `MTLCommandBuffer` in native FP32 (`f32`) or ~48-bit double-single (`f64`).
pub struct MetalDctPlan2D<S: MetalScalar> {
    dct_type: DctType,
    core: MetalTrigCore2D<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalDctPlan2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalDctPlan2D")
            .field("scalar", &S::LABEL)
            .field("shape", &(self.core.rows, self.core.cols))
            .field("dct_type", &self.dct_type)
            .field("norm", &self.core.row_core.norm)
            .finish()
    }
}

impl<S: MetalScalar> MetalDctPlan2D<S> {
    /// Construct a GPU 2D DCT plan of shape `(rows, cols)` for `dct_type` (`Type1`–`Type4`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `rows == 0`, `cols == 0`, `dct_type == DctType::Type1`
    /// with `rows < 2` or `cols < 2`, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `rows * cols` (or an internal FFT length) exceeds
    /// `u32::MAX`, or [`MetalFftError::Metal`] if the Metal device, compute pipelines, or
    /// twiddle buffers are unavailable or fail to initialize.
    pub fn new(
        rows: usize,
        cols: usize,
        dct_type: DctType,
        norm: DctNorm,
    ) -> Result<Self, MetalFftError> {
        let kind = match dct_type {
            DctType::Type1 => GpuTrigKind::Type1,
            DctType::Type2 => GpuTrigKind::Type2,
            DctType::Type3 => GpuTrigKind::Type3,
            DctType::Type4 => GpuTrigKind::Type4,
        };

        let core = MetalTrigCore2D::new(rows, cols, kind, false, norm)?;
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

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.core.row_core.ctx
    }

    /// Required scratch buffer size in bytes for [`Self::process_shared`] on `batch` 2D grids.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Record a batched 2D GPU DCT into `graph` for deferred single-command-buffer execution.
    ///
    /// `input` and `output` may alias for in-place chaining; `scratch` must be distinct from both.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers are too small, `scratch` aliases `input` or
    /// `output`, a buffer belongs to a different graph, or required scratch is missing.
    pub fn encode_shared<'b>(
        &'b self,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.core
            .encode_shared(input.into(), output.into(), scratch.into(), batch, graph)
    }

    /// Execute a batched 2D GPU DCT directly on caller-owned Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal command-buffer execution fails.
    pub fn process_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        self.core.process_shared(input, output, scratch, batch)
    }

    /// Execute a batched 2D GPU DCT reusing pooled buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len()` is not a multiple of `rows * cols`,
    /// `output.len() != input.len()`, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.core.process_batch_with(input, output, workspace)
    }

    /// Execute a batched 2D GPU DCT (`input.len() == batch * rows * cols`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input` or `output` lengths are mismatched or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process_batch(&self, input: &[S], output: &mut [S]) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.core.row_core.ctx);
        self.process_batch_with(input, output, &mut ws)
    }

    /// Execute a single 2D GPU DCT returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len() != self.len()` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process(&self, input: &[S]) -> Result<Vec<S>, MetalFftError> {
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

/// Apple Silicon Metal GPU separable 2D Discrete Sine Transform plan (DST Types I–IV).
///
/// Executes rows -> tiled real transpose -> columns -> tiled real transpose inside a single
/// `MTLCommandBuffer` in native FP32 (`f32`) or ~48-bit double-single (`f64`).
pub struct MetalDstPlan2D<S: MetalScalar> {
    dst_type: DstType,
    core: MetalTrigCore2D<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalDstPlan2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalDstPlan2D")
            .field("scalar", &S::LABEL)
            .field("shape", &(self.core.rows, self.core.cols))
            .field("dst_type", &self.dst_type)
            .field("norm", &self.core.row_core.norm)
            .finish()
    }
}

impl<S: MetalScalar> MetalDstPlan2D<S> {
    /// Construct a GPU 2D DST plan of shape `(rows, cols)` for `dst_type` (`Type1`–`Type4`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `rows == 0`, `cols == 0`, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `rows * cols` (or an internal FFT length) exceeds
    /// `u32::MAX`, or [`MetalFftError::Metal`] if the Metal device, compute pipelines, or
    /// twiddle buffers are unavailable or fail to initialize.
    pub fn new(
        rows: usize,
        cols: usize,
        dst_type: DstType,
        norm: DctNorm,
    ) -> Result<Self, MetalFftError> {
        let kind = match dst_type {
            DstType::Type1 => GpuTrigKind::Type1,
            DstType::Type2 => GpuTrigKind::Type2,
            DstType::Type3 => GpuTrigKind::Type3,
            DstType::Type4 => GpuTrigKind::Type4,
        };

        let core = MetalTrigCore2D::new(rows, cols, kind, true, norm)?;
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

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.core.row_core.ctx
    }

    /// Required scratch buffer size in bytes for [`Self::process_shared`] on `batch` 2D grids.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Record a batched 2D GPU DST into `graph` for deferred single-command-buffer execution.
    ///
    /// `input` and `output` may alias for in-place chaining; `scratch` must be distinct from both.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers are too small, `scratch` aliases `input` or
    /// `output`, a buffer belongs to a different graph, or required scratch is missing.
    pub fn encode_shared<'b>(
        &'b self,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.core
            .encode_shared(input.into(), output.into(), scratch.into(), batch, graph)
    }

    /// Execute a batched 2D GPU DST directly on caller-owned Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal command-buffer execution fails.
    pub fn process_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        self.core.process_shared(input, output, scratch, batch)
    }

    /// Execute a batched 2D GPU DST reusing pooled buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len()` is not a multiple of `rows * cols`,
    /// `output.len() != input.len()`, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.core.process_batch_with(input, output, workspace)
    }

    /// Execute a batched 2D GPU DST (`input.len() == batch * rows * cols`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input` or `output` lengths are mismatched or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process_batch(&self, input: &[S], output: &mut [S]) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.core.row_core.ctx);
        self.process_batch_with(input, output, &mut ws)
    }

    /// Execute a single 2D GPU DST returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len() != self.len()` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn process(&self, input: &[S]) -> Result<Vec<S>, MetalFftError> {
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
