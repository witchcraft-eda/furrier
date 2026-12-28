//! Shared GPU torus engine (`TorusCore`): scratch sizing, compute-pass encoding, and ICB
//! preparation.

use std::marker::PhantomData;

use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use furrier_core::FftError;

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph, PreparedMetalGraph};
use crate::msl::{MetalFftKernels, TorusParams};
use crate::plan1d::{
    ParamBox, PassBufferBinding, PassRecorder, PlanIcbCache, SUB_BUFFER_ALIGN, checked_align_up,
    to_u32,
};
use crate::scalar::{MetalKernelsExt, MetalScalar};

use super::mapping::TorusRfftBackend;

#[derive(Clone, Copy)]
pub(super) struct TorusScratch<'b> {
    pub(super) buf: GraphBuffer<'b>,
    pub(super) inner: Option<GraphBuffer<'b>>,
    pub(super) half_bytes: usize,
}

#[derive(Clone, Copy)]
pub(super) struct TorusPassArgs {
    pub(super) batch: usize,
    pub(super) count: usize,
    pub(super) params: TorusParams,
}

pub(super) struct TorusCore<S: MetalScalar> {
    /// Declared FIRST so cached hardware ICBs drop before plan-owned constant GPU buffers.
    pub(super) icb_cache: PlanIcbCache,
    pub(super) ctx: &'static MetalContext,
    pub(super) kernels: &'static MetalFftKernels,
    pub(super) num_tones: usize,
    pub(super) s_total: usize,
    pub(super) inv_s_scale: [f32; 2],
    pub(super) spec_buf_len: usize,
    pub(super) mapping_buf: Box<SharedMetalBuffer>,
    pub(super) dense_scatter_buf: Box<SharedMetalBuffer>,
    pub(super) backend: TorusRfftBackend<S>,
    pub(super) _scalar: PhantomData<S>,
}

impl<S: MetalScalar> TorusCore<S> {
    pub(super) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 {
            return Ok(0);
        }

        let half_raw = batch
            .checked_mul(self.spec_buf_len)
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let half_bytes =
            checked_align_up(half_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let rfft_sb = self.backend.checked_scratch_bytes(batch)?;

        half_bytes
            .checked_add(rfft_sb)
            .ok_or(FftError::SizeOverflow.into())
    }

    pub(super) fn encode_ifft_shared<'b>(
        &'b self,
        spec: GraphBuffer<'b>,
        real_out: GraphBuffer<'b>,
        scratch: GraphScratch<'b>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let total_tones = batch
            .checked_mul(self.num_tones)
            .ok_or(FftError::SizeOverflow)?;
        let total_spec = batch
            .checked_mul(self.spec_buf_len)
            .ok_or(FftError::SizeOverflow)?;
        let total_real = batch
            .checked_mul(self.s_total)
            .ok_or(FftError::SizeOverflow)?;

        let num_tones_u32 = to_u32(self.num_tones)?;
        let spec_buf_u32 = to_u32(self.spec_buf_len)?;
        let batch_u32 = to_u32(batch)?;
        let _ = to_u32(total_tones)?;
        let _ = to_u32(total_spec)?;
        let _ = to_u32(total_real)?;

        let need_tones = total_tones
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_real = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;

        if spec.logical_bytes() < need_tones {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalTorusPlan tone spectrum input"
                    .into(),
            }
            .into());
        }

        if real_out.logical_bytes() < need_real {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalTorusPlan real sample output".into(),
            }
            .into());
        }

        let scratch_buf = graph
            .resolve_scratch(scratch, need_scratch, &[spec, real_out], "MetalTorusPlan")?
            .expect("MetalTorusPlan requires scratch for batch > 0");

        let half_raw = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let half_bytes =
            checked_align_up(half_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let rfft_sb = self.backend.checked_scratch_bytes(batch)?;
        let inner_buf = (rfft_sb > 0).then_some(scratch_buf);

        let params = TorusParams {
            num_tones: num_tones_u32,
            spec_buf_len: spec_buf_u32,
            batch: batch_u32,
            _pad0: 0,
            inv_s_hi: 1.0,
            inv_s_lo: 0.0,
            _pad1: 0,
            _pad2: 0,
        };

        let rec = graph.recorder_mut();

        self.encode_ifft_passes(
            spec,
            real_out,
            TorusScratch {
                buf: scratch_buf,
                inner: inner_buf,
                half_bytes,
            },
            TorusPassArgs {
                batch,
                count: total_spec,
                params,
            },
            rec,
        )
    }

    pub(super) fn encode_ifft_passes<'b>(
        &'b self,
        spec: GraphBuffer<'b>,
        real_out: GraphBuffer<'b>,
        scratch: TorusScratch<'b>,
        args: TorusPassArgs,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        // Fused dense coalesced zero-fill + tone scatter into half-spectrum scratch.
        rec.push_1d(
            S::pipe_torus_scatter_dense(self.kernels),
            &[
                PassBufferBinding::new(0, spec),
                PassBufferBinding::with_offset(1, scratch.buf, 0),
                PassBufferBinding::new(2, self.dense_scatter_buf.as_ref()),
            ],
            3,
            ParamBox::Torus(args.params),
            args.count,
        );

        self.backend.encode_inverse_at(
            (scratch.buf, 0),
            (real_out, 0),
            (scratch.inner, scratch.half_bytes),
            args.batch,
            S::ONE_SCALE,
            rec,
        )
    }

    pub(super) fn encode_fft_shared<'b>(
        &'b self,
        samples_work: GraphBuffer<'b>,
        spec_out: GraphBuffer<'b>,
        scratch: GraphScratch<'b>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let total_tones = batch
            .checked_mul(self.num_tones)
            .ok_or(FftError::SizeOverflow)?;
        let total_spec = batch
            .checked_mul(self.spec_buf_len)
            .ok_or(FftError::SizeOverflow)?;
        let total_real = batch
            .checked_mul(self.s_total)
            .ok_or(FftError::SizeOverflow)?;

        let num_tones_u32 = to_u32(self.num_tones)?;
        let spec_buf_u32 = to_u32(self.spec_buf_len)?;
        let batch_u32 = to_u32(batch)?;
        let _ = to_u32(total_tones)?;
        let _ = to_u32(total_spec)?;
        let _ = to_u32(total_real)?;

        let need_real = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_tones = total_tones
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;

        if samples_work.logical_bytes() < need_real {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalTorusPlan real sample input".into(),
            }
            .into());
        }

        if spec_out.logical_bytes() < need_tones {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalTorusPlan tone spectrum output"
                    .into(),
            }
            .into());
        }

        let scratch_buf = graph
            .resolve_scratch(
                scratch,
                need_scratch,
                &[samples_work, spec_out],
                "MetalTorusPlan",
            )?
            .expect("MetalTorusPlan requires scratch for batch > 0");

        let half_raw = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let half_bytes =
            checked_align_up(half_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let rfft_sb = self.backend.checked_scratch_bytes(batch)?;
        let inner_buf = (rfft_sb > 0).then_some(scratch_buf);

        let params = TorusParams {
            num_tones: num_tones_u32,
            spec_buf_len: spec_buf_u32,
            batch: batch_u32,
            _pad0: 0,
            inv_s_hi: self.inv_s_scale[0],
            inv_s_lo: self.inv_s_scale[1],
            _pad1: 0,
            _pad2: 0,
        };

        let rec = graph.recorder_mut();

        self.encode_fft_passes(
            samples_work,
            spec_out,
            TorusScratch {
                buf: scratch_buf,
                inner: inner_buf,
                half_bytes,
            },
            TorusPassArgs {
                batch,
                count: total_tones,
                params,
            },
            rec,
        )
    }

    pub(super) fn encode_fft_passes<'b>(
        &'b self,
        samples_work: GraphBuffer<'b>,
        spec_out: GraphBuffer<'b>,
        scratch: TorusScratch<'b>,
        args: TorusPassArgs,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        self.backend.encode_forward_at(
            (samples_work, 0),
            (scratch.buf, 0),
            (scratch.inner, scratch.half_bytes),
            args.batch,
            rec,
        )?;

        rec.push_1d(
            S::pipe_torus_gather(self.kernels),
            &[
                PassBufferBinding::with_offset(0, scratch.buf, 0),
                PassBufferBinding::new(1, spec_out),
                PassBufferBinding::new(2, self.mapping_buf.as_ref()),
            ],
            3,
            ParamBox::Torus(args.params),
            args.count,
        );

        Ok(())
    }

    #[inline]
    pub(super) fn uses_indirect_command_buffer(&self) -> bool {
        self.icb_cache.uses_indirect_command_buffer(self.kernels)
    }

    pub(super) fn prepare_ifft_real_shared<'b>(
        &'b self,
        spec: &'b SharedMetalBuffer,
        real_out: &'b SharedMetalBuffer,
        scratch: &'b SharedMetalBuffer,
        batch: usize,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        let mut rec = PassRecorder::new();

        if batch > 0 {
            let total_tones = batch
                .checked_mul(self.num_tones)
                .ok_or(FftError::SizeOverflow)?;
            let total_spec = batch
                .checked_mul(self.spec_buf_len)
                .ok_or(FftError::SizeOverflow)?;
            let total_real = batch
                .checked_mul(self.s_total)
                .ok_or(FftError::SizeOverflow)?;

            let num_tones_u32 = to_u32(self.num_tones)?;
            let spec_buf_u32 = to_u32(self.spec_buf_len)?;
            let batch_u32 = to_u32(batch)?;
            let _ = to_u32(total_tones)?;
            let _ = to_u32(total_spec)?;
            let _ = to_u32(total_real)?;

            let need_tones = total_tones
                .checked_mul(S::COMPLEX_BYTES)
                .ok_or(FftError::SizeOverflow)?;
            let need_real = total_real
                .checked_mul(S::REAL_BYTES)
                .ok_or(FftError::SizeOverflow)?;
            let need_scratch = self.checked_scratch_bytes(batch)?;

            if spec.logical_bytes() < need_tones {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalTorusPlan tone spectrum input"
                        .into(),
                }
                .into());
            }

            if real_out.logical_bytes() < need_real {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalTorusPlan real sample output"
                        .into(),
                }
                .into());
            }

            if scratch.logical_bytes() < need_scratch {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalTorusPlan scratch".into(),
                }
                .into());
            }

            let half_raw = total_spec
                .checked_mul(S::COMPLEX_BYTES)
                .ok_or(FftError::SizeOverflow)?;
            let half_bytes =
                checked_align_up(half_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
            let rfft_sb = self.backend.checked_scratch_bytes(batch)?;

            let scratch_gb = GraphBuffer::External(scratch);
            let inner_buf = (rfft_sb > 0).then_some(scratch_gb);

            let params = TorusParams {
                num_tones: num_tones_u32,
                spec_buf_len: spec_buf_u32,
                batch: batch_u32,
                _pad0: 0,
                inv_s_hi: 1.0,
                inv_s_lo: 0.0,
                _pad1: 0,
                _pad2: 0,
            };

            self.encode_ifft_passes(
                GraphBuffer::External(spec),
                GraphBuffer::External(real_out),
                TorusScratch {
                    buf: scratch_gb,
                    inner: inner_buf,
                    half_bytes,
                },
                TorusPassArgs {
                    batch,
                    count: total_spec,
                    params,
                },
                &mut rec,
            )?;
        }

        let passes = rec.prepare_with_arena(self.ctx, None)?;
        Ok(PreparedMetalGraph::from_passes(passes))
    }

    pub(super) fn prepare_fft_real_shared<'b>(
        &'b self,
        samples_work: &'b SharedMetalBuffer,
        spec_out: &'b SharedMetalBuffer,
        scratch: &'b SharedMetalBuffer,
        batch: usize,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        let mut rec = PassRecorder::new();

        if batch > 0 {
            let total_tones = batch
                .checked_mul(self.num_tones)
                .ok_or(FftError::SizeOverflow)?;
            let total_spec = batch
                .checked_mul(self.spec_buf_len)
                .ok_or(FftError::SizeOverflow)?;
            let total_real = batch
                .checked_mul(self.s_total)
                .ok_or(FftError::SizeOverflow)?;

            let num_tones_u32 = to_u32(self.num_tones)?;
            let spec_buf_u32 = to_u32(self.spec_buf_len)?;
            let batch_u32 = to_u32(batch)?;
            let _ = to_u32(total_tones)?;
            let _ = to_u32(total_spec)?;
            let _ = to_u32(total_real)?;

            let need_real = total_real
                .checked_mul(S::REAL_BYTES)
                .ok_or(FftError::SizeOverflow)?;
            let need_tones = total_tones
                .checked_mul(S::COMPLEX_BYTES)
                .ok_or(FftError::SizeOverflow)?;
            let need_scratch = self.checked_scratch_bytes(batch)?;

            if samples_work.logical_bytes() < need_real {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalTorusPlan real sample input"
                        .into(),
                }
                .into());
            }

            if spec_out.logical_bytes() < need_tones {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalTorusPlan tone spectrum output"
                        .into(),
                }
                .into());
            }

            if scratch.logical_bytes() < need_scratch {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalTorusPlan scratch".into(),
                }
                .into());
            }

            let half_raw = total_spec
                .checked_mul(S::COMPLEX_BYTES)
                .ok_or(FftError::SizeOverflow)?;
            let half_bytes =
                checked_align_up(half_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
            let rfft_sb = self.backend.checked_scratch_bytes(batch)?;

            let scratch_gb = GraphBuffer::External(scratch);
            let inner_buf = (rfft_sb > 0).then_some(scratch_gb);

            let params = TorusParams {
                num_tones: num_tones_u32,
                spec_buf_len: spec_buf_u32,
                batch: batch_u32,
                _pad0: 0,
                inv_s_hi: self.inv_s_scale[0],
                inv_s_lo: self.inv_s_scale[1],
                _pad1: 0,
                _pad2: 0,
            };

            self.encode_fft_passes(
                GraphBuffer::External(samples_work),
                GraphBuffer::External(spec_out),
                TorusScratch {
                    buf: scratch_gb,
                    inner: inner_buf,
                    half_bytes,
                },
                TorusPassArgs {
                    batch,
                    count: total_tones,
                    params,
                },
                &mut rec,
            )?;
        }

        let passes = rec.prepare_with_arena(self.ctx, None)?;
        Ok(PreparedMetalGraph::from_passes(passes))
    }
}
