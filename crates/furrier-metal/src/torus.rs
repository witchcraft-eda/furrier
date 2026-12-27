//! Apple Silicon Metal GPU batched Harmonic Balance real quasi-periodic multi-tone torus FFT
//! plans (`MetalTorusPlan<S>` for 1-tone & 2-tone, `MetalTorusPlanNd<S>` for 1–3 tones) in
//! native FP32 (`f32`) and ~48-bit double-single (`f64`).
//!
//! Matches `furrier_spectral::RealTorusPlan` and `RealTorusPlanNd` tone enumeration, box/diamond
//! truncation, Hermitian half-spectrum mapping, and `1 / num_samples` scaling while running
//! scatter/gather and RFFT/IRFFT inside a single `MTLCommandBuffer`.

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::Complex;
use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use furrier_core::{FftError, next_fast_len};

use crate::MetalFftError;
use crate::graph::{
    GraphBuffer, GraphScratch, MetalFftGraph, PreparedMetalGraph, double_buffer_metal_stream,
};
use crate::msl::{MetalFftKernels, TorusParams};
use crate::plan1d::{
    OwnedIcbKey, ParamBox, PassBufferBinding, PassRecorder, PlanIcbCache, SUB_BUFFER_ALIGN,
    checked_align_up, to_u32,
};
use crate::plan2d::MetalRfftPlan2D;
use crate::plan3d::MetalRfftPlan3D;
use crate::rfft::MetalRfftPlan;
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

const MAP_DIRECT: u32 = 0;
const MAP_CONJUGATED: u32 = 1;
const MAP_DC_COL: u32 = 2;
const MAP_DC0: u32 = 3;

const DENSE_ZERO: u32 = 0;
const DENSE_DIRECT: u32 = 1;
const DENSE_CONJ: u32 = 2;
const DENSE_DC0: u32 = 3;

/// Build a dense reverse scatter table (`[mode, tone_idx]` per half-spectrum slot `0..spec_buf_len`)
/// fusing zero-fill and tone scatter into one coalesced GPU pass.
fn alloc_dense_scatter_table(
    ctx: &MetalContext,
    spec_buf_len: usize,
    map_entries: &[[u32; 4]],
) -> Result<Box<SharedMetalBuffer>, MetalError> {
    let len = spec_buf_len.max(1);
    let mut dense = vec![[DENSE_ZERO, 0u32]; len];

    for (t, &[kind, pos, conj_pos, _]) in map_entries.iter().enumerate() {
        let t_u32 = t as u32;

        match kind {
            MAP_DC0 => {
                debug_assert_eq!(dense[0][0], DENSE_ZERO);
                dense[0] = [DENSE_DC0, t_u32];
            }
            MAP_DIRECT => {
                let p = pos as usize;
                debug_assert_eq!(dense[p][0], DENSE_ZERO);
                dense[p] = [DENSE_DIRECT, t_u32];
            }
            MAP_CONJUGATED => {
                let p = pos as usize;
                debug_assert_eq!(dense[p][0], DENSE_ZERO);
                dense[p] = [DENSE_CONJ, t_u32];
            }
            MAP_DC_COL => {
                let p = pos as usize;
                let cp = conj_pos as usize;
                debug_assert_eq!(dense[p][0], DENSE_ZERO);
                debug_assert_eq!(dense[cp][0], DENSE_ZERO);
                dense[p] = [DENSE_DIRECT, t_u32];
                dense[cp] = [DENSE_CONJ, t_u32];
            }
            _ => unreachable!("invalid torus mapping kind"),
        }
    }

    let mut buf = ctx.alloc_shared::<[u32; 2]>(len)?;
    buf.as_mut_slice::<[u32; 2]>(len).copy_from_slice(&dense);

    Ok(Box::new(buf))
}

/// Multi-tone harmonic index truncation rule for quasi-periodic Harmonic Balance grids.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MetalTorusTruncation {
    /// Box (rectangular) truncation: `|k_d| <= H_d` independently on every tone axis.
    #[default]
    Box,
    /// Diamond (total-order) truncation: `sum_d |k_d| / H_d <= 1`.
    Diamond,
}

fn alloc_mapping_table(
    ctx: &MetalContext,
    entries: &[[u32; 4]],
) -> Result<Box<SharedMetalBuffer>, MetalError> {
    let len = entries.len().max(1);
    let mut buf = ctx.alloc_shared::<[u32; 4]>(len)?;

    if !entries.is_empty() {
        buf.as_mut_slice::<[u32; 4]>(entries.len())
            .copy_from_slice(entries);
    }

    Ok(Box::new(buf))
}

fn compute_torus_dim(h: usize, oversample: usize) -> Result<usize, MetalFftError> {
    let two_h_plus_1 = h
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or(FftError::SizeOverflow)?;
    let min_s = oversample
        .checked_mul(two_h_plus_1)
        .ok_or(FftError::SizeOverflow)?
        .max(4);
    let s = next_fast_len(min_s);

    if s < min_s || s == usize::MAX {
        return Err(FftError::SizeOverflow.into());
    }

    let _ = to_u32(s)?;

    Ok(s)
}

enum TorusRfftBackend<S: MetalScalar> {
    Dim1(MetalRfftPlan<S>),
    Dim2(MetalRfftPlan2D<S>),
    Dim3(MetalRfftPlan3D<S>),
}

impl<S: MetalScalar> TorusRfftBackend<S> {
    fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        match self {
            Self::Dim1(p) => p.checked_scratch_bytes(batch),
            Self::Dim2(p) => p.checked_scratch_bytes(batch),
            Self::Dim3(p) => p.checked_scratch_bytes(batch),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_forward_at<'b>(
        &'b self,
        real_work: GraphBuffer<'b>,
        real_offset: usize,
        spectrum: GraphBuffer<'b>,
        spec_offset: usize,
        scratch: Option<GraphBuffer<'b>>,
        scratch_offset: usize,
        batch: usize,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        match self {
            Self::Dim1(p) => p.encode_forward_at(
                real_work,
                real_offset,
                spectrum,
                spec_offset,
                scratch,
                scratch_offset,
                batch,
                rec,
            ),
            Self::Dim2(p) => p.encode_forward_at(
                real_work,
                real_offset,
                spectrum,
                spec_offset,
                scratch,
                scratch_offset,
                batch,
                rec,
            ),
            Self::Dim3(p) => p.encode_forward_at(
                real_work,
                real_offset,
                spectrum,
                spec_offset,
                scratch,
                scratch_offset,
                batch,
                rec,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_inverse_at<'b>(
        &'b self,
        spectrum_work: GraphBuffer<'b>,
        spec_offset: usize,
        real_out: GraphBuffer<'b>,
        real_offset: usize,
        scratch: Option<GraphBuffer<'b>>,
        scratch_offset: usize,
        batch: usize,
        scale: [f32; 2],
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        match self {
            Self::Dim1(p) => p.encode_inverse_at(
                spectrum_work,
                spec_offset,
                real_out,
                real_offset,
                scratch,
                scratch_offset,
                batch,
                scale,
                rec,
            ),
            Self::Dim2(p) => p.encode_inverse_at(
                spectrum_work,
                spec_offset,
                real_out,
                real_offset,
                scratch,
                scratch_offset,
                batch,
                scale,
                rec,
            ),
            Self::Dim3(p) => p.encode_inverse_at(
                spectrum_work,
                spec_offset,
                real_out,
                real_offset,
                scratch,
                scratch_offset,
                batch,
                scale,
                rec,
            ),
        }
    }
}

struct TorusIfftSlot {
    spec_buf: SharedMetalBuffer,
    real_buf: SharedMetalBuffer,
    scratch_buf: SharedMetalBuffer,
}

struct TorusFftSlot {
    real_buf: SharedMetalBuffer,
    spec_buf: SharedMetalBuffer,
    scratch_buf: SharedMetalBuffer,
}

struct TorusCore<S: MetalScalar> {
    /// Declared FIRST so cached hardware ICBs drop before plan-owned constant GPU buffers.
    icb_cache: PlanIcbCache,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    num_tones: usize,
    s_total: usize,
    inv_s_scale: [f32; 2],
    spec_buf_len: usize,
    mapping_buf: Box<SharedMetalBuffer>,
    dense_scatter_buf: Box<SharedMetalBuffer>,
    backend: TorusRfftBackend<S>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> TorusCore<S> {
    fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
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

    fn encode_ifft_shared<'b>(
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
            scratch_buf,
            inner_buf,
            half_bytes,
            batch,
            total_spec,
            params,
            rec,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_ifft_passes<'b>(
        &'b self,
        spec: GraphBuffer<'b>,
        real_out: GraphBuffer<'b>,
        scratch_buf: GraphBuffer<'b>,
        inner_buf: Option<GraphBuffer<'b>>,
        half_bytes: usize,
        batch: usize,
        total_spec: usize,
        params: TorusParams,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        // Fused dense coalesced zero-fill + tone scatter into half-spectrum scratch.
        rec.push_1d(
            S::pipe_torus_scatter_dense(self.kernels),
            &[
                PassBufferBinding::new(0, spec),
                PassBufferBinding::with_offset(1, scratch_buf, 0),
                PassBufferBinding::new(2, self.dense_scatter_buf.as_ref()),
            ],
            3,
            ParamBox::Torus(params),
            total_spec,
        );

        self.backend.encode_inverse_at(
            scratch_buf,
            0,
            real_out,
            0,
            inner_buf,
            half_bytes,
            batch,
            S::ONE_SCALE,
            rec,
        )
    }

    fn encode_fft_shared<'b>(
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
            scratch_buf,
            inner_buf,
            half_bytes,
            batch,
            total_tones,
            params,
            rec,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_fft_passes<'b>(
        &'b self,
        samples_work: GraphBuffer<'b>,
        spec_out: GraphBuffer<'b>,
        scratch_buf: GraphBuffer<'b>,
        inner_buf: Option<GraphBuffer<'b>>,
        half_bytes: usize,
        batch: usize,
        total_tones: usize,
        params: TorusParams,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        self.backend.encode_forward_at(
            samples_work,
            0,
            scratch_buf,
            0,
            inner_buf,
            half_bytes,
            batch,
            rec,
        )?;

        rec.push_1d(
            S::pipe_torus_gather(self.kernels),
            &[
                PassBufferBinding::with_offset(0, scratch_buf, 0),
                PassBufferBinding::new(1, spec_out),
                PassBufferBinding::new(2, self.mapping_buf.as_ref()),
            ],
            3,
            ParamBox::Torus(params),
            total_tones,
        );

        Ok(())
    }

    #[inline]
    fn uses_indirect_command_buffer(&self) -> bool {
        self.icb_cache.uses_indirect_command_buffer(self.kernels)
    }

    fn prepare_ifft_real_shared<'b>(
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
                scratch_gb,
                inner_buf,
                half_bytes,
                batch,
                total_spec,
                params,
                &mut rec,
            )?;
        }

        let passes = rec.prepare_with_arena(self.ctx, None)?;
        Ok(PreparedMetalGraph::from_passes(passes))
    }

    fn prepare_fft_real_shared<'b>(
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
                scratch_gb,
                inner_buf,
                half_bytes,
                batch,
                total_tones,
                params,
                &mut rec,
            )?;
        }

        let passes = rec.prepare_with_arena(self.ctx, None)?;
        Ok(PreparedMetalGraph::from_passes(passes))
    }

    fn ifft_real_shared(
        &self,
        spec: &SharedMetalBuffer,
        real_out: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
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

        let real_ref: &SharedMetalBuffer = &*real_out;
        let scratch_ref: &SharedMetalBuffer = &*scratch;
        let scratch_gb = GraphBuffer::External(scratch_ref);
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

        let mut rec = PassRecorder::new();
        self.encode_ifft_passes(
            GraphBuffer::External(spec),
            GraphBuffer::External(real_ref),
            scratch_gb,
            inner_buf,
            half_bytes,
            batch,
            total_spec,
            params,
            &mut rec,
        )?;

        // SAFETY: All buffers are exclusively borrowed and verified large enough.
        unsafe { rec.execute(self.ctx)? };
        Ok(())
    }

    fn fft_real_shared(
        &self,
        samples_work: &mut SharedMetalBuffer,
        spec_out: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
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

        let samples_ref: &SharedMetalBuffer = &*samples_work;
        let spec_ref: &SharedMetalBuffer = &*spec_out;
        let scratch_ref: &SharedMetalBuffer = &*scratch;
        let scratch_gb = GraphBuffer::External(scratch_ref);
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

        let mut rec = PassRecorder::new();
        self.encode_fft_passes(
            GraphBuffer::External(samples_ref),
            GraphBuffer::External(spec_ref),
            scratch_gb,
            inner_buf,
            half_bytes,
            batch,
            total_tones,
            params,
            &mut rec,
        )?;

        // SAFETY: All buffers are exclusively borrowed and verified large enough.
        unsafe { rec.execute(self.ctx)? };
        Ok(())
    }

    fn ifft_real_batch(
        &self,
        specs: &[Complex<S>],
        out_samples: &mut [S],
    ) -> Result<(), MetalFftError> {
        if !specs.len().is_multiple_of(self.num_tones) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.num_tones,
                actual: specs.len(),
            }
            .into());
        }

        let batch = specs.len() / self.num_tones;
        let expected_out = batch
            .checked_mul(self.s_total)
            .ok_or(FftError::SizeOverflow)?;

        if out_samples.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: out_samples.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let total_tones = specs.len();
        let total_spec = batch
            .checked_mul(self.spec_buf_len)
            .ok_or(FftError::SizeOverflow)?;
        let total_real = out_samples.len();

        let num_tones_u32 = to_u32(self.num_tones)?;
        let spec_buf_u32 = to_u32(self.spec_buf_len)?;
        let batch_u32 = to_u32(batch)?;
        let _ = to_u32(total_tones)?;
        let _ = to_u32(total_spec)?;
        let _ = to_u32(total_real)?;

        let spec_bytes = total_tones
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let real_bytes = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;

        let half_raw = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let half_bytes =
            checked_align_up(half_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let rfft_sb = self.backend.checked_scratch_bytes(batch)?;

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

        let key = OwnedIcbKey {
            op_tag: 0,
            batch,
            flags: 0,
        };

        // SAFETY: `self.icb_cache` is declared FIRST in `TorusCore`, and every constant buffer in
        // `TorusCore` and its RFFT backend is heap-pinned in `Box`.
        unsafe {
            let mut io = (specs, out_samples);
            self.icb_cache.execute_owned(
                self.ctx,
                key,
                [spec_bytes, real_bytes, need_scratch],
                &mut io,
                |bufs, rec| {
                    let spec_gb = GraphBuffer::External(bufs[0].expect("allocated spec buffer"));
                    let real_gb = GraphBuffer::External(bufs[1].expect("allocated real buffer"));
                    let scratch_gb =
                        GraphBuffer::External(bufs[2].expect("allocated scratch buffer"));
                    let inner_buf = (rfft_sb > 0).then_some(scratch_gb);

                    self.encode_ifft_passes(
                        spec_gb, real_gb, scratch_gb, inner_buf, half_bytes, batch, total_spec,
                        params, rec,
                    )
                },
                |io, bufs| {
                    S::upload_complex(io.0, bufs[0].as_deref_mut().expect("spec buffer"));
                },
                |io, bufs| {
                    S::download_real(bufs[1].as_deref().expect("real buffer"), io.1);
                },
            )
        }
    }

    fn fft_real_batch(
        &self,
        samples: &[S],
        spec_out: &mut [Complex<S>],
    ) -> Result<(), MetalFftError> {
        if !samples.len().is_multiple_of(self.s_total) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.s_total,
                actual: samples.len(),
            }
            .into());
        }

        let batch = samples.len() / self.s_total;
        let expected_out = batch
            .checked_mul(self.num_tones)
            .ok_or(FftError::SizeOverflow)?;

        if spec_out.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: spec_out.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let total_tones = spec_out.len();
        let total_spec = batch
            .checked_mul(self.spec_buf_len)
            .ok_or(FftError::SizeOverflow)?;
        let total_real = samples.len();

        let num_tones_u32 = to_u32(self.num_tones)?;
        let spec_buf_u32 = to_u32(self.spec_buf_len)?;
        let batch_u32 = to_u32(batch)?;
        let _ = to_u32(total_tones)?;
        let _ = to_u32(total_spec)?;
        let _ = to_u32(total_real)?;

        let real_bytes = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes = total_tones
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;

        let half_raw = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let half_bytes =
            checked_align_up(half_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let rfft_sb = self.backend.checked_scratch_bytes(batch)?;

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

        let key = OwnedIcbKey {
            op_tag: 1,
            batch,
            flags: 0,
        };

        // SAFETY: `self.icb_cache` is declared FIRST in `TorusCore`, and every constant buffer in
        // `TorusCore` and its RFFT backend is heap-pinned in `Box`.
        unsafe {
            let mut io = (samples, spec_out);
            self.icb_cache.execute_owned(
                self.ctx,
                key,
                [real_bytes, spec_bytes, need_scratch],
                &mut io,
                |bufs, rec| {
                    let real_gb = GraphBuffer::External(bufs[0].expect("allocated real buffer"));
                    let spec_gb = GraphBuffer::External(bufs[1].expect("allocated spec buffer"));
                    let scratch_gb =
                        GraphBuffer::External(bufs[2].expect("allocated scratch buffer"));
                    let inner_buf = (rfft_sb > 0).then_some(scratch_gb);

                    self.encode_fft_passes(
                        real_gb,
                        spec_gb,
                        scratch_gb,
                        inner_buf,
                        half_bytes,
                        batch,
                        total_tones,
                        params,
                        rec,
                    )
                },
                |io, bufs| {
                    S::upload_real(io.0, bufs[0].as_deref_mut().expect("real buffer"));
                },
                |io, bufs| {
                    S::download_complex(bufs[1].as_deref().expect("spec buffer"), io.1);
                },
            )
        }
    }

    fn ifft_real_batch_with(
        &self,
        specs: &[Complex<S>],
        out_samples: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if !specs.len().is_multiple_of(self.num_tones) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.num_tones,
                actual: specs.len(),
            }
            .into());
        }

        let batch = specs.len() / self.num_tones;
        let expected_out = batch
            .checked_mul(self.s_total)
            .ok_or(FftError::SizeOverflow)?;

        if out_samples.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: out_samples.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let spec_bytes = specs
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let real_bytes = out_samples
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;

        let (spec_buf, real_buf, scratch_opt) =
            workspace.acquire_io_and_scratch(spec_bytes, real_bytes, sb)?;
        let scratch = scratch_opt.expect("checked_scratch_bytes > 0 for batch > 0");

        S::upload_complex(specs, spec_buf);
        self.ifft_real_shared(spec_buf, real_buf, scratch, batch)?;
        S::download_real(real_buf, out_samples);

        Ok(())
    }

    fn fft_real_batch_with(
        &self,
        samples: &[S],
        spec_out: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if !samples.len().is_multiple_of(self.s_total) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.s_total,
                actual: samples.len(),
            }
            .into());
        }

        let batch = samples.len() / self.s_total;
        let expected_out = batch
            .checked_mul(self.num_tones)
            .ok_or(FftError::SizeOverflow)?;

        if spec_out.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: spec_out.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let real_bytes = samples
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes = spec_out
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;

        let (real_buf, spec_buf, scratch_opt) =
            workspace.acquire_io_and_scratch(real_bytes, spec_bytes, sb)?;
        let scratch = scratch_opt.expect("checked_scratch_bytes > 0 for batch > 0");

        S::upload_real(samples, real_buf);
        self.fft_real_shared(real_buf, spec_buf, scratch, batch)?;
        S::download_complex(spec_buf, spec_out);

        Ok(())
    }

    fn ifft_real_stream_into(
        &self,
        specs: &[&[Complex<S>]],
        outputs: &mut [&mut [S]],
    ) -> Result<(), MetalFftError> {
        if specs.len() != outputs.len() {
            return Err(FftError::LengthMismatch {
                expected: specs.len(),
                actual: outputs.len(),
            }
            .into());
        }

        if specs.is_empty() {
            return Ok(());
        }

        for (&spec, out) in specs.iter().zip(outputs.iter()) {
            if spec.len() != self.num_tones {
                return Err(FftError::LengthMismatch {
                    expected: self.num_tones,
                    actual: spec.len(),
                }
                .into());
            }

            if out.len() != self.s_total {
                return Err(FftError::LengthMismatch {
                    expected: self.s_total,
                    actual: out.len(),
                }
                .into());
            }
        }

        let spec_bytes = self
            .num_tones
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let real_bytes = self
            .s_total
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(1)?;

        let mut slot0 = TorusIfftSlot {
            spec_buf: self.ctx.alloc_shared_bytes(spec_bytes.max(1))?,
            real_buf: self.ctx.alloc_shared_bytes(real_bytes.max(1))?,
            scratch_buf: self.ctx.alloc_shared_bytes(scratch_bytes.max(1))?,
        };
        let mut slot1 = TorusIfftSlot {
            spec_buf: self.ctx.alloc_shared_bytes(spec_bytes.max(1))?,
            real_buf: self.ctx.alloc_shared_bytes(real_bytes.max(1))?,
            scratch_buf: self.ctx.alloc_shared_bytes(scratch_bytes.max(1))?,
        };

        double_buffer_metal_stream! {
            ctx = self.ctx,
            count = specs.len(),
            slot0 = slot0,
            slot1 = slot1,
            upload = |slot, idx| {
                S::upload_complex(specs[idx], &mut slot.spec_buf);
            },
            encode = |slot, _idx, graph| {
                self.encode_ifft_shared(
                    GraphBuffer::External(&slot.spec_buf),
                    GraphBuffer::External(&slot.real_buf),
                    GraphScratch::Buffer(GraphBuffer::External(&slot.scratch_buf)),
                    1,
                    graph,
                )?;
            },
            download = |slot, idx| {
                S::download_real(&slot.real_buf, outputs[idx]);
            },
        };

        Ok(())
    }

    fn fft_real_stream_into(
        &self,
        samples: &[&[S]],
        outputs: &mut [&mut [Complex<S>]],
    ) -> Result<(), MetalFftError> {
        if samples.len() != outputs.len() {
            return Err(FftError::LengthMismatch {
                expected: samples.len(),
                actual: outputs.len(),
            }
            .into());
        }

        if samples.is_empty() {
            return Ok(());
        }

        for (&samp, out) in samples.iter().zip(outputs.iter()) {
            if samp.len() != self.s_total {
                return Err(FftError::LengthMismatch {
                    expected: self.s_total,
                    actual: samp.len(),
                }
                .into());
            }

            if out.len() != self.num_tones {
                return Err(FftError::LengthMismatch {
                    expected: self.num_tones,
                    actual: out.len(),
                }
                .into());
            }
        }

        let real_bytes = self
            .s_total
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes = self
            .num_tones
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(1)?;

        let mut slot0 = TorusFftSlot {
            real_buf: self.ctx.alloc_shared_bytes(real_bytes.max(1))?,
            spec_buf: self.ctx.alloc_shared_bytes(spec_bytes.max(1))?,
            scratch_buf: self.ctx.alloc_shared_bytes(scratch_bytes.max(1))?,
        };
        let mut slot1 = TorusFftSlot {
            real_buf: self.ctx.alloc_shared_bytes(real_bytes.max(1))?,
            spec_buf: self.ctx.alloc_shared_bytes(spec_bytes.max(1))?,
            scratch_buf: self.ctx.alloc_shared_bytes(scratch_bytes.max(1))?,
        };

        double_buffer_metal_stream! {
            ctx = self.ctx,
            count = samples.len(),
            slot0 = slot0,
            slot1 = slot1,
            upload = |slot, idx| {
                S::upload_real(samples[idx], &mut slot.real_buf);
            },
            encode = |slot, _idx, graph| {
                self.encode_fft_shared(
                    GraphBuffer::External(&slot.real_buf),
                    GraphBuffer::External(&slot.spec_buf),
                    GraphScratch::Buffer(GraphBuffer::External(&slot.scratch_buf)),
                    1,
                    graph,
                )?;
            },
            download = |slot, idx| {
                S::download_complex(&slot.spec_buf, outputs[idx]);
            },
        };

        Ok(())
    }
}

/// Apple Silicon Metal GPU batched 1-tone and 2-tone real Harmonic Balance torus FFT plan.
///
/// Generic over [`MetalScalar`] (`f32` native FP32 or `f64` ~48-bit double-single).
/// Maps canonical nonnegative Fourier series coefficients `spec[0..num_tones]` to real torus
/// collocation samples `samples[0..num_samples]` (`ifft_real`) and back (`fft_real`) inside a
/// single `MTLCommandBuffer`.
///
/// ```rust
/// use furrier_core::Complex64;
/// use furrier_metal::{MetalContext, MetalTorusPlan};
///
/// if MetalContext::global().is_some() {
///     let plan = MetalTorusPlan::<f64>::one_tone(1.0e9, 5, 2).unwrap();
///     let mut spec = vec![Complex64::new(0.0, 0.0); plan.num_tones()];
///     spec[0] = Complex64::new(0.5, 0.0);
///     spec[1] = Complex64::new(1.0, -0.25);
///     let samples = plan.ifft_real(&spec).unwrap();
///     let back = plan.fft_real(&samples).unwrap();
///     assert!((back[1].re - 1.0).abs() < 1e-11);
///     assert!((back[1].im + 0.25).abs() < 1e-11);
/// }
/// ```
pub struct MetalTorusPlan<S: MetalScalar> {
    tones: Vec<(i32, i32)>,
    freqs_hz: Vec<f64>,
    omegas: Vec<f64>,
    s1: usize,
    s2: usize,
    core: TorusCore<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalTorusPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalTorusPlan")
            .field("scalar", &S::LABEL)
            .field("num_tones", &self.tones.len())
            .field("grid_shape", &(self.s1, self.s2))
            .finish()
    }
}

impl<S: MetalScalar> MetalTorusPlan<S> {
    /// Construct a 1-tone GPU Harmonic Balance torus plan for fundamental `f1_hz`, harmonic order
    /// `h1 >= 1`, and anti-aliasing factor `oversample >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `f1_hz` is non-finite or non-positive, `h1 == 0`,
    /// `oversample == 0`, `h1` exceeds `i32::MAX`, or grid size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if derived FFT dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if the Metal device, compute pipelines, or GPU buffers are
    /// unavailable or fail to initialize.
    pub fn one_tone(f1_hz: f64, h1: usize, oversample: usize) -> Result<Self, MetalFftError> {
        if !f1_hz.is_finite() || f1_hz <= 0.0 {
            return Err(FftError::InvalidParameter {
                message: "f1_hz must be positive and finite".into(),
            }
            .into());
        }

        if h1 == 0 {
            return Err(FftError::InvalidParameter {
                message: "h1 must be at least 1".into(),
            }
            .into());
        }

        if oversample == 0 {
            return Err(FftError::InvalidParameter {
                message: "oversample must be at least 1".into(),
            }
            .into());
        }

        let h1_i32 = i32::try_from(h1).map_err(|_| FftError::InvalidParameter {
            message: "h1 exceeds i32 range".into(),
        })?;

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_extra(kernels)?;

        let mut tones = Vec::with_capacity(1 + h1);
        let mut freqs_hz = Vec::with_capacity(1 + h1);
        let mut omegas = Vec::with_capacity(1 + h1);

        tones.push((0, 0));
        freqs_hz.push(0.0);
        omegas.push(0.0);

        for k1 in 1..=h1_i32 {
            let f = (k1 as f64) * f1_hz;
            tones.push((k1, 0));
            freqs_hz.push(f);
            omegas.push(core::f64::consts::TAU * f);
        }

        let s1 = compute_torus_dim(h1, oversample)?;
        let rfft1d = MetalRfftPlan::<S>::new(s1)?;
        let spec_buf_len = rfft1d.spectrum_len();

        let mut map_entries = Vec::with_capacity(tones.len());
        map_entries.push([MAP_DC0, 0, 0, 0]);

        for &(k1, _) in &tones[1..] {
            map_entries.push([MAP_DIRECT, to_u32(k1 as usize)?, 0, 0]);
        }

        let mapping_buf = alloc_mapping_table(ctx, &map_entries)?;
        let dense_scatter_buf = alloc_dense_scatter_table(ctx, spec_buf_len, &map_entries)?;
        let num_tones = tones.len();

        let core = TorusCore {
            icb_cache: PlanIcbCache::new(),
            ctx,
            kernels,
            num_tones,
            s_total: s1,
            inv_s_scale: S::scale_from_f64(1.0 / (s1 as f64)),
            spec_buf_len,
            mapping_buf,
            dense_scatter_buf,
            backend: TorusRfftBackend::Dim1(rfft1d),
            _scalar: PhantomData,
        };

        Ok(Self {
            tones,
            freqs_hz,
            omegas,
            s1,
            s2: 1,
            core,
        })
    }

    /// Construct a 2-tone GPU Harmonic Balance torus plan for fundamentals `f1_hz`, `f2_hz`,
    /// harmonic orders `h1 >= 1`, `h2 >= 1`, `truncation` (`Box` or `Diamond`), and anti-aliasing
    /// factor `oversample >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `f1_hz` or `f2_hz` is non-finite or non-positive,
    /// `h1 == 0`, `h2 == 0`, `oversample == 0`, `h1` or `h2` exceeds `i32::MAX`, or grid size
    /// calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if derived FFT dimensions or
    /// spectrum sizes exceed `u32::MAX`, or [`MetalFftError::Metal`] if the Metal device, compute
    /// pipelines, or GPU buffers are unavailable or fail to initialize.
    pub fn two_tone(
        f1_hz: f64,
        h1: usize,
        f2_hz: f64,
        h2: usize,
        truncation: MetalTorusTruncation,
        oversample: usize,
    ) -> Result<Self, MetalFftError> {
        if !f1_hz.is_finite() || f1_hz <= 0.0 {
            return Err(FftError::InvalidParameter {
                message: "f1_hz must be positive and finite".into(),
            }
            .into());
        }

        if !f2_hz.is_finite() || f2_hz <= 0.0 {
            return Err(FftError::InvalidParameter {
                message: "f2_hz must be positive and finite".into(),
            }
            .into());
        }

        if h1 == 0 || h2 == 0 {
            return Err(FftError::InvalidParameter {
                message: "h1 and h2 must be at least 1".into(),
            }
            .into());
        }

        if oversample == 0 {
            return Err(FftError::InvalidParameter {
                message: "oversample must be at least 1".into(),
            }
            .into());
        }

        let h1_i32 = i32::try_from(h1).map_err(|_| FftError::InvalidParameter {
            message: "h1 exceeds i32 range".into(),
        })?;
        let h2_i32 = i32::try_from(h2).map_err(|_| FftError::InvalidParameter {
            message: "h2 exceeds i32 range".into(),
        })?;

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_extra(kernels)?;

        let f_scale = f1_hz.max(f2_hz);
        let eps = 1e-12 * f_scale;
        let mut raw_tones: Vec<(f64, i32, i32)> = Vec::new();

        for k1 in -h1_i32..=h1_i32 {
            for k2 in -h2_i32..=h2_i32 {
                if k1 == 0 && k2 == 0 {
                    continue;
                }

                if truncation == MetalTorusTruncation::Diamond
                    && (i64::from(k1.abs()) * i64::from(h2_i32)
                        + i64::from(k2.abs()) * i64::from(h1_i32))
                        > i64::from(h1_i32) * i64::from(h2_i32)
                {
                    continue;
                }

                let f = (k1 as f64) * f1_hz + (k2 as f64) * f2_hz;
                let keep = if f > eps {
                    true
                } else if f < -eps {
                    false
                } else {
                    k1 > 0 || (k1 == 0 && k2 > 0)
                };

                if keep {
                    raw_tones.push((f.max(0.0), k1, k2));
                }
            }
        }

        raw_tones.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

        let mut tones = Vec::with_capacity(1 + raw_tones.len());
        let mut freqs_hz = Vec::with_capacity(1 + raw_tones.len());
        let mut omegas = Vec::with_capacity(1 + raw_tones.len());

        tones.push((0, 0));
        freqs_hz.push(0.0);
        omegas.push(0.0);

        for (f, k1, k2) in raw_tones {
            tones.push((k1, k2));
            freqs_hz.push(f);
            omegas.push(core::f64::consts::TAU * f);
        }

        let s1 = compute_torus_dim(h1, oversample)?;
        let s2 = compute_torus_dim(h2, oversample)?;
        let s_total = s1.checked_mul(s2).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(s_total)?;

        let rfft2d = MetalRfftPlan2D::<S>::new(s1, s2)?;
        let (sr, sc) = rfft2d.spectrum_shape();
        let spec_buf_len = sr * sc;
        let _ = to_u32(spec_buf_len)?;

        let mut map_entries = Vec::with_capacity(tones.len());
        map_entries.push([MAP_DC0, 0, 0, 0]);

        for &(k1, k2) in &tones[1..] {
            let m1 = k1.rem_euclid(s1 as i32) as usize;
            let c1 = (-k1).rem_euclid(s1 as i32) as usize;

            if k2 == 0 {
                map_entries.push([MAP_DC_COL, to_u32(m1 * sc)?, to_u32(c1 * sc)?, 0]);
            } else if k2 > 0 {
                map_entries.push([MAP_DIRECT, to_u32(m1 * sc + (k2 as usize))?, 0, 0]);
            } else {
                map_entries.push([MAP_CONJUGATED, to_u32(c1 * sc + ((-k2) as usize))?, 0, 0]);
            }
        }

        let mapping_buf = alloc_mapping_table(ctx, &map_entries)?;
        let dense_scatter_buf = alloc_dense_scatter_table(ctx, spec_buf_len, &map_entries)?;
        let num_tones = tones.len();

        let core = TorusCore {
            icb_cache: PlanIcbCache::new(),
            ctx,
            kernels,
            num_tones,
            s_total,
            inv_s_scale: S::scale_from_f64(1.0 / (s_total as f64)),
            spec_buf_len,
            mapping_buf,
            dense_scatter_buf,
            backend: TorusRfftBackend::Dim2(rfft2d),
            _scalar: PhantomData,
        };

        Ok(Self {
            tones,
            freqs_hz,
            omegas,
            s1,
            s2,
            core,
        })
    }

    /// Canonical nonnegative tone index pairs `(k1, k2)`, with `tones()[0] == (0, 0)`.
    #[must_use]
    #[inline]
    pub fn tones(&self) -> &[(i32, i32)] {
        &self.tones
    }

    /// Physical frequencies `k1 * f1 + k2 * f2 >= 0` in Hz.
    #[must_use]
    #[inline]
    pub fn freqs_hz(&self) -> &[f64] {
        &self.freqs_hz
    }

    /// Angular frequencies `2 * pi * (k1 * f1 + k2 * f2)` in rad/s.
    #[must_use]
    #[inline]
    pub fn omegas(&self) -> &[f64] {
        &self.omegas
    }

    /// Number of canonical tones including DC.
    #[must_use]
    #[inline]
    pub fn num_tones(&self) -> usize {
        self.tones.len()
    }

    /// Time/torus collocation grid dimensions `(s1, s2)` (`s2 == 1` for 1-tone plans).
    #[must_use]
    #[inline]
    pub fn grid_shape(&self) -> (usize, usize) {
        (self.s1, self.s2)
    }

    /// Total time/torus sample count `s1 * s2`.
    #[must_use]
    #[inline]
    pub fn num_samples(&self) -> usize {
        self.core.s_total
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.core.ctx
    }

    /// Returns `true` when this torus plan replays via a hardware Metal Indirect Command Buffer.
    #[must_use]
    #[inline]
    pub fn uses_indirect_command_buffer(&self) -> bool {
        self.core.uses_indirect_command_buffer()
    }

    /// Required scratch buffer size in bytes for [`Self::ifft_real_shared`],
    /// [`Self::fft_real_shared`], [`Self::encode_ifft_shared`], and [`Self::encode_fft_shared`].
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Record batched real torus synthesis (`spec -> real_out`) into `graph`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers are too small, `scratch` aliases `spec` or
    /// `real_out`, a buffer belongs to a different graph, or required scratch is missing.
    pub fn encode_ifft_shared<'b>(
        &'b self,
        spec: impl Into<GraphBuffer<'b>>,
        real_out: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.core
            .encode_ifft_shared(spec.into(), real_out.into(), scratch.into(), batch, graph)
    }

    /// Record batched real torus analysis (`samples_work -> spec_out`) into `graph`.
    ///
    /// `samples_work` may be overwritten in place as working storage during the forward real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers are too small, `scratch` aliases `samples_work` or
    /// `spec_out`, a buffer belongs to a different graph, or required scratch is missing.
    pub fn encode_fft_shared<'b>(
        &'b self,
        samples_work: impl Into<GraphBuffer<'b>>,
        spec_out: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.core.encode_fft_shared(
            samples_work.into(),
            spec_out.into(),
            scratch.into(),
            batch,
            graph,
        )
    }

    /// Pre-encode batched real torus synthesis (`spec -> real_out`) into a lifetime-checked
    /// [`PreparedMetalGraph`] backed by a hardware `MTLIndirectCommandBuffer` for `< 5 µs`
    /// zero-allocation repeated replay.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal ICB encoding fails.
    pub fn prepare_ifft_real_shared<'b>(
        &'b self,
        spec: &'b SharedMetalBuffer,
        real_out: &'b SharedMetalBuffer,
        scratch: &'b SharedMetalBuffer,
        batch: usize,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        self.core
            .prepare_ifft_real_shared(spec, real_out, scratch, batch)
    }

    /// Pre-encode batched real torus analysis (`samples_work -> spec_out`) into a lifetime-checked
    /// [`PreparedMetalGraph`] backed by a hardware `MTLIndirectCommandBuffer` for `< 5 µs`
    /// zero-allocation repeated replay.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal ICB encoding fails.
    pub fn prepare_fft_real_shared<'b>(
        &'b self,
        samples_work: &'b SharedMetalBuffer,
        spec_out: &'b SharedMetalBuffer,
        scratch: &'b SharedMetalBuffer,
        batch: usize,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        self.core
            .prepare_fft_real_shared(samples_work, spec_out, scratch, batch)
    }

    /// Execute batched real torus synthesis directly on Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal command-buffer execution fails.
    pub fn ifft_real_shared(
        &self,
        spec: &SharedMetalBuffer,
        real_out: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        self.core.ifft_real_shared(spec, real_out, scratch, batch)
    }

    /// Execute batched real torus analysis directly on Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// `samples_work` may be overwritten in place as working storage during the forward real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal command-buffer execution fails.
    pub fn fft_real_shared(
        &self,
        samples_work: &mut SharedMetalBuffer,
        spec_out: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        self.core
            .fft_real_shared(samples_work, spec_out, scratch, batch)
    }

    /// Execute batched real torus synthesis reusing pooled Unified-Memory buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `specs.len()` is not a multiple of `self.num_tones()`,
    /// `out_samples.len()` does not match `batch * self.num_samples()`, or size calculations
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn ifft_real_batch_with(
        &self,
        specs: &[Complex<S>],
        out_samples: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.core
            .ifft_real_batch_with(specs, out_samples, workspace)
    }

    /// Execute batched real torus analysis reusing pooled Unified-Memory buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `samples.len()` is not a multiple of
    /// `self.num_samples()`, `spec_out.len()` does not match `batch * self.num_tones()`, or size
    /// calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed
    /// `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn fft_real_batch_with(
        &self,
        samples: &[S],
        spec_out: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.core.fft_real_batch_with(samples, spec_out, workspace)
    }

    /// Execute batched real torus synthesis (`specs.len() == batch * num_tones`,
    /// `out_samples.len() == batch * num_samples`).
    ///
    /// Replays a plan-cached hardware `MTLIndirectCommandBuffer` backed by heap-pinned Unified
    /// Memory staging buffers for zero steady-state GPU or host heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `specs` or `out_samples` lengths are mismatched or
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn ifft_real_batch(
        &self,
        specs: &[Complex<S>],
        out_samples: &mut [S],
    ) -> Result<(), MetalFftError> {
        self.core.ifft_real_batch(specs, out_samples)
    }

    /// Execute batched real torus analysis (`samples.len() == batch * num_samples`,
    /// `spec_out.len() == batch * num_tones`).
    ///
    /// Replays a plan-cached hardware `MTLIndirectCommandBuffer` backed by heap-pinned Unified
    /// Memory staging buffers for zero steady-state GPU or host heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `samples` or `spec_out` lengths are mismatched or
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn fft_real_batch(
        &self,
        samples: &[S],
        spec_out: &mut [Complex<S>],
    ) -> Result<(), MetalFftError> {
        self.core.fft_real_batch(samples, spec_out)
    }

    /// Convenience single real torus synthesis (`spec -> real samples`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `spec.len() != self.num_tones()` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn ifft_real(&self, spec: &[Complex<S>]) -> Result<Vec<S>, MetalFftError> {
        if spec.len() != self.num_tones() {
            return Err(FftError::LengthMismatch {
                expected: self.num_tones(),
                actual: spec.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; self.num_samples()];
        self.ifft_real_batch(spec, &mut out)?;
        Ok(out)
    }

    /// Convenience single real torus analysis (`real samples -> canonical tones`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `samples.len() != self.num_samples()` or on size
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed
    /// `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn fft_real(&self, samples: &[S]) -> Result<Vec<Complex<S>>, MetalFftError> {
        if samples.len() != self.num_samples() {
            return Err(FftError::LengthMismatch {
                expected: self.num_samples(),
                actual: samples.len(),
            }
            .into());
        }

        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.num_tones()];
        self.fft_real_batch(samples, &mut out)?;
        Ok(out)
    }

    /// Stream multiple real torus syntheses into caller-owned slices with double-buffered
    /// asynchronous [`cauldrun_metal::MetalFlight`] CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if slice counts or lengths mismatch, or
    /// [`MetalFftError::Metal`] if GPU allocation or asynchronous execution fails.
    pub fn ifft_real_stream_into(
        &self,
        specs: &[&[Complex<S>]],
        outputs: &mut [&mut [S]],
    ) -> Result<(), MetalFftError> {
        self.core.ifft_real_stream_into(specs, outputs)
    }

    /// Stream multiple real torus syntheses with double-buffered asynchronous
    /// [`cauldrun_metal::MetalFlight`] CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// See [`Self::ifft_real_stream_into`].
    pub fn ifft_real_stream(&self, specs: &[&[Complex<S>]]) -> Result<Vec<Vec<S>>, MetalFftError> {
        let mut outs = vec![vec![S::ZERO; self.num_samples()]; specs.len()];
        let mut slices: Vec<&mut [S]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
        self.ifft_real_stream_into(specs, &mut slices)?;
        Ok(outs)
    }

    /// Stream multiple real torus analyses into caller-owned slices with double-buffered
    /// asynchronous [`cauldrun_metal::MetalFlight`] CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if slice counts or lengths mismatch, or
    /// [`MetalFftError::Metal`] if GPU allocation or asynchronous execution fails.
    pub fn fft_real_stream_into(
        &self,
        samples: &[&[S]],
        outputs: &mut [&mut [Complex<S>]],
    ) -> Result<(), MetalFftError> {
        self.core.fft_real_stream_into(samples, outputs)
    }

    /// Stream multiple real torus analyses with double-buffered asynchronous
    /// [`cauldrun_metal::MetalFlight`] CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// See [`Self::fft_real_stream_into`].
    pub fn fft_real_stream(&self, samples: &[&[S]]) -> Result<Vec<Vec<Complex<S>>>, MetalFftError> {
        let mut outs = vec![vec![Complex::new(S::ZERO, S::ZERO); self.num_tones()]; samples.len()];
        let mut slices: Vec<&mut [Complex<S>]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
        self.fft_real_stream_into(samples, &mut slices)?;
        Ok(outs)
    }
}

/// Recursively enumerate canonical N-D harmonic index vectors under `Box` or `Diamond` truncation.
#[allow(clippy::too_many_arguments)]
fn enumerate_nd_tones(
    dim: usize,
    freqs_hz: &[f64],
    harmonics: &[i32],
    truncation: MetalTorusTruncation,
    eps: f64,
    diamond_acc: f64,
    current: &mut Vec<i32>,
    out: &mut Vec<(f64, Vec<i32>)>,
) {
    let d_total = freqs_hz.len();
    if dim == d_total {
        if current.iter().all(|&k| k == 0) {
            return;
        }

        let f: f64 = current
            .iter()
            .zip(freqs_hz.iter())
            .map(|(&k, &f_i)| (k as f64) * f_i)
            .sum();

        let keep = if f > eps {
            true
        } else if f < -eps {
            false
        } else {
            current.iter().find(|&&k| k != 0).is_some_and(|&k| k > 0)
        };

        if keep {
            out.push((f.max(0.0), current.clone()));
        }

        return;
    }

    let h = harmonics[dim];
    let inv_h = 1.0 / (h as f64);

    for k in -h..=h {
        let next_acc = diamond_acc + (k.abs() as f64) * inv_h;
        if truncation == MetalTorusTruncation::Diamond && next_acc > 1.0 + 1e-12 {
            continue;
        }

        current.push(k);
        enumerate_nd_tones(
            dim + 1,
            freqs_hz,
            harmonics,
            truncation,
            eps,
            next_acc,
            current,
            out,
        );
        current.pop();
    }
}

/// Apple Silicon Metal GPU batched multi-tone (`1 <= D <= 3`) real Harmonic Balance torus FFT plan.
///
/// Backed by [`MetalRfftPlan`] (`D = 1`), [`MetalRfftPlan2D`] (`D = 2`), or [`MetalRfftPlan3D`]
/// (`D = 3`, e.g., LO + two RF tones for nonlinear RF mixers), running scatter/gather and
/// multidimensional real FFTs inside a single `MTLCommandBuffer`.
///
/// ```rust
/// use furrier_core::Complex64;
/// use furrier_metal::{MetalContext, MetalTorusPlanNd, MetalTorusTruncation};
///
/// if MetalContext::global().is_some() {
///     let plan = MetalTorusPlanNd::<f64>::new(
///         &[1.0e9, 1.1e9, 1.11e9],
///         &[2, 1, 1],
///         MetalTorusTruncation::Diamond,
///         2,
///     )
///     .unwrap();
///     let mut spec = vec![Complex64::new(0.0, 0.0); plan.num_tones()];
///     spec[0] = Complex64::new(0.25, 0.0);
///     spec[1] = Complex64::new(0.5, 0.25);
///     let samples = plan.ifft_real(&spec).unwrap();
///     let back = plan.fft_real(&samples).unwrap();
///     assert!((back[1].re - 0.5).abs() < 1e-11);
/// }
/// ```
pub struct MetalTorusPlanNd<S: MetalScalar> {
    num_dims: usize,
    tones_flat: Vec<i32>,
    freqs_hz: Vec<f64>,
    omegas: Vec<f64>,
    grid_shape: Vec<usize>,
    core: TorusCore<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalTorusPlanNd<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalTorusPlanNd")
            .field("scalar", &S::LABEL)
            .field("num_dims", &self.num_dims)
            .field("num_tones", &self.freqs_hz.len())
            .field("grid_shape", &self.grid_shape)
            .finish()
    }
}

impl<S: MetalScalar> MetalTorusPlanNd<S> {
    /// Construct a GPU multi-tone Harmonic Balance torus plan for `1 <= freqs_hz.len() <= 3`
    /// fundamental frequencies, per-tone harmonic orders `harmonics`, `truncation` (`Box` or
    /// `Diamond`), and anti-aliasing factor `oversample >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::UnsupportedTransform`] when `freqs_hz.len() > 3`, or
    /// [`FftError::InvalidParameter`] / [`FftError::LengthMismatch`] on invalid configuration.
    pub fn new(
        freqs_hz: &[f64],
        harmonics: &[usize],
        truncation: MetalTorusTruncation,
        oversample: usize,
    ) -> Result<Self, MetalFftError> {
        let num_dims = freqs_hz.len();
        if num_dims == 0 {
            return Err(FftError::InvalidParameter {
                message: "MetalTorusPlanNd requires at least 1 fundamental frequency".into(),
            }
            .into());
        }

        if harmonics.len() != num_dims {
            return Err(FftError::LengthMismatch {
                expected: num_dims,
                actual: harmonics.len(),
            }
            .into());
        }

        if num_dims > 3 {
            return Err(MetalFftError::UnsupportedTransform {
                message: format!(
                    "MetalTorusPlanNd supports 1 to 3 fundamental tones on GPU (got {num_dims})"
                ),
            });
        }

        if oversample == 0 {
            return Err(FftError::InvalidParameter {
                message: "oversample must be at least 1".into(),
            }
            .into());
        }

        let mut harms_i32 = Vec::with_capacity(num_dims);
        let mut f_scale = 0.0_f64;

        for (&f_hz, &h) in freqs_hz.iter().zip(harmonics.iter()) {
            if !f_hz.is_finite() || f_hz <= 0.0 {
                return Err(FftError::InvalidParameter {
                    message: "all torus fundamental frequencies must be positive and finite".into(),
                }
                .into());
            }

            if h == 0 {
                return Err(FftError::InvalidParameter {
                    message: "all torus harmonic orders must be at least 1".into(),
                }
                .into());
            }

            let hi = i32::try_from(h).map_err(|_| FftError::InvalidParameter {
                message: "harmonic order exceeds i32 range".into(),
            })?;

            harms_i32.push(hi);
            f_scale = f_scale.max(f_hz);
        }

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_extra(kernels)?;

        let mut raw_tones = Vec::new();
        let mut scratch_k = Vec::with_capacity(num_dims);
        enumerate_nd_tones(
            0,
            freqs_hz,
            &harms_i32,
            truncation,
            1e-12 * f_scale,
            0.0,
            &mut scratch_k,
            &mut raw_tones,
        );

        raw_tones.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let num_tones = 1 + raw_tones.len();
        let mut tones_flat = Vec::with_capacity(num_tones * num_dims);
        let mut out_freqs_hz = Vec::with_capacity(num_tones);
        let mut omegas = Vec::with_capacity(num_tones);

        tones_flat.resize(num_dims, 0);
        out_freqs_hz.push(0.0);
        omegas.push(0.0);

        for (f, kvec) in &raw_tones {
            tones_flat.extend_from_slice(kvec);
            out_freqs_hz.push(*f);
            omegas.push(core::f64::consts::TAU * *f);
        }

        let mut grid_shape = Vec::with_capacity(num_dims);
        let mut s_total = 1usize;

        for &h in harmonics {
            let s = compute_torus_dim(h, oversample)?;
            s_total = s_total.checked_mul(s).ok_or(FftError::SizeOverflow)?;
            grid_shape.push(s);
        }

        let _ = to_u32(s_total)?;

        let (backend, sc, spec_buf_len) = match num_dims {
            1 => {
                let p = MetalRfftPlan::<S>::new(grid_shape[0])?;
                let sc = p.spectrum_len();
                (TorusRfftBackend::Dim1(p), sc, sc)
            }
            2 => {
                let p = MetalRfftPlan2D::<S>::new(grid_shape[0], grid_shape[1])?;
                let (sr, sc) = p.spectrum_shape();
                (TorusRfftBackend::Dim2(p), sc, sr * sc)
            }
            3 => {
                let p = MetalRfftPlan3D::<S>::new(grid_shape[0], grid_shape[1], grid_shape[2])?;
                let (sd0, sd1, sc) = p.spectrum_shape();
                (TorusRfftBackend::Dim3(p), sc, sd0 * sd1 * sc)
            }
            _ => unreachable!("num_dims validated in 1..=3"),
        };

        let _ = to_u32(spec_buf_len)?;

        let mut map_entries = Vec::with_capacity(num_tones);
        map_entries.push([MAP_DC0, 0, 0, 0]);

        for t in 1..num_tones {
            let kvec = &tones_flat[t * num_dims..(t + 1) * num_dims];
            let mut pos_row = 0usize;
            let mut conj_row = 0usize;

            for d in 0..(num_dims - 1) {
                let sd = grid_shape[d];
                let md = kvec[d].rem_euclid(sd as i32) as usize;
                let cd = (-kvec[d]).rem_euclid(sd as i32) as usize;
                pos_row = pos_row * sd + md;
                conj_row = conj_row * sd + cd;
            }

            let k_last = kvec[num_dims - 1];
            if k_last == 0 {
                map_entries.push([MAP_DC_COL, to_u32(pos_row * sc)?, to_u32(conj_row * sc)?, 0]);
            } else if k_last > 0 {
                map_entries.push([MAP_DIRECT, to_u32(pos_row * sc + (k_last as usize))?, 0, 0]);
            } else {
                map_entries.push([
                    MAP_CONJUGATED,
                    to_u32(conj_row * sc + ((-k_last) as usize))?,
                    0,
                    0,
                ]);
            }
        }

        let mapping_buf = alloc_mapping_table(ctx, &map_entries)?;
        let dense_scatter_buf = alloc_dense_scatter_table(ctx, spec_buf_len, &map_entries)?;

        let core = TorusCore {
            icb_cache: PlanIcbCache::new(),
            ctx,
            kernels,
            num_tones,
            s_total,
            inv_s_scale: S::scale_from_f64(1.0 / (s_total as f64)),
            spec_buf_len,
            mapping_buf,
            dense_scatter_buf,
            backend,
            _scalar: PhantomData,
        };

        Ok(Self {
            num_dims,
            tones_flat,
            freqs_hz: out_freqs_hz,
            omegas,
            grid_shape,
            core,
        })
    }

    /// Number of fundamental tones (dimensions `D`).
    #[must_use]
    #[inline]
    pub fn num_dims(&self) -> usize {
        self.num_dims
    }

    /// Number of canonical nonnegative tones including DC.
    #[must_use]
    #[inline]
    pub fn num_tones(&self) -> usize {
        self.freqs_hz.len()
    }

    /// Borrow the integer harmonic index vector `[k_0, ..., k_{D-1}]` for tone `index`.
    #[must_use]
    #[inline]
    pub fn tone_indices(&self, index: usize) -> &[i32] {
        &self.tones_flat[index * self.num_dims..(index + 1) * self.num_dims]
    }

    /// Physical frequencies `sum_d k_d * f_d >= 0` in Hz.
    #[must_use]
    #[inline]
    pub fn freqs_hz(&self) -> &[f64] {
        &self.freqs_hz
    }

    /// Angular frequencies `2 * pi * freqs_hz` in rad/s.
    #[must_use]
    #[inline]
    pub fn omegas(&self) -> &[f64] {
        &self.omegas
    }

    /// Time/torus collocation grid dimensions `[s_0, ..., s_{D-1}]`.
    #[must_use]
    #[inline]
    pub fn grid_shape(&self) -> &[usize] {
        &self.grid_shape
    }

    /// Total time/torus sample count `prod(grid_shape)`.
    #[must_use]
    #[inline]
    pub fn num_samples(&self) -> usize {
        self.core.s_total
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.core.ctx
    }

    /// Returns `true` when this torus plan replays via a hardware Metal Indirect Command Buffer.
    #[must_use]
    #[inline]
    pub fn uses_indirect_command_buffer(&self) -> bool {
        self.core.uses_indirect_command_buffer()
    }

    /// Required scratch buffer size in bytes for [`Self::ifft_real_shared`],
    /// [`Self::fft_real_shared`], [`Self::encode_ifft_shared`], and [`Self::encode_fft_shared`].
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Record batched real N-D torus synthesis (`spec -> real_out`) into `graph`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers are too small, `scratch` aliases `spec` or
    /// `real_out`, a buffer belongs to a different graph, or required scratch is missing.
    pub fn encode_ifft_shared<'b>(
        &'b self,
        spec: impl Into<GraphBuffer<'b>>,
        real_out: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.core
            .encode_ifft_shared(spec.into(), real_out.into(), scratch.into(), batch, graph)
    }

    /// Record batched real N-D torus analysis (`samples_work -> spec_out`) into `graph`.
    ///
    /// `samples_work` may be overwritten in place as working storage during the forward real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers are too small, `scratch` aliases `samples_work` or
    /// `spec_out`, a buffer belongs to a different graph, or required scratch is missing.
    pub fn encode_fft_shared<'b>(
        &'b self,
        samples_work: impl Into<GraphBuffer<'b>>,
        spec_out: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.core.encode_fft_shared(
            samples_work.into(),
            spec_out.into(),
            scratch.into(),
            batch,
            graph,
        )
    }

    /// Pre-encode batched real N-D torus synthesis (`spec -> real_out`) into a lifetime-checked
    /// [`PreparedMetalGraph`] backed by a hardware `MTLIndirectCommandBuffer` for `< 5 µs`
    /// zero-allocation repeated replay.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal ICB encoding fails.
    pub fn prepare_ifft_real_shared<'b>(
        &'b self,
        spec: &'b SharedMetalBuffer,
        real_out: &'b SharedMetalBuffer,
        scratch: &'b SharedMetalBuffer,
        batch: usize,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        self.core
            .prepare_ifft_real_shared(spec, real_out, scratch, batch)
    }

    /// Pre-encode batched real N-D torus analysis (`samples_work -> spec_out`) into a
    /// lifetime-checked [`PreparedMetalGraph`] backed by a hardware `MTLIndirectCommandBuffer`
    /// for `< 5 µs` zero-allocation repeated replay.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal ICB encoding fails.
    pub fn prepare_fft_real_shared<'b>(
        &'b self,
        samples_work: &'b SharedMetalBuffer,
        spec_out: &'b SharedMetalBuffer,
        scratch: &'b SharedMetalBuffer,
        batch: usize,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        self.core
            .prepare_fft_real_shared(samples_work, spec_out, scratch, batch)
    }

    /// Execute batched real N-D torus synthesis directly on Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal command-buffer execution fails.
    pub fn ifft_real_shared(
        &self,
        spec: &SharedMetalBuffer,
        real_out: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        self.core.ifft_real_shared(spec, real_out, scratch, batch)
    }

    /// Execute batched real N-D torus analysis directly on Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// `samples_work` may be overwritten in place as working storage during the forward real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal command-buffer execution fails.
    pub fn fft_real_shared(
        &self,
        samples_work: &mut SharedMetalBuffer,
        spec_out: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        self.core
            .fft_real_shared(samples_work, spec_out, scratch, batch)
    }

    /// Execute batched real N-D torus synthesis reusing pooled Unified-Memory buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `specs.len()` is not a multiple of `self.num_tones()`,
    /// `out_samples.len()` does not match `batch * self.num_samples()`, or size calculations
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn ifft_real_batch_with(
        &self,
        specs: &[Complex<S>],
        out_samples: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.core
            .ifft_real_batch_with(specs, out_samples, workspace)
    }

    /// Execute batched real N-D torus analysis reusing pooled Unified-Memory buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `samples.len()` is not a multiple of
    /// `self.num_samples()`, `spec_out.len()` does not match `batch * self.num_tones()`, or size
    /// calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed
    /// `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn fft_real_batch_with(
        &self,
        samples: &[S],
        spec_out: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.core.fft_real_batch_with(samples, spec_out, workspace)
    }

    /// Execute batched real N-D torus synthesis (`specs.len() == batch * num_tones`,
    /// `out_samples.len() == batch * num_samples`).
    ///
    /// Replays a plan-cached hardware `MTLIndirectCommandBuffer` backed by heap-pinned Unified
    /// Memory staging buffers for zero steady-state GPU or host heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `specs` or `out_samples` lengths are mismatched or
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn ifft_real_batch(
        &self,
        specs: &[Complex<S>],
        out_samples: &mut [S],
    ) -> Result<(), MetalFftError> {
        self.core.ifft_real_batch(specs, out_samples)
    }

    /// Execute batched real N-D torus analysis (`samples.len() == batch * num_samples`,
    /// `spec_out.len() == batch * num_tones`).
    ///
    /// Replays a plan-cached hardware `MTLIndirectCommandBuffer` backed by heap-pinned Unified
    /// Memory staging buffers for zero steady-state GPU or host heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `samples` or `spec_out` lengths are mismatched or
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn fft_real_batch(
        &self,
        samples: &[S],
        spec_out: &mut [Complex<S>],
    ) -> Result<(), MetalFftError> {
        self.core.fft_real_batch(samples, spec_out)
    }

    /// Convenience single real N-D torus synthesis (`spec -> real samples`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `spec.len() != self.num_tones()` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn ifft_real(&self, spec: &[Complex<S>]) -> Result<Vec<S>, MetalFftError> {
        if spec.len() != self.num_tones() {
            return Err(FftError::LengthMismatch {
                expected: self.num_tones(),
                actual: spec.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; self.num_samples()];
        self.ifft_real_batch(spec, &mut out)?;
        Ok(out)
    }

    /// Convenience single real N-D torus analysis (`real samples -> canonical tones`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `samples.len() != self.num_samples()` or on size
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed
    /// `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn fft_real(&self, samples: &[S]) -> Result<Vec<Complex<S>>, MetalFftError> {
        if samples.len() != self.num_samples() {
            return Err(FftError::LengthMismatch {
                expected: self.num_samples(),
                actual: samples.len(),
            }
            .into());
        }

        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.num_tones()];
        self.fft_real_batch(samples, &mut out)?;
        Ok(out)
    }

    /// Stream multiple real N-D torus syntheses into caller-owned slices with double-buffered
    /// asynchronous [`cauldrun_metal::MetalFlight`] CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if slice counts or lengths mismatch, or
    /// [`MetalFftError::Metal`] if GPU allocation or asynchronous execution fails.
    pub fn ifft_real_stream_into(
        &self,
        specs: &[&[Complex<S>]],
        outputs: &mut [&mut [S]],
    ) -> Result<(), MetalFftError> {
        self.core.ifft_real_stream_into(specs, outputs)
    }

    /// Stream multiple real N-D torus syntheses with double-buffered asynchronous
    /// [`cauldrun_metal::MetalFlight`] CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// See [`Self::ifft_real_stream_into`].
    pub fn ifft_real_stream(&self, specs: &[&[Complex<S>]]) -> Result<Vec<Vec<S>>, MetalFftError> {
        let mut outs = vec![vec![S::ZERO; self.num_samples()]; specs.len()];
        let mut slices: Vec<&mut [S]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
        self.ifft_real_stream_into(specs, &mut slices)?;
        Ok(outs)
    }

    /// Stream multiple real N-D torus analyses into caller-owned slices with double-buffered
    /// asynchronous [`cauldrun_metal::MetalFlight`] CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if slice counts or lengths mismatch, or
    /// [`MetalFftError::Metal`] if GPU allocation or asynchronous execution fails.
    pub fn fft_real_stream_into(
        &self,
        samples: &[&[S]],
        outputs: &mut [&mut [Complex<S>]],
    ) -> Result<(), MetalFftError> {
        self.core.fft_real_stream_into(samples, outputs)
    }

    /// Stream multiple real N-D torus analyses with double-buffered asynchronous
    /// [`cauldrun_metal::MetalFlight`] CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// See [`Self::fft_real_stream_into`].
    pub fn fft_real_stream(&self, samples: &[&[S]]) -> Result<Vec<Vec<Complex<S>>>, MetalFftError> {
        let mut outs = vec![vec![Complex::new(S::ZERO, S::ZERO); self.num_tones()]; samples.len()];
        let mut slices: Vec<&mut [Complex<S>]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
        self.fft_real_stream_into(samples, &mut slices)?;
        Ok(outs)
    }
}
