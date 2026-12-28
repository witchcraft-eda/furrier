//! Harmonic-index truncation rules, torus grid sizing, dense scatter/mapping tables, and
//! dimension-polymorphic real FFT backend dispatch.

use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use furrier_core::{FftError, next_fast_len};

use crate::MetalFftError;
use crate::graph::GraphBuffer;
use crate::plan1d::{PassRecorder, to_u32};
use crate::plan2d::MetalRfftPlan2D;
use crate::plan3d::MetalRfftPlan3D;
use crate::rfft::MetalRfftPlan;
use crate::scalar::MetalScalar;

pub(super) const MAP_DIRECT: u32 = 0;
pub(super) const MAP_CONJUGATED: u32 = 1;
pub(super) const MAP_DC_COL: u32 = 2;
pub(super) const MAP_DC0: u32 = 3;

const DENSE_ZERO: u32 = 0;
const DENSE_DIRECT: u32 = 1;
const DENSE_CONJ: u32 = 2;
const DENSE_DC0: u32 = 3;

/// Build a dense reverse scatter table (`[mode, tone_idx]` per half-spectrum slot `0..spec_buf_len`)
/// fusing zero-fill and tone scatter into one coalesced GPU pass.
pub(super) fn alloc_dense_scatter_table(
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

pub(super) fn alloc_mapping_table(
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

pub(super) fn compute_torus_dim(h: usize, oversample: usize) -> Result<usize, MetalFftError> {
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

pub(super) enum TorusRfftBackend<S: MetalScalar> {
    Dim1(MetalRfftPlan<S>),
    Dim2(MetalRfftPlan2D<S>),
    Dim3(MetalRfftPlan3D<S>),
}

impl<S: MetalScalar> TorusRfftBackend<S> {
    pub(super) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        match self {
            Self::Dim1(p) => p.checked_scratch_bytes(batch),
            Self::Dim2(p) => p.checked_scratch_bytes(batch),
            Self::Dim3(p) => p.checked_scratch_bytes(batch),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_forward_at<'b>(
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
    pub(super) fn encode_inverse_at<'b>(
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
