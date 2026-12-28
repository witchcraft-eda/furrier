//! GPU kernel pass encoding across all [`HipFftPlan`] execution strategies.

use cauldrun_hip::{Dim3, HipBuffer, HipError, HipFlight};
use furrier_core::FftError;

use crate::HipFftError;
use crate::graph::DispatchTarget;
use crate::kernels::{
    BluesteinParams, FourStepPassParams, FourStepTwiddleParams, LdsMixedParams,
    MAX_LDS_MIXED_STAGES, ScaleCopyParams, StockhamParams, ThreeStepP1Params, ThreeStepP2Params,
    Wave32FftParams,
};
use crate::scalar::HipScalar;

use super::helpers::{
    SUB_BUFFER_ALIGN, checked_align_up, encode_transpose_target, is_unit_scale, to_u32,
};
use super::{FourStepWave32Data, GpuRadix, HipFftPlan, PlanKind, ThreeStepData};

impl<S: HipScalar> HipFftPlan<S> {
    /// Enqueue all GPU passes onto `target` (either a live [`HipFlight`] or fallback recorder).
    ///
    /// # Safety
    /// Caller must ensure `data_buf` and `scratch_buf` have sufficient capacity, do not overlap
    /// unlawfully, and remain alive until execution completes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_passes_target(
        &self,
        target: &mut DispatchTarget<'_>,
        data_buf: &HipBuffer,
        data_offset: usize,
        scratch_buf: Option<&HipBuffer>,
        scratch_offset: usize,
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
        let total = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        let total_u32 = to_u32(total)?;
        let (scale_hi, scale_lo, scale_f64) = S::scale_components(scale);
        let need_scale = !is_unit_scale(scale);
        let cbytes = self.prec.complex_bytes();

        match &self.kind {
            PlanKind::Trivial => {
                if need_scale {
                    let params = ScaleCopyParams {
                        count: total_u32,
                        _pad0: 0,
                        scale_hi,
                        scale_lo,
                        scale_f64,
                    };
                    // SAFETY: Caller guarantees buffer bounds and lifetimes.
                    unsafe {
                        target.launch_1d(
                            &self.kernels.scale_copy,
                            &[(data_buf, data_offset), (data_buf, data_offset)],
                            &params,
                            total,
                        )?;
                    }
                }
                Ok(())
            }

            PlanKind::Wave32Small {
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
                    scale_hi,
                    scale_lo,
                    scale_f64,
                };
                // SAFETY: Caller guarantees buffer bounds and lifetimes.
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

            PlanKind::Wave32Lds {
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
                    scale_hi,
                    scale_lo,
                    scale_f64,
                };
                // SAFETY: `twiddles` lives in `self`; `data_buf` and `smem_bytes` validated.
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

            PlanKind::FourStepWave32(fs) => {
                let FourStepWave32Data {
                    n1,
                    n2,
                    pass1,
                    pass2,
                    tile1,
                    tile2,
                    block1,
                    block2,
                    p_cap1,
                    p_cap2,
                    smem1,
                    smem2,
                    twiddles,
                } = fs.as_ref();
                let scratch = scratch_buf.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch buffer for 2-pass 4-step FFT".into(),
                    })
                })?;
                let p1_params = FourStepPassParams {
                    n1: to_u32(*n1)?,
                    n2: to_u32(*n2)?,
                    batch: batch_u32,
                    inverse: inv_u32,
                    p_cap: *p_cap1,
                    need_scale: 0,
                    scale_hi: 1.0,
                    scale_lo: 0.0,
                    scale_f64: 1.0,
                };
                let p2_params = FourStepPassParams {
                    n1: to_u32(*n1)?,
                    n2: to_u32(*n2)?,
                    batch: batch_u32,
                    inverse: inv_u32,
                    p_cap: *p_cap2,
                    need_scale: u32::from(need_scale),
                    scale_hi,
                    scale_lo,
                    scale_f64,
                };
                let gx1 = to_u32(n2.div_ceil(*tile1))?;
                let gx2 = to_u32(n1.div_ceil(*tile2))?;
                // SAFETY: `data_buf` and `scratch` are disjoint, sized for `batch * len` complexes.
                unsafe {
                    target.launch_explicit(
                        pass1,
                        &[
                            (data_buf, data_offset),
                            (scratch, scratch_offset),
                            (twiddles, 0),
                        ],
                        &p1_params,
                        Dim3::new_2d(gx1, batch_u32),
                        Dim3::new_1d(*block1),
                        *smem1,
                    )?;
                    target.launch_explicit(
                        pass2,
                        &[(scratch, scratch_offset), (data_buf, data_offset)],
                        &p2_params,
                        Dim3::new_2d(gx2, batch_u32),
                        Dim3::new_1d(*block2),
                        *smem2,
                    )?;
                }
                Ok(())
            }

            PlanKind::ThreeStep(ts) => {
                let ThreeStepData {
                    n1,
                    n2,
                    n3,
                    pass1,
                    pass2,
                    pass3,
                    tile1,
                    tile2,
                    tile3,
                    block1,
                    block2,
                    block3,
                    p_cap1,
                    p_cap2,
                    p_cap3,
                    smem1,
                    smem2,
                    smem3,
                    tw_a,
                    tw_b,
                    tw_c,
                } = ts.as_ref();
                let scratch = scratch_buf.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch buffer for 3-step FFT".into(),
                    })
                })?;
                let n1_u32 = to_u32(*n1)?;
                let n2_u32 = to_u32(*n2)?;
                let n3_u32 = to_u32(*n3)?;
                let n23 = n2.checked_mul(*n3).ok_or(FftError::SizeOverflow)?;
                let n31 = n3.checked_mul(*n1).ok_or(FftError::SizeOverflow)?;
                let n12 = n1.checked_mul(*n2).ok_or(FftError::SizeOverflow)?;
                let p1_params = ThreeStepP1Params {
                    n1: n1_u32,
                    n2: n2_u32,
                    n3: n3_u32,
                    batch: batch_u32,
                    inverse: inv_u32,
                    p_cap: *p_cap1,
                };
                let p2_params = ThreeStepP2Params {
                    n1: n1_u32,
                    n2: n2_u32,
                    n3: n3_u32,
                    batch: batch_u32,
                    inverse: inv_u32,
                    p_cap: *p_cap2,
                };
                let p3_params = FourStepPassParams {
                    n1: to_u32(n12)?,
                    n2: n3_u32,
                    batch: batch_u32,
                    inverse: inv_u32,
                    p_cap: *p_cap3,
                    need_scale: u32::from(need_scale),
                    scale_hi,
                    scale_lo,
                    scale_f64,
                };
                let gx1 = to_u32(n23.div_ceil(*tile1))?;
                let gx2 = to_u32(n31.div_ceil(*tile2))?;
                let gx3 = to_u32(n12.div_ceil(*tile3))?;
                // SAFETY: `data_buf` and `scratch` are disjoint, sized for `batch * len` complexes;
                // Pass 3 (`fft_fs_p2_*`) reads and writes disjoint column tiles safely in-place.
                unsafe {
                    target.launch_explicit(
                        pass1,
                        &[
                            (data_buf, data_offset),
                            (scratch, scratch_offset),
                            (tw_a, 0),
                            (tw_b, 0),
                        ],
                        &p1_params,
                        Dim3::new_2d(gx1, batch_u32),
                        Dim3::new_1d(*block1),
                        *smem1,
                    )?;
                    target.launch_explicit(
                        pass2,
                        &[
                            (scratch, scratch_offset),
                            (data_buf, data_offset),
                            (tw_c, 0),
                        ],
                        &p2_params,
                        Dim3::new_2d(gx2, batch_u32),
                        Dim3::new_1d(*block2),
                        *smem2,
                    )?;
                    target.launch_explicit(
                        pass3,
                        &[(data_buf, data_offset), (data_buf, data_offset)],
                        &p3_params,
                        Dim3::new_2d(gx3, batch_u32),
                        Dim3::new_1d(*block3),
                        *smem3,
                    )?;
                }
                Ok(())
            }

            PlanKind::LdsMixed {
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
                    radices[i] = st.radix.factor() as u32;
                    ms[i] = st.m as u32;
                    qs[i] = st.q as u32;
                    tw_offsets[i] = st.tw_offset as u32;
                }
                let params = LdsMixedParams {
                    n: n_u32,
                    num_stages: stages.len() as u32,
                    inverse: inv_u32,
                    batch: batch_u32,
                    scale_hi,
                    scale_lo,
                    scale_f64,
                    radices,
                    ms,
                    qs,
                    tw_offsets,
                };
                // SAFETY: `twiddles` lives in `self`; `data_buf` and `smem_bytes` are validated.
                unsafe {
                    target.launch_explicit(
                        &self.kernels.fft_lds_mixed,
                        &[(data_buf, data_offset), (twiddles, 0)],
                        &params,
                        Dim3::new_1d(batch_u32),
                        Dim3::new_1d(*block_x),
                        *smem_bytes,
                    )?;
                }
                Ok(())
            }

            PlanKind::Stockham { stages, twiddles } => {
                let scratch = scratch_buf.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch buffer for Stockham FFT".into(),
                    })
                })?;

                let mut src_is_data = true;
                for st in stages {
                    let pipe = match st.radix {
                        GpuRadix::R2 => &self.kernels.stockham_r2,
                        GpuRadix::R3 => &self.kernels.stockham_r3,
                        GpuRadix::R4 => &self.kernels.stockham_r4,
                        GpuRadix::R5 => &self.kernels.stockham_r5,
                        GpuRadix::R7 => &self.kernels.stockham_r7,
                        GpuRadix::R8 => &self.kernels.stockham_r8,
                    };
                    let (src_b, src_o, dst_b, dst_o) = if src_is_data {
                        (data_buf, data_offset, scratch, scratch_offset)
                    } else {
                        (scratch, scratch_offset, data_buf, data_offset)
                    };
                    let params = StockhamParams {
                        n: n_u32,
                        m: to_u32(st.m)?,
                        q: to_u32(st.q)?,
                        batch: batch_u32,
                        tw_offset: to_u32(st.tw_offset)?,
                        inverse: inv_u32,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    let threads = batch * (self.len / st.radix.factor());
                    // SAFETY: Non-overlapping ping-pong buffers; lifetimes held by caller.
                    unsafe {
                        target.launch_1d(
                            pipe,
                            &[(src_b, src_o), (dst_b, dst_o), (twiddles, 0)],
                            &params,
                            threads,
                        )?;
                    }
                    src_is_data = !src_is_data;
                }

                if !src_is_data {
                    let params = ScaleCopyParams {
                        count: total_u32,
                        _pad0: 0,
                        scale_hi,
                        scale_lo,
                        scale_f64,
                    };
                    // SAFETY: Disjoint buffers covering `total` complex elements.
                    unsafe {
                        target.launch_1d(
                            &self.kernels.scale_copy,
                            &[(scratch, scratch_offset), (data_buf, data_offset)],
                            &params,
                            total,
                        )?;
                    }
                } else if need_scale {
                    let params = ScaleCopyParams {
                        count: total_u32,
                        _pad0: 0,
                        scale_hi,
                        scale_lo,
                        scale_f64,
                    };
                    // SAFETY: Elementwise in-place scale on `data_buf`.
                    unsafe {
                        target.launch_1d(
                            &self.kernels.scale_copy,
                            &[(data_buf, data_offset), (data_buf, data_offset)],
                            &params,
                            total,
                        )?;
                    }
                }
                Ok(())
            }

            PlanKind::FourStep {
                n1,
                n2,
                plan1,
                plan2,
                twiddles,
            } => {
                let scratch = scratch_buf.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch buffer for 4-step FFT".into(),
                    })
                })?;
                let raw = total.checked_mul(cbytes).ok_or(FftError::SizeOverflow)?;
                let trans_span =
                    checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_off = scratch_offset
                    .checked_add(trans_span)
                    .ok_or(FftError::SizeOverflow)?;

                // SAFETY: `scratch[scratch_offset..inner_off]` is disjoint from `data` and
                // `scratch[inner_off..]`.
                unsafe {
                    encode_transpose_target(
                        target,
                        self.kernels,
                        data_buf,
                        data_offset,
                        scratch,
                        scratch_offset,
                        *n1,
                        *n2,
                        batch,
                    )?;
                    let b1 = batch.checked_mul(*n2).ok_or(FftError::SizeOverflow)?;
                    plan1.encode_passes_target(
                        target,
                        scratch,
                        scratch_offset,
                        Some(scratch),
                        inner_off,
                        b1,
                        inverse,
                        1.0,
                    )?;
                    let tw_params = FourStepTwiddleParams {
                        total: total_u32,
                        mat_len: n_u32,
                        inverse: inv_u32,
                        _pad0: 0,
                    };
                    target.launch_1d(
                        &self.kernels.four_step_twiddle,
                        &[(scratch, scratch_offset), (twiddles, 0)],
                        &tw_params,
                        total,
                    )?;
                    encode_transpose_target(
                        target,
                        self.kernels,
                        scratch,
                        scratch_offset,
                        data_buf,
                        data_offset,
                        *n2,
                        *n1,
                        batch,
                    )?;
                    let b2 = batch.checked_mul(*n1).ok_or(FftError::SizeOverflow)?;
                    plan2.encode_passes_target(
                        target,
                        data_buf,
                        data_offset,
                        Some(scratch),
                        inner_off,
                        b2,
                        inverse,
                        1.0,
                    )?;
                    encode_transpose_target(
                        target,
                        self.kernels,
                        data_buf,
                        data_offset,
                        scratch,
                        scratch_offset,
                        *n1,
                        *n2,
                        batch,
                    )?;
                    let sc_params = ScaleCopyParams {
                        count: total_u32,
                        _pad0: 0,
                        scale_hi,
                        scale_lo,
                        scale_f64,
                    };
                    target.launch_1d(
                        &self.kernels.scale_copy,
                        &[(scratch, scratch_offset), (data_buf, data_offset)],
                        &sc_params,
                        total,
                    )?;
                }
                Ok(())
            }

            PlanKind::Bluestein {
                fft_len,
                chirp,
                kernel_fft_scaled,
                inner,
            } => {
                let scratch = scratch_buf.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch buffer for Bluestein FFT".into(),
                    })
                })?;
                let m_u32 = to_u32(*fft_len)?;
                let total_m = batch.checked_mul(*fft_len).ok_or(FftError::SizeOverflow)?;
                let _ = to_u32(total_m)?;
                let raw_m = total_m.checked_mul(cbytes).ok_or(FftError::SizeOverflow)?;
                let padded_span =
                    checked_align_up(raw_m, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_off = scratch_offset
                    .checked_add(padded_span)
                    .ok_or(FftError::SizeOverflow)?;

                let b_params = BluesteinParams {
                    n: n_u32,
                    m: m_u32,
                    batch: batch_u32,
                    inverse: inv_u32,
                    scale_hi,
                    scale_lo,
                    scale_f64,
                };

                // SAFETY: `scratch[scratch_offset..inner_off]` holds the padded batch of length
                // `fft_len`, disjoint from `data` and `scratch[inner_off..]`.
                unsafe {
                    target.launch_1d(
                        &self.kernels.bluestein_prep,
                        &[
                            (data_buf, data_offset),
                            (scratch, scratch_offset),
                            (chirp, 0),
                        ],
                        &b_params,
                        total_m,
                    )?;
                    inner.encode_passes_target(
                        target,
                        scratch,
                        scratch_offset,
                        Some(scratch),
                        inner_off,
                        batch,
                        false,
                        1.0,
                    )?;
                    target.launch_1d(
                        &self.kernels.bluestein_mul,
                        &[(scratch, scratch_offset), (kernel_fft_scaled, 0)],
                        &b_params,
                        total_m,
                    )?;
                    inner.encode_passes_target(
                        target,
                        scratch,
                        scratch_offset,
                        Some(scratch),
                        inner_off,
                        batch,
                        true,
                        1.0,
                    )?;
                    target.launch_1d(
                        &self.kernels.bluestein_finish,
                        &[
                            (scratch, scratch_offset),
                            (data_buf, data_offset),
                            (chirp, 0),
                        ],
                        &b_params,
                        total,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Enqueue all GPU passes for `batch` transforms in-place on `data_buf[data_offset..]`
    /// onto `flight`.
    ///
    /// # Safety
    /// Caller must ensure `data_buf` and `scratch_buf` have sufficient capacity, do not overlap
    /// unlawfully, and remain alive until `flight.synchronize()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_passes(
        &self,
        flight: &HipFlight,
        data_buf: &HipBuffer,
        data_offset: usize,
        scratch_buf: Option<&HipBuffer>,
        scratch_offset: usize,
        batch: usize,
        inverse: bool,
        scale: f64,
    ) -> Result<(), HipFftError> {
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Caller guarantees buffer bounds and lifetimes through `flight.synchronize()`.
        unsafe {
            self.encode_passes_target(
                &mut target,
                data_buf,
                data_offset,
                scratch_buf,
                scratch_offset,
                batch,
                inverse,
                scale,
            )
        }
    }
}
