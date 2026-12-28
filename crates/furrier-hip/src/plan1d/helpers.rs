//! Shared alignment, integer conversion, 7-smooth factoring, twiddle, and tiled transpose helpers.

use std::sync::Arc;

use broomstick_core::Float;
use cauldrun_hip::{Dim3, HipBuffer, HipContext, HipFlight, HipPipeline};
use furrier_core::FftError;

use crate::HipFftError;
use crate::graph::DispatchTarget;
use crate::kernels::{GpuPrecision, PrecisionKernels, TransposeParams, lds_padded_cap};

/// Sub-buffer alignment inside pooled VRAM scratch allocations.
pub(crate) const SUB_BUFFER_ALIGN: usize = 256;

#[inline]
pub(crate) fn checked_align_up(bytes: usize, align: usize) -> Option<usize> {
    bytes.checked_add(align - 1).map(|v| (v / align) * align)
}

#[inline]
pub(crate) fn to_u32(v: usize) -> Result<u32, HipFftError> {
    u32::try_from(v).map_err(|_| HipFftError::ExceedsGpuLimit)
}

#[inline]
pub(crate) fn is_unit_scale(scale: f64) -> bool {
    (scale - 1.0).abs() == 0.0
}

/// Encode a bank-conflict-free 32x32 SoA LDS batched 2D complex transpose onto `target`.
///
/// # Safety
/// Caller must ensure `src` (at `src_offset`) and `dst` (at `dst_offset`) do not alias,
/// cover `batch * rows * cols` complex elements, and remain alive until execution completes.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn encode_transpose_target(
    target: &mut DispatchTarget<'_>,
    kernels: &PrecisionKernels,
    src: &HipBuffer,
    src_offset: usize,
    dst: &HipBuffer,
    dst_offset: usize,
    rows: usize,
    cols: usize,
    batch: usize,
) -> Result<(), HipFftError> {
    if rows == 0 || cols == 0 || batch == 0 {
        return Ok(());
    }
    let r_u32 = to_u32(rows)?;
    let c_u32 = to_u32(cols)?;
    let b_u32 = to_u32(batch)?;
    let total = batch
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(cols))
        .ok_or(FftError::SizeOverflow)?;
    let _ = to_u32(total)?;

    let gx = to_u32(cols.div_ceil(32))?;
    let gy = to_u32(rows.div_ceil(32))?;
    let params = TransposeParams {
        rows: r_u32,
        cols: c_u32,
        batch: b_u32,
        _pad: 0,
    };

    // SAFETY: Caller guarantees non-overlapping, in-bounds buffers alive across execution.
    unsafe {
        target.launch_explicit(
            &kernels.transpose_2d,
            &[(src, src_offset), (dst, dst_offset)],
            &params,
            Dim3::new_3d(gx, gy, b_u32),
            Dim3::new_3d(32, 8, 1),
            0,
        )?;
    }
    Ok(())
}

/// Encode a bank-conflict-free 32x32 SoA LDS batched 2D real transpose onto `target`.
///
/// # Safety
/// Caller must ensure `src` (at `src_offset`) and `dst` (at `dst_offset`) do not alias,
/// cover `batch * rows * cols` real elements, and remain alive until execution completes.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn encode_transpose_real_target(
    target: &mut DispatchTarget<'_>,
    kernels: &PrecisionKernels,
    src: &HipBuffer,
    src_offset: usize,
    dst: &HipBuffer,
    dst_offset: usize,
    rows: usize,
    cols: usize,
    batch: usize,
) -> Result<(), HipFftError> {
    if rows == 0 || cols == 0 || batch == 0 {
        return Ok(());
    }
    let r_u32 = to_u32(rows)?;
    let c_u32 = to_u32(cols)?;
    let b_u32 = to_u32(batch)?;
    let total = batch
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(cols))
        .ok_or(FftError::SizeOverflow)?;
    let _ = to_u32(total)?;

    let gx = to_u32(cols.div_ceil(32))?;
    let gy = to_u32(rows.div_ceil(32))?;
    let params = TransposeParams {
        rows: r_u32,
        cols: c_u32,
        batch: b_u32,
        _pad: 0,
    };

    // SAFETY: Caller guarantees non-overlapping, in-bounds buffers alive across execution.
    unsafe {
        target.launch_explicit(
            &kernels.transpose_real_2d,
            &[(src, src_offset), (dst, dst_offset)],
            &params,
            Dim3::new_3d(gx, gy, b_u32),
            Dim3::new_3d(32, 8, 1),
            0,
        )?;
    }
    Ok(())
}

/// Encode a bank-conflict-free 32x32 SoA LDS batched 2D complex transpose onto `flight`.
///
/// # Safety
/// Caller must ensure `src` and `dst` do not alias, cover `batch * rows * cols` complex elements,
/// and remain alive until `flight.synchronize()`.
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) unsafe fn encode_transpose(
    flight: &HipFlight,
    kernels: &PrecisionKernels,
    src: &HipBuffer,
    src_offset: usize,
    dst: &HipBuffer,
    dst_offset: usize,
    rows: usize,
    cols: usize,
    batch: usize,
) -> Result<(), HipFftError> {
    let mut target = DispatchTarget::Flight(flight);
    // SAFETY: Caller guarantees non-overlapping, in-bounds buffers alive through `flight.synchronize()`.
    unsafe {
        encode_transpose_target(
            &mut target,
            kernels,
            src,
            src_offset,
            dst,
            dst_offset,
            rows,
            cols,
            batch,
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum GpuRadix {
    R2,
    R3,
    R4,
    R5,
    R7,
    R8,
}

impl GpuRadix {
    #[inline]
    pub(crate) const fn factor(self) -> usize {
        match self {
            Self::R2 => 2,
            Self::R3 => 3,
            Self::R4 => 4,
            Self::R5 => 5,
            Self::R7 => 7,
            Self::R8 => 8,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuStage {
    pub(crate) radix: GpuRadix,
    pub(crate) m: usize,
    pub(crate) q: usize,
    pub(crate) tw_offset: usize,
}

pub(crate) fn factor_7_smooth(mut n: usize) -> Option<Vec<GpuRadix>> {
    let mut out = Vec::new();
    while n.is_multiple_of(7) {
        out.push(GpuRadix::R7);
        n /= 7;
    }
    while n.is_multiple_of(5) {
        out.push(GpuRadix::R5);
        n /= 5;
    }
    while n.is_multiple_of(3) {
        out.push(GpuRadix::R3);
        n /= 3;
    }
    let mut pow2 = 0usize;
    while n.is_multiple_of(2) {
        pow2 += 1;
        n /= 2;
    }
    if n != 1 {
        return None;
    }
    match pow2 {
        0 => {}
        1 => out.push(GpuRadix::R2),
        2 => out.push(GpuRadix::R4),
        k => {
            let (r8_count, r4_count) = match k % 3 {
                0 => (k / 3, 0),
                1 => ((k - 4) / 3, 2),
                _ => ((k - 2) / 3, 1),
            };
            for _ in 0..r8_count {
                out.push(GpuRadix::R8);
            }
            for _ in 0..r4_count {
                out.push(GpuRadix::R4);
            }
        }
    }
    Some(out)
}

pub(super) fn split_composite(n: usize) -> Option<(usize, usize)> {
    let mut smooth = 1usize;
    let mut rem = n;
    for f in [2usize, 3, 5, 7] {
        while rem.is_multiple_of(f) {
            smooth *= f;
            rem /= f;
        }
    }
    if smooth > 1 && rem > 1 {
        return Some((smooth, rem));
    }
    let mut d = 11usize;
    while d * d <= n {
        if n.is_multiple_of(d) {
            return Some((d, n / d));
        }
        d += 2;
    }
    None
}

#[inline]
pub(crate) fn twiddle_f64(k: usize, m: usize) -> (f64, f64) {
    let angle_pi = (2.0 * ((k % m) as f64)) / (m as f64);
    let (s, c) = angle_pi.sin_cos_pi();
    (c, -s)
}

#[inline]
pub(super) fn bluestein_chirp_f64(n: usize, len: usize) -> (f64, f64) {
    let two_n = 2u128 * (len as u128);
    let sq_mod = ((n as u128) * (n as u128)) % two_n;
    let angle_pi = (sq_mod as f64) / (len as f64);
    let (s, c) = angle_pi.sin_cos_pi();
    (c, -s)
}

pub(crate) fn fs_tile_block_pcap(
    ctx: &HipContext,
    r: usize,
    prec: GpuPrecision,
) -> (usize, u32, usize) {
    let is_rdna4 = ctx.info().is_rdna4();
    match (r, prec, is_rdna4) {
        (32, GpuPrecision::Fp32, _) => (32, 256, lds_padded_cap(32 * 32)),
        (64, GpuPrecision::Fp32, true) => (16, 128, lds_padded_cap(16 * 64)),
        (64, GpuPrecision::Fp32, false) => (32, 256, lds_padded_cap(32 * 64)),
        (128, GpuPrecision::Fp32, true) => (16, 128, lds_padded_cap(16 * 128)),
        (128, GpuPrecision::Fp32, false) => (16, 128, lds_padded_cap(16 * 128)),
        // Exact-32 KiB / exact-64 KiB 0-conflict XOR-swizzled tiles (128B full cache-line coalescing!)
        (256, GpuPrecision::Fp32, true) => (16, 256, 16 * 256),
        (512, GpuPrecision::Fp32, true) => (16, 512, 16 * 512),
        (256, GpuPrecision::Fp32, false) => (8, 128, lds_padded_cap(8 * 256)),
        (512, GpuPrecision::Fp32, false) => (4, 256, lds_padded_cap(4 * 512)),
        (32, _, _) => (16, 128, lds_padded_cap(16 * 32)),
        (64, _, _) => (16, 128, lds_padded_cap(16 * 64)),
        (128, _, _) => (8, 128, lds_padded_cap(8 * 128)),
        (256, _, _) => (4, 128, lds_padded_cap(4 * 256)),
        (512, _, _) => (4, 256, lds_padded_cap(4 * 512)),
        _ => unreachable!(),
    }
}

pub(crate) fn fs_pass2_pipeline(kernels: &PrecisionKernels, r: usize) -> Option<Arc<HipPipeline>> {
    match r {
        32 => Some(Arc::clone(&kernels.fft_fs_p2_32)),
        64 => Some(Arc::clone(&kernels.fft_fs_p2_64)),
        128 => Some(Arc::clone(&kernels.fft_fs_p2_128)),
        256 => Some(Arc::clone(&kernels.fft_fs_p2_256)),
        512 => Some(Arc::clone(&kernels.fft_fs_p2_512)),
        _ => None,
    }
}
