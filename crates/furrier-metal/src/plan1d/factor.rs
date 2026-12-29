//! Radix factorization, 4-step composite splitting, and twiddle/Bluestein chirp generation.

use broomstick_core::Float;
use cauldrun_metal::MetalPipeline;

use crate::msl::MAX_TG_HIGH_RADIX_STAGES;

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
pub(super) struct GpuStage {
    pub(super) radix: GpuRadix,
    pub(super) m: usize,
    pub(super) q: usize,
    pub(super) tw_offset: usize,
}

pub(super) fn factor_7_smooth(mut n: usize) -> Option<Vec<GpuRadix>> {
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

/// Split a non-7-smooth composite `n` into `(n1, n2)` (`n1 > 1`, `n2 > 1`, `n1 * n2 == n`).
/// Returns `None` if `n` is prime (or 7-smooth).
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

/// Decompose a power-of-two length `16 <= len <= 4096` into register-blocked radix-4/8/16 stages.
///
/// When `allow_radix16` is `true` (FP32), power-of-4/16 sizes (`N = 256, 1024, 2048, 4096`)
/// use radix-16 SRAM stages to cut threadgroup barriers and SRAM round-trips while keeping
/// zero bank conflicts on `tg_swizzle_f32`.
pub(crate) fn factor_high_radix_pow2(
    len: usize,
    allow_radix16: bool,
) -> Option<(u32, [u32; MAX_TG_HIGH_RADIX_STAGES], usize)> {
    if !len.is_power_of_two() || len < 16 {
        return None;
    }

    let log2_n = len.trailing_zeros();
    let stages: &[u32] = if allow_radix16 {
        match log2_n {
            4 => &[4, 4],
            5 => &[8, 4],
            6 => &[4, 4, 4],
            7 => &[8, 4, 4],
            8 => &[16, 16],
            9 => &[8, 8, 8],
            10 => &[16, 16, 4],
            11 => &[16, 16, 8],
            12 => &[16, 16, 16],
            _ => return None,
        }
    } else {
        match log2_n {
            4 => &[4, 4],
            5 => &[8, 4],
            6 => &[4, 4, 4],
            7 => &[8, 4, 4],
            8 => &[8, 8, 4],
            9 => &[8, 8, 8],
            10 => &[8, 8, 4, 4],
            11 => &[8, 8, 8, 4],
            12 => &[8, 8, 8, 8],
            _ => return None,
        }
    };

    let mut radices = [0u32; MAX_TG_HIGH_RADIX_STAGES];
    radices[..stages.len()].copy_from_slice(stages);

    Some((log2_n, radices, stages.len()))
}

/// Choose threadgroup size for register-blocked radix-4/8/16 SRAM kernels (`4`, `8`, or `16`
/// elements per thread, keeping full Apple Silicon 32-thread SIMDgroup occupancy when possible).
#[inline]
pub(crate) fn high_radix_tg_size(
    n: usize,
    radices: &[u32; MAX_TG_HIGH_RADIX_STAGES],
    num_stages: usize,
    pipe: &MetalPipeline,
) -> usize {
    let uses_r16 = radices[..num_stages].contains(&16);
    let desired = if uses_r16 {
        (n / 16).max(32)
    } else if n >= 256 {
        n / 8
    } else {
        n / 4
    };
    desired.min(pipe.max_threads_per_threadgroup()).max(1)
}

#[inline]
pub(super) fn bluestein_chirp_f64(n: usize, len: usize) -> (f64, f64) {
    let two_n = 2u128 * (len as u128);
    let sq_mod = ((n as u128) * (n as u128)) % two_n;
    let angle_pi = (sq_mod as f64) / (len as f64);
    let (s, c) = angle_pi.sin_cos_pi();
    (c, -s)
}
