use core::mem::size_of;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};

use crate::FftError;

/// Default minimum 7-smooth 1D FFT length for `<= 48 MiB` L3 CPUs (including standard 32 MiB Zen 5)
/// that switches from cache-blocked recursive DIF-split to full Bailey 4-step decomposition.
pub(super) const FOUR_STEP_SMOOTH_THRESHOLD: usize = 524_288;

/// Default L3 cache size assumed in `#![no_std]` builds or when host cache probing is unavailable.
const DEFAULT_L3_BYTES: usize = 32 * 1024 * 1024;

#[cfg(all(feature = "std", target_os = "linux"))]
fn parse_linux_cache_size(raw: &str) -> Option<usize> {
    let trimmed = raw.trim();
    if let Some(num) = trimmed
        .strip_suffix('K')
        .or_else(|| trimmed.strip_suffix('k'))
    {
        num.trim().parse::<usize>().ok()?.checked_mul(1024)
    } else if let Some(num) = trimmed
        .strip_suffix('M')
        .or_else(|| trimmed.strip_suffix('m'))
    {
        num.trim().parse::<usize>().ok()?.checked_mul(1024 * 1024)
    } else if let Some(num) = trimmed
        .strip_suffix('G')
        .or_else(|| trimmed.strip_suffix('g'))
    {
        num.trim()
            .parse::<usize>()
            .ok()?
            .checked_mul(1024 * 1024 * 1024)
    } else {
        trimmed.parse::<usize>().ok()
    }
}

#[cfg(all(feature = "std", target_os = "linux"))]
fn probe_l3_bytes_linux_sysfs() -> Option<usize> {
    let mut max_l3 = 0usize;
    for idx in 0..16usize {
        let level_path = alloc::format!("/sys/devices/system/cpu/cpu0/cache/index{idx}/level");
        let Ok(level_str) = std::fs::read_to_string(&level_path) else {
            continue;
        };
        if level_str.trim() != "3" {
            continue;
        }
        let size_path = alloc::format!("/sys/devices/system/cpu/cpu0/cache/index{idx}/size");
        if let Ok(size_str) = std::fs::read_to_string(&size_path)
            && let Some(bytes) = parse_linux_cache_size(&size_str)
        {
            max_l3 = max_l3.max(bytes);
        }
    }
    (max_l3 > 0).then_some(max_l3)
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(miri)))]
fn probe_l3_bytes_x86_cpuid() -> Option<usize> {
    use core::arch::x86_64::{__cpuid, __cpuid_count};

    let mut max_l3 = 0usize;

    let max_ext = __cpuid(0x8000_0000).eax;
    if max_ext >= 0x8000_001D {
        // AMD Cache Properties (Leaf 0x8000_001D) — reports full 3D V-Cache L3 (e.g. 96 MiB on 9800X3D).
        for subleaf in 0..16u32 {
            let res = __cpuid_count(0x8000_001D, subleaf);
            let cache_type = res.eax & 0x1F;
            if cache_type == 0 {
                break;
            }
            let level = (res.eax >> 5) & 0x7;
            if level == 3 {
                let line_size = ((res.ebx & 0xFFF) as usize) + 1;
                let partitions = (((res.ebx >> 12) & 0x3FF) as usize) + 1;
                let ways = (((res.ebx >> 22) & 0x3FF) as usize) + 1;
                let sets = (res.ecx as usize) + 1;
                if let Some(bytes) = line_size
                    .checked_mul(partitions)
                    .and_then(|v| v.checked_mul(ways))
                    .and_then(|v| v.checked_mul(sets))
                {
                    max_l3 = max_l3.max(bytes);
                }
            }
        }
    }

    if max_l3 > 0 {
        return Some(max_l3);
    }

    let max_basic = __cpuid(0).eax;
    if max_basic >= 4 {
        // Intel Deterministic Cache Parameters (Leaf 0x04).
        for subleaf in 0..16u32 {
            let res = __cpuid_count(4, subleaf);
            let cache_type = res.eax & 0x1F;
            if cache_type == 0 {
                break;
            }
            let level = (res.eax >> 5) & 0x7;
            if level == 3 {
                let line_size = ((res.ebx & 0xFFF) as usize) + 1;
                let partitions = (((res.ebx >> 12) & 0x3FF) as usize) + 1;
                let ways = (((res.ebx >> 22) & 0x3FF) as usize) + 1;
                let sets = (res.ecx as usize) + 1;
                if let Some(bytes) = line_size
                    .checked_mul(partitions)
                    .and_then(|v| v.checked_mul(ways))
                    .and_then(|v| v.checked_mul(sets))
                {
                    max_l3 = max_l3.max(bytes);
                }
            }
        }
    }

    (max_l3 > 0).then_some(max_l3)
}

/// Detect the host CPU's per-CCD L3 cache size in bytes (cached once per process).
#[inline]
pub(crate) fn detected_l3_bytes() -> usize {
    #[cfg(feature = "std")]
    {
        static L3_BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *L3_BYTES.get_or_init(|| {
            #[cfg(target_os = "linux")]
            if let Some(bytes) = probe_l3_bytes_linux_sysfs() {
                return bytes;
            }

            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if let Some(bytes) = probe_l3_bytes_x86_cpuid() {
                return bytes;
            }

            DEFAULT_L3_BYTES
        })
    }

    #[cfg(not(feature = "std"))]
    {
        DEFAULT_L3_BYTES
    }
}

/// L3-cache-aware 7-smooth length threshold at which 1D plans switch from cache-blocked recursive
/// DIF-split to full 2-sweep Bailey 4-step decomposition.
///
/// - On standard `<= 48 MiB` L3 CPUs (including 32 MiB Zen 5), stays at `524_288`.
/// - On large-L3 CPUs (`>= 64 MiB`, e.g., Ryzen 7 9800X3D's 96 MiB 3D V-Cache), keeps `512K..4M`
///   (`f64` & `f32`) transforms L3-resident via recursive DIF-split (each `1M` subproblem fits
///   wholly inside 3D V-Cache) with non-temporal streaming stores on large out-of-place sweeps,
///   switching to 4-step at `>= 8M`.
#[inline]
pub(super) fn four_step_smooth_threshold<F: Float>() -> usize {
    let l3 = detected_l3_bytes();
    if l3 >= 64 * 1024 * 1024 {
        let elems = (l3 / size_of::<Complex<F>>()).next_power_of_two();
        elems.clamp(FOUR_STEP_SMOOTH_THRESHOLD, 8_388_608)
    } else {
        FOUR_STEP_SMOOTH_THRESHOLD
    }
}

/// Decide whether an out-of-place final transpose sweep should emit non-temporal AVX-512F
/// streaming stores (`_mm512_stream_pd`/`_mm512_stream_ps` + `_mm_sfence()`) to avoid DDR5 RFO
/// cache-line fills when the output buffer is large and working set exceeds `L3 / 2`.
#[inline]
pub(super) fn should_use_streaming_stores<F: Float>(len: usize) -> bool {
    let min_len = if size_of::<F>() == 4 {
        4_194_304
    } else {
        2_097_152
    };
    if len < min_len {
        return false;
    }
    let working_bytes = len.saturating_mul(2 * size_of::<Complex<F>>());
    working_bytes > detected_l3_bytes() / 2
}

/// Maximum working-set size for zero-global-transpose `VerticalFourStep`:
/// keeps column-strided passes strictly within Zen 5's 32 ZMM registers and 48 KiB L1d
/// (`N <= 2048`: `16x16`, `16x32`, `32x32`, `32x64`). Length `4096` (`64x64`) and `f32 8192`
/// (`64x128`) spill ZMM registers on AVX-512F and run significantly faster via `DifSplit(4/8, 1024)`.
#[inline]
pub(super) const fn vertical_four_step_factors<F: Float>(len: usize) -> Option<(usize, usize)> {
    let _ = size_of::<F>();

    #[cfg(target_arch = "aarch64")]
    {
        match len {
            256 => Some((16, 16)),
            512 => Some((16, 32)),
            1_024 => Some((32, 32)),
            2_048 => Some((32, 64)),
            4_096 => Some((64, 64)),
            _ => None,
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        match len {
            256 => Some((16, 16)),
            512 => Some((16, 32)),
            1_024 => Some((32, 32)),
            2_048 => Some((32, 64)),
            _ => None,
        }
    }
}

/// All `(n1, n2)` factorizations supported by [`PlanStrategy::VerticalFourStep`] (including
/// wisdom-selected `64x64` / `64x128`).
#[inline]
pub(super) const fn valid_vertical_four_step_factors<F: Float>(
    len: usize,
) -> Option<(usize, usize)> {
    let max_len = if size_of::<F>() == 4 { 8_192 } else { 4_096 };
    if len > max_len {
        return None;
    }

    match len {
        256 => Some((16, 16)),
        512 => Some((16, 32)),
        1_024 => Some((32, 32)),
        2_048 => Some((32, 64)),
        4_096 => Some((64, 64)),
        8_192 => Some((64, 128)),
        _ => None,
    }
}

#[inline]
pub(super) const fn vertical_s_stride<F: Float>(n2: usize) -> usize {
    let pad = if size_of::<F>() == 4 { 16 } else { 8 };
    if n2 >= 64 { n2 + pad } else { n2 }
}

/// Cache-line-aligned real-plane stride padding avoiding 4 KiB L1d set-associativity aliasing.
#[inline]
pub(super) const fn padded_real_stride<F: Float>(rows: usize) -> usize {
    let pad = if size_of::<F>() == 4 { 16 } else { 8 };
    if rows >= 64 && rows.is_multiple_of(16) {
        rows + pad
    } else {
        rows
    }
}

/// Zen 5 L2-hot / DTLB-friendly panel width for AoS 2-sweep 4-step FFT:
/// pairs with conflict-free `r_block = 8` / `c_block = 8` AVX-512F transposes so each sweep keeps
/// panels inside Zen 5's 1 MiB L2 (`<= 526 KiB` at `sub_len = 2048`) while amortizing DTLB misses
/// across 4 sequential cache lines per row (`16 x Complex<f64>` or `32 x Complex<f32>`).
#[inline]
pub(super) const fn four_step_aos_panel_width<F: Float>(sub_len: usize, limit: usize) -> usize {
    let target = if size_of::<F>() == 4 {
        if sub_len <= 1_024 { 32 } else { 16 }
    } else if sub_len <= 2_048 {
        16
    } else {
        8
    };
    let clamped = if target < limit { target } else { limit };
    if clamped == 0 { 1 } else { clamped }
}

/// Zen 5 L2-hot / DTLB-friendly panel width for SoA 2-sweep 4-step FFT.
#[inline]
pub(super) const fn four_step_split_panel_width<F: Float>(sub_len: usize, limit: usize) -> usize {
    let target = if size_of::<F>() == 4 {
        if sub_len <= 1_024 { 32 } else { 16 }
    } else if sub_len <= 2_048 {
        16
    } else {
        8
    };
    let clamped = if target < limit { target } else { limit };
    if clamped == 0 { 1 } else { clamped }
}

pub(crate) fn check_stack(stack: &MemStack, req: StackReq) -> Result<(), FftError> {
    if stack.can_hold(req) {
        Ok(())
    } else {
        let padding = stack.as_ptr().align_offset(req.align_bytes());
        Err(FftError::ScratchTooSmall {
            required_bytes: req.size_bytes().saturating_add(padding),
            available_bytes: stack.len_bytes(),
        })
    }
}

/// Padded row stride for AoS `DifSplit` scratch avoiding 4 KiB L1d cache-set conflicts.
#[doc(hidden)]
#[inline]
pub const fn dif_padded_stride(m: usize) -> usize {
    if m >= 256 && m.is_multiple_of(64) {
        m + 8
    } else {
        m
    }
}

/// Padded row stride for split-complex `DifSplit` scratch avoiding 4 KiB L1d cache-set conflicts.
#[inline]
pub(super) const fn dif_padded_stride_real<F: Float>(m: usize) -> usize {
    let pad = if size_of::<F>() == 4 { 16 } else { 8 };
    if m >= 256 && m.is_multiple_of(64) {
        m + pad
    } else {
        m
    }
}
