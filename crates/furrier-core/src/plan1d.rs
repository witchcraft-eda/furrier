//! 1D complex-to-complex FFT plans (mixed-radix Stockham `(16, 8, 4, 2, 3, 5, 7)`,
//! Cooley–Tukey composite factorization, Rader small primes, and 7-smooth Bluestein).

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::{MaybeUninit, size_of};

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};

use crate::kernels::{self, as_uninit_slice_mut, assume_init_slice_mut};
use crate::plan2d::{
    padded_trans_stride, streaming_store_fence, transpose_complex_strided_from_uninit,
    transpose_complex_strided_from_uninit_streaming, transpose_complex_strided_uninit,
    transpose_complex_strided_uninit_to_uninit, transpose_real_strided_from_uninit,
    transpose_real_strided_uninit, transpose_real_strided_uninit_to_uninit,
};
use crate::planner::next_fast_len;
use crate::twiddle::{bluestein_chirp, twiddle};
use crate::wisdom::{FftWisdom, PlanStrategy};
#[cfg(feature = "std")]
use crate::wisdom::{PlanEffort, WisdomEntry, WisdomPrecision};
use crate::workspace::alloc_scratch_buffer;
use crate::{Direction, FftError, FftWorkspace};

/// Default minimum 7-smooth 1D FFT length for `<= 48 MiB` L3 CPUs (including standard 32 MiB Zen 5)
/// that switches from cache-blocked recursive DIF-split to full Bailey 4-step decomposition.
const FOUR_STEP_SMOOTH_THRESHOLD: usize = 524_288;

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
fn four_step_smooth_threshold<F: Float>() -> usize {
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
fn should_use_streaming_stores<F: Float>(len: usize) -> bool {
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
const fn vertical_four_step_factors<F: Float>(len: usize) -> Option<(usize, usize)> {
    let _ = size_of::<F>();
    match len {
        256 => Some((16, 16)),
        512 => Some((16, 32)),
        1_024 => Some((32, 32)),
        2_048 => Some((32, 64)),
        _ => None,
    }
}

/// All `(n1, n2)` factorizations supported by [`PlanStrategy::VerticalFourStep`] (including
/// wisdom-selected `64x64` / `64x128`).
#[inline]
const fn valid_vertical_four_step_factors<F: Float>(len: usize) -> Option<(usize, usize)> {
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
const fn vertical_s_stride<F: Float>(n2: usize) -> usize {
    let pad = if size_of::<F>() == 4 { 16 } else { 8 };
    if n2 >= 64 { n2 + pad } else { n2 }
}

/// Cache-line-aligned real-plane stride padding avoiding 4 KiB L1d set-associativity aliasing.
#[inline]
const fn padded_real_stride<F: Float>(rows: usize) -> usize {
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
const fn four_step_aos_panel_width<F: Float>(sub_len: usize, limit: usize) -> usize {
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
const fn four_step_split_panel_width<F: Float>(sub_len: usize, limit: usize) -> usize {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Radix {
    R2,
    R3,
    R4,
    R5,
    R7,
    R8,
    R16,
}

impl Radix {
    #[inline]
    const fn factor(self) -> usize {
        match self {
            Self::R2 => 2,
            Self::R3 => 3,
            Self::R4 => 4,
            Self::R5 => 5,
            Self::R7 => 7,
            Self::R8 => 8,
            Self::R16 => 16,
        }
    }
}

#[derive(Clone, Debug)]
struct StockhamStage<F> {
    radix: Radix,
    m: usize,
    q: usize,
    twiddles: Vec<Complex<F>>,
}

#[derive(Clone, Debug)]
struct BluesteinData<F: Float> {
    fft_len: usize,
    chirp: Vec<Complex<F>>,
    kernel_fft_scaled: Vec<Complex<F>>,
    inner: Box<FftPlan<F>>,
}

#[derive(Clone, Debug)]
struct RaderData<F: Float> {
    in_perm: Vec<usize>,
    out_perm: Vec<usize>,
    kernel_fwd: Vec<Complex<F>>,
    kernel_inv: Vec<Complex<F>>,
    inner: Box<FftPlan<F>>,
}

#[derive(Clone, Debug)]
struct DifSplitData<F: Float> {
    radix: usize,
    m: usize,
    sub: Box<FftPlan<F>>,
    twiddles: Vec<Complex<F>>,
}

#[derive(Clone, Debug)]
struct FourStepData<F: Float> {
    n1: usize,
    n2: usize,
    plan1: Box<FftPlan<F>>,
    plan2: Box<FftPlan<F>>,
    twiddles: Vec<Complex<F>>,
}

#[derive(Clone, Debug)]
struct VerticalFourStepData<F: Float> {
    n1: usize,
    n2: usize,
    tw1: Vec<Complex<F>>,
    tw2: Vec<Complex<F>>,
    /// Single contiguous allocation storing `[re_0..len, pad..., im_0..len]` to avoid
    /// 4 KiB L1d set-aliasing between `re` and `im` twiddle planes.
    tw_inter_soa: Vec<F>,
    tw_inter_im_off: usize,
}

#[derive(Clone, Debug)]
enum PlanKind<F: Float> {
    Trivial,
    Fixed2,
    Fixed3,
    Fixed4,
    Fixed5,
    Fixed7,
    Fixed8,
    Fixed16,
    Fixed32 { twiddles: Box<[Complex<F>; 24]> },
    Fixed64 { twiddles: Box<[Complex<F>; 56]> },
    Fixed128 { twiddles: Box<[Complex<F>; 112]> },
    GeneratedCodelet,
    VerticalFourStep(VerticalFourStepData<F>),
    Stockham(Vec<StockhamStage<F>>),
    DifSplit(DifSplitData<F>),
    FourStep(FourStepData<F>),
    Rader(RaderData<F>),
    Bluestein(BluesteinData<F>),
}

/// Internal borrowed view of a DIF radix-4/radix-8 split decomposition for `furrier-parallel`.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct DifSplitView<'a, F: Float> {
    /// Split radix (`4` or `8`).
    pub radix: usize,
    /// Sub-transform length (`N / radix`).
    pub m: usize,
    /// Length-`m` sub-plan.
    pub sub: &'a FftPlan<F>,
    /// Forward DIF split twiddles (`(radix - 1) * m`).
    pub twiddles: &'a [Complex<F>],
}

/// Internal borrowed view of a four-step decomposition for `furrier-parallel`.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct FourStepView<'a, F: Float> {
    /// Column length (first transform).
    pub n1: usize,
    /// Row length (second transform).
    pub n2: usize,
    /// Length-`n1` sub-plan.
    pub plan1: &'a FftPlan<F>,
    /// Length-`n2` sub-plan.
    pub plan2: &'a FftPlan<F>,
    /// Forward inter-factor twiddles (`n2 * n1`, row-major in `(i2, k1)`).
    pub twiddles: &'a [Complex<F>],
}

/// Internal borrowed view of a Bluestein decomposition for `furrier-parallel`.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct BluesteinView<'a, F: Float> {
    /// Zero-padded convolution FFT length (`>= 2*N - 1`, 7-smooth).
    pub fft_len: usize,
    /// Chirp weights of length `N`.
    pub chirp: &'a [Complex<F>],
    /// Pre-scaled FFT of the Bluestein convolution kernel of length `fft_len`.
    pub kernel_fft_scaled: &'a [Complex<F>],
    /// Inner 7-smooth FFT plan of length `fft_len`.
    pub inner: &'a FftPlan<F>,
}

/// Precomputed 1D complex-to-complex FFT plan for any length `N >= 1`.
///
/// Transforms are **unnormalized** in both directions:
/// - Forward: `X[k] = sum_{n=0}^{N-1} x[n] * exp(-i * 2*pi * k * n / N)`
/// - Inverse: `x[n] = sum_{k=0}^{N-1} X[k] * exp(+i * 2*pi * k * n / N)`
///
/// Use [`Self::inverse_normalized_with_stack`] or [`Self::inverse_normalized_in_place`]
/// to scale the inverse by `1 / N`.
///
/// Execution strategy:
/// - Small fixed lengths (`1, 2, 3, 4, 5, 7, 8, 16, 32, 64, 128`): zero-scratch in-place codelets.
/// - 7-smooth lengths (`2^a * 3^b * 5^c * 7^d`): auto-sorting Stockham mixed-radix `(8, 4, 2, 3, 5, 7)`.
/// - General composite lengths: four-step Cooley–Tukey split isolating smooth and prime factors.
/// - Small primes `p <= 257` with 7-smooth `p - 1`: zero-padding Rader cyclic convolution.
/// - Remaining large primes: Bluestein's algorithm over the smallest 7-smooth length `>= 2*N - 1`.
#[derive(Clone, Debug)]
pub struct FftPlan<F: Float> {
    len: usize,
    kind: PlanKind<F>,
}

fn factor_7_smooth(mut n: usize) -> Option<Vec<Radix>> {
    // Emit odd radices (7, 5, 3) first so `q` retains power-of-two factors throughout their
    // inner loops (maximizing SIMD vector width and placing the twiddle-free `m == 1` stage
    // on the highest radix). Decompose the remaining `2^k` into the minimum-stage mix of
    // `{R8, R4, R2}`, placing `R8` before `R4` so `m == 1` gets twiddle-free radix-8 when
    // no odd factors are present and `q == 1` gets register-light radix-4 when available.
    let mut radices = Vec::new();

    while n.is_multiple_of(7) {
        radices.push(Radix::R7);
        n /= 7;
    }
    while n.is_multiple_of(5) {
        radices.push(Radix::R5);
        n /= 5;
    }
    while n.is_multiple_of(3) {
        radices.push(Radix::R3);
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

    while pow2 >= 6 {
        radices.push(Radix::R8);
        pow2 -= 3;
    }

    match pow2 {
        0 => {}
        1 => radices.push(Radix::R2),
        2 => radices.push(Radix::R4),
        3 => radices.push(Radix::R8),
        4 => radices.push(Radix::R16),
        5 => {
            radices.push(Radix::R8);
            radices.push(Radix::R4);
        }
        _ => unreachable!(),
    }

    Some(radices)
}

/// Split a non-7-smooth composite `n` into `(n1, n2)` with `n1 * n2 == n`, `n1 > 1`, `n2 > 1`.
/// Returns `None` if `n` is prime (or 7-smooth).
fn split_composite(n: usize) -> Option<(usize, usize)> {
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

    // No 7-smooth factor: find smallest odd prime divisor >= 11.
    let mut d = 11usize;
    while d * d <= n {
        if n.is_multiple_of(d) {
            return Some((d, n / d));
        }
        d += 2;
    }

    None
}

/// Choose balanced 7-smooth `(n1, n2)` (`n1 <= n2`, `n1 * n2 == n`) closest to `sqrt(n)`
/// for cache-blocked Bailey 4-step execution.
fn split_four_step_smooth(n: usize) -> Option<(usize, usize)> {
    let mut rem = n;
    let mut c2 = 0u32;
    let mut c3 = 0u32;
    let mut c5 = 0u32;
    let mut c7 = 0u32;

    while rem.is_multiple_of(2) {
        c2 += 1;
        rem /= 2;
    }
    while rem.is_multiple_of(3) {
        c3 += 1;
        rem /= 3;
    }
    while rem.is_multiple_of(5) {
        c5 += 1;
        rem /= 5;
    }
    while rem.is_multiple_of(7) {
        c7 += 1;
        rem /= 7;
    }

    if rem != 1 {
        return None;
    }

    let root = (n as f64).sqrt() as usize;
    let mut best = 1usize;
    let mut p7 = 1usize;

    for _ in 0..=c7 {
        let mut p57 = p7;
        for _ in 0..=c5 {
            let mut p357 = p57;
            for _ in 0..=c3 {
                let mut d = p357;
                for _ in 0..=c2 {
                    if d <= root && d > best {
                        best = d;
                    }

                    if let Some(next) = d.checked_mul(2) {
                        d = next;
                    } else {
                        break;
                    }
                }

                if let Some(next) = p357.checked_mul(3) {
                    p357 = next;
                } else {
                    break;
                }
            }

            if let Some(next) = p57.checked_mul(5) {
                p57 = next;
            } else {
                break;
            }
        }

        if let Some(next) = p7.checked_mul(7) {
            p7 = next;
        } else {
            break;
        }
    }

    let n2 = n / best;
    if best >= 8 && n2 >= 8 {
        Some((best, n2))
    } else {
        None
    }
}

fn build_stockham_stages<F: Float>(len: usize, radices: &[Radix]) -> Vec<StockhamStage<F>> {
    let mut stages = Vec::with_capacity(radices.len());
    let mut m = 1usize;

    for &radix in radices {
        let r = radix.factor();
        let rm = r * m;
        let q = len / rm;
        let tw_count = (r - 1) * m;

        let mut twiddles = Vec::with_capacity(tw_count);
        if q == 1 {
            // Contiguous t-major layout so final-stage SIMD kernels stream twiddles with unit stride.
            for t in 1..r {
                for j in 0..m {
                    twiddles.push(twiddle(t * j, rm, false));
                }
            }
        } else {
            for j in 0..m {
                for t in 1..r {
                    twiddles.push(twiddle(t * j, rm, false));
                }
            }
        }

        stages.push(StockhamStage {
            radix,
            m,
            q,
            twiddles,
        });
        m = rm;
    }

    stages
}

fn build_four_step<F: Float>(n1: usize, n2: usize) -> Result<FourStepData<F>, FftError> {
    let len = n1.checked_mul(n2).ok_or(FftError::SizeOverflow)?;
    let s1_aos = padded_trans_stride(n1);
    let s2_aos = padded_trans_stride(n2);
    let _ = n2.checked_mul(s1_aos).ok_or(FftError::SizeOverflow)?;
    let _ = n1.checked_mul(s2_aos).ok_or(FftError::SizeOverflow)?;
    let _ = four_step_aos_panel_width::<F>(n1, n2)
        .checked_mul(s1_aos)
        .ok_or(FftError::SizeOverflow)?;

    let s1_real = padded_real_stride::<F>(n1);
    let s2_real = padded_real_stride::<F>(n2);
    let _ = n1.checked_mul(s2_real).ok_or(FftError::SizeOverflow)?;
    let _ = four_step_split_panel_width::<F>(n1, n2)
        .checked_mul(s1_real)
        .ok_or(FftError::SizeOverflow)?;

    let plan1 = Box::new(FftPlan::<F>::new(n1)?);
    let plan2 = Box::new(FftPlan::<F>::new(n2)?);

    let mut twiddles = Vec::with_capacity(len);
    for i2 in 0..n2 {
        for k1 in 0..n1 {
            let prod = (i2 as u128 * k1 as u128) % (len as u128);
            twiddles.push(twiddle(prod as usize, len, false));
        }
    }

    Ok(FourStepData {
        n1,
        n2,
        plan1,
        plan2,
        twiddles,
    })
}

fn build_vfft_twiddles<F: Float>(n: usize) -> Vec<Complex<F>> {
    match n {
        16 => Vec::new(),
        32 => build_fixed_32_twiddles().to_vec(),
        64 => build_fixed_64_twiddles().to_vec(),
        128 => build_fixed_128_twiddles().to_vec(),
        _ => unreachable!(),
    }
}

fn build_vertical_four_step<F: Float>(n1: usize, n2: usize) -> VerticalFourStepData<F> {
    let len = n1 * n2;
    let tw1 = build_vfft_twiddles(n1);
    let tw2 = build_vfft_twiddles(n2);

    let tw_inter_im_off = split_plane_len(len);
    let mut tw_inter_soa = vec![F::ZERO; tw_inter_im_off + len];
    for k1 in 0..n1 {
        for i2 in 0..n2 {
            let idx = k1 * n2 + i2;
            let w = twiddle(k1 * i2, len, false);
            tw_inter_soa[idx] = w.re;
            tw_inter_soa[tw_inter_im_off + idx] = w.im;
        }
    }

    VerticalFourStepData {
        n1,
        n2,
        tw1,
        tw2,
        tw_inter_soa,
        tw_inter_im_off,
    }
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

fn is_prime(n: usize) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) {
        return false;
    }

    let mut d = 5usize;
    while d * d <= n {
        if n.is_multiple_of(d) || n.is_multiple_of(d + 2) {
            return false;
        }
        d += 6;
    }

    true
}

fn mod_pow(base: usize, mut exp: usize, modulus: usize) -> usize {
    let m = modulus as u128;
    let mut b = (base as u128) % m;
    let mut acc = 1u128;

    while exp > 0 {
        if exp & 1 == 1 {
            acc = (acc * b) % m;
        }
        b = (b * b) % m;
        exp >>= 1;
    }

    acc as usize
}

fn primitive_root(p: usize) -> usize {
    let phi = p - 1;
    let mut factors = Vec::new();
    let mut rem = phi;
    let mut d = 2usize;

    while d * d <= rem {
        if rem.is_multiple_of(d) {
            factors.push(d);
            while rem.is_multiple_of(d) {
                rem /= d;
            }
        }
        d += 1;
    }

    if rem > 1 {
        factors.push(rem);
    }

    'cand: for g in 2..p {
        for &q in &factors {
            if mod_pow(g, phi / q, p) == 1 {
                continue 'cand;
            }
        }
        return g;
    }

    unreachable!("every prime p >= 3 has a primitive root");
}

fn build_rader<F: Float>(p: usize) -> Result<RaderData<F>, FftError> {
    let m = p - 1;
    let g = primitive_root(p);

    let mut out_perm = Vec::with_capacity(m);
    let mut cur = 1usize;
    for _ in 0..m {
        out_perm.push(cur);
        cur = (cur * g) % p;
    }

    let mut in_perm = Vec::with_capacity(m);
    for q in 0..m {
        in_perm.push(out_perm[(m - q) % m]);
    }

    // Compute convolution kernels in f64 at plan time for maximal accuracy.
    let inner_f64 = FftPlan::<f64>::new(m)?;
    let inv_m = 1.0 / (m as f64);

    let mut h_fwd: Vec<Complex<f64>> = out_perm
        .iter()
        .map(|&r| twiddle::<f64>(r, p, false))
        .collect();
    let mut h_inv: Vec<Complex<f64>> = out_perm
        .iter()
        .map(|&r| twiddle::<f64>(r, p, true))
        .collect();
    inner_f64.forward_in_place(&mut h_fwd)?;
    inner_f64.forward_in_place(&mut h_inv)?;

    let kernel_fwd: Vec<Complex<F>> = h_fwd
        .into_iter()
        .map(|z| Complex::new(F::from_f64(z.re * inv_m), F::from_f64(z.im * inv_m)))
        .collect();
    let kernel_inv: Vec<Complex<F>> = h_inv
        .into_iter()
        .map(|z| Complex::new(F::from_f64(z.re * inv_m), F::from_f64(z.im * inv_m)))
        .collect();

    let inner = FftPlan::<F>::new(m)?;

    Ok(RaderData {
        in_perm,
        out_perm,
        kernel_fwd,
        kernel_inv,
        inner: Box::new(inner),
    })
}

/// Padded plane stride for split-complex Stockham/DIF/V4S scratch avoiding 4 KiB L1d aliasing
/// between the real and imaginary planes (including `512` `f64` = `4096 B`!).
#[inline]
const fn split_plane_len(len: usize) -> usize {
    if len >= 256 && len.is_multiple_of(256) {
        len + 32
    } else {
        len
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
const fn dif_padded_stride_real<F: Float>(m: usize) -> usize {
    let pad = if size_of::<F>() == 4 { 16 } else { 8 };
    if m >= 256 && m.is_multiple_of(64) {
        m + pad
    } else {
        m
    }
}

/// Build a cache-blocked recursive DIF radix-4 or radix-8 split for medium L1/L2-resident smooth
/// lengths below [`FOUR_STEP_SMOOTH_THRESHOLD`] so each contiguous sub-FFT stays hot inside
/// Zen 5's 48 KiB L1d / 1 MiB L2 with zero power-of-two conflict misses.
fn try_build_dif_split<F: Float>(len: usize) -> Result<Option<DifSplitData<F>>, FftError> {
    if !(4_096..four_step_smooth_threshold::<F>()).contains(&len) {
        return Ok(None);
    }

    let radix = if len.is_multiple_of(4) && len / 4 <= 2_048 {
        4
    } else if len.is_multiple_of(8) {
        8
    } else if len.is_multiple_of(4) {
        4
    } else {
        return Ok(None);
    };

    let m = len / radix;
    let sub = Box::new(FftPlan::<F>::new(m)?);

    let mut twiddles = Vec::with_capacity((radix - 1) * m);
    for p in 1..radix {
        for j in 0..m {
            twiddles.push(twiddle(p * j, len, false));
        }
    }

    Ok(Some(DifSplitData {
        radix,
        m,
        sub,
        twiddles,
    }))
}

fn build_fixed_32_twiddles<F: Float>() -> Box<[Complex<F>; 24]> {
    let mut tw = [Complex::new(F::ONE, F::ZERO); 24];

    for k1 in 1..4 {
        for n2 in 0..8 {
            tw[(k1 - 1) * 8 + n2] = twiddle(k1 * n2, 32, false);
        }
    }

    Box::new(tw)
}

fn build_fixed_64_twiddles<F: Float>() -> Box<[Complex<F>; 56]> {
    let mut tw = [Complex::new(F::ONE, F::ZERO); 56];

    for k1 in 1..8 {
        for n2 in 0..8 {
            tw[(k1 - 1) * 8 + n2] = twiddle(k1 * n2, 64, false);
        }
    }

    Box::new(tw)
}

fn build_fixed_128_twiddles<F: Float>() -> Box<[Complex<F>; 112]> {
    let mut tw = [Complex::new(F::ONE, F::ZERO); 112];

    for k1 in 1..8 {
        for n2 in 0..16 {
            tw[(k1 - 1) * 16 + n2] = twiddle(k1 * n2, 128, false);
        }
    }

    Box::new(tw)
}

impl<F: Float> FftPlan<F> {
    /// Construct a reusable 1D FFT plan for length `len >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] when `len == 0`.
    pub fn new(len: usize) -> Result<Self, FftError> {
        if len == 0 {
            return Err(FftError::ZeroLength);
        }

        let fixed_kind = match len {
            1 => Some(PlanKind::Trivial),
            2 => Some(PlanKind::Fixed2),
            3 => Some(PlanKind::Fixed3),
            4 => Some(PlanKind::Fixed4),
            5 => Some(PlanKind::Fixed5),
            7 => Some(PlanKind::Fixed7),
            8 => Some(PlanKind::Fixed8),
            16 => Some(PlanKind::Fixed16),
            32 => Some(PlanKind::Fixed32 {
                twiddles: build_fixed_32_twiddles(),
            }),
            64 => Some(PlanKind::Fixed64 {
                twiddles: build_fixed_64_twiddles(),
            }),
            128 => Some(PlanKind::Fixed128 {
                twiddles: build_fixed_128_twiddles(),
            }),
            _ => None,
        };

        if let Some(kind) = fixed_kind {
            return Ok(Self { len, kind });
        }

        if kernels::generated::supports_generated_codelet(len) {
            return Ok(Self {
                len,
                kind: PlanKind::GeneratedCodelet,
            });
        }

        if let Some((n1, n2)) = vertical_four_step_factors::<F>(len) {
            return Ok(Self {
                len,
                kind: PlanKind::VerticalFourStep(build_vertical_four_step(n1, n2)),
            });
        }

        if len >= four_step_smooth_threshold::<F>()
            && let Some((n1, n2)) = split_four_step_smooth(len)
        {
            return Ok(Self {
                len,
                kind: PlanKind::FourStep(build_four_step(n1, n2)?),
            });
        }

        if let Some(radices) = factor_7_smooth(len) {
            if let Some(split) = try_build_dif_split(len)? {
                return Ok(Self {
                    len,
                    kind: PlanKind::DifSplit(split),
                });
            }

            let stages = build_stockham_stages(len, &radices);
            return Ok(Self {
                len,
                kind: PlanKind::Stockham(stages),
            });
        }

        // General composite lengths: split into smooth and/or prime factors via 4-step Cooley–Tukey
        // instead of falling back to full-length Bluestein.
        if let Some((n1, n2)) = split_composite(len) {
            return Ok(Self {
                len,
                kind: PlanKind::FourStep(build_four_step(n1, n2)?),
            });
        }

        // Small primes where `p - 1` is 7-smooth execute via Rader's algorithm without zero padding.
        if (11..=257).contains(&len) && is_prime(len) && factor_7_smooth(len - 1).is_some() {
            let rader = build_rader(len)?;
            return Ok(Self {
                len,
                kind: PlanKind::Rader(rader),
            });
        }

        // General prime length: Bluestein's algorithm over the smallest 7-smooth length >= 2*len - 1.
        // Precompute the convolution kernel in `f64` at plan time for maximal `f32` and `f64` accuracy.
        let min_conv = len
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;
        let fft_len = next_fast_len(min_conv);
        if fft_len < min_conv || fft_len == usize::MAX {
            return Err(FftError::SizeOverflow);
        }

        let inner = Self::new(fft_len)?;
        let chirp_f64: Vec<Complex<f64>> =
            (0..len).map(|n| bluestein_chirp::<f64>(n, len)).collect();
        let chirp: Vec<Complex<F>> = chirp_f64
            .iter()
            .map(|z| Complex::new(F::from_f64(z.re), F::from_f64(z.im)))
            .collect();

        let inner_f64 = FftPlan::<f64>::new(fft_len)?;
        let mut kernel_f64 = vec![Complex::new(0.0_f64, 0.0_f64); fft_len];
        kernel_f64[0] = Complex::new(1.0, 0.0);

        for m in 1..len {
            let c = chirp_f64[m].conj();
            kernel_f64[m] = c;
            kernel_f64[fft_len - m] = c;
        }

        inner_f64.forward_in_place(&mut kernel_f64)?;
        let inv_m = 1.0 / (fft_len as f64);
        let kernel: Vec<Complex<F>> = kernel_f64
            .into_iter()
            .map(|slot| Complex::new(F::from_f64(slot.re * inv_m), F::from_f64(slot.im * inv_m)))
            .collect();

        Ok(Self {
            len,
            kind: PlanKind::Bluestein(BluesteinData {
                fft_len,
                chirp,
                kernel_fft_scaled: kernel,
                inner: Box::new(inner),
            }),
        })
    }

    /// Construct a 1D FFT plan for length `len` using a pre-recorded [`FftWisdom`] table.
    ///
    /// If `wisdom` contains a valid strategy for `(F, len)`, that strategy is instantiated
    /// directly with zero benchmarking overhead; otherwise falls back to [`Self::new`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] when `len == 0`, or [`FftError::SizeOverflow`] if
    /// internal dimensions overflow `usize`.
    pub fn with_wisdom(len: usize, wisdom: &FftWisdom) -> Result<Self, FftError> {
        if len == 0 {
            return Err(FftError::ZeroLength);
        }

        if let Some(entry) = wisdom.get::<F>(len)
            && let Ok(plan) = Self::from_strategy(len, &entry.strategy)
        {
            return Ok(plan);
        }

        Self::new(len)
    }

    /// Construct a 1D FFT plan for length `len` at the requested [`PlanEffort`], consulting
    /// and updating `wisdom`.
    ///
    /// - If `wisdom` already holds a valid entry for `(F, len)`, it is reused immediately
    ///   without re-benchmarking.
    /// - Under [`PlanEffort::Estimate`], selects the built-in heuristic strategy and records it.
    /// - Under [`PlanEffort::Measure`] or [`PlanEffort::Patient`], empirically benchmarks all
    ///   candidate decompositions on the host CPU, records the fastest strategy and AoS/SoA
    ///   preference into `wisdom`, and returns the winning plan.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] when `len == 0`, or [`FftError::SizeOverflow`] if
    /// internal dimensions overflow `usize`.
    #[cfg(feature = "std")]
    pub fn new_with_effort(
        len: usize,
        effort: PlanEffort,
        wisdom: &mut FftWisdom,
    ) -> Result<Self, FftError> {
        if len == 0 {
            return Err(FftError::ZeroLength);
        }

        if let Some(entry) = wisdom.get::<F>(len)
            && let Ok(plan) = Self::from_strategy(len, &entry.strategy)
        {
            return Ok(plan);
        }

        if effort == PlanEffort::Estimate {
            let plan = Self::new(len)?;
            wisdom.insert(WisdomEntry {
                len,
                precision: WisdomPrecision::of::<F>(),
                strategy: plan.current_strategy(),
                prefer_split: false,
                measured_ns: 0,
            });
            return Ok(plan);
        }

        let candidates = Self::candidate_strategies(len, effort);
        let target_ns: u128 = match effort {
            PlanEffort::Estimate => 0,
            PlanEffort::Measure => 120_000,
            PlanEffort::Patient => 300_000,
        };

        let mut best_plan: Option<Self> = None;
        let mut best_strategy: Option<PlanStrategy> = None;
        let mut best_ns = u64::MAX;

        for strategy in candidates {
            let Ok(cand) = Self::from_strategy(len, &strategy) else {
                continue;
            };

            let ns = benchmark_plan_aos(&cand, target_ns);
            if ns < best_ns || best_plan.is_none() {
                best_ns = ns;
                best_plan = Some(cand);
                best_strategy = Some(strategy);
            }
        }

        let winner = match best_plan {
            Some(p) => p,
            None => Self::new(len)?,
        };
        let strategy = best_strategy.unwrap_or_else(|| winner.current_strategy());
        let split_ns = benchmark_plan_soa(&winner, target_ns);
        let prefer_split = split_ns < best_ns;
        let measured_ns = best_ns.min(split_ns);

        wisdom.insert(WisdomEntry {
            len,
            precision: WisdomPrecision::of::<F>(),
            strategy,
            prefer_split,
            measured_ns,
        });

        Ok(winner)
    }

    /// Return the [`PlanStrategy`] descriptor corresponding to this plan's active backend.
    #[must_use]
    pub fn strategy(&self) -> PlanStrategy {
        self.current_strategy()
    }

    fn current_strategy(&self) -> PlanStrategy {
        match &self.kind {
            PlanKind::Trivial
            | PlanKind::Fixed2
            | PlanKind::Fixed3
            | PlanKind::Fixed4
            | PlanKind::Fixed5
            | PlanKind::Fixed7
            | PlanKind::Fixed8
            | PlanKind::Fixed16
            | PlanKind::Fixed32 { .. }
            | PlanKind::Fixed64 { .. }
            | PlanKind::Fixed128 { .. } => PlanStrategy::FixedCodelet,
            PlanKind::GeneratedCodelet => PlanStrategy::GeneratedCodelet,
            PlanKind::VerticalFourStep(v) => PlanStrategy::VerticalFourStep { n1: v.n1, n2: v.n2 },
            PlanKind::Stockham(stages) => PlanStrategy::Stockham {
                radices: stages.iter().map(|s| s.radix.factor() as u8).collect(),
            },
            PlanKind::DifSplit(d) => PlanStrategy::DifSplit { radix: d.radix },
            PlanKind::FourStep(fs) => PlanStrategy::FourStep {
                n1: fs.n1,
                n2: fs.n2,
            },
            PlanKind::Rader(_) => PlanStrategy::Rader,
            PlanKind::Bluestein(_) => PlanStrategy::Bluestein,
        }
    }

    fn from_strategy(len: usize, strategy: &PlanStrategy) -> Result<Self, FftError> {
        if len == 0 {
            return Err(FftError::ZeroLength);
        }

        match strategy {
            PlanStrategy::FixedCodelet => {
                let fixed_kind = match len {
                    1 => PlanKind::Trivial,
                    2 => PlanKind::Fixed2,
                    3 => PlanKind::Fixed3,
                    4 => PlanKind::Fixed4,
                    5 => PlanKind::Fixed5,
                    7 => PlanKind::Fixed7,
                    8 => PlanKind::Fixed8,
                    16 => PlanKind::Fixed16,
                    32 => PlanKind::Fixed32 {
                        twiddles: build_fixed_32_twiddles(),
                    },
                    64 => PlanKind::Fixed64 {
                        twiddles: build_fixed_64_twiddles(),
                    },
                    128 => PlanKind::Fixed128 {
                        twiddles: build_fixed_128_twiddles(),
                    },
                    _ => {
                        return Err(FftError::InvalidParameter {
                            message: alloc::format!("no fixed codelet for length {len}"),
                        });
                    }
                };
                Ok(Self {
                    len,
                    kind: fixed_kind,
                })
            }

            PlanStrategy::GeneratedCodelet => {
                if kernels::generated::supports_generated_codelet(len) {
                    Ok(Self {
                        len,
                        kind: PlanKind::GeneratedCodelet,
                    })
                } else {
                    Err(FftError::InvalidParameter {
                        message: alloc::format!("no generated codelet for length {len}"),
                    })
                }
            }

            PlanStrategy::VerticalFourStep { n1, n2 } => {
                let valid = valid_vertical_four_step_factors::<F>(len) == Some((*n1, *n2));
                if !valid {
                    return Err(FftError::InvalidParameter {
                        message: alloc::format!(
                            "invalid vertical four-step factors ({n1}, {n2}) for length {len}"
                        ),
                    });
                }

                Ok(Self {
                    len,
                    kind: PlanKind::VerticalFourStep(build_vertical_four_step(*n1, *n2)),
                })
            }

            PlanStrategy::Stockham { radices } => {
                if radices.is_empty() {
                    return Err(FftError::InvalidParameter {
                        message: "Stockham radix list must be non-empty".into(),
                    });
                }

                let mut parsed = Vec::with_capacity(radices.len());
                let mut prod = 1usize;

                for &r in radices {
                    let rad = match r {
                        2 => Radix::R2,
                        3 => Radix::R3,
                        4 => Radix::R4,
                        5 => Radix::R5,
                        7 => Radix::R7,
                        8 => Radix::R8,
                        16 => Radix::R16,
                        _ => {
                            return Err(FftError::InvalidParameter {
                                message: alloc::format!("unsupported Stockham radix {r}"),
                            });
                        }
                    };
                    prod = prod
                        .checked_mul(rad.factor())
                        .ok_or(FftError::SizeOverflow)?;
                    parsed.push(rad);
                }

                if prod != len {
                    return Err(FftError::InvalidParameter {
                        message: alloc::format!(
                            "Stockham radix product {prod} does not match length {len}"
                        ),
                    });
                }

                Ok(Self {
                    len,
                    kind: PlanKind::Stockham(build_stockham_stages(len, &parsed)),
                })
            }

            PlanStrategy::DifSplit { radix } => {
                if (*radix != 4 && *radix != 8) || !len.is_multiple_of(*radix) || len / *radix < 16
                {
                    return Err(FftError::InvalidParameter {
                        message: alloc::format!("invalid DIF split radix {radix} for length {len}"),
                    });
                }

                let m = len / *radix;
                let sub = Box::new(Self::new(m)?);
                let mut twiddles = Vec::with_capacity((*radix - 1) * m);

                for p in 1..*radix {
                    for j in 0..m {
                        twiddles.push(twiddle(p * j, len, false));
                    }
                }

                Ok(Self {
                    len,
                    kind: PlanKind::DifSplit(DifSplitData {
                        radix: *radix,
                        m,
                        sub,
                        twiddles,
                    }),
                })
            }

            PlanStrategy::FourStep { n1, n2 } => {
                if *n1 < 2 || *n2 < 2 || n1.checked_mul(*n2) != Some(len) {
                    return Err(FftError::InvalidParameter {
                        message: alloc::format!(
                            "invalid 4-step factors ({n1}, {n2}) for length {len}"
                        ),
                    });
                }

                Ok(Self {
                    len,
                    kind: PlanKind::FourStep(build_four_step(*n1, *n2)?),
                })
            }

            PlanStrategy::Rader => {
                if len < 3 || !is_prime(len) || factor_7_smooth(len - 1).is_none() {
                    return Err(FftError::InvalidParameter {
                        message: alloc::format!("Rader algorithm not applicable to length {len}"),
                    });
                }

                Ok(Self {
                    len,
                    kind: PlanKind::Rader(build_rader(len)?),
                })
            }

            PlanStrategy::Bluestein => Self::build_bluestein_plan(len),
        }
    }

    fn build_bluestein_plan(len: usize) -> Result<Self, FftError> {
        let min_conv = len
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;
        let fft_len = next_fast_len(min_conv);
        if fft_len < min_conv || fft_len == usize::MAX {
            return Err(FftError::SizeOverflow);
        }

        let inner = Self::new(fft_len)?;
        let chirp_f64: Vec<Complex<f64>> =
            (0..len).map(|n| bluestein_chirp::<f64>(n, len)).collect();
        let chirp: Vec<Complex<F>> = chirp_f64
            .iter()
            .map(|z| Complex::new(F::from_f64(z.re), F::from_f64(z.im)))
            .collect();

        let inner_f64 = FftPlan::<f64>::new(fft_len)?;
        let mut kernel_f64 = vec![Complex::new(0.0_f64, 0.0_f64); fft_len];
        kernel_f64[0] = Complex::new(1.0, 0.0);

        for m in 1..len {
            let c = chirp_f64[m].conj();
            kernel_f64[m] = c;
            kernel_f64[fft_len - m] = c;
        }

        inner_f64.forward_in_place(&mut kernel_f64)?;
        let inv_m = 1.0 / (fft_len as f64);
        let kernel: Vec<Complex<F>> = kernel_f64
            .into_iter()
            .map(|slot| Complex::new(F::from_f64(slot.re * inv_m), F::from_f64(slot.im * inv_m)))
            .collect();

        Ok(Self {
            len,
            kind: PlanKind::Bluestein(BluesteinData {
                fft_len,
                chirp,
                kernel_fft_scaled: kernel,
                inner: Box::new(inner),
            }),
        })
    }

    #[cfg(feature = "std")]
    fn candidate_strategies(len: usize, effort: PlanEffort) -> Vec<PlanStrategy> {
        let mut out = Vec::new();
        let push_unique = |list: &mut Vec<PlanStrategy>, strat: PlanStrategy| {
            if !list.contains(&strat) {
                list.push(strat);
            }
        };

        if matches!(len, 1 | 2 | 3 | 4 | 5 | 7 | 8 | 16 | 32 | 64 | 128) {
            push_unique(&mut out, PlanStrategy::FixedCodelet);
        }

        if kernels::generated::supports_generated_codelet(len) {
            push_unique(&mut out, PlanStrategy::GeneratedCodelet);
        }

        if let Some((n1, n2)) = vertical_four_step_factors::<F>(len) {
            push_unique(&mut out, PlanStrategy::VerticalFourStep { n1, n2 });
        }

        if let Some(default_rad) = factor_7_smooth(len) {
            let default_u8: Vec<u8> = default_rad.iter().map(|r| r.factor() as u8).collect();
            push_unique(
                &mut out,
                PlanStrategy::Stockham {
                    radices: default_u8,
                },
            );

            // Alternative radix-4-biased and radix-16-biased Stockham orderings for powers of 2
            if let Some(alt_r4) = factor_7_smooth_r4(len) {
                push_unique(&mut out, PlanStrategy::Stockham { radices: alt_r4 });
            }

            if effort == PlanEffort::Patient
                && let Some(alt_r16) = factor_7_smooth_r16(len)
            {
                push_unique(&mut out, PlanStrategy::Stockham { radices: alt_r16 });
            }

            if len >= 2048 {
                if len.is_multiple_of(4) && len / 4 >= 16 {
                    push_unique(&mut out, PlanStrategy::DifSplit { radix: 4 });
                }
                if len.is_multiple_of(8) && len / 8 >= 16 {
                    push_unique(&mut out, PlanStrategy::DifSplit { radix: 8 });
                }
            }

            if len >= 1024
                && let Some((n1, n2)) = split_four_step_smooth(len)
            {
                push_unique(&mut out, PlanStrategy::FourStep { n1, n2 });

                if effort == PlanEffort::Patient {
                    if n1 != n2 {
                        push_unique(&mut out, PlanStrategy::FourStep { n1: n2, n2: n1 });
                    }
                    if n1.is_multiple_of(2) && n1 / 2 >= 16 {
                        push_unique(
                            &mut out,
                            PlanStrategy::FourStep {
                                n1: n1 / 2,
                                n2: n2 * 2,
                            },
                        );
                    }
                    if n2.is_multiple_of(2) && n2 / 2 >= 16 {
                        push_unique(
                            &mut out,
                            PlanStrategy::FourStep {
                                n1: n1 * 2,
                                n2: n2 / 2,
                            },
                        );
                    }
                }
            }
        } else if let Some((n1, n2)) = split_composite(len) {
            push_unique(&mut out, PlanStrategy::FourStep { n1, n2 });

            if effort == PlanEffort::Patient && n1 != n2 {
                push_unique(&mut out, PlanStrategy::FourStep { n1: n2, n2: n1 });
            }
        } else {
            if (11..=257).contains(&len) && is_prime(len) && factor_7_smooth(len - 1).is_some() {
                push_unique(&mut out, PlanStrategy::Rader);
            }
            if len >= 2 {
                push_unique(&mut out, PlanStrategy::Bluestein);
            }
        }

        out
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always `false` since valid plans have `len >= 1`.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Internal decomposition accessor for `furrier-parallel`'s multi-threaded 4-step 1D FFT.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn four_step_view(&self) -> Option<FourStepView<'_, F>> {
        match &self.kind {
            PlanKind::FourStep(fs) => Some(FourStepView {
                n1: fs.n1,
                n2: fs.n2,
                plan1: &fs.plan1,
                plan2: &fs.plan2,
                twiddles: &fs.twiddles,
            }),
            _ => None,
        }
    }

    /// Internal decomposition accessor for `furrier-parallel`'s multi-threaded DIF-split 1D FFT.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn dif_split_view(&self) -> Option<DifSplitView<'_, F>> {
        match &self.kind {
            PlanKind::DifSplit(d) => Some(DifSplitView {
                radix: d.radix,
                m: d.m,
                sub: &d.sub,
                twiddles: &d.twiddles,
            }),
            _ => None,
        }
    }

    /// Internal decomposition accessor for `furrier-parallel`'s multi-threaded Bluestein 1D FFT.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn bluestein_view(&self) -> Option<BluesteinView<'_, F>> {
        match &self.kind {
            PlanKind::Bluestein(b) => Some(BluesteinView {
                fft_len: b.fft_len,
                chirp: &b.chirp,
                kernel_fft_scaled: &b.kernel_fft_scaled,
                inner: &b.inner,
            }),
            _ => None,
        }
    }

    /// Estimated heap memory footprint of this plan in bytes (used for byte-budgeted caching).
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        let own = size_of::<Self>();
        let elem = size_of::<Complex<F>>();

        match &self.kind {
            PlanKind::Trivial
            | PlanKind::Fixed2
            | PlanKind::Fixed3
            | PlanKind::Fixed4
            | PlanKind::Fixed5
            | PlanKind::Fixed7
            | PlanKind::Fixed8
            | PlanKind::Fixed16
            | PlanKind::GeneratedCodelet => own,
            PlanKind::Fixed32 { .. } => own + 24 * elem,
            PlanKind::Fixed64 { .. } => own + 56 * elem,
            PlanKind::Fixed128 { .. } => own + 112 * elem,
            PlanKind::VerticalFourStep(v) => {
                own + (v.tw1.len() + v.tw2.len()) * elem + v.tw_inter_soa.len() * size_of::<F>()
            }
            PlanKind::Stockham(stages) => {
                own + stages
                    .iter()
                    .map(|s| size_of::<StockhamStage<F>>() + s.twiddles.len() * elem)
                    .sum::<usize>()
            }
            PlanKind::DifSplit(d) => own + d.twiddles.len() * elem + d.sub.estimated_bytes(),
            PlanKind::FourStep(fs) => {
                own + fs.twiddles.len() * elem
                    + fs.plan1.estimated_bytes()
                    + fs.plan2.estimated_bytes()
            }
            PlanKind::Rader(r) => {
                own + (r.in_perm.len() + r.out_perm.len()) * size_of::<usize>()
                    + (r.kernel_fwd.len() + r.kernel_inv.len()) * elem
                    + r.inner.estimated_bytes()
            }
            PlanKind::Bluestein(b) => {
                own + (b.chirp.len() + b.kernel_fft_scaled.len()) * elem + b.inner.estimated_bytes()
            }
        }
    }

    /// Scratch memory requirement for zero-allocation execution on a [`MemStack`].
    #[must_use]
    #[inline]
    pub fn scratch_req(&self) -> StackReq {
        match &self.kind {
            PlanKind::Trivial
            | PlanKind::Fixed2
            | PlanKind::Fixed3
            | PlanKind::Fixed4
            | PlanKind::Fixed5
            | PlanKind::Fixed7
            | PlanKind::Fixed8
            | PlanKind::Fixed16
            | PlanKind::Fixed32 { .. }
            | PlanKind::Fixed64 { .. }
            | PlanKind::Fixed128 { .. }
            | PlanKind::GeneratedCodelet => StackReq::EMPTY,
            PlanKind::VerticalFourStep(v) => {
                let s_stride = vertical_s_stride::<F>(v.n2);
                let elems = v.n1 * s_stride;
                let plane = split_plane_len(elems);
                StackReq::new::<F>(plane).and(StackReq::new::<F>(elems))
            }
            PlanKind::Stockham(_) => StackReq::new::<Complex<F>>(self.len),
            PlanKind::DifSplit(d) => {
                let stride = dif_padded_stride(d.m);
                StackReq::new::<Complex<F>>(d.radix * stride).and(d.sub.scratch_req())
            }
            PlanKind::FourStep(fs) => {
                let mid_elems = fs.n1 * padded_trans_stride(fs.n2);
                let panel_elems =
                    four_step_aos_panel_width::<F>(fs.n1, fs.n2) * padded_trans_stride(fs.n1);
                StackReq::new::<Complex<F>>(mid_elems)
                    .and(StackReq::new::<Complex<F>>(panel_elems))
                    .and(StackReq::any_of(&[
                        fs.plan1.scratch_req(),
                        fs.plan2.scratch_req(),
                    ]))
            }
            PlanKind::Rader(r) => {
                StackReq::new::<Complex<F>>(self.len - 1).and(r.inner.scratch_req())
            }
            PlanKind::Bluestein(b) => {
                StackReq::new::<Complex<F>>(b.fft_len).and(b.inner.scratch_req())
            }
        }
    }

    /// Internal twiddle accessor for direct vertical 32-point 2D column FFTs.
    #[inline]
    pub(crate) fn fixed_32_twiddles(&self) -> Option<&[Complex<F>; 24]> {
        match &self.kind {
            PlanKind::Fixed32 { twiddles } => Some(twiddles),
            _ => None,
        }
    }

    /// Internal twiddle accessor for direct vertical 64-point 2D column FFTs.
    #[inline]
    pub(crate) fn fixed_64_twiddles(&self) -> Option<&[Complex<F>; 56]> {
        match &self.kind {
            PlanKind::Fixed64 { twiddles } => Some(twiddles),
            _ => None,
        }
    }

    /// Internal twiddle accessor for fused 256-point real FFT codelets.
    #[inline]
    pub(crate) fn fixed_128_twiddles(&self) -> Option<&[Complex<F>; 112]> {
        match &self.kind {
            PlanKind::Fixed128 { twiddles } => Some(twiddles),
            _ => None,
        }
    }

    /// Execute without re-checking buffer length or stack capacity (internal hot path).
    #[inline]
    pub(crate) fn process_unchecked(
        &self,
        buffer: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) {
        self.process_scaled_unchecked(buffer, direction, None, stack);
    }

    /// Execute with optional fused output scaling (`scale = Some(1/N)` for normalized inverse).
    #[inline]
    pub(crate) fn process_scaled_unchecked(
        &self,
        buffer: &mut [Complex<F>],
        direction: Direction,
        scale: Option<F>,
        stack: &mut MemStack,
    ) {
        let inverse = direction == Direction::Inverse;

        match &self.kind {
            PlanKind::Trivial => {}
            PlanKind::Fixed2 => kernels::codelets::fft_2(buffer),
            PlanKind::Fixed3 => kernels::codelets::fft_3(buffer, inverse),
            PlanKind::Fixed4 => kernels::codelets::fft_4(buffer, inverse),
            PlanKind::Fixed5 => kernels::codelets::fft_5(buffer, inverse),
            PlanKind::Fixed7 => kernels::codelets::fft_7(buffer, inverse),
            PlanKind::Fixed8 => kernels::codelets::fft_8(buffer, inverse),
            PlanKind::Fixed16 => kernels::codelets::fft_16(buffer, inverse),
            PlanKind::Fixed32 { twiddles } => kernels::codelets::fft_32(buffer, twiddles, inverse),
            PlanKind::Fixed64 { twiddles } => kernels::codelets::fft_64(buffer, twiddles, inverse),
            PlanKind::Fixed128 { twiddles } => {
                kernels::codelets::fft_128(buffer, twiddles, inverse)
            }
            PlanKind::GeneratedCodelet => kernels::generated::exec_generated_aos(buffer, inverse),
            PlanKind::VerticalFourStep(v) => {
                run_vertical_four_step_aos_in_place(v, buffer, inverse, scale, stack);
                return;
            }
            PlanKind::Stockham(stages) => {
                let (scratch, _) = stack.make_uninit::<Complex<F>>(self.len);
                run_stockham_in_place(stages, buffer, scratch, inverse);
            }
            PlanKind::DifSplit(d) => {
                run_dif_split_in_place(d, buffer, direction, scale, stack);
                return;
            }
            PlanKind::FourStep(fs) => {
                run_four_step_aos(fs, None, buffer, direction, scale, stack);
                return;
            }
            PlanKind::Rader(r) => {
                run_rader_in_place(r, buffer, inverse, stack);
            }
            PlanKind::Bluestein(b) => {
                run_bluestein_in_place(b, buffer, inverse, stack);
            }
        }

        if let Some(s) = scale {
            kernels::scale_slice(buffer, s);
        }
    }

    /// Execute an in-place forward or inverse transform using caller-owned scratch.
    ///
    /// Performs zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn process_with_stack(
        &self,
        buffer: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if buffer.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buffer.len(),
            });
        }

        let req = self.scratch_req();
        check_stack(stack, req)?;

        self.process_unchecked(buffer, direction, stack);
        Ok(())
    }

    /// Execute an in-place forward transform using caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    #[inline]
    pub fn forward_with_stack(
        &self,
        buffer: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_with_stack(buffer, Direction::Forward, stack)
    }

    /// Execute an unnormalized in-place inverse transform using caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    #[inline]
    pub fn inverse_with_stack(
        &self,
        buffer: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_with_stack(buffer, Direction::Inverse, stack)
    }

    /// Execute an in-place inverse transform scaled by `1 / N` using caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn inverse_normalized_with_stack(
        &self,
        buffer: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if buffer.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buffer.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let scale = F::from_f64(1.0 / (self.len as f64));
        self.process_scaled_unchecked(buffer, Direction::Inverse, Some(scale), stack);
        Ok(())
    }

    /// Scratch requirement for [`Self::process_strided_with_stack`] when `elem_stride > 1`.
    #[must_use]
    #[inline]
    pub fn strided_scratch_req(&self) -> StackReq {
        StackReq::new::<Complex<F>>(self.len).and(self.scratch_req())
    }

    /// Execute an in-place transform across `batch` contiguous length-`N` slices using one stack.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::BatchLengthMismatch`] if `buffer.len()` is not a multiple of
    /// `self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot satisfy
    /// [`Self::scratch_req`].
    pub fn process_batch_with_stack(
        &self,
        buffer: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if !buffer.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: buffer.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        for chunk in buffer.chunks_exact_mut(self.len) {
            self.process_unchecked(chunk, direction, stack);
        }

        Ok(())
    }

    /// Execute normalized (`1 / N`) in-place inverse transforms across `batch` contiguous
    /// length-`N` slices using one stack.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::BatchLengthMismatch`] if `buffer.len()` is not a multiple of
    /// `self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot satisfy
    /// [`Self::scratch_req`].
    pub fn inverse_normalized_batch_with_stack(
        &self,
        buffer: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if !buffer.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: buffer.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let scale = F::from_f64(1.0 / (self.len as f64));
        for chunk in buffer.chunks_exact_mut(self.len) {
            self.process_scaled_unchecked(chunk, Direction::Inverse, Some(scale), stack);
        }

        Ok(())
    }

    /// Execute an in-place transform across `batch` strided slices within `buffer`.
    ///
    /// Transform `b` (`0 <= b < batch`) reads and writes elements at indices
    /// `b * batch_stride + k * elem_stride` for `0 <= k < self.len()`.
    ///
    /// When `elem_stride == 1`, each slice is transformed directly in place without
    /// gathering (requiring only [`Self::scratch_req`]); when `elem_stride > 1`, each
    /// slice is gathered into `stack`, transformed, and scattered back (requiring
    /// [`Self::strided_scratch_req`]).
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroStride`] if `elem_stride == 0`.
    /// - [`FftError::SizeOverflow`] if the strided buffer span overflows `usize`.
    /// - [`FftError::LengthMismatch`] if `buffer.len()` is smaller than the minimum required span.
    /// - [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`]
    ///   (for `elem_stride == 1`) or [`Self::strided_scratch_req`] (for `elem_stride > 1`).
    pub fn process_strided_with_stack(
        &self,
        buffer: &mut [Complex<F>],
        elem_stride: usize,
        batch: usize,
        batch_stride: usize,
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if elem_stride == 0 {
            return Err(FftError::ZeroStride);
        }

        if batch == 0 {
            return Ok(());
        }

        let max_batch_off = (batch - 1)
            .checked_mul(batch_stride)
            .ok_or(FftError::SizeOverflow)?;
        let max_elem_off = (self.len - 1)
            .checked_mul(elem_stride)
            .ok_or(FftError::SizeOverflow)?;
        let min_len = max_batch_off
            .checked_add(max_elem_off)
            .and_then(|v| v.checked_add(1))
            .ok_or(FftError::SizeOverflow)?;

        if buffer.len() < min_len {
            return Err(FftError::LengthMismatch {
                expected: min_len,
                actual: buffer.len(),
            });
        }

        if elem_stride == 1 {
            check_stack(stack, self.scratch_req())?;

            for b in 0..batch {
                let off = b * batch_stride;
                self.process_unchecked(&mut buffer[off..off + self.len], direction, stack);
            }

            return Ok(());
        }

        check_stack(stack, self.strided_scratch_req())?;

        let (line_uninit, rest) = stack.make_uninit::<Complex<F>>(self.len);

        for b in 0..batch {
            let off = b * batch_stride;
            for (k, dst) in line_uninit.iter_mut().enumerate() {
                dst.write(buffer[off + k * elem_stride]);
            }

            // SAFETY: all `self.len` entries of `line_uninit` were written above.
            let line = unsafe { assume_init_slice_mut(line_uninit) };
            self.process_unchecked(line, direction, rest);

            for (k, &val) in line.iter().enumerate() {
                buffer[off + k * elem_stride] = val;
            }
        }

        Ok(())
    }

    /// Execute an in-place transform using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    #[inline]
    pub fn process_with(
        &self,
        buffer: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_with_stack(buffer, direction, workspace.stack_for(self.scratch_req()))
    }

    /// Execute an in-place forward transform using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    #[inline]
    pub fn forward_with(
        &self,
        buffer: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.forward_with_stack(buffer, workspace.stack_for(self.scratch_req()))
    }

    /// Execute an unnormalized in-place inverse transform using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    #[inline]
    pub fn inverse_with(
        &self,
        buffer: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_with_stack(buffer, workspace.stack_for(self.scratch_req()))
    }

    /// Execute a `1 / N`-scaled in-place inverse transform using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    #[inline]
    pub fn inverse_normalized_with(
        &self,
        buffer: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_normalized_with_stack(buffer, workspace.stack_for(self.scratch_req()))
    }

    /// Execute an in-place transform across `batch` contiguous length-`N` slices using [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::BatchLengthMismatch`] if `buffer.len()` is not a multiple of
    /// `self.len()`.
    #[inline]
    pub fn process_batch_with(
        &self,
        buffer: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_batch_with_stack(buffer, direction, workspace.stack_for(self.scratch_req()))
    }

    /// Execute normalized (`1 / N`) in-place inverse transforms across `batch` contiguous
    /// length-`N` slices using [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::BatchLengthMismatch`] if `buffer.len()` is not a multiple of
    /// `self.len()`.
    #[inline]
    pub fn inverse_normalized_batch_with(
        &self,
        buffer: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_normalized_batch_with_stack(buffer, workspace.stack_for(self.scratch_req()))
    }

    /// Convenience in-place transform in `direction` (allocates temporary scratch once).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    pub fn process_in_place(
        &self,
        buffer: &mut [Complex<F>],
        direction: Direction,
    ) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_with_stack(buffer, direction, MemStack::new(&mut mem))
    }

    /// Convenience allocating forward transform returning a new `Vec<Complex<F>>`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        let mut out = input.to_vec();
        self.forward_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience allocating unnormalized inverse transform returning a new `Vec<Complex<F>>`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn inverse(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        let mut out = input.to_vec();
        self.inverse_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience allocating `1 / N`-scaled inverse transform returning a new `Vec<Complex<F>>`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn inverse_normalized(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        let mut out = input.to_vec();
        self.inverse_normalized_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience in-place forward transform (allocates temporary scratch once).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    pub fn forward_in_place(&self, buffer: &mut [Complex<F>]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.forward_with_stack(buffer, MemStack::new(&mut mem))
    }

    /// Convenience unnormalized in-place inverse transform (allocates temporary scratch once).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    pub fn inverse_in_place(&self, buffer: &mut [Complex<F>]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.inverse_with_stack(buffer, MemStack::new(&mut mem))
    }

    /// Convenience `1 / N`-scaled in-place inverse transform (allocates temporary scratch once).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    pub fn inverse_normalized_in_place(&self, buffer: &mut [Complex<F>]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.inverse_normalized_with_stack(buffer, MemStack::new(&mut mem))
    }

    /// Out-of-place forward transform from `input` into `output`.
    ///
    /// For Stockham, Rader, and Bluestein plans this reads `input` directly into
    /// stage 0 without an extra `output.copy_from_slice(input)` pass.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot
    /// satisfy [`Self::scratch_req`].
    pub fn forward_out_of_place(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_out_of_place_with_stack(input, output, Direction::Forward, stack)
    }

    /// Out-of-place unnormalized inverse transform from `input` into `output`.
    ///
    /// For Stockham, Rader, MixedFactor, and Bluestein plans this reads `input` directly
    /// without an extra `output.copy_from_slice(input)` pass.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot
    /// satisfy [`Self::scratch_req`].
    pub fn inverse_out_of_place(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_out_of_place_with_stack(input, output, Direction::Inverse, stack)
    }

    /// Out-of-place `1 / N`-scaled inverse transform from `input` into `output`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot
    /// satisfy [`Self::scratch_req`].
    pub fn inverse_normalized_out_of_place(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        if output.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;
        let scale = F::from_f64(1.0 / (self.len as f64));
        self.process_out_of_place_scaled_unchecked(
            input,
            output,
            Direction::Inverse,
            Some(scale),
            stack,
        );

        Ok(())
    }

    /// Out-of-place transform in `direction` from `input` into `output`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot
    /// satisfy [`Self::scratch_req`].
    pub fn process_out_of_place_with_stack(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        if output.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;
        self.process_out_of_place_scaled_unchecked(input, output, direction, None, stack);
        Ok(())
    }

    /// Out-of-place transform without re-checking lengths or stack capacity (internal hot path).
    #[inline]
    pub(crate) fn process_out_of_place_unchecked(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) {
        self.process_out_of_place_scaled_unchecked(input, output, direction, None, stack);
    }

    #[inline]
    fn process_out_of_place_scaled_unchecked(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        scale: Option<F>,
        stack: &mut MemStack,
    ) {
        let inverse = direction == Direction::Inverse;

        match &self.kind {
            PlanKind::VerticalFourStep(v) => {
                run_vertical_four_step_aos_out_of_place(v, input, output, inverse, scale, stack);
                return;
            }

            PlanKind::Stockham(stages) => {
                let (scratch, _) = stack.make_uninit::<Complex<F>>(self.len);
                run_stockham_out_of_place(stages, input, output, scratch, inverse);
            }

            PlanKind::DifSplit(d) => {
                run_dif_split_out_of_place(d, input, output, direction, scale, stack);
                return;
            }

            PlanKind::FourStep(fs) => {
                run_four_step_aos(fs, Some(input), output, direction, scale, stack);
                return;
            }

            PlanKind::Rader(r) => {
                run_rader_out_of_place(r, input, output, inverse, stack);
            }

            PlanKind::Bluestein(b) => {
                run_bluestein_out_of_place(b, input, output, inverse, stack);
            }

            _ => {
                output.copy_from_slice(input);
                self.process_scaled_unchecked(output, direction, scale, stack);
                return;
            }
        }

        if let Some(s) = scale {
            kernels::scale_slice(output, s);
        }
    }

    /// Even-length IRFFT fused pack + inverse FFT directly into `output` with zero extra copies.
    ///
    /// For odd-stage Stockham plans, packing into `stack` first lets the ping-pong stages land
    /// directly in `output` without a trailing copy; for even-stage Stockham and all other plans,
    /// packing directly into `output` runs strictly in place using only `self.scratch_req()`.
    #[inline]
    pub(crate) fn process_rfft_inverse_even_unchecked(
        &self,
        spectrum: &[Complex<F>],
        twiddles_fwd: &[Complex<F>],
        output: &mut [Complex<F>],
        scale: Option<F>,
        stack: &mut MemStack,
    ) {
        if let PlanKind::Stockham(stages) = &self.kind
            && !stages.len().is_multiple_of(2)
        {
            let (scratch_uninit, _) = stack.make_uninit::<Complex<F>>(self.len);
            let scratch = kernels::rfft_pack_even(spectrum, twiddles_fwd, scratch_uninit, scale);
            run_stockham_from_scratch_to_output(stages, scratch, output, true);
            return;
        }

        // SAFETY: `rfft_pack_even` writes initialized `Complex<F>` values to all `self.len` slots.
        let out_uninit = unsafe { as_uninit_slice_mut(output) };
        let packed = kernels::rfft_pack_even(spectrum, twiddles_fwd, out_uninit, scale);
        self.process_unchecked(packed, Direction::Inverse, stack);
    }

    // ========================================================================
    // Split-Complex (SoA) 1D Execution API
    // ========================================================================

    /// Scratch memory requirement for zero-allocation split-complex (SoA) execution
    /// via [`Self::process_split_with_stack`] and friends.
    #[must_use]
    #[inline]
    pub fn split_scratch_req(&self) -> StackReq {
        match &self.kind {
            PlanKind::Trivial
            | PlanKind::Fixed2
            | PlanKind::Fixed3
            | PlanKind::Fixed4
            | PlanKind::Fixed5
            | PlanKind::Fixed7
            | PlanKind::Fixed8
            | PlanKind::Fixed16
            | PlanKind::Fixed32 { .. }
            | PlanKind::Fixed64 { .. }
            | PlanKind::Fixed128 { .. }
            | PlanKind::GeneratedCodelet => StackReq::EMPTY,
            PlanKind::VerticalFourStep(v) => {
                let s_stride = vertical_s_stride::<F>(v.n2);
                let elems = v.n1 * s_stride;
                let plane = split_plane_len(elems);
                StackReq::new::<F>(plane).and(StackReq::new::<F>(elems))
            }
            PlanKind::Stockham(_) => {
                let plane = split_plane_len(self.len);
                StackReq::new::<F>(plane).and(StackReq::new::<F>(self.len))
            }
            PlanKind::DifSplit(d) => {
                let elems = d.radix * dif_padded_stride_real::<F>(d.m);
                let plane = split_plane_len(elems);
                StackReq::new::<F>(plane)
                    .and(StackReq::new::<F>(elems))
                    .and(d.sub.split_scratch_req())
            }
            PlanKind::FourStep(fs) => {
                let mid_elems = fs.n1 * padded_real_stride::<F>(fs.n2);
                let mid_plane = split_plane_len(mid_elems);
                let pan_elems =
                    four_step_split_panel_width::<F>(fs.n1, fs.n2) * padded_real_stride::<F>(fs.n1);
                let pan_plane = split_plane_len(pan_elems);
                StackReq::new::<F>(mid_plane)
                    .and(StackReq::new::<F>(mid_elems))
                    .and(StackReq::new::<F>(pan_plane))
                    .and(StackReq::new::<F>(pan_elems))
                    .and(StackReq::any_of(&[
                        fs.plan1.split_scratch_req(),
                        fs.plan2.split_scratch_req(),
                    ]))
            }
            PlanKind::Rader(_) | PlanKind::Bluestein(_) => {
                StackReq::new::<Complex<F>>(self.len).and(self.scratch_req())
            }
        }
    }

    /// Execute an in-place split-complex (SoA) transform without re-checking lengths or scratch.
    #[inline]
    pub(crate) fn process_split_scaled_unchecked(
        &self,
        re: &mut [F],
        im: &mut [F],
        direction: Direction,
        scale: Option<F>,
        stack: &mut MemStack,
    ) {
        let inverse = direction == Direction::Inverse;

        match &self.kind {
            PlanKind::Trivial => {}
            PlanKind::Fixed2 => kernels::split::fft_2(re, im),
            PlanKind::Fixed3 => kernels::split::fft_3(re, im, inverse),
            PlanKind::Fixed4 => kernels::split::fft_4(re, im, inverse),
            PlanKind::Fixed5 => kernels::split::fft_5(re, im, inverse),
            PlanKind::Fixed7 => kernels::split::fft_7(re, im, inverse),
            PlanKind::Fixed8 => kernels::split::fft_8(re, im, inverse),
            PlanKind::Fixed16 => kernels::split::fft_16(re, im, inverse),
            PlanKind::Fixed32 { twiddles } => kernels::split::fft_32(re, im, twiddles, inverse),
            PlanKind::Fixed64 { twiddles } => kernels::split::fft_64(re, im, twiddles, inverse),
            PlanKind::Fixed128 { twiddles } => kernels::split::fft_128(re, im, twiddles, inverse),
            PlanKind::GeneratedCodelet => kernels::generated::exec_generated_soa(re, im, inverse),
            PlanKind::VerticalFourStep(v) => {
                run_vertical_four_step_split_in_place(v, re, im, inverse, scale, stack);
                return;
            }
            PlanKind::Stockham(stages) => {
                let plane = split_plane_len(self.len);
                let (scr_re_padded, rest) = stack.make_uninit::<F>(plane);
                let (scr_im, _) = rest.make_uninit::<F>(self.len);
                run_stockham_split_in_place(
                    stages,
                    re,
                    im,
                    &mut scr_re_padded[..self.len],
                    scr_im,
                    inverse,
                );
            }
            PlanKind::DifSplit(d) => {
                run_dif_split_split_in_place(d, re, im, direction, scale, stack);
                return;
            }
            PlanKind::FourStep(fs) => {
                run_four_step_split_in_place(fs, re, im, direction, scale, stack);
                return;
            }
            PlanKind::Rader(_) | PlanKind::Bluestein(_) => {
                let (buf_uninit, rest) = stack.make_uninit::<Complex<F>>(self.len);
                let buf = kernels::split::pack_split_to_complex(re, im, buf_uninit);
                self.process_scaled_unchecked(buf, direction, scale, rest);
                kernels::split::unpack_complex_to_split(buf, re, im);
                return;
            }
        }

        if let Some(s) = scale {
            kernels::split::scale_slice(re, im, s);
        }
    }

    /// Execute an in-place forward or inverse 1D FFT directly on separate real and imaginary
    /// slices (Structure-of-Arrays / split-complex layout) using caller-owned scratch.
    ///
    /// Performs zero heap allocations and runs native contiguous SIMD SoA kernels on
    /// fixed-size, Stockham, and DIF-split plans.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`,
    /// or [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::split_scratch_req`].
    pub fn process_split_with_stack(
        &self,
        re: &mut [F],
        im: &mut [F],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if re.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: re.len(),
            });
        }

        if im.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: im.len(),
            });
        }

        check_stack(stack, self.split_scratch_req())?;

        self.process_split_scaled_unchecked(re, im, direction, None, stack);
        Ok(())
    }

    /// Execute an in-place forward 1D FFT directly on split-complex `(re, im)` slices
    /// using caller-owned scratch (zero heap allocations).
    ///
    /// ```rust
    /// use furrier_core::{FftPlan, MemBuffer, MemStack};
    ///
    /// let plan = FftPlan::<f64>::new(256).unwrap();
    /// let mut re: Vec<f64> = (0..256).map(|i| (i as f64 * 0.1).sin()).collect();
    /// let mut im = vec![0.0_f64; 256];
    /// let orig_re = re.clone();
    ///
    /// let mut mem = MemBuffer::new(plan.split_scratch_req());
    /// let stack = MemStack::new(&mut mem);
    ///
    /// plan.forward_split_with_stack(&mut re, &mut im, stack).unwrap();
    /// plan.inverse_normalized_split_with_stack(&mut re, &mut im, stack).unwrap();
    ///
    /// for (a, b) in re.iter().zip(orig_re.iter()) {
    ///     assert!((a - b).abs() < 1e-12);
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`,
    /// or [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::split_scratch_req`].
    #[inline]
    pub fn forward_split_with_stack(
        &self,
        re: &mut [F],
        im: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_split_with_stack(re, im, Direction::Forward, stack)
    }

    /// Execute an unnormalized in-place inverse 1D FFT directly on split-complex `(re, im)`
    /// slices using caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`,
    /// or [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::split_scratch_req`].
    #[inline]
    pub fn inverse_split_with_stack(
        &self,
        re: &mut [F],
        im: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_split_with_stack(re, im, Direction::Inverse, stack)
    }

    /// Execute an in-place inverse 1D FFT scaled by `1 / N` directly on split-complex
    /// `(re, im)` slices using caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`,
    /// or [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::split_scratch_req`].
    pub fn inverse_normalized_split_with_stack(
        &self,
        re: &mut [F],
        im: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if re.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: re.len(),
            });
        }

        if im.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: im.len(),
            });
        }

        check_stack(stack, self.split_scratch_req())?;

        let scale = F::from_f64(1.0 / (self.len as f64));
        self.process_split_scaled_unchecked(re, im, Direction::Inverse, Some(scale), stack);
        Ok(())
    }

    /// Execute an in-place split-complex 1D FFT in `direction` using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`.
    #[inline]
    pub fn process_split_with(
        &self,
        re: &mut [F],
        im: &mut [F],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_split_with_stack(
            re,
            im,
            direction,
            workspace.stack_for(self.split_scratch_req()),
        )
    }

    /// Execute an in-place forward split-complex 1D FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`.
    #[inline]
    pub fn forward_split_with(
        &self,
        re: &mut [F],
        im: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.forward_split_with_stack(re, im, workspace.stack_for(self.split_scratch_req()))
    }

    /// Execute an unnormalized in-place inverse split-complex 1D FFT using [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`.
    #[inline]
    pub fn inverse_split_with(
        &self,
        re: &mut [F],
        im: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_split_with_stack(re, im, workspace.stack_for(self.split_scratch_req()))
    }

    /// Execute a `1 / N`-scaled in-place inverse split-complex 1D FFT using [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`.
    #[inline]
    pub fn inverse_normalized_split_with(
        &self,
        re: &mut [F],
        im: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_normalized_split_with_stack(
            re,
            im,
            workspace.stack_for(self.split_scratch_req()),
        )
    }

    /// Convenience in-place split-complex transform in `direction` (allocates scratch once).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`.
    pub fn process_split_in_place(
        &self,
        re: &mut [F],
        im: &mut [F],
        direction: Direction,
    ) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.split_scratch_req());
        self.process_split_with_stack(re, im, direction, MemStack::new(&mut mem))
    }

    /// Convenience in-place forward split-complex transform (allocates scratch once).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`.
    pub fn forward_split_in_place(&self, re: &mut [F], im: &mut [F]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.split_scratch_req());
        self.forward_split_with_stack(re, im, MemStack::new(&mut mem))
    }

    /// Convenience unnormalized in-place inverse split-complex transform (allocates scratch once).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`.
    pub fn inverse_split_in_place(&self, re: &mut [F], im: &mut [F]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.split_scratch_req());
        self.inverse_split_with_stack(re, im, MemStack::new(&mut mem))
    }

    /// Convenience `1 / N`-scaled in-place inverse split-complex transform (allocates scratch once).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`.
    pub fn inverse_normalized_split_in_place(
        &self,
        re: &mut [F],
        im: &mut [F],
    ) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.split_scratch_req());
        self.inverse_normalized_split_with_stack(re, im, MemStack::new(&mut mem))
    }
}

#[inline]
fn run_stage<F: Float>(
    stage: &StockhamStage<F>,
    src: &[Complex<F>],
    dst: &mut [MaybeUninit<Complex<F>>],
    inverse: bool,
) {
    let tw = &stage.twiddles;

    match stage.radix {
        Radix::R2 => kernels::stage_radix2(src, dst, stage.m, stage.q, tw, inverse),
        Radix::R3 => kernels::stage_radix3(src, dst, stage.m, stage.q, tw, inverse),
        Radix::R4 => kernels::stage_radix4(src, dst, stage.m, stage.q, tw, inverse),
        Radix::R5 => kernels::stage_radix5(src, dst, stage.m, stage.q, tw, inverse),
        Radix::R7 => kernels::stage_radix7(src, dst, stage.m, stage.q, tw, inverse),
        Radix::R8 => kernels::stage_radix8(src, dst, stage.m, stage.q, tw, inverse),
        Radix::R16 => kernels::stage_radix16(src, dst, stage.m, stage.q, tw, inverse),
    }
}

fn run_rader_out_of_place<F: Float>(
    r: &RaderData<F>,
    input: &[Complex<F>],
    output: &mut [Complex<F>],
    inverse: bool,
    stack: &mut MemStack,
) {
    let m = r.in_perm.len();
    let x0 = input[0];
    let mut sum = x0;

    let (mut a, rest) = stack.make_with(m, |q| {
        let v = input[r.in_perm[q]];
        sum += v;
        v
    });

    r.inner.process_unchecked(&mut a, Direction::Forward, rest);

    let kernel = if inverse {
        &r.kernel_inv
    } else {
        &r.kernel_fwd
    };
    kernels::cmul_slice_dir(&mut a, kernel, false);

    r.inner.process_unchecked(&mut a, Direction::Inverse, rest);

    output[0] = sum;
    for (r_idx, &val) in a.iter().enumerate() {
        output[r.out_perm[r_idx]] = x0 + val;
    }
}

fn run_rader_in_place<F: Float>(
    r: &RaderData<F>,
    buffer: &mut [Complex<F>],
    inverse: bool,
    stack: &mut MemStack,
) {
    let m = r.in_perm.len();
    let x0 = buffer[0];
    let mut sum = x0;

    let (mut a, rest) = stack.make_with(m, |q| {
        let v = buffer[r.in_perm[q]];
        sum += v;
        v
    });

    r.inner.process_unchecked(&mut a, Direction::Forward, rest);

    let kernel = if inverse {
        &r.kernel_inv
    } else {
        &r.kernel_fwd
    };
    kernels::cmul_slice_dir(&mut a, kernel, false);

    r.inner.process_unchecked(&mut a, Direction::Inverse, rest);

    buffer[0] = sum;
    for (r_idx, &val) in a.iter().enumerate() {
        buffer[r.out_perm[r_idx]] = x0 + val;
    }
}

fn run_bluestein_out_of_place<F: Float>(
    b: &BluesteinData<F>,
    input: &[Complex<F>],
    output: &mut [Complex<F>],
    inverse: bool,
    stack: &mut MemStack,
) {
    let len = b.chirp.len();
    let (padded_uninit, rest) = stack.make_uninit::<Complex<F>>(b.fft_len);
    let zero = Complex::new(F::ZERO, F::ZERO);

    if inverse {
        for (dst, &src) in padded_uninit[..len].iter_mut().zip(input.iter()) {
            dst.write(src.conj());
        }
    } else {
        for (dst, &src) in padded_uninit[..len].iter_mut().zip(input.iter()) {
            dst.write(src);
        }
    }

    for dst in &mut padded_uninit[len..] {
        dst.write(zero);
    }

    // SAFETY: every element of `padded_uninit` was initialized above.
    let padded = unsafe { assume_init_slice_mut(padded_uninit) };
    kernels::cmul_slice_dir(&mut padded[..len], &b.chirp, false);
    b.inner.process_unchecked(padded, Direction::Forward, rest);
    kernels::cmul_slice_dir(padded, &b.kernel_fft_scaled, false);
    b.inner.process_unchecked(padded, Direction::Inverse, rest);

    output.copy_from_slice(&padded[..len]);
    kernels::cmul_slice_dir(output, &b.chirp, false);
    if inverse {
        for dst in output.iter_mut() {
            dst.im = -dst.im;
        }
    }
}

fn run_bluestein_in_place<F: Float>(
    b: &BluesteinData<F>,
    buffer: &mut [Complex<F>],
    inverse: bool,
    stack: &mut MemStack,
) {
    let len = b.chirp.len();
    let (padded_uninit, rest) = stack.make_uninit::<Complex<F>>(b.fft_len);
    let zero = Complex::new(F::ZERO, F::ZERO);

    if inverse {
        for (dst, &src) in padded_uninit[..len].iter_mut().zip(buffer.iter()) {
            dst.write(src.conj());
        }
    } else {
        for (dst, &src) in padded_uninit[..len].iter_mut().zip(buffer.iter()) {
            dst.write(src);
        }
    }

    for dst in &mut padded_uninit[len..] {
        dst.write(zero);
    }

    // SAFETY: every element of `padded_uninit` was initialized above.
    let padded = unsafe { assume_init_slice_mut(padded_uninit) };
    kernels::cmul_slice_dir(&mut padded[..len], &b.chirp, false);
    b.inner.process_unchecked(padded, Direction::Forward, rest);
    kernels::cmul_slice_dir(padded, &b.kernel_fft_scaled, false);
    b.inner.process_unchecked(padded, Direction::Inverse, rest);

    buffer.copy_from_slice(&padded[..len]);
    kernels::cmul_slice_dir(buffer, &b.chirp, false);
    if inverse {
        for dst in buffer.iter_mut() {
            dst.im = -dst.im;
        }
    }
}

/// Execute a cache-blocked DIF radix-4/radix-8 split in place (`buffer -> scratch -> buffer`).
fn run_dif_split_in_place<F: Float>(
    d: &DifSplitData<F>,
    buffer: &mut [Complex<F>],
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let m = d.m;
    let stride = dif_padded_stride(m);
    let inverse = direction == Direction::Inverse;
    let (scratch_uninit, rest) = stack.make_uninit::<Complex<F>>(d.radix * stride);

    match d.radix {
        4 => kernels::dif_split_radix4(buffer, scratch_uninit, m, stride, &d.twiddles, inverse),
        8 => kernels::dif_split_radix8(buffer, scratch_uninit, m, stride, &d.twiddles, inverse),
        _ => unreachable!(),
    }

    run_dif_split_sub_and_interleave(
        d,
        scratch_uninit,
        stride,
        buffer,
        direction,
        scale,
        false,
        rest,
    );
}

/// Execute a cache-blocked DIF radix-4/radix-8 split out of place (`input -> scratch -> output`).
fn run_dif_split_out_of_place<F: Float>(
    d: &DifSplitData<F>,
    input: &[Complex<F>],
    output: &mut [Complex<F>],
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let m = d.m;
    let stride = dif_padded_stride(m);
    let inverse = direction == Direction::Inverse;
    let (scratch_uninit, rest) = stack.make_uninit::<Complex<F>>(d.radix * stride);

    match d.radix {
        4 => kernels::dif_split_radix4(input, scratch_uninit, m, stride, &d.twiddles, inverse),
        8 => kernels::dif_split_radix8(input, scratch_uninit, m, stride, &d.twiddles, inverse),
        _ => unreachable!(),
    }

    let streaming = should_use_streaming_stores::<F>(d.radix * m);
    run_dif_split_sub_and_interleave(
        d,
        scratch_uninit,
        stride,
        output,
        direction,
        scale,
        streaming,
        rest,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_dif_split_sub_and_interleave<F: Float>(
    d: &DifSplitData<F>,
    scratch_uninit: &mut [MaybeUninit<Complex<F>>],
    stride: usize,
    output: &mut [Complex<F>],
    direction: Direction,
    scale: Option<F>,
    streaming: bool,
    rest: &mut MemStack,
) {
    let m = d.m;

    for p in 0..d.radix {
        // SAFETY: Step 1 initialized `scratch_uninit[p * stride .. p * stride + m]`.
        let row = unsafe { assume_init_slice_mut(&mut scratch_uninit[p * stride..p * stride + m]) };
        d.sub.process_scaled_unchecked(row, direction, scale, rest);
    }

    // SAFETY: `scratch_uninit[p * stride + q]` for `p in 0..d.radix, q < m` was initialized above.
    unsafe {
        if streaming {
            transpose_complex_strided_from_uninit_streaming(
                scratch_uninit,
                stride,
                output,
                d.radix,
                d.radix,
                m,
            );
            streaming_store_fence();
        } else {
            transpose_complex_strided_from_uninit(
                scratch_uninit,
                stride,
                output,
                d.radix,
                d.radix,
                m,
            );
        }
    }
}

#[inline]
fn run_split_small_fft<F: Float>(
    n: usize,
    re: &mut [F],
    im: &mut [F],
    tw: &[Complex<F>],
    inverse: bool,
) {
    match n {
        16 => kernels::split::fft_16(re, im, inverse),
        32 => {
            let tw_arr: &[Complex<F>; 24] = tw.try_into().expect("32-point twiddle table");
            kernels::split::fft_32(re, im, tw_arr, inverse);
        }
        64 => {
            let tw_arr: &[Complex<F>; 56] = tw.try_into().expect("64-point twiddle table");
            kernels::split::fft_64(re, im, tw_arr, inverse);
        }
        128 => {
            let tw_arr: &[Complex<F>; 112] = tw.try_into().expect("128-point twiddle table");
            kernels::split::fft_128(re, im, tw_arr, inverse);
        }
        _ => unreachable!(),
    }
}

fn run_vertical_four_step_aos_in_place<F: Float>(
    v: &VerticalFourStepData<F>,
    buf: &mut [Complex<F>],
    inverse: bool,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let s_stride = vertical_s_stride::<F>(v.n2);
    let elems = v.n1 * s_stride;
    let plane = split_plane_len(elems);
    let len = v.n1 * v.n2;

    let (scr_re_pad, rest) = stack.make_uninit::<F>(plane);
    let scr_re = &mut scr_re_pad[..elems];
    let (scr_im, _) = rest.make_uninit::<F>(elems);

    if kernels::try_vertical_four_step_aos_in_place(
        buf,
        scr_re,
        scr_im,
        v.n1,
        v.n2,
        s_stride,
        &v.tw1,
        &v.tw2,
        &v.tw_inter_soa[..len],
        &v.tw_inter_soa[v.tw_inter_im_off..v.tw_inter_im_off + len],
        inverse,
        scale,
    ) {
        return;
    }

    run_vertical_four_step_portable_aos(v, buf, scr_re, scr_im, s_stride, inverse, scale);
}

fn run_vertical_four_step_aos_out_of_place<F: Float>(
    v: &VerticalFourStepData<F>,
    input: &[Complex<F>],
    output: &mut [Complex<F>],
    inverse: bool,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let s_stride = vertical_s_stride::<F>(v.n2);
    let elems = v.n1 * s_stride;
    let plane = split_plane_len(elems);
    let len = v.n1 * v.n2;

    let (scr_re_pad, rest) = stack.make_uninit::<F>(plane);
    let scr_re = &mut scr_re_pad[..elems];
    let (scr_im, _) = rest.make_uninit::<F>(elems);

    if kernels::try_vertical_four_step_aos_out_of_place(
        input,
        output,
        scr_re,
        scr_im,
        v.n1,
        v.n2,
        s_stride,
        &v.tw1,
        &v.tw2,
        &v.tw_inter_soa[..len],
        &v.tw_inter_soa[v.tw_inter_im_off..v.tw_inter_im_off + len],
        inverse,
        scale,
    ) {
        return;
    }

    output.copy_from_slice(input);
    run_vertical_four_step_portable_aos(v, output, scr_re, scr_im, s_stride, inverse, scale);
}

fn run_vertical_four_step_split_in_place<F: Float>(
    v: &VerticalFourStepData<F>,
    re: &mut [F],
    im: &mut [F],
    inverse: bool,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let s_stride = vertical_s_stride::<F>(v.n2);
    let elems = v.n1 * s_stride;
    let plane = split_plane_len(elems);
    let len = v.n1 * v.n2;

    let (scr_re_pad, rest) = stack.make_uninit::<F>(plane);
    let scr_re = &mut scr_re_pad[..elems];
    let (scr_im, _) = rest.make_uninit::<F>(elems);

    if kernels::try_vertical_four_step_split_in_place(
        re,
        im,
        scr_re,
        scr_im,
        v.n1,
        v.n2,
        s_stride,
        &v.tw1,
        &v.tw2,
        &v.tw_inter_soa[..len],
        &v.tw_inter_soa[v.tw_inter_im_off..v.tw_inter_im_off + len],
        inverse,
        scale,
    ) {
        return;
    }

    run_vertical_four_step_portable_split(v, re, im, scr_re, scr_im, s_stride, inverse, scale);
}

fn run_vertical_four_step_portable_aos<F: Float>(
    v: &VerticalFourStepData<F>,
    buf: &mut [Complex<F>],
    scr_re: &mut [MaybeUninit<F>],
    scr_im: &mut [MaybeUninit<F>],
    s_stride: usize,
    inverse: bool,
    scale: Option<F>,
) {
    let (n1, n2) = (v.n1, v.n2);
    let im_off = v.tw_inter_im_off;
    let mut col_re = [F::ZERO; 128];
    let mut col_im = [F::ZERO; 128];

    for c in 0..n2 {
        for i1 in 0..n1 {
            let z = buf[i1 * n2 + c];
            col_re[i1] = z.re;
            col_im[i1] = z.im;
        }

        run_split_small_fft(n1, &mut col_re[..n1], &mut col_im[..n1], &v.tw1, inverse);

        scr_re[c].write(col_re[0]);
        scr_im[c].write(col_im[0]);

        for k1 in 1..n1 {
            let idx = k1 * n2 + c;
            let tw = Complex::new(v.tw_inter_soa[idx], v.tw_inter_soa[im_off + idx]);
            let z = kernels::portable::cmul_dir(Complex::new(col_re[k1], col_im[k1]), tw, inverse);
            scr_re[k1 * s_stride + c].write(z.re);
            scr_im[k1 * s_stride + c].write(z.im);
        }
    }

    for k1 in 0..n1 {
        let off = k1 * s_stride;
        // SAFETY: Pass A initialized `off .. off + n2` in both `scr_re` and `scr_im`.
        let (row_re, row_im) = unsafe {
            (
                assume_init_slice_mut(&mut scr_re[off..off + n2]),
                assume_init_slice_mut(&mut scr_im[off..off + n2]),
            )
        };

        run_split_small_fft(n2, row_re, row_im, &v.tw2, inverse);

        if let Some(sc) = scale {
            for k2 in 0..n2 {
                buf[k2 * n1 + k1] = Complex::new(row_re[k2] * sc, row_im[k2] * sc);
            }
        } else {
            for k2 in 0..n2 {
                buf[k2 * n1 + k1] = Complex::new(row_re[k2], row_im[k2]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_vertical_four_step_portable_split<F: Float>(
    v: &VerticalFourStepData<F>,
    re: &mut [F],
    im: &mut [F],
    scr_re: &mut [MaybeUninit<F>],
    scr_im: &mut [MaybeUninit<F>],
    s_stride: usize,
    inverse: bool,
    scale: Option<F>,
) {
    let (n1, n2) = (v.n1, v.n2);
    let im_off = v.tw_inter_im_off;
    let mut col_re = [F::ZERO; 128];
    let mut col_im = [F::ZERO; 128];

    for c in 0..n2 {
        for i1 in 0..n1 {
            let idx = i1 * n2 + c;
            col_re[i1] = re[idx];
            col_im[i1] = im[idx];
        }

        run_split_small_fft(n1, &mut col_re[..n1], &mut col_im[..n1], &v.tw1, inverse);

        scr_re[c].write(col_re[0]);
        scr_im[c].write(col_im[0]);

        for k1 in 1..n1 {
            let idx = k1 * n2 + c;
            let tw = Complex::new(v.tw_inter_soa[idx], v.tw_inter_soa[im_off + idx]);
            let z = kernels::portable::cmul_dir(Complex::new(col_re[k1], col_im[k1]), tw, inverse);
            scr_re[k1 * s_stride + c].write(z.re);
            scr_im[k1 * s_stride + c].write(z.im);
        }
    }

    for k1 in 0..n1 {
        let off = k1 * s_stride;
        // SAFETY: Pass A initialized `off .. off + n2` in both `scr_re` and `scr_im`.
        let (row_re, row_im) = unsafe {
            (
                assume_init_slice_mut(&mut scr_re[off..off + n2]),
                assume_init_slice_mut(&mut scr_im[off..off + n2]),
            )
        };

        run_split_small_fft(n2, row_re, row_im, &v.tw2, inverse);

        if let Some(sc) = scale {
            for k2 in 0..n2 {
                let idx = k2 * n1 + k1;
                re[idx] = row_re[k2] * sc;
                im[idx] = row_im[k2] * sc;
            }
        } else {
            for k2 in 0..n2 {
                let idx = k2 * n1 + k1;
                re[idx] = row_re[k2];
                im[idx] = row_im[k2];
            }
        }
    }
}

/// Zen 5 2-sweep L1/L2 panel-fused Bailey 4-step FFT (AoS, in-place or out-of-place).
///
/// Cuts L2/L3 memory traffic from 10x–12x down to 4x (2 sweeps total) by fusing:
/// - Sweep 1: panel transpose `input -> L1d panel` + `plan1` + twiddle multiply + transpose `panel -> mid`.
/// - Sweep 2: `plan2` (with fused `scale`) on L1d row panels of `mid` + direct transpose `mid -> dst`.
fn run_four_step_aos<F: Float>(
    fs: &FourStepData<F>,
    input: Option<&[Complex<F>]>,
    dst: &mut [Complex<F>],
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let (n1, n2) = (fs.n1, fs.n2);
    let s1 = padded_trans_stride(n1);
    let s2 = padded_trans_stride(n2);
    let bw_max = four_step_aos_panel_width::<F>(n1, n2);
    let bh_max = four_step_aos_panel_width::<F>(n2, n1);
    let inverse = direction == Direction::Inverse;

    let (mid, rest) = stack.make_uninit::<Complex<F>>(n1 * s2);
    let (panel, rest) = rest.make_uninit::<Complex<F>>(bw_max * s1);

    // Sweep 1: L1d-hot column panels (`input -> panel -> plan1 + twiddle -> mid`).
    let mut c0 = 0usize;
    while c0 < n2 {
        let bw = bw_max.min(n2 - c0);
        let src = input.unwrap_or(dst);
        transpose_complex_strided_uninit(&src[c0..], n2, &mut panel[..bw * s1], s1, n1, bw);

        for dc in 0..bw {
            let i2 = c0 + dc;
            // SAFETY: transpose above initialized `panel[dc * s1 .. dc * s1 + n1]`.
            let row = unsafe { assume_init_slice_mut(&mut panel[dc * s1..dc * s1 + n1]) };
            fs.plan1.process_unchecked(row, direction, rest);

            if i2 > 0 {
                let base = i2 * n1;
                kernels::cmul_slice_dir(&mut row[1..], &fs.twiddles[base + 1..base + n1], inverse);
            }
        }

        // SAFETY: `panel[dc * s1 + k1]` for `dc < bw, k1 < n1` is initialized.
        unsafe {
            transpose_complex_strided_uninit_to_uninit(
                &panel[..bw * s1],
                s1,
                &mut mid[c0..],
                s2,
                bw,
                n1,
            );
        }

        c0 += bw;
    }

    // Sweep 2: L1d-hot row panels (`mid -> plan2 (+ scale) -> direct transposed store into dst`).
    // For large out-of-place transforms whose working set exceeds `L3 / 2`, emit non-temporal
    // streaming stores (`_mm512_stream_pd`/`ps`) + trailing `_mm_sfence()` to eliminate DDR5 RFO traffic.
    let use_streaming = input.is_some() && should_use_streaming_stores::<F>(n1 * n2);
    let mut r0 = 0usize;
    while r0 < n1 {
        let bh = bh_max.min(n1 - r0);

        for dr in 0..bh {
            let k1 = r0 + dr;
            // SAFETY: Sweep 1 initialized `mid[k1 * s2 .. k1 * s2 + n2]` across all column panels.
            let row = unsafe { assume_init_slice_mut(&mut mid[k1 * s2..k1 * s2 + n2]) };
            fs.plan2
                .process_scaled_unchecked(row, direction, scale, rest);
        }

        // SAFETY: `mid[(r0 + dr) * s2 + k2]` for `dr < bh, k2 < n2` is initialized.
        unsafe {
            if use_streaming {
                transpose_complex_strided_from_uninit_streaming(
                    &mid[r0 * s2..],
                    s2,
                    &mut dst[r0..],
                    n1,
                    bh,
                    n2,
                );
            } else {
                transpose_complex_strided_from_uninit(
                    &mid[r0 * s2..],
                    s2,
                    &mut dst[r0..],
                    n1,
                    bh,
                    n2,
                );
            }
        }

        r0 += bh;
    }

    if use_streaming {
        streaming_store_fence();
    }
}

#[inline]
fn run_stage_split<F: Float>(
    stage: &StockhamStage<F>,
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [MaybeUninit<F>],
    dst_im: &mut [MaybeUninit<F>],
    inverse: bool,
) {
    let tw = &stage.twiddles;

    match stage.radix {
        Radix::R2 => {
            kernels::split::stage_radix2(
                src_re, src_im, dst_re, dst_im, stage.m, stage.q, tw, inverse,
            );
        }
        Radix::R3 => {
            kernels::split::stage_radix3(
                src_re, src_im, dst_re, dst_im, stage.m, stage.q, tw, inverse,
            );
        }
        Radix::R4 => {
            kernels::split::stage_radix4(
                src_re, src_im, dst_re, dst_im, stage.m, stage.q, tw, inverse,
            );
        }
        Radix::R5 => {
            kernels::split::stage_radix5(
                src_re, src_im, dst_re, dst_im, stage.m, stage.q, tw, inverse,
            );
        }
        Radix::R7 => {
            kernels::split::stage_radix7(
                src_re, src_im, dst_re, dst_im, stage.m, stage.q, tw, inverse,
            );
        }
        Radix::R8 => {
            kernels::split::stage_radix8(
                src_re, src_im, dst_re, dst_im, stage.m, stage.q, tw, inverse,
            );
        }
        Radix::R16 => {
            kernels::split::stage_radix16(
                src_re, src_im, dst_re, dst_im, stage.m, stage.q, tw, inverse,
            );
        }
    }
}

/// Native Split-Complex (SoA) Zen 5 2-sweep L1/L2 panel-fused Bailey 4-step FFT executing
/// directly on separate `(re, im)` planes with full-cache-line SIMD transposes and zero AoS packing.
fn run_four_step_split_in_place<F: Float>(
    fs: &FourStepData<F>,
    re: &mut [F],
    im: &mut [F],
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let (n1, n2) = (fs.n1, fs.n2);
    let s1 = padded_real_stride::<F>(n1);
    let s2 = padded_real_stride::<F>(n2);
    let bw_max = four_step_split_panel_width::<F>(n1, n2);
    let bh_max = four_step_split_panel_width::<F>(n2, n1);
    let mid_elems = n1 * s2;
    let mid_plane = split_plane_len(mid_elems);
    let pan_elems = bw_max * s1;
    let pan_plane = split_plane_len(pan_elems);
    let inverse = direction == Direction::Inverse;

    let (mid_re_pad, rest) = stack.make_uninit::<F>(mid_plane);
    let mid_re = &mut mid_re_pad[..mid_elems];
    let (mid_im, rest) = rest.make_uninit::<F>(mid_elems);
    let (pan_re_pad, rest) = rest.make_uninit::<F>(pan_plane);
    let pan_re = &mut pan_re_pad[..pan_elems];
    let (pan_im, rest) = rest.make_uninit::<F>(pan_elems);

    // Sweep 1: L1d-hot column panels (`(re, im) -> panel -> plan1 + twiddle -> (mid_re, mid_im)`).
    let mut c0 = 0usize;
    while c0 < n2 {
        let bw = bw_max.min(n2 - c0);
        transpose_real_strided_uninit(&re[c0..], n2, &mut pan_re[..bw * s1], s1, n1, bw);
        transpose_real_strided_uninit(&im[c0..], n2, &mut pan_im[..bw * s1], s1, n1, bw);

        for dc in 0..bw {
            let i2 = c0 + dc;
            // SAFETY: transposes above initialized `pan_{re,im}[dc * s1 .. dc * s1 + n1]`.
            let row_re = unsafe { assume_init_slice_mut(&mut pan_re[dc * s1..dc * s1 + n1]) };
            let row_im = unsafe { assume_init_slice_mut(&mut pan_im[dc * s1..dc * s1 + n1]) };

            fs.plan1
                .process_split_scaled_unchecked(row_re, row_im, direction, None, rest);

            if i2 > 0 {
                let base = i2 * n1;
                kernels::split::cmul_split_by_complex_dir(
                    &mut row_re[1..],
                    &mut row_im[1..],
                    &fs.twiddles[base + 1..base + n1],
                    inverse,
                );
            }
        }

        // SAFETY: `pan_{re,im}[dc * s1 + k1]` for `dc < bw, k1 < n1` is initialized.
        unsafe {
            transpose_real_strided_uninit_to_uninit(
                &pan_re[..bw * s1],
                s1,
                &mut mid_re[c0..],
                s2,
                bw,
                n1,
            );
            transpose_real_strided_uninit_to_uninit(
                &pan_im[..bw * s1],
                s1,
                &mut mid_im[c0..],
                s2,
                bw,
                n1,
            );
        }

        c0 += bw;
    }

    // Sweep 2: L1d-hot row panels (`(mid_re, mid_im) -> plan2 (+ scale) -> direct transposed store`).
    let mut r0 = 0usize;
    while r0 < n1 {
        let bh = bh_max.min(n1 - r0);

        for dr in 0..bh {
            let k1 = r0 + dr;
            let range = k1 * s2..k1 * s2 + n2;
            // SAFETY: Sweep 1 initialized `mid_{re,im}[k1 * s2 .. k1 * s2 + n2]`.
            let row_re = unsafe { assume_init_slice_mut(&mut mid_re[range.clone()]) };
            let row_im = unsafe { assume_init_slice_mut(&mut mid_im[range]) };

            fs.plan2
                .process_split_scaled_unchecked(row_re, row_im, direction, scale, rest);
        }

        // SAFETY: `mid_{re,im}[(r0 + dr) * s2 + k2]` for `dr < bh, k2 < n2` is initialized.
        unsafe {
            transpose_real_strided_from_uninit(&mid_re[r0 * s2..], s2, &mut re[r0..], n1, bh, n2);
            transpose_real_strided_from_uninit(&mid_im[r0 * s2..], s2, &mut im[r0..], n1, bh, n2);
        }

        r0 += bh;
    }
}

fn run_stockham_split_in_place<F: Float>(
    stages: &[StockhamStage<F>],
    re: &mut [F],
    im: &mut [F],
    scr_re_uninit: &mut [MaybeUninit<F>],
    scr_im_uninit: &mut [MaybeUninit<F>],
    inverse: bool,
) {
    debug_assert!(!stages.is_empty());

    run_stage_split(&stages[0], re, im, scr_re_uninit, scr_im_uninit, inverse);

    // SAFETY: `run_stage_split` initializes all `n` elements of both scratch slices.
    let scr_re = unsafe { assume_init_slice_mut(scr_re_uninit) };
    let scr_im = unsafe { assume_init_slice_mut(scr_im_uninit) };

    let mut in_buffer = false;
    for stage in &stages[1..] {
        if in_buffer {
            // SAFETY: `run_stage_split` only writes initialized values into both destinations.
            let (dr, di) = unsafe { (as_uninit_slice_mut(scr_re), as_uninit_slice_mut(scr_im)) };
            run_stage_split(stage, re, im, dr, di, inverse);
        } else {
            // SAFETY: `run_stage_split` only writes initialized values into both destinations.
            let (dr, di) = unsafe { (as_uninit_slice_mut(re), as_uninit_slice_mut(im)) };
            run_stage_split(stage, scr_re, scr_im, dr, di, inverse);
        }

        in_buffer = !in_buffer;
    }

    if !in_buffer {
        re.copy_from_slice(scr_re);
        im.copy_from_slice(scr_im);
    }
}

fn run_dif_split_split_in_place<F: Float>(
    d: &DifSplitData<F>,
    re: &mut [F],
    im: &mut [F],
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let m = d.m;
    let stride = dif_padded_stride_real::<F>(m);
    let elems = d.radix * stride;
    let plane = split_plane_len(elems);
    let inverse = direction == Direction::Inverse;

    let (scr_re_padded, rest) = stack.make_uninit::<F>(plane);
    let scr_re_uninit = &mut scr_re_padded[..elems];
    let (scr_im_uninit, rest) = rest.make_uninit::<F>(elems);

    match d.radix {
        4 => kernels::split::dif_split_radix4(
            re,
            im,
            scr_re_uninit,
            scr_im_uninit,
            m,
            stride,
            &d.twiddles,
            inverse,
        ),
        8 => kernels::split::dif_split_radix8(
            re,
            im,
            scr_re_uninit,
            scr_im_uninit,
            m,
            stride,
            &d.twiddles,
            inverse,
        ),
        _ => unreachable!(),
    }

    for p in 0..d.radix {
        let range = p * stride..p * stride + m;
        // SAFETY: Step 1 initialized `p * stride .. p * stride + m` in both scratch planes.
        let (row_re, row_im) = unsafe {
            (
                assume_init_slice_mut(&mut scr_re_uninit[range.clone()]),
                assume_init_slice_mut(&mut scr_im_uninit[range]),
            )
        };
        d.sub
            .process_split_scaled_unchecked(row_re, row_im, direction, scale, rest);
    }

    // SAFETY: all `p in 0..d.radix, q in 0..m` slots in `scr_re_uninit` and `scr_im_uninit` are initialized.
    unsafe {
        kernels::split::dif_interleave_split(
            scr_re_uninit,
            scr_im_uninit,
            re,
            im,
            d.radix,
            m,
            stride,
        );
    }
}

fn run_stockham_in_place<F: Float>(
    stages: &[StockhamStage<F>],
    buffer: &mut [Complex<F>],
    scratch_uninit: &mut [MaybeUninit<Complex<F>>],
    inverse: bool,
) {
    debug_assert!(!stages.is_empty());

    run_stage(&stages[0], buffer, scratch_uninit, inverse);

    // SAFETY: `run_stage` initializes all `n` elements of `scratch_uninit`.
    let scratch = unsafe { assume_init_slice_mut(scratch_uninit) };

    let mut in_buffer = false;
    for stage in &stages[1..] {
        if in_buffer {
            // SAFETY: `run_stage` only writes initialized values into `dst`.
            let dst = unsafe { as_uninit_slice_mut(scratch) };
            run_stage(stage, buffer, dst, inverse);
        } else {
            // SAFETY: `run_stage` only writes initialized values into `dst`.
            let dst = unsafe { as_uninit_slice_mut(buffer) };
            run_stage(stage, scratch, dst, inverse);
        }
        in_buffer = !in_buffer;
    }

    if !in_buffer {
        buffer.copy_from_slice(scratch);
    }
}

/// Run an odd-length sequence of Stockham stages starting in `scratch` and landing directly
/// in `output` with zero extra copy passes.
fn run_stockham_from_scratch_to_output<F: Float>(
    stages: &[StockhamStage<F>],
    scratch: &mut [Complex<F>],
    output: &mut [Complex<F>],
    inverse: bool,
) {
    debug_assert!(!stages.is_empty() && !stages.len().is_multiple_of(2));

    // SAFETY: `run_stage` writes initialized values into every slot of `output`.
    run_stage(
        &stages[0],
        scratch,
        unsafe { as_uninit_slice_mut(output) },
        inverse,
    );

    let mut in_output = true;
    for stage in &stages[1..] {
        if in_output {
            // SAFETY: `run_stage` only writes initialized values into `scratch`.
            let dst = unsafe { as_uninit_slice_mut(scratch) };
            run_stage(stage, output, dst, inverse);
        } else {
            // SAFETY: `run_stage` only writes initialized values into `output`.
            let dst = unsafe { as_uninit_slice_mut(output) };
            run_stage(stage, scratch, dst, inverse);
        }

        in_output = !in_output;
    }

    debug_assert!(in_output);
}

fn run_stockham_out_of_place<F: Float>(
    stages: &[StockhamStage<F>],
    input: &[Complex<F>],
    output: &mut [Complex<F>],
    scratch_uninit: &mut [MaybeUninit<Complex<F>>],
    inverse: bool,
) {
    debug_assert!(!stages.is_empty());

    if stages.len().is_multiple_of(2) {
        // Even number of stages: input -> scratch -> output -> ... -> output (zero copies).
        run_stage(&stages[0], input, scratch_uninit, inverse);

        // SAFETY: `run_stage` initialized all elements of `scratch_uninit`.
        let scratch = unsafe { assume_init_slice_mut(scratch_uninit) };

        let mut in_output = false;
        for stage in &stages[1..] {
            if in_output {
                // SAFETY: `run_stage` only writes initialized values.
                let dst = unsafe { as_uninit_slice_mut(scratch) };
                run_stage(stage, output, dst, inverse);
            } else {
                // SAFETY: `run_stage` only writes initialized values.
                let dst = unsafe { as_uninit_slice_mut(output) };
                run_stage(stage, scratch, dst, inverse);
            }
            in_output = !in_output;
        }

        debug_assert!(in_output);
    } else {
        // Odd number of stages: input -> output -> scratch -> ... -> output (zero copies).
        // SAFETY: `run_stage` only writes initialized values into `output`.
        run_stage(
            &stages[0],
            input,
            unsafe { as_uninit_slice_mut(output) },
            inverse,
        );

        if stages.len() == 1 {
            return;
        }

        run_stage(&stages[1], output, scratch_uninit, inverse);

        // SAFETY: `run_stage` initialized all elements of `scratch_uninit`.
        let scratch = unsafe { assume_init_slice_mut(scratch_uninit) };

        let mut in_output = false;
        for stage in &stages[2..] {
            if in_output {
                // SAFETY: `run_stage` only writes initialized values.
                let dst = unsafe { as_uninit_slice_mut(scratch) };
                run_stage(stage, output, dst, inverse);
            } else {
                // SAFETY: `run_stage` only writes initialized values.
                let dst = unsafe { as_uninit_slice_mut(output) };
                run_stage(stage, scratch, dst, inverse);
            }
            in_output = !in_output;
        }

        debug_assert!(in_output);
    }
}

#[cfg(feature = "std")]
fn factor_7_smooth_r4(mut n: usize) -> Option<Vec<u8>> {
    let mut radices = Vec::new();

    while n.is_multiple_of(7) {
        radices.push(7);
        n /= 7;
    }
    while n.is_multiple_of(5) {
        radices.push(5);
        n /= 5;
    }
    while n.is_multiple_of(3) {
        radices.push(3);
        n /= 3;
    }

    let mut pow2 = 0usize;
    while n.is_multiple_of(2) {
        pow2 += 1;
        n /= 2;
    }

    if n != 1 || radices.is_empty() && pow2 == 0 {
        return None;
    }

    while pow2 >= 2 {
        radices.push(4);
        pow2 -= 2;
    }
    if pow2 == 1 {
        radices.push(2);
    }

    Some(radices)
}

#[cfg(feature = "std")]
fn factor_7_smooth_r16(mut n: usize) -> Option<Vec<u8>> {
    let mut radices = Vec::new();

    while n.is_multiple_of(7) {
        radices.push(7);
        n /= 7;
    }
    while n.is_multiple_of(5) {
        radices.push(5);
        n /= 5;
    }
    while n.is_multiple_of(3) {
        radices.push(3);
        n /= 3;
    }

    let mut pow2 = 0usize;
    while n.is_multiple_of(2) {
        pow2 += 1;
        n /= 2;
    }

    if n != 1 || radices.is_empty() && pow2 == 0 {
        return None;
    }

    while pow2 >= 4 {
        radices.push(16);
        pow2 -= 4;
    }

    match pow2 {
        0 => {}
        1 => radices.push(2),
        2 => radices.push(4),
        3 => radices.push(8),
        _ => unreachable!(),
    }

    Some(radices)
}

#[cfg(feature = "std")]
fn benchmark_plan_aos<F: Float>(plan: &FftPlan<F>, target_ns: u128) -> u64 {
    use core::hint::black_box;
    use std::time::Instant;

    let n = plan.len();
    let mut buf: Vec<Complex<F>> = (0..n)
        .map(|i| {
            let x = ((i as f64) * 0.137).sin();
            let y = ((i as f64) * 0.293).cos();
            Complex::new(F::from_f64(x), F::from_f64(y))
        })
        .collect();
    let mut mem = alloc_scratch_buffer(plan.scratch_req());

    // Warmup
    let _ = plan.forward_with_stack(&mut buf, MemStack::new(&mut mem));

    let mut iters = 1usize;
    loop {
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = plan.forward_with_stack(black_box(&mut buf), MemStack::new(&mut mem));
        }
        let elapsed = t0.elapsed().as_nanos();
        if elapsed >= target_ns || iters >= 4096 {
            break;
        }
        iters *= 2;
    }

    let mut samples = [0u64; 5];
    for slot in &mut samples {
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = plan.forward_with_stack(black_box(&mut buf), MemStack::new(&mut mem));
        }
        let ns = t0.elapsed().as_nanos() / (iters as u128);
        *slot = ns.min(u64::MAX as u128).max(1) as u64;
    }

    samples.sort_unstable();
    samples[2]
}

#[cfg(feature = "std")]
fn benchmark_plan_soa<F: Float>(plan: &FftPlan<F>, target_ns: u128) -> u64 {
    use core::hint::black_box;
    use std::time::Instant;

    let n = plan.len();
    let mut re: Vec<F> = (0..n)
        .map(|i| F::from_f64(((i as f64) * 0.137).sin()))
        .collect();
    let mut im: Vec<F> = (0..n)
        .map(|i| F::from_f64(((i as f64) * 0.293).cos()))
        .collect();
    let mut mem = alloc_scratch_buffer(plan.split_scratch_req());

    // Warmup
    let _ = plan.forward_split_with_stack(&mut re, &mut im, MemStack::new(&mut mem));

    let mut iters = 1usize;
    loop {
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = plan.forward_split_with_stack(
                black_box(&mut re),
                black_box(&mut im),
                MemStack::new(&mut mem),
            );
        }
        let elapsed = t0.elapsed().as_nanos();
        if elapsed >= target_ns || iters >= 4096 {
            break;
        }
        iters *= 2;
    }

    let mut samples = [0u64; 5];
    for slot in &mut samples {
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = plan.forward_split_with_stack(
                black_box(&mut re),
                black_box(&mut im),
                MemStack::new(&mut mem),
            );
        }
        let ns = t0.elapsed().as_nanos() / (iters as u128);
        *slot = ns.min(u64::MAX as u128).max(1) as u64;
    }

    samples.sort_unstable();
    samples[2]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dct::{DctNorm, DctPlan, DctType};

    #[test]
    fn detected_l3_and_threshold_are_sane() {
        let l3 = detected_l3_bytes();
        assert!(l3 >= 1024 * 1024, "expected L3 >= 1 MiB, got {l3}");
        let t64 = four_step_smooth_threshold::<f64>();
        let t32 = four_step_smooth_threshold::<f32>();
        assert!(t64 >= FOUR_STEP_SMOOTH_THRESHOLD);
        assert!(t32 >= FOUR_STEP_SMOOTH_THRESHOLD);
        assert!(should_use_streaming_stores::<f64>(4_194_304));
        assert!(should_use_streaming_stores::<f32>(4_194_304));
        assert!(!should_use_streaming_stores::<f64>(65_536));
        assert!(!should_use_streaming_stores::<f32>(65_536));
    }

    #[test]
    fn streaming_transpose_matches_standard_for_all_alignments() {
        for &(rows, cols) in &[(4, 16), (8, 32), (16, 16), (17, 29), (4, 65), (8, 65)] {
            let src_stride = padded_trans_stride(cols);
            let mut src_uninit: Vec<MaybeUninit<Complex<f64>>> =
                vec![MaybeUninit::uninit(); rows * src_stride];
            for r in 0..rows {
                for c in 0..cols {
                    src_uninit[r * src_stride + c]
                        .write(Complex::new((r * 100 + c) as f64, (c as f64) * -0.5));
                }
            }

            let mut expected = vec![Complex::new(0.0_f64, 0.0); cols * rows];
            // SAFETY: all `[r * src_stride + c]` initialized above.
            unsafe {
                transpose_complex_strided_from_uninit(
                    &src_uninit,
                    src_stride,
                    &mut expected,
                    rows,
                    rows,
                    cols,
                );
            }

            for offset in 0..8usize {
                let mut storage = vec![Complex::new(-999.0_f64, -999.0); cols * rows + offset + 4];
                let dst = &mut storage[offset..offset + cols * rows];
                // SAFETY: all `[r * src_stride + c]` initialized above.
                unsafe {
                    transpose_complex_strided_from_uninit_streaming(
                        &src_uninit,
                        src_stride,
                        dst,
                        rows,
                        rows,
                        cols,
                    );
                }
                streaming_store_fence();
                assert_eq!(dst, expected.as_slice(), "f64 mismatch at offset {offset}");
            }
        }

        for &(rows, cols) in &[(8, 32), (16, 32), (17, 37), (8, 65)] {
            let src_stride = padded_trans_stride(cols);
            let mut src_uninit: Vec<MaybeUninit<Complex<f32>>> =
                vec![MaybeUninit::uninit(); rows * src_stride];
            for r in 0..rows {
                for c in 0..cols {
                    src_uninit[r * src_stride + c]
                        .write(Complex::new((r * 100 + c) as f32, (c as f32) * -0.25));
                }
            }

            let mut expected = vec![Complex::new(0.0_f32, 0.0); cols * rows];
            // SAFETY: all `[r * src_stride + c]` initialized above.
            unsafe {
                transpose_complex_strided_from_uninit(
                    &src_uninit,
                    src_stride,
                    &mut expected,
                    rows,
                    rows,
                    cols,
                );
            }

            for offset in 0..16usize {
                let mut storage = vec![Complex::new(-999.0_f32, -999.0); cols * rows + offset + 4];
                let dst = &mut storage[offset..offset + cols * rows];
                // SAFETY: all `[r * src_stride + c]` initialized above.
                unsafe {
                    transpose_complex_strided_from_uninit_streaming(
                        &src_uninit,
                        src_stride,
                        dst,
                        rows,
                        rows,
                        cols,
                    );
                }
                streaming_store_fence();
                assert_eq!(dst, expected.as_slice(), "f32 mismatch at offset {offset}");
            }
        }
    }

    #[test]
    fn masked_tails_non_pow2_and_dct2_exact_roundtrip() {
        let lens = [
            3, 5, 6, 7, 9, 10, 11, 12, 14, 15, 18, 20, 25, 30, 45, 60, 100, 120, 127, 135, 360,
            509, 1000, 1500, 4800, 12000,
        ];
        let mut ws = FftWorkspace::new();

        for &n in &lens {
            let plan64 = FftPlan::<f64>::new(n).unwrap();
            let orig64: Vec<Complex<f64>> = (0..n)
                .map(|i| {
                    let x = i as f64;
                    Complex::new((x * 0.173).sin(), (x * 0.311).cos())
                })
                .collect();
            let mut buf64 = orig64.clone();
            plan64.forward_with(&mut buf64, &mut ws).unwrap();
            plan64.inverse_normalized_with(&mut buf64, &mut ws).unwrap();
            let err64 = orig64
                .iter()
                .zip(buf64.iter())
                .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
                .fold(0.0_f64, f64::max);
            assert!(err64 < 1e-12, "f64 roundtrip failed for n={n}: err={err64}");

            let plan32 = FftPlan::<f32>::new(n).unwrap();
            let orig32: Vec<Complex<f32>> = (0..n)
                .map(|i| {
                    let x = i as f32;
                    Complex::new((x * 0.173).sin(), (x * 0.311).cos())
                })
                .collect();
            let mut buf32 = orig32.clone();
            plan32.forward_with(&mut buf32, &mut ws).unwrap();
            plan32.inverse_normalized_with(&mut buf32, &mut ws).unwrap();
            let err32 = orig32
                .iter()
                .zip(buf32.iter())
                .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
                .fold(0.0_f32, f32::max);
            assert!(err32 < 2e-5, "f32 roundtrip failed for n={n}: err={err32}");
        }

        // Verify AVX-512VL masked DCT-II reorder + post across every small/odd/tail length.
        for n in (2..=65).chain([100, 127, 255, 1500]) {
            let d2_64 = DctPlan::<f64>::new(n, DctType::Type2, DctNorm::Ortho).unwrap();
            let d3_64 = DctPlan::<f64>::new(n, DctType::Type3, DctNorm::Ortho).unwrap();
            let inp64: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.271).sin()).collect();
            let mut mid64 = vec![0.0_f64; n];
            let mut out64 = vec![0.0_f64; n];
            d2_64.process_with(&inp64, &mut mid64, &mut ws).unwrap();
            d3_64.process_with(&mid64, &mut out64, &mut ws).unwrap();
            let err64 = inp64
                .iter()
                .zip(out64.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                err64 < 1e-12,
                "f64 DCT-II/III failed for n={n}: err={err64}"
            );

            let d2_32 = DctPlan::<f32>::new(n, DctType::Type2, DctNorm::Ortho).unwrap();
            let d3_32 = DctPlan::<f32>::new(n, DctType::Type3, DctNorm::Ortho).unwrap();
            let inp32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.271).sin()).collect();
            let mut mid32 = vec![0.0_f32; n];
            let mut out32 = vec![0.0_f32; n];
            d2_32.process_with(&inp32, &mut mid32, &mut ws).unwrap();
            d3_32.process_with(&mid32, &mut out32, &mut ws).unwrap();
            let err32 = inp32
                .iter()
                .zip(out32.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(err32 < 2e-5, "f32 DCT-II/III failed for n={n}: err={err32}");
        }
    }

    #[test]
    fn large_streaming_out_of_place_aligned_and_unaligned() {
        let mut ws = FftWorkspace::new();

        // 2M f64 triggers streaming stores on out-of-place execution.
        let n64 = 2_097_152usize;
        let plan64 = FftPlan::<f64>::new(n64).unwrap();
        let mut input64 = vec![Complex::new(0.0_f64, 0.0); n64];
        input64[0] = Complex::new(1.5, -0.5);
        input64[7] = Complex::new(-2.25, 3.0);
        input64[n64 - 11] = Complex::new(0.75, 1.25);

        let mut ip64 = input64.clone();
        plan64.forward_with(&mut ip64, &mut ws).unwrap();

        let mut oop64_storage = vec![Complex::new(0.0_f64, 0.0); n64 + 3];
        // Aligned slice (offset 0)
        plan64
            .forward_out_of_place(
                &input64,
                &mut oop64_storage[..n64],
                ws.stack_for(plan64.scratch_req()),
            )
            .unwrap();
        let err_aligned = ip64
            .iter()
            .zip(oop64_storage[..n64].iter())
            .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
            .fold(0.0_f64, f64::max);
        assert!(
            err_aligned < 1e-13,
            "2M f64 aligned streaming OOP err={err_aligned}"
        );

        // Intentionally unaligned slice (offset 1 -> +16 bytes, not 64B aligned)
        plan64
            .forward_out_of_place(
                &input64,
                &mut oop64_storage[1..n64 + 1],
                ws.stack_for(plan64.scratch_req()),
            )
            .unwrap();
        let err_unaligned = ip64
            .iter()
            .zip(oop64_storage[1..n64 + 1].iter())
            .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
            .fold(0.0_f64, f64::max);
        assert!(
            err_unaligned < 1e-13,
            "2M f64 unaligned streaming OOP err={err_unaligned}"
        );

        // 4M f32 triggers streaming stores on out-of-place FourStep Sweep 2.
        let n32 = 4_194_304usize;
        let plan32 = FftPlan::<f32>::new(n32).unwrap();
        let mut input32 = vec![Complex::new(0.0_f32, 0.0); n32];
        input32[0] = Complex::new(1.5, -0.5);
        input32[13] = Complex::new(-2.25, 3.0);
        input32[n32 - 19] = Complex::new(0.75, 1.25);

        let mut ip32 = input32.clone();
        plan32.forward_with(&mut ip32, &mut ws).unwrap();

        let mut oop32_storage = vec![Complex::new(0.0_f32, 0.0); n32 + 3];
        plan32
            .forward_out_of_place(
                &input32,
                &mut oop32_storage[1..n32 + 1],
                ws.stack_for(plan32.scratch_req()),
            )
            .unwrap();
        let err32 = ip32
            .iter()
            .zip(oop32_storage[1..n32 + 1].iter())
            .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
            .fold(0.0_f32, f32::max);
        assert!(err32 < 1e-5, "4M f32 unaligned streaming OOP err={err32}");
    }
}
