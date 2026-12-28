use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;

use crate::FftError;
use crate::plan2d::padded_trans_stride;
use crate::twiddle::twiddle;
#[cfg(feature = "std")]
use crate::workspace::alloc_scratch_buffer;
#[cfg(feature = "std")]
use dyn_stack::MemStack;

use super::cache::{
    four_step_aos_panel_width, four_step_smooth_threshold, four_step_split_panel_width,
    padded_real_stride,
};
use super::{
    DifSplitData, FftPlan, FourStepData, RaderData, Radix, StockhamStage, VerticalFourStepData,
};

pub(super) fn factor_7_smooth(mut n: usize) -> Option<Vec<Radix>> {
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
pub(super) fn split_four_step_smooth(n: usize) -> Option<(usize, usize)> {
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

pub(super) fn build_stockham_stages<F: Float>(
    len: usize,
    radices: &[Radix],
) -> Vec<StockhamStage<F>> {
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

pub(super) fn build_four_step<F: Float>(n1: usize, n2: usize) -> Result<FourStepData<F>, FftError> {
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

pub(super) fn build_vfft_twiddles<F: Float>(n: usize) -> Vec<Complex<F>> {
    match n {
        16 => Vec::new(),
        32 => build_fixed_32_twiddles().to_vec(),
        64 => build_fixed_64_twiddles().to_vec(),
        128 => build_fixed_128_twiddles().to_vec(),
        _ => unreachable!(),
    }
}

pub(super) fn build_vertical_four_step<F: Float>(n1: usize, n2: usize) -> VerticalFourStepData<F> {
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

pub(super) fn is_prime(n: usize) -> bool {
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

pub(super) fn build_rader<F: Float>(p: usize) -> Result<RaderData<F>, FftError> {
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
pub(super) const fn split_plane_len(len: usize) -> usize {
    if len >= 256 && len.is_multiple_of(256) {
        len + 32
    } else {
        len
    }
}

/// Build a cache-blocked recursive DIF radix-4 or radix-8 split for medium L1/L2-resident smooth
/// lengths below [`FOUR_STEP_SMOOTH_THRESHOLD`] so each contiguous sub-FFT stays hot inside
/// Zen 5's 48 KiB L1d / 1 MiB L2 with zero power-of-two conflict misses.
pub(super) fn try_build_dif_split<F: Float>(
    len: usize,
) -> Result<Option<DifSplitData<F>>, FftError> {
    if !(4_096..four_step_smooth_threshold::<F>()).contains(&len) {
        return Ok(None);
    }

    #[cfg(target_arch = "aarch64")]
    let prefer_r4 = len.is_multiple_of(4)
        && (len / 4 <= 4_096 || (len == 65_536 && core::mem::size_of::<F>() == 8));
    #[cfg(not(target_arch = "aarch64"))]
    let prefer_r4 = len.is_multiple_of(4) && len / 4 <= 2_048;

    let radix = if prefer_r4 {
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

pub(super) fn build_fixed_32_twiddles<F: Float>() -> Box<[Complex<F>; 24]> {
    let mut tw = [Complex::new(F::ONE, F::ZERO); 24];

    for k1 in 1..4 {
        for n2 in 0..8 {
            tw[(k1 - 1) * 8 + n2] = twiddle(k1 * n2, 32, false);
        }
    }

    Box::new(tw)
}

pub(super) fn build_fixed_64_twiddles<F: Float>() -> Box<[Complex<F>; 56]> {
    let mut tw = [Complex::new(F::ONE, F::ZERO); 56];

    for k1 in 1..8 {
        for n2 in 0..8 {
            tw[(k1 - 1) * 8 + n2] = twiddle(k1 * n2, 64, false);
        }
    }

    Box::new(tw)
}

pub(super) fn build_fixed_128_twiddles<F: Float>() -> Box<[Complex<F>; 112]> {
    let mut tw = [Complex::new(F::ONE, F::ZERO); 112];

    for k1 in 1..8 {
        for n2 in 0..16 {
            tw[(k1 - 1) * 16 + n2] = twiddle(k1 * n2, 128, false);
        }
    }

    Box::new(tw)
}

#[cfg(feature = "std")]
pub(super) fn factor_7_smooth_r4(mut n: usize) -> Option<Vec<u8>> {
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
pub(super) fn factor_7_smooth_r16(mut n: usize) -> Option<Vec<u8>> {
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
pub(super) fn benchmark_plan_aos<F: Float>(plan: &FftPlan<F>, target_ns: u128) -> u64 {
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
pub(super) fn benchmark_plan_soa<F: Float>(plan: &FftPlan<F>, target_ns: u128) -> u64 {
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
