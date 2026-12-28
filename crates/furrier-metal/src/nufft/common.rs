//! Shared ES kernel quadrature, grid/bin selection, coordinate folding, CSR bin sorting, and
//! buffer/parameter helpers for 1D/2D/3D Metal GPU NUFFT plans and Type-3 transforms.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use broomstick_complex::Complex;
use cauldrun_metal::{MetalContext, SharedMetalBuffer};
use furrier_core::{Direction, FftError, NufftOptions, next_fast_len};

use crate::MetalFftError;
use crate::msl::NufftParams;
use crate::plan1d::to_u32;
use crate::scalar::MetalScalar;

const MIN_OVERSAMPLE: f64 = 1.25;
const MIN_KERNEL_WIDTH: usize = 3;
const MAX_ES_BETA: f64 = 36.8;
const ES_BETA_SAFETY: f64 = 0.976;
const GL_POINTS: usize = 48;

pub(super) const BASE_BIN_1D: usize = 16;
pub(super) const BASE_BIN_2D: usize = 8;
pub(super) const BASE_BIN_3D: usize = 4;

pub(super) fn validate_options(options: NufftOptions) -> Result<(), FftError> {
    if !options.tol.is_finite() || options.tol <= 0.0 || options.tol >= 1.0 {
        return Err(FftError::InvalidParameter {
            message: "NUFFT tolerance must be finite and strictly inside (0, 1)".into(),
        });
    }

    if !options.oversample.is_finite() || options.oversample < MIN_OVERSAMPLE {
        return Err(FftError::InvalidParameter {
            message: "NUFFT oversample factor must be finite and at least 1.25".into(),
        });
    }

    Ok(())
}

#[inline]
pub(super) fn validate_finite<S: MetalScalar>(
    coords: &[S],
    msg: &'static str,
) -> Result<(), FftError> {
    for &v in coords {
        if !v.is_finite() {
            return Err(FftError::InvalidParameter {
                message: msg.into(),
            });
        }
    }

    Ok(())
}

pub(super) fn choose_es_params(tol: f64, oversample: f64) -> (usize, f64) {
    let beta_per_w = ES_BETA_SAFETY * PI * (1.0 - 0.5 / oversample);
    let xi0_per_w = PI / (2.0 * oversample);
    let alpha = (beta_per_w * beta_per_w - xi0_per_w * xi0_per_w).sqrt();

    let max_w = ((MAX_ES_BETA / beta_per_w).round() as usize).clamp(MIN_KERNEL_WIDTH, 20);
    let raw_w = (-tol.ln() / alpha).ceil();

    let w = if !raw_w.is_finite() || raw_w >= (max_w as f64) {
        max_w
    } else {
        ((raw_w as usize) + 1).clamp(MIN_KERNEL_WIDTH, max_w)
    };

    let beta = beta_per_w * (w as f64);

    (w, beta)
}

pub(super) fn choose_grid_len(
    num_modes: usize,
    kernel_width: usize,
    oversample: f64,
) -> Result<usize, MetalFftError> {
    let scaled = oversample * (num_modes as f64);
    if !scaled.is_finite() || scaled > ((usize::MAX / 4) as f64) {
        return Err(FftError::SizeOverflow.into());
    }

    let min_nf = (scaled.ceil() as usize)
        .max(2 * kernel_width)
        .max(num_modes.saturating_add(2));

    let half_target = min_nf.div_ceil(2);
    let half_fast = next_fast_len(half_target);
    if half_fast < half_target || half_fast == usize::MAX {
        return Err(FftError::SizeOverflow.into());
    }

    let nf = half_fast.checked_mul(2).ok_or(FftError::SizeOverflow)?;
    let _ = to_u32(nf)?;

    Ok(nf)
}

#[inline]
pub(super) fn choose_bin_grid(nf: usize, w: usize, base_bin: usize) -> (usize, usize) {
    let radius = w.div_ceil(2);
    let bin_size = radius.max(base_bin);
    let num_bins = (nf / bin_size).max(1);

    (bin_size, num_bins)
}

pub(super) struct EsFourierQuad {
    sin_theta: [f64; GL_POINTS],
    coeff: [f64; GL_POINTS],
}

impl EsFourierQuad {
    pub(super) fn new(beta: f64) -> Self {
        let mut sin_theta = [0.0_f64; GL_POINTS];
        let mut coeff = [0.0_f64; GL_POINTS];

        let n = GL_POINTS;
        let half = n / 2;
        let nf = n as f64;

        for i in 0..half {
            let mut t = (PI * ((i as f64) + 0.75) / (nf + 0.5)).cos();
            let mut dp = 0.0_f64;
            let mut converged = false;

            for _ in 0..16 {
                let mut p_prev = 1.0_f64;
                let mut p_curr = t;

                for k in 2..=n {
                    let kf = k as f64;
                    let p_next = ((2.0 * kf - 1.0) * t * p_curr - (kf - 1.0) * p_prev) / kf;
                    p_prev = p_curr;
                    p_curr = p_next;
                }

                dp = nf * (t * p_curr - p_prev) / (t * t - 1.0);
                if converged {
                    break;
                }

                let step = p_curr / dp;
                t -= step;

                if step.abs() <= 1e-15 {
                    converged = true;
                }
            }

            let weight = 2.0 / ((1.0 - t * t) * dp * dp);

            let theta_hi = FRAC_PI_4 * (1.0 + t);
            let (s_hi, c_hi) = theta_hi.sin_cos();
            sin_theta[2 * i] = s_hi;
            coeff[2 * i] = FRAC_PI_2 * weight * c_hi * (beta * (c_hi - 1.0)).exp();

            let theta_lo = FRAC_PI_4 * (1.0 - t);
            let (s_lo, c_lo) = theta_lo.sin_cos();
            sin_theta[2 * i + 1] = s_lo;
            coeff[2 * i + 1] = FRAC_PI_2 * weight * c_lo * (beta * (c_lo - 1.0)).exp();
        }

        Self { sin_theta, coeff }
    }

    #[inline]
    pub(super) fn eval(&self, xi: f64) -> f64 {
        let mut sum = 0.0_f64;

        for i in 0..GL_POINTS {
            sum += self.coeff[i] * (xi * self.sin_theta[i]).cos();
        }

        sum
    }
}

pub(super) fn build_deconv_table<S: MetalScalar>(
    ctx: &MetalContext,
    num_modes: usize,
    grid_len: usize,
    kernel_width: usize,
    quad: &EsFourierQuad,
) -> Result<SharedMetalBuffer, MetalFftError> {
    let half = num_modes / 2;
    let max_abs_k = half.max(num_modes - half - 1);
    let half_w = 0.5 * (kernel_width as f64);
    let xi_step = PI * (kernel_width as f64) / (grid_len as f64);

    let mut deconv_abs = Vec::with_capacity(max_abs_k + 1);
    for m in 0..=max_abs_k {
        let phi_hat = half_w * quad.eval(xi_step * (m as f64));
        deconv_abs.push(S::from_f64(1.0 / phi_hat));
    }

    let mut deconv = Vec::with_capacity(num_modes);
    for idx in 0..num_modes {
        let k_abs = (idx as isize - half as isize).unsigned_abs();
        deconv.push(deconv_abs[k_abs]);
    }

    Ok(S::alloc_real_table(ctx, &deconv)?)
}

#[inline]
fn wrap_to_tau(x: f64) -> f64 {
    const INV_TAU: f64 = 1.0 / TAU;
    const TAU_HI: f64 = 4.0 * 1.570_796_326_734_125_6;
    const TAU_MID: f64 = 4.0 * 6.077_100_506_303_966e-11;
    const TAU_LO: f64 = 4.0 * 2.022_266_248_795_950_6e-21;

    if (0.0..TAU).contains(&x) {
        return x;
    }

    if (-TAU..0.0).contains(&x) {
        let r = x + TAU;
        return if r < TAU { r } else { 0.0 };
    }

    let mut r = if x.abs() < 1_048_576.0 {
        let q = (x * INV_TAU).floor();
        ((x - q * TAU_HI) - q * TAU_MID) - q * TAU_LO
    } else {
        let (s, c) = x.sin_cos();
        let a = s.atan2(c);
        if a < 0.0 { a + TAU } else { a }
    };

    if r < 0.0 {
        r += TAU;
    }

    if r >= TAU {
        r -= TAU;
    }

    if (0.0..TAU).contains(&r) { r } else { 0.0 }
}

#[inline]
pub(super) fn fold_to_grid_scalar<S: MetalScalar>(x: S, nf: usize, inv_h: f64) -> (S, usize) {
    let nf_f64 = nf as f64;
    let u_f64 = wrap_to_tau(x.to_f64()) * inv_h;
    let u_s = S::from_f64(if u_f64 < nf_f64 { u_f64 } else { 0.0 });
    let u_checked = if u_s.to_f64() < nf_f64 && u_s.to_f64() >= 0.0 {
        u_s
    } else {
        S::ZERO
    };
    let cell = (u_checked.to_f64().floor() as usize).min(nf - 1);

    (u_checked, cell)
}

#[inline]
pub(super) fn cis_f64(angle: f64, direction: Direction) -> Complex<f64> {
    let (s, c) = angle.sin_cos();

    match direction {
        Direction::Forward => Complex::new(c, -s),
        Direction::Inverse => Complex::new(c, s),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn make_nufft_params<S: MetalScalar>(
    n: [usize; 3],
    nf: [usize; 3],
    nb: [usize; 3],
    bin_size: [usize; 3],
    num_points: usize,
    kernel_width: usize,
    beta: f64,
) -> Result<NufftParams, MetalFftError> {
    let beta_ds = S::scale_from_f64(beta);
    let half_w_ds = S::scale_from_f64(0.5 * (kernel_width as f64));
    let inv_half_w_ds = S::scale_from_f64(2.0 / (kernel_width as f64));

    Ok(NufftParams {
        n0: to_u32(n[0])?,
        n1: to_u32(n[1])?,
        n2: to_u32(n[2])?,
        nf0: to_u32(nf[0])?,
        nf1: to_u32(nf[1])?,
        nf2: to_u32(nf[2])?,
        nb0: to_u32(nb[0])?,
        nb1: to_u32(nb[1])?,
        nb2: to_u32(nb[2])?,
        bin_size0: to_u32(bin_size[0])?,
        bin_size1: to_u32(bin_size[1])?,
        bin_size2: to_u32(bin_size[2])?,
        num_points: to_u32(num_points)?,
        kernel_width: to_u32(kernel_width)?,
        _pad0: 0,
        _pad1: 0,
        beta_hi: beta_ds[0],
        beta_lo: beta_ds[1],
        half_w_hi: half_w_ds[0],
        half_w_lo: half_w_ds[1],
        inv_half_w_hi: inv_half_w_ds[0],
        inv_half_w_lo: inv_half_w_ds[1],
        _pad2: 0,
        _pad3: 0,
    })
}

pub(super) fn alloc_u32_buffer(
    ctx: &MetalContext,
    data: &[u32],
) -> Result<SharedMetalBuffer, MetalFftError> {
    let len = data.len().max(1);
    let mut buf = ctx.alloc_shared::<u32>(len)?;

    if !data.is_empty() {
        buf.as_mut_slice::<u32>(data.len()).copy_from_slice(data);
    }

    Ok(buf)
}

pub(super) fn alloc_complex_buffer<S: MetalScalar>(
    ctx: &MetalContext,
    data: &[Complex<S>],
) -> Result<SharedMetalBuffer, MetalFftError> {
    let bytes = data
        .len()
        .max(1)
        .checked_mul(S::COMPLEX_BYTES)
        .ok_or(FftError::SizeOverflow)?;
    let mut buf = ctx.alloc_shared_bytes(bytes)?;

    if !data.is_empty() {
        S::upload_complex(data, &mut buf);
    }

    Ok(buf)
}

pub(super) type SortedPoints1D<S> = (Vec<S>, Vec<Complex<S>>, Vec<u32>);
pub(super) type SortedIndices1D<S> = (Vec<S>, Vec<u32>, Vec<u32>);
pub(super) type SortedPoints2D<S> = (Vec<S>, Vec<S>, Vec<Complex<S>>, Vec<u32>);
pub(super) type SortedPoints3D<S> = (Vec<S>, Vec<S>, Vec<S>, Vec<Complex<S>>, Vec<u32>);

/// Counting-sort 1D coordinates `u0` and point permutation indices into CSR bins `0..nb0`
/// without copying strengths to CPU.
pub(super) fn sort_indices_1d<S: MetalScalar>(
    u0: &[S],
    bins: &[usize],
    nb0: usize,
) -> SortedIndices1D<S> {
    let m = u0.len();
    let mut offsets = vec![0u32; nb0 + 1];

    for &b in bins {
        offsets[b + 1] += 1;
    }

    for i in 0..nb0 {
        offsets[i + 1] += offsets[i];
    }

    let mut cursor = offsets[..nb0].to_vec();
    let mut u0_sorted = vec![S::ZERO; m];
    let mut perm = vec![0u32; m];

    for j in 0..m {
        let b = bins[j];
        let pos = cursor[b] as usize;
        cursor[b] += 1;
        u0_sorted[pos] = u0[j];
        perm[pos] = j as u32;
    }

    (u0_sorted, perm, offsets)
}

#[inline]
pub(super) fn upload_u32_into(data: &[u32], dst: &mut SharedMetalBuffer) {
    if !data.is_empty() {
        dst.as_mut_slice::<u32>(data.len()).copy_from_slice(data);
    }
}

/// Counting-sort 1D coordinates `u0` and strengths `c` into CSR bins `0..nb0`.
pub(super) fn sort_points_1d<S: MetalScalar>(
    u0: &[S],
    c: &[Complex<S>],
    bins: &[usize],
    nb0: usize,
) -> SortedPoints1D<S> {
    let m = u0.len();
    let mut offsets = vec![0u32; nb0 + 1];

    for &b in bins {
        offsets[b + 1] += 1;
    }

    for i in 0..nb0 {
        offsets[i + 1] += offsets[i];
    }

    let mut cursor = offsets[..nb0].to_vec();
    let mut u0_sorted = vec![S::ZERO; m];
    let mut c_sorted = vec![Complex::new(S::ZERO, S::ZERO); m];

    for j in 0..m {
        let b = bins[j];
        let pos = cursor[b] as usize;
        cursor[b] += 1;
        u0_sorted[pos] = u0[j];
        c_sorted[pos] = c[j];
    }

    (u0_sorted, c_sorted, offsets)
}

/// Counting-sort 2D coordinates `(u0, u1)` and strengths `c` into CSR bins `0..(nb0 * nb1)`.
pub(super) fn sort_points_2d<S: MetalScalar>(
    u0: &[S],
    u1: &[S],
    c: &[Complex<S>],
    bins: &[usize],
    total_bins: usize,
) -> SortedPoints2D<S> {
    let m = u0.len();
    let mut offsets = vec![0u32; total_bins + 1];

    for &b in bins {
        offsets[b + 1] += 1;
    }

    for i in 0..total_bins {
        offsets[i + 1] += offsets[i];
    }

    let mut cursor = offsets[..total_bins].to_vec();
    let mut u0_sorted = vec![S::ZERO; m];
    let mut u1_sorted = vec![S::ZERO; m];
    let mut c_sorted = vec![Complex::new(S::ZERO, S::ZERO); m];

    for j in 0..m {
        let b = bins[j];
        let pos = cursor[b] as usize;
        cursor[b] += 1;
        u0_sorted[pos] = u0[j];
        u1_sorted[pos] = u1[j];
        c_sorted[pos] = c[j];
    }

    (u0_sorted, u1_sorted, c_sorted, offsets)
}

/// Counting-sort 3D coordinates `(u0, u1, u2)` and strengths `c` into CSR bins `0..(nb0 * nb1 * nb2)`.
pub(super) fn sort_points_3d<S: MetalScalar>(
    u0: &[S],
    u1: &[S],
    u2: &[S],
    c: &[Complex<S>],
    bins: &[usize],
    total_bins: usize,
) -> SortedPoints3D<S> {
    let m = u0.len();
    let mut offsets = vec![0u32; total_bins + 1];

    for &b in bins {
        offsets[b + 1] += 1;
    }

    for i in 0..total_bins {
        offsets[i + 1] += offsets[i];
    }

    let mut cursor = offsets[..total_bins].to_vec();
    let mut u0_sorted = vec![S::ZERO; m];
    let mut u1_sorted = vec![S::ZERO; m];
    let mut u2_sorted = vec![S::ZERO; m];
    let mut c_sorted = vec![Complex::new(S::ZERO, S::ZERO); m];

    for j in 0..m {
        let b = bins[j];
        let pos = cursor[b] as usize;
        cursor[b] += 1;
        u0_sorted[pos] = u0[j];
        u1_sorted[pos] = u1[j];
        u2_sorted[pos] = u2[j];
        c_sorted[pos] = c[j];
    }

    (u0_sorted, u1_sorted, u2_sorted, c_sorted, offsets)
}
