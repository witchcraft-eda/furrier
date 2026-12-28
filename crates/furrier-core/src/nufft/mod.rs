//! 1D, 2D, and 3D Non-Uniform Fast Fourier Transforms (Types 1, 2, and 3).
//!
//! Implements the FINUFFT-style Exponential-of-Semicircle (ES) spreading kernel
//! (Barnett, Magland, & af Klinteberg, *SIAM J. Sci. Comput.* 41(5), C479–C504, 2019)
//! with SIMD-vectorized kernel evaluation/spreading, cache-friendly fine-grid bin
//! bucketing, and Gauss–Legendre Fourier deconvolution in `no_std + alloc` Rust.
//!
//! # Sign & Mode Conventions
//!
//! Let `σ = -1` for [`Direction::Forward`] and `σ = +1` for [`Direction::Inverse`].
//! For `N = num_modes >= 1`, integer Fourier modes along each axis are ordered in
//! centered (`fftshift`) order from `k_min = -(N / 2)` to `k_max = (N - 1) / 2`
//! (so array index `idx` maps to mode `k = idx as isize - (N / 2) as isize`; see
//! [`nufft_mode_indices`]):
//!
//! - **1D Type 1 (non-uniform points to uniform modes):**
//!   `f[k] = sum_{j=0}^{M-1} c[j] * exp(i * σ * k * x[j])`, where `x[j]` is `2π`-periodic.
//! - **1D Type 2 (uniform modes to non-uniform points):**
//!   `c[j] = sum_{k=k_min}^{k_max} f[k] * exp(i * σ * k * x[j])`, where `x[j]` is `2π`-periodic.
//! - **1D Type 3 (non-uniform points to non-uniform frequencies):**
//!   `f[k] = sum_{j=0}^{M-1} c[j] * exp(i * σ * s[k] * x[j])` for arbitrary `x[j], s[k] ∈ R`.
//! - **2D (row-major `shape = (n0, n1)`):** mode `(k0, k1)` lives at `idx0 * n1 + idx1`
//!   with phase `exp(i * σ * (k0 * x[j] + k1 * y[j]))` (Type 3: `s[k] * x[j] + t[k] * y[j]`).
//! - **3D (row-major `shape = (n0, n1, n2)`):** mode `(k0, k1, k2)` lives at
//!   `(idx0 * n1 + idx1) * n2 + idx2` with phase `exp(i * σ * (k0 * x[j] + k1 * y[j] + k2 * z[j]))`
//!   (Type 3: `s[k] * x[j] + t[k] * y[j] + u[k] * z[j]`).

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use broomstick_complex::Complex;
use broomstick_core::{Elementary, Float};
use dyn_stack::{MemBuffer, MemStack, StackReq};

use crate::kernels::{
    ES_POLY_STRIDE, MAX_ES_WIDTH, eval_es_poly_weights, eval_es_weights, interp_complex_row,
    spread_complex_row,
};
use crate::plan1d::check_stack;
use crate::planner::next_fast_len;
use crate::{Direction, FftError, FftPlan, FftPlan2D, FftPlan3D, FftWorkspace};

/// Default relative error tolerance for [`NufftOptions::default`].
const DEFAULT_TOL: f64 = 1e-9;

/// Default fine-grid oversampling ratio (`σ_os = 2.0`, matching FINUFFT).
const DEFAULT_OVERSAMPLE: f64 = 2.0;

/// Minimum supported oversampling ratio (`σ_os >= 1.25`).
const MIN_OVERSAMPLE: f64 = 1.25;

/// Minimum spreading kernel support width (in fine-grid cells).
const MIN_KERNEL_WIDTH: usize = 3;

/// Maximum ES shape parameter `β` so `exp(-β)` stays near `f64` machine epsilon (`~1e-16`),
/// preventing deconvolution rounding amplification from exceeding aliasing error at any `σ_os`.
/// At `σ_os = 2.0` this corresponds to `w <= 16`; at `σ_os = 1.25` to `w <= 20`.
const MAX_ES_BETA: f64 = 36.8;

/// Safety factor in the ES shape parameter `β = γ * π * w * (1 - 1 / (2 * σ_os))`.
/// At `σ_os = 2.0`, `0.976 * π * 0.75 ≈ 2.30`, matching Barnett et al. (2019) Eq. (3.11).
const ES_BETA_SAFETY: f64 = 0.976;

/// Number of Gauss–Legendre nodes on `[0, π/2]` used to evaluate `ψ̂(ξ)` to machine precision.
const GL_POINTS: usize = 48;

/// Minimum number of non-uniform points before activating cache-friendly fine-grid bin bucketing.
const BUCKET_THRESHOLD: usize = 4096;

/// Minimum fine-grid memory footprint (bytes) before activating bin bucketing.
/// Grids fitting comfortably inside L1d cache skip counting-sort overhead altogether.
const BUCKET_MIN_GRID_BYTES: usize = 64 * 1024;

/// Maximum polynomial degree attempted for piecewise Horner ES kernel approximation.
const MAX_ES_POLY_DEG: usize = 18;

/// Fine-grid bin width for 1D cache-friendly point bucketing.
const BIN_WIDTH_1D: usize = 16;

/// Fine-grid tile width per axis for 2D cache-friendly point bucketing.
const BIN_WIDTH_2D: usize = 16;

/// Fine-grid tile width per axis for 3D cache-friendly point bucketing.
const BIN_WIDTH_3D: usize = 8;

/// Configuration options for 1D, 2D, and 3D NUFFT plans and transforms.
///
/// ```rust
/// use furrier_core::NufftOptions;
///
/// let opts = NufftOptions::new(1e-12).with_oversample(2.0);
/// assert_eq!(opts.tol, 1e-12);
/// assert_eq!(opts.oversample, 2.0);
/// ```
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NufftOptions {
    /// Target relative error tolerance in `(0, 1)` (default `1e-9`).
    pub tol: f64,

    /// Fine FFT grid oversampling ratio `σ_os >= 1.25` (default `2.0`).
    pub oversample: f64,
}

impl Default for NufftOptions {
    #[inline]
    fn default() -> Self {
        Self {
            tol: DEFAULT_TOL,
            oversample: DEFAULT_OVERSAMPLE,
        }
    }
}

impl NufftOptions {
    /// Create options targeting relative accuracy `tol` with the default oversampling (`2.0`).
    #[must_use]
    #[inline]
    pub const fn new(tol: f64) -> Self {
        Self {
            tol,
            oversample: DEFAULT_OVERSAMPLE,
        }
    }

    /// Return a copy of these options with an updated target tolerance `tol`.
    #[must_use]
    #[inline]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Return a copy of these options with an updated oversampling ratio `oversample >= 1.25`.
    #[must_use]
    #[inline]
    pub const fn with_oversample(mut self, oversample: f64) -> Self {
        self.oversample = oversample;
        self
    }
}

/// Return the centered integer Fourier mode indices `k` for a transform with `num_modes` outputs.
///
/// For `num_modes >= 1`, entry `idx` equals `idx as isize - (num_modes / 2) as isize`,
/// spanning `-(num_modes / 2) ..= ((num_modes - 1) / 2)`. Returns an empty `Vec` for `0`.
///
/// ```rust
/// use furrier_core::nufft_mode_indices;
///
/// assert_eq!(nufft_mode_indices(4), vec![-2, -1, 0, 1]);
/// assert_eq!(nufft_mode_indices(5), vec![-2, -1, 0, 1, 2]);
/// assert_eq!(nufft_mode_indices(1), vec![0]);
/// ```
#[must_use]
pub fn nufft_mode_indices(num_modes: usize) -> Vec<isize> {
    let half = (num_modes / 2) as isize;

    (0..num_modes).map(|idx| (idx as isize) - half).collect()
}

/// Validate [`NufftOptions`] parameters.
fn validate_options(options: NufftOptions) -> Result<(), FftError> {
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

/// Validate that every coordinate in `coords` is finite.
#[inline]
fn validate_finite<F: Float>(coords: &[F], msg: &'static str) -> Result<(), FftError> {
    for &v in coords {
        if !v.is_finite() {
            return Err(FftError::InvalidParameter {
                message: msg.into(),
            });
        }
    }

    Ok(())
}

/// Choose ES kernel support width `w` and shape parameter `β` for `(tol, oversample)`.
fn choose_es_params(tol: f64, oversample: f64) -> (usize, f64) {
    let beta_per_w = ES_BETA_SAFETY * PI * (1.0 - 0.5 / oversample);
    let xi0_per_w = PI / (2.0 * oversample);
    let alpha = Elementary::sqrt(beta_per_w * beta_per_w - xi0_per_w * xi0_per_w);

    let max_w = (Float::round(MAX_ES_BETA / beta_per_w) as usize).clamp(MIN_KERNEL_WIDTH, 20);

    let raw_w = Float::ceil(-Elementary::ln(tol) / alpha);
    let w = if !raw_w.is_finite() || raw_w >= (max_w as f64) {
        max_w
    } else {
        ((raw_w as usize) + 1).clamp(MIN_KERNEL_WIDTH, max_w)
    };

    let beta = beta_per_w * (w as f64);

    (w, beta)
}

/// Precomputed Gauss–Legendre quadrature for the Fourier transform of the ES kernel:
///
/// `ψ̂(ξ) = ∫_{-1}^{1} ψ(z) cos(ξ z) dz = 2 ∫_{0}^{π/2} exp(β (cos θ - 1)) cos(ξ sin θ) cos θ dθ`.
///
/// The substitution `z = sin θ` removes the `sqrt(1 - z^2)` endpoint singularity completely,
/// making the integrand entire on `C` and giving `< 1e-15` accuracy across all supported `β, ξ`.
struct EsFourierQuad {
    sin_theta: [f64; GL_POINTS],
    coeff: [f64; GL_POINTS],
}

impl EsFourierQuad {
    fn new(beta: f64) -> Self {
        let mut sin_theta = [0.0_f64; GL_POINTS];
        let mut coeff = [0.0_f64; GL_POINTS];

        let n = GL_POINTS;
        let half = n / 2;
        let nf = n as f64;

        for i in 0..half {
            // Asymptotic initial root guess for P_n on (0, 1).
            let mut t = Elementary::cos(PI * ((i as f64) + 0.75) / (nf + 0.5));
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

            // Map both +t and -t from [-1, 1] to θ ∈ [0, π/2] via θ = (π/4)(1 ± t).
            let theta_hi = FRAC_PI_4 * (1.0 + t);
            let (s_hi, c_hi) = Elementary::sin_cos(theta_hi);
            sin_theta[2 * i] = s_hi;
            coeff[2 * i] = FRAC_PI_2 * weight * c_hi * Elementary::exp(beta * (c_hi - 1.0));

            let theta_lo = FRAC_PI_4 * (1.0 - t);
            let (s_lo, c_lo) = Elementary::sin_cos(theta_lo);
            sin_theta[2 * i + 1] = s_lo;
            coeff[2 * i + 1] = FRAC_PI_2 * weight * c_lo * Elementary::exp(beta * (c_lo - 1.0));
        }

        Self { sin_theta, coeff }
    }

    #[inline]
    fn eval(&self, xi: f64) -> f64 {
        let mut sum = 0.0_f64;

        for i in 0..GL_POINTS {
            sum += self.coeff[i] * Elementary::cos(xi * self.sin_theta[i]);
        }

        sum
    }
}

/// Degree in `u = 2 * (xi / xi_max)^2 - 1` of the even Chebyshev fit to the Type-3 ES
/// deconvolution factor `1 / ((w / 2) * ψ̂(xi))` (21 even Chebyshev terms `T_0, T_2, ..., T_40`).
const TYPE3_CHEB_DEG: usize = 20;
const TYPE3_CHEB_NODES: usize = TYPE3_CHEB_DEG + 1;

enum EsDeconvChebMode {
    /// Constant deconvolution when `xi_max == 0`.
    Constant(f64),
    /// Direct degree-20 even Chebyshev fit to `1 / ((w / 2) * ψ̂(xi))`: 20 FMAs, zero trig/exp/div.
    DirectInv([f64; TYPE3_CHEB_NODES]),
    /// Degree-20 even Chebyshev fit to the entire function `(w / 2) * ψ̂(xi)`: 20 FMAs + 1 reciprocal.
    PhiRecip([f64; TYPE3_CHEB_NODES]),
    /// Degree-20 even Chebyshev fit to `-ln((w / 2) * ψ̂(xi))` for extreme dynamic ranges (`os < 1.5`).
    ExpNegLog([f64; TYPE3_CHEB_NODES]),
}

/// Even Chebyshev approximant for the Type-3 NUFFT deconvolution factor
/// `d(xi) = 1 / ((w / 2) * ψ̂(xi))` over `|xi| <= xi_max` to `< 3e-15` relative accuracy,
/// replacing `48` scalar `cos()` calls per axis per target with a 20-step Clenshaw recurrence.
struct EsDeconvCheb {
    inv_xi_max_sq: f64,
    mode: EsDeconvChebMode,
}

impl EsDeconvCheb {
    fn build(quad: &EsFourierQuad, half_w: f64, xi_max: f64) -> Self {
        if !xi_max.is_finite() || xi_max <= 0.0 {
            let val = 1.0 / (half_w * quad.eval(0.0));
            return Self {
                inv_xi_max_sq: 0.0,
                mode: EsDeconvChebMode::Constant(val),
            };
        }

        let inv_xi_max_sq = 1.0 / (xi_max * xi_max);
        let n = TYPE3_CHEB_NODES;
        let nf = n as f64;
        let scale = 2.0 / nf;

        let mut phi_vals = [0.0_f64; TYPE3_CHEB_NODES];
        let mut inv_vals = [0.0_f64; TYPE3_CHEB_NODES];

        for j in 0..n {
            let half_theta = PI * ((2 * j + 1) as f64) / (4.0 * nf);
            let t = Elementary::cos(half_theta);
            let phi_hat = half_w * quad.eval(xi_max * t);
            phi_vals[j] = phi_hat;
            inv_vals[j] = 1.0 / phi_hat;
        }

        // Precompute exact probe values once to pick the fastest mode hitting `<= 2e-15` rel err.
        let mut probe_u = [0.0_f64; 17];
        let mut probe_exact = [0.0_f64; 17];

        for probe in 0..=16 {
            let t = (probe as f64) * 0.0625;
            probe_u[probe] = 2.0 * t * t - 1.0;
            probe_exact[probe] = 1.0 / (half_w * quad.eval(xi_max * t));
        }

        let coeffs_inv = Self::cheb_coeffs(&inv_vals, scale);
        let direct_ok = (0..=16).all(|p| {
            let approx = Self::clenshaw(&coeffs_inv, probe_u[p]);
            (approx - probe_exact[p]).abs() <= 5e-15 * probe_exact[p].abs()
        });

        if direct_ok {
            return Self {
                inv_xi_max_sq,
                mode: EsDeconvChebMode::DirectInv(coeffs_inv),
            };
        }

        let coeffs_phi = Self::cheb_coeffs(&phi_vals, scale);
        let recip_ok = (0..=16).all(|p| {
            let approx = 1.0 / Self::clenshaw(&coeffs_phi, probe_u[p]);
            (approx - probe_exact[p]).abs() <= 5e-15 * probe_exact[p].abs()
        });

        if recip_ok {
            return Self {
                inv_xi_max_sq,
                mode: EsDeconvChebMode::PhiRecip(coeffs_phi),
            };
        }

        let mut neg_log_vals = [0.0_f64; TYPE3_CHEB_NODES];
        for (dst, &phi_hat) in neg_log_vals.iter_mut().zip(phi_vals.iter()) {
            *dst = -Elementary::ln(phi_hat);
        }

        let coeffs_log = Self::cheb_coeffs(&neg_log_vals, scale);

        Self {
            inv_xi_max_sq,
            mode: EsDeconvChebMode::ExpNegLog(coeffs_log),
        }
    }

    fn cheb_coeffs(vals: &[f64; TYPE3_CHEB_NODES], scale: f64) -> [f64; TYPE3_CHEB_NODES] {
        let mut coeffs = [0.0_f64; TYPE3_CHEB_NODES];
        let denom = (2 * TYPE3_CHEB_NODES) as f64;

        for (k, ck) in coeffs.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            let k_scale = PI * (k as f64) / denom;

            for (j, &vj) in vals.iter().enumerate() {
                sum += vj * Elementary::cos(k_scale * ((2 * j + 1) as f64));
            }

            *ck = if k == 0 {
                0.5 * scale * sum
            } else {
                scale * sum
            };
        }

        coeffs
    }

    /// Reinsch-stabilized Clenshaw recurrence avoiding `O(N * eps)` endpoint roundoff near `u = ±1`.
    #[inline]
    fn clenshaw(coeffs: &[f64; TYPE3_CHEB_NODES], u: f64) -> f64 {
        if u >= 0.0 {
            let s = 2.0 * (u - 1.0);
            let mut d = 0.0_f64;
            let mut b = 0.0_f64;

            for &ck in coeffs[1..].iter().rev() {
                d = s * b + d + ck;
                b += d;
            }

            (u - 1.0) * b + d + coeffs[0]
        } else {
            let s = 2.0 * (u + 1.0);
            let mut d = 0.0_f64;
            let mut b = 0.0_f64;

            for &ck in coeffs[1..].iter().rev() {
                d = s * b - d + ck;
                b = d - b;
            }

            (u + 1.0) * b - d + coeffs[0]
        }
    }

    /// Evaluate `1 / ((w / 2) * ψ̂(xi))` for `|xi| <= xi_max`.
    #[inline]
    fn eval_deconv(&self, xi: f64) -> f64 {
        match &self.mode {
            EsDeconvChebMode::Constant(v) => *v,
            EsDeconvChebMode::DirectInv(c) => {
                let t_sq = (xi * xi * self.inv_xi_max_sq).min(1.0);
                Self::clenshaw(c, 2.0 * t_sq - 1.0)
            }
            EsDeconvChebMode::PhiRecip(c) => {
                let t_sq = (xi * xi * self.inv_xi_max_sq).min(1.0);
                1.0 / Self::clenshaw(c, 2.0 * t_sq - 1.0)
            }
            EsDeconvChebMode::ExpNegLog(c) => {
                let t_sq = (xi * xi * self.inv_xi_max_sq).min(1.0);
                Elementary::exp(Self::clenshaw(c, 2.0 * t_sq - 1.0))
            }
        }
    }
}

/// Precompute 1D exact deconvolution weights `d(k) = 1 / ((w / 2) * ψ̂(π * w * |k| / n_f))`
/// in centered mode order, exploiting even symmetry `ψ̂(-ξ) = ψ̂(ξ)`.
fn build_deconv_1d<F: Float>(
    num_modes: usize,
    grid_len: usize,
    kernel_width: usize,
    quad: &EsFourierQuad,
) -> Vec<F> {
    let half = num_modes / 2;
    let max_abs_k = half.max(num_modes - half - 1);
    let half_w = 0.5 * (kernel_width as f64);
    let xi_step = PI * (kernel_width as f64) / (grid_len as f64);

    let mut deconv_abs = Vec::with_capacity(max_abs_k + 1);
    for m in 0..=max_abs_k {
        let phi_hat = half_w * quad.eval(xi_step * (m as f64));
        deconv_abs.push(F::from_f64(1.0 / phi_hat));
    }

    let mut deconv = Vec::with_capacity(num_modes);
    for idx in 0..num_modes {
        let k_abs = (idx as isize - half as isize).unsigned_abs();
        deconv.push(deconv_abs[k_abs]);
    }

    deconv
}

/// Reduce an arbitrary finite angle `x` into `[0, 2π)` with high precision.
#[inline]
fn wrap_to_tau(x: f64) -> f64 {
    const INV_TAU: f64 = 1.0 / TAU;
    // Three-part Cody–Waite decomposition of 2π = 4 * (π/2) (119 bits exact).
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
        let q = Float::floor(x * INV_TAU);
        ((x - q * TAU_HI) - q * TAU_MID) - q * TAU_LO
    } else {
        let (s, c) = Elementary::sin_cos(x);
        let a = Float::atan2(s, c);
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

/// Map a validated finite periodic coordinate `x` into fine-grid units `u ∈ [0, grid_len)`.
#[inline]
fn fold_to_grid_finite(x: f64, grid_len: usize, inv_h: f64) -> f64 {
    let nf_f64 = grid_len as f64;
    let u = wrap_to_tau(x) * inv_h;

    if u < nf_f64 { u } else { 0.0 }
}

/// Precomputed FINUFFT-style piecewise Horner polynomial table for the ES kernel.
///
/// For `u ∈ [0, nf)` with `i0 = ceil(u - w/2)`, `s0 = i0 - u`, and local coordinate
/// `x_loc = 2 * (s0 + w/2) - 1 ∈ [-1, 1]`, tap `m ∈ 0..w` evaluates
/// `ψ((2m - w + 1 + x_loc) / w)` via a verified degree-`degree` monomial polynomial
/// stored degree-major (`coeffs[d * ES_POLY_STRIDE + m]`) for 4-way SIMD Horner evaluation
/// with zero `sqrt` or `exp` calls in the hot loop.
#[derive(Clone, Debug)]
struct EsPolyTable<F: Float> {
    degree: usize,
    coeffs: Vec<F>,
}

impl<F: Float> EsPolyTable<F> {
    fn try_build(w: usize, beta: f64, tol: f64) -> Option<Self> {
        debug_assert!(w <= MAX_ES_WIDTH);

        let is_f32 = core::mem::size_of::<F>() <= 4;
        let max_deg = if is_f32 { 10 } else { MAX_ES_POLY_DEG };
        let min_deg = 4usize.min(max_deg);
        let target_err = if is_f32 {
            (0.05 * tol).max(2.0e-7)
        } else {
            (0.05 * tol).max(2.0e-15)
        };

        let half_taps = w.div_ceil(2);
        let wf = w as f64;

        // Dense verification grid covering [-1, 1] including near-boundary points.
        let mut test_xs = [0.0_f64; 35];
        for (q, slot) in test_xs[..33].iter_mut().enumerate() {
            *slot = -1.0 + 2.0 * (q as f64) / 32.0;
        }
        test_xs[33] = -0.999;
        test_xs[34] = 0.999;

        for deg in min_deg..=max_deg {
            let n_nodes = deg + 1;
            let mut nodes = [0.0_f64; MAX_ES_POLY_DEG + 1];
            for (j, slot) in nodes[..n_nodes].iter_mut().enumerate() {
                let theta = PI * ((2 * j + 1) as f64) / ((2 * n_nodes) as f64);
                *slot = Elementary::cos(theta);
            }

            let mut coeffs = vec![F::ZERO; (deg + 1) * ES_POLY_STRIDE];
            let mut max_err = 0.0_f64;

            for m in 0..half_taps {
                let z_center = (2 * m) as f64 - wf + 1.0;

                // Evaluate ES kernel at Chebyshev nodes on subinterval `m`.
                let mut vals = [0.0_f64; MAX_ES_POLY_DEG + 1];
                for j in 0..n_nodes {
                    let z = (z_center + nodes[j]) / wf;
                    let omz2 = 1.0 - z * z;
                    vals[j] = if omz2 > 0.0 {
                        Elementary::exp(beta * (Elementary::sqrt(omz2) - 1.0))
                    } else {
                        Elementary::exp(-beta)
                    };
                }

                // Compute Chebyshev expansion coefficients `c_k` (`k = 0..=deg`).
                let mut cheb = [0.0_f64; MAX_ES_POLY_DEG + 1];
                let scale = 2.0 / (n_nodes as f64);
                for (k, ck) in cheb[..n_nodes].iter_mut().enumerate() {
                    let mut sum = 0.0_f64;
                    let k_scale = PI * (k as f64) / ((2 * n_nodes) as f64);

                    for (j, &vj) in vals[..n_nodes].iter().enumerate() {
                        sum += vj * Elementary::cos(k_scale * ((2 * j + 1) as f64));
                    }

                    *ck = if k == 0 {
                        0.5 * scale * sum
                    } else {
                        scale * sum
                    };
                }

                // Convert Chebyshev series `sum c_k T_k(x)` to monomial basis `sum a_d x^d`.
                let mut mono = [0.0_f64; MAX_ES_POLY_DEG + 1];
                let mut t_prev = [0.0_f64; MAX_ES_POLY_DEG + 1];
                let mut t_curr = [0.0_f64; MAX_ES_POLY_DEG + 1];
                t_prev[0] = 1.0;
                mono[0] += cheb[0];

                if deg >= 1 {
                    t_curr[1] = 1.0;
                    mono[1] += cheb[1];
                }

                for (k, &ck) in cheb.iter().enumerate().take(deg + 1).skip(2) {
                    let mut t_next = [0.0_f64; MAX_ES_POLY_DEG + 1];
                    for d in 1..=k {
                        t_next[d] += 2.0 * t_curr[d - 1];
                    }
                    for d in 0..=(k - 2) {
                        t_next[d] -= t_prev[d];
                    }
                    for d in 0..=k {
                        mono[d] += ck * t_next[d];
                    }
                    t_prev = t_curr;
                    t_curr = t_next;
                }

                // Store tap `m` and its exact mirror `w - 1 - m` (`a_d(-x) = (-1)^d a_d(x)`).
                let mirror = w - 1 - m;
                for (d, &ad) in mono[..=deg].iter().enumerate() {
                    let v = F::from_f64(ad);
                    coeffs[d * ES_POLY_STRIDE + m] = v;
                    if mirror != m {
                        coeffs[d * ES_POLY_STRIDE + mirror] = if d & 1 == 1 { -v } else { v };
                    }
                }

                // Verify actual F-precision Horner accuracy on the dense test grid.
                for &tx in &test_xs {
                    let xf = F::from_f64(tx);
                    let mut acc = coeffs[deg * ES_POLY_STRIDE + m];
                    for d in (0..deg).rev() {
                        acc = xf.mul_add(acc, coeffs[d * ES_POLY_STRIDE + m]);
                    }

                    let z = (z_center + tx) / wf;
                    let omz2 = 1.0 - z * z;
                    let exact = if omz2 > 0.0 {
                        Elementary::exp(beta * (Elementary::sqrt(omz2) - 1.0))
                    } else {
                        0.0
                    };

                    let err = (acc.to_f64() - exact).abs();
                    if err > max_err {
                        max_err = err;
                    }
                }

                if max_err > target_err {
                    break;
                }
            }

            if max_err <= target_err {
                return Some(Self {
                    degree: deg,
                    coeffs,
                });
            }
        }

        None
    }

    #[inline]
    fn heap_bytes(&self) -> usize {
        self.coeffs.len() * core::mem::size_of::<F>()
    }
}

/// Precomputed ES-kernel support parameters for [`eval_axis_support`].
#[derive(Clone, Copy)]
struct EsKernelSpec<'a, F: Float> {
    w: usize,
    half_w: f64,
    inv_half_w: f64,
    beta: f64,
    poly: Option<&'a EsPolyTable<F>>,
}

/// Evaluate `w` ES weights for coordinate `u ∈ [0, nf)` using the precomputed Horner polynomial
/// table when available (falling back to exact SIMD `sqrt + exp`), returning wrapped start cell `0..nf`.
#[inline]
fn eval_axis_support<F: Float>(
    u: f64,
    nf: usize,
    spec: EsKernelSpec<'_, F>,
    weights_buf: &mut [F; MAX_ES_WIDTH],
) -> usize {
    let i0 = Float::ceil(u - spec.half_w) as isize;
    let s0 = (i0 as f64) - u;

    if let Some(table) = spec.poly {
        let x_loc = (2.0 * (s0 + spec.half_w) - 1.0).clamp(-1.0, 1.0);
        eval_es_poly_weights(
            x_loc,
            &table.coeffs,
            table.degree,
            ES_POLY_STRIDE,
            spec.w,
            weights_buf,
        );
    } else {
        eval_es_weights(s0, spec.inv_half_w, spec.beta, spec.w, weights_buf);
    }

    if i0 < 0 {
        (i0 + (nf as isize)) as usize
    } else {
        i0 as usize
    }
}

/// Accumulate `row[(start + m) % row.len()] += c * weights[m]` using SIMD contiguous row spreads.
#[inline]
fn spread_row_periodic<F: Float>(
    row: &mut [Complex<F>],
    start: usize,
    c: Complex<F>,
    weights: &[F],
) {
    let nf = row.len();
    let w = weights.len();

    if start + w <= nf {
        spread_complex_row(&mut row[start..start + w], c, weights);
    } else {
        let first = nf - start;
        spread_complex_row(&mut row[start..nf], c, &weights[..first]);
        spread_complex_row(&mut row[..w - first], c, &weights[first..w]);
    }
}

/// Compute `sum_m row[(start + m) % row.len()] * weights[m]` using SIMD contiguous row gathers.
#[inline]
fn interp_row_periodic<F: Float>(row: &[Complex<F>], start: usize, weights: &[F]) -> Complex<F> {
    let nf = row.len();
    let w = weights.len();

    if start + w <= nf {
        interp_complex_row(&row[start..start + w], weights)
    } else {
        let first = nf - start;
        let a = interp_complex_row(&row[start..nf], &weights[..first]);
        let b = interp_complex_row(&row[..w - first], &weights[first..w]);

        Complex::new(a.re + b.re, a.im + b.im)
    }
}

/// Compute `exp(i * σ * angle)` in `f64`, where `σ = -1` for Forward and `+1` for Inverse.
#[inline]
fn cis_f64(angle: f64, direction: Direction) -> Complex<f64> {
    let (s, c) = Elementary::sin_cos(angle);

    match direction {
        Direction::Forward => Complex::new(c, -s),
        Direction::Inverse => Complex::new(c, s),
    }
}

/// Choose an even 7-smooth fine grid size `nf >= ceil(oversample * num_modes)` and `nf >= 2 * w`.
fn choose_grid_len(
    num_modes: usize,
    kernel_width: usize,
    oversample: f64,
) -> Result<usize, FftError> {
    let scaled = oversample * (num_modes as f64);

    if !scaled.is_finite() || scaled > ((usize::MAX / 4) as f64) {
        return Err(FftError::SizeOverflow);
    }

    let min_nf = (Float::ceil(scaled) as usize)
        .max(2 * kernel_width)
        .max(num_modes.saturating_add(2));

    let half_target = min_nf.div_ceil(2);
    let half_fast = next_fast_len(half_target);

    if half_fast < half_target || half_fast == usize::MAX {
        return Err(FftError::SizeOverflow);
    }

    half_fast.checked_mul(2).ok_or(FftError::SizeOverflow)
}

/// Whether bin bucketing should activate for `(num_points, num_bins, grid_elems)` on `Complex<F>`.
#[inline]
fn should_bucket<F: Float>(num_points: usize, num_bins: usize, grid_elems: usize) -> bool {
    num_points >= BUCKET_THRESHOLD
        && num_bins > 1
        && grid_elems.saturating_mul(core::mem::size_of::<Complex<F>>()) > BUCKET_MIN_GRID_BYTES
}

/// Scratch requirement for single-pass counting-sort bin bucketing over `num_bins` bins and `num_points` points.
#[inline]
fn bucket_scratch_req<F: Float>(num_bins: usize, num_points: usize, grid_elems: usize) -> StackReq {
    if !should_bucket::<F>(num_points, num_bins, grid_elems) {
        return StackReq::EMPTY;
    }

    StackReq::new::<usize>(num_bins + 1)
        .and(StackReq::new::<u32>(num_points))
        .and(StackReq::new::<usize>(num_points))
}

/// Execute `run(order)` with `order[0..bins.len()]` sorted by precomputed fine-grid bin index
/// via single-pass counting sort.
#[inline]
fn sort_by_bins<R>(bins: &[u32], num_bins: usize, stack: &mut MemStack, run: R)
where
    R: FnOnce(&[usize]),
{
    let (mut offsets, rest) = stack.make_with(num_bins + 1, |_| 0usize);

    for &b in bins {
        offsets[b as usize] += 1;
    }

    let mut acc = 0usize;
    for slot in offsets.iter_mut().take(num_bins) {
        let c = *slot;
        *slot = acc;
        acc += c;
    }
    offsets[num_bins] = acc;

    let (mut order, _) = rest.make_with(bins.len(), |_| 0usize);

    for (j, &b) in bins.iter().enumerate() {
        let bi = b as usize;
        let pos = offsets[bi];
        offsets[bi] = pos + 1;
        order[pos] = j;
    }

    run(&order);
}

mod plan1d;
mod plan2d;
mod plan3d;
mod type3;

#[cfg(test)]
mod tests;

pub use plan1d::{NufftPlan1D, nufft1d1, nufft1d2};
pub use plan2d::{NufftPlan2D, nufft2d1, nufft2d2};
pub use plan3d::{NufftPlan3D, nufft3d1, nufft3d2};
pub use type3::{
    nufft1d3, nufft1d3_with_options, nufft2d3, nufft2d3_with_options, nufft3d3,
    nufft3d3_with_options,
};
