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

use crate::kernels::{MAX_ES_WIDTH, eval_es_weights, interp_complex_row, spread_complex_row};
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

/// Evaluate `w` ES weights for coordinate `u ∈ [0, nf)` and return the wrapped start cell `0..nf`.
#[inline]
fn eval_axis_support<F: Float>(
    u: f64,
    nf: usize,
    w: usize,
    half_w: f64,
    inv_half_w: f64,
    beta: f64,
    weights_buf: &mut [F; MAX_ES_WIDTH],
) -> usize {
    let i0 = Float::ceil(u - half_w) as isize;
    let s0 = (i0 as f64) - u;

    eval_es_weights(s0, inv_half_w, beta, w, weights_buf);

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

/// Scratch requirement for counting-sort bin bucketing over `num_bins` bins and `num_points` points.
#[inline]
fn bucket_scratch_req(num_bins: usize, num_points: usize) -> StackReq {
    if num_points < BUCKET_THRESHOLD || num_bins <= 1 {
        return StackReq::EMPTY;
    }

    StackReq::new::<usize>(num_bins + 1).and(StackReq::new::<usize>(num_points))
}

/// Execute `f(order)` with `order[0..num_points]` sorted by fine-grid bin index via counting sort.
fn with_bucketed_order<B, R>(
    num_points: usize,
    num_bins: usize,
    stack: &mut MemStack,
    bin_of: B,
    run: R,
) where
    B: Fn(usize) -> usize,
    R: FnOnce(&[usize]),
{
    let (mut offsets, rest) = stack.make_with(num_bins + 1, |_| 0usize);

    for j in 0..num_points {
        offsets[bin_of(j)] += 1;
    }

    let mut acc = 0usize;
    for slot in offsets.iter_mut().take(num_bins) {
        let c = *slot;
        *slot = acc;
        acc += c;
    }
    offsets[num_bins] = acc;

    let (mut order, _) = rest.make_with(num_points, |_| 0usize);

    for j in 0..num_points {
        let b = bin_of(j);
        let pos = offsets[b];
        offsets[b] = pos + 1;
        order[pos] = j;
    }

    run(&order);
}

// ============================================================================
// 1D NUFFT Plan & Convenience Functions
// ============================================================================

/// Reusable 1D Non-Uniform FFT plan supporting both Type 1 and Type 2 transforms.
///
/// The plan precomputes the oversampled 7-smooth [`FftPlan`] and exact ES kernel
/// deconvolution weights for `num_modes` centered Fourier modes, and can be executed
/// repeatedly on arbitrary non-uniform point sets `x` using caller-owned [`MemStack`]
/// or [`FftWorkspace`] scratch with zero heap allocations.
///
/// ```rust
/// use furrier_core::{Complex64, Direction, FftWorkspace, NufftOptions, NufftPlan1D};
///
/// let plan = NufftPlan1D::<f64>::new(16, NufftOptions::new(1e-10)).unwrap();
/// let mut ws = FftWorkspace::new();
///
/// let x = [0.1_f64, -1.7, 2.4, 5.1];
/// let strengths = [
///     Complex64::new(1.0, 0.2),
///     Complex64::new(-0.5, 0.8),
///     Complex64::new(0.3, -0.4),
///     Complex64::new(0.9, 0.1),
/// ];
///
/// // Type 1: non-uniform points -> 16 centered modes k ∈ {-8..=7}
/// let mut modes = vec![Complex64::new(0.0, 0.0); plan.num_modes()];
/// plan.type1_with(&x, &strengths, &mut modes, Direction::Forward, &mut ws)
///     .unwrap();
///
/// // Type 2: evaluate those modes back at non-uniform points
/// let mut evals = vec![Complex64::new(0.0, 0.0); x.len()];
/// plan.type2_with(&x, &modes, &mut evals, Direction::Inverse, &mut ws)
///     .unwrap();
/// assert_eq!(evals.len(), x.len());
/// ```
#[derive(Clone, Debug)]
pub struct NufftPlan1D<F: Float> {
    num_modes: usize,
    grid_len: usize,
    kernel_width: usize,
    beta: f64,
    tol: f64,
    oversample: f64,
    deconv: Vec<F>,
    fft: FftPlan<F>,
}

impl<F: Float> NufftPlan1D<F> {
    /// Construct a reusable 1D NUFFT plan for `num_modes >= 1` centered integer modes.
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if `num_modes == 0`.
    /// - [`FftError::InvalidParameter`] if `options.tol` is outside `(0, 1)`,
    ///   `options.oversample < 1.25`, or either option is non-finite.
    /// - [`FftError::SizeOverflow`] if the oversampled FFT grid size overflows `usize`.
    pub fn new(num_modes: usize, options: NufftOptions) -> Result<Self, FftError> {
        if num_modes == 0 {
            return Err(FftError::ZeroLength);
        }

        validate_options(options)?;

        let (kernel_width, beta) = choose_es_params(options.tol, options.oversample);
        let grid_len = choose_grid_len(num_modes, kernel_width, options.oversample)?;
        let fft = FftPlan::<F>::new(grid_len)?;

        let quad = EsFourierQuad::new(beta);
        let deconv = build_deconv_1d(num_modes, grid_len, kernel_width, &quad);

        Ok(Self {
            num_modes,
            grid_len,
            kernel_width,
            beta,
            tol: options.tol,
            oversample: options.oversample,
            deconv,
            fft,
        })
    }

    /// Number of centered Fourier modes `N`.
    #[must_use]
    #[inline]
    pub fn num_modes(&self) -> usize {
        self.num_modes
    }

    /// Oversampled 7-smooth fine FFT grid length `n_f`.
    #[must_use]
    #[inline]
    pub fn grid_len(&self) -> usize {
        self.grid_len
    }

    /// Spreading kernel support width `w` (in fine-grid cells).
    #[must_use]
    #[inline]
    pub fn kernel_width(&self) -> usize {
        self.kernel_width
    }

    /// Target relative error tolerance `tol`.
    #[must_use]
    #[inline]
    pub fn tol(&self) -> f64 {
        self.tol
    }

    /// Configured oversampling ratio `σ_os`.
    #[must_use]
    #[inline]
    pub fn oversample(&self) -> f64 {
        self.oversample
    }

    /// Integer Fourier mode index `k` corresponding to output/mode slice position `idx`.
    ///
    /// Maps `idx ∈ 0..num_modes` to `k = idx as isize - (num_modes / 2) as isize`.
    #[must_use]
    #[inline]
    pub fn mode_index(&self, idx: usize) -> isize {
        (idx as isize) - ((self.num_modes / 2) as isize)
    }

    /// Return all centered integer Fourier mode indices `k` in slice order.
    #[must_use]
    pub fn modes(&self) -> Vec<isize> {
        nufft_mode_indices(self.num_modes)
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>() + self.deconv.len() * size_of::<F>() + self.fft.estimated_bytes()
    }

    /// Minimum scratch memory requirement for [`Self::type1_with_stack`] and [`Self::type2_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        StackReq::new::<Complex<F>>(self.grid_len).and(self.fft.scratch_req())
    }

    /// Scratch memory requirement enabling cache-friendly fine-grid bin bucketing for `num_points >= 4096`.
    ///
    /// Used automatically by [`Self::type1_with`], [`Self::type2_with`], [`Self::type1`], and [`Self::type2`].
    #[must_use]
    pub fn bucketed_scratch_req(&self, num_points: usize) -> StackReq {
        let num_bins = self.grid_len.div_ceil(BIN_WIDTH_1D);
        let inner = self
            .fft
            .scratch_req()
            .or(bucket_scratch_req(num_bins, num_points));

        StackReq::new::<Complex<F>>(self.grid_len).and(inner)
    }

    /// Internal fine-grid 1D FFT plan accessor for `furrier-parallel`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn fft_plan(&self) -> &FftPlan<F> {
        &self.fft
    }

    /// Internal ES shape parameter `β` for `furrier-parallel`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Internal deconvolution weights for `furrier-parallel`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn deconv_weights(&self) -> &[F] {
        &self.deconv
    }

    /// Internal wrapped start cell `0..grid_len` for finite coordinate `x` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn fold_start_cell(&self, x: F) -> usize {
        let inv_h = (self.grid_len as f64) / TAU;
        let half_w = 0.5 * (self.kernel_width as f64);
        let u = fold_to_grid_finite(x.to_f64(), self.grid_len, inv_h);
        let i0 = Float::ceil(u - half_w) as isize;

        if i0 < 0 {
            (i0 + (self.grid_len as isize)) as usize
        } else {
            i0 as usize
        }
    }

    /// Internal single-point SIMD spread onto two disjoint periodic halves
    /// (`first` covering `[first_offset .. nf]` and `second` covering `[0 .. second.len()]`).
    ///
    /// Used by `furrier-parallel` for 100% safe lock-free two-color stripe spreading.
    #[doc(hidden)]
    #[inline]
    pub fn spread_point_into_pair(
        &self,
        first: &mut [Complex<F>],
        first_offset: usize,
        second: &mut [Complex<F>],
        x: F,
        c: Complex<F>,
    ) {
        let nf = self.grid_len;
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h = (nf as f64) / TAU;

        let mut weights = [F::ZERO; MAX_ES_WIDTH];
        let u = fold_to_grid_finite(x.to_f64(), nf, inv_h);
        let start = eval_axis_support(u, nf, w, half_w, inv_half_w, self.beta, &mut weights);

        debug_assert!(start >= first_offset);
        let local = start - first_offset;

        if local + w <= first.len() {
            spread_complex_row(&mut first[local..local + w], c, &weights[..w]);
        } else {
            let n1 = first.len() - local;
            spread_complex_row(&mut first[local..], c, &weights[..n1]);
            spread_complex_row(&mut second[..w - n1], c, &weights[n1..w]);
        }
    }

    /// Internal single-point SIMD spread onto `grid` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn spread_point_finite(&self, grid: &mut [Complex<F>], x: F, c: Complex<F>) {
        let nf = self.grid_len;
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h = (nf as f64) / TAU;

        let mut weights = [F::ZERO; MAX_ES_WIDTH];
        let u = fold_to_grid_finite(x.to_f64(), nf, inv_h);
        let start = eval_axis_support(u, nf, w, half_w, inv_half_w, self.beta, &mut weights);

        spread_row_periodic(grid, start, c, &weights[..w]);
    }

    /// Internal single-point SIMD interpolation from `grid` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn interp_point_finite(&self, grid: &[Complex<F>], x: F) -> Complex<F> {
        let nf = self.grid_len;
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h = (nf as f64) / TAU;

        let mut weights = [F::ZERO; MAX_ES_WIDTH];
        let u = fold_to_grid_finite(x.to_f64(), nf, inv_h);
        let start = eval_axis_support(u, nf, w, half_w, inv_half_w, self.beta, &mut weights);

        interp_row_periodic(grid, start, &weights[..w])
    }

    /// Internal centered mode extraction + deconvolution (for `furrier-parallel`).
    #[doc(hidden)]
    pub fn extract_deconv_modes(&self, grid: &[Complex<F>], output: &mut [Complex<F>]) {
        let nf = self.grid_len;
        let half = self.num_modes / 2;
        let pos_len = self.num_modes - half;

        for ((dst, &val), &d) in output[..half]
            .iter_mut()
            .zip(grid[nf - half..nf].iter())
            .zip(self.deconv[..half].iter())
        {
            *dst = Complex::new(val.re * d, val.im * d);
        }

        for ((dst, &val), &d) in output[half..]
            .iter_mut()
            .zip(grid[..pos_len].iter())
            .zip(self.deconv[half..].iter())
        {
            *dst = Complex::new(val.re * d, val.im * d);
        }
    }

    /// Internal centered mode deconvolution + zero-padded embedding (for `furrier-parallel`).
    #[doc(hidden)]
    pub fn embed_deconv_modes(&self, modes: &[Complex<F>], grid: &mut [Complex<F>]) {
        let nf = self.grid_len;
        let half = self.num_modes / 2;
        let pos_len = self.num_modes - half;

        for ((dst, &val), &d) in grid[nf - half..nf]
            .iter_mut()
            .zip(modes[..half].iter())
            .zip(self.deconv[..half].iter())
        {
            *dst = Complex::new(val.re * d, val.im * d);
        }

        for ((dst, &val), &d) in grid[..pos_len]
            .iter_mut()
            .zip(modes[half..].iter())
            .zip(self.deconv[half..].iter())
        {
            *dst = Complex::new(val.re * d, val.im * d);
        }
    }

    /// Execute a 1D Type-1 NUFFT (non-uniform points to uniform modes) using caller scratch.
    ///
    /// Computes `output[idx] = sum_{j=0}^{M-1} strengths[j] * exp(i * σ * k * x[j])`
    /// for `k = self.mode_index(idx)`. Empty inputs (`x.is_empty() && strengths.is_empty()`)
    /// fill `output` with zeros.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != strengths.len()` or
    ///   `output.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` is non-finite.
    /// - [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn type1_with_stack(
        &self,
        x: &[F],
        strengths: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if x.len() != strengths.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: strengths.len(),
            });
        }

        if output.len() != self.num_modes {
            return Err(FftError::LengthMismatch {
                expected: self.num_modes,
                actual: output.len(),
            });
        }

        if x.is_empty() {
            output.fill(Complex::new(F::ZERO, F::ZERO));
            return Ok(());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;
        check_stack(stack, self.scratch_req())?;

        let (mut grid, rest) = stack.make_with(self.grid_len, |_| Complex::new(F::ZERO, F::ZERO));

        let nf = self.grid_len;
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h = (nf as f64) / TAU;
        let beta = self.beta;

        // Step 1: Spread each non-uniform source onto w fine-grid cells (bucketed for large M).
        let num_bins = nf.div_ceil(BIN_WIDTH_1D);
        let b_req = bucket_scratch_req(num_bins, x.len());
        let mut weights = [F::ZERO; MAX_ES_WIDTH];

        if x.len() >= BUCKET_THRESHOLD && num_bins > 1 && rest.can_hold(b_req) {
            with_bucketed_order(
                x.len(),
                num_bins,
                rest,
                |j| {
                    let u = fold_to_grid_finite(x[j].to_f64(), nf, inv_h);
                    ((u as usize) / BIN_WIDTH_1D).min(num_bins - 1)
                },
                |order| {
                    for &j in order {
                        let u = fold_to_grid_finite(x[j].to_f64(), nf, inv_h);
                        let start =
                            eval_axis_support(u, nf, w, half_w, inv_half_w, beta, &mut weights);

                        spread_row_periodic(&mut grid, start, strengths[j], &weights[..w]);
                    }
                },
            );
        } else {
            for (&xj, &cj) in x.iter().zip(strengths.iter()) {
                let u = fold_to_grid_finite(xj.to_f64(), nf, inv_h);
                let start = eval_axis_support(u, nf, w, half_w, inv_half_w, beta, &mut weights);

                spread_row_periodic(&mut grid, start, cj, &weights[..w]);
            }
        }

        // Step 2: Unnormalized fine-grid FFT in the requested direction.
        self.fft.process_with_stack(&mut grid, direction, rest)?;

        // Step 3: Extract centered modes and multiply by ES deconvolution weights.
        self.extract_deconv_modes(&grid, output);

        Ok(())
    }

    /// Execute a 1D Type-1 NUFFT reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != strengths.len()` or
    ///   `output.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` is non-finite.
    #[inline]
    pub fn type1_with(
        &self,
        x: &[F],
        strengths: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.bucketed_scratch_req(x.len()));
        self.type1_with_stack(x, strengths, output, direction, stack)
    }

    /// Execute a 1D Type-1 NUFFT, returning a newly allocated `Vec` of `num_modes` modes.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != strengths.len()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` is non-finite.
    pub fn type1(
        &self,
        x: &[F],
        strengths: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, FftError> {
        let mut output = vec![Complex::new(F::ZERO, F::ZERO); self.num_modes];
        let mut mem = MemBuffer::new(self.bucketed_scratch_req(x.len()));

        self.type1_with_stack(
            x,
            strengths,
            &mut output,
            direction,
            MemStack::new(&mut mem),
        )?;

        Ok(output)
    }

    /// Execute a 1D Type-2 NUFFT (uniform modes to non-uniform points) using caller scratch.
    ///
    /// Computes `output[j] = sum_{idx=0}^{N-1} modes[idx] * exp(i * σ * k * x[j])`
    /// where `k = self.mode_index(idx)`. Empty target slices (`x.is_empty() && output.is_empty()`)
    /// succeed as a no-op.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `modes.len() != self.num_modes()` or
    ///   `output.len() != x.len()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` is non-finite.
    /// - [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn type2_with_stack(
        &self,
        x: &[F],
        modes: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if modes.len() != self.num_modes {
            return Err(FftError::LengthMismatch {
                expected: self.num_modes,
                actual: modes.len(),
            });
        }

        if output.len() != x.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: output.len(),
            });
        }

        if x.is_empty() {
            return Ok(());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;
        check_stack(stack, self.scratch_req())?;

        let (mut grid, rest) = stack.make_with(self.grid_len, |_| Complex::new(F::ZERO, F::ZERO));

        // Step 1: Deconvolve centered modes and embed into the zero-padded fine grid.
        self.embed_deconv_modes(modes, &mut grid);

        // Step 2: Unnormalized fine-grid FFT in the requested direction.
        self.fft.process_with_stack(&mut grid, direction, rest)?;

        // Step 3: Interpolate from w fine-grid cells at each target coordinate.
        let nf = self.grid_len;
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h = (nf as f64) / TAU;
        let beta = self.beta;

        let num_bins = nf.div_ceil(BIN_WIDTH_1D);
        let b_req = bucket_scratch_req(num_bins, x.len());
        let mut weights = [F::ZERO; MAX_ES_WIDTH];

        if x.len() >= BUCKET_THRESHOLD && num_bins > 1 && rest.can_hold(b_req) {
            with_bucketed_order(
                x.len(),
                num_bins,
                rest,
                |j| {
                    let u = fold_to_grid_finite(x[j].to_f64(), nf, inv_h);
                    ((u as usize) / BIN_WIDTH_1D).min(num_bins - 1)
                },
                |order| {
                    for &j in order {
                        let u = fold_to_grid_finite(x[j].to_f64(), nf, inv_h);
                        let start =
                            eval_axis_support(u, nf, w, half_w, inv_half_w, beta, &mut weights);

                        output[j] = interp_row_periodic(&grid, start, &weights[..w]);
                    }
                },
            );
        } else {
            for (&xj, out) in x.iter().zip(output.iter_mut()) {
                let u = fold_to_grid_finite(xj.to_f64(), nf, inv_h);
                let start = eval_axis_support(u, nf, w, half_w, inv_half_w, beta, &mut weights);

                *out = interp_row_periodic(&grid, start, &weights[..w]);
            }
        }

        Ok(())
    }

    /// Execute a 1D Type-2 NUFFT reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `modes.len() != self.num_modes()` or
    ///   `output.len() != x.len()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` is non-finite.
    #[inline]
    pub fn type2_with(
        &self,
        x: &[F],
        modes: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.bucketed_scratch_req(x.len()));
        self.type2_with_stack(x, modes, output, direction, stack)
    }

    /// Execute a 1D Type-2 NUFFT, returning a newly allocated `Vec` of `x.len()` evaluations.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `modes.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` is non-finite.
    pub fn type2(
        &self,
        x: &[F],
        modes: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, FftError> {
        let mut output = vec![Complex::new(F::ZERO, F::ZERO); x.len()];
        let mut mem = MemBuffer::new(self.bucketed_scratch_req(x.len()));

        self.type2_with_stack(x, modes, &mut output, direction, MemStack::new(&mut mem))?;

        Ok(output)
    }
}

/// One-shot 1D Type-1 NUFFT (non-uniform points `x` with `strengths` to `num_modes` uniform modes).
///
/// Computes `f[idx] = sum_{j=0}^{M-1} strengths[j] * exp(i * σ * k * x[j])` for centered
/// integer modes `k = idx as isize - (num_modes / 2) as isize` to relative accuracy `tol`.
///
/// # Errors
///
/// Propagates validation errors from [`NufftPlan1D::new`] and [`NufftPlan1D::type1`].
pub fn nufft1d1<F: Float>(
    x: &[F],
    strengths: &[Complex<F>],
    num_modes: usize,
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    let plan = NufftPlan1D::<F>::new(num_modes, NufftOptions::new(tol))?;
    plan.type1(x, strengths, direction)
}

/// One-shot 1D Type-2 NUFFT (uniform centered `modes` evaluated at non-uniform points `x`).
///
/// Computes `c[j] = sum_{idx=0}^{N-1} modes[idx] * exp(i * σ * k * x[j])` for centered
/// integer modes `k = idx as isize - (modes.len() / 2) as isize` to relative accuracy `tol`.
///
/// # Errors
///
/// Propagates validation errors from [`NufftPlan1D::new`] and [`NufftPlan1D::type2`].
pub fn nufft1d2<F: Float>(
    x: &[F],
    modes: &[Complex<F>],
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    let plan = NufftPlan1D::<F>::new(modes.len(), NufftOptions::new(tol))?;
    plan.type2(x, modes, direction)
}

// ============================================================================
// 2D NUFFT Plan & Convenience Functions
// ============================================================================

/// Reusable 2D Non-Uniform FFT plan supporting both Type 1 and Type 2 transforms.
///
/// Modes are stored in row-major order of shape `(n0, n1)` (`modes[idx0 * n1 + idx1]`
/// corresponds to centered integer mode `(k0, k1)` where
/// `k0 = idx0 as isize - (n0 / 2) as isize` and `k1 = idx1 as isize - (n1 / 2) as isize`),
/// with axis 0 paired with `x` and axis 1 paired with `y`.
///
/// ```rust
/// use furrier_core::{Complex64, Direction, FftWorkspace, NufftOptions, NufftPlan2D};
///
/// let plan = NufftPlan2D::<f64>::new(8, 10, NufftOptions::new(1e-10)).unwrap();
/// let mut ws = FftWorkspace::new();
///
/// let x = [0.2_f64, -1.3, 2.7];
/// let y = [-0.8_f64, 1.5, 0.4];
/// let c = [
///     Complex64::new(1.0, 0.2),
///     Complex64::new(-0.4, 0.7),
///     Complex64::new(0.5, -0.3),
/// ];
///
/// let mut modes = vec![Complex64::new(0.0, 0.0); plan.num_modes()];
/// plan.type1_with(&x, &y, &c, &mut modes, Direction::Forward, &mut ws)
///     .unwrap();
///
/// let mut evals = vec![Complex64::new(0.0, 0.0); x.len()];
/// plan.type2_with(&x, &y, &modes, &mut evals, Direction::Inverse, &mut ws)
///     .unwrap();
/// assert_eq!(evals.len(), x.len());
/// ```
#[derive(Clone, Debug)]
pub struct NufftPlan2D<F: Float> {
    n0: usize,
    n1: usize,
    nf0: usize,
    nf1: usize,
    kernel_width: usize,
    beta: f64,
    tol: f64,
    oversample: f64,
    deconv0: Vec<F>,
    deconv1: Vec<F>,
    fft: FftPlan2D<F>,
}

impl<F: Float> NufftPlan2D<F> {
    /// Construct a reusable 2D NUFFT plan for `(n0, n1)` centered modes (`n0 >= 1`, `n1 >= 1`).
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if `n0 == 0` or `n1 == 0`.
    /// - [`FftError::InvalidParameter`] if `options` is invalid.
    /// - [`FftError::SizeOverflow`] if mode or fine-grid dimensions overflow `usize`.
    pub fn new(n0: usize, n1: usize, options: NufftOptions) -> Result<Self, FftError> {
        if n0 == 0 || n1 == 0 {
            return Err(FftError::ZeroLength);
        }

        validate_options(options)?;
        n0.checked_mul(n1).ok_or(FftError::SizeOverflow)?;

        // Scale per-axis tolerance so separable 2D aliasing stays strictly within `options.tol`.
        let axis_tol = (options.tol * 0.5).max(f64::MIN_POSITIVE);
        let (kernel_width, beta) = choose_es_params(axis_tol, options.oversample);

        let nf0 = choose_grid_len(n0, kernel_width, options.oversample)?;
        let nf1 = choose_grid_len(n1, kernel_width, options.oversample)?;
        nf0.checked_mul(nf1).ok_or(FftError::SizeOverflow)?;

        let fft = FftPlan2D::<F>::new(nf0, nf1)?;
        let quad = EsFourierQuad::new(beta);
        let deconv0 = build_deconv_1d(n0, nf0, kernel_width, &quad);
        let deconv1 = build_deconv_1d(n1, nf1, kernel_width, &quad);

        Ok(Self {
            n0,
            n1,
            nf0,
            nf1,
            kernel_width,
            beta,
            tol: options.tol,
            oversample: options.oversample,
            deconv0,
            deconv1,
            fft,
        })
    }

    /// Mode grid shape `(n0, n1)` in row-major order.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.n0, self.n1)
    }

    /// Total number of centered modes `n0 * n1`.
    #[must_use]
    #[inline]
    pub fn num_modes(&self) -> usize {
        self.n0 * self.n1
    }

    /// Oversampled 7-smooth fine FFT grid shape `(nf0, nf1)`.
    #[must_use]
    #[inline]
    pub fn grid_shape(&self) -> (usize, usize) {
        (self.nf0, self.nf1)
    }

    /// Spreading kernel support width `w` per axis (in fine-grid cells).
    #[must_use]
    #[inline]
    pub fn kernel_width(&self) -> usize {
        self.kernel_width
    }

    /// Target relative error tolerance `tol`.
    #[must_use]
    #[inline]
    pub fn tol(&self) -> f64 {
        self.tol
    }

    /// Configured oversampling ratio `σ_os`.
    #[must_use]
    #[inline]
    pub fn oversample(&self) -> f64 {
        self.oversample
    }

    /// Centered integer mode index `k0` along axis 0 for `idx0 ∈ 0..n0`.
    #[must_use]
    #[inline]
    pub fn mode_index_axis0(&self, idx0: usize) -> isize {
        (idx0 as isize) - ((self.n0 / 2) as isize)
    }

    /// Centered integer mode index `k1` along axis 1 for `idx1 ∈ 0..n1`.
    #[must_use]
    #[inline]
    pub fn mode_index_axis1(&self, idx1: usize) -> isize {
        (idx1 as isize) - ((self.n1 / 2) as isize)
    }

    /// Centered integer mode indices along axis 0.
    #[must_use]
    pub fn modes_axis0(&self) -> Vec<isize> {
        nufft_mode_indices(self.n0)
    }

    /// Centered integer mode indices along axis 1.
    #[must_use]
    pub fn modes_axis1(&self) -> Vec<isize> {
        nufft_mode_indices(self.n1)
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + (self.deconv0.len() + self.deconv1.len()) * size_of::<F>()
            + self.fft.estimated_bytes()
    }

    /// Minimum scratch memory requirement for [`Self::type1_with_stack`] and [`Self::type2_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        StackReq::new::<Complex<F>>(self.nf0 * self.nf1).and(self.fft.scratch_req())
    }

    /// Scratch memory requirement enabling 2D tile bucketing for `num_points >= 4096`.
    #[must_use]
    pub fn bucketed_scratch_req(&self, num_points: usize) -> StackReq {
        let num_bins = self.nf0.div_ceil(BIN_WIDTH_2D) * self.nf1.div_ceil(BIN_WIDTH_2D);
        let inner = self
            .fft
            .scratch_req()
            .or(bucket_scratch_req(num_bins, num_points));

        StackReq::new::<Complex<F>>(self.nf0 * self.nf1).and(inner)
    }

    /// Internal fine-grid 2D FFT plan accessor for `furrier-parallel`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn fft_plan(&self) -> &FftPlan2D<F> {
        &self.fft
    }

    /// Internal wrapped start row `0..nf0` along axis 0 for finite coordinate `x` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn fold_axis0_start_cell(&self, x: F) -> usize {
        let inv_h0 = (self.nf0 as f64) / TAU;
        let half_w = 0.5 * (self.kernel_width as f64);
        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, inv_h0);
        let i0 = Float::ceil(u0 - half_w) as isize;

        if i0 < 0 {
            (i0 + (self.nf0 as isize)) as usize
        } else {
            i0 as usize
        }
    }

    /// Internal single-point 2D SIMD spread onto two disjoint row-slab halves
    /// (`first` covering rows `[first_row_offset .. first_row_offset + first_rows]` and
    /// `second` covering wrapped rows `[0 .. second_rows]`).
    #[doc(hidden)]
    #[inline]
    pub fn spread_point_into_pair(
        &self,
        first: &mut [Complex<F>],
        first_row_offset: usize,
        second: &mut [Complex<F>],
        x: F,
        y: F,
        c: Complex<F>,
    ) {
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;

        let mut w0 = [F::ZERO; MAX_ES_WIDTH];
        let mut w1 = [F::ZERO; MAX_ES_WIDTH];

        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, inv_h0);
        let u1 = fold_to_grid_finite(y.to_f64(), self.nf1, inv_h1);

        let mut r = eval_axis_support(u0, self.nf0, w, half_w, inv_half_w, self.beta, &mut w0);
        let start1 = eval_axis_support(u1, self.nf1, w, half_w, inv_half_w, self.beta, &mut w1);

        for &wt0 in &w0[..w] {
            let c_row = Complex::new(c.re * wt0, c.im * wt0);

            if r >= first_row_offset {
                let row_base = (r - first_row_offset) * self.nf1;
                spread_row_periodic(
                    &mut first[row_base..row_base + self.nf1],
                    start1,
                    c_row,
                    &w1[..w],
                );
            } else {
                let row_base = r * self.nf1;
                spread_row_periodic(
                    &mut second[row_base..row_base + self.nf1],
                    start1,
                    c_row,
                    &w1[..w],
                );
            }

            r += 1;
            if r == self.nf0 {
                r = 0;
            }
        }
    }

    /// Internal single-point 2D SIMD spread onto `grid` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn spread_point_finite(&self, grid: &mut [Complex<F>], x: F, y: F, c: Complex<F>) {
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;

        let mut w0 = [F::ZERO; MAX_ES_WIDTH];
        let mut w1 = [F::ZERO; MAX_ES_WIDTH];

        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, inv_h0);
        let u1 = fold_to_grid_finite(y.to_f64(), self.nf1, inv_h1);

        let mut r = eval_axis_support(u0, self.nf0, w, half_w, inv_half_w, self.beta, &mut w0);
        let start1 = eval_axis_support(u1, self.nf1, w, half_w, inv_half_w, self.beta, &mut w1);

        for &wt0 in &w0[..w] {
            let c_row = Complex::new(c.re * wt0, c.im * wt0);
            let row_base = r * self.nf1;

            spread_row_periodic(
                &mut grid[row_base..row_base + self.nf1],
                start1,
                c_row,
                &w1[..w],
            );

            r += 1;
            if r == self.nf0 {
                r = 0;
            }
        }
    }

    /// Internal single-point 2D SIMD interpolation from `grid` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn interp_point_finite(&self, grid: &[Complex<F>], x: F, y: F) -> Complex<F> {
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;

        let mut w0 = [F::ZERO; MAX_ES_WIDTH];
        let mut w1 = [F::ZERO; MAX_ES_WIDTH];

        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, inv_h0);
        let u1 = fold_to_grid_finite(y.to_f64(), self.nf1, inv_h1);

        let mut r = eval_axis_support(u0, self.nf0, w, half_w, inv_half_w, self.beta, &mut w0);
        let start1 = eval_axis_support(u1, self.nf1, w, half_w, inv_half_w, self.beta, &mut w1);

        let mut acc_re = F::ZERO;
        let mut acc_im = F::ZERO;

        for &wt0 in &w0[..w] {
            let row_base = r * self.nf1;
            let row_val =
                interp_row_periodic(&grid[row_base..row_base + self.nf1], start1, &w1[..w]);

            acc_re += row_val.re * wt0;
            acc_im += row_val.im * wt0;

            r += 1;
            if r == self.nf0 {
                r = 0;
            }
        }

        Complex::new(acc_re, acc_im)
    }

    /// Internal per-row centered mode extraction + separable deconvolution (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn extract_deconv_row(&self, idx0: usize, grid: &[Complex<F>], out_row: &mut [Complex<F>]) {
        let half0 = self.n0 / 2;
        let half1 = self.n1 / 2;
        let pos1 = self.n1 - half1;
        let fine_r = if idx0 < half0 {
            self.nf0 - half0 + idx0
        } else {
            idx0 - half0
        };

        let d0 = self.deconv0[idx0];
        let grid_row = &grid[fine_r * self.nf1..(fine_r + 1) * self.nf1];

        for ((dst, &val), &d1) in out_row[..half1]
            .iter_mut()
            .zip(grid_row[self.nf1 - half1..self.nf1].iter())
            .zip(self.deconv1[..half1].iter())
        {
            let d = d0 * d1;
            *dst = Complex::new(val.re * d, val.im * d);
        }

        for ((dst, &val), &d1) in out_row[half1..]
            .iter_mut()
            .zip(grid_row[..pos1].iter())
            .zip(self.deconv1[half1..].iter())
        {
            let d = d0 * d1;
            *dst = Complex::new(val.re * d, val.im * d);
        }
    }

    /// Internal centered mode separable deconvolution + fine-grid embedding (for `furrier-parallel`).
    #[doc(hidden)]
    pub fn embed_deconv_modes(&self, modes: &[Complex<F>], grid: &mut [Complex<F>]) {
        let half0 = self.n0 / 2;
        let half1 = self.n1 / 2;
        let pos1 = self.n1 - half1;

        for idx0 in 0..self.n0 {
            let fine_r = if idx0 < half0 {
                self.nf0 - half0 + idx0
            } else {
                idx0 - half0
            };

            let d0 = self.deconv0[idx0];
            let mode_row = &modes[idx0 * self.n1..(idx0 + 1) * self.n1];
            let grid_row = &mut grid[fine_r * self.nf1..(fine_r + 1) * self.nf1];

            for ((dst, &val), &d1) in grid_row[self.nf1 - half1..self.nf1]
                .iter_mut()
                .zip(mode_row[..half1].iter())
                .zip(self.deconv1[..half1].iter())
            {
                let d = d0 * d1;
                *dst = Complex::new(val.re * d, val.im * d);
            }

            for ((dst, &val), &d1) in grid_row[..pos1]
                .iter_mut()
                .zip(mode_row[half1..].iter())
                .zip(self.deconv1[half1..].iter())
            {
                let d = d0 * d1;
                *dst = Complex::new(val.re * d, val.im * d);
            }
        }
    }

    /// Execute a 2D Type-1 NUFFT (non-uniform `(x, y)` to row-major `(n0, n1)` modes) using caller scratch.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != y.len()`, `x.len() != strengths.len()`,
    ///   or `output.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` or `y` is non-finite.
    /// - [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn type1_with_stack(
        &self,
        x: &[F],
        y: &[F],
        strengths: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if x.len() != y.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            });
        }

        if x.len() != strengths.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: strengths.len(),
            });
        }

        if output.len() != self.num_modes() {
            return Err(FftError::LengthMismatch {
                expected: self.num_modes(),
                actual: output.len(),
            });
        }

        if x.is_empty() {
            output.fill(Complex::new(F::ZERO, F::ZERO));
            return Ok(());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;
        validate_finite(y, "NUFFT coordinates must be finite")?;
        check_stack(stack, self.scratch_req())?;

        let (mut grid, rest) =
            stack.make_with(self.nf0 * self.nf1, |_| Complex::new(F::ZERO, F::ZERO));

        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;
        let nb0 = self.nf0.div_ceil(BIN_WIDTH_2D);
        let nb1 = self.nf1.div_ceil(BIN_WIDTH_2D);
        let num_bins = nb0 * nb1;
        let b_req = bucket_scratch_req(num_bins, x.len());

        // Step 1: Separable 2D SIMD spreading (tile-bucketed for large M).
        if x.len() >= BUCKET_THRESHOLD && num_bins > 1 && rest.can_hold(b_req) {
            with_bucketed_order(
                x.len(),
                num_bins,
                rest,
                |j| {
                    let b0 = ((fold_to_grid_finite(x[j].to_f64(), self.nf0, inv_h0) as usize)
                        / BIN_WIDTH_2D)
                        .min(nb0 - 1);
                    let b1 = ((fold_to_grid_finite(y[j].to_f64(), self.nf1, inv_h1) as usize)
                        / BIN_WIDTH_2D)
                        .min(nb1 - 1);
                    b0 * nb1 + b1
                },
                |order| {
                    for &j in order {
                        self.spread_point_finite(&mut grid, x[j], y[j], strengths[j]);
                    }
                },
            );
        } else {
            for j in 0..x.len() {
                self.spread_point_finite(&mut grid, x[j], y[j], strengths[j]);
            }
        }

        // Step 2: Unnormalized 2D fine-grid FFT.
        self.fft.process_with_stack(&mut grid, direction, rest)?;

        // Step 3: Extract centered 2D modes and apply separable ES deconvolution.
        for (idx0, out_row) in output.chunks_exact_mut(self.n1).enumerate() {
            self.extract_deconv_row(idx0, &grid, out_row);
        }

        Ok(())
    }

    /// Execute a 2D Type-1 NUFFT reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != y.len()`, `x.len() != strengths.len()`,
    ///   or `output.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` or `y` is non-finite.
    #[inline]
    pub fn type1_with(
        &self,
        x: &[F],
        y: &[F],
        strengths: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.bucketed_scratch_req(x.len()));
        self.type1_with_stack(x, y, strengths, output, direction, stack)
    }

    /// Execute a 2D Type-1 NUFFT, returning a row-major `Vec` of length `n0 * n1`.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != y.len()` or `x.len() != strengths.len()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` or `y` is non-finite.
    pub fn type1(
        &self,
        x: &[F],
        y: &[F],
        strengths: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, FftError> {
        let mut output = vec![Complex::new(F::ZERO, F::ZERO); self.num_modes()];
        let mut mem = MemBuffer::new(self.bucketed_scratch_req(x.len()));

        self.type1_with_stack(
            x,
            y,
            strengths,
            &mut output,
            direction,
            MemStack::new(&mut mem),
        )?;

        Ok(output)
    }

    /// Execute a 2D Type-2 NUFFT (row-major `(n0, n1)` modes evaluated at `(x, y)`) using caller scratch.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != y.len()`, `modes.len() != self.num_modes()`,
    ///   or `output.len() != x.len()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` or `y` is non-finite.
    /// - [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn type2_with_stack(
        &self,
        x: &[F],
        y: &[F],
        modes: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if x.len() != y.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            });
        }

        if modes.len() != self.num_modes() {
            return Err(FftError::LengthMismatch {
                expected: self.num_modes(),
                actual: modes.len(),
            });
        }

        if output.len() != x.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: output.len(),
            });
        }

        if x.is_empty() {
            return Ok(());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;
        validate_finite(y, "NUFFT coordinates must be finite")?;
        check_stack(stack, self.scratch_req())?;

        let (mut grid, rest) =
            stack.make_with(self.nf0 * self.nf1, |_| Complex::new(F::ZERO, F::ZERO));

        // Step 1: Deconvolve centered 2D modes and embed into fine grid.
        self.embed_deconv_modes(modes, &mut grid);

        // Step 2: Unnormalized 2D fine-grid FFT.
        self.fft.process_with_stack(&mut grid, direction, rest)?;

        // Step 3: Separable 2D SIMD interpolation (tile-bucketed for large M).
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;
        let nb0 = self.nf0.div_ceil(BIN_WIDTH_2D);
        let nb1 = self.nf1.div_ceil(BIN_WIDTH_2D);
        let num_bins = nb0 * nb1;
        let b_req = bucket_scratch_req(num_bins, x.len());

        if x.len() >= BUCKET_THRESHOLD && num_bins > 1 && rest.can_hold(b_req) {
            with_bucketed_order(
                x.len(),
                num_bins,
                rest,
                |j| {
                    let b0 = ((fold_to_grid_finite(x[j].to_f64(), self.nf0, inv_h0) as usize)
                        / BIN_WIDTH_2D)
                        .min(nb0 - 1);
                    let b1 = ((fold_to_grid_finite(y[j].to_f64(), self.nf1, inv_h1) as usize)
                        / BIN_WIDTH_2D)
                        .min(nb1 - 1);
                    b0 * nb1 + b1
                },
                |order| {
                    for &j in order {
                        output[j] = self.interp_point_finite(&grid, x[j], y[j]);
                    }
                },
            );
        } else {
            for j in 0..x.len() {
                output[j] = self.interp_point_finite(&grid, x[j], y[j]);
            }
        }

        Ok(())
    }

    /// Execute a 2D Type-2 NUFFT reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != y.len()`, `modes.len() != self.num_modes()`,
    ///   or `output.len() != x.len()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` or `y` is non-finite.
    #[inline]
    pub fn type2_with(
        &self,
        x: &[F],
        y: &[F],
        modes: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.bucketed_scratch_req(x.len()));
        self.type2_with_stack(x, y, modes, output, direction, stack)
    }

    /// Execute a 2D Type-2 NUFFT, returning a `Vec` of `x.len()` evaluations.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != y.len()` or `modes.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` or `y` is non-finite.
    pub fn type2(
        &self,
        x: &[F],
        y: &[F],
        modes: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, FftError> {
        let mut output = vec![Complex::new(F::ZERO, F::ZERO); x.len()];
        let mut mem = MemBuffer::new(self.bucketed_scratch_req(x.len()));

        self.type2_with_stack(x, y, modes, &mut output, direction, MemStack::new(&mut mem))?;

        Ok(output)
    }
}

/// One-shot 2D Type-1 NUFFT (non-uniform `(x, y)` to row-major `(n0, n1)` centered modes).
///
/// # Errors
///
/// Propagates validation errors from [`NufftPlan2D::new`] and [`NufftPlan2D::type1`].
#[allow(clippy::too_many_arguments)]
pub fn nufft2d1<F: Float>(
    x: &[F],
    y: &[F],
    strengths: &[Complex<F>],
    n0: usize,
    n1: usize,
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    let plan = NufftPlan2D::<F>::new(n0, n1, NufftOptions::new(tol))?;
    plan.type1(x, y, strengths, direction)
}

/// One-shot 2D Type-2 NUFFT (row-major `(n0, n1)` centered modes evaluated at `(x, y)`).
///
/// # Errors
///
/// Propagates validation errors from [`NufftPlan2D::new`] and [`NufftPlan2D::type2`].
#[allow(clippy::too_many_arguments)]
pub fn nufft2d2<F: Float>(
    x: &[F],
    y: &[F],
    modes: &[Complex<F>],
    n0: usize,
    n1: usize,
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    let plan = NufftPlan2D::<F>::new(n0, n1, NufftOptions::new(tol))?;
    plan.type2(x, y, modes, direction)
}

// ============================================================================
// 3D NUFFT Plan & Convenience Functions
// ============================================================================

/// Reusable 3D Non-Uniform FFT plan supporting both Type 1 and Type 2 transforms.
///
/// Modes are stored in row-major order of shape `(n0, n1, n2)`
/// (`modes[(idx0 * n1 + idx1) * n2 + idx2]` corresponds to centered integer mode `(k0, k1, k2)`),
/// with axis 0 paired with `x`, axis 1 with `y`, and axis 2 with `z`.
///
/// ```rust
/// use furrier_core::{Complex64, Direction, FftWorkspace, NufftOptions, NufftPlan3D};
///
/// let plan = NufftPlan3D::<f64>::new(4, 5, 6, NufftOptions::new(1e-9)).unwrap();
/// let mut ws = FftWorkspace::new();
///
/// let x = [0.2_f64, -1.1];
/// let y = [-0.5_f64, 1.4];
/// let z = [1.2_f64, -0.7];
/// let c = [Complex64::new(1.0, 0.2), Complex64::new(-0.3, 0.6)];
///
/// let mut modes = vec![Complex64::new(0.0, 0.0); plan.num_modes()];
/// plan.type1_with(&x, &y, &z, &c, &mut modes, Direction::Forward, &mut ws)
///     .unwrap();
///
/// let mut evals = vec![Complex64::new(0.0, 0.0); x.len()];
/// plan.type2_with(&x, &y, &z, &modes, &mut evals, Direction::Inverse, &mut ws)
///     .unwrap();
/// assert_eq!(evals.len(), x.len());
/// ```
#[derive(Clone, Debug)]
pub struct NufftPlan3D<F: Float> {
    n0: usize,
    n1: usize,
    n2: usize,
    nf0: usize,
    nf1: usize,
    nf2: usize,
    kernel_width: usize,
    beta: f64,
    tol: f64,
    oversample: f64,
    deconv0: Vec<F>,
    deconv1: Vec<F>,
    deconv2: Vec<F>,
    fft: FftPlan3D<F>,
}

impl<F: Float> NufftPlan3D<F> {
    /// Construct a reusable 3D NUFFT plan for `(n0, n1, n2)` centered modes (`>= 1` each).
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if any dimension is `0`.
    /// - [`FftError::InvalidParameter`] if `options` is invalid.
    /// - [`FftError::SizeOverflow`] if mode or fine-grid dimensions overflow `usize`.
    pub fn new(n0: usize, n1: usize, n2: usize, options: NufftOptions) -> Result<Self, FftError> {
        if n0 == 0 || n1 == 0 || n2 == 0 {
            return Err(FftError::ZeroLength);
        }

        validate_options(options)?;
        n0.checked_mul(n1)
            .and_then(|v| v.checked_mul(n2))
            .ok_or(FftError::SizeOverflow)?;

        // Scale per-axis tolerance so separable 3D aliasing stays strictly within `options.tol`.
        let axis_tol = (options.tol / 3.0).max(f64::MIN_POSITIVE);
        let (kernel_width, beta) = choose_es_params(axis_tol, options.oversample);

        let nf0 = choose_grid_len(n0, kernel_width, options.oversample)?;
        let nf1 = choose_grid_len(n1, kernel_width, options.oversample)?;
        let nf2 = choose_grid_len(n2, kernel_width, options.oversample)?;
        nf0.checked_mul(nf1)
            .and_then(|v| v.checked_mul(nf2))
            .ok_or(FftError::SizeOverflow)?;

        let fft = FftPlan3D::<F>::new(nf0, nf1, nf2)?;
        let quad = EsFourierQuad::new(beta);
        let deconv0 = build_deconv_1d(n0, nf0, kernel_width, &quad);
        let deconv1 = build_deconv_1d(n1, nf1, kernel_width, &quad);
        let deconv2 = build_deconv_1d(n2, nf2, kernel_width, &quad);

        Ok(Self {
            n0,
            n1,
            n2,
            nf0,
            nf1,
            nf2,
            kernel_width,
            beta,
            tol: options.tol,
            oversample: options.oversample,
            deconv0,
            deconv1,
            deconv2,
            fft,
        })
    }

    /// Mode grid shape `(n0, n1, n2)` in row-major order.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.n0, self.n1, self.n2)
    }

    /// Total number of centered modes `n0 * n1 * n2`.
    #[must_use]
    #[inline]
    pub fn num_modes(&self) -> usize {
        self.n0 * self.n1 * self.n2
    }

    /// Oversampled 7-smooth fine FFT grid shape `(nf0, nf1, nf2)`.
    #[must_use]
    #[inline]
    pub fn grid_shape(&self) -> (usize, usize, usize) {
        (self.nf0, self.nf1, self.nf2)
    }

    /// Spreading kernel support width `w` per axis (in fine-grid cells).
    #[must_use]
    #[inline]
    pub fn kernel_width(&self) -> usize {
        self.kernel_width
    }

    /// Target relative error tolerance `tol`.
    #[must_use]
    #[inline]
    pub fn tol(&self) -> f64 {
        self.tol
    }

    /// Configured oversampling ratio `σ_os`.
    #[must_use]
    #[inline]
    pub fn oversample(&self) -> f64 {
        self.oversample
    }

    /// Centered integer mode index `k0` along axis 0 for `idx0 ∈ 0..n0`.
    #[must_use]
    #[inline]
    pub fn mode_index_axis0(&self, idx0: usize) -> isize {
        (idx0 as isize) - ((self.n0 / 2) as isize)
    }

    /// Centered integer mode index `k1` along axis 1 for `idx1 ∈ 0..n1`.
    #[must_use]
    #[inline]
    pub fn mode_index_axis1(&self, idx1: usize) -> isize {
        (idx1 as isize) - ((self.n1 / 2) as isize)
    }

    /// Centered integer mode index `k2` along axis 2 for `idx2 ∈ 0..n2`.
    #[must_use]
    #[inline]
    pub fn mode_index_axis2(&self, idx2: usize) -> isize {
        (idx2 as isize) - ((self.n2 / 2) as isize)
    }

    /// Centered integer mode indices along axis 0.
    #[must_use]
    pub fn modes_axis0(&self) -> Vec<isize> {
        nufft_mode_indices(self.n0)
    }

    /// Centered integer mode indices along axis 1.
    #[must_use]
    pub fn modes_axis1(&self) -> Vec<isize> {
        nufft_mode_indices(self.n1)
    }

    /// Centered integer mode indices along axis 2.
    #[must_use]
    pub fn modes_axis2(&self) -> Vec<isize> {
        nufft_mode_indices(self.n2)
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + (self.deconv0.len() + self.deconv1.len() + self.deconv2.len()) * size_of::<F>()
            + self.fft.estimated_bytes()
    }

    /// Minimum scratch memory requirement for [`Self::type1_with_stack`] and [`Self::type2_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        StackReq::new::<Complex<F>>(self.nf0 * self.nf1 * self.nf2).and(self.fft.scratch_req())
    }

    /// Scratch memory requirement enabling 3D tile bucketing for `num_points >= 4096`.
    #[must_use]
    pub fn bucketed_scratch_req(&self, num_points: usize) -> StackReq {
        let num_bins = self.nf0.div_ceil(BIN_WIDTH_3D)
            * self.nf1.div_ceil(BIN_WIDTH_3D)
            * self.nf2.div_ceil(BIN_WIDTH_3D);
        let inner = self
            .fft
            .scratch_req()
            .or(bucket_scratch_req(num_bins, num_points));

        StackReq::new::<Complex<F>>(self.nf0 * self.nf1 * self.nf2).and(inner)
    }

    /// Internal fine-grid 3D FFT plan accessor for `furrier-parallel`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn fft_plan(&self) -> &FftPlan3D<F> {
        &self.fft
    }

    /// Internal wrapped start plane `0..nf0` along axis 0 for finite coordinate `x` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn fold_axis0_start_cell(&self, x: F) -> usize {
        let inv_h0 = (self.nf0 as f64) / TAU;
        let half_w = 0.5 * (self.kernel_width as f64);
        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, inv_h0);
        let i0 = Float::ceil(u0 - half_w) as isize;

        if i0 < 0 {
            (i0 + (self.nf0 as isize)) as usize
        } else {
            i0 as usize
        }
    }

    /// Internal single-point 3D SIMD spread onto two disjoint plane-slab halves
    /// (`first` covering planes `[first_plane_offset ..]` and `second` covering wrapped planes `[0 ..]`).
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn spread_point_into_pair(
        &self,
        first: &mut [Complex<F>],
        first_plane_offset: usize,
        second: &mut [Complex<F>],
        x: F,
        y: F,
        z: F,
        c: Complex<F>,
    ) {
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;
        let inv_h2 = (self.nf2 as f64) / TAU;
        let plane_stride = self.nf1 * self.nf2;

        let mut w0 = [F::ZERO; MAX_ES_WIDTH];
        let mut w1 = [F::ZERO; MAX_ES_WIDTH];
        let mut w2 = [F::ZERO; MAX_ES_WIDTH];

        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, inv_h0);
        let u1 = fold_to_grid_finite(y.to_f64(), self.nf1, inv_h1);
        let u2 = fold_to_grid_finite(z.to_f64(), self.nf2, inv_h2);

        let mut d = eval_axis_support(u0, self.nf0, w, half_w, inv_half_w, self.beta, &mut w0);
        let start1 = eval_axis_support(u1, self.nf1, w, half_w, inv_half_w, self.beta, &mut w1);
        let start2 = eval_axis_support(u2, self.nf2, w, half_w, inv_half_w, self.beta, &mut w2);

        for &wt0 in &w0[..w] {
            let c0 = Complex::new(c.re * wt0, c.im * wt0);
            let plane = if d >= first_plane_offset {
                let base = (d - first_plane_offset) * plane_stride;
                &mut first[base..base + plane_stride]
            } else {
                let base = d * plane_stride;
                &mut second[base..base + plane_stride]
            };

            let mut r = start1;
            for &wt1 in &w1[..w] {
                let c01 = Complex::new(c0.re * wt1, c0.im * wt1);
                let row_base = r * self.nf2;

                spread_row_periodic(
                    &mut plane[row_base..row_base + self.nf2],
                    start2,
                    c01,
                    &w2[..w],
                );

                r += 1;
                if r == self.nf1 {
                    r = 0;
                }
            }

            d += 1;
            if d == self.nf0 {
                d = 0;
            }
        }
    }

    /// Internal single-point 3D SIMD spread onto `grid` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn spread_point_finite(&self, grid: &mut [Complex<F>], x: F, y: F, z: F, c: Complex<F>) {
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;
        let inv_h2 = (self.nf2 as f64) / TAU;
        let plane_stride = self.nf1 * self.nf2;

        let mut w0 = [F::ZERO; MAX_ES_WIDTH];
        let mut w1 = [F::ZERO; MAX_ES_WIDTH];
        let mut w2 = [F::ZERO; MAX_ES_WIDTH];

        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, inv_h0);
        let u1 = fold_to_grid_finite(y.to_f64(), self.nf1, inv_h1);
        let u2 = fold_to_grid_finite(z.to_f64(), self.nf2, inv_h2);

        let mut d = eval_axis_support(u0, self.nf0, w, half_w, inv_half_w, self.beta, &mut w0);
        let start1 = eval_axis_support(u1, self.nf1, w, half_w, inv_half_w, self.beta, &mut w1);
        let start2 = eval_axis_support(u2, self.nf2, w, half_w, inv_half_w, self.beta, &mut w2);

        for &wt0 in &w0[..w] {
            let c0 = Complex::new(c.re * wt0, c.im * wt0);
            let plane_base = d * plane_stride;
            let mut r = start1;

            for &wt1 in &w1[..w] {
                let c01 = Complex::new(c0.re * wt1, c0.im * wt1);
                let row_base = plane_base + r * self.nf2;

                spread_row_periodic(
                    &mut grid[row_base..row_base + self.nf2],
                    start2,
                    c01,
                    &w2[..w],
                );

                r += 1;
                if r == self.nf1 {
                    r = 0;
                }
            }

            d += 1;
            if d == self.nf0 {
                d = 0;
            }
        }
    }

    /// Internal single-point 3D SIMD interpolation from `grid` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn interp_point_finite(&self, grid: &[Complex<F>], x: F, y: F, z: F) -> Complex<F> {
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;
        let inv_h2 = (self.nf2 as f64) / TAU;
        let plane_stride = self.nf1 * self.nf2;

        let mut w0 = [F::ZERO; MAX_ES_WIDTH];
        let mut w1 = [F::ZERO; MAX_ES_WIDTH];
        let mut w2 = [F::ZERO; MAX_ES_WIDTH];

        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, inv_h0);
        let u1 = fold_to_grid_finite(y.to_f64(), self.nf1, inv_h1);
        let u2 = fold_to_grid_finite(z.to_f64(), self.nf2, inv_h2);

        let mut d = eval_axis_support(u0, self.nf0, w, half_w, inv_half_w, self.beta, &mut w0);
        let start1 = eval_axis_support(u1, self.nf1, w, half_w, inv_half_w, self.beta, &mut w1);
        let start2 = eval_axis_support(u2, self.nf2, w, half_w, inv_half_w, self.beta, &mut w2);

        let mut acc_re = F::ZERO;
        let mut acc_im = F::ZERO;

        for &wt0 in &w0[..w] {
            let plane_base = d * plane_stride;
            let mut plane_re = F::ZERO;
            let mut plane_im = F::ZERO;
            let mut r = start1;

            for &wt1 in &w1[..w] {
                let row_base = plane_base + r * self.nf2;
                let row_val =
                    interp_row_periodic(&grid[row_base..row_base + self.nf2], start2, &w2[..w]);

                plane_re += row_val.re * wt1;
                plane_im += row_val.im * wt1;

                r += 1;
                if r == self.nf1 {
                    r = 0;
                }
            }

            acc_re += plane_re * wt0;
            acc_im += plane_im * wt0;

            d += 1;
            if d == self.nf0 {
                d = 0;
            }
        }

        Complex::new(acc_re, acc_im)
    }

    /// Internal per-plane centered mode extraction + separable deconvolution (for `furrier-parallel`).
    #[doc(hidden)]
    pub fn extract_deconv_plane(
        &self,
        idx0: usize,
        grid: &[Complex<F>],
        out_plane: &mut [Complex<F>],
    ) {
        let half0 = self.n0 / 2;
        let half1 = self.n1 / 2;
        let half2 = self.n2 / 2;
        let pos2 = self.n2 - half2;
        let fine_d = if idx0 < half0 {
            self.nf0 - half0 + idx0
        } else {
            idx0 - half0
        };

        let d0 = self.deconv0[idx0];
        let plane_base = fine_d * self.nf1 * self.nf2;

        for (idx1, out_row) in out_plane.chunks_exact_mut(self.n2).enumerate() {
            let fine_r = if idx1 < half1 {
                self.nf1 - half1 + idx1
            } else {
                idx1 - half1
            };

            let d01 = d0 * self.deconv1[idx1];
            let row_base = plane_base + fine_r * self.nf2;
            let grid_row = &grid[row_base..row_base + self.nf2];

            for ((dst, &val), &d2) in out_row[..half2]
                .iter_mut()
                .zip(grid_row[self.nf2 - half2..self.nf2].iter())
                .zip(self.deconv2[..half2].iter())
            {
                let d = d01 * d2;
                *dst = Complex::new(val.re * d, val.im * d);
            }

            for ((dst, &val), &d2) in out_row[half2..]
                .iter_mut()
                .zip(grid_row[..pos2].iter())
                .zip(self.deconv2[half2..].iter())
            {
                let d = d01 * d2;
                *dst = Complex::new(val.re * d, val.im * d);
            }
        }
    }

    /// Internal centered mode separable deconvolution + fine-grid embedding (for `furrier-parallel`).
    #[doc(hidden)]
    pub fn embed_deconv_modes(&self, modes: &[Complex<F>], grid: &mut [Complex<F>]) {
        let half0 = self.n0 / 2;
        let half1 = self.n1 / 2;
        let half2 = self.n2 / 2;
        let pos2 = self.n2 - half2;
        let mode_plane_stride = self.n1 * self.n2;
        let fine_plane_stride = self.nf1 * self.nf2;

        for idx0 in 0..self.n0 {
            let fine_d = if idx0 < half0 {
                self.nf0 - half0 + idx0
            } else {
                idx0 - half0
            };

            let d0 = self.deconv0[idx0];
            let mode_plane = &modes[idx0 * mode_plane_stride..(idx0 + 1) * mode_plane_stride];
            let grid_plane =
                &mut grid[fine_d * fine_plane_stride..(fine_d + 1) * fine_plane_stride];

            for idx1 in 0..self.n1 {
                let fine_r = if idx1 < half1 {
                    self.nf1 - half1 + idx1
                } else {
                    idx1 - half1
                };

                let d01 = d0 * self.deconv1[idx1];
                let mode_row = &mode_plane[idx1 * self.n2..(idx1 + 1) * self.n2];
                let grid_row = &mut grid_plane[fine_r * self.nf2..(fine_r + 1) * self.nf2];

                for ((dst, &val), &d2) in grid_row[self.nf2 - half2..self.nf2]
                    .iter_mut()
                    .zip(mode_row[..half2].iter())
                    .zip(self.deconv2[..half2].iter())
                {
                    let d = d01 * d2;
                    *dst = Complex::new(val.re * d, val.im * d);
                }

                for ((dst, &val), &d2) in grid_row[..pos2]
                    .iter_mut()
                    .zip(mode_row[half2..].iter())
                    .zip(self.deconv2[half2..].iter())
                {
                    let d = d01 * d2;
                    *dst = Complex::new(val.re * d, val.im * d);
                }
            }
        }
    }

    /// Execute a 3D Type-1 NUFFT (non-uniform `(x, y, z)` to row-major `(n0, n1, n2)` modes) using caller scratch.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x`, `y`, `z`, and `strengths` differ in length,
    ///   or `output.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate is non-finite.
    /// - [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    #[allow(clippy::too_many_arguments)]
    pub fn type1_with_stack(
        &self,
        x: &[F],
        y: &[F],
        z: &[F],
        strengths: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if x.len() != y.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            });
        }

        if x.len() != z.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: z.len(),
            });
        }

        if x.len() != strengths.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: strengths.len(),
            });
        }

        if output.len() != self.num_modes() {
            return Err(FftError::LengthMismatch {
                expected: self.num_modes(),
                actual: output.len(),
            });
        }

        if x.is_empty() {
            output.fill(Complex::new(F::ZERO, F::ZERO));
            return Ok(());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;
        validate_finite(y, "NUFFT coordinates must be finite")?;
        validate_finite(z, "NUFFT coordinates must be finite")?;
        check_stack(stack, self.scratch_req())?;

        let (mut grid, rest) = stack.make_with(self.nf0 * self.nf1 * self.nf2, |_| {
            Complex::new(F::ZERO, F::ZERO)
        });

        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;
        let inv_h2 = (self.nf2 as f64) / TAU;
        let nb0 = self.nf0.div_ceil(BIN_WIDTH_3D);
        let nb1 = self.nf1.div_ceil(BIN_WIDTH_3D);
        let nb2 = self.nf2.div_ceil(BIN_WIDTH_3D);
        let num_bins = nb0 * nb1 * nb2;
        let b_req = bucket_scratch_req(num_bins, x.len());

        // Step 1: Separable 3D SIMD spreading (tile-bucketed for large M).
        if x.len() >= BUCKET_THRESHOLD && num_bins > 1 && rest.can_hold(b_req) {
            with_bucketed_order(
                x.len(),
                num_bins,
                rest,
                |j| {
                    let b0 = ((fold_to_grid_finite(x[j].to_f64(), self.nf0, inv_h0) as usize)
                        / BIN_WIDTH_3D)
                        .min(nb0 - 1);
                    let b1 = ((fold_to_grid_finite(y[j].to_f64(), self.nf1, inv_h1) as usize)
                        / BIN_WIDTH_3D)
                        .min(nb1 - 1);
                    let b2 = ((fold_to_grid_finite(z[j].to_f64(), self.nf2, inv_h2) as usize)
                        / BIN_WIDTH_3D)
                        .min(nb2 - 1);
                    (b0 * nb1 + b1) * nb2 + b2
                },
                |order| {
                    for &j in order {
                        self.spread_point_finite(&mut grid, x[j], y[j], z[j], strengths[j]);
                    }
                },
            );
        } else {
            for j in 0..x.len() {
                self.spread_point_finite(&mut grid, x[j], y[j], z[j], strengths[j]);
            }
        }

        // Step 2: Unnormalized 3D fine-grid FFT.
        self.fft.process_with_stack(&mut grid, direction, rest)?;

        // Step 3: Extract centered 3D modes and apply separable ES deconvolution.
        let plane_len = self.n1 * self.n2;
        for (idx0, out_plane) in output.chunks_exact_mut(plane_len).enumerate() {
            self.extract_deconv_plane(idx0, &grid, out_plane);
        }

        Ok(())
    }

    /// Execute a 3D Type-1 NUFFT reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x`, `y`, `z`, and `strengths` differ in length,
    ///   or `output.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x`, `y`, or `z` is non-finite.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn type1_with(
        &self,
        x: &[F],
        y: &[F],
        z: &[F],
        strengths: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.bucketed_scratch_req(x.len()));
        self.type1_with_stack(x, y, z, strengths, output, direction, stack)
    }

    /// Execute a 3D Type-1 NUFFT, returning a row-major `Vec` of length `n0 * n1 * n2`.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x`, `y`, `z`, and `strengths` differ in length.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x`, `y`, or `z` is non-finite.
    pub fn type1(
        &self,
        x: &[F],
        y: &[F],
        z: &[F],
        strengths: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, FftError> {
        let mut output = vec![Complex::new(F::ZERO, F::ZERO); self.num_modes()];
        let mut mem = MemBuffer::new(self.bucketed_scratch_req(x.len()));

        self.type1_with_stack(
            x,
            y,
            z,
            strengths,
            &mut output,
            direction,
            MemStack::new(&mut mem),
        )?;

        Ok(output)
    }

    /// Execute a 3D Type-2 NUFFT (row-major `(n0, n1, n2)` modes evaluated at `(x, y, z)`) using caller scratch.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x`, `y`, `z`, and `output` differ in length,
    ///   or `modes.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate is non-finite.
    /// - [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    #[allow(clippy::too_many_arguments)]
    pub fn type2_with_stack(
        &self,
        x: &[F],
        y: &[F],
        z: &[F],
        modes: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if x.len() != y.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            });
        }

        if x.len() != z.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: z.len(),
            });
        }

        if modes.len() != self.num_modes() {
            return Err(FftError::LengthMismatch {
                expected: self.num_modes(),
                actual: modes.len(),
            });
        }

        if output.len() != x.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: output.len(),
            });
        }

        if x.is_empty() {
            return Ok(());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;
        validate_finite(y, "NUFFT coordinates must be finite")?;
        validate_finite(z, "NUFFT coordinates must be finite")?;
        check_stack(stack, self.scratch_req())?;

        let (mut grid, rest) = stack.make_with(self.nf0 * self.nf1 * self.nf2, |_| {
            Complex::new(F::ZERO, F::ZERO)
        });

        // Step 1: Deconvolve centered 3D modes and embed into fine grid.
        self.embed_deconv_modes(modes, &mut grid);

        // Step 2: Unnormalized 3D fine-grid FFT.
        self.fft.process_with_stack(&mut grid, direction, rest)?;

        // Step 3: Separable 3D SIMD interpolation (tile-bucketed for large M).
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;
        let inv_h2 = (self.nf2 as f64) / TAU;
        let nb0 = self.nf0.div_ceil(BIN_WIDTH_3D);
        let nb1 = self.nf1.div_ceil(BIN_WIDTH_3D);
        let nb2 = self.nf2.div_ceil(BIN_WIDTH_3D);
        let num_bins = nb0 * nb1 * nb2;
        let b_req = bucket_scratch_req(num_bins, x.len());

        if x.len() >= BUCKET_THRESHOLD && num_bins > 1 && rest.can_hold(b_req) {
            with_bucketed_order(
                x.len(),
                num_bins,
                rest,
                |j| {
                    let b0 = ((fold_to_grid_finite(x[j].to_f64(), self.nf0, inv_h0) as usize)
                        / BIN_WIDTH_3D)
                        .min(nb0 - 1);
                    let b1 = ((fold_to_grid_finite(y[j].to_f64(), self.nf1, inv_h1) as usize)
                        / BIN_WIDTH_3D)
                        .min(nb1 - 1);
                    let b2 = ((fold_to_grid_finite(z[j].to_f64(), self.nf2, inv_h2) as usize)
                        / BIN_WIDTH_3D)
                        .min(nb2 - 1);
                    (b0 * nb1 + b1) * nb2 + b2
                },
                |order| {
                    for &j in order {
                        output[j] = self.interp_point_finite(&grid, x[j], y[j], z[j]);
                    }
                },
            );
        } else {
            for j in 0..x.len() {
                output[j] = self.interp_point_finite(&grid, x[j], y[j], z[j]);
            }
        }

        Ok(())
    }

    /// Execute a 3D Type-2 NUFFT reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x`, `y`, `z`, and `output` differ in length,
    ///   or `modes.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x`, `y`, or `z` is non-finite.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn type2_with(
        &self,
        x: &[F],
        y: &[F],
        z: &[F],
        modes: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.bucketed_scratch_req(x.len()));
        self.type2_with_stack(x, y, z, modes, output, direction, stack)
    }

    /// Execute a 3D Type-2 NUFFT, returning a `Vec` of `x.len()` evaluations.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x`, `y`, and `z` differ in length, or
    ///   `modes.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x`, `y`, or `z` is non-finite.
    pub fn type2(
        &self,
        x: &[F],
        y: &[F],
        z: &[F],
        modes: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, FftError> {
        let mut output = vec![Complex::new(F::ZERO, F::ZERO); x.len()];
        let mut mem = MemBuffer::new(self.bucketed_scratch_req(x.len()));

        self.type2_with_stack(
            x,
            y,
            z,
            modes,
            &mut output,
            direction,
            MemStack::new(&mut mem),
        )?;

        Ok(output)
    }
}

/// One-shot 3D Type-1 NUFFT (non-uniform `(x, y, z)` to row-major `(n0, n1, n2)` centered modes).
///
/// # Errors
///
/// Propagates validation errors from [`NufftPlan3D::new`] and [`NufftPlan3D::type1`].
#[allow(clippy::too_many_arguments)]
pub fn nufft3d1<F: Float>(
    x: &[F],
    y: &[F],
    z: &[F],
    strengths: &[Complex<F>],
    n0: usize,
    n1: usize,
    n2: usize,
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    let plan = NufftPlan3D::<F>::new(n0, n1, n2, NufftOptions::new(tol))?;
    plan.type1(x, y, z, strengths, direction)
}

/// One-shot 3D Type-2 NUFFT (row-major `(n0, n1, n2)` centered modes evaluated at `(x, y, z)`).
///
/// # Errors
///
/// Propagates validation errors from [`NufftPlan3D::new`] and [`NufftPlan3D::type2`].
#[allow(clippy::too_many_arguments)]
pub fn nufft3d2<F: Float>(
    x: &[F],
    y: &[F],
    z: &[F],
    modes: &[Complex<F>],
    n0: usize,
    n1: usize,
    n2: usize,
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    let plan = NufftPlan3D::<F>::new(n0, n1, n2, NufftOptions::new(tol))?;
    plan.type2(x, y, z, modes, direction)
}

// ============================================================================
// Type-3 NUFFT Helpers & 1D / 2D / 3D Entrypoints
// ============================================================================

/// Bounding-box metadata for one coordinate/frequency axis of a Type-3 transform.
struct AxisSpan {
    x0: f64,
    half_x: f64,
    s0: f64,
    half_s: f64,
}

impl AxisSpan {
    fn from_slices<F: Float>(x: &[F], s: &[F]) -> Result<Self, FftError> {
        let mut x_min = x[0].to_f64();
        let mut x_max = x_min;
        for &xj in &x[1..] {
            let v = xj.to_f64();
            x_min = x_min.min(v);
            x_max = x_max.max(v);
        }

        let mut s_min = s[0].to_f64();
        let mut s_max = s_min;
        for &sk in &s[1..] {
            let v = sk.to_f64();
            s_min = s_min.min(v);
            s_max = s_max.max(v);
        }

        let x0 = 0.5 * x_min + 0.5 * x_max;
        let half_x = 0.5 * (x_max - x_min);
        let s0 = 0.5 * s_min + 0.5 * s_max;
        let half_s = 0.5 * (s_max - s_min);

        if !x0.is_finite() || !half_x.is_finite() || !s0.is_finite() || !half_s.is_finite() {
            return Err(FftError::InvalidParameter {
                message: "NUFFT Type-3 coordinate spans overflow finite f64 range".into(),
            });
        }

        Ok(Self {
            x0,
            half_x,
            s0,
            half_s,
        })
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.half_x > 0.0 && self.half_s > 0.0
    }
}

/// Rescaling geometry for an active Type-3 axis (`half_x > 0` and `half_s > 0`).
struct Type3AxisScaling {
    n_mid: usize,
    center: f64,
    x_to_grid: f64,
    s_to_target: f64,
}

impl Type3AxisScaling {
    fn build(span: &AxisSpan, w: usize, oversample: f64) -> Result<Self, FftError> {
        let half_w = 0.5 * (w as f64);
        let space_bandwidth = span.half_x * span.half_s;
        let min_half = (oversample / PI) * space_bandwidth + half_w + 2.0;

        if !min_half.is_finite() || min_half > ((usize::MAX / 8) as f64) {
            return Err(FftError::SizeOverflow);
        }

        let half_n_mid = (Float::ceil(min_half) as usize).max(w + 2);
        let n_mid = half_n_mid.checked_mul(2).ok_or(FftError::SizeOverflow)?;

        let half_grid = (half_n_mid as f64) - half_w - 2.0;
        let gamma = ((n_mid as f64) / (2.0 * Elementary::sqrt(PI * oversample * half_grid)))
            * (Elementary::sqrt(span.half_x) / Elementary::sqrt(span.half_s));

        if !gamma.is_finite() || gamma <= 0.0 {
            return Err(FftError::InvalidParameter {
                message: "NUFFT Type-3 rescaling parameter underflowed or overflowed".into(),
            });
        }

        Ok(Self {
            n_mid,
            center: half_n_mid as f64,
            x_to_grid: (n_mid as f64) / (TAU * gamma),
            s_to_target: (TAU * gamma) / (n_mid as f64),
        })
    }
}

/// Evaluate `sum_j c_shifted[j] * exp(i * σ * (s[k] - s0) * (x[j] - x0))` on a single active axis.
#[allow(clippy::too_many_arguments)]
fn type3_1d_centered<F: Float>(
    x: &[F],
    span: &AxisSpan,
    c_shifted: &[Complex<F>],
    s: &[F],
    direction: Direction,
    options: NufftOptions,
    stage_tol_divisor: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    let stage_tol = (options.tol / stage_tol_divisor).max(f64::MIN_POSITIVE);
    let stage_opts = NufftOptions {
        tol: stage_tol,
        oversample: options.oversample,
    };

    let (w, beta) = choose_es_params(stage_tol, options.oversample);
    let half_w = 0.5 * (w as f64);
    let inv_half_w = 2.0 / (w as f64);
    let sc = Type3AxisScaling::build(span, w, options.oversample)?;

    let mut g = vec![Complex::new(F::ZERO, F::ZERO); sc.n_mid];
    let mut weights = [F::ZERO; MAX_ES_WIDTH];

    for (&xj, &cj) in x.iter().zip(c_shifted.iter()) {
        let u_idx = (xj.to_f64() - span.x0) * sc.x_to_grid + sc.center;
        let i0_signed = Float::ceil(u_idx - half_w) as isize;
        let start = i0_signed.clamp(0, (sc.n_mid - w) as isize) as usize;
        let s0_off = (start as f64) - u_idx;

        eval_es_weights(s0_off, inv_half_w, beta, w, &mut weights);
        spread_complex_row(&mut g[start..start + w], cj, &weights[..w]);
    }

    let plan2 = NufftPlan1D::<F>::new(sc.n_mid, stage_opts)?;
    let mut y_targets = Vec::with_capacity(s.len());

    for &sk in s {
        y_targets.push(F::from_f64((sk.to_f64() - span.s0) * sc.s_to_target));
    }

    let mut out = plan2.type2(&y_targets, &g, direction)?;
    let quad = EsFourierQuad::new(beta);

    for (dst, &sk) in out.iter_mut().zip(s.iter()) {
        let y_k = (sk.to_f64() - span.s0) * sc.s_to_target;
        let deconv = 1.0 / (half_w * quad.eval(half_w * y_k));
        *dst = Complex::new(
            F::from_f64(dst.re.to_f64() * deconv),
            F::from_f64(dst.im.to_f64() * deconv),
        );
    }

    Ok(out)
}

/// Evaluate `sum_j c_shifted[j] * exp(i * σ * (s'[k]*x'[j] + t'[k]*y'[j]))` on two active axes.
#[allow(clippy::too_many_arguments)]
fn type3_2d_centered<F: Float>(
    x: &[F],
    span0: &AxisSpan,
    y: &[F],
    span1: &AxisSpan,
    c_shifted: &[Complex<F>],
    s: &[F],
    t: &[F],
    direction: Direction,
    options: NufftOptions,
    stage_tol_divisor: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    let spread_tol = (options.tol / stage_tol_divisor).max(f64::MIN_POSITIVE);
    let plan_tol = (options.tol * 0.5).max(f64::MIN_POSITIVE);
    let plan_opts = NufftOptions {
        tol: plan_tol,
        oversample: options.oversample,
    };

    let (w, beta) = choose_es_params(spread_tol, options.oversample);
    let half_w = 0.5 * (w as f64);
    let inv_half_w = 2.0 / (w as f64);

    let sc0 = Type3AxisScaling::build(span0, w, options.oversample)?;
    let sc1 = Type3AxisScaling::build(span1, w, options.oversample)?;
    let total_mid = sc0
        .n_mid
        .checked_mul(sc1.n_mid)
        .ok_or(FftError::SizeOverflow)?;

    let mut g = vec![Complex::new(F::ZERO, F::ZERO); total_mid];
    let mut w0 = [F::ZERO; MAX_ES_WIDTH];
    let mut w1 = [F::ZERO; MAX_ES_WIDTH];

    for j in 0..x.len() {
        let u0 = (x[j].to_f64() - span0.x0) * sc0.x_to_grid + sc0.center;
        let u1 = (y[j].to_f64() - span1.x0) * sc1.x_to_grid + sc1.center;

        let start0 =
            (Float::ceil(u0 - half_w) as isize).clamp(0, (sc0.n_mid - w) as isize) as usize;
        let start1 =
            (Float::ceil(u1 - half_w) as isize).clamp(0, (sc1.n_mid - w) as isize) as usize;

        eval_es_weights((start0 as f64) - u0, inv_half_w, beta, w, &mut w0);
        eval_es_weights((start1 as f64) - u1, inv_half_w, beta, w, &mut w1);

        let cj = c_shifted[j];

        for (m0, &wt0) in w0[..w].iter().enumerate() {
            let c_row = Complex::new(cj.re * wt0, cj.im * wt0);
            let row_base = (start0 + m0) * sc1.n_mid + start1;
            spread_complex_row(&mut g[row_base..row_base + w], c_row, &w1[..w]);
        }
    }

    let plan2 = NufftPlan2D::<F>::new(sc0.n_mid, sc1.n_mid, plan_opts)?;
    let mut y0_targets = Vec::with_capacity(s.len());
    let mut y1_targets = Vec::with_capacity(t.len());

    for k in 0..s.len() {
        y0_targets.push(F::from_f64((s[k].to_f64() - span0.s0) * sc0.s_to_target));
        y1_targets.push(F::from_f64((t[k].to_f64() - span1.s0) * sc1.s_to_target));
    }

    let mut out = plan2.type2(&y0_targets, &y1_targets, &g, direction)?;
    let quad = EsFourierQuad::new(beta);

    for k in 0..s.len() {
        let y0_k = (s[k].to_f64() - span0.s0) * sc0.s_to_target;
        let y1_k = (t[k].to_f64() - span1.s0) * sc1.s_to_target;
        let deconv =
            1.0 / ((half_w * quad.eval(half_w * y0_k)) * (half_w * quad.eval(half_w * y1_k)));

        out[k] = Complex::new(
            F::from_f64(out[k].re.to_f64() * deconv),
            F::from_f64(out[k].im.to_f64() * deconv),
        );
    }

    Ok(out)
}

/// One-shot 1D Type-3 NUFFT (non-uniform source points `x` to arbitrary target frequencies `targets`).
///
/// Computes:
///
/// ```text
/// f[k] = sum_{j=0}^{M-1} strengths[j] * exp(i * σ * targets[k] * x[j])
/// ```
///
/// where `σ = -1` for [`Direction::Forward`] and `σ = +1` for [`Direction::Inverse`],
/// using the Lee–Greengard / FINUFFT recentered ES-kernel decomposition.
///
/// ```rust
/// use furrier_core::{Complex64, Direction, nufft1d3};
///
/// let x = [10.0_f64, 10.7, 11.9, 13.2];
/// let c = [
///     Complex64::new(1.0, 0.0),
///     Complex64::new(0.5, -0.3),
///     Complex64::new(-0.2, 0.7),
///     Complex64::new(0.4, 0.1),
/// ];
/// let s = [-5.2_f64, -1.1, 0.4, 3.8, 7.5];
///
/// let out = nufft1d3(&x, &c, &s, Direction::Forward, 1e-10).unwrap();
/// assert_eq!(out.len(), s.len());
/// ```
///
/// # Errors
///
/// - [`FftError::LengthMismatch`] if `x.len() != strengths.len()`.
/// - [`FftError::InvalidParameter`] if `tol` is outside `(0, 1)` or any coordinate in `x`
///   or `targets` is non-finite.
/// - [`FftError::SizeOverflow`] if the required intermediate grid overflows `usize`.
pub fn nufft1d3<F: Float>(
    x: &[F],
    strengths: &[Complex<F>],
    targets: &[F],
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    nufft1d3_with_options(x, strengths, targets, direction, NufftOptions::new(tol))
}

/// One-shot 1D Type-3 NUFFT with explicit [`NufftOptions`].
///
/// See [`nufft1d3`] for the mathematical definition.
///
/// # Errors
///
/// - [`FftError::LengthMismatch`] if `x.len() != strengths.len()`.
/// - [`FftError::InvalidParameter`] if `options` is invalid or any coordinate in `x`
///   or `targets` is non-finite.
/// - [`FftError::SizeOverflow`] if the required intermediate grid overflows `usize`.
pub fn nufft1d3_with_options<F: Float>(
    x: &[F],
    strengths: &[Complex<F>],
    targets: &[F],
    direction: Direction,
    options: NufftOptions,
) -> Result<Vec<Complex<F>>, FftError> {
    validate_options(options)?;

    if x.len() != strengths.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        });
    }

    validate_finite(x, "NUFFT source coordinates must be finite")?;
    validate_finite(targets, "NUFFT target frequencies must be finite")?;

    if targets.is_empty() {
        return Ok(Vec::new());
    }

    if x.is_empty() {
        return Ok(vec![Complex::new(F::ZERO, F::ZERO); targets.len()]);
    }

    let span = AxisSpan::from_slices(x, targets)?;

    // Degenerate case: zero source span or zero target span factors in O(M + K).
    if !span.is_active() {
        let mut sum_re = 0.0_f64;
        let mut sum_im = 0.0_f64;

        for (&xj, &cj) in x.iter().zip(strengths.iter()) {
            let phase = cis_f64(span.s0 * (xj.to_f64() - span.x0), direction);
            let prod = Complex::new(cj.re.to_f64(), cj.im.to_f64()) * phase;
            sum_re += prod.re;
            sum_im += prod.im;
        }

        let total = Complex::new(sum_re, sum_im);
        let mut out = Vec::with_capacity(targets.len());

        for &sk in targets {
            let z = total * cis_f64(sk.to_f64() * span.x0, direction);
            out.push(Complex::new(F::from_f64(z.re), F::from_f64(z.im)));
        }

        return Ok(out);
    }

    let mut c_shifted = Vec::with_capacity(x.len());
    for (&xj, &cj) in x.iter().zip(strengths.iter()) {
        let phase = cis_f64(span.s0 * (xj.to_f64() - span.x0), direction);
        let z = Complex::new(cj.re.to_f64(), cj.im.to_f64()) * phase;
        c_shifted.push(Complex::new(F::from_f64(z.re), F::from_f64(z.im)));
    }

    let mut out = type3_1d_centered(x, &span, &c_shifted, targets, direction, options, 2.0)?;

    for (dst, &sk) in out.iter_mut().zip(targets.iter()) {
        let post = cis_f64(sk.to_f64() * span.x0, direction);
        let z = Complex::new(dst.re.to_f64(), dst.im.to_f64()) * post;
        *dst = Complex::new(F::from_f64(z.re), F::from_f64(z.im));
    }

    Ok(out)
}

/// One-shot 2D Type-3 NUFFT (non-uniform `(x, y)` to arbitrary target frequencies `(s, t)`).
///
/// Computes:
///
/// ```text
/// f[k] = sum_{j=0}^{M-1} strengths[j] * exp(i * σ * (s[k] * x[j] + t[k] * y[j]))
/// ```
///
/// # Errors
///
/// - [`FftError::LengthMismatch`] if `x`, `y`, and `strengths` differ in length, or `s.len() != t.len()`.
/// - [`FftError::InvalidParameter`] if `tol` is outside `(0, 1)` or any coordinate/frequency is non-finite.
/// - [`FftError::SizeOverflow`] if the intermediate grid overflows `usize`.
#[allow(clippy::too_many_arguments)]
pub fn nufft2d3<F: Float>(
    x: &[F],
    y: &[F],
    strengths: &[Complex<F>],
    s: &[F],
    t: &[F],
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    nufft2d3_with_options(x, y, strengths, s, t, direction, NufftOptions::new(tol))
}

/// One-shot 2D Type-3 NUFFT with explicit [`NufftOptions`].
///
/// See [`nufft2d3`] for the mathematical definition.
///
/// # Errors
///
/// - [`FftError::LengthMismatch`] if `x`, `y`, and `strengths` differ in length, or `s.len() != t.len()`.
/// - [`FftError::InvalidParameter`] if `options` is invalid or any coordinate/frequency is non-finite.
/// - [`FftError::SizeOverflow`] if the intermediate grid overflows `usize`.
#[allow(clippy::too_many_arguments)]
pub fn nufft2d3_with_options<F: Float>(
    x: &[F],
    y: &[F],
    strengths: &[Complex<F>],
    s: &[F],
    t: &[F],
    direction: Direction,
    options: NufftOptions,
) -> Result<Vec<Complex<F>>, FftError> {
    validate_options(options)?;

    if x.len() != y.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        });
    }

    if x.len() != strengths.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        });
    }

    if s.len() != t.len() {
        return Err(FftError::LengthMismatch {
            expected: s.len(),
            actual: t.len(),
        });
    }

    validate_finite(x, "NUFFT source coordinates must be finite")?;
    validate_finite(y, "NUFFT source coordinates must be finite")?;
    validate_finite(s, "NUFFT target frequencies must be finite")?;
    validate_finite(t, "NUFFT target frequencies must be finite")?;

    if s.is_empty() {
        return Ok(Vec::new());
    }

    if x.is_empty() {
        return Ok(vec![Complex::new(F::ZERO, F::ZERO); s.len()]);
    }

    let span0 = AxisSpan::from_slices(x, s)?;
    let span1 = AxisSpan::from_slices(y, t)?;

    // Pre-phase-shift sources by exp(i * σ * (s0 * x' + t0 * y')).
    let mut c_shifted = Vec::with_capacity(x.len());
    for j in 0..x.len() {
        let angle = span0.s0 * (x[j].to_f64() - span0.x0) + span1.s0 * (y[j].to_f64() - span1.x0);
        let z = Complex::new(strengths[j].re.to_f64(), strengths[j].im.to_f64())
            * cis_f64(angle, direction);
        c_shifted.push(Complex::new(F::from_f64(z.re), F::from_f64(z.im)));
    }

    let mut out = match (span0.is_active(), span1.is_active()) {
        (false, false) => {
            let mut sum_re = 0.0_f64;
            let mut sum_im = 0.0_f64;
            for &z in &c_shifted {
                sum_re += z.re.to_f64();
                sum_im += z.im.to_f64();
            }
            vec![Complex::new(F::from_f64(sum_re), F::from_f64(sum_im)); s.len()]
        }
        (true, false) => type3_1d_centered(x, &span0, &c_shifted, s, direction, options, 2.0)?,
        (false, true) => type3_1d_centered(y, &span1, &c_shifted, t, direction, options, 2.0)?,
        (true, true) => type3_2d_centered(
            x, &span0, y, &span1, &c_shifted, s, t, direction, options, 4.0,
        )?,
    };

    // Post-phase-shift by exp(i * σ * (s[k] * x0 + t[k] * y0)).
    for k in 0..s.len() {
        let angle = s[k].to_f64() * span0.x0 + t[k].to_f64() * span1.x0;
        let z = Complex::new(out[k].re.to_f64(), out[k].im.to_f64()) * cis_f64(angle, direction);
        out[k] = Complex::new(F::from_f64(z.re), F::from_f64(z.im));
    }

    Ok(out)
}

/// One-shot 3D Type-3 NUFFT (non-uniform `(x, y, z)` to arbitrary target frequencies `(s, t, u)`).
///
/// Computes:
///
/// ```text
/// f[k] = sum_{j=0}^{M-1} strengths[j] * exp(i * σ * (s[k] * x[j] + t[k] * y[j] + u[k] * z[j]))
/// ```
///
/// # Errors
///
/// - [`FftError::LengthMismatch`] if source slices or target slices have mismatched lengths.
/// - [`FftError::InvalidParameter`] if `tol` is outside `(0, 1)` or any coordinate/frequency is non-finite.
/// - [`FftError::SizeOverflow`] if the intermediate grid overflows `usize`.
#[allow(clippy::too_many_arguments)]
pub fn nufft3d3<F: Float>(
    x: &[F],
    y: &[F],
    z: &[F],
    strengths: &[Complex<F>],
    s: &[F],
    t: &[F],
    u: &[F],
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    nufft3d3_with_options(
        x,
        y,
        z,
        strengths,
        s,
        t,
        u,
        direction,
        NufftOptions::new(tol),
    )
}

/// One-shot 3D Type-3 NUFFT with explicit [`NufftOptions`].
///
/// See [`nufft3d3`] for the mathematical definition.
///
/// # Errors
///
/// - [`FftError::LengthMismatch`] if source slices or target slices have mismatched lengths.
/// - [`FftError::InvalidParameter`] if `options` is invalid or any coordinate/frequency is non-finite.
/// - [`FftError::SizeOverflow`] if the intermediate grid overflows `usize`.
#[allow(clippy::too_many_arguments)]
pub fn nufft3d3_with_options<F: Float>(
    x: &[F],
    y: &[F],
    z: &[F],
    strengths: &[Complex<F>],
    s: &[F],
    t: &[F],
    u: &[F],
    direction: Direction,
    options: NufftOptions,
) -> Result<Vec<Complex<F>>, FftError> {
    validate_options(options)?;

    if x.len() != y.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        });
    }

    if x.len() != z.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: z.len(),
        });
    }

    if x.len() != strengths.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        });
    }

    if s.len() != t.len() {
        return Err(FftError::LengthMismatch {
            expected: s.len(),
            actual: t.len(),
        });
    }

    if s.len() != u.len() {
        return Err(FftError::LengthMismatch {
            expected: s.len(),
            actual: u.len(),
        });
    }

    validate_finite(x, "NUFFT source coordinates must be finite")?;
    validate_finite(y, "NUFFT source coordinates must be finite")?;
    validate_finite(z, "NUFFT source coordinates must be finite")?;
    validate_finite(s, "NUFFT target frequencies must be finite")?;
    validate_finite(t, "NUFFT target frequencies must be finite")?;
    validate_finite(u, "NUFFT target frequencies must be finite")?;

    if s.is_empty() {
        return Ok(Vec::new());
    }

    if x.is_empty() {
        return Ok(vec![Complex::new(F::ZERO, F::ZERO); s.len()]);
    }

    let span0 = AxisSpan::from_slices(x, s)?;
    let span1 = AxisSpan::from_slices(y, t)?;
    let span2 = AxisSpan::from_slices(z, u)?;

    // Pre-phase-shift sources by exp(i * σ * (s0 * x' + t0 * y' + u0 * z')).
    let mut c_shifted = Vec::with_capacity(x.len());
    for j in 0..x.len() {
        let angle = span0.s0 * (x[j].to_f64() - span0.x0)
            + span1.s0 * (y[j].to_f64() - span1.x0)
            + span2.s0 * (z[j].to_f64() - span2.x0);
        let val = Complex::new(strengths[j].re.to_f64(), strengths[j].im.to_f64())
            * cis_f64(angle, direction);
        c_shifted.push(Complex::new(F::from_f64(val.re), F::from_f64(val.im)));
    }

    let mut out = match (span0.is_active(), span1.is_active(), span2.is_active()) {
        (false, false, false) => {
            let mut sum_re = 0.0_f64;
            let mut sum_im = 0.0_f64;
            for &val in &c_shifted {
                sum_re += val.re.to_f64();
                sum_im += val.im.to_f64();
            }
            vec![Complex::new(F::from_f64(sum_re), F::from_f64(sum_im)); s.len()]
        }
        (true, false, false) => {
            type3_1d_centered(x, &span0, &c_shifted, s, direction, options, 2.0)?
        }
        (false, true, false) => {
            type3_1d_centered(y, &span1, &c_shifted, t, direction, options, 2.0)?
        }
        (false, false, true) => {
            type3_1d_centered(z, &span2, &c_shifted, u, direction, options, 2.0)?
        }
        (true, true, false) => type3_2d_centered(
            x, &span0, y, &span1, &c_shifted, s, t, direction, options, 4.0,
        )?,
        (true, false, true) => type3_2d_centered(
            x, &span0, z, &span2, &c_shifted, s, u, direction, options, 4.0,
        )?,
        (false, true, true) => type3_2d_centered(
            y, &span1, z, &span2, &c_shifted, t, u, direction, options, 4.0,
        )?,
        (true, true, true) => {
            let spread_tol = (options.tol / 6.0).max(f64::MIN_POSITIVE);
            let plan_tol = (options.tol * 0.5).max(f64::MIN_POSITIVE);
            let plan_opts = NufftOptions {
                tol: plan_tol,
                oversample: options.oversample,
            };

            let (w, beta) = choose_es_params(spread_tol, options.oversample);
            let half_w = 0.5 * (w as f64);
            let inv_half_w = 2.0 / (w as f64);

            let sc0 = Type3AxisScaling::build(&span0, w, options.oversample)?;
            let sc1 = Type3AxisScaling::build(&span1, w, options.oversample)?;
            let sc2 = Type3AxisScaling::build(&span2, w, options.oversample)?;
            let plane_stride = sc1
                .n_mid
                .checked_mul(sc2.n_mid)
                .ok_or(FftError::SizeOverflow)?;
            let total_mid = sc0
                .n_mid
                .checked_mul(plane_stride)
                .ok_or(FftError::SizeOverflow)?;

            let mut g = vec![Complex::new(F::ZERO, F::ZERO); total_mid];
            let mut w0 = [F::ZERO; MAX_ES_WIDTH];
            let mut w1 = [F::ZERO; MAX_ES_WIDTH];
            let mut w2 = [F::ZERO; MAX_ES_WIDTH];

            for j in 0..x.len() {
                let u0 = (x[j].to_f64() - span0.x0) * sc0.x_to_grid + sc0.center;
                let u1 = (y[j].to_f64() - span1.x0) * sc1.x_to_grid + sc1.center;
                let u2 = (z[j].to_f64() - span2.x0) * sc2.x_to_grid + sc2.center;

                let start0 =
                    (Float::ceil(u0 - half_w) as isize).clamp(0, (sc0.n_mid - w) as isize) as usize;
                let start1 =
                    (Float::ceil(u1 - half_w) as isize).clamp(0, (sc1.n_mid - w) as isize) as usize;
                let start2 =
                    (Float::ceil(u2 - half_w) as isize).clamp(0, (sc2.n_mid - w) as isize) as usize;

                eval_es_weights((start0 as f64) - u0, inv_half_w, beta, w, &mut w0);
                eval_es_weights((start1 as f64) - u1, inv_half_w, beta, w, &mut w1);
                eval_es_weights((start2 as f64) - u2, inv_half_w, beta, w, &mut w2);

                let cj = c_shifted[j];

                for (m0, &wt0) in w0[..w].iter().enumerate() {
                    let c0 = Complex::new(cj.re * wt0, cj.im * wt0);
                    let plane_base = (start0 + m0) * plane_stride;

                    for (m1, &wt1) in w1[..w].iter().enumerate() {
                        let c01 = Complex::new(c0.re * wt1, c0.im * wt1);
                        let row_base = plane_base + (start1 + m1) * sc2.n_mid + start2;
                        spread_complex_row(&mut g[row_base..row_base + w], c01, &w2[..w]);
                    }
                }
            }

            let plan2 = NufftPlan3D::<F>::new(sc0.n_mid, sc1.n_mid, sc2.n_mid, plan_opts)?;
            let mut y0_targets = Vec::with_capacity(s.len());
            let mut y1_targets = Vec::with_capacity(t.len());
            let mut y2_targets = Vec::with_capacity(u.len());

            for k in 0..s.len() {
                y0_targets.push(F::from_f64((s[k].to_f64() - span0.s0) * sc0.s_to_target));
                y1_targets.push(F::from_f64((t[k].to_f64() - span1.s0) * sc1.s_to_target));
                y2_targets.push(F::from_f64((u[k].to_f64() - span2.s0) * sc2.s_to_target));
            }

            let mut res = plan2.type2(&y0_targets, &y1_targets, &y2_targets, &g, direction)?;
            let quad = EsFourierQuad::new(beta);

            for k in 0..s.len() {
                let y0_k = (s[k].to_f64() - span0.s0) * sc0.s_to_target;
                let y1_k = (t[k].to_f64() - span1.s0) * sc1.s_to_target;
                let y2_k = (u[k].to_f64() - span2.s0) * sc2.s_to_target;
                let deconv = 1.0
                    / ((half_w * quad.eval(half_w * y0_k))
                        * (half_w * quad.eval(half_w * y1_k))
                        * (half_w * quad.eval(half_w * y2_k)));

                res[k] = Complex::new(
                    F::from_f64(res[k].re.to_f64() * deconv),
                    F::from_f64(res[k].im.to_f64() * deconv),
                );
            }

            res
        }
    };

    // Post-phase-shift by exp(i * σ * (s[k] * x0 + t[k] * y0 + u[k] * z0)).
    for k in 0..s.len() {
        let angle = s[k].to_f64() * span0.x0 + t[k].to_f64() * span1.x0 + u[k].to_f64() * span2.x0;
        let val = Complex::new(out[k].re.to_f64(), out[k].im.to_f64()) * cis_f64(angle, direction);
        out[k] = Complex::new(F::from_f64(val.re), F::from_f64(val.im));
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Complex64;

    #[test]
    fn gl_quadrature_matches_analytic_and_composite_reference() {
        // At β = 0, ψ(z) = 1 on [-1, 1], so ψ̂(ξ) = 2 * sinc(ξ / π) = 2 sin(ξ) / ξ.
        let quad0 = EsFourierQuad::new(0.0);
        assert!((quad0.eval(0.0) - 2.0).abs() < 1e-14);
        assert!((quad0.eval(FRAC_PI_2) - 4.0 / PI).abs() < 1e-14);
        assert!(quad0.eval(PI).abs() < 1e-14);

        // Compare against Kahan-compensated composite Simpson's rule in θ ∈ [0, π/2] across β, ξ.
        for &(beta, xi, rel_bound) in &[
            (10.0, 0.0, 1e-14),
            (10.0, 3.5, 1e-14),
            (25.0, 8.2, 1e-14),
            (36.8, 12.5, 1e-14),
            (36.8, 25.1, 1e-10),
        ] {
            let quad = EsFourierQuad::new(beta);
            let got = quad.eval(xi);

            let steps = 2000usize;
            let dtheta = FRAC_PI_2 / (steps as f64);
            let integrand = |theta: f64| {
                let (s, c) = Elementary::sin_cos(theta);
                2.0 * c * Elementary::exp(beta * (c - 1.0)) * Elementary::cos(xi * s)
            };

            let mut sum = integrand(0.0) + integrand(FRAC_PI_2);
            let mut comp = 0.0_f64;

            for i in 1..steps {
                let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
                let term = weight * integrand((i as f64) * dtheta);
                let y = term - comp;
                let t = sum + y;
                comp = (t - sum) - y;
                sum = t;
            }

            let reference = sum * (dtheta / 3.0);

            let abs_err = (got - reference).abs();
            let rel_err = abs_err / reference.abs().max(1e-15);
            let abs_bound = if cfg!(miri) { 1e-12 } else { 1e-14 };
            let eff_rel_bound = if cfg!(miri) {
                rel_bound.max(1e-12)
            } else {
                rel_bound
            };
            assert!(
                abs_err < abs_bound && rel_err < eff_rel_bound,
                "GL quad mismatch for beta={beta}, xi={xi}: got={got}, ref={reference}, abs={abs_err:e}, rel={rel_err:e}"
            );
        }
    }

    #[test]
    fn continuous_to_discrete_deconv_constant_is_exact() {
        let plan = NufftPlan1D::<f64>::new(64, NufftOptions::new(1e-13)).unwrap();
        let nf = plan.grid_len();
        let w = plan.kernel_width();
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h = (nf as f64) / TAU;

        // Spread a single unit impulse at x0 = 0.37 and verify that after FFT + deconv
        // every mode k matches exp(-i * k * x0) to < 1e-13.
        let x0 = 0.37_f64;
        let u = fold_to_grid_finite(x0, nf, inv_h);
        let mut weights = [0.0_f64; MAX_ES_WIDTH];
        let start = eval_axis_support(u, nf, w, half_w, inv_half_w, plan.beta, &mut weights);

        let mut grid = vec![Complex64::new(0.0, 0.0); nf];
        spread_row_periodic(&mut grid, start, Complex64::new(1.0, 0.0), &weights[..w]);

        plan.fft.forward_in_place(&mut grid).unwrap();

        let mut max_err = 0.0_f64;

        for idx in 0..plan.num_modes() {
            let k = plan.mode_index(idx);
            let slot = if k >= 0 {
                k as usize
            } else {
                nf - k.unsigned_abs()
            };

            let got = Complex64::new(
                grid[slot].re * plan.deconv[idx],
                grid[slot].im * plan.deconv[idx],
            );
            let expected = cis_f64((k as f64) * x0, Direction::Forward);
            let err = Elementary::sqrt(
                (got.re - expected.re) * (got.re - expected.re)
                    + (got.im - expected.im) * (got.im - expected.im),
            );
            max_err = max_err.max(err);
        }

        let deconv_bound = if cfg!(miri) { 1e-11 } else { 1e-13 };
        assert!(
            max_err < deconv_bound,
            "deconvolution normalization mismatch: max_err={max_err:e}"
        );
    }

    #[test]
    fn wrap_to_tau_preserves_phase_for_large_angles() {
        for &x in &[
            0.0, -0.0, 1e-16, -1e-16, -TAU, TAU, -100.0, 100.0, 12345.67, -1e7,
        ] {
            let r = wrap_to_tau(x);
            assert!((0.0..TAU).contains(&r), "out of range for x={x}: r={r}");

            let (sx, cx) = Elementary::sin_cos(x);
            let (sr, cr) = Elementary::sin_cos(r);
            let diff = Elementary::sqrt((sx - sr) * (sx - sr) + (cx - cr) * (cx - cr));
            assert!(diff < 1e-12, "phase drift for x={x}: diff={diff:e}");
        }
    }
}
