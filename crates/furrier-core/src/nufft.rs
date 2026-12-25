//! 1D Non-Uniform Fast Fourier Transforms (Types 1, 2, and 3).
//!
//! Implements the FINUFFT-style Exponential-of-Semicircle (ES) spreading kernel
//! (Barnett, Magland, & af Klinteberg, *SIAM J. Sci. Comput.* 41(5), C479–C504, 2019)
//! with Gauss–Legendre Fourier deconvolution in 100% safe, `no_std`-compatible Rust.
//!
//! # Sign & Mode Conventions
//!
//! Let `σ = -1` for [`Direction::Forward`] and `σ = +1` for [`Direction::Inverse`].
//! For `N = num_modes >= 1`, integer Fourier modes are ordered in centered (`fftshift`)
//! order from `k_min = -(N / 2)` to `k_max = (N - 1) / 2` (so array index `idx` maps
//! to mode `k = idx as isize - (N / 2) as isize`; see [`nufft_mode_indices`] and
//! [`NufftPlan1D::modes`]):
//!
//! - **Type 1 (non-uniform points to uniform modes):**
//!   `f[k] = sum_{j=0}^{M-1} c[j] * exp(i * σ * k * x[j])`, where `x[j]` is `2π`-periodic.
//! - **Type 2 (uniform modes to non-uniform points):**
//!   `c[j] = sum_{k=k_min}^{k_max} f[k] * exp(i * σ * k * x[j])`, where `x[j]` is `2π`-periodic.
//! - **Type 3 (non-uniform points to non-uniform frequencies):**
//!   `f[k] = sum_{j=0}^{M-1} c[j] * exp(i * σ * s[k] * x[j])` for arbitrary `x[j], s[k] ∈ R`.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use broomstick_complex::Complex;
use broomstick_core::{Elementary, Float};
use dyn_stack::{MemBuffer, MemStack, StackReq};

use crate::plan1d::check_stack;
use crate::planner::next_fast_len;
use crate::{Direction, FftError, FftPlan, FftWorkspace};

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

/// Configuration options for 1D NUFFT plans and transforms.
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

/// Evaluate the normalized Exponential-of-Semicircle kernel
/// `ψ(z) = exp(β * (sqrt(1 - z^2) - 1))` for `|z| < 1` and `0` otherwise.
#[inline]
fn es_kernel(z: f64, beta: f64) -> f64 {
    let one_minus_z2 = 1.0 - z * z;

    if one_minus_z2 > 0.0 {
        Elementary::exp(beta * (Elementary::sqrt(one_minus_z2) - 1.0))
    } else {
        0.0
    }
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

/// Map a periodic coordinate `x` into fine-grid units `u ∈ [0, grid_len)`.
#[inline]
fn fold_to_grid(x: f64, grid_len: usize, inv_h: f64) -> Result<f64, FftError> {
    if !x.is_finite() {
        return Err(FftError::InvalidParameter {
            message: "NUFFT coordinates must be finite".into(),
        });
    }

    let nf_f64 = grid_len as f64;
    let u = wrap_to_tau(x) * inv_h;

    Ok(if u < nf_f64 { u } else { 0.0 })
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

        // Precompute exact deconvolution weights d(k) = 1 / ((w / 2) * ψ̂(π * w * |k| / n_f))
        // exploiting even symmetry ψ̂(-ξ) = ψ̂(ξ).
        let quad = EsFourierQuad::new(beta);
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

    /// Scratch memory requirement for [`Self::type1_with_stack`] and [`Self::type2_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        StackReq::new::<Complex<F>>(self.grid_len).and(self.fft.scratch_req())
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

        check_stack(stack, self.scratch_req())?;

        let (mut grid, rest) = stack.make_with(self.grid_len, |_| Complex::new(F::ZERO, F::ZERO));

        let nf = self.grid_len;
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h = (nf as f64) / TAU;
        let beta = self.beta;

        // Step 1: Spread each non-uniform source onto w fine-grid cells.
        for (&xj, &cj) in x.iter().zip(strengths.iter()) {
            let u = fold_to_grid(xj.to_f64(), nf, inv_h)?;
            let i0 = Float::ceil(u - half_w) as isize;
            let s0 = (i0 as f64) - u;

            if i0 >= 0 && (i0 as usize) + w <= nf {
                let start = i0 as usize;

                for (m, slot) in grid[start..start + w].iter_mut().enumerate() {
                    let z = (s0 + (m as f64)) * inv_half_w;
                    let weight = F::from_f64(es_kernel(z, beta));
                    *slot += Complex::new(cj.re * weight, cj.im * weight);
                }
            } else {
                let mut idx = if i0 < 0 {
                    (i0 + (nf as isize)) as usize
                } else {
                    i0 as usize
                };

                for m in 0..w {
                    let z = (s0 + (m as f64)) * inv_half_w;
                    let weight = F::from_f64(es_kernel(z, beta));
                    let slot = &mut grid[idx];
                    *slot += Complex::new(cj.re * weight, cj.im * weight);

                    idx += 1;
                    if idx == nf {
                        idx = 0;
                    }
                }
            }
        }

        // Step 2: Unnormalized fine-grid FFT in the requested direction.
        self.fft.process_with_stack(&mut grid, direction, rest)?;

        // Step 3: Extract centered modes and multiply by ES deconvolution weights.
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

        Ok(())
    }

    /// Execute a 1D Type-1 NUFFT reusing a growable [`FftWorkspace`].
    #[inline]
    pub fn type1_with(
        &self,
        x: &[F],
        strengths: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.type1_with_stack(x, strengths, output, direction, stack)
    }

    /// Execute a 1D Type-1 NUFFT, returning a newly allocated `Vec` of `num_modes` modes.
    pub fn type1(
        &self,
        x: &[F],
        strengths: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, FftError> {
        let mut output = vec![Complex::new(F::ZERO, F::ZERO); self.num_modes];
        let mut mem = MemBuffer::new(self.scratch_req());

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

        for &xj in x {
            if !xj.is_finite() {
                return Err(FftError::InvalidParameter {
                    message: "NUFFT coordinates must be finite".into(),
                });
            }
        }

        check_stack(stack, self.scratch_req())?;

        let (mut grid, rest) = stack.make_with(self.grid_len, |_| Complex::new(F::ZERO, F::ZERO));

        let nf = self.grid_len;
        let half = self.num_modes / 2;
        let pos_len = self.num_modes - half;

        // Step 1: Deconvolve centered modes and embed into the zero-padded fine grid.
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

        // Step 2: Unnormalized fine-grid FFT in the requested direction.
        self.fft.process_with_stack(&mut grid, direction, rest)?;

        // Step 3: Interpolate from w fine-grid cells at each target coordinate.
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h = (nf as f64) / TAU;
        let beta = self.beta;

        for (&xj, out) in x.iter().zip(output.iter_mut()) {
            let u = fold_to_grid(xj.to_f64(), nf, inv_h)?;
            let i0 = Float::ceil(u - half_w) as isize;
            let s0 = (i0 as f64) - u;

            let mut acc_re = F::ZERO;
            let mut acc_im = F::ZERO;

            if i0 >= 0 && (i0 as usize) + w <= nf {
                let start = i0 as usize;

                for (m, &val) in grid[start..start + w].iter().enumerate() {
                    let z = (s0 + (m as f64)) * inv_half_w;
                    let weight = F::from_f64(es_kernel(z, beta));
                    acc_re += val.re * weight;
                    acc_im += val.im * weight;
                }
            } else {
                let mut idx = if i0 < 0 {
                    (i0 + (nf as isize)) as usize
                } else {
                    i0 as usize
                };

                for m in 0..w {
                    let z = (s0 + (m as f64)) * inv_half_w;
                    let weight = F::from_f64(es_kernel(z, beta));
                    let val = grid[idx];
                    acc_re += val.re * weight;
                    acc_im += val.im * weight;

                    idx += 1;
                    if idx == nf {
                        idx = 0;
                    }
                }
            }

            *out = Complex::new(acc_re, acc_im);
        }

        Ok(())
    }

    /// Execute a 1D Type-2 NUFFT reusing a growable [`FftWorkspace`].
    #[inline]
    pub fn type2_with(
        &self,
        x: &[F],
        modes: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.type2_with_stack(x, modes, output, direction, stack)
    }

    /// Execute a 1D Type-2 NUFFT, returning a newly allocated `Vec` of `x.len()` evaluations.
    pub fn type2(
        &self,
        x: &[F],
        modes: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, FftError> {
        let mut output = vec![Complex::new(F::ZERO, F::ZERO); x.len()];
        let mut mem = MemBuffer::new(self.scratch_req());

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
/// See [`nufft1d3`] for the mathematical definition and error conditions.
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

    for &xj in x {
        if !xj.is_finite() {
            return Err(FftError::InvalidParameter {
                message: "NUFFT source coordinates must be finite".into(),
            });
        }
    }

    for &sk in targets {
        if !sk.is_finite() {
            return Err(FftError::InvalidParameter {
                message: "NUFFT target frequencies must be finite".into(),
            });
        }
    }

    if targets.is_empty() {
        return Ok(Vec::new());
    }

    if x.is_empty() {
        return Ok(vec![Complex::new(F::ZERO, F::ZERO); targets.len()]);
    }

    // Compute bounding intervals [x_min, x_max] and [s_min, s_max] in f64.
    let mut x_min = x[0].to_f64();
    let mut x_max = x_min;
    for &xj in &x[1..] {
        let v = xj.to_f64();
        x_min = x_min.min(v);
        x_max = x_max.max(v);
    }

    let mut s_min = targets[0].to_f64();
    let mut s_max = s_min;
    for &sk in &targets[1..] {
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

    // Degenerate case 1: all source points coincide (X == 0).
    if half_x == 0.0 {
        let mut sum_re = 0.0_f64;
        let mut sum_im = 0.0_f64;

        for &cj in strengths {
            sum_re += cj.re.to_f64();
            sum_im += cj.im.to_f64();
        }

        let total = Complex::new(sum_re, sum_im);
        let mut out = Vec::with_capacity(targets.len());

        for &sk in targets {
            let phase = cis_f64(sk.to_f64() * x0, direction);
            let z = total * phase;
            out.push(Complex::new(F::from_f64(z.re), F::from_f64(z.im)));
        }

        return Ok(out);
    }

    // Degenerate case 2: all target frequencies coincide (S == 0).
    if half_s == 0.0 {
        let mut sum_re = 0.0_f64;
        let mut sum_im = 0.0_f64;

        for (&xj, &cj) in x.iter().zip(strengths.iter()) {
            let phase = cis_f64(s0 * xj.to_f64(), direction);
            let c64 = Complex::new(cj.re.to_f64(), cj.im.to_f64());
            let prod = c64 * phase;
            sum_re += prod.re;
            sum_im += prod.im;
        }

        let val = Complex::new(F::from_f64(sum_re), F::from_f64(sum_im));

        return Ok(vec![val; targets.len()]);
    }

    // Two-stage composition (spread + Type-2 NUFFT): halve per-stage tolerance so combined
    // error meets the requested tolerance comfortably.
    let stage_tol = (options.tol * 0.5).max(f64::MIN_POSITIVE);
    let stage_opts = NufftOptions {
        tol: stage_tol,
        oversample: options.oversample,
    };

    let (w, beta) = choose_es_params(stage_tol, options.oversample);
    let half_w = 0.5 * (w as f64);
    let inv_half_w = 2.0 / (w as f64);

    // Choose even intermediate mode grid N_mid satisfying both spatial non-wrap
    // and frequency oversampling: N_mid / 2 >= (σ_os / π) * X * S + w / 2 + 2.
    let space_bandwidth = half_x * half_s;
    let min_half = (options.oversample / PI) * space_bandwidth + half_w + 2.0;

    if !min_half.is_finite() || min_half > ((usize::MAX / 8) as f64) {
        return Err(FftError::SizeOverflow);
    }

    let half_n_mid = (Float::ceil(min_half) as usize).max(w + 2);
    let n_mid = half_n_mid.checked_mul(2).ok_or(FftError::SizeOverflow)?;

    // Balanced rescaling factor γ = sqrt(γ_min * γ_max) without intermediate X / S overflow.
    let half_grid = (half_n_mid as f64) - half_w - 2.0;
    let gamma = ((n_mid as f64) / (2.0 * Elementary::sqrt(PI * options.oversample * half_grid)))
        * (Elementary::sqrt(half_x) / Elementary::sqrt(half_s));

    if !gamma.is_finite() || gamma <= 0.0 {
        return Err(FftError::InvalidParameter {
            message: "NUFFT Type-3 rescaling parameter underflowed or overflowed".into(),
        });
    }

    let x_to_grid = (n_mid as f64) / (TAU * gamma);
    let s_to_target = (TAU * gamma) / (n_mid as f64);

    // Step 1: Pre-phase-shift by exp(i * σ * s_0 * x'_j) and spread onto centered grid g[0..n_mid]
    // where index `idx` represents mode l = idx - n_mid / 2 (no wrap-around by construction).
    let mut g = vec![Complex::new(F::ZERO, F::ZERO); n_mid];
    let center = half_n_mid as f64;

    for (&xj, &cj) in x.iter().zip(strengths.iter()) {
        let xp = xj.to_f64() - x0;
        let phase = cis_f64(s0 * xp, direction);
        let c64 = Complex::new(cj.re.to_f64(), cj.im.to_f64()) * phase;
        let c_shifted = Complex::new(F::from_f64(c64.re), F::from_f64(c64.im));

        let u_idx = xp * x_to_grid + center;
        let i0_signed = Float::ceil(u_idx - half_w) as isize;
        let start = i0_signed.clamp(0, (n_mid - w) as isize) as usize;
        let s0_off = (start as f64) - u_idx;

        for (m, slot) in g[start..start + w].iter_mut().enumerate() {
            let z = (s0_off + (m as f64)) * inv_half_w;
            let weight = F::from_f64(es_kernel(z, beta));
            *slot += Complex::new(c_shifted.re * weight, c_shifted.im * weight);
        }
    }

    // Step 2: Evaluate g[l] at rescaled frequencies y_k = (2π * γ / N_mid) * (s_k - s_0) via Type 2.
    let plan2 = NufftPlan1D::<F>::new(n_mid, stage_opts)?;
    let mut y_targets = Vec::with_capacity(targets.len());

    for &sk in targets {
        let sp = sk.to_f64() - s0;
        y_targets.push(F::from_f64(sp * s_to_target));
    }

    let mut out = plan2.type2(&y_targets, &g, direction)?;

    // Step 3: Post-deconvolve by 1 / ((w / 2) * ψ̂((w / 2) * y_k)) and apply post-phase exp(i * σ * s_k * x_0).
    let quad = EsFourierQuad::new(beta);

    for (dst, &sk) in out.iter_mut().zip(targets.iter()) {
        let s64 = sk.to_f64();
        let y_k = (s64 - s0) * s_to_target;
        let deconv = 1.0 / (half_w * quad.eval(half_w * y_k));
        let post = cis_f64(s64 * x0, direction);

        let cur = Complex::new(dst.re.to_f64() * deconv, dst.im.to_f64() * deconv) * post;
        *dst = Complex::new(F::from_f64(cur.re), F::from_f64(cur.im));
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

            // Kahan-compensated composite Simpson's rule in θ ∈ [0, π/2] to eliminate summation drift.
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
            assert!(
                abs_err < 1e-14 && rel_err < rel_bound,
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
        let u = fold_to_grid(x0, nf, inv_h).unwrap();
        let i0 = Float::ceil(u - half_w) as isize;
        let s0 = (i0 as f64) - u;

        let mut grid = vec![Complex64::new(0.0, 0.0); nf];
        for m in 0..w {
            let idx = (i0 + (m as isize)).rem_euclid(nf as isize) as usize;
            let z = (s0 + (m as f64)) * inv_half_w;
            grid[idx].re += es_kernel(z, plan.beta);
        }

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

        assert!(
            max_err < 1e-13,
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
