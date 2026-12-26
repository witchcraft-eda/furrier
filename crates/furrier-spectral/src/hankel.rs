//! Fast Hankel Transform (`FHT`) via FFTLog (Talman 1978 / Hamilton 2000) and Ogata (2005)
//! double-exponential Bessel-zero quadrature (`no_std + alloc`, `#![forbid(unsafe_code)]`).
//!
//! Computes the continuous Hankel transform of real order `μ >= -0.5`:
//!
//! ```text
//! F(k) = ∫_0^∞ f(r) J_μ(k * r) r dr
//! ```
//!
//! - [`FhtPlan`] evaluates `F(k)` across `N` logarithmically spaced samples in `O(N log N)` time
//!   using complex Lanczos log-Gamma Mellin multipliers and `RfftPlan`, with exact Hamilton
//!   low-ringing offset selection ([`fht_offset`]) and machine-precision discrete inverse [`FhtPlan::ifht`].
//! - [`OgataHankelPlan`] and [`hankel_ogata`] evaluate `F(k)` directly at arbitrary `k > 0` for
//!   callable radial functions `f(r)` using double-exponential quadrature at exact zeros of `J_ν`.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{FRAC_PI_2, LN_2, PI, TAU};

use broomstick_complex::Complex64;
use broomstick_core::{DoubleDouble, Elementary, Float, One};
use dyn_stack::{MemBuffer, MemStack, StackReq};
use furrier_core::{FftWorkspace, RfftPlan};

use crate::{SpectralError, check_stack};

/// Lanczos approximation (`g = 7`, 9-term Godfrey coefficients) for `ln Γ(z)` on `Re(z) >= 0.5`,
/// extended via Euler reflection to `Re(z) < 0.5`. Accurate to `< 2e-15` in the right half-plane.
fn complex_ln_gamma(z: Complex64) -> Complex64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

    if z.re < 0.5 {
        // Reflection: ln Γ(z) = ln(π) - ln(sin(π z)) - ln Γ(1 - z)
        let one_minus_z = Complex64::new(1.0 - z.re, -z.im);
        let pz = Complex64::new(PI * z.re, PI * z.im);
        let sin_pz = complex_sin(pz);
        return Complex64::new(Elementary::ln(PI), 0.0)
            - complex_ln(sin_pz)
            - complex_ln_gamma(one_minus_z);
    }

    let zm1 = Complex64::new(z.re - 1.0, z.im);
    let mut x = Complex64::new(COEFFS[0], 0.0);

    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        let denom = Complex64::new(zm1.re + (i as f64), zm1.im);
        let inv = denom.conj() / denom.norm_sqr();
        x += Complex64::new(c * inv.re, c * inv.im);
    }

    let t = Complex64::new(zm1.re + 7.5, zm1.im);
    let log_t = complex_ln(t);
    let term1 = Complex64::new(zm1.re + 0.5, zm1.im) * log_t;

    Complex64::new(HALF_LN_2PI, 0.0) + term1 - t + complex_ln(x)
}

#[inline]
fn complex_ln(z: Complex64) -> Complex64 {
    let r = Float::hypot(z.re, z.im);
    let theta = Float::atan2(z.im, z.re);
    Complex64::new(Elementary::ln(r), theta)
}

#[inline]
fn complex_exp(z: Complex64) -> Complex64 {
    let er = Elementary::exp(z.re);
    let (s, c) = Elementary::sin_cos(z.im);
    Complex64::new(er * c, er * s)
}

#[inline]
fn complex_sin(z: Complex64) -> Complex64 {
    let (sr, cr) = Elementary::sin_cos(z.re);
    let ep = Elementary::exp(z.im);
    let em = Elementary::exp(-z.im);
    let cosh_i = f64::midpoint(ep, em);
    let sinh_i = 0.5 * (ep - em);
    Complex64::new(sr * cosh_i, cr * sinh_i)
}

/// Evaluate the log-space Mellin transform multiplier:
///
/// `ln U_μ(q, ω) = (q - i ω) ln 2 + ln Γ((μ + 1 + q - i ω) / 2) - ln Γ((μ + 1 - q + i ω) / 2)`.
#[inline]
fn ln_mellin_bessel(mu: f64, bias: f64, omega: f64) -> Complex64 {
    let z1 = Complex64::new(0.5 * (mu + 1.0 + bias), -0.5 * omega);
    let z2 = Complex64::new(0.5 * (mu + 1.0 - bias), 0.5 * omega);

    Complex64::new(bias * LN_2, -omega * LN_2) + complex_ln_gamma(z1) - complex_ln_gamma(z2)
}

/// Compute the optimal Hamilton (2000) low-ringing logarithmic offset `ln(k_c * r_c)` nearest to
/// `initial_offset` for grid spacing `dln`, Bessel order `mu`, and power-law `bias`.
///
/// Enforces that the discrete FFTLog kernel is real at the Nyquist frequency `ω = π / dln`,
/// minimizing ringing artifacts near the endpoints of the logarithmic grid.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `dln <= 0`, `mu`, `bias`, or `initial_offset`
/// is non-finite, or `mu + 1 + bias <= 0` / `mu + 1 - bias <= 0`.
pub fn fht_offset(dln: f64, mu: f64, bias: f64, initial_offset: f64) -> Result<f64, SpectralError> {
    if !dln.is_finite() || dln <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "FHT dln must be finite and positive".into(),
        });
    }

    if !mu.is_finite() || !bias.is_finite() || !initial_offset.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "FHT parameters mu, bias, and offset must be finite".into(),
        });
    }

    if mu + 1.0 + bias <= 0.0 || mu + 1.0 - bias <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message:
                "FHT requires |bias| < mu + 1 so Mellin poles stay off the integration contour"
                    .into(),
        });
    }

    let omega_nyq = PI / dln;
    let ln_u = ln_mellin_bessel(mu, bias, omega_nyq);
    let phi = ln_u.im + omega_nyq * initial_offset;
    let delta = Float::round(phi / PI) * PI - phi;

    Ok(initial_offset + delta / omega_nyq)
}

/// Reusable `O(N log N)` FFTLog Fast Hankel Transform plan for real order `μ`.
///
/// Operates on weighted log-sampled arrays `g_j = r_j^{1 - q} f(r_j)` returning
/// `h_m = k_m^{1 + q} F(k_m)` (or directly evaluates physical `f(r) -> F(k)` via
/// [`Self::fht_physical`]), where `F(k) = ∫_0^∞ f(r) J_μ(k r) r dr`.
///
/// ```rust
/// use furrier_spectral::{FhtPlan, fht_offset};
///
/// let n = 1024;
/// let dln = 0.05;
/// let offset = fht_offset(dln, 0.0, 0.0, 0.0).unwrap();
/// let plan = FhtPlan::new(n, dln, 0.0, 0.0, offset).unwrap();
///
/// // Gaussian pair: f(r) = exp(-r^2) <-> F(k) = 0.5 * exp(-k^2 / 4)
/// let r = plan.r_grid(1.0);
/// let f_r: Vec<f64> = r.iter().map(|&rv| (-rv * rv).exp()).collect();
/// let (k, f_k) = plan.fht_physical(&f_r, 1.0).unwrap();
/// let mid = n / 2;
/// let expected = 0.5 * (-k[mid] * k[mid] / 4.0).exp();
/// assert!((f_k[mid] - expected).abs() < 1e-12);
/// ```
#[derive(Clone, Debug)]
pub struct FhtPlan {
    len: usize,
    dln: f64,
    mu: f64,
    bias: f64,
    offset: f64,
    kernel_fwd: Vec<Complex64>,
    kernel_inv: Vec<Complex64>,
    rfft: RfftPlan<f64>,
}

impl FhtPlan {
    /// Construct an FFTLog Fast Hankel Transform plan for `len >= 2` log-spaced samples,
    /// logarithmic step `dln > 0`, Bessel order `mu`, power-law `bias` (`|bias| < mu + 1`),
    /// and logarithmic grid offset `offset = ln(k_c * r_c)`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `len < 2`, `dln <= 0`, parameters are
    /// non-finite, or `|bias| >= mu + 1`, or [`SpectralError::Fft`] on internal FFT plan failure.
    pub fn new(
        len: usize,
        dln: f64,
        mu: f64,
        bias: f64,
        offset: f64,
    ) -> Result<Self, SpectralError> {
        if len < 2 {
            return Err(SpectralError::InvalidParameter {
                message: "FhtPlan requires len >= 2".into(),
            });
        }

        // Validate parameters using the same contour constraint as `fht_offset`.
        let _ = fht_offset(dln, mu, bias, offset)?;

        let rfft = RfftPlan::<f64>::new(len)?;
        let spec_len = rfft.spectrum_len();
        let n_f64 = len as f64;
        let omega_step = TAU / (n_f64 * dln);

        let mut kernel_fwd = Vec::with_capacity(spec_len);
        let mut kernel_inv = Vec::with_capacity(spec_len);

        for n in 0..spec_len {
            let omega = (n as f64) * omega_step;
            let ln_u = ln_mellin_bessel(mu, bias, omega);

            // Phase shift `exp(i * omega * offset + i * 2π * n / N)` corresponding to
            // centered grids `x_j = x_c + (j - (N-1)/2) dln`, `y_m = y_c + (m - (N-1)/2) dln`.
            let phase = omega * offset + TAU * (n as f64) / n_f64;
            let mut w = complex_exp(Complex64::new(ln_u.re, ln_u.im + phase));

            // For even `N`, Nyquist bin in RFFT must be real; preserve sign/magnitude cleanly.
            if len.is_multiple_of(2) && n == spec_len - 1 {
                w = Complex64::new(w.re, 0.0);
            }

            let inv_w = if w.norm_sqr() > 0.0 {
                w.conj() / w.norm_sqr()
            } else {
                Complex64::new(0.0, 0.0)
            };

            kernel_fwd.push(w);
            kernel_inv.push(inv_w);
        }

        Ok(Self {
            len,
            dln,
            mu,
            bias,
            offset,
            kernel_fwd,
            kernel_inv,
            rfft,
        })
    }

    /// Construct an FFTLog plan automatically choosing the nearest Hamilton low-ringing offset.
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn new_low_ringing(
        len: usize,
        dln: f64,
        mu: f64,
        bias: f64,
        initial_offset: f64,
    ) -> Result<Self, SpectralError> {
        let offset = fht_offset(dln, mu, bias, initial_offset)?;
        Self::new(len, dln, mu, bias, offset)
    }

    /// Number of logarithmically spaced samples `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Logarithmic sample spacing `Δ(ln r) = Δ(ln k)`.
    #[must_use]
    #[inline]
    pub const fn dln(&self) -> f64 {
        self.dln
    }

    /// Hankel transform Bessel order `μ`.
    #[must_use]
    #[inline]
    pub const fn mu(&self) -> f64 {
        self.mu
    }

    /// Power-law bias exponent `q`.
    #[must_use]
    #[inline]
    pub const fn bias(&self) -> f64 {
        self.bias
    }

    /// Logarithmic grid offset `ln(k_c * r_c)`.
    #[must_use]
    #[inline]
    pub const fn offset(&self) -> f64 {
        self.offset
    }

    /// Return the logarithmically spaced radial sample coordinates `r_j = r_center * exp((j - j_c) dln)`.
    #[must_use]
    pub fn r_grid(&self, r_center: f64) -> Vec<f64> {
        let jc = 0.5 * ((self.len - 1) as f64);

        (0..self.len)
            .map(|j| r_center * Elementary::exp(((j as f64) - jc) * self.dln))
            .collect()
    }

    /// Return the dual logarithmically spaced wavenumber grid `k_m = (exp(offset) / r_center) * exp((m - j_c) dln)`.
    #[must_use]
    pub fn k_grid(&self, r_center: f64) -> Vec<f64> {
        let jc = 0.5 * ((self.len - 1) as f64);
        let k_center = Elementary::exp(self.offset) / r_center;

        (0..self.len)
            .map(|m| k_center * Elementary::exp(((m as f64) - jc) * self.dln))
            .collect()
    }

    /// Minimum `dyn-stack` scratch requirement for [`Self::fht_into_with_stack`] and
    /// [`Self::ifht_into_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        let spec_req = StackReq::new::<Complex64>(self.rfft.spectrum_len());
        let fft_req = self
            .rfft
            .forward_scratch_req()
            .or(self.rfft.inverse_scratch_req());

        StackReq::all_of(&[spec_req, fft_req])
    }

    /// Zero-allocation forward biased FFTLog transform into `output` using caller `MemStack`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`, or [`SpectralError::Fft`] on insufficient scratch or
    /// internal FFT error.
    pub fn fht_into_with_stack(
        &self,
        input: &[f64],
        output: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        if input.len() != self.len {
            return Err(SpectralError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        if output.len() != self.len {
            return Err(SpectralError::LengthMismatch {
                expected: self.len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let (mut spec, rest) =
            stack.make_with(self.rfft.spectrum_len(), |_| Complex64::new(0.0, 0.0));

        self.rfft.forward_with_stack(input, &mut spec, rest)?;

        for (s, &w) in spec.iter_mut().zip(self.kernel_fwd.iter()) {
            *s = s.conj() * w;
        }

        self.rfft
            .inverse_normalized_with_stack(&spec, output, rest)?;
        Ok(())
    }

    /// Zero-allocation forward biased FFTLog transform reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// See [`Self::fht_into_with_stack`].
    pub fn fht_into_with(
        &self,
        input: &[f64],
        output: &mut [f64],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.fht_into_with_stack(input, output, stack)
    }

    /// Forward biased FFTLog transform into `output`: maps `g_j = r_j^{1 - q} f(r_j)` to
    /// `h_m = k_m^{1 + q} F(k_m)`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`, or [`SpectralError::Fft`] on internal FFT error.
    pub fn fht_into(&self, input: &[f64], output: &mut [f64]) -> Result<(), SpectralError> {
        let mut mem = MemBuffer::new(self.scratch_req());
        self.fht_into_with_stack(input, output, MemStack::new(&mut mem))
    }

    /// Allocating forward biased FFTLog transform.
    ///
    /// # Errors
    ///
    /// See [`Self::fht_into`].
    pub fn fht(&self, input: &[f64]) -> Result<Vec<f64>, SpectralError> {
        if input.len() != self.len {
            return Err(SpectralError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        let mut out = vec![0.0_f64; self.len];
        self.fht_into(input, &mut out)?;
        Ok(out)
    }

    /// Zero-allocation exact discrete inverse FFTLog transform into `output` using `MemStack`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`, or [`SpectralError::Fft`] on insufficient scratch or
    /// internal FFT error.
    pub fn ifht_into_with_stack(
        &self,
        input: &[f64],
        output: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        if input.len() != self.len {
            return Err(SpectralError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        if output.len() != self.len {
            return Err(SpectralError::LengthMismatch {
                expected: self.len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let (mut spec, rest) =
            stack.make_with(self.rfft.spectrum_len(), |_| Complex64::new(0.0, 0.0));

        self.rfft.forward_with_stack(input, &mut spec, rest)?;

        for (s, &inv_w) in spec.iter_mut().zip(self.kernel_inv.iter()) {
            *s = (*s * inv_w).conj();
        }

        self.rfft
            .inverse_normalized_with_stack(&spec, output, rest)?;
        Ok(())
    }

    /// Zero-allocation exact discrete inverse FFTLog transform reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// See [`Self::ifht_into_with_stack`].
    pub fn ifht_into_with(
        &self,
        input: &[f64],
        output: &mut [f64],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.ifht_into_with_stack(input, output, stack)
    }

    /// Exact discrete inverse FFTLog transform into `output` (`ifht(fht(g)) == g` to `< 1e-13`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`, or [`SpectralError::Fft`] on internal FFT error.
    pub fn ifht_into(&self, input: &[f64], output: &mut [f64]) -> Result<(), SpectralError> {
        let mut mem = MemBuffer::new(self.scratch_req());
        self.ifht_into_with_stack(input, output, MemStack::new(&mut mem))
    }

    /// Allocating discrete inverse FFTLog transform.
    ///
    /// # Errors
    ///
    /// See [`Self::ifht_into`].
    pub fn ifht(&self, input: &[f64]) -> Result<Vec<f64>, SpectralError> {
        if input.len() != self.len {
            return Err(SpectralError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        let mut out = vec![0.0_f64; self.len];
        self.ifht_into(input, &mut out)?;
        Ok(out)
    }

    /// Evaluate the physical Hankel transform `F(k) = ∫_0^∞ f(r) J_μ(k r) r dr` directly for
    /// samples `f_r` taken at [`Self::r_grid`] for `r_center`, returning `(k_grid, f_k)`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `r_center` is non-finite or `<= 0`,
    /// [`SpectralError::LengthMismatch`] if `f_r.len() != self.len()`, or [`SpectralError::Fft`]
    /// on internal FFT error.
    pub fn fht_physical(
        &self,
        f_r: &[f64],
        r_center: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), SpectralError> {
        if !r_center.is_finite() || r_center <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "FHT r_center must be finite and positive".into(),
            });
        }

        if f_r.len() != self.len {
            return Err(SpectralError::LengthMismatch {
                expected: self.len,
                actual: f_r.len(),
            });
        }

        let r = self.r_grid(r_center);
        let k = self.k_grid(r_center);

        let g: Vec<f64> = f_r
            .iter()
            .zip(r.iter())
            .map(|(&fv, &rv)| fv * Elementary::powf(rv, 1.0 - self.bias))
            .collect();

        let h = self.fht(&g)?;

        let f_k: Vec<f64> = h
            .iter()
            .zip(k.iter())
            .map(|(&hv, &kv)| hv * Elementary::powf(kv, -(1.0 + self.bias)))
            .collect();

        Ok((k, f_k))
    }
}

// ============================================================================
// High-Accuracy Bessel J_nu(x) and Ogata (2005) Hankel Quadrature
// ============================================================================

/// Evaluate real `Γ(x)` for `x > 0` via Lanczos approximation (`< 2e-15` rel error).
fn real_gamma(x: f64) -> f64 {
    Elementary::exp(complex_ln_gamma(Complex64::new(x, 0.0)).re)
}

/// Evaluate real `J_nu(x)` for `nu >= 0`, `x >= 0` to `< 1e-14` accuracy using:
/// - ~106-bit `DoubleDouble` power series for small and moderate `x` (eliminating catastrophic
///   cancellation completely up to `x <= 40`), and
/// - Hankel asymptotic expansion for large `x`.
pub(crate) fn bessel_j_real(nu: f64, x: f64) -> f64 {
    if x == 0.0 {
        return if nu == 0.0 { 1.0 } else { 0.0 };
    }

    // Asymptotic regime: Hankel expansion accurate to < 1e-15 when x > max(32, 1.5*nu^2 + 24).
    let asymp_thresh = (1.5 * nu * nu + 24.0).max(32.0);
    if x > asymp_thresh {
        let mu4 = 4.0 * nu * nu;
        let inv_8x = 1.0 / (8.0 * x);
        let inv_8x2 = inv_8x * inv_8x;

        let mut p = 1.0_f64;
        let mut q = (mu4 - 1.0) * inv_8x;

        let mut p_term = 1.0_f64;
        let mut q_term = q;

        for k in 1..=14 {
            let k2 = (2 * k) as f64;
            let num_p = (mu4 - (2.0 * k2 - 3.0) * (2.0 * k2 - 3.0))
                * (mu4 - (2.0 * k2 - 1.0) * (2.0 * k2 - 1.0));
            let den_p = (k2 - 1.0) * k2;
            p_term = -p_term * num_p * inv_8x2 / den_p;
            p += p_term;

            let num_q = (mu4 - (2.0 * k2 - 1.0) * (2.0 * k2 - 1.0))
                * (mu4 - (2.0 * k2 + 1.0) * (2.0 * k2 + 1.0));
            let den_q = k2 * (k2 + 1.0);
            q_term = -q_term * num_q * inv_8x2 / den_q;
            q += q_term;

            if p_term.abs() < 1e-17 * p.abs() && q_term.abs() < 1e-17 * q.abs().max(1e-30) {
                break;
            }
        }

        let chi = x - (0.5 * nu + 0.25) * PI;
        let (s, c) = Elementary::sin_cos(chi);
        return Elementary::sqrt(2.0 / (PI * x)) * (p * c - q * s);
    }

    // Small/moderate `x`: ~106-bit DoubleDouble power series absorbs up to ~50 bits of
    // alternating-sign cancellation while retaining full 53-bit `f64` accuracy.
    let half_x = DoubleDouble::from(x).halved();
    let neg_x2_4 = -(half_x * half_x);
    let nu_dd = DoubleDouble::from(nu);

    let mut term = DoubleDouble::ONE;
    let mut sum = DoubleDouble::ONE;

    for m in 1..=160 {
        let mf = DoubleDouble::from(m as f64);
        term = term * neg_x2_4 / (mf * (nu_dd + mf));
        sum += term;

        if term.abs().rounded() <= 1e-31 * sum.abs().rounded().max(1e-300) {
            break;
        }
    }

    let prefactor = Elementary::powf(0.5 * x, nu) / real_gamma(nu + 1.0);
    prefactor * sum.rounded()
}

/// Compute the `n`-th positive zero `j_{nu, n}` (`n >= 1`) of `J_nu(x)` via McMahon asymptotic
/// seed followed by Newton–Raphson refinement using `J_nu'(x) = (nu / x) J_nu(x) - J_{nu+1}(x)`.
fn bessel_j_zero(nu: f64, n: usize) -> f64 {
    // McMahon asymptotic initial guess (accurate even for n = 1 when refined with Newton).
    let beta = ((n as f64) + 0.5 * nu - 0.25) * PI;
    let mu4 = 4.0 * nu * nu;
    let inv_8b = 1.0 / (8.0 * beta);
    let mut x = beta
        - (mu4 - 1.0) * inv_8b
        - 4.0 * (mu4 - 1.0) * (7.0 * mu4 - 31.0) * (inv_8b * inv_8b * inv_8b) / 3.0;

    if x < 0.5 {
        x = (nu + 1.855_757 * Elementary::cbrt(nu.max(1.0))).max(2.0);
    }

    for _ in 0..24 {
        let jv = bessel_j_real(nu, x);
        let jvp1 = bessel_j_real(nu + 1.0, x);
        let dj = (nu / x) * jv - jvp1;

        if dj == 0.0 {
            break;
        }

        let step = jv / dj;
        x -= step;

        if step.abs() <= 1e-15 * x.abs().max(1.0) {
            break;
        }
    }

    x
}

/// Reusable Ogata (2005) double-exponential Hankel quadrature plan for arbitrary real order `ν >= 0`.
///
/// Precomputes `num_nodes` exact zeros `j_{ν,n}` of `J_ν` and Wronskian weights
/// `w_{ν,n} = 2 / (π j_{ν,n} [J_{ν+1}(j_{ν,n})]^2)` so repeated Hankel evaluations
/// `F(k) = ∫_0^∞ f(r) J_ν(k r) r dr` require only `O(num_nodes)` evaluations of `f`.
///
/// Achieves exponential `O(exp(-c / h))` convergence whenever `r f(r) J_ν(k r)` is an odd analytic
/// function of `r` (the standard radial parity `f(-r) = (-1)^ν f(r)` for integer order `ν`).
///
/// ```rust
/// use furrier_spectral::OgataHankelPlan;
///
/// let plan = OgataHankelPlan::new(0.0, 0.01, 300).unwrap();
/// // Algebraic pair: f(r) = (r^2 + b^2)^{-3/2} <-> F(k) = exp(-b * k) / b
/// let (b, k) = (1.5_f64, 2.0_f64);
/// let got = plan.transform_at(k, |r| (r * r + b * b).powf(-1.5)).unwrap();
/// let expected = (-b * k).exp() / b;
/// assert!((got - expected).abs() < 1e-12);
/// ```
#[derive(Clone, Debug)]
pub struct OgataHankelPlan {
    nu: f64,
    step_h: f64,
    nodes_x: Vec<f64>,
    weights: Vec<f64>,
}

impl OgataHankelPlan {
    /// Construct an Ogata double-exponential Hankel quadrature plan for Bessel order `nu >= 0`,
    /// step size `step_h > 0` (typically `0.03..0.08`), and `num_nodes >= 1` quadrature nodes.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `nu < 0`, `step_h <= 0`, `num_nodes == 0`,
    /// or parameters are non-finite.
    pub fn new(nu: f64, step_h: f64, num_nodes: usize) -> Result<Self, SpectralError> {
        if !nu.is_finite() || nu < 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "Ogata Hankel order nu must be finite and >= 0".into(),
            });
        }

        if !step_h.is_finite() || step_h <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "Ogata Hankel step_h must be finite and positive".into(),
            });
        }

        if num_nodes == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "Ogata Hankel num_nodes must be at least 1".into(),
            });
        }

        let mut nodes_x = Vec::with_capacity(num_nodes);
        let mut weights = Vec::with_capacity(num_nodes);

        for n in 1..=num_nodes {
            let j_vn = bessel_j_zero(nu, n);
            let xi_n = j_vn / PI;
            let t = step_h * xi_n;

            let sinh_t = Elementary::sinh(t);
            let arg = FRAC_PI_2 * sinh_t;
            let (psi, dpsi) = if arg > 20.0 {
                (t, 1.0)
            } else {
                let th = Elementary::tanh(arg);
                let ch_arg = Elementary::cosh(arg);
                let sech2 = 1.0 / (ch_arg * ch_arg);
                let dpsi = th + t * FRAC_PI_2 * Elementary::cosh(t) * sech2;
                (t * th, dpsi)
            };

            let x_n = (PI / step_h) * psi;
            let j_next = bessel_j_real(nu + 1.0, j_vn);
            let w_vn = 2.0 / (PI * j_vn * j_next * j_next);
            let j_at_x = bessel_j_real(nu, x_n);

            nodes_x.push(x_n);
            weights.push(PI * w_vn * j_at_x * dpsi);
        }

        Ok(Self {
            nu,
            step_h,
            nodes_x,
            weights,
        })
    }

    /// Bessel order `ν`.
    #[must_use]
    #[inline]
    pub const fn nu(&self) -> f64 {
        self.nu
    }

    /// Double-exponential step size `h`.
    #[must_use]
    #[inline]
    pub const fn step_h(&self) -> f64 {
        self.step_h
    }

    /// Number of quadrature nodes.
    #[must_use]
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nodes_x.len()
    }

    /// Evaluate the Hankel transform `F(k) = ∫_0^∞ f(r) J_ν(k r) r dr` at a single positive
    /// wavenumber `k > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `k` is non-finite or `<= 0`.
    pub fn transform_at<F>(&self, k: f64, mut f: F) -> Result<f64, SpectralError>
    where
        F: FnMut(f64) -> f64,
    {
        if !k.is_finite() || k <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "Ogata Hankel wavenumber k must be finite and positive".into(),
            });
        }

        let inv_k = 1.0 / k;
        let mut sum = 0.0_f64;

        for (&x_n, &w_n) in self.nodes_x.iter().zip(self.weights.iter()) {
            let r = x_n * inv_k;
            sum += w_n * x_n * f(r);
        }

        Ok(sum * inv_k * inv_k)
    }

    /// Evaluate the Hankel transform `F(k)` across every wavenumber `k > 0` in `ks`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if any `k` in `ks` is non-finite or `<= 0`.
    pub fn transform_grid<F>(&self, ks: &[f64], mut f: F) -> Result<Vec<f64>, SpectralError>
    where
        F: FnMut(f64) -> f64,
    {
        let mut out = Vec::with_capacity(ks.len());

        for &k in ks {
            out.push(self.transform_at(k, &mut f)?);
        }

        Ok(out)
    }
}

/// Convenience one-shot Ogata (2005) Hankel transform `F(k) = ∫_0^∞ f(r) J_ν(k r) r dr`
/// evaluated across `ks` with order `nu >= 0`, step size `step_h`, and `num_nodes` nodes.
///
/// # Errors
///
/// See [`OgataHankelPlan::new`] and [`OgataHankelPlan::transform_grid`].
pub fn hankel_ogata<F>(
    ks: &[f64],
    nu: f64,
    step_h: f64,
    num_nodes: usize,
    f: F,
) -> Result<Vec<f64>, SpectralError>
where
    F: FnMut(f64) -> f64,
{
    let plan = OgataHankelPlan::new(nu, step_h, num_nodes)?;
    plan.transform_grid(ks, f)
}
