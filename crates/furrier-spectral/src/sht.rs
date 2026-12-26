//! Fast Spherical Harmonic Transform (`SHT`) on the 2-sphere `S^2` (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`).
//!
//! Uses separable azimuthal real FFTs (`RfftPlan`) combined with north–south parity-exploiting
//! orthonormal associated Legendre transforms with Holmes–Featherstone (2002) dynamic exponent
//! scaling to prevent polar underflow at high harmonic degree.
//!
//! # Normalization & Indexing Convention
//!
//! Spherical harmonics follow the standard orthonormal Condon–Shortley convention:
//!
//! ```text
//! Y_l^m(theta, phi) = P_bar_l^m(cos theta) * exp(i * m * phi)
//! ```
//!
//! satisfying `∫_0^{2π} ∫_0^π Y_l^m(θ, φ) conj(Y_{l'}^{m'}(θ, φ)) sin θ dθ dφ = δ_{l,l'} δ_{m,m'}`.
//!
//! For real scalar fields `f(θ, φ) ∈ R`, negative orders satisfy `a_{l,-m} = (-1)^m conj(a_{l,m})`,
//! so only non-negative orders `0 <= m <= l <= lmax` are stored in `m`-major triangular order
//! (use [`ShtPlan::coeff_index`] to index `(l, m)`).

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{PI, TAU};

use broomstick_complex::Complex64;
use broomstick_core::Elementary;
use dyn_stack::{MemBuffer, MemStack, StackReq};
use furrier_core::{FftError, FftWorkspace, RfftPlan, next_fast_len};

use crate::{SpectralError, check_stack};

/// Holmes–Featherstone rescaling factor `2^256` to prevent polar underflow in `P_m^m(x)`.
const SCALE_UP: f64 = 1.157_920_892_373_162e77;
/// Inverse Holmes–Featherstone rescaling factor `2^-256`.
const SCALE_DOWN: f64 = 8.636_168_555_094_445e-78;

/// Colatitude quadrature grid family for [`ShtPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ShtGrid {
    /// Gauss–Legendre colatitude grid with `n_theta = lmax + 1` nodes on `(0, π)`.
    ///
    /// Integrates all polynomials in `cos θ` up to degree `2 * lmax + 1` exactly, giving exact
    /// round-trip analysis/synthesis with the minimum number of latitude rings.
    GaussLegendre,

    /// Equiangular Clenshaw–Curtis grid with `n_theta = max(2 * lmax + 1, 3)` rings evenly spaced
    /// on `[0, π]` (`θ_j = π * j / (n_theta - 1)`), exact for all degrees `<= 2 * lmax + 1`.
    Equiangular,
}

/// Compute `n` Gauss–Legendre nodes `x_j = cos(theta_j)` (descending from north pole `+1` to
/// south pole `-1`) and exact quadrature weights `w_j` on `[-1, 1]`.
fn gauss_legendre_nodes_weights(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0_f64; n];
    let mut w = vec![0.0_f64; n];

    if n == 1 {
        x[0] = 0.0;
        w[0] = 2.0;
        return (x, w);
    }

    let nf = n as f64;
    let half = n.div_ceil(2);

    for i in 0..half {
        // Exact center node for odd `n`.
        if n % 2 == 1 && i == half - 1 {
            let mut p_prev = 1.0_f64;
            let mut p_curr = 0.0_f64;
            for k in 2..=n {
                let kf = k as f64;
                let p_next = -((kf - 1.0) / kf) * p_prev;
                p_prev = p_curr;
                p_curr = p_next;
            }
            let dp = nf * p_prev;
            x[i] = 0.0;
            w[i] = 2.0 / (dp * dp);
            continue;
        }

        // Tricomi asymptotic initial root estimate on `(0, 1)`.
        let mut t = Elementary::cos(PI * ((i as f64) + 0.75) / (nf + 0.5));
        let mut dp = 0.0_f64;

        for _ in 0..24 {
            let mut p_prev = 1.0_f64;
            let mut p_curr = t;

            for k in 2..=n {
                let kf = k as f64;
                let p_next = ((2.0 * kf - 1.0) * t * p_curr - (kf - 1.0) * p_prev) / kf;
                p_prev = p_curr;
                p_curr = p_next;
            }

            dp = nf * (t * p_curr - p_prev) / (t * t - 1.0);
            let step = p_curr / dp;
            t -= step;

            if step.abs() <= 1e-15 {
                break;
            }
        }

        let weight = 2.0 / ((1.0 - t * t) * dp * dp);
        x[i] = t;
        x[n - 1 - i] = -t;
        w[i] = weight;
        w[n - 1 - i] = weight;
    }

    (x, w)
}

/// Compute `n_theta = M + 1` (`M >= 2` even) Clenshaw–Curtis nodes `x_j = cos(π * j / M)` and
/// exact positive quadrature weights `w_j` on `[-1, 1]`.
fn clenshaw_curtis_nodes_weights(m_even: usize) -> (Vec<f64>, Vec<f64>) {
    let n = m_even + 1;
    let half_m = m_even / 2;
    let mf = m_even as f64;

    let mut x = vec![0.0_f64; n];
    let mut w = vec![0.0_f64; n];

    for j in 0..=half_m {
        let theta = PI * (j as f64) / mf;
        let xj = if j == 0 {
            1.0
        } else if j == half_m {
            0.0
        } else {
            Elementary::cos(theta)
        };

        let mut sum = 0.0_f64;
        for k in 1..=half_m {
            let bk = if k == half_m { 1.0 } else { 2.0 };
            let denom = (4 * k * k - 1) as f64;
            let angle = TAU * ((j * k) as f64) / mf;
            sum += (bk / denom) * Elementary::cos(angle);
        }

        let cj = if j == 0 { 1.0 } else { 2.0 };
        let wj = (cj / mf) * (1.0 - sum);

        x[j] = xj;
        x[m_even - j] = -xj;
        w[j] = wj;
        w[m_even - j] = wj;
    }

    (x, w)
}

#[inline]
fn unscale_hf(val: f64, scale: i32) -> f64 {
    let mut v = val;
    for _ in 0..scale {
        v *= SCALE_DOWN;
    }
    v
}

/// Evaluate `P_bar_l^m(x)` for `l = m..=lmax` starting from an already-computed diagonal seed
/// `(p_mm, exp_scale)` and precomputed `p1_factor = sqrt(2*m + 3)`, performing zero `sqrt`s.
fn eval_orthonormal_plm_from_seed(
    x: f64,
    p_mm: f64,
    exp_scale: i32,
    p1_factor: f64,
    a_lm: &[f64],
    b_lm: &[f64],
    out: &mut [f64],
) {
    let len = out.len();
    out[0] = unscale_hf(p_mm, exp_scale);
    if len == 1 {
        return;
    }

    let mut p_prev = p_mm;
    let mut p_curr = p1_factor * x * p_mm;
    let mut cur_scale = exp_scale;

    if cur_scale > 0 && p_curr.abs() > SCALE_UP * 0.25 {
        p_prev *= SCALE_DOWN;
        p_curr *= SCALE_DOWN;
        cur_scale -= 1;
    }

    out[1] = unscale_hf(p_curr, cur_scale);

    for idx in 2..len {
        let p_next = a_lm[idx] * x * p_curr - b_lm[idx] * p_prev;
        p_prev = p_curr;
        p_curr = p_next;

        if cur_scale > 0 && p_curr.abs() > SCALE_UP * 0.25 {
            p_prev *= SCALE_DOWN;
            p_curr *= SCALE_DOWN;
            cur_scale -= 1;
        }

        out[idx] = unscale_hf(p_curr, cur_scale);
    }
}

/// Evaluate the orthonormal associated Legendre sequence `P_bar_l^m(x)` for `l = m..=lmax` at a
/// single latitude `(x = cos theta, sin_theta = sin theta >= 0)` using Holmes–Featherstone scaling.
fn eval_orthonormal_plm_row(
    lmax: usize,
    m: usize,
    x: f64,
    sin_theta: f64,
    a_lm: &[f64],
    b_lm: &[f64],
    out: &mut [f64],
) {
    let len = lmax - m + 1;
    debug_assert_eq!(out.len(), len);

    let mut p_mm = 1.0 / Elementary::sqrt(4.0 * PI);
    let mut exp_scale = 0_i32;

    if m > 0 {
        if sin_theta == 0.0 {
            out.fill(0.0);
            return;
        }

        for k in 1..=m {
            let kf = k as f64;
            let factor = -Elementary::sqrt((2.0 * kf + 1.0) / (2.0 * kf)) * sin_theta;
            p_mm *= factor;

            if p_mm.abs() < SCALE_DOWN && p_mm != 0.0 {
                p_mm *= SCALE_UP;
                exp_scale += 1;
            }
        }
    }

    let p1_factor = Elementary::sqrt((2 * m + 3) as f64);
    eval_orthonormal_plm_from_seed(x, p_mm, exp_scale, p1_factor, a_lm, b_lm, out);
}

/// Evaluate a single orthonormal complex spherical harmonic `Y_l^m(theta, phi)` (`0 <= m <= l`).
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `m > l` or `theta`/`phi` is non-finite.
pub fn spherical_harmonic(
    l: usize,
    m: usize,
    theta: f64,
    phi: f64,
) -> Result<Complex64, SpectralError> {
    if m > l {
        return Err(SpectralError::InvalidParameter {
            message: "spherical harmonic order m must satisfy m <= l".into(),
        });
    }

    if !theta.is_finite() || !phi.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "spherical harmonic angles must be finite".into(),
        });
    }

    let (sin_t, cos_t) = Elementary::sin_cos(theta);
    let len = l - m + 1;
    let mut a = vec![0.0_f64; len];
    let mut b = vec![0.0_f64; len];

    for idx in 2..len {
        let ell = (m + idx) as f64;
        let mf = m as f64;
        let denom = (ell - mf) * (ell + mf);
        a[idx] = Elementary::sqrt((2.0 * ell - 1.0) * (2.0 * ell + 1.0) / denom);
        b[idx] = Elementary::sqrt(
            (2.0 * ell + 1.0) * (ell - mf - 1.0) * (ell + mf - 1.0) / ((2.0 * ell - 3.0) * denom),
        );
    }

    let mut plm = vec![0.0_f64; len];
    eval_orthonormal_plm_row(l, m, cos_t, sin_t.abs(), &a, &b, &mut plm);

    let (s_phi, c_phi) = Elementary::sin_cos((m as f64) * phi);
    let p = plm[len - 1];

    Ok(Complex64::new(p * c_phi, p * s_phi))
}

/// Reusable real-field Fast Spherical Harmonic Transform plan on the 2-sphere `S^2`.
///
/// Supports both [`ShtGrid::GaussLegendre`] and [`ShtGrid::Equiangular`] (Clenshaw–Curtis)
/// grids with exact round-trip analysis and synthesis for all bandlimited fields of degree `<= lmax`.
///
/// ```rust
/// use furrier_core::Complex64;
/// use furrier_spectral::{ShtGrid, ShtPlan};
///
/// let plan = ShtPlan::new(8, ShtGrid::GaussLegendre).unwrap();
/// let mut alm = vec![Complex64::new(0.0, 0.0); plan.num_coeffs()];
/// alm[plan.coeff_index(3, 2).unwrap()] = Complex64::new(1.25, -0.5);
///
/// let grid = plan.synthesize_real(&alm).unwrap();
/// let back = plan.analyze_real(&grid).unwrap();
/// let idx = plan.coeff_index(3, 2).unwrap();
/// assert!((back[idx].re - 1.25).abs() < 1e-12);
/// assert!((back[idx].im + 0.5).abs() < 1e-12);
/// ```
#[derive(Clone, Debug)]
pub struct ShtPlan {
    lmax: usize,
    grid: ShtGrid,
    n_theta: usize,
    n_phi: usize,
    cos_thetas: Vec<f64>,
    sin_thetas: Vec<f64>,
    thetas: Vec<f64>,
    phis: Vec<f64>,
    weights: Vec<f64>,
    m_offsets: Vec<usize>,
    a_lm: Vec<f64>,
    b_lm: Vec<f64>,
    p00: f64,
    /// Precomputed diagonal recurrence multipliers `diag_factors[m] = -sqrt((2m+1)/(2m))` (`m >= 1`).
    diag_factors: Vec<f64>,
    /// Precomputed first off-diagonal multipliers `p1_factors[m] = sqrt(2m + 3)`.
    p1_factors: Vec<f64>,
    rfft: RfftPlan<f64>,
}

impl ShtPlan {
    /// Construct an SHT plan with bandlimit `lmax` on `grid`, choosing a Nyquist-safe even
    /// 7-smooth azimuthal ring size `n_phi = 2 * next_fast_len(lmax + 1) >= 2 * lmax + 2`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::Fft`] if internal FFT planning or size calculations fail.
    pub fn new(lmax: usize, grid: ShtGrid) -> Result<Self, SpectralError> {
        let half = lmax
            .checked_add(1)
            .map(next_fast_len)
            .ok_or(FftError::SizeOverflow)?;
        let n_phi = half.checked_mul(2).ok_or(FftError::SizeOverflow)?;

        Self::with_n_phi(lmax, n_phi, grid)
    }

    /// Construct an SHT plan with explicit azimuthal sample count `n_phi >= 2 * lmax + 1`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `n_phi < 2 * lmax + 1` (or `n_phi < 2`
    /// when `lmax == 0`), or [`SpectralError::Fft`] on internal size overflow or FFT plan error.
    pub fn with_n_phi(lmax: usize, n_phi: usize, grid: ShtGrid) -> Result<Self, SpectralError> {
        let min_phi = lmax
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or(furrier_core::FftError::SizeOverflow)?
            .max(2);

        if n_phi < min_phi {
            return Err(SpectralError::InvalidParameter {
                message: "SHT n_phi must be at least max(2 * lmax + 1, 2)".into(),
            });
        }

        let (cos_thetas, weights) = match grid {
            ShtGrid::GaussLegendre => gauss_legendre_nodes_weights(lmax + 1),
            ShtGrid::Equiangular => {
                let m_even = (2 * lmax).max(2);
                clenshaw_curtis_nodes_weights(m_even)
            }
        };

        let n_theta = cos_thetas.len();
        n_theta
            .checked_mul(n_phi)
            .ok_or(furrier_core::FftError::SizeOverflow)?;

        let mut sin_thetas = Vec::with_capacity(n_theta);
        let mut thetas = Vec::with_capacity(n_theta);

        for &ct in &cos_thetas {
            let clamped = ct.clamp(-1.0, 1.0);
            sin_thetas.push(Elementary::sqrt((1.0 - clamped * clamped).max(0.0)));
            thetas.push(Elementary::acos(clamped));
        }

        let phis: Vec<f64> = (0..n_phi)
            .map(|k| TAU * (k as f64) / (n_phi as f64))
            .collect();

        // Precompute m-major offsets and 3-term associated Legendre recurrence coefficients.
        let mut m_offsets = Vec::with_capacity(lmax + 2);
        let mut total_coeffs = 0usize;

        for m in 0..=lmax {
            m_offsets.push(total_coeffs);
            total_coeffs = total_coeffs
                .checked_add(lmax - m + 1)
                .ok_or(furrier_core::FftError::SizeOverflow)?;
        }
        m_offsets.push(total_coeffs);

        let mut a_lm = vec![0.0_f64; total_coeffs];
        let mut b_lm = vec![0.0_f64; total_coeffs];

        for (m, &base) in m_offsets.iter().enumerate().take(lmax + 1) {
            let mf = m as f64;

            for idx in 2..=(lmax - m) {
                let ell = (m + idx) as f64;
                let denom = (ell - mf) * (ell + mf);
                a_lm[base + idx] = Elementary::sqrt((2.0 * ell - 1.0) * (2.0 * ell + 1.0) / denom);
                b_lm[base + idx] = Elementary::sqrt(
                    (2.0 * ell + 1.0) * (ell - mf - 1.0) * (ell + mf - 1.0)
                        / ((2.0 * ell - 3.0) * denom),
                );
            }
        }

        let p00 = 1.0 / Elementary::sqrt(4.0 * PI);
        let mut diag_factors = Vec::with_capacity(lmax + 1);
        let mut p1_factors = Vec::with_capacity(lmax + 1);
        diag_factors.push(1.0);
        p1_factors.push(Elementary::sqrt(3.0));

        for m in 1..=lmax {
            let mf = m as f64;
            diag_factors.push(-Elementary::sqrt((2.0 * mf + 1.0) / (2.0 * mf)));
            p1_factors.push(Elementary::sqrt((2 * m + 3) as f64));
        }

        let rfft = RfftPlan::<f64>::new(n_phi)?;

        Ok(Self {
            lmax,
            grid,
            n_theta,
            n_phi,
            cos_thetas,
            sin_thetas,
            thetas,
            phis,
            weights,
            m_offsets,
            a_lm,
            b_lm,
            p00,
            diag_factors,
            p1_factors,
            rfft,
        })
    }

    /// Bandlimit `lmax` (`0 <= m <= l <= lmax`).
    #[must_use]
    #[inline]
    pub const fn lmax(&self) -> usize {
        self.lmax
    }

    /// Colatitude quadrature grid family.
    #[must_use]
    #[inline]
    pub const fn grid(&self) -> ShtGrid {
        self.grid
    }

    /// Number of colatitude rings `N_theta`.
    #[must_use]
    #[inline]
    pub const fn n_theta(&self) -> usize {
        self.n_theta
    }

    /// Number of azimuthal samples `N_phi` per ring.
    #[must_use]
    #[inline]
    pub const fn n_phi(&self) -> usize {
        self.n_phi
    }

    /// Total number of spatial grid samples `n_theta * n_phi` (row-major `[theta, phi]`).
    #[must_use]
    #[inline]
    pub const fn grid_len(&self) -> usize {
        self.n_theta * self.n_phi
    }

    /// Total number of packed `m >= 0` complex spherical harmonic coefficients
    /// `(lmax + 1) * (lmax + 2) / 2`.
    #[must_use]
    #[inline]
    pub fn num_coeffs(&self) -> usize {
        *self.m_offsets.last().expect("m_offsets non-empty")
    }

    /// Colatitudes `theta_j ∈ [0, π]` in radians, ordered north-to-south.
    #[must_use]
    #[inline]
    pub fn thetas(&self) -> &[f64] {
        &self.thetas
    }

    /// Azimuths `phi_k = 2π * k / n_phi ∈ [0, 2π)` in radians.
    #[must_use]
    #[inline]
    pub fn phis(&self) -> &[f64] {
        &self.phis
    }

    /// Exact colatitude quadrature weights `w_j` for `∫_{-1}^{1} g(cos θ) d(cos θ)`.
    #[must_use]
    #[inline]
    pub fn quad_weights(&self) -> &[f64] {
        &self.weights
    }

    /// Packed slice index for harmonic mode `(l, m)` (`0 <= m <= l <= lmax`), or `None` if out of
    /// range.
    #[must_use]
    #[inline]
    pub fn coeff_index(&self, l: usize, m: usize) -> Option<usize> {
        if l > self.lmax || m > l {
            return None;
        }

        Some(self.m_offsets[m] + (l - m))
    }

    /// Minimum `dyn-stack` scratch requirement for [`Self::analyze_real_into_with_stack`] and
    /// [`Self::synthesize_real_into_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        let spec_len = self.rfft.spectrum_len();
        let ring_req = StackReq::new::<Complex64>(self.n_theta * spec_len);
        let plm_req = StackReq::new::<f64>(self.lmax + 1);
        let fft_req = self
            .rfft
            .forward_scratch_req()
            .or(self.rfft.inverse_scratch_req());

        StackReq::all_of(&[ring_req, plm_req.or(fft_req)])
    }

    /// Zero-allocation forward Spherical Harmonic Transform (`spatial grid -> a_{l,m}`) using
    /// caller-provided `MemStack`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `grid.len() != self.grid_len()` or
    /// `coeffs_out.len() != self.num_coeffs()`, or [`SpectralError::Fft`] on insufficient
    /// scratch or internal FFT error.
    pub fn analyze_real_into_with_stack(
        &self,
        grid: &[f64],
        coeffs_out: &mut [Complex64],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        if grid.len() != self.grid_len() {
            return Err(SpectralError::LengthMismatch {
                expected: self.grid_len(),
                actual: grid.len(),
            });
        }

        if coeffs_out.len() != self.num_coeffs() {
            return Err(SpectralError::LengthMismatch {
                expected: self.num_coeffs(),
                actual: coeffs_out.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        coeffs_out.fill(Complex64::new(0.0, 0.0));

        // 1. Azimuthal RFFT on every latitude ring.
        let spec_len = self.rfft.spectrum_len();
        let (mut ring_specs, rest) =
            stack.make_with(self.n_theta * spec_len, |_| Complex64::new(0.0, 0.0));

        for j in 0..self.n_theta {
            let row = &grid[j * self.n_phi..(j + 1) * self.n_phi];
            let dst = &mut ring_specs[j * spec_len..(j + 1) * spec_len];
            self.rfft.forward_with_stack(row, dst, rest)?;
        }

        // 2. Parity-reduced associated Legendre quadrature over northern hemisphere rings,
        // stepping diagonal seeds `P_m^m` incrementally in `O(1)` per `(j, m)` with zero `sqrt`s.
        let dphi = TAU / (self.n_phi as f64);
        let n_north = self.n_theta.div_ceil(2);
        let (mut plm, _) = rest.make_with(self.lmax + 1, |_| 0.0_f64);

        for j in 0..n_north {
            let j_south = self.n_theta - 1 - j;
            let is_equator = j == j_south;
            let scale = dphi * self.weights[j];
            let x = self.cos_thetas[j];
            let st = self.sin_thetas[j];

            let mut p_mm = self.p00;
            let mut exp_scale = 0_i32;

            for m in 0..=self.lmax {
                if m > 0 {
                    if st == 0.0 {
                        break;
                    }

                    p_mm *= self.diag_factors[m] * st;
                    if p_mm.abs() < SCALE_DOWN && p_mm != 0.0 {
                        p_mm *= SCALE_UP;
                        exp_scale += 1;
                    }
                }

                let len = self.lmax - m + 1;
                let base = self.m_offsets[m];

                eval_orthonormal_plm_from_seed(
                    x,
                    p_mm,
                    exp_scale,
                    self.p1_factors[m],
                    &self.a_lm[base..base + len],
                    &self.b_lm[base..base + len],
                    &mut plm[..len],
                );

                let fnorth = ring_specs[j * spec_len + m];
                let dst_slice = &mut coeffs_out[base..base + len];

                if is_equator {
                    for (idx, dst) in dst_slice.iter_mut().enumerate() {
                        let c = scale * plm[idx];
                        dst.re += c * fnorth.re;
                        dst.im += c * fnorth.im;
                    }
                } else {
                    let fsouth = ring_specs[j_south * spec_len + m];
                    let f_even = Complex64::new(fnorth.re + fsouth.re, fnorth.im + fsouth.im);
                    let f_odd = Complex64::new(fnorth.re - fsouth.re, fnorth.im - fsouth.im);

                    for (idx, dst) in dst_slice.iter_mut().enumerate() {
                        let c = scale * plm[idx];
                        let f_term = if idx.is_multiple_of(2) { f_even } else { f_odd };
                        dst.re += c * f_term.re;
                        dst.im += c * f_term.im;
                    }
                }
            }
        }

        // Enforce exact real symmetry on zonal modes `m = 0`.
        for z in &mut coeffs_out[..=self.lmax] {
            z.im = 0.0;
        }

        Ok(())
    }

    /// Zero-allocation forward Spherical Harmonic Transform reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// See [`Self::analyze_real_into_with_stack`].
    pub fn analyze_real_into_with(
        &self,
        grid: &[f64],
        coeffs_out: &mut [Complex64],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.analyze_real_into_with_stack(grid, coeffs_out, stack)
    }

    /// Forward Spherical Harmonic Transform (`spatial grid -> a_{l,m}` for `0 <= m <= l <= lmax`).
    ///
    /// `grid` is row-major `[n_theta, n_phi]` (`grid[j * n_phi + k] = f(theta_j, phi_k)`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `grid.len() != self.grid_len()` or
    /// `coeffs_out.len() != self.num_coeffs()`, or [`SpectralError::Fft`] on internal FFT error.
    pub fn analyze_real_into(
        &self,
        grid: &[f64],
        coeffs_out: &mut [Complex64],
    ) -> Result<(), SpectralError> {
        let mut mem = MemBuffer::new(self.scratch_req());
        self.analyze_real_into_with_stack(grid, coeffs_out, MemStack::new(&mut mem))
    }

    /// Allocating forward Spherical Harmonic Transform (`spatial grid -> a_{l,m}`).
    ///
    /// # Errors
    ///
    /// See [`Self::analyze_real_into`].
    pub fn analyze_real(&self, grid: &[f64]) -> Result<Vec<Complex64>, SpectralError> {
        if grid.len() != self.grid_len() {
            return Err(SpectralError::LengthMismatch {
                expected: self.grid_len(),
                actual: grid.len(),
            });
        }

        let mut out = vec![Complex64::new(0.0, 0.0); self.num_coeffs()];
        self.analyze_real_into(grid, &mut out)?;
        Ok(out)
    }

    /// Zero-allocation inverse Spherical Harmonic Transform (`a_{l,m} -> spatial grid`) using
    /// caller-provided `MemStack`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `coeffs.len() != self.num_coeffs()` or
    /// `grid_out.len() != self.grid_len()`, or [`SpectralError::Fft`] on insufficient scratch or
    /// internal FFT error.
    pub fn synthesize_real_into_with_stack(
        &self,
        coeffs: &[Complex64],
        grid_out: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        if coeffs.len() != self.num_coeffs() {
            return Err(SpectralError::LengthMismatch {
                expected: self.num_coeffs(),
                actual: coeffs.len(),
            });
        }

        if grid_out.len() != self.grid_len() {
            return Err(SpectralError::LengthMismatch {
                expected: self.grid_len(),
                actual: grid_out.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let spec_len = self.rfft.spectrum_len();
        let (mut ring_specs, rest) =
            stack.make_with(self.n_theta * spec_len, |_| Complex64::new(0.0, 0.0));
        let n_north = self.n_theta.div_ceil(2);

        {
            let (mut plm, _) = rest.make_with(self.lmax + 1, |_| 0.0_f64);

            for j in 0..n_north {
                let j_south = self.n_theta - 1 - j;
                let is_equator = j == j_south;
                let x = self.cos_thetas[j];
                let st = self.sin_thetas[j];

                let mut p_mm = self.p00;
                let mut exp_scale = 0_i32;

                for m in 0..=self.lmax {
                    if m > 0 {
                        if st == 0.0 {
                            break;
                        }

                        p_mm *= self.diag_factors[m] * st;
                        if p_mm.abs() < SCALE_DOWN && p_mm != 0.0 {
                            p_mm *= SCALE_UP;
                            exp_scale += 1;
                        }
                    }

                    let len = self.lmax - m + 1;
                    let base = self.m_offsets[m];

                    eval_orthonormal_plm_from_seed(
                        x,
                        p_mm,
                        exp_scale,
                        self.p1_factors[m],
                        &self.a_lm[base..base + len],
                        &self.b_lm[base..base + len],
                        &mut plm[..len],
                    );

                    let src = &coeffs[base..base + len];
                    let mut even = Complex64::new(0.0, 0.0);
                    let mut odd = Complex64::new(0.0, 0.0);

                    for (idx, &alm) in src.iter().enumerate() {
                        let p = plm[idx];
                        if idx.is_multiple_of(2) {
                            even.re += p * alm.re;
                            even.im += p * alm.im;
                        } else {
                            odd.re += p * alm.re;
                            odd.im += p * alm.im;
                        }
                    }

                    if m == 0 {
                        even.im = 0.0;
                        odd.im = 0.0;
                    }

                    ring_specs[j * spec_len + m] =
                        Complex64::new(even.re + odd.re, even.im + odd.im);

                    if !is_equator {
                        ring_specs[j_south * spec_len + m] =
                            Complex64::new(even.re - odd.re, even.im - odd.im);
                    }
                }
            }
        }

        // Unnormalized azimuthal IRFFT: sum_{m=0}^L [F_m e^{i m phi} + (1 - delta_{m0}) conj(F_m) e^{-i m phi}].
        for j in 0..self.n_theta {
            let spec = &ring_specs[j * spec_len..(j + 1) * spec_len];
            let dst = &mut grid_out[j * self.n_phi..(j + 1) * self.n_phi];
            self.rfft.inverse_with_stack(spec, dst, rest)?;
        }

        Ok(())
    }

    /// Zero-allocation inverse Spherical Harmonic Transform reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// See [`Self::synthesize_real_into_with_stack`].
    pub fn synthesize_real_into_with(
        &self,
        coeffs: &[Complex64],
        grid_out: &mut [f64],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.synthesize_real_into_with_stack(coeffs, grid_out, stack)
    }

    /// Inverse Spherical Harmonic Transform (`a_{l,m} -> spatial grid` in row-major `[n_theta, n_phi]`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `coeffs.len() != self.num_coeffs()` or
    /// `grid_out.len() != self.grid_len()`, or [`SpectralError::Fft`] on internal FFT error.
    pub fn synthesize_real_into(
        &self,
        coeffs: &[Complex64],
        grid_out: &mut [f64],
    ) -> Result<(), SpectralError> {
        let mut mem = MemBuffer::new(self.scratch_req());
        self.synthesize_real_into_with_stack(coeffs, grid_out, MemStack::new(&mut mem))
    }

    /// Allocating inverse Spherical Harmonic Transform (`a_{l,m} -> spatial grid`).
    ///
    /// # Errors
    ///
    /// See [`Self::synthesize_real_into`].
    pub fn synthesize_real(&self, coeffs: &[Complex64]) -> Result<Vec<f64>, SpectralError> {
        if coeffs.len() != self.num_coeffs() {
            return Err(SpectralError::LengthMismatch {
                expected: self.num_coeffs(),
                actual: coeffs.len(),
            });
        }

        let mut out = vec![0.0_f64; self.grid_len()];
        self.synthesize_real_into(coeffs, &mut out)?;
        Ok(out)
    }

    /// Compute the rotation-invariant angular power spectrum `C_l` (`0 <= l <= lmax`):
    ///
    /// ```text
    /// C_l = (1 / (2*l + 1)) * (|a_{l,0}|^2 + 2 * sum_{m=1}^l |a_{l,m}|^2)
    /// ```
    ///
    /// Satisfies spherical Parseval: `sum_{l=0}^{lmax} (2*l + 1) * C_l = ∫_{S^2} |f(Ω)|^2 dΩ`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `coeffs.len() != self.num_coeffs()`.
    pub fn power_spectrum(&self, coeffs: &[Complex64]) -> Result<Vec<f64>, SpectralError> {
        if coeffs.len() != self.num_coeffs() {
            return Err(SpectralError::LengthMismatch {
                expected: self.num_coeffs(),
                actual: coeffs.len(),
            });
        }

        let mut cl = vec![0.0_f64; self.lmax + 1];

        for l in 0..=self.lmax {
            let a0 = coeffs[self.m_offsets[0] + l];
            let mut sum = a0.re * a0.re + a0.im * a0.im;

            for m in 1..=l {
                let alm = coeffs[self.m_offsets[m] + (l - m)];
                sum += 2.0 * (alm.re * alm.re + alm.im * alm.im);
            }

            cl[l] = sum / ((2 * l + 1) as f64);
        }

        Ok(cl)
    }
}
