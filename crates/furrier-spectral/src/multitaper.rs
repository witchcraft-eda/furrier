//! Thomson multitaper power spectral density estimation and Discrete Prolate Spheroidal
//! Sequences (`DPSS` / Slepian tapers).
//!
//! Computes exact Slepian tapers via Sturm-sequence bisection and shifted inverse iteration on
//! the commuting symmetric tridiagonal Slepian matrix, plus $O(N \log N)$ exact concentration
//! ratios $\lambda_k \in (0, 1]$ and Thomson's adaptive / eigenvalue-weighted multitaper PSD.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};
use dyn_stack::{MemBuffer, MemStack, StackReq};
use furrier_core::{FftWorkspace, RfftPlan};

use crate::conv::{ConvolveMode, autocorrelate_fft};
use crate::psd::{
    Detrend, PsdReport, SpectrumScaling, SpectrumSides, build_psd_freqs, segment_detrend_params,
};
use crate::{SpectralError, check_stack};

/// Discrete Prolate Spheroidal Sequences (Slepian tapers) returned by [`dpss`].
#[derive(Clone, Debug, PartialEq)]
pub struct DpssResult<F> {
    /// Length of each taper `N`.
    pub len: usize,
    /// Number of computed tapers `K`.
    pub num_tapers: usize,
    /// Standardized half-bandwidth product `NW`.
    pub nw: f64,
    /// Row-major taper matrix (`num_tapers * len`), each row unit-L2-normalized (`||v_k||_2 = 1`).
    pub tapers: Vec<F>,
    /// Exact in-band energy concentration ratios `lambda_k in (0, 1]` for each taper.
    pub concentrations: Vec<f64>,
}

impl<F> DpssResult<F> {
    /// Borrow the `k`-th unit-normalized Slepian taper (`0 <= k < self.num_tapers`).
    #[must_use]
    #[inline]
    pub fn taper(&self, k: usize) -> &[F] {
        let off = k * self.len;
        &self.tapers[off..off + self.len]
    }
}

/// Configuration for Thomson [`multitaper_psd`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MultitaperOptions {
    /// Time-half-bandwidth product `NW` (typically `2.5` to `4.0`; must satisfy `0 < NW < N / 2`).
    pub nw: f64,
    /// Number of Slepian tapers `K` (defaults to `floor(2 * NW) - 1`, minimum `1`).
    pub kmax: Option<usize>,
    /// Optional zero-padded FFT length (`>= samples.len()`).
    pub nfft: Option<usize>,
    /// Per-record detrending prior to tapering (default [`Detrend::Constant`]).
    pub detrend: Detrend,
    /// Output scaling (`Density` or `Power`).
    pub scaling: SpectrumScaling,
    /// One-sided or two-sided frequency grid.
    pub sides: SpectrumSides,
    /// When `true` (default), uses Thomson's iterative adaptive weighting to suppress broadband
    /// leakage; when `false`, uses fixed eigenvalue weights `lambda_k`.
    pub adaptive: bool,
}

impl Default for MultitaperOptions {
    fn default() -> Self {
        Self::new(4.0)
    }
}

impl MultitaperOptions {
    /// Construct multitaper PSD options with standardized half-bandwidth `nw` (typically `3.0..=4.0`).
    #[must_use]
    pub fn new(nw: f64) -> Self {
        Self {
            nw,
            kmax: None,
            nfft: None,
            detrend: Detrend::Constant,
            scaling: SpectrumScaling::Density,
            sides: SpectrumSides::OneSided,
            adaptive: true,
        }
    }

    /// Override the number of Slepian tapers `kmax` (`>= 1`).
    #[must_use]
    #[inline]
    pub const fn with_kmax(mut self, kmax: usize) -> Self {
        self.kmax = Some(kmax);
        self
    }

    /// Set zero-padded FFT length (`>= samples.len()`).
    #[must_use]
    #[inline]
    pub const fn with_nfft(mut self, nfft: usize) -> Self {
        self.nfft = Some(nfft);
        self
    }

    /// Set record detrending mode.
    #[must_use]
    #[inline]
    pub const fn with_detrend(mut self, detrend: Detrend) -> Self {
        self.detrend = detrend;
        self
    }

    /// Set output scaling (`Density` vs `Power`).
    #[must_use]
    #[inline]
    pub const fn with_scaling(mut self, scaling: SpectrumScaling) -> Self {
        self.scaling = scaling;
        self
    }

    /// Set one-sided vs two-sided output spectrum.
    #[must_use]
    #[inline]
    pub const fn with_sides(mut self, sides: SpectrumSides) -> Self {
        self.sides = sides;
        self
    }

    /// Enable or disable Thomson adaptive spectral weighting.
    #[must_use]
    #[inline]
    pub const fn with_adaptive(mut self, adaptive: bool) -> Self {
        self.adaptive = adaptive;
        self
    }
}

/// Count eigenvalues of symmetric tridiagonal `(diag, off)` strictly greater than `shift`
/// using the Sturm sequence sign-change theorem (scaled to avoid overflow/underflow).
fn count_eigenvalues_gt(diag: &[f64], off_sq: &[f64], shift: f64) -> usize {
    let n = diag.len();
    let mut gt_count = 0usize;
    let mut d = diag[0] - shift;

    if d > 0.0 {
        gt_count += 1;
    }

    for i in 1..n {
        let denom = if d == 0.0 { 1e-300 } else { d };
        d = (diag[i] - shift) - off_sq[i - 1] / denom;
        if d > 0.0 {
            gt_count += 1;
        }
    }

    gt_count
}

/// Solve tridiagonal linear system `(T - shift * I) x = rhs` via partial-pivoted Gaussian
/// elimination (safe even when `shift` is within machine epsilon of an eigenvalue).
fn solve_tridiagonal_pivoted(diag: &[f64], off: &[f64], shift: f64, rhs: &[f64], out: &mut [f64]) {
    let n = diag.len();
    if n == 1 {
        let d0 = diag[0] - shift;
        let denom = if d0.abs() < 1e-30 { 1e-30 } else { d0 };
        out[0] = rhs[0] / denom;
        return;
    }

    // Store upper-triangular band `u0` (main), `u1` (first super), `u2` (second super from pivoting)
    let mut a = vec![0.0_f64; n];
    let mut b = vec![0.0_f64; n];
    let mut c = vec![0.0_f64; n];
    let mut r = rhs.to_vec();

    for i in 0..n {
        a[i] = diag[i] - shift;
        if i + 1 < n {
            b[i] = off[i];
        }
    }

    for i in 0..(n - 1) {
        let sub = off[i];

        if sub.abs() > a[i].abs() {
            // Swap row i and row i + 1
            let next_a = a[i + 1];
            let next_b = b[i + 1];
            let next_r = r[i + 1];

            a[i + 1] = a[i];
            let old_b = b[i];
            b[i + 1] = old_b;
            r[i + 1] = r[i];

            a[i] = sub;
            b[i] = next_a;
            c[i] = next_b;
            r[i] = next_r;

            let factor = if a[i].abs() < 1e-300 {
                0.0
            } else {
                a[i + 1] / a[i]
            };

            a[i + 1] = b[i + 1] - factor * b[i];
            b[i + 1] = -factor * c[i];
            r[i + 1] -= factor * r[i];
        } else {
            let pivot = if a[i].abs() < 1e-300 { 1e-300 } else { a[i] };
            let factor = sub / pivot;
            a[i + 1] -= factor * b[i];
            r[i + 1] -= factor * r[i];
        }
    }

    // Back-substitution
    let last_a = if a[n - 1].abs() < 1e-30 {
        if a[n - 1] < 0.0 { -1e-30 } else { 1e-30 }
    } else {
        a[n - 1]
    };
    out[n - 1] = r[n - 1] / last_a;

    for i in (0..(n - 1)).rev() {
        let mut acc = r[i] - b[i] * out[i + 1];
        if i + 2 < n {
            acc -= c[i] * out[i + 2];
        }
        let piv = if a[i].abs() < 1e-30 {
            if a[i] < 0.0 { -1e-30 } else { 1e-30 }
        } else {
            a[i]
        };
        out[i] = acc / piv;
    }
}

/// Compute `kmax` Discrete Prolate Spheroidal Sequences (Slepian tapers) of length `len`
/// with standardized half-bandwidth `nw` (`0 < nw < len / 2`).
///
/// Each returned taper is unit-L2-normalized (`sum(v_k^2) == 1`) and follows SciPy's standard
/// sign convention (even tapers positive at center / sum > 0; odd tapers positive slope at center).
///
/// ```rust
/// use furrier_spectral::dpss;
///
/// let res = dpss::<f64>(64, 3.0, 5).unwrap();
/// assert_eq!(res.num_tapers, 5);
/// assert!(res.concentrations[0] > 0.9999);
/// ```
///
/// # Errors
///
/// Rejects `len == 0`, `kmax == 0 || kmax > len`, or `nw` outside `(0, len / 2)`.
pub fn dpss<F: Float>(len: usize, nw: f64, kmax: usize) -> Result<DpssResult<F>, SpectralError> {
    if len == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "dpss len must be at least 1".into(),
        });
    }

    if kmax == 0 || kmax > len {
        return Err(SpectralError::InvalidParameter {
            message: "dpss kmax must satisfy 1 <= kmax <= len".into(),
        });
    }

    if !nw.is_finite() || nw <= 0.0 || nw >= 0.5 * (len as f64) {
        return Err(SpectralError::InvalidParameter {
            message: "dpss nw must be finite and satisfy 0 < nw < len / 2".into(),
        });
    }

    if len == 1 {
        return Ok(DpssResult {
            len: 1,
            num_tapers: 1,
            nw,
            tapers: vec![F::ONE],
            concentrations: vec![(2.0 * nw).min(1.0)],
        });
    }

    let w = nw / (len as f64);
    let cos_2pi_w = (core::f64::consts::TAU * w).cos();
    let half_n1 = 0.5 * ((len - 1) as f64);

    // Commuting symmetric tridiagonal Slepian matrix T
    let mut diag = Vec::with_capacity(len);
    for n in 0..len {
        let diff = half_n1 - (n as f64);
        diag.push(diff * diff * cos_2pi_w);
    }

    let mut off = Vec::with_capacity(len - 1);
    let mut off_sq = Vec::with_capacity(len - 1);
    for n in 1..len {
        let e = 0.5 * (n as f64) * ((len - n) as f64);
        off.push(e);
        off_sq.push(e * e);
    }

    // Gershgorin upper and lower eigenvalue bounds
    let mut lo_bound = f64::INFINITY;
    let mut hi_bound = f64::NEG_INFINITY;
    for i in 0..len {
        let rad = (if i > 0 { off[i - 1] } else { 0.0 }) + (if i + 1 < len { off[i] } else { 0.0 });
        lo_bound = lo_bound.min(diag[i] - rad);
        hi_bound = hi_bound.max(diag[i] + rad);
    }
    let span = (hi_bound - lo_bound).max(1.0);
    lo_bound -= 1e-6 * span;
    hi_bound += 1e-6 * span;

    // 1. Bisect top `kmax` eigenvalues mu_0 > mu_1 > ... > mu_{kmax-1}
    let mut eigvals = Vec::with_capacity(kmax);
    for k in 0..kmax {
        let mut lo = lo_bound;
        let mut hi = hi_bound;

        for _ in 0..80 {
            let mid = f64::midpoint(lo, hi);
            let gt = count_eigenvalues_gt(&diag, &off_sq, mid);
            if gt > k {
                lo = mid;
            } else {
                hi = mid;
            }

            if (hi - lo) <= 1e-14 * (lo.abs() + hi.abs() + 1.0) {
                break;
            }
        }

        eigvals.push(f64::midpoint(lo, hi));
    }

    // 2. Shifted inverse iteration + symmetry enforcement + Modified Gram–Schmidt
    let mut vecs: Vec<Vec<f64>> = Vec::with_capacity(kmax);
    let mut tmp = vec![0.0_f64; len];

    for (k, &mu) in eigvals.iter().enumerate() {
        let is_even = k.is_multiple_of(2);

        // Deterministic parity-matched seed vector
        let mut v = vec![0.0_f64; len];
        for (i, slot) in v.iter_mut().enumerate() {
            let x = (i as f64) - half_n1;
            let phase = (k as f64 + 1.0) * (i as f64 + 0.5) / (len as f64);
            *slot = if is_even {
                (core::f64::consts::PI * phase).cos()
            } else {
                x * (core::f64::consts::PI * phase).cos()
            };
        }

        // Normalize seed
        let mut nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-30);
        for x in &mut v {
            *x /= nrm;
        }

        for _ in 0..6 {
            solve_tridiagonal_pivoted(&diag, &off, mu, &v, &mut tmp);

            // Enforce exact even/odd parity symmetry of Slepian sequences
            for i in 0..(len / 2) {
                let j = len - 1 - i;
                if is_even {
                    let avg = f64::midpoint(tmp[i], tmp[j]);
                    tmp[i] = avg;
                    tmp[j] = avg;
                } else {
                    let avg = 0.5 * (tmp[i] - tmp[j]);
                    tmp[i] = avg;
                    tmp[j] = -avg;
                }
            }
            if !is_even && !len.is_multiple_of(2) {
                tmp[len / 2] = 0.0;
            }

            // Re-orthogonalize against all previously converged tapers
            for prev in &vecs {
                let mut dot = Accumulator::<f64, Neumaier>::new();
                for (&a, &b) in tmp.iter().zip(prev.iter()) {
                    dot.add_product(a, b);
                }
                let proj = dot.total();
                for (a, &b) in tmp.iter_mut().zip(prev.iter()) {
                    *a -= proj * b;
                }
            }

            nrm = tmp.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-30);
            for (dst, &src) in v.iter_mut().zip(tmp.iter()) {
                *dst = src / nrm;
            }
        }

        // Standard SciPy sign convention:
        // - Even k: sum(v) >= 0
        // - Odd k: sum_{i} (half_n1 - i) * v[i] >= 0 (positive first lobe for i < N/2)
        let sign_metric: f64 = if is_even {
            v.iter().sum()
        } else {
            v.iter()
                .enumerate()
                .map(|(i, &val)| (half_n1 - (i as f64)) * val)
                .sum()
        };

        if sign_metric < 0.0 {
            for x in &mut v {
                *x = -*x;
            }
        }

        vecs.push(v);
    }

    // 3. Exact concentration ratios lambda_k = v_k^T S v_k via O(N log N) FFT autocorrelation
    let mut sinc_lags = Vec::with_capacity(len);
    sinc_lags.push(2.0 * w);
    for d in 1..len {
        let df = d as f64;
        sinc_lags.push((core::f64::consts::TAU * w * df).sin() / (core::f64::consts::PI * df));
    }

    let mut concentrations = Vec::with_capacity(kmax);
    let mut flat_tapers = Vec::with_capacity(kmax * len);

    for v in &vecs {
        let ac = autocorrelate_fft(v, ConvolveMode::Full)?;
        let center = len - 1;
        let mut lam = Accumulator::<f64, Neumaier>::new();
        lam.add_product(ac[center], sinc_lags[0]);

        for d in 1..len {
            lam.add_product(2.0 * ac[center + d], sinc_lags[d]);
        }

        concentrations.push(lam.total().clamp(0.0, 1.0));
        for &x in v {
            flat_tapers.push(F::from_f64(x));
        }
    }

    Ok(DpssResult {
        len,
        num_tapers: kmax,
        nw,
        tapers: flat_tapers,
        concentrations,
    })
}

/// Reusable Thomson multitaper PSD plan caching precomputed Slepian DPSS tapers, concentration
/// ratios `lambda_k`, and the internal [`RfftPlan`].
///
/// Amortizes the `O(K · N log N)` DPSS eigenvalue/tridiagonal solve across repeated frames or
/// channels and supports zero-allocation execution via [`Self::psd_into_with_stack`] /
/// [`Self::psd_into_with`].
#[derive(Clone, Debug)]
pub struct MultitaperPlan {
    len: usize,
    nfft: usize,
    opts: MultitaperOptions,
    slepian: DpssResult<f64>,
    lam_sum: f64,
    rfft: RfftPlan<f64>,
}

impl MultitaperPlan {
    /// Construct a reusable multitaper PSD plan for signals of fixed length `len >= 2`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `len < 2`, `opts.nfft < len`, or `opts.nw` /
    /// `opts.kmax` are invalid, or [`SpectralError::Fft`] on internal FFT planning failure.
    pub fn new(len: usize, opts: MultitaperOptions) -> Result<Self, SpectralError> {
        if len < 2 {
            return Err(SpectralError::InvalidParameter {
                message: "MultitaperPlan requires at least 2 samples".into(),
            });
        }

        let nfft = opts.nfft.unwrap_or(len);
        if nfft < len {
            return Err(SpectralError::InvalidParameter {
                message: "multitaper nfft must be >= signal length".into(),
            });
        }

        let default_k = ((2.0 * opts.nw).floor() as isize - 1).max(1) as usize;
        let kmax = opts.kmax.unwrap_or(default_k).min(len);
        let slepian = dpss::<f64>(len, opts.nw, kmax)?;
        let lam_sum = slepian.concentrations.iter().sum::<f64>().max(1e-30);
        let rfft = RfftPlan::<f64>::new(nfft)?;

        Ok(Self {
            len,
            nfft,
            opts,
            slepian,
            lam_sum,
            rfft,
        })
    }

    /// Expected input signal length `N`.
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

    /// Internal FFT length `nfft >= len`.
    #[must_use]
    #[inline]
    pub const fn nfft(&self) -> usize {
        self.nfft
    }

    /// Number of output PSD frequency bins (`nfft / 2 + 1` one-sided, `nfft` two-sided).
    #[must_use]
    #[inline]
    pub const fn bins(&self) -> usize {
        match self.opts.sides {
            SpectrumSides::OneSided => self.nfft / 2 + 1,
            SpectrumSides::TwoSided => self.nfft,
        }
    }

    /// Number of precomputed Slepian tapers `K`.
    #[must_use]
    #[inline]
    pub const fn num_tapers(&self) -> usize {
        self.slepian.num_tapers
    }

    /// Precomputed DPSS Slepian tapers and concentration ratios.
    #[must_use]
    #[inline]
    pub fn dpss(&self) -> &DpssResult<f64> {
        &self.slepian
    }

    /// Configuration options used to construct this plan.
    #[must_use]
    #[inline]
    pub const fn options(&self) -> MultitaperOptions {
        self.opts
    }

    /// Minimum `dyn-stack` scratch requirement for [`Self::psd_into_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        let spec_len = self.rfft.spectrum_len();
        let kmax = self.slepian.num_tapers;

        StackReq::all_of(&[
            StackReq::new::<f64>(self.len),
            StackReq::new::<f64>(self.nfft),
            StackReq::new::<Complex<f64>>(spec_len),
            StackReq::new::<f64>(kmax * spec_len),
            self.rfft.forward_scratch_req(),
        ])
    }

    /// Zero-allocation multitaper PSD evaluation writing `self.bins()` values into `out_values`
    /// using caller-provided `MemStack`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `samples.len() != self.len()` or
    /// `out_values.len() != self.bins()`, [`SpectralError::InvalidParameter`] if `sample_rate_hz`
    /// is non-positive or non-finite, or [`SpectralError::Fft`] on scratch/FFT error.
    pub fn psd_into_with_stack<F: Float>(
        &self,
        samples: &[F],
        sample_rate_hz: F,
        out_values: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        if samples.len() != self.len {
            return Err(SpectralError::LengthMismatch {
                expected: self.len,
                actual: samples.len(),
            });
        }

        if out_values.len() != self.bins() {
            return Err(SpectralError::LengthMismatch {
                expected: self.bins(),
                actual: out_values.len(),
            });
        }

        let fs = sample_rate_hz.to_f64();
        if !fs.is_finite() || fs <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "sample_rate_hz must be positive and finite".into(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let n = self.len;
        let nfft = self.nfft;
        let spec_len = self.rfft.spectrum_len();
        let kmax = self.slepian.num_tapers;
        let even = nfft.is_multiple_of(2);

        let (mean, slope, center) = segment_detrend_params(samples, self.opts.detrend);
        let (mut detrended, rest) = stack.make_with(n, |_| 0.0_f64);
        let mut var_acc = Accumulator::<f64, Neumaier>::new();

        for (i, &s) in samples.iter().enumerate() {
            let trend = mean + slope * ((i as f64) - center);
            let d = s.to_f64() - trend;
            detrended[i] = d;
            var_acc.add_product(d, d);
        }
        let sigma2 = var_acc.total() / (n as f64);

        let (mut buf, rest) = rest.make_with(nfft, |_| 0.0_f64);
        let (mut half, rest) = rest.make_with(spec_len, |_| Complex::new(0.0_f64, 0.0_f64));
        let (mut eig_specs, fft_stack) = rest.make_with(kmax * spec_len, |_| 0.0_f64);

        for k in 0..kmax {
            let taper = self.slepian.taper(k);
            for i in 0..n {
                buf[i] = detrended[i] * taper[i];
            }
            buf[n..].fill(0.0);

            self.rfft.forward_with_stack(&buf, &mut half, fft_stack)?;

            let dst = &mut eig_specs[k * spec_len..(k + 1) * spec_len];
            for (slot, &z) in dst.iter_mut().zip(half.iter()) {
                *slot = z.re * z.re + z.im * z.im;
            }
        }

        let lam = &self.slepian.concentrations;
        let base_scale = match self.opts.scaling {
            SpectrumScaling::Density => 1.0 / fs,
            SpectrumScaling::Power => 1.0 / (nfft as f64),
        };

        for bin in 0..spec_len {
            let mut s_est = if kmax >= 2 {
                f64::midpoint(eig_specs[bin], eig_specs[spec_len + bin])
            } else {
                eig_specs[bin]
            };

            if self.opts.adaptive && kmax >= 2 && sigma2 > 0.0 {
                for _ in 0..15 {
                    let mut num = 0.0_f64;
                    let mut den = 0.0_f64;

                    for k in 0..kmax {
                        let lk = lam[k];
                        let sk = eig_specs[k * spec_len + bin];
                        let denom = lk * s_est + (1.0 - lk) * sigma2;
                        let dk = if denom > 1e-300 {
                            (lk.sqrt() * s_est) / denom
                        } else {
                            0.0
                        };
                        let w2 = dk * dk;
                        num += w2 * sk;
                        den += w2;
                    }

                    let next = if den > 1e-300 { num / den } else { s_est };
                    if (next - s_est).abs() <= 1e-10 * s_est.max(1e-30) {
                        s_est = next;
                        break;
                    }
                    s_est = next;
                }
            } else {
                let mut acc = 0.0_f64;
                for k in 0..kmax {
                    acc += lam[k] * eig_specs[k * spec_len + bin];
                }
                s_est = acc / self.lam_sum;
            }

            let factor = match self.opts.sides {
                SpectrumSides::OneSided => {
                    if bin == 0 || (even && bin == spec_len - 1) {
                        1.0
                    } else {
                        2.0
                    }
                }
                SpectrumSides::TwoSided => 1.0,
            };

            out_values[bin] = F::from_f64(s_est * factor * base_scale);
        }

        if self.opts.sides == SpectrumSides::TwoSided {
            let mirror_end = nfft.div_ceil(2);
            for k in 1..mirror_end {
                out_values[nfft - k] = out_values[k];
            }
        }

        Ok(())
    }

    /// Zero-allocation multitaper PSD evaluation reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// See [`Self::psd_into_with_stack`].
    pub fn psd_into_with<F: Float>(
        &self,
        samples: &[F],
        sample_rate_hz: F,
        out_values: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.psd_into_with_stack(samples, sample_rate_hz, out_values, stack)
    }

    /// Compute a full [`PsdReport`] reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// See [`Self::psd_into_with_stack`].
    pub fn psd_with<F: Float>(
        &self,
        samples: &[F],
        sample_rate_hz: F,
        workspace: &mut FftWorkspace,
    ) -> Result<PsdReport<F>, SpectralError> {
        let mut values = vec![F::ZERO; self.bins()];
        self.psd_into_with(samples, sample_rate_hz, &mut values, workspace)?;

        let fs = sample_rate_hz.to_f64();
        let df = fs / (self.nfft as f64);
        let freqs = build_psd_freqs(self.nfft, sample_rate_hz, self.opts.sides);
        let enbw_hz = F::from_f64((2.0 * self.opts.nw) * fs / (self.len as f64));

        Ok(PsdReport {
            freqs,
            values,
            df: F::from_f64(df),
            enbw_hz,
            segments: self.slepian.num_tapers,
            nfft: self.nfft,
            scaling: self.opts.scaling,
            sides: self.opts.sides,
        })
    }

    /// Compute a full [`PsdReport`].
    ///
    /// # Errors
    ///
    /// See [`Self::psd_into_with_stack`].
    pub fn psd<F: Float>(
        &self,
        samples: &[F],
        sample_rate_hz: F,
    ) -> Result<PsdReport<F>, SpectralError> {
        let mut values = vec![F::ZERO; self.bins()];
        let mut mem = MemBuffer::new(self.scratch_req());
        self.psd_into_with_stack(
            samples,
            sample_rate_hz,
            &mut values,
            MemStack::new(&mut mem),
        )?;

        let fs = sample_rate_hz.to_f64();
        let df = fs / (self.nfft as f64);
        let freqs = build_psd_freqs(self.nfft, sample_rate_hz, self.opts.sides);
        let enbw_hz = F::from_f64((2.0 * self.opts.nw) * fs / (self.len as f64));

        Ok(PsdReport {
            freqs,
            values,
            df: F::from_f64(df),
            enbw_hz,
            segments: self.slepian.num_tapers,
            nfft: self.nfft,
            scaling: self.opts.scaling,
            sides: self.opts.sides,
        })
    }
}

/// Compute Thomson's multitaper Power Spectral Density (`PSD`) estimate for a real signal,
/// returning a standard [`PsdReport`].
///
/// Uses Slepian tapers ([`dpss`]) with either Thomson's iterative adaptive weighting
/// (`opts.adaptive == true`) or fixed concentration weighting (`lambda_k`).
///
/// ```rust
/// use furrier_spectral::{MultitaperOptions, multitaper_psd};
///
/// let fs = 1024.0_f64;
/// let sig: Vec<f64> = (0..256)
///     .map(|i| (core::f64::consts::TAU * 128.0 * (i as f64) / fs).sin())
///     .collect();
/// let rep = multitaper_psd(&sig, fs, MultitaperOptions::new(3.5)).unwrap();
/// assert!(rep.values[32] > rep.values[10] * 1e4);
/// ```
///
/// # Errors
///
/// Rejects empty signals, non-positive/non-finite `sample_rate_hz`, invalid `nw`/`kmax`,
/// or `nfft < samples.len()`.
pub fn multitaper_psd<F: Float>(
    samples: &[F],
    sample_rate_hz: F,
    opts: MultitaperOptions,
) -> Result<PsdReport<F>, SpectralError> {
    let plan = MultitaperPlan::new(samples.len(), opts)?;
    plan.psd(samples, sample_rate_hz)
}
