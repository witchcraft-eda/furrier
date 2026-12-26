//! Dual-channel Frequency-Response Function (`H1`, `H2`, and total-least-squares `Hv`)
//! estimators, Bendat–Piersol coherence confidence intervals, and Bode stability margin
//! extraction (`gain margin`, `phase margin`, and vector stability margin) for Spectre
//! `STB`/`PSTB` and lab VNA correlation.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

use broomstick_complex::Complex;
use broomstick_core::special::normal_inv_cdf;
use broomstick_core::{Elementary, Float};
use dyn_stack::{MemBuffer, MemStack, StackReq};
use furrier_core::FftWorkspace;

use crate::SpectralError;
use crate::phase::unwrap_phase_deg;
use crate::psd::{SpectrumScaling, SpectrumSides, WelchOptions, WelchPlan, build_psd_freqs};

/// Frequency-Response Function estimator family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FrfEstimator {
    /// Output-noise unbiased estimator `H1(f) = P_xy(f) / P_xx(f)`.
    H1,
    /// Input-noise unbiased estimator `H2(f) = P_yy(f) / P_yx(f)`.
    H2,
    /// Total-least-squares minimum-eigenvalue estimator `Hv(f)` (Rocklin–Crowley–Vold),
    /// unbiased when both input and output carry uncorrelated noise and algebraically bounded
    /// by `|H1(f)| <= |Hv(f)| <= |H2(f)|`.
    #[default]
    Hv,
}

/// Configuration for [`FrfPlan`] and [`estimate_frf`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrfOptions {
    /// Underlying Welch segmentation, windowing, detrending, and frequency-side options.
    pub welch: WelchOptions,
    /// Two-sided confidence level `c in (0, 1)` for Bendat–Piersol magnitude (`dB`) and phase
    /// (`deg`) random-error confidence half-widths (default `0.95`).
    pub confidence_level: f64,
    /// Assumed input-to-output noise-power ratio `alpha = sigma_nx^2 / sigma_ny^2 > 0` for
    /// weighted `Hv` estimation (default `1.0` for classic symmetric `Hv`; approaches `H1` as
    /// `alpha -> 0` and `H2` as `alpha -> inf`).
    pub noise_ratio: f64,
}

impl FrfOptions {
    /// Construct FRF defaults around `WelchOptions::new(segment_len)` with 95% confidence
    /// bounds and symmetric `Hv` (`noise_ratio = 1.0`).
    #[must_use]
    pub fn new(segment_len: usize) -> Self {
        Self {
            welch: WelchOptions::new(segment_len),
            confidence_level: 0.95,
            noise_ratio: 1.0,
        }
    }

    /// Construct FRF options wrapping explicit [`WelchOptions`].
    #[must_use]
    #[inline]
    pub const fn from_welch(welch: WelchOptions) -> Self {
        Self {
            welch,
            confidence_level: 0.95,
            noise_ratio: 1.0,
        }
    }

    /// Set the confidence level `c in (0, 1)` (e.g. `0.95` or `0.99`).
    #[must_use]
    #[inline]
    pub const fn with_confidence_level(mut self, confidence_level: f64) -> Self {
        self.confidence_level = confidence_level;
        self
    }

    /// Set the input-to-output noise-power ratio `alpha > 0` used by `Hv`.
    #[must_use]
    #[inline]
    pub const fn with_noise_ratio(mut self, noise_ratio: f64) -> Self {
        self.noise_ratio = noise_ratio;
        self
    }
}

/// Complete dual-channel Frequency-Response Function report returned by [`estimate_frf`] and
/// [`FrfPlan::estimate`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrfReport<F> {
    /// Frequency bins in Hz.
    pub freqs: Vec<F>,
    /// Output-noise unbiased FRF estimate `H1(f) = P_xy / P_xx`.
    pub h1: Vec<Complex<F>>,
    /// Input-noise unbiased FRF estimate `H2(f) = P_yy / conj(P_xy)`.
    pub h2: Vec<Complex<F>>,
    /// Total-least-squares FRF estimate `Hv(f)` satisfying `|H1| <= |Hv| <= |H2|`.
    pub hv: Vec<Complex<F>>,
    /// Cross-spectral density `P_xy(f) = E[conj(X) * Y]`.
    pub csd_xy: Vec<Complex<F>>,
    /// Auto-spectral density of input `P_xx(f)`.
    pub psd_xx: Vec<F>,
    /// Auto-spectral density of output `P_yy(f)`.
    pub psd_yy: Vec<F>,
    /// Magnitude-squared coherence `gamma^2_xy(f) in [0, 1]`.
    pub coherence: Vec<F>,
    /// Bendat–Piersol normalized random error `eps_r(f) = sqrt((1 - gamma^2) / (2 n_eff gamma^2))`.
    pub mag_std_rel: Vec<F>,
    /// Bendat–Piersol phase standard deviation `sigma_phi(f) = asin(min(eps_r, 1))` in radians.
    pub phase_std_rad: Vec<F>,
    /// Confidence-interval magnitude half-width `20 * log10(1 + z * eps_r)` in dB.
    pub mag_ci_db: Vec<F>,
    /// Confidence-interval phase half-width `min(180, rad2deg(z * sigma_phi))` in degrees.
    pub phase_ci_deg: Vec<F>,
    /// Frequency bin spacing `df = fs / nfft` in Hz.
    pub df: F,
    /// Equivalent noise bandwidth in Hz.
    pub enbw_hz: F,
    /// Number of overlapped Welch segments averaged.
    pub segments: usize,
    /// Effective independent Welch degrees of freedom `n_eff` accounting for window overlap.
    pub effective_averages: f64,
    /// Confidence level used for `mag_ci_db` and `phase_ci_deg`.
    pub confidence_level: f64,
}

impl<F> FrfReport<F> {
    /// Borrow the complex frequency-response slice corresponding to `estimator`.
    #[must_use]
    #[inline]
    pub fn response(&self, estimator: FrfEstimator) -> &[Complex<F>] {
        match estimator {
            FrfEstimator::H1 => &self.h1,
            FrfEstimator::H2 => &self.h2,
            FrfEstimator::Hv => &self.hv,
        }
    }
}

/// Reusable dual-channel FRF estimator plan wrapping [`WelchPlan`] for repeated zero-warm-alloc
/// evaluation across channels or parameter sweeps.
#[derive(Clone, Debug)]
pub struct FrfPlan<F: Float> {
    opts: FrfOptions,
    welch: WelchPlan<F>,
    z_score: f64,
    inv_noise_ratio: f64,
    inv_sqrt_noise_ratio: f64,
    overlap_corr_sq: Vec<f64>,
}

impl<F: Float> FrfPlan<F> {
    /// Construct a reusable FRF estimation plan.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `confidence_level` is not in `(0, 1)`,
    /// `noise_ratio` is non-positive or non-finite, or the underlying Welch options are invalid.
    pub fn new(opts: FrfOptions) -> Result<Self, SpectralError> {
        if !opts.confidence_level.is_finite()
            || opts.confidence_level <= 0.0
            || opts.confidence_level >= 1.0
        {
            return Err(SpectralError::InvalidParameter {
                message: "confidence_level must lie strictly in (0, 1)".into(),
            });
        }

        if !opts.noise_ratio.is_finite() || opts.noise_ratio <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "noise_ratio must be finite and positive".into(),
            });
        }

        let welch = WelchPlan::<F>::new(opts.welch)?;
        let alpha_half = 0.5 * (1.0 - opts.confidence_level);
        let z_score = -normal_inv_cdf(alpha_half);
        let inv_noise_ratio = 1.0 / opts.noise_ratio;
        let inv_sqrt_noise_ratio = 1.0 / Elementary::sqrt(opts.noise_ratio);

        // Precompute Welch (1967 Eq. 11) window overlap autocorrelation factors `c_r^2`.
        let w = welch.window().as_slice();
        let n_seg = w.len();
        let step = welch.step();
        let pow_sum = welch.window().power_sum();
        let mut overlap_corr_sq = Vec::new();

        if pow_sum > 0.0 && step > 0 {
            let mut r = 1usize;
            while r * step < n_seg {
                let lag = r * step;
                let mut dot = 0.0_f64;

                for i in 0..(n_seg - lag) {
                    dot += w[i].to_f64() * w[i + lag].to_f64();
                }

                let c = dot / pow_sum;
                overlap_corr_sq.push(c * c);
                r += 1;
            }
        }

        Ok(Self {
            opts,
            welch,
            z_score,
            inv_noise_ratio,
            inv_sqrt_noise_ratio,
            overlap_corr_sq,
        })
    }

    /// Number of frequency bins produced by this plan.
    #[must_use]
    #[inline]
    pub fn bins(&self) -> usize {
        self.welch.bins()
    }

    /// Borrow the configured [`FrfOptions`].
    #[must_use]
    #[inline]
    pub fn options(&self) -> FrfOptions {
        self.opts
    }

    /// Scratch memory requirement for [`Self::estimate_into_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        self.welch.cross_scratch_req()
    }

    /// Compute effective independent Welch averages `n_eff` for `n_segments` overlapped blocks
    /// (Welch 1967 Eq. 11) in `O(overlap_lags)` time using precomputed window correlations.
    #[inline]
    fn effective_averages(&self, n_segments: usize) -> f64 {
        if n_segments <= 1 || self.overlap_corr_sq.is_empty() {
            return n_segments as f64;
        }

        let inv_n = 1.0 / (n_segments as f64);
        let mut corr_sum = 0.0_f64;

        for (idx, &c_sq) in self.overlap_corr_sq.iter().enumerate() {
            let r = idx + 1;
            if r >= n_segments {
                break;
            }
            corr_sum += (1.0 - (r as f64) * inv_n) * c_sq;
        }

        let denom = (1.0 + 2.0 * corr_sum).max(1.0);
        (n_segments as f64) / denom
    }

    /// Evaluate `H1`, `H2`, `Hv`, and `coherence` directly into caller-owned slices with zero
    /// warm heap allocations, returning `(segments, effective_averages)`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()` or any output slice
    /// length differs from `self.bins()`, [`SpectralError::InvalidParameter`] on invalid sample
    /// rate or short signals, or [`SpectralError::Fft`] if `stack` is undersized.
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_into_with_stack(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
        out_h1: &mut [Complex<F>],
        out_h2: &mut [Complex<F>],
        out_hv: &mut [Complex<F>],
        out_coherence: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(usize, f64), SpectralError> {
        let bins = self.bins();
        for actual in [
            out_h1.len(),
            out_h2.len(),
            out_hv.len(),
            out_coherence.len(),
        ] {
            if actual != bins {
                return Err(SpectralError::LengthMismatch {
                    expected: bins,
                    actual,
                });
            }
        }

        let spec_len = self.welch.rfft_spectrum_len();
        let one_sided = self.opts.welch.sides == SpectrumSides::OneSided;
        let nfft = self.welch.nfft();
        let inv_nr = self.inv_noise_ratio;
        let inv_sqrt_nr = self.inv_sqrt_noise_ratio;

        let n_segments = self.welch.with_cross_accum_on_stack(
            x,
            y,
            sample_rate_hz,
            stack,
            |pxx, pyy, pxy_re, pxy_im, n_segments| {
                for k in 0..spec_len {
                    let sxx = pxx[k].max(0.0);
                    let syy = pyy[k].max(0.0);
                    let re = pxy_re[k];
                    let im = pxy_im[k];

                    let bin = eval_frf_bin(sxx, syy, re, im, inv_nr, inv_sqrt_nr);
                    out_h1[k] = Complex::new(F::from_f64(bin.h1.0), F::from_f64(bin.h1.1));
                    out_h2[k] = Complex::new(F::from_f64(bin.h2.0), F::from_f64(bin.h2.1));
                    out_hv[k] = Complex::new(F::from_f64(bin.hv.0), F::from_f64(bin.hv.1));
                    out_coherence[k] = F::from_f64(bin.coh);
                }

                if !one_sided {
                    let mirror_end = nfft.div_ceil(2);
                    for k in 1..mirror_end {
                        let dst = nfft - k;
                        out_h1[dst] = Complex::new(out_h1[k].re, -out_h1[k].im);
                        out_h2[dst] = Complex::new(out_h2[k].re, -out_h2[k].im);
                        out_hv[dst] = Complex::new(out_hv[k].re, -out_hv[k].im);
                        out_coherence[dst] = out_coherence[k];
                    }
                }

                n_segments
            },
        )?;

        Ok((n_segments, self.effective_averages(n_segments)))
    }

    /// Evaluate `H1`, `H2`, `Hv`, and `coherence` into caller slices reusing [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Propagates validation and FFT errors from [`Self::estimate_into_with_stack`].
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn estimate_into_with(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
        out_h1: &mut [Complex<F>],
        out_h2: &mut [Complex<F>],
        out_hv: &mut [Complex<F>],
        out_coherence: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(usize, f64), SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.estimate_into_with_stack(
            x,
            y,
            sample_rate_hz,
            out_h1,
            out_h2,
            out_hv,
            out_coherence,
            stack,
        )
    }

    /// Compute the full [`FrfReport`] (`H1`, `H2`, `Hv`, `P_xy`, `P_xx`, `P_yy`, `coherence`,
    /// and Bendat–Piersol confidence intervals) in a single pass over `(x, y)`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()`,
    /// [`SpectralError::InvalidParameter`] on invalid `sample_rate_hz` or short inputs, or
    /// [`SpectralError::Fft`] if an underlying FFT fails.
    pub fn estimate(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
    ) -> Result<FrfReport<F>, SpectralError> {
        let bins = self.bins();
        let spec_len = self.welch.rfft_spectrum_len();
        let one_sided = self.opts.welch.sides == SpectrumSides::OneSided;
        let nfft = self.welch.nfft();
        let fs = sample_rate_hz.to_f64();
        let norm = match self.opts.welch.scaling {
            SpectrumScaling::Density => fs * self.welch.window().power_sum(),
            SpectrumScaling::Power => {
                let s = self.welch.window().sum();
                s * s
            }
        };

        let mut h1 = vec![Complex::new(F::ZERO, F::ZERO); bins];
        let mut h2 = vec![Complex::new(F::ZERO, F::ZERO); bins];
        let mut hv = vec![Complex::new(F::ZERO, F::ZERO); bins];
        let mut csd_xy = vec![Complex::new(F::ZERO, F::ZERO); bins];
        let mut psd_xx = vec![F::ZERO; bins];
        let mut psd_yy = vec![F::ZERO; bins];
        let mut coherence = vec![F::ZERO; bins];
        let mut mag_std_rel = vec![F::ZERO; bins];
        let mut phase_std_rad = vec![F::ZERO; bins];
        let mut mag_ci_db = vec![F::ZERO; bins];
        let mut phase_ci_deg = vec![F::ZERO; bins];

        let mut mem = MemBuffer::new(self.scratch_req());
        let inv_nr = self.inv_noise_ratio;
        let inv_sqrt_nr = self.inv_sqrt_noise_ratio;
        let z_score = self.z_score;
        let even = nfft.is_multiple_of(2);

        let (n_segments, effective_averages) = self.welch.with_cross_accum_on_stack(
            x,
            y,
            sample_rate_hz,
            MemStack::new(&mut mem),
            |pxx, pyy, pxy_re, pxy_im, n_segments| {
                let inv_scale = 1.0 / (norm * (n_segments as f64));
                let interior_scale = if one_sided {
                    2.0 * inv_scale
                } else {
                    inv_scale
                };
                let interior_end = if one_sided && even && spec_len > 1 {
                    spec_len - 1
                } else {
                    spec_len
                };
                let effective_averages = self.effective_averages(n_segments);
                let n_eff = effective_averages.max(1.0);

                for k in 0..spec_len {
                    let sxx = pxx[k].max(0.0);
                    let syy = pyy[k].max(0.0);
                    let re = pxy_re[k];
                    let im = pxy_im[k];
                    let bin_scale = if k > 0 && k < interior_end {
                        interior_scale
                    } else {
                        inv_scale
                    };

                    let bin = eval_frf_bin(sxx, syy, re, im, inv_nr, inv_sqrt_nr);

                    h1[k] = Complex::new(F::from_f64(bin.h1.0), F::from_f64(bin.h1.1));
                    h2[k] = Complex::new(F::from_f64(bin.h2.0), F::from_f64(bin.h2.1));
                    hv[k] = Complex::new(F::from_f64(bin.hv.0), F::from_f64(bin.hv.1));
                    csd_xy[k] =
                        Complex::new(F::from_f64(re * bin_scale), F::from_f64(im * bin_scale));
                    psd_xx[k] = F::from_f64(sxx * bin_scale);
                    psd_yy[k] = F::from_f64(syy * bin_scale);
                    coherence[k] = F::from_f64(bin.coh);

                    let (eps_r, sig_phi, m_db, p_deg) =
                        bendat_piersol_bounds(bin.coh, n_eff, z_score);
                    mag_std_rel[k] = F::from_f64(eps_r);
                    phase_std_rad[k] = F::from_f64(sig_phi);
                    mag_ci_db[k] = F::from_f64(m_db);
                    phase_ci_deg[k] = F::from_f64(p_deg);
                }

                if !one_sided {
                    let mirror_end = nfft.div_ceil(2);
                    for k in 1..mirror_end {
                        let dst = nfft - k;
                        h1[dst] = Complex::new(h1[k].re, -h1[k].im);
                        h2[dst] = Complex::new(h2[k].re, -h2[k].im);
                        hv[dst] = Complex::new(hv[k].re, -hv[k].im);
                        csd_xy[dst] = Complex::new(csd_xy[k].re, -csd_xy[k].im);
                        psd_xx[dst] = psd_xx[k];
                        psd_yy[dst] = psd_yy[k];
                        coherence[dst] = coherence[k];
                        mag_std_rel[dst] = mag_std_rel[k];
                        phase_std_rad[dst] = phase_std_rad[k];
                        mag_ci_db[dst] = mag_ci_db[k];
                        phase_ci_deg[dst] = phase_ci_deg[k];
                    }
                }

                (n_segments, effective_averages)
            },
        )?;

        let freqs = build_psd_freqs(nfft, sample_rate_hz, self.opts.welch.sides);
        let df = fs / (nfft as f64);
        let df_win = fs / (self.opts.welch.segment_len as f64);

        Ok(FrfReport {
            freqs,
            h1,
            h2,
            hv,
            csd_xy,
            psd_xx,
            psd_yy,
            coherence,
            mag_std_rel,
            phase_std_rad,
            mag_ci_db,
            phase_ci_deg,
            df: F::from_f64(df),
            enbw_hz: F::from_f64(self.welch.window().enbw() * df_win),
            segments: n_segments,
            effective_averages,
            confidence_level: self.opts.confidence_level,
        })
    }

    /// Borrow the underlying [`WelchPlan`] used by this FRF estimator.
    #[must_use]
    #[inline]
    pub fn welch_plan(&self) -> &WelchPlan<F> {
        &self.welch
    }

    /// Internal report assembly from pre-accumulated one-sided/two-sided scaled cross-Welch sums
    /// (shared with `furrier-parallel::par_frf`).
    #[doc(hidden)]
    #[must_use]
    pub fn finish_report_from_scaled_cross(
        &self,
        sample_rate_hz: F,
        pxx_scaled: &[f64],
        pyy_scaled: &[f64],
        pxy_scaled: &[(f64, f64)],
        n_segments: usize,
    ) -> FrfReport<F> {
        let bins = self.bins();
        let nfft = self.welch.nfft();
        let fs = sample_rate_hz.to_f64();
        let norm = match self.opts.welch.scaling {
            SpectrumScaling::Density => fs * self.welch.window().power_sum(),
            SpectrumScaling::Power => {
                let s = self.welch.window().sum();
                s * s
            }
        };
        let inv_scale = 1.0 / (norm * (n_segments as f64));
        let effective_averages = self.effective_averages(n_segments);
        let n_eff = effective_averages.max(1.0);
        let inv_nr = self.inv_noise_ratio;
        let inv_sqrt_nr = self.inv_sqrt_noise_ratio;
        let z_score = self.z_score;

        let mut h1 = vec![Complex::new(F::ZERO, F::ZERO); bins];
        let mut h2 = vec![Complex::new(F::ZERO, F::ZERO); bins];
        let mut hv = vec![Complex::new(F::ZERO, F::ZERO); bins];
        let mut csd_xy = vec![Complex::new(F::ZERO, F::ZERO); bins];
        let mut psd_xx = vec![F::ZERO; bins];
        let mut psd_yy = vec![F::ZERO; bins];
        let mut coherence = vec![F::ZERO; bins];
        let mut mag_std_rel = vec![F::ZERO; bins];
        let mut phase_std_rad = vec![F::ZERO; bins];
        let mut mag_ci_db = vec![F::ZERO; bins];
        let mut phase_ci_deg = vec![F::ZERO; bins];

        for k in 0..bins {
            let sxx = pxx_scaled[k].max(0.0);
            let syy = pyy_scaled[k].max(0.0);
            let (re, im) = pxy_scaled[k];

            let bin = eval_frf_bin(sxx, syy, re, im, inv_nr, inv_sqrt_nr);

            h1[k] = Complex::new(F::from_f64(bin.h1.0), F::from_f64(bin.h1.1));
            h2[k] = Complex::new(F::from_f64(bin.h2.0), F::from_f64(bin.h2.1));
            hv[k] = Complex::new(F::from_f64(bin.hv.0), F::from_f64(bin.hv.1));
            csd_xy[k] = Complex::new(F::from_f64(re * inv_scale), F::from_f64(im * inv_scale));
            psd_xx[k] = F::from_f64(sxx * inv_scale);
            psd_yy[k] = F::from_f64(syy * inv_scale);
            coherence[k] = F::from_f64(bin.coh);

            let (eps_r, sig_phi, m_db, p_deg) = bendat_piersol_bounds(bin.coh, n_eff, z_score);
            mag_std_rel[k] = F::from_f64(eps_r);
            phase_std_rad[k] = F::from_f64(sig_phi);
            mag_ci_db[k] = F::from_f64(m_db);
            phase_ci_deg[k] = F::from_f64(p_deg);
        }

        let freqs = build_psd_freqs(nfft, sample_rate_hz, self.opts.welch.sides);
        let df = fs / (nfft as f64);
        let df_win = fs / (self.opts.welch.segment_len as f64);

        FrfReport {
            freqs,
            h1,
            h2,
            hv,
            csd_xy,
            psd_xx,
            psd_yy,
            coherence,
            mag_std_rel,
            phase_std_rad,
            mag_ci_db,
            phase_ci_deg,
            df: F::from_f64(df),
            enbw_hz: F::from_f64(self.welch.window().enbw() * df_win),
            segments: n_segments,
            effective_averages,
            confidence_level: self.opts.confidence_level,
        }
    }
}

/// Single-bin FRF evaluation output (`H1`, `H2`, `Hv`, and coherence).
struct FrfBin {
    h1: (f64, f64),
    h2: (f64, f64),
    hv: (f64, f64),
    coh: f64,
}

/// Evaluate `(H1, H2, Hv, coherence)` at a single frequency bin without catastrophic cancellation.
///
/// Uses `P_xy = E[conj(X) * Y]`, so:
/// - `H1 = P_xy / P_xx`
/// - `H2 = P_yy / conj(P_xy) = P_yy * P_xy / |P_xy|^2`
/// - `Hv` solves the exact 2x2 Hermitian TLS minimum-eigenvalue equation (Rocklin–Crowley–Vold),
///   guaranteeing `|H1| <= |Hv| <= |H2|` identically.
#[inline]
fn eval_frf_bin(
    sxx: f64,
    syy: f64,
    pxy_re: f64,
    pxy_im: f64,
    inv_noise_ratio: f64,
    inv_sqrt_noise_ratio: f64,
) -> FrfBin {
    let pxy_sq = pxy_re * pxy_re + pxy_im * pxy_im;

    let h1 = if sxx > 1e-300 {
        let inv = 1.0 / sxx;
        (pxy_re * inv, pxy_im * inv)
    } else {
        (0.0, 0.0)
    };

    let h2 = if pxy_sq > 1e-300 {
        let scale = syy / pxy_sq;
        (pxy_re * scale, pxy_im * scale)
    } else {
        (0.0, 0.0)
    };

    let denom_coh = sxx * syy;
    let coh = if denom_coh > 1e-300 {
        (pxy_sq / denom_coh).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Weighted TLS scaling: x' = x / sqrt(alpha) -> sxx' = sxx / alpha, pxy' = pxy / sqrt(alpha).
    let pxx_w = sxx * inv_noise_ratio;
    let pxy_w_re = pxy_re * inv_sqrt_noise_ratio;
    let pxy_w_im = pxy_im * inv_sqrt_noise_ratio;
    let pxy_w_sq = pxy_sq * inv_noise_ratio;

    let delta = syy - pxx_w;
    let disc =
        if delta.abs() < 1e150 && pxy_w_sq < 1e295 && (delta * delta + 4.0 * pxy_w_sq) > 1e-295 {
            Elementary::sqrt(delta * delta + 4.0 * pxy_w_sq)
        } else {
            delta.hypot(2.0 * pxy_w_re.hypot(pxy_w_im))
        };

    // Choose the cancellation-free branch of the exact 2x2 eigenvector equation.
    let hv_w = if delta <= 0.0 {
        let denom = disc - delta; // disc + |delta| > 0
        if denom > 1e-300 {
            let scale = 2.0 / denom;
            (pxy_w_re * scale, pxy_w_im * scale)
        } else {
            (0.0, 0.0)
        }
    } else if pxy_w_sq > 1e-300 {
        let scale = (disc + delta) / (2.0 * pxy_w_sq);
        (pxy_w_re * scale, pxy_w_im * scale)
    } else {
        (0.0, 0.0)
    };

    let hv = (hv_w.0 * inv_sqrt_noise_ratio, hv_w.1 * inv_sqrt_noise_ratio);
    FrfBin { h1, h2, hv, coh }
}

/// Bendat–Piersol normalized random error and confidence half-widths for FRF magnitude and phase.
#[inline]
fn bendat_piersol_bounds(coherence: f64, n_eff: f64, z_score: f64) -> (f64, f64, f64, f64) {
    if coherence <= 1e-12 {
        return (f64::INFINITY, 0.5 * PI, f64::INFINITY, 180.0);
    }

    let one_minus_g2 = (1.0 - coherence).max(0.0);
    let eps_r = Elementary::sqrt(one_minus_g2 / (2.0 * n_eff * coherence));
    let sig_phi = eps_r.min(1.0).asin();
    let mag_ci_db = 20.0 * Elementary::log10(1.0 + z_score * eps_r);
    let phase_ci_deg = (z_score * sig_phi * (180.0 / PI)).min(180.0);

    (eps_r, sig_phi, mag_ci_db, phase_ci_deg)
}

/// One-shot dual-channel Frequency-Response Function estimator computing `H1`, `H2`, `Hv`,
/// cross-spectrum `P_xy`, coherence `gamma^2_xy`, and Bendat–Piersol confidence intervals.
///
/// # Errors
///
/// Returns [`SpectralError`] on mismatched lengths, invalid options/sample rate, or FFT error.
pub fn estimate_frf<F: Float>(
    x: &[F],
    y: &[F],
    sample_rate_hz: F,
    opts: FrfOptions,
) -> Result<FrfReport<F>, SpectralError> {
    FrfPlan::<F>::new(opts)?.estimate(x, y, sample_rate_hz)
}

/// Single unity-gain (`0 dB`) crossover point along a loop-gain Bode plot.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GainCrossover<F> {
    /// Interpolated unity-gain crossover frequency in Hz (`|T(f)| = 1`).
    pub freq_hz: F,
    /// Unwrapped loop phase in degrees at `freq_hz`.
    pub phase_deg: F,
    /// Phase margin `180 + wrap_pm180(phase_deg)` in degrees (positive for stable margin).
    pub phase_margin_deg: F,
}

/// Single `-180 deg` phase crossover point along a loop-gain Bode plot.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PhaseCrossover<F> {
    /// Interpolated `-180 deg` phase crossover frequency in Hz.
    pub freq_hz: F,
    /// Loop-gain magnitude in dB at `freq_hz`.
    pub magnitude_db: F,
    /// Gain margin `-20 * log10(|T(f)|)` in dB (positive when `|T| < 1` at `-180 deg`).
    pub gain_margin_db: F,
}

/// Bode stability-margin report for a negative-feedback loop gain `T(j 2 pi f)` (closed-loop
/// sensitivity `S = 1 / (1 + T)` with critical Nyquist point `-1 + j0`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BodeMarginReport<F> {
    /// Most critical (minimum) phase margin across all unity-gain crossings, in degrees.
    pub phase_margin_deg: Option<F>,
    /// Unity-gain crossover frequency `f_ugb` (Hz) corresponding to `phase_margin_deg`.
    pub unity_gain_freq_hz: Option<F>,
    /// `-180 deg` phase crossover frequency `f_pc` (Hz) corresponding to `gain_margin_db`.
    pub phase_crossover_freq_hz: Option<F>,
    /// Most critical gain margin `-20 * log10(|T(f_pc)|)` in dB.
    pub gain_margin_db: Option<F>,
    /// All detected unity-gain (`0 dB`) crossovers in ascending frequency order.
    pub gain_crossovers: Vec<GainCrossover<F>>,
    /// All detected `-180 deg` (odd multiple of `180 deg`) phase crossovers in ascending order.
    pub phase_crossovers: Vec<PhaseCrossover<F>>,
    /// Minimum Euclidean distance `min_f |1 + T(f)|` to the critical Nyquist point `(-1, 0)`.
    pub vector_margin: F,
    /// Peak sensitivity magnitude `M_s = -20 * log10(vector_margin)` in dB.
    pub peak_sensitivity_db: F,
}

/// Wrap angle in degrees into `(-180, 180]`.
#[inline]
fn wrap_pm180_deg(deg: f64) -> f64 {
    let mut x = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if x <= -180.0 {
        x += 360.0;
    }
    x
}

/// Log-frequency interpolation helper given `(f0, f1)` and interpolation fraction `t in [0, 1]`.
#[inline]
fn interp_log_freq(f0: f64, f1: f64, t: f64) -> f64 {
    if f0 > 0.0 && f1 > 0.0 {
        Elementary::exp(Elementary::ln(f0) + t * (Elementary::ln(f1) - Elementary::ln(f0)))
    } else {
        f0 + t * (f1 - f0)
    }
}

/// Extract gain margin, phase margin, crossover frequencies, and vector stability margin from
/// a complex negative-feedback loop gain `T(j 2 pi f)` (`closed-loop = T / (1 + T)`).
///
/// Uses log-frequency linear interpolation of `20 log10 |T(f)|` and unwrapped phase `arg(T(f))`
/// to locate unity-gain (`0 dB`) and `-180 deg` (odd multiple of `180 deg`) crossings to high
/// accuracy.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `freqs_hz.len() != loop_gain.len()`, or
/// [`SpectralError::InvalidParameter`] if fewer than 2 bins are provided, frequencies are not
/// finite and strictly increasing (`>= 0`), or any response sample is non-finite.
pub fn bode_stability_margins<F: Float>(
    freqs_hz: &[F],
    loop_gain: &[Complex<F>],
) -> Result<BodeMarginReport<F>, SpectralError> {
    if freqs_hz.len() != loop_gain.len() {
        return Err(SpectralError::LengthMismatch {
            expected: freqs_hz.len(),
            actual: loop_gain.len(),
        });
    }

    if freqs_hz.len() < 2 {
        return Err(SpectralError::InvalidParameter {
            message: "bode_stability_margins requires at least 2 frequency points".into(),
        });
    }

    let n = freqs_hz.len();
    let mut mag_db = Vec::with_capacity(n);
    let mut raw_phase_deg = Vec::with_capacity(n);
    let mut min_dist = f64::INFINITY;

    for i in 0..n {
        let f = freqs_hz[i].to_f64();
        if !f.is_finite() || f < 0.0 || (i > 0 && f <= freqs_hz[i - 1].to_f64()) {
            return Err(SpectralError::InvalidParameter {
                message: "freqs_hz must be finite, non-negative, and strictly increasing".into(),
            });
        }

        let re = loop_gain[i].re.to_f64();
        let im = loop_gain[i].im.to_f64();
        if !re.is_finite() || !im.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "loop_gain values must be finite".into(),
            });
        }

        let mag = re.hypot(im);
        mag_db.push(20.0 * Elementary::log10(mag.max(1e-300)));
        raw_phase_deg.push(im.atan2(re) * (180.0 / PI));

        let dist = (1.0 + re).hypot(im);
        if dist < min_dist {
            min_dist = dist;
        }
    }

    let unwrapped_deg = unwrap_phase_deg(&raw_phase_deg);
    let mut gain_crossovers = Vec::new();
    let mut phase_crossovers = Vec::new();

    for i in 0..(n - 1) {
        let f0 = freqs_hz[i].to_f64();
        let f1 = freqs_hz[i + 1].to_f64();
        let g0 = mag_db[i];
        let g1 = mag_db[i + 1];
        let p0 = unwrapped_deg[i];
        let p1 = unwrapped_deg[i + 1];

        // Unity-gain (0 dB) crossing detection.
        if (g0 >= 0.0 && g1 < 0.0) || (g0 <= 0.0 && g1 > 0.0) {
            let denom = g1 - g0;
            let t = if denom.abs() > 1e-30 {
                (-g0 / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let fc = interp_log_freq(f0, f1, t);
            let pc = p0 + t * (p1 - p0);
            let pm = 180.0 + wrap_pm180_deg(pc);

            gain_crossovers.push(GainCrossover {
                freq_hz: F::from_f64(fc),
                phase_deg: F::from_f64(pc),
                phase_margin_deg: F::from_f64(pm),
            });
        }

        // Odd-multiple of 180 deg phase crossing detection: `phi = (2k + 1) * 180`.
        let k_lo = ((p0.min(p1) - 180.0) / 360.0).ceil() as i64;
        let k_hi = ((p0.max(p1) - 180.0) / 360.0).floor() as i64;

        if k_lo <= k_hi && (p1 - p0).abs() > 1e-12 {
            for k in k_lo..=k_hi {
                let target_deg = 180.0 + 360.0 * (k as f64);
                let t = (target_deg - p0) / (p1 - p0);
                if (0.0..=1.0).contains(&t) {
                    // Avoid double-counting an exact endpoint hit across adjacent intervals.
                    if t == 1.0 && i + 2 < n {
                        continue;
                    }

                    let fc = interp_log_freq(f0, f1, t);
                    let gc = g0 + t * (g1 - g0);
                    let gm = -gc;

                    phase_crossovers.push(PhaseCrossover {
                        freq_hz: F::from_f64(fc),
                        magnitude_db: F::from_f64(gc),
                        gain_margin_db: F::from_f64(gm),
                    });
                }
            }
        }
    }

    let worst_pm = gain_crossovers
        .iter()
        .min_by(|a, b| {
            a.phase_margin_deg
                .to_f64()
                .total_cmp(&b.phase_margin_deg.to_f64())
        })
        .copied();

    let worst_gm = phase_crossovers
        .iter()
        .min_by(|a, b| {
            a.gain_margin_db
                .to_f64()
                .total_cmp(&b.gain_margin_db.to_f64())
        })
        .copied();

    let peak_sensitivity_db = -20.0 * Elementary::log10(min_dist.max(1e-300));

    Ok(BodeMarginReport {
        phase_margin_deg: worst_pm.map(|c| c.phase_margin_deg),
        unity_gain_freq_hz: worst_pm.map(|c| c.freq_hz),
        phase_crossover_freq_hz: worst_gm.map(|c| c.freq_hz),
        gain_margin_db: worst_gm.map(|c| c.gain_margin_db),
        gain_crossovers,
        phase_crossovers,
        vector_margin: F::from_f64(min_dist),
        peak_sensitivity_db: F::from_f64(peak_sensitivity_db),
    })
}
