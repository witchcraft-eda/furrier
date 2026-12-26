//! Causal, passive, Kramers–Kronig / Hilbert-consistent time-domain impulse extraction from
//! band-limited Touchstone `.sNp` frequency-domain S-parameter data (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`).
//!
//! Converts measured or EM-simulated `S(f_k)` samples into ripple-free, strictly causal
//! (`h[n] = 0` for `n < 0`), passive (`|H(f)| <= 1`) impulse responses ready for
//! [`crate::PartitionedConvolver`] (`UPOLS`) transient channel simulation, plus minimum-phase
//! vs. excess-phase (all-pass dispersion / propagation delay) separation.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{PI, TAU};

use broomstick_complex::Complex64;
use broomstick_core::{Elementary, Float};
use furrier_core::{Direction, FftWorkspace, NufftOptions, NufftPlan1D, RfftPlan, next_fast_len};

use crate::SpectralError;
use crate::cepstrum::minimum_phase_from_magnitude;
use crate::phase::unwrap_phase_in_place;

/// Configuration for [`extract_causal_impulse`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CausalImpulseOptions {
    /// Target time-domain sampling frequency in Hz (must exceed `2 * freqs_hz.last()`).
    pub sample_rate_hz: f64,

    /// Length of the extracted causal impulse response `h[0..impulse_len]` (`>= 16`).
    pub impulse_len: usize,

    /// Enforce frequency-domain passivity `|H(f)| <= 1.0` via alternating convex projection
    /// (default `true`).
    pub enforce_passivity: bool,

    /// Enforce strict time-domain causality `h[n] = 0` for `n < 0` via Kramers–Kronig / Hilbert
    /// projection (default `true`).
    pub enforce_causality: bool,

    /// Optional exact real DC response `S(0) ∈ R`.
    ///
    /// When `None`, extrapolates DC smoothly from the lowest two frequency points with zero
    /// imaginary part.
    pub dc_value: Option<f64>,

    /// Maximum number of alternating causal/passive projection iterations (default `24`).
    pub max_projection_iters: usize,
}

impl CausalImpulseOptions {
    /// Create a causal `.sNp` impulse extraction configuration for `sample_rate_hz` and output
    /// length `impulse_len`.
    #[must_use]
    pub const fn new(sample_rate_hz: f64, impulse_len: usize) -> Self {
        Self {
            sample_rate_hz,
            impulse_len,
            enforce_passivity: true,
            enforce_causality: true,
            dc_value: None,
            max_projection_iters: 24,
        }
    }

    /// Enable or disable frequency-domain passivity enforcement (`|H(f)| <= 1.0`).
    #[must_use]
    #[inline]
    pub const fn with_enforce_passivity(mut self, enforce_passivity: bool) -> Self {
        self.enforce_passivity = enforce_passivity;
        self
    }

    /// Enable or disable strict causal Hilbert projection (`h[n] = 0` for `n < 0`).
    #[must_use]
    #[inline]
    pub const fn with_enforce_causality(mut self, enforce_causality: bool) -> Self {
        self.enforce_causality = enforce_causality;
        self
    }

    /// Supply a known real DC response `S(0)`.
    #[must_use]
    #[inline]
    pub const fn with_dc_value(mut self, dc_value: f64) -> Self {
        self.dc_value = Some(dc_value);
        self
    }

    /// Set the alternating causal/passive projection iteration cap.
    #[must_use]
    #[inline]
    pub const fn with_max_projection_iters(mut self, max_projection_iters: usize) -> Self {
        self.max_projection_iters = max_projection_iters;
        self
    }
}

/// Extracted causal time-domain impulse response and Hilbert causality / passivity diagnostics.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CausalImpulseReport {
    /// Causal time-domain impulse response `h[0..impulse_len]` ready for
    /// [`crate::PartitionedConvolver`].
    pub impulse: Vec<f64>,

    /// Target sampling frequency in Hz.
    pub sample_rate_hz: f64,

    /// Pre-cursor energy fraction (`t < 0`) in the raw inverse transform before causal projection.
    pub raw_precursor_energy_ratio: f64,

    /// Pre-cursor energy fraction (`t < 0`) after causal projection (identically `0.0` when
    /// `enforce_causality` is enabled).
    pub causal_precursor_energy_ratio: f64,

    /// Worst-case input passivity violation `max_k max(0, |S_in(f_k)| - 1.0)`.
    pub max_passivity_violation: f64,

    /// Maximum frequency-domain magnitude `max_f |H(f)|` of the final extracted causal impulse
    /// evaluated on a dense frequency grid.
    pub max_output_magnitude: f64,

    /// Relative L2 discrepancy between the extracted impulse's frequency response and the
    /// (passivized) input `S(f)` across the measured frequency band `[freqs_hz[0], freqs_hz[last]]`.
    pub inband_rel_l2_error: f64,

    /// Estimated bulk propagation delay in samples from the in-band unwrapped phase slope.
    pub extracted_delay_samples: f64,
}

/// Separation of a causal impulse response `h` into its minimum-phase component `h_min` and
/// excess-phase (all-pass dispersion / propagation delay) component `h_excess`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MinimumExcessPhaseReport {
    /// Minimum-phase causal impulse response sharing `|H_min(f)| == |H(f)|`.
    pub minimum_phase: Vec<f64>,

    /// All-pass excess-phase impulse response satisfying `|H_excess(f)| ≈ 1` and
    /// `H_min * H_excess ≈ H`.
    pub excess_phase: Vec<f64>,

    /// Maximum magnitude deviation `max_f ||H_excess(f)| - 1.0|` across active frequency bins.
    pub max_allpass_ripple: f64,
}

/// Extract a causal, passive, Kramers–Kronig consistent time-domain impulse response `h[n]` from
/// band-limited frequency-domain S-parameter samples `(freqs_hz, s_param)`.
///
/// Steps:
/// 1. Interpolates `(magnitude, unwrapped phase)` smoothly onto a `4x` oversampled Hermitian FFT
///    grid, preserving linear propagation phase without chord sag.
/// 2. Extrapolates DC smoothly with real symmetry (`Im(S(0)) == 0`) and tapers smoothly from
///    `f_max` to Nyquist (`Im(S(f_nyq)) == 0`) using a raised-cosine window.
/// 3. Applies alternating convex projection between causal time-domain support
///    (`h[n] = 0` for `n < 0` and `n >= impulse_len`, guaranteeing Kramers–Kronig Hilbert
///    consistency) and the passive frequency-domain unit disk (`|H(f)| <= 1`).
///
/// ```rust
/// use core::f64::consts::TAU;
/// use furrier_core::Complex64;
/// use furrier_spectral::{CausalImpulseOptions, extract_causal_impulse};
///
/// // Ideal passive lossy transmission line: H(f) = exp(-a*f) * exp(-j*2*pi*f*tau).
/// let fs = 100.0e9_f64;
/// let tau = 12.0 / fs;
/// let freqs: Vec<f64> = (0..=128).map(|k| (k as f64) * 35.0e9 / 128.0).collect();
/// let s21: Vec<Complex64> = freqs
///     .iter()
///     .map(|&f| {
///         let atten = (-f / 40.0e9).exp();
///         let (s, c) = (-TAU * f * tau).sin_cos();
///         Complex64::new(atten * c, atten * s)
///     })
///     .collect();
///
/// let report = extract_causal_impulse(&freqs, &s21, &CausalImpulseOptions::new(fs, 128)).unwrap();
/// assert_eq!(report.causal_precursor_energy_ratio, 0.0);
/// assert!(report.max_output_magnitude <= 1.0 + 1e-6);
/// assert!(report.inband_rel_l2_error < 1e-2);
/// ```
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `freqs_hz.len() != s_param.len()`, or
/// [`SpectralError::InvalidParameter`] if fewer than 2 frequency points are given, frequencies
/// are not strictly increasing and finite in `[0, sample_rate_hz / 2)`, any S-parameter entry is
/// non-finite, or `impulse_len < 16`.
pub fn extract_causal_impulse(
    freqs_hz: &[f64],
    s_param: &[Complex64],
    opts: &CausalImpulseOptions,
) -> Result<CausalImpulseReport, SpectralError> {
    validate_snp_inputs(freqs_hz, s_param, opts)?;

    let fs = opts.sample_rate_hz;
    let nyq = 0.5 * fs;
    let imp_len = opts.impulse_len;
    let n_fft = next_fast_len(imp_len.saturating_mul(4).max(256));
    let bins = n_fft / 2 + 1;
    let df = fs / (n_fft as f64);

    // Track input passivity violations and prepare polar (magnitude, unwrapped phase) arrays.
    let n_in = freqs_hz.len();
    let mut in_mag = Vec::with_capacity(n_in);
    let mut in_phase = Vec::with_capacity(n_in);
    let mut max_passivity_violation = 0.0_f64;

    for &z in s_param {
        let mag = Float::hypot(z.re, z.im);
        if mag > 1.0 {
            max_passivity_violation = max_passivity_violation.max(mag - 1.0);
        }

        let clamped_mag = if opts.enforce_passivity && mag > 1.0 {
            1.0
        } else {
            mag
        };
        in_mag.push(clamped_mag);
        in_phase.push(Float::atan2(z.im, z.re));
    }

    unwrap_phase_in_place(&mut in_phase);

    // Estimate bulk propagation delay (samples) from linear regression of unwrapped phase vs. freq.
    let extracted_delay_samples = estimate_delay_samples(freqs_hz, &in_phase, fs);

    // Determine smooth real DC value and phase anchor.
    let dc_re = if let Some(dc) = opts.dc_value {
        if opts.enforce_passivity {
            dc.clamp(-1.0, 1.0)
        } else {
            dc
        }
    } else if freqs_hz[0] == 0.0 {
        let re0 = s_param[0].re;
        if opts.enforce_passivity {
            re0.clamp(-1.0, 1.0)
        } else {
            re0
        }
    } else {
        let slope = (s_param[1].re - s_param[0].re) / (freqs_hz[1] - freqs_hz[0]);
        let extrap = s_param[0].re - slope * freqs_hz[0];
        if opts.enforce_passivity {
            extrap.clamp(-1.0, 1.0)
        } else {
            extrap
        }
    };

    // Estimate upper-band phase slope for smooth Nyquist continuation.
    let f_min = freqs_hz[0];
    let f_max = freqs_hz[n_in - 1];
    let top_slope = if n_in >= 2 {
        let k0 = n_in.saturating_sub(4);
        let df_top = freqs_hz[n_in - 1] - freqs_hz[k0];
        if df_top > 0.0 {
            (in_phase[n_in - 1] - in_phase[k0]) / df_top
        } else {
            -TAU * extracted_delay_samples / fs
        }
    } else {
        -TAU * extracted_delay_samples / fs
    };

    // Build Hermitian one-sided spectrum on `0..=N_fft/2`.
    let mut spec = Vec::with_capacity(bins);
    let mut cursor = 0usize;

    for k in 0..bins {
        let f = (k as f64) * df;

        if k == 0 {
            spec.push(Complex64::new(dc_re, 0.0));
            continue;
        }

        if k == bins - 1 {
            // Nyquist bin must be strictly real for a real impulse response.
            let m_nyq = if f_max >= nyq * 0.999_999 {
                in_mag[n_in - 1]
            } else {
                0.0
            };
            let ph_nyq = in_phase[n_in - 1] + top_slope * (nyq - f_max);
            let sign = if Elementary::cos(ph_nyq) >= 0.0 {
                1.0
            } else {
                -1.0
            };
            spec.push(Complex64::new(sign * m_nyq, 0.0));
            continue;
        }

        if f < f_min {
            // Smooth real-symmetric interpolation between DC `(0, dc_re)` and `(f_min, s_param[0])`.
            let t = f / f_min;
            let re = dc_re + t * (s_param[0].re - dc_re);
            let im = t * s_param[0].im;
            let mut z = Complex64::new(re, im);

            if opts.enforce_passivity {
                let m = Float::hypot(z.re, z.im);
                if m > 1.0 {
                    z = Complex64::new(z.re / m, z.im / m);
                }
            }
            spec.push(z);
        } else if f <= f_max {
            while cursor + 2 < n_in && freqs_hz[cursor + 1] < f {
                cursor += 1;
            }

            let f0 = freqs_hz[cursor];
            let f1 = freqs_hz[cursor + 1];
            let t = ((f - f0) / (f1 - f0)).clamp(0.0, 1.0);

            let m0 = in_mag[cursor];
            let m1 = in_mag[cursor + 1];

            // Polar interpolation avoids chord sag when phase wraps rapidly; fall back to
            // rectangular when either endpoint is near a transmission zero.
            let z = if m0 > 1e-6 && m1 > 1e-6 {
                let mag = m0 + t * (m1 - m0);
                let ph = in_phase[cursor] + t * (in_phase[cursor + 1] - in_phase[cursor]);
                let (s, c) = Elementary::sin_cos(ph);
                Complex64::new(mag * c, mag * s)
            } else {
                let z0 = s_param[cursor];
                let z1 = s_param[cursor + 1];
                let mut zr =
                    Complex64::new(z0.re + t * (z1.re - z0.re), z0.im + t * (z1.im - z0.im));
                if opts.enforce_passivity {
                    let m = Float::hypot(zr.re, zr.im);
                    if m > 1.0 {
                        zr = Complex64::new(zr.re / m, zr.im / m);
                    }
                }
                zr
            };
            spec.push(z);
        } else {
            // Smooth raised-cosine roll-off from `f_max` to `nyq` preserving linear group delay.
            let span = (nyq - f_max).max(df);
            let u = ((f - f_max) / span).clamp(0.0, 1.0);
            let taper = f64::midpoint(1.0, Elementary::cos(PI * u));
            let mag = in_mag[n_in - 1] * taper;
            let ph = in_phase[n_in - 1] + top_slope * (f - f_max);
            let (s, c) = Elementary::sin_cos(ph);
            spec.push(Complex64::new(mag * c, mag * s));
        }
    }

    let rfft = RfftPlan::<f64>::new(n_fft)?;
    let mut ws = FftWorkspace::new();
    let mut h_buf = vec![0.0_f64; n_fft];
    rfft.inverse_normalized_with(&spec, &mut h_buf, &mut ws)?;

    // Measure raw pre-cursor energy fraction on negative time indices `n_fft/2 .. n_fft`.
    let total_raw_energy: f64 = h_buf.iter().map(|&v| v * v).sum();
    let precursor_raw_energy: f64 = h_buf[n_fft / 2..].iter().map(|&v| v * v).sum();
    let raw_precursor_energy_ratio = if total_raw_energy > 0.0 {
        precursor_raw_energy / total_raw_energy
    } else {
        0.0
    };

    let mut cur_spec = vec![Complex64::ZERO; rfft.spectrum_len()];

    // Enforce Kramers–Kronig causal time support (`h[n] = 0` for `n < 0` and `n >= imp_len`) and
    // passive frequency bound (`|H(f)| <= 1`) via alternating convex projection (POCS),
    // reusing `ws` and `cur_spec` with zero per-iteration heap allocations.
    if opts.enforce_causality {
        h_buf[imp_len..].fill(0.0);

        if opts.enforce_passivity {
            let max_iters = opts.max_projection_iters.max(1);

            for _ in 0..max_iters {
                rfft.forward_with(&h_buf, &mut cur_spec, &mut ws)?;
                let mut violated = false;

                for z in &mut cur_spec {
                    let m = Float::hypot(z.re, z.im);
                    if m > 1.0 + 1e-12 {
                        let inv_m = 1.0 / m;
                        z.re *= inv_m;
                        z.im *= inv_m;
                        violated = true;
                    }
                }

                if !violated {
                    break;
                }

                rfft.inverse_normalized_with(&cur_spec, &mut h_buf, &mut ws)?;
                h_buf[imp_len..].fill(0.0);
            }
        }
    }

    // Final exact passivity safety check on a 4x zero-padded FFT grid; if tiny causal-truncation
    // overshoot remains, apply uniform scalar normalization preserving exact causality & phase.
    rfft.forward_with(&h_buf, &mut cur_spec, &mut ws)?;
    let mut max_output_magnitude = cur_spec
        .iter()
        .map(|z| Float::hypot(z.re, z.im))
        .fold(0.0_f64, f64::max);

    if opts.enforce_passivity && max_output_magnitude > 1.0 + 1e-9 {
        let scale = 1.0 / max_output_magnitude;
        for v in &mut h_buf[..imp_len] {
            *v *= scale;
        }
        rfft.forward_with(&h_buf, &mut cur_spec, &mut ws)?;
        max_output_magnitude = cur_spec
            .iter()
            .map(|z| Float::hypot(z.re, z.im))
            .fold(0.0_f64, f64::max);
    }

    // Evaluate in-band relative L2 accuracy against the passivized input S-parameters at the
    // exact measured frequencies. Uses O((M + imp_len) log imp_len) NUFFT Type-2 evaluation when
    // `M * imp_len > 4096` and direct DTFT for tiny grids.
    let impulse = h_buf[..imp_len].to_vec();
    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;

    if freqs_hz.len().saturating_mul(imp_len) > 4096 {
        let nufft = NufftPlan1D::<f64>::new(imp_len, NufftOptions::new(1e-12))?;
        let x: Vec<f64> = freqs_hz.iter().map(|&f| TAU * f / fs).collect();
        let modes: Vec<Complex64> = impulse.iter().map(|&h| Complex64::new(h, 0.0)).collect();
        let mut eval = vec![Complex64::ZERO; freqs_hz.len()];
        nufft.type2_with(&x, &modes, &mut eval, Direction::Forward, &mut ws)?;

        let center = (imp_len / 2) as f64;
        for ((&xm, &u), (&z_in, &m_clamped)) in x
            .iter()
            .zip(eval.iter())
            .zip(s_param.iter().zip(in_mag.iter()))
        {
            let m_in = Float::hypot(z_in.re, z_in.im);
            let z_ref = if opts.enforce_passivity && m_in > 1.0 {
                Complex64::new(z_in.re * (m_clamped / m_in), z_in.im * (m_clamped / m_in))
            } else {
                z_in
            };

            let (s, c) = Elementary::sin_cos(-center * xm);
            let z_got = u * Complex64::new(c, s);
            let dr = z_got.re - z_ref.re;
            let di = z_got.im - z_ref.im;
            err2 += dr * dr + di * di;
            ref2 += z_ref.re * z_ref.re + z_ref.im * z_ref.im;
        }
    } else {
        for (&f, (&z_in, &m_clamped)) in freqs_hz.iter().zip(s_param.iter().zip(in_mag.iter())) {
            let m_in = Float::hypot(z_in.re, z_in.im);
            let z_ref = if opts.enforce_passivity && m_in > 1.0 {
                Complex64::new(z_in.re * (m_clamped / m_in), z_in.im * (m_clamped / m_in))
            } else {
                z_in
            };

            let z_got = eval_dtft_at(&impulse, f, fs);
            let dr = z_got.re - z_ref.re;
            let di = z_got.im - z_ref.im;
            err2 += dr * dr + di * di;
            ref2 += z_ref.re * z_ref.re + z_ref.im * z_ref.im;
        }
    }

    let inband_rel_l2_error = Elementary::sqrt(err2 / ref2.max(1e-30));

    let causal_precursor_energy_ratio = if opts.enforce_causality {
        0.0
    } else {
        raw_precursor_energy_ratio
    };

    Ok(CausalImpulseReport {
        impulse,
        sample_rate_hz: fs,
        raw_precursor_energy_ratio,
        causal_precursor_energy_ratio,
        max_passivity_violation,
        max_output_magnitude,
        inband_rel_l2_error,
        extracted_delay_samples,
    })
}

/// Decompose a causal impulse response `impulse` into its minimum-phase component `H_min` and
/// all-pass excess-phase (delay + dispersion) component `H_excess` such that
/// `H(f) = H_min(f) * H_excess(f)`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `impulse` is empty or contains non-finite values.
pub fn separate_minimum_and_excess_phase(
    impulse: &[f64],
) -> Result<MinimumExcessPhaseReport, SpectralError> {
    let n = impulse.len();
    if n == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "separate_minimum_and_excess_phase requires a non-empty impulse".into(),
        });
    }

    if impulse.iter().any(|v| !v.is_finite()) {
        return Err(SpectralError::InvalidParameter {
            message: "impulse response must contain only finite values".into(),
        });
    }

    let n_fft = next_fast_len(n.saturating_mul(4).max(64));
    let mut padded = vec![0.0_f64; n_fft];
    padded[..n].copy_from_slice(impulse);

    let rfft = RfftPlan::<f64>::new(n_fft)?;
    let spec = rfft.forward(&padded)?;
    let peak_mag = spec
        .iter()
        .map(|z| Float::hypot(z.re, z.im))
        .fold(0.0_f64, f64::max);
    let floor_mag = (peak_mag * 1e-9).max(1e-15);

    let mags: Vec<f64> = spec
        .iter()
        .map(|z| Float::hypot(z.re, z.im).max(floor_mag))
        .collect();

    let h_min_full = minimum_phase_from_magnitude(&mags, n_fft)?;
    let min_spec = rfft.forward(&h_min_full)?;

    let mut excess_spec = Vec::with_capacity(spec.len());
    let mut max_allpass_ripple = 0.0_f64;

    for (&z, &z_min) in spec.iter().zip(min_spec.iter()) {
        let m_min2 = z_min.re * z_min.re + z_min.im * z_min.im;
        let ratio = if m_min2 > 1e-30 {
            let inv = 1.0 / m_min2;
            Complex64::new(
                (z.re * z_min.re + z.im * z_min.im) * inv,
                (z.im * z_min.re - z.re * z_min.im) * inv,
            )
        } else {
            Complex64::new(1.0, 0.0)
        };

        if Float::hypot(z.re, z.im) > peak_mag * 1e-3 {
            max_allpass_ripple =
                max_allpass_ripple.max((Float::hypot(ratio.re, ratio.im) - 1.0).abs());
        }

        excess_spec.push(ratio);
    }

    let h_excess_full = rfft.inverse_normalized(&excess_spec)?;

    Ok(MinimumExcessPhaseReport {
        minimum_phase: h_min_full[..n].to_vec(),
        excess_phase: h_excess_full[..n].to_vec(),
        max_allpass_ripple,
    })
}

fn validate_snp_inputs(
    freqs_hz: &[f64],
    s_param: &[Complex64],
    opts: &CausalImpulseOptions,
) -> Result<(), SpectralError> {
    if freqs_hz.len() != s_param.len() {
        return Err(SpectralError::LengthMismatch {
            expected: freqs_hz.len(),
            actual: s_param.len(),
        });
    }

    if freqs_hz.len() < 2 {
        return Err(SpectralError::InvalidParameter {
            message: "extract_causal_impulse requires at least 2 frequency points".into(),
        });
    }

    if !opts.sample_rate_hz.is_finite() || opts.sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be finite and strictly positive".into(),
        });
    }

    if opts.impulse_len < 16 {
        return Err(SpectralError::InvalidParameter {
            message: "impulse_len must be at least 16".into(),
        });
    }

    let nyq = 0.5 * opts.sample_rate_hz;
    let mut prev = -1.0_f64;

    for (&f, &z) in freqs_hz.iter().zip(s_param.iter()) {
        if !f.is_finite() || f < 0.0 || f <= prev || f > nyq {
            return Err(SpectralError::InvalidParameter {
                message: format!("freqs_hz must be strictly increasing inside [0, {nyq}], got {f}"),
            });
        }

        if !z.re.is_finite() || !z.im.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "s_param contains non-finite values".into(),
            });
        }

        prev = f;
    }

    if let Some(dc) = opts.dc_value
        && !dc.is_finite()
    {
        return Err(SpectralError::InvalidParameter {
            message: "dc_value must be finite".into(),
        });
    }

    Ok(())
}

fn estimate_delay_samples(freqs_hz: &[f64], unwrapped_phase: &[f64], fs: f64) -> f64 {
    let n = freqs_hz.len() as f64;
    let mean_f: f64 = freqs_hz.iter().sum::<f64>() / n;
    let mean_p: f64 = unwrapped_phase.iter().sum::<f64>() / n;

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for (&f, &p) in freqs_hz.iter().zip(unwrapped_phase.iter()) {
        let df = f - mean_f;
        num += df * (p - mean_p);
        den += df * df;
    }

    if den > 0.0 {
        let dphi_df = num / den;
        (-dphi_df / TAU) * fs
    } else {
        0.0
    }
}

fn eval_dtft_at(impulse: &[f64], freq_hz: f64, fs: f64) -> Complex64 {
    let omega = -TAU * freq_hz / fs;
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;

    for (n, &h) in impulse.iter().enumerate() {
        let (s, c) = Elementary::sin_cos(omega * (n as f64));
        re += h * c;
        im += h * s;
    }

    Complex64::new(re, im)
}
