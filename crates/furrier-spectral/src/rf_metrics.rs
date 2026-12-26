//! RF Power Amplifier (PA) and digital modulator sign-off metrics (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`):
//!
//! - [`acpr`] / [`acpr_real`]: Adjacent Channel Power Ratio (`ACPR` / `ACLR`) with rectangular or
//!   Root-Raised-Cosine (`RRC`) channel integration masks.
//! - [`evm`]: Error Vector Magnitude (`RMS %`, `dB`, `Peak %`, `MER dB`) with optional optimal
//!   least-squares complex gain/phase alignment.
//! - [`papr_ccdf`] / [`papr_ccdf_real`]: Peak-to-Average Power Ratio (`PAPR`), crest factor, and
//!   empirical Complementary Cumulative Distribution Function (`CCDF` including `1%`, `0.1%`,
//!   `0.01%` percentiles).
//! - [`am_am_am_pm`]: Dynamic `AM–AM` gain compression (`P1dB` extraction) and `AM–PM` phase
//!   distortion curves.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

use broomstick_complex::Complex;
use broomstick_core::{Elementary, Float};

use crate::SpectralError;
use crate::psd::{Detrend, SpectrumScaling, WelchOptions, welch, welch_complex};
use crate::window::Window;

// ============================================================================
// ACPR / ACLR (Adjacent Channel Power Ratio / Leakage Ratio)
// ============================================================================

/// Frequency-domain channel integration mask for [`acpr`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ChannelFilterMask {
    /// Brick-wall rectangular integration across `[-bw/2, +bw/2]` around each channel center.
    #[default]
    Rectangular,

    /// Root-Raised-Cosine (`RRC`) matched channel receiver mask (power weight `|H_RRC(f)|^2` =
    /// Raised-Cosine response with excess-bandwidth `rolloff ∈ [0, 1]`).
    RootRaisedCosine {
        /// Excess-bandwidth roll-off factor `alpha ∈ [0.0, 1.0]` (e.g. `0.22` for WCDMA/5G).
        rolloff: f64,
    },
}

/// Configuration for [`acpr`] and [`acpr_real`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AcprOptions {
    /// Main channel integration bandwidth in Hz (`> 0`).
    pub main_bw_hz: f64,

    /// Adjacent channel center offset from carrier in Hz (`> 0`).
    pub adjacent_offset_hz: f64,

    /// Adjacent channel integration bandwidth in Hz (`> 0`, typically equal to `main_bw_hz`).
    pub adjacent_bw_hz: f64,

    /// Main channel carrier center frequency in Hz (`0.0` for complex baseband IQ).
    pub carrier_freq_hz: f64,

    /// Channel receiver integration mask (default [`ChannelFilterMask::Rectangular`]).
    pub mask: ChannelFilterMask,

    /// Optional Welch segment length (`None` chooses a high-resolution segment automatically).
    pub segment_len: Option<usize>,

    /// Spectral window used for PSD estimation (default [`Window::BlackmanHarris4`]).
    pub window: Window,
}

impl AcprOptions {
    /// Create an ACPR configuration for complex baseband IQ (`carrier_freq_hz = 0.0`) with
    /// matching main and adjacent channel bandwidth `channel_bw_hz` spaced by `adjacent_offset_hz`.
    #[must_use]
    pub const fn new(channel_bw_hz: f64, adjacent_offset_hz: f64) -> Self {
        Self {
            main_bw_hz: channel_bw_hz,
            adjacent_offset_hz,
            adjacent_bw_hz: channel_bw_hz,
            carrier_freq_hz: 0.0,
            mask: ChannelFilterMask::Rectangular,
            segment_len: None,
            window: Window::BlackmanHarris4,
        }
    }

    /// Set a separate adjacent channel bandwidth in Hz.
    #[must_use]
    #[inline]
    pub const fn with_adjacent_bw_hz(mut self, adjacent_bw_hz: f64) -> Self {
        self.adjacent_bw_hz = adjacent_bw_hz;
        self
    }

    /// Set the carrier center frequency in Hz (non-zero for real IF/RF waveforms).
    #[must_use]
    #[inline]
    pub const fn with_carrier_freq_hz(mut self, carrier_freq_hz: f64) -> Self {
        self.carrier_freq_hz = carrier_freq_hz;
        self
    }

    /// Select the channel integration filter mask (`Rectangular` or `RootRaisedCosine`).
    #[must_use]
    #[inline]
    pub const fn with_mask(mut self, mask: ChannelFilterMask) -> Self {
        self.mask = mask;
        self
    }

    /// Override the Welch PSD segment length.
    #[must_use]
    #[inline]
    pub const fn with_segment_len(mut self, segment_len: usize) -> Self {
        self.segment_len = Some(segment_len);
        self
    }

    /// Override the PSD taper window.
    #[must_use]
    #[inline]
    pub const fn with_window(mut self, window: Window) -> Self {
        self.window = window;
        self
    }
}

/// Adjacent Channel Power Ratio (`ACPR` / `ACLR`) report.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AcprReport {
    /// Integrated linear power in the main channel.
    pub main_power: f64,

    /// Integrated linear power in the lower adjacent channel (`carrier - offset`).
    pub lower_power: f64,

    /// Integrated linear power in the upper adjacent channel (`carrier + offset`).
    pub upper_power: f64,

    /// Main channel power in dB (`10 * log10(main_power)`).
    pub main_power_db: f64,

    /// Lower adjacent channel leakage ratio `10 * log10(lower_power / main_power)` in dBc.
    pub acpr_lower_dbc: f64,

    /// Upper adjacent channel leakage ratio `10 * log10(upper_power / main_power)` in dBc.
    pub acpr_upper_dbc: f64,

    /// Worse (larger / less negative) of `acpr_lower_dbc` and `acpr_upper_dbc` in dBc.
    pub worst_acpr_dbc: f64,
}

/// Compute Adjacent Channel Power Ratio (`ACPR` / `ACLR`) on a complex baseband IQ waveform.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `iq` is too short, `sample_rate_hz <= 0`,
/// channel bandwidths/offsets are invalid or exceed Nyquist, or main channel power is zero.
pub fn acpr<F: Float>(
    iq: &[Complex<F>],
    sample_rate_hz: f64,
    opts: &AcprOptions,
) -> Result<AcprReport, SpectralError> {
    validate_acpr_options(iq.len(), sample_rate_hz, opts, false)?;

    let seg_len = choose_acpr_segment_len(iq.len(), opts.segment_len);
    let w_opts = WelchOptions::new(seg_len)
        .with_window(opts.window)
        .with_detrend(Detrend::None)
        .with_scaling(SpectrumScaling::Density);

    let psd = welch_complex(iq, F::from_f64(sample_rate_hz), w_opts)?;
    let df = sample_rate_hz / (seg_len as f64);

    // Map FFT bin frequencies `[0, fs)` into signed baseband `[-fs/2, +fs/2)`.
    let half_fs = 0.5 * sample_rate_hz;
    let mut main_p = 0.0_f64;
    let mut lower_p = 0.0_f64;
    let mut upper_p = 0.0_f64;

    let f_c = opts.carrier_freq_hz;
    let f_lo = f_c - opts.adjacent_offset_hz;
    let f_hi = f_c + opts.adjacent_offset_hz;

    for (&f_raw, &p_val) in psd.freqs.iter().zip(psd.values.iter()) {
        let f_raw = f_raw.to_f64();
        let f = if f_raw >= half_fs {
            f_raw - sample_rate_hz
        } else {
            f_raw
        };

        let bin_p = p_val.to_f64() * df;
        main_p += bin_p * channel_mask_power_weight(f - f_c, opts.main_bw_hz, opts.mask);
        lower_p += bin_p * channel_mask_power_weight(f - f_lo, opts.adjacent_bw_hz, opts.mask);
        upper_p += bin_p * channel_mask_power_weight(f - f_hi, opts.adjacent_bw_hz, opts.mask);
    }

    finalize_acpr(main_p, lower_p, upper_p)
}

/// Compute Adjacent Channel Power Ratio (`ACPR` / `ACLR`) on a real IF/RF waveform centered at
/// `opts.carrier_freq_hz > 0`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is too short, `sample_rate_hz <= 0`,
/// channel bands cross DC or Nyquist, or main channel power is zero.
pub fn acpr_real<F: Float>(
    signal: &[F],
    sample_rate_hz: f64,
    opts: &AcprOptions,
) -> Result<AcprReport, SpectralError> {
    validate_acpr_options(signal.len(), sample_rate_hz, opts, true)?;

    let seg_len = choose_acpr_segment_len(signal.len(), opts.segment_len);
    let w_opts = WelchOptions::new(seg_len)
        .with_window(opts.window)
        .with_detrend(Detrend::None)
        .with_scaling(SpectrumScaling::Density);

    let psd = welch(signal, F::from_f64(sample_rate_hz), w_opts)?;
    let df = sample_rate_hz / (seg_len as f64);

    let mut main_p = 0.0_f64;
    let mut lower_p = 0.0_f64;
    let mut upper_p = 0.0_f64;

    let f_c = opts.carrier_freq_hz;
    let f_lo = f_c - opts.adjacent_offset_hz;
    let f_hi = f_c + opts.adjacent_offset_hz;

    for (&f, &p_val) in psd.freqs.iter().zip(psd.values.iter()) {
        let f = f.to_f64();
        let bin_p = p_val.to_f64() * df;
        main_p += bin_p * channel_mask_power_weight(f - f_c, opts.main_bw_hz, opts.mask);
        lower_p += bin_p * channel_mask_power_weight(f - f_lo, opts.adjacent_bw_hz, opts.mask);
        upper_p += bin_p * channel_mask_power_weight(f - f_hi, opts.adjacent_bw_hz, opts.mask);
    }

    finalize_acpr(main_p, lower_p, upper_p)
}

fn finalize_acpr(main_p: f64, lower_p: f64, upper_p: f64) -> Result<AcprReport, SpectralError> {
    if !main_p.is_finite() || main_p <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "main channel integrated power is zero or non-finite".into(),
        });
    }

    let acpr_lower_dbc = 10.0 * Elementary::log10((lower_p / main_p).max(1e-30));
    let acpr_upper_dbc = 10.0 * Elementary::log10((upper_p / main_p).max(1e-30));

    Ok(AcprReport {
        main_power: main_p,
        lower_power: lower_p,
        upper_power: upper_p,
        main_power_db: 10.0 * Elementary::log10(main_p),
        acpr_lower_dbc,
        acpr_upper_dbc,
        worst_acpr_dbc: acpr_lower_dbc.max(acpr_upper_dbc),
    })
}

fn channel_mask_power_weight(delta_f: f64, bw_hz: f64, mask: ChannelFilterMask) -> f64 {
    let af = delta_f.abs();
    let half_bw = 0.5 * bw_hz;

    match mask {
        ChannelFilterMask::Rectangular => {
            if af <= half_bw {
                1.0
            } else {
                0.0
            }
        }
        ChannelFilterMask::RootRaisedCosine { rolloff } => {
            let alpha = rolloff.clamp(0.0, 1.0);
            let f_pass = (1.0 - alpha) * half_bw;
            let f_stop = (1.0 + alpha) * half_bw;

            if af <= f_pass {
                1.0
            } else if af >= f_stop || alpha <= 1e-12 {
                0.0
            } else {
                let x = (af - f_pass) / (2.0 * alpha * half_bw);
                f64::midpoint(1.0, Elementary::cos(PI * x))
            }
        }
    }
}

fn choose_acpr_segment_len(len: usize, override_seg: Option<usize>) -> usize {
    if let Some(s) = override_seg {
        return s.min(len);
    }

    let mut seg = 1024usize.min(len);
    if seg >= 64 {
        seg = seg.next_power_of_two();
        if seg > len {
            seg /= 2;
        }
    }
    seg.max(16).min(len)
}

fn validate_acpr_options(
    len: usize,
    sample_rate_hz: f64,
    opts: &AcprOptions,
    is_real: bool,
) -> Result<(), SpectralError> {
    if len < 16 {
        return Err(SpectralError::InvalidParameter {
            message: "ACPR requires at least 16 samples".into(),
        });
    }

    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be finite and strictly positive".into(),
        });
    }

    if !opts.main_bw_hz.is_finite()
        || opts.main_bw_hz <= 0.0
        || !opts.adjacent_bw_hz.is_finite()
        || opts.adjacent_bw_hz <= 0.0
        || !opts.adjacent_offset_hz.is_finite()
        || opts.adjacent_offset_hz <= 0.0
        || !opts.carrier_freq_hz.is_finite()
    {
        return Err(SpectralError::InvalidParameter {
            message: "ACPR bandwidths, offset, and carrier frequency must be finite and valid"
                .into(),
        });
    }

    if let ChannelFilterMask::RootRaisedCosine { rolloff } = opts.mask
        && (!rolloff.is_finite() || !(0.0..=1.0).contains(&rolloff))
    {
        return Err(SpectralError::InvalidParameter {
            message: format!("RRC rolloff must lie in [0, 1], got {rolloff}"),
        });
    }

    let half_fs = 0.5 * sample_rate_hz;
    let adj_reach = opts.adjacent_offset_hz + 0.5 * opts.adjacent_bw_hz;

    if is_real {
        if opts.carrier_freq_hz - adj_reach < 0.0 || opts.carrier_freq_hz + adj_reach > half_fs {
            return Err(SpectralError::InvalidParameter {
                message: "real ACPR main/adjacent channels must lie inside [0, sample_rate_hz / 2]"
                    .into(),
            });
        }
    } else if opts.carrier_freq_hz.abs() + adj_reach > half_fs {
        return Err(SpectralError::InvalidParameter {
            message:
                "complex ACPR channels must lie inside [-sample_rate_hz / 2, +sample_rate_hz / 2]"
                    .into(),
        });
    }

    if let Some(s) = opts.segment_len
        && (s < 16 || s > len)
    {
        return Err(SpectralError::InvalidParameter {
            message: format!("segment_len must lie in [16, {len}], got {s}"),
        });
    }

    Ok(())
}

// ============================================================================
// EVM (Error Vector Magnitude) & MER (Modulation Error Ratio)
// ============================================================================

/// Configuration for [`evm`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EvmOptions {
    /// Apply optimal least-squares complex gain and phase equalization
    /// (`alpha = <rx, tx> / ||tx||^2`, `rx_eq = rx / alpha`) before measuring residual EVM
    /// (default `true`).
    pub equalize_gain_phase: bool,
}

impl Default for EvmOptions {
    fn default() -> Self {
        Self {
            equalize_gain_phase: true,
        }
    }
}

impl EvmOptions {
    /// Construct default EVM options (`equalize_gain_phase = true`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            equalize_gain_phase: true,
        }
    }

    /// Toggle least-squares complex gain/phase equalization.
    #[must_use]
    #[inline]
    pub const fn with_equalize_gain_phase(mut self, equalize: bool) -> Self {
        self.equalize_gain_phase = equalize;
        self
    }
}

/// Error Vector Magnitude (`EVM`) and Modulation Error Ratio (`MER`) report.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EvmReport {
    /// RMS Error Vector Magnitude as a linear ratio (`sqrt(sum |e_k|^2 / sum |tx_k|^2)`).
    pub rms_evm_linear: f64,

    /// RMS Error Vector Magnitude in percent (`100 * rms_evm_linear`).
    pub rms_evm_percent: f64,

    /// RMS Error Vector Magnitude in dB (`20 * log10(rms_evm_linear)`).
    pub rms_evm_db: f64,

    /// Peak single-symbol EVM normalized to RMS constellation amplitude, in percent.
    pub peak_evm_percent: f64,

    /// Modulation Error Ratio (`MER = -rms_evm_db`) in dB.
    pub mer_db: f64,

    /// Estimated bulk amplitude gain (`20 * log10(|alpha|)`) in dB (`0.0` when equalization is off).
    pub gain_offset_db: f64,

    /// Estimated bulk phase rotation (`arg(alpha)`) in degrees (`0.0` when equalization is off).
    pub phase_offset_deg: f64,
}

/// Compute Error Vector Magnitude (`EVM`) and Modulation Error Ratio (`MER`) comparing received
/// complex constellation symbols `rx` against ideal reference symbols `reference`.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `rx.len() != reference.len()`, or
/// [`SpectralError::InvalidParameter`] if slices are empty, contain non-finite values, or
/// `reference` has zero energy.
pub fn evm<F: Float>(
    rx: &[Complex<F>],
    reference: &[Complex<F>],
    opts: &EvmOptions,
) -> Result<EvmReport, SpectralError> {
    if rx.len() != reference.len() {
        return Err(SpectralError::LengthMismatch {
            expected: reference.len(),
            actual: rx.len(),
        });
    }

    if rx.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "evm requires at least one symbol".into(),
        });
    }

    let mut ref_power = 0.0_f64;
    let mut dot_re = 0.0_f64;
    let mut dot_im = 0.0_f64;

    for (r, t) in rx.iter().zip(reference.iter()) {
        let rr = r.re.to_f64();
        let ri = r.im.to_f64();
        let tr = t.re.to_f64();
        let ti = t.im.to_f64();

        if !rr.is_finite() || !ri.is_finite() || !tr.is_finite() || !ti.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "evm inputs contain non-finite symbols".into(),
            });
        }

        ref_power += tr * tr + ti * ti;
        // `<rx, tx> = sum rx * conj(tx)`
        dot_re += rr * tr + ri * ti;
        dot_im += ri * tr - rr * ti;
    }

    if ref_power <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "reference constellation has zero power".into(),
        });
    }

    let (inv_alpha_re, inv_alpha_im, gain_offset_db, phase_offset_deg) = if opts.equalize_gain_phase
    {
        let alpha_re = dot_re / ref_power;
        let alpha_im = dot_im / ref_power;
        let alpha_mag2 = alpha_re * alpha_re + alpha_im * alpha_im;

        if alpha_mag2 <= 1e-30 {
            return Err(SpectralError::InvalidParameter {
                message: "received symbols are orthogonal to reference (zero correlation)".into(),
            });
        }

        let gain_db = 10.0 * Elementary::log10(alpha_mag2);
        let phase_deg = Float::atan2(alpha_im, alpha_re) * (180.0 / PI);
        (
            alpha_re / alpha_mag2,
            -alpha_im / alpha_mag2,
            gain_db,
            phase_deg,
        )
    } else {
        (1.0, 0.0, 0.0, 0.0)
    };

    let mut err_power = 0.0_f64;
    let mut max_err2 = 0.0_f64;

    for (r, t) in rx.iter().zip(reference.iter()) {
        let rr = r.re.to_f64();
        let ri = r.im.to_f64();
        let eq_re = rr * inv_alpha_re - ri * inv_alpha_im;
        let eq_im = rr * inv_alpha_im + ri * inv_alpha_re;

        let dr = eq_re - t.re.to_f64();
        let di = eq_im - t.im.to_f64();
        let e2 = dr * dr + di * di;

        err_power += e2;
        max_err2 = max_err2.max(e2);
    }

    let rms_evm_linear = Elementary::sqrt(err_power / ref_power);
    let mean_ref_power = ref_power / (rx.len() as f64);
    let peak_evm_linear = Elementary::sqrt(max_err2 / mean_ref_power);
    let rms_evm_db = 20.0 * Elementary::log10(rms_evm_linear.max(1e-30));

    Ok(EvmReport {
        rms_evm_linear,
        rms_evm_percent: 100.0 * rms_evm_linear,
        rms_evm_db,
        peak_evm_percent: 100.0 * peak_evm_linear,
        mer_db: -rms_evm_db,
        gain_offset_db,
        phase_offset_deg,
    })
}

// ============================================================================
// PAPR & CCDF (Peak-to-Average Power Ratio & Complementary CDF)
// ============================================================================

/// One point `(threshold_db, probability)` on an empirical PAPR CCDF curve
/// `P(10*log10(|x|^2 / E[|x|^2]) > threshold_db)`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CcdfPoint {
    /// Instantaneous-to-average power threshold in dB (`>= 0`).
    pub threshold_db: f64,

    /// Empirical exceedance probability in `[0, 1]`.
    pub probability: f64,
}

/// Peak-to-Average Power Ratio (`PAPR`), crest factor, and `CCDF` statistics.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PaprReport {
    /// Average instantaneous power `E[|x|^2]`.
    pub avg_power: f64,

    /// Maximum instantaneous power `max |x|^2`.
    pub peak_power: f64,

    /// Peak-to-Average Power Ratio `10 * log10(peak_power / avg_power)` in dB.
    pub papr_db: f64,

    /// Linear crest factor `sqrt(peak_power / avg_power)`.
    pub crest_factor: f64,

    /// Instantaneous-to-average power ratio exceeded `1%` of the time (`CCDF = 1e-2`) in dB.
    pub papr_at_1pct_db: f64,

    /// Instantaneous-to-average power ratio exceeded `0.1%` of the time (`CCDF = 1e-3`) in dB.
    pub papr_at_0_1pct_db: f64,

    /// Instantaneous-to-average power ratio exceeded `0.01%` of the time (`CCDF = 1e-4`) in dB.
    pub papr_at_0_01pct_db: f64,

    /// Empirical CCDF curve sampled uniformly in dB across `[0, papr_db]`.
    pub ccdf: Vec<CcdfPoint>,
}

/// Compute `PAPR`, crest factor, and empirical `CCDF` on a complex IQ waveform.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `iq` is empty, contains non-finite values,
/// has zero power, or `ccdf_bins < 2`.
pub fn papr_ccdf<F: Float>(
    iq: &[Complex<F>],
    ccdf_bins: usize,
) -> Result<PaprReport, SpectralError> {
    if iq.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "papr_ccdf requires a non-empty waveform".into(),
        });
    }

    let mut powers = Vec::with_capacity(iq.len());
    for z in iq {
        let re = z.re.to_f64();
        let im = z.im.to_f64();
        if !re.is_finite() || !im.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "papr_ccdf input contains non-finite values".into(),
            });
        }
        powers.push(re * re + im * im);
    }

    papr_ccdf_from_powers(powers, ccdf_bins)
}

/// Compute `PAPR`, crest factor, and empirical `CCDF` on a real-valued waveform.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty, contains non-finite values,
/// has zero power, or `ccdf_bins < 2`.
pub fn papr_ccdf_real<F: Float>(
    signal: &[F],
    ccdf_bins: usize,
) -> Result<PaprReport, SpectralError> {
    if signal.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "papr_ccdf_real requires a non-empty waveform".into(),
        });
    }

    let mut powers = Vec::with_capacity(signal.len());
    for &x in signal {
        let v = x.to_f64();
        if !v.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "papr_ccdf_real input contains non-finite values".into(),
            });
        }
        powers.push(v * v);
    }

    papr_ccdf_from_powers(powers, ccdf_bins)
}

fn papr_ccdf_from_powers(
    mut powers: Vec<f64>,
    ccdf_bins: usize,
) -> Result<PaprReport, SpectralError> {
    if ccdf_bins < 2 {
        return Err(SpectralError::InvalidParameter {
            message: "ccdf_bins must be at least 2".into(),
        });
    }

    let n = powers.len();
    let avg_power: f64 = powers.iter().sum::<f64>() / (n as f64);

    if avg_power <= 0.0 || !avg_power.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "waveform average power must be strictly positive".into(),
        });
    }

    powers.sort_by(f64::total_cmp);
    let peak_power = powers[n - 1];
    let ratio_max = peak_power / avg_power;
    let papr_db = 10.0 * Elementary::log10(ratio_max.max(1.0));
    let crest_factor = Elementary::sqrt(ratio_max);

    let quantile_db = |exceed_prob: f64| -> f64 {
        let idx = Float::floor((1.0 - exceed_prob) * ((n - 1) as f64)) as usize;
        let idx = idx.min(n - 1);
        10.0 * Elementary::log10((powers[idx] / avg_power).max(1e-30))
    };

    let papr_at_1pct_db = quantile_db(0.01);
    let papr_at_0_1pct_db = quantile_db(0.001);
    let papr_at_0_01pct_db = quantile_db(0.0001);

    let mut ccdf = Vec::with_capacity(ccdf_bins);
    for i in 0..ccdf_bins {
        let th_db = papr_db * (i as f64) / ((ccdf_bins - 1) as f64);
        let th_lin = avg_power * Elementary::powf(10.0, 0.1 * th_db);

        // Count elements strictly greater than `th_lin` via binary search on sorted `powers`.
        let pos = powers.partition_point(|&p| p <= th_lin);
        let prob = ((n - pos) as f64) / (n as f64);

        ccdf.push(CcdfPoint {
            threshold_db: th_db,
            probability: prob,
        });
    }

    Ok(PaprReport {
        avg_power,
        peak_power,
        papr_db,
        crest_factor,
        papr_at_1pct_db,
        papr_at_0_1pct_db,
        papr_at_0_01pct_db,
        ccdf,
    })
}

// ============================================================================
// AM–AM & AM–PM Dynamic PA Compression Curves
// ============================================================================

/// Configuration for [`am_am_am_pm`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AmAmPmOptions {
    /// Number of input-power bins across the dynamic range (default `32`).
    pub num_bins: usize,

    /// Minimum input amplitude fraction relative to peak input amplitude included in the sweep
    /// (default `1e-3`, i.e. `-60 dB` below peak, avoiding division noise near zero crossings).
    pub min_input_rel_amp: f64,
}

impl Default for AmAmPmOptions {
    fn default() -> Self {
        Self {
            num_bins: 32,
            min_input_rel_amp: 1e-3,
        }
    }
}

impl AmAmPmOptions {
    /// Create default `AM–AM` / `AM–PM` curve options.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            num_bins: 32,
            min_input_rel_amp: 1e-3,
        }
    }

    /// Set the number of input-power sweep bins (`>= 4`).
    #[must_use]
    #[inline]
    pub const fn with_num_bins(mut self, num_bins: usize) -> Self {
        self.num_bins = num_bins;
        self
    }

    /// Set the minimum relative input amplitude threshold (`in (0, 0.5)`).
    #[must_use]
    #[inline]
    pub const fn with_min_input_rel_amp(mut self, min_input_rel_amp: f64) -> Self {
        self.min_input_rel_amp = min_input_rel_amp;
        self
    }
}

/// One binned point on a dynamic PA `AM–AM` / `AM–PM` transfer curve.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AmAmPmPoint {
    /// Mean input power `10 * log10(|x_in|^2)` in dB.
    pub pin_db: f64,

    /// Mean output power `10 * log10(|x_out|^2)` in dB.
    pub pout_db: f64,

    /// Instantaneous power gain `pout_db - pin_db` in dB.
    pub gain_db: f64,

    /// Relative phase distortion `arg(x_out * conj(x_in)) - phi_small_signal` in degrees.
    pub phase_shift_deg: f64,

    /// Number of waveform samples aggregated into this bin.
    pub sample_count: usize,
}

/// Dynamic PA `AM–AM` gain compression and `AM–PM` phase distortion report.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AmAmPmReport {
    /// Small-signal linear power gain estimated from the lowest populated input-power bins (dB).
    pub small_signal_gain_db: f64,

    /// Small-signal reference insertion phase in degrees.
    pub small_signal_phase_deg: f64,

    /// Input 1 dB compression point `IP1dB` (dB) if compression reaches 1 dB within the sweep.
    pub input_p1db_db: Option<f64>,

    /// Output 1 dB compression point `OP1dB` (dB) if compression reaches 1 dB within the sweep.
    pub output_p1db_db: Option<f64>,

    /// Maximum absolute `AM–PM` phase deviation across populated bins in degrees.
    pub max_am_pm_deg: f64,

    /// Populated `AM–AM` / `AM–PM` curve bins ordered by increasing `pin_db`.
    pub points: Vec<AmAmPmPoint>,
}

/// Extract dynamic `AM–AM` gain compression (`P1dB`) and `AM–PM` phase distortion curves from
/// aligned complex baseband input (`x_in`) and PA output (`x_out`) envelopes.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `x_in.len() != x_out.len()`, or
/// [`SpectralError::InvalidParameter`] if slices are too short, contain non-finite samples,
/// options are invalid, or fewer than 4 active input-power samples exceed `min_input_rel_amp`.
pub fn am_am_am_pm<F: Float>(
    x_in: &[Complex<F>],
    x_out: &[Complex<F>],
    opts: &AmAmPmOptions,
) -> Result<AmAmPmReport, SpectralError> {
    if x_in.len() != x_out.len() {
        return Err(SpectralError::LengthMismatch {
            expected: x_in.len(),
            actual: x_out.len(),
        });
    }

    if x_in.len() < 4 {
        return Err(SpectralError::InvalidParameter {
            message: "am_am_am_pm requires at least 4 samples".into(),
        });
    }

    if opts.num_bins < 4 {
        return Err(SpectralError::InvalidParameter {
            message: "num_bins must be at least 4".into(),
        });
    }

    if !opts.min_input_rel_amp.is_finite()
        || opts.min_input_rel_amp <= 0.0
        || opts.min_input_rel_amp >= 0.5
    {
        return Err(SpectralError::InvalidParameter {
            message: "min_input_rel_amp must lie strictly inside (0, 0.5)".into(),
        });
    }

    let mut max_pin = 0.0_f64;
    for (zi, zo) in x_in.iter().zip(x_out.iter()) {
        let ir = zi.re.to_f64();
        let ii = zi.im.to_f64();
        let or = zo.re.to_f64();
        let oi = zo.im.to_f64();

        if !ir.is_finite() || !ii.is_finite() || !or.is_finite() || !oi.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "am_am_am_pm inputs contain non-finite samples".into(),
            });
        }
        max_pin = max_pin.max(ir * ir + ii * ii);
    }

    if max_pin <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "input envelope has zero power".into(),
        });
    }

    let min_pin = max_pin * opts.min_input_rel_amp * opts.min_input_rel_amp;
    let mut active = Vec::with_capacity(x_in.len());

    for (zi, zo) in x_in.iter().zip(x_out.iter()) {
        let ir = zi.re.to_f64();
        let ii = zi.im.to_f64();
        let or = zo.re.to_f64();
        let oi = zo.im.to_f64();

        let pin = ir * ir + ii * ii;
        let pout = or * or + oi * oi;
        if pin < min_pin || pout <= 0.0 {
            continue;
        }

        // Complex gain ratio `x_out / x_in = (x_out * conj(x_in)) / |x_in|^2`.
        let cross_re = (or * ir + oi * ii) / pin;
        let cross_im = (oi * ir - or * ii) / pin;
        let pin_db = 10.0 * Elementary::log10(pin);
        let pout_db = 10.0 * Elementary::log10(pout);

        active.push((pin_db, pout_db, cross_re, cross_im));
    }

    if active.len() < 4 {
        return Err(SpectralError::InvalidParameter {
            message: "fewer than 4 active samples above min_input_rel_amp".into(),
        });
    }

    let pin_min_db = active.iter().map(|v| v.0).fold(f64::INFINITY, f64::min);
    let pin_max_db = active.iter().map(|v| v.0).fold(f64::NEG_INFINITY, f64::max);

    let span = (pin_max_db - pin_min_db).max(1e-9);
    let nb = opts.num_bins;

    let mut sum_pin = vec![0.0_f64; nb];
    let mut sum_pout = vec![0.0_f64; nb];
    let mut sum_cre = vec![0.0_f64; nb];
    let mut sum_cim = vec![0.0_f64; nb];
    let mut counts = vec![0usize; nb];

    for &(pin_db, pout_db, cre, cim) in &active {
        let idx = (((pin_db - pin_min_db) / span) * (nb as f64)) as usize;
        let idx = idx.min(nb - 1);

        sum_pin[idx] += pin_db;
        sum_pout[idx] += pout_db;
        sum_cre[idx] += cre;
        sum_cim[idx] += cim;
        counts[idx] += 1;
    }

    // Collect populated bins and compute raw phase before referencing to small-signal gain/phase.
    let mut raw_points = Vec::with_capacity(nb);
    for b in 0..nb {
        if counts[b] == 0 {
            continue;
        }

        let inv_c = 1.0 / (counts[b] as f64);
        let pin_db = sum_pin[b] * inv_c;
        let pout_db = sum_pout[b] * inv_c;
        let gain_db = pout_db - pin_db;
        let phase_deg = Float::atan2(sum_cim[b], sum_cre[b]) * (180.0 / PI);

        raw_points.push((pin_db, pout_db, gain_db, phase_deg, counts[b]));
    }

    // Small-signal reference from the lowest 2 populated bins (or first bin if sparse).
    let ref_bins = raw_points.len().min(2);
    let small_signal_gain_db: f64 =
        raw_points[..ref_bins].iter().map(|p| p.2).sum::<f64>() / (ref_bins as f64);

    // Circular mean for small-signal reference phase.
    let mut ref_c = 0.0_f64;
    let mut ref_s = 0.0_f64;
    for p in &raw_points[..ref_bins] {
        let rad = p.3 * (PI / 180.0);
        let (s, c) = Elementary::sin_cos(rad);
        ref_c += c;
        ref_s += s;
    }
    let small_signal_phase_deg = Float::atan2(ref_s, ref_c) * (180.0 / PI);

    let mut points = Vec::with_capacity(raw_points.len());
    let mut max_am_pm_deg = 0.0_f64;

    for (pin_db, pout_db, gain_db, phase_deg, sample_count) in raw_points {
        let mut dphi = phase_deg - small_signal_phase_deg;
        while dphi > 180.0 {
            dphi -= 360.0;
        }
        while dphi <= -180.0 {
            dphi += 360.0;
        }

        max_am_pm_deg = max_am_pm_deg.max(dphi.abs());
        points.push(AmAmPmPoint {
            pin_db,
            pout_db,
            gain_db,
            phase_shift_deg: dphi,
            sample_count,
        });
    }

    // Interpolate 1 dB compression point where gain drops 1.0 dB below `small_signal_gain_db`.
    let target_gain = small_signal_gain_db - 1.0;
    let mut input_p1db_db = None;
    let mut output_p1db_db = None;

    for pair in points.windows(2) {
        let p0 = pair[0];
        let p1 = pair[1];

        if p0.gain_db >= target_gain
            && p1.gain_db <= target_gain
            && (p0.gain_db - p1.gain_db).abs() > 1e-12
        {
            let frac = (p0.gain_db - target_gain) / (p0.gain_db - p1.gain_db);
            let ip1 = p0.pin_db + frac * (p1.pin_db - p0.pin_db);
            let op1 = ip1 + target_gain;
            input_p1db_db = Some(ip1);
            output_p1db_db = Some(op1);
            break;
        }
    }

    Ok(AmAmPmReport {
        small_signal_gain_db,
        small_signal_phase_deg,
        input_p1db_db,
        output_p1db_db,
        max_am_pm_deg,
        points,
    })
}
