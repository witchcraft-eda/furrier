//! Single-carrier QAM packet stimulus, Gardner timing recovery, Costas carrier recovery,
//! and full baseband demodulation.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{FRAC_1_SQRT_2, PI, TAU};

use broomstick_complex::Complex;
use broomstick_core::Float;

use crate::SpectralError;
use crate::rf_metrics::{EvmOptions, EvmReport, evm};

use super::modulation::{Modulation, PrbsGenerator, rrc_taps};

/// Configuration for [`generate_qam_packet`] and [`demodulate_qam_packet`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QamPacketConfig {
    /// Payload constellation (e.g. [`Modulation::Qam16`], [`Modulation::Qam64`]).
    pub modulation: Modulation,

    /// Oversampling factor in samples per symbol (`>= 4`, must be even for mid-symbol Gardner).
    pub sps: usize,

    /// RRC excess-bandwidth roll-off factor `alpha ∈ (0, 1]` (default `0.25`).
    pub rrc_rolloff: f64,

    /// Half-span of the RRC pulse in symbols (default `8`, total taps `2 * span * sps + 1`).
    pub rrc_span_symbols: usize,

    /// Sample rate in Hz (`> 0`).
    pub sample_rate_hz: f64,

    /// Number of BPSK/QPSK synchronization preamble symbols prepended for frame/phase lock
    /// (default `64`).
    pub preamble_symbols: usize,

    /// Normalized Gardner timing loop bandwidth `Bn * Ts` (default `0.015`).
    pub timing_loop_bw: f64,

    /// Normalized Costas carrier loop bandwidth `Bn * Ts` (default `0.015`).
    pub carrier_loop_bw: f64,
}

impl QamPacketConfig {
    /// Create a default single-carrier QAM configuration (`sps = 4`, `rolloff = 0.25`,
    /// `span = 8`, `preamble = 64`).
    #[must_use]
    pub const fn new(modulation: Modulation, sample_rate_hz: f64) -> Self {
        Self {
            modulation,
            sps: 4,
            rrc_rolloff: 0.25,
            rrc_span_symbols: 8,
            sample_rate_hz,
            preamble_symbols: 64,
            timing_loop_bw: 0.015,
            carrier_loop_bw: 0.015,
        }
    }

    /// Set oversampling factor `sps >= 4` (even).
    #[must_use]
    #[inline]
    pub const fn with_sps(mut self, sps: usize) -> Self {
        self.sps = sps;
        self
    }

    /// Set RRC roll-off factor and symbol half-span.
    #[must_use]
    #[inline]
    pub const fn with_rrc(mut self, rolloff: f64, span_symbols: usize) -> Self {
        self.rrc_rolloff = rolloff;
        self.rrc_span_symbols = span_symbols;
        self
    }

    /// Set preamble length in symbols (`>= 16`).
    #[must_use]
    #[inline]
    pub const fn with_preamble_symbols(mut self, preamble_symbols: usize) -> Self {
        self.preamble_symbols = preamble_symbols;
        self
    }

    /// Set normalized Gardner timing and Costas carrier loop bandwidths (`Bn * Ts`).
    #[must_use]
    #[inline]
    pub const fn with_loop_bandwidths(mut self, timing_bw: f64, carrier_bw: f64) -> Self {
        self.timing_loop_bw = timing_bw;
        self.carrier_loop_bw = carrier_bw;
        self
    }

    /// Symbol rate in symbols/second (`sample_rate_hz / sps`).
    #[must_use]
    #[inline]
    pub fn symbol_rate_hz(&self) -> f64 {
        self.sample_rate_hz / (self.sps as f64)
    }
}

/// Generated single-carrier QAM baseband packet and ground-truth symbols/bits.
#[derive(Clone, Debug, PartialEq)]
pub struct QamPacket<F: Float> {
    /// Unit-average-power RRC pulse-shaped complex baseband waveform.
    pub samples: Vec<Complex<F>>,

    /// Known QPSK preamble symbols prepended before the payload.
    pub preamble_symbols: Vec<Complex<F>>,

    /// Ideal transmitted payload constellation symbols.
    pub payload_symbols: Vec<Complex<F>>,

    /// Ground-truth payload bits (`0` or `1`).
    pub payload_bits: Vec<u8>,
}

/// Demodulated single-carrier QAM packet report.
#[derive(Clone, Debug, PartialEq)]
pub struct QamDemodReport<F: Float> {
    /// Timing- and carrier-recovered payload symbols prior to slicing.
    pub equalized_symbols: Vec<Complex<F>>,

    /// Hard-sliced constellation symbols.
    pub decided_symbols: Vec<Complex<F>>,

    /// Demodulated payload bits (`0` or `1`).
    pub demodulated_bits: Vec<u8>,

    /// Demodulated packet-level EVM/MER against the transmitted reference symbols (or sliced
    /// decisions when reference symbols are not supplied).
    pub evm: EvmReport,

    /// Bit error rate (`0.0` when identical; `None` if reference bits were not provided).
    pub ber: Option<f64>,

    /// Estimated carrier frequency offset (`CFO`) in Hz.
    pub estimated_cfo_hz: f64,

    /// Estimated fractional timing offset in symbols (`[-0.5, 0.5]`).
    pub estimated_timing_offset_symbols: f64,
}

fn validate_qam_config(cfg: &QamPacketConfig) -> Result<(), SpectralError> {
    if !cfg.sample_rate_hz.is_finite() || cfg.sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "sample_rate_hz must be finite and positive, got {}",
                cfg.sample_rate_hz
            ),
        });
    }

    if cfg.sps < 4 || !cfg.sps.is_multiple_of(2) {
        return Err(SpectralError::InvalidParameter {
            message: format!("QAM sps must be even and >= 4, got {}", cfg.sps),
        });
    }

    if cfg.preamble_symbols < 16 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "QAM preamble_symbols must be >= 16, got {}",
                cfg.preamble_symbols
            ),
        });
    }

    if !cfg.timing_loop_bw.is_finite() || cfg.timing_loop_bw <= 0.0 || cfg.timing_loop_bw >= 0.25 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "timing_loop_bw must lie in (0, 0.25), got {}",
                cfg.timing_loop_bw
            ),
        });
    }

    if !cfg.carrier_loop_bw.is_finite() || cfg.carrier_loop_bw <= 0.0 || cfg.carrier_loop_bw >= 0.25
    {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "carrier_loop_bw must lie in (0, 0.25), got {}",
                cfg.carrier_loop_bw
            ),
        });
    }

    let _ = rrc_taps::<f64>(cfg.sps, cfg.rrc_rolloff, cfg.rrc_span_symbols)?;

    Ok(())
}

/// Generate a deterministic single-carrier RRC-shaped QAM baseband packet with a known QPSK
/// synchronization preamble and unit average sample power.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `cfg` is invalid or `num_payload_symbols == 0`.
pub fn generate_qam_packet<F: Float>(
    cfg: &QamPacketConfig,
    seed: u64,
    num_payload_symbols: usize,
) -> Result<QamPacket<F>, SpectralError> {
    validate_qam_config(cfg)?;

    if num_payload_symbols == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "num_payload_symbols must be >= 1".into(),
        });
    }

    let mut prbs = PrbsGenerator::new(seed);
    let pre_bits = prbs.next_bits(cfg.preamble_symbols * 2);
    let preamble_symbols = Modulation::Qpsk.map_bits::<F>(&pre_bits)?;

    let payload_bits = prbs.next_bits(num_payload_symbols * cfg.modulation.bits_per_symbol());
    let payload_symbols = cfg.modulation.map_bits::<F>(&payload_bits)?;

    // Prepend guard ramp symbols so timing loop converges cleanly before preamble correlation.
    let guard_syms = cfg.rrc_span_symbols + 16;
    let guard_bits = prbs.next_bits(guard_syms * 2);
    let guard_symbols = Modulation::Qpsk.map_bits::<F>(&guard_bits)?;

    let mut all_syms = Vec::with_capacity(
        guard_syms + preamble_symbols.len() + payload_symbols.len() + guard_syms,
    );
    all_syms.extend_from_slice(&guard_symbols);
    all_syms.extend_from_slice(&preamble_symbols);
    all_syms.extend_from_slice(&payload_symbols);
    all_syms.extend_from_slice(&guard_symbols);

    let taps = rrc_taps::<f64>(cfg.sps, cfg.rrc_rolloff, cfg.rrc_span_symbols)?;
    let tx_gain = (cfg.sps as f64).sqrt();
    let half_taps = taps.len() / 2;
    let total_samples = all_syms.len() * cfg.sps;
    let mut samples = vec![Complex::new(F::ZERO, F::ZERO); total_samples];

    // Direct sparse pulse-shaping convolution (only non-zero at symbol instants k * sps).
    for (k, &sym) in all_syms.iter().enumerate() {
        let sr = sym.re.to_f64() * tx_gain;
        let si = sym.im.to_f64() * tx_gain;
        let center = (k * cfg.sps) as isize;

        for (t_idx, &h) in taps.iter().enumerate() {
            let dst = center + (t_idx as isize) - (half_taps as isize);

            if dst >= 0 && (dst as usize) < total_samples {
                let slot = &mut samples[dst as usize];
                *slot = Complex::new(
                    F::from_f64(slot.re.to_f64() + sr * h),
                    F::from_f64(slot.im.to_f64() + si * h),
                );
            }
        }
    }

    Ok(QamPacket {
        samples,
        preamble_symbols,
        payload_symbols,
        payload_bits,
    })
}

#[inline]
fn sinc_interp_complex(samples: &[Complex<f64>], t: f64) -> Complex<f64> {
    // 24-tap Blackman-windowed sinc fractional interpolator (<-80 dB distortion even at sps = 4).
    const HALF_TAPS: isize = 12;
    let n = samples.len();
    let center = t.floor() as isize;
    let mu = t - (center as f64);

    if mu.abs() < 1e-12 {
        return samples[center.clamp(0, (n - 1) as isize) as usize];
    }

    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    let mut w_sum = 0.0_f64;
    let span = HALF_TAPS as f64;

    // `sin(pi * (mu - k)) = (-1)^k * sin(pi * mu)` and `cos(pi * (mu - k) / span)` advances via
    // a single phasor recurrence (2 trig calls total instead of 72 per interpolated symbol).
    let sin_pi_mu = (PI * mu).sin();
    let k_start = 1 - HALF_TAPS;
    let mut sign = if (k_start & 1) == 0 { 1.0 } else { -1.0 };
    let arg0 = PI * (mu - (k_start as f64)) / span;
    let (mut s_arg, mut c_arg) = arg0.sin_cos();
    let step = -PI / span;
    let (s_step, c_step) = step.sin_cos();

    for k in k_start..=HALF_TAPS {
        let x = mu - (k as f64);
        let pi_x = PI * x;
        let sinc = if pi_x.abs() < 1e-12 {
            1.0
        } else {
            (sign * sin_pi_mu) / pi_x
        };
        let cos_2arg = 2.0 * c_arg * c_arg - 1.0;
        let win = 0.42 + 0.5 * c_arg + 0.08 * cos_2arg;
        let w = sinc * win;
        let idx = (center + k).clamp(0, (n - 1) as isize) as usize;
        let s = samples[idx];

        re += w * s.re;
        im += w * s.im;
        w_sum += w;

        sign = -sign;
        let next_c = c_arg * c_step - s_arg * s_step;
        let next_s = s_arg * c_step + c_arg * s_step;
        c_arg = next_c;
        s_arg = next_s;
    }

    let inv = if w_sum.abs() > 1e-12 {
        1.0 / w_sum
    } else {
        1.0
    };

    Complex::new(re * inv, im * inv)
}

/// Apply cubic-Lagrange fractional-delay **Gardner timing recovery** to a matched-filtered
/// complex stream at `sps >= 4` samples per symbol.
///
/// Returns `(recovered_symbols, estimated_fractional_offset_symbols)`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `sps < 4`, `samples` is too short, or
/// `loop_bw` is not in `(0, 0.25)`.
pub fn gardner_timing_recovery<F: Float>(
    samples: &[Complex<F>],
    sps: usize,
    loop_bw: f64,
) -> Result<(Vec<Complex<F>>, f64), SpectralError> {
    if sps < 4 || !sps.is_multiple_of(2) {
        return Err(SpectralError::InvalidParameter {
            message: format!("gardner_timing_recovery requires even sps >= 4, got {sps}"),
        });
    }

    if !loop_bw.is_finite() || loop_bw <= 0.0 || loop_bw >= 0.25 {
        return Err(SpectralError::InvalidParameter {
            message: format!("loop_bw must lie in (0, 0.25), got {loop_bw}"),
        });
    }

    if samples.len() < 4 * sps {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "gardner_timing_recovery requires at least {} samples, got {}",
                4 * sps,
                samples.len()
            ),
        });
    }

    let sig: Vec<Complex<f64>> = samples
        .iter()
        .map(|c| Complex::new(c.re.to_f64(), c.im.to_f64()))
        .collect();
    let avg_pow = (sig.iter().map(|c| c.norm_sqr()).sum::<f64>() / (sig.len() as f64)).max(1e-12);
    let sps_f = sps as f64;

    // 1. Oerder–Meyr blind square-law cyclostationary timing initializer (instantaneous,
    // carrier-phase and CFO invariant): E[|y[n]|^2] peaks at symbol instants n = k*sps + tau_0,
    // so Z = sum |y[n]|^2 exp(-j 2*pi*n / sps) has arg(Z) = -2*pi*tau_0 / sps.
    let init_len = sig.len().min(sps * 2048);
    let mut om_re = 0.0_f64;
    let mut om_im = 0.0_f64;

    for (n, c) in sig.iter().take(init_len).enumerate() {
        let p = c.norm_sqr();
        let angle = -TAU * ((n % sps) as f64) / sps_f;
        let (sn, cs) = angle.sin_cos();
        om_re += p * cs;
        om_im += p * sn;
    }

    let tau0_samples = if (om_re * om_re + om_im * om_im) > 1e-24 {
        -(sps_f / TAU) * om_im.atan2(om_re)
    } else {
        0.0
    };

    // 2. 2nd-order PI Gardner timing tracking loop (critically damped zeta = 0.707, scaled to
    // samples) running from the Oerder–Meyr lock point.
    let zeta = FRAC_1_SQRT_2;
    let kd = 2.0_f64;
    let theta_n = loop_bw / (zeta + 1.0 / (4.0 * zeta));
    let denom = 1.0 + 2.0 * zeta * theta_n + theta_n * theta_n;
    let kp = sps_f * (4.0 * zeta * theta_n) / (kd * denom);
    let ki = sps_f * (4.0 * theta_n * theta_n) / (kd * denom);

    let half_sps = 0.5 * sps_f;
    let start_t = if sps_f + tau0_samples >= half_sps + 1.0 {
        sps_f + tau0_samples
    } else {
        2.0 * sps_f + tau0_samples
    };
    let mut t = start_t;
    let mut integrator = 0.0_f64;
    let mut prev = sinc_interp_complex(&sig, (start_t - sps_f).max(0.0));
    let mut symbols = Vec::with_capacity(samples.len() / sps);
    let mut frac_accum = 0.0_f64;
    let mut frac_count = 0_usize;

    while t + 4.0 < (sig.len() as f64) {
        let mid = sinc_interp_complex(&sig, t - half_sps);
        let curr = sinc_interp_complex(&sig, t);
        symbols.push(Complex::new(F::from_f64(curr.re), F::from_f64(curr.im)));

        // Gardner TED: Re{ (y[k] - y[k-1]) * conj(y[k - 1/2]) } normalized by average power.
        // Note: positive error when sampling late -> decrease step to pull sampling instant earlier.
        let diff = curr - prev;
        let ted = (diff.re * mid.re + diff.im * mid.im) / avg_pow;

        integrator = (integrator - ki * ted).clamp(-0.05 * sps_f, 0.05 * sps_f);
        let adj = (-kp * ted + integrator).clamp(-0.25 * sps_f, 0.25 * sps_f);

        if symbols.len() > 16 {
            let phase_rem = (t / sps_f) - (t / sps_f).round();
            frac_accum += phase_rem;
            frac_count += 1;
        }

        prev = curr;
        t += sps_f + adj;
    }

    let est_offset = if frac_count > 0 {
        frac_accum / (frac_count as f64)
    } else {
        0.0
    };

    Ok((symbols, est_offset))
}

/// Apply a decision-directed 2nd-order **Costas carrier recovery loop** to symbol-rate complex
/// samples `symbols`, seeded with initial carrier frequency `init_omega_rad_per_sym` and phase
/// `init_phase_rad`.
///
/// Returns `(corrected_symbols, final_omega_rad_per_sym)`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `loop_bw` is not in `(0, 0.25)` or `symbols`
/// is empty.
pub fn costas_carrier_recovery<F: Float>(
    symbols: &[Complex<F>],
    modulation: Modulation,
    loop_bw: f64,
    init_omega_rad_per_sym: f64,
    init_phase_rad: f64,
) -> Result<(Vec<Complex<F>>, f64), SpectralError> {
    if symbols.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "costas_carrier_recovery requires non-empty symbols".into(),
        });
    }

    if !loop_bw.is_finite() || loop_bw <= 0.0 || loop_bw >= 0.25 {
        return Err(SpectralError::InvalidParameter {
            message: format!("loop_bw must lie in (0, 0.25), got {loop_bw}"),
        });
    }

    let zeta = FRAC_1_SQRT_2;
    let theta_n = loop_bw / (zeta + 1.0 / (4.0 * zeta));
    let denom = 1.0 + 2.0 * zeta * theta_n + theta_n * theta_n;
    let kp = (4.0 * zeta * theta_n) / denom;
    let ki = (4.0 * theta_n * theta_n) / denom;

    let mut phase = init_phase_rad;
    let mut omega = init_omega_rad_per_sym;
    let mut out = Vec::with_capacity(symbols.len());
    let avg_start = symbols.len() / 2;
    let mut omega_sum = 0.0_f64;
    let mut omega_cnt = 0_usize;

    for (idx, &sym) in symbols.iter().enumerate() {
        let (sin_p, cos_p) = phase.sin_cos();
        let sr = sym.re.to_f64();
        let si = sym.im.to_f64();
        let rot = Complex::new(sr * cos_p + si * sin_p, -sr * sin_p + si * cos_p);
        out.push(Complex::new(F::from_f64(rot.re), F::from_f64(rot.im)));

        let dec = modulation.slice_symbol_hard(Complex::new(rot.re, rot.im));
        let dec_pow = dec.norm_sqr().max(1e-12);
        // Decision-directed phase error Im(rot * conj(dec)) / |dec|^2.
        let err = (rot.im * dec.re - rot.re * dec.im) / dec_pow;

        omega += ki * err;
        phase += omega + kp * err;

        if idx >= avg_start {
            omega_sum += omega;
            omega_cnt += 1;
        }

        if phase > PI {
            phase -= TAU;
        } else if phase < -PI {
            phase += TAU;
        }
    }

    let avg_omega = if omega_cnt > 0 {
        omega_sum / (omega_cnt as f64)
    } else {
        omega
    };

    Ok((out, avg_omega))
}

/// Demodulate a single-carrier QAM baseband packet through RRC matched filtering, Gardner timing
/// recovery, preamble synchronization (resolving frame start, CFO, and 90° phase ambiguity),
/// Costas carrier tracking, and constellation slicing.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if configuration or inputs are invalid, or if the
/// received stream is too short to locate the preamble and payload.
pub fn demodulate_qam_packet<F: Float>(
    samples: &[Complex<F>],
    cfg: &QamPacketConfig,
    preamble: &[Complex<F>],
    num_payload_symbols: usize,
    reference_symbols: Option<&[Complex<F>]>,
    reference_bits: Option<&[u8]>,
) -> Result<QamDemodReport<F>, SpectralError> {
    validate_qam_config(cfg)?;

    if preamble.len() != cfg.preamble_symbols {
        return Err(SpectralError::LengthMismatch {
            expected: cfg.preamble_symbols,
            actual: preamble.len(),
        });
    }

    if num_payload_symbols == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "num_payload_symbols must be >= 1".into(),
        });
    }

    for &c in samples {
        if !c.re.to_f64().is_finite() || !c.im.to_f64().is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "demodulate_qam_packet samples must be finite".into(),
            });
        }
    }

    // 1. RRC matched filter scaled by 1 / sqrt(sps) so TX+RX peak gain = 1.0.
    let taps = rrc_taps::<f64>(cfg.sps, cfg.rrc_rolloff, cfg.rrc_span_symbols)?;
    let rx_scale = 1.0 / (cfg.sps as f64).sqrt();
    let half = taps.len() / 2;
    let n = samples.len();
    let mut matched = vec![Complex::new(F::ZERO, F::ZERO); n];

    for (i, dst) in matched.iter_mut().enumerate() {
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;

        for (k, &h) in taps.iter().enumerate() {
            let src = (i as isize) + (k as isize) - (half as isize);

            if src >= 0 && (src as usize) < n {
                let s = samples[src as usize];
                re += s.re.to_f64() * h;
                im += s.im.to_f64() * h;
            }
        }

        *dst = Complex::new(F::from_f64(re * rx_scale), F::from_f64(im * rx_scale));
    }

    // 2. Carrier-independent Gardner timing recovery.
    let (sym_stream, timing_offset) =
        gardner_timing_recovery(&matched, cfg.sps, cfg.timing_loop_bw)?;
    let pre_len = preamble.len();

    if sym_stream.len() < pre_len + num_payload_symbols {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "recovered {} symbols, fewer than preamble ({pre_len}) + payload ({num_payload_symbols})",
                sym_stream.len()
            ),
        });
    }

    // 3. CFO-robust differential preamble correlation to locate exact frame start.
    let pre_diff: Vec<Complex<f64>> = (1..pre_len)
        .map(|k| {
            let a = Complex::new(preamble[k].re.to_f64(), preamble[k].im.to_f64());
            let b = Complex::new(preamble[k - 1].re.to_f64(), preamble[k - 1].im.to_f64());
            a * b.conj()
        })
        .collect();

    let max_start = sym_stream.len() - (pre_len + num_payload_symbols);
    let mut best_start = 0_usize;
    let mut best_metric = -1.0_f64;
    let mut best_diff_sum = Complex::new(1.0, 0.0);

    for start in 0..=max_start {
        let mut acc = Complex::new(0.0, 0.0);
        let mut energy = 0.0_f64;

        for (k, &pd) in pre_diff.iter().enumerate() {
            let a = Complex::new(
                sym_stream[start + k + 1].re.to_f64(),
                sym_stream[start + k + 1].im.to_f64(),
            );
            let b = Complex::new(
                sym_stream[start + k].re.to_f64(),
                sym_stream[start + k].im.to_f64(),
            );
            let sd = a * b.conj();
            acc += sd * pd.conj();
            energy += sd.norm_sqr();
        }

        let metric = acc.norm_sqr() / energy.max(1e-18);

        if metric > best_metric {
            best_metric = metric;
            best_start = start;
            best_diff_sum = acc;
        }
    }

    // Coarse CFO (rad/symbol) from lag-1 differential preamble phase, then refined to the
    // Cramér–Rao bound via unweighted least-squares slope of the unwrapped de-rotated preamble
    // phase error (resolving both CFO and all 4 carrier phase quadrants unambiguously).
    let mut omega_init = best_diff_sum.im.atan2(best_diff_sum.re);
    let mut phase_at_pre_start = 0.0_f64;

    // Two iterations of residual phase linear regression remove any initial coarse-CFO bias.
    for _ in 0..2 {
        let mut unwrapped = Vec::with_capacity(pre_len);
        let mut prev_phi = 0.0_f64;

        for (k, &p) in preamble.iter().enumerate() {
            let y = Complex::new(
                sym_stream[best_start + k].re.to_f64(),
                sym_stream[best_start + k].im.to_f64(),
            );
            let pc = Complex::new(p.re.to_f64(), p.im.to_f64());
            let angle = phase_at_pre_start + omega_init * (k as f64);
            let (s, c) = angle.sin_cos();
            let derot = Complex::new(y.re * c + y.im * s, -y.re * s + y.im * c);
            let prod = derot * pc.conj();
            let mut phi = prod.im.atan2(prod.re);

            if k > 0 {
                let mut diff = phi - prev_phi;
                while diff > PI {
                    diff -= TAU;
                }
                while diff < -PI {
                    diff += TAU;
                }
                phi = prev_phi + diff;
            }

            prev_phi = phi;
            unwrapped.push(phi);
        }

        let lf = pre_len as f64;
        let mean_k = 0.5 * (lf - 1.0);
        let mean_phi = unwrapped.iter().sum::<f64>() / lf;
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;

        for (k, &phi) in unwrapped.iter().enumerate() {
            let dk = (k as f64) - mean_k;
            num += dk * (phi - mean_phi);
            den += dk * dk;
        }

        let d_omega = if den > 0.0 { num / den } else { 0.0 };
        let d_phase0 = mean_phi - d_omega * mean_k;
        omega_init += d_omega;
        phase_at_pre_start += d_phase0;
    }

    let phase_at_payload = phase_at_pre_start + omega_init * (pre_len as f64);

    // 4. Costas carrier tracking across payload symbols.
    let payload_slice =
        &sym_stream[best_start + pre_len..best_start + pre_len + num_payload_symbols];
    let (equalized_symbols, final_omega) = costas_carrier_recovery(
        payload_slice,
        cfg.modulation,
        cfg.carrier_loop_bw,
        omega_init,
        phase_at_payload,
    )?;

    // 5. Slice constellation & compute EVM / BER.
    let mut decided_symbols = Vec::with_capacity(num_payload_symbols);
    let mut demodulated_bits =
        Vec::with_capacity(num_payload_symbols * cfg.modulation.bits_per_symbol());

    for &sym in &equalized_symbols {
        let dec = cfg.modulation.slice_symbol_into(sym, &mut demodulated_bits);
        decided_symbols.push(dec);
    }

    let evm_ref = reference_symbols.unwrap_or(&decided_symbols);
    let evm_report = evm(&equalized_symbols, evm_ref, &EvmOptions::new())?;

    let ber = if let Some(ref_bits) = reference_bits {
        if ref_bits.len() != demodulated_bits.len() {
            return Err(SpectralError::LengthMismatch {
                expected: ref_bits.len(),
                actual: demodulated_bits.len(),
            });
        }

        let errs = ref_bits
            .iter()
            .zip(demodulated_bits.iter())
            .filter(|&(&a, &b)| (a & 1) != (b & 1))
            .count();

        Some((errs as f64) / (ref_bits.len() as f64))
    } else {
        None
    };

    let estimated_cfo_hz = (final_omega / TAU) * cfg.symbol_rate_hz();

    Ok(QamDemodReport {
        equalized_symbols,
        decided_symbols,
        demodulated_bits,
        evm: evm_report,
        ber,
        estimated_cfo_hz,
        estimated_timing_offset_symbols: timing_offset,
    })
}
