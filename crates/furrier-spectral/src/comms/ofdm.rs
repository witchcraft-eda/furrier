//! Wi-Fi-class OFDM packet generation, Moose CFO recovery, LS channel equalization,
//! and pilot CPE tracking.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{FRAC_1_SQRT_2, PI, TAU};

use broomstick_complex::Complex;
use broomstick_core::Float;
use furrier_core::{FftPlan, FftWorkspace};

use crate::SpectralError;
use crate::rf_metrics::{EvmOptions, EvmReport, evm};

use super::modulation::{Modulation, PrbsGenerator};

/// Configuration for [`generate_ofdm_packet`] and [`demodulate_ofdm_packet`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OfdmConfig {
    /// IFFT/FFT length `N` (e.g. `64` for 20 MHz 802.11a/g).
    pub fft_len: usize,

    /// Cyclic prefix length in samples (e.g. `16` for 802.11a/g).
    pub cp_len: usize,

    /// Active signed data subcarrier indices in `[-fft_len/2 + 1, fft_len/2 - 1]`.
    pub data_subcarriers: Vec<isize>,

    /// Active signed pilot subcarrier indices (disjoint from `data_subcarriers`).
    pub pilot_subcarriers: Vec<isize>,

    /// Data subcarrier constellation.
    pub modulation: Modulation,

    /// Baseband sample rate in Hz (`> 0`).
    pub sample_rate_hz: f64,
}

impl OfdmConfig {
    /// IEEE 802.11a/g 20 MHz OFDM preset: `64`-point FFT, `16`-sample cyclic prefix, `48` data
    /// subcarriers (`±1..=±26` excluding pilots), and `4` pilot subcarriers (`-21, -7, +7, +21`).
    #[must_use]
    pub fn wifi_20mhz(modulation: Modulation) -> Self {
        let pilot_subcarriers = vec![-21, -7, 7, 21];
        let mut data_subcarriers = Vec::with_capacity(48);

        for k in -26_isize..=26 {
            if k != 0 && !pilot_subcarriers.contains(&k) {
                data_subcarriers.push(k);
            }
        }

        Self {
            fft_len: 64,
            cp_len: 16,
            data_subcarriers,
            pilot_subcarriers,
            modulation,
            sample_rate_hz: 20_000_000.0,
        }
    }

    /// Override the baseband sample rate in Hz.
    #[must_use]
    #[inline]
    pub fn with_sample_rate_hz(mut self, sample_rate_hz: f64) -> Self {
        self.sample_rate_hz = sample_rate_hz;
        self
    }

    /// Number of samples in the 2-symbol Long Training Sequence (`2 * cp_len + 2 * fft_len`).
    #[must_use]
    #[inline]
    pub const fn lts_len(&self) -> usize {
        2 * self.cp_len + 2 * self.fft_len
    }
}

/// Generated OFDM baseband packet and reference symbols/bits.
#[derive(Clone, Debug, PartialEq)]
pub struct OfdmPacket<F: Float> {
    /// Time-domain complex baseband OFDM waveform (2-symbol LTS preamble + data symbols,
    /// normalized to unit average sample power over active subcarriers).
    pub samples: Vec<Complex<F>>,

    /// Ideal transmitted frequency-domain data symbols (`num_ofdm_symbols * data_subcarriers.len()`).
    pub data_symbols: Vec<Complex<F>>,

    /// Ground-truth payload bits (`0` or `1`).
    pub payload_bits: Vec<u8>,

    /// Number of OFDM data symbols in the packet.
    pub num_ofdm_symbols: usize,
}

/// Demodulated OFDM packet report.
#[derive(Clone, Debug, PartialEq)]
pub struct OfdmDemodReport<F: Float> {
    /// Equalized and CPE-corrected payload data symbols.
    pub equalized_symbols: Vec<Complex<F>>,

    /// Hard-sliced constellation symbols.
    pub decided_symbols: Vec<Complex<F>>,

    /// Demodulated payload bits (`0` or `1`).
    pub demodulated_bits: Vec<u8>,

    /// Demodulated packet-level EVM/MER.
    pub evm: EvmReport,

    /// Bit error rate when reference bits are supplied.
    pub ber: Option<f64>,

    /// Moose LTS autocorrelation CFO estimate in Hz.
    pub estimated_cfo_hz: f64,
}

fn validate_ofdm_config(cfg: &OfdmConfig) -> Result<(), SpectralError> {
    if !cfg.sample_rate_hz.is_finite() || cfg.sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "OFDM sample_rate_hz must be finite and positive, got {}",
                cfg.sample_rate_hz
            ),
        });
    }

    if cfg.fft_len < 8 {
        return Err(SpectralError::InvalidParameter {
            message: format!("OFDM fft_len must be >= 8, got {}", cfg.fft_len),
        });
    }

    if cfg.cp_len >= cfg.fft_len {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "OFDM cp_len ({}) must be < fft_len ({})",
                cfg.cp_len, cfg.fft_len
            ),
        });
    }

    if cfg.data_subcarriers.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "OFDM data_subcarriers must be non-empty".into(),
        });
    }

    let half = (cfg.fft_len / 2) as isize;

    for &k in cfg
        .data_subcarriers
        .iter()
        .chain(cfg.pilot_subcarriers.iter())
    {
        if k <= -half || k >= half {
            return Err(SpectralError::InvalidParameter {
                message: format!("OFDM subcarrier {k} outside (-{}, +{})", half, half),
            });
        }
    }

    for &p in &cfg.pilot_subcarriers {
        if cfg.data_subcarriers.contains(&p) {
            return Err(SpectralError::InvalidParameter {
                message: format!("OFDM subcarrier {p} appears in both data and pilot sets"),
            });
        }
    }

    Ok(())
}

#[inline]
const fn signed_to_fft_bin(k: isize, fft_len: usize) -> usize {
    if k >= 0 {
        k as usize
    } else {
        ((fft_len as isize) + k) as usize
    }
}

fn deterministic_lts_symbol(k: isize) -> Complex<f64> {
    // Deterministic BPSK training sequence derived from subcarrier index.
    let hash = ((k as i64).wrapping_mul(2_654_435_761_i64) ^ 0x5A5A_5A5A) as u64;
    if (hash & 1) == 0 {
        Complex::new(1.0, 0.0)
    } else {
        Complex::new(-1.0, 0.0)
    }
}

fn deterministic_pilot_symbol(sym_idx: usize, pilot_pos: usize) -> Complex<f64> {
    let parity = ((sym_idx * 7 + pilot_pos * 3 + 1) & 3) == 3;
    if parity {
        Complex::new(-1.0, 0.0)
    } else {
        Complex::new(1.0, 0.0)
    }
}

/// Generate a deterministic OFDM baseband packet with a 2-symbol Long Training Sequence (`LTS`)
/// preamble and `num_ofdm_symbols` pilot-bearing data symbols normalized to unit average sample
/// power.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `cfg` is invalid or `num_ofdm_symbols == 0`.
pub fn generate_ofdm_packet<F: Float>(
    cfg: &OfdmConfig,
    seed: u64,
    num_ofdm_symbols: usize,
) -> Result<OfdmPacket<F>, SpectralError> {
    validate_ofdm_config(cfg)?;

    if num_ofdm_symbols == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "num_ofdm_symbols must be >= 1".into(),
        });
    }

    let n = cfg.fft_len;
    let cp = cfg.cp_len;
    let num_active = cfg.data_subcarriers.len() + cfg.pilot_subcarriers.len();
    // IFFT of N bins divides by N; with `num_active` unit-power subcarriers,
    // E[|x[t]|^2] = num_active / N^2 * scale^2 => scale = N / sqrt(num_active) for unit power.
    let ifft_scale = (n as f64) / (num_active as f64).sqrt();

    let fft = FftPlan::<f64>::new(n)?;
    let mut ws = FftWorkspace::with_req(fft.scratch_req());
    let mut buf = vec![Complex::new(0.0, 0.0); n];

    // 1. Build 2-symbol Long Training Sequence (GI2 = 2 * cp followed by T1, T2).
    for &k in cfg
        .data_subcarriers
        .iter()
        .chain(cfg.pilot_subcarriers.iter())
    {
        buf[signed_to_fft_bin(k, n)] = deterministic_lts_symbol(k);
    }

    fft.inverse_normalized_with(&mut buf, &mut ws)?;

    let mut samples = Vec::with_capacity(cfg.lts_len() + num_ofdm_symbols * (n + cp));
    let lts_time: Vec<Complex<F>> = buf
        .iter()
        .map(|&c| {
            Complex::new(
                F::from_f64(c.re * ifft_scale),
                F::from_f64(c.im * ifft_scale),
            )
        })
        .collect();

    let gi2 = 2 * cp;

    for i in 0..gi2 {
        samples.push(lts_time[(n - (gi2 % n) + i) % n]);
    }

    samples.extend_from_slice(&lts_time);
    samples.extend_from_slice(&lts_time);

    // 2. Generate payload data symbols and modulate each OFDM symbol.
    let total_data_syms = num_ofdm_symbols * cfg.data_subcarriers.len();
    let mut prbs = PrbsGenerator::new(seed);
    let payload_bits = prbs.next_bits(total_data_syms * cfg.modulation.bits_per_symbol());
    let data_symbols = cfg.modulation.map_bits::<F>(&payload_bits)?;

    for s_idx in 0..num_ofdm_symbols {
        buf.fill(Complex::new(0.0, 0.0));
        let base = s_idx * cfg.data_subcarriers.len();

        for (di, &k) in cfg.data_subcarriers.iter().enumerate() {
            let sym = data_symbols[base + di];
            buf[signed_to_fft_bin(k, n)] = Complex::new(sym.re.to_f64(), sym.im.to_f64());
        }

        for (pi, &k) in cfg.pilot_subcarriers.iter().enumerate() {
            buf[signed_to_fft_bin(k, n)] = deterministic_pilot_symbol(s_idx, pi);
        }

        fft.inverse_normalized_with(&mut buf, &mut ws)?;

        for &c in &buf[(n - cp)..n] {
            samples.push(Complex::new(
                F::from_f64(c.re * ifft_scale),
                F::from_f64(c.im * ifft_scale),
            ));
        }

        for &c in &buf {
            samples.push(Complex::new(
                F::from_f64(c.re * ifft_scale),
                F::from_f64(c.im * ifft_scale),
            ));
        }
    }

    Ok(OfdmPacket {
        samples,
        data_symbols,
        payload_bits,
        num_ofdm_symbols,
    })
}

/// Demodulate an OFDM baseband packet using Moose 2-symbol LTS autocorrelation CFO recovery,
/// frequency-domain LS channel equalization, and per-symbol pilot common-phase-error tracking.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `cfg` is invalid, `samples` contains non-finite
/// values, or `samples` is shorter than `cfg.lts_len() + num_ofdm_symbols * (fft_len + cp_len)`.
pub fn demodulate_ofdm_packet<F: Float>(
    samples: &[Complex<F>],
    cfg: &OfdmConfig,
    num_ofdm_symbols: usize,
    reference_symbols: Option<&[Complex<F>]>,
    reference_bits: Option<&[u8]>,
) -> Result<OfdmDemodReport<F>, SpectralError> {
    validate_ofdm_config(cfg)?;

    if num_ofdm_symbols == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "num_ofdm_symbols must be >= 1".into(),
        });
    }

    let n = cfg.fft_len;
    let cp = cfg.cp_len;
    let sym_len = n + cp;
    let required = cfg.lts_len() + num_ofdm_symbols * sym_len;

    if samples.len() < required {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "OFDM demodulation requires at least {required} samples, got {}",
                samples.len()
            ),
        });
    }

    for &c in &samples[..required] {
        if !c.re.to_f64().is_finite() || !c.im.to_f64().is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "OFDM samples must be finite".into(),
            });
        }
    }

    // 1. Moose CFO estimation across the two identical LTS symbols.
    let lts1_start = 2 * cp;
    let lts2_start = lts1_start + n;
    let mut corr = Complex::new(0.0, 0.0);

    for i in 0..n {
        let a = Complex::new(
            samples[lts1_start + i].re.to_f64(),
            samples[lts1_start + i].im.to_f64(),
        );
        let b = Complex::new(
            samples[lts2_start + i].re.to_f64(),
            samples[lts2_start + i].im.to_f64(),
        );
        corr += b * a.conj();
    }

    let cfo_rad_per_sample = corr.im.atan2(corr.re) / (n as f64);
    let estimated_cfo_hz = (cfo_rad_per_sample / TAU) * cfg.sample_rate_hz;

    // 2. De-rotate the packet by the estimated CFO.
    let mut derot = Vec::with_capacity(required);

    for (idx, &s) in samples[..required].iter().enumerate() {
        let angle = cfo_rad_per_sample * (idx as f64);
        let (sn, cs) = angle.sin_cos();
        let sr = s.re.to_f64();
        let si = s.im.to_f64();
        derot.push(Complex::new(sr * cs + si * sn, -sr * sn + si * cs));
    }

    // 3. Frequency-domain LS channel estimate from the average of the two LTS symbols.
    let fft = FftPlan::<f64>::new(n)?;
    let mut ws = FftWorkspace::with_req(fft.scratch_req());
    let num_active = cfg.data_subcarriers.len() + cfg.pilot_subcarriers.len();
    let rx_scale = (num_active as f64).sqrt() / (n as f64);

    let mut lts1_f = derot[lts1_start..lts1_start + n].to_vec();
    let mut lts2_f = derot[lts2_start..lts2_start + n].to_vec();
    fft.forward_with(&mut lts1_f, &mut ws)?;
    fft.forward_with(&mut lts2_f, &mut ws)?;

    let mut h_est = vec![Complex::new(1.0, 0.0); n];

    for &k in cfg
        .data_subcarriers
        .iter()
        .chain(cfg.pilot_subcarriers.iter())
    {
        let bin = signed_to_fft_bin(k, n);
        let avg_y = Complex::new(
            f64::midpoint(lts1_f[bin].re, lts2_f[bin].re) * rx_scale,
            f64::midpoint(lts1_f[bin].im, lts2_f[bin].im) * rx_scale,
        );
        let tx = deterministic_lts_symbol(k);
        // tx is +-1, so dividing by tx is multiplying by tx.conj() (|tx|^2 = 1).
        h_est[bin] = avg_y * tx.conj();
    }

    // 4. Demodulate each OFDM data symbol with LS equalization + pilot CPE tracking.
    let total_data = num_ofdm_symbols * cfg.data_subcarriers.len();
    let mut equalized_symbols = Vec::with_capacity(total_data);
    let mut decided_symbols = Vec::with_capacity(total_data);
    let mut demodulated_bits = Vec::with_capacity(total_data * cfg.modulation.bits_per_symbol());
    let mut sym_buf = vec![Complex::new(0.0, 0.0); n];
    let data_start = cfg.lts_len();

    // 2nd-order critically-damped PI pilot CPE tracker (Bn * T_sym = 0.05): eliminates
    // steady-state phase lag from residual Moose CFO estimation error while suppressing
    // 4-pilot finite-sample AWGN variance by >10x.
    let mut cpe_phase = 0.0_f64;
    let mut cpe_omega = 0.0_f64;
    let cpe_zeta = FRAC_1_SQRT_2;
    let cpe_theta = 0.05 / (cpe_zeta + 1.0 / (4.0 * cpe_zeta));
    let cpe_den = 1.0 + 2.0 * cpe_zeta * cpe_theta + cpe_theta * cpe_theta;
    let cpe_kp = (4.0 * cpe_zeta * cpe_theta) / cpe_den;
    let cpe_ki = (4.0 * cpe_theta * cpe_theta) / cpe_den;

    for s_idx in 0..num_ofdm_symbols {
        let base = data_start + s_idx * sym_len + cp;
        sym_buf.copy_from_slice(&derot[base..base + n]);
        fft.forward_with(&mut sym_buf, &mut ws)?;

        // Pilot common-phase-error (CPE) estimation.
        let mut cpe_acc = Complex::new(0.0, 0.0);

        for (pi, &k) in cfg.pilot_subcarriers.iter().enumerate() {
            let bin = signed_to_fft_bin(k, n);
            let h = h_est[bin];
            let h_pow = h.norm_sqr();

            if h_pow > 1e-18 {
                let y = Complex::new(sym_buf[bin].re * rx_scale, sym_buf[bin].im * rx_scale);
                let eq = Complex::new(
                    (y.re * h.re + y.im * h.im) / h_pow,
                    (y.im * h.re - y.re * h.im) / h_pow,
                );
                let pref = deterministic_pilot_symbol(s_idx, pi);
                cpe_acc += eq * pref.conj();
            }
        }

        if !cfg.pilot_subcarriers.is_empty() && cpe_acc.norm_sqr() > 1e-18 {
            let raw_cpe = cpe_acc.im.atan2(cpe_acc.re);
            let mut err = raw_cpe - cpe_phase;

            while err > PI {
                err -= TAU;
            }
            while err < -PI {
                err += TAU;
            }

            cpe_omega += cpe_ki * err;
            cpe_phase += cpe_omega + cpe_kp * err;
        }

        let (cpe_s, cpe_c) = cpe_phase.sin_cos();

        for &k in &cfg.data_subcarriers {
            let bin = signed_to_fft_bin(k, n);
            let h = h_est[bin];
            let h_pow = h.norm_sqr().max(1e-18);
            let y = Complex::new(sym_buf[bin].re * rx_scale, sym_buf[bin].im * rx_scale);
            let eq = Complex::new(
                (y.re * h.re + y.im * h.im) / h_pow,
                (y.im * h.re - y.re * h.im) / h_pow,
            );
            let corr_sym = Complex::new(
                F::from_f64(eq.re * cpe_c + eq.im * cpe_s),
                F::from_f64(-eq.re * cpe_s + eq.im * cpe_c),
            );
            let dec = cfg
                .modulation
                .slice_symbol_into(corr_sym, &mut demodulated_bits);

            equalized_symbols.push(corr_sym);
            decided_symbols.push(dec);
        }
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

    Ok(OfdmDemodReport {
        equalized_symbols,
        decided_symbols,
        demodulated_bits,
        evm: evm_report,
        ber,
        estimated_cfo_hz,
    })
}
