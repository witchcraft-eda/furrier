//! GFSK / BLE-class continuous-phase modulator and quadrature FM discriminator.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{LN_2, PI};

use broomstick_complex::Complex;
use broomstick_core::Float;

use crate::SpectralError;

/// Configuration for [`generate_gfsk_packet`] and [`demodulate_gfsk`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GfskConfig {
    /// Symbol rate in symbols/second (`> 0`).
    pub symbol_rate_hz: f64,

    /// Integer oversampling factor `sps >= 4` (`sample_rate_hz = symbol_rate_hz * sps`).
    pub sps: usize,

    /// Gaussian filter bandwidth-time product `BT > 0` (e.g. `0.5` for BLE).
    pub bt: f64,

    /// Modulation index `h > 0` (peak frequency deviation `f_dev = h * symbol_rate_hz / 2`;
    /// `0.5` for BLE 1M).
    pub modulation_index: f64,

    /// Gaussian pulse half-span in symbols (default `3`).
    pub filter_span_symbols: usize,
}

impl GfskConfig {
    /// Bluetooth Low Energy (`BLE 1M`) preset: `1 Msym/s`, `BT = 0.5`, modulation index `h = 0.5`.
    #[must_use]
    pub const fn ble_1m(sps: usize) -> Self {
        Self {
            symbol_rate_hz: 1_000_000.0,
            sps,
            bt: 0.5,
            modulation_index: 0.5,
            filter_span_symbols: 3,
        }
    }

    /// Sample rate in Hz (`symbol_rate_hz * sps`).
    #[must_use]
    #[inline]
    pub fn sample_rate_hz(&self) -> f64 {
        self.symbol_rate_hz * (self.sps as f64)
    }
}

fn gaussian_pulse_taps(sps: usize, bt: f64, span_symbols: usize) -> Vec<f64> {
    let half = span_symbols * sps;
    let len = 2 * half + 1;
    let alpha = PI * bt * (2.0 / LN_2).sqrt();
    let mut taps = Vec::with_capacity(len);
    let mut sum = 0.0_f64;

    for i in 0..len {
        let t = ((i as isize) - (half as isize)) as f64 / (sps as f64);
        let g = (-alpha * alpha * t * t).exp();
        taps.push(g);
        sum += g;
    }

    let inv = 1.0 / sum;

    for v in &mut taps {
        *v *= inv;
    }

    taps
}

/// Generate a continuous-phase `GFSK` / `BLE` complex baseband waveform from `bits` (`0` or `1`).
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `bits` is empty or `cfg` parameters are
/// invalid.
pub fn generate_gfsk_packet<F: Float>(
    cfg: &GfskConfig,
    bits: &[u8],
) -> Result<Vec<Complex<F>>, SpectralError> {
    if bits.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "generate_gfsk_packet requires at least one bit".into(),
        });
    }

    if !cfg.symbol_rate_hz.is_finite() || cfg.symbol_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "GFSK symbol_rate_hz must be finite and positive".into(),
        });
    }

    if cfg.sps < 4 {
        return Err(SpectralError::InvalidParameter {
            message: format!("GFSK sps must be >= 4, got {}", cfg.sps),
        });
    }

    if !cfg.bt.is_finite() || cfg.bt <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "GFSK bt must be finite and positive".into(),
        });
    }

    if !cfg.modulation_index.is_finite() || cfg.modulation_index <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "GFSK modulation_index must be finite and positive".into(),
        });
    }

    if cfg.filter_span_symbols == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "GFSK filter_span_symbols must be >= 1".into(),
        });
    }

    let n_samples = bits.len() * cfg.sps;
    let mut nrz = vec![0.0_f64; n_samples];

    for (k, &bit) in bits.iter().enumerate() {
        let v = if (bit & 1) == 0 { -1.0 } else { 1.0 };
        nrz[k * cfg.sps..(k + 1) * cfg.sps].fill(v);
    }

    let taps = gaussian_pulse_taps(cfg.sps, cfg.bt, cfg.filter_span_symbols);
    let half = taps.len() / 2;
    let phase_step = PI * cfg.modulation_index / (cfg.sps as f64);
    let mut phase = 0.0_f64;
    let mut out = Vec::with_capacity(n_samples);

    for i in 0..n_samples {
        let mut filt = 0.0_f64;

        for (k, &h) in taps.iter().enumerate() {
            let src = ((i as isize) + (k as isize) - (half as isize))
                .clamp(0, (n_samples - 1) as isize) as usize;
            filt += nrz[src] * h;
        }

        phase += phase_step * filt;
        let (s, c) = phase.sin_cos();
        out.push(Complex::new(F::from_f64(c), F::from_f64(s)));
    }

    Ok(out)
}

/// Demodulate a continuous-phase `GFSK` complex baseband waveform via quadrature FM
/// discrimination and symbol-period integrate-and-dump slicing.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `samples.len() < cfg.sps` or contains
/// non-finite values.
pub fn demodulate_gfsk<F: Float>(
    samples: &[Complex<F>],
    cfg: &GfskConfig,
) -> Result<Vec<u8>, SpectralError> {
    if cfg.sps < 4 {
        return Err(SpectralError::InvalidParameter {
            message: format!("GFSK sps must be >= 4, got {}", cfg.sps),
        });
    }

    if samples.len() < cfg.sps {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "demodulate_gfsk requires at least {} samples, got {}",
                cfg.sps,
                samples.len()
            ),
        });
    }

    for &s in samples {
        if !s.re.to_f64().is_finite() || !s.im.to_f64().is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "demodulate_gfsk samples must be finite".into(),
            });
        }
    }

    let num_bits = samples.len() / cfg.sps;
    let mut inst_freq = vec![0.0_f64; samples.len()];

    for i in 1..samples.len() {
        let curr = Complex::new(samples[i].re.to_f64(), samples[i].im.to_f64());
        let prev = Complex::new(samples[i - 1].re.to_f64(), samples[i - 1].im.to_f64());
        let prod = curr * prev.conj();
        inst_freq[i] = prod.im.atan2(prod.re);
    }

    let mut bits = Vec::with_capacity(num_bits);

    for k in 0..num_bits {
        let start = k * cfg.sps;
        let sum: f64 = inst_freq[start..start + cfg.sps].iter().sum();
        bits.push(u8::from(sum >= 0.0));
    }

    Ok(bits)
}
