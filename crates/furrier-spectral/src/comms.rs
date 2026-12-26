//! Standards-grade digital communications PHY toolkit (`#![no_std]` + `alloc`,
//! `#![forbid(unsafe_code)]`):
//!
//! - [`Modulation`]: Gray-coded unit-power `BPSK`, `QPSK`, `QAM-16`, `QAM-64`, `QAM-256`, and
//!   `QAM-1024` mappers and nearest-neighbor hard slicers.
//! - [`rrc_taps`]: Closed-form unit-energy Root-Raised-Cosine (`RRC`) matched pulse-shaping FIR
//!   taps with exact L'Hôpital handling at $t = 0$ and $t = \pm T_s / (4 \alpha)$.
//! - [`generate_qam_packet`] / [`demodulate_qam_packet`]: Deterministic single-carrier QAM
//!   packet stimulus, matched filtering, cubic-Farrow **Gardner timing recovery**, preamble-aided
//!   **Costas carrier/phase recovery**, and demodulated `EVM` / `BER`.
//! - [`generate_ofdm_packet`] / [`demodulate_ofdm_packet`]: `Wi-Fi`-class (`802.11a/g`-style)
//!   OFDM packet generator with 2-symbol Long Training Sequence (`LTS`) + pilot subcarriers,
//!   Moose autocorrelation CFO recovery, LS frequency-domain channel equalization, per-symbol
//!   pilot common-phase-error (`CPE`) tracking, and packet-level `EVM` / `BER`.
//! - [`generate_gfsk_packet`] / [`demodulate_gfsk`]: Continuous-phase `GFSK` / `BLE`-class
//!   Gaussian frequency-shift keying generator and quadrature FM discriminator.
//! - [`SpectralMask`] / [`verify_spectral_mask`]: Piecewise-linear transmit spectral-emission
//!   mask verification (with IEEE 802.11 20 MHz and BLE 1M presets).

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{FRAC_1_SQRT_2, LN_2, PI, TAU};

use broomstick_complex::Complex;
use broomstick_core::Float;
use furrier_core::{FftPlan, FftWorkspace};

use crate::SpectralError;
use crate::psd::{Detrend, SpectrumScaling, WelchOptions, welch_complex};
use crate::rf_metrics::{EvmOptions, EvmReport, evm};
use crate::window::Window;

// ============================================================================
// Deterministic PRBS Bit Generator (`no_std`)
// ============================================================================

/// Deterministic SplitMix64-seeded bit stream generator for reproducible PHY stimulus packets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrbsGenerator {
    state: u64,
    buf: u64,
    remaining: u8,
}

impl PrbsGenerator {
    /// Create a deterministic PRBS generator from 64-bit `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
            buf: 0,
            remaining: 0,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generate the next pseudorandom bit (`0` or `1`).
    #[inline]
    pub fn next_bit(&mut self) -> u8 {
        if self.remaining == 0 {
            self.buf = self.next_u64();
            self.remaining = 64;
        }

        let bit = (self.buf & 1) as u8;
        self.buf >>= 1;
        self.remaining -= 1;
        bit
    }

    /// Generate `count` pseudorandom bits (`0` or `1`).
    #[must_use]
    pub fn next_bits(&mut self, count: usize) -> Vec<u8> {
        (0..count).map(|_| self.next_bit()).collect()
    }
}

// ============================================================================
// Gray-Coded Unit-Power QAM Constellation Mapper / Slicer
// ============================================================================

/// Supported digital modulation constellations (all Gray-coded and normalized to unit average
/// symbol power $E[|s|^2] = 1$).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Modulation {
    /// Binary Phase-Shift Keying (`1` bit/symbol).
    Bpsk,
    /// Quadrature Phase-Shift Keying (`2` bits/symbol).
    Qpsk,
    /// Square 16-QAM (`4` bits/symbol).
    Qam16,
    /// Square 64-QAM (`6` bits/symbol).
    Qam64,
    /// Square 256-QAM (`8` bits/symbol).
    Qam256,
    /// Square 1024-QAM (`10` bits/symbol).
    Qam1024,
}

impl Modulation {
    /// Number of coded bits carried per constellation symbol.
    #[must_use]
    #[inline]
    pub const fn bits_per_symbol(self) -> usize {
        match self {
            Self::Bpsk => 1,
            Self::Qpsk => 2,
            Self::Qam16 => 4,
            Self::Qam64 => 6,
            Self::Qam256 => 8,
            Self::Qam1024 => 10,
        }
    }

    /// PAM alphabet size `M_axis` along each I/Q quadrature axis (`1` for BPSK on Q).
    #[must_use]
    #[inline]
    const fn pam_order(self) -> usize {
        match self {
            Self::Bpsk => 2,
            Self::Qpsk => 2,
            Self::Qam16 => 4,
            Self::Qam64 => 8,
            Self::Qam256 => 16,
            Self::Qam1024 => 32,
        }
    }

    /// Normalization factor `1 / sqrt(E[|s_raw|^2])` yielding unit average constellation power.
    #[must_use]
    #[inline]
    fn norm_scale(self) -> f64 {
        match self {
            Self::Bpsk => 1.0,
            _ => {
                // For square M-QAM with PAM levels {-(L-1), ..., +(L-1)} on I and Q,
                // E[I^2] = (L^2 - 1) / 3, so E[I^2 + Q^2] = 2 * (L^2 - 1) / 3.
                let l = self.pam_order() as f64;
                (3.0 / (2.0 * (l * l - 1.0))).sqrt()
            }
        }
    }

    /// Map a slice of `self.bits_per_symbol()` bits (`0` or `1`) into a unit-power constellation
    /// symbol.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `bits.len() != self.bits_per_symbol()`.
    pub fn map_symbol<F: Float>(self, bits: &[u8]) -> Result<Complex<F>, SpectralError> {
        let bps = self.bits_per_symbol();

        if bits.len() != bps {
            return Err(SpectralError::LengthMismatch {
                expected: bps,
                actual: bits.len(),
            });
        }

        if self == Self::Bpsk {
            let re = if (bits[0] & 1) == 0 { -1.0 } else { 1.0 };
            return Ok(Complex::new(F::from_f64(re), F::ZERO));
        }

        let half = bps / 2;
        let gray_i = bits_to_usize(&bits[..half]);
        let gray_q = bits_to_usize(&bits[half..]);
        let idx_i = gray_to_binary(gray_i);
        let idx_q = gray_to_binary(gray_q);

        let l = self.pam_order() as isize;
        let level_i = (2 * (idx_i as isize) - (l - 1)) as f64;
        let level_q = (2 * (idx_q as isize) - (l - 1)) as f64;
        let scale = self.norm_scale();

        Ok(Complex::new(
            F::from_f64(level_i * scale),
            F::from_f64(level_q * scale),
        ))
    }

    /// Hard-decision slice a received symbol to its nearest constellation point without heap
    /// allocation.
    #[inline]
    pub fn slice_symbol_hard<F: Float>(self, sym: Complex<F>) -> Complex<F> {
        let sr = sym.re.to_f64();
        let si = sym.im.to_f64();

        if self == Self::Bpsk {
            let dec = if sr >= 0.0 { 1.0 } else { -1.0 };
            return Complex::new(F::from_f64(dec), F::ZERO);
        }

        let l = self.pam_order() as isize;
        let scale = self.norm_scale();
        let inv_scale = 1.0 / scale;

        let idx_i = quantize_pam(sr * inv_scale, l);
        let idx_q = quantize_pam(si * inv_scale, l);
        let level_i = (2 * (idx_i as isize) - (l - 1)) as f64;
        let level_q = (2 * (idx_q as isize) - (l - 1)) as f64;

        Complex::new(F::from_f64(level_i * scale), F::from_f64(level_q * scale))
    }

    /// Hard-decision slice a received symbol to its nearest constellation point and append its
    /// demodulated bits into `out_bits` with zero per-symbol heap allocation.
    #[inline]
    pub fn slice_symbol_into<F: Float>(
        self,
        sym: Complex<F>,
        out_bits: &mut Vec<u8>,
    ) -> Complex<F> {
        let sr = sym.re.to_f64();
        let si = sym.im.to_f64();

        if self == Self::Bpsk {
            let (dec, bit) = if sr >= 0.0 { (1.0, 1_u8) } else { (-1.0, 0_u8) };
            out_bits.push(bit);
            return Complex::new(F::from_f64(dec), F::ZERO);
        }

        let half = self.bits_per_symbol() / 2;
        let l = self.pam_order() as isize;
        let scale = self.norm_scale();
        let inv_scale = 1.0 / scale;

        let idx_i = quantize_pam(sr * inv_scale, l);
        let idx_q = quantize_pam(si * inv_scale, l);
        let level_i = (2 * (idx_i as isize) - (l - 1)) as f64;
        let level_q = (2 * (idx_q as isize) - (l - 1)) as f64;

        let gray_i = binary_to_gray(idx_i);
        let gray_q = binary_to_gray(idx_q);
        push_bits_msb(out_bits, gray_i, half);
        push_bits_msb(out_bits, gray_q, half);

        Complex::new(F::from_f64(level_i * scale), F::from_f64(level_q * scale))
    }

    /// Hard-decision slice a received symbol to its nearest constellation point and demodulated
    /// bits.
    pub fn slice_symbol<F: Float>(self, sym: Complex<F>) -> (Complex<F>, Vec<u8>) {
        let mut bits = Vec::with_capacity(self.bits_per_symbol());
        let dec = self.slice_symbol_into(sym, &mut bits);
        (dec, bits)
    }

    /// Map a bit vector (length divisible by `self.bits_per_symbol()`) into unit-power symbols.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `bits.len()` is not a multiple of
    /// `self.bits_per_symbol()`.
    pub fn map_bits<F: Float>(self, bits: &[u8]) -> Result<Vec<Complex<F>>, SpectralError> {
        let bps = self.bits_per_symbol();

        if !bits.len().is_multiple_of(bps) {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "bit length ({}) must be a multiple of bits_per_symbol ({bps})",
                    bits.len()
                ),
            });
        }

        let mut out = Vec::with_capacity(bits.len() / bps);

        for chunk in bits.chunks_exact(bps) {
            out.push(self.map_symbol(chunk)?);
        }

        Ok(out)
    }
}

#[inline]
fn bits_to_usize(bits: &[u8]) -> usize {
    let mut acc = 0_usize;

    for &b in bits {
        acc = (acc << 1) | ((b & 1) as usize);
    }

    acc
}

#[inline]
fn push_bits_msb(out: &mut Vec<u8>, value: usize, width: usize) {
    for shift in (0..width).rev() {
        out.push(((value >> shift) & 1) as u8);
    }
}

#[inline]
const fn binary_to_gray(b: usize) -> usize {
    b ^ (b >> 1)
}

#[inline]
const fn gray_to_binary(mut g: usize) -> usize {
    let mut b = g;
    g >>= 1;

    while g > 0 {
        b ^= g;
        g >>= 1;
    }

    b
}

#[inline]
fn quantize_pam(raw: f64, l: isize) -> usize {
    // Levels are 2*idx - (l - 1) for idx in 0..l -> idx = round((raw + (l - 1)) / 2).
    let approx = f64::midpoint(raw, (l - 1) as f64).round() as isize;
    approx.clamp(0, l - 1) as usize
}

// ============================================================================
// Root-Raised-Cosine (RRC) Matched Pulse-Shaping Filter
// ============================================================================

/// Generate unit-energy Root-Raised-Cosine (`RRC`) matched filter taps of length
/// `2 * span_symbols * sps + 1`.
///
/// Convolving `rrc_taps` with itself produces a Nyquist Raised-Cosine filter with zero
/// inter-symbol interference at integer multiples of `sps` and peak gain `1.0`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `sps < 2`, `span_symbols == 0`, or
/// `rolloff` is not in `[0.0, 1.0]`.
pub fn rrc_taps<F: Float>(
    sps: usize,
    rolloff: f64,
    span_symbols: usize,
) -> Result<Vec<F>, SpectralError> {
    if sps < 2 {
        return Err(SpectralError::InvalidParameter {
            message: format!("rrc_taps requires sps >= 2, got {sps}"),
        });
    }

    if span_symbols == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "rrc_taps requires span_symbols >= 1".into(),
        });
    }

    if !rolloff.is_finite() || !(0.0..=1.0).contains(&rolloff) {
        return Err(SpectralError::InvalidParameter {
            message: format!("rrc_taps rolloff must lie in [0, 1], got {rolloff}"),
        });
    }

    let half = span_symbols * sps;
    let len = 2 * half + 1;
    let mut taps = Vec::with_capacity(len);
    let mut energy = 0.0_f64;

    for i in 0..len {
        let t = ((i as isize) - (half as isize)) as f64 / (sps as f64);

        let val = if t.abs() < 1e-12 {
            1.0 - rolloff + (4.0 * rolloff / PI)
        } else if rolloff > 0.0 && (4.0 * rolloff * t.abs() - 1.0).abs() < 1e-9 {
            let term1 = (1.0 + 2.0 / PI) * (PI / (4.0 * rolloff)).sin();
            let term2 = (1.0 - 2.0 / PI) * (PI / (4.0 * rolloff)).cos();
            (rolloff / 2.0_f64.sqrt()) * (term1 + term2)
        } else {
            let num = (PI * t * (1.0 - rolloff)).sin()
                + 4.0 * rolloff * t * (PI * t * (1.0 + rolloff)).cos();
            let den = PI * t * (1.0 - (4.0 * rolloff * t) * (4.0 * rolloff * t));
            num / den
        };

        energy += val * val;
        taps.push(val);
    }

    let inv_norm = 1.0 / energy.sqrt();

    Ok(taps
        .into_iter()
        .map(|v| F::from_f64(v * inv_norm))
        .collect())
}

// ============================================================================
// Single-Carrier QAM Stimulus, Gardner Timing & Costas Carrier Recovery
// ============================================================================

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

// ============================================================================
// OFDM / Wi-Fi-Class Packet Generator & Demodulator
// ============================================================================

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

// ============================================================================
// GFSK / BLE-Class Modulator & Quadrature Discriminator
// ============================================================================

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

// ============================================================================
// Transmit Spectral Emission Mask Verification
// ============================================================================

/// Breakpoint `(offset_hz, limit_dbc)` defining a piecewise-linear symmetric spectral emission
/// mask.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MaskPoint {
    /// Absolute frequency offset from carrier center in Hz (`>= 0`).
    pub offset_hz: f64,

    /// Maximum allowed relative PSD level in dBc (relative to peak in-band PSD density).
    pub limit_dbc: f64,
}

/// Piecewise-linear symmetric transmit spectral emission mask.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpectralMask {
    /// Sorted breakpoints (`offset_hz >= 0`, monotonically non-decreasing).
    pub points: Vec<MaskPoint>,
}

impl SpectralMask {
    /// Construct a custom spectral mask from sorted non-negative `(offset_hz, limit_dbc)`
    /// breakpoints.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `points` has fewer than 2 entries, has
    /// non-finite/negative offsets, or is not monotonically non-decreasing in `offset_hz`.
    pub fn new(points: Vec<MaskPoint>) -> Result<Self, SpectralError> {
        if points.len() < 2 {
            return Err(SpectralError::InvalidParameter {
                message: "SpectralMask requires at least 2 breakpoints".into(),
            });
        }

        let mut prev_f = -1.0_f64;

        for pt in &points {
            if !pt.offset_hz.is_finite() || pt.offset_hz < 0.0 || !pt.limit_dbc.is_finite() {
                return Err(SpectralError::InvalidParameter {
                    message: "SpectralMask breakpoints must have finite offset_hz >= 0 and finite limit_dbc"
                        .into(),
                });
            }

            if pt.offset_hz < prev_f {
                return Err(SpectralError::InvalidParameter {
                    message: "SpectralMask breakpoints must be sorted by non-decreasing offset_hz"
                        .into(),
                });
            }

            prev_f = pt.offset_hz;
        }

        Ok(Self { points })
    }

    /// IEEE 802.11a/g 20 MHz OFDM transmit spectrum mask (`0 dBc` to `9 MHz`, `-20 dBc` at
    /// `11 MHz`, `-28 dBc` at `20 MHz`, `-40 dBc` beyond `30 MHz`).
    #[must_use]
    pub fn wifi_20mhz() -> Self {
        Self {
            points: vec![
                MaskPoint {
                    offset_hz: 0.0,
                    limit_dbc: 0.0,
                },
                MaskPoint {
                    offset_hz: 9_000_000.0,
                    limit_dbc: 0.0,
                },
                MaskPoint {
                    offset_hz: 11_000_000.0,
                    limit_dbc: -20.0,
                },
                MaskPoint {
                    offset_hz: 20_000_000.0,
                    limit_dbc: -28.0,
                },
                MaskPoint {
                    offset_hz: 30_000_000.0,
                    limit_dbc: -40.0,
                },
            ],
        }
    }

    /// Evaluate the mask limit in dBc at absolute frequency offset `abs_offset_hz`.
    #[must_use]
    pub fn limit_dbc_at(&self, abs_offset_hz: f64) -> f64 {
        let f = abs_offset_hz.abs();

        if f <= self.points[0].offset_hz {
            return self.points[0].limit_dbc;
        }

        for pair in self.points.windows(2) {
            let a = pair[0];
            let b = pair[1];

            if f <= b.offset_hz {
                let span = b.offset_hz - a.offset_hz;

                if span <= 1e-18 {
                    return b.limit_dbc;
                }

                let t = (f - a.offset_hz) / span;
                return a.limit_dbc + t * (b.limit_dbc - a.limit_dbc);
            }
        }

        self.points[self.points.len() - 1].limit_dbc
    }
}

/// Result of [`verify_spectral_mask`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpectralMaskReport {
    /// `true` when every evaluated PSD bin lies at or below the mask limit.
    pub passed: bool,

    /// Worst-case margin `(limit_dbc - measured_dbc)` in dB (`>= 0` means passing).
    pub worst_margin_db: f64,

    /// Signed frequency offset in Hz where the worst margin occurred.
    pub worst_freq_offset_hz: f64,

    /// Peak in-band PSD density used as the `0 dBc` reference (linear `unit^2/Hz`).
    pub peak_psd_linear: f64,

    /// Number of spectrum bins checked against the mask.
    pub bins_checked: usize,
}

/// Verify a complex baseband transmit waveform against a [`SpectralMask`] using Welch PSD
/// (`BlackmanHarris4` window for `> 90 dB` sidelobe dynamic range).
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz <= 0`, `segment_len` is out of
/// range, `mask` is empty, or `samples` is non-finite / zero-energy.
pub fn verify_spectral_mask<F: Float>(
    samples: &[Complex<F>],
    sample_rate_hz: f64,
    segment_len: usize,
    mask: &SpectralMask,
) -> Result<SpectralMaskReport, SpectralError> {
    if mask.points.len() < 2 {
        return Err(SpectralError::InvalidParameter {
            message: "verify_spectral_mask requires a mask with at least 2 breakpoints".into(),
        });
    }

    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: format!("sample_rate_hz must be finite and positive, got {sample_rate_hz}"),
        });
    }

    if segment_len < 16 || segment_len > samples.len() {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "segment_len must lie in [16, {}], got {segment_len}",
                samples.len()
            ),
        });
    }

    let opts = WelchOptions::new(segment_len)
        .with_overlap(segment_len / 2)
        .with_window(Window::BlackmanHarris4)
        .with_detrend(Detrend::None)
        .with_scaling(SpectrumScaling::Density);
    let psd = welch_complex(samples, F::from_f64(sample_rate_hz), opts)?;

    let peak_psd = psd
        .values
        .iter()
        .map(|p| p.to_f64())
        .fold(0.0_f64, f64::max);

    if peak_psd <= 1e-30 {
        return Err(SpectralError::InvalidParameter {
            message: "verify_spectral_mask waveform has zero power".into(),
        });
    }

    let mut worst_margin_db = f64::INFINITY;
    let mut worst_freq_offset_hz = 0.0_f64;

    for (&freq, &val) in psd.freqs.iter().zip(psd.values.iter()) {
        let f_hz = freq.to_f64();
        let rel = (val.to_f64() / peak_psd).max(1e-30);
        let measured_dbc = 10.0 * rel.log10();
        let limit_dbc = mask.limit_dbc_at(f_hz.abs());
        let margin = limit_dbc - measured_dbc;

        if margin < worst_margin_db {
            worst_margin_db = margin;
            worst_freq_offset_hz = f_hz;
        }
    }

    Ok(SpectralMaskReport {
        passed: worst_margin_db >= 0.0,
        worst_margin_db,
        worst_freq_offset_hz,
        peak_psd_linear: peak_psd,
        bins_checked: psd.values.len(),
    })
}
