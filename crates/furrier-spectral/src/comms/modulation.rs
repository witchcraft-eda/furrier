//! PRBS bit generator, Gray-coded QAM constellation mapper/slicer, and RRC pulse-shaping taps.

use alloc::format;
use alloc::vec::Vec;
use core::f64::consts::PI;

use broomstick_complex::Complex;
use broomstick_core::Float;

use crate::SpectralError;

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
