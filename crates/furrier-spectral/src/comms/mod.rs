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

mod gfsk;
mod mask;
mod modulation;
mod ofdm;
mod qam;

pub use gfsk::{GfskConfig, demodulate_gfsk, generate_gfsk_packet};
pub use mask::{MaskPoint, SpectralMask, SpectralMaskReport, verify_spectral_mask};
pub use modulation::{Modulation, PrbsGenerator, rrc_taps};
pub use ofdm::{
    OfdmConfig, OfdmDemodReport, OfdmPacket, demodulate_ofdm_packet, generate_ofdm_packet,
};
pub use qam::{
    QamDemodReport, QamPacket, QamPacketConfig, costas_carrier_recovery, demodulate_qam_packet,
    gardner_timing_recovery, generate_qam_packet,
};
