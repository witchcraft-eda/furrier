//! Piecewise-linear transmit spectral emission mask verification.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;

use crate::SpectralError;
use crate::psd::{Detrend, SpectrumScaling, WelchOptions, welch_complex};
use crate::window::Window;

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
