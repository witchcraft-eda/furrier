#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::string::String;

pub mod conv;
pub mod metrics;
pub mod phase;
pub mod psd;
pub mod stft;
pub mod streaming;
pub mod tone;
pub mod torus;
pub mod window;

pub use conv::{
    ConvolveMode, FftConvolver, autocorrelate_fft, autocorrelate_fft_complex, convolve_fft,
    convolve_fft_2d, convolve_fft_complex, convolve_overlap_add, correlate_fft,
    correlate_fft_complex, hilbert, hilbert_padded,
};
pub use metrics::{
    HarmonicDistortionReport, PeakEstimate, PeakScale, ToneMetrics, ToneMetricsOptions,
    TwoToneIp3Report, analyze_tone_spectrum, harmonic_distortion_from_phasors,
    harmonic_distortion_from_series, refine_peak_jacobsen, refine_peak_parabolic, two_tone_ip3,
};
pub use phase::{
    group_delay, group_delay_deg_hz, group_delay_from_response, group_delay_hz, unwrap_phase,
    unwrap_phase_deg, unwrap_phase_deg_in_place, unwrap_phase_in_place,
};
pub use psd::{
    CoherenceReport, CsdReport, Detrend, PsdReport, SpectrumScaling, SpectrumSides,
    TransferFunctionReport, WelchOptions, WelchPlan, coherence, csd, log_band_slope_db_per_decade,
    periodogram, periodogram_complex, tfestimate, welch, welch_complex,
};

#[doc(hidden)]
pub use psd::{SegmentPlan, build_psd_freqs, compute_segment_power, segment_power_scratch_req};

pub use stft::{StftOptions, StftPlan, StftReport};
pub use streaming::{PartitionedConvolver, StreamingIstft, StreamingStft, StreamingWelch};
pub use tone::{
    FilonHarmonicPlan, fourier_tone, fourier_tone_steady_tail, goertzel, goertzel_freq,
    resample_uniform,
};
pub use torus::{RealTorusPlan, RealTorusPlanNd, TorusConfig, TorusConfigNd, TorusTruncation};
pub use window::{Window, WindowCoefficients, WindowSymmetry, bessel_i0, bessel_i0e};

/// Errors produced by spectral analysis routines.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SpectralError {
    /// Underlying FFT plan or execution error.
    #[error(transparent)]
    Fft(#[from] furrier_core::FftError),

    /// Two inputs expected to have the same length differed.
    #[error("expected slice of length {expected}, got {actual}")]
    LengthMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },

    /// Caller supplied an invalid parameter (such as non-positive sample rate or window size).
    #[error("invalid spectral parameter: {message}")]
    InvalidParameter {
        /// Description of the violated precondition.
        message: String,
    },
}
