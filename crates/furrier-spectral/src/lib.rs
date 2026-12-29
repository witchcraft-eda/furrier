#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::string::String;

pub mod adaptive;
pub mod apft;
pub mod cepstrum;
pub mod channelizer;
pub mod colored_noise;
pub mod comms;
pub mod conv;
pub mod cqt;
pub mod filter;
pub mod frf;
pub mod hankel;
pub mod lomb;
pub mod metrics;
pub mod multitaper;
pub mod nonlinear;
pub mod out_of_core;
pub mod phase;
pub mod phase_noise;
pub mod pnoise;
pub mod psd;
pub mod rf_metrics;
pub mod serdes;
pub mod sht;
pub mod snp_causal;
pub mod sparse;
pub mod stft;
pub mod stream;
pub mod streaming;
pub mod subspace;
pub mod tone;
pub mod torus;
pub mod wavelet;
pub mod window;

pub use adaptive::{
    BlockKalmanFilter, DecisionFeedbackEqualizer, DfeAlgorithm, DfeConfig, EqualizerModulation,
    LmsFilter, NlmsFilter, RlsFilter, ScalarKalmanFilter,
};
pub use apft::{
    ApftAliasingReport, ApftConfig, ApftPlan, ApftToneInfo, ApftTruncation, folded_frequency_hz,
};
pub use cepstrum::{
    complex_cepstrum, fractional_delay, minimum_phase_from_magnitude, real_cepstrum, resample_fft,
    resample_fft_complex,
};
pub use channelizer::{
    ChannelizerConfig, PolyphaseChannelizer, PolyphaseSynthesizer, design_channelizer_prototype,
};
pub use colored_noise::{
    ColoredNoiseFilter, ColoredNoiseGenerator, ColoredNoiseOptions, NoiseTableShaper,
    eval_log_log_table, synthesize_noise_table_fir,
};
pub use comms::{
    GfskConfig, MaskPoint, Modulation, OfdmConfig, OfdmDemodReport, OfdmPacket, PrbsGenerator,
    QamDemodReport, QamPacket, QamPacketConfig, SpectralMask, SpectralMaskReport,
    costas_carrier_recovery, demodulate_gfsk, demodulate_ofdm_packet, demodulate_qam_packet,
    gardner_timing_recovery, generate_gfsk_packet, generate_ofdm_packet, generate_qam_packet,
    rrc_taps, verify_spectral_mask,
};
pub use conv::{
    ConvolveMode, FftConvolver, autocorrelate_fft, autocorrelate_fft_complex, convolve_fft,
    convolve_fft_2d, convolve_fft_complex, convolve_overlap_add, correlate_fft,
    correlate_fft_complex, hilbert, hilbert_padded,
};
pub use cqt::{CqtOptions, CqtPlan, CqtReport, VcoLockReport, vco_lock_profile};
pub use filter::{
    FilterBand, IirDesign, PolyphaseResampler, RemezBand, SosFilter, SosSection, remez_fir,
    resample_poly,
};
pub use frf::{
    BodeMarginReport, FrfEstimator, FrfOptions, FrfPlan, FrfReport, GainCrossover, PhaseCrossover,
    bode_stability_margins, estimate_frf,
};
pub use hankel::{FhtPlan, OgataHankelPlan, fht_offset, hankel_ogata};
pub use lomb::{
    LombScargleNorm, LombScarglePlan, LombScargleReport, lomb_scargle, lomb_scargle_fast,
    lomb_scargle_fast_grid,
};
pub use metrics::{
    HarmonicDistortionReport, PeakEstimate, PeakScale, PhaseNoiseReport, ToneMetrics,
    ToneMetricsOptions, TwoToneIp3Report, analyze_tone_spectrum, estimate_flicker_corner_hz,
    harmonic_distortion_from_phasors, harmonic_distortion_from_series,
    integrate_ssb_rms_jitter_band_s, integrate_ssb_rms_jitter_s, refine_peak_jacobsen,
    refine_peak_parabolic, ssb_phase_noise_from_psd, two_tone_ip3,
};
pub use multitaper::{DpssResult, MultitaperOptions, MultitaperPlan, dpss, multitaper_psd};
pub use nonlinear::{
    BispectrumReport, DpdReport, GmpConfig, GmpFitReport, GmpModel, GmpTerm, HigherOrderOptions,
    TrispectrumPoint, TrispectrumQuery, TrispectrumSliceReport, VolterraConfig, VolterraFitReport,
    VolterraModel, VolterraTerm, bispectrum, bispectrum_ensemble, extract_dpd_ila, nmse_db,
    trispectrum_query, trispectrum_query_ensemble, trispectrum_slice,
};
pub use out_of_core::{
    GeneratorChunkSource, OutOfCoreSpectralReader, OutOfCoreStftSummary, SampleChunkSource,
    SliceChunkSource,
};
#[cfg(feature = "std")]
pub use out_of_core::{LeF32ReaderSource, LeF64ReaderSource};
pub use phase::{
    group_delay, group_delay_deg_hz, group_delay_from_response, group_delay_hz, unwrap_phase,
    unwrap_phase_deg, unwrap_phase_deg_in_place, unwrap_phase_in_place,
};
pub use phase_noise::{
    AllanPoint, CrossingSlope, NonUniformPhaseNoiseOptions, PhaseNoiseMethod,
    TransientPhaseNoiseOptions, TransientPhaseNoiseReport, analyze_nonuniform_phase_noise,
    analyze_transient_phase_noise, extract_crossings_cubic, extract_crossings_nonuniform,
    overlapping_allan_deviation,
};
pub use pnoise::{
    AmPmNoiseReport, CyclicPsdReport, CyclostationaryOptions, CyclostationaryPlan,
    LptvFoldingReport, SidebandCorrelationReport, am_pm_decomposition, fold_lptv_correlated_noise,
    fold_lptv_sideband_noise,
};
pub use psd::{
    CoherenceReport, CsdReport, Detrend, PsdReport, SpectrumScaling, SpectrumSides,
    TransferFunctionReport, WelchOptions, WelchPlan, coherence, csd, log_band_slope_db_per_decade,
    periodogram, periodogram_complex, tfestimate, welch, welch_complex,
};
pub use rf_metrics::{
    AcprOptions, AcprReport, AmAmPmOptions, AmAmPmPoint, AmAmPmReport, CcdfPoint,
    ChannelFilterMask, EvmOptions, EvmReport, PaprReport, acpr, acpr_real, am_am_am_pm, evm,
    papr_ccdf, papr_ccdf_real,
};
pub use serdes::{
    BathtubPoint, EyeMask, EyeMaskMargin, JitterDecomposition, Pam4EyeAccumulator, Pam4EyeOptions,
    Pam4EyeReport, Pam4SubEyeReport, SerdesEyeAccumulator, SerdesEyeOptions, SerdesEyeReport,
    analyze_pam4_eye, analyze_serdes_eye, ber_from_q_factor, erfc_exact, fit_dual_dirac_q_scale,
    q_factor_from_ber,
};

#[doc(hidden)]
pub mod __internal {
    pub use crate::psd::{
        SegmentPlan, accumulate_segment_power_soa, build_psd_freqs, compute_segment_power,
        knuth_two_sum, neumaier_add_nonneg, segment_power_scratch_req, transform_real_segment,
        transform_real_segment_into,
    };
}

pub use sht::{ShtGrid, ShtPlan, spherical_harmonic};
pub use snp_causal::{
    CausalImpulseOptions, CausalImpulseReport, MinimumExcessPhaseReport, extract_causal_impulse,
    separate_minimum_and_excess_phase,
};
pub use sparse::{
    FistaLassoReport, FistaOptions, OmpOptions, ReweightedL1Options, SparseFftBin, SparseFftConfig,
    SparseFftPlan, SparseRecoveryReport, SparseTone, sparse_fista_lasso, sparse_omp_spectrum,
    sparse_omp_spectrum_real, sparse_reweighted_l1,
};
pub use stft::{StftOptions, StftPlan, StftReport};
pub use stream::{LockFreeRingBuffer, NupolsConfig, NupolsConvolver, StreamingConvolver};
pub use streaming::{PartitionedConvolver, StreamingIstft, StreamingStft, StreamingWelch};
pub use subspace::{
    ArModel, ArPsdReport, EspritReport, MusicReport, ar_burg, ar_psd, ar_yule_walker, esprit,
    esprit_complex, music_pseudospectrum, music_pseudospectrum_complex,
};
pub use tone::{
    FilonHarmonicPlan, fourier_tone, fourier_tone_steady_tail, goertzel, goertzel_freq,
    resample_uniform,
};
pub use torus::{RealTorusPlan, RealTorusPlanNd, TorusConfig, TorusConfigNd, TorusTruncation};
pub use wavelet::{
    BoundaryMode, CwtReport, CwtWavelet, Dwt1D, Dwt2D, Modwt1D, ReassignedReport,
    SynchrosqueezedReport, Wavedec1D, WaveletFamily, cwt, dwt_1d, dwt_2d, idwt_1d, idwt_2d,
    imodwt_1d, modwt_1d, reassigned_spectrogram, synchrosqueezed_stft, wavedec_1d, waverec_1d,
};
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

/// Verify that `stack` can satisfy `req`, returning [`furrier_core::FftError::ScratchTooSmall`]
/// wrapped in [`SpectralError::Fft`] instead of panicking on undersized caller scratch.
#[inline]
pub(crate) fn check_stack(
    stack: &dyn_stack::MemStack,
    req: dyn_stack::StackReq,
) -> Result<(), SpectralError> {
    if stack.can_hold(req) {
        Ok(())
    } else {
        let padding = stack.as_ptr().align_offset(req.align_bytes());

        Err(furrier_core::FftError::ScratchTooSmall {
            required_bytes: req.size_bytes().saturating_add(padding),
            available_bytes: stack.len_bytes(),
        }
        .into())
    }
}
