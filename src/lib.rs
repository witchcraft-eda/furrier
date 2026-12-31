#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

//! ## Quick Start
//!
//! ```rust
//! use furrier::{Complex64, FftPlan, FftWorkspace, RfftPlan, fft, rfft};
//!
//! let plan = FftPlan::<f64>::new(8).unwrap();
//! let mut ws = FftWorkspace::new();
//! let mut buf = [Complex64::new(1.0, 0.0); 8];
//! plan.forward_with(&mut buf, &mut ws).unwrap();
//! assert!((buf[0].re - 8.0).abs() < 1e-12);
//!
//! let rplan = RfftPlan::<f64>::new(8).unwrap();
//! let spec = rplan.forward(&[1.0; 8]).unwrap();
//! assert_eq!(spec.len(), 5);
//!
//! // One-shot helpers for quick scripts and tests
//! let quick = rfft(&[1.0_f64; 8]).unwrap();
//! assert_eq!(quick.len(), 5);
//! let _ = fft(&[Complex64::new(1.0, 0.0); 8]).unwrap();
//! ```

/// Core 1D/2D/3D/ND complex FFT (AoS & split-complex SoA), real-to-complex FFT,
/// 1D/2D/3D NUFFT (Types 1–3), CZT/Zoom-FFT, 1D/2D/ND DCT/DST, workspace, and planner types.
pub mod core {
    #[doc(inline)]
    pub use furrier_core::*;
}

/// Window functions, Goertzel & Filon harmonic quadrature, phase/group delay,
/// periodogram/Welch PSD, STFT/ISTFT, convolution/Hilbert, IEEE-1241 metrics,
/// and quasi-periodic real torus plans.
#[cfg(feature = "spectral")]
pub mod spectral {
    #[doc(inline)]
    pub use furrier_spectral::*;
}

/// Parallel 1D 4-step, batched 1D, 2D, 3D, DCT/DST, Welch, and STFT transforms via `cauldrun-scheduler`.
#[cfg(feature = "parallel")]
pub mod parallel {
    #[doc(inline)]
    pub use furrier_parallel::*;
}

/// Apple Silicon Metal GPU FP32 (`f32`) and ~48-bit double-single (`f64`) 1D/2D/3D FFT & RFFT,
/// DCT/DST, convolution, STFT/Welch, Harmonic Balance torus, and composable command-graph plans.
#[cfg(feature = "metal")]
pub mod metal {
    #[doc(inline)]
    pub use furrier_metal::*;
}

/// AMD HIP/ROCm GPU wave32/64 KiB-LDS FFT, RFFT, 2D/3D, convolution, STFT, Welch, torus, and NUFFT plans.
#[cfg(feature = "hip")]
pub mod hip {
    #[doc(inline)]
    pub use furrier_hip::*;
}

#[cfg(feature = "std")]
pub mod auto;

#[cfg(feature = "distributed")]
pub mod distributed;

#[cfg(feature = "double-double")]
pub use furrier_core::{ComplexDd, DoubleDouble, DoubleDoubleFftPlan};
#[cfg(feature = "interval")]
pub use furrier_core::{
    EnclosureError, Interval, IntervalComplex, IntervalFftPlan, IntervalScalar,
};
#[cfg(feature = "std")]
pub use furrier_core::{Planner, PlannerBuilder};

pub use furrier_core::{
    Bf16, Bf16FftPlan, Complex, Complex32, Complex64, ComplexBf16, CztPlan, DctNorm, DctPlan,
    DctPlan2D, DctPlanNd, DctType, Direction, DstPlan, DstPlan2D, DstPlanNd, DstType,
    FIXED_FFT_LENS, FftError, FftPlan, FftPlan2D, FftPlan3D, FftPlanNd, FftWisdom, FftWorkspace,
    Float, GpuCrossoverHint, MAX_FIXED_FFT_LEN, MatrixView, MatrixViewMut, MemBuffer, MemStack,
    Normalization, NufftOptions, NufftPlan1D, NufftPlan2D, NufftPlan3D, PlanEffort, PlanStrategy,
    PrunedFftPlan, RfftPlan, RfftPlan2D, RfftPlan3D, RfftPlanNd, ShapeError, StackReq, WisdomEntry,
    WisdomPrecision, bf16_bits_to_complex32, bf16_bits_to_f32, complex32_to_bf16_bits,
    complex32_to_f16_bits, czt, dct, dst, f16_bits_to_complex32, f16_bits_to_f32, f32_to_bf16_bits,
    f32_to_f16_bits, fft, fft_fixed_inplace, fft_fixed_slice_inplace, fftfreq, fftfreq_hz,
    fftshift, fftshift_2d, fftshift_2d_view, fftshift_3d, ifft, ifft_fixed_normalized_inplace,
    ifft_normalized, ifftshift, ifftshift_2d, ifftshift_2d_view, ifftshift_3d, irfft,
    irfft_fixed_normalized, irfft_fixed_normalized_slice, irfft_normalized,
    is_supported_fixed_fft_len, next_fast_len, nufft_mode_indices, nufft1d1, nufft1d2, nufft1d3,
    nufft1d3_with_options, nufft2d1, nufft2d2, nufft2d3, nufft2d3_with_options, nufft3d1, nufft3d2,
    nufft3d3, nufft3d3_with_options, rfft, rfft_fixed, rfft_fixed_slice, rfftfreq, rfftfreq_hz,
    sme2_available, sme2_f64_available, sme2_svl_bytes, transpose_tiled, zoom_fft, zoom_fft_freqs,
    zoom_fft_real,
};

/// Convenient glob re-exports for enabled `furrier` features.
pub mod prelude {
    #[cfg(feature = "double-double")]
    pub use crate::core::{ComplexDd, DoubleDouble, DoubleDoubleFftPlan};
    #[cfg(feature = "interval")]
    pub use crate::core::{
        EnclosureError, Interval, IntervalComplex, IntervalFftPlan, IntervalScalar,
    };
    #[cfg(feature = "std")]
    pub use crate::core::{Planner, PlannerBuilder};

    pub use crate::core::{
        Bf16, Bf16FftPlan, Complex, Complex32, Complex64, ComplexBf16, CztPlan, DctNorm, DctPlan,
        DctPlan2D, DctPlanNd, DctType, Direction, DstPlan, DstPlan2D, DstPlanNd, DstType,
        FIXED_FFT_LENS, FftError, FftPlan, FftPlan2D, FftPlan3D, FftPlanNd, FftWisdom,
        FftWorkspace, Float, GpuCrossoverHint, MAX_FIXED_FFT_LEN, MatrixView, MatrixViewMut,
        MemBuffer, MemStack, Normalization, NufftOptions, NufftPlan1D, NufftPlan2D, NufftPlan3D,
        PlanEffort, PlanStrategy, PrunedFftPlan, RfftPlan, RfftPlan2D, RfftPlan3D, RfftPlanNd,
        ShapeError, StackReq, WisdomEntry, WisdomPrecision, bf16_bits_to_complex32,
        bf16_bits_to_f32, complex32_to_bf16_bits, complex32_to_f16_bits, czt, dct, dst,
        f16_bits_to_complex32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits, fft,
        fft_fixed_inplace, fft_fixed_slice_inplace, fftfreq, fftfreq_hz, fftshift, fftshift_2d,
        fftshift_2d_view, fftshift_3d, ifft, ifft_fixed_normalized_inplace, ifft_normalized,
        ifftshift, ifftshift_2d, ifftshift_2d_view, ifftshift_3d, irfft, irfft_fixed_normalized,
        irfft_fixed_normalized_slice, irfft_normalized, is_supported_fixed_fft_len, next_fast_len,
        nufft_mode_indices, nufft1d1, nufft1d2, nufft1d3, nufft1d3_with_options, nufft2d1,
        nufft2d2, nufft2d3, nufft2d3_with_options, nufft3d1, nufft3d2, nufft3d3,
        nufft3d3_with_options, rfft, rfft_fixed, rfft_fixed_slice, rfftfreq, rfftfreq_hz,
        sme2_available, sme2_f64_available, sme2_svl_bytes, transpose_tiled, zoom_fft,
        zoom_fft_freqs, zoom_fft_real,
    };

    #[cfg(feature = "spectral")]
    pub use crate::spectral::{
        AcprOptions, AcprReport, AllanPoint, AmAmPmOptions, AmAmPmPoint, AmAmPmReport,
        AmPmNoiseReport, ApftAliasingReport, ApftConfig, ApftPlan, ApftToneInfo, ApftTruncation,
        ArModel, ArPsdReport, BathtubPoint, BispectrumReport, BlockKalmanFilter, BodeMarginReport,
        BoundaryMode, CausalImpulseOptions, CausalImpulseReport, CcdfPoint, ChannelFilterMask,
        ChannelizerConfig, CoherenceReport, ColoredNoiseFilter, ColoredNoiseGenerator,
        ColoredNoiseOptions, ConvolveMode, CqtOptions, CqtPlan, CqtReport, CrossingSlope,
        CsdReport, CwtReport, CwtWavelet, CyclicPsdReport, CyclostationaryOptions,
        CyclostationaryPlan, DecisionFeedbackEqualizer, Detrend, DfeAlgorithm, DfeConfig,
        DpdReport, DpssResult, Dwt1D, Dwt2D, EqualizerModulation, EspritReport, EvmOptions,
        EvmReport, EyeMask, EyeMaskMargin, FftConvolver, FhtPlan, FilonHarmonicPlan, FilterBand,
        FistaLassoReport, FistaOptions, FrfEstimator, FrfOptions, FrfPlan, FrfReport,
        GainCrossover, GeneratorChunkSource, GfskConfig, GmpConfig, GmpFitReport, GmpModel,
        GmpTerm, HarmonicDistortionReport, HigherOrderOptions, IirDesign, JitterDecomposition,
        LmsFilter, LockFreeRingBuffer, LombScargleNorm, LombScarglePlan, LombScargleReport,
        LptvFoldingReport, MaskPoint, MinimumExcessPhaseReport, Modulation, Modwt1D,
        MultitaperOptions, MultitaperPlan, MusicReport, NlmsFilter, NoiseTableShaper,
        NonUniformPhaseNoiseOptions, NupolsConfig, NupolsConvolver, OfdmConfig, OfdmDemodReport,
        OfdmPacket, OgataHankelPlan, OmpOptions, OutOfCoreSpectralReader, OutOfCoreStftSummary,
        Pam4EyeAccumulator, Pam4EyeOptions, Pam4EyeReport, Pam4SubEyeReport, PaprReport,
        PartitionedConvolver, PeakEstimate, PeakScale, PhaseCrossover, PhaseNoiseMethod,
        PhaseNoiseReport, PolyphaseChannelizer, PolyphaseResampler, PolyphaseSynthesizer,
        PrbsGenerator, PsdReport, QamDemodReport, QamPacket, QamPacketConfig, RealTorusPlan,
        RealTorusPlanNd, ReassignedReport, RemezBand, ReweightedL1Options, RlsFilter,
        SampleChunkSource, ScalarKalmanFilter, SerdesEyeAccumulator, SerdesEyeOptions,
        SerdesEyeReport, ShtGrid, ShtPlan, SidebandCorrelationReport, SliceChunkSource, SosFilter,
        SosSection, SparseFftBin, SparseFftConfig, SparseFftPlan, SparseRecoveryReport, SparseTone,
        SpectralError, SpectralMask, SpectralMaskReport, SpectrumScaling, SpectrumSides,
        StftOptions, StftPlan, StftReport, StreamingConvolver, StreamingIstft, StreamingStft,
        StreamingWelch, SynchrosqueezedReport, ToneMetrics, ToneMetricsOptions, TorusConfig,
        TorusConfigNd, TorusTruncation, TransferFunctionReport, TransientPhaseNoiseOptions,
        TransientPhaseNoiseReport, TrispectrumPoint, TrispectrumQuery, TrispectrumSliceReport,
        TwoToneIp3Report, VcoLockReport, VolterraConfig, VolterraFitReport, VolterraModel,
        VolterraTerm, Wavedec1D, WaveletFamily, WelchOptions, WelchPlan, Window,
        WindowCoefficients, WindowSymmetry, acpr, acpr_real, am_am_am_pm, am_pm_decomposition,
        analyze_nonuniform_phase_noise, analyze_pam4_eye, analyze_serdes_eye,
        analyze_tone_spectrum, analyze_transient_phase_noise, ar_burg, ar_psd, ar_yule_walker,
        autocorrelate_fft, autocorrelate_fft_complex, ber_from_q_factor, bessel_i0, bessel_i0e,
        bispectrum, bispectrum_ensemble, bode_stability_margins, coherence, complex_cepstrum,
        convolve_fft, convolve_fft_2d, convolve_fft_complex, convolve_overlap_add, correlate_fft,
        correlate_fft_complex, costas_carrier_recovery, csd, cwt, demodulate_gfsk,
        demodulate_ofdm_packet, demodulate_qam_packet, design_channelizer_prototype, dpss, dwt_1d,
        dwt_2d, erfc_exact, esprit, esprit_complex, estimate_flicker_corner_hz, estimate_frf,
        eval_log_log_table, evm, extract_causal_impulse, extract_crossings_cubic,
        extract_crossings_nonuniform, extract_dpd_ila, fht_offset, fit_dual_dirac_q_scale,
        fold_lptv_correlated_noise, fold_lptv_sideband_noise, folded_frequency_hz, fourier_tone,
        fourier_tone_steady_tail, fractional_delay, gardner_timing_recovery, generate_gfsk_packet,
        generate_ofdm_packet, generate_qam_packet, goertzel, goertzel_freq, group_delay,
        group_delay_deg_hz, group_delay_from_response, group_delay_hz, hankel_ogata,
        harmonic_distortion_from_phasors, harmonic_distortion_from_series, hilbert, hilbert_padded,
        idwt_1d, idwt_2d, imodwt_1d, integrate_ssb_rms_jitter_band_s, integrate_ssb_rms_jitter_s,
        log_band_slope_db_per_decade, lomb_scargle, lomb_scargle_fast, lomb_scargle_fast_grid,
        minimum_phase_from_magnitude, modwt_1d, multitaper_psd, music_pseudospectrum,
        music_pseudospectrum_complex, nmse_db, overlapping_allan_deviation, papr_ccdf,
        papr_ccdf_real, periodogram, periodogram_complex, q_factor_from_ber, real_cepstrum,
        reassigned_spectrogram, refine_peak_jacobsen, refine_peak_parabolic, remez_fir,
        resample_fft, resample_fft_complex, resample_poly, resample_uniform, rrc_taps,
        separate_minimum_and_excess_phase, sparse_fista_lasso, sparse_omp_spectrum,
        sparse_omp_spectrum_real, sparse_reweighted_l1, spherical_harmonic,
        ssb_phase_noise_from_psd, synchrosqueezed_stft, synthesize_noise_table_fir, tfestimate,
        trispectrum_query, trispectrum_query_ensemble, trispectrum_slice, two_tone_ip3,
        unwrap_phase, unwrap_phase_deg, unwrap_phase_deg_in_place, unwrap_phase_in_place,
        vco_lock_profile, verify_spectral_mask, wavedec_1d, waverec_1d, welch, welch_complex,
    };

    #[cfg(all(feature = "spectral", feature = "std"))]
    pub use crate::spectral::{LeF32ReaderSource, LeF64ReaderSource};

    #[cfg(feature = "parallel")]
    pub use crate::parallel::{
        CACHE_NS_FFT_WISDOM, CancelToken, Cancelled, ChecksumVerifyMode,
        DEFAULT_FFT_WISDOM_PROFILE, Dispatch, DispatchOptions, FftExecutor, FftWisdomDiskCache,
        HardwareArbiter, HardwareWisdom, HostFingerprint, JobPriority, MmapCacheConfig,
        MmapCacheEntry, MmapCacheError, MmapCacheStats, MmapDiskCache, ParallelFftError,
        ParallelThresholds, SimdPreference, WisdomCacheError, WorkScheduler, host_hardware_wisdom,
        host_parallel_thresholds, load_or_calibrate_hardware_wisdom,
        load_or_calibrate_parallel_thresholds, load_wisdom_from_mmap_cache, par_czt_batch,
        par_czt_batch_with, par_czt_batch_with_stack, par_czt_real_batch, par_czt_real_batch_with,
        par_czt_real_batch_with_stack, par_dct_2d, par_dct_2d_in_place, par_dct_2d_in_place_with,
        par_dct_2d_in_place_with_stack, par_dct_2d_scratch_req, par_dct_2d_with,
        par_dct_2d_with_stack, par_dct_batch, par_dct_batch_with, par_dct_batch_with_stack,
        par_dst_2d, par_dst_2d_in_place, par_dst_2d_in_place_with, par_dst_2d_in_place_with_stack,
        par_dst_2d_scratch_req, par_dst_2d_with, par_dst_2d_with_stack, par_dst_batch,
        par_dst_batch_with, par_dst_batch_with_stack, par_fft_1d, par_fft_1d_scratch_req,
        par_fft_1d_with, par_fft_1d_with_stack, par_fft_2d, par_fft_2d_scratch_req,
        par_fft_2d_with, par_fft_2d_with_stack, par_fft_3d, par_fft_3d_scratch_req,
        par_fft_3d_with, par_fft_3d_with_stack, par_fft_batch, par_fft_batch_with,
        par_fft_batch_with_stack, par_fft_nd, par_fft_nd_scratch_req, par_fft_nd_with,
        par_fft_nd_with_stack, par_ifft_1d_normalized, par_ifft_1d_normalized_with,
        par_ifft_1d_normalized_with_stack, par_ifft_2d_normalized, par_ifft_2d_normalized_with,
        par_ifft_2d_normalized_with_stack, par_ifft_3d_normalized, par_ifft_3d_normalized_with,
        par_ifft_3d_normalized_with_stack, par_ifft_nd_normalized, par_ifft_nd_normalized_with,
        par_ifft_nd_normalized_with_stack, par_ifft_normalized_batch,
        par_ifft_normalized_batch_with, par_ifft_normalized_batch_with_stack, par_irfft_2d,
        par_irfft_2d_scratch_req, par_irfft_2d_with, par_irfft_2d_with_stack, par_irfft_3d,
        par_irfft_3d_scratch_req, par_irfft_3d_with, par_irfft_3d_with_stack, par_irfft_batch,
        par_irfft_batch_with, par_irfft_batch_with_stack, par_irfft_nd, par_irfft_nd_scratch_req,
        par_irfft_nd_with, par_irfft_nd_with_stack, par_nufft_1d_type1, par_nufft_1d_type1_with,
        par_nufft_1d_type2, par_nufft_1d_type2_with, par_nufft_2d_type1, par_nufft_2d_type1_with,
        par_nufft_2d_type2, par_nufft_2d_type2_with, par_nufft_3d_type1, par_nufft_3d_type1_with,
        par_nufft_3d_type2, par_nufft_3d_type2_with, par_rfft_2d, par_rfft_2d_scratch_req,
        par_rfft_2d_with, par_rfft_2d_with_stack, par_rfft_3d, par_rfft_3d_scratch_req,
        par_rfft_3d_with, par_rfft_3d_with_stack, par_rfft_batch, par_rfft_batch_with,
        par_rfft_batch_with_stack, par_rfft_nd, par_rfft_nd_scratch_req, par_rfft_nd_with,
        par_rfft_nd_with_stack, save_wisdom_to_mmap_cache,
    };

    #[cfg(all(feature = "parallel", feature = "spectral"))]
    pub use crate::parallel::{
        par_apft_freq_to_time_batch, par_apft_time_to_freq_batch, par_coherence,
        par_convolve_fft_2d, par_csd, par_frf, par_out_of_core_welch, par_stft, par_tfestimate,
        par_torus_fft_batch, par_torus_fft_batch_with, par_torus_fft_batch_with_stack,
        par_torus_ifft_batch, par_torus_ifft_batch_with, par_torus_ifft_batch_with_stack,
        par_torus_nd_fft_batch, par_torus_nd_fft_batch_with, par_torus_nd_fft_batch_with_stack,
        par_torus_nd_ifft_batch, par_torus_nd_ifft_batch_with, par_torus_nd_ifft_batch_with_stack,
        par_welch,
    };

    #[cfg(feature = "metal")]
    pub use crate::metal::{
        ComplexF16, GraphBuffer, GraphScratch, METAL_BF16_MAX_SRAM_FFT_LEN, METAL_FP16_MAX_FFT_LEN,
        METAL_FP16_MAX_RFFT_LEN, METAL_PAGE_ALIGN, MetalApftPlan, MetalBf16FftPlan,
        MetalChannelizer, MetalContext, MetalConvolve2DMode, MetalConvolve3DMode, MetalConvolver,
        MetalConvolver2D, MetalConvolver3D, MetalCztPlan, MetalDctPlan, MetalDctPlan2D,
        MetalDispatchReceipt, MetalDstPlan, MetalDstPlan2D, MetalError, MetalFftError,
        MetalFftGraph, MetalFftPlan, MetalFftPlan2D, MetalFftPlan2dF16, MetalFftPlan3D,
        MetalFftPlan3dF16, MetalFftPlanF16, MetalFlight, MetalNufftPlan1D, MetalNufftPlan2D,
        MetalNufftPlan3D, MetalQueueKind, MetalRfftPlan, MetalRfftPlan2D, MetalRfftPlan3D,
        MetalRfftPlanF16, MetalScalar, MetalStftPlan, MetalTorusPlan, MetalTorusPlanNd,
        MetalTorusTruncation, MetalWelchPlan, MetalWorkspace, PreparedMetalGraph,
        SharedMetalBuffer, TransientAllocation, TransientBuffer, TransientMemoryPlan,
        calibrate_metal_hardware_wisdom, download_bf16_shared, metal_crossover_from_wisdom,
        metal_disabled_by_env, metal_nufft1d3, metal_nufft1d3_with_options, metal_nufft2d3,
        metal_nufft2d3_with_options, metal_nufft3d3, metal_nufft3d3_with_options,
        upload_bf16_shared,
    };

    #[cfg(feature = "hip")]
    pub use crate::hip::{
        HipApftPlan, HipBuffer, HipCapturedPlan, HipChannelizer, HipComputeGraph, HipContext,
        HipConvolver, HipConvolver2D, HipConvolver3D, HipCztPlan, HipDctPlan, HipDctPlan2D,
        HipDstPlan, HipDstPlan2D, HipError, HipFftError, HipFftGraph, HipFftPlan, HipFftPlan2D,
        HipFftPlan2dF16, HipFftPlan3D, HipFftPlan3dF16, HipFftPlanF16, HipFftPrecision, HipFlight,
        HipFp64Preference, HipGraphBuffer, HipGraphScratch, HipNufftPlan1D, HipNufftPlan2D,
        HipNufftPlan3D, HipPipelineTelemetry, HipRfftPlan, HipRfftPlan2D, HipRfftPlan3D,
        HipRfftPlanF16, HipScalar, HipStftPlan, HipTcFftPlanBf16, HipTcFftPlanF16, HipTorusPlan,
        HipTorusPlanNd, HipTransientAllocation, HipTransientBuffer, HipTransientMemoryPlan,
        HipTripleBufferedPipeline, HipWelchPlan, HipWorkspace, PinnedHostBuffer, PreparedHipGraph,
        TCFFT_SUPPORTED_LENS, TcFftDispatchGeometry, calibrate_hip_hardware_wisdom,
        hip_crossover_from_wisdom, hip_disabled_by_env, hip_nufft1d3, hip_nufft1d3_with_precision,
        hip_nufft2d3, hip_nufft2d3_with_precision, hip_nufft3d3, hip_nufft3d3_with_precision,
    };

    #[cfg(feature = "std")]
    pub use crate::auto::{
        AutoBackend, AutoBf16FftPlan, AutoCztPlan, AutoDeviceBuffer, AutoError, AutoFftPlan,
        AutoFftPlan2D, AutoFftPlan2dF16, AutoFftPlan3D, AutoFftPlan3dF16, AutoFftPlanF16,
        AutoNufftPlan1D, AutoPolicy, AutoRfftPlan, AutoRfftPlan2D, AutoRfftPlanF16, AutoScalar,
        AutoWorkspace, SpectralEngine,
    };

    #[cfg(all(feature = "std", feature = "spectral"))]
    pub use crate::auto::{
        AutoApftPlan, AutoChannelizer, AutoConvolver, AutoConvolver2D, AutoConvolver3D,
        AutoTorusPlan, AutoWelchPlan,
    };

    #[cfg(feature = "distributed")]
    pub use crate::distributed::{
        ClusterRoutingOptions, DistributedDecomposition, DistributedFftConfig, DistributedFftError,
        DistributedFftPlan3D, DistributedFftWorker, DistributedPencilGrid, DistributedRfftPlan3D,
        DistributedScalar, DistributedStats, LocalPeerMesh, LocalPeerTransport,
        PeerHardwareSummary, PeerPacket, PeerPacketHeader, PeerTransport, PencilAxis, PencilBox,
        PencilConfig, PencilStats, PencilTopology, WorkloadAffinity, execute_local_pencil_fft,
        local_peer_hardware_summary,
    };

    #[cfg(feature = "cluster")]
    pub use crate::distributed::{ClusterPeerEndpoint, ClusterPeerTransport};
}
