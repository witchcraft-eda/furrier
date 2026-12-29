//! Allocation-counting verification that every repeated-execution hot path in `furrier-spectral`
//! performs strictly ZERO warm heap allocations when backed by `MemStack` / `FftWorkspace`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use furrier_core::{Complex64, FftError, FftWorkspace, MemBuffer, MemStack, StackReq};
use furrier_spectral::{
    ApftConfig, ApftPlan, ApftTruncation, BlockKalmanFilter, ChannelizerConfig, ColoredNoiseFilter,
    ColoredNoiseGenerator, ColoredNoiseOptions, ConvolveMode, CqtOptions, CqtPlan,
    CyclostationaryOptions, CyclostationaryPlan, DecisionFeedbackEqualizer, Detrend, DfeConfig,
    EqualizerModulation, FftConvolver, FhtPlan, FilterBand, FrfOptions, FrfPlan, GmpConfig,
    GmpModel, LeF64ReaderSource, LmsFilter, LombScargleNorm, LombScarglePlan, MultitaperOptions,
    MultitaperPlan, NlmsFilter, NupolsConfig, NupolsConvolver, PartitionedConvolver,
    PolyphaseChannelizer, PolyphaseResampler, PolyphaseSynthesizer, RealTorusPlan, RealTorusPlanNd,
    RlsFilter, SampleChunkSource, ScalarKalmanFilter, ShtGrid, ShtPlan, SosFilter, SpectralError,
    SpectrumScaling, SpectrumSides, StftOptions, StftPlan, StreamingConvolver, StreamingIstft,
    StreamingStft, StreamingWelch, TorusConfig, TorusConfigNd, TorusTruncation, VolterraConfig,
    VolterraModel, WelchOptions, WelchPlan, Window, fht_offset,
};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to the system allocator and increments an atomic counter.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }

        // SAFETY: forwarded to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }

        // SAFETY: forwarded to `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn assert_zero_allocs(label: &str, f: impl FnOnce()) {
    ALLOCS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    f();
    TRACKING.store(false, Ordering::SeqCst);
    let count = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        count, 0,
        "{label} performed {count} unexpected heap allocations"
    );
}

#[test]
fn spectral_hot_paths_perform_zero_warm_heap_allocations() {
    let fs = 4096.0_f64;
    let sig_a: Vec<f64> = (0..1024)
        .map(|i| {
            let t = (i as f64) / fs;
            (std::f64::consts::TAU * 256.0 * t).sin()
                + 0.4 * (std::f64::consts::TAU * 712.0 * t).cos()
        })
        .collect();
    let sig_b: Vec<f64> = (0..1024)
        .map(|i| {
            let t = (i as f64) / fs;
            0.7 * (std::f64::consts::TAU * 256.0 * t + 0.5).sin()
                - 0.25 * (std::f64::consts::TAU * 712.0 * t).sin()
        })
        .collect();

    let mut ws = FftWorkspace::new();

    // 1. WelchPlan: welch / csd / coherence / tfestimate (OneSided & TwoSided)
    for sides in [SpectrumSides::OneSided, SpectrumSides::TwoSided] {
        let w_plan = WelchPlan::<f64>::new(
            WelchOptions::new(128)
                .with_overlap(64)
                .with_nfft(256)
                .with_window(Window::Hann)
                .with_detrend(Detrend::Linear)
                .with_scaling(SpectrumScaling::Density)
                .with_sides(sides),
        )
        .unwrap();

        let ref_psd = w_plan.welch(&sig_a, fs).unwrap();
        let ref_csd = w_plan.csd(&sig_a, &sig_b, fs).unwrap();
        let ref_coh = w_plan.coherence(&sig_a, &sig_b, fs).unwrap();
        let ref_tf = w_plan.tfestimate(&sig_a, &sig_b, fs).unwrap();

        let bins = w_plan.bins();
        let mut out_psd = vec![0.0_f64; bins];
        let mut out_csd = vec![Complex64::new(0.0, 0.0); bins];
        let mut out_coh = vec![0.0_f64; bins];
        let mut out_tf = vec![Complex64::new(0.0, 0.0); bins];
        let mut out_tf_coh = vec![0.0_f64; bins];

        // Warm up workspace
        let _ = w_plan
            .welch_into_with(&sig_a, fs, &mut out_psd, &mut ws)
            .unwrap();
        let _ = w_plan
            .csd_into_with(&sig_a, &sig_b, fs, &mut out_csd, &mut ws)
            .unwrap();

        assert_zero_allocs("WelchPlan::welch_into_with", || {
            for _ in 0..3 {
                let segs = w_plan
                    .welch_into_with(&sig_a, fs, &mut out_psd, &mut ws)
                    .unwrap();
                assert_eq!(segs, ref_psd.segments);
            }
        });

        assert_zero_allocs("WelchPlan::csd/coherence/tfestimate_into_with", || {
            let _ = w_plan
                .csd_into_with(&sig_a, &sig_b, fs, &mut out_csd, &mut ws)
                .unwrap();
            let _ = w_plan
                .coherence_into_with(&sig_a, &sig_b, fs, &mut out_coh, &mut ws)
                .unwrap();
            let _ = w_plan
                .tfestimate_into_with(&sig_a, &sig_b, fs, &mut out_tf, &mut out_tf_coh, &mut ws)
                .unwrap();
        });

        assert_eq!(out_psd, ref_psd.values);
        assert_eq!(out_csd, ref_csd.values);
        assert_eq!(out_coh, ref_coh.values);
        assert_eq!(out_tf, ref_tf.response);
        assert_eq!(out_tf_coh, ref_tf.coherence);

        // Verify exact MemStack scratch_req rejects undersized stacks cleanly
        let mut tiny = MemBuffer::new(StackReq::new::<u8>(1));
        assert!(matches!(
            w_plan.welch_into_with_stack(&sig_a, fs, &mut out_psd, MemStack::new(&mut tiny)),
            Err(SpectralError::Fft(FftError::ScratchTooSmall { .. }))
        ));
    }

    // 2. StftPlan: stft_into_with & istft_into_with
    let stft_plan = StftPlan::<f64>::new(
        StftOptions::new(128, 64)
            .with_nfft(256)
            .with_window(Window::Hann)
            .with_center(true),
    )
    .unwrap();
    let ref_stft = stft_plan.stft(&sig_a, fs).unwrap();
    let ref_istft = stft_plan.istft(&ref_stft, None).unwrap();

    let num_frames = stft_plan.frame_count(sig_a.len());
    let mut frames_buf = vec![Complex64::new(0.0, 0.0); num_frames * stft_plan.freq_bins()];
    let mut recon_buf = vec![0.0_f64; sig_a.len()];

    let _ = stft_plan
        .stft_into_with(&sig_a, &mut frames_buf, &mut ws)
        .unwrap();
    stft_plan
        .istft_into_with(&frames_buf, num_frames, &mut recon_buf, &mut ws)
        .unwrap();

    assert_zero_allocs("StftPlan::stft_into_with & istft_into_with", || {
        for _ in 0..3 {
            let nf = stft_plan
                .stft_into_with(&sig_a, &mut frames_buf, &mut ws)
                .unwrap();
            assert_eq!(nf, num_frames);
            stft_plan
                .istft_into_with(&frames_buf, nf, &mut recon_buf, &mut ws)
                .unwrap();
        }
    });

    assert_eq!(frames_buf, ref_stft.frames);
    assert_eq!(recon_buf, ref_istft);

    // 3. FftConvolver: convolve_full_into_with
    let kernel: Vec<f64> = (0..45).map(|i| ((i as f64) * 0.2).cos() * 0.1).collect();
    let conv = FftConvolver::<f64>::new(&kernel, Some(64)).unwrap();
    let ref_conv = conv.convolve(&sig_a, ConvolveMode::Full).unwrap();
    let mut conv_out = vec![0.0_f64; sig_a.len() + kernel.len() - 1];

    conv.convolve_full_into_with(&sig_a, &mut conv_out, &mut ws)
        .unwrap();

    assert_zero_allocs("FftConvolver::convolve_full_into_with", || {
        for _ in 0..3 {
            conv.convolve_full_into_with(&sig_a, &mut conv_out, &mut ws)
                .unwrap();
        }
    });
    assert_eq!(conv_out, ref_conv);

    // 4. PartitionedConvolver: process_block_with & process_block_with_stack
    let mut upols = PartitionedConvolver::<f64>::new(&kernel, 64).unwrap();
    let mut block_out = vec![0.0_f64; 64];
    upols
        .process_block_with(&sig_a[..64], &mut block_out, &mut ws)
        .unwrap();
    upols.reset();

    assert_zero_allocs("PartitionedConvolver::process_block_with", || {
        for chunk in sig_a.as_chunks::<64>().0 {
            upols
                .process_block_with(chunk, &mut block_out, &mut ws)
                .unwrap();
        }
    });

    let mut upols_mem = MemBuffer::new(upols.scratch_req());
    upols.reset();
    assert_zero_allocs("PartitionedConvolver::process_block_with_stack", || {
        for chunk in sig_a.as_chunks::<64>().0 {
            upols
                .process_block_with_stack(chunk, &mut block_out, MemStack::new(&mut upols_mem))
                .unwrap();
        }
    });

    upols.reset();
    assert_zero_allocs("PartitionedConvolver::process_block (internal ws)", || {
        for chunk in sig_a.as_chunks::<64>().0 {
            upols.process_block(chunk, &mut block_out).unwrap();
        }
    });

    // 5. StreamingWelch, StreamingStft, StreamingIstft with warm workspace & reserved output
    let mut sw = StreamingWelch::<f64>::new(WelchOptions::new(128).with_overlap(64)).unwrap();
    sw.push_with_workspace(&sig_a[..128], &mut ws).unwrap();
    sw.reset();
    assert_zero_allocs("StreamingWelch::push_with_workspace", || {
        for chunk in sig_a.chunks(64) {
            sw.push_with_workspace(chunk, &mut ws).unwrap();
        }
    });

    sw.reset();
    assert_zero_allocs("StreamingWelch::push (internal ws)", || {
        for chunk in sig_a.chunks(64) {
            sw.push(chunk).unwrap();
        }
    });

    let mut sstft = StreamingStft::<f64>::new(StftOptions::new(128, 64)).unwrap();
    let mut sistft = StreamingIstft::<f64>::new(StftOptions::new(128, 64)).unwrap();
    let mut synth_out = Vec::with_capacity(sig_a.len() + 256);

    // Warm up workspace and pending capacity
    let _ = ws.stack_for(
        sstft
            .plan()
            .rfft()
            .forward_scratch_req()
            .or(sstft.plan().rfft().inverse_scratch_req()),
    );
    sstft
        .push_with_workspace(&sig_a[..64], &mut ws, |_| {})
        .unwrap();
    sstft.reset();
    sistft.reset();

    let mut istft_ws = FftWorkspace::with_req(sistft.plan().rfft().inverse_scratch_req());
    assert_zero_allocs("StreamingStft + StreamingIstft hot loop", || {
        for chunk in sig_a.chunks(64) {
            sstft
                .push_with_workspace(chunk, &mut ws, |frame| {
                    sistft
                        .push_frame_with_workspace(frame, &mut synth_out, &mut istft_ws)
                        .unwrap();
                })
                .unwrap();
        }
    });

    sstft.reset();
    sistft.reset();
    synth_out.clear();
    assert_zero_allocs("StreamingStft + StreamingIstft internal ws", || {
        for chunk in sig_a.chunks(64) {
            sstft
                .push_with(chunk, |frame| {
                    sistft.push_frame(frame, &mut synth_out).unwrap();
                })
                .unwrap();
        }
    });

    // 6. RealTorusPlan (1-tone & 2-tone) and RealTorusPlanNd (3-tone)
    let torus2 = RealTorusPlan::<f64>::new(TorusConfig::two_tone(
        1.0e9,
        3,
        1.01e9,
        3,
        TorusTruncation::Diamond,
    ))
    .unwrap();
    let spec2: Vec<Complex64> = (0..torus2.num_tones())
        .map(|i| Complex64::new((i as f64) * 0.1, if i == 0 { 0.0 } else { -0.05 }))
        .collect();
    let mut samp2 = vec![0.0_f64; torus2.num_samples()];
    let mut back2 = vec![Complex64::new(0.0, 0.0); torus2.num_tones()];

    torus2.ifft_real_with(&spec2, &mut samp2, &mut ws).unwrap();
    torus2.fft_real_with(&samp2, &mut back2, &mut ws).unwrap();

    assert_zero_allocs("RealTorusPlan::ifft_real_with & fft_real_with", || {
        for _ in 0..5 {
            torus2.ifft_real_with(&spec2, &mut samp2, &mut ws).unwrap();
            torus2.fft_real_with(&samp2, &mut back2, &mut ws).unwrap();
        }
    });

    let torus3 = RealTorusPlanNd::<f64>::new(TorusConfigNd::new(
        vec![1.0e9, 1.01e9, 1.023e9],
        vec![2, 2, 2],
        TorusTruncation::Diamond,
    ))
    .unwrap();
    let spec3: Vec<Complex64> = (0..torus3.num_tones())
        .map(|i| Complex64::new((i as f64) * 0.05, if i == 0 { 0.0 } else { 0.02 }))
        .collect();
    let mut samp3 = vec![0.0_f64; torus3.num_samples()];
    let mut back3 = vec![Complex64::new(0.0, 0.0); torus3.num_tones()];

    torus3.ifft_real_with(&spec3, &mut samp3, &mut ws).unwrap();
    torus3.fft_real_with(&samp3, &mut back3, &mut ws).unwrap();

    assert_zero_allocs("RealTorusPlanNd::ifft_real_with & fft_real_with", || {
        for _ in 0..5 {
            torus3.ifft_real_with(&spec3, &mut samp3, &mut ws).unwrap();
            torus3.fft_real_with(&samp3, &mut back3, &mut ws).unwrap();
        }
    });

    for (a, b) in spec3.iter().zip(back3.iter()) {
        assert!((a.re - b.re).abs() < 1e-12 && (a.im - b.im).abs() < 1e-12);
    }

    // 7. SosFilter & PolyphaseResampler zero-allocation hot paths
    let mut iir = SosFilter::<f64>::elliptic(5, 0.5, 50.0, FilterBand::Lowpass(600.0), fs).unwrap();
    let mut iir_out = vec![0.0_f64; sig_a.len()];
    assert_zero_allocs("SosFilter::process_into & process_in_place", || {
        iir.process_into(&sig_a, &mut iir_out).unwrap();
        iir.process_in_place(&mut iir_out);
    });

    let poly = PolyphaseResampler::<f64>::new(3, 2, 10, 5.0).unwrap();
    let mut poly_out = vec![0.0_f64; poly.output_len(sig_a.len())];
    assert_zero_allocs("PolyphaseResampler::process_into", || {
        poly.process_into(&sig_a, &mut poly_out).unwrap();
    });

    // 8. ApftPlan diamond-truncated 3-tone APFT zero-allocation hot path
    let apft = ApftPlan::new(ApftConfig::new(
        vec![1.0e9, 1.137e9, 1.1493e9],
        vec![3, 2, 2],
        ApftTruncation::Diamond,
    ))
    .unwrap();
    let apft_spec: Vec<Complex64> = (0..apft.num_tones())
        .map(|i| Complex64::new((i as f64) * 0.05, if i == 0 { 0.0 } else { -0.02 }))
        .collect();
    let mut apft_samp = vec![0.0_f64; apft.num_samples()];
    let mut apft_back = vec![Complex64::new(0.0, 0.0); apft.num_tones()];
    let mut apft_dspec = vec![Complex64::new(0.0, 0.0); apft.num_tones()];

    apft.freq_to_time_with(&apft_spec, &mut apft_samp, &mut ws)
        .unwrap();
    apft.time_to_freq_with(&apft_samp, &mut apft_back, &mut ws)
        .unwrap();

    assert_zero_allocs("ApftPlan::freq_to_time/time_to_freq/differentiate", || {
        for _ in 0..5 {
            apft.freq_to_time_with(&apft_spec, &mut apft_samp, &mut ws)
                .unwrap();
            apft.time_to_freq_with(&apft_samp, &mut apft_back, &mut ws)
                .unwrap();
            apft.differentiate_into(&apft_spec, &mut apft_dspec)
                .unwrap();
        }
    });

    // 9. ColoredNoiseFilter & ColoredNoiseGenerator zero-allocation hot path
    let cn_opts = ColoredNoiseOptions::new(1.0, 1.0, 1.0e5, 1.0e6);
    let mut cn_filter = ColoredNoiseFilter::<f64>::new(&cn_opts).unwrap();
    let mut cn_gen = ColoredNoiseGenerator::<f64>::new(&cn_opts, 1.0, 0xC010_0001).unwrap();
    let mut cn_buf = vec![0.0_f64; 1024];

    assert_zero_allocs("ColoredNoiseFilter & ColoredNoiseGenerator", || {
        cn_gen.fill(&mut cn_buf);
        cn_filter.process_in_place(&mut cn_buf);
    });

    // 10. FrfPlan (H1 / H2 / Hv + coherence) zero-allocation hot path
    let frf_plan = FrfPlan::<f64>::new(FrfOptions::new(128)).unwrap();
    let frf_bins = frf_plan.bins();
    let mut frf_h1 = vec![Complex64::new(0.0, 0.0); frf_bins];
    let mut frf_h2 = vec![Complex64::new(0.0, 0.0); frf_bins];
    let mut frf_hv = vec![Complex64::new(0.0, 0.0); frf_bins];
    let mut frf_coh = vec![0.0_f64; frf_bins];

    let _ = frf_plan
        .estimate_into_with(
            &sig_a,
            &sig_b,
            fs,
            &mut frf_h1,
            &mut frf_h2,
            &mut frf_hv,
            &mut frf_coh,
            &mut ws,
        )
        .unwrap();

    assert_zero_allocs("FrfPlan::estimate_into_with", || {
        for _ in 0..3 {
            let _ = frf_plan
                .estimate_into_with(
                    &sig_a,
                    &sig_b,
                    fs,
                    &mut frf_h1,
                    &mut frf_h2,
                    &mut frf_hv,
                    &mut frf_coh,
                    &mut ws,
                )
                .unwrap();
        }
    });

    // 11. CqtPlan sparse-kernel CQT zero-allocation hot path
    let cqt_plan = CqtPlan::<f64>::new(CqtOptions::new(fs, 128.0, 12, 36, 64)).unwrap();
    let cqt_frames = cqt_plan.frame_count(sig_a.len());
    let mut cqt_out = vec![Complex64::new(0.0, 0.0); cqt_frames * cqt_plan.num_bins()];
    let mut cqt_single = vec![Complex64::new(0.0, 0.0); cqt_plan.num_bins()];
    let frame_in = vec![0.25_f64; cqt_plan.nfft()];

    let _ = cqt_plan
        .cqt_into_with(&sig_a, &mut cqt_out, &mut ws)
        .unwrap();
    cqt_plan
        .cqt_frame_into_with(&frame_in, &mut cqt_single, &mut ws)
        .unwrap();

    assert_zero_allocs("CqtPlan::cqt_into_with & cqt_frame_into_with", || {
        for _ in 0..3 {
            let nf = cqt_plan
                .cqt_into_with(&sig_a, &mut cqt_out, &mut ws)
                .unwrap();
            assert_eq!(nf, cqt_frames);
            cqt_plan
                .cqt_frame_into_with(&frame_in, &mut cqt_single, &mut ws)
                .unwrap();
        }
    });

    // 12. CyclostationaryPlan (cyclic PSD & sideband covariance matrix) zero-allocation hot path
    let pnoise_plan =
        CyclostationaryPlan::<f64>::new(CyclostationaryOptions::new(128).with_overlap(64)).unwrap();
    let mut cyc_out = vec![Complex64::new(0.0, 0.0); pnoise_plan.nfft()];
    let mut sb_mat = vec![Complex64::new(0.0, 0.0); 5 * 5];

    let _ = pnoise_plan
        .cyclic_psd_into_with(&sig_a, fs, 16, &mut cyc_out, &mut ws)
        .unwrap();
    let _ = pnoise_plan
        .sideband_correlation_into_with(&sig_a, fs, 8, 2, 2, &mut sb_mat, &mut ws)
        .unwrap();

    assert_zero_allocs(
        "CyclostationaryPlan::cyclic_psd_into_with & sideband_correlation_into_with",
        || {
            for _ in 0..3 {
                let _ = pnoise_plan
                    .cyclic_psd_into_with(&sig_a, fs, 16, &mut cyc_out, &mut ws)
                    .unwrap();
                let _ = pnoise_plan
                    .sideband_correlation_into_with(&sig_a, fs, 8, 2, 2, &mut sb_mat, &mut ws)
                    .unwrap();
            }
        },
    );

    // 13. GmpModel & VolterraModel apply_into zero-allocation hot path
    let iq_in: Vec<Complex64> = (0..512)
        .map(|i| Complex64::new(sig_a[i] * 0.4, sig_b[i] * 0.4))
        .collect();
    let iq_out: Vec<Complex64> = iq_in
        .iter()
        .map(|&z| {
            let p = z.norm_sqr();
            Complex64::new(z.re * (1.0 - 0.1 * p), z.im * (1.0 - 0.1 * p))
        })
        .collect();
    let gmp_fit = GmpModel::fit(
        &iq_in,
        &iq_out,
        &GmpConfig::memory_polynomial(3, 2).with_lagging_cross(3, 2, 1),
    )
    .unwrap();
    let vol_fit = VolterraModel::fit(&iq_in, &iq_out, &VolterraConfig::new(2, 2)).unwrap();
    let mut gmp_pred = vec![Complex64::new(0.0, 0.0); iq_in.len()];
    let mut vol_pred = vec![Complex64::new(0.0, 0.0); iq_in.len()];

    assert_zero_allocs("GmpModel::apply_into & VolterraModel::apply_into", || {
        for _ in 0..3 {
            gmp_fit.model.apply_into(&iq_in, &mut gmp_pred).unwrap();
            vol_fit.model.apply_into(&iq_in, &mut vol_pred).unwrap();
        }
    });

    // 14. NupolsConvolver & StreamingConvolver zero-allocation per block
    let long_kernel: Vec<f64> = (0..1024)
        .map(|i| (-(i as f64) * 0.008).exp() * ((i as f64) * 0.13).cos())
        .collect();
    let mut nupols =
        NupolsConvolver::<f64>::new(&long_kernel, NupolsConfig::new(64).with_max_block_size(256))
            .unwrap();
    let mut nupols_mem = MemBuffer::new(nupols.scratch_req());
    let mut nupols_out = vec![0.0_f64; 64];

    assert_zero_allocs("NupolsConvolver::process_block_with_stack", || {
        for chunk in sig_a.as_chunks::<64>().0 {
            nupols
                .process_block_with_stack(chunk, &mut nupols_out, MemStack::new(&mut nupols_mem))
                .unwrap();
        }
    });

    let mut stream_conv = StreamingConvolver::<f64>::new(
        &long_kernel,
        NupolsConfig::new(64).with_max_block_size(256),
        512,
    )
    .unwrap();
    let mut sc_mem = MemBuffer::new(stream_conv.scratch_req());
    let mut sc_out = vec![0.0_f64; 64];

    assert_zero_allocs("StreamingConvolver push/pump/pop", || {
        for chunk in sig_a.as_chunks::<64>().0 {
            let _ = stream_conv.push_input(chunk);
            let _ = stream_conv
                .pump_with_stack(MemStack::new(&mut sc_mem))
                .unwrap();
            let _ = stream_conv.pop_output(&mut sc_out);
        }
    });

    // 15. Adaptive filters (LMS, NLMS, RLS, FFE+DFE) and Scalar/Block Kalman zero-allocation
    let mut lms = LmsFilter::<f64>::new(8, 0.01).unwrap();
    let mut nlms = NlmsFilter::<f64>::new(8, 0.5, 1e-6).unwrap();
    let mut rls = RlsFilter::<f64>::new(8, 0.99, 0.05).unwrap();
    let mut dfe =
        DecisionFeedbackEqualizer::<f64>::new(DfeConfig::rls(5, 4, EqualizerModulation::Nrz))
            .unwrap();
    let mut skalman = ScalarKalmanFilter::<f64>::new(1.0, 1.0, 1e-3, 1e-2, 0.0, 1.0).unwrap();
    let mut bkalman = BlockKalmanFilter::<f64>::new(
        2,
        1,
        &[1.0, 0.1, 0.0, 1.0],
        &[1.0, 0.0],
        &[1e-4, 0.0, 0.0, 1e-4],
        &[1e-2],
        &[0.0, 0.0],
        &[1.0, 0.0, 0.0, 1.0],
    )
    .unwrap();

    assert_zero_allocs("LMS/NLMS/RLS/DFE & Scalar/Block Kalman hot loops", || {
        for i in 0..128 {
            let x = sig_a[i];
            let d = sig_b[i];
            let _ = lms.step(x, d);
            let _ = nlms.step(x, d);
            let _ = rls.step(x, d);
            let _ = dfe.equalize_symbol(x, true);
            let _ = skalman.step(x);
            bkalman.step(&[x]).unwrap();
        }
    });

    // 16. PolyphaseChannelizer & PolyphaseSynthesizer zero-allocation per frame
    let ch_cfg = ChannelizerConfig::new(8).with_taps_per_channel(12);
    let mut ddc = PolyphaseChannelizer::<f64>::new(ch_cfg).unwrap();
    let mut duc = PolyphaseSynthesizer::<f64>::new(ch_cfg).unwrap();
    let mut ch_mem = MemBuffer::new(ddc.scratch_req().or(duc.scratch_req()));
    let mut sub_frame = vec![Complex64::new(0.0, 0.0); 8];
    let mut wb_out = vec![Complex64::new(0.0, 0.0); 8];

    assert_zero_allocs("PolyphaseChannelizer & PolyphaseSynthesizer frames", || {
        for frame in iq_in.as_chunks::<8>().0 {
            ddc.process_frame_with_stack(frame, &mut sub_frame, MemStack::new(&mut ch_mem))
                .unwrap();
            duc.process_frame_with_stack(&sub_frame, &mut wb_out, MemStack::new(&mut ch_mem))
                .unwrap();
        }
    });

    // 17. Out-of-core LeF64ReaderSource + StreamingWelch & StreamingStft chunk loop zero-alloc
    let raw_bytes: Vec<u8> = sig_a.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut le_src = LeF64ReaderSource::new(std::io::Cursor::new(raw_bytes.as_slice()), 256);
    let mut chunk_buf = vec![0.0_f64; 256];
    let mut ooc_welch =
        StreamingWelch::<f64>::new(WelchOptions::new(128).with_overlap(64)).unwrap();
    let mut ooc_stft = StreamingStft::<f64>::new(StftOptions::new(128, 64)).unwrap();

    // Warm workspace and pending buffers
    ooc_welch
        .push_with_workspace(&sig_a[..128], &mut ws)
        .unwrap();
    ooc_stft
        .push_with_workspace(&sig_a[..128], &mut ws, |_| {})
        .unwrap();
    ooc_welch.reset();
    ooc_stft.reset();

    assert_zero_allocs(
        "Out-of-core LeF64ReaderSource + StreamingWelch + StreamingStft",
        || loop {
            let n_read = le_src.next_chunk(&mut chunk_buf).unwrap();
            if n_read == 0 {
                break;
            }

            ooc_welch
                .push_with_workspace(&chunk_buf[..n_read], &mut ws)
                .unwrap();
            ooc_stft
                .push_with_workspace(&chunk_buf[..n_read], &mut ws, |_| {})
                .unwrap();
        },
    );
    assert_eq!(ooc_welch.segments(), 15);

    // 18. Wave 5 reusable plans: MultitaperPlan, LombScarglePlan, ShtPlan, FhtPlan zero-alloc
    let mt_plan = MultitaperPlan::new(256, MultitaperOptions::new(3.5)).unwrap();
    let mut mt_out = vec![0.0_f64; mt_plan.bins()];
    mt_plan
        .psd_into_with(&sig_a[..256], fs, &mut mt_out, &mut ws)
        .unwrap();

    assert_zero_allocs("MultitaperPlan::psd_into_with", || {
        for _ in 0..3 {
            mt_plan
                .psd_into_with(&sig_a[..256], fs, &mut mt_out, &mut ws)
                .unwrap();
        }
    });

    let ls_times: Vec<f64> = (0..128)
        .map(|i| (i as f64) * 0.004 + 0.0005 * ((i as f64) * 1.1).sin())
        .collect();
    let ls_vals: Vec<f64> = ls_times
        .iter()
        .map(|&t| 0.8 + (std::f64::consts::TAU * 15.0 * t).cos())
        .collect();
    let ls_plan = LombScarglePlan::new(1.0, 40, true, LombScargleNorm::Standard).unwrap();
    let mut ls_out = vec![0.0_f64; ls_plan.num_freqs()];
    ls_plan
        .evaluate_into_with(&ls_times, &ls_vals, &mut ls_out, &mut ws)
        .unwrap();

    assert_zero_allocs("LombScarglePlan::evaluate_into_with", || {
        for _ in 0..3 {
            ls_plan
                .evaluate_into_with(&ls_times, &ls_vals, &mut ls_out, &mut ws)
                .unwrap();
        }
    });

    let sht = ShtPlan::new(12, ShtGrid::GaussLegendre).unwrap();
    let mut sht_alm = vec![Complex64::ZERO; sht.num_coeffs()];
    sht_alm[sht.coeff_index(4, 2).unwrap()] = Complex64::new(0.75, -0.25);
    let mut sht_grid = vec![0.0_f64; sht.grid_len()];
    let mut sht_back = vec![Complex64::ZERO; sht.num_coeffs()];
    sht.synthesize_real_into_with(&sht_alm, &mut sht_grid, &mut ws)
        .unwrap();
    sht.analyze_real_into_with(&sht_grid, &mut sht_back, &mut ws)
        .unwrap();

    assert_zero_allocs("ShtPlan::synthesize/analyze_real_into_with", || {
        for _ in 0..3 {
            sht.synthesize_real_into_with(&sht_alm, &mut sht_grid, &mut ws)
                .unwrap();
            sht.analyze_real_into_with(&sht_grid, &mut sht_back, &mut ws)
                .unwrap();
        }
    });
    assert!(
        (sht_back[sht.coeff_index(4, 2).unwrap()] - Complex64::new(0.75, -0.25)).norm() < 1e-12
    );

    let off = fht_offset(0.05, 0.0, 0.0, 0.0).unwrap();
    let fht = FhtPlan::new(256, 0.05, 0.0, 0.0, off).unwrap();
    let fht_in = vec![0.5_f64; 256];
    let mut fht_mid = vec![0.0_f64; 256];
    let mut fht_back = vec![0.0_f64; 256];
    fht.fht_into_with(&fht_in, &mut fht_mid, &mut ws).unwrap();
    fht.ifht_into_with(&fht_mid, &mut fht_back, &mut ws)
        .unwrap();

    assert_zero_allocs("FhtPlan::fht/ifht_into_with", || {
        for _ in 0..3 {
            fht.fht_into_with(&fht_in, &mut fht_mid, &mut ws).unwrap();
            fht.ifht_into_with(&fht_mid, &mut fht_back, &mut ws)
                .unwrap();
        }
    });

    // Sublinear uniform-grid SparseFftPlan (sFFT) zero-alloc verification.
    let sfft_n = 65_536usize;
    let sfft_plan = furrier_spectral::SparseFftPlan::<f64>::new(
        sfft_n,
        furrier_spectral::SparseFftConfig::new(8),
    )
    .unwrap();
    assert!(sfft_plan.is_sublinear());
    let mut sfft_sig = vec![Complex64::ZERO; sfft_n];
    sfft_sig[137] = Complex64::new(sfft_n as f64, 0.0);
    sfft_sig[40_123] = Complex64::new(0.0, -(sfft_n as f64) * 0.5);
    let ifft = furrier_core::FftPlan::<f64>::new(sfft_n).unwrap();
    ifft.inverse_normalized_with(&mut sfft_sig, &mut ws)
        .unwrap();

    let mut sfft_out = vec![
        furrier_spectral::SparseFftBin {
            index: 0,
            value: Complex64::ZERO,
        };
        16
    ];
    let n_found = sfft_plan
        .forward_into_with(&sfft_sig, &mut sfft_out, &mut ws)
        .unwrap();
    assert_eq!(n_found, 2);

    assert_zero_allocs("SparseFftPlan::forward_into_with (N=65536, k=8)", || {
        for _ in 0..3 {
            let k_got = sfft_plan
                .forward_into_with(&sfft_sig, &mut sfft_out, &mut ws)
                .unwrap();
            assert_eq!(k_got, 2);
        }
    });
}
