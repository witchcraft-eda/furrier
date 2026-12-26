//! Integration tests for the top-level `furrier` facade crate and prelude.

use furrier::prelude::*;

#[test]
fn root_core_prelude_round_trip() {
    let plan = FftPlan::<f64>::new(17).unwrap();
    let mut buf: Vec<Complex64> = (0..17)
        .map(|i| Complex64::new((i as f64).sin(), (i as f64).cos()))
        .collect();
    let orig = buf.clone();

    let mut ws = FftWorkspace::new();
    plan.forward_with(&mut buf, &mut ws).unwrap();
    plan.inverse_normalized_with(&mut buf, &mut ws).unwrap();

    for (g, w) in buf.iter().zip(orig.iter()) {
        assert!((g.re - w.re).abs() < 1e-12);
        assert!((g.im - w.im).abs() < 1e-12);
    }

    // Split-complex (SoA) round-trip and agreement with interleaved FFT.
    let plan64 = FftPlan::<f64>::new(64).unwrap();
    let mut re: Vec<f64> = (0..64).map(|i| ((i as f64) * 0.31).sin()).collect();
    let mut im: Vec<f64> = (0..64).map(|i| ((i as f64) * 0.17).cos()).collect();
    let mut interleaved: Vec<Complex64> = re
        .iter()
        .zip(im.iter())
        .map(|(&r, &i)| Complex64::new(r, i))
        .collect();

    plan64.forward_with(&mut interleaved, &mut ws).unwrap();
    plan64
        .forward_split_with(&mut re, &mut im, &mut ws)
        .unwrap();

    for (k, z) in interleaved.iter().enumerate() {
        assert!((re[k] - z.re).abs() < 1e-12);
        assert!((im[k] - z.im).abs() < 1e-12);
    }

    // 1D NUFFT Types 1, 2, and 3 via root prelude.
    let nufft = NufftPlan1D::<f64>::new(16, NufftOptions::new(1e-11)).unwrap();
    let x = [0.25_f64, -1.4, 2.75, 4.9];
    let strengths = [
        Complex64::new(1.0, -0.3),
        Complex64::new(-0.4, 0.8),
        Complex64::new(0.6, 0.2),
        Complex64::new(-0.7, -0.5),
    ];
    let mut modes = vec![Complex64::ZERO; nufft.num_modes()];
    nufft
        .type1_with(&x, &strengths, &mut modes, Direction::Forward, &mut ws)
        .unwrap();

    let t1_oneshot = nufft1d1(&x, &strengths, 16, Direction::Forward, 1e-11).unwrap();
    for (a, b) in modes.iter().zip(t1_oneshot.iter()) {
        assert!((a.re - b.re).abs() < 1e-12 && (a.im - b.im).abs() < 1e-12);
    }

    let targets: Vec<f64> = nufft_mode_indices(16)
        .into_iter()
        .map(|k| k as f64)
        .collect();
    let t3 = nufft1d3(&x, &strengths, &targets, Direction::Forward, 1e-11).unwrap();
    for (a, b) in modes.iter().zip(t3.iter()) {
        assert!((a.re - b.re).abs() < 1e-10 && (a.im - b.im).abs() < 1e-10);
    }

    let t2 = nufft1d2(&x, &modes, Direction::Inverse, 1e-11).unwrap();
    assert_eq!(t2.len(), x.len());
}

#[cfg(feature = "spectral")]
#[test]
fn root_spectral_prelude_smoke() {
    let fs = 2048.0_f64;
    let sig: Vec<f64> = (0..512)
        .map(|i| (std::f64::consts::TAU * 64.0 * (i as f64) / fs).sin())
        .collect();

    let rep = periodogram(
        &sig,
        fs,
        Window::Hann,
        Detrend::Constant,
        SpectrumScaling::Power,
        SpectrumSides::OneSided,
    )
    .unwrap();

    assert!((rep.values[16] - 0.5).abs() < 1e-12);
}

#[cfg(all(feature = "spectral", feature = "serde"))]
#[test]
fn serde_round_trips_direction_and_welch_options() {
    let dir_json = serde_json::to_string(&Direction::Forward).unwrap();
    let dir: Direction = serde_json::from_str(&dir_json).unwrap();
    assert_eq!(dir, Direction::Forward);

    let opts = WelchOptions::new(256)
        .with_overlap(128)
        .with_nfft(512)
        .with_window(Window::Kaiser(7.5))
        .with_detrend(Detrend::Linear)
        .with_scaling(SpectrumScaling::Density)
        .with_sides(SpectrumSides::OneSided);

    let json = serde_json::to_string(&opts).unwrap();
    let decoded: WelchOptions = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, opts);
}

#[cfg(all(feature = "parallel", feature = "spectral"))]
#[test]
fn root_parallel_and_spectral_work_together() {
    let fs = 4096.0_f64;
    let sig: Vec<f64> = (0..4096)
        .map(|i| (std::f64::consts::TAU * 256.0 * (i as f64) / fs).cos())
        .collect();
    let plan = WelchPlan::<f64>::new(WelchOptions::new(512)).unwrap();

    let rep = par_welch(
        WorkScheduler::global(),
        &plan,
        &sig,
        fs,
        DispatchOptions::interactive(),
    )
    .unwrap();

    assert_eq!(rep.segments, 15);
    assert!(rep.values[32] > rep.values[10] * 1e6);
}

#[cfg(feature = "metal")]
#[test]
fn root_metal_prelude_matches_cpu_core() {
    if MetalContext::global().is_none() {
        return;
    }

    let n = 128;
    let cpu = FftPlan::<f32>::new(n).unwrap();
    let gpu = MetalFftPlan::<f32>::new(n).unwrap();

    let orig: Vec<Complex32> = (0..n)
        .map(|i| Complex32::new(((i as f64) * 0.3).sin() as f32, 0.0))
        .collect();
    let mut c = orig.clone();
    let mut g = orig;

    cpu.forward_in_place(&mut c).unwrap();
    gpu.forward_in_place(&mut g).unwrap();

    for (a, b) in c.iter().zip(g.iter()) {
        assert!((a.re - b.re).abs() < 1e-3 && (a.im - b.im).abs() < 1e-3);
    }

    #[cfg(feature = "spectral")]
    {
        // Verify MetalStftPlan and MetalWelchPlan match furrier-spectral's StftPlan & WelchPlan
        let fs = 2048.0_f64;
        let sig: Vec<f64> = (0..1024)
            .map(|i| 1.5 + (std::f64::consts::TAU * 128.0 * (i as f64) / fs).cos())
            .collect();

        let cpu_stft = StftPlan::<f64>::new(
            StftOptions::new(128, 32)
                .with_nfft(256)
                .with_window(Window::Hann)
                .with_center(true),
        )
        .unwrap();
        let gpu_stft =
            MetalStftPlan::<f64>::new(cpu_stft.window().as_slice(), 32, 256, true).unwrap();

        let rep_cpu = cpu_stft.stft(&sig, fs).unwrap();
        let frames_gpu = gpu_stft.stft(&sig).unwrap();
        assert_eq!(frames_gpu.len(), rep_cpu.frames.len());
        for (a, b) in frames_gpu.iter().zip(rep_cpu.frames.iter()) {
            assert!((a.re - b.re).abs() < 1e-9 && (a.im - b.im).abs() < 1e-9);
        }

        let cpu_welch = WelchPlan::<f64>::new(
            WelchOptions::new(128)
                .with_overlap(64)
                .with_nfft(256)
                .with_window(Window::Hann)
                .with_detrend(Detrend::Constant)
                .with_scaling(SpectrumScaling::Density)
                .with_sides(SpectrumSides::OneSided),
        )
        .unwrap();
        let gpu_welch =
            MetalWelchPlan::<f64>::new(cpu_welch.window().as_slice(), 64, 256, true, true).unwrap();

        let psd_cpu = cpu_welch.welch(&sig, fs).unwrap();
        let psd_gpu = gpu_welch.psd(&sig, fs, true).unwrap();
        assert_eq!(psd_gpu.len(), psd_cpu.values.len());
        let max_p = psd_cpu.values.iter().copied().fold(1.0_f64, f64::max);
        for (&a, &b) in psd_gpu.iter().zip(psd_cpu.values.iter()) {
            assert!((a - b).abs() <= 1e-10 * max_p);
        }

        // Verify MetalTorusPlan (2-tone Diamond) matches furrier-spectral::RealTorusPlan
        let cpu_t2 = RealTorusPlan::<f64>::new(
            TorusConfig::two_tone(1.0e9, 5, 1.07e9, 3, TorusTruncation::Diamond).with_oversample(2),
        )
        .unwrap();
        let gpu_t2 =
            MetalTorusPlan::<f64>::two_tone(1.0e9, 5, 1.07e9, 3, MetalTorusTruncation::Diamond, 2)
                .unwrap();

        assert_eq!(gpu_t2.tones(), cpu_t2.tones());
        assert_eq!(gpu_t2.grid_shape(), cpu_t2.grid_shape());

        let spec2: Vec<Complex64> = (0..cpu_t2.num_tones())
            .map(|i| {
                if i == 0 {
                    Complex64::new(0.75, 0.0)
                } else {
                    Complex64::new(((i as f64) * 0.41).cos(), ((i as f64) * 0.29).sin())
                }
            })
            .collect();

        let samples_cpu2 = cpu_t2.ifft_real(&spec2).unwrap();
        let samples_gpu2 = gpu_t2.ifft_real(&spec2).unwrap();
        for (&a, &b) in samples_gpu2.iter().zip(samples_cpu2.iter()) {
            assert!((a - b).abs() < 1e-10, "2-tone ifft mismatch: {a} vs {b}");
        }

        let back_cpu2 = cpu_t2.fft_real(&samples_cpu2).unwrap();
        let back_gpu2 = gpu_t2.fft_real(&samples_gpu2).unwrap();
        for (a, b) in back_gpu2.iter().zip(back_cpu2.iter()) {
            assert!(
                (a.re - b.re).abs() < 1e-10 && (a.im - b.im).abs() < 1e-10,
                "2-tone fft mismatch: {a:?} vs {b:?}"
            );
        }

        // Verify MetalTorusPlanNd (3-tone Box) matches furrier-spectral::RealTorusPlanNd
        let freqs3 = [1.0e9, 1.13e9, 1.17e9];
        let harms3 = [3, 2, 2];
        let cpu_t3 = RealTorusPlanNd::<f64>::new(
            TorusConfigNd::new(freqs3.to_vec(), harms3.to_vec(), TorusTruncation::Box)
                .with_oversample(2),
        )
        .unwrap();
        let gpu_t3 =
            MetalTorusPlanNd::<f64>::new(&freqs3, &harms3, MetalTorusTruncation::Box, 2).unwrap();

        assert_eq!(gpu_t3.num_tones(), cpu_t3.num_tones());
        assert_eq!(gpu_t3.grid_shape(), cpu_t3.grid_shape());
        for t in 0..cpu_t3.num_tones() {
            assert_eq!(gpu_t3.tone_indices(t), cpu_t3.tone_indices(t));
        }

        let spec3: Vec<Complex64> = (0..cpu_t3.num_tones())
            .map(|i| {
                if i == 0 {
                    Complex64::new(-0.35, 0.0)
                } else {
                    Complex64::new(((i as f64) * 0.19).sin(), ((i as f64) * 0.37).cos())
                }
            })
            .collect();

        let samples_cpu3 = cpu_t3.ifft_real(&spec3).unwrap();
        let samples_gpu3 = gpu_t3.ifft_real(&spec3).unwrap();
        for (&a, &b) in samples_gpu3.iter().zip(samples_cpu3.iter()) {
            assert!((a - b).abs() < 1e-9, "3-tone ifft mismatch: {a} vs {b}");
        }

        // Verify MetalFftGraph fuses 3-tone IFFT -> FFT into a single command buffer.
        let ctx = MetalContext::global().unwrap();
        let mut spec_in_buf = ctx.alloc_shared::<[f32; 4]>(gpu_t3.num_tones()).unwrap();
        let real_buf = ctx.alloc_shared::<[f32; 2]>(gpu_t3.num_samples()).unwrap();
        let spec_out_buf = ctx.alloc_shared::<[f32; 4]>(gpu_t3.num_tones()).unwrap();
        let scratch_buf = ctx.alloc_shared_bytes(gpu_t3.scratch_bytes(1)).unwrap();

        {
            let dst = spec_in_buf.as_mut_slice::<[f32; 4]>(gpu_t3.num_tones());
            for (slot, &z) in dst.iter_mut().zip(spec3.iter()) {
                let [rhi, rlo] = furrier::metal::f64_to_ds(z.re);
                let [ihi, ilo] = furrier::metal::f64_to_ds(z.im);
                *slot = [rhi, rlo, ihi, ilo];
            }
        }

        let mut graph = MetalFftGraph::with_context(ctx);
        gpu_t3
            .encode_ifft_shared(&spec_in_buf, &real_buf, &scratch_buf, 1, &mut graph)
            .unwrap();
        gpu_t3
            .encode_fft_shared(&real_buf, &spec_out_buf, &scratch_buf, 1, &mut graph)
            .unwrap();
        // SAFETY: No CPU slices borrow these shared buffers during GPU execution.
        unsafe { graph.execute().unwrap() };

        let got_ds = spec_out_buf.as_slice::<[f32; 4]>(gpu_t3.num_tones());
        for (slot, &want) in got_ds.iter().zip(spec3.iter()) {
            let re = furrier::metal::ds_to_f64([slot[0], slot[1]]);
            let im = furrier::metal::ds_to_f64([slot[2], slot[3]]);
            assert!((re - want.re).abs() < 1e-9 && (im - want.im).abs() < 1e-9);
        }

        // Verify CPU diamond-truncated ApftPlan -> GPU MetalApftPlan<f64> (DS) batched parity.
        let apft_cpu = ApftPlan::new(ApftConfig::new(
            vec![1.0e9, 1.137e9, 1.1493e9],
            vec![3, 2, 2],
            ApftTruncation::Diamond,
        ))
        .unwrap();
        let apft_gpu = MetalApftPlan::<f64>::with_context(
            ctx,
            apft_cpu.num_tones(),
            apft_cpu.num_samples(),
            apft_cpu.inverse_matrix(),
            apft_cpu.forward_matrix(),
        )
        .unwrap();

        let batch = 6usize;
        let mut apft_specs = vec![Complex64::ZERO; batch * apft_cpu.num_tones()];
        for b in 0..batch {
            apft_specs[b * apft_cpu.num_tones()] = Complex64::new(0.25 * ((b + 1) as f64), 0.0);
            for m in 1..apft_cpu.num_tones() {
                apft_specs[b * apft_cpu.num_tones() + m] = Complex64::new(
                    ((b * 13 + m) as f64 * 0.21).sin(),
                    ((b * 7 + m) as f64 * 0.37).cos(),
                );
            }
        }

        let mut cpu_ws = FftWorkspace::new();
        let mut cpu_samp = vec![0.0_f64; batch * apft_cpu.num_samples()];
        apft_cpu
            .freq_to_time_batch_with(&apft_specs, &mut cpu_samp, &mut cpu_ws)
            .unwrap();

        let mut gpu_ws = MetalWorkspace::with_context(ctx);
        let mut gpu_samp = vec![0.0_f64; batch * apft_cpu.num_samples()];
        let mut gpu_back = vec![Complex64::ZERO; batch * apft_cpu.num_tones()];
        apft_gpu
            .freq_to_time_batch(&apft_specs, &mut gpu_samp, batch, &mut gpu_ws)
            .unwrap();
        apft_gpu
            .time_to_freq_batch(&gpu_samp, &mut gpu_back, batch, &mut gpu_ws)
            .unwrap();

        for (&g, &c) in gpu_samp.iter().zip(cpu_samp.iter()) {
            assert!(
                (g - c).abs() < 1e-10,
                "MetalApftPlan DS sample mismatch: {g} vs {c}"
            );
        }
        for (&g, &w) in gpu_back.iter().zip(apft_specs.iter()) {
            assert!(
                (g - w).norm() < 1e-10,
                "MetalApftPlan DS round-trip mismatch"
            );
        }

        // Verify Normalization::Ortho unitary Parseval energy preservation on live Metal.
        let m_fft = MetalFftPlan::<f64>::new(128).unwrap();
        let m_in: Vec<Complex64> = (0..128)
            .map(|i| Complex64::new(((i as f64) * 0.13).sin(), ((i as f64) * 0.27).cos()))
            .collect();
        let energy_in: f64 = m_in.iter().map(|z| z.norm_sqr()).sum();
        let mut m_work = m_in.clone();
        m_fft
            .process_batch(&mut m_work, Direction::Forward, Normalization::Ortho)
            .unwrap();
        let energy_out: f64 = m_work.iter().map(|z| z.norm_sqr()).sum();
        assert!((energy_out - energy_in).abs() / energy_in < 1e-11);

        m_fft
            .process_batch(&mut m_work, Direction::Inverse, Normalization::Ortho)
            .unwrap();
        for (a, b) in m_work.iter().zip(m_in.iter()) {
            assert!((*a - *b).norm() < 1e-11);
        }
    }
}

#[cfg(feature = "std")]
#[test]
fn wave5_api_unifications_ortho_planner_builder_and_parallel_wrappers() {
    use std::sync::Arc;

    // 1. PlannerBuilder + public from_plans / with_wisdom + FftWorkspace geometric growth.
    let wisdom = FftWisdom::new();
    let planner = PlannerBuilder::new()
        .with_limits(64, 8 * 1024 * 1024)
        .with_wisdom(wisdom.clone())
        .with_effort(PlanEffort::Estimate)
        .build::<f64>();
    let p1 = planner.plan_fft_1d(32).unwrap();
    let p2 = FftPlan2D::<f64>::from_plans(Arc::clone(&p1), Arc::clone(&p1)).unwrap();
    assert_eq!(p2.shape(), (32, 32));

    let r2 = RfftPlan2D::<f64>::with_wisdom(16, 24, &wisdom).unwrap();
    assert_eq!(r2.spectrum_len(), 16 * 13);
    let r3 = RfftPlan3D::<f64>::with_wisdom(4, 6, 8, &wisdom).unwrap();
    assert_eq!(r3.spectrum_len(), 4 * 6 * 5);
    let rnd = RfftPlanNd::<f64>::with_wisdom(&[2, 3, 4], &wisdom).unwrap();
    assert_eq!(rnd.len(), 24);
    assert!(!rnd.is_empty());

    let mut ws = FftWorkspace::with_capacity_bytes(256);
    assert!(ws.capacity_bytes() >= 256);
    ws.ensure(StackReq::new::<u8>(300));
    assert!(ws.capacity_bytes() >= 512);

    // 2. Normalization::Ortho across DoubleDouble, Interval, and AutoFftPlan.
    #[cfg(feature = "double-double")]
    {
        let dd = DoubleDoubleFftPlan::new(24).unwrap();
        let mut buf: Vec<ComplexDd> = (0..24)
            .map(|i| ComplexDd::from_f64(((i as f64) * 0.3).sin(), ((i as f64) * 0.2).cos()))
            .collect();
        let orig = buf.clone();
        let e_in: f64 = orig
            .iter()
            .map(|z| z.re.rounded().powi(2) + z.im.rounded().powi(2))
            .sum();

        dd.process_in_place(&mut buf, Direction::Forward, Normalization::Ortho)
            .unwrap();
        let e_out: f64 = buf
            .iter()
            .map(|z| z.re.rounded().powi(2) + z.im.rounded().powi(2))
            .sum();
        assert!((e_out - e_in).abs() / e_in < 1e-14);

        dd.process_in_place(&mut buf, Direction::Inverse, Normalization::Ortho)
            .unwrap();
        for (a, b) in buf.iter().zip(orig.iter()) {
            assert!((a.re - b.re).rounded().abs() < 1e-28);
            assert!((a.im - b.im).rounded().abs() < 1e-28);
        }
    }

    #[cfg(feature = "interval")]
    {
        let iv = IntervalFftPlan::<f64>::new(16).unwrap();
        let pts: Vec<Complex64> = (0..16)
            .map(|i| Complex64::new(((i as f64) * 0.19).cos(), ((i as f64) * 0.41).sin()))
            .collect();
        let mut boxes: Vec<IntervalComplex<f64>> = pts
            .iter()
            .map(|&z| IntervalComplex::from_complex(z).unwrap())
            .collect();

        iv.process_in_place(&mut boxes, Direction::Forward, Normalization::Ortho)
            .unwrap();
        iv.process_in_place(&mut boxes, Direction::Inverse, Normalization::Ortho)
            .unwrap();
        for (b, &p) in boxes.iter().zip(pts.iter()) {
            assert!(b.contains_complex(p));
        }
    }

    let eng = SpectralEngine::with_policy(AutoPolicy::ForceCpu);
    let auto_fft = AutoFftPlan::<f64>::new(64, &eng).unwrap();
    let mut a_ws = AutoWorkspace::new();
    let orig_a: Vec<Complex64> = (0..64)
        .map(|i| Complex64::new(((i as f64) * 0.23).sin(), ((i as f64) * 0.11).cos()))
        .collect();
    let e_in: f64 = orig_a.iter().map(|z| z.norm_sqr()).sum();
    let mut work_a = orig_a.clone();

    auto_fft
        .process_batch_with(
            &mut work_a,
            Direction::Forward,
            Normalization::Ortho,
            &mut a_ws,
        )
        .unwrap();
    let e_out: f64 = work_a.iter().map(|z| z.norm_sqr()).sum();
    assert!((e_out - e_in).abs() / e_in < 1e-12);

    auto_fft
        .process_batch_with(
            &mut work_a,
            Direction::Inverse,
            Normalization::Ortho,
            &mut a_ws,
        )
        .unwrap();
    for (a, b) in work_a.iter().zip(orig_a.iter()) {
        assert!((*a - *b).norm() < 1e-12);
    }

    // 3. par_frf and par_apft_*_batch parity against serial oracles.
    #[cfg(all(feature = "parallel", feature = "spectral"))]
    {
        let fs = 8192.0_f64;
        let x: Vec<f64> = (0..16_384)
            .map(|i| {
                let t = (i as f64) / fs;
                (core::f64::consts::TAU * 256.0 * t).sin()
                    + 0.4 * (core::f64::consts::TAU * 900.0 * t).cos()
                    + 0.05 * ((i as f64) * 0.37).sin()
            })
            .collect();
        let y: Vec<f64> = (0..16_384)
            .map(|i| 0.8 * x[i] + 0.2 * x[i.saturating_sub(1)])
            .collect();

        let frf_plan = FrfPlan::<f64>::new(FrfOptions::new(256)).unwrap();
        let serial_frf = frf_plan.estimate(&x, &y, fs).unwrap();
        let parallel_frf = par_frf(
            WorkScheduler::global(),
            &frf_plan,
            &x,
            &y,
            fs,
            DispatchOptions::default(),
        )
        .unwrap();

        assert_eq!(parallel_frf.segments, serial_frf.segments);
        for (a, b) in parallel_frf.h1.iter().zip(serial_frf.h1.iter()) {
            assert!((*a - *b).norm() < 1e-11);
        }
        for (&a, &b) in parallel_frf
            .coherence
            .iter()
            .zip(serial_frf.coherence.iter())
        {
            assert!((a - b).abs() < 1e-11);
        }

        let apft = ApftPlan::new(ApftConfig::new(
            vec![1.0e9, 1.137e9, 1.1493e9],
            vec![3, 2, 2],
            ApftTruncation::Diamond,
        ))
        .unwrap();
        let batch = 32usize;
        let mut specs = vec![Complex64::ZERO; batch * apft.num_tones()];
        for b in 0..batch {
            specs[b * apft.num_tones()] = Complex64::new(0.2 + 0.01 * (b as f64), 0.0);
            for m in 1..apft.num_tones() {
                specs[b * apft.num_tones() + m] = Complex64::new(
                    ((b * 11 + m) as f64 * 0.17).sin(),
                    ((b * 7 + m) as f64 * 0.29).cos(),
                );
            }
        }

        let mut ser_time = vec![0.0_f64; batch * apft.num_samples()];
        let mut par_time = vec![0.0_f64; batch * apft.num_samples()];
        let mut ser_back = vec![Complex64::ZERO; batch * apft.num_tones()];
        let mut par_back = vec![Complex64::ZERO; batch * apft.num_tones()];

        apft.freq_to_time_batch_with(&specs, &mut ser_time, &mut ws)
            .unwrap();
        par_apft_freq_to_time_batch(
            WorkScheduler::global(),
            &apft,
            &specs,
            &mut par_time,
            DispatchOptions::default(),
        )
        .unwrap();
        for (&a, &b) in par_time.iter().zip(ser_time.iter()) {
            assert!((a - b).abs() < 1e-12);
        }

        apft.time_to_freq_batch_with(&ser_time, &mut ser_back, &mut ws)
            .unwrap();
        par_apft_time_to_freq_batch(
            WorkScheduler::global(),
            &apft,
            &par_time,
            &mut par_back,
            DispatchOptions::default(),
        )
        .unwrap();
        for (a, b) in par_back.iter().zip(ser_back.iter()) {
            assert!((*a - *b).norm() < 1e-12);
        }
    }
}
