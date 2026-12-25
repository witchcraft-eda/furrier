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
    }
}
