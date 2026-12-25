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
}
