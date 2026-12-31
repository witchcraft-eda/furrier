//! FR16 verification tests for the unified backend-neutral GPU/CPU spectral facade
//! (`furrier::auto`): `SpectralEngine`, `AutoFftPlan`, `AutoRfftPlan`, `AutoNufftPlan1D`,
//! `AutoTorusPlan`, `AutoApftPlan`, `AutoWelchPlan`, and zero-copy `AutoDeviceBuffer` interop.

#![cfg(feature = "std")]

use core::f64::consts::TAU;

use furrier::prelude::*;

fn rel_l2_c64(a: &[Complex64], b: &[Complex64]) -> f64 {
    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;
    for (x, y) in a.iter().zip(b.iter()) {
        err2 += (*x - *y).norm_sqr();
        ref2 += y.norm_sqr();
    }
    (err2 / ref2.max(1e-30)).sqrt()
}

#[test]
fn auto_engine_crossover_selection_and_fft_rfft_nufft_cross_backend_parity() {
    let avail = SpectralEngine::available_backends();
    assert!(avail.contains(&AutoBackend::Cpu));

    let auto_eng = SpectralEngine::new()
        .with_parallel_min_elements(1024)
        .with_gpu_min_elements(16_384);

    // Small workload routes to CPU.
    assert_eq!(auto_eng.select_backend(128).unwrap(), AutoBackend::Cpu);

    // By default, f64 preserves full IEEE-754 accuracy and does not silently route to ~48-bit
    // Metal double-single unless opted in via `with_allow_emulated_f64(true)`.
    let f64_backend = auto_eng.select_backend_for::<f64>(1_000_000).unwrap();
    assert_ne!(f64_backend, AutoBackend::Metal);

    if SpectralEngine::metal_available() {
        let opt_in = auto_eng.clone().with_allow_emulated_f64(true);
        assert_eq!(
            opt_in.select_backend_for::<f64>(1_000_000).unwrap(),
            AutoBackend::Metal
        );
    }

    // Error::source() preserves wrapped inner errors.
    let err: AutoError = FftError::ZeroLength.into();
    assert!(std::error::Error::source(&err).is_some());

    // Collect every policy that is live on this host so identical code runs across all of them!
    #[allow(unused_mut)]
    let mut policies = vec![AutoPolicy::ForceCpu];
    #[cfg(feature = "parallel")]
    policies.push(AutoPolicy::ForceParallel);
    if SpectralEngine::metal_available() {
        policies.push(AutoPolicy::ForceMetal);
    }
    if SpectralEngine::hip_available() {
        policies.push(AutoPolicy::ForceHip);
    }

    // 1. AutoFftPlan<f64> batched parity across every available backend.
    let n = 256usize;
    let batch = 8usize;
    let orig: Vec<Complex64> = (0..n * batch)
        .map(|i| Complex64::new(((i as f64) * 0.17).sin(), ((i as f64) * 0.31).cos()))
        .collect();

    let cpu_fft = AutoFftPlan::<f64>::with_batch_hint(
        n,
        batch,
        &SpectralEngine::with_policy(AutoPolicy::ForceCpu),
    )
    .unwrap();
    let mut ref_fft = orig.clone();
    cpu_fft.forward_batch(&mut ref_fft).unwrap();

    for &pol in &policies {
        let eng = SpectralEngine::with_policy(pol);
        let plan = AutoFftPlan::<f64>::with_batch_hint(n, batch, &eng).unwrap();
        let mut buf = orig.clone();

        plan.forward_batch(&mut buf).unwrap();
        assert!(
            rel_l2_c64(&buf, &ref_fft) < 1e-10,
            "AutoFftPlan {pol:?} forward mismatch"
        );

        plan.inverse_normalized_batch(&mut buf).unwrap();
        assert!(
            rel_l2_c64(&buf, &orig) < 1e-10,
            "AutoFftPlan {pol:?} round-trip mismatch"
        );
    }

    // 2. AutoRfftPlan<f64> batched parity across every available backend.
    let real_in: Vec<f64> = (0..n * batch)
        .map(|i| ((i as f64) * 0.23).cos() + 0.5 * ((i as f64) * 0.07).sin())
        .collect();
    let cpu_rfft = AutoRfftPlan::<f64>::with_batch_hint(
        n,
        batch,
        &SpectralEngine::with_policy(AutoPolicy::ForceCpu),
    )
    .unwrap();
    let mut ref_spec = vec![Complex64::ZERO; batch * cpu_rfft.spectrum_len()];
    cpu_rfft.forward_batch(&real_in, &mut ref_spec).unwrap();

    for &pol in &policies {
        let eng = SpectralEngine::with_policy(pol);
        let plan = AutoRfftPlan::<f64>::with_batch_hint(n, batch, &eng).unwrap();
        let mut spec = vec![Complex64::ZERO; batch * plan.spectrum_len()];
        let mut back = vec![0.0_f64; real_in.len()];

        plan.forward_batch(&real_in, &mut spec).unwrap();
        assert!(rel_l2_c64(&spec, &ref_spec) < 1e-10);

        plan.inverse_normalized_batch(&spec, &mut back).unwrap();
        for (&a, &b) in back.iter().zip(real_in.iter()) {
            assert!(
                (a - b).abs() < 1e-10,
                "AutoRfftPlan {pol:?} round-trip mismatch"
            );
        }
    }

    // 3. AutoNufftPlan1D<f64> Types 1 & 2 parity across every available backend.
    let modes = 64usize;
    let x: Vec<f64> = (0..120)
        .map(|i| -core::f64::consts::PI + TAU * ((i as f64) + 0.37) / 120.0)
        .collect();
    let strengths: Vec<Complex64> = (0..120)
        .map(|i| Complex64::new(((i as f64) * 0.13).sin(), ((i as f64) * 0.29).cos()))
        .collect();

    let cpu_nu = AutoNufftPlan1D::<f64>::new(
        modes,
        NufftOptions::new(1e-10),
        &SpectralEngine::with_policy(AutoPolicy::ForceCpu),
    )
    .unwrap();
    let ref_t1 = cpu_nu.type1(&x, &strengths, Direction::Forward).unwrap();
    let ref_t2 = cpu_nu.type2(&x, &ref_t1, Direction::Inverse).unwrap();

    for &pol in &policies {
        let eng = SpectralEngine::with_policy(pol);
        let plan = AutoNufftPlan1D::<f64>::new(modes, NufftOptions::new(1e-10), &eng).unwrap();
        let got_t1 = plan.type1(&x, &strengths, Direction::Forward).unwrap();
        let got_t2 = plan.type2(&x, &got_t1, Direction::Inverse).unwrap();

        assert!(
            rel_l2_c64(&got_t1, &ref_t1) < 1e-8,
            "AutoNufftPlan1D {pol:?} type1 mismatch"
        );
        assert!(
            rel_l2_c64(&got_t2, &ref_t2) < 1e-8,
            "AutoNufftPlan1D {pol:?} type2 mismatch"
        );
    }
}

#[cfg(feature = "spectral")]
#[test]
fn auto_torus_apft_welch_and_zero_copy_device_buffers() {
    #[allow(unused_mut)]
    let mut policies = vec![AutoPolicy::ForceCpu];
    #[cfg(feature = "parallel")]
    policies.push(AutoPolicy::ForceParallel);
    if SpectralEngine::metal_available() {
        policies.push(AutoPolicy::ForceMetal);
    }
    if SpectralEngine::hip_available() {
        policies.push(AutoPolicy::ForceHip);
    }

    // 1. AutoTorusPlan<f64> 2-tone HB torus parity.
    let cfg_t = TorusConfigNd::new(vec![1.0e9, 1.13e9], vec![4, 3], TorusTruncation::Box);
    let cpu_t = AutoTorusPlan::<f64>::new(
        cfg_t.clone(),
        &SpectralEngine::with_policy(AutoPolicy::ForceCpu),
    )
    .unwrap();
    let spec_t: Vec<Complex64> = (0..cpu_t.num_tones())
        .map(|i| {
            if i == 0 {
                Complex64::new(0.4, 0.0)
            } else {
                Complex64::new(((i as f64) * 0.21).sin(), ((i as f64) * 0.33).cos())
            }
        })
        .collect();
    let ref_wave = cpu_t.ifft_real(&spec_t).unwrap();

    for &pol in &policies {
        let eng = SpectralEngine::with_policy(pol);
        let plan = AutoTorusPlan::<f64>::new(cfg_t.clone(), &eng).unwrap();
        let wave = plan.ifft_real(&spec_t).unwrap();
        let back = plan.fft_real(&wave).unwrap();

        for (&a, &b) in wave.iter().zip(ref_wave.iter()) {
            assert!((a - b).abs() < 1e-9, "AutoTorusPlan {pol:?} wave mismatch");
        }
        assert!(rel_l2_c64(&back, &spec_t) < 1e-9);
    }

    // CPU AutoTorusPlan must reject truncated/mismatched batch slices rather than silently dropping.
    let mut bad_wave = vec![0.0_f64; cpu_t.num_samples() + 1];
    assert!(cpu_t.ifft_real_batch(&spec_t, &mut bad_wave).is_err());
    let mut bad_spec = vec![Complex64::ZERO; cpu_t.num_tones() + 1];
    assert!(cpu_t.fft_real_batch(&ref_wave, &mut bad_spec).is_err());

    // 2. AutoApftPlan 3-tone diamond APFT parity.
    let cfg_a = ApftConfig::new(
        vec![1.0e9, 1.137e9, 1.1493e9],
        vec![3, 2, 2],
        ApftTruncation::Diamond,
    );
    let cpu_a = AutoApftPlan::new(
        cfg_a.clone(),
        &SpectralEngine::with_policy(AutoPolicy::ForceCpu),
    )
    .unwrap();
    let spec_a: Vec<Complex64> = (0..cpu_a.num_tones())
        .map(|i| {
            if i == 0 {
                Complex64::new(0.25, 0.0)
            } else {
                Complex64::new(((i as f64) * 0.19).cos(), ((i as f64) * 0.27).sin())
            }
        })
        .collect();
    let ref_a_wave = cpu_a.freq_to_time(&spec_a).unwrap();

    for &pol in &policies {
        let eng = SpectralEngine::with_policy(pol);
        if pol == AutoPolicy::ForceParallel {
            assert!(matches!(
                AutoApftPlan::new(cfg_a.clone(), &eng),
                Err(AutoError::UnsupportedBackend { .. })
            ));
            continue;
        }
        let plan = AutoApftPlan::new(cfg_a.clone(), &eng).unwrap();
        let wave = plan.freq_to_time(&spec_a).unwrap();
        let back = plan.time_to_freq(&wave).unwrap();

        for (&a, &b) in wave.iter().zip(ref_a_wave.iter()) {
            assert!((a - b).abs() < 1e-9, "AutoApftPlan {pol:?} wave mismatch");
        }
        assert!(rel_l2_c64(&back, &spec_a) < 1e-9);
    }

    // 3. AutoWelchPlan<f64> parity.
    let fs = 8192.0_f64;
    let sig: Vec<f64> = (0..8192)
        .map(|i| {
            (TAU * 256.0 * (i as f64) / fs).sin() + 0.3 * (TAU * 1024.0 * (i as f64) / fs).cos()
        })
        .collect();
    let w_opts = WelchOptions::new(512)
        .with_overlap(256)
        .with_window(Window::Hann);
    let cpu_w =
        AutoWelchPlan::<f64>::new(w_opts, &SpectralEngine::with_policy(AutoPolicy::ForceCpu))
            .unwrap();
    let ref_psd = cpu_w.welch(&sig, fs).unwrap();

    for &pol in &policies {
        let eng = SpectralEngine::with_policy(pol);
        let plan = AutoWelchPlan::<f64>::new(w_opts, &eng).unwrap();
        let got_psd = plan.welch(&sig, fs).unwrap();

        assert_eq!(got_psd.segments, ref_psd.segments);
        for (&a, &b) in got_psd.values.iter().zip(ref_psd.values.iter()) {
            assert!(
                (a - b).abs() / ref_psd.values[16] < 1e-9,
                "AutoWelchPlan {pol:?} PSD mismatch: {a} vs {b}"
            );
        }
    }

    // 4. Zero-copy resident GPU `AutoDeviceBuffer` chaining on Apple Metal (`AutoFftPlan` & `AutoApftPlan`).
    #[cfg(feature = "metal")]
    if SpectralEngine::metal_available() {
        let eng = SpectralEngine::with_policy(AutoPolicy::ForceMetal);
        let fft = AutoFftPlan::<f32>::new(128, &eng).unwrap();
        let mut dev = AutoDeviceBuffer::alloc_complex::<f32>(AutoBackend::Metal, 128).unwrap();

        {
            let mbuf = dev.as_metal_mut().unwrap();
            let dst = mbuf.as_mut_slice::<[f32; 2]>(128);
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = [
                    ((i as f64) * 0.2).sin() as f32,
                    ((i as f64) * 0.1).cos() as f32,
                ];
            }
        }
        let orig_bits: Vec<[f32; 2]> = dev.as_metal().unwrap().as_slice::<[f32; 2]>(128).to_vec();

        // Forward -> Inverse Normalized directly in UMA with ZERO host copies.
        fft.process_device(&mut dev, 1, Direction::Forward, Normalization::Unnormalized)
            .unwrap();
        fft.process_device(&mut dev, 1, Direction::Inverse, Normalization::Normalized)
            .unwrap();

        let back = dev.as_metal().unwrap().as_slice::<[f32; 2]>(128);
        for (a, b) in back.iter().zip(orig_bits.iter()) {
            assert!((a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4);
        }

        // Zero-copy UMA round-trip on AutoApftPlan (`freq_to_time_device -> time_to_freq_device`).
        let apft = AutoApftPlan::new(cfg_a, &eng).unwrap();
        let mut spec_in =
            AutoDeviceBuffer::alloc_complex::<f64>(AutoBackend::Metal, apft.num_tones()).unwrap();
        let mut wave_tmp =
            AutoDeviceBuffer::alloc_real::<f64>(AutoBackend::Metal, apft.num_samples()).unwrap();
        let mut spec_out =
            AutoDeviceBuffer::alloc_complex::<f64>(AutoBackend::Metal, apft.num_tones()).unwrap();

        {
            let dst = spec_in
                .as_metal_mut()
                .unwrap()
                .as_mut_slice::<[f32; 4]>(apft.num_tones());
            for (slot, z) in dst.iter_mut().zip(spec_a.iter()) {
                let r = furrier::metal::f64_to_ds(z.re);
                let im = furrier::metal::f64_to_ds(z.im);
                *slot = [r[0], r[1], im[0], im[1]];
            }
        }

        apft.freq_to_time_device(&spec_in, &mut wave_tmp, 1)
            .unwrap();
        apft.time_to_freq_device(&wave_tmp, &mut spec_out, 1)
            .unwrap();

        let got = spec_out
            .as_metal()
            .unwrap()
            .as_slice::<[f32; 4]>(apft.num_tones());
        for (raw, want) in got.iter().zip(spec_a.iter()) {
            let z = Complex64::new(
                furrier::metal::ds_to_f64([raw[0], raw[1]]),
                furrier::metal::ds_to_f64([raw[2], raw[3]]),
            );
            assert!((z - *want).norm() < 1e-10);
        }

        // Zero-copy UMA round-trip on AutoRfftPlan (`forward_device -> inverse_normalized_device`).
        let rfft = AutoRfftPlan::<f32>::new(256, &eng).unwrap();
        let mut r_work = AutoDeviceBuffer::alloc_real::<f32>(AutoBackend::Metal, 256).unwrap();
        let mut r_spec =
            AutoDeviceBuffer::alloc_complex::<f32>(AutoBackend::Metal, rfft.spectrum_len())
                .unwrap();
        let mut r_out = AutoDeviceBuffer::alloc_real::<f32>(AutoBackend::Metal, 256).unwrap();
        let orig_real: Vec<f32> = (0..256).map(|i| ((i as f64) * 0.17).sin() as f32).collect();
        r_work
            .as_metal_mut()
            .unwrap()
            .as_mut_slice::<f32>(256)
            .copy_from_slice(&orig_real);

        rfft.forward_device(&mut r_work, &mut r_spec, 1).unwrap();
        rfft.inverse_normalized_device(&r_spec, &mut r_out, 1)
            .unwrap();
        let got_real = r_out.as_metal().unwrap().as_slice::<f32>(256);
        for (&a, &b) in got_real.iter().zip(orig_real.iter()) {
            assert!((a - b).abs() < 1e-4);
        }

        // Zero-copy UMA round-trip on AutoTorusPlan (`ifft_real_device -> fft_real_device`).
        let torus = AutoTorusPlan::<f64>::new(cfg_t, &eng).unwrap();
        let mut t_spec_in =
            AutoDeviceBuffer::alloc_complex::<f64>(AutoBackend::Metal, torus.num_tones()).unwrap();
        let mut t_wave =
            AutoDeviceBuffer::alloc_real::<f64>(AutoBackend::Metal, torus.num_samples()).unwrap();
        let mut t_spec_out =
            AutoDeviceBuffer::alloc_complex::<f64>(AutoBackend::Metal, torus.num_tones()).unwrap();

        {
            let dst = t_spec_in
                .as_metal_mut()
                .unwrap()
                .as_mut_slice::<[f32; 4]>(torus.num_tones());
            for (slot, z) in dst.iter_mut().zip(spec_t.iter()) {
                let r = furrier::metal::f64_to_ds(z.re);
                let im = furrier::metal::f64_to_ds(z.im);
                *slot = [r[0], r[1], im[0], im[1]];
            }
        }

        torus.ifft_real_device(&t_spec_in, &mut t_wave, 1).unwrap();
        torus
            .fft_real_device(&mut t_wave, &mut t_spec_out, 1)
            .unwrap();

        let got_t = t_spec_out
            .as_metal()
            .unwrap()
            .as_slice::<[f32; 4]>(torus.num_tones());
        for (raw, want) in got_t.iter().zip(spec_t.iter()) {
            let z = Complex64::new(
                furrier::metal::ds_to_f64([raw[0], raw[1]]),
                furrier::metal::ds_to_f64([raw[2], raw[3]]),
            );
            assert!((z - *want).norm() < 1e-10);
        }

        // Zero-copy UMA chaining on AutoNufftPlan1D (`type1_device -> type2_device`).
        let nufft = AutoNufftPlan1D::<f32>::new(64, NufftOptions::new(1e-5), &eng).unwrap();
        let x_pts: Vec<f32> = (0..128)
            .map(|i| -std::f32::consts::PI + (TAU as f32) * ((i as f32) / 128.0))
            .collect();
        let c_host: Vec<Complex32> = (0..128)
            .map(|i| Complex32::new(((i as f32) * 0.2).cos(), ((i as f32) * 0.1).sin()))
            .collect();
        let ref_modes = nufft.type1(&x_pts, &c_host, Direction::Forward).unwrap();
        let ref_eval = nufft.type2(&x_pts, &ref_modes, Direction::Inverse).unwrap();

        let mut c_dev = AutoDeviceBuffer::alloc_complex::<f32>(AutoBackend::Metal, 128).unwrap();
        let mut m_dev = AutoDeviceBuffer::alloc_complex::<f32>(AutoBackend::Metal, 64).unwrap();
        let mut e_dev = AutoDeviceBuffer::alloc_complex::<f32>(AutoBackend::Metal, 128).unwrap();
        {
            let dst = c_dev.as_metal_mut().unwrap().as_mut_slice::<[f32; 2]>(128);
            for (slot, z) in dst.iter_mut().zip(c_host.iter()) {
                *slot = [z.re, z.im];
            }
        }

        nufft
            .type1_device(&x_pts, &c_dev, &mut m_dev, Direction::Forward)
            .unwrap();
        nufft
            .type2_device(&x_pts, &m_dev, &mut e_dev, Direction::Inverse)
            .unwrap();

        let got_e = e_dev.as_metal().unwrap().as_slice::<[f32; 2]>(128);
        for (raw, want) in got_e.iter().zip(ref_eval.iter()) {
            assert!((raw[0] - want.re).abs() < 1e-3 && (raw[1] - want.im).abs() < 1e-3);
        }

        // Zero-copy UMA execution on AutoWelchPlan (`psd_device`).
        let w_opts = WelchOptions::new(128).with_overlap(64);
        let w_plan = AutoWelchPlan::<f32>::new(w_opts, &eng).unwrap();
        let sig_w: Vec<f32> = (0..1024)
            .map(|i| (TAU as f32 * 8.0 * (i as f32) / 128.0).sin())
            .collect();
        let ref_psd = w_plan.welch(&sig_w, 4096.0).unwrap();

        let mut sig_dev = AutoDeviceBuffer::alloc_real::<f32>(AutoBackend::Metal, 1024).unwrap();
        let mut psd_dev =
            AutoDeviceBuffer::alloc_real::<f32>(AutoBackend::Metal, w_plan.bins()).unwrap();
        sig_dev
            .as_metal_mut()
            .unwrap()
            .as_mut_slice::<f32>(1024)
            .copy_from_slice(&sig_w);

        let segs = w_plan
            .psd_device(&sig_dev, &mut psd_dev, 1024, 1, 4096.0)
            .unwrap();
        assert_eq!(segs, ref_psd.segments);

        let got_psd = psd_dev.as_metal().unwrap().as_slice::<f32>(w_plan.bins());
        for (&a, &b) in got_psd.iter().zip(ref_psd.values.iter()) {
            assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0));
        }
    }
}

#[test]
fn auto_2d_3d_convolver_and_wisdom_gpu_calibration() {
    // 1. Calibrate GPU/parallel crossovers into FftWisdom, round-trip JSON, and restore engine.
    let mut wisdom = FftWisdom::new();
    let cal_eng = SpectralEngine::calibrate(&mut wisdom).unwrap();
    let hint = wisdom
        .gpu_crossover()
        .expect("calibrate should populate GpuCrossoverHint");
    assert_eq!(hint.gpu_backend, SpectralEngine::active_gpu_label());
    assert_eq!(cal_eng.gpu_min_elements(), hint.gpu_min_elements);
    assert_eq!(cal_eng.parallel_min_elements(), hint.parallel_min_elements);

    let json = wisdom.export_json();
    let restored_w = FftWisdom::import_json(&json).unwrap();
    assert_eq!(restored_w.gpu_crossover(), Some(hint));

    let from_w = SpectralEngine::from_wisdom(&restored_w);
    assert_eq!(from_w.gpu_min_elements(), cal_eng.gpu_min_elements());
    assert_eq!(
        from_w.parallel_min_elements(),
        cal_eng.parallel_min_elements()
    );

    #[allow(unused_mut)]
    let mut policies = vec![AutoPolicy::ForceCpu];
    #[cfg(feature = "parallel")]
    policies.push(AutoPolicy::ForceParallel);
    if SpectralEngine::metal_available() {
        policies.push(AutoPolicy::ForceMetal);
    }
    if SpectralEngine::hip_available() {
        policies.push(AutoPolicy::ForceHip);
    }

    // 2. AutoFftPlan2D<f64> cross-backend parity.
    let (rows, cols) = (16usize, 24usize);
    let data2: Vec<Complex64> = (0..rows * cols)
        .map(|i| Complex64::new(((i as f64) * 0.13).sin(), ((i as f64) * 0.21).cos()))
        .collect();
    let cpu2 = AutoFftPlan2D::<f64>::new(
        rows,
        cols,
        &SpectralEngine::with_policy(AutoPolicy::ForceCpu),
    )
    .unwrap();
    let mut ref2 = data2.clone();
    cpu2.forward_in_place(&mut ref2).unwrap();

    for &pol in &policies {
        let eng = SpectralEngine::with_policy(pol);
        let plan = AutoFftPlan2D::<f64>::new(rows, cols, &eng).unwrap();
        let mut buf = data2.clone();
        plan.forward_in_place(&mut buf).unwrap();
        assert!(rel_l2_c64(&buf, &ref2) < 1e-10);

        plan.inverse_normalized_in_place(&mut buf).unwrap();
        assert!(rel_l2_c64(&buf, &data2) < 1e-10);
    }

    // 3. AutoFftPlan3D<f64> cross-backend parity.
    let (d0, d1, d2) = (8usize, 8usize, 12usize);
    let data3: Vec<Complex64> = (0..d0 * d1 * d2)
        .map(|i| Complex64::new(((i as f64) * 0.19).cos(), ((i as f64) * 0.07).sin()))
        .collect();
    let cpu3 = AutoFftPlan3D::<f64>::new(
        d0,
        d1,
        d2,
        &SpectralEngine::with_policy(AutoPolicy::ForceCpu),
    )
    .unwrap();
    let mut ref3 = data3.clone();
    cpu3.forward_in_place(&mut ref3).unwrap();

    for &pol in &policies {
        let eng = SpectralEngine::with_policy(pol);
        let plan = AutoFftPlan3D::<f64>::new(d0, d1, d2, &eng).unwrap();
        let mut buf = data3.clone();
        plan.forward_in_place(&mut buf).unwrap();
        assert!(rel_l2_c64(&buf, &ref3) < 1e-10);

        plan.inverse_normalized_in_place(&mut buf).unwrap();
        assert!(rel_l2_c64(&buf, &data3) < 1e-10);
    }

    // 4. AutoRfftPlan2D<f64> cross-backend parity.
    let real2: Vec<f64> = (0..rows * cols)
        .map(|i| ((i as f64) * 0.23).sin() + 0.3 * ((i as f64) * 0.11).cos())
        .collect();
    let cpur2 = AutoRfftPlan2D::<f64>::new(
        rows,
        cols,
        &SpectralEngine::with_policy(AutoPolicy::ForceCpu),
    )
    .unwrap();
    let ref_r2 = cpur2.forward(&real2).unwrap();

    for &pol in &policies {
        let eng = SpectralEngine::with_policy(pol);
        let plan = AutoRfftPlan2D::<f64>::new(rows, cols, &eng).unwrap();
        let spec = plan.forward(&real2).unwrap();
        assert!(rel_l2_c64(&spec, &ref_r2) < 1e-10);

        let back = plan.inverse_normalized(&spec).unwrap();
        for (&a, &b) in back.iter().zip(real2.iter()) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    // 5. AutoConvolver<f64> cross-backend parity (`Full`, `Same`, `Valid`).
    #[cfg(feature = "spectral")]
    {
        let sig: Vec<f64> = (0..256).map(|i| ((i as f64) * 0.17).sin()).collect();
        let ker: Vec<f64> = (0..31).map(|i| ((i as f64) * 0.25).cos() * 0.05).collect();
        let cpuc = AutoConvolver::<f64>::new(
            sig.len(),
            &ker,
            &SpectralEngine::with_policy(AutoPolicy::ForceCpu),
        )
        .unwrap();

        for mode in [ConvolveMode::Full, ConvolveMode::Same, ConvolveMode::Valid] {
            let ref_c = cpuc.convolve(&sig, mode).unwrap();

            for &pol in &policies {
                let eng = SpectralEngine::with_policy(pol);
                if pol == AutoPolicy::ForceParallel {
                    assert!(matches!(
                        AutoConvolver::<f64>::new(sig.len(), &ker, &eng),
                        Err(AutoError::UnsupportedBackend { .. })
                    ));
                    continue;
                }
                let conv = AutoConvolver::<f64>::new(sig.len(), &ker, &eng).unwrap();
                let got = conv.convolve(&sig, mode).unwrap();
                assert_eq!(got.len(), ref_c.len());
                for (&a, &b) in got.iter().zip(ref_c.iter()) {
                    assert!((a - b).abs() < 1e-10);
                }
            }
        }
    }

    // 6. Zero-copy Metal UMA device-buffer execution for 2D/3D/RFFT2D/Convolver.
    #[cfg(feature = "metal")]
    if SpectralEngine::metal_available() {
        let eng = SpectralEngine::with_policy(AutoPolicy::ForceMetal);

        // 2D FFT device round-trip
        let p2 = AutoFftPlan2D::<f32>::new(16, 16, &eng).unwrap();
        let mut d2 = AutoDeviceBuffer::alloc_complex::<f32>(AutoBackend::Metal, 256).unwrap();
        let init2: Vec<[f32; 2]> = (0..256)
            .map(|i| {
                [
                    ((i as f64) * 0.1).sin() as f32,
                    ((i as f64) * 0.2).cos() as f32,
                ]
            })
            .collect();
        d2.as_metal_mut()
            .unwrap()
            .as_mut_slice::<[f32; 2]>(256)
            .copy_from_slice(&init2);
        p2.process_device(&mut d2, 1, Direction::Forward, Normalization::Unnormalized)
            .unwrap();
        p2.process_device(&mut d2, 1, Direction::Inverse, Normalization::Normalized)
            .unwrap();
        for (a, b) in d2
            .as_metal()
            .unwrap()
            .as_slice::<[f32; 2]>(256)
            .iter()
            .zip(init2.iter())
        {
            assert!((a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4);
        }

        // 3D FFT device round-trip
        let p3 = AutoFftPlan3D::<f32>::new(8, 8, 8, &eng).unwrap();
        let mut d3 = AutoDeviceBuffer::alloc_complex::<f32>(AutoBackend::Metal, 512).unwrap();
        let init3: Vec<[f32; 2]> = (0..512)
            .map(|i| {
                [
                    ((i as f64) * 0.11).cos() as f32,
                    ((i as f64) * 0.13).sin() as f32,
                ]
            })
            .collect();
        d3.as_metal_mut()
            .unwrap()
            .as_mut_slice::<[f32; 2]>(512)
            .copy_from_slice(&init3);
        p3.process_device(&mut d3, 1, Direction::Forward, Normalization::Unnormalized)
            .unwrap();
        p3.process_device(&mut d3, 1, Direction::Inverse, Normalization::Normalized)
            .unwrap();
        for (a, b) in d3
            .as_metal()
            .unwrap()
            .as_slice::<[f32; 2]>(512)
            .iter()
            .zip(init3.iter())
        {
            assert!((a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4);
        }

        // 2D RFFT device round-trip
        let pr2 = AutoRfftPlan2D::<f32>::new(16, 16, &eng).unwrap();
        let mut r2_in = AutoDeviceBuffer::alloc_real::<f32>(AutoBackend::Metal, 256).unwrap();
        let mut r2_spec =
            AutoDeviceBuffer::alloc_complex::<f32>(AutoBackend::Metal, pr2.spectrum_len()).unwrap();
        let mut r2_out = AutoDeviceBuffer::alloc_real::<f32>(AutoBackend::Metal, 256).unwrap();
        let init_r2: Vec<f32> = (0..256).map(|i| ((i as f64) * 0.15).sin() as f32).collect();
        r2_in
            .as_metal_mut()
            .unwrap()
            .as_mut_slice::<f32>(256)
            .copy_from_slice(&init_r2);
        pr2.forward_device(&mut r2_in, &mut r2_spec, 1).unwrap();
        pr2.inverse_normalized_device(&mut r2_spec, &mut r2_out, 1)
            .unwrap();
        for (&a, &b) in r2_out
            .as_metal()
            .unwrap()
            .as_slice::<f32>(256)
            .iter()
            .zip(init_r2.iter())
        {
            assert!((a - b).abs() < 1e-4);
        }

        // Convolver device round-trip vs host convolve
        #[cfg(feature = "spectral")]
        {
            let sig32: Vec<f32> = (0..128).map(|i| ((i as f64) * 0.2).sin() as f32).collect();
            let ker32: Vec<f32> = (0..17)
                .map(|i| ((i as f64) * 0.3).cos() as f32 * 0.1)
                .collect();
            let conv32 = AutoConvolver::<f32>::new(128, &ker32, &eng).unwrap();
            let ref_full = conv32.convolve(&sig32, ConvolveMode::Full).unwrap();
            let nfft = conv32.device_fft_len();
            let mut io = AutoDeviceBuffer::alloc_real::<f32>(AutoBackend::Metal, nfft).unwrap();
            {
                let sl = io.as_metal_mut().unwrap().as_mut_slice::<f32>(nfft);
                sl.fill(0.0);
                sl[..128].copy_from_slice(&sig32);
            }
            conv32.convolve_device(&mut io, 1).unwrap();
            let got_full = &io.as_metal().unwrap().as_slice::<f32>(nfft)[..conv32.full_len()];
            for (&a, &b) in got_full.iter().zip(ref_full.iter()) {
                assert!((a - b).abs() < 1e-4);
            }
        }
    }
}

#[test]
fn auto_workspace_typed_buffers_and_host_device_parity() {
    #[allow(unused_mut)]
    let mut backends = vec![(AutoPolicy::ForceCpu, AutoBackend::Cpu)];
    #[cfg(feature = "metal")]
    if SpectralEngine::metal_available() {
        backends.push((AutoPolicy::ForceMetal, AutoBackend::Metal));
    }

    let mut ws = AutoWorkspace::new();

    for &(policy, backend) in &backends {
        let eng = SpectralEngine::with_policy(policy);

        // 1. Typed `AutoDeviceBuffer` complex & real round-trips for both `f32` and `f64`.
        let c32_in: Vec<Complex32> = (0..64)
            .map(|i| Complex32::new((i as f32) * 0.125, -((i as f32) * 0.0625)))
            .collect();
        let mut c32_buf = AutoDeviceBuffer::alloc_complex::<f32>(backend, c32_in.len()).unwrap();

        c32_buf.upload_complex_with(&c32_in, &mut ws).unwrap();
        let mut c32_out = vec![Complex32::ZERO; c32_in.len()];
        c32_buf
            .download_complex_with(&mut c32_out, &mut ws)
            .unwrap();

        assert_eq!(c32_out, c32_in);

        let r64_in: Vec<f64> = (0..64).map(|i| ((i as f64) * 0.17).sin()).collect();
        let mut r64_buf = AutoDeviceBuffer::alloc_real::<f64>(backend, r64_in.len()).unwrap();

        r64_buf.upload_real(&r64_in).unwrap();
        let mut r64_out = vec![0.0_f64; r64_in.len()];
        r64_buf.download_real(&mut r64_out).unwrap();

        for (&a, &b) in r64_out.iter().zip(r64_in.iter()) {
            assert!((a - b).abs() < 1e-12, "typed real f64 round-trip mismatch");
        }

        // 2. AutoFftPlan `*_device_with` + `*_batch_with` round-trip.
        let fft = AutoFftPlan::<f64>::with_batch_hint(64, 2, &eng).unwrap();
        let fft_in: Vec<Complex64> = (0..128)
            .map(|i| Complex64::new(((i as f64) * 0.13).cos(), ((i as f64) * 0.19).sin()))
            .collect();
        let mut fft_dev = AutoDeviceBuffer::alloc_complex::<f64>(backend, 128).unwrap();
        fft_dev.upload_complex_with(&fft_in, &mut ws).unwrap();

        fft.process_device_with(
            &mut fft_dev,
            2,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut ws,
        )
        .unwrap();
        fft.process_device_with(
            &mut fft_dev,
            2,
            Direction::Inverse,
            Normalization::Normalized,
            &mut ws,
        )
        .unwrap();

        let mut fft_back = vec![Complex64::ZERO; 128];
        fft_dev
            .download_complex_with(&mut fft_back, &mut ws)
            .unwrap();
        assert!(rel_l2_c64(&fft_back, &fft_in) < 1e-10);

        // 3. AutoRfftPlan `*_device_with` round-trip.
        let rfft = AutoRfftPlan::<f64>::with_batch_hint(64, 2, &eng).unwrap();
        let r_in: Vec<f64> = (0..128).map(|i| ((i as f64) * 0.21).sin()).collect();
        let mut r_work = AutoDeviceBuffer::alloc_real::<f64>(backend, 128).unwrap();
        let mut r_spec =
            AutoDeviceBuffer::alloc_complex::<f64>(backend, 2 * rfft.spectrum_len()).unwrap();
        let mut r_out = AutoDeviceBuffer::alloc_real::<f64>(backend, 128).unwrap();
        r_work.upload_real_with(&r_in, &mut ws).unwrap();

        rfft.forward_device_with(&mut r_work, &mut r_spec, 2, &mut ws)
            .unwrap();
        rfft.inverse_normalized_device_with(&r_spec, &mut r_out, 2, &mut ws)
            .unwrap();

        let mut r_back = vec![0.0_f64; 128];
        r_out.download_real_with(&mut r_back, &mut ws).unwrap();
        for (&a, &b) in r_back.iter().zip(r_in.iter()) {
            assert!((a - b).abs() < 1e-10);
        }

        // 4. AutoNufftPlan1D `*_device_with` parity vs host `*_with`.
        let nufft = AutoNufftPlan1D::<f64>::new(32, NufftOptions::new(1e-9), &eng).unwrap();
        let x: Vec<f64> = (0..64)
            .map(|i| -core::f64::consts::PI + TAU * ((i as f64) + 0.25) / 64.0)
            .collect();
        let c: Vec<Complex64> = (0..64)
            .map(|i| Complex64::new(((i as f64) * 0.11).cos(), ((i as f64) * 0.23).sin()))
            .collect();
        let mut ref_m = vec![Complex64::ZERO; 32];
        nufft
            .type1_into_with(&x, &c, &mut ref_m, Direction::Forward, &mut ws)
            .unwrap();
        let mut ref_e = vec![Complex64::ZERO; 64];
        nufft
            .type2_into_with(&x, &ref_m, &mut ref_e, Direction::Inverse, &mut ws)
            .unwrap();

        let mut c_dev = AutoDeviceBuffer::alloc_complex::<f64>(backend, 64).unwrap();
        let mut m_dev = AutoDeviceBuffer::alloc_complex::<f64>(backend, 32).unwrap();
        let mut e_dev = AutoDeviceBuffer::alloc_complex::<f64>(backend, 64).unwrap();
        c_dev.upload_complex_with(&c, &mut ws).unwrap();

        nufft
            .type1_device_with(&x, &c_dev, &mut m_dev, Direction::Forward, &mut ws)
            .unwrap();
        nufft
            .type2_device_with(&x, &m_dev, &mut e_dev, Direction::Inverse, &mut ws)
            .unwrap();

        let mut got_m = vec![Complex64::ZERO; 32];
        let mut got_e = vec![Complex64::ZERO; 64];
        m_dev.download_complex_with(&mut got_m, &mut ws).unwrap();
        e_dev.download_complex_with(&mut got_e, &mut ws).unwrap();
        assert!(rel_l2_c64(&got_m, &ref_m) < 1e-8);
        assert!(rel_l2_c64(&got_e, &ref_e) < 1e-8);

        // 5. AutoFftPlan2D, AutoFftPlan3D, AutoRfftPlan2D `*_device_with` round-trips.
        let p2 = AutoFftPlan2D::<f64>::new(8, 12, &eng).unwrap();
        let d2_in: Vec<Complex64> = (0..96)
            .map(|i| Complex64::new(((i as f64) * 0.09).sin(), ((i as f64) * 0.17).cos()))
            .collect();
        let mut d2_dev = AutoDeviceBuffer::alloc_complex::<f64>(backend, 96).unwrap();
        d2_dev.upload_complex_with(&d2_in, &mut ws).unwrap();

        p2.process_device_with(
            &mut d2_dev,
            1,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut ws,
        )
        .unwrap();
        p2.process_device_with(
            &mut d2_dev,
            1,
            Direction::Inverse,
            Normalization::Normalized,
            &mut ws,
        )
        .unwrap();

        let mut d2_back = vec![Complex64::ZERO; 96];
        d2_dev.download_complex_with(&mut d2_back, &mut ws).unwrap();
        assert!(rel_l2_c64(&d2_back, &d2_in) < 1e-10);

        let p3 = AutoFftPlan3D::<f64>::new(4, 6, 8, &eng).unwrap();
        let d3_in: Vec<Complex64> = (0..192)
            .map(|i| Complex64::new(((i as f64) * 0.15).cos(), ((i as f64) * 0.07).sin()))
            .collect();
        let mut d3_dev = AutoDeviceBuffer::alloc_complex::<f64>(backend, 192).unwrap();
        d3_dev.upload_complex_with(&d3_in, &mut ws).unwrap();

        p3.process_device_with(
            &mut d3_dev,
            1,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut ws,
        )
        .unwrap();
        p3.process_device_with(
            &mut d3_dev,
            1,
            Direction::Inverse,
            Normalization::Normalized,
            &mut ws,
        )
        .unwrap();

        let mut d3_back = vec![Complex64::ZERO; 192];
        d3_dev.download_complex_with(&mut d3_back, &mut ws).unwrap();
        assert!(rel_l2_c64(&d3_back, &d3_in) < 1e-10);

        let pr2 = AutoRfftPlan2D::<f64>::new(8, 12, &eng).unwrap();
        let r2_in: Vec<f64> = (0..96).map(|i| ((i as f64) * 0.19).sin()).collect();
        let mut r2_work = AutoDeviceBuffer::alloc_real::<f64>(backend, 96).unwrap();
        let mut r2_spec =
            AutoDeviceBuffer::alloc_complex::<f64>(backend, pr2.spectrum_len()).unwrap();
        let mut r2_out = AutoDeviceBuffer::alloc_real::<f64>(backend, 96).unwrap();
        r2_work.upload_real_with(&r2_in, &mut ws).unwrap();

        pr2.forward_device_with(&mut r2_work, &mut r2_spec, 1, &mut ws)
            .unwrap();
        pr2.inverse_normalized_device_with(&mut r2_spec, &mut r2_out, 1, &mut ws)
            .unwrap();

        let mut r2_back = vec![0.0_f64; 96];
        r2_out.download_real_with(&mut r2_back, &mut ws).unwrap();
        for (&a, &b) in r2_back.iter().zip(r2_in.iter()) {
            assert!((a - b).abs() < 1e-10);
        }

        // 6. Spectral plans (`AutoTorusPlan`, `AutoApftPlan`, `AutoWelchPlan`, `AutoConvolver`).
        #[cfg(feature = "spectral")]
        {
            let cfg_t = TorusConfigNd::new(vec![1.0e9, 1.13e9], vec![3, 2], TorusTruncation::Box);
            let torus = AutoTorusPlan::<f64>::new(cfg_t, &eng).unwrap();
            let t_in: Vec<Complex64> = (0..torus.num_tones())
                .map(|i| {
                    if i == 0 {
                        Complex64::new(0.5, 0.0)
                    } else {
                        Complex64::new(((i as f64) * 0.21).sin(), ((i as f64) * 0.31).cos())
                    }
                })
                .collect();
            let mut t_spec =
                AutoDeviceBuffer::alloc_complex::<f64>(backend, torus.num_tones()).unwrap();
            let mut t_wave =
                AutoDeviceBuffer::alloc_real::<f64>(backend, torus.num_samples()).unwrap();
            let mut t_out =
                AutoDeviceBuffer::alloc_complex::<f64>(backend, torus.num_tones()).unwrap();
            t_spec.upload_complex_with(&t_in, &mut ws).unwrap();

            torus
                .ifft_real_device_with(&t_spec, &mut t_wave, 1, &mut ws)
                .unwrap();
            torus
                .fft_real_device_with(&mut t_wave, &mut t_out, 1, &mut ws)
                .unwrap();

            let mut t_back = vec![Complex64::ZERO; torus.num_tones()];
            t_out.download_complex_with(&mut t_back, &mut ws).unwrap();
            assert!(rel_l2_c64(&t_back, &t_in) < 1e-9);

            let cfg_a = ApftConfig::new(vec![1.0e9, 1.137e9], vec![3, 2], ApftTruncation::Diamond);
            let apft = AutoApftPlan::new(cfg_a, &eng).unwrap();
            let a_in: Vec<Complex64> = (0..apft.num_tones())
                .map(|i| {
                    if i == 0 {
                        Complex64::new(0.3, 0.0)
                    } else {
                        Complex64::new(((i as f64) * 0.17).cos(), ((i as f64) * 0.29).sin())
                    }
                })
                .collect();
            let mut a_spec =
                AutoDeviceBuffer::alloc_complex::<f64>(backend, apft.num_tones()).unwrap();
            let mut a_wave =
                AutoDeviceBuffer::alloc_real::<f64>(backend, apft.num_samples()).unwrap();
            let mut a_out =
                AutoDeviceBuffer::alloc_complex::<f64>(backend, apft.num_tones()).unwrap();
            a_spec.upload_complex_with(&a_in, &mut ws).unwrap();

            apft.freq_to_time_device_with(&a_spec, &mut a_wave, 1, &mut ws)
                .unwrap();
            apft.time_to_freq_device_with(&a_wave, &mut a_out, 1, &mut ws)
                .unwrap();

            let mut a_back = vec![Complex64::ZERO; apft.num_tones()];
            a_out.download_complex_with(&mut a_back, &mut ws).unwrap();
            assert!(rel_l2_c64(&a_back, &a_in) < 1e-9);

            let w_opts = WelchOptions::new(64).with_overlap(32);
            let welch = AutoWelchPlan::<f64>::new(w_opts, &eng).unwrap();
            let sig_w: Vec<f64> = (0..512)
                .map(|i| (TAU * 8.0 * (i as f64) / 64.0).sin())
                .collect();
            let ref_w = welch.welch_with(&sig_w, 4096.0, &mut ws).unwrap();
            let mut w_in = AutoDeviceBuffer::alloc_real::<f64>(backend, 512).unwrap();
            let mut w_out = AutoDeviceBuffer::alloc_real::<f64>(backend, welch.bins()).unwrap();
            w_in.upload_real_with(&sig_w, &mut ws).unwrap();

            let segs = welch
                .psd_device_with(&w_in, &mut w_out, 512, 1, 4096.0, &mut ws)
                .unwrap();
            let mut got_w = vec![0.0_f64; welch.bins()];
            w_out.download_real_with(&mut got_w, &mut ws).unwrap();

            assert_eq!(segs, ref_w.segments);
            for (&a, &b) in got_w.iter().zip(ref_w.values.iter()) {
                assert!((a - b).abs() <= 1e-9 * b.abs().max(1.0));
            }

            let sig_c: Vec<f64> = (0..128).map(|i| ((i as f64) * 0.2).sin()).collect();
            let ker_c: Vec<f64> = (0..17).map(|i| ((i as f64) * 0.3).cos() * 0.1).collect();
            let conv = AutoConvolver::<f64>::new(128, &ker_c, &eng).unwrap();
            let ref_full = conv
                .convolve_with(&sig_c, ConvolveMode::Full, &mut ws)
                .unwrap();
            let nfft = conv.device_fft_len();
            let mut padded = vec![0.0_f64; nfft];
            padded[..128].copy_from_slice(&sig_c);
            let mut c_io = AutoDeviceBuffer::alloc_real::<f64>(backend, nfft).unwrap();
            c_io.upload_real_with(&padded, &mut ws).unwrap();

            conv.convolve_device_with(&mut c_io, 1, &mut ws).unwrap();

            let mut got_padded = vec![0.0_f64; nfft];
            c_io.download_real_with(&mut got_padded, &mut ws).unwrap();
            for (&a, &b) in got_padded[..conv.full_len()].iter().zip(ref_full.iter()) {
                assert!((a - b).abs() < 1e-10);
            }
        }
    }
}

#[cfg(feature = "spectral")]
#[test]
fn auto_torus_and_apft_metadata_and_in_place_update_f1() {
    #[allow(unused_mut)]
    let mut policies = vec![AutoPolicy::ForceCpu];
    #[cfg(feature = "parallel")]
    policies.push(AutoPolicy::ForceParallel);
    if SpectralEngine::metal_available() {
        policies.push(AutoPolicy::ForceMetal);
    }
    if SpectralEngine::hip_available() {
        policies.push(AutoPolicy::ForceHip);
    }

    let cfg_t = TorusConfigNd::new(vec![1.0e9, 1.13e9], vec![3, 2], TorusTruncation::Box);
    let new_f1 = 1.075e9_f64;

    for &pol in &policies {
        let eng = SpectralEngine::with_policy(pol);
        let mut plan = AutoTorusPlan::<f64>::new(cfg_t.clone(), &eng).unwrap();

        assert_eq!(plan.num_dims(), 2);
        assert_eq!(plan.grid_shape().len(), 2);
        assert_eq!(plan.tones().len(), plan.num_tones());
        assert_eq!(plan.freqs_hz().len(), plan.num_tones());
        assert_eq!(plan.omegas().len(), plan.num_tones());
        assert_eq!(plan.tone_indices(0), plan.tones()[0]);

        // Reject invalid autonomous frequency updates without mutating cached frequencies.
        let before_freqs = plan.freqs_hz().to_vec();
        assert!(plan.update_f1(0.0).is_err());
        assert!(plan.update_f1(-1.0e9).is_err());
        assert!(plan.update_f1(f64::NAN).is_err());
        assert_eq!(plan.freqs_hz(), before_freqs.as_slice());

        // Valid in-place `update_f1` updates `freqs_hz` and `omegas` without rebuilding FFT plans.
        plan.update_f1(new_f1).unwrap();

        for (idx, tone) in plan.tones().iter().enumerate() {
            let expected_f = (tone[0] as f64) * new_f1 + (tone[1] as f64) * 1.13e9;
            assert!(
                (plan.freqs_hz()[idx] - expected_f).abs() < 1e-3,
                "AutoTorusPlan {pol:?} tone {idx} freq mismatch"
            );
            assert!(
                (plan.omegas()[idx] - TAU * expected_f).abs() < 1e-2,
                "AutoTorusPlan {pol:?} tone {idx} omega mismatch"
            );
        }

        // Round-trip transform still works identically after `update_f1`.
        let spec: Vec<Complex64> = (0..plan.num_tones())
            .map(|i| {
                if i == 0 {
                    Complex64::new(0.4, 0.0)
                } else {
                    Complex64::new(((i as f64) * 0.17).sin(), ((i as f64) * 0.29).cos())
                }
            })
            .collect();
        let wave = plan.ifft_real(&spec).unwrap();
        let back = plan.fft_real(&wave).unwrap();
        assert!(rel_l2_c64(&back, &spec) < 1e-9);
    }

    // Verify `AutoApftPlan` frequency/tone/aliasing accessors across available backends.
    let cfg_a = ApftConfig::new(vec![1.0e9, 1.137e9], vec![3, 2], ApftTruncation::Diamond);
    for &pol in &policies {
        if pol == AutoPolicy::ForceParallel {
            continue;
        }
        let eng = SpectralEngine::with_policy(pol);
        let plan = AutoApftPlan::new(cfg_a.clone(), &eng).unwrap();

        assert_eq!(plan.freqs_hz().len(), plan.num_tones());
        assert_eq!(plan.omegas().len(), plan.num_tones());
        assert_eq!(plan.tone_indices(0), &[0, 0]);

        for idx in 0..plan.num_tones() {
            let k = plan.tone_indices(idx);
            let expected_f = (k[0] as f64) * 1.0e9 + (k[1] as f64) * 1.137e9;
            assert!((plan.freqs_hz()[idx] - expected_f).abs() < 1e-3);
            assert!((plan.omegas()[idx] - TAU * expected_f).abs() < 1e-2);
        }

        let alias = plan.aliasing_report();
        assert!(alias.condition_number.is_finite() && alias.condition_number >= 1.0);
    }
}

#[test]
fn auto_bf16_and_convolver2d_match_across_cpu_and_metal() {
    use furrier::ComplexBf16;
    use furrier::auto::{AutoBf16FftPlan, AutoConvolver2D};
    use furrier::spectral::ConvolveMode;

    #[allow(unused_mut)]
    let mut policies = vec![AutoPolicy::ForceCpu];
    #[cfg(feature = "metal")]
    if furrier::metal::MetalContext::global().is_some() {
        policies.push(AutoPolicy::ForceMetal);
    }

    // 1. AutoBf16FftPlan across SRAM and general lengths at high dynamic range (1e±30).
    for &pol in &policies {
        let eng = SpectralEngine::with_policy(pol);
        let mut ws = AutoWorkspace::new();

        for &scale in &[1.0_f32, 1.0e30_f32, 1.0e-30_f32] {
            for &n in &[64usize, 120, 1024] {
                let plan = AutoBf16FftPlan::new(n, &eng).unwrap();
                let orig: Vec<ComplexBf16> = (0..n)
                    .map(|i| {
                        let t = (i as f32) * 0.19 + 0.1;
                        ComplexBf16::from_f32(scale * t.cos(), scale * (t * 0.7).sin())
                    })
                    .collect();

                let mut buf = orig.clone();
                plan.forward_with(&mut buf, &mut ws).unwrap();
                assert!(buf.iter().all(|z| z.is_finite()));

                plan.inverse_normalized_with(&mut buf, &mut ws).unwrap();
                assert!(buf.iter().all(|z| z.is_finite()));

                let mut err2 = 0.0_f64;
                let mut ref2 = 0.0_f64;
                for (&g, &o) in buf.iter().zip(orig.iter()) {
                    let gf = g.to_complex32();
                    let of = o.to_complex32();
                    let dr = f64::from(gf.re - of.re);
                    let di = f64::from(gf.im - of.im);
                    err2 += dr * dr + di * di;
                    ref2 +=
                        f64::from(of.re) * f64::from(of.re) + f64::from(of.im) * f64::from(of.im);
                }

                assert!(
                    (err2 / ref2).sqrt() < 3e-2,
                    "AutoBf16FftPlan {pol:?} n={n} scale={scale:e} rt mismatch"
                );
            }
        }
    }

    // 2. AutoConvolver2D CPU vs Metal parity across Full/Same/Valid modes.
    let (rows, cols) = (48usize, 56usize);
    let (kr, kc) = (5usize, 7usize);
    let img: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.13).sin() + 0.3 * ((i as f32) * 0.29).cos())
        .collect();
    let ker: Vec<f32> = (0..kr * kc)
        .map(|i| ((i as f32) * 0.31 - 0.4).cos() * 0.1)
        .collect();

    for mode in [ConvolveMode::Full, ConvolveMode::Same, ConvolveMode::Valid] {
        let cpu_eng = SpectralEngine::with_policy(AutoPolicy::ForceCpu);
        let cpu_conv =
            AutoConvolver2D::<f32>::new(rows, cols, &ker, kr, kc, mode, &cpu_eng).unwrap();
        let ref_out = cpu_conv.convolve(&img).unwrap();

        for &pol in &policies {
            let eng = SpectralEngine::with_policy(pol);
            let conv = AutoConvolver2D::<f32>::new(rows, cols, &ker, kr, kc, mode, &eng).unwrap();
            let got = conv.convolve(&img).unwrap();
            assert_eq!(got.len(), ref_out.len());

            let mut err2 = 0.0_f64;
            let mut ref2 = 0.0_f64;
            for (&g, &r) in got.iter().zip(ref_out.iter()) {
                let d = f64::from(g - r);
                err2 += d * d;
                ref2 += f64::from(r) * f64::from(r);
            }

            assert!(
                (err2 / ref2).sqrt() < 1e-5,
                "AutoConvolver2D {pol:?} {mode:?} mismatch"
            );
        }
    }
}

#[test]
fn auto_czt_and_channelizer_cross_backend_parity() {
    use furrier::CztPlan;
    use furrier::auto::AutoCztPlan;

    #[allow(unused_mut)]
    let mut policies = vec![AutoPolicy::ForceCpu];
    #[cfg(feature = "parallel")]
    policies.push(AutoPolicy::ForceParallel);
    if SpectralEngine::metal_available() {
        policies.push(AutoPolicy::ForceMetal);
    }
    if SpectralEngine::hip_available() {
        policies.push(AutoPolicy::ForceHip);
    }

    // 1. AutoCztPlan<f64> and <f32> across CPU, Parallel, and GPU (host + device buffers).
    let n = 128usize;
    let m = 48usize;
    let batch = 4usize;
    let in64: Vec<Complex64> = (0..batch * n)
        .map(|i| Complex64::new(((i as f64) * 0.13).sin(), ((i as f64) * 0.21).cos()))
        .collect();
    let real64: Vec<f64> = in64.iter().map(|z| z.re).collect();

    let cpu_czt = CztPlan::<f64>::zoom_fft_hz(n, m, 100.0, 220.0, 1000.0, true).unwrap();
    let mut ref_c = Vec::with_capacity(batch * m);
    let mut ref_r = Vec::with_capacity(batch * m);
    for b in 0..batch {
        ref_c.extend(cpu_czt.process(&in64[b * n..(b + 1) * n]).unwrap());
        ref_r.extend(cpu_czt.process_real(&real64[b * n..(b + 1) * n]).unwrap());
    }

    for &pol in &policies {
        let eng = SpectralEngine::with_policy(pol);
        let plan = AutoCztPlan::<f64>::zoom_fft_hz_with_batch_hint(
            n, m, 100.0, 220.0, 1000.0, true, batch, &eng,
        )
        .unwrap();
        let mut ws = AutoWorkspace::new();
        let mut got_c = vec![Complex64::ZERO; batch * m];
        let mut got_r = vec![Complex64::ZERO; batch * m];

        plan.process_batch_with(&in64, &mut got_c, &mut ws).unwrap();
        plan.process_real_batch_with(&real64, &mut got_r, &mut ws)
            .unwrap();

        assert!(
            rel_l2_c64(&got_c, &ref_c) < 1e-10,
            "AutoCztPlan {pol:?} complex mismatch"
        );
        assert!(
            rel_l2_c64(&got_r, &ref_r) < 1e-10,
            "AutoCztPlan {pol:?} real mismatch"
        );

        let mut dev_in = AutoDeviceBuffer::alloc_complex::<f64>(plan.backend(), batch * n).unwrap();
        let mut dev_out =
            AutoDeviceBuffer::alloc_complex::<f64>(plan.backend(), batch * m).unwrap();
        dev_in.upload_complex_with(&in64, &mut ws).unwrap();
        plan.process_device_with(&dev_in, &mut dev_out, batch, &mut ws)
            .unwrap();
        let mut dev_got = vec![Complex64::ZERO; batch * m];
        dev_out
            .download_complex_with(&mut dev_got, &mut ws)
            .unwrap();
        assert!(rel_l2_c64(&dev_got, &ref_c) < 1e-10);
    }

    // 2. AutoChannelizer<f64> & <f32> vs CPU PolyphaseChannelizer & PolyphaseSynthesizer.
    #[cfg(feature = "spectral")]
    {
        use furrier::auto::AutoChannelizer;
        use furrier::spectral::{ChannelizerConfig, PolyphaseChannelizer, PolyphaseSynthesizer};

        let cfg = ChannelizerConfig::new(8)
            .with_taps_per_channel(12)
            .with_stopband_attenuation_db(95.0);
        let num_frames = 32usize;
        let total = num_frames * cfg.num_channels;
        let wb64: Vec<Complex64> = (0..total)
            .map(|i| {
                let ph = TAU * 2.0 * (i as f64) / (cfg.num_channels as f64);
                Complex64::new(
                    ph.cos() + 0.3 * ((i as f64) * 0.17).sin(),
                    ph.sin() - 0.2 * ((i as f64) * 0.11).cos(),
                )
            })
            .collect();

        let mut cpu_ch = PolyphaseChannelizer::<f64>::new(cfg).unwrap();
        let mut cpu_sy = PolyphaseSynthesizer::<f64>::new(cfg).unwrap();
        let mut ref_ddc = vec![Complex64::ZERO; total];
        let mut ref_duc = vec![Complex64::ZERO; total];
        let mut cpu_ws = furrier::FftWorkspace::new();
        for f in 0..num_frames {
            let s = f * cfg.num_channels;
            let e = s + cfg.num_channels;
            cpu_ch
                .process_frame_with(&wb64[s..e], &mut ref_ddc[s..e], &mut cpu_ws)
                .unwrap();
            cpu_sy
                .process_frame_with(&ref_ddc[s..e], &mut ref_duc[s..e], &mut cpu_ws)
                .unwrap();
        }

        for &pol in &policies {
            let eng = SpectralEngine::with_policy(pol);
            if pol == AutoPolicy::ForceParallel {
                assert!(matches!(
                    AutoChannelizer::<f64>::new(cfg, &eng),
                    Err(AutoError::UnsupportedBackend { .. })
                ));
                continue;
            }

            let chan = AutoChannelizer::<f64>::with_frames_hint(cfg, num_frames, &eng).unwrap();
            let got_ddc = chan.analyze(&wb64).unwrap();
            let got_duc = chan.synthesize(&ref_ddc).unwrap();
            assert!(
                rel_l2_c64(&got_ddc, &ref_ddc) < 1e-10,
                "AutoChannelizer {pol:?} DDC parity vs PolyphaseChannelizer"
            );
            assert!(
                rel_l2_c64(&got_duc, &ref_duc) < 1e-10,
                "AutoChannelizer {pol:?} DUC parity vs PolyphaseSynthesizer"
            );

            // Channel-major device buffer round-trip check
            let mut ws = AutoWorkspace::new();
            let mut d_in = AutoDeviceBuffer::alloc_complex::<f64>(chan.backend(), total).unwrap();
            let mut d_out = AutoDeviceBuffer::alloc_complex::<f64>(chan.backend(), total).unwrap();
            d_in.upload_complex_with(&wb64, &mut ws).unwrap();
            chan.analyze_device_with(&d_in, &mut d_out, num_frames, true, &mut ws)
                .unwrap();
            let mut cm = vec![Complex64::ZERO; total];
            d_out.download_complex_with(&mut cm, &mut ws).unwrap();
            for f in 0..num_frames {
                for ch in 0..cfg.num_channels {
                    assert!(
                        (cm[ch * num_frames + f] - ref_ddc[f * cfg.num_channels + ch]).norm()
                            < 1e-10
                    );
                }
            }
        }
    }
}

#[test]
fn auto_convolver3d_and_fp16_1d_2d_3d_match_across_cpu_and_gpu_with_env_fallback() {
    use furrier::auto::{
        AutoConvolver3D, AutoFftPlan2dF16, AutoFftPlan3dF16, AutoFftPlanF16, AutoRfftPlanF16,
    };
    use furrier::spectral::ConvolveMode;

    // `PreferGpu` selects live Metal when enabled, and falls back cleanly to CPU under
    // `CAULDRUN_DISABLE_METAL=1`!
    let cpu_eng = SpectralEngine::with_policy(AutoPolicy::ForceCpu);
    let gpu_or_cpu = SpectralEngine::with_policy(AutoPolicy::PreferGpu);

    let metal_live = SpectralEngine::metal_available();
    let expected_gpu_backend = if metal_live {
        AutoBackend::Metal
    } else if SpectralEngine::hip_available() {
        AutoBackend::Hip
    } else {
        AutoBackend::Cpu
    };

    // 1. AutoConvolver3D<f32> across Full / Same / Valid modes.
    let in_shape = (14usize, 16usize, 18usize);
    let k_shape = (3usize, 5usize, 3usize);
    let vol: Vec<f32> = (0..in_shape.0 * in_shape.1 * in_shape.2)
        .map(|i| ((i as f32) * 0.11).sin() + 0.35 * ((i as f32) * 0.23).cos())
        .collect();
    let ker: Vec<f32> = (0..k_shape.0 * k_shape.1 * k_shape.2)
        .map(|i| ((i as f32) * 0.29 - 0.3).cos() * 0.08)
        .collect();

    for mode in [ConvolveMode::Full, ConvolveMode::Same, ConvolveMode::Valid] {
        let cpu_conv =
            AutoConvolver3D::<f32>::new(in_shape, &ker, k_shape, mode, &cpu_eng).unwrap();
        let auto_conv =
            AutoConvolver3D::<f32>::new(in_shape, &ker, k_shape, mode, &gpu_or_cpu).unwrap();

        assert_eq!(cpu_conv.backend(), AutoBackend::Cpu);
        assert_eq!(auto_conv.backend(), expected_gpu_backend);
        assert_eq!(cpu_conv.output_shape(), auto_conv.output_shape());

        let ref_out = cpu_conv.convolve(&vol).unwrap();
        let got_out = auto_conv.convolve(&vol).unwrap();
        assert_eq!(got_out.len(), ref_out.len());

        let mut err2 = 0.0_f64;
        let mut ref2 = 0.0_f64;
        for (&g, &w) in got_out.iter().zip(ref_out.iter()) {
            let d = f64::from(g - w);
            err2 += d * d;
            ref2 += f64::from(w) * f64::from(w);
        }

        assert!(
            (err2 / ref2.max(1e-30)).sqrt() < 1e-4,
            "AutoConvolver3D<f32> {mode:?} mismatch"
        );
    }

    // 2. AutoFftPlanF16 (1D), AutoRfftPlanF16 (1D real), AutoFftPlan2dF16, AutoFftPlan3dF16.
    let mut ws = AutoWorkspace::new();

    // 1D complex FP16 (power-of-two -> GPU if available; non-power-of-two -> clean CPU fallback).
    let fft1d_pow2 = AutoFftPlanF16::new(256, &gpu_or_cpu).unwrap();
    assert_eq!(fft1d_pow2.backend(), expected_gpu_backend);
    let fft1d_non_pow2 = AutoFftPlanF16::new(100, &gpu_or_cpu).unwrap();
    assert_eq!(fft1d_non_pow2.backend(), AutoBackend::Cpu);

    let orig_1d: Vec<Complex32> = (0..256)
        .map(|i| {
            Complex32::new(
                0.02 * ((i as f32) * 0.17).cos(),
                0.02 * ((i as f32) * 0.31).sin(),
            )
        })
        .collect();
    let mut buf_1d = orig_1d.clone();
    fft1d_pow2.forward_f32_with(&mut buf_1d, &mut ws).unwrap();
    fft1d_pow2
        .inverse_normalized_f32_with(&mut buf_1d, &mut ws)
        .unwrap();

    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;
    for (&g, &w) in buf_1d.iter().zip(orig_1d.iter()) {
        let dr = f64::from(g.re - w.re);
        let di = f64::from(g.im - w.im);
        err2 += dr * dr + di * di;
        ref2 += f64::from(w.re) * f64::from(w.re) + f64::from(w.im) * f64::from(w.im);
    }
    assert!((err2 / ref2.max(1e-30)).sqrt() < 8e-3);

    // 1D real FP16 RFFT/IRFFT round-trip.
    let rfft1d = AutoRfftPlanF16::new(256, &gpu_or_cpu).unwrap();
    assert_eq!(rfft1d.backend(), expected_gpu_backend);
    let real_in: Vec<f32> = (0..256).map(|i| 0.02 * ((i as f32) * 0.21).sin()).collect();
    let spec = rfft1d.forward_f32(&real_in).unwrap();
    let back = rfft1d.inverse_normalized_f32(&spec).unwrap();
    assert_eq!(spec.len(), 129);
    assert_eq!(back.len(), 256);

    let mut r_err2 = 0.0_f64;
    let mut r_ref2 = 0.0_f64;
    for (&g, &w) in back.iter().zip(real_in.iter()) {
        let d = f64::from(g - w);
        r_err2 += d * d;
        r_ref2 += f64::from(w) * f64::from(w);
    }
    assert!((r_err2 / r_ref2.max(1e-30)).sqrt() < 8e-3);

    // 2D complex FP16 round-trip.
    let fft2d = AutoFftPlan2dF16::new(16, 32, &gpu_or_cpu).unwrap();
    assert_eq!(fft2d.backend(), expected_gpu_backend);
    let orig_2d: Vec<Complex32> = (0..16 * 32)
        .map(|i| {
            Complex32::new(
                0.01 * ((i as f32) * 0.13).cos(),
                0.01 * ((i as f32) * 0.19).sin(),
            )
        })
        .collect();
    let mut buf_2d = orig_2d.clone();
    fft2d.forward_f32_with(&mut buf_2d, &mut ws).unwrap();
    fft2d
        .inverse_normalized_f32_with(&mut buf_2d, &mut ws)
        .unwrap();

    let mut e2 = 0.0_f64;
    let mut r2 = 0.0_f64;
    for (&g, &w) in buf_2d.iter().zip(orig_2d.iter()) {
        let dr = f64::from(g.re - w.re);
        let di = f64::from(g.im - w.im);
        e2 += dr * dr + di * di;
        r2 += f64::from(w.re) * f64::from(w.re) + f64::from(w.im) * f64::from(w.im);
    }
    assert!((e2 / r2.max(1e-30)).sqrt() < 1e-2);

    // 3D complex FP16 round-trip.
    let fft3d = AutoFftPlan3dF16::new(8, 16, 16, &gpu_or_cpu).unwrap();
    assert_eq!(fft3d.backend(), expected_gpu_backend);
    let orig_3d: Vec<Complex32> = (0..8 * 16 * 16)
        .map(|i| {
            Complex32::new(
                0.005 * ((i as f32) * 0.09).cos(),
                0.005 * ((i as f32) * 0.17).sin(),
            )
        })
        .collect();
    let mut buf_3d = orig_3d.clone();
    fft3d.forward_f32_with(&mut buf_3d, &mut ws).unwrap();
    fft3d
        .inverse_normalized_f32_with(&mut buf_3d, &mut ws)
        .unwrap();

    let mut e3 = 0.0_f64;
    let mut r3 = 0.0_f64;
    for (&g, &w) in buf_3d.iter().zip(orig_3d.iter()) {
        let dr = f64::from(g.re - w.re);
        let di = f64::from(g.im - w.im);
        e3 += dr * dr + di * di;
        r3 += f64::from(w.re) * f64::from(w.re) + f64::from(w.im) * f64::from(w.im);
    }
    assert!((e3 / r3.max(1e-30)).sqrt() < 2e-2);
}

#[test]
fn spectral_engine_derives_thresholds_from_hardware_wisdom_and_records_gpu_ns() {
    use cauldrun_scheduler::{
        HARDWARE_WISDOM_SCHEMA_VERSION, HardwareWisdom, HostFingerprint, WisdomStr,
    };

    let uma_hw = HardwareWisdom {
        fingerprint: HostFingerprint {
            schema_version: HARDWARE_WISDOM_SCHEMA_VERSION,
            arch: WisdomStr::from_str_truncating("aarch64"),
            cpu_cores: 16,
            fast_cores: 12,
            l1d_bytes: 131_072,
            l2_bytes: 33_554_432,
            l3_slc_bytes: 67_108_864,
            has_sme2: true,
            has_avx512: false,
            gpu_name: WisdomStr::from_str_truncating("Apple M6 Max"),
            gpu_is_uma: true,
        },
        stream_triad_gbps: 420.0,
        l2_bandwidth_gbps: 1_200.0,
        slc_bandwidth_gbps: 650.0,
        l2_knee_bytes: 33_554_432,
        slc_knee_bytes: 67_108_864,
        scalar_gflops: 48.0,
        simd_peak_gflops: 260.0,
        matrix_peak_gflops: 1_200.0,
        dispatch_overhead_ns: 700,
        calibration_elapsed_ms: 85,
        par_min_grain_ns: 2_800,
        det_reduce_leaf_len: 1_024,
        gpu_crossover_flops: 3_200_000,
        gpu_crossover_bytes: 2_400_000,
        sparse_direct_to_supernodal_nnz: 16_384,
        cpu_gpu_split_ratio: 0.35,
        sustained_thermal_concurrency: 12,
    };

    let mut discrete_hw = uma_hw;
    discrete_hw.fingerprint.arch = WisdomStr::from_str_truncating("x86_64");
    discrete_hw.fingerprint.has_sme2 = false;
    discrete_hw.fingerprint.has_avx512 = true;
    discrete_hw.fingerprint.gpu_name = WisdomStr::from_str_truncating("AMD Radeon RX 9070 XT");
    discrete_hw.fingerprint.gpu_is_uma = false;
    discrete_hw.simd_peak_gflops = 920.0;
    discrete_hw.matrix_peak_gflops = 1_840.0;
    discrete_hw.gpu_crossover_flops = 18_000_000;
    discrete_hw.gpu_crossover_bytes = 16_777_216;

    let uma_eng = SpectralEngine::from_hardware_wisdom(&uma_hw);
    let disc_eng = SpectralEngine::from_hardware_wisdom(&discrete_hw);

    assert!(disc_eng.gpu_min_elements() > uma_eng.gpu_min_elements());
    assert!(disc_eng.gpu_min_elements_f64() > uma_eng.gpu_min_elements_f64());
    assert!(uma_eng.parallel_min_elements() >= 1_024);

    // Overlay measured FftWisdom hint on top of HardwareWisdom.
    let mut fft_wisdom = FftWisdom::new();
    fft_wisdom.set_gpu_crossover(GpuCrossoverHint {
        gpu_backend: SpectralEngine::active_gpu_label().to_string(),
        gpu_min_elements: 12_288,
        parallel_min_elements: 3_072,
    });
    let combined = SpectralEngine::from_wisdom_and_hardware(&fft_wisdom, &uma_hw);
    assert_eq!(combined.gpu_min_elements(), 12_288);
    assert_eq!(combined.parallel_min_elements(), 3_072);

    // Live host HardwareWisdom auto-calibration.
    let host_eng = SpectralEngine::load_or_calibrate_host();
    assert!(host_eng.gpu_min_elements() >= 4_096);
    assert!(host_eng.parallel_min_elements() >= 1_024);

    #[cfg(feature = "metal")]
    if SpectralEngine::metal_available() {
        let interactive_eng =
            SpectralEngine::with_policy(AutoPolicy::ForceMetal).with_interactive_priority(true);
        assert_eq!(
            interactive_eng.metal_queue_kind(),
            MetalQueueKind::Interactive
        );

        let batch_eng = SpectralEngine::with_policy(AutoPolicy::ForceMetal);
        assert_eq!(batch_eng.metal_queue_kind(), MetalQueueKind::Batch);

        let plan = AutoFftPlan::<f32>::with_batch_hint(512, 16, &interactive_eng).unwrap();
        let mut buf = vec![Complex32::new(1.0, -0.5); 512 * 16];
        let mut ws = AutoWorkspace::new();
        plan.forward_batch_with(&mut buf, &mut ws).unwrap();
        assert!(
            ws.last_gpu_elapsed_ns().unwrap_or(0) > 0,
            "AutoWorkspace::last_gpu_elapsed_ns() must record live Metal hardware GPU ns"
        );
    }
}
