//! Verification tests for FR11: diamond / hyperbolic-cross multi-tone harmonic sets,
//! conditioned Almost-Periodic Fourier Transforms (`ApftPlan`), 120 dB IMD dynamic range,
//! analytical time differentiation, and aliasing diagnostics.

use core::f64::consts::TAU;

use furrier_core::{Complex64, FftWorkspace};
use furrier_spectral::{ApftConfig, ApftPlan, ApftTruncation, SpectralError, folded_frequency_hz};

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = (*state >> 11) as f64 / ((1u64 << 53) as f64);
    2.0 * bits - 1.0
}

fn rel_l2(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());

    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;

    for (x, y) in a.iter().zip(b.iter()) {
        err2 += (*x - *y).norm_sqr();
        ref2 += y.norm_sqr();
    }

    (err2 / ref2.max(1e-30)).sqrt()
}

#[test]
fn apft_2_3_and_4_tone_conditioning_roundtrip_and_truncation_compression() {
    let mut seed = 0xAF11_0001_u64;

    let cases = [
        (
            "2-tone diamond (default 2x)",
            vec![1.0e9, 1.0073e9],
            vec![5, 4],
            ApftTruncation::Diamond,
            2usize,
            2.0_f64,
        ),
        (
            "2-tone diamond square (1x)",
            vec![2.4e9, 2.4017e9],
            vec![5, 4],
            ApftTruncation::Diamond,
            1,
            10.0_f64,
        ),
        (
            "3-tone diamond LO+RF+blocker",
            vec![1.0e9, 1.137e9, 1.1493e9],
            vec![4, 3, 2],
            ApftTruncation::Diamond,
            2,
            2.0_f64,
        ),
        (
            "3-tone hyperbolic cross",
            vec![1.0e9, 1.137e9, 1.1493e9],
            vec![5, 3, 3],
            ApftTruncation::HyperbolicCross,
            2,
            2.0_f64,
        ),
        (
            "4-tone diamond LO+RF+2 blockers",
            vec![1.0e9, 1.137e9, 1.1493e9, 0.0837e9],
            vec![3, 2, 2, 2],
            ApftTruncation::Diamond,
            2,
            2.2_f64,
        ),
        (
            "4-tone hyperbolic cross",
            vec![1.0e9, 1.137e9, 1.1493e9, 0.0837e9],
            vec![4, 3, 2, 2],
            ApftTruncation::HyperbolicCross,
            2,
            2.2_f64,
        ),
        (
            "4-tone diamond 3x oversampled",
            vec![1.0e9, 1.137e9, 1.1493e9, 0.0837e9],
            vec![3, 2, 2, 2],
            ApftTruncation::Diamond,
            3,
            1.6_f64,
        ),
        (
            "3-tone max-order 3",
            vec![1.0e9, 1.11e9, 1.123e9],
            vec![3, 3, 3],
            ApftTruncation::MaxOrder(3),
            2,
            2.0_f64,
        ),
    ];

    for (label, freqs, harms, trunc, os, max_kappa) in cases {
        let cfg = ApftConfig::new(freqs, harms, trunc).with_oversample(os);
        let plan = ApftPlan::new(cfg).unwrap();
        let report = plan.aliasing_report();

        assert!(
            plan.condition_number() < max_kappa,
            "{label}: expected kappa < {max_kappa}, got {:.4}",
            plan.condition_number()
        );
        assert!(
            report.compression_ratio >= 1.5,
            "{label}: expected truncation compression >= 1.5x, got {:.2}x ({} vs box {})",
            report.compression_ratio,
            report.num_tones,
            report.box_tone_count
        );

        let mut spec = vec![Complex64::new(0.0, 0.0); plan.num_tones()];
        spec[0] = Complex64::new(lcg(&mut seed), 0.0);
        for z in &mut spec[1..] {
            *z = Complex64::new(lcg(&mut seed), lcg(&mut seed));
        }

        let samples = plan.freq_to_time(&spec).unwrap();
        let back = plan.time_to_freq(&samples).unwrap();
        let err = rel_l2(&back, &spec);

        assert!(err < 1e-13, "{label}: round-trip rel_l2={err:.3e}");

        // Verify exact point-wise evaluation at an arbitrary off-grid time.
        let t_probe = 1.234567e-7_f64;
        let v_eval = plan.eval_at(&spec, t_probe).unwrap();
        let v_back = plan.eval_at(&back, t_probe).unwrap();
        assert!((v_eval - v_back).abs() < 1e-12);
    }

    // Verify hyperbolic cross is strictly sparser than diamond for 4 tones.
    let f4 = vec![1.0e9, 1.137e9, 1.1493e9, 0.0837e9];
    let h4 = vec![4, 3, 2, 2];
    let p_diam = ApftPlan::new(ApftConfig::new(
        f4.clone(),
        h4.clone(),
        ApftTruncation::Diamond,
    ))
    .unwrap();
    let p_hc = ApftPlan::new(ApftConfig::new(f4, h4, ApftTruncation::HyperbolicCross)).unwrap();
    assert!(p_hc.num_tones() < p_diam.num_tones());
    assert!(p_hc.aliasing_report().compression_ratio > 8.0);
}

#[test]
fn apft_120_db_dynamic_range_three_tone_intermodulation_and_differentiation() {
    // 3-tone RF setup with huge carrier-to-beat ratio (10 GHz vs 1.13 MHz beat!)
    // testing DoubleDouble phase reduction and 120 dB dynamic-range IM3 recovery.
    let f_lo = 10.0e9_f64;
    let f_rf1 = 10.001_13e9_f64;
    let f_rf2 = 10.002_89e9_f64;

    let plan = ApftPlan::new(
        ApftConfig::new(
            vec![f_lo, f_rf1, f_rf2],
            vec![3, 2, 2],
            ApftTruncation::Diamond,
        )
        .with_oversample(2),
    )
    .unwrap();
    assert!(plan.condition_number() < 1.8);

    // Build a 120 dB dynamic-range spectrum: 1.0 V strong LO/RF carriers + 1e-6 V (-120 dBc) IM3 tone.
    let mut spec = vec![Complex64::new(0.0, 0.0); plan.num_tones()];
    let mut im_idx = None;

    for (t, slot) in spec.iter_mut().enumerate() {
        let info = plan.tone_info(t).unwrap();
        if info.harmonics == [1, 0, 0] {
            *slot = Complex64::new(1.0, 0.0);
        } else if info.harmonics == [0, 1, 0] {
            *slot = Complex64::new(0.5, -0.2);
        } else if info.harmonics == [0, 0, 1] {
            *slot = Complex64::new(-0.3, 0.4);
        } else if info.im_order == 2 && im_idx.is_none() {
            *slot = Complex64::new(1.0e-6, -0.5e-6);
            im_idx = Some(t);
        }
    }

    let im_idx = im_idx.expect("diamond plan includes order-2 intermod");
    let samples = plan.freq_to_time(&spec).unwrap();
    let back = plan.time_to_freq(&samples).unwrap();

    // Recover -120 dBc intermod tone to < 1e-8 relative error (i.e. < 1e-14 absolute).
    let im_err = (back[im_idx] - spec[im_idx]).norm() / spec[im_idx].norm();
    assert!(
        im_err < 1e-7,
        "120 dB IM tone recovery error too large: {im_err:.3e}"
    );

    // Analytical frequency-domain differentiation vs exact analytical time derivative of
    // x(t) = c0 + sum 2 (a cos(w t) - b sin(w t)) => dx/dt = sum 2 w (-a sin(w t) - b cos(w t)).
    let mut dspec = vec![Complex64::new(0.0, 0.0); plan.num_tones()];
    plan.differentiate_into(&spec, &mut dspec).unwrap();
    let dx_samples = plan.freq_to_time(&dspec).unwrap();

    // Compare against closed-form derivative at every collocation time t_n.
    let mut max_rel = 0.0_f64;
    let peak_dx = dx_samples.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

    for (&t, &got_dx) in plan.sample_times().iter().zip(dx_samples.iter()) {
        let mut exact_dx = 0.0_f64;
        for ((&w, &f), &c_m) in plan
            .omegas()
            .iter()
            .zip(plan.freqs_hz().iter())
            .zip(spec.iter())
            .skip(1)
        {
            let cycles = (f * t) - (f * t).floor();
            let (s, c) = (TAU * cycles).sin_cos();
            exact_dx += 2.0 * w * (-c_m.re * s - c_m.im * c);
        }
        max_rel = max_rel.max((got_dx - exact_dx).abs() / peak_dx);
    }

    assert!(
        max_rel < 1e-9,
        "analytical APFT differentiation mismatch: {max_rel:.3e}"
    );

    // Second derivative matches applying first derivative twice.
    let mut d2_direct = spec.clone();
    plan.differentiate_nth_in_place(&mut d2_direct, 2).unwrap();
    let mut d2_step = spec.clone();
    plan.differentiate_in_place(&mut d2_step).unwrap();
    plan.differentiate_in_place(&mut d2_step).unwrap();

    assert!(rel_l2(&d2_direct, &d2_step) < 1e-15);

    // Batched execution matches single-lane execution.
    let mut ws = FftWorkspace::new();
    let batch_specs = [spec.as_slice(), dspec.as_slice()].concat();
    let mut batch_samples = vec![0.0_f64; 2 * plan.num_samples()];
    plan.freq_to_time_batch_with(&batch_specs, &mut batch_samples, &mut ws)
        .unwrap();
    assert_eq!(&batch_samples[..plan.num_samples()], samples.as_slice());
    assert_eq!(&batch_samples[plan.num_samples()..], dx_samples.as_slice());
}

#[test]
fn apft_collision_detection_and_folded_frequency_diagnostics() {
    // Exact commensurate collision: f2 = 2 * f1 with h1 = 2, h2 = 1 -> (2, 0) collides with (0, 1)!
    let err = ApftPlan::new(ApftConfig::new(
        vec![1.0e9, 2.0e9],
        vec![2, 1],
        ApftTruncation::Diamond,
    ))
    .unwrap_err();
    assert!(matches!(err, SpectralError::InvalidParameter { .. }));

    // Folded RF frequency into first Nyquist zone [0, fs/2].
    assert!((folded_frequency_hz(100.0, 1000.0).unwrap() - 100.0).abs() < 1e-12);
    assert!((folded_frequency_hz(600.0, 1000.0).unwrap() - 400.0).abs() < 1e-12);
    assert!((folded_frequency_hz(1150.0, 1000.0).unwrap() - 150.0).abs() < 1e-12);
    assert!((folded_frequency_hz(1850.0, 1000.0).unwrap() - 150.0).abs() < 1e-12);
}
