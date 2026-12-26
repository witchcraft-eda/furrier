//! Core spectral analysis integration tests (windows, Welch, STFT, Hilbert, convolution, and tori).

use broomstick_complex::{Complex64, Float, Magnitude};
use furrier_core::{FftPlan, FftPlan2D, RfftPlan};
use furrier_spectral::{
    ConvolveMode, Detrend, FftConvolver, FilonHarmonicPlan, PeakScale, PsdReport, RealTorusPlan,
    SpectrumScaling, SpectrumSides, StftOptions, StftPlan, ToneMetricsOptions, TorusConfig,
    TorusTruncation, WelchOptions, WelchPlan, Window, WindowCoefficients, WindowSymmetry,
    analyze_tone_spectrum, autocorrelate_fft, autocorrelate_fft_complex, bessel_i0, bessel_i0e,
    coherence, convolve_fft, convolve_fft_2d, convolve_fft_complex, convolve_overlap_add,
    correlate_fft, correlate_fft_complex, csd, fourier_tone, fourier_tone_steady_tail, goertzel,
    goertzel_freq, group_delay, group_delay_deg_hz, group_delay_from_response, group_delay_hz,
    harmonic_distortion_from_series, hilbert, hilbert_padded, periodogram, periodogram_complex,
    refine_peak_jacobsen, refine_peak_parabolic, resample_uniform, tfestimate, two_tone_ip3,
    unwrap_phase, unwrap_phase_deg, welch, welch_complex,
};
use std::f64::consts::{PI, TAU};

#[test]
fn windows_have_expected_symmetry_coherent_gain_and_enbw() {
    let rect =
        WindowCoefficients::<f64>::generate(Window::Rectangular, 64, WindowSymmetry::Periodic)
            .unwrap();
    assert!((rect.coherent_gain() - 1.0).abs() < 1e-14);
    assert!((rect.enbw() - 1.0).abs() < 1e-14);

    let hann =
        WindowCoefficients::<f64>::generate(Window::Hann, 1024, WindowSymmetry::Periodic).unwrap();
    assert!((hann.coherent_gain() - 0.5).abs() < 1e-12);
    assert!((hann.enbw() - 1.5).abs() < 1e-12);

    let sym_hann =
        WindowCoefficients::<f64>::generate(Window::Hann, 65, WindowSymmetry::Symmetric).unwrap();
    assert!(sym_hann.as_slice()[0].abs() < 1e-15);
    assert!(sym_hann.as_slice()[64].abs() < 1e-15);
    assert!((sym_hann.as_slice()[32] - 1.0).abs() < 1e-15);

    let bh =
        WindowCoefficients::<f64>::generate(Window::BlackmanHarris4, 256, WindowSymmetry::Periodic)
            .unwrap();
    assert!((bh.coherent_gain() - 0.35875).abs() < 1e-12);
    assert!((bh.enbw() - 2.004_352_9).abs() < 1e-5);

    let ft = WindowCoefficients::<f64>::generate(Window::FlatTop, 256, WindowSymmetry::Periodic)
        .unwrap();
    assert!((ft.coherent_gain() - 0.215_578_95).abs() < 1e-12);

    // Bessel I_0 reference values: I_0(0)=1, I_0(2)=2.2795853023360673, I_0(20)=43558282.559553524
    assert!((bessel_i0(0.0) - 1.0).abs() < 1e-15);
    assert!((bessel_i0(2.0) - 2.279_585_302_336_067_3).abs() < 1e-14);
    assert!((bessel_i0(20.0) / 43_558_282.559_553_53 - 1.0).abs() < 1e-13);

    // Continuity across the power-series / asymptotic crossover at x = 25:
    let below = bessel_i0(24.999_999);
    let above = bessel_i0(25.000_001);
    assert!((above / below - 1.0).abs() < 5e-6);

    let kaiser =
        WindowCoefficients::<f64>::generate(Window::Kaiser(8.6), 129, WindowSymmetry::Symmetric)
            .unwrap();
    assert!((kaiser.as_slice()[64] - 1.0).abs() < 1e-14);
    assert!((kaiser.as_slice()[0] - kaiser.as_slice()[128]).abs() < 1e-14);
    assert!(kaiser.enbw() > 1.5 && kaiser.enbw() < 2.2);

    // Nuttall window coherent gain & symmetry
    let nuttall =
        WindowCoefficients::<f64>::generate(Window::Nuttall, 256, WindowSymmetry::Periodic)
            .unwrap();
    assert!((nuttall.coherent_gain() - 0.3635819).abs() < 1e-12);

    let nuttall_sym =
        WindowCoefficients::<f64>::generate(Window::Nuttall, 65, WindowSymmetry::Symmetric)
            .unwrap();
    assert!((nuttall_sym.as_slice()[32] - 1.0).abs() < 1e-12);
    assert!((nuttall_sym.as_slice()[0] - nuttall_sym.as_slice()[64]).abs() < 1e-14);

    // Tukey window: alpha = 0 -> Rectangular, alpha = 1 -> Hann, alpha = 0.5 -> flat middle
    let tukey0 =
        WindowCoefficients::<f64>::generate(Window::Tukey(0.0), 64, WindowSymmetry::Symmetric)
            .unwrap();
    assert!(tukey0.as_slice().iter().all(|&v| (v - 1.0).abs() < 1e-15));

    let tukey1 =
        WindowCoefficients::<f64>::generate(Window::Tukey(1.0), 65, WindowSymmetry::Symmetric)
            .unwrap();
    for (&a, &b) in tukey1.as_slice().iter().zip(sym_hann.as_slice().iter()) {
        assert!((a - b).abs() < 1e-14);
    }

    let tukey_half =
        WindowCoefficients::<f64>::generate(Window::Tukey(0.5), 65, WindowSymmetry::Symmetric)
            .unwrap();
    assert!(tukey_half.as_slice()[0].abs() < 1e-15);
    assert!(tukey_half.as_slice()[64].abs() < 1e-15);
    assert!((tukey_half.as_slice()[32] - 1.0).abs() < 1e-15);

    for i in 0..32 {
        assert!((tukey_half.as_slice()[i] - tukey_half.as_slice()[64 - i]).abs() < 1e-14);
    }

    // Dolph-Chebyshev window: symmetry for even & odd lengths + equiripple sidelobe verification
    for &atten_db in &[60.0_f64, 100.0_f64] {
        for &m in &[64usize, 65usize] {
            let cheb = WindowCoefficients::<f64>::generate(
                Window::DolphChebyshev(atten_db),
                m,
                WindowSymmetry::Symmetric,
            )
            .unwrap();
            let w = cheb.as_slice();

            for i in 0..m / 2 {
                assert!(
                    (w[i] - w[m - 1 - i]).abs() < 1e-12,
                    "cheb symmetry m={m} i={i}"
                );
            }

            // Verify peak sidelobe attenuation via 4096-pt zero-padded FFT
            let nfft = 4096usize;
            let mut buf = vec![Complex64::new(0.0, 0.0); nfft];
            for (i, &v) in w.iter().enumerate() {
                buf[i] = Complex64::new(v, 0.0);
            }

            FftPlan::<f64>::new(nfft)
                .unwrap()
                .forward_in_place(&mut buf)
                .unwrap();

            let dc = buf[0].abs();

            // Skip mainlobe (first ~6 bins of original DFT -> ~400 bins in 4096-pt padded FFT)
            let max_sl = buf[500..=nfft / 2]
                .iter()
                .map(|z| z.abs())
                .fold(0.0_f64, f64::max);
            let measured_db = -20.0 * (max_sl / dc).log10();

            assert!(
                (measured_db - atten_db).abs() < 0.6,
                "Dolph-Chebyshev({atten_db}) m={m}: measured sidelobe={measured_db:.2} dB"
            );
        }
    }

    assert!(
        WindowCoefficients::<f64>::generate(Window::Tukey(-0.1), 16, WindowSymmetry::Periodic)
            .is_err()
    );
    assert!(
        WindowCoefficients::<f64>::generate(
            Window::DolphChebyshev(0.0),
            16,
            WindowSymmetry::Periodic
        )
        .is_err()
    );
}

#[test]
fn goertzel_matches_fft_at_integer_and_fractional_bins() {
    let n = 96;
    let samples: Vec<f64> = (0..n)
        .map(|i| (0.37 * (i as f64)).sin() + 0.6 * (1.11 * (i as f64)).cos())
        .collect();

    let plan = FftPlan::<f64>::new(n).unwrap();
    let mut spec: Vec<Complex64> = samples.iter().map(|&x| Complex64::new(x, 0.0)).collect();
    plan.forward_in_place(&mut spec).unwrap();

    for k in [0usize, 1, 7, 19, 48, 73] {
        let g = goertzel(&samples, k as f64).unwrap();
        assert!((g.re - spec[k].re).abs() < 1e-11, "re bin {k}");
        assert!((g.im - spec[k].im).abs() < 1e-11, "im bin {k}");
    }

    // Fractional bin oracle check
    let k_frac = 11.35_f64;
    let g_frac = goertzel(&samples, k_frac).unwrap();

    let mut ref_re = 0.0;
    let mut ref_im = 0.0;
    for (m, &x) in samples.iter().enumerate() {
        let ang = -TAU * k_frac * (m as f64) / (n as f64);
        ref_re += x * ang.cos();
        ref_im += x * ang.sin();
    }

    assert!((g_frac.re - ref_re).abs() < 1e-11);
    assert!((g_frac.im - ref_im).abs() < 1e-11);

    assert!(goertzel::<f64>(&[], 1.0).is_err());
    assert!(goertzel(&samples, f64::NAN).is_err());

    // goertzel_freq convenience check
    let gf = goertzel_freq(&samples, 19.0 * 1000.0 / (n as f64), 1000.0).unwrap();
    assert!((gf.re - spec[19].re).abs() < 1e-11);
    assert!((gf.im - spec[19].im).abs() < 1e-11);
}

#[test]
fn nonuniform_fourier_tone_recovers_amplitude_and_phase() {
    let freq = 2.4e9_f64;
    let amp = 1.75_f64;
    let phi = 0.42_f64;
    let dc = 0.9_f64;

    // Non-uniform mesh spanning 10 periods (with jittered time steps)
    let mut times = Vec::new();
    let mut vals = Vec::new();
    let steps = 4000;
    let t_total = 10.0 / freq;

    for i in 0..=steps {
        let u = (i as f64) / (steps as f64);
        let warp = if i == 0 || i == steps {
            u
        } else {
            u + 0.0001 * (17.0 * u).sin()
        };
        let t = warp * t_total;
        times.push(t);
        vals.push(dc + amp * (TAU * freq * t + phi).cos());
    }

    let phasor = fourier_tone(&times, &vals, freq, true).unwrap();
    let mag = (phasor.re * phasor.re + phasor.im * phasor.im).sqrt();
    let ang = phasor.im.atan2(phasor.re);

    assert!((mag - amp).abs() < 1e-4, "mag={mag}");
    assert!((ang - phi).abs() < 1e-4, "ang={ang}");

    // Steady-state tail extraction on a non-integer total duration (10.37 periods)
    let mut times2 = Vec::new();
    let mut vals2 = Vec::new();
    let t_total2 = 10.37 / freq;

    for i in 0..=5000 {
        let t = ((i as f64) / 5000.0) * t_total2;
        times2.push(t);
        vals2.push(dc + amp * (TAU * freq * t + phi).cos());
    }

    let tail = fourier_tone_steady_tail(&times2, &vals2, freq, 0.3).unwrap();
    let tail_mag = (tail.re * tail.re + tail.im * tail.im).sqrt();

    assert!((tail_mag - amp).abs() < 2e-3, "tail_mag={tail_mag}");
}

#[test]
fn phase_unwrap_and_group_delay_recover_linear_delay() {
    let delay_s = 2.5e-9;
    let freqs_rad: Vec<f64> = (0..64).map(|i| (i as f64) * 1.1e8).collect();
    let true_phase: Vec<f64> = freqs_rad.iter().map(|&w| -w * delay_s).collect();

    let wrapped: Vec<f64> = true_phase
        .iter()
        .map(|&p| {
            let mut v = (p + PI).rem_euclid(TAU) - PI;
            if v <= -PI {
                v += TAU;
            }
            v
        })
        .collect();

    let unwrapped = unwrap_phase(&wrapped);
    for (g, w) in unwrapped.iter().zip(true_phase.iter()) {
        assert!((g - w).abs() < 1e-12);
    }

    let tau = group_delay(&freqs_rad, &unwrapped).unwrap();
    for &t in &tau {
        assert!((t - delay_s).abs() < 1e-20);
    }

    let wrapped_deg = [0.0_f64, -120.0, 120.0, 0.0, -120.0];
    let unwrapped_deg = unwrap_phase_deg(&wrapped_deg);
    assert_eq!(unwrapped_deg, vec![0.0, -120.0, -240.0, -360.0, -480.0]);

    // Long f32 sweep (~500 wraps): integer wrap accumulator must not drift
    let n_long = 4000usize;
    let step = -0.8_f64;
    let wrapped32: Vec<f32> = (0..n_long)
        .map(|i| {
            let p = (i as f64) * step;
            ((p + PI).rem_euclid(TAU) - PI) as f32
        })
        .collect();

    let unwrapped32 = unwrap_phase(&wrapped32);
    let expected_end = ((n_long - 1) as f64) * step;

    assert!(
        ((unwrapped32[n_long - 1] as f64) - expected_end).abs() < 1e-2,
        "f32 long unwrap drifted: got {} vs {expected_end}",
        unwrapped32[n_long - 1]
    );

    // NaN resilience: a single NaN must not poison subsequent finite samples
    let with_nan = [0.0_f64, 2.5, f64::NAN, -2.5, -1.5];
    let out_nan = unwrap_phase(&with_nan);

    assert!(out_nan[2].is_nan());
    assert!((out_nan[3] - (-2.5 + TAU)).abs() < 1e-12);
    assert!((out_nan[4] - (-1.5 + TAU)).abs() < 1e-12);
}

#[test]
fn periodogram_and_welch_satisfy_tone_power_and_parseval_density() {
    let fs = 4096.0_f64;
    let n = 1024;
    let amp = 2.0_f64;
    let k0 = 64.0_f64;
    let f0 = k0 * fs / (n as f64);

    let signal: Vec<f64> = (0..n)
        .map(|i| amp * (TAU * f0 * (i as f64) / fs).sin())
        .collect();

    // Power spectrum of a coherent sine wave equals A^2 / 2 = 2.0 at bin k0.
    let pwr = periodogram(
        &signal,
        fs,
        Window::Hann,
        Detrend::Constant,
        SpectrumScaling::Power,
        SpectrumSides::OneSided,
    )
    .unwrap();

    assert!((pwr.freqs[64] - f0).abs() < 1e-12);
    assert!((pwr.values[64] - 0.5 * amp * amp).abs() < 1e-12);

    // Density integrated over df equals total mean-square power A^2 / 2 = 2.0.
    let dens = periodogram(
        &signal,
        fs,
        Window::Hann,
        Detrend::Constant,
        SpectrumScaling::Density,
        SpectrumSides::OneSided,
    )
    .unwrap();

    let total_power: f64 = dens.values.iter().sum::<f64>() * dens.df;
    assert!((total_power - 0.5 * amp * amp).abs() < 1e-10);

    // Welch averaged over multiple segments on longer signal
    let long_sig: Vec<f64> = (0..4096)
        .map(|i| amp * (TAU * f0 * (i as f64) / fs).sin() + 0.5)
        .collect();

    let w_rep = welch(
        &long_sig,
        fs,
        WelchOptions::new(1024)
            .with_overlap(512)
            .with_window(Window::BlackmanHarris4)
            .with_detrend(Detrend::Constant)
            .with_scaling(SpectrumScaling::Power)
            .with_sides(SpectrumSides::OneSided),
    )
    .unwrap();

    assert_eq!(w_rep.segments, 7);
    assert!((w_rep.values[64] - 0.5 * amp * amp).abs() < 1e-11);

    // Two-sided Parseval check
    let two = periodogram(
        &signal,
        fs,
        Window::Rectangular,
        Detrend::None,
        SpectrumScaling::Density,
        SpectrumSides::TwoSided,
    )
    .unwrap();

    assert_eq!(two.freqs.len(), n);
    let two_power: f64 = two.values.iter().sum::<f64>() * two.df;
    assert!((two_power - 0.5 * amp * amp).abs() < 1e-10);
}

#[test]
fn convolution_correlation_overlap_add_and_hilbert_match_exact_oracles() {
    let a: Vec<f64> = (0..53)
        .map(|i| ((i as f64) * 0.37).sin() + 0.4 * ((i as f64) * 1.11).cos())
        .collect();
    let b: Vec<f64> = (0..19)
        .map(|i| ((i as f64) * 0.61 + 0.3).cos() * 0.8)
        .collect();

    // Direct O(N*M) linear convolution oracle
    let mut ref_full = vec![0.0; a.len() + b.len() - 1];
    for (i, &av) in a.iter().enumerate() {
        for (j, &bv) in b.iter().enumerate() {
            ref_full[i + j] += av * bv;
        }
    }

    let fft_full = convolve_fft(&a, &b, ConvolveMode::Full).unwrap();
    assert_eq!(fft_full.len(), ref_full.len());
    for (g, w) in fft_full.iter().zip(ref_full.iter()) {
        assert!((g - w).abs() < 1e-12);
    }

    let fft_same = convolve_fft(&a, &b, ConvolveMode::Same).unwrap();
    assert_eq!(fft_same.len(), a.len());
    let start_same = (b.len() - 1) / 2;
    for (g, w) in fft_same
        .iter()
        .zip(ref_full[start_same..start_same + a.len()].iter())
    {
        assert!((g - w).abs() < 1e-12);
    }

    let fft_valid = convolve_fft(&a, &b, ConvolveMode::Valid).unwrap();
    assert_eq!(fft_valid.len(), a.len() - b.len() + 1);
    for (g, w) in fft_valid.iter().zip(ref_full[b.len() - 1..a.len()].iter()) {
        assert!((g - w).abs() < 1e-12);
    }

    // Overlap-add matches direct convolution on longer signal across auto and explicit block sizes
    let long_sig: Vec<f64> = (0..1500)
        .map(|i| ((i as f64) * 0.13).sin() - 0.5 * ((i as f64) * 0.57).cos())
        .collect();

    let direct_long = convolve_fft(&long_sig, &b, ConvolveMode::Same).unwrap();
    let oa_auto = convolve_overlap_add(&long_sig, &b, None, ConvolveMode::Same).unwrap();
    let oa_small = convolve_overlap_add(&long_sig, &b, Some(64), ConvolveMode::Same).unwrap();

    for ((d, u), s) in direct_long.iter().zip(oa_auto.iter()).zip(oa_small.iter()) {
        assert!((d - u).abs() < 1e-11);
        assert!((d - s).abs() < 1e-11);
    }

    // Complex convolution oracle
    let ca: Vec<Complex64> = (0..17)
        .map(|i| Complex64::new(((i as f64) * 0.3).sin(), ((i as f64) * 0.7).cos()))
        .collect();
    let cb: Vec<Complex64> = (0..11)
        .map(|i| Complex64::new(((i as f64) * 0.5).cos(), -((i as f64) * 0.9).sin()))
        .collect();

    let mut ref_c = vec![Complex64::new(0.0, 0.0); ca.len() + cb.len() - 1];
    for (i, &av) in ca.iter().enumerate() {
        for (j, &bv) in cb.iter().enumerate() {
            ref_c[i + j] += av * bv;
        }
    }

    let got_c = convolve_fft_complex(&ca, &cb, ConvolveMode::Full).unwrap();
    for (g, w) in got_c.iter().zip(ref_c.iter()) {
        assert!((g - w).abs() < 1e-12);
    }

    // Cross-correlation and autocorrelation
    let corr = correlate_fft(&a, &a, ConvolveMode::Full).unwrap();
    let acorr = autocorrelate_fft(&a, ConvolveMode::Full).unwrap();

    assert_eq!(corr.len(), acorr.len());
    let energy: f64 = a.iter().map(|&x| x * x).sum();
    assert!((acorr[a.len() - 1] - energy).abs() < 1e-11);
    for (g, w) in acorr.iter().zip(corr.iter()) {
        assert!((g - w).abs() < 1e-11);
    }

    // Hilbert analytic signal for even and odd lengths
    for &n in &[64usize, 65usize] {
        let k0 = 7.0_f64;
        let x: Vec<f64> = (0..n)
            .map(|i| 2.5 * (TAU * k0 * (i as f64) / (n as f64) + 0.3).cos())
            .collect();

        let analytic = hilbert(&x).unwrap();

        assert_eq!(analytic.len(), n);
        for (i, (&z, &re_want)) in analytic.iter().zip(x.iter()).enumerate() {
            let im_want = 2.5 * (TAU * k0 * (i as f64) / (n as f64) + 0.3).sin();
            assert!((z.re - re_want).abs() < 1e-12, "hilbert re n={n} i={i}");
            assert!((z.im - im_want).abs() < 1e-12, "hilbert im n={n} i={i}");
            assert!((z.abs() - 2.5).abs() < 1e-12, "hilbert env n={n} i={i}");
        }
    }
}

#[test]
fn stft_istft_cola_and_perfect_reconstruction() {
    let fs = 8000.0_f64;
    let n = 1337usize;
    let sig: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / fs;

            // Chirp + amplitude-modulated tone
            let f_t = 400.0 + 900.0 * t;
            (1.0 + 0.3 * (TAU * 5.0 * t).cos()) * (TAU * f_t * t).sin()
        })
        .collect();

    // Hann 50% overlap (exact COLA = 1.0, WOLA/NOLA = 0.5, invertible) and 75% overlap (COLA = 1.0, NOLA = 1.0)
    for &(hop, nfft, expected_cola, expected_nola) in &[
        (128usize, None, 1.0_f64, 0.5_f64),
        (64usize, Some(512usize), 1.0_f64, 1.0_f64),
    ] {
        let mut opts = StftOptions::new(256, hop);
        opts.nfft = nfft;
        let plan = StftPlan::<f64>::new(opts).unwrap();

        assert!(plan.check_cola());
        assert!(plan.check_nola());
        assert!(
            (plan.cola_ratio() - expected_cola).abs() < 1e-12,
            "Hann COLA ratio for hop={hop}: got {} vs {expected_cola}",
            plan.cola_ratio()
        );
        assert!(
            (plan.nola_ratio() - expected_nola).abs() < 1e-12,
            "Hann NOLA ratio for hop={hop}: got {} vs {expected_nola}",
            plan.nola_ratio()
        );

        let rep = plan.stft(&sig, fs).unwrap();
        assert_eq!(rep.freq_bins, nfft.unwrap_or(256) / 2 + 1);
        assert_eq!(rep.times.len(), rep.num_frames);

        let view = rep.as_matrix_view();
        assert_eq!(
            (view.nrows(), view.ncols()),
            (rep.num_frames, rep.freq_bins)
        );

        let rec = plan.istft(&rep, None).unwrap();
        assert_eq!(rec.len(), n);

        let max_err = rec
            .iter()
            .zip(sig.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-12,
            "STFT/ISTFT hop={hop} nfft={nfft:?}: max_err={max_err:e}"
        );
    }

    // Hann with hop == window_len fails both COLA and NOLA (w[0] == 0)
    let bad = StftPlan::<f64>::new(StftOptions::new(256, 256)).unwrap();
    assert!(!bad.check_cola());
    assert!(!bad.check_nola());
}

#[test]
fn linear_detrend_nfft_csd_coherence_and_tfestimate_recover_filter_response() {
    let fs = 4096.0_f64;
    let n = 1024usize;

    // Pure linear ramp: Detrend::Linear must annihilate every bin to machine precision
    let pure_ramp: Vec<f64> = (0..n).map(|i| 5.0 + 0.02 * (i as f64)).collect();
    let ramp_lin = welch(
        &pure_ramp,
        fs,
        WelchOptions::new(n)
            .with_overlap(0)
            .with_nfft(2 * n)
            .with_window(Window::Hann)
            .with_detrend(Detrend::Linear),
    )
    .unwrap();

    let max_ramp_res = ramp_lin.values.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        max_ramp_res < 1e-26,
        "pure ramp residual under Detrend::Linear: {max_ramp_res:e}"
    );

    // Linear ramp + midpoint-symmetric cosine (orthogonal to linear trend)
    let mid = 0.5 * ((n - 1) as f64);
    let ramp_plus_tone: Vec<f64> = (0..n)
        .map(|i| 5.0 + 0.02 * (i as f64) + 1.5 * (TAU * 256.0 * ((i as f64) - mid) / fs).cos())
        .collect();

    let lin = welch(
        &ramp_plus_tone,
        fs,
        WelchOptions::new(n)
            .with_overlap(0)
            .with_nfft(2 * n)
            .with_window(Window::Hann)
            .with_detrend(Detrend::Linear),
    )
    .unwrap();
    let const_det = welch(
        &ramp_plus_tone,
        fs,
        WelchOptions::new(n)
            .with_overlap(0)
            .with_nfft(2 * n)
            .with_window(Window::Hann)
            .with_detrend(Detrend::Constant),
    )
    .unwrap();

    assert_eq!(lin.freqs.len(), n + 1);
    assert!((lin.df - fs / ((2 * n) as f64)).abs() < 1e-12);
    assert!(
        const_det.values[2] > 1e-3,
        "expected ramp leakage under Detrend::Constant"
    );
    assert!(
        lin.values[2] < 1e-14,
        "linear detrend leaked ramp: {}",
        lin.values[2]
    );

    let total_power: f64 = lin.values.iter().sum::<f64>() * lin.df;
    assert!((total_power - 0.5 * 1.5 * 1.5).abs() < 1e-6);

    // Known 1-pole discrete low-pass filter: y[n] = (1 - a) x[n] + a y[n - 1], a = 0.6
    let alpha = 0.6_f64;
    let total = 32768usize;
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let mut x = Vec::with_capacity(total);

    for _ in 0..total {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (((seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0;
        x.push(u);
    }

    let mut y = vec![0.0_f64; total];
    let mut prev = 0.0_f64;
    for i in 0..total {
        prev = (1.0 - alpha) * x[i] + alpha * prev;
        y[i] = prev;
    }

    let opts = WelchOptions::new(512);
    let csd_rep = csd(&x, &y, fs, opts).unwrap();
    let coh_rep = coherence(&x, &y, fs, opts).unwrap();
    let tf_rep = tfestimate(&x, &y, fs, opts).unwrap();

    assert_eq!(csd_rep.freqs.len(), 257);
    assert_eq!(coh_rep.freqs.len(), 257);

    // Check analytic H(f) = (1 - a) / (1 - a * exp(-i * 2*pi * f / fs)) across interior bins
    for k in [8usize, 24, 64, 128, 192] {
        assert!(
            coh_rep.values[k] > 0.99,
            "coherence bin {k}: {}",
            coh_rep.values[k]
        );

        let w = TAU * tf_rep.freqs[k] / fs;
        let denom = Complex64::new(1.0 - alpha * w.cos(), alpha * w.sin());
        let h_exact = Complex64::new(1.0 - alpha, 0.0) / denom;
        let h_est = tf_rep.response[k];

        assert!(
            (h_est - h_exact).abs() < 0.025,
            "tfestimate bin {k}: got {h_est:?} vs exact {h_exact:?}"
        );
    }
}

#[test]
fn tone_metrics_ieee_1241_and_sub_bin_peak_refinement() {
    let fs = 65_536.0_f64;
    let n = 4096usize;

    // 1. Sub-bin peak interpolation on fractional bin k = 37.31
    let true_bin = 37.31_f64;
    let f_frac = true_bin * fs / (n as f64);
    let tone_frac: Vec<f64> = (0..n)
        .map(|i| 2.0 * (TAU * f_frac * (i as f64) / fs + 0.4).sin())
        .collect();

    let rfft = RfftPlan::<f64>::new(n).unwrap();
    let spec_raw = rfft.forward(&tone_frac).unwrap();
    let jac = refine_peak_jacobsen(&spec_raw, 37).unwrap();

    assert!(
        (jac.bin - true_bin).abs() < 0.005,
        "Jacobsen bin={} vs {true_bin}",
        jac.bin
    );

    let hann =
        WindowCoefficients::<f64>::generate(Window::Hann, n, WindowSymmetry::Periodic).unwrap();
    let mut win_sig = tone_frac.clone();
    hann.apply_in_place(&mut win_sig).unwrap();

    let spec_hann = rfft.forward(&win_sig).unwrap();
    let mags: Vec<f64> = spec_hann.iter().map(|z| z.abs()).collect();
    let para = refine_peak_parabolic(&mags, 37, PeakScale::Log).unwrap();

    assert!(
        (para.bin - true_bin).abs() < 0.02,
        "Log-parabolic bin={} vs {true_bin}",
        para.bin
    );

    // Non-concave valley returns delta == 0 instead of pushing away from center
    let valley = [5.0_f64, 1.0, 4.0];
    let v_est = refine_peak_parabolic(&valley, 1, PeakScale::Linear).unwrap();
    assert_eq!(v_est.delta, 0.0);
    assert_eq!(v_est.magnitude, 1.0);

    // 2. IEEE-1241 RF tone metrics with known harmonics (-40 dBc H2, -50 dBc H3)
    let k0 = 131.0_f64; // prime coherent bin
    let f0 = k0 * fs / (n as f64);
    let a1 = 1.0_f64;
    let a2 = 0.01_f64; // -40 dBc
    let a3 = 10.0_f64.powf(-2.5); // -50 dBc

    let sig_harm: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / fs;
            0.25 + a1 * (TAU * f0 * t).sin()
                + a2 * (TAU * 2.0 * f0 * t + 0.7).sin()
                + a3 * (TAU * 3.0 * f0 * t - 0.3).sin()
        })
        .collect();

    let m = analyze_tone_spectrum(&sig_harm, fs, ToneMetricsOptions::default()).unwrap();

    assert_eq!(m.fundamental_bin, 131);
    assert!((m.fundamental_hz - f0).abs() < 1e-2);
    assert!((m.fundamental_power - 0.5).abs() < 1e-3);
    assert!(
        (m.harmonics_dbc[0] - (-40.0)).abs() < 0.15,
        "H2={}",
        m.harmonics_dbc[0]
    );
    assert!(
        (m.harmonics_dbc[1] - (-50.0)).abs() < 0.15,
        "H3={}",
        m.harmonics_dbc[1]
    );

    let expected_thd = 10.0 * (a2 * a2 + a3 * a3).log10();
    assert!(
        (m.thd_db - expected_thd).abs() < 0.2,
        "THD={} vs {expected_thd}",
        m.thd_db
    );
    assert!((m.sfdr_db - 40.0).abs() < 0.2, "SFDR={}", m.sfdr_db);

    // 3. Ideal 12-bit quantized full-scale sine wave -> ENOB ≈ 12.0 bits
    let bits = 12;
    let levels = (1u32 << (bits - 1)) as f64;
    let quant_sig: Vec<f64> = (0..n)
        .map(|i| {
            let v = (TAU * f0 * (i as f64) / fs).sin();
            (v * levels).round() / levels
        })
        .collect();

    let mq = analyze_tone_spectrum(&quant_sig, fs, ToneMetricsOptions::default()).unwrap();

    assert!(
        (mq.enob - 12.0).abs() < 0.2,
        "12-bit quantized ENOB={} (SINAD={} dB)",
        mq.enob,
        mq.sinad_db
    );
}

#[test]
fn large_beta_kaiser_reinsch_goertzel_filon_and_phase_helpers() {
    // 1. Exponentially scaled Bessel & huge-beta Kaiser window never overflow
    assert!((bessel_i0e(0.0) - 1.0).abs() < 1e-15);
    assert!(bessel_i0e(1000.0).is_finite() && bessel_i0e(1000.0) > 0.0);

    let k_big =
        WindowCoefficients::<f64>::generate(Window::Kaiser(1000.0), 129, WindowSymmetry::Symmetric)
            .unwrap();
    assert!(k_big.as_slice().iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!((k_big.as_slice()[64] - 1.0).abs() < 1e-14);

    assert!(
        WindowCoefficients::<f64>::generate(
            Window::DolphChebyshev(10_000.0),
            64,
            WindowSymmetry::Symmetric
        )
        .is_err()
    );

    // Complex window application
    let win =
        WindowCoefficients::<f64>::generate(Window::Hann, 8, WindowSymmetry::Periodic).unwrap();
    let c_in: Vec<Complex64> = (0..8)
        .map(|i| Complex64::new((i as f64) + 1.0, -0.5 * (i as f64)))
        .collect();
    let mut c_out = vec![Complex64::new(0.0, 0.0); 8];

    win.apply_complex_into(&c_in, &mut c_out).unwrap();
    let mut c_ip = c_in.clone();
    win.apply_complex_in_place(&mut c_ip).unwrap();
    assert_eq!(c_out, c_ip);

    // 2. Reinsch Goertzel stability near DC and Nyquist on N = 65536
    let n_big = 65536usize;
    let sig_big: Vec<f64> = (0..n_big)
        .map(|i| {
            let t = (i as f64) / (n_big as f64);
            (TAU * 1.0 * t).sin() + 0.5 * (TAU * ((n_big / 2 - 1) as f64) * t).cos() + 0.3
        })
        .collect();

    for k in [
        0.0,
        0.01,
        1.0,
        (n_big as f64) * 0.5 - 1.0,
        (n_big as f64) * 0.5 - 0.01,
        (n_big as f64) * 0.5,
    ] {
        let g = goertzel(&sig_big, k).unwrap();

        let mut ref_re = 0.0_f64;
        let mut ref_im = 0.0_f64;
        for (idx, &x) in sig_big.iter().enumerate() {
            let (s, c) = (-2.0 * k * (idx as f64) / (n_big as f64)).sin_cos_pi();
            ref_re += x * c;
            ref_im += x * s;
        }

        let err = (g.re - ref_re).hypot(g.im - ref_im) / ref_re.hypot(ref_im).max(1.0);
        assert!(err < 1e-10, "Reinsch Goertzel k={k}: rel_err={err:e}");
    }

    // 3. Filon exactness on piecewise-linear triangle wave + FilonHarmonicPlan + non-monotonic rejection
    assert!(fourier_tone(&[0.0, 2.0, 1.0], &[0.0, 1.0, 0.0], 1.0, false).is_err());

    let period = 1e-6_f64;
    let tri_t = [0.0, 0.25 * period, 0.5 * period, 0.75 * period, period];
    let tri_v = [0.0, 1.0, 0.0, -1.0, 0.0];

    // Exact Fourier series of unit triangle wave: a_k = 0, b_k = (8 / (pi^2 k^2)) * sin(k*pi/2)
    // so peak phasor of k=1 is -i * 8/pi^2, k=3 is +i * 8/(9*pi^2).
    let plan = FilonHarmonicPlan::new(&tri_t, period, 5).unwrap();
    let peaks = plan.eval_peak_phasors(&tri_v).unwrap();
    let series = plan.eval(&tri_v).unwrap();

    assert!(peaks[0].re.abs() < 1e-15);
    assert!((peaks[1].im - (-8.0 / (PI * PI))).abs() < 1e-14);
    assert!(peaks[2].abs() < 1e-14);
    assert!((peaks[3].im - (8.0 / (9.0 * PI * PI))).abs() < 1e-14);

    let hd = harmonic_distortion_from_series(&series).unwrap();
    assert!((hd.hd3_dbc.unwrap() - (-20.0 * 9.0_f64.log10())).abs() < 1e-12);

    // Resample uniform sanity
    let resampled = resample_uniform(&tri_t, &tri_v, 0.0, period, 4).unwrap();
    assert_eq!(resampled, vec![0.0, 1.0, 0.0, -1.0]);

    // 4. Phase/group delay Hz & complex response helpers
    let delay = 5e-9_f64;
    let freqs_hz: Vec<f64> = (1..=32).map(|k| (k as f64) * 1e7).collect();
    let phase_deg: Vec<f64> = freqs_hz
        .iter()
        .map(|&f| {
            let p = -360.0 * f * delay;
            ((p + 180.0).rem_euclid(360.0)) - 180.0
        })
        .collect();

    let gd_deg = group_delay_deg_hz(&freqs_hz, &phase_deg, true).unwrap();
    for &t in &gd_deg {
        assert!((t - delay).abs() < 1e-18);
    }

    let resp: Vec<Complex64> = freqs_hz
        .iter()
        .map(|&f| {
            let (s, c) = (-2.0 * f * delay).sin_cos_pi();
            Complex64::new(c, s)
        })
        .collect();
    let gd_resp = group_delay_from_response(&freqs_hz, &resp).unwrap();
    for &t in &gd_resp {
        assert!((t - delay).abs() < 1e-18);
    }

    let unwrapped_rad: Vec<f64> = freqs_hz.iter().map(|&f| -TAU * f * delay).collect();
    let gd_rad = group_delay_hz(&freqs_hz, &unwrapped_rad).unwrap();
    for &t in &gd_rad {
        assert!((t - delay).abs() < 1e-18);
    }
}

#[test]
fn welch_plan_complex_psd_band_power_2d_conv_and_real_torus_plan() {
    use furrier_spectral::{RealTorusPlanNd, TorusConfigNd};

    // 1. WelchPlan + complex PSD + PsdReport band_power / integrated_rms / slope
    let fs = 4096.0_f64;
    let n = 2048usize;
    let f0 = 256.0_f64;
    let real_sig: Vec<f64> = (0..n)
        .map(|i| 2.0 * (TAU * f0 * (i as f64) / fs).cos())
        .collect();
    let complex_sig: Vec<Complex64> = real_sig.iter().map(|&x| Complex64::new(x, 0.0)).collect();

    let mut opts = WelchOptions::new(512);
    opts.sides = SpectrumSides::TwoSided;
    let plan = WelchPlan::<f64>::new(opts).unwrap();
    let rep_real = plan.welch(&real_sig, fs).unwrap();
    let rep_cplx = welch_complex(&complex_sig, fs, opts).unwrap();

    for (&a, &b) in rep_real.values.iter().zip(rep_cplx.values.iter()) {
        assert!(
            (a - b).abs() < 1e-12,
            "two-sided RFFT vs complex Welch mismatch"
        );
    }

    // Complex exponential exp(+i*2*pi*f0*t) has all energy at +f0, zero at -f0
    let iq: Vec<Complex64> = (0..512)
        .map(|i| {
            let ang = TAU * 64.0 * (i as f64) / 512.0;
            Complex64::new(ang.cos(), ang.sin())
        })
        .collect();

    let p_iq = periodogram_complex(
        &iq,
        512.0,
        Window::Rectangular,
        Detrend::None,
        SpectrumScaling::Power,
    )
    .unwrap();

    assert!((p_iq.values[64] - 1.0).abs() < 1e-12);
    assert!(p_iq.values[512 - 64] < 1e-24);

    // Band power on flat PSD = 3.0 V^2/Hz over [105, 605] Hz => 1500 V^2
    let flat = furrier_spectral::PsdReport {
        freqs: (0..=100).map(|k| (k as f64) * 10.0).collect(),
        values: vec![3.0_f64; 101],
        df: 10.0,
        enbw_hz: 10.0,
        segments: 1,
        nfft: 200,
        scaling: SpectrumScaling::Density,
        sides: SpectrumSides::OneSided,
    };

    assert!((flat.band_power(105.0, 605.0).unwrap() - 1500.0).abs() < 1e-12);
    assert!((flat.integrated_rms(105.0, 605.0).unwrap() - 1500.0_f64.sqrt()).abs() < 1e-12);

    // Exact Parseval for pure DC, pure Nyquist, two-sided Nyquist, and Power scaling!
    let dc_sig = vec![2.5_f64; 256];
    let dc_psd = periodogram(
        &dc_sig,
        fs,
        Window::Rectangular,
        Detrend::None,
        SpectrumScaling::Density,
        SpectrumSides::OneSided,
    )
    .unwrap();
    assert!((dc_psd.band_power(0.0, 0.5 * fs).unwrap() - 6.25).abs() < 1e-12);

    let nyq_sig: Vec<f64> = (0..256)
        .map(|i| if i % 2 == 0 { 2.0 } else { -2.0 })
        .collect();
    let nyq_one = periodogram(
        &nyq_sig,
        fs,
        Window::Rectangular,
        Detrend::None,
        SpectrumScaling::Density,
        SpectrumSides::OneSided,
    )
    .unwrap();
    assert!((nyq_one.band_power(0.0, 0.5 * fs).unwrap() - 4.0).abs() < 1e-12);

    let nyq_two = periodogram(
        &nyq_sig,
        fs,
        Window::Rectangular,
        Detrend::None,
        SpectrumScaling::Density,
        SpectrumSides::TwoSided,
    )
    .unwrap();
    assert!((nyq_two.band_power(-0.5 * fs, 0.5 * fs).unwrap() - 4.0).abs() < 1e-12);
    assert!((nyq_two.band_power(0.0, 0.5 * fs).unwrap() - 2.0).abs() < 1e-12);

    let dc_pwr = periodogram(
        &dc_sig,
        fs,
        Window::Rectangular,
        Detrend::None,
        SpectrumScaling::Power,
        SpectrumSides::OneSided,
    )
    .unwrap();
    assert!((dc_pwr.band_power(0.0, 0.5 * fs).unwrap() - 6.25).abs() < 1e-12);

    // Noise-shaping slope: PSD ~ f^4 => +40 dB/decade
    let shaped = furrier_spectral::PsdReport {
        freqs: (0..=512).map(|k| (k as f64) * 10.0).collect(),
        values: (0..=512).map(|k| ((k as f64) * 10.0).powi(4)).collect(),
        df: 10.0,
        enbw_hz: 10.0,
        segments: 1,
        nfft: 1024,
        scaling: SpectrumScaling::Density,
        sides: SpectrumSides::OneSided,
    };

    let slope = shaped
        .log_band_slope_db_per_decade(20.0, 2500.0, &[])
        .unwrap();
    assert!(
        (slope - 40.0).abs() < 1.0,
        "expected ~40 dB/dec, got {slope}"
    );

    // 2. FftConvolver, convolve_fft_2d, complex correlate/autocorrelate, hilbert_padded
    let kernel = [0.25_f64, 0.5, 0.25, -0.1, 0.05];
    let conv = FftConvolver::new(&kernel, Some(32)).unwrap();
    let y1 = conv.convolve(&real_sig[..120], ConvolveMode::Same).unwrap();
    let y2 = convolve_fft(&real_sig[..120], &kernel, ConvolveMode::Same).unwrap();

    for (&a, &b) in y1.iter().zip(y2.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    // 2D convolution oracle check
    let a2 = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
    let b2 = [0.5_f64, -1.0, 2.0, 0.25]; // 2x2
    let (c2, shape2) = convolve_fft_2d(&a2, (2, 3), &b2, (2, 2), ConvolveMode::Full).unwrap();
    assert_eq!(shape2, (3, 4));

    let mut ref2 = [0.0_f64; 12];
    for r1 in 0..2 {
        for c1 in 0..3 {
            for r2 in 0..2 {
                for c2i in 0..2 {
                    ref2[(r1 + r2) * 4 + (c1 + c2i)] += a2[r1 * 3 + c1] * b2[r2 * 2 + c2i];
                }
            }
        }
    }

    for (&g, &w) in c2.iter().zip(ref2.iter()) {
        assert!((g - w).abs() < 1e-12);
    }

    // Complex autocorrelation == complex cross-correlation with self
    let cc = correlate_fft_complex(&iq[..32], &iq[..32], ConvolveMode::Full).unwrap();
    let ac = autocorrelate_fft_complex(&iq[..32], ConvolveMode::Full).unwrap();

    for (&a, &b) in cc.iter().zip(ac.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    // hilbert_padded zero-pads to nfft
    let hp = hilbert_padded(&real_sig[..64], 128).unwrap();
    assert_eq!(hp.len(), 128);

    for (i, &v) in real_sig[..64].iter().enumerate() {
        assert!((hp[i].re - v).abs() < 1e-12);
    }

    // 3. ToneMetrics dBFS + band-limited OSR + fluent builders + two_tone_ip3
    let tm_opts = ToneMetricsOptions::coherent()
        .with_full_scale_pp(4.0) // full-scale amplitude = 2.0
        .with_freq_band(0.0, fs / 4.0);
    let tm = analyze_tone_spectrum(&real_sig[..1024], fs, tm_opts).unwrap();

    assert!((tm.fundamental_dbfs.unwrap()).abs() < 1e-9);
    assert_eq!(tm.spectrum_dbfs.len(), 513);

    let ip3 = two_tone_ip3(10.0, 10.0, -50.0, -52.0, -10.0);
    assert!((ip3.oip3_dbm - 40.0).abs() < 1e-12);
    assert!((ip3.iip3_dbm - 20.0).abs() < 1e-12);

    // 4. RealTorusPlan 1-tone and 2-tone (Box & Diamond) match full complex FftPlan2D oracle
    for config in [
        TorusConfig::one_tone(1e9, 5),
        TorusConfig::two_tone(1e9, 3, 1.01e9, 3, TorusTruncation::Box),
        TorusConfig::two_tone(1e9, 4, 1.05e9, 3, TorusTruncation::Diamond),
    ] {
        let torus = RealTorusPlan::<f64>::new(config).unwrap();
        let (s1, s2) = torus.grid_shape();
        let spec: Vec<Complex64> = (0..torus.num_tones())
            .map(|t| {
                if t == 0 {
                    Complex64::new(1.25, 0.0)
                } else {
                    let tf = t as f64;
                    Complex64::new((0.7 * tf).sin() * 0.3, (1.1 * tf).cos() * 0.25)
                }
            })
            .collect();

        let time_real = torus.ifft_real(&spec).unwrap();
        let recovered = torus.fft_real(&time_real).unwrap();

        for (a, b) in spec.iter().zip(recovered.iter()) {
            assert!((a - b).abs() < 1e-12, "RealTorusPlan roundtrip failed");
        }

        // Compare against full complex FftPlan2D reference
        let mut full = vec![Complex64::new(0.0, 0.0); s1 * s2];
        full[0] = spec[0];
        for (t, &(k1, k2)) in torus.tones().iter().enumerate().skip(1) {
            let m1 = k1.rem_euclid(s1 as i32) as usize;
            let m2 = k2.rem_euclid(s2 as i32) as usize;
            let c1 = (-k1).rem_euclid(s1 as i32) as usize;
            let c2 = (-k2).rem_euclid(s2 as i32) as usize;
            full[m1 * s2 + m2] = spec[t];
            full[c1 * s2 + c2] = spec[t].conj();
        }

        let cplan = FftPlan2D::<f64>::new(s1, s2).unwrap();
        cplan.inverse_in_place(&mut full).unwrap();

        for (got, want) in time_real.iter().zip(full.iter()) {
            assert!(want.im.abs() < 1e-12);
            assert!(
                (got - want.re).abs() < 1e-12,
                "RealTorusPlan vs complex FftPlan2D mismatch"
            );
        }
    }

    // 5. RealTorusPlanNd 1-tone, 2-tone parity, and 3-tone RF (LO + RF1 + RF2) round-trip + Parseval
    let t2_old = RealTorusPlan::<f64>::new(TorusConfig::two_tone(
        1e9,
        4,
        1.05e9,
        3,
        TorusTruncation::Diamond,
    ))
    .unwrap();
    let t2_nd = RealTorusPlanNd::<f64>::new(TorusConfigNd::new(
        vec![1e9, 1.05e9],
        vec![4, 3],
        TorusTruncation::Diamond,
    ))
    .unwrap();
    assert_eq!(t2_old.num_tones(), t2_nd.num_tones());
    assert_eq!(t2_old.freqs_hz(), t2_nd.freqs_hz());

    for trunc in [TorusTruncation::Box, TorusTruncation::Diamond] {
        let cfg3 = TorusConfigNd::new(vec![2.4e9, 2.41e9, 2.423e9], vec![2, 2, 2], trunc);
        let torus3 = RealTorusPlanNd::<f64>::new(cfg3).unwrap();
        assert_eq!(torus3.num_dims(), 3);
        assert_eq!(torus3.grid_shape().len(), 3);

        let spec3: Vec<Complex64> = (0..torus3.num_tones())
            .map(|t| {
                if t == 0 {
                    Complex64::new(0.75, 0.0)
                } else {
                    let tf = t as f64;
                    Complex64::new((0.37 * tf).sin() * 0.2, (0.61 * tf).cos() * 0.15)
                }
            })
            .collect();

        let time3 = torus3.ifft_real(&spec3).unwrap();
        let back3 = torus3.fft_real(&time3).unwrap();
        for (a, b) in spec3.iter().zip(back3.iter()) {
            assert!((a - b).abs() < 1e-12, "3-tone RealTorusPlanNd roundtrip");
        }

        // Parseval: mean(x^2) == |c_0|^2 + 2 * sum_{t>=1} |c_t|^2
        let e_time: f64 = time3.iter().map(|v| v * v).sum::<f64>() / (time3.len() as f64);
        let e_freq: f64 =
            spec3[0].norm_sqr() + 2.0 * spec3[1..].iter().map(|z| z.norm_sqr()).sum::<f64>();
        assert!(
            (e_time - e_freq).abs() / e_time.max(1e-30) < 1e-12,
            "3-tone Parseval mismatch: e_time={e_time}, e_freq={e_freq}"
        );
    }
}

#[test]
fn streaming_welch_stft_and_upols_convolver_match_offline_oracles() {
    use furrier_spectral::{PartitionedConvolver, StreamingIstft, StreamingStft, StreamingWelch};

    // 1. StreamingWelch across arbitrary irregular chunk sizes matches offline WelchPlan bit-closely
    let fs = 4096.0_f64;
    let sig: Vec<f64> = (0..1000)
        .map(|i| {
            let t = (i as f64) / fs;
            1.1 * (std::f64::consts::TAU * 320.0 * t).sin()
                + 0.45 * (std::f64::consts::TAU * 910.0 * t + 0.4).cos()
        })
        .collect();

    for &(overlap, sides) in &[
        (0usize, SpectrumSides::OneSided),
        (64, SpectrumSides::OneSided),
        (96, SpectrumSides::TwoSided),
    ] {
        let opts = WelchOptions::new(128)
            .with_overlap(overlap)
            .with_nfft(256)
            .with_detrend(Detrend::Linear)
            .with_window(Window::Hann)
            .with_sides(sides);

        let offline = WelchPlan::<f64>::new(opts)
            .unwrap()
            .welch(&sig, fs)
            .unwrap();
        let mut stream = StreamingWelch::<f64>::new(opts).unwrap();

        let chunk_sizes = [1usize, 7, 19, 130, 3, 41, 200, 17, 500];
        let mut pos = 0usize;
        let mut ci = 0usize;
        while pos < sig.len() {
            let len = chunk_sizes[ci % chunk_sizes.len()].min(sig.len() - pos);
            stream.push(&sig[pos..pos + len]).unwrap();
            pos += len;
            ci += 1;
        }

        let got = stream.finish(fs).unwrap();
        assert_eq!(got.segments, offline.segments);
        assert_eq!(got.freqs.len(), offline.freqs.len());

        for (a, b) in got.values.iter().zip(offline.values.iter()) {
            assert!(
                (a - b).abs() < 1e-12,
                "StreamingWelch mismatch (overlap={overlap}, sides={sides:?}): {a} vs {b}"
            );
        }
    }

    // 2. StreamingStft matches offline StftPlan frames and StreamingIstft reconstructs exactly
    for center in [true, false] {
        let stft_opts = StftOptions::new(64, 32)
            .with_window(Window::Hann)
            .with_center(center);
        let offline_plan = StftPlan::<f64>::new(stft_opts).unwrap();
        let offline_rep = offline_plan.stft(&sig, fs).unwrap();

        let mut s_stft = StreamingStft::<f64>::new(stft_opts).unwrap();
        let mut s_istft = StreamingIstft::<f64>::new(stft_opts).unwrap();
        let mut frames = Vec::new();
        let mut recon = Vec::new();

        for chunk in sig.chunks(29) {
            s_stft
                .push_with(chunk, |frame| {
                    frames.push(frame.to_vec());
                    s_istft.push_frame(frame, &mut recon).unwrap();
                })
                .unwrap();
        }

        s_stft
            .flush_with(|frame| {
                frames.push(frame.to_vec());
                s_istft.push_frame(frame, &mut recon).unwrap();
            })
            .unwrap();
        s_istft.flush(&mut recon);

        assert_eq!(frames.len(), offline_rep.num_frames);
        for (idx, frame) in frames.iter().enumerate() {
            let want = offline_rep.frame(idx);
            for (g, w) in frame.iter().zip(want.iter()) {
                assert!(
                    (*g - *w).norm() < 1e-12,
                    "StreamingStft mismatch frame={idx} center={center}"
                );
            }
        }

        if center {
            assert!(recon.len() >= sig.len());
            for (i, (&g, &w)) in recon[..sig.len()].iter().zip(sig.iter()).enumerate() {
                assert!(
                    (g - w).abs() < 1e-12,
                    "StreamingIstft mismatch at sample {i}: {g} vs {w}"
                );
            }
        }
    }

    // 3. PartitionedConvolver (UPOLS) across multi-partition kernels & irregular chunks vs convolve_fft
    let kernel: Vec<f64> = (0..137)
        .map(|i| ((-0.02 * (i as f64)).exp()) * ((i as f64) * 0.43).cos())
        .collect();
    let expected = convolve_fft(&sig, &kernel, ConvolveMode::Full).unwrap();

    for &block_size in &[16usize, 32, 45, 64] {
        let mut conv = PartitionedConvolver::<f64>::new(&kernel, block_size).unwrap();
        assert_eq!(conv.block_size(), block_size);
        assert_eq!(conv.num_partitions(), kernel.len().div_ceil(block_size));

        let mut got = Vec::new();
        for chunk in sig.chunks(23) {
            got.extend(conv.process_slice(chunk).unwrap());
        }
        got.extend(conv.flush().unwrap());

        assert_eq!(got.len(), expected.len());
        for (i, (&g, &w)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - w).abs() < 1e-11,
                "UPOLS mismatch (B={block_size}) at sample {i}: {g} vs {w}"
            );
        }
    }
}

#[test]
fn lomb_scargle_multitaper_cepstrum_resample_and_phase_noise() {
    use furrier_spectral::{
        LombScargleNorm, MultitaperOptions, complex_cepstrum, dpss, estimate_flicker_corner_hz,
        fractional_delay, integrate_ssb_rms_jitter_band_s, integrate_ssb_rms_jitter_s,
        lomb_scargle, minimum_phase_from_magnitude, multitaper_psd, real_cepstrum, resample_fft,
        resample_fft_complex, ssb_phase_noise_from_psd,
    };

    // 1. Lomb–Scargle on an unevenly sampled sinusoid recovers exact amplitude and Standard peak == 1
    let n_ls = 200usize;
    let times: Vec<f64> = (0..n_ls)
        .map(|i| (i as f64) * 0.002 + 0.00045 * ((i as f64) * 1.73).sin())
        .collect();
    let f_tone = 37.5_f64;
    let amp = 2.4_f64;
    let vals: Vec<f64> = times
        .iter()
        .map(|&t| 0.8 + amp * (std::f64::consts::TAU * f_tone * t - 0.6).cos())
        .collect();
    let query = [10.0_f64, 25.0, f_tone, 50.0, 80.0];

    let rep_std = lomb_scargle(&times, &vals, &query, true, LombScargleNorm::Standard).unwrap();
    assert!((rep_std.power[2] - 1.0).abs() < 1e-12);
    assert!(rep_std.power[0] < 0.05 && rep_std.power[4] < 0.05);

    let rep_amp = lomb_scargle(&times, &vals, &query, true, LombScargleNorm::Amplitude).unwrap();
    assert!((rep_amp.power[2] - amp).abs() / amp < 0.05);

    // 2. DPSS Slepian tapers: exact orthonormality, parity, monotone concentration ratios
    let slepian = dpss::<f64>(128, 3.5, 6).unwrap();
    assert_eq!(slepian.num_tapers, 6);
    assert!(slepian.concentrations[0] > 0.99999);
    for k in 1..6 {
        assert!(slepian.concentrations[k - 1] >= slepian.concentrations[k] - 1e-12);
    }

    for j in 0..6 {
        let vj = slepian.taper(j);
        for k in 0..6 {
            let vk = slepian.taper(k);
            let dot: f64 = vj.iter().zip(vk.iter()).map(|(a, b)| a * b).sum();
            let want = if j == k { 1.0 } else { 0.0 };
            assert!(
                (dot - want).abs() < 1e-11,
                "DPSS orthogonality ({j},{k}): dot={dot}"
            );
        }
    }

    // Multitaper PSD Parseval & tone peak recovery (adaptive and fixed-weight)
    let fs = 2048.0_f64;
    let mt_sig: Vec<f64> = (0..256)
        .map(|i| {
            let t = (i as f64) / fs;
            1.5 * (std::f64::consts::TAU * 256.0 * t).cos()
                + 0.4 * (std::f64::consts::TAU * 640.0 * t).sin()
        })
        .collect();
    let expected_var: f64 = mt_sig.iter().map(|v| v * v).sum::<f64>() / (mt_sig.len() as f64);

    for adaptive in [true, false] {
        let mt_rep = multitaper_psd(
            &mt_sig,
            fs,
            MultitaperOptions::new(3.5)
                .with_detrend(Detrend::None)
                .with_adaptive(adaptive),
        )
        .unwrap();
        let bp = mt_rep.band_power(0.0, 0.5 * fs).unwrap();
        assert!(
            (bp - expected_var).abs() / expected_var < 0.05,
            "multitaper Parseval (adaptive={adaptive}): got={bp}, expected={expected_var}"
        );
        let min_ratio = if adaptive { 1e4 } else { 1e2 };
        assert!(
            mt_rep.values[32] > mt_rep.values[10] * min_ratio,
            "multitaper dynamic range (adaptive={adaptive}): peak={}, floor={}",
            mt_rep.values[32],
            mt_rep.values[10]
        );
    }

    // 3. Cepstrum & minimum-phase causal impulse response reconstruction
    let n_mp = 128usize;
    let target_mag: Vec<f64> = (0..=n_mp / 2)
        .map(|k| {
            let w = (k as f64) / 10.0;
            1.0 / (1.0 + w * w * w * w).sqrt()
        })
        .collect();
    let h_min = minimum_phase_from_magnitude(&target_mag, n_mp).unwrap();
    let got_spec = furrier_core::rfft(&h_min).unwrap();
    for (k, (&want_m, z)) in target_mag.iter().zip(got_spec.iter()).enumerate() {
        let rel = (z.norm() - want_m).abs() / want_m.max(1e-6);
        assert!(
            rel < 1e-4,
            "minimum-phase magnitude mismatch at bin {k}: {rel:e}"
        );
    }

    // Minimum-phase energy is strongly front-loaded near n = 0
    let early_e: f64 = h_min[..16].iter().map(|v| v * v).sum();
    let total_e: f64 = h_min.iter().map(|v| v * v).sum();
    assert!(early_e / total_e > 0.99);

    // Real cepstrum echo peak & complex cepstrum delay estimation
    let mut echo = vec![0.0_f64; 128];
    echo[0] = 1.0;
    echo[12] = 0.4;
    let rc = real_cepstrum(&echo).unwrap();
    assert!((rc[12] - 0.2).abs() < 1e-11, "rc[12]={}", rc[12]);
    assert!((rc[128 - 12] - 0.2).abs() < 1e-11);
    assert!(rc[5].abs() < 1e-11);

    let mut delayed = vec![0.0_f64; 64];
    delayed[3] = 1.0;
    delayed[4] = 0.5;
    let (cc, ndelay) = complex_cepstrum(&delayed).unwrap();
    assert_eq!(ndelay, 3);
    assert!((cc[1] - 0.5).abs() < 1e-10);

    // 4. Bandlimited FFT resampling (real & complex) and fractional delay
    let n_orig = 64usize;
    let sig_band: Vec<f64> = (0..n_orig)
        .map(|i| {
            let x = (i as f64) / (n_orig as f64);
            (std::f64::consts::TAU * 3.0 * x).cos() + 0.5 * (std::f64::consts::TAU * 7.0 * x).sin()
        })
        .collect();
    let up = resample_fft(&sig_band, 192).unwrap();
    for (i, &got) in up.iter().enumerate() {
        let x = (i as f64) / 192.0;
        let want =
            (std::f64::consts::TAU * 3.0 * x).cos() + 0.5 * (std::f64::consts::TAU * 7.0 * x).sin();
        assert!((got - want).abs() < 1e-12, "resample_fft up i={i}");
    }

    let down = resample_fft(&up, 64).unwrap();
    for (g, w) in down.iter().zip(sig_band.iter()) {
        assert!((g - w).abs() < 1e-12);
    }

    let sig_c: Vec<Complex64> = (0..32)
        .map(|i| {
            let ph = std::f64::consts::TAU * 5.0 * (i as f64) / 32.0;
            Complex64::new(ph.cos(), ph.sin())
        })
        .collect();
    let up_c = resample_fft_complex(&sig_c, 96).unwrap();
    for (i, &got) in up_c.iter().enumerate() {
        let ph = std::f64::consts::TAU * 5.0 * (i as f64) / 96.0;
        let want = Complex64::new(ph.cos(), ph.sin());
        assert!((got - want).norm() < 1e-12);
    }

    let delay = 2.37_f64;
    let shifted = fractional_delay(&sig_band, delay).unwrap();
    for (i, &got) in shifted.iter().enumerate() {
        let x = ((i as f64) - delay) / (n_orig as f64);
        let want =
            (std::f64::consts::TAU * 3.0 * x).cos() + 0.5 * (std::f64::consts::TAU * 7.0 * x).sin();
        assert!((got - want).abs() < 1e-12, "fractional_delay i={i}");
    }

    // 5. Phase noise & integrated RMS jitter + flicker corner detection + PSD extraction
    let f_car = 1.0e9_f64;
    let offsets = [1e3_f64, 1e4, 1e5, 1e6, 1e7];
    // Pure 1/f (-10 dB/dec): S(f) = 1e-10 * (1e3 / f) => integral = 1e-7 * ln(1e7 / 1e3)
    let l_flicker: Vec<f64> = offsets
        .iter()
        .map(|&f| 10.0 * (1e-10 * (1e3 / f)).log10())
        .collect();
    let j_full = integrate_ssb_rms_jitter_s(&offsets, &l_flicker, f_car).unwrap();
    let j_want = (2.0 * 1e-7 * (1e7_f64 / 1e3_f64).ln()).sqrt() / (std::f64::consts::TAU * f_car);
    assert!((j_full - j_want).abs() / j_want < 1e-10);

    let j_band = integrate_ssb_rms_jitter_band_s(&offsets, &l_flicker, f_car, 1e4, 1e6).unwrap();
    let j_band_want =
        (2.0 * 1e-7 * (1e6_f64 / 1e4_f64).ln()).sqrt() / (std::f64::consts::TAU * f_car);
    assert!((j_band - j_band_want).abs() / j_band_want < 1e-10);

    // Leeson 1/f^3 + 1/f^2 curve with flicker corner at 100 kHz
    let fc_true = 1.0e5_f64;
    let pn_offsets: Vec<f64> = (0..=40)
        .map(|k| 10.0_f64.powf(3.0 + (k as f64) * 0.1))
        .collect();
    let pn_dbc: Vec<f64> = pn_offsets
        .iter()
        .map(|&df| {
            let l_lin = 1e-12 * (1.0e6 / df).powi(2) * (1.0 + fc_true / df);
            10.0 * l_lin.log10()
        })
        .collect();
    let fc_est = estimate_flicker_corner_hz(&pn_offsets, &pn_dbc).unwrap();
    assert!(
        (fc_est / fc_true - 1.0).abs() < 0.35,
        "flicker corner estimate {fc_est} too far from {fc_true}"
    );

    let pn_rep = ssb_phase_noise_from_psd(&mt_rep_for_pn(), 256.0, 1.0, 16.0, 200.0).unwrap();
    assert!(!pn_rep.offset_hz.is_empty());
    assert!(pn_rep.rms_jitter_s.is_some());
}

#[test]
fn lomb_scargle_fast_matches_exact_across_modes_and_scales_to_large_n() {
    use furrier_spectral::{
        LombScargleNorm, lomb_scargle, lomb_scargle_fast, lomb_scargle_fast_grid,
    };

    // Uneven timestamps with large DC offset + multi-tone content (non-zero t_min!)
    let times: Vec<f64> = (0..180)
        .map(|i| 10.0 + (i as f64) * 0.005 + 0.0014 * ((i as f64) * 1.93).sin())
        .collect();
    let values: Vec<f64> = times
        .iter()
        .map(|&t| {
            3.25 + 1.8 * (TAU * 17.5 * t + 0.6).cos()
                + 0.7 * (TAU * 43.2 * t - 0.9).sin()
                + 0.15 * (TAU * 71.0 * t).cos()
        })
        .collect();

    for fit_mean in [true, false] {
        for norm in [
            LombScargleNorm::Standard,
            LombScargleNorm::Psd,
            LombScargleNorm::Amplitude,
        ] {
            let fast = lomb_scargle_fast(&times, &values, 90.0, 4, fit_mean, norm).unwrap();
            let exact = lomb_scargle(&times, &values, &fast.freqs, fit_mean, norm).unwrap();

            assert_eq!(fast.freqs.len(), exact.freqs.len());
            assert!(fast.freqs.len() > 200);

            let max_ref = exact.power.iter().copied().fold(1.0_f64, f64::max);

            for (k, (&got, &want)) in fast.power.iter().zip(exact.power.iter()).enumerate() {
                let err = (got - want).abs() / max_ref;
                assert!(
                    err < 5e-5,
                    "lomb_scargle_fast mismatch (fit_mean={fit_mean}, norm={norm:?}, k={k}, f={}): got={got}, want={want}, rel_err={err:e}",
                    fast.freqs[k]
                );
            }
        }
    }

    // Explicit uniform grid including wrapped phases (`oversample = 1`, `df * span > 1`)
    let fast_grid =
        lomb_scargle_fast_grid(&times, &values, 1.5, 64, true, LombScargleNorm::Standard).unwrap();
    let exact_grid = lomb_scargle(
        &times,
        &values,
        &fast_grid.freqs,
        true,
        LombScargleNorm::Standard,
    )
    .unwrap();

    for (k, (&got, &want)) in fast_grid
        .power
        .iter()
        .zip(exact_grid.power.iter())
        .enumerate()
    {
        assert!(
            (got - want).abs() < 5e-5,
            "lomb_scargle_fast_grid wrap mismatch k={k}: got={got}, want={want}"
        );
    }

    // Large-N smoke test: 20,000 unevenly sampled points (would be ~10^9 ops in O(NM))
    let n_big = 20_000usize;
    let t_big: Vec<f64> = (0..n_big)
        .map(|i| (i as f64) * 0.0005 + 0.00012 * ((i as f64) * 2.17).sin())
        .collect();
    let y_big: Vec<f64> = t_big
        .iter()
        .map(|&t| -2.0 + 2.5 * (TAU * 137.4 * t + 0.2).cos())
        .collect();

    let rep_big =
        lomb_scargle_fast(&t_big, &y_big, 250.0, 4, true, LombScargleNorm::Amplitude).unwrap();
    let (peak_idx, &peak_amp) = rep_big
        .power
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();

    assert!((rep_big.freqs[peak_idx] - 137.4).abs() < 0.05);
    assert!((peak_amp - 2.5).abs() < 0.03, "peak_amp={peak_amp}");

    let exact_peak = lomb_scargle(
        &t_big,
        &y_big,
        &[rep_big.freqs[peak_idx]],
        true,
        LombScargleNorm::Amplitude,
    )
    .unwrap();
    assert!(
        (peak_amp - exact_peak.power[0]).abs() < 1e-4,
        "fast={peak_amp} exact={}",
        exact_peak.power[0]
    );
}

fn mt_rep_for_pn() -> PsdReport<f64> {
    let freqs: Vec<f64> = (0..=512).map(|k| (k as f64) * 2.0).collect();
    let values: Vec<f64> = freqs
        .iter()
        .map(|&f| {
            let df = (f - 256.0).abs().max(1.0);
            1e-8 / (df * df)
        })
        .collect();

    PsdReport {
        freqs,
        values,
        df: 2.0,
        enbw_hz: 2.0,
        segments: 1,
        nfft: 1024,
        scaling: SpectrumScaling::Density,
        sides: SpectrumSides::OneSided,
    }
}

#[test]
fn bessel_i0_and_i0e_within_two_ulp_across_zero_to_700() {
    use furrier_spectral::{bessel_i0, bessel_i0e};

    fn ulp_diff(a: f64, b: f64) -> u64 {
        assert!(a.is_finite() && b.is_finite() && a.signum() == b.signum());
        a.to_bits().abs_diff(b.to_bits())
    }

    // 60-digit exact reference values across [0, 712] including the x = 25 series/asymptotic boundary.
    let cases: &[(f64, f64, f64)] = &[
        (0.0, 1.0, 1.0),
        (0.5, 1.063_483_370_741_323_6, 6.450_352_704_491_501e-1),
        (1.0, 1.266_065_877_752_008_4, 4.657_596_075_936_404_4e-1),
        (3.75, 9.118_945_860_844_567, 2.144_570_512_300_487e-1),
        (10.0, 2.815_716_628_466_254_4e3, 1.278_333_371_634_286e-1),
        (20.0, 4.355_828_255_955_353e7, 8.978_031_188_482_602e-2),
        (24.99, 5.718_258_462_193_342e9, 8.021_298_506_517_069e-2),
        (25.0, 5.774_560_606_466_310_5e9, 8.019_677_354_743_67e-2),
        (25.01, 5.831_417_579_795_650_5e9, 8.018_057_185_729_624e-2),
        (50.0, 2.932_553_783_849_336e20, 5.656_162_664_745_419e-2),
        (100.0, 1.073_751_707_131_073_8e42, 3.994_437_929_909_668e-2),
        (250.0, 9.457_538_559_849_55e106, 2.524_396_938_705_475_4e-2),
        (500.0, 2.504_809_476_570_078e215, 1.784_570_650_015_317e-2),
        (
            700.0,
            1.529_593_347_671_873_7e302,
            1.508_129_565_153_135_8e-2,
        ),
        (709.0, 1.231_547_706_701_654e306, 1.498_523_542_988_994e-2),
        (
            712.0,
            2.468_411_057_762_752_3e307,
            1.495_362_096_217_763_4e-2,
        ),
    ];

    for &(x, want_i0, want_i0e) in cases {
        let got_i0 = bessel_i0(x);
        let got_i0e = bessel_i0e(x);

        let u_i0 = ulp_diff(got_i0, want_i0);
        let u_i0e = ulp_diff(got_i0e, want_i0e);

        assert!(
            u_i0 <= 2,
            "bessel_i0({x}): got={got_i0:.17e} want={want_i0:.17e} ulps={u_i0}"
        );
        assert!(
            u_i0e <= 2,
            "bessel_i0e({x}): got={got_i0e:.17e} want={want_i0e:.17e} ulps={u_i0e}"
        );

        // Even symmetry: I_0(-x) == I_0(x), I_0e(-x) == I_0e(x)
        assert_eq!(bessel_i0(-x).to_bits(), got_i0.to_bits());
        assert_eq!(bessel_i0e(-x).to_bits(), got_i0e.to_bits());
    }
}
