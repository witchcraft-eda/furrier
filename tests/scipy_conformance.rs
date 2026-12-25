//! Independent conformance suite validating `furrier-core` (DCT/DST I–IV, CZT/Zoom-FFT)
//! and `furrier-spectral` (windows, Slepian DPSS, Welch/CSD/coherence/tfestimate, STFT/ISTFT
//! with streaming, Lomb–Scargle exact & fast, Thomson multitaper PSD, Hilbert, cepstrum &
//! minimum-phase, Fourier resampling, 2D convolution, UPOLS `PartitionedConvolver`,
//! IEEE-1241 tone metrics with Nyquist harmonic folding, two-tone IP3, and SSB phase-noise
//! RMS jitter) against committed SciPy (`scipy.signal` / `scipy.fft`) reference vectors in
//! `tests/fixtures/scipy_vectors.json`.

use furrier::prelude::*;
use serde_json::Value;

const FIXTURE_JSON: &str = include_str!("fixtures/scipy_vectors.json");

fn load_fixture() -> Value {
    serde_json::from_str(FIXTURE_JSON).expect("valid scipy_vectors.json fixture")
}

fn as_f64_vec(val: &Value) -> Vec<f64> {
    val.as_array()
        .expect("JSON array")
        .iter()
        .map(|v| v.as_f64().expect("JSON f64"))
        .collect()
}

fn as_c64_vec(val: &Value) -> Vec<Complex64> {
    val.as_array()
        .expect("JSON complex array")
        .iter()
        .map(|pair| {
            let arr = pair.as_array().expect("JSON [re, im]");
            Complex64::new(
                arr[0].as_f64().expect("re f64"),
                arr[1].as_f64().expect("im f64"),
            )
        })
        .collect()
}

fn max_rel_err_f64(got: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());

    let norm = expected
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt()
        .max(1e-30);
    let diff = got
        .iter()
        .zip(expected)
        .map(|(&g, &e)| (g - e) * (g - e))
        .sum::<f64>()
        .sqrt();

    diff / norm
}

fn max_rel_err_c64(got: &[Complex64], expected: &[Complex64]) -> f64 {
    assert_eq!(got.len(), expected.len());

    let norm = expected
        .iter()
        .map(|z| z.norm_sqr())
        .sum::<f64>()
        .sqrt()
        .max(1e-30);
    let diff = got
        .iter()
        .zip(expected)
        .map(|(&g, &e)| (g - e).norm_sqr())
        .sum::<f64>()
        .sqrt();

    diff / norm
}

#[test]
fn scipy_dct_dst_types_1_to_4_and_czt_conformance() {
    let fx = load_fixture();
    let sec = &fx["dct_dst_czt"];
    let input = as_f64_vec(&sec["input"]);

    let dct_types = [
        (1, DctType::Type1),
        (2, DctType::Type2),
        (3, DctType::Type3),
        (4, DctType::Type4),
    ];
    let dst_types = [
        (1, DstType::Type1),
        (2, DstType::Type2),
        (3, DstType::Type3),
        (4, DstType::Type4),
    ];

    for (num, ty) in dct_types {
        for (norm_label, norm) in [("unnorm", DctNorm::Unnormalized), ("ortho", DctNorm::Ortho)] {
            let key = format!("type{num}_{norm_label}");
            let expected = as_f64_vec(&sec["dct"][&key]);
            let got = dct(&input, ty, norm).unwrap();

            let err = max_rel_err_f64(&got, &expected);
            assert!(err < 1e-12, "DCT {key} rel err = {err:.3e}");
        }
    }

    for (num, ty) in dst_types {
        for (norm_label, norm) in [("unnorm", DctNorm::Unnormalized), ("ortho", DctNorm::Ortho)] {
            let key = format!("type{num}_{norm_label}");
            let expected = as_f64_vec(&sec["dst"][&key]);
            let got = dst(&input, ty, norm).unwrap();

            let err = max_rel_err_f64(&got, &expected);
            assert!(err < 1e-12, "DST {key} rel err = {err:.3e}");
        }
    }

    // General off-unit-circle CZT conformance + unit-circle Zoom-FFT cross-check
    let czt_x = as_c64_vec(&sec["czt_x"]);
    let czt_m = sec["czt_m"].as_u64().unwrap() as usize;
    let w_arr = sec["czt_w"].as_array().unwrap();
    let a_arr = sec["czt_a"].as_array().unwrap();
    let w = Complex64::new(w_arr[0].as_f64().unwrap(), w_arr[1].as_f64().unwrap());
    let a = Complex64::new(a_arr[0].as_f64().unwrap(), a_arr[1].as_f64().unwrap());
    let expected_czt = as_c64_vec(&sec["czt_out"]);

    let got_czt = czt(&czt_x, czt_m, w, a).unwrap();
    let err_czt = max_rel_err_c64(&got_czt, &expected_czt);
    assert!(err_czt < 1e-12, "CZT rel err = {err_czt:.3e}");

    let zoom = zoom_fft(&czt_x, 12, 100.0, 400.0, 1000.0, true).unwrap();
    let freqs = zoom_fft_freqs(12, 100.0, 400.0, true).unwrap();
    assert_eq!(zoom.len(), freqs.len());

    for (k, &f_hz) in freqs.iter().enumerate() {
        let mut exact = Complex64::ZERO;
        for (n, &xn) in czt_x.iter().enumerate() {
            let (s, c) = (2.0 * (f_hz / 1000.0) * (n as f64)).sin_cos_pi();
            exact += xn * Complex64::new(c, -s);
        }

        assert!(
            (zoom[k] - exact).norm() < 1e-12,
            "zoom_fft mismatch at k={k}"
        );
    }
}

#[cfg(feature = "spectral")]
#[test]
fn scipy_windows_and_dpss_conformance() {
    let fx = load_fixture();

    for entry in fx["windows"].as_array().unwrap() {
        let kind = entry["kind"].as_str().unwrap();
        let param = entry["param"].as_f64();
        let len = entry["len"].as_u64().unwrap() as usize;
        let sym = if entry["symmetric"].as_bool().unwrap() {
            WindowSymmetry::Symmetric
        } else {
            WindowSymmetry::Periodic
        };

        let window = match kind {
            "rectangular" => Window::Rectangular,
            "hann" => Window::Hann,
            "hamming" => Window::Hamming,
            "blackman" => Window::Blackman,
            "blackman_harris4" => Window::BlackmanHarris4,
            "nuttall" => Window::Nuttall,
            "flat_top" => Window::FlatTop,
            "kaiser" => Window::Kaiser(param.unwrap()),
            "tukey" => Window::Tukey(param.unwrap()),
            "dolph_chebyshev" => Window::DolphChebyshev(param.unwrap()),
            other => panic!("unexpected window kind: {other}"),
        };

        let expected = as_f64_vec(&entry["weights"]);
        let got = WindowCoefficients::<f64>::generate(window, len, sym).unwrap();

        let err = max_rel_err_f64(got.as_slice(), &expected);
        assert!(
            err < 1e-12,
            "Window {kind}({param:?}) N={len} {sym:?} rel err = {err:.3e}"
        );
    }

    // Slepian DPSS tapers & concentration ratios
    let dpss_sec = &fx["dpss"];
    let len = dpss_sec["len"].as_u64().unwrap() as usize;
    let nw = dpss_sec["nw"].as_f64().unwrap();
    let kmax = dpss_sec["kmax"].as_u64().unwrap() as usize;
    let exp_ratios = as_f64_vec(&dpss_sec["concentrations"]);
    let exp_tapers = dpss_sec["tapers"].as_array().unwrap();

    let got_dpss = dpss::<f64>(len, nw, kmax).unwrap();
    assert_eq!(got_dpss.num_tapers, kmax);

    for k in 0..kmax {
        let ratio_err = (got_dpss.concentrations[k] - exp_ratios[k]).abs();
        assert!(
            ratio_err < 1e-11,
            "DPSS concentration k={k}: got={}, expected={}",
            got_dpss.concentrations[k],
            exp_ratios[k]
        );

        let exp_v = as_f64_vec(&exp_tapers[k]);
        let got_v = got_dpss.taper(k);

        // Eigenvectors are unique up to global sign; check aligned sign match.
        let dot: f64 = got_v.iter().zip(&exp_v).map(|(a, b)| a * b).sum();
        let sign = if dot >= 0.0 { 1.0 } else { -1.0 };
        let aligned: Vec<f64> = got_v.iter().map(|&v| v * sign).collect();

        let err = max_rel_err_f64(&aligned, &exp_v);
        assert!(err < 1e-10, "DPSS taper k={k} rel err = {err:.3e}");
    }
}

#[cfg(feature = "spectral")]
#[test]
fn scipy_welch_csd_coherence_tfestimate_conformance() {
    let fx = load_fixture();
    let sec = &fx["welch"];
    let fs = sec["fs"].as_f64().unwrap();
    let x = as_f64_vec(&sec["x"]);
    let y = as_f64_vec(&sec["y"]);

    for case in sec["cases"].as_array().unwrap() {
        let win = match case["window"].as_str().unwrap() {
            "hann" => Window::Hann,
            "hamming" => Window::Hamming,
            other => panic!("unexpected window {other}"),
        };
        let seg_len = case["segment_len"].as_u64().unwrap() as usize;
        let overlap = case["overlap"].as_u64().unwrap() as usize;
        let nfft = case["nfft"].as_u64().unwrap() as usize;
        let detrend = match case["detrend"].as_str().unwrap() {
            "none" => Detrend::None,
            "constant" => Detrend::Constant,
            "linear" => Detrend::Linear,
            other => panic!("unexpected detrend {other}"),
        };
        let scaling = match case["scaling"].as_str().unwrap() {
            "density" => SpectrumScaling::Density,
            "power" => SpectrumScaling::Power,
            other => panic!("unexpected scaling {other}"),
        };
        let sides = if case["one_sided"].as_bool().unwrap() {
            SpectrumSides::OneSided
        } else {
            SpectrumSides::TwoSided
        };

        let opts = WelchOptions::new(seg_len)
            .with_overlap(overlap)
            .with_nfft(nfft)
            .with_window(win)
            .with_detrend(detrend)
            .with_scaling(scaling)
            .with_sides(sides);

        let exp_freqs = as_f64_vec(&case["freqs"]);
        let exp_welch = as_f64_vec(&case["welch_x"]);
        let exp_csd = as_c64_vec(&case["csd_xy"]);
        let exp_coh = as_f64_vec(&case["coherence"]);
        let exp_tf = as_c64_vec(&case["tfestimate"]);

        let w_rep = welch(&x, fs, opts).unwrap();
        assert!(max_rel_err_f64(&w_rep.freqs, &exp_freqs) < 1e-13);
        assert!(max_rel_err_f64(&w_rep.values, &exp_welch) < 1e-12);

        let c_rep = csd(&x, &y, fs, opts).unwrap();
        assert!(max_rel_err_c64(&c_rep.values, &exp_csd) < 1e-12);

        let coh_rep = coherence(&x, &y, fs, opts).unwrap();
        assert!(max_rel_err_f64(&coh_rep.values, &exp_coh) < 1e-12);

        let tf_rep = tfestimate(&x, &y, fs, opts).unwrap();
        assert!(max_rel_err_c64(&tf_rep.response, &exp_tf) < 1e-11);
    }
}

#[cfg(feature = "spectral")]
#[test]
fn scipy_stft_istft_and_streaming_conformance() {
    let fx = load_fixture();
    let sec = &fx["stft"];
    let fs = sec["fs"].as_f64().unwrap();
    let sig = as_f64_vec(&sec["signal"]);
    let win_len = sec["window_len"].as_u64().unwrap() as usize;
    let hop_len = sec["hop_len"].as_u64().unwrap() as usize;
    let nfft = sec["nfft"].as_u64().unwrap() as usize;
    let center = sec["center"].as_bool().unwrap();
    let exp_frames = sec["frames"].as_array().unwrap();

    let opts = StftOptions::new(win_len, hop_len)
        .with_nfft(nfft)
        .with_window(Window::Hann)
        .with_center(center);
    let plan = StftPlan::<f64>::new(opts).unwrap();
    assert!(plan.check_cola());
    assert!(plan.check_nola());

    let rep = plan.stft(&sig, fs).unwrap();
    assert_eq!(rep.num_frames, exp_frames.len());

    for (f, exp_frame) in exp_frames.iter().enumerate() {
        let want = as_c64_vec(exp_frame);
        let err = max_rel_err_c64(rep.frame(f), &want);
        assert!(err < 1e-12, "STFT frame {f} rel err = {err:.3e}");
    }

    // Perfect WOLA/COLA inverse reconstruction
    let recon = plan.istft(&rep, Some(sig.len())).unwrap();
    assert!(max_rel_err_f64(&recon, &sig) < 1e-12);

    // Streaming STFT + Streaming ISTFT parity with batch centered STFT/ISTFT
    let mut s_stft = StreamingStft::<f64>::new(opts).unwrap();
    let mut s_istft = StreamingIstft::<f64>::new(opts).unwrap();
    let mut streamed_frames: Vec<Vec<Complex64>> = Vec::new();
    let mut streamed_out: Vec<f64> = Vec::new();

    for chunk in sig.chunks(11) {
        s_stft
            .push_with(chunk, |frame| {
                streamed_frames.push(frame.to_vec());
                s_istft.push_frame(frame, &mut streamed_out).unwrap();
            })
            .unwrap();
    }

    s_stft
        .flush_with(|frame| {
            streamed_frames.push(frame.to_vec());
            s_istft.push_frame(frame, &mut streamed_out).unwrap();
        })
        .unwrap();
    s_istft.flush(&mut streamed_out);

    assert_eq!(streamed_frames.len(), rep.num_frames);
    for (f, fr) in streamed_frames.iter().enumerate() {
        assert!(max_rel_err_c64(fr, rep.frame(f)) < 1e-12);
    }

    assert!(streamed_out.len() >= sig.len());
    assert!(max_rel_err_f64(&streamed_out[..sig.len()], &sig) < 1e-12);
}

#[cfg(feature = "spectral")]
#[test]
fn scipy_lomb_scargle_exact_fast_and_multitaper_conformance() {
    let fx = load_fixture();
    let sec = &fx["lomb_scargle"];
    let times = as_f64_vec(&sec["times"]);
    let values = as_f64_vec(&sec["values"]);
    let freqs = as_f64_vec(&sec["freqs"]);

    for (fit_mean, key) in [(false, "fit_mean_false"), (true, "fit_mean_true")] {
        for (norm, nkey) in [
            (LombScargleNorm::Psd, "psd"),
            (LombScargleNorm::Standard, "standard"),
            (LombScargleNorm::Amplitude, "amplitude"),
        ] {
            let expected = as_f64_vec(&sec[key][nkey]);
            let got = lomb_scargle(&times, &values, &freqs, fit_mean, norm).unwrap();

            let err = max_rel_err_f64(&got.power, &expected);
            assert!(
                err < 1e-12,
                "lomb_scargle fit_mean={fit_mean} {norm:?} rel err = {err:.3e}"
            );
        }
    }

    // Press-Rybicki fast Lomb-Scargle matches exact lomb_scargle across all norms
    for fit_mean in [false, true] {
        for norm in [
            LombScargleNorm::Standard,
            LombScargleNorm::Psd,
            LombScargleNorm::Amplitude,
        ] {
            let fast = lomb_scargle_fast(&times, &values, 50.0, 8, fit_mean, norm).unwrap();
            let exact = lomb_scargle(&times, &values, &fast.freqs, fit_mean, norm).unwrap();

            let err = max_rel_err_f64(&fast.power, &exact.power);
            assert!(
                err < 1e-4,
                "lomb_scargle_fast vs exact fit_mean={fit_mean} {norm:?}: err={err:.3e}"
            );
        }
    }

    // Thomson multitaper PSD (eigenvalue-weighted & adaptive): Parseval + pure tone accuracy
    let n = 256usize;
    let fs = 256.0_f64;
    let sig: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / fs;
            2.0 * (std::f64::consts::TAU * 32.0 * t + 0.25).cos()
        })
        .collect();
    let expected_ms = 2.0_f64; // A^2 / 2 = 4 / 2 = 2.0

    for adaptive in [false, true] {
        let mt_opts = MultitaperOptions::new(3.5)
            .with_detrend(Detrend::None)
            .with_scaling(SpectrumScaling::Density)
            .with_sides(SpectrumSides::OneSided)
            .with_adaptive(adaptive);
        let rep = multitaper_psd(&sig, fs, mt_opts).unwrap();
        let bp = rep.band_power(0.0, 0.5 * fs).unwrap();

        assert!(
            (bp - expected_ms).abs() / expected_ms < 2e-2,
            "multitaper_psd adaptive={adaptive} Parseval mismatch: got={bp}, expected={expected_ms}"
        );

        let (peak_idx, _) = rep
            .values
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert_eq!(peak_idx, 32);
    }
}

#[cfg(feature = "spectral")]
#[test]
fn scipy_hilbert_cepstrum_resample_conv2d_and_upols_conformance() {
    let fx = load_fixture();
    let sec = &fx["transforms_spectral"];

    // Hilbert even & odd
    let h_even_in = as_f64_vec(&sec["hilbert_even_in"]);
    let h_even_exp = as_c64_vec(&sec["hilbert_even_out"]);
    let h_even_got = hilbert(&h_even_in).unwrap();
    assert!(max_rel_err_c64(&h_even_got, &h_even_exp) < 1e-12);

    let h_odd_in = as_f64_vec(&sec["hilbert_odd_in"]);
    let h_odd_exp = as_c64_vec(&sec["hilbert_odd_out"]);
    let h_odd_got = hilbert(&h_odd_in).unwrap();
    assert!(max_rel_err_c64(&h_odd_got, &h_odd_exp) < 1e-12);

    // Bandlimited Fourier resampling (upsample & downsample with Nyquist splitting)
    let rs_in = as_f64_vec(&sec["resample_in"]);
    let rs_up_exp = as_f64_vec(&sec["resample_up_48"]);
    let rs_dn_exp = as_f64_vec(&sec["resample_down_20"]);
    assert!(max_rel_err_f64(&resample_fft(&rs_in, 48).unwrap(), &rs_up_exp) < 1e-12);
    assert!(max_rel_err_f64(&resample_fft(&rs_in, 20).unwrap(), &rs_dn_exp) < 1e-12);

    // Real cepstrum, complex cepstrum, and minimum-phase reconstruction
    let ceps_in = as_f64_vec(&sec["real_cepstrum_in"]);
    let ceps_exp = as_f64_vec(&sec["real_cepstrum_out"]);
    let ceps_got = real_cepstrum(&ceps_in).unwrap();
    assert!(max_rel_err_f64(&ceps_got, &ceps_exp) < 1e-12);

    // Delayed minimum-phase sequence -> complex_cepstrum detects ndelay == 3
    let mut delayed = vec![0.0_f64; ceps_in.len()];
    delayed[3..].copy_from_slice(&ceps_in[..ceps_in.len() - 3]);
    let (cceps, ndelay) = complex_cepstrum(&delayed).unwrap();
    assert_eq!(ndelay, 3);
    assert!((cceps[0] - ceps_got[0]).abs() < 1e-11);

    let mp_mag = as_f64_vec(&sec["min_phase_mag"]);
    let mp_len = sec["min_phase_len"].as_u64().unwrap() as usize;
    let mp_exp = as_f64_vec(&sec["min_phase_ir"]);
    let mp_got = minimum_phase_from_magnitude(&mp_mag, mp_len).unwrap();
    assert!(max_rel_err_f64(&mp_got, &mp_exp) < 1e-12);

    // 2D convolution
    let a2 = as_f64_vec(&sec["conv2d_a"]);
    let a_sh = sec["conv2d_a_shape"].as_array().unwrap();
    let ar = a_sh[0].as_u64().unwrap() as usize;
    let ac = a_sh[1].as_u64().unwrap() as usize;

    let b2 = as_f64_vec(&sec["conv2d_b"]);
    let b_sh = sec["conv2d_b_shape"].as_array().unwrap();
    let br = b_sh[0].as_u64().unwrap() as usize;
    let bc = b_sh[1].as_u64().unwrap() as usize;

    let conv2_exp = as_f64_vec(&sec["conv2d_full"]);
    let (conv2_got, out_shape) =
        convolve_fft_2d(&a2, (ar, ac), &b2, (br, bc), ConvolveMode::Full).unwrap();
    assert_eq!(out_shape, (ar + br - 1, ac + bc - 1));
    assert!(max_rel_err_f64(&conv2_got, &conv2_exp) < 1e-12);

    // UPOLS PartitionedConvolver streaming convolution matches full FFT convolution
    let mut sig_stream = vec![0.0_f64; 192];
    for (i, s) in sig_stream.iter_mut().enumerate().take(128) {
        *s = (0.17 * (i as f64)).sin() + 0.4 * (0.43 * (i as f64)).cos();
    }
    let ir: Vec<f64> = (0..55)
        .map(|k| (-0.08 * (k as f64)).exp() * (0.29 * (k as f64)).cos())
        .collect();
    let ref_full = convolve_fft(&sig_stream[..128], &ir, ConvolveMode::Full).unwrap();

    for block_size in [16usize, 32, 64] {
        let mut upols = PartitionedConvolver::<f64>::new(&ir, block_size).unwrap();
        let mut streamed = vec![0.0_f64; sig_stream.len()];

        for (in_blk, out_blk) in sig_stream
            .chunks_exact(block_size)
            .zip(streamed.chunks_exact_mut(block_size))
        {
            upols.process_block(in_blk, out_blk).unwrap();
        }

        let check_len = ref_full.len().min(streamed.len());
        assert!(
            max_rel_err_f64(&streamed[..check_len], &ref_full[..check_len]) < 1e-12,
            "PartitionedConvolver block_size={block_size} mismatch"
        );
    }
}

#[cfg(feature = "spectral")]
#[test]
fn scipy_ieee1241_nyquist_folding_ip3_and_phase_noise_conformance() {
    let fx = load_fixture();
    let sec = &fx["rf_metrics"];

    let fs_adc = sec["fs_adc"].as_f64().unwrap();
    let adc_sig = as_f64_vec(&sec["adc_signal"]);
    let exp_fund_bin = sec["expected_fund_bin"].as_u64().unwrap() as usize;
    let exp_hbins: Vec<usize> = sec["expected_harmonic_bins"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();

    let metrics = analyze_tone_spectrum(&adc_sig, fs_adc, ToneMetricsOptions::coherent()).unwrap();

    assert_eq!(metrics.fundamental_bin, exp_fund_bin);
    assert_eq!(metrics.harmonic_bins, exp_hbins);
    assert!((metrics.thd_db - sec["expected_thd_db"].as_f64().unwrap()).abs() < 1e-8);
    assert!((metrics.snr_db - sec["expected_snr_db"].as_f64().unwrap()).abs() < 1e-8);
    assert!((metrics.sinad_db - sec["expected_sinad_db"].as_f64().unwrap()).abs() < 1e-8);
    assert!((metrics.enob - sec["expected_enob"].as_f64().unwrap()).abs() < 1e-8);
    assert!((metrics.sfdr_db - sec["expected_sfdr_db"].as_f64().unwrap()).abs() < 1e-8);

    // Two-tone IP3
    let ip3_in = as_f64_vec(&sec["ip3_inputs"]);
    let ip3 = two_tone_ip3(ip3_in[0], ip3_in[1], ip3_in[2], ip3_in[3], ip3_in[4]);
    let ip3_exp = &sec["ip3_expected"];

    assert!((ip3.pout_dbm - ip3_exp["pout_dbm"].as_f64().unwrap()).abs() < 1e-12);
    assert!((ip3.im3_dbm - ip3_exp["im3_dbm"].as_f64().unwrap()).abs() < 1e-12);
    assert!((ip3.im3_dbc - ip3_exp["im3_dbc"].as_f64().unwrap()).abs() < 1e-12);
    assert!((ip3.oip3_dbm - ip3_exp["oip3_dbm"].as_f64().unwrap()).abs() < 1e-12);
    assert!((ip3.iip3_dbm - ip3_exp["iip3_dbm"].as_f64().unwrap()).abs() < 1e-12);

    // SSB Phase-Noise RMS Jitter (full band + sub-band consistency)
    let pn_offsets = as_f64_vec(&sec["phase_noise_offsets_hz"]);
    let pn_dbc = as_f64_vec(&sec["phase_noise_dbc_hz"]);
    let carrier_hz = sec["phase_noise_carrier_hz"].as_f64().unwrap();
    let exp_jitter = sec["expected_rms_jitter_s"].as_f64().unwrap();

    let got_jitter = integrate_ssb_rms_jitter_s(&pn_offsets, &pn_dbc, carrier_hz).unwrap();
    assert!(
        (got_jitter - exp_jitter).abs() / exp_jitter < 1e-10,
        "SSB jitter mismatch: got={got_jitter:.6e}, expected={exp_jitter:.6e}"
    );

    let got_band =
        integrate_ssb_rms_jitter_band_s(&pn_offsets, &pn_dbc, carrier_hz, 1e3, 1e6).unwrap();
    assert!((got_band - got_jitter).abs() / got_jitter < 1e-12);
}
