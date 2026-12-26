//! Verification suite for FR08 (`furrier-spectral`):
//! - 1D/2D `DWT`/`IDWT`, multi-level `wavedec`/`waverec`, undecimated `MODWT`/`IMODWT`,
//!   `CWT` (Morlet, Generalized Morse, Paul), synchrosqueezed STFT & reassigned spectrogram,
//! - Zero-alloc SOS biquad IIR filter design (Butterworth, Chebyshev1, Chebyshev2, Elliptic,
//!   Bessel) + `filtfilt`, Parks–McClellan Remez FIR, and polyphase rational resampler,
//! - Parametric Burg & Yule–Walker AR PSD and sub-Rayleigh MUSIC / ESPRIT super-resolution.

use std::f64::consts::TAU;

use broomstick_complex::Complex64;
use furrier_spectral::{
    BoundaryMode, CwtWavelet, FilterBand, IirDesign, PolyphaseResampler, RemezBand, SosFilter,
    WaveletFamily, ar_burg, ar_psd, ar_yule_walker, cwt, dwt_1d, dwt_2d, esprit, esprit_complex,
    idwt_1d, idwt_2d, imodwt_1d, modwt_1d, music_pseudospectrum, music_pseudospectrum_complex,
    reassigned_spectrogram, remez_fir, resample_poly, synchrosqueezed_stft, wavedec_1d, waverec_1d,
};

fn rel_l2(got: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());

    let diff: f64 = got
        .iter()
        .zip(expected)
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum();
    let norm: f64 = expected.iter().map(|&v| v * v).sum();

    diff.sqrt() / norm.sqrt().max(1e-30)
}

fn test_signal(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let t = (i as f64) / (n as f64);
            1.1 * (TAU * 3.0 * t + 0.2).sin() - 0.6 * (TAU * 11.5 * t - 0.7).cos()
                + 0.35 * (t - 0.5)
                + 0.4
        })
        .collect()
}

#[test]
fn wavelets_dwt_idwt_2d_multilevel_and_modwt_perfect_reconstruction() {
    let mut families = vec![WaveletFamily::Haar, WaveletFamily::BiorCdf97];
    for p in 1..=20 {
        families.push(WaveletFamily::Daubechies(p));
    }
    for p in 2..=10 {
        families.push(WaveletFamily::Symlet(p));
    }
    for p in 1..=5 {
        families.push(WaveletFamily::Coiflet(p));
    }

    // 1. 1D DWT / IDWT exact perfect reconstruction across ALL families, modes, even & odd lengths
    for &n in &[64usize, 63] {
        let sig = test_signal(n);

        for &family in &families {
            for mode in [
                BoundaryMode::Symmetric,
                BoundaryMode::Periodic,
                BoundaryMode::Zero,
            ] {
                let dwt = dwt_1d(&sig, family, mode).unwrap();
                let recon = idwt_1d(&dwt, family, mode).unwrap();
                let err = rel_l2(&recon, &sig);

                assert!(
                    err < 1e-12,
                    "1D DWT/IDWT reconstruction failed for {family:?} {mode:?} N={n}: err={err:.3e}"
                );
            }
        }
    }

    // 2. Multi-level 1D wavedec / waverec (3 levels)
    let sig96 = test_signal(96);
    for family in [
        WaveletFamily::Haar,
        WaveletFamily::Daubechies(4),
        WaveletFamily::Daubechies(12),
        WaveletFamily::Symlet(6),
        WaveletFamily::Coiflet(3),
        WaveletFamily::BiorCdf97,
    ] {
        for mode in [BoundaryMode::Symmetric, BoundaryMode::Periodic] {
            let dec = wavedec_1d(&sig96, family, mode, 3).unwrap();
            assert_eq!(dec.details.len(), 3);
            let recon = waverec_1d(&dec, family, mode).unwrap();
            let err = rel_l2(&recon, &sig96);
            assert!(
                err < 1e-12,
                "wavedec/waverec {family:?} {mode:?}: {err:.3e}"
            );
        }
    }

    // 3. 2D DWT / IDWT (even & odd shapes)
    for &(rows, cols) in &[(32usize, 40usize), (29, 35)] {
        let img = test_signal(rows * cols);
        for family in [
            WaveletFamily::Haar,
            WaveletFamily::Daubechies(4),
            WaveletFamily::Symlet(4),
            WaveletFamily::Coiflet(2),
            WaveletFamily::BiorCdf97,
        ] {
            for mode in [BoundaryMode::Symmetric, BoundaryMode::Periodic] {
                let d2 = dwt_2d(&img, (rows, cols), family, mode).unwrap();
                let recon = idwt_2d(&d2, family, mode).unwrap();
                let err = rel_l2(&recon, &img);
                assert!(
                    err < 1e-12,
                    "2D DWT/IDWT {family:?} {mode:?} {rows}x{cols}: err={err:.3e}"
                );
            }
        }
    }

    // 4. Undecimated MODWT / IMODWT: exact Parseval energy conservation & reconstruction
    let sig75 = test_signal(75);
    let orig_energy: f64 = sig75.iter().map(|v| v * v).sum();

    for family in [
        WaveletFamily::Haar,
        WaveletFamily::Daubechies(4),
        WaveletFamily::Symlet(6),
        WaveletFamily::Coiflet(3),
    ] {
        let m = modwt_1d(&sig75, family, 3).unwrap();
        assert_eq!(m.approx.len(), sig75.len());
        assert_eq!(m.details.len(), 3);

        let mut modwt_energy: f64 = m.approx.iter().map(|v| v * v).sum();
        for d in &m.details {
            assert_eq!(d.len(), sig75.len());
            modwt_energy += d.iter().map(|v| v * v).sum::<f64>();
        }
        assert!(
            (modwt_energy - orig_energy).abs() / orig_energy < 1e-12,
            "MODWT Parseval failed for {family:?}: {modwt_energy} vs {orig_energy}"
        );

        let recon = imodwt_1d(&m, family).unwrap();
        assert!(
            rel_l2(&recon, &sig75) < 1e-12,
            "IMODWT reconstruction failed for {family:?}"
        );
    }
}

#[test]
fn cwt_synchrosqueezed_stft_and_reassigned_spectrogram_track_frequencies() {
    let n = 512usize;
    let fs = 512.0_f64;
    let f_tone = 48.0_f64;
    let tone: Vec<f64> = (0..n)
        .map(|i| (TAU * f_tone * (i as f64) / fs).cos())
        .collect();

    // CWT peak scale tracks tone frequency across Morlet, Generalized Morse, and Paul wavelets
    let scales: Vec<f64> = (0..40)
        .map(|i| 2.0_f64.powf(1.5 + (i as f64) * 0.12))
        .collect();

    for wavelet in [
        CwtWavelet::Morlet { omega0: 6.0 },
        CwtWavelet::GeneralizedMorse {
            gamma: 3.0,
            beta: 20.0,
        },
        CwtWavelet::Paul { order: 4 },
    ] {
        let rep = cwt(&tone, &scales, fs, wavelet).unwrap();
        assert_eq!(rep.num_scales, scales.len());
        assert_eq!(rep.signal_len, n);

        // Evaluate interior time average power per scale
        let (best_s, _) = (0..rep.num_scales)
            .map(|s| {
                let row = rep.scale_row(s);
                let p: f64 = row[64..n - 64].iter().map(|z| z.norm_sqr()).sum();
                (s, p)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();

        let est_hz = rep.freqs_hz[best_s];
        assert!(
            (est_hz - f_tone).abs() / f_tone < 0.15,
            "CWT {wavelet:?} peak freq={est_hz:.2} Hz, expected {f_tone:.2} Hz"
        );
    }

    // Synchrosqueezed STFT sharpens a pure tone into a single bin compared to regular STFT
    let sst = synchrosqueezed_stft(&tone, fs, 64, 16, Some(128), 1e-6).unwrap();
    let mid = sst.num_frames / 2;
    let stft_row = sst.stft_frame(mid);
    let sst_row = sst.sst_frame(mid);

    let (peak_bin, _) = sst_row
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.norm_sqr().total_cmp(&b.1.norm_sqr()))
        .unwrap();
    assert!((sst.freqs[peak_bin] - f_tone).abs() <= fs / 128.0);

    let sst_total: f64 = sst_row.iter().map(|z| z.norm_sqr()).sum();
    let sst_peak_ratio = sst_row[peak_bin].norm_sqr() / sst_total.max(1e-30);
    let stft_total: f64 = stft_row.iter().map(|z| z.norm_sqr()).sum();
    let stft_peak_ratio = stft_row[peak_bin].norm_sqr() / stft_total.max(1e-30);

    assert!(
        sst_peak_ratio > stft_peak_ratio,
        "SST should concentrate energy sharper than STFT: sst={sst_peak_ratio:.3} vs stft={stft_peak_ratio:.3}"
    );

    // Reassigned spectrogram tracks tone ridge cleanly
    let reass = reassigned_spectrogram(&tone, fs, 64, 16, Some(128), 1e-6).unwrap();
    let r_mid = reass.frame(reass.num_frames / 2);
    let (r_peak, _) = r_mid
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    assert!((reass.freqs[r_peak] - f_tone).abs() <= fs / 128.0);
}

#[test]
fn iir_sos_all_five_families_filtfilt_remez_and_polyphase_resampler() {
    let fs = 1000.0_f64;

    // 1. Butterworth 4th-order lowpass: exact -3.0103 dB at cutoff, unity DC, strong stopband rejection
    let butter = SosFilter::<f64>::butterworth(4, FilterBand::Lowpass(150.0), fs).unwrap();
    let resp = butter.freqz(&[0.0, 150.0, 400.0], fs).unwrap();
    assert!((resp[0].norm() - 1.0).abs() < 1e-12);
    assert!((20.0 * resp[1].norm().log10() - (-3.0103)).abs() < 0.02);
    assert!(20.0 * resp[2].norm().log10() < -35.0);

    // 2. Chebyshev Type I (ripple = 1 dB): passband in [-1 dB, 0 dB], sharp roll-off
    let cheb1 = SosFilter::<f64>::chebyshev1(4, 1.0, FilterBand::Lowpass(150.0), fs).unwrap();
    let c1_pb: Vec<f64> = (0..=30).map(|i| (i as f64) * 5.0).collect();
    let c1_resp = cheb1.freqz(&c1_pb, fs).unwrap();
    for z in &c1_resp {
        let db = 20.0 * z.norm().log10();
        assert!((-1.05..=0.05).contains(&db), "Cheb1 passband db={db}");
    }
    let c1_sb = cheb1.freqz(&[350.0], fs).unwrap();
    assert!(20.0 * c1_sb[0].norm().log10() < -40.0);

    // 3. Chebyshev Type II (stopband >= 40 dB): unity DC, stopband <= -40 dB
    let cheb2 = SosFilter::<f64>::chebyshev2(4, 40.0, FilterBand::Lowpass(200.0), fs).unwrap();
    let c2_resp = cheb2.freqz(&[0.0, 50.0, 200.0, 300.0, 450.0], fs).unwrap();
    assert!((c2_resp[0].norm() - 1.0).abs() < 1e-12);
    assert!(20.0 * c2_resp[1].norm().log10() > -0.5);
    assert!(20.0 * c2_resp[2].norm().log10() <= -39.5);
    assert!(20.0 * c2_resp[3].norm().log10() <= -39.5);
    assert!(20.0 * c2_resp[4].norm().log10() <= -39.5);

    // 4. Elliptic (ripple = 0.5 dB, stopband = 50 dB): equiripple passband & stopband
    let ellip = SosFilter::<f64>::elliptic(5, 0.5, 50.0, FilterBand::Lowpass(180.0), fs).unwrap();
    let el_pb: Vec<f64> = (0..=36).map(|i| (i as f64) * 5.0).collect();
    for z in ellip.freqz(&el_pb, fs).unwrap() {
        let db = 20.0 * z.norm().log10();
        assert!((-0.55..=0.05).contains(&db), "Elliptic passband db={db}");
    }
    for &f_sb in &[250.0, 320.0, 420.0] {
        let db = 20.0 * ellip.freqz(&[f_sb], fs).unwrap()[0].norm().log10();
        assert!(db <= -49.0, "Elliptic stopband at {f_sb} Hz: db={db}");
    }

    // 5. Bessel + Highpass / Bandpass / Bandstop sanity
    let bessel = SosFilter::<f64>::bessel(4, FilterBand::Lowpass(150.0), fs).unwrap();
    let b_resp = bessel.freqz(&[0.0, 450.0], fs).unwrap();
    assert!((b_resp[0].norm() - 1.0).abs() < 1e-12);
    assert!(20.0 * b_resp[1].norm().log10() < -20.0);

    let hp = SosFilter::<f64>::design(IirDesign::Butterworth, 4, FilterBand::Highpass(200.0), fs)
        .unwrap();
    let hp_r = hp.freqz(&[0.0, 400.0], fs).unwrap();
    assert!(hp_r[0].norm() < 1e-12);
    assert!(hp_r[1].norm() > 0.99);

    let bp = SosFilter::<f64>::butterworth(
        3,
        FilterBand::Bandpass {
            low_hz: 120.0,
            high_hz: 260.0,
        },
        fs,
    )
    .unwrap();
    let bp_r = bp.freqz(&[10.0, 180.0, 450.0], fs).unwrap();
    assert!(bp_r[0].norm() < 1e-3);
    assert!(bp_r[1].norm() > 0.98);
    // Exact 3rd-order Butterworth bilinear bandpass magnitude at 450 Hz is ~1.228e-3 (-58.2 dB).
    assert!((bp_r[2].norm() - 1.228e-3).abs() < 5e-5);

    let bs = SosFilter::<f64>::butterworth(
        3,
        FilterBand::Bandstop {
            low_hz: 140.0,
            high_hz: 240.0,
        },
        fs,
    )
    .unwrap();
    let bs_r = bs.freqz(&[20.0, 185.0, 450.0], fs).unwrap();
    assert!(bs_r[0].norm() > 0.99);
    assert!(bs_r[1].norm() < 1e-3);
    assert!(bs_r[2].norm() > 0.99);

    // 6. Zero-phase filtfilt: exact DC passthrough + zero phase lag on passband tone
    let dc = vec![2.75_f64; 128];
    let dc_out = butter.filtfilt(&dc).unwrap();
    assert!(rel_l2(&dc_out, &dc) < 1e-12);

    let clean_low: Vec<f64> = (0..256)
        .map(|i| (TAU * 30.0 * (i as f64) / fs).cos())
        .collect();
    let noisy: Vec<f64> = clean_low
        .iter()
        .enumerate()
        .map(|(i, &v)| v + 0.8 * (TAU * 380.0 * (i as f64) / fs).sin())
        .collect();
    let filtered = butter.filtfilt(&noisy).unwrap();
    // Interior samples match clean low-frequency cosine with zero phase lag!
    assert!(rel_l2(&filtered[32..224], &clean_low[32..224]) < 2e-2);

    // 7. Parks-McClellan Remez FIR (odd Type-I and even Type-II linear-phase equiripple)
    let bands = [
        RemezBand {
            low_hz: 0.0,
            high_hz: 150.0,
            desired: 1.0,
            weight: 1.0,
        },
        RemezBand {
            low_hz: 250.0,
            high_hz: 500.0,
            desired: 0.0,
            weight: 1.0,
        },
    ];
    for &taps in &[31usize, 32] {
        let h = remez_fir::<f64>(taps, &bands, fs).unwrap();
        assert_eq!(h.len(), taps);

        // Exact Type-I/II linear-phase symmetry
        for k in 0..taps {
            assert!((h[k] - h[taps - 1 - k]).abs() < 1e-12);
        }

        // Check passband & stopband frequency response
        let eval_h = |f_hz: f64| -> f64 {
            let mut re = 0.0;
            let mut im = 0.0;
            for (k, &hk) in h.iter().enumerate() {
                let ang = TAU * f_hz * (k as f64) / fs;
                re += hk * ang.cos();
                im -= hk * ang.sin();
            }
            re.hypot(im)
        };

        for &f_pb in &[0.0, 50.0, 100.0, 145.0] {
            let mag = eval_h(f_pb);
            assert!(
                (mag - 1.0).abs() < 0.03,
                "Remez taps={taps} passband at {f_pb} Hz: mag={mag}"
            );
        }
        for &f_sb in &[255.0, 320.0, 420.0, 495.0] {
            let mag = eval_h(f_sb);
            assert!(
                mag < 0.03,
                "Remez taps={taps} stopband at {f_sb} Hz: mag={mag}"
            );
        }
    }

    // 8. Polyphase rational resampler (p / q)
    let resamp = PolyphaseResampler::<f64>::new(3, 2, 10, 5.0).unwrap();
    assert_eq!((resamp.up(), resamp.down()), (3, 2));

    let dc_in = vec![1.5_f64; 64];
    let mut dc_res = vec![0.0_f64; resamp.output_len(dc_in.len())];
    resamp.process_into(&dc_in, &mut dc_res).unwrap();
    assert!(rel_l2(&dc_res, &vec![1.5_f64; dc_res.len()]) < 1e-12);

    // Bandlimited sinusoid at f = 40 Hz, fs_in = 400 Hz -> fs_out = 600 Hz (3/2)
    let n_in = 160usize;
    let fs_in = 400.0_f64;
    let fs_out = 600.0_f64;
    let sin_in: Vec<f64> = (0..n_in)
        .map(|i| (TAU * 40.0 * (i as f64) / fs_in).cos())
        .collect();
    let sin_out = resample_poly(&sin_in, 3, 2).unwrap();
    let expected_out: Vec<f64> = (0..sin_out.len())
        .map(|i| (TAU * 40.0 * (i as f64) / fs_out).cos())
        .collect();
    assert!(
        rel_l2(
            &sin_out[24..sin_out.len() - 24],
            &expected_out[24..sin_out.len() - 24]
        ) < 2e-3
    );
}

#[test]
fn parametric_ar_and_sub_rayleigh_music_esprit_super_resolution() {
    let n = 64usize;
    let fs = 1000.0_f64;
    // Rayleigh resolution limit: df = fs / N = 15.625 Hz.
    // Place two tones ONLY 5.0 Hz apart (0.32 * Rayleigh bin spacing)!
    let f1 = 200.0_f64;
    let f2 = 205.0_f64;

    let real_sig: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / fs;
            (TAU * f1 * t + 0.3).cos() + 0.9 * (TAU * f2 * t - 0.5).cos()
        })
        .collect();

    let cplx_sig: Vec<Complex64> = (0..n)
        .map(|i| {
            let t = (i as f64) / fs;
            let a1 = TAU * f1 * t + 0.3;
            let a2 = TAU * f2 * t - 0.5;
            Complex64::new(a1.cos(), a1.sin()) + Complex64::new(a2.cos(), a2.sin()) * 0.9
        })
        .collect();

    // 1. ESPRIT (real & complex) resolves sub-Rayleigh tones to < 0.05 Hz!
    let esp_real = esprit(&real_sig, 2, Some(24), fs).unwrap();
    assert_eq!(esp_real.freqs_hz.len(), 2);
    assert!(
        (esp_real.freqs_hz[0] - f1).abs() < 0.05 && (esp_real.freqs_hz[1] - f2).abs() < 0.05,
        "Real ESPRIT failed sub-Rayleigh resolution: {:?}",
        esp_real.freqs_hz
    );

    let esp_cplx = esprit_complex(&cplx_sig, 2, Some(24), fs).unwrap();
    assert_eq!(esp_cplx.freqs_hz.len(), 2);
    assert!(
        (esp_cplx.freqs_hz[0] - f1).abs() < 0.05 && (esp_cplx.freqs_hz[1] - f2).abs() < 0.05,
        "Complex ESPRIT failed sub-Rayleigh resolution: {:?}",
        esp_cplx.freqs_hz
    );

    // 2. MUSIC (real & complex) resolves both sub-Rayleigh peaks sharply
    let grid: Vec<f64> = (0..=400).map(|i| 180.0 + (i as f64) * 0.1).collect();
    let mus_real = music_pseudospectrum(&real_sig, 2, Some(24), &grid, fs).unwrap();
    assert_eq!(mus_real.peak_freqs.len(), 2);
    assert!(
        (mus_real.peak_freqs[0] - f1).abs() < 0.25 && (mus_real.peak_freqs[1] - f2).abs() < 0.25,
        "Real MUSIC failed sub-Rayleigh resolution: {:?}",
        mus_real.peak_freqs
    );

    let mus_cplx = music_pseudospectrum_complex(&cplx_sig, 2, Some(24), &grid, fs).unwrap();
    assert_eq!(mus_cplx.peak_freqs.len(), 2);
    assert!(
        (mus_cplx.peak_freqs[0] - f1).abs() < 0.25 && (mus_cplx.peak_freqs[1] - f2).abs() < 0.25,
        "Complex MUSIC failed sub-Rayleigh resolution: {:?}",
        mus_cplx.peak_freqs
    );

    // 3. Burg & Yule-Walker AR PSD: minimum-phase stability (|k_m| < 1) + peak localization
    let ar_sig: Vec<f64> = (0..256)
        .map(|i| {
            let t = (i as f64) / fs;
            (TAU * 125.0 * t + 0.1).cos()
                + 0.7 * (TAU * 310.0 * t - 0.4).cos()
                + 0.02 * ((i as f64) * 1.73).sin()
        })
        .collect();
    let psd_freqs: Vec<f64> = (0..=500).map(|i| i as f64).collect();

    for model in [
        ar_burg(&ar_sig, 12).unwrap(),
        ar_yule_walker(&ar_sig, 12).unwrap(),
    ] {
        assert_eq!(model.order, 12);
        assert_eq!(model.coeffs.len(), 13);
        assert!((model.coeffs[0] - 1.0).abs() < 1e-12);
        assert!(model.variance > 0.0);
        assert!(model.reflection.iter().all(|&k| k.abs() < 1.0));

        let rep = ar_psd(&model, &psd_freqs, fs).unwrap();
        let (p1, _) = rep.psd[100..150]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let (p2, _) = rep.psd[280..340]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();

        assert!((psd_freqs[100 + p1] - 125.0).abs() <= 2.0);
        assert!((psd_freqs[280 + p2] - 310.0).abs() <= 2.0);
    }
}
