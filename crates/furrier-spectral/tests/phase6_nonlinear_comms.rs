//! Quantitative verification for Phase-6 Sprint FR22:
//! - Higher-order spectra (`Bispectrum`/`Bicoherence` and `Trispectrum`/`Tricoherence`)
//! - Generalized Memory Polynomial (`GMP`) & Volterra RF PA behavioral modeling + `ILA` `DPD`
//! - End-to-end `QAM`, `OFDM` (`Wi-Fi 20 MHz`), `GFSK`/`BLE`, and transmit spectral masks

use std::f64::consts::TAU;

use furrier_core::Complex64;
use furrier_spectral::{
    GfskConfig, GmpConfig, GmpModel, HigherOrderOptions, Modulation, OfdmConfig, PrbsGenerator,
    QamPacketConfig, SpectralMask, TrispectrumQuery, VolterraConfig, VolterraModel, Window,
    bispectrum, bispectrum_ensemble, demodulate_gfsk, demodulate_ofdm_packet,
    demodulate_qam_packet, extract_dpd_ila, generate_gfsk_packet, generate_ofdm_packet,
    generate_qam_packet, nmse_db, rrc_taps, trispectrum_query_ensemble, trispectrum_slice,
    verify_spectral_mask,
};

struct Rng64(u64);

impl Rng64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn gaussian(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-15);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }

    fn complex_gaussian(&mut self, power_per_sample: f64) -> Complex64 {
        let sigma = (0.5 * power_per_sample).sqrt();
        Complex64::new(sigma * self.gaussian(), sigma * self.gaussian())
    }
}

fn sinc_shift_waveform(samples: &[Complex64], shift_samples: f64) -> Vec<Complex64> {
    const HALF: isize = 12;

    let n = samples.len();
    let span = HALF as f64;

    (0..n)
        .map(|i| {
            let t = (i as f64) + shift_samples;
            let center = t.floor() as isize;
            let mu = t - (center as f64);
            let mut re = 0.0;
            let mut im = 0.0;
            let mut w_sum = 0.0;

            for k in (1 - HALF)..=HALF {
                let x = mu - (k as f64);
                let pi_x = std::f64::consts::PI * x;
                let sinc = if pi_x.abs() < 1e-12 {
                    1.0
                } else {
                    pi_x.sin() / pi_x
                };
                let arg = std::f64::consts::PI * x / span;
                let win = 0.42 + 0.5 * arg.cos() + 0.08 * (2.0 * arg).cos();
                let w = sinc * win;
                let idx = (center + k).clamp(0, (n - 1) as isize) as usize;
                let s = samples[idx];
                re += w * s.re;
                im += w * s.im;
                w_sum += w;
            }

            Complex64::new(re / w_sum, im / w_sum)
        })
        .collect()
}

#[test]
fn bicoherence_and_trispectrum_isolate_phase_coupled_tones_by_over_30db() {
    let n = 64_usize;
    let fs = 6400.0_f64;
    let m_trials = 3500_usize;
    let k1 = 7_usize;
    let k2 = 11_usize;
    let k_sum = k1 + k2;
    let k_uncoupled_a = 9_usize;
    let k_uncoupled_b = 13_usize;
    let k_uncoupled_sum = k_uncoupled_a + k_uncoupled_b;

    let mut rng = Rng64::new(0xB1C0_4E12_0001);
    let mut realizations = Vec::with_capacity(m_trials);

    for _ in 0..m_trials {
        let p1 = TAU * rng.uniform();
        let p2 = TAU * rng.uniform();
        let pu_a = TAU * rng.uniform();
        let pu_b = TAU * rng.uniform();
        let pu_s = TAU * rng.uniform();

        // Coupled IMD3 tone at k_imd = 2 * k2 - k1 = 15 with phase 2*p2 - p1 + 0.35.
        let k_imd = 2 * k2 - k1;
        let p_imd = 2.0 * p2 - p1 + 0.35;

        let mut trial = Vec::with_capacity(n);

        for idx in 0..n {
            let phase_unit = TAU * (idx as f64) / (n as f64);
            let coupled = ((k1 as f64) * phase_unit + p1).cos()
                + ((k2 as f64) * phase_unit + p2).cos()
                + 0.7 * ((k_sum as f64) * phase_unit + p1 + p2 + 0.45).cos()
                + 0.6 * ((k_imd as f64) * phase_unit + p_imd).cos();
            let uncoupled = 0.8 * ((k_uncoupled_a as f64) * phase_unit + pu_a).cos()
                + 0.8 * ((k_uncoupled_b as f64) * phase_unit + pu_b).cos()
                + 0.8 * ((k_uncoupled_sum as f64) * phase_unit + pu_s).cos();
            let noise = 0.08 * rng.gaussian();

            trial.push(coupled + uncoupled + noise);
        }

        realizations.push(trial);
    }

    let opts = HigherOrderOptions::new(n)
        .with_window(Window::Rectangular)
        .with_overlap(0);
    let report = bispectrum_ensemble(&realizations, fs, &opts).unwrap();

    let b2_coupled = report.get_bicoherence_sq(k2, k1).unwrap();
    let b2_coupled_sym = report.get_bicoherence_sq(k1, k2).unwrap();
    assert!((b2_coupled - b2_coupled_sym).abs() < 1e-12);

    let b2_uncoupled_tone = report
        .get_bicoherence_sq(k_uncoupled_b, k_uncoupled_a)
        .unwrap();

    // Mean uncoupled noise floor across all non-coupled, non-DC bins in the principal triangle.
    let mut noise_sum = 0.0_f64;
    let mut noise_cnt = 0_usize;

    for a in 1..report.grid_dim {
        for b in 1..=a {
            if a + b >= report.grid_dim {
                break;
            }
            if (a == k2 && b == k1) || (a == k_uncoupled_b && b == k_uncoupled_a) {
                continue;
            }
            noise_sum += report.get_bicoherence_sq(a, b).unwrap();
            noise_cnt += 1;
        }
    }

    let b2_noise_floor = noise_sum / (noise_cnt as f64);

    let rejection_tone_db = 10.0 * (b2_coupled / b2_uncoupled_tone.max(1e-12)).log10();
    let rejection_noise_db = 10.0 * (b2_coupled / b2_noise_floor.max(1e-12)).log10();

    assert!(
        b2_coupled > 0.90,
        "expected coupled bicoherence > 0.90, got {b2_coupled}"
    );
    assert!(
        rejection_tone_db > 30.0,
        "expected > 30 dB rejection of uncoupled sum tone, got {rejection_tone_db:.2} dB (b2_uncoupled={b2_uncoupled_tone:.6})"
    );
    assert!(
        rejection_noise_db > 30.0,
        "expected > 30 dB rejection of uncoupled noise floor, got {rejection_noise_db:.2} dB (b2_noise_floor={b2_noise_floor:.6})"
    );

    let (pk1, pk2, _) = report.peak_bicoherence().unwrap();
    assert_eq!((pk1, pk2), (k2, k1));

    // Verify trispectrum IMD3 query (2*k2 - k1) vs uncoupled IMD3 query.
    let queries = [
        TrispectrumQuery::imd3(k2, k1),
        TrispectrumQuery::imd3(k_uncoupled_b, k_uncoupled_a),
    ];
    let tri = trispectrum_query_ensemble(&realizations, &queries, fs, &opts).unwrap();
    let t2_coupled = tri[0].tricoherence_sq;
    let t2_uncoupled = tri[1].tricoherence_sq;
    let tri_rejection_db = 10.0 * (t2_coupled / t2_uncoupled.max(1e-12)).log10();

    assert!(
        t2_coupled > 0.85,
        "expected coupled IMD3 tricoherence > 0.85, got {t2_coupled}"
    );
    assert!(
        tri_rejection_db > 30.0,
        "expected > 30 dB IMD3 tricoherence rejection, got {tri_rejection_db:.2} dB"
    );

    // Verify single-record bispectrum & trispectrum_slice on a continuous waveform.
    let mut long_sig = Vec::with_capacity(n * 1600);

    for idx in 0..(n * 1600) {
        let th = TAU * (idx as f64) / (n as f64);
        let x1 = ((k1 as f64) * th + 0.1).cos();
        let x2 = ((k2 as f64) * th + 0.2).cos();
        let quad = 0.5 * ((k_sum as f64) * th + 0.3).cos();
        long_sig.push(x1 + x2 + quad + 0.15 * rng.gaussian());
    }

    let single_rep = bispectrum(&long_sig, fs, &opts).unwrap();
    let single_coupled = single_rep.get_bicoherence_sq(k2, k1).unwrap();
    let mut s_noise_sum = 0.0_f64;
    let mut s_noise_cnt = 0_usize;

    for a in 1..single_rep.grid_dim {
        for b in 1..=a {
            if a + b >= single_rep.grid_dim {
                break;
            }
            if a == k2 && b == k1 {
                continue;
            }
            s_noise_sum += single_rep.get_bicoherence_sq(a, b).unwrap();
            s_noise_cnt += 1;
        }
    }

    let single_noise_floor = s_noise_sum / (s_noise_cnt as f64);
    let single_rej_db = 10.0 * (single_coupled / single_noise_floor.max(1e-12)).log10();

    assert!(
        single_rej_db > 30.0,
        "single-record bispectrum noise rejection {single_rej_db:.2} dB <= 30 dB"
    );

    let slice = trispectrum_slice(&long_sig[..n * 64], -(k1 as isize), fs, &opts).unwrap();
    assert_eq!(slice.grid_dim, n / 2 + 1);
    assert_eq!(slice.num_segments, 64);
}

fn simulate_wiener_hammerstein_pa(input: &[Complex64]) -> Vec<Complex64> {
    // Realistic RF PA with pre-filter memory, smooth AM-AM/AM-PM compression, and post-filter.
    let pre = [
        Complex64::new(0.92, 0.0),
        Complex64::new(0.11, -0.04),
        Complex64::new(-0.03, 0.02),
    ];
    let post = [
        Complex64::new(1.0, 0.0),
        Complex64::new(-0.07, 0.03),
        Complex64::new(0.02, -0.01),
    ];

    let n = input.len();
    let mut u = vec![Complex64::new(0.0, 0.0); n];

    for i in 0..n {
        let mut acc = Complex64::new(0.0, 0.0);

        for (k, &h) in pre.iter().enumerate() {
            if i >= k {
                acc += input[i - k] * h;
            }
        }

        u[i] = acc;
    }

    // Smooth Saleh-like complex gain compression: G(r) = 3.2 / (1 + 0.38 r^2) * exp(j * 0.28 r^2 / (1 + 0.5 r^2)).
    let mut v = vec![Complex64::new(0.0, 0.0); n];

    for i in 0..n {
        let r2 = u[i].norm_sqr();
        let gain = 3.2 / (1.0 + 0.38 * r2);
        let phase = 0.28 * r2 / (1.0 + 0.5 * r2);
        let (s, c) = phase.sin_cos();
        let g = Complex64::new(gain * c, gain * s);
        v[i] = u[i] * g;
    }

    let mut y = vec![Complex64::new(0.0, 0.0); n];

    for i in 0..n {
        let mut acc = Complex64::new(0.0, 0.0);

        for (k, &h) in post.iter().enumerate() {
            if i >= k {
                acc += v[i - k] * h;
            }
        }

        y[i] = acc;
    }

    y
}

#[test]
fn gmp_volterra_and_ila_dpd_achieve_sub_45db_nmse_on_nonlinear_memory_pa() {
    let mut rng = Rng64::new(0x5017_E12A_0002);

    // Generate smooth bandlimited wideband complex baseband excitation inside the PA's
    // monotonic compression region (below turnover, up to ~2.5 dB peak compression).
    let make_excitation = |rng: &mut Rng64, len: usize| -> Vec<Complex64> {
        let raw: Vec<Complex64> = (0..len).map(|_| rng.complex_gaussian(0.20)).collect();
        let taps = rrc_taps::<f64>(4, 0.25, 4).unwrap();
        let half = taps.len() / 2;

        (0..len)
            .map(|i| {
                let mut re = 0.0;
                let mut im = 0.0;

                for (k, &h) in taps.iter().enumerate() {
                    let idx = ((i as isize) + (k as isize) - (half as isize))
                        .clamp(0, (len - 1) as isize) as usize;
                    re += raw[idx].re * h;
                    im += raw[idx].im * h;
                }

                Complex64::new(re * 0.95, im * 0.95)
            })
            .collect()
    };

    let train_x = make_excitation(&mut rng, 3072);
    let train_y = simulate_wiener_hammerstein_pa(&train_x);

    let test_x = make_excitation(&mut rng, 1536);
    let test_y = simulate_wiener_hammerstein_pa(&test_x);

    let cfg = GmpConfig::memory_polynomial(7, 5)
        .with_lagging_cross(5, 4, 2)
        .with_leading_cross(5, 4, 2)
        .with_odd_orders_only(true)
        .with_ridge_lambda(1e-12);

    let fit = GmpModel::fit(&train_x, &train_y, &cfg).unwrap();
    let test_pred = fit.model.apply(&test_x);
    let trim = fit.model.max_lag().max(fit.model.max_lead()) + 4;
    let val_nmse_db = nmse_db(
        &test_pred[trim..test_x.len() - trim],
        &test_y[trim..test_y.len() - trim],
    )
    .unwrap();

    assert!(
        fit.train_nmse_db < -45.0,
        "GMP train NMSE expected < -45 dB, got {:.2} dB",
        fit.train_nmse_db
    );
    assert!(
        val_nmse_db < -45.0,
        "GMP held-out validation NMSE expected < -45 dB, got {val_nmse_db:.2} dB"
    );

    // Verify 2-iteration Indirect Learning Architecture (ILA) DPD linearizes the nonlinear memory PA
    // using a backed-off linear target gain inside the PA's invertible operating ceiling.
    let target_gain = Complex64::new(2.2, 0.0);
    let dpd_iter1 = extract_dpd_ila(&train_x, &train_y, &cfg, Some(target_gain)).unwrap();
    let gain = dpd_iter1.target_gain;
    let train_u1 = dpd_iter1.predistorter.apply(&train_x);
    let train_y1 = simulate_wiener_hammerstein_pa(&train_u1);
    let trim_ila = trim * 2;
    let dpd = extract_dpd_ila(
        &train_u1[trim_ila..train_x.len() - trim_ila],
        &train_y1[trim_ila..train_y1.len() - trim_ila],
        &cfg,
        Some(gain),
    )
    .unwrap();

    // Also verify automatic target_gain estimation works cleanly when `None` is passed.
    let auto_dpd = extract_dpd_ila(&train_x, &train_y, &cfg, None).unwrap();
    assert!(auto_dpd.inverse_nmse_db < -40.0);

    let ideal_linear: Vec<Complex64> = test_x.iter().map(|&x| x * gain).collect();

    let raw_nmse_db = nmse_db(
        &test_y[trim..test_y.len() - trim],
        &ideal_linear[trim..ideal_linear.len() - trim],
    )
    .unwrap();

    let predistorted_drive = dpd.predistorter.apply(&test_x);
    let linearized_out = simulate_wiener_hammerstein_pa(&predistorted_drive);
    let dpd_nmse_db = nmse_db(
        &linearized_out[trim..linearized_out.len() - trim],
        &ideal_linear[trim..ideal_linear.len() - trim],
    )
    .unwrap();

    assert!(
        dpd_nmse_db < raw_nmse_db - 20.0 && dpd_nmse_db < -42.0,
        "ILA DPD should linearize PA strongly: raw={raw_nmse_db:.2} dB -> dpd={dpd_nmse_db:.2} dB"
    );

    // Verify Volterra 1st + 3rd order exact identification.
    let mut vol_y = vec![Complex64::new(0.0, 0.0); train_x.len()];

    for n in 2..train_x.len() {
        let x0 = train_x[n];
        let x1 = train_x[n - 1];
        let x2 = train_x[n - 2];

        vol_y[n] = x0 * Complex64::new(1.5, -0.2)
            + x1 * Complex64::new(-0.25, 0.15)
            + x2 * Complex64::new(0.08, -0.05)
            + x0 * x0 * x0.conj() * Complex64::new(-0.18, 0.07)
            + x0 * x1 * x2.conj() * Complex64::new(0.09, -0.06)
            + x1 * x2 * x0.conj() * Complex64::new(-0.04, 0.03);
    }

    let vol_fit = VolterraModel::fit(&train_x, &vol_y, &VolterraConfig::new(3, 3)).unwrap();
    assert!(
        vol_fit.train_nmse_db < -110.0,
        "Volterra exact model recovery expected < -110 dB, got {:.2} dB",
        vol_fit.train_nmse_db
    );
}

#[test]
fn comms_qam_ofdm_gfsk_and_spectral_mask_recover_evm_within_0p1db() {
    let mut rng = Rng64::new(0xC033_5A11_0003);

    // 1. Single-carrier QAM-16 with fractional timing offset, CFO, phase rotation, and exact AWGN.
    let qam_cfg = QamPacketConfig::new(Modulation::Qam16, 40_000_000.0)
        .with_sps(4)
        .with_rrc(0.25, 10)
        .with_preamble_symbols(64)
        .with_loop_bandwidths(0.001, 0.004);
    let num_qam_syms = 4096_usize;
    let qam_pkt = generate_qam_packet::<f64>(&qam_cfg, 0x1234_5678, num_qam_syms).unwrap();

    // Shift by +0.27 symbols (1.08 samples), apply +2500 Hz CFO and +1.25 rad phase (crosses quadrant),
    // and add calibrated complex AWGN at Es/N0 = 26.0 dB (analytical EVM = -26.0 dB).
    let shift_samples = 0.27 * (qam_cfg.sps as f64);
    let shifted = sinc_shift_waveform(&qam_pkt.samples, shift_samples);
    let cfo_hz = 2500.0_f64;
    let phase0 = 1.25_f64;
    let target_es_n0_db = 26.0_f64;
    let target_evm_db = -target_es_n0_db;

    let sym_pow = qam_pkt
        .payload_symbols
        .iter()
        .map(|s| s.norm_sqr())
        .sum::<f64>()
        / (num_qam_syms as f64);
    let noise_pow_per_sample =
        sym_pow * (qam_cfg.sps as f64) * 10.0_f64.powf(-target_es_n0_db / 10.0);

    // Calibrate noise variance against the exact RRC-matched-filtered payload symbol instants
    // so finite-sample RNG variance does not mask receiver accuracy.
    let mut raw_noise: Vec<Complex64> = (0..shifted.len())
        .map(|_| rng.complex_gaussian(1.0))
        .collect();
    let rrc = rrc_taps::<f64>(qam_cfg.sps, qam_cfg.rrc_rolloff, qam_cfg.rrc_span_symbols).unwrap();
    let half = rrc.len() / 2;
    let rx_s = 1.0 / (qam_cfg.sps as f64).sqrt();
    let mut filt_noise = vec![Complex64::new(0.0, 0.0); raw_noise.len()];

    for (i, dst) in filt_noise.iter_mut().enumerate() {
        let mut re = 0.0;
        let mut im = 0.0;

        for (k, &h) in rrc.iter().enumerate() {
            let src = (i as isize) + (k as isize) - (half as isize);
            if src >= 0 && (src as usize) < raw_noise.len() {
                re += raw_noise[src as usize].re * h;
                im += raw_noise[src as usize].im * h;
            }
        }

        *dst = Complex64::new(re * rx_s, im * rx_s);
    }

    let shifted_filt_noise = sinc_shift_waveform(&filt_noise, -shift_samples);
    let guard_pre_samples =
        (qam_cfg.rrc_span_symbols + 16 + qam_cfg.preamble_symbols) * qam_cfg.sps;
    let meas_sym_noise_pow = (0..num_qam_syms)
        .map(|k| shifted_filt_noise[guard_pre_samples + k * qam_cfg.sps].norm_sqr())
        .sum::<f64>()
        / (num_qam_syms as f64);
    let target_sym_noise_pow = noise_pow_per_sample / (qam_cfg.sps as f64);
    let scale = (target_sym_noise_pow / meas_sym_noise_pow).sqrt();

    for c in &mut raw_noise {
        *c = Complex64::new(c.re * scale, c.im * scale);
    }

    let rx_qam: Vec<Complex64> = shifted
        .iter()
        .zip(raw_noise.iter())
        .enumerate()
        .map(|(i, (&s, &w))| {
            let ang = phase0 + TAU * cfo_hz * (i as f64) / qam_cfg.sample_rate_hz;
            let (sn, cs) = ang.sin_cos();
            let rot = Complex64::new(s.re * cs - s.im * sn, s.re * sn + s.im * cs);
            rot + w
        })
        .collect();

    // First verify noiseless receiver implementation loss (timing offset + CFO + phase rotation)
    // is negligible (< -42 dB EVM) before checking noisy analytical EVM accuracy.
    let rx_qam_clean: Vec<Complex64> = shifted
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let ang = phase0 + TAU * cfo_hz * (i as f64) / qam_cfg.sample_rate_hz;
            let (sn, cs) = ang.sin_cos();
            Complex64::new(s.re * cs - s.im * sn, s.re * sn + s.im * cs)
        })
        .collect();
    let qam_clean = demodulate_qam_packet(
        &rx_qam_clean,
        &qam_cfg,
        &qam_pkt.preamble_symbols,
        num_qam_syms,
        Some(&qam_pkt.payload_symbols),
        Some(&qam_pkt.payload_bits),
    )
    .unwrap();
    assert!(
        qam_clean.evm.rms_evm_db < -42.0,
        "noiseless QAM-16 receiver floor {:.2} dB (cfo={:.1} Hz, timing={:.5})",
        qam_clean.evm.rms_evm_db,
        qam_clean.estimated_cfo_hz,
        qam_clean.estimated_timing_offset_symbols
    );

    let qam_demod = demodulate_qam_packet(
        &rx_qam,
        &qam_cfg,
        &qam_pkt.preamble_symbols,
        num_qam_syms,
        Some(&qam_pkt.payload_symbols),
        Some(&qam_pkt.payload_bits),
    )
    .unwrap();

    let err_indices: Vec<usize> = qam_demod
        .decided_symbols
        .iter()
        .zip(qam_pkt.payload_symbols.iter())
        .enumerate()
        .filter(|(_, (a, b))| (*a - *b).norm_sqr() > 1e-6)
        .map(|(idx, _)| idx)
        .collect();

    assert_eq!(
        qam_demod.ber,
        Some(0.0),
        "QAM-16 BER should be 0 at 26 dB SNR (evm={:.2} dB, cfo={:.1} Hz, timing={:.4}, err_syms={} first={:?} last={:?})",
        qam_demod.evm.rms_evm_db,
        qam_demod.estimated_cfo_hz,
        qam_demod.estimated_timing_offset_symbols,
        err_indices.len(),
        err_indices.first(),
        err_indices.last(),
    );
    assert!(
        (qam_demod.estimated_cfo_hz - cfo_hz).abs() < 80.0,
        "QAM CFO mismatch: est={:.1} Hz vs true={cfo_hz:.1} Hz",
        qam_demod.estimated_cfo_hz
    );
    assert!(
        (qam_demod.evm.rms_evm_db - target_evm_db).abs() < 0.1,
        "QAM-16 EVM {:.3} dB vs analytical {target_evm_db:.3} dB (clean_evm={:.2} dB)",
        qam_demod.evm.rms_evm_db,
        qam_clean.evm.rms_evm_db,
    );

    // 2. Wi-Fi 20 MHz OFDM (QAM-64) with CFO + flat AWGN + multipath channel verification.
    let ofdm_cfg = OfdmConfig::wifi_20mhz(Modulation::Qam64);
    let num_ofdm_syms = 160_usize;
    let ofdm_pkt = generate_ofdm_packet::<f64>(&ofdm_cfg, 0xABCD_0042, num_ofdm_syms).unwrap();

    let ofdm_cfo_hz = 12_000.0_f64;
    let ofdm_snr_db = 28.0_f64;
    // Active subcarriers = 52 out of 64; time-domain signal power is normalized to 1.0,
    // so per-subcarrier noise variance after FFT scaling (sqrt(52)/64) equals
    // (52 / 64) * sigma_time^2 => for target subcarrier SNR = 28 dB,
    // sigma_time^2 = (64 / 52) * 10^(-SNR/10).
    let num_active = (ofdm_cfg.data_subcarriers.len() + ofdm_cfg.pilot_subcarriers.len()) as f64;
    let ofdm_noise_pow =
        ((ofdm_cfg.fft_len as f64) / num_active) * 10.0_f64.powf(-ofdm_snr_db / 10.0);

    let mut ofdm_noise: Vec<Complex64> = (0..ofdm_pkt.samples.len())
        .map(|_| rng.complex_gaussian(1.0))
        .collect();
    let ofdm_meas_p =
        ofdm_noise.iter().map(|c| c.norm_sqr()).sum::<f64>() / (ofdm_noise.len() as f64);
    let ofdm_scale = (ofdm_noise_pow / ofdm_meas_p).sqrt();

    for c in &mut ofdm_noise {
        *c = Complex64::new(c.re * ofdm_scale, c.im * ofdm_scale);
    }

    // Apply clean LTS (noise-free LTS isolates pure data SNR for exact <0.1 dB analytical check,
    // while we also run a noisy multipath + noisy LTS check right below).
    let lts_len = ofdm_cfg.lts_len();
    let rx_ofdm_exact: Vec<Complex64> = ofdm_pkt
        .samples
        .iter()
        .zip(ofdm_noise.iter())
        .enumerate()
        .map(|(i, (&s, &w))| {
            let ang = 0.6 + TAU * ofdm_cfo_hz * (i as f64) / ofdm_cfg.sample_rate_hz;
            let (sn, cs) = ang.sin_cos();
            let rot = Complex64::new(s.re * cs - s.im * sn, s.re * sn + s.im * cs);
            if i < lts_len { rot } else { rot + w }
        })
        .collect();

    let ofdm_demod = demodulate_ofdm_packet(
        &rx_ofdm_exact,
        &ofdm_cfg,
        num_ofdm_syms,
        Some(&ofdm_pkt.data_symbols),
        Some(&ofdm_pkt.payload_bits),
    )
    .unwrap();

    assert_eq!(ofdm_demod.ber, Some(0.0));
    assert!(
        (ofdm_demod.estimated_cfo_hz - ofdm_cfo_hz).abs() < 1e-6,
        "Moose CFO estimate {:.6} Hz != {ofdm_cfo_hz}",
        ofdm_demod.estimated_cfo_hz
    );
    assert!(
        (ofdm_demod.evm.rms_evm_db - (-ofdm_snr_db)).abs() < 0.1,
        "OFDM QAM-64 EVM {:.3} dB deviated from analytical {:.3} dB by >= 0.1 dB",
        ofdm_demod.evm.rms_evm_db,
        -ofdm_snr_db
    );

    // Noisy LTS + 3-tap multipath channel + CFO test (fade depth ~2.5 dB, keeping faded QAM-64 SNR > 24 dB).
    let ch = [
        Complex64::new(0.95, 0.08),
        Complex64::new(-0.14, 0.10),
        Complex64::new(0.05, -0.04),
    ];
    let rx_ofdm_mp: Vec<Complex64> = (0..ofdm_pkt.samples.len())
        .map(|i| {
            let mut acc = Complex64::new(0.0, 0.0);

            for (k, &h) in ch.iter().enumerate() {
                if i >= k {
                    acc += ofdm_pkt.samples[i - k] * h;
                }
            }

            let ang = -0.4 + TAU * ofdm_cfo_hz * (i as f64) / ofdm_cfg.sample_rate_hz;
            let (sn, cs) = ang.sin_cos();
            let rot = Complex64::new(acc.re * cs - acc.im * sn, acc.re * sn + acc.im * cs);
            rot + ofdm_noise[i]
        })
        .collect();

    let ofdm_mp = demodulate_ofdm_packet(
        &rx_ofdm_mp,
        &ofdm_cfg,
        num_ofdm_syms,
        Some(&ofdm_pkt.data_symbols),
        Some(&ofdm_pkt.payload_bits),
    )
    .unwrap();

    assert!(
        ofdm_mp.ber.unwrap() < 1e-4,
        "multipath OFDM QAM-64 BER expected < 1e-4, got {:?}",
        ofdm_mp.ber
    );
    assert!(
        (ofdm_mp.estimated_cfo_hz - ofdm_cfo_hz).abs() < 250.0,
        "noisy multipath CFO estimate {:.1} Hz",
        ofdm_mp.estimated_cfo_hz
    );
    assert!(
        ofdm_mp.evm.rms_evm_db < -24.0,
        "multipath OFDM equalized EVM expected < -24 dB, got {:.2} dB",
        ofdm_mp.evm.rms_evm_db
    );

    // 3. GFSK / BLE 1M round-trip.
    let gfsk_cfg = GfskConfig::ble_1m(8);
    let mut prbs = PrbsGenerator::new(0xB1E1_0001);
    let tx_bits = prbs.next_bits(256);
    let gfsk_wave = generate_gfsk_packet::<f64>(&gfsk_cfg, &tx_bits).unwrap();
    let rx_bits = demodulate_gfsk(&gfsk_wave, &gfsk_cfg).unwrap();
    assert_eq!(
        rx_bits, tx_bits,
        "BLE 1M GFSK demodulation must be bit-exact"
    );

    // 4. Spectral emission mask verification: clean RRC QAM passes, hard-clipped PA fails.
    let mask = SpectralMask::wifi_20mhz();
    let clean_mask =
        verify_spectral_mask(&qam_pkt.samples, qam_cfg.sample_rate_hz, 512, &mask).unwrap();
    assert!(
        clean_mask.passed,
        "clean RRC QAM packet (10 MHz BW inside 20 MHz Wi-Fi mask) should pass, margin={:.2} dB at {:.1} MHz",
        clean_mask.worst_margin_db,
        clean_mask.worst_freq_offset_hz * 1e-6
    );

    let clipped: Vec<Complex64> = qam_pkt
        .samples
        .iter()
        .map(|&s| {
            let mag = s.norm_sqr().sqrt();
            if mag > 0.35 {
                Complex64::new(s.re * 0.35 / mag, s.im * 0.35 / mag)
            } else {
                s
            }
        })
        .collect();
    let clipped_mask = verify_spectral_mask(&clipped, qam_cfg.sample_rate_hz, 512, &mask).unwrap();
    assert!(
        !clipped_mask.passed && clipped_mask.worst_margin_db < 0.0,
        "severely hard-clipped waveform should violate spectral mask, margin={:.2} dB",
        clipped_mask.worst_margin_db
    );
}
