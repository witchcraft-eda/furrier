//! Phase-3 FR12 verification suite:
//! - Exact `1 / f^alpha` colored flicker-noise SOS cascades (`< 0.25 dB` ripple across 8 decades,
//!   Welch PSD slope verification `< 0.3 dB`, and Verilog-A piecewise log-log `noise_table`).
//! - Causal Hilbert-consistent `.sNp` impulse extraction (zero pre-cursor energy, strict
//!   frequency-domain passivity, in-band accuracy, `PartitionedConvolver` integration, and
//!   minimum/excess-phase separation).
//! - High-speed SerDes eye/jitter Dual-Dirac + Q-scale decomposition (`RJ`, `DJ`, `DCD`, `PJ`,
//!   `TJ @ BER = 1e-12`, horizontal/vertical bathtubs, eye mask margin, and streaming parity).
//! - RF PA / modulator sign-off (`ACPR`/`ACLR` Rectangular & RRC, `EVM`/`MER`, `PAPR`/`CCDF`,
//!   and dynamic `AM–AM` `P1dB` + `AM–PM` compression curves).

use core::f64::consts::{PI, TAU};

use furrier_core::{Complex64, rfft};
use furrier_spectral::{
    AcprOptions, AmAmPmOptions, CausalImpulseOptions, ChannelFilterMask, ColoredNoiseFilter,
    ColoredNoiseGenerator, ColoredNoiseOptions, Detrend, EvmOptions, EyeMask, NoiseTableShaper,
    PartitionedConvolver, SerdesEyeAccumulator, SerdesEyeOptions, WelchOptions, Window, acpr,
    acpr_real, am_am_am_pm, analyze_serdes_eye, ber_from_q_factor, erfc_exact, eval_log_log_table,
    evm, extract_causal_impulse, fit_dual_dirac_q_scale, log_band_slope_db_per_decade, papr_ccdf,
    papr_ccdf_real, q_factor_from_ber, separate_minimum_and_excess_phase,
    synthesize_noise_table_fir, welch,
};

fn next_unit(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (((z >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
}

fn next_normal(state: &mut u64) -> f64 {
    let u1 = next_unit(state);
    let u2 = next_unit(state);
    (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
}

#[test]
fn colored_noise_eight_decade_ripple_welch_psd_and_noise_table() {
    // 1. Transfer-function accuracy across 8 full frequency decades (1 Hz -> 100 MHz at 1 GHz).
    let fs_wide = 1.0e9_f64;
    for alpha in [0.5_f64, 1.0, 1.5, 2.0] {
        let opts = ColoredNoiseOptions::new(alpha, 1.0, 1.0e8, fs_wide).with_poles_per_decade(3);
        let cnf = ColoredNoiseFilter::<f64>::new(&opts).unwrap();

        assert!(
            cnf.max_ripple_db() < 0.25,
            "alpha={alpha}: 8-decade ripple {:.4} dB >= 0.25 dB",
            cnf.max_ripple_db()
        );
        assert!(
            (cnf.actual_slope_db_per_decade() + 10.0 * alpha).abs() < 0.15,
            "alpha={alpha}: slope {:.4} dB/dec deviates from {:.1}",
            cnf.actual_slope_db_per_decade(),
            -10.0 * alpha
        );

        // Exact unit power gain at geometric reference frequency.
        let p_ref = cnf.power_response_at(cnf.ref_freq_hz());
        assert!((p_ref - 1.0).abs() < 1e-12);
    }

    // 2. Live Welch PSD verification on stochastic ColoredNoiseGenerator output for 1/f and 1/f^2.
    let fs = 65_536.0_f64;
    let n_samples = 262_144usize;

    for (alpha, f_lo, f_hi) in [(1.0_f64, 64.0_f64, 16_384.0_f64), (2.0, 128.0, 16_384.0)] {
        let opts = ColoredNoiseOptions::new(alpha, 1.0, 20_000.0, fs).with_poles_per_decade(3);
        let mut noise_gen = ColoredNoiseGenerator::<f64>::new(&opts, 1.0, 0xF1C4_0001).unwrap();
        noise_gen.warm_up(16_384);

        let mut data = vec![0.0_f64; n_samples];
        noise_gen.fill(&mut data);

        let w_opts = WelchOptions::new(4096)
            .with_overlap(2048)
            .with_detrend(Detrend::Linear)
            .with_window(Window::Hann);
        let psd = welch(&data, fs, w_opts).unwrap();
        let measured_slope =
            log_band_slope_db_per_decade(&psd.freqs, &psd.values, f_lo, f_hi, &[]).unwrap();

        assert!(
            (measured_slope + 10.0 * alpha).abs() < 0.3,
            "Welch PSD slope for 1/f^{alpha}: got {measured_slope:.3} dB/dec, expected {:.1}",
            -10.0 * alpha
        );
    }

    // 3. Verilog-A LRM 2.4 piecewise log-log `noise_table` minimum-phase FIR & streaming shaper.
    let fs_tbl = 16_384.0_f64;
    let table = [
        (100.0_f64, 100.0_f64),
        (1_000.0_f64, 1.0_f64),
        (4_000.0_f64, 1.0_f64),
        (7_000.0_f64, 0.01_f64),
    ];

    assert!((eval_log_log_table(&table, 316.227_766) - 10.0).abs() < 0.05);

    let fir = synthesize_noise_table_fir(&table, fs_tbl, 128).unwrap();
    let mut padded = vec![0.0_f64; 1024];
    padded[..fir.len()].copy_from_slice(&fir);
    let spec = rfft(&padded).unwrap();

    // Check FIR power response matches flat shelf [1 kHz, 4 kHz] (~1.0) vs low band 100 Hz (~100.0).
    let bin_2500 = (2500.0 * 1024.0 / fs_tbl).round() as usize;
    let bin_500 = (500.0 * 1024.0 / fs_tbl).round() as usize;
    let p_2500 = spec[bin_2500].norm_sqr();
    let p_500 = spec[bin_500].norm_sqr();
    let expected_500 = eval_log_log_table(&table, 500.0);

    assert!(
        (10.0 * (p_2500 / 1.0).log10()).abs() < 1.0,
        "noise_table flat shelf mismatch: p_2500={p_2500:.4}"
    );
    assert!(
        (10.0 * (p_500 / expected_500).log10()).abs() < 1.5,
        "noise_table sloped region mismatch: got {p_500:.4}, expected {expected_500:.4}"
    );

    let mut shaper = NoiseTableShaper::new(&table, fs_tbl, 128, 128, 0x7AB1_E001).unwrap();
    shaper.warm_up(4).unwrap();
    let trace = shaper.generate(32_768).unwrap();
    let psd_tbl = welch(&trace, fs_tbl, WelchOptions::new(1024)).unwrap();

    // Verify Welch PSD shelf at 2.5 kHz matches target 1.0 within 1.5 dB.
    let w_bin = (2500.0 * 1024.0 / fs_tbl).round() as usize;
    let psd_db = 10.0 * psd_tbl.values[w_bin].log10();
    assert!(
        psd_db.abs() < 1.5,
        "NoiseTableShaper Welch PSD at 2.5 kHz: {psd_db:.2} dB (expected ~0 dB)"
    );
}

#[test]
fn causal_snp_impulse_extraction_passivity_hilbert_and_upols() {
    let fs = 100.0e9_f64;
    let delay_samples = 14.5_f64;
    let tau = delay_samples / fs;
    let n_pts = 201usize;
    let f_max = 40.0e9_f64;

    // Synthesize a lossy dispersive PCB channel with slight artificial passivity violation &
    // non-causal pre-cursor ripple at a few frequencies to exercise POCS enforcement.
    let freqs: Vec<f64> = (0..n_pts)
        .map(|k| (k as f64) * f_max / ((n_pts - 1) as f64))
        .collect();
    let mut s21 = Vec::with_capacity(n_pts);

    for (idx, &f) in freqs.iter().enumerate() {
        // Skin-effect + dielectric attenuation: `exp(-a * sqrt(f) - b * f)` with small bump > 1 at DC.
        let atten = if idx == 0 {
            1.02
        } else {
            (-0.18 * (f / 10.0e9).sqrt() - 0.35 * (f / 40.0e9)).exp()
        };
        let phase = -TAU * f * tau;
        let (s, c) = phase.sin_cos();
        // Inject a tiny non-causal precursor component `0.02 * exp(+j * 2*pi*f * 6/fs)`.
        let (ps, pc) = (TAU * f * (6.0 / fs)).sin_cos();
        s21.push(Complex64::new(atten * c + 0.02 * pc, atten * s + 0.02 * ps));
    }

    let opts = CausalImpulseOptions::new(fs, 128);
    let report = extract_causal_impulse(&freqs, &s21, &opts).unwrap();

    assert!(
        report.raw_precursor_energy_ratio > 1e-5,
        "expected non-zero raw precursor from injected anti-causal energy"
    );
    assert_eq!(report.causal_precursor_energy_ratio, 0.0);
    assert!(report.max_passivity_violation > 0.01);
    assert!(
        report.max_output_magnitude <= 1.0 + 1e-6,
        "extracted impulse violated passivity: max |H| = {}",
        report.max_output_magnitude
    );
    assert!(
        report.inband_rel_l2_error < 0.05,
        "in-band reconstruction error too high: {:.4}",
        report.inband_rel_l2_error
    );
    assert!((report.extracted_delay_samples - delay_samples).abs() < 1.0);

    // Verify extracted impulse drives `PartitionedConvolver` cleanly without NaN or instability.
    let mut upols = PartitionedConvolver::<f64>::new(&report.impulse, 64).unwrap();
    let step_in = vec![1.0_f64; 64];
    let mut step_out = vec![0.0_f64; 64];
    for _ in 0..4 {
        upols.process_block(&step_in, &mut step_out).unwrap();
    }
    let dc_steady = step_out[63];
    assert!(
        (dc_steady - 1.0).abs() < 0.15,
        "UPOLS step steady-state mismatch: {dc_steady:.4}"
    );

    // Minimum-phase + excess-phase separation preserves flat all-pass magnitude.
    let sep = separate_minimum_and_excess_phase(&report.impulse).unwrap();
    assert_eq!(sep.minimum_phase.len(), report.impulse.len());
    assert_eq!(sep.excess_phase.len(), report.impulse.len());
    assert!(
        sep.max_allpass_ripple < 1e-5,
        "excess-phase component not all-pass: ripple={:.3e}",
        sep.max_allpass_ripple
    );
}

#[test]
fn serdes_dual_dirac_jitter_q_scale_eye_and_streaming_parity() {
    // 1. Exact erfc and Q-factor checks (BER = 1e-12 -> Q ≈ 7.0344838).
    assert!((erfc_exact(0.0) - 1.0).abs() < 1e-15);
    assert!((erfc_exact(1.0) - 0.157_299_207_050_285_13).abs() < 1e-14);

    let q12 = q_factor_from_ber(1e-12).unwrap();
    assert!((q12 - 7.034_483_77).abs() < 1e-6);
    assert!((ber_from_q_factor(q12) - 1e-12).abs() / 1e-12 < 1e-11);

    // 2. Direct Dual-Dirac Q-scale fitter accuracy on pure Gaussian & bimodal Dual-Dirac TIE.
    let mut rng = 0x5E2D_1111_u64;
    let n_tie = 20_000usize;
    let true_rj = 2.0e-12_f64; // 2 ps RMS
    let true_dj = 12.0e-12_f64; // 12 ps Dual-Dirac peak-to-peak

    let mut tie_dd = Vec::with_capacity(n_tie);
    for k in 0..n_tie {
        let sign = if k % 2 == 0 { -0.5 } else { 0.5 };
        tie_dd.push(sign * true_dj + true_rj * next_normal(&mut rng));
    }

    let (mu_l, mu_r, est_rj) = fit_dual_dirac_q_scale(&tie_dd).unwrap();
    let est_dj = mu_r - mu_l;

    assert!(
        (est_rj - true_rj).abs() / true_rj < 0.08,
        "Dual-Dirac RJ error: got {:.3} ps, true {:.3} ps",
        est_rj * 1e12,
        true_rj * 1e12
    );
    assert!(
        (est_dj - true_dj).abs() / true_dj < 0.08,
        "Dual-Dirac DJ error: got {:.3} ps, true {:.3} ps",
        est_dj * 1e12,
        true_dj * 1e12
    );

    // 3. Full NRZ SerDes waveform with known UI = 100 ps (10 Gbps), RJ = 1.5 ps, DCD = 6 ps, PJ = 4 ps.
    let bit_rate = 10.0e9_f64;
    let ui = 1.0 / bit_rate; // 100 ps
    let osr = 16usize;
    let fs = bit_rate * (osr as f64); // 160 GS/s
    let n_bits = 1_200usize;
    let rj_true = 1.5e-12_f64;
    let dcd_true = 6.0e-12_f64;
    let pj_amp = 2.0e-12_f64; // 4 ps peak-to-peak

    // Generate PRBS-like alternating-rich bit stream.
    let mut bits = Vec::with_capacity(n_bits);
    let mut lfsr: u32 = 0x5A3C_1D2E;
    for _ in 0..n_bits {
        let bit = lfsr & 1;
        lfsr = (lfsr >> 1) ^ (if bit != 0 { 0xD000_0001 } else { 0 });
        bits.push(bit as i8);
    }

    // Pre-generate edge transition times with exact RJ + DCD + sinusoidal PJ.
    let mut edge_times: Vec<(f64, i8)> = Vec::new();
    let mut edge_idx = 0usize;
    for b in 1..n_bits {
        if bits[b] != bits[b - 1] {
            let is_rise = bits[b] == 1;
            let dcd_shift = if is_rise {
                -0.5 * dcd_true
            } else {
                0.5 * dcd_true
            };
            let pj_shift = pj_amp * (TAU * 0.071 * (edge_idx as f64)).sin();
            let rj_shift = rj_true * next_normal(&mut rng);
            let t_edge = (b as f64) * ui + dcd_shift + pj_shift + rj_shift;
            edge_times.push((t_edge, bits[b]));
            edge_idx += 1;
        }
    }

    // Synthesize smooth tanh-edge NRZ waveform at 160 GS/s with small amplitude noise (sigma = 0.01 V).
    let n_samp = n_bits * osr;
    let rise_tau = 0.12 * ui;
    let mut wave = vec![0.0_f64; n_samp];
    let mut e_ptr = 0usize;
    let mut cur_level = if bits[0] == 1 { 0.5_f64 } else { -0.5_f64 };

    for (i, slot) in wave.iter_mut().enumerate() {
        let t = (i as f64) / fs;

        while e_ptr + 1 < edge_times.len()
            && t > f64::midpoint(edge_times[e_ptr].0, edge_times[e_ptr + 1].0)
        {
            cur_level = if edge_times[e_ptr].1 == 1 { 0.5 } else { -0.5 };
            e_ptr += 1;
        }

        let v_clean = if e_ptr < edge_times.len() {
            let (t_e, next_bit) = edge_times[e_ptr];
            let next_lvl = if next_bit == 1 { 0.5 } else { -0.5 };
            let prev_lvl = -next_lvl;
            let s = ((t - t_e) / rise_tau).tanh();
            f64::midpoint(prev_lvl, next_lvl) + 0.5 * (next_lvl - prev_lvl) * s
        } else {
            cur_level
        };

        *slot = v_clean + 0.01 * next_normal(&mut rng);
    }

    let opts = SerdesEyeOptions::new(fs, bit_rate).with_target_ber(1e-12);
    let report = analyze_serdes_eye(&wave, &opts).unwrap();

    assert!((report.ui_s - ui).abs() / ui < 1e-4);
    assert!(
        (report.jitter.dcd_s - dcd_true).abs() < 1.5e-12,
        "DCD mismatch: got {:.2} ps, expected {:.2} ps",
        report.jitter.dcd_s * 1e12,
        dcd_true * 1e12
    );
    assert!(
        (report.jitter.pj_pp_s - 2.0 * pj_amp).abs() < 2.0e-12,
        "PJ mismatch: got {:.2} ps, expected {:.2} ps",
        report.jitter.pj_pp_s * 1e12,
        2.0 * pj_amp * 1e12
    );
    assert!(
        (report.jitter.rj_rms_s - rj_true).abs() < 0.6e-12,
        "RJ mismatch: got {:.2} ps, expected {:.2} ps",
        report.jitter.rj_rms_s * 1e12,
        rj_true * 1e12
    );
    assert!(report.eye_width_ui > 0.55 && report.eye_width_ui < 0.85);
    assert!(report.eye_height_v > 0.70 && report.eye_height_v < 1.0);

    // Bathtub curves are lowest near eye center (`0.5 UI` / `0 V`) and highest at edges.
    let mid_h = report.horizontal_bathtub[50].ber;
    assert!(mid_h < 1e-12 && report.horizontal_bathtub[0].ber > 0.1);
    let mid_v = report.vertical_bathtub[50].ber;
    assert!(mid_v < 1e-12 && report.vertical_bathtub[0].ber > 0.1);

    let pass_mask = EyeMask {
        width_ui: 0.4,
        height_v: 0.4,
        center_v: 0.0,
    };
    let margin = report.mask_margin(&pass_mask);
    assert!(margin.passed && margin.horizontal_margin_ui > 0.1 && margin.vertical_margin_v > 0.2);

    // Streaming accumulator chunked in prime-sized pieces matches monolithic `analyze_serdes_eye`.
    let mut acc =
        SerdesEyeAccumulator::new(&opts, report.threshold, report.v_min, report.v_max).unwrap();
    for chunk in wave.chunks(317) {
        acc.push_chunk(chunk).unwrap();
    }
    let streamed = acc.finish().unwrap();
    assert!((streamed.jitter.tj_at_ber_s - report.jitter.tj_at_ber_s).abs() < 1e-18);
    assert_eq!(streamed.eye_histogram, report.eye_histogram);
}

#[test]
fn rf_pa_acpr_evm_papr_ccdf_and_am_am_pm_ground_truths() {
    let mut rng = 0xAF12_9999_u64;

    // 1. EVM & MER on 16-QAM with known +6.0 dB gain, +37 deg phase rotation, and -30 dB AWGN.
    let levels = [-3.0_f64, -1.0, 1.0, 3.0];
    let n_sym = 8_192usize;
    let mut tx = Vec::with_capacity(n_sym);
    for k in 0..n_sym {
        let i = levels[k % 4];
        let q = levels[(k / 4) % 4];
        tx.push(Complex64::new(i, q));
    }

    let rms_tx = (tx.iter().map(|z| z.norm_sqr()).sum::<f64>() / (n_sym as f64)).sqrt();
    let gain_lin = 10.0_f64.powf(6.0 / 20.0); // +6 dB
    let phase_rad = 37.0 * (PI / 180.0);
    let rot = Complex64::new(gain_lin * phase_rad.cos(), gain_lin * phase_rad.sin());
    let target_evm_lin = 10.0_f64.powf(-30.0 / 20.0); // -30 dB = 3.1623%
    let noise_std = (target_evm_lin * rms_tx) / core::f64::consts::SQRT_2;

    let rx: Vec<Complex64> = tx
        .iter()
        .map(|&s| {
            let n = Complex64::new(
                noise_std * next_normal(&mut rng),
                noise_std * next_normal(&mut rng),
            );
            (s + n) * rot
        })
        .collect();

    let evm_rep = evm(&rx, &tx, &EvmOptions::new()).unwrap();
    assert!((evm_rep.gain_offset_db - 6.0).abs() < 0.05);
    assert!((evm_rep.phase_offset_deg - 37.0).abs() < 0.2);
    assert!((evm_rep.rms_evm_db - (-30.0)).abs() < 0.3);
    assert!((evm_rep.mer_db - 30.0).abs() < 0.3);

    // 2. ACPR (complex baseband Rectangular + RRC, and real IF) with exact -40 / -46 dBc leakage.
    let fs = 64.0e6_f64;
    let n_iq = 16_384usize;
    let a_main = 1.0_f64;
    let a_lo = 10.0_f64.powf(-40.0 / 20.0); // -40 dBc at -10 MHz
    let a_hi = 10.0_f64.powf(-46.0 / 20.0); // -46 dBc at +10 MHz

    let iq: Vec<Complex64> = (0..n_iq)
        .map(|n| {
            let t = (n as f64) / fs;
            let (s0, c0) = (TAU * 0.5e6 * t).sin_cos();
            let (sl, cl) = (-TAU * 10.0e6 * t).sin_cos();
            let (sh, ch) = (TAU * 10.0e6 * t).sin_cos();
            Complex64::new(
                a_main * c0 + a_lo * cl + a_hi * ch,
                a_main * s0 + a_lo * sl + a_hi * sh,
            )
        })
        .collect();

    let acpr_rect = acpr(&iq, fs, &AcprOptions::new(4.0e6, 10.0e6)).unwrap();
    assert!((acpr_rect.acpr_lower_dbc - (-40.0)).abs() < 0.2);
    assert!((acpr_rect.acpr_upper_dbc - (-46.0)).abs() < 0.2);
    assert!((acpr_rect.worst_acpr_dbc - acpr_rect.acpr_lower_dbc).abs() < 1e-12);

    let acpr_rrc = acpr(
        &iq,
        fs,
        &AcprOptions::new(4.0e6, 10.0e6)
            .with_mask(ChannelFilterMask::RootRaisedCosine { rolloff: 0.22 }),
    )
    .unwrap();
    assert!((acpr_rrc.acpr_lower_dbc - (-40.0)).abs() < 0.25);

    // Real IF carrier at 16 MHz with +/- 6 MHz adjacent tones.
    let sig_real: Vec<f64> = (0..n_iq)
        .map(|n| {
            let t = (n as f64) / fs;
            a_main * (TAU * 16.0e6 * t).cos()
                + a_lo * (TAU * 10.0e6 * t).cos()
                + a_hi * (TAU * 22.0e6 * t).cos()
        })
        .collect();
    let acpr_r = acpr_real(
        &sig_real,
        fs,
        &AcprOptions::new(3.0e6, 6.0e6).with_carrier_freq_hz(16.0e6),
    )
    .unwrap();
    assert!((acpr_r.acpr_lower_dbc - (-40.0)).abs() < 0.25);
    assert!((acpr_r.acpr_upper_dbc - (-46.0)).abs() < 0.25);

    // 3. PAPR & CCDF exact identities:
    //    - Constant-envelope complex tone: PAPR = 0.0 dB
    //    - Real cosine wave: PAPR = 10*log10(2) = 3.0103 dB
    //    - Complex Gaussian (Rayleigh envelope): P(|x|^2/E[|x|^2] > r) = exp(-r)
    //      => 1% CCDF = 10*log10(ln(100)) = 6.632 dB, 0.1% CCDF = 10*log10(ln(1000)) = 8.393 dB.
    let c_tone: Vec<Complex64> = (0..1024)
        .map(|n| {
            let (s, c) = (TAU * 7.0 * (n as f64) / 1024.0).sin_cos();
            Complex64::new(c, s)
        })
        .collect();
    let p_c = papr_ccdf(&c_tone, 32).unwrap();
    assert!(p_c.papr_db.abs() < 1e-12 && (p_c.crest_factor - 1.0).abs() < 1e-12);

    let r_tone: Vec<f64> = (0..4096)
        .map(|n| (TAU * 13.0 * (n as f64) / 4096.0).cos())
        .collect();
    let p_r = papr_ccdf_real(&r_tone, 32).unwrap();
    assert!((p_r.papr_db - 10.0 * 2.0_f64.log10()).abs() < 1e-3);

    let ofdm_gauss: Vec<Complex64> = (0..50_000)
        .map(|_| Complex64::new(next_normal(&mut rng), next_normal(&mut rng)))
        .collect();
    let p_g = papr_ccdf(&ofdm_gauss, 64).unwrap();
    let theory_1pct = 10.0 * (100.0_f64.ln()).log10(); // 6.6325 dB
    let theory_01pct = 10.0 * (1000.0_f64.ln()).log10(); // 8.3934 dB
    assert!((p_g.papr_at_1pct_db - theory_1pct).abs() < 0.2);
    assert!((p_g.papr_at_0_1pct_db - theory_01pct).abs() < 0.35);

    // 4. AM–AM / AM–PM PA compression model with exact closed-form IP1dB and AM-PM:
    //    y(x) = g0 * x / sqrt(1 + (|x|/A_sat)^2) * exp(j * (phi0 + beta * |x|^2))
    //    Gain drops by 1 dB when 1 / (1 + P_in / A_sat^2) = 10^(-0.1) =>
    //    IP1dB_lin = A_sat^2 * (10^0.1 - 1) ≈ 0.2589254 * A_sat^2.
    let g0 = 10.0_f64.powf(12.0 / 20.0); // +12 dB small-signal power gain
    let a_sat = 2.0_f64;
    let phi0 = 25.0 * (PI / 180.0);
    let beta_rad_per_w = 10.0 * (PI / 180.0); // +10 deg / W AM-PM
    let exact_ip1db = 10.0 * (a_sat * a_sat * (10.0_f64.powf(0.1) - 1.0)).log10();

    let n_sweep = 4_096usize;
    let mut x_in = Vec::with_capacity(n_sweep);
    let mut x_out = Vec::with_capacity(n_sweep);

    for k in 0..n_sweep {
        let pin_db = -25.0 + 35.0 * (k as f64) / ((n_sweep - 1) as f64); // -25 dB .. +10 dB
        let amp = 10.0_f64.powf(pin_db / 20.0);
        let ph = TAU * 0.137 * (k as f64);
        let (s, c) = ph.sin_cos();
        let xi = Complex64::new(amp * c, amp * s);

        let p_in = amp * amp;
        let comp = 1.0 / (1.0 + p_in / (a_sat * a_sat)).sqrt();
        let dphi = phi0 + beta_rad_per_w * p_in;
        let (ps, pc) = dphi.sin_cos();
        let xo = xi * Complex64::new(g0 * comp * pc, g0 * comp * ps);

        x_in.push(xi);
        x_out.push(xo);
    }

    let pa_rep = am_am_am_pm(&x_in, &x_out, &AmAmPmOptions::new().with_num_bins(48)).unwrap();
    assert!(
        (pa_rep.small_signal_gain_db - 12.0).abs() < 0.05,
        "small-signal gain mismatch: {:.4} dB",
        pa_rep.small_signal_gain_db
    );
    let ip1 = pa_rep.input_p1db_db.expect("sweep crosses P1dB");
    let op1 = pa_rep.output_p1db_db.expect("sweep crosses P1dB");
    assert!(
        (ip1 - exact_ip1db).abs() < 0.15,
        "IP1dB mismatch: got {ip1:.3} dB, exact {exact_ip1db:.3} dB"
    );
    assert!((op1 - (ip1 + pa_rep.small_signal_gain_db - 1.0)).abs() < 1e-12);
    assert!(pa_rep.max_am_pm_deg > 90.0 && pa_rep.max_am_pm_deg < 110.0);
}
