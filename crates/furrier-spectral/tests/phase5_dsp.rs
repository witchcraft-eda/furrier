//! Phase-5 (`FR21`) quantitative verification tests for:
//! 1. Non-uniform adaptive-timestep SPICE `.tran` phase noise (`extract_crossings_nonuniform`,
//!    `analyze_nonuniform_phase_noise`) without uniform resampling.
//! 2. PAM-4 multi-level SerDes eye (`RLM`, `ES1`, `ES2`, 3-eye `VEC`, Dual-Dirac bathtubs,
//!    IEEE 802.3bs `TDECQ`, and streaming `Pam4EyeAccumulator` parity).
//! 3. Cyclostationary sideband-folding noise (`CyclostationaryPlan`, `fold_lptv_sideband_noise`,
//!    `fold_lptv_correlated_noise`, and carrier `am_pm_decomposition`).

use core::f64::consts::{PI, TAU};

use furrier_core::Complex64;
use furrier_spectral::{
    CrossingSlope, CyclostationaryOptions, CyclostationaryPlan, NonUniformPhaseNoiseOptions,
    Pam4EyeAccumulator, Pam4EyeOptions, PhaseNoiseMethod, Window, am_pm_decomposition,
    analyze_nonuniform_phase_noise, analyze_pam4_eye, extract_crossings_nonuniform,
    fold_lptv_correlated_noise, fold_lptv_sideband_noise, q_factor_from_ber,
};

struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }

        let u1 = self.next_unit().max(1e-300);
        let u2 = self.next_unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let (s, c) = (TAU * u2).sin_cos();
        self.spare = Some(r * s);
        r * c
    }
}

#[test]
fn nonuniform_spice_tran_pchip_crossings_and_phase_noise_without_resampling() {
    let mut rng = Rng::new(0x5043_4849_5000_0021);

    // 1. Clean sinusoid sampled on a strongly irregular adaptive SPICE-like grid where dt varies
    //    by > 6x between adjacent samples.
    let f0 = 10.0e6_f64;
    let period = 1.0 / f0;
    let phase0 = 0.41_f64;
    let mut t_clean = Vec::new();
    let mut y_clean = Vec::new();
    let mut t = 0.0_f64;

    while t < 80.0 * period {
        let ph = TAU * f0 * t + phase0;
        t_clean.push(t);
        y_clean.push(ph.sin());

        // Mimic SPICE LTE step control: finer near transitions, coarser near peaks, plus jitter.
        let slope_mag = ph.cos().abs();
        let adaptive_osr = 8.0 + 18.0 * slope_mag;
        let dt_step = (period / adaptive_osr) * (0.7 + 0.6 * rng.next_unit());
        t += dt_step;
    }

    let crossings =
        extract_crossings_nonuniform(&t_clean, &y_clean, 0.0, CrossingSlope::Rising, 0.0).unwrap();
    assert!(crossings.len() >= 75);

    let t_first_exact = (TAU - phase0) / (TAU * f0);
    let mean_dt = t_clean.last().unwrap() / (t_clean.len() as f64);
    let mut max_err = 0.0_f64;

    for (k, &tk) in crossings.iter().enumerate() {
        let exact = t_first_exact + (k as f64) * period;
        let err = (tk - exact).abs() / mean_dt;
        if err > max_err {
            max_err = err;
        }
    }

    assert!(
        max_err < 1.5e-3,
        "non-uniform PCHIP crossing max error {max_err:.3e} mean_dt exceeded 1.5e-3"
    );

    // 2. White + 1/f^2 oscillator sampled directly on a variable-timestep grid (no resampling!):
    //    verify L(f) matches analytical theory within < 0.5 dB across both 1/f^2 skirt and floor.
    let n_cycles = 32_768usize;
    let sigma_per = 2.0e-12_f64;
    let sigma_tw = 5.0e-12_f64;

    let mut phi_rw = vec![0.0_f64; n_cycles + 3];
    let mut phi_wh = vec![0.0_f64; n_cycles + 3];
    for k in 0..=n_cycles {
        phi_rw[k + 1] = phi_rw[k] + TAU * f0 * sigma_per * rng.next_normal();
        phi_wh[k] = TAU * f0 * sigma_tw * rng.next_normal();
    }

    let mut t_nu = Vec::with_capacity(n_cycles * 12);
    let mut y_nu = Vec::with_capacity(n_cycles * 12);
    let mut t_cur = 0.0_f64;
    let t_end = (n_cycles as f64) * period;

    while t_cur < t_end {
        // Hold per-cycle phase constant across `[k - 0.5, k + 0.5)` so `sin(2*pi*f0*t + phi_k)`
        // is C-infinity smooth across all 4 stencil points surrounding every rising zero crossing
        // `t_k = k / f0 - phi_k / (2*pi*f0)` while stepping on an adaptive non-uniform grid.
        let k = ((t_cur * f0 + 0.5).floor() as usize).min(n_cycles);
        let phi = phi_rw[k] + phi_wh[k];
        let arg = TAU * f0 * t_cur + phi;

        t_nu.push(t_cur);
        y_nu.push(arg.sin());

        // Adaptive SPICE LTE-style variable timestep (finer near fast-slew zero crossings,
        // coarser near flat peaks, plus random step variation: ~3x-4x dynamic step range).
        let slope_mag = arg.cos().abs();
        let adaptive_osr = 8.0 + 14.0 * slope_mag;
        let dt_step = (period / adaptive_osr) * (0.75 + 0.5 * rng.next_unit());
        t_cur += dt_step;
    }

    let opts = NonUniformPhaseNoiseOptions::new()
        .with_threshold(0.0)
        .with_slope(CrossingSlope::Rising)
        .with_method(PhaseNoiseMethod::Welch)
        .with_window(Window::BlackmanHarris4)
        .with_segment_len(256)
        .with_integration_band_hz(80.0e3, 3.0e6);

    let rep = analyze_nonuniform_phase_noise(&t_nu, &y_nu, &opts).unwrap();
    assert!(((rep.carrier_freq_hz - f0) / f0).abs() < 1e-5);

    let l_wh_lin = (TAU * f0 * sigma_tw).powi(2) / f0;
    let l_theory = |f: f64| -> f64 {
        let s = (PI * f / f0).sin();
        let l_rw = (f0 * PI * PI * sigma_per * sigma_per) / (s * s);
        10.0 * (l_rw + l_wh_lin).log10()
    };

    for &(lo, hi, label) in &[
        (80.0e3, 320.0e3, "non-uniform 1/f^2 skirt"),
        (1.8e6, 4.0e6, "non-uniform white floor"),
    ] {
        let mut sum_m = 0.0_f64;
        let mut sum_r = 0.0_f64;
        let mut cnt = 0usize;

        for (&f, &l_db) in rep.offset_hz.iter().zip(rep.phase_noise_dbc_hz.iter()) {
            if f >= lo && f <= hi {
                sum_m += 10.0_f64.powf(l_db / 10.0);
                sum_r += 10.0_f64.powf(l_theory(f) / 10.0);
                cnt += 1;
            }
        }
        assert!(cnt >= 5);
        let diff_db = 10.0 * (sum_m / sum_r).log10();
        assert!(
            diff_db.abs() < 0.5,
            "{label}: measured vs theory differed by {diff_db:+.3} dB (> 0.5 dB)"
        );
    }
}

#[test]
fn pam4_serdes_rlm_vec_tdecq_and_streaming_parity() {
    let mut rng = Rng::new(0x5041_4D34_5E2D_0021);
    let sym_rate = 32.0e9_f64;
    let osr = 16usize;
    let fs = sym_rate * (osr as f64);
    let n_syms = 4096usize;

    // Synthesize a clean PAM-4 symbol stream with smooth raised-cosine transitions + Gaussian noise.
    let syms: Vec<usize> = (0..n_syms).map(|_| (rng.next_u64() as usize) % 4).collect();

    let synth_pam4 = |levels: [f64; 4], sigma_v: f64, seed: u64| -> Vec<f64> {
        let mut r = Rng::new(seed);
        let mut out = Vec::with_capacity(n_syms * osr);
        let edge_samples = 4usize; // 25% UI smooth raised-cosine edge

        for k in 0..n_syms {
            let v_curr = levels[syms[k]];
            let v_prev = if k > 0 { levels[syms[k - 1]] } else { v_curr };

            for s in 0..osr {
                let base = if s < edge_samples {
                    let frac = (s as f64 + 0.5) / (edge_samples as f64);
                    let w = 0.5 * (1.0 - (PI * frac).cos());
                    v_prev + (v_curr - v_prev) * w
                } else {
                    v_curr
                };
                out.push(base + sigma_v * r.next_normal());
            }
        }
        out
    };

    // Case A: Ideal linear PAM-4 [-3, -1, +1, +3] with exact AWGN sigma_v = 0.09 V.
    let linear_levels = [-3.0_f64, -1.0, 1.0, 3.0];
    let sigma_v = 0.09_f64;
    let wave_lin = synth_pam4(linear_levels, sigma_v, 0x1111_2222);

    let opts = Pam4EyeOptions::new(fs, sym_rate)
        .with_target_ber(1e-12)
        .with_tdecq_target_ser(4.8e-4);
    let rep_lin = analyze_pam4_eye(&wave_lin, &opts).unwrap();

    // Check RLM = 1.000, ES1 = 1/3, ES2 = 1/3 within < 0.8%.
    assert!(
        (rep_lin.rlm - 1.0).abs() < 0.008,
        "linear PAM-4 RLM {} drifted from 1.0",
        rep_lin.rlm
    );
    assert!((rep_lin.es1 - (1.0 / 3.0)).abs() < 0.005);
    assert!((rep_lin.es2 - (1.0 / 3.0)).abs() < 0.005);

    // Analytical VEC and TDECQ for uniform linear PAM-4 with AWGN sigma_v:
    let q12 = q_factor_from_ber(1e-12).unwrap();
    let eh_exact = 2.0 - 2.0 * q12 * sigma_v;
    let vec_exact_db = 20.0 * (2.0 / eh_exact).log10();

    let qt = q_factor_from_ber((2.0 / 3.0) * 4.8e-4).unwrap();
    let sigma_ideal = 6.0 / (6.0 * qt); // OMA=6 -> 1/qt ≈ 0.2929 V
    let tdecq_exact_db = -5.0 * (1.0 - (sigma_v / sigma_ideal).powi(2)).log10();

    for (idx, eye) in rep_lin.eyes.iter().enumerate() {
        assert!(
            (eye.vec_db - vec_exact_db).abs() < 0.6,
            "sub-eye {idx} VEC {:.3} dB vs exact {:.3} dB",
            eye.vec_db,
            vec_exact_db
        );
        assert!(eye.eye_width_ui > 0.75);
        assert_eq!(eye.horizontal_bathtub.len(), 101);
    }

    assert!(
        (rep_lin.tdecq_db - tdecq_exact_db).abs() < 0.08,
        "linear PAM-4 TDECQ {:.4} dB vs exact {:.4} dB",
        rep_lin.tdecq_db,
        tdecq_exact_db
    );

    // Verify chunked streaming Pam4EyeAccumulator matches monolithic report identically.
    let mut acc = Pam4EyeAccumulator::new(&opts, linear_levels, -3.5, 3.5).unwrap();
    for chunk in wave_lin.chunks(257) {
        acc.push_chunk(chunk).unwrap();
    }
    let rep_stream = acc.finish().unwrap();
    assert!((rep_stream.rlm - rep_lin.rlm).abs() < 1e-12);
    assert!((rep_stream.tdecq_db - rep_lin.tdecq_db).abs() < 1e-12);

    // Case B: Compressed inner levels [-3.0, -0.8, +0.9, +3.0] -> exact RLM = 0.800!
    let asym_levels = [-3.0_f64, -0.8, 0.9, 3.0];
    let wave_asym = synth_pam4(asym_levels, 0.05, 0x3333_4444);
    let rep_asym = analyze_pam4_eye(&wave_asym, &opts).unwrap();

    assert!(
        (rep_asym.rlm - 0.80).abs() < 0.01,
        "compressed PAM-4 RLM {:.4} vs exact 0.8000",
        rep_asym.rlm
    );
    assert!((rep_asym.es1 - (0.8 / 3.0)).abs() < 0.005);
    assert!((rep_asym.es2 - (0.9 / 3.0)).abs() < 0.005);
    assert!(
        rep_asym.tdecq_db > rep_lin.tdecq_db,
        "compressed RLM=0.80 eye should carry higher TDECQ penalty"
    );
}

#[test]
fn cyclostationary_lptv_sideband_folding_and_am_pm_decomposition() {
    let mut rng = Rng::new(0x504E_4F49_5345_0021);
    let fs = 4096.0_f64;
    let nfft = 256usize;
    let lo_bin = 16usize; // f_lo = 256 Hz -> exactly 16 cycles per FFT window
    let off_bin = 3isize; // f_off = 48 Hz
    let n_total = 131_072usize; // 1023 overlapped 50% segments -> low variance!

    // 1. LPTV cosine mixer: y[n] = (a0 + a1 * cos(w_lo n)) * w[n] with unit-variance white noise w[n]
    //    Two-sided PSD of w[n] is N0 = 1 / fs.
    //    Complex harmonic gains: H_0 = a0, H_{+1} = H_{-1} = a1 / 2.
    //    Exact folded two-sided PSD at any bin:
    //      S_y(f) = (a0^2 + a1^2 / 2) * N0
    //    Exact cyclic spectral density at alpha_bin = 2 * lo_bin (correlation between f + 2*f_lo and f):
    //      S_y^{2 f_lo}(f) = H_{+1} * conj(H_{-1}) * N0 = (a1^2 / 4) * N0!
    //    Exact cyclic spectral density at alpha_bin = lo_bin:
    //      S_y^{f_lo}(f) = (H_0 * conj(H_{-1}) + H_{+1} * conj(H_0)) * N0 = (a0 * a1) * N0!
    let a0 = 0.6_f64;
    let a1 = 1.2_f64;
    let n0 = 1.0 / fs;

    let mut y = Vec::with_capacity(n_total);
    for n in 0..n_total {
        let w = rng.next_normal();
        let lo = (TAU * (lo_bin as f64) * (n as f64) / (nfft as f64)).cos();
        y.push((a0 + a1 * lo) * w);
    }

    let plan = CyclostationaryPlan::<f64>::new(
        CyclostationaryOptions::new(nfft)
            .with_overlap(nfft / 2)
            .with_window(Window::Hann),
    )
    .unwrap();

    // Verify stationary PSD (`alpha_bin = 0`) against analytical LPTV `fold_lptv_sideband_noise`.
    let h_gains = [
        Complex64::new(0.5 * a1, 0.0),
        Complex64::new(a0, 0.0),
        Complex64::new(0.5 * a1, 0.0),
    ];
    let folded = fold_lptv_sideband_noise(&h_gains, &[n0, n0, n0]).unwrap();
    let expected_s0 = (a0 * a0 + 0.5 * a1 * a1) * n0;
    assert!((folded.total_psd - expected_s0).abs() < 1e-15);

    let cyc0 = plan.cyclic_psd(&y, fs, 0).unwrap();
    let cyc1 = plan.cyclic_psd(&y, fs, lo_bin as isize).unwrap();
    let cyc2 = plan.cyclic_psd(&y, fs, (2 * lo_bin) as isize).unwrap();

    // Average over interior bins away from DC/Nyquist for low-variance comparison.
    let avg_re = |vals: &[Complex64]| -> f64 {
        let mut s = 0.0_f64;
        for &v in &vals[32..96] {
            s += v.re;
        }
        s / 64.0
    };

    let meas_s0 = avg_re(&cyc0.values);
    let meas_s1 = avg_re(&cyc1.values);
    let meas_s2 = avg_re(&cyc2.values);

    let exact_s1 = (a0 * a1) * n0;
    let exact_s2 = (0.25 * a1 * a1) * n0;

    assert!(
        ((meas_s0 - expected_s0) / expected_s0).abs() < 0.04,
        "S^0 mismatch: meas={meas_s0:.4e} exact={expected_s0:.4e}"
    );
    assert!(
        ((meas_s1 - exact_s1) / exact_s1).abs() < 0.06,
        "S^{{f_lo}} mismatch: meas={meas_s1:.4e} exact={exact_s1:.4e}"
    );
    assert!(
        ((meas_s2 - exact_s2) / exact_s2).abs() < 0.08,
        "S^{{2 f_lo}} mismatch: meas={meas_s2:.4e} exact={exact_s2:.4e}"
    );

    // Sideband-folding covariance matrix: verify Hermitian symmetry and exact correlated folding.
    let sb = plan
        .sideband_correlation_matrix(&y, fs, lo_bin, off_bin, 2)
        .unwrap();
    assert_eq!(sb.dim, 5);
    for r in 0..sb.dim {
        assert!(sb.get(r, r).re >= 0.0 && sb.get(r, r).im.abs() < 1e-15);
        for c in 0..sb.dim {
            let diff = sb.get(r, c) - sb.get(c, r).conj();
            assert!(diff.norm() < 1e-15, "sideband covariance not Hermitian");
        }
    }

    // Correlated LPTV folding with a unit-pass gain vector extracts the exact diagonal PSD.
    let mut e_center = vec![Complex64::ZERO; sb.dim];
    e_center[2] = Complex64::new(1.0, 0.0);
    let folded_corr = fold_lptv_correlated_noise(&e_center, &sb.matrix).unwrap();
    assert!((folded_corr - sb.get(2, 2).re).abs() < 1e-15);

    // 2. Carrier AM vs PM noise decomposition on pure-AM and pure-PM modulated carriers!
    // 2. Carrier AM vs PM noise decomposition on narrowband baseband-modulated pure-AM and
    //    pure-PM carriers (baseband bandwidth < f_c / 2 so negative-carrier images do not alias).
    let a_c = 2.0_f64;
    let theta_c = 0.55_f64;
    let carrier_bin = 48usize; // f_c = 768 Hz (Nyquist = 2048 Hz)
    let carrier_phasor = Complex64::new(a_c * theta_c.cos(), a_c * theta_c.sin());

    // Synthesize exact bandlimited real baseband Gaussian noise flat across |f| <= 384 Hz
    // (well below f_c = 768 Hz).
    let rfft_mod = furrier_core::RfftPlan::<f64>::new(n_total).unwrap();
    let white_raw: Vec<f64> = (0..n_total).map(|_| rng.next_normal()).collect();
    let mut mod_spec = rfft_mod.forward(&white_raw).unwrap();
    let cutoff_bin = (n_total * 24) / nfft;
    let mod_scale = 0.02_f64;
    for (k, bin) in mod_spec.iter_mut().enumerate() {
        if k == 0 || k > cutoff_bin {
            *bin = Complex64::ZERO;
        } else {
            *bin = Complex64::new(bin.re * mod_scale, bin.im * mod_scale);
        }
    }
    let mod_noise = rfft_mod.inverse_normalized(&mod_spec).unwrap();
    let expected_mod_psd = (mod_scale * mod_scale) / fs;

    let mut sig_am = Vec::with_capacity(n_total);
    let mut sig_pm = Vec::with_capacity(n_total);

    for (n, &m_noise) in mod_noise.iter().enumerate() {
        let arg = TAU * (carrier_bin as f64) * (n as f64) / (nfft as f64) + theta_c;
        sig_am.push(a_c * (1.0 + m_noise) * arg.cos());
        sig_pm.push(a_c * (arg + m_noise).cos());
    }

    // Average upper/lower sidebands and cyclic correlation at `+2 * carrier_bin` across offsets 5..18.
    let eval_am_pm = |sig: &[f64]| -> (f64, f64) {
        let s0 = plan.cyclic_psd(sig, fs, 0).unwrap();
        let s2c = plan
            .cyclic_psd(sig, fs, (2 * carrier_bin) as isize)
            .unwrap();
        let mut am_sum = 0.0_f64;
        let mut pm_sum = 0.0_f64;
        let mut cnt = 0usize;

        for off in 5usize..18 {
            let usb_bin = carrier_bin + off;
            let lsb_bin = carrier_bin - off;
            let k_neg =
                ((off as isize) - (carrier_bin as isize)).rem_euclid(nfft as isize) as usize;
            let dec = am_pm_decomposition(
                carrier_phasor,
                s0.values[usb_bin].re,
                s0.values[lsb_bin].re,
                s2c.values[k_neg],
            )
            .unwrap();
            am_sum += dec.am_psd;
            pm_sum += dec.pm_psd;
            cnt += 1;
        }
        (am_sum / (cnt as f64), pm_sum / (cnt as f64))
    };

    let (am_from_am, pm_from_am) = eval_am_pm(&sig_am);
    let (am_from_pm, pm_from_pm) = eval_am_pm(&sig_pm);

    // Pure AM signal: AM matches theory within < 0.5 dB, PM suppressed by > 25 dB!
    assert!(
        (10.0 * (am_from_am / expected_mod_psd).log10()).abs() < 0.5,
        "pure AM signal: AM PSD {am_from_am:.4e} vs exact {expected_mod_psd:.4e}"
    );
    assert!(
        am_from_am / pm_from_am.max(1e-30) > 300.0,
        "pure AM signal: expected > 25 dB PM rejection, got {:.1} dB",
        10.0 * (am_from_am / pm_from_am.max(1e-30)).log10()
    );

    // Pure PM signal: PM matches theory within < 0.5 dB, AM suppressed by > 25 dB!
    assert!(
        (10.0 * (pm_from_pm / expected_mod_psd).log10()).abs() < 0.5,
        "pure PM signal: PM PSD {pm_from_pm:.4e} vs exact {expected_mod_psd:.4e}"
    );
    assert!(
        pm_from_pm / am_from_pm.max(1e-30) > 300.0,
        "pure PM signal: expected > 25 dB AM rejection, got {:.1} dB",
        10.0 * (pm_from_pm / am_from_pm.max(1e-30)).log10()
    );
}
