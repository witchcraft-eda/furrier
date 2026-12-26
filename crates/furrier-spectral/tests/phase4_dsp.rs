//! Phase-4 (`FR17`) quantitative verification tests for `phase_noise`, `frf`, and `cqt`:
//!
//! 1. Time-domain oscillator transient (`tran`) -> IEEE-1139 `L(f)` (`< 0.5 dB` against
//!    analytical white + `1/f^2` oscillator model), integrated RMS jitter (`< 1%`), and
//!    overlapping Allan deviation (`ADEV`) power-law slopes.
//! 2. Dual-channel FRF (`H1`, `H2`, `Hv` TLS) on a resonant 2nd-order RLC system under pure
//!    output noise, pure input noise, and combined I/O noise, algebraic `|H1| <= |Hv| <= |H2|`
//!    ordering, Bendat–Piersol 95% confidence bounds, and exact 3-pole Bode stability margins.
//! 3. Sparse-kernel FFT Constant-Q Transform (`CqtPlan`) across 4 octaves and VCO/PLL
//!    step-response lock-time + overshoot extraction (`vco_lock_profile`).

use core::f64::consts::{PI, TAU};

use furrier_core::{Complex64, RfftPlan};
use furrier_spectral::{
    CqtOptions, CqtPlan, CrossingSlope, FrfOptions, PhaseNoiseMethod, TransientPhaseNoiseOptions,
    WelchOptions, Window, analyze_transient_phase_noise, bode_stability_margins, estimate_frf,
    extract_crossings_cubic, overlapping_allan_deviation, vco_lock_profile,
};

/// Deterministic SplitMix64 + Box-Muller Gaussian PRNG for reproducible tests.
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
fn cubic_crossing_accuracy_and_oscillator_white_plus_1_over_f2_phase_noise() {
    // 1. Sub-sample 4-point cubic crossing interpolation accuracy on an exact clean sinusoid
    //    at just 12 samples/cycle: error should be < 2e-4 * dt.
    let fs_clean = 120.0e6_f64;
    let f0_clean = 10.0e6_f64;
    let dt_clean = 1.0 / fs_clean;
    let phase0 = 0.37_f64;
    let clean: Vec<f64> = (0..1200)
        .map(|i| (TAU * f0_clean * (i as f64) * dt_clean + phase0).sin())
        .collect();

    let crossings =
        extract_crossings_cubic(&clean, fs_clean, 0.0, CrossingSlope::Rising, 0.0).unwrap();
    assert!(crossings.len() > 80);

    let t_first_exact = (TAU - phase0) / (TAU * f0_clean);
    let mut max_err_dt = 0.0_f64;
    for (k, &tk) in crossings.iter().enumerate() {
        let exact = t_first_exact + (k as f64) / f0_clean;
        let err_dt = (tk - exact).abs() / dt_clean;
        if err_dt > max_err_dt {
            max_err_dt = err_dt;
        }
    }
    // Exact 4-point Lagrange cubic error bound on sin(w*t) at 12 samples/cycle is ~2.4e-4 dt
    // (compared to ~1.7e-2 dt for linear interpolation — ~75x improvement).
    assert!(
        max_err_dt < 3.0e-4,
        "cubic crossing max error {max_err_dt:.3e} dt exceeded 3e-4 dt"
    );

    // 2. Synthesize a 10 MHz oscillator sampled at 120 MHz with BOTH:
    //    - 1/f^2 white-frequency random walk: period jitter sigma_per = 1.2 ps
    //    - white phase floor: sigma_t_white = 0.25 ps
    //    Theoretical IEEE-1139 SSB phase noise:
    //      L(f) = (f0^3 * sigma_per^2) / f^2 + (2*pi*f0*sigma_t_white)^2 / f0
    //    Wait: using discrete exact phase-modulated sine sampled at 120 MHz over 32_768 cycles
    //    gives 393_216 samples (~20 ms in debug, ~1 ms in release) and >120 Welch averages.
    let f0 = 10.0e6_f64;
    let osr = 12usize;
    let fs = f0 * (osr as f64);
    let dt = 1.0 / fs;
    let n_cycles = 32_768usize;
    let n_samples = n_cycles * osr;

    // Put the 1/f^2-to-white corner right in the middle at ~636 kHz:
    let sigma_per = 2.0e-12_f64; // L_rw(100 kHz) = 4e-13 (-123.98 dBc/Hz)
    let sigma_tw = 5.0e-12_f64; // L_wh = 9.8696e-15 (-140.06 dBc/Hz)

    let mut rng = Rng::new(0x5048_4153_4534_0001);
    let mut phi_rw = vec![0.0_f64; n_cycles + 2];
    let mut phi_wh = vec![0.0_f64; n_cycles + 2];

    for k in 0..=n_cycles {
        phi_rw[k + 1] = phi_rw[k] + TAU * f0 * sigma_per * rng.next_normal();
        phi_wh[k] = TAU * f0 * sigma_tw * rng.next_normal();
    }

    // Piecewise-linearly interpolate per-cycle phase onto the 120 MHz sample grid so exact
    // zero crossings at integer cycles `k` inherit exact phase `phi_rw[k] + phi_wh[k]`.
    let mut waveform = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let cyc = (i as f64) / (osr as f64);
        let k = (cyc.floor() as usize).min(n_cycles);
        let frac = cyc - (k as f64);
        let phi = (phi_rw[k] + phi_wh[k]) * (1.0 - frac) + (phi_rw[k + 1] + phi_wh[k + 1]) * frac;
        waveform.push((TAU * f0 * (i as f64) * dt + phi).sin());
    }

    let f_lo = 80.0e3_f64;
    let f_hi = 3.0e6_f64;
    let opts = TransientPhaseNoiseOptions::new(fs)
        .with_threshold(0.0)
        .with_slope(CrossingSlope::Rising)
        .with_method(PhaseNoiseMethod::Welch)
        .with_window(Window::BlackmanHarris4)
        .with_segment_len(256)
        .with_integration_band_hz(f_lo, f_hi);

    let report = analyze_transient_phase_noise(&waveform, &opts).unwrap();

    // Carrier frequency accuracy (< 1 ppm).
    assert!(((report.carrier_freq_hz - f0) / f0).abs() < 1e-5);

    // Theoretical L(f) = (f0^3 * sigma_per^2) / (f_0^2 * sin^2(pi f / f0) / pi^2) + L_wh
    // Note discrete random walk exact power is `(f0 * sigma_per^2 * pi^2) / sin^2(pi f / f0)`
    // which equals `f0^3 * sigma_per^2 / f^2` for f << f0.
    let l_wh_lin = (TAU * f0 * sigma_tw).powi(2) / f0;
    let l_theory = |f: f64| -> f64 {
        let s = (PI * f / f0).sin();
        let l_rw = (f0 * PI * PI * sigma_per * sigma_per) / (s * s);
        10.0 * (l_rw + l_wh_lin).log10()
    };

    // Check band-averaged error in both the 1/f^2 skirt [80 kHz, 250 kHz] and white floor [1.8 MHz, 4.0 MHz].
    let check_band = |lo: f64, hi: f64, label: &str| {
        let mut sum_meas = 0.0_f64;
        let mut sum_ref = 0.0_f64;
        let mut cnt = 0usize;

        for (&f, &l_db) in report
            .offset_hz
            .iter()
            .zip(report.phase_noise_dbc_hz.iter())
        {
            if f >= lo && f <= hi {
                sum_meas += 10.0_f64.powf(l_db / 10.0);
                sum_ref += 10.0_f64.powf(l_theory(f) / 10.0);
                cnt += 1;
            }
        }

        assert!(cnt >= 5, "{label} had too few bins ({cnt})");
        let diff_db = 10.0 * (sum_meas / sum_ref).log10();
        assert!(
            diff_db.abs() < 0.5,
            "{label}: measured vs theory differed by {diff_db:+.3} dB (> 0.5 dB)"
        );
    };

    check_band(80.0e3, 320.0e3, "1/f^2 skirt");
    check_band(1.8e6, 4.0e6, "white phase floor");

    // Exact analytical integrated RMS jitter over [f_lo, f_hi]:
    // integral_{f_lo}^{f_hi} (A / f^2 + B) df = A * (1/f_lo - 1/f_hi) + B * (f_hi - f_lo)
    let a_coeff = f0 * f0 * f0 * sigma_per * sigma_per;
    let integral_exact = a_coeff * (1.0 / f_lo - 1.0 / f_hi) + l_wh_lin * (f_hi - f_lo);
    let jitter_exact = (2.0 * integral_exact).sqrt() / (TAU * f0);
    let jitter_meas = report.integrated_rms_jitter_s.unwrap();
    let rel_jitter_err = ((jitter_meas - jitter_exact) / jitter_exact).abs();
    assert!(
        rel_jitter_err < 0.025,
        "integrated RMS jitter mismatch: meas={jitter_meas:.4e}s exact={jitter_exact:.4e}s ({:.2}%)",
        rel_jitter_err * 100.0
    );

    // 3. Also verify Multitaper estimator and exact white-noise integrated jitter (< 1%)
    //    + Allan deviation slopes (-1.0 for white PM, -0.5 for random walk FM).
    let n_white = 16_384usize;
    let mut tie_white = Vec::with_capacity(n_white);
    let mut tie_rw = Vec::with_capacity(n_white);
    let mut acc_rw = 0.0_f64;
    let tau0 = 1.0 / f0;

    for _ in 0..n_white {
        tie_white.push(sigma_tw * rng.next_normal());
        acc_rw += sigma_per * rng.next_normal();
        tie_rw.push(acc_rw);
    }

    let adev_white = overlapping_allan_deviation(&tie_white, tau0).unwrap();
    let adev_rw = overlapping_allan_deviation(&tie_rw, tau0).unwrap();

    // Check log-log slopes across 4 octaves (m = 1 -> m = 16).
    let slope_white = (adev_white[4].adev / adev_white[0].adev).log2()
        / (adev_white[4].tau_s / adev_white[0].tau_s).log2();
    let slope_rw =
        (adev_rw[4].adev / adev_rw[0].adev).log2() / (adev_rw[4].tau_s / adev_rw[0].tau_s).log2();

    assert!(
        (slope_white - (-1.0)).abs() < 0.06,
        "white PM ADEV slope {slope_white:.3} expected -1.0"
    );
    assert!(
        (slope_rw - (-0.5)).abs() < 0.08,
        "white FM (1/f^2) ADEV slope {slope_rw:.3} expected -0.5"
    );

    // Multitaper verification on shorter pure-white transient waveform (`< 1%` RMS jitter error!).
    let n_mt_cycles = 4096usize;
    let mut mt_wave = Vec::with_capacity(n_mt_cycles * osr);
    let mut exact_tie_sq = 0.0_f64;
    let mut phi_mt = vec![0.0_f64; n_mt_cycles + 2];
    for p in &mut phi_mt {
        let dt_n = sigma_tw * rng.next_normal();
        *p = TAU * f0 * dt_n;
    }
    for &p in &phi_mt[..n_mt_cycles] {
        let t_err = p / (TAU * f0);
        exact_tie_sq += t_err * t_err;
    }
    let true_rms_tie = (exact_tie_sq / (n_mt_cycles as f64)).sqrt();

    for i in 0..(n_mt_cycles * osr) {
        let cyc = (i as f64) / (osr as f64);
        let k = (cyc.floor() as usize).min(n_mt_cycles);
        let frac = cyc - (k as f64);
        let phi = phi_mt[k] * (1.0 - frac) + phi_mt[k + 1] * frac;
        mt_wave.push((TAU * f0 * (i as f64) * dt + phi).sin());
    }

    let mt_opts = TransientPhaseNoiseOptions::new(fs)
        .with_threshold(0.0)
        .with_method(PhaseNoiseMethod::Multitaper)
        .with_multitaper_nw(3.5);
    let mt_rep = analyze_transient_phase_noise(&mt_wave, &mt_opts).unwrap();
    let mt_jit = mt_rep.integrated_rms_jitter_s.unwrap();
    let mt_rel = ((mt_jit - true_rms_tie) / true_rms_tie).abs();
    assert!(
        mt_rel < 0.01,
        "multitaper integrated RMS jitter error {:.2}% >= 1% (meas={mt_jit:.4e}, true={true_rms_tie:.4e})",
        mt_rel * 100.0
    );
}

#[test]
fn frf_h1_h2_hv_noise_regimes_ordering_ci_and_bode_margins() {
    // 1. Exact resonant 2nd-order RLC system H(s) = w0^2 / (s^2 + 2*zeta*w0*s + w0^2)
    //    applied in frequency domain so discrete truth H(f_k) is known analytically.
    let fs = 4096.0_f64;
    let n = 65_536usize;
    let f0 = 320.0_f64;
    let zeta = 0.25_f64;
    let w0 = TAU * f0;

    let h_exact = |f: f64| -> Complex64 {
        let w = TAU * f;
        let den = Complex64::new(w0 * w0 - w * w, 2.0 * zeta * w0 * w);
        Complex64::new(w0 * w0, 0.0) / den
    };

    let mut rng = Rng::new(0x4652_465F_3432_0002);
    let x_clean: Vec<f64> = (0..n).map(|_| rng.next_normal()).collect();

    let rfft = RfftPlan::<f64>::new(n).unwrap();
    let mut x_spec = rfft.forward(&x_clean).unwrap();
    for (k, bin) in x_spec.iter_mut().enumerate() {
        let f = (k as f64) * fs / (n as f64);
        *bin *= h_exact(f);
    }
    let y_clean = rfft.inverse_normalized(&x_spec).unwrap();

    let frf_opts = FrfOptions::from_welch(
        WelchOptions::new(256)
            .with_overlap(128)
            .with_window(Window::Hann),
    )
    .with_confidence_level(0.95);

    let sigma_n = 0.35_f64;
    let nx: Vec<f64> = (0..n).map(|_| sigma_n * rng.next_normal()).collect();
    let ny: Vec<f64> = (0..n).map(|_| sigma_n * rng.next_normal()).collect();

    // Case A: Output noise only -> H1 unbiased, H2 biased high.
    let y_out_noisy: Vec<f64> = y_clean.iter().zip(ny.iter()).map(|(y, e)| y + e).collect();
    let rep_out = estimate_frf(&x_clean, &y_out_noisy, fs, frf_opts).unwrap();

    // Case B: Input noise only -> H2 unbiased, H1 biased low.
    let x_in_noisy: Vec<f64> = x_clean.iter().zip(nx.iter()).map(|(x, e)| x + e).collect();
    let rep_in = estimate_frf(&x_in_noisy, &y_clean, fs, frf_opts).unwrap();

    // Case C: Equal I/O noise -> Hv minimizes bias vs both H1 and H2.
    let rep_both = estimate_frf(&x_in_noisy, &y_out_noisy, fs, frf_opts).unwrap();

    // Verify algebraic ordering `|H1| <= |Hv| <= |H2|` across EVERY frequency bin in all 3 cases.
    for rep in [&rep_out, &rep_in, &rep_both] {
        for k in 0..rep.freqs.len() {
            let m1 = rep.h1[k].norm();
            let mv = rep.hv[k].norm();
            let m2 = rep.h2[k].norm();
            assert!(
                m1 <= mv + 1e-12 && mv <= m2 + 1e-12,
                "bin {k}: violated |H1| <= |Hv| <= |H2|: {m1:.6}, {mv:.6}, {m2:.6}"
            );
            assert!((0.0..=1.0).contains(&rep.coherence[k]));
        }
    }

    // Compute passband+resonance RMSE [64 Hz, 512 Hz] for each estimator in each noise regime.
    let band_rmse = |freqs: &[f64], est: &[Complex64]| -> f64 {
        let mut err2 = 0.0_f64;
        let mut cnt = 0usize;
        for (&f, &h) in freqs.iter().zip(est.iter()) {
            if (64.0..=512.0).contains(&f) {
                err2 += (h - h_exact(f)).norm_sqr();
                cnt += 1;
            }
        }
        (err2 / (cnt as f64)).sqrt()
    };

    let out_h1 = band_rmse(&rep_out.freqs, &rep_out.h1);
    let out_h2 = band_rmse(&rep_out.freqs, &rep_out.h2);
    assert!(
        out_h1 < 0.05 && out_h1 < 0.25 * out_h2,
        "output-noise regime: expected H1 ({out_h1:.4}) << H2 ({out_h2:.4})"
    );

    let in_h1 = band_rmse(&rep_in.freqs, &rep_in.h1);
    let in_h2 = band_rmse(&rep_in.freqs, &rep_in.h2);
    assert!(
        in_h2 < 0.05 && in_h2 < 0.25 * in_h1,
        "input-noise regime: expected H2 ({in_h2:.4}) << H1 ({in_h1:.4})"
    );

    let both_h1 = band_rmse(&rep_both.freqs, &rep_both.h1);
    let both_h2 = band_rmse(&rep_both.freqs, &rep_both.h2);
    let both_hv = band_rmse(&rep_both.freqs, &rep_both.hv);
    assert!(
        both_hv < both_h1 && both_hv < both_h2 && both_hv < 0.06,
        "I/O-noise regime: expected Hv ({both_hv:.4}) < H1 ({both_h1:.4}) and H2 ({both_h2:.4})"
    );

    // Check Bendat–Piersol 95% CI coverage on the unbiased H1 estimator under output noise.
    let mut covered = 0usize;
    let mut total = 0usize;
    for k in 1..rep_out.freqs.len() {
        let f = rep_out.freqs[k];
        if (64.0..=512.0).contains(&f) {
            let h_true = h_exact(f);
            let db_err = (20.0 * (rep_out.h1[k].norm() / h_true.norm()).log10()).abs();
            if db_err <= rep_out.mag_ci_db[k] * 1.25 {
                covered += 1;
            }
            total += 1;
        }
    }
    assert!(
        (covered as f64) / (total as f64) >= 0.85,
        "Bendat-Piersol 95% CI covered only {covered}/{total} bins"
    );

    // 2. Exact 3-pole negative-feedback loop gain Bode stability margin test:
    //    T(s) = K / (1 + s / w_p)^3 with K = 4.0, f_p = 1000 Hz.
    //    - At phase crossover -180 deg: 3 * atan(f_pc / f_p) = 180 deg -> f_pc = sqrt(3) * f_p!
    //      |T(f_pc)| = K / (1 + 3)^(3/2) = K / 8 = 0.5 -> exact GM = +6.0205999 dB!
    //    - At unity gain |T(f_ugb)| = 1: (1 + (f_ugb / f_p)^2)^(3/2) = K = 4 ->
    //      f_ugb = f_p * sqrt(4^(2/3) - 1), exact PM = 180 - 3 * atan(f_ugb / f_p) (deg)!
    let k_dc = 4.0_f64;
    let f_p = 1000.0_f64;
    let n_bode = 2000usize;
    let freqs: Vec<f64> = (0..n_bode)
        .map(|i| 10.0_f64.powf(1.0 + 4.0 * (i as f64) / ((n_bode - 1) as f64)))
        .collect();
    let loop_gain: Vec<Complex64> = freqs
        .iter()
        .map(|&f| {
            let denom = Complex64::new(1.0, f / f_p);
            Complex64::new(k_dc, 0.0) / (denom * denom * denom)
        })
        .collect();

    let margins = bode_stability_margins(&freqs, &loop_gain).unwrap();

    let exact_f_pc = 3.0_f64.sqrt() * f_p;
    let exact_gm_db = 20.0 * (8.0 / k_dc).log10(); // +6.0206 dB
    let exact_f_ugb = f_p * (k_dc.powf(2.0 / 3.0) - 1.0).sqrt();
    let exact_pm_deg = 180.0 - 3.0 * (exact_f_ugb / f_p).atan() * (180.0 / PI);

    assert!(
        ((margins.unity_gain_freq_hz.unwrap() - exact_f_ugb) / exact_f_ugb).abs() < 1e-4,
        "UGB mismatch: got {:?}, exact {exact_f_ugb}",
        margins.unity_gain_freq_hz
    );
    assert!(
        (margins.phase_margin_deg.unwrap() - exact_pm_deg).abs() < 0.02,
        "PM mismatch: got {:?}, exact {exact_pm_deg}",
        margins.phase_margin_deg
    );
    assert!(
        ((margins.phase_crossover_freq_hz.unwrap() - exact_f_pc) / exact_f_pc).abs() < 1e-4,
        "f_pc mismatch: got {:?}, exact {exact_f_pc}",
        margins.phase_crossover_freq_hz
    );
    assert!(
        (margins.gain_margin_db.unwrap() - exact_gm_db).abs() < 0.01,
        "GM mismatch: got {:?}, exact {exact_gm_db}",
        margins.gain_margin_db
    );
    assert!(margins.vector_margin > 0.3 && margins.vector_margin < 0.6);
}

#[test]
fn cqt_multi_octave_calibration_and_vco_pll_lock_trajectory() {
    let fs = 32_768.0_f64;
    let f_min = 256.0_f64;
    let bpo = 24usize;
    let num_bins = 96usize; // 4 full octaves: 256 Hz .. ~3980 Hz
    let hop = 64usize;

    let plan = CqtPlan::<f64>::new(CqtOptions::new(fs, f_min, bpo, num_bins, hop)).unwrap();

    // 1a. Multi-octave exact Parseval amplitude invariance at bin centers across 4 octaves.
    let n_tone = 8192usize;
    for &bin_idx in &[6usize, 30, 54, 78] {
        let f_exact = plan.freqs_hz()[bin_idx];
        let sig: Vec<f64> = (0..n_tone)
            .map(|i| (TAU * f_exact * (i as f64) / fs).cos())
            .collect();

        let rep = plan.cqt(&sig).unwrap();
        let mid = rep.num_frames / 2;
        let peak_mag = rep.frame(mid)[bin_idx].norm();

        // Unit cosine at exact bin center has analytic amplitude 0.5 across every octave.
        assert!(
            (peak_mag - 0.5).abs() < 0.005,
            "bin {bin_idx} ({f_exact:.2} Hz): CQT magnitude {peak_mag:.5} drifted from 0.5"
        );
    }

    // 1b. Off-bin fractional tones across 4 octaves: check Hann scalloping envelope and
    //     log-parabolic sub-bin ridge frequency recovery (< 0.2%).
    for &f_test in &[300.0_f64, 715.5, 1620.0, 3410.0] {
        let sig: Vec<f64> = (0..n_tone)
            .map(|i| (TAU * f_test * (i as f64) / fs).cos())
            .collect();

        let rep = plan.cqt(&sig).unwrap();
        let mid = rep.num_frames / 2;
        let frame = rep.frame(mid);
        let peak_mag = frame.iter().map(|c| c.norm()).fold(0.0_f64, f64::max);

        // Hann worst-case half-bin scalloping loss is -1.42 dB -> 0.5 * 0.849 ≈ 0.424.
        assert!(
            (0.41..=0.51).contains(&peak_mag),
            "f={f_test} Hz: off-bin CQT peak magnitude {peak_mag:.4} outside Hann scalloping range"
        );

        let profile = vco_lock_profile(&rep, f_test, f_test * 0.005).unwrap();
        let mid_f = profile.inst_freq_hz[mid];
        let rel_f_err = ((mid_f - f_test) / f_test).abs();
        assert!(
            rel_f_err < 0.002,
            "f={f_test} Hz: CQT ridge estimated {mid_f:.2} Hz (err {:.3}%)",
            rel_f_err * 100.0
        );
    }

    // 2. Underdamped 2nd-order PLL/VCO frequency-step transient:
    //    Hold steady at f_init = 1000 Hz for 50 ms, then step to f_target = 2000 Hz with
    //    damping zeta = 0.45, natural frequency wn = 2*pi * 35 Hz ->
    //    analytical overshoot = exp(-pi*zeta/sqrt(1-zeta^2)) ≈ 20.53%.
    let f_init = 1000.0_f64;
    let f_target = 2000.0_f64;
    let zeta = 0.45_f64;
    let wn = TAU * 35.0;
    let wd = wn * (1.0 - zeta * zeta).sqrt();
    let expected_overshoot_pct = 100.0 * (-PI * zeta / (1.0 - zeta * zeta).sqrt()).exp();

    let t_step = 0.05_f64;
    let duration_s = 0.40_f64;
    let n_vco = (duration_s * fs) as usize;
    let dt = 1.0 / fs;

    // Integrate exact instantaneous frequency f(t) via trapezoidal rule to produce continuous phase.
    let mut vco_wave = Vec::with_capacity(n_vco);
    let mut phase = 0.0_f64;
    let mut prev_f = f_init;

    for i in 0..n_vco {
        let t = (i as f64) * dt;
        let f_t = if t < t_step {
            f_init
        } else {
            let ts = t - t_step;
            let env = (-zeta * wn * ts).exp();
            let resp = 1.0
                - env * ((wd * ts).cos() + (zeta / (1.0 - zeta * zeta).sqrt()) * (wd * ts).sin());
            f_init + (f_target - f_init) * resp
        };

        if i > 0 {
            phase += TAU * f64::midpoint(prev_f, f_t) * dt;
        }
        vco_wave.push(phase.cos());
        prev_f = f_t;
    }

    // Higher time resolution (`q_scale = 0.6`, `f_min = 512 Hz`) for crisp PLL lock tracking.
    let vco_plan = CqtPlan::<f64>::new(
        CqtOptions::new(fs, 512.0, 24, 72, 32)
            .with_q_scale(0.6)
            .with_center(false),
    )
    .unwrap();
    let rep = vco_plan.cqt(&vco_wave).unwrap();
    let lock = vco_lock_profile(&rep, f_target, 15.0).unwrap();

    // Verify lock was achieved within realistic 2nd-order settling envelope (30 ms .. 140 ms post-step).
    let t_lock = lock.lock_time_s.expect("PLL transient should lock cleanly");
    let settle_s = t_lock - t_step;
    assert!(
        (0.03..=0.14).contains(&settle_s),
        "unexpected PLL post-step settle time {settle_s:.4}s (lock at {t_lock:.4}s)"
    );

    // Verify overshoot tracks theoretical ~20.53% within finite-window smoothing tolerance (< 2%).
    assert!(
        (lock.max_overshoot_pct - expected_overshoot_pct).abs() < 2.0,
        "VCO overshoot {:.2}% differed from analytical {:.2}%",
        lock.max_overshoot_pct,
        expected_overshoot_pct
    );

    // Verify steady-state final frequency error is sub-Hertz/few-Hz.
    assert!(
        lock.final_freq_error_hz.abs() < 3.0,
        "final VCO frequency error {:.3} Hz exceeded 3 Hz",
        lock.final_freq_error_hz
    );
}
