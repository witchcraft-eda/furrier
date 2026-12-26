//! Quantitative verification for Phase-6 Sprint FR23:
//! - Lock-free ring-buffered `NUPOLS` real-time streaming convolution (`< 1e-13` vs offline)
//! - Adaptive `LMS`/`NLMS`/`RLS`, joint `FFE`+`DFE` opening a closed 56G channel eye, and
//!   Joseph-form scalar/block Kalman filters
//! - DFT-modulated `PolyphaseChannelizer` (`> 90 dB` adjacent-channel rejection) &
//!   `PolyphaseSynthesizer` (`DDC` / `DUC`)

use std::f64::consts::TAU;

use furrier_core::{Complex64, FftWorkspace};
use furrier_spectral::{
    BlockKalmanFilter, ChannelizerConfig, ConvolveMode, DecisionFeedbackEqualizer, DfeConfig,
    EqualizerModulation, LmsFilter, LockFreeRingBuffer, NlmsFilter, NupolsConfig, NupolsConvolver,
    PolyphaseChannelizer, PolyphaseSynthesizer, PrbsGenerator, RlsFilter, ScalarKalmanFilter,
    StreamingConvolver, convolve_fft,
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
}

#[test]
fn nupols_and_lock_free_streaming_convolver_match_offline_to_sub_1e13() {
    let mut rng = Rng64::new(0x4E55_504F_0001);

    // Long dispersive channel/EM impulse response (3100 taps -> 4 geometric tiers: 64/128/256/512).
    let kernel_len = 3100_usize;
    let kernel: Vec<f64> = (0..kernel_len)
        .map(|i| {
            let decay = (-(i as f64) * 0.0022).exp();
            decay * (0.6 * ((i as f64) * 0.071).cos() + 0.4 * rng.gaussian())
        })
        .collect();

    let sig_len = 4096_usize;
    let signal: Vec<f64> = (0..sig_len).map(|_| rng.gaussian()).collect();

    // Exact offline linear convolution oracle.
    let full_ref = convolve_fft(&signal, &kernel, ConvolveMode::Full).unwrap();

    // Pad input with zeros so we stream the entire convolution tail through NUPOLS.
    let b0 = 64_usize;
    let total_blocks = full_ref.len().div_ceil(b0);
    let mut padded_in = vec![0.0_f64; total_blocks * b0];
    padded_in[..sig_len].copy_from_slice(&signal);

    let cfg = NupolsConfig::new(b0)
        .with_max_block_size(512)
        .with_partitions_per_tier(2);
    let mut nupols = NupolsConvolver::<f64>::new(&kernel, cfg).unwrap();

    assert_eq!(nupols.block_size(), b0);
    assert_eq!(nupols.tier_block_sizes(), vec![64, 128, 256, 512]);

    let mut ws = FftWorkspace::new();
    let mut nupols_out = Vec::with_capacity(padded_in.len());
    let mut blk_out = vec![0.0_f64; b0];

    for chunk in padded_in.chunks_exact(b0) {
        nupols
            .process_block_with(chunk, &mut blk_out, &mut ws)
            .unwrap();
        nupols_out.extend_from_slice(&blk_out);
    }

    let max_err = full_ref
        .iter()
        .zip(nupols_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    assert!(
        max_err < 1e-13,
        "NUPOLS max error vs offline convolution expected < 1e-13, got {max_err:.3e}"
    );

    // Verify LockFreeRingBuffer wrap-around & StreamingConvolver with prime-sized push/pop chunks.
    let ring = LockFreeRingBuffer::<f64>::new(100).unwrap();
    assert_eq!(ring.capacity(), 128);

    let mut pushed_total = 0_usize;
    let mut popped_total = 0_usize;
    let mut recovered = Vec::with_capacity(sig_len);
    let mut tmp_pop = vec![0.0_f64; 37];

    while popped_total < sig_len {
        if pushed_total < sig_len {
            let end = (pushed_total + 19).min(sig_len);
            pushed_total += ring.push_slice(&signal[pushed_total..end]);
        }

        let got = ring.pop_slice(&mut tmp_pop);
        recovered.extend_from_slice(&tmp_pop[..got]);
        popped_total += got;
    }

    assert_eq!(recovered, signal);

    let mut stream_conv = StreamingConvolver::<f64>::new(&kernel, cfg, 256).unwrap();
    let mut stream_out = Vec::with_capacity(padded_in.len());
    let mut in_pos = 0_usize;

    while stream_out.len() < padded_in.len() {
        if in_pos < padded_in.len() {
            let end = (in_pos + 29).min(padded_in.len());
            in_pos += stream_conv.push_input(&padded_in[in_pos..end]);
        }

        let _ = stream_conv.pump_with(&mut ws).unwrap();
        let got = stream_conv.pop_output(&mut tmp_pop);
        stream_out.extend_from_slice(&tmp_pop[..got]);
    }

    let stream_err = full_ref
        .iter()
        .zip(stream_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    assert!(
        stream_err < 1e-13,
        "StreamingConvolver max error expected < 1e-13, got {stream_err:.3e}"
    );
}

#[test]
fn rls_dfe_opens_closed_56g_serdes_eye_and_kalman_filters_converge() {
    let mut rng = Rng64::new(0x5664_DFE1_0002);

    // 1. Severely dispersive 56G SerDes channel with pre-cursor + heavy multi-tap post-cursor ISI
    // (sum |h_isi| = 1.44 > |h_main| = 1.0 -> raw eye is 100% CLOSED!).
    let ch = [0.16, 1.0, 0.56, 0.34, 0.19, 0.10, -0.06, 0.03];
    let cursor_delay = 1_usize;

    let mut prbs = PrbsGenerator::new(0x5664_1234);
    let n_train = 400_usize;
    let n_eval = 4000_usize;
    let total_syms = n_train + n_eval + 32;
    let tx_nrz: Vec<f64> = (0..total_syms)
        .map(|_| if prbs.next_bit() == 0 { -1.0 } else { 1.0 })
        .collect();

    let rx_nrz: Vec<f64> = (0..total_syms)
        .map(|n| {
            let mut acc = 0.0;

            for (k, &h) in ch.iter().enumerate() {
                if n >= k {
                    acc += h * tx_nrz[n - k];
                }
            }

            acc + 0.015 * rng.gaussian()
        })
        .collect();

    // Confirm raw channel eye before equalization is completely closed (minimum inner margin < 0).
    let mut raw_min_pos = f64::INFINITY;
    let mut raw_max_neg = f64::NEG_INFINITY;
    let mut raw_errors = 0_usize;

    for n in n_train..(n_train + n_eval) {
        let rx = rx_nrz[n + cursor_delay];
        let tx = tx_nrz[n];

        if tx > 0.0 {
            raw_min_pos = raw_min_pos.min(rx);
            if rx < 0.0 {
                raw_errors += 1;
            }
        } else {
            raw_max_neg = raw_max_neg.max(rx);
            if rx >= 0.0 {
                raw_errors += 1;
            }
        }
    }

    let raw_eye_opening = raw_min_pos - raw_max_neg;
    assert!(
        raw_eye_opening < 0.0 && raw_errors > 200,
        "test channel should start with a fully closed eye (raw_opening={raw_eye_opening:.3}, raw_errors={raw_errors})"
    );

    // Equalize with joint FFE (7 taps, cursor at 2) + DFE (6 post-cursor taps) adapted via RLS.
    let ffe_cursor = 2_usize;
    let total_delay = cursor_delay + ffe_cursor;
    let mut dfe = DecisionFeedbackEqualizer::<f64>::new(
        DfeConfig::rls(7, 6, EqualizerModulation::Nrz).with_cursor_tap(ffe_cursor),
    )
    .unwrap();

    for n in 0..n_train {
        let _ = dfe.train_symbol(rx_nrz[n + total_delay], tx_nrz[n]);
    }

    let mut eq_min_pos = f64::INFINITY;
    let mut eq_max_neg = f64::NEG_INFINITY;
    let mut eq_errors = 0_usize;

    for n in n_train..(n_train + n_eval) {
        let (eq_y, dec, _) = dfe.equalize_symbol(rx_nrz[n + total_delay], true);
        let tx = tx_nrz[n];

        if (dec - tx).abs() > 0.5 {
            eq_errors += 1;
        }

        if tx > 0.0 {
            eq_min_pos = eq_min_pos.min(eq_y);
        } else {
            eq_max_neg = eq_max_neg.max(eq_y);
        }
    }

    let eq_eye_opening = eq_min_pos - eq_max_neg;
    assert_eq!(
        eq_errors, 0,
        "RLS FFE+DFE must achieve 0 errors on 56G channel"
    );
    assert!(
        eq_eye_opening > 1.5,
        "RLS FFE+DFE must open closed eye wide (expected > 1.50 V out of 2.0 V, got {eq_eye_opening:.3} V)"
    );

    // 2. Also verify PAM-4 RLS FFE+DFE opens a closed PAM-4 channel eye with 0 symbol errors.
    let pam4_levels = [-3.0, -1.0, 1.0, 3.0];
    let tx_pam4: Vec<f64> = (0..total_syms)
        .map(|_| {
            let b0 = prbs.next_bit() as usize;
            let b1 = prbs.next_bit() as usize;
            pam4_levels[(b0 << 1) | b1]
        })
        .collect();
    let rx_pam4: Vec<f64> = (0..total_syms)
        .map(|n| {
            let mut acc = 0.0;

            for (k, &h) in ch.iter().enumerate() {
                if n >= k {
                    acc += h * tx_pam4[n - k];
                }
            }

            acc + 0.02 * rng.gaussian()
        })
        .collect();

    let mut pam4_dfe = DecisionFeedbackEqualizer::<f64>::new(
        DfeConfig::rls(7, 6, EqualizerModulation::Pam4(pam4_levels)).with_cursor_tap(ffe_cursor),
    )
    .unwrap();

    for n in 0..n_train {
        let _ = pam4_dfe.train_symbol(rx_pam4[n + total_delay], tx_pam4[n]);
    }

    let mut pam4_errs = 0_usize;

    for n in n_train..(n_train + n_eval) {
        let (_, dec, _) = pam4_dfe.equalize_symbol(rx_pam4[n + total_delay], true);

        if (dec - tx_pam4[n]).abs() > 0.5 {
            pam4_errs += 1;
        }
    }

    assert_eq!(
        pam4_errs, 0,
        "PAM-4 RLS FFE+DFE must achieve 0 symbol errors"
    );

    // 3. System identification parity for LMS, NLMS, and RLS.
    let plant = [0.6, -0.35, 0.22, -0.11, 0.05];
    let x_id: Vec<f64> = (0..1200).map(|_| rng.gaussian()).collect();
    let d_id: Vec<f64> = (0..x_id.len())
        .map(|n| {
            let mut acc = 0.0;

            for (k, &h) in plant.iter().enumerate() {
                if n >= k {
                    acc += h * x_id[n - k];
                }
            }

            acc
        })
        .collect();

    let mut lms = LmsFilter::<f64>::new(plant.len(), 0.03).unwrap();
    let mut nlms = NlmsFilter::<f64>::new(plant.len(), 0.5, 1e-6).unwrap();
    let mut rls = RlsFilter::<f64>::new(plant.len(), 0.99, 0.01).unwrap();

    for i in 0..x_id.len() {
        let _ = lms.step(x_id[i], d_id[i]);
        let _ = nlms.step(x_id[i], d_id[i]);
        let _ = rls.step(x_id[i], d_id[i]);
    }

    for (k, &expected) in plant.iter().enumerate() {
        assert!((lms.weights()[k] - expected).abs() < 1e-4);
        assert!((nlms.weights()[k] - expected).abs() < 1e-6);
        assert!((rls.weights()[k] - expected).abs() < 1e-9);
    }

    // 4. Scalar & 2D Block Joseph-form Kalman filter tracking and covariance PSD checks.
    let mut skf = ScalarKalmanFilter::<f64>::new(1.0, 1.0, 1e-5, 0.25, 0.0, 10.0).unwrap();

    for _ in 0..400 {
        let meas = 3.5 + 0.5 * rng.gaussian();
        let _ = skf.step(meas);
    }

    assert!((skf.state() - 3.5).abs() < 0.08);
    assert!(skf.variance() > 0.0 && skf.variance() < 0.02);

    // 2D constant-velocity tracker: x_k = [pos, vel]^T, dt = 0.1, true vel = 2.0.
    let dt = 0.1_f64;
    let mut bkf = BlockKalmanFilter::<f64>::new(
        2,
        1,
        &[1.0, dt, 0.0, 1.0],
        &[1.0, 0.0],
        &[1e-6, 0.0, 0.0, 1e-6],
        &[0.04],
        &[0.0, 0.0],
        &[5.0, 0.0, 0.0, 5.0],
    )
    .unwrap();

    for step in 1..=300 {
        let true_pos = 2.0 * (step as f64) * dt;
        let meas = true_pos + 0.2 * rng.gaussian();
        bkf.step(&[meas]).unwrap();
    }

    let final_pos = 2.0 * 300.0 * dt;
    assert!((bkf.state()[0] - final_pos).abs() < 0.15);
    assert!((bkf.state()[1] - 2.0).abs() < 0.05);

    // Verify symmetric positive-definite posterior covariance (Joseph form).
    let cov = bkf.covariance();
    assert!((cov[1] - cov[2]).abs() < 1e-15);
    let det = cov[0] * cov[3] - cov[1] * cov[2];
    assert!(cov[0] > 0.0 && cov[3] > 0.0 && det > 0.0);
}

#[test]
fn polyphase_channelizer_achieves_over_90db_adjacent_channel_rejection_and_synthesis() {
    let m = 16_usize;
    let cfg = ChannelizerConfig::new(m)
        .with_taps_per_channel(16)
        .with_stopband_attenuation_db(105.0)
        .with_cutoff_scale(0.82);

    let mut ddc = PolyphaseChannelizer::<f64>::new(cfg).unwrap();
    let mut ws = FftWorkspace::new();

    // Inject a complex tone centered in Channel k0 = 5 (plus slight offset inside the passband).
    let k0 = 5_usize;
    let num_frames = 80_usize;
    let total_samples = num_frames * m;
    let norm_freq = (k0 as f64) / (m as f64) + 0.004;

    let wideband: Vec<Complex64> = (0..total_samples)
        .map(|n| {
            let phase = TAU * norm_freq * (n as f64);
            let (s, c) = phase.sin_cos();
            Complex64::new(c, s)
        })
        .collect();

    let mut channel_power = vec![0.0_f64; m];
    let mut frame_out = vec![Complex64::new(0.0, 0.0); m];
    let settle_frames = 20_usize;

    for (f_idx, frame) in wideband.chunks_exact(m).enumerate() {
        ddc.process_frame_with(frame, &mut frame_out, &mut ws)
            .unwrap();

        if f_idx >= settle_frames {
            for k in 0..m {
                channel_power[k] += frame_out[k].norm_sqr();
            }
        }
    }

    let main_power = channel_power[k0];
    let mut worst_leakage_db = f64::NEG_INFINITY;

    for (k, &pwr) in channel_power.iter().enumerate() {
        if k == k0 {
            continue;
        }

        let rej_db = 10.0 * (pwr.max(1e-30) / main_power).log10();
        worst_leakage_db = worst_leakage_db.max(rej_db);
    }

    let adjacent_rejection_db = -worst_leakage_db;
    assert!(
        adjacent_rejection_db > 90.0,
        "polyphase channelizer adjacent-channel rejection expected > 90 dB, got {adjacent_rejection_db:.2} dB"
    );

    // Verify PolyphaseChannelizer -> PolyphaseSynthesizer round-trip preserves channel tone purity.
    let mut ddc_rt = PolyphaseChannelizer::<f64>::new(cfg).unwrap();
    let mut duc_rt = PolyphaseSynthesizer::<f64>::new(cfg).unwrap();
    let mut recon = Vec::with_capacity(total_samples);
    let mut wb_frame = vec![Complex64::new(0.0, 0.0); m];

    for frame in wideband.chunks_exact(m) {
        ddc_rt
            .process_frame_with(frame, &mut frame_out, &mut ws)
            .unwrap();
        duc_rt
            .process_frame_with(&frame_out, &mut wb_frame, &mut ws)
            .unwrap();
        recon.extend_from_slice(&wb_frame);
    }

    // Measure reconstructed carrier amplitude & spectral purity after filterbank group delay.
    let steady = &recon[(36 * m)..(total_samples - 4 * m)];
    let mut corr = Complex64::new(0.0, 0.0);
    let mut energy = 0.0_f64;

    for (idx, &y) in steady.iter().enumerate() {
        let phase = TAU * norm_freq * ((idx + 36 * m) as f64);
        let (s, c) = phase.sin_cos();
        let ref_tone = Complex64::new(c, s);
        corr += y * ref_tone.conj();
        energy += y.norm_sqr();
    }

    let tone_energy = corr.norm_sqr() / (steady.len() as f64);
    let residual_energy = (energy - tone_energy).max(1e-30);
    let purity_db = 10.0 * (tone_energy / residual_energy).log10();
    let gain_linear = (tone_energy / (steady.len() as f64)).sqrt();

    assert!(
        (gain_linear - 1.0).abs() < 0.02,
        "DDC->DUC passband gain expected ~1.0, got {gain_linear:.4}"
    );
    assert!(
        purity_db > 70.0,
        "DDC->DUC reconstructed tone spectral purity expected > 70 dB, got {purity_db:.2} dB"
    );
}
