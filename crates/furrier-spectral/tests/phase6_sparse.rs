//! Quantitative verification for Phase-6 Sprint FR24 off-grid sparse spectral recovery:
//! - Newtonized Orthogonal Matching Pursuit (`NOMP`, complex & real)
//! - Adaptive-restart `FISTA` / `LASSO`
//! - Candès–Wakin–Boyd Iteratively Reweighted `L1` (atomic-norm proxy)
//!
//! Verifies resolving sub-Rayleigh closely spaced tones (`df < 1 / T`) from `20%` non-uniform
//! samples to `< 0.05` Rayleigh bins.

use std::f64::consts::TAU;

use furrier_core::Complex64;
use furrier_spectral::{
    FistaOptions, OmpOptions, ReweightedL1Options, sparse_fista_lasso, sparse_omp_spectrum,
    sparse_omp_spectrum_real, sparse_reweighted_l1,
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
fn nomp_resolves_sub_rayleigh_tones_from_20_percent_nonuniform_samples() {
    let mut rng = Rng64::new(0x5A12_5E01_0001);

    // Nominal uniform grid would have N = 256 samples over T = 1.0 s (Rayleigh bin df_R = 1.0 Hz).
    // Take only M = 51 (~20%) non-uniform random timestamps spanning [0.0, 1.0] s!
    let t_span = 1.0_f64;
    let rayleigh_hz = 1.0 / t_span;
    let m_samples = 51_usize;

    let mut times = Vec::with_capacity(m_samples);
    times.push(0.0);
    times.push(t_span);

    for _ in 2..m_samples {
        times.push(rng.uniform() * t_span);
    }

    times.sort_by(|a, b| a.total_cmp(b));

    // Three continuous off-grid tones including a sub-Rayleigh pair separated by ONLY 0.65 bins
    // (18.23 Hz and 18.88 Hz -> delta_f = 0.65 / T < 1.0 / T!) plus a distant tone at 43.41 Hz.
    let true_freqs = [18.23_f64, 18.88_f64, 43.41_f64];
    let true_amps = [
        Complex64::new(1.0, 0.35),
        Complex64::new(-0.75, 0.62),
        Complex64::new(0.85, -0.45),
    ];

    let mut clean_samples = Vec::with_capacity(m_samples);
    let mut noisy_samples = Vec::with_capacity(m_samples);

    for &t in &times {
        let mut acc = Complex64::new(0.0, 0.0);

        for (&f, &c) in true_freqs.iter().zip(true_amps.iter()) {
            let (s, cs) = (TAU * f * t).sin_cos();
            acc += c * Complex64::new(cs, s);
        }

        clean_samples.push(acc);
        noisy_samples.push(acc + Complex64::new(0.012 * rng.gaussian(), 0.012 * rng.gaussian()));
    }

    let opts = OmpOptions::new(3, 0.0, 64.0)
        .with_oversample(8)
        .with_residual_tol(1e-6)
        .with_cyclic_refinement_rounds(32)
        .with_newton_steps(8);

    // 1. Clean 20% non-uniform sub-Rayleigh recovery: exact continuous frequency & amplitude.
    let rep_clean = sparse_omp_spectrum(&times, &clean_samples, &opts).unwrap();
    assert_eq!(rep_clean.tones.len(), 3);

    for (got, (&tf, &ta)) in rep_clean
        .tones
        .iter()
        .zip(true_freqs.iter().zip(true_amps.iter()))
    {
        let bin_err = (got.freq_hz - tf).abs() / rayleigh_hz;
        let amp_err = (got.amplitude - ta).norm_sqr().sqrt();

        assert!(
            bin_err < 1e-3,
            "clean NOMP freq {:.6} Hz vs true {tf:.6} Hz (bin_err={bin_err:.6})",
            got.freq_hz
        );
        assert!(
            amp_err < 5e-3,
            "clean NOMP amplitude error {amp_err:.6} for tone {tf:.2} Hz"
        );
    }

    // 2. Noisy (~36 dB SNR) 20% non-uniform sub-Rayleigh recovery: < 0.05 Rayleigh bin error!
    let rep_noisy = sparse_omp_spectrum(&times, &noisy_samples, &opts).unwrap();
    assert_eq!(rep_noisy.tones.len(), 3);

    for (got, &tf) in rep_noisy.tones.iter().zip(true_freqs.iter()) {
        let bin_err = (got.freq_hz - tf).abs() / rayleigh_hz;

        assert!(
            bin_err < 0.05,
            "noisy 20% non-uniform NOMP freq {:.4} Hz vs true {tf:.4} Hz (bin_err={bin_err:.4} >= 0.05)",
            got.freq_hz
        );
    }

    // 3. Real-signal conjugate-paired NOMP on 20% non-uniform samples with sub-Rayleigh doublet.
    let real_freqs = [14.17_f64, 14.87_f64, 37.62_f64];
    let real_amps = [1.1_f64, 0.85_f64, 0.9_f64];
    let real_phases = [0.3_f64, -1.1_f64, 0.75_f64];

    let real_samples: Vec<f64> = times
        .iter()
        .map(|&t| {
            let mut acc = 0.0;

            for i in 0..3 {
                acc += real_amps[i] * (TAU * real_freqs[i] * t + real_phases[i]).cos();
            }

            acc + 0.01 * rng.gaussian()
        })
        .collect();

    let real_opts = OmpOptions::new(3, 1.0, 60.0)
        .with_oversample(8)
        .with_cyclic_refinement_rounds(12);
    let rep_real = sparse_omp_spectrum_real(&times, &real_samples, &real_opts).unwrap();
    assert_eq!(rep_real.tones.len(), 3);

    for (got, &tf) in rep_real.tones.iter().zip(real_freqs.iter()) {
        let bin_err = (got.freq_hz - tf).abs() / rayleigh_hz;

        assert!(
            bin_err < 0.05,
            "real NOMP freq {:.4} Hz vs true {tf:.4} Hz (bin_err={bin_err:.4} >= 0.05)",
            got.freq_hz
        );
    }
}

#[test]
fn fista_lasso_and_reweighted_l1_recover_off_grid_sparse_spectra_from_20_percent_samples() {
    let mut rng = Rng64::new(0xF157_A001_0002);

    // 52 random non-uniform samples over T = 1.0 s (~20% of a 256-point Nyquist capture).
    let t_span = 1.0_f64;
    let rayleigh_hz = 1.0 / t_span;
    let m_samples = 52_usize;

    let mut times = Vec::with_capacity(m_samples);
    times.push(0.0);
    times.push(t_span);

    for _ in 2..m_samples {
        times.push(rng.uniform() * t_span);
    }

    times.sort_by(|a, b| a.total_cmp(b));

    let true_freqs = [11.37_f64, 29.82_f64, 47.14_f64];
    let true_amps = [
        Complex64::new(1.0, -0.2),
        Complex64::new(-0.8, 0.5),
        Complex64::new(0.7, 0.6),
    ];

    let samples: Vec<Complex64> = times
        .iter()
        .map(|&t| {
            let mut acc = Complex64::new(0.0, 0.0);

            for (&f, &c) in true_freqs.iter().zip(true_amps.iter()) {
                let (s, cs) = (TAU * f * t).sin_cos();
                acc += c * Complex64::new(cs, s);
            }

            acc + Complex64::new(0.015 * rng.gaussian(), 0.015 * rng.gaussian())
        })
        .collect();

    // 1. Adaptive-restart FISTA / LASSO with off-grid Newton + QR debiasing.
    let fista_opts = FistaOptions::new(0.0, 60.0)
        .with_oversample(6)
        .with_lambda_ratio(0.08)
        .with_max_iterations(500)
        .with_tol(1e-5)
        .with_peak_threshold_ratio(0.15)
        .with_refine_off_grid(true);
    let fista_rep = sparse_fista_lasso(&times, &samples, &fista_opts).unwrap();

    assert_eq!(
        fista_rep.recovery.tones.len(),
        3,
        "FISTA expected 3 tones, got {:?}",
        fista_rep.recovery.tones
    );

    for (got, &tf) in fista_rep.recovery.tones.iter().zip(true_freqs.iter()) {
        let bin_err = (got.freq_hz - tf).abs() / rayleigh_hz;
        assert!(
            bin_err < 0.05,
            "FISTA freq {:.4} Hz vs true {tf:.4} Hz (bin_err={bin_err:.4} >= 0.05)",
            got.freq_hz
        );
    }

    // 2. Iteratively Reweighted L1 (Candès–Wakin–Boyd atomic-norm proxy) sharpens sparse support
    // and recovers exact off-grid frequencies.
    let rw_opts = ReweightedL1Options::new(0.0, 60.0)
        .with_fista(fista_opts.with_lambda_ratio(0.06))
        .with_rounds(4)
        .with_epsilon_ratio(0.05);
    let rw_rep = sparse_reweighted_l1(&times, &samples, &rw_opts).unwrap();

    assert_eq!(
        rw_rep.recovery.tones.len(),
        3,
        "Reweighted-L1 expected 3 tones, got {:?}",
        rw_rep.recovery.tones
    );

    for (got, &tf) in rw_rep.recovery.tones.iter().zip(true_freqs.iter()) {
        let bin_err = (got.freq_hz - tf).abs() / rayleigh_hz;
        assert!(
            bin_err < 0.05,
            "Reweighted-L1 freq {:.4} Hz vs true {tf:.4} Hz (bin_err={bin_err:.4} >= 0.05)",
            got.freq_hz
        );
    }

    // Reweighted L1 concentrates energy onto fewer active dictionary bins than unweighted LASSO.
    let fista_nnz = fista_rep
        .grid_coeffs
        .iter()
        .filter(|c| c.norm_sqr().sqrt() > 1e-2)
        .count();
    let rw_nnz = rw_rep
        .grid_coeffs
        .iter()
        .filter(|c| c.norm_sqr().sqrt() > 1e-2)
        .count();
    assert!(
        rw_nnz <= fista_nnz,
        "reweighted L1 should be at least as sparse as LASSO: rw_nnz={rw_nnz} vs fista_nnz={fista_nnz}"
    );
}
