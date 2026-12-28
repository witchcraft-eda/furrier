use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use broomstick_complex::Complex64;
use broomstick_core::Float;

use super::eigen::{
    SubspaceDecomp, forward_backward_covariance, householder_tridiag_qr_hermitian_eigen,
    jacobi_hermitian_eigen, subspace_eigen_decomp,
};
use super::music::MusicNoisePoly;
use super::{music_pseudospectrum, music_pseudospectrum_complex};

/// Direct `O(N M^2)` reference definition of the forward–backward covariance matrix.
fn direct_forward_backward_covariance(signal: &[Complex64], m: usize) -> Vec<Complex64> {
    let n = signal.len();
    let num_snapshots = n - m + 1;
    let inv_l = 1.0 / (num_snapshots as f64);
    let mut rf = vec![Complex64::ZERO; m * m];

    for i in 0..m {
        for j in 0..m {
            let mut acc = Complex64::ZERO;

            for t in 0..num_snapshots {
                acc += signal[t + i] * signal[t + j].conj();
            }

            rf[i * m + j] = acc * inv_l;
        }
    }

    let mut r_fb = vec![Complex64::ZERO; m * m];

    for i in 0..m {
        for j in 0..m {
            let fwd = rf[i * m + j];
            let bwd = rf[(m - 1 - i) * m + (m - 1 - j)].conj();
            r_fb[i * m + j] =
                Complex64::new(f64::midpoint(fwd.re, bwd.re), f64::midpoint(fwd.im, bwd.im));
        }
    }

    r_fb
}

/// Direct `O(M * (M - rank))` reference definition of `||E_n^H a(f)||_2^2`.
fn direct_music_denom(decomp: &SubspaceDecomp, rank: usize, freq_hz: f64, fs: f64) -> f64 {
    let m = decomp.dim;
    let (sin_w, cos_w) = Float::sin_cos_pi(2.0 * freq_hz / fs);
    let step = Complex64::new(cos_w, sin_w);
    let mut steering = Vec::with_capacity(m);
    let mut cur = Complex64::ONE;

    for _ in 0..m {
        steering.push(cur);
        cur *= step;
    }

    let mut proj_sq = 0.0_f64;

    for col in rank..m {
        let mut dot = Complex64::ZERO;

        for (row, &ak) in steering.iter().enumerate() {
            dot += decomp.eigenvectors[row * m + col].conj() * ak;
        }

        proj_sq += dot.norm_sqr();
    }

    proj_sq
}

#[test]
fn hankel_covariance_matches_direct_definition() {
    let n = 160usize;
    let m = 32usize;
    let signal: Vec<Complex64> = (0..n)
        .map(|k| {
            let t = k as f64;
            let a = Complex64::cis(0.37 * t + 0.2) * 100.0;
            let b = Complex64::cis(-1.13 * t - 0.5) * 0.15;
            a + b
        })
        .collect();

    let fast = forward_backward_covariance(&signal, m);
    let reference = direct_forward_backward_covariance(&signal, m);

    let mut max_err = 0.0_f64;
    let mut max_norm = 0.0_f64;

    for (&f_val, &r_val) in fast.iter().zip(reference.iter()) {
        max_err = max_err.max((f_val - r_val).norm());
        max_norm = max_norm.max(r_val.norm());
    }

    assert!(
        max_err <= 1e-12 * max_norm,
        "Hankel covariance error {max_err:e} exceeds tolerance (norm={max_norm:e})"
    );
}

#[test]
fn householder_tridiag_qr_matches_jacobi_and_unitarity() {
    for m in [12usize, 13, 24, 48] {
        let n = m * 3 + 16;
        let signal: Vec<Complex64> = (0..n)
            .map(|k| {
                let t = k as f64;
                Complex64::cis(0.41 * t + 0.1)
                    + Complex64::cis(1.27 * t - 0.7) * 0.7
                    + Complex64::cis(-0.83 * t + 0.4) * 0.45
            })
            .collect();

        let cov = forward_backward_covariance(&signal, m);
        let (ev_qr, u_qr) = householder_tridiag_qr_hermitian_eigen(&cov, m);
        let (ev_jac, _) = jacobi_hermitian_eigen(&cov, m);

        let ev_scale = ev_jac[0].abs().max(1.0);

        for i in 0..m {
            assert!(
                (ev_qr[i] - ev_jac[i]).abs() <= 1e-12 * ev_scale,
                "M={m} eigenvalue[{i}] mismatch: qr={} jac={}",
                ev_qr[i],
                ev_jac[i]
            );
        }

        // Verify orthonormality `U^H U = I`.
        let mut max_ortho = 0.0_f64;

        for i in 0..m {
            for j in 0..m {
                let mut dot = Complex64::ZERO;

                for r in 0..m {
                    dot += u_qr[r * m + i].conj() * u_qr[r * m + j];
                }

                let target = if i == j {
                    Complex64::ONE
                } else {
                    Complex64::ZERO
                };
                max_ortho = max_ortho.max((dot - target).norm());
            }
        }

        assert!(max_ortho < 1e-12, "M={m} U^H U - I error: {max_ortho:e}");

        // Verify spectral reconstruction `U Lambda U^H = A`.
        let mut max_recon = 0.0_f64;

        for i in 0..m {
            for j in 0..m {
                let mut sum = Complex64::ZERO;

                for k in 0..m {
                    sum += u_qr[i * m + k] * ev_qr[k] * u_qr[j * m + k].conj();
                }

                max_recon = max_recon.max((sum - cov[i * m + j]).norm());
            }
        }

        assert!(
            max_recon <= 1e-12 * ev_scale,
            "M={m} reconstruction error: {max_recon:e}"
        );
    }
}

#[test]
fn music_toeplitz_horner_and_newton_polishing_sub_1e12_accuracy() {
    let fs = 1000.0_f64;
    let n = 192usize;
    let f1 = 123.456_789_012_34_f64;
    let f2 = 278.901_234_567_89_f64;

    let real_sig: Vec<f64> = (0..n)
        .map(|k| {
            let t = (k as f64) / fs;
            (TAU * f1 * t + 0.3).cos() + 0.85 * (TAU * f2 * t - 0.7).cos()
        })
        .collect();

    let cplx_sig: Vec<Complex64> = (0..n)
        .map(|k| {
            let t = (k as f64) / fs;
            Complex64::cis(TAU * (-187.654_321_098_76) * t + 0.2)
                + Complex64::cis(TAU * f2 * t - 0.4) * 0.9
        })
        .collect();

    // Verify Toeplitz polynomial denominator matches direct `||E_n^H a(f)||_2^2`.
    let decomp = subspace_eigen_decomp(&cplx_sig, 2, Some(36)).unwrap();
    let poly = MusicNoisePoly::from_decomp(&decomp, 2);

    for k in 0..40 {
        let f = -480.0 + (k as f64) * 23.7;
        let fast_d = poly.eval_denom_hz(f, fs);
        let direct_d = direct_music_denom(&decomp, 2, f, fs);

        assert!(
            (fast_d - direct_d).abs() < 1e-11,
            "MUSIC denominator mismatch at f={f}: fast={fast_d:e} direct={direct_d:e}"
        );
    }

    // Coarse grid (`df = 0.5 Hz`) polished via 3 analytic Newton steps hits `< 1e-12 Hz`!
    let real_grid: Vec<f64> = (1..999).map(|k| (k as f64) * 0.5).collect();
    let rep_real = music_pseudospectrum(&real_sig, 2, Some(40), &real_grid, fs).unwrap();

    assert_eq!(rep_real.peak_freqs.len(), 2);
    assert!(
        (rep_real.peak_freqs[0] - f1).abs() < 1e-12,
        "Real MUSIC peak 0 err: {:e}",
        (rep_real.peak_freqs[0] - f1).abs()
    );
    assert!(
        (rep_real.peak_freqs[1] - f2).abs() < 1e-12,
        "Real MUSIC peak 1 err: {:e}",
        (rep_real.peak_freqs[1] - f2).abs()
    );

    let cplx_grid: Vec<f64> = (-990..=990).map(|k| (k as f64) * 0.5).collect();
    let rep_cplx = music_pseudospectrum_complex(&cplx_sig, 2, Some(40), &cplx_grid, fs).unwrap();

    assert_eq!(rep_cplx.peak_freqs.len(), 2);
    assert!(
        (rep_cplx.peak_freqs[0] - (-187.654_321_098_76)).abs() < 1e-12,
        "Complex MUSIC peak 0 err: {:e}",
        (rep_cplx.peak_freqs[0] - (-187.654_321_098_76)).abs()
    );
    assert!(
        (rep_cplx.peak_freqs[1] - f2).abs() < 1e-12,
        "Complex MUSIC peak 1 err: {:e}",
        (rep_cplx.peak_freqs[1] - f2).abs()
    );
}

#[test]
fn householder_tridiag_qr_handles_degenerate_matrices() {
    let m = 12usize;

    // 1. Zero matrix.
    let zero = vec![Complex64::ZERO; m * m];
    let (ev_z, u_z) = householder_tridiag_qr_hermitian_eigen(&zero, m);

    assert!(ev_z.iter().all(|&e| e == 0.0));

    for i in 0..m {
        for j in 0..m {
            let target = if i == j {
                Complex64::ONE
            } else {
                Complex64::ZERO
            };
            assert!((u_z[i * m + j] - target).norm() < 1e-14);
        }
    }

    // 2. Identity matrix (12-fold repeated eigenvalue).
    let mut eye = vec![Complex64::ZERO; m * m];

    for i in 0..m {
        eye[i * m + i] = Complex64::ONE;
    }

    let (ev_i, u_i) = householder_tridiag_qr_hermitian_eigen(&eye, m);

    for &e in &ev_i {
        assert!((e - 1.0).abs() < 1e-13);
    }

    for i in 0..m {
        for j in 0..m {
            let mut dot = Complex64::ZERO;

            for r in 0..m {
                dot += u_i[r * m + i].conj() * u_i[r * m + j];
            }

            let target = if i == j {
                Complex64::ONE
            } else {
                Complex64::ZERO
            };
            assert!((dot - target).norm() < 1e-12);
        }
    }

    // 3. Complex rank-1 Hermitian matrix `v v^H` (1 non-zero eigenvalue, 11 zeros).
    let v: Vec<Complex64> = (0..m)
        .map(|k| Complex64::cis(0.55 * (k as f64) + 0.1) * ((k + 1) as f64 * 0.25))
        .collect();
    let v_norm_sq: f64 = v.iter().map(|z| z.norm_sqr()).sum();
    let mut rank1 = vec![Complex64::ZERO; m * m];

    for i in 0..m {
        for j in 0..m {
            rank1[i * m + j] = v[i] * v[j].conj();
        }
    }

    let (ev_r1, u_r1) = householder_tridiag_qr_hermitian_eigen(&rank1, m);

    assert!((ev_r1[0] - v_norm_sq).abs() < 1e-12 * v_norm_sq);

    for &e in &ev_r1[1..] {
        assert!(e.abs() < 1e-12 * v_norm_sq);
    }

    for i in 0..m {
        for j in 0..m {
            let mut sum = Complex64::ZERO;

            for k in 0..m {
                sum += u_r1[i * m + k] * ev_r1[k] * u_r1[j * m + k].conj();
            }

            assert!((sum - rank1[i * m + j]).norm() < 1e-12 * v_norm_sq);
        }
    }
}
