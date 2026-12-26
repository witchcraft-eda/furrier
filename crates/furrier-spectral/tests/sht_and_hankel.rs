//! Verification of Fast Spherical Harmonic Transform (`ShtPlan`) and Fast Hankel Transform
//! (`FhtPlan` FFTLog + `OgataHankelPlan`) against exact analytical pairs and orthogonality laws.

use core::f64::consts::TAU;

use furrier_core::Complex64;
use furrier_spectral::{
    FhtPlan, OgataHankelPlan, ShtGrid, ShtPlan, fht_offset, hankel_ogata, spherical_harmonic,
};

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = (*state >> 11) as f64 / ((1u64 << 53) as f64);
    2.0 * bits - 1.0
}

#[test]
fn sht_orthogonality_roundtrip_and_parseval_on_gauss_and_equiangular_grids() {
    let mut seed = 0x5470_1234_u64;

    for grid in [ShtGrid::GaussLegendre, ShtGrid::Equiangular] {
        // 1. Exact orthogonality: synthesize each real basis mode and analyze back to delta.
        let lmax_ortho = 10usize;
        let plan_ortho = ShtPlan::new(lmax_ortho, grid).unwrap();

        for l in 0..=lmax_ortho {
            for m in 0..=l {
                let mut alm = vec![Complex64::new(0.0, 0.0); plan_ortho.num_coeffs()];
                let idx = plan_ortho.coeff_index(l, m).unwrap();
                alm[idx] = if m == 0 {
                    Complex64::new(1.0, 0.0)
                } else {
                    Complex64::new(0.6, -0.8)
                };

                let field = plan_ortho.synthesize_real(&alm).unwrap();
                let back = plan_ortho.analyze_real(&field).unwrap();

                let mut max_err = 0.0_f64;
                for (a, b) in alm.iter().zip(back.iter()) {
                    max_err = max_err.max((*a - *b).norm());
                }

                assert!(
                    max_err < 1e-12,
                    "SHT orthogonality failed for {grid:?} (l={l}, m={m}): max_err={max_err:.3e}"
                );
            }
        }

        // 2. Direct point-value agreement with analytical `spherical_harmonic(l, m, theta, phi)`.
        let plan_pt = ShtPlan::new(6, grid).unwrap();
        let mut alm_pt = vec![Complex64::new(0.0, 0.0); plan_pt.num_coeffs()];
        let c32 = Complex64::new(0.75, -0.4);
        let c40 = Complex64::new(-1.1, 0.0);
        alm_pt[plan_pt.coeff_index(3, 2).unwrap()] = c32;
        alm_pt[plan_pt.coeff_index(4, 0).unwrap()] = c40;

        let synth = plan_pt.synthesize_real(&alm_pt).unwrap();
        let mut max_pt_err = 0.0_f64;

        for (j, &theta) in plan_pt.thetas().iter().enumerate() {
            for (k, &phi) in plan_pt.phis().iter().enumerate() {
                let y32 = spherical_harmonic(3, 2, theta, phi).unwrap();
                let y40 = spherical_harmonic(4, 0, theta, phi).unwrap();
                // Real field expansion: a_{4,0} Y_4^0 + 2 Re(a_{3,2} Y_3^2)
                let expected = c40.re * y40.re + 2.0 * (c32 * y32).re;
                let got = synth[j * plan_pt.n_phi() + k];
                max_pt_err = max_pt_err.max((got - expected).abs());
            }
        }

        assert!(
            max_pt_err < 1e-13,
            "SHT pointwise analytical Y_lm mismatch ({grid:?}): {max_pt_err:.3e}"
        );

        // 3. Random bandlimited field round-trip + spherical Parseval theorem across lmax = 0..48.
        for &lmax in &[0usize, 1, 7, 16, 48] {
            let plan = ShtPlan::new(lmax, grid).unwrap();
            let mut alm = vec![Complex64::new(0.0, 0.0); plan.num_coeffs()];

            for l in 0..=lmax {
                let idx0 = plan.coeff_index(l, 0).unwrap();
                alm[idx0] = Complex64::new(lcg(&mut seed), 0.0);

                for m in 1..=l {
                    let idx = plan.coeff_index(l, m).unwrap();
                    alm[idx] = Complex64::new(lcg(&mut seed), lcg(&mut seed));
                }
            }

            let field = plan.synthesize_real(&alm).unwrap();
            let back = plan.analyze_real(&field).unwrap();

            let mut err2 = 0.0_f64;
            let mut ref2 = 0.0_f64;
            for (a, b) in alm.iter().zip(back.iter()) {
                err2 += (*a - *b).norm_sqr();
                ref2 += a.norm_sqr();
            }

            let rel_err = (err2 / ref2.max(1e-30)).sqrt();
            assert!(
                rel_err < 1e-12,
                "SHT round-trip {grid:?} lmax={lmax}: rel_err={rel_err:.3e}"
            );

            // Spherical Parseval: sum_l (2l + 1) C_l == ∫_{S^2} |f(Ω)|^2 dΩ
            let cl = plan.power_spectrum(&alm).unwrap();
            let spec_energy: f64 = cl
                .iter()
                .enumerate()
                .map(|(l, &c)| ((2 * l + 1) as f64) * c)
                .sum();

            let dphi = TAU / (plan.n_phi() as f64);
            let mut spatial_energy = 0.0_f64;
            for (j, &wj) in plan.quad_weights().iter().enumerate() {
                let mut ring_sum = 0.0_f64;
                for k in 0..plan.n_phi() {
                    let v = field[j * plan.n_phi() + k];
                    ring_sum += v * v;
                }
                spatial_energy += dphi * wj * ring_sum;
            }

            let parseval_err = (spec_energy - spatial_energy).abs() / spec_energy.max(1e-30);
            assert!(
                parseval_err < 1e-12,
                "SHT Parseval {grid:?} lmax={lmax}: err={parseval_err:.3e}"
            );
        }
    }

    // 4. High-degree polar underflow resilience at lmax = 96.
    let plan_hi = ShtPlan::new(96, ShtGrid::GaussLegendre).unwrap();
    let mut alm_hi = vec![Complex64::new(0.0, 0.0); plan_hi.num_coeffs()];
    alm_hi[plan_hi.coeff_index(96, 96).unwrap()] = Complex64::new(1.0, -0.5);
    alm_hi[plan_hi.coeff_index(96, 48).unwrap()] = Complex64::new(-0.7, 0.3);
    alm_hi[plan_hi.coeff_index(64, 0).unwrap()] = Complex64::new(1.2, 0.0);

    let field_hi = plan_hi.synthesize_real(&alm_hi).unwrap();
    assert!(field_hi.iter().all(|v| v.is_finite()));
    let back_hi = plan_hi.analyze_real(&field_hi).unwrap();

    for (a, b) in alm_hi.iter().zip(back_hi.iter()) {
        assert!(
            (*a - *b).norm() < 1e-11,
            "SHT lmax=96 error: {}",
            (*a - *b).norm()
        );
    }
}

#[test]
fn fht_fftlog_matches_analytical_hankel_pairs_and_exact_discrete_inverse() {
    // 1. Gaussian pairs: f(r) = r^mu * exp(-a * r^2) <-> F(k) = k^mu / (2a)^{mu+1} * exp(-k^2 / (4a))
    // Use n = 2048, dln = 0.05 (spanning r in [5.8e-23, 1.7e22]) so even the slowest left-tail
    // r^{1 + mu - bias} = r^{0.6} (mu = 0, bias = +0.4) decays below 1e-13 at the grid boundary.
    let n = 2048usize;
    let dln = 0.05;
    let a = 1.25_f64;

    for &mu in &[0.0_f64, 0.5, 1.0, 2.0, 3.5] {
        for &bias in &[-0.3_f64, 0.0, 0.4] {
            let offset = fht_offset(dln, mu, bias, 0.0).unwrap();
            let plan = FhtPlan::new(n, dln, mu, bias, offset).unwrap();

            let r = plan.r_grid(1.0);
            let f_r: Vec<f64> = r
                .iter()
                .map(|&rv| rv.powf(mu) * (-a * rv * rv).exp())
                .collect();

            let (k, f_k) = plan.fht_physical(&f_r, 1.0).unwrap();

            // Check interior physical window where both r and k are well resolved.
            let mut max_err = 0.0_f64;
            let mut peak = 0.0_f64;

            for (&kv, &got) in k.iter().zip(f_k.iter()) {
                if (0.05..=8.0).contains(&kv) {
                    let expected =
                        kv.powf(mu) / (2.0 * a).powf(mu + 1.0) * (-kv * kv / (4.0 * a)).exp();
                    peak = peak.max(expected.abs());
                    max_err = max_err.max((got - expected).abs());
                }
            }

            let rel_err = max_err / peak;
            assert!(
                rel_err < 1e-12,
                "FHT Gaussian pair mu={mu}, bias={bias}: rel_err={rel_err:.3e}"
            );
        }
    }

    // 2. Exponential / Yukawa analytical pair (mu = 0):
    //    f(r) = exp(-a * r) <-> F(k) = a / (a^2 + k^2)^{3/2}
    let plan_exp = FhtPlan::new_low_ringing(1024, 0.06, 0.0, 0.0, 0.0).unwrap();
    let r_exp = plan_exp.r_grid(1.0);
    let a_exp = 1.5_f64;
    let f_exp: Vec<f64> = r_exp.iter().map(|&rv| (-a_exp * rv).exp()).collect();
    let (k_exp, fk_exp) = plan_exp.fht_physical(&f_exp, 1.0).unwrap();

    for (&kv, &got) in k_exp.iter().zip(fk_exp.iter()) {
        if (0.05..=20.0).contains(&kv) {
            let expected = a_exp / (a_exp * a_exp + kv * kv).powf(1.5);
            let err = (got - expected).abs() / expected.max(1e-12);
            assert!(
                err < 1e-11,
                "FHT exponential pair at k={kv}: got={got}, expected={expected}, rel={err:.3e}"
            );
        }
    }

    // 3. Exact discrete inverse `ifht(fht(g)) == g` for both even and odd grid sizes.
    let mut seed = 0xF47_9900_u64;
    for &len in &[128usize, 255usize] {
        let plan = FhtPlan::new_low_ringing(len, 0.05, 1.0, 0.25, 0.0).unwrap();
        let g: Vec<f64> = (0..len).map(|_| lcg(&mut seed)).collect();
        let h = plan.fht(&g).unwrap();
        let back = plan.ifht(&h).unwrap();

        let max_err = g
            .iter()
            .zip(back.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-13,
            "FHT discrete inverse len={len}: max_err={max_err:.3e}"
        );
    }
}

#[test]
fn ogata_hankel_quadrature_matches_analytical_pairs_to_1e_12() {
    let ks_gauss = [0.75_f64, 1.5, 3.0, 5.5];
    let a = 0.8_f64;

    // 1. Gaussian pairs for integer orders nu = 0, 1, 2, 3 (exact odd-parity Ogata regime -> < 1e-13)
    for &nu in &[0.0_f64, 1.0, 2.0, 3.0] {
        let plan = OgataHankelPlan::new(nu, 0.002, 400).unwrap();
        let got = plan
            .transform_grid(&ks_gauss, |r| r.powf(nu) * (-a * r * r).exp())
            .unwrap();

        let peak = ks_gauss
            .iter()
            .map(|&k| k.powf(nu) / (2.0 * a).powf(nu + 1.0) * (-k * k / (4.0 * a)).exp())
            .fold(0.0_f64, f64::max);

        for (&k, &val) in ks_gauss.iter().zip(got.iter()) {
            let expected = k.powf(nu) / (2.0 * a).powf(nu + 1.0) * (-k * k / (4.0 * a)).exp();
            let err_peak = (val - expected).abs() / peak.max(1e-15);
            let err_rel = (val - expected).abs() / expected.max(1e-15);
            assert!(
                err_peak < 1e-13 && err_rel < 1e-11,
                "Ogata Gaussian nu={nu}, k={k}: got={val}, expected={expected}, rel={err_rel:.3e}, rel_peak={err_peak:.3e}"
            );
        }
    }

    // 1b. Fractional order nu = 0.5 (even-parity integrand exhibits textbook O(h^3) Euler-Maclaurin convergence)
    let plan_half = OgataHankelPlan::new(0.5, 0.002, 400).unwrap();
    let got_half = plan_half
        .transform_at(1.5, |r| r.sqrt() * (-a * r * r).exp())
        .unwrap();
    let exp_half = 1.5_f64.sqrt() / (2.0 * a).powf(1.5) * (-1.5 * 1.5 / (4.0 * a)).exp();
    assert!(
        (got_half - exp_half).abs() / exp_half < 1e-7,
        "Ogata nu=0.5: got={got_half}, expected={exp_half}"
    );

    // 2. Slow-decaying algebraic Lorentzian pair (nu = 0):
    //    f(r) = (r^2 + b^2)^{-3/2} <-> F(k) = exp(-b * k) / b
    // Choose h * N >= 3.0 so x_n -> j_{nu, n} (J_nu(x_n) < 1e-14) at the upper tail.
    let ks_lor = [1.0_f64, 1.5, 2.5, 4.0];
    let b = 1.5_f64;
    let got_lor0 = hankel_ogata(&ks_lor, 0.0, 0.005, 600, |r| (r * r + b * b).powf(-1.5)).unwrap();

    for (&k, &val) in ks_lor.iter().zip(got_lor0.iter()) {
        let expected = (-b * k).exp() / b;
        let err = (val - expected).abs() / expected;
        assert!(
            err < 1e-12,
            "Ogata Lorentzian nu=0 k={k}: got={val}, expected={expected}, rel={err:.3e}"
        );
    }

    // 3. Slow-decaying algebraic pair (nu = 1):
    //    f(r) = r * (r^2 + b^2)^{-3/2} <-> F(k) = exp(-b * k)
    let got_lor1 =
        hankel_ogata(&ks_lor, 1.0, 0.005, 600, |r| r * (r * r + b * b).powf(-1.5)).unwrap();

    for (&k, &val) in ks_lor.iter().zip(got_lor1.iter()) {
        let expected = (-b * k).exp();
        let err = (val - expected).abs() / expected;
        assert!(
            err < 1e-12,
            "Ogata Lorentzian nu=1 k={k}: got={val}, expected={expected}, rel={err:.3e}"
        );
    }
}
