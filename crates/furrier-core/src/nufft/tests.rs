use super::*;
use crate::Complex64;

#[test]
fn gl_quadrature_matches_analytic_and_composite_reference() {
    // At β = 0, ψ(z) = 1 on [-1, 1], so ψ̂(ξ) = 2 * sinc(ξ / π) = 2 sin(ξ) / ξ.
    let quad0 = EsFourierQuad::new(0.0);
    assert!((quad0.eval(0.0) - 2.0).abs() < 1e-14);
    assert!((quad0.eval(FRAC_PI_2) - 4.0 / PI).abs() < 1e-14);
    assert!(quad0.eval(PI).abs() < 1e-14);

    // Compare against Kahan-compensated composite Simpson's rule in θ ∈ [0, π/2] across β, ξ.
    for &(beta, xi, rel_bound) in &[
        (10.0, 0.0, 1e-14),
        (10.0, 3.5, 1e-14),
        (25.0, 8.2, 1e-14),
        (36.8, 12.5, 1e-14),
        (36.8, 25.1, 1e-10),
    ] {
        let quad = EsFourierQuad::new(beta);
        let got = quad.eval(xi);

        let steps = 2000usize;
        let dtheta = FRAC_PI_2 / (steps as f64);
        let integrand = |theta: f64| {
            let (s, c) = Elementary::sin_cos(theta);
            2.0 * c * Elementary::exp(beta * (c - 1.0)) * Elementary::cos(xi * s)
        };

        let mut sum = integrand(0.0) + integrand(FRAC_PI_2);
        let mut comp = 0.0_f64;

        for i in 1..steps {
            let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
            let term = weight * integrand((i as f64) * dtheta);
            let y = term - comp;
            let t = sum + y;
            comp = (t - sum) - y;
            sum = t;
        }

        let reference = sum * (dtheta / 3.0);

        let abs_err = (got - reference).abs();
        let rel_err = abs_err / reference.abs().max(1e-15);
        let abs_bound = if cfg!(miri) { 1e-12 } else { 1e-14 };
        let eff_rel_bound = if cfg!(miri) {
            rel_bound.max(1e-12)
        } else {
            rel_bound
        };
        assert!(
            abs_err < abs_bound && rel_err < eff_rel_bound,
            "GL quad mismatch for beta={beta}, xi={xi}: got={got}, ref={reference}, abs={abs_err:e}, rel={rel_err:e}"
        );
    }
}

#[test]
fn continuous_to_discrete_deconv_constant_is_exact() {
    let plan = NufftPlan1D::<f64>::new(64, NufftOptions::new(1e-13)).unwrap();
    let nf = plan.grid_len();
    let w = plan.kernel_width();
    let half_w = 0.5 * (w as f64);
    let inv_half_w = 2.0 / (w as f64);
    let inv_h = (nf as f64) / TAU;

    // Spread a single unit impulse at x0 = 0.37 and verify that after FFT + deconv
    // every mode k matches exp(-i * k * x0) to < 1e-13.
    let x0 = 0.37_f64;
    let u = fold_to_grid_finite(x0, nf, inv_h);
    let mut weights = [0.0_f64; MAX_ES_WIDTH];
    let start = eval_axis_support(
        u,
        nf,
        EsKernelSpec {
            w,
            half_w,
            inv_half_w,
            beta: plan.beta(),
            poly: None,
        },
        &mut weights,
    );

    let mut grid = vec![Complex64::new(0.0, 0.0); nf];
    spread_row_periodic(&mut grid, start, Complex64::new(1.0, 0.0), &weights[..w]);

    plan.fft_plan().forward_in_place(&mut grid).unwrap();

    let deconv = plan.deconv_weights();
    let mut max_err = 0.0_f64;

    for (idx, &w_deconv) in deconv.iter().enumerate().take(plan.num_modes()) {
        let k = plan.mode_index(idx);
        let slot = if k >= 0 {
            k as usize
        } else {
            nf - k.unsigned_abs()
        };

        let got = Complex64::new(grid[slot].re * w_deconv, grid[slot].im * w_deconv);
        let expected = cis_f64((k as f64) * x0, Direction::Forward);
        let err = Elementary::sqrt(
            (got.re - expected.re) * (got.re - expected.re)
                + (got.im - expected.im) * (got.im - expected.im),
        );
        max_err = max_err.max(err);
    }

    let deconv_bound = if cfg!(miri) { 1e-11 } else { 1e-13 };
    assert!(
        max_err < deconv_bound,
        "deconvolution normalization mismatch: max_err={max_err:e}"
    );
}

#[test]
fn wrap_to_tau_preserves_phase_for_large_angles() {
    for &x in &[
        0.0, -0.0, 1e-16, -1e-16, -TAU, TAU, -100.0, 100.0, 12345.67, -1e7,
    ] {
        let r = wrap_to_tau(x);
        assert!((0.0..TAU).contains(&r), "out of range for x={x}: r={r}");

        let (sx, cx) = Elementary::sin_cos(x);
        let (sr, cr) = Elementary::sin_cos(r);
        let diff = Elementary::sqrt((sx - sr) * (sx - sr) + (cx - cr) * (cx - cr));
        assert!(diff < 1e-12, "phase drift for x={x}: diff={diff:e}");
    }
}

#[test]
fn es_poly_table_activates_and_matches_exact_kernel() {
    for &tol in &[1e-3, 1e-6, 1e-9, 1e-12] {
        let (w, beta) = choose_es_params(tol, 2.0);
        let poly = EsPolyTable::<f64>::try_build(w, beta, tol)
            .unwrap_or_else(|| panic!("expected EsPolyTable<f64> for tol={tol:e}, w={w}"));

        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let mut poly_w = [0.0_f64; MAX_ES_WIDTH];
        let mut exact_w = [0.0_f64; MAX_ES_WIDTH];

        let poly_spec = EsKernelSpec {
            w,
            half_w,
            inv_half_w,
            beta,
            poly: Some(&poly),
        };
        let exact_spec = EsKernelSpec {
            w,
            half_w,
            inv_half_w,
            beta,
            poly: None,
        };

        for step in 0..41 {
            let u = 10.0 + (step as f64) / 40.0;
            let s_poly = eval_axis_support(u, 64, poly_spec, &mut poly_w);
            let s_exact = eval_axis_support(u, 64, exact_spec, &mut exact_w);
            assert_eq!(s_poly, s_exact);

            for m in 0..w {
                let err = (poly_w[m] - exact_w[m]).abs();
                assert!(
                    err <= 0.1 * tol + 1e-14,
                    "f64 poly mismatch tol={tol:e} u={u} m={m}: err={err:e}"
                );
            }
        }
    }

    for &tol in &[1e-3, 1e-6] {
        let (w, beta) = choose_es_params(tol, 2.0);
        let poly = EsPolyTable::<f32>::try_build(w, beta, tol)
            .unwrap_or_else(|| panic!("expected EsPolyTable<f32> for tol={tol:e}, w={w}"));

        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let mut poly_w = [0.0_f32; MAX_ES_WIDTH];
        let mut exact_w = [0.0_f32; MAX_ES_WIDTH];

        let poly_spec = EsKernelSpec {
            w,
            half_w,
            inv_half_w,
            beta,
            poly: Some(&poly),
        };
        let exact_spec = EsKernelSpec {
            w,
            half_w,
            inv_half_w,
            beta,
            poly: None,
        };

        for step in 0..21 {
            let u = 10.0 + (step as f64) / 20.0;
            eval_axis_support(u, 64, poly_spec, &mut poly_w);
            eval_axis_support(u, 64, exact_spec, &mut exact_w);

            for m in 0..w {
                let err = (poly_w[m] - exact_w[m]).abs();
                assert!(
                    f64::from(err) <= tol + 5e-7,
                    "f32 poly mismatch tol={tol:e} u={u} m={m}: err={err:e}"
                );
            }
        }
    }
}

#[test]
fn es_deconv_cheb_matches_quadrature_sub_1e13() {
    for &os in &[2.0_f64, 1.5, 1.25] {
        for &w in &[4usize, 8, 12, 16, 20] {
            let tol = match w {
                4 => 1e-2,
                8 => 1e-6,
                12 => 1e-9,
                16 => 1e-12,
                _ => 1e-14,
            };
            let (_, beta) = choose_es_params(tol, os);
            let quad = EsFourierQuad::new(beta);
            let half_w = 0.5 * (w as f64);
            let xi_max = PI * (w as f64) / (2.0 * os);
            let cheb = EsDeconvCheb::build(&quad, half_w, xi_max);

            if os >= 2.0 && w <= 8 {
                assert!(
                    matches!(
                        cheb.mode,
                        EsDeconvChebMode::DirectInv(_) | EsDeconvChebMode::PhiRecip(_)
                    ),
                    "expected trig/exp-free DirectInv or PhiRecip mode for os={os}, w={w}"
                );
            }

            let mut max_rel = 0.0_f64;

            for i in 0..=100 {
                let xi = xi_max * (i as f64) / 100.0;
                let exact = 1.0 / (half_w * quad.eval(xi));
                let approx = cheb.eval_deconv(xi);
                let rel = (approx - exact).abs() / exact.abs();
                max_rel = max_rel.max(rel);
            }

            let bound = if cfg!(miri) {
                1e-11
            } else if os >= 2.0 {
                5e-15
            } else if os >= 1.5 || w <= 16 {
                1e-13
            } else {
                1e-12
            };

            assert!(
                max_rel < bound,
                "EsDeconvCheb mismatch for os={os}, w={w}: max_rel={max_rel:e} >= {bound:e}"
            );
        }
    }

    // Degenerate xi_max == 0 hits Constant mode exactly.
    let quad0 = EsFourierQuad::new(12.0);
    let cheb0 = EsDeconvCheb::build(&quad0, 4.0, 0.0);
    assert!(matches!(cheb0.mode, EsDeconvChebMode::Constant(_)));
    let expected0 = 1.0 / (4.0 * quad0.eval(0.0));
    assert!((cheb0.eval_deconv(0.0) - expected0).abs() < 1e-15);
}
