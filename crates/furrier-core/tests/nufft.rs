//! Integration tests for 1D, 2D, and 3D Non-Uniform FFTs (Types 1, 2, and 3).

use core::f64::consts::PI;

use furrier_core::{
    Complex, Complex32, Complex64, Direction, FftError, FftWorkspace, Float, MemBuffer, MemStack,
    NufftOptions, NufftPlan1D, NufftPlan2D, NufftPlan3D, StackReq, nufft_mode_indices, nufft1d1,
    nufft1d2, nufft1d3, nufft1d3_with_options, nufft2d1, nufft2d2, nufft2d3, nufft2d3_with_options,
    nufft3d1, nufft3d2, nufft3d3, nufft3d3_with_options,
};

/// Exact O(M * N) reference Type-1 NUFFT in f64.
fn exact_type1(
    x: &[f64],
    strengths: &[Complex64],
    num_modes: usize,
    direction: Direction,
) -> Vec<Complex64> {
    let sign = match direction {
        Direction::Forward => -1.0_f64,
        Direction::Inverse => 1.0_f64,
    };

    let modes = nufft_mode_indices(num_modes);
    let mut out = vec![Complex64::new(0.0, 0.0); num_modes];

    for (dst, &k) in out.iter_mut().zip(modes.iter()) {
        let kf = k as f64;
        let mut sum = Complex64::new(0.0, 0.0);

        for (&xj, &cj) in x.iter().zip(strengths.iter()) {
            let (s, c) = (sign * kf * xj).sin_cos();
            sum += cj * Complex64::new(c, s);
        }

        *dst = sum;
    }

    out
}

/// Exact O(M * N) reference Type-2 NUFFT in f64.
fn exact_type2(x: &[f64], modes: &[Complex64], direction: Direction) -> Vec<Complex64> {
    let sign = match direction {
        Direction::Forward => -1.0_f64,
        Direction::Inverse => 1.0_f64,
    };

    let mode_indices = nufft_mode_indices(modes.len());
    let mut out = vec![Complex64::new(0.0, 0.0); x.len()];

    for (dst, &xj) in out.iter_mut().zip(x.iter()) {
        let mut sum = Complex64::new(0.0, 0.0);

        for (&fk, &k) in modes.iter().zip(mode_indices.iter()) {
            let (s, c) = (sign * (k as f64) * xj).sin_cos();
            sum += fk * Complex64::new(c, s);
        }

        *dst = sum;
    }

    out
}

/// Exact O(M * K) reference Type-3 NUFFT in f64.
fn exact_type3(
    x: &[f64],
    strengths: &[Complex64],
    targets: &[f64],
    direction: Direction,
) -> Vec<Complex64> {
    let sign = match direction {
        Direction::Forward => -1.0_f64,
        Direction::Inverse => 1.0_f64,
    };

    let mut out = vec![Complex64::new(0.0, 0.0); targets.len()];

    for (dst, &sk) in out.iter_mut().zip(targets.iter()) {
        let mut sum = Complex64::new(0.0, 0.0);

        for (&xj, &cj) in x.iter().zip(strengths.iter()) {
            let (s, c) = (sign * sk * xj).sin_cos();
            sum += cj * Complex64::new(c, s);
        }

        *dst = sum;
    }

    out
}

fn rel_l2_err(got: &[Complex64], expected: &[Complex64]) -> f64 {
    assert_eq!(got.len(), expected.len());

    let norm_ref = expected
        .iter()
        .map(|z| z.re * z.re + z.im * z.im)
        .sum::<f64>()
        .sqrt()
        .max(1e-30);

    let err = got
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| {
            let dr = a.re - b.re;
            let di = a.im - b.im;
            dr * dr + di * di
        })
        .sum::<f64>()
        .sqrt();

    err / norm_ref
}

fn deterministic_complex(n: usize, seed: f64) -> Vec<Complex64> {
    (0..n)
        .map(|i| {
            let t = (i as f64) + 1.0 + seed;
            let re = (t * 0.731).sin() + 0.35 * (t * 1.414).cos();
            let im = (t * 0.519).cos() - 0.25 * (t * 0.917).sin();
            Complex64::new(re, im)
        })
        .collect()
}

fn deterministic_points(m: usize, lo: f64, hi: f64, seed: f64) -> Vec<f64> {
    (0..m)
        .map(|j| {
            // Quasi-random non-uniform distribution spanning [lo, hi].
            let u = (((j as f64) + 1.0) * 0.618_033_988_749_894_9 + seed).fract();
            let skewed = u * u * 0.4 + u * 0.6;
            lo + (hi - lo) * skewed
        })
        .collect()
}

fn to_f32_slice(xs: &[f64]) -> Vec<f32> {
    xs.iter().map(|&v| v as f32).collect()
}

fn to_c32_slice(zs: &[Complex64]) -> Vec<Complex32> {
    zs.iter()
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect()
}

fn c32_to_c64(zs: &[Complex32]) -> Vec<Complex64> {
    zs.iter()
        .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
        .collect()
}

#[test]
fn type1_and_type2_match_exact_dft_even_and_odd_sizes_f64_and_f32() {
    let sizes = [1usize, 2, 3, 7, 16, 33, 64, 127, 256];
    let x64 = deterministic_points(97, -PI, PI, 0.13);
    let c64 = deterministic_complex(x64.len(), 0.2);

    let x32 = to_f32_slice(&x64);
    let x32_as64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();
    let c32 = to_c32_slice(&c64);
    let c32_as64 = c32_to_c64(&c32);

    let mut ws64 = FftWorkspace::new();
    let mut ws32 = FftWorkspace::new();

    for &n in &sizes {
        let plan64 = NufftPlan1D::<f64>::new(n, NufftOptions::new(1e-12)).unwrap();
        let plan32 = NufftPlan1D::<f32>::new(n, NufftOptions::new(1e-6)).unwrap();

        assert_eq!(plan64.num_modes(), n);
        assert_eq!(plan64.modes(), nufft_mode_indices(n));
        assert!(plan64.grid_len() >= 2 * n);
        assert!(plan64.grid_len() >= 2 * plan64.kernel_width());
        assert_eq!(plan64.grid_len() % 2, 0);
        assert_eq!(plan64.tol(), 1e-12);
        assert_eq!(plan64.oversample(), 2.0);
        assert!(plan64.estimated_bytes() > 0);

        let f64_modes = deterministic_complex(n, 1.7);
        let f32_modes = to_c32_slice(&f64_modes);
        let f32_modes_as64 = c32_to_c64(&f32_modes);

        for direction in [Direction::Forward, Direction::Inverse] {
            // Type 1 (f64)
            let expected_t1 = exact_type1(&x64, &c64, n, direction);
            let mut got_t1 = vec![Complex64::new(0.0, 0.0); n];
            plan64
                .type1_with(&x64, &c64, &mut got_t1, direction, &mut ws64)
                .unwrap();

            let err_t1 = rel_l2_err(&got_t1, &expected_t1);
            assert!(
                err_t1 < 5e-12,
                "Type-1 f64 n={n} dir={direction:?}: rel_l2={err_t1:e}"
            );

            // One-shot nufft1d1 matches plan output
            let oneshot_t1 = nufft1d1(&x64, &c64, n, direction, 1e-12).unwrap();
            assert_eq!(oneshot_t1, got_t1);

            // Type 2 (f64)
            let expected_t2 = exact_type2(&x64, &f64_modes, direction);
            let mut got_t2 = vec![Complex64::new(0.0, 0.0); x64.len()];
            plan64
                .type2_with(&x64, &f64_modes, &mut got_t2, direction, &mut ws64)
                .unwrap();

            let err_t2 = rel_l2_err(&got_t2, &expected_t2);
            assert!(
                err_t2 < 5e-12,
                "Type-2 f64 n={n} dir={direction:?}: rel_l2={err_t2:e}"
            );

            // One-shot nufft1d2 matches plan output
            let oneshot_t2 = nufft1d2(&x64, &f64_modes, direction, 1e-12).unwrap();
            assert_eq!(oneshot_t2, got_t2);

            // Type 1 (f32)
            let expected_t1_32 = exact_type1(&x32_as64, &c32_as64, n, direction);
            let mut got_t1_32 = vec![Complex32::new(0.0, 0.0); n];
            plan32
                .type1_with(&x32, &c32, &mut got_t1_32, direction, &mut ws32)
                .unwrap();

            let err_t1_32 = rel_l2_err(&c32_to_c64(&got_t1_32), &expected_t1_32);
            assert!(
                err_t1_32 < 5e-5,
                "Type-1 f32 n={n} dir={direction:?}: rel_l2={err_t1_32:e}"
            );

            // Type 2 (f32)
            let expected_t2_32 = exact_type2(&x32_as64, &f32_modes_as64, direction);
            let mut got_t2_32 = vec![Complex32::new(0.0, 0.0); x32.len()];
            plan32
                .type2_with(&x32, &f32_modes, &mut got_t2_32, direction, &mut ws32)
                .unwrap();

            let err_t2_32 = rel_l2_err(&c32_to_c64(&got_t2_32), &expected_t2_32);
            assert!(
                err_t2_32 < 5e-5,
                "Type-2 f32 n={n} dir={direction:?}: rel_l2={err_t2_32:e}"
            );
        }
    }
}

#[test]
fn type1_and_type2_accuracy_across_tolerances() {
    let n = 128usize;
    let x64 = deterministic_points(150, -PI, PI, 0.37);
    let c64 = deterministic_complex(x64.len(), 2.1);
    let f64_modes = deterministic_complex(n, 3.3);

    let x32 = to_f32_slice(&x64);
    let x32_as64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();
    let c32 = to_c32_slice(&c64);
    let c32_as64 = c32_to_c64(&c32);
    let f32_modes = to_c32_slice(&f64_modes);
    let f32_modes_as64 = c32_to_c64(&f32_modes);

    let ref_t1_64 = exact_type1(&x64, &c64, n, Direction::Forward);
    let ref_t2_64 = exact_type2(&x64, &f64_modes, Direction::Inverse);
    let ref_t1_32 = exact_type1(&x32_as64, &c32_as64, n, Direction::Forward);
    let ref_t2_32 = exact_type2(&x32_as64, &f32_modes_as64, Direction::Inverse);

    for &tol in &[1e-2, 1e-3, 1e-6, 1e-9, 1e-12, 1e-13] {
        let plan = NufftPlan1D::<f64>::new(n, NufftOptions::new(tol)).unwrap();
        let got_t1 = nufft1d1(&x64, &c64, n, Direction::Forward, tol).unwrap();
        let got_t2 = nufft1d2(&x64, &f64_modes, Direction::Inverse, tol).unwrap();

        let err_t1 = rel_l2_err(&got_t1, &ref_t1_64);
        let err_t2 = rel_l2_err(&got_t2, &ref_t2_64);

        let bound_32 = 5.0 * tol.max(1e-5);
        let got_t1_32 = nufft1d1(&x32, &c32, n, Direction::Forward, tol).unwrap();
        let got_t2_32 = nufft1d2(&x32, &f32_modes, Direction::Inverse, tol).unwrap();

        let err_t1_32 = rel_l2_err(&c32_to_c64(&got_t1_32), &ref_t1_32);
        let err_t2_32 = rel_l2_err(&c32_to_c64(&got_t2_32), &ref_t2_32);

        println!(
            "tol={tol:.0e} w={:2} nf={}: f64 T1={err_t1:.2e} T2={err_t2:.2e} | f32 T1={err_t1_32:.2e} T2={err_t2_32:.2e}",
            plan.kernel_width(),
            plan.grid_len()
        );

        assert!(
            err_t1 < 5.0 * tol,
            "Type-1 f64 tol={tol:e}: rel_l2={err_t1:e}"
        );
        assert!(
            err_t2 < 5.0 * tol,
            "Type-2 f64 tol={tol:e}: rel_l2={err_t2:e}"
        );

        assert!(
            err_t1_32 < bound_32,
            "Type-1 f32 tol={tol:e}: rel_l2={err_t1_32:e} (bound={bound_32:e})"
        );
        assert!(
            err_t2_32 < bound_32,
            "Type-2 f32 tol={tol:e}: rel_l2={err_t2_32:e} (bound={bound_32:e})"
        );
    }
}

#[test]
fn type1_and_type2_wrapped_and_clustered_points() {
    let n = 65usize;

    // Points spanning [-100, 100] combined with tightly clustered & duplicate boundary points.
    let mut x = deterministic_points(80, -100.0, 100.0, 0.51);
    x.extend_from_slice(&[
        0.0,
        -0.0,
        1e-12,
        -1e-12,
        PI,
        -PI,
        2.0 * PI,
        -2.0 * PI,
        2.0 * PI - 1e-15,
        -1e-15,
        1.234_567,
        1.234_567,
        1.234_567 + 2.0 * PI,
        -99.999,
        99.999,
    ]);

    let c = deterministic_complex(x.len(), 4.2);
    let modes = deterministic_complex(n, 5.5);

    for direction in [Direction::Forward, Direction::Inverse] {
        let got_t1 = nufft1d1(&x, &c, n, direction, 1e-12).unwrap();
        let ref_t1 = exact_type1(&x, &c, n, direction);
        let err_t1 = rel_l2_err(&got_t1, &ref_t1);
        assert!(
            err_t1 < 5e-12,
            "wrapped/clustered Type-1 dir={direction:?}: rel_l2={err_t1:e}"
        );

        let got_t2 = nufft1d2(&x, &modes, direction, 1e-12).unwrap();
        let ref_t2 = exact_type2(&x, &modes, direction);
        let err_t2 = rel_l2_err(&got_t2, &ref_t2);
        assert!(
            err_t2 < 5e-12,
            "wrapped/clustered Type-2 dir={direction:?}: rel_l2={err_t2:e}"
        );
    }
}

#[test]
fn type1_and_type2_custom_oversample_ratios() {
    let n = 48usize;
    let x = deterministic_points(75, -PI, PI, 0.77);
    let c = deterministic_complex(x.len(), 1.1);
    let modes = deterministic_complex(n, 2.2);

    let ref_t1 = exact_type1(&x, &c, n, Direction::Forward);
    let ref_t2 = exact_type2(&x, &modes, Direction::Inverse);

    for &oversample in &[1.25, 1.5, 2.0, 2.5, 3.0] {
        for &tol in &[1e-4, 1e-9, 1e-12] {
            let opts = NufftOptions::new(tol).with_oversample(oversample);
            let plan = NufftPlan1D::<f64>::new(n, opts).unwrap();

            let got_t1 = plan.type1(&x, &c, Direction::Forward).unwrap();
            let got_t2 = plan.type2(&x, &modes, Direction::Inverse).unwrap();

            let err_t1 = rel_l2_err(&got_t1, &ref_t1);
            let err_t2 = rel_l2_err(&got_t2, &ref_t2);

            assert!(
                err_t1 < 5.0 * tol,
                "Type-1 oversample={oversample} tol={tol:e}: rel_l2={err_t1:e}"
            );
            assert!(
                err_t2 < 5.0 * tol,
                "Type-2 oversample={oversample} tol={tol:e}: rel_l2={err_t2:e}"
            );
        }
    }
}

#[test]
fn type1_and_type2_satisfy_exact_hermitian_adjointness() {
    let inner_prod = |a: &[Complex64], b: &[Complex64]| -> Complex64 {
        a.iter()
            .zip(b.iter())
            .fold(Complex64::new(0.0, 0.0), |acc, (&u, &v)| acc + u * v.conj())
    };

    let x = deterministic_points(83, -15.0, 15.0, 0.29);
    let c = deterministic_complex(x.len(), 6.1);

    for &n in &[1usize, 15, 32, 63, 128] {
        let f = deterministic_complex(n, 7.3);

        // Even at loose tol = 1e-3, the discrete operators T1 and T2 are exact adjoints.
        for &tol in &[1e-3, 1e-9, 1e-12] {
            let plan = NufftPlan1D::<f64>::new(n, NufftOptions::new(tol)).unwrap();

            for (dir1, dir2) in [
                (Direction::Forward, Direction::Inverse),
                (Direction::Inverse, Direction::Forward),
            ] {
                let t1_c = plan.type1(&x, &c, dir1).unwrap();
                let t2_f = plan.type2(&x, &f, dir2).unwrap();

                let lhs = inner_prod(&t1_c, &f);
                let rhs = inner_prod(&c, &t2_f);

                let scale = ((lhs.re * lhs.re + lhs.im * lhs.im).sqrt()).max(1.0);
                let diff = ((lhs.re - rhs.re).powi(2) + (lhs.im - rhs.im).powi(2)).sqrt();

                assert!(
                    diff / scale < 1e-12,
                    "adjointness failed for n={n}, tol={tol:e}, dirs=({dir1:?},{dir2:?}): rel_diff={:e}",
                    diff / scale
                );
            }
        }
    }
}

#[test]
fn type3_matches_exact_dft_across_ranges_offsets_and_tolerances() {
    let scenarios: &[(&str, Vec<f64>, Vec<f64>)] = &[
        (
            "centered",
            deterministic_points(64, -4.0, 4.0, 0.11),
            deterministic_points(53, -5.0, 5.0, 0.23),
        ),
        (
            "large_offsets_x50_s_neg30",
            deterministic_points(70, 46.0, 54.0, 0.31),
            deterministic_points(61, -34.0, -26.0, 0.43),
        ),
        (
            "asymmetric_wide_x_narrow_s",
            deterministic_points(55, -200.0, 50.0, 0.53),
            deterministic_points(49, 0.1, 0.6, 0.67),
        ),
        (
            "asymmetric_narrow_x_wide_s",
            deterministic_points(48, 12.0, 12.05, 0.71),
            deterministic_points(64, -400.0, 600.0, 0.83),
        ),
        (
            "tiny_span_both",
            deterministic_points(30, 5.0, 5.0 + 1e-5, 0.19),
            deterministic_points(25, -3.0, -3.0 + 1e-5, 0.37),
        ),
    ];

    for (name, x64, s64) in scenarios {
        let c64 = deterministic_complex(x64.len(), 8.4);

        let x32 = to_f32_slice(x64);
        let x32_as64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();
        let s32 = to_f32_slice(s64);
        let s32_as64: Vec<f64> = s32.iter().map(|&v| f64::from(v)).collect();
        let c32 = to_c32_slice(&c64);
        let c32_as64 = c32_to_c64(&c32);

        for direction in [Direction::Forward, Direction::Inverse] {
            let ref64 = exact_type3(x64, &c64, s64, direction);
            let ref32 = exact_type3(&x32_as64, &c32_as64, &s32_as64, direction);

            for &tol in &[1e-4, 1e-8, 1e-12] {
                let got64 = nufft1d3(x64, &c64, s64, direction, tol).unwrap();
                let err64 = rel_l2_err(&got64, &ref64);

                let bound32 = 5.0 * tol.max(1e-5);
                let got32 = nufft1d3(&x32, &c32, &s32, direction, tol).unwrap();
                let err32 = rel_l2_err(&c32_to_c64(&got32), &ref32);

                if direction == Direction::Forward {
                    println!("T3 {name} tol={tol:.0e}: f64={err64:.2e} f32={err32:.2e}");
                }

                assert!(
                    err64 < 5.0 * tol,
                    "Type-3 f64 scenario={name} dir={direction:?} tol={tol:e}: rel_l2={err64:e}"
                );
                assert!(
                    err32 < bound32,
                    "Type-3 f32 scenario={name} dir={direction:?} tol={tol:e}: rel_l2={err32:e}"
                );
            }
        }
    }

    // Verify custom oversample via nufft1d3_with_options
    let x = deterministic_points(40, 10.0, 18.0, 0.17);
    let s = deterministic_points(35, -7.0, 3.0, 0.29);
    let c = deterministic_complex(x.len(), 9.1);
    let expected = exact_type3(&x, &c, &s, Direction::Forward);

    for &oversample in &[1.25, 2.5] {
        let opts = NufftOptions::new(1e-10).with_oversample(oversample);
        let got = nufft1d3_with_options(&x, &c, &s, Direction::Forward, opts).unwrap();
        let err = rel_l2_err(&got, &expected);
        assert!(
            err < 5e-10,
            "Type-3 oversample={oversample}: rel_l2={err:e}"
        );
    }
}

#[test]
fn type3_degenerate_and_single_point_cases() {
    let cases: &[(&str, Vec<f64>, Vec<f64>)] = &[
        ("single_source_single_target", vec![3.7], vec![-2.4]),
        (
            "single_source_many_targets",
            vec![12.5],
            vec![-4.0, 0.0, 1.3, 9.8],
        ),
        (
            "many_sources_single_target",
            vec![-3.1, 0.5, 4.2, 8.9],
            vec![-6.2],
        ),
        (
            "zero_x_span_coincident",
            vec![7.5, 7.5, 7.5, 7.5],
            vec![-3.0, 1.2, 5.4],
        ),
        (
            "zero_s_span_coincident",
            vec![-2.0, 0.4, 3.8],
            vec![-4.5, -4.5, -4.5],
        ),
        ("zero_both_spans", vec![2.2, 2.2], vec![-1.1, -1.1, -1.1]),
    ];

    for (name, x, s) in cases {
        let c = deterministic_complex(x.len(), 3.9);

        for direction in [Direction::Forward, Direction::Inverse] {
            let expected = exact_type3(x, &c, s, direction);
            let got = nufft1d3(x, &c, s, direction, 1e-12).unwrap();
            let err = rel_l2_err(&got, &expected);
            assert!(
                err < 1e-12,
                "Type-3 degenerate case={name} dir={direction:?}: rel_l2={err:e}"
            );
        }
    }
}

#[test]
fn empty_inputs_and_error_handling() {
    // ZeroLength
    assert_eq!(
        NufftPlan1D::<f64>::new(0, NufftOptions::default()).unwrap_err(),
        FftError::ZeroLength
    );
    assert_eq!(
        nufft1d1::<f64>(
            &[0.0],
            &[Complex64::new(1.0, 0.0)],
            0,
            Direction::Forward,
            1e-9
        )
        .unwrap_err(),
        FftError::ZeroLength
    );
    assert_eq!(
        nufft1d2::<f64>(&[0.0], &[], Direction::Forward, 1e-9).unwrap_err(),
        FftError::ZeroLength
    );

    // Invalid tolerance values
    for &bad_tol in &[
        0.0,
        -1e-6,
        1.0,
        1.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert!(matches!(
            NufftPlan1D::<f64>::new(16, NufftOptions::new(bad_tol)),
            Err(FftError::InvalidParameter { .. })
        ));
        assert!(matches!(
            nufft1d3::<f64>(
                &[0.0],
                &[Complex64::new(1.0, 0.0)],
                &[0.0],
                Direction::Forward,
                bad_tol
            ),
            Err(FftError::InvalidParameter { .. })
        ));
    }

    // Invalid oversample values
    for &bad_os in &[0.0, -2.0, 1.0, 1.24, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            NufftPlan1D::<f64>::new(16, NufftOptions::default().with_oversample(bad_os)),
            Err(FftError::InvalidParameter { .. })
        ));
        assert!(matches!(
            nufft1d3_with_options::<f64>(
                &[0.0],
                &[Complex64::new(1.0, 0.0)],
                &[0.0],
                Direction::Forward,
                NufftOptions::default().with_oversample(bad_os)
            ),
            Err(FftError::InvalidParameter { .. })
        ));
    }

    let plan = NufftPlan1D::<f64>::new(16, NufftOptions::new(1e-9)).unwrap();

    // LengthMismatch errors
    let c3 = vec![Complex64::new(1.0, 0.0); 3];
    let c16 = vec![Complex64::new(1.0, 0.0); 16];
    let mut out_bad = vec![Complex64::new(0.0, 0.0); 8];
    let mut out16 = vec![Complex64::new(0.0, 0.0); 16];
    let mut ws = FftWorkspace::new();

    assert_eq!(
        plan.type1_with(&[0.0, 1.0], &c3, &mut out16, Direction::Forward, &mut ws)
            .unwrap_err(),
        FftError::LengthMismatch {
            expected: 2,
            actual: 3,
        }
    );
    assert_eq!(
        plan.type1_with(
            &[0.0, 1.0, 2.0],
            &c3,
            &mut out_bad,
            Direction::Forward,
            &mut ws
        )
        .unwrap_err(),
        FftError::LengthMismatch {
            expected: 16,
            actual: 8,
        }
    );
    assert_eq!(
        plan.type2_with(&[0.0, 1.0], &c3, &mut out_bad, Direction::Forward, &mut ws)
            .unwrap_err(),
        FftError::LengthMismatch {
            expected: 16,
            actual: 3,
        }
    );
    assert_eq!(
        plan.type2_with(&[0.0, 1.0], &c16, &mut out_bad, Direction::Forward, &mut ws)
            .unwrap_err(),
        FftError::LengthMismatch {
            expected: 2,
            actual: 8,
        }
    );
    assert_eq!(
        nufft1d3(&[0.0, 1.0], &c3, &[0.5], Direction::Forward, 1e-9).unwrap_err(),
        FftError::LengthMismatch {
            expected: 2,
            actual: 3,
        }
    );

    // ScratchTooSmall error
    let mut tiny_buf = MemBuffer::new(StackReq::new::<u8>(1));
    assert!(matches!(
        plan.type1_with_stack(
            &[0.0],
            &[Complex64::new(1.0, 0.0)],
            &mut out16,
            Direction::Forward,
            MemStack::new(&mut tiny_buf)
        ),
        Err(FftError::ScratchTooSmall { .. })
    ));
    let mut out1 = [Complex64::new(0.0, 0.0); 1];
    assert!(matches!(
        plan.type2_with_stack(
            &[0.0],
            &c16,
            &mut out1,
            Direction::Forward,
            MemStack::new(&mut tiny_buf)
        ),
        Err(FftError::ScratchTooSmall { .. })
    ));

    // Non-finite coordinates rejected cleanly
    for &bad_x in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            plan.type1(
                &[0.0, bad_x],
                &[Complex64::new(1.0, 0.0); 2],
                Direction::Forward
            ),
            Err(FftError::InvalidParameter { .. })
        ));
        assert!(matches!(
            plan.type2(&[0.0, bad_x], &c16, Direction::Forward),
            Err(FftError::InvalidParameter { .. })
        ));
        assert!(matches!(
            nufft1d3(
                &[bad_x],
                &[Complex64::new(1.0, 0.0)],
                &[1.0],
                Direction::Forward,
                1e-9
            ),
            Err(FftError::InvalidParameter { .. })
        ));
        assert!(matches!(
            nufft1d3(
                &[1.0],
                &[Complex64::new(1.0, 0.0)],
                &[bad_x],
                Direction::Forward,
                1e-9
            ),
            Err(FftError::InvalidParameter { .. })
        ));
    }

    // Empty inputs return zeros / empty cleanly
    let mut out_dirty = vec![Complex64::new(9.0, -4.0); 16];
    plan.type1_with(&[], &[], &mut out_dirty, Direction::Forward, &mut ws)
        .unwrap();
    assert!(out_dirty.iter().all(|&z| z == Complex64::new(0.0, 0.0)));

    let empty_t1 = nufft1d1::<f64>(&[], &[], 16, Direction::Inverse, 1e-9).unwrap();
    assert_eq!(empty_t1, vec![Complex64::new(0.0, 0.0); 16]);

    let empty_t2 = plan.type2(&[], &c16, Direction::Forward).unwrap();
    assert!(empty_t2.is_empty());

    let empty_t3_src =
        nufft1d3::<f64>(&[], &[], &[1.0, 2.0, 3.0], Direction::Forward, 1e-9).unwrap();
    assert_eq!(empty_t3_src, vec![Complex64::new(0.0, 0.0); 3]);

    let empty_t3_tgt = nufft1d3::<f64>(
        &[1.0, 2.0],
        &[Complex64::new(1.0, 0.0); 2],
        &[],
        Direction::Forward,
        1e-9,
    )
    .unwrap();
    assert!(empty_t3_tgt.is_empty());

    let empty_t3_both = nufft1d3::<f64>(&[], &[], &[], Direction::Forward, 1e-9).unwrap();
    assert!(empty_t3_both.is_empty());
}

#[test]
fn generic_plan_helper_works_for_both_precisions() {
    fn roundtrip_type1<F: Float>(n: usize) -> Vec<Complex<F>> {
        let plan = NufftPlan1D::<F>::new(n, NufftOptions::new(1e-6)).unwrap();
        let x = [F::ZERO, F::FRAC_PI_2, F::PI];
        let c = [
            Complex::new(F::ONE, F::ZERO),
            Complex::new(F::ZERO, F::ONE),
            Complex::new(-F::ONE, F::ZERO),
        ];

        plan.type1(&x, &c, Direction::Forward).unwrap()
    }

    let out64 = roundtrip_type1::<f64>(8);
    let out32 = roundtrip_type1::<f32>(8);
    assert_eq!(out64.len(), 8);
    assert_eq!(out32.len(), 8);
    assert!(rel_l2_err(&c32_to_c64(&out32), &out64) < 1e-5);
}

#[test]
fn exact_scratch_req_suffices_for_type1_and_type2_with_stack() {
    let x = deterministic_points(40, -PI, PI, 0.41);
    let c = deterministic_complex(x.len(), 0.7);

    for &n in &[1usize, 2, 17, 64] {
        let plan = NufftPlan1D::<f64>::new(n, NufftOptions::new(1e-10)).unwrap();
        let mut mem = MemBuffer::new(plan.scratch_req());

        let mut modes = vec![Complex64::new(0.0, 0.0); n];
        plan.type1_with_stack(
            &x,
            &c,
            &mut modes,
            Direction::Forward,
            MemStack::new(&mut mem),
        )
        .unwrap();

        let expected_t1 = exact_type1(&x, &c, n, Direction::Forward);
        assert!(rel_l2_err(&modes, &expected_t1) < 1e-10);

        let mut evals = vec![Complex64::new(0.0, 0.0); x.len()];
        plan.type2_with_stack(
            &x,
            &modes,
            &mut evals,
            Direction::Inverse,
            MemStack::new(&mut mem),
        )
        .unwrap();

        let expected_t2 = exact_type2(&x, &modes, Direction::Inverse);
        assert!(rel_l2_err(&evals, &expected_t2) < 1e-10);
    }
}

#[cfg(feature = "serde")]
#[test]
fn nufft_options_implements_serde() {
    fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}
    assert_serde::<NufftOptions>();
}

/// Exact O(M * n0 * n1) reference 2D Type-1 NUFFT in f64.
fn exact_2d_type1(
    x: &[f64],
    y: &[f64],
    strengths: &[Complex64],
    n0: usize,
    n1: usize,
    direction: Direction,
) -> Vec<Complex64> {
    let sign = match direction {
        Direction::Forward => -1.0_f64,
        Direction::Inverse => 1.0_f64,
    };

    let m0 = nufft_mode_indices(n0);
    let m1 = nufft_mode_indices(n1);
    let mut out = vec![Complex64::new(0.0, 0.0); n0 * n1];

    for (i0, &k0) in m0.iter().enumerate() {
        for (i1, &k1) in m1.iter().enumerate() {
            let k0f = k0 as f64;
            let k1f = k1 as f64;
            let mut sum = Complex64::new(0.0, 0.0);

            for j in 0..x.len() {
                let (s, c) = (sign * (k0f * x[j] + k1f * y[j])).sin_cos();
                sum += strengths[j] * Complex64::new(c, s);
            }

            out[i0 * n1 + i1] = sum;
        }
    }

    out
}

/// Exact O(M * n0 * n1) reference 2D Type-2 NUFFT in f64.
fn exact_2d_type2(
    x: &[f64],
    y: &[f64],
    modes: &[Complex64],
    n0: usize,
    n1: usize,
    direction: Direction,
) -> Vec<Complex64> {
    let sign = match direction {
        Direction::Forward => -1.0_f64,
        Direction::Inverse => 1.0_f64,
    };

    let m0 = nufft_mode_indices(n0);
    let m1 = nufft_mode_indices(n1);
    let mut out = vec![Complex64::new(0.0, 0.0); x.len()];

    for j in 0..x.len() {
        let mut sum = Complex64::new(0.0, 0.0);

        for (i0, &k0) in m0.iter().enumerate() {
            for (i1, &k1) in m1.iter().enumerate() {
                let (s, c) = (sign * ((k0 as f64) * x[j] + (k1 as f64) * y[j])).sin_cos();
                sum += modes[i0 * n1 + i1] * Complex64::new(c, s);
            }
        }

        out[j] = sum;
    }

    out
}

/// Exact O(M * K) reference 2D Type-3 NUFFT in f64.
fn exact_2d_type3(
    x: &[f64],
    y: &[f64],
    strengths: &[Complex64],
    s: &[f64],
    t: &[f64],
    direction: Direction,
) -> Vec<Complex64> {
    let sign = match direction {
        Direction::Forward => -1.0_f64,
        Direction::Inverse => 1.0_f64,
    };

    let mut out = vec![Complex64::new(0.0, 0.0); s.len()];

    for k in 0..s.len() {
        let mut sum = Complex64::new(0.0, 0.0);

        for j in 0..x.len() {
            let (sn, cs) = (sign * (s[k] * x[j] + t[k] * y[j])).sin_cos();
            sum += strengths[j] * Complex64::new(cs, sn);
        }

        out[k] = sum;
    }

    out
}

/// Exact O(M * n0 * n1 * n2) reference 3D Type-1 NUFFT in f64.
#[allow(clippy::too_many_arguments)]
fn exact_3d_type1(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    strengths: &[Complex64],
    n0: usize,
    n1: usize,
    n2: usize,
    direction: Direction,
) -> Vec<Complex64> {
    let sign = match direction {
        Direction::Forward => -1.0_f64,
        Direction::Inverse => 1.0_f64,
    };

    let m0 = nufft_mode_indices(n0);
    let m1 = nufft_mode_indices(n1);
    let m2 = nufft_mode_indices(n2);
    let mut out = vec![Complex64::new(0.0, 0.0); n0 * n1 * n2];

    for (i0, &k0) in m0.iter().enumerate() {
        for (i1, &k1) in m1.iter().enumerate() {
            for (i2, &k2) in m2.iter().enumerate() {
                let mut sum = Complex64::new(0.0, 0.0);

                for j in 0..x.len() {
                    let phase = (k0 as f64) * x[j] + (k1 as f64) * y[j] + (k2 as f64) * z[j];
                    let (sn, cs) = (sign * phase).sin_cos();
                    sum += strengths[j] * Complex64::new(cs, sn);
                }

                out[(i0 * n1 + i1) * n2 + i2] = sum;
            }
        }
    }

    out
}

/// Exact O(M * n0 * n1 * n2) reference 3D Type-2 NUFFT in f64.
#[allow(clippy::too_many_arguments)]
fn exact_3d_type2(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    modes: &[Complex64],
    n0: usize,
    n1: usize,
    n2: usize,
    direction: Direction,
) -> Vec<Complex64> {
    let sign = match direction {
        Direction::Forward => -1.0_f64,
        Direction::Inverse => 1.0_f64,
    };

    let m0 = nufft_mode_indices(n0);
    let m1 = nufft_mode_indices(n1);
    let m2 = nufft_mode_indices(n2);
    let mut out = vec![Complex64::new(0.0, 0.0); x.len()];

    for j in 0..x.len() {
        let mut sum = Complex64::new(0.0, 0.0);

        for (i0, &k0) in m0.iter().enumerate() {
            for (i1, &k1) in m1.iter().enumerate() {
                for (i2, &k2) in m2.iter().enumerate() {
                    let phase = (k0 as f64) * x[j] + (k1 as f64) * y[j] + (k2 as f64) * z[j];
                    let (sn, cs) = (sign * phase).sin_cos();
                    sum += modes[(i0 * n1 + i1) * n2 + i2] * Complex64::new(cs, sn);
                }
            }
        }

        out[j] = sum;
    }

    out
}

/// Exact O(M * K) reference 3D Type-3 NUFFT in f64.
#[allow(clippy::too_many_arguments)]
fn exact_3d_type3(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    strengths: &[Complex64],
    s: &[f64],
    t: &[f64],
    u: &[f64],
    direction: Direction,
) -> Vec<Complex64> {
    let sign = match direction {
        Direction::Forward => -1.0_f64,
        Direction::Inverse => 1.0_f64,
    };

    let mut out = vec![Complex64::new(0.0, 0.0); s.len()];

    for k in 0..s.len() {
        let mut sum = Complex64::new(0.0, 0.0);

        for j in 0..x.len() {
            let phase = s[k] * x[j] + t[k] * y[j] + u[k] * z[j];
            let (sn, cs) = (sign * phase).sin_cos();
            sum += strengths[j] * Complex64::new(cs, sn);
        }

        out[k] = sum;
    }

    out
}

#[test]
fn nufft_2d_type1_and_type2_match_exact_dft_across_tolerances_and_oversamples() {
    let x64 = deterministic_points(43, -10.0, 10.0, 0.13);
    let y64 = deterministic_points(43, -PI, 3.0 * PI, 0.41);
    let c64 = deterministic_complex(x64.len(), 0.7);

    let x32 = to_f32_slice(&x64);
    let y32 = to_f32_slice(&y64);
    let x32_as64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();
    let y32_as64: Vec<f64> = y32.iter().map(|&v| f64::from(v)).collect();
    let c32 = to_c32_slice(&c64);
    let c32_as64 = c32_to_c64(&c32);

    let mut ws64 = FftWorkspace::new();
    let mut ws32 = FftWorkspace::new();

    for &(n0, n1) in &[(1usize, 7usize), (6, 9), (12, 16)] {
        let modes64 = deterministic_complex(n0 * n1, 1.9);
        let modes32 = to_c32_slice(&modes64);
        let modes32_as64 = c32_to_c64(&modes32);

        for direction in [Direction::Forward, Direction::Inverse] {
            let ref_t1 = exact_2d_type1(&x64, &y64, &c64, n0, n1, direction);
            let ref_t2 = exact_2d_type2(&x64, &y64, &modes64, n0, n1, direction);

            for &oversample in &[1.25, 2.0] {
                for &tol in &[1e-3, 1e-6, 1e-9, 1e-12] {
                    let opts = NufftOptions::new(tol).with_oversample(oversample);
                    let plan = NufftPlan2D::<f64>::new(n0, n1, opts).unwrap();

                    assert_eq!(plan.shape(), (n0, n1));
                    assert_eq!(plan.num_modes(), n0 * n1);
                    assert_eq!(plan.modes_axis0(), nufft_mode_indices(n0));
                    assert_eq!(plan.modes_axis1(), nufft_mode_indices(n1));
                    assert_eq!(plan.mode_index_axis0(0), -((n0 / 2) as isize));
                    assert_eq!(plan.mode_index_axis1(0), -((n1 / 2) as isize));
                    assert!(plan.estimated_bytes() > 0);
                    assert_eq!(plan.tol(), tol);
                    assert_eq!(plan.oversample(), oversample);

                    let mut got_t1 = vec![Complex64::new(0.0, 0.0); n0 * n1];
                    plan.type1_with(&x64, &y64, &c64, &mut got_t1, direction, &mut ws64)
                        .unwrap();
                    let err_t1 = rel_l2_err(&got_t1, &ref_t1);
                    assert!(
                        err_t1 < 5.0 * tol,
                        "2D T1 f64 ({n0}x{n1}) dir={direction:?} os={oversample} tol={tol:e}: err={err_t1:e}"
                    );

                    let mut got_t2 = vec![Complex64::new(0.0, 0.0); x64.len()];
                    plan.type2_with(&x64, &y64, &modes64, &mut got_t2, direction, &mut ws64)
                        .unwrap();
                    let err_t2 = rel_l2_err(&got_t2, &ref_t2);
                    assert!(
                        err_t2 < 5.0 * tol,
                        "2D T2 f64 ({n0}x{n1}) dir={direction:?} os={oversample} tol={tol:e}: err={err_t2:e}"
                    );

                    if oversample == 2.0 && tol == 1e-12 {
                        assert_eq!(
                            nufft2d1(&x64, &y64, &c64, n0, n1, direction, tol).unwrap(),
                            got_t1
                        );
                        assert_eq!(
                            nufft2d2(&x64, &y64, &modes64, n0, n1, direction, tol).unwrap(),
                            got_t2
                        );
                    }
                }
            }

            // f32 parity
            let plan32 = NufftPlan2D::<f32>::new(n0, n1, NufftOptions::new(1e-6)).unwrap();
            let mut got_t1_32 = vec![Complex32::new(0.0, 0.0); n0 * n1];
            plan32
                .type1_with(&x32, &y32, &c32, &mut got_t1_32, direction, &mut ws32)
                .unwrap();
            let ref_t1_32 = exact_2d_type1(&x32_as64, &y32_as64, &c32_as64, n0, n1, direction);
            let err_t1_32 = rel_l2_err(&c32_to_c64(&got_t1_32), &ref_t1_32);
            assert!(
                err_t1_32 < 5e-5,
                "2D T1 f32 ({n0}x{n1}) dir={direction:?}: err={err_t1_32:e}"
            );

            let mut got_t2_32 = vec![Complex32::new(0.0, 0.0); x32.len()];
            plan32
                .type2_with(&x32, &y32, &modes32, &mut got_t2_32, direction, &mut ws32)
                .unwrap();
            let ref_t2_32 = exact_2d_type2(&x32_as64, &y32_as64, &modes32_as64, n0, n1, direction);
            let err_t2_32 = rel_l2_err(&c32_to_c64(&got_t2_32), &ref_t2_32);
            assert!(
                err_t2_32 < 5e-5,
                "2D T2 f32 ({n0}x{n1}) dir={direction:?}: err={err_t2_32:e}"
            );
        }
    }
}

#[test]
fn nufft_2d_and_3d_satisfy_exact_hermitian_adjointness() {
    let inner_prod = |a: &[Complex64], b: &[Complex64]| -> Complex64 {
        a.iter()
            .zip(b.iter())
            .fold(Complex64::new(0.0, 0.0), |acc, (&u, &v)| acc + u * v.conj())
    };

    let x = deterministic_points(37, -8.0, 8.0, 0.17);
    let y = deterministic_points(37, -5.0, 12.0, 0.53);
    let z = deterministic_points(37, -11.0, 4.0, 0.89);
    let c = deterministic_complex(x.len(), 2.3);

    // 2D adjointness even at loose tol = 1e-3
    for &tol in &[1e-3, 1e-12] {
        let plan2 = NufftPlan2D::<f64>::new(9, 12, NufftOptions::new(tol)).unwrap();
        let f2 = deterministic_complex(plan2.num_modes(), 4.7);

        let t1 = plan2.type1(&x, &y, &c, Direction::Forward).unwrap();
        let t2 = plan2.type2(&x, &y, &f2, Direction::Inverse).unwrap();

        let lhs = inner_prod(&t1, &f2);
        let rhs = inner_prod(&c, &t2);
        let scale = (lhs.re * lhs.re + lhs.im * lhs.im).sqrt().max(1.0);
        let diff = ((lhs.re - rhs.re).powi(2) + (lhs.im - rhs.im).powi(2)).sqrt();
        assert!(diff / scale < 1e-12, "2D adjointness tol={tol:e}");

        // 3D adjointness even at loose tol = 1e-3
        let plan3 = NufftPlan3D::<f64>::new(5, 6, 7, NufftOptions::new(tol)).unwrap();
        let f3 = deterministic_complex(plan3.num_modes(), 5.9);

        let t1_3 = plan3.type1(&x, &y, &z, &c, Direction::Forward).unwrap();
        let t2_3 = plan3.type2(&x, &y, &z, &f3, Direction::Inverse).unwrap();

        let lhs3 = inner_prod(&t1_3, &f3);
        let rhs3 = inner_prod(&c, &t2_3);
        let scale3 = (lhs3.re * lhs3.re + lhs3.im * lhs3.im).sqrt().max(1.0);
        let diff3 = ((lhs3.re - rhs3.re).powi(2) + (lhs3.im - rhs3.im).powi(2)).sqrt();
        assert!(diff3 / scale3 < 1e-12, "3D adjointness tol={tol:e}");
    }
}

#[test]
fn nufft_2d_type3_matches_exact_dft_and_degenerate_geometries() {
    let x = deterministic_points(31, 5.0, 9.0, 0.11);
    let y = deterministic_points(31, -4.0, 1.5, 0.29);
    let c = deterministic_complex(x.len(), 3.1);
    let s = deterministic_points(27, -3.5, 2.5, 0.47);
    let t = deterministic_points(27, 8.0, 12.0, 0.61);

    for direction in [Direction::Forward, Direction::Inverse] {
        let expected = exact_2d_type3(&x, &y, &c, &s, &t, direction);

        for &oversample in &[1.25, 2.0] {
            for &tol in &[1e-3, 1e-6, 1e-9, 1e-12] {
                let opts = NufftOptions::new(tol).with_oversample(oversample);
                let got = nufft2d3_with_options(&x, &y, &c, &s, &t, direction, opts).unwrap();
                let err = rel_l2_err(&got, &expected);
                assert!(
                    err < 5.0 * tol,
                    "2D T3 dir={direction:?} os={oversample} tol={tol:e}: err={err:e}"
                );
            }
        }
    }

    // f32 parity
    let x32 = to_f32_slice(&x);
    let y32 = to_f32_slice(&y);
    let c32 = to_c32_slice(&c);
    let s32 = to_f32_slice(&s);
    let t32 = to_f32_slice(&t);
    let got32 = nufft2d3(&x32, &y32, &c32, &s32, &t32, Direction::Forward, 1e-6).unwrap();
    let ref32 = exact_2d_type3(
        &x32.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        &y32.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        &c32_to_c64(&c32),
        &s32.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        &t32.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        Direction::Forward,
    );
    assert!(rel_l2_err(&c32_to_c64(&got32), &ref32) < 5e-5);

    // Partial & full degenerate geometries (collinear sources / targets)
    let x_const = vec![4.2_f64; x.len()];
    let y_const = vec![-2.7_f64; y.len()];
    let s_const = vec![1.9_f64; s.len()];
    let t_const = vec![-3.1_f64; t.len()];

    for (name, xx, yy, ss, tt) in [
        ("collinear_x_const", &x_const, &y, &s, &t),
        ("collinear_y_const", &x, &y_const, &s, &t),
        ("collinear_s_const", &x, &y, &s_const, &t),
        ("collinear_t_const", &x, &y, &s, &t_const),
        ("all_degenerate", &x_const, &y_const, &s, &t_const),
    ] {
        let expected = exact_2d_type3(xx, yy, &c, ss, tt, Direction::Forward);
        let got = nufft2d3(xx, yy, &c, ss, tt, Direction::Forward, 1e-12).unwrap();
        let err = rel_l2_err(&got, &expected);
        assert!(err < 5e-12, "2D T3 degenerate {name}: err={err:e}");
    }
}

#[test]
fn nufft_3d_type1_and_type2_match_exact_dft_across_tolerances_and_oversamples() {
    let x64 = deterministic_points(29, -9.0, 9.0, 0.19);
    let y64 = deterministic_points(29, -PI, 2.0 * PI, 0.43);
    let z64 = deterministic_points(29, -6.0, 7.0, 0.71);
    let c64 = deterministic_complex(x64.len(), 1.3);

    let x32 = to_f32_slice(&x64);
    let y32 = to_f32_slice(&y64);
    let z32 = to_f32_slice(&z64);
    let x32_as64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();
    let y32_as64: Vec<f64> = y32.iter().map(|&v| f64::from(v)).collect();
    let z32_as64: Vec<f64> = z32.iter().map(|&v| f64::from(v)).collect();
    let c32 = to_c32_slice(&c64);
    let c32_as64 = c32_to_c64(&c32);

    let mut ws64 = FftWorkspace::new();
    let mut ws32 = FftWorkspace::new();

    for &(n0, n1, n2) in &[(1usize, 4usize, 5usize), (5, 6, 7), (8, 6, 9)] {
        let modes64 = deterministic_complex(n0 * n1 * n2, 2.7);
        let modes32 = to_c32_slice(&modes64);
        let modes32_as64 = c32_to_c64(&modes32);

        for direction in [Direction::Forward, Direction::Inverse] {
            let ref_t1 = exact_3d_type1(&x64, &y64, &z64, &c64, n0, n1, n2, direction);
            let ref_t2 = exact_3d_type2(&x64, &y64, &z64, &modes64, n0, n1, n2, direction);

            for &oversample in &[1.25, 2.0] {
                for &tol in &[1e-3, 1e-6, 1e-9, 1e-12] {
                    let opts = NufftOptions::new(tol).with_oversample(oversample);
                    let plan = NufftPlan3D::<f64>::new(n0, n1, n2, opts).unwrap();

                    assert_eq!(plan.shape(), (n0, n1, n2));
                    assert_eq!(plan.num_modes(), n0 * n1 * n2);
                    assert_eq!(plan.modes_axis0(), nufft_mode_indices(n0));
                    assert_eq!(plan.modes_axis1(), nufft_mode_indices(n1));
                    assert_eq!(plan.modes_axis2(), nufft_mode_indices(n2));
                    assert!(plan.estimated_bytes() > 0);

                    let mut got_t1 = vec![Complex64::new(0.0, 0.0); n0 * n1 * n2];
                    plan.type1_with(&x64, &y64, &z64, &c64, &mut got_t1, direction, &mut ws64)
                        .unwrap();
                    let err_t1 = rel_l2_err(&got_t1, &ref_t1);
                    assert!(
                        err_t1 < 5.0 * tol,
                        "3D T1 f64 ({n0}x{n1}x{n2}) dir={direction:?} os={oversample} tol={tol:e}: err={err_t1:e}"
                    );

                    let mut got_t2 = vec![Complex64::new(0.0, 0.0); x64.len()];
                    plan.type2_with(
                        &x64,
                        &y64,
                        &z64,
                        &modes64,
                        &mut got_t2,
                        direction,
                        &mut ws64,
                    )
                    .unwrap();
                    let err_t2 = rel_l2_err(&got_t2, &ref_t2);
                    assert!(
                        err_t2 < 5.0 * tol,
                        "3D T2 f64 ({n0}x{n1}x{n2}) dir={direction:?} os={oversample} tol={tol:e}: err={err_t2:e}"
                    );

                    if oversample == 2.0 && tol == 1e-12 {
                        assert_eq!(
                            nufft3d1(&x64, &y64, &z64, &c64, n0, n1, n2, direction, tol).unwrap(),
                            got_t1
                        );
                        assert_eq!(
                            nufft3d2(&x64, &y64, &z64, &modes64, n0, n1, n2, direction, tol)
                                .unwrap(),
                            got_t2
                        );
                    }
                }
            }

            // f32 parity
            let plan32 = NufftPlan3D::<f32>::new(n0, n1, n2, NufftOptions::new(1e-6)).unwrap();
            let mut got_t1_32 = vec![Complex32::new(0.0, 0.0); n0 * n1 * n2];
            plan32
                .type1_with(&x32, &y32, &z32, &c32, &mut got_t1_32, direction, &mut ws32)
                .unwrap();
            let ref_t1_32 = exact_3d_type1(
                &x32_as64, &y32_as64, &z32_as64, &c32_as64, n0, n1, n2, direction,
            );
            assert!(rel_l2_err(&c32_to_c64(&got_t1_32), &ref_t1_32) < 5e-5);

            let mut got_t2_32 = vec![Complex32::new(0.0, 0.0); x32.len()];
            plan32
                .type2_with(
                    &x32,
                    &y32,
                    &z32,
                    &modes32,
                    &mut got_t2_32,
                    direction,
                    &mut ws32,
                )
                .unwrap();
            let ref_t2_32 = exact_3d_type2(
                &x32_as64,
                &y32_as64,
                &z32_as64,
                &modes32_as64,
                n0,
                n1,
                n2,
                direction,
            );
            assert!(rel_l2_err(&c32_to_c64(&got_t2_32), &ref_t2_32) < 5e-5);
        }
    }
}

#[test]
fn nufft_3d_type3_matches_exact_dft_and_coplanar_collinear_geometries() {
    let x = deterministic_points(21, 1.5, 4.0, 0.13);
    let y = deterministic_points(21, -2.5, 0.5, 0.31);
    let z = deterministic_points(21, 3.0, 5.5, 0.57);
    let c = deterministic_complex(x.len(), 4.1);
    let s = deterministic_points(19, -2.0, 1.5, 0.23);
    let t = deterministic_points(19, 4.0, 6.5, 0.49);
    let u = deterministic_points(19, -5.0, -2.5, 0.79);

    for direction in [Direction::Forward, Direction::Inverse] {
        let expected = exact_3d_type3(&x, &y, &z, &c, &s, &t, &u, direction);

        for &oversample in &[1.25, 2.0] {
            for &tol in &[1e-3, 1e-6, 1e-9, 1e-12] {
                let opts = NufftOptions::new(tol).with_oversample(oversample);
                let got =
                    nufft3d3_with_options(&x, &y, &z, &c, &s, &t, &u, direction, opts).unwrap();
                let err = rel_l2_err(&got, &expected);
                assert!(
                    err < 5.0 * tol,
                    "3D T3 dir={direction:?} os={oversample} tol={tol:e}: err={err:e}"
                );
            }
        }
    }

    // All 7 degenerate subsets (0 active, 3x 1-active, 3x 2-active coplanar)
    let xc = vec![2.3_f64; x.len()];
    let yc = vec![-1.7_f64; y.len()];
    let zc = vec![4.1_f64; z.len()];
    let sc = vec![-0.9_f64; s.len()];
    let tc = vec![3.2_f64; t.len()];
    let uc = vec![1.4_f64; u.len()];

    for (name, xx, yy, zz, ss, tt, uu) in [
        ("none_active", &xc, &yc, &zc, &s, &t, &u),
        ("only_axis0", &x, &yc, &z, &s, &t, &uc),
        ("only_axis1", &xc, &y, &zc, &s, &t, &u),
        ("only_axis2", &x, &y, &z, &sc, &tc, &u),
        ("coplanar_01", &x, &y, &zc, &s, &t, &u),
        ("coplanar_02", &x, &yc, &z, &s, &t, &u),
        ("coplanar_12", &xc, &y, &z, &s, &t, &u),
    ] {
        let expected = exact_3d_type3(xx, yy, zz, &c, ss, tt, uu, Direction::Forward);
        let got = nufft3d3(xx, yy, zz, &c, ss, tt, uu, Direction::Forward, 1e-12).unwrap();
        let err = rel_l2_err(&got, &expected);
        assert!(err < 5e-12, "3D T3 degenerate {name}: err={err:e}");
    }
}

#[test]
fn bucketed_large_m_matches_unbucketed_1d_2d_3d() {
    let m = 5000usize;
    let x = deterministic_points(m, -20.0, 20.0, 0.11);
    let y = deterministic_points(m, -15.0, 15.0, 0.37);
    let z = deterministic_points(m, -10.0, 10.0, 0.67);
    let c = deterministic_complex(m, 0.9);

    // 1D: exact scratch_req (unbucketed) vs bucketed_scratch_req (bucketed)
    let p1 = NufftPlan1D::<f64>::new(64, NufftOptions::new(1e-12)).unwrap();
    let mut mem_min = MemBuffer::new(p1.scratch_req());
    let mut mem_bkt = MemBuffer::new(p1.bucketed_scratch_req(m));

    let mut t1_unb = vec![Complex64::new(0.0, 0.0); 64];
    let mut t1_bkt = vec![Complex64::new(0.0, 0.0); 64];
    p1.type1_with_stack(
        &x,
        &c,
        &mut t1_unb,
        Direction::Forward,
        MemStack::new(&mut mem_min),
    )
    .unwrap();
    p1.type1_with_stack(
        &x,
        &c,
        &mut t1_bkt,
        Direction::Forward,
        MemStack::new(&mut mem_bkt),
    )
    .unwrap();
    assert!(rel_l2_err(&t1_bkt, &t1_unb) < 1e-13);

    let mut t2_unb = vec![Complex64::new(0.0, 0.0); m];
    let mut t2_bkt = vec![Complex64::new(0.0, 0.0); m];
    p1.type2_with_stack(
        &x,
        &t1_bkt,
        &mut t2_unb,
        Direction::Inverse,
        MemStack::new(&mut mem_min),
    )
    .unwrap();
    p1.type2_with_stack(
        &x,
        &t1_bkt,
        &mut t2_bkt,
        Direction::Inverse,
        MemStack::new(&mut mem_bkt),
    )
    .unwrap();
    assert_eq!(t2_bkt, t2_unb);

    // 2D: unbucketed vs bucketed
    let p2 = NufftPlan2D::<f64>::new(16, 16, NufftOptions::new(1e-9)).unwrap();
    let mut mem2_min = MemBuffer::new(p2.scratch_req());
    let mut mem2_bkt = MemBuffer::new(p2.bucketed_scratch_req(m));

    let mut t1_2_unb = vec![Complex64::new(0.0, 0.0); p2.num_modes()];
    let mut t1_2_bkt = vec![Complex64::new(0.0, 0.0); p2.num_modes()];
    p2.type1_with_stack(
        &x,
        &y,
        &c,
        &mut t1_2_unb,
        Direction::Forward,
        MemStack::new(&mut mem2_min),
    )
    .unwrap();
    p2.type1_with_stack(
        &x,
        &y,
        &c,
        &mut t1_2_bkt,
        Direction::Forward,
        MemStack::new(&mut mem2_bkt),
    )
    .unwrap();
    assert!(rel_l2_err(&t1_2_bkt, &t1_2_unb) < 1e-13);

    let mut t2_2_unb = vec![Complex64::new(0.0, 0.0); m];
    let mut t2_2_bkt = vec![Complex64::new(0.0, 0.0); m];
    p2.type2_with_stack(
        &x,
        &y,
        &t1_2_bkt,
        &mut t2_2_unb,
        Direction::Inverse,
        MemStack::new(&mut mem2_min),
    )
    .unwrap();
    p2.type2_with_stack(
        &x,
        &y,
        &t1_2_bkt,
        &mut t2_2_bkt,
        Direction::Inverse,
        MemStack::new(&mut mem2_bkt),
    )
    .unwrap();
    assert_eq!(t2_2_bkt, t2_2_unb);

    // 3D: unbucketed vs bucketed
    let p3 = NufftPlan3D::<f64>::new(6, 6, 6, NufftOptions::new(1e-6)).unwrap();
    let mut mem3_min = MemBuffer::new(p3.scratch_req());
    let mut mem3_bkt = MemBuffer::new(p3.bucketed_scratch_req(m));

    let mut t1_3_unb = vec![Complex64::new(0.0, 0.0); p3.num_modes()];
    let mut t1_3_bkt = vec![Complex64::new(0.0, 0.0); p3.num_modes()];
    p3.type1_with_stack(
        &x,
        &y,
        &z,
        &c,
        &mut t1_3_unb,
        Direction::Forward,
        MemStack::new(&mut mem3_min),
    )
    .unwrap();
    p3.type1_with_stack(
        &x,
        &y,
        &z,
        &c,
        &mut t1_3_bkt,
        Direction::Forward,
        MemStack::new(&mut mem3_bkt),
    )
    .unwrap();
    assert!(rel_l2_err(&t1_3_bkt, &t1_3_unb) < 1e-13);

    let mut t2_3_unb = vec![Complex64::new(0.0, 0.0); m];
    let mut t2_3_bkt = vec![Complex64::new(0.0, 0.0); m];
    p3.type2_with_stack(
        &x,
        &y,
        &z,
        &t1_3_bkt,
        &mut t2_3_unb,
        Direction::Inverse,
        MemStack::new(&mut mem3_min),
    )
    .unwrap();
    p3.type2_with_stack(
        &x,
        &y,
        &z,
        &t1_3_bkt,
        &mut t2_3_bkt,
        Direction::Inverse,
        MemStack::new(&mut mem3_bkt),
    )
    .unwrap();
    assert_eq!(t2_3_bkt, t2_3_unb);
}

#[test]
fn nufft_2d_and_3d_empty_and_error_handling() {
    assert_eq!(
        NufftPlan2D::<f64>::new(0, 4, NufftOptions::default()).unwrap_err(),
        FftError::ZeroLength
    );
    assert_eq!(
        NufftPlan3D::<f64>::new(2, 0, 4, NufftOptions::default()).unwrap_err(),
        FftError::ZeroLength
    );

    let p2 = NufftPlan2D::<f64>::new(4, 5, NufftOptions::new(1e-9)).unwrap();
    let p3 = NufftPlan3D::<f64>::new(3, 4, 5, NufftOptions::new(1e-9)).unwrap();

    // Empty inputs
    assert_eq!(
        p2.type1(&[], &[], &[], Direction::Forward).unwrap(),
        vec![Complex64::new(0.0, 0.0); 20]
    );
    assert!(
        p2.type2(
            &[],
            &[],
            &vec![Complex64::new(1.0, 0.0); 20],
            Direction::Forward
        )
        .unwrap()
        .is_empty()
    );
    assert_eq!(
        p3.type1(&[], &[], &[], &[], Direction::Forward).unwrap(),
        vec![Complex64::new(0.0, 0.0); 60]
    );
    assert!(
        p3.type2(
            &[],
            &[],
            &[],
            &vec![Complex64::new(1.0, 0.0); 60],
            Direction::Forward
        )
        .unwrap()
        .is_empty()
    );
    assert!(
        nufft2d3::<f64>(
            &[1.0],
            &[1.0],
            &[Complex64::new(1.0, 0.0)],
            &[],
            &[],
            Direction::Forward,
            1e-9
        )
        .unwrap()
        .is_empty()
    );
    assert_eq!(
        nufft3d3::<f64>(
            &[],
            &[],
            &[],
            &[],
            &[1.0, 2.0],
            &[0.0, 1.0],
            &[3.0, 4.0],
            Direction::Forward,
            1e-9
        )
        .unwrap(),
        vec![Complex64::new(0.0, 0.0); 2]
    );

    // Mismatched lengths & non-finite coords
    assert!(matches!(
        p2.type1(
            &[0.0, 1.0],
            &[0.0],
            &[Complex64::new(1.0, 0.0); 2],
            Direction::Forward
        ),
        Err(FftError::LengthMismatch { .. })
    ));
    assert!(matches!(
        p3.type1(
            &[0.0],
            &[0.0],
            &[0.0, 1.0],
            &[Complex64::new(1.0, 0.0)],
            Direction::Forward
        ),
        Err(FftError::LengthMismatch { .. })
    ));
    assert!(matches!(
        p2.type1(
            &[f64::NAN],
            &[0.0],
            &[Complex64::new(1.0, 0.0)],
            Direction::Forward
        ),
        Err(FftError::InvalidParameter { .. })
    ));
    assert!(matches!(
        nufft3d3(
            &[0.0],
            &[0.0],
            &[f64::INFINITY],
            &[Complex64::new(1.0, 0.0)],
            &[1.0],
            &[1.0],
            &[1.0],
            Direction::Forward,
            1e-9
        ),
        Err(FftError::InvalidParameter { .. })
    ));

    // ScratchTooSmall
    let mut tiny = MemBuffer::new(StackReq::new::<u8>(1));
    let mut out2 = vec![Complex64::new(0.0, 0.0); 20];
    assert!(matches!(
        p2.type1_with_stack(
            &[0.5],
            &[0.5],
            &[Complex64::new(1.0, 0.0)],
            &mut out2,
            Direction::Forward,
            MemStack::new(&mut tiny)
        ),
        Err(FftError::ScratchTooSmall { .. })
    ));
}
