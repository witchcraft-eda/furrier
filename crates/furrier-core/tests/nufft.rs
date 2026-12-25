use core::f64::consts::PI;

use furrier_core::{
    Complex, Complex32, Complex64, Direction, FftError, FftWorkspace, Float, MemBuffer, MemStack,
    NufftOptions, NufftPlan1D, StackReq, nufft_mode_indices, nufft1d1, nufft1d2, nufft1d3,
    nufft1d3_with_options,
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
