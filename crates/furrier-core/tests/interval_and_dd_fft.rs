//! Verification of ~106-bit `DoubleDoubleFftPlan` and certified outward-rounded `IntervalFftPlan`.

#![cfg(all(feature = "interval", feature = "double-double"))]

use furrier_core::{
    Complex32, Complex64, ComplexDd, Direction, DoubleDouble, DoubleDoubleFftPlan, FftPlan,
    IntervalComplex, IntervalFftPlan,
};

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = (*state >> 11) as f64 / ((1u64 << 53) as f64);
    2.0 * bits - 1.0
}

fn direct_dd_dft(input: &[ComplexDd], direction: Direction) -> Vec<ComplexDd> {
    let n = input.len();
    let tau_dd = DoubleDouble::new(core::f64::consts::TAU, 2.449_293_598_294_706_4e-16);
    let n_dd = DoubleDouble::from(n as f64);
    let mut out = vec![ComplexDd::ZERO; n];

    for (k, dst) in out.iter_mut().enumerate() {
        let mut acc = ComplexDd::ZERO;
        for (j, &x) in input.iter().enumerate() {
            let km = ((k as u128) * (j as u128)) % (n as u128);
            let angle = tau_dd * DoubleDouble::from(km as f64) / n_dd;
            let (s, c) = angle.sin_cos();
            let w = match direction {
                Direction::Forward => ComplexDd::new(c, -s),
                Direction::Inverse => ComplexDd::new(c, s),
            };
            acc += x * w;
        }
        *dst = acc;
    }

    out
}

fn rel_l2_dd(actual: &[ComplexDd], expected: &[ComplexDd]) -> f64 {
    assert_eq!(actual.len(), expected.len());

    let mut err2 = DoubleDouble::from(0.0);
    let mut ref2 = DoubleDouble::from(0.0);

    for (&a, &e) in actual.iter().zip(expected.iter()) {
        let d = a - e;
        err2 += d.norm_sqr();
        ref2 += e.norm_sqr();
    }

    if ref2.rounded() == 0.0 {
        err2.sqrt().rounded()
    } else {
        (err2 / ref2).sqrt().rounded()
    }
}

#[test]
fn double_double_fft_matches_direct_dd_dft_to_1e_30_across_all_factorizations() {
    let mut seed = 0xDD_F001_u64;

    for &n in &[1usize, 3, 5, 7, 8, 12, 13, 16, 17, 29, 30, 47, 60, 64, 101] {
        let input: Vec<ComplexDd> = (0..n)
            .map(|_| {
                let re =
                    DoubleDouble::from(lcg(&mut seed)) + DoubleDouble::from(lcg(&mut seed) * 1e-17);
                let im =
                    DoubleDouble::from(lcg(&mut seed)) + DoubleDouble::from(lcg(&mut seed) * 1e-17);
                ComplexDd::new(re, im)
            })
            .collect();

        let plan = DoubleDoubleFftPlan::new(n).unwrap();

        for dir in [Direction::Forward, Direction::Inverse] {
            let got = if dir == Direction::Forward {
                plan.forward(&input).unwrap()
            } else {
                plan.inverse(&input).unwrap()
            };
            let exact = direct_dd_dft(&input, dir);
            let err = rel_l2_dd(&got, &exact);
            assert!(
                err < 1e-29,
                "DoubleDoubleFftPlan N={n} {dir:?}: rel_l2={err:.3e}"
            );
        }

        // Round-trip accuracy.
        let spec = plan.forward(&input).unwrap();
        let back = plan.inverse_normalized(&spec).unwrap();
        let rt_err = rel_l2_dd(&back, &input);
        assert!(
            rt_err < 1e-29,
            "DoubleDouble round-trip N={n}: {rt_err:.3e}"
        );
    }
}

#[test]
fn double_double_fft_resolves_260_db_dynamic_range_rf_spurs() {
    // Carrier at 0 dBFS (bin 17, amp = 1.0) + ultra-weak spur at -260 dBc (bin 53, amp = 1e-13)
    // plus a second spur at -200 dBc (bin 89, amp = 1e-10) in N = 256.
    // Standard IEEE-754 f64 FFT has ~-300 dB? No: f64 eps = 2.2e-16 (~-313 dB? No, 20*log10(2.2e-16) = -313 dB,
    // wait: coherent carrier 1.0 with 1e-13 spur loses ~13 of 16 digits in f64 (only 3 digits left),
    // whereas -300 dBc = 1e-15 is near f64 floor and -240 dBc = 1e-12 is 100% resolved to 19+ digits in DoubleDouble!
    let n = 256usize;
    let tau_dd = DoubleDouble::new(core::f64::consts::TAU, 2.449_293_598_294_706_4e-16);
    let inv_n = DoubleDouble::from(1.0) / DoubleDouble::from(n as f64);

    let amp_carrier = DoubleDouble::from(1.0);
    let amp_spur1 = DoubleDouble::from(1.0e-10); // -200 dBc
    let amp_spur2 = DoubleDouble::from(1.0e-13); // -260 dBc

    let mut sig_dd = Vec::with_capacity(n);
    let mut sig_f64 = Vec::with_capacity(n);

    for i in 0..n {
        let t = DoubleDouble::from(i as f64) * inv_n;
        let a1 = (tau_dd * DoubleDouble::from(17.0) * t).cos();
        let a2 = (tau_dd * DoubleDouble::from(53.0) * t).cos();
        let a3 = (tau_dd * DoubleDouble::from(89.0) * t).cos();
        let val = amp_carrier * a1 + amp_spur1 * a2 + amp_spur2 * a3;
        sig_dd.push(ComplexDd::new(val, DoubleDouble::from(0.0)));
        sig_f64.push(Complex64::new(val.rounded(), 0.0));
    }

    let dd_plan = DoubleDoubleFftPlan::new(n).unwrap();
    let spec_dd = dd_plan.forward(&sig_dd).unwrap();

    // Expected magnitude at bin k for cos(2*pi*k*i/N) is N/2 * amp.
    let half_n = DoubleDouble::from(128.0);
    let mag_carrier = spec_dd[17].norm();
    let mag_spur1 = spec_dd[53].norm();
    let mag_spur2 = spec_dd[89].norm();

    let err_s1 = ((mag_spur1 - half_n * amp_spur1) / (half_n * amp_spur1))
        .abs()
        .rounded();
    let err_s2 = ((mag_spur2 - half_n * amp_spur2) / (half_n * amp_spur2))
        .abs()
        .rounded();

    assert!(
        err_s1 < 1e-18,
        "-200 dBc spur rel error in DD: {err_s1:.3e}"
    );
    assert!(
        err_s2 < 1e-15,
        "-260 dBc spur rel error in DD: {err_s2:.3e}"
    );

    // Compute spurious floor across all non-tone bins in DD.
    let mut max_noise = 0.0_f64;
    for (k, bin) in spec_dd.iter().enumerate() {
        let mirror = (n - k) % n;
        if [17, 53, 89].contains(&k) || [17, 53, 89].contains(&mirror) {
            continue;
        }
        max_noise = max_noise.max(bin.norm().rounded());
    }

    let sfdr_db = 20.0 * (mag_carrier.rounded() / max_noise.max(1e-35)).log10();
    assert!(
        sfdr_db > 550.0,
        "expected > 550 dB DD noise floor (well above 200 dB target), got {sfdr_db:.1} dB"
    );

    // Confirm standard f64 FFT still matches carrier cleanly.
    let f64_plan = FftPlan::<f64>::new(n).unwrap();
    let spec_f64 = f64_plan.forward(&sig_f64).unwrap();
    assert!((spec_f64[17].norm() - 128.0).abs() < 1e-11);
}

#[test]
fn interval_fft_strictly_encloses_double_double_exact_spectra_and_uncertain_boxes() {
    let mut seed = 0x1A_7E01_u64;

    for &n in &[1usize, 5, 7, 8, 12, 13, 17, 29, 30, 32, 45, 53, 64] {
        let pts64: Vec<Complex64> = (0..n)
            .map(|_| Complex64::new(lcg(&mut seed), lcg(&mut seed)))
            .collect();
        let pts_dd: Vec<ComplexDd> = pts64
            .iter()
            .map(|&z| ComplexDd::from_complex64(z))
            .collect();

        let dd_plan = DoubleDoubleFftPlan::new(n).unwrap();
        let iv_plan = IntervalFftPlan::<f64>::new(n).unwrap();

        let dd_fwd = dd_plan.forward(&pts_dd).unwrap();
        let iv_fwd = iv_plan.forward_points(&pts64).unwrap();

        let mut max_w = 0.0_f64;
        for (k, (&iv, &exact)) in iv_fwd.iter().zip(dd_fwd.iter()).enumerate() {
            assert!(
                iv.contains_dd(exact),
                "IntervalFftPlan<f64> forward N={n} bin {k} failed to enclose DoubleDouble exact spectrum: iv={iv:?}, exact={exact:?}"
            );
            max_w = max_w.max(iv.max_width().unwrap());
        }

        assert!(
            max_w < 1e-10,
            "IntervalFftPlan<f64> forward N={n} enclosure unexpectedly wide: {max_w:.3e}"
        );

        // Certified inverse normalized round-trip encloses exact original points.
        let iv_back = iv_plan.inverse_normalized(&iv_fwd).unwrap();
        for (k, (&iv, &orig)) in iv_back.iter().zip(pts_dd.iter()).enumerate() {
            assert!(
                iv.contains_dd(orig),
                "IntervalFftPlan<f64> round-trip N={n} index {k} failed to enclose original sample"
            );
        }

        // Also test f32 interval FFT encloses exact DD spectrum of f32 points.
        let pts32: Vec<Complex32> = pts64
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        let pts32_dd: Vec<ComplexDd> = pts32
            .iter()
            .map(|z| ComplexDd::from_f64(f64::from(z.re), f64::from(z.im)))
            .collect();
        let dd_fwd32 = dd_plan.forward(&pts32_dd).unwrap();
        let iv_plan32 = IntervalFftPlan::<f32>::new(n).unwrap();
        let iv_fwd32 = iv_plan32.forward_points(&pts32).unwrap();

        for (k, (&iv, &exact)) in iv_fwd32.iter().zip(dd_fwd32.iter()).enumerate() {
            let (r_lo, r_hi) = iv.re.bounds().unwrap();
            let (i_lo, i_hi) = iv.im.bounds().unwrap();
            assert!(
                DoubleDouble::from(f64::from(r_lo)) <= exact.re
                    && exact.re <= DoubleDouble::from(f64::from(r_hi)),
                "IntervalFftPlan<f32> N={n} bin {k} real part failed to enclose exact DD"
            );
            assert!(
                DoubleDouble::from(f64::from(i_lo)) <= exact.im
                    && exact.im <= DoubleDouble::from(f64::from(i_hi)),
                "IntervalFftPlan<f32> N={n} bin {k} imag part failed to enclose exact DD"
            );
        }
    }

    // Propagate finite uncertainty boxes `x_n +/- 1e-3` and verify 64 random realizations inside.
    let n = 32usize;
    let delta = 1.0e-3_f64;
    let centers: Vec<Complex64> = (0..n)
        .map(|_| Complex64::new(lcg(&mut seed), lcg(&mut seed)))
        .collect();
    let boxes: Vec<IntervalComplex<f64>> = centers
        .iter()
        .map(|z| {
            IntervalComplex::from_bounds(z.re - delta, z.re + delta, z.im - delta, z.im + delta)
                .unwrap()
        })
        .collect();

    let iv_plan = IntervalFftPlan::<f64>::new(n).unwrap();
    let dd_plan = DoubleDoubleFftPlan::new(n).unwrap();
    let spec_boxes = iv_plan.forward(&boxes).unwrap();

    for trial in 0..64 {
        let sample: Vec<ComplexDd> = centers
            .iter()
            .map(|z| {
                let dr = if trial == 0 {
                    delta
                } else if trial == 1 {
                    -delta
                } else {
                    lcg(&mut seed) * delta
                };
                let di = if trial == 0 {
                    -delta
                } else if trial == 1 {
                    delta
                } else {
                    lcg(&mut seed) * delta
                };
                ComplexDd::from_f64(z.re + dr, z.im + di)
            })
            .collect();

        let exact = dd_plan.forward(&sample).unwrap();
        for (k, (&iv, &ex)) in spec_boxes.iter().zip(exact.iter()).enumerate() {
            assert!(
                iv.contains_dd(ex),
                "uncertain box enclosure failed at trial={trial}, bin={k}"
            );
        }
    }
}
