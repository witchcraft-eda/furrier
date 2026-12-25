//! Integration tests for:
//! 1. First-class Split-Complex (SoA) 1D FFT execution (`FftPlan::*_split_*`)
//! 2. Vectorized tiled transpose (`transpose_tiled`, 2D FFTs, 4-step 1D FFTs)
//! 3. Fused small-N real FFT (`RfftPlan` for N = 16, 32, 64, 128, 256)

use furrier_core::{
    Complex, Direction, FftError, FftPlan, FftPlan2D, FftWorkspace, Float, MemBuffer, MemStack,
    RfftPlan, RfftPlan2D, transpose_tiled,
};

fn signal_complex<F: Float>(n: usize) -> Vec<Complex<F>> {
    (0..n)
        .map(|i| {
            let t = (i as f64) * 0.137 + 0.5;
            Complex::new(
                F::from_f64((t * 1.1).sin() * 1.7 - (t * 0.37).cos() * 0.4),
                F::from_f64((t * 0.83).cos() * 1.3 + (t * 0.29).sin() * 0.6),
            )
        })
        .collect()
}

fn signal_real<F: Float>(n: usize) -> Vec<F> {
    (0..n)
        .map(|i| {
            let t = (i as f64) * 0.213 + 0.3;
            F::from_f64((t * 1.3).sin() * 2.1 + (t * 0.57).cos() * 0.8 - 0.15)
        })
        .collect()
}

fn max_abs_diff_complex<F: Float>(a: &[Complex<F>], b: &[Complex<F>]) -> f64 {
    assert_eq!(a.len(), b.len());

    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let dr = (x.re - y.re).to_f64().abs();
            let di = (x.im - y.im).to_f64().abs();
            dr.max(di)
        })
        .fold(0.0_f64, f64::max)
}

fn max_rel_diff_complex<F: Float>(a: &[Complex<F>], b: &[Complex<F>]) -> f64 {
    let norm = b
        .iter()
        .map(|z| z.re.to_f64().hypot(z.im.to_f64()))
        .fold(0.0_f64, f64::max)
        .max(1.0);

    max_abs_diff_complex(a, b) / norm
}

fn check_split_matches_interleaved<F: Float>(n: usize, tol_rel: f64) {
    let plan = FftPlan::<F>::new(n).unwrap();
    let input = signal_complex::<F>(n);

    // Reference forward & inverse via interleaved API
    let ref_fwd = plan.forward(&input).unwrap();
    let ref_inv = plan.inverse(&ref_fwd).unwrap();
    let ref_inv_norm = plan.inverse_normalized(&ref_fwd).unwrap();

    // 1. Explicit MemStack API (`forward_split_with_stack`, `inverse_split_with_stack`, `inverse_normalized_split_with_stack`)
    let mut mem = MemBuffer::new(plan.split_scratch_req());
    let stack = MemStack::new(&mut mem);

    let mut re: Vec<F> = input.iter().map(|z| z.re).collect();
    let mut im: Vec<F> = input.iter().map(|z| z.im).collect();

    plan.forward_split_with_stack(&mut re, &mut im, stack)
        .unwrap();

    let got_fwd: Vec<Complex<F>> = re
        .iter()
        .zip(im.iter())
        .map(|(&r, &i)| Complex::new(r, i))
        .collect();
    let err_fwd = max_rel_diff_complex(&got_fwd, &ref_fwd);
    assert!(
        err_fwd < tol_rel,
        "split forward mismatch n={n}: rel_err={err_fwd:.3e} >= {tol_rel:.3e}"
    );

    let mut inv_re = re.clone();
    let mut inv_im = im.clone();
    plan.inverse_split_with_stack(&mut inv_re, &mut inv_im, stack)
        .unwrap();

    let got_inv: Vec<Complex<F>> = inv_re
        .iter()
        .zip(inv_im.iter())
        .map(|(&r, &i)| Complex::new(r, i))
        .collect();
    let err_inv = max_rel_diff_complex(&got_inv, &ref_inv);
    assert!(
        err_inv < tol_rel,
        "split unnormalized inverse mismatch n={n}: rel_err={err_inv:.3e} >= {tol_rel:.3e}"
    );

    plan.inverse_normalized_split_with_stack(&mut re, &mut im, stack)
        .unwrap();

    let got_roundtrip: Vec<Complex<F>> = re
        .iter()
        .zip(im.iter())
        .map(|(&r, &i)| Complex::new(r, i))
        .collect();
    let err_rt = max_rel_diff_complex(&got_roundtrip, &input);
    let err_vs_ref = max_rel_diff_complex(&got_roundtrip, &ref_inv_norm);
    assert!(
        err_rt < tol_rel && err_vs_ref < tol_rel,
        "split normalized inverse mismatch n={n}: rt={err_rt:.3e}, ref={err_vs_ref:.3e}"
    );

    // 2. Convenience `_with` (FftWorkspace) and `_in_place` wrappers
    let mut ws = FftWorkspace::new();
    let mut ws_re: Vec<F> = input.iter().map(|z| z.re).collect();
    let mut ws_im: Vec<F> = input.iter().map(|z| z.im).collect();

    plan.forward_split_with(&mut ws_re, &mut ws_im, &mut ws)
        .unwrap();
    plan.inverse_normalized_split_with(&mut ws_re, &mut ws_im, &mut ws)
        .unwrap();

    let got_ws: Vec<Complex<F>> = ws_re
        .iter()
        .zip(ws_im.iter())
        .map(|(&r, &i)| Complex::new(r, i))
        .collect();
    assert!(
        max_rel_diff_complex(&got_ws, &input) < tol_rel,
        "workspace split roundtrip mismatch n={n}"
    );

    let mut ip_re: Vec<F> = input.iter().map(|z| z.re).collect();
    let mut ip_im: Vec<F> = input.iter().map(|z| z.im).collect();

    plan.forward_split_in_place(&mut ip_re, &mut ip_im).unwrap();
    let mut ip_inv_re = ip_re.clone();
    let mut ip_inv_im = ip_im.clone();
    plan.inverse_split_in_place(&mut ip_inv_re, &mut ip_inv_im)
        .unwrap();
    plan.inverse_normalized_split_in_place(&mut ip_re, &mut ip_im)
        .unwrap();

    let got_ip: Vec<Complex<F>> = ip_re
        .iter()
        .zip(ip_im.iter())
        .map(|(&r, &i)| Complex::new(r, i))
        .collect();
    assert!(
        max_rel_diff_complex(&got_ip, &input) < tol_rel,
        "in-place split roundtrip mismatch n={n}"
    );
}

#[test]
fn split_complex_powers_of_two_f64_and_f32() {
    let lengths = [
        1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
    ];

    for &n in &lengths {
        check_split_matches_interleaved::<f64>(n, 1e-12);
        check_split_matches_interleaved::<f32>(n, 2e-5);
    }
}

#[test]
fn split_complex_smooth_composites_and_primes_f64_and_f32() {
    let lengths = [
        3usize, 5, 6, 7, 9, 10, 11, 12, 14, 15, 17, 21, 22, 30, 33, 35, 60, 105, 120, 127, 143,
        210, 257, 509, 1000, 4800, 12000,
    ];

    for &n in &lengths {
        check_split_matches_interleaved::<f64>(n, 1e-12);
        check_split_matches_interleaved::<f32>(n, 2e-5);
    }
}

#[test]
fn split_complex_error_validation() {
    let plan = FftPlan::<f64>::new(256).unwrap();
    let mut re = vec![0.0_f64; 256];
    let mut im = vec![0.0_f64; 256];
    let mut bad = vec![0.0_f64; 128];

    let mut mem = MemBuffer::new(plan.split_scratch_req());
    let stack = MemStack::new(&mut mem);

    assert_eq!(
        plan.process_split_with_stack(&mut bad, &mut im, Direction::Forward, stack),
        Err(FftError::LengthMismatch {
            expected: 256,
            actual: 128,
        })
    );

    assert_eq!(
        plan.process_split_with_stack(&mut re, &mut bad, Direction::Forward, stack),
        Err(FftError::LengthMismatch {
            expected: 256,
            actual: 128,
        })
    );

    assert_eq!(
        plan.inverse_normalized_split_with_stack(&mut bad, &mut im, stack),
        Err(FftError::LengthMismatch {
            expected: 256,
            actual: 128,
        })
    );

    let mut tiny_buf = [core::mem::MaybeUninit::uninit(); 16];
    let tiny_stack = MemStack::new(&mut tiny_buf);
    assert!(matches!(
        plan.forward_split_with_stack(&mut re, &mut im, tiny_stack),
        Err(FftError::ScratchTooSmall { .. })
    ));
}

#[test]
fn small_rfft_and_irfft_match_complex_dft_f64_and_f32() {
    for &n in &[16usize, 32, 64, 128, 256] {
        // ---- f64 ----
        let rplan64 = RfftPlan::<f64>::new(n).unwrap();
        let cplan64 = FftPlan::<f64>::new(n).unwrap();
        let input64 = signal_real::<f64>(n);

        let full_in64: Vec<Complex<f64>> = input64.iter().map(|&x| Complex::new(x, 0.0)).collect();
        let full_spec64 = cplan64.forward(&full_in64).unwrap();
        let got_spec64 = rplan64.forward(&input64).unwrap();

        assert_eq!(got_spec64.len(), n / 2 + 1);
        assert_eq!(
            got_spec64[0].im, 0.0,
            "DC imag must be exact zero (f64 n={n})"
        );
        assert_eq!(
            got_spec64[n / 2].im,
            0.0,
            "Nyquist imag must be exact zero (f64 n={n})"
        );

        let fwd_err64 = max_rel_diff_complex(&got_spec64, &full_spec64[..=n / 2]);
        assert!(fwd_err64 < 1e-13, "rfft f64 n={n} fwd_err={fwd_err64:.3e}");

        // Inject garbage into DC/Nyquist imag to confirm inverse ignores them
        let mut dirty_spec64 = got_spec64.clone();
        dirty_spec64[0].im = 1234.5;
        dirty_spec64[n / 2].im = -9876.5;

        let unnorm64 = rplan64.inverse(&dirty_spec64).unwrap();
        let norm64 = rplan64.inverse_normalized(&dirty_spec64).unwrap();

        for (i, (&orig, (&u, &v))) in input64
            .iter()
            .zip(unnorm64.iter().zip(norm64.iter()))
            .enumerate()
        {
            assert!(
                (u - orig * (n as f64)).abs() < 1e-11,
                "irfft unnorm f64 n={n} i={i}"
            );
            assert!((v - orig).abs() < 1e-13, "irfft norm f64 n={n} i={i}");
        }

        // ---- f32 ----
        let rplan32 = RfftPlan::<f32>::new(n).unwrap();
        let cplan32 = FftPlan::<f32>::new(n).unwrap();
        let input32 = signal_real::<f32>(n);

        let full_in32: Vec<Complex<f32>> = input32.iter().map(|&x| Complex::new(x, 0.0)).collect();
        let full_spec32 = cplan32.forward(&full_in32).unwrap();
        let got_spec32 = rplan32.forward(&input32).unwrap();

        assert_eq!(got_spec32.len(), n / 2 + 1);
        assert_eq!(
            got_spec32[0].im, 0.0,
            "DC imag must be exact zero (f32 n={n})"
        );
        assert_eq!(
            got_spec32[n / 2].im,
            0.0,
            "Nyquist imag must be exact zero (f32 n={n})"
        );

        let fwd_err32 = max_rel_diff_complex(&got_spec32, &full_spec32[..=n / 2]);
        assert!(fwd_err32 < 2e-6, "rfft f32 n={n} fwd_err={fwd_err32:.3e}");

        let mut dirty_spec32 = got_spec32.clone();
        dirty_spec32[0].im = 543.25;
        dirty_spec32[n / 2].im = -789.75;

        let unnorm32 = rplan32.inverse(&dirty_spec32).unwrap();
        let norm32 = rplan32.inverse_normalized(&dirty_spec32).unwrap();

        for (i, (&orig, (&u, &v))) in input32
            .iter()
            .zip(unnorm32.iter().zip(norm32.iter()))
            .enumerate()
        {
            assert!(
                (u - orig * (n as f32)).abs() < 2e-3,
                "irfft unnorm f32 n={n} i={i}: got={u} want={}",
                orig * (n as f32)
            );
            assert!(
                (v - orig).abs() < 2e-5,
                "irfft norm f32 n={n} i={i}: got={v} want={orig}"
            );
        }
    }
}

#[test]
fn tiled_transpose_and_large_2d_four_step_roundtrips() {
    // Public `transpose_tiled` bit-exactness across rectangular and square shapes
    for &(rows, cols) in &[(7usize, 13usize), (16, 16), (33, 65), (128, 128), (131, 97)] {
        let src64 = signal_complex::<f64>(rows * cols);
        let mut dst64 = vec![Complex::new(0.0_f64, 0.0); rows * cols];
        transpose_tiled(&src64, &mut dst64, rows, cols).unwrap();

        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(
                    (
                        src64[r * cols + c].re.to_bits(),
                        src64[r * cols + c].im.to_bits()
                    ),
                    (
                        dst64[c * rows + r].re.to_bits(),
                        dst64[c * rows + r].im.to_bits()
                    )
                );
            }
        }

        let src32 = signal_complex::<f32>(rows * cols);
        let mut dst32 = vec![Complex::new(0.0_f32, 0.0); rows * cols];
        transpose_tiled(&src32, &mut dst32, rows, cols).unwrap();

        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(
                    (
                        src32[r * cols + c].re.to_bits(),
                        src32[r * cols + c].im.to_bits()
                    ),
                    (
                        dst32[c * rows + r].re.to_bits(),
                        dst32[c * rows + r].im.to_bits()
                    )
                );
            }
        }
    }

    // 2D FFTs hitting the NEON tiled transpose path (rows >= 128)
    for &(rows, cols) in &[(128usize, 128usize), (128, 137), (135, 128)] {
        let plan64 = FftPlan2D::<f64>::new(rows, cols).unwrap();
        let orig64 = signal_complex::<f64>(rows * cols);
        let mut buf64 = orig64.clone();
        plan64.forward_in_place(&mut buf64).unwrap();
        plan64.inverse_normalized_in_place(&mut buf64).unwrap();
        assert!(max_abs_diff_complex(&buf64, &orig64) < 1e-11);

        let plan32 = FftPlan2D::<f32>::new(rows, cols).unwrap();
        let orig32 = signal_complex::<f32>(rows * cols);
        let mut buf32 = orig32.clone();
        plan32.forward_in_place(&mut buf32).unwrap();
        plan32.inverse_normalized_in_place(&mut buf32).unwrap();
        assert!(max_abs_diff_complex(&buf32, &orig32) < 2e-5);
    }

    // 2D RFFT hitting NEON tiled transpose (including uninit_to_uninit on inverse)
    for &(rows, cols) in &[(128usize, 128usize), (130, 128)] {
        let rplan64 = RfftPlan2D::<f64>::new(rows, cols).unwrap();
        let orig64 = signal_real::<f64>(rows * cols);
        let spec64 = rplan64.forward(&orig64).unwrap();
        let back64 = rplan64.inverse_normalized(&spec64).unwrap();
        for (&a, &b) in orig64.iter().zip(back64.iter()) {
            assert!((a - b).abs() < 1e-11);
        }

        let rplan32 = RfftPlan2D::<f32>::new(rows, cols).unwrap();
        let orig32 = signal_real::<f32>(rows * cols);
        let spec32 = rplan32.forward(&orig32).unwrap();
        let back32 = rplan32.inverse_normalized(&spec32).unwrap();
        for (&a, &b) in orig32.iter().zip(back32.iter()) {
            assert!((a - b).abs() < 2e-5);
        }
    }
}
