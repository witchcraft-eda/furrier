//! Integration tests for 1D, 2D, 3D, and ND FFT, RFFT, DCT, DST, and CZT transforms.

use broomstick_core::Magnitude;
use broomstick_views::{MatrixView, MatrixViewMut};
#[cfg(feature = "std")]
use furrier_core::Planner;
use furrier_core::{
    Complex, Complex32, Complex64, DctNorm, DctPlan, DctPlan2D, DctPlanNd, DctType, Direction,
    DstPlan, DstPlan2D, DstPlanNd, DstType, FftError, FftPlan, FftPlan2D, Float, MemBuffer,
    MemStack, Normalization, RfftPlan, RfftPlan2D, StackReq, dct, dst, fft, fftfreq, fftfreq_hz,
    fftshift, fftshift_2d, fftshift_2d_view, fftshift_3d, ifft, ifft_normalized, ifftshift,
    ifftshift_2d, ifftshift_2d_view, ifftshift_3d, irfft, irfft_normalized, rfft, rfftfreq,
    rfftfreq_hz, transpose_tiled,
};

/// Exact O(N^2) reference DFT in f64 for oracle verification.
fn dft_reference(input: &[Complex64], inverse: bool) -> Vec<Complex64> {
    let n = input.len();
    let sign = if inverse { 1.0 } else { -1.0 };

    (0..n)
        .map(|k| {
            let mut sum = Complex64::new(0.0, 0.0);
            for (m, &x) in input.iter().enumerate() {
                let angle_pi = 2.0 * ((k * m) as f64) / (n as f64);
                let (s, c) = angle_pi.sin_cos_pi();
                let w = Complex64::new(c, sign * s);
                sum += x * w;
            }

            sum
        })
        .collect()
}

fn deterministic_complex<F: Float>(n: usize) -> Vec<Complex<F>> {
    (0..n)
        .map(|i| {
            let t = (i as f64) + 1.0;
            let re = (t * 0.731).sin() + 0.35 * (t * 1.414).cos();
            let im = (t * 0.519).cos() - 0.25 * (t * 0.917).sin();
            Complex::new(F::from_f64(re), F::from_f64(im))
        })
        .collect()
}

fn max_rel_err_c64(a: &[Complex64], b: &[Complex64]) -> f64 {
    let norm_b = b
        .iter()
        .map(|z| z.re * z.re + z.im * z.im)
        .sum::<f64>()
        .sqrt()
        .max(1.0);

    let err = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let dr = x.re - y.re;
            let di = x.im - y.im;
            dr * dr + di * di
        })
        .sum::<f64>()
        .sqrt();

    err / norm_b
}

#[test]
fn fft_1d_matches_exact_dft_across_smooth_and_prime_sizes() {
    let sizes = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28,
        29, 30, 32, 33, 34, 35, 37, 39, 45, 48, 49, 55, 56, 60, 64, 65, 70, 75, 77, 97, 98, 100,
        112, 120, 121, 127, 128, 143, 156, 180, 196, 250, 256, 257, 343, 360, 512,
    ];

    for &n in &sizes {
        let plan64 = FftPlan::<f64>::new(n).unwrap();
        let orig64 = deterministic_complex::<f64>(n);
        let ref_fwd = dft_reference(&orig64, false);
        let ref_inv = dft_reference(&orig64, true);

        let mut fwd = orig64.clone();
        plan64.forward_in_place(&mut fwd).unwrap();
        let err_fwd = max_rel_err_c64(&fwd, &ref_fwd);
        assert!(err_fwd < 1e-12, "f64 fwd n={n}: rel_err={err_fwd:e}");

        // Parseval: sum |X|^2 == N * sum |x|^2
        let energy_t: f64 = orig64.iter().map(|z| z.re * z.re + z.im * z.im).sum();
        let energy_f: f64 = fwd.iter().map(|z| z.re * z.re + z.im * z.im).sum();
        assert!(
            ((energy_f / (n as f64)) - energy_t).abs() <= 1e-10 * energy_t.max(1.0),
            "Parseval failed for n={n}"
        );

        // Round-trip via inverse_normalized
        plan64.inverse_normalized_in_place(&mut fwd).unwrap();
        let err_rt = max_rel_err_c64(&fwd, &orig64);
        assert!(err_rt < 1e-12, "f64 roundtrip n={n}: rel_err={err_rt:e}");

        // Unnormalized inverse directly vs oracle
        let mut inv = orig64.clone();
        plan64.inverse_in_place(&mut inv).unwrap();
        let err_inv = max_rel_err_c64(&inv, &ref_inv);
        assert!(err_inv < 1e-12, "f64 inv n={n}: rel_err={err_inv:e}");

        // f32 parity against f64 oracle
        let plan32 = FftPlan::<f32>::new(n).unwrap();
        let orig32: Vec<Complex32> = orig64
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();

        let mut fwd32 = orig32.clone();
        plan32.forward_in_place(&mut fwd32).unwrap();

        let fwd32_as64: Vec<Complex64> = fwd32
            .iter()
            .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
            .collect();
        let err32 = max_rel_err_c64(&fwd32_as64, &ref_fwd);
        assert!(err32 < 2e-5, "f32 fwd n={n}: rel_err={err32:e}");
    }
}

#[test]
fn rfft_1d_matches_complex_fft_for_even_and_odd_sizes() {
    let sizes = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 16, 17, 24, 25, 31, 32, 60, 63, 64, 97, 100,
        128, 255, 256,
    ];

    for &n in &sizes {
        let rplan = RfftPlan::<f64>::new(n).unwrap();
        let cplan = FftPlan::<f64>::new(n).unwrap();
        let real: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.618).sin() - 0.4 * ((i as f64) * 1.13).cos())
            .collect();

        let mut full: Vec<Complex64> = real.iter().map(|&x| Complex64::new(x, 0.0)).collect();
        cplan.forward_in_place(&mut full).unwrap();

        let spec = rplan.forward(&real).unwrap();
        assert_eq!(spec.len(), n / 2 + 1);
        let err_fwd = max_rel_err_c64(&spec, &full[..spec.len()]);
        assert!(err_fwd < 1e-12, "rfft fwd n={n}: rel_err={err_fwd:e}");

        // Unnormalized inverse equals N * real
        let unnorm = rplan.inverse(&spec).unwrap();
        for (i, (&got, &want)) in unnorm.iter().zip(real.iter()).enumerate() {
            let diff = (got - (n as f64) * want).abs();
            assert!(
                diff < 1e-10 * (n as f64),
                "rfft unnorm n={n} i={i}: {diff:e}"
            );
        }

        // Normalized round-trip
        let round = rplan.inverse_normalized(&spec).unwrap();
        for (i, (&got, &want)) in round.iter().zip(real.iter()).enumerate() {
            let diff = (got - want).abs();
            assert!(diff < 1e-12, "rfft roundtrip n={n} i={i}: {diff:e}");
        }
    }
}

#[test]
fn fft_2d_and_rfft_2d_match_separable_1d_and_strided_views() {
    let shapes = [
        (1, 8),
        (8, 1),
        (4, 6),
        (7, 11),
        (16, 12),
        (15, 16),
        (32, 24),
    ];

    for &(rows, cols) in &shapes {
        let plan2d = FftPlan2D::<f64>::new(rows, cols).unwrap();
        let row_plan = FftPlan::<f64>::new(cols).unwrap();
        let col_plan = FftPlan::<f64>::new(rows).unwrap();
        let orig = deterministic_complex::<f64>(rows * cols);

        // Reference via explicit 1D rows then 1D columns
        let mut expected = orig.clone();
        for row in expected.chunks_exact_mut(cols) {
            row_plan.forward_in_place(row).unwrap();
        }

        let mut col_tmp = vec![Complex64::new(0.0, 0.0); rows];
        for c in 0..cols {
            for r in 0..rows {
                col_tmp[r] = expected[r * cols + c];
            }
            col_plan.forward_in_place(&mut col_tmp).unwrap();
            for r in 0..rows {
                expected[r * cols + c] = col_tmp[r];
            }
        }

        let mut actual = orig.clone();
        plan2d.forward_in_place(&mut actual).unwrap();
        let err = max_rel_err_c64(&actual, &expected);
        assert!(err < 1e-12, "2D fwd ({rows}x{cols}): err={err:e}");

        plan2d.inverse_normalized_in_place(&mut actual).unwrap();
        let err_rt = max_rel_err_c64(&actual, &orig);
        assert!(err_rt < 1e-12, "2D rt ({rows}x{cols}): err={err_rt:e}");

        // Strided column-major MatrixViewMut path
        let mut col_major = vec![Complex64::new(0.0, 0.0); rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                col_major[c * rows + r] = orig[r * cols + c];
            }
        }

        let mut mem = MemBuffer::new(plan2d.view_scratch_req());
        let view = MatrixViewMut::from_col_major(&mut col_major, rows, cols).unwrap();
        plan2d
            .process_view_with_stack(view, Direction::Forward, MemStack::new(&mut mem))
            .unwrap();

        for r in 0..rows {
            for c in 0..cols {
                let diff = (col_major[c * rows + r] - expected[r * cols + c]).abs();
                assert!(
                    diff < 1e-11,
                    "2D col-major view ({rows}x{cols}) at ({r},{c})"
                );
            }
        }

        // 2D RFFT vs 2D complex FFT on real input
        let real: Vec<f64> = orig.iter().map(|z| z.re).collect();
        let mut full_real: Vec<Complex64> = real.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        plan2d.forward_in_place(&mut full_real).unwrap();

        let rplan2d = RfftPlan2D::<f64>::new(rows, cols).unwrap();
        let rspec = rplan2d.forward(&real).unwrap();
        let sc = cols / 2 + 1;

        for r in 0..rows {
            for c in 0..sc {
                let diff = (rspec[r * sc + c] - full_real[r * cols + c]).abs();
                assert!(diff < 1e-11, "2D rfft ({rows}x{cols}) at ({r},{c})");
            }
        }

        let recovered = rplan2d.inverse_normalized(&rspec).unwrap();
        for (i, (&got, &want)) in recovered.iter().zip(real.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-12,
                "2D irfft ({rows}x{cols}) at {i}"
            );
        }

        // Allocating FftPlan2D::{forward, inverse, inverse_normalized} and RfftPlan2D views
        assert_eq!(rplan2d.len(), rows * cols);
        assert!(!rplan2d.is_empty());

        let fwd2d_alloc = plan2d.forward(&orig).unwrap();
        assert!(max_rel_err_c64(&fwd2d_alloc, &expected) < 1e-12);

        let rt2d_alloc = plan2d.inverse_normalized(&fwd2d_alloc).unwrap();
        assert!(max_rel_err_c64(&rt2d_alloc, &orig) < 1e-12);

        let inv2d_unnorm = plan2d.inverse(&fwd2d_alloc).unwrap();
        let scale = (rows * cols) as f64;
        for (g, w) in inv2d_unnorm.iter().zip(orig.iter()) {
            assert!((g.re / scale - w.re).abs() < 1e-11 && (g.im / scale - w.im).abs() < 1e-11);
        }

        let unnorm_r = rplan2d.inverse(&rspec).unwrap();
        for (g, w) in unnorm_r.iter().zip(real.iter()) {
            assert!((g / scale - w).abs() < 1e-11);
        }

        // RfftPlan2D strided column-major views
        let mut real_col = vec![0.0_f64; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                real_col[c * rows + r] = real[r * cols + c];
            }
        }

        let mut spec_col = vec![Complex64::new(0.0, 0.0); rows * sc];
        let mut rmem = MemBuffer::new(
            rplan2d
                .forward_view_scratch_req()
                .or(rplan2d.inverse_view_scratch_req()),
        );
        let in_view = MatrixView::from_col_major(&real_col, rows, cols).unwrap();
        let out_view = MatrixViewMut::from_col_major(&mut spec_col, rows, sc).unwrap();
        rplan2d
            .forward_view_with_stack(in_view, out_view, MemStack::new(&mut rmem))
            .unwrap();

        for r in 0..rows {
            for c in 0..sc {
                assert!((spec_col[c * rows + r] - rspec[r * sc + c]).abs() < 1e-11);
            }
        }

        let mut real_col_out = vec![0.0_f64; rows * cols];
        let spec_in_view = MatrixView::from_col_major(&spec_col, rows, sc).unwrap();
        let real_out_view = MatrixViewMut::from_col_major(&mut real_col_out, rows, cols).unwrap();
        rplan2d
            .inverse_view_with_stack(
                spec_in_view,
                real_out_view,
                Normalization::Normalized,
                MemStack::new(&mut rmem),
            )
            .unwrap();

        for (g, w) in real_col_out.iter().zip(real_col.iter()) {
            assert!((g - w).abs() < 1e-12);
        }
    }
}

#[test]
fn errors_batch_and_shifts_behave_as_documented() {
    use furrier_core::{FftWorkspace, next_fast_len};

    assert_eq!(FftPlan::<f64>::new(0).unwrap_err(), FftError::ZeroLength);
    assert_eq!(RfftPlan::<f64>::new(0).unwrap_err(), FftError::ZeroLength);
    assert_eq!(
        FftPlan2D::<f64>::new(0, 4).unwrap_err(),
        FftError::ZeroLength
    );

    let plan = FftPlan::<f64>::new(16).unwrap();
    let mut small = MemBuffer::new(StackReq::EMPTY);
    let mut buf16 = vec![Complex64::new(1.0, 0.0); 16];

    // Fixed small-N codelets execute strictly in-place with zero scratch.
    plan.forward_with_stack(&mut buf16, MemStack::new(&mut small))
        .unwrap();

    let plan128 = FftPlan::<f64>::new(128).unwrap();
    let mut buf128 = vec![Complex64::new(1.0, 0.0); 128];
    plan128
        .forward_with_stack(&mut buf128, MemStack::new(&mut small))
        .unwrap();

    let plan256 = FftPlan::<f64>::new(256).unwrap();
    let mut buf256 = vec![Complex64::new(1.0, 0.0); 256];
    assert!(matches!(
        plan256.forward_with_stack(&mut buf256, MemStack::new(&mut small)),
        Err(FftError::ScratchTooSmall { .. })
    ));

    let mut batch = deterministic_complex::<f64>(48);
    let expected = batch.clone();
    let mut mem = MemBuffer::new(plan.scratch_req());

    plan.process_batch_with_stack(&mut batch, Direction::Forward, MemStack::new(&mut mem))
        .unwrap();
    plan.process_batch_with_stack(&mut batch, Direction::Inverse, MemStack::new(&mut mem))
        .unwrap();

    for (g, w) in batch.iter().zip(expected.iter()) {
        assert!(((g.re / 16.0) - w.re).abs() < 1e-12);
        assert!(((g.im / 16.0) - w.im).abs() < 1e-12);
    }

    // next_fast_len (7-smooth), fftfreq, rfftfreq, fftfreq_hz, rfftfreq_hz, and Planner
    assert_eq!(next_fast_len(0), 1);
    assert_eq!(next_fast_len(1), 1);
    assert_eq!(next_fast_len(7), 7);
    assert_eq!(next_fast_len(11), 12);
    assert_eq!(next_fast_len(49), 49);
    assert_eq!(next_fast_len(1021), 1024);
    assert_eq!(next_fast_len(1041), 1050); // 2 * 3 * 5^2 * 7

    for target in 1..=2000 {
        let fast = next_fast_len(target);
        assert!(fast >= target);
        let mut r = fast;
        for f in [2usize, 3, 5, 7] {
            while r.is_multiple_of(f) {
                r /= f;
            }
        }
        assert_eq!(r, 1, "next_fast_len({target}) = {fast} is not 7-smooth");
    }

    assert_eq!(fftfreq::<f64>(4, 0.25).unwrap(), vec![0.0, 1.0, -2.0, -1.0]);
    assert_eq!(
        fftfreq::<f64>(5, 0.2).unwrap(),
        vec![0.0, 1.0, 2.0, -2.0, -1.0]
    );
    assert_eq!(rfftfreq::<f64>(4, 0.25).unwrap(), vec![0.0, 1.0, 2.0]);
    assert_eq!(rfftfreq::<f64>(5, 0.2).unwrap(), vec![0.0, 1.0, 2.0]);
    assert_eq!(
        fftfreq_hz::<f64>(4, 4.0).unwrap(),
        vec![0.0, 1.0, -2.0, -1.0]
    );
    assert_eq!(rfftfreq_hz::<f64>(4, 4.0).unwrap(), vec![0.0, 1.0, 2.0]);

    assert!(matches!(
        fftfreq::<f64>(4, 0.0),
        Err(FftError::InvalidParameter { .. })
    ));
    assert!(matches!(
        rfftfreq_hz::<f64>(4, -10.0),
        Err(FftError::InvalidParameter { .. })
    ));
    assert!(matches!(
        fftfreq::<f64>(4, f64::NAN),
        Err(FftError::InvalidParameter { .. })
    ));

    // LRU eviction: cap = 2 keeps 64 (MRU) and 256, evicts 128 (LRU)
    #[cfg(feature = "std")]
    {
        let planner = Planner::<f64>::with_max_entries(2);
        let p1 = planner.plan_fft_1d(64).unwrap();
        let p2 = planner.plan_fft_1d(64).unwrap();
        assert!(std::sync::Arc::ptr_eq(&p1, &p2));
        assert_eq!(planner.cached_fft_1d(), 1);

        let p128 = planner.plan_fft_1d(128).unwrap();
        let _ = planner.plan_fft_1d(64).unwrap(); // touch 64 so 128 is LRU
        let _ = planner.plan_fft_1d(256).unwrap(); // evicts 128, retains 64 and 256
        assert_eq!(planner.cached_fft_1d(), 2);

        let p64_again = planner.plan_fft_1d(64).unwrap();
        assert!(std::sync::Arc::ptr_eq(&p1, &p64_again));
        let p128_new = planner.plan_fft_1d(128).unwrap();
        assert!(!std::sync::Arc::ptr_eq(&p128, &p128_new));

        let p2d = planner.plan_fft_2d(8, 16).unwrap();
        assert_eq!(p2d.shape(), (8, 16));

        // Byte-budgeted Planner eviction & oversized-plan bypass
        let tiny_budget = Planner::<f64>::with_limits(64, 4096);
        let small_p = tiny_budget.plan_fft_1d(64).unwrap();
        let before_bytes = tiny_budget.estimated_cached_bytes();
        assert!(before_bytes > 0 && before_bytes <= 4096);

        // An oversized plan (N=16384 uses 4-step twiddles > 256 KiB) must not evict hot small plans
        let _big_p = tiny_budget.plan_fft_1d(16384).unwrap();
        assert!(std::sync::Arc::ptr_eq(
            &small_p,
            &tiny_budget.plan_fft_1d(64).unwrap()
        ));
        assert!(tiny_budget.estimated_cached_bytes() <= 4096);
    }

    // FftWorkspace reuse across varying sizes (including cache-blocked 4-step N = 16384)
    let mut ws = FftWorkspace::new();
    for &n in &[16usize, 256, 16384] {
        let fp = FftPlan::<f64>::new(n).unwrap();
        let orig = deterministic_complex::<f64>(n);
        let mut buf = orig.clone();
        fp.forward_with(&mut buf, &mut ws).unwrap();
        fp.inverse_normalized_with(&mut buf, &mut ws).unwrap();
        assert!(
            max_rel_err_c64(&buf, &orig) < 1e-12,
            "FftWorkspace round-trip n={n}"
        );
    }

    let cap_after_big = ws.capacity_bytes();
    assert!(
        cap_after_big
            >= FftPlan::<f64>::new(16384)
                .unwrap()
                .scratch_req()
                .size_bytes()
    );

    let mut buf256 = deterministic_complex::<f64>(256);
    FftPlan::<f64>::new(256)
        .unwrap()
        .forward_with(&mut buf256, &mut ws)
        .unwrap();
    assert_eq!(ws.capacity_bytes(), cap_after_big);

    ws.clear();
    assert_eq!(ws.capacity_bytes(), 0);

    // Unified Planner shares 1D subplans across 1D/2D/3D/RFFT/DCT/DST
    #[cfg(feature = "std")]
    {
        let unified = Planner::<f64>::new();
        let up1 = unified.plan_fft_1d(16).unwrap();
        let up2 = unified.plan_fft_2d(16, 8).unwrap();
        assert_eq!(up2.shape(), (16, 8));
        assert!(std::sync::Arc::ptr_eq(
            &up1,
            &unified.plan_fft_1d(16).unwrap()
        ));

        let _ = unified.plan_fft_3d(4, 8, 16).unwrap();
        let _ = unified.plan_rfft_1d(16).unwrap();
        let _ = unified.plan_rfft_2d(4, 16).unwrap();
        let _ = unified.plan_rfft_3d(2, 4, 16).unwrap();
        let _ = unified
            .plan_dct_1d(8, DctType::Type2, DctNorm::Ortho)
            .unwrap();
        let _ = unified
            .plan_dct_2d(4, 8, DctType::Type2, DctNorm::Ortho)
            .unwrap();
        let _ = unified
            .plan_dst_1d(8, DstType::Type2, DctNorm::Ortho)
            .unwrap();
        let _ = unified
            .plan_dst_2d(4, 8, DstType::Type2, DctNorm::Ortho)
            .unwrap();
    }

    // One-shot helpers
    let sample_c = deterministic_complex::<f64>(14);
    let sample_r: Vec<f64> = sample_c.iter().map(|z| z.re).collect();

    let f_out = fft(&sample_c).unwrap();
    let rt_c = ifft_normalized(&f_out).unwrap();
    assert!(max_rel_err_c64(&rt_c, &sample_c) < 1e-12);
    let inv_un = ifft(&f_out).unwrap();
    assert!((inv_un[0].re / 14.0 - sample_c[0].re).abs() < 1e-12);

    let rf_out = rfft(&sample_r).unwrap();
    let rt_r = irfft_normalized(&rf_out, sample_r.len()).unwrap();
    for (a, b) in rt_r.iter().zip(sample_r.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
    let irf_un = irfft(&rf_out, sample_r.len()).unwrap();
    assert!((irf_un[0] / 14.0 - sample_r[0]).abs() < 1e-12);

    let c_out = dct(&sample_r, DctType::Type2, DctNorm::Ortho).unwrap();
    let c_back = dct(&c_out, DctType::Type3, DctNorm::Ortho).unwrap();
    for (a, b) in c_back.iter().zip(sample_r.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    let s_out = dst(&sample_r, DstType::Type2, DctNorm::Ortho).unwrap();
    let s_back = dst(&s_out, DstType::Type3, DctNorm::Ortho).unwrap();
    for (a, b) in s_back.iter().zip(sample_r.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    // transpose_tiled validation
    let mut t_dst = [0usize; 3];
    assert!(matches!(
        transpose_tiled(&[1, 2, 3, 4], &mut t_dst, 2, 2),
        Err(FftError::LengthMismatch { .. })
    ));

    #[cfg(feature = "std")]
    {
        let unified = Planner::<f64>::new();
        let rp1 = unified.plan_rfft_1d(128).unwrap();
        let rp2 = unified.plan_rfft_1d(128).unwrap();
        assert!(std::sync::Arc::ptr_eq(&rp1, &rp2));
    }

    let p64 = FftPlan::<f64>::new(64).unwrap();
    let x = deterministic_complex::<f64>(64);
    let fwd = p64.forward(&x).unwrap();
    let back = p64.inverse_normalized(&fwd).unwrap();
    for (a, b) in x.iter().zip(back.iter()) {
        assert!((a.re - b.re).abs() < 1e-12 && (a.im - b.im).abs() < 1e-12);
    }

    // Out-of-place forward & inverse across codelets, Stockham (incl. radix-7), MixedFactor, Rader, and Bluestein
    for &n in &[
        1usize, 7, 8, 14, 16, 17, 22, 49, 77, 120, 128, 143, 256, 257, 343, 512, 521, 1000, 1001,
        1024,
    ] {
        let plan = FftPlan::<f64>::new(n).unwrap();
        let input = deterministic_complex::<f64>(n);
        let mut expected_fwd = input.clone();
        plan.forward_in_place(&mut expected_fwd).unwrap();
        let mut expected_inv = input.clone();
        plan.inverse_in_place(&mut expected_inv).unwrap();

        let mut out_fwd = vec![Complex64::new(0.0, 0.0); n];
        let mut out_inv = vec![Complex64::new(0.0, 0.0); n];
        let mut out_inv_norm = vec![Complex64::new(0.0, 0.0); n];
        let mut mem = MemBuffer::new(plan.scratch_req());

        plan.forward_out_of_place(&input, &mut out_fwd, MemStack::new(&mut mem))
            .unwrap();
        plan.inverse_out_of_place(&input, &mut out_inv, MemStack::new(&mut mem))
            .unwrap();
        plan.inverse_normalized_out_of_place(&out_fwd, &mut out_inv_norm, MemStack::new(&mut mem))
            .unwrap();

        assert_eq!(
            max_rel_err_c64(&out_fwd, &expected_fwd),
            0.0,
            "oop fwd n={n}"
        );
        assert_eq!(
            max_rel_err_c64(&out_inv, &expected_inv),
            0.0,
            "oop inv n={n}"
        );
        assert!(
            max_rel_err_c64(&out_inv_norm, &input) < 1e-12,
            "oop inv_norm n={n}"
        );
    }

    // 1D, 2D, 2D-view, and 3D fftshift / ifftshift round-trip for even and odd sizes
    for n in [1, 2, 5, 6, 7, 8] {
        let orig: Vec<usize> = (0..n).collect();
        let mut s = orig.clone();
        fftshift(&mut s);

        if n == 5 {
            assert_eq!(s, vec![3, 4, 0, 1, 2]);
        } else if n == 6 {
            assert_eq!(s, vec![3, 4, 5, 0, 1, 2]);
        }

        ifftshift(&mut s);
        assert_eq!(s, orig);
    }

    let mut grid: Vec<usize> = (0..15).collect();
    let orig_grid = grid.clone();
    fftshift_2d(&mut grid, 3, 5).unwrap();

    let mut col_grid = vec![0usize; 15];
    for r in 0..3 {
        for c in 0..5 {
            col_grid[c * 3 + r] = orig_grid[r * 5 + c];
        }
    }

    let view = MatrixViewMut::from_col_major(&mut col_grid, 3, 5).unwrap();
    fftshift_2d_view(view);
    for r in 0..3 {
        for c in 0..5 {
            assert_eq!(col_grid[c * 3 + r], grid[r * 5 + c]);
        }
    }

    let view = MatrixViewMut::from_col_major(&mut col_grid, 3, 5).unwrap();
    ifftshift_2d_view(view);
    for r in 0..3 {
        for c in 0..5 {
            assert_eq!(col_grid[c * 3 + r], orig_grid[r * 5 + c]);
        }
    }

    ifftshift_2d(&mut grid, 3, 5).unwrap();
    assert_eq!(grid, orig_grid);

    let mut vol: Vec<usize> = (0..(3 * 4 * 5)).collect();
    let orig_vol = vol.clone();
    fftshift_3d(&mut vol, 3, 4, 5).unwrap();
    assert_ne!(vol, orig_vol);
    ifftshift_3d(&mut vol, 3, 4, 5).unwrap();
    assert_eq!(vol, orig_vol);
}

#[test]
fn strided_batch_and_3d_fft_and_rfft_match_separable_oracles() {
    use furrier_core::{FftPlan3D, RfftPlan3D};

    // 1. Interleaved strided 1D batch (4 channels of length 17, elem_stride = 4, batch_stride = 1)
    let len = 17usize;
    let channels = 4usize;
    let plan = FftPlan::<f64>::new(len).unwrap();
    let mut interleaved = deterministic_complex::<f64>(len * channels);
    let mut expected_channels = Vec::with_capacity(channels);
    for ch in 0..channels {
        let mut line: Vec<Complex64> = (0..len).map(|k| interleaved[ch + k * channels]).collect();
        plan.forward_in_place(&mut line).unwrap();
        expected_channels.push(line);
    }

    let mut mem = MemBuffer::new(plan.strided_scratch_req());
    plan.process_strided_with_stack(
        &mut interleaved,
        channels,
        channels,
        1,
        Direction::Forward,
        MemStack::new(&mut mem),
    )
    .unwrap();

    for (ch, expected) in expected_channels.iter().enumerate() {
        for (k, &want) in expected.iter().enumerate() {
            let got = interleaved[ch + k * channels];
            assert!((got - want).abs() < 1e-12, "strided ch={ch} k={k}");
        }
    }

    // Padded contiguous strided batch (elem_stride = 1, batch_stride = 20)
    let mut padded = vec![Complex64::new(0.0, 0.0); 3 * 20];
    let src = deterministic_complex::<f64>(len);
    for b in 0..3 {
        padded[b * 20..b * 20 + len].copy_from_slice(&src);
    }

    let exp_single = plan.forward(&src).unwrap();
    plan.process_strided_with_stack(
        &mut padded,
        1,
        3,
        20,
        Direction::Forward,
        MemStack::new(&mut mem),
    )
    .unwrap();

    for b in 0..3 {
        assert!(max_rel_err_c64(&padded[b * 20..b * 20 + len], &exp_single) < 1e-12);
    }

    // 2. 3D Complex & Real FFT across trivial axes, odd/prime dims, and smooth dims
    for &(d0, d1, d2) in &[
        (1, 4, 5),
        (4, 1, 5),
        (4, 5, 1),
        (3, 5, 7),
        (4, 8, 6),
        (6, 9, 10),
    ] {
        let p3d = FftPlan3D::<f64>::new(d0, d1, d2).unwrap();
        assert_eq!(p3d.shape(), (d0, d1, d2));
        let total = d0 * d1 * d2;
        let orig = deterministic_complex::<f64>(total);

        // Separable reference: 1D along axis 2 -> axis 1 -> axis 0
        let mut expected = orig.clone();
        let p2 = FftPlan::<f64>::new(d2).unwrap();
        let p1 = FftPlan::<f64>::new(d1).unwrap();
        let p0 = FftPlan::<f64>::new(d0).unwrap();

        for slice in expected.chunks_exact_mut(d2) {
            p2.forward_in_place(slice).unwrap();
        }

        let mut tmp1 = vec![Complex64::new(0.0, 0.0); d1];
        for i in 0..d0 {
            for k in 0..d2 {
                for j in 0..d1 {
                    tmp1[j] = expected[(i * d1 + j) * d2 + k];
                }
                p1.forward_in_place(&mut tmp1).unwrap();
                for j in 0..d1 {
                    expected[(i * d1 + j) * d2 + k] = tmp1[j];
                }
            }
        }

        let mut tmp0 = vec![Complex64::new(0.0, 0.0); d0];
        for j in 0..d1 {
            for k in 0..d2 {
                for i in 0..d0 {
                    tmp0[i] = expected[(i * d1 + j) * d2 + k];
                }
                p0.forward_in_place(&mut tmp0).unwrap();
                for i in 0..d0 {
                    expected[(i * d1 + j) * d2 + k] = tmp0[i];
                }
            }
        }

        let got = p3d.forward(&orig).unwrap();
        let err = max_rel_err_c64(&got, &expected);
        assert!(err < 1e-12, "3D fwd ({d0},{d1},{d2}): err={err:e}");

        let back = p3d.inverse_normalized(&got).unwrap();
        let err_rt = max_rel_err_c64(&back, &orig);
        assert!(err_rt < 1e-12, "3D rt ({d0},{d1},{d2}): err={err_rt:e}");

        // 3D RFFT vs 3D complex FFT on real input
        let real: Vec<f64> = orig.iter().map(|z| z.re).collect();
        let full_real_in: Vec<Complex64> = real.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        let full_spec = p3d.forward(&full_real_in).unwrap();

        let rp3d = RfftPlan3D::<f64>::new(d0, d1, d2).unwrap();
        let rspec = rp3d.forward(&real).unwrap();
        let sc = d2 / 2 + 1;

        for i in 0..d0 {
            for j in 0..d1 {
                for k in 0..sc {
                    let a = rspec[(i * d1 + j) * sc + k];
                    let b = full_spec[(i * d1 + j) * d2 + k];
                    assert!(
                        (a - b).abs() < 1e-11,
                        "3D rfft ({d0},{d1},{d2}) at ({i},{j},{k})"
                    );
                }
            }
        }

        let recovered = rp3d.inverse_normalized(&rspec).unwrap();
        for (idx, (&g, &w)) in recovered.iter().zip(real.iter()).enumerate() {
            assert!((g - w).abs() < 1e-12, "3D irfft ({d0},{d1},{d2}) at {idx}");
        }
    }

    assert_eq!(
        FftPlan3D::<f64>::new(0, 2, 2).unwrap_err(),
        FftError::ZeroLength
    );
    assert_eq!(
        RfftPlan3D::<f64>::new(2, 0, 2).unwrap_err(),
        FftError::ZeroLength
    );
}

#[test]
fn dct_and_dst_types_1_to_4_match_exact_oracles_and_orthogonality() {
    use std::f64::consts::PI;

    assert_eq!(
        DctPlan::<f64>::new(1, DctType::Type1, DctNorm::Unnormalized).unwrap_err(),
        FftError::LengthTooSmall { min: 2, actual: 1 }
    );
    assert_eq!(
        DctPlan::<f64>::new(0, DctType::Type2, DctNorm::Unnormalized).unwrap_err(),
        FftError::ZeroLength
    );
    assert_eq!(
        DstPlan::<f64>::new(0, DstType::Type1, DctNorm::Unnormalized).unwrap_err(),
        FftError::ZeroLength
    );

    let naive_dct = |x: &[f64], ty: DctType, ortho: bool| -> Vec<f64> {
        let n = x.len();
        let nf = n as f64;
        let mut y = vec![0.0; n];

        match ty {
            DctType::Type1 => {
                let m = (n - 1) as f64;
                let s2 = std::f64::consts::SQRT_2;
                let x0 = if ortho { x[0] * s2 } else { x[0] };
                let xn = if ortho { x[n - 1] * s2 } else { x[n - 1] };

                for (k, out) in y.iter_mut().enumerate() {
                    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                    let mut acc = x0 + sign * xn;
                    for (i, &xi) in x.iter().enumerate().take(n - 1).skip(1) {
                        acc += 2.0 * xi * (PI * (k as f64) * (i as f64) / m).cos();
                    }

                    if ortho {
                        let scale = if k == 0 || k == n - 1 {
                            1.0 / (4.0 * m).sqrt()
                        } else {
                            1.0 / (2.0 * m).sqrt()
                        };
                        *out = acc * scale;
                    } else {
                        *out = acc;
                    }
                }
            }

            DctType::Type2 => {
                for (k, out) in y.iter_mut().enumerate() {
                    let mut acc = 0.0;
                    for (i, &xi) in x.iter().enumerate() {
                        acc += 2.0
                            * xi
                            * (PI * (k as f64) * (2.0 * (i as f64) + 1.0) / (2.0 * nf)).cos();
                    }

                    if ortho {
                        *out = acc
                            / if k == 0 {
                                (4.0 * nf).sqrt()
                            } else {
                                (2.0 * nf).sqrt()
                            };
                    } else {
                        *out = acc;
                    }
                }
            }

            DctType::Type3 => {
                let x0 = if ortho {
                    x[0] * std::f64::consts::SQRT_2
                } else {
                    x[0]
                };

                for (k, out) in y.iter_mut().enumerate() {
                    let mut acc = x0;
                    for (i, &xi) in x.iter().enumerate().skip(1) {
                        acc += 2.0
                            * xi
                            * (PI * (i as f64) * (2.0 * (k as f64) + 1.0) / (2.0 * nf)).cos();
                    }
                    *out = if ortho { acc / (2.0 * nf).sqrt() } else { acc };
                }
            }

            DctType::Type4 => {
                for (k, out) in y.iter_mut().enumerate() {
                    let mut acc = 0.0;
                    for (i, &xi) in x.iter().enumerate() {
                        acc += 2.0
                            * xi
                            * (PI * (2.0 * (k as f64) + 1.0) * (2.0 * (i as f64) + 1.0)
                                / (4.0 * nf))
                                .cos();
                    }
                    *out = if ortho { acc / (2.0 * nf).sqrt() } else { acc };
                }
            }
        }

        y
    };

    let naive_dst = |x: &[f64], ty: DstType, ortho: bool| -> Vec<f64> {
        let n = x.len();
        let nf = n as f64;
        let mut y = vec![0.0; n];

        match ty {
            DstType::Type1 => {
                for (k, out) in y.iter_mut().enumerate() {
                    let mut acc = 0.0;
                    for (i, &xi) in x.iter().enumerate() {
                        acc += 2.0
                            * xi
                            * (PI * ((k + 1) as f64) * ((i + 1) as f64) / (nf + 1.0)).sin();
                    }
                    *out = if ortho {
                        acc / (2.0 * (nf + 1.0)).sqrt()
                    } else {
                        acc
                    };
                }
            }

            DstType::Type2 => {
                for (k, out) in y.iter_mut().enumerate() {
                    let mut acc = 0.0;
                    for (i, &xi) in x.iter().enumerate() {
                        acc += 2.0
                            * xi
                            * (PI * ((k + 1) as f64) * (2.0 * (i as f64) + 1.0) / (2.0 * nf)).sin();
                    }

                    if ortho {
                        *out = acc
                            / if k + 1 == n {
                                (4.0 * nf).sqrt()
                            } else {
                                (2.0 * nf).sqrt()
                            };
                    } else {
                        *out = acc;
                    }
                }
            }

            DstType::Type3 => {
                let xn = if ortho {
                    x[n - 1] * std::f64::consts::SQRT_2
                } else {
                    x[n - 1]
                };

                for (k, out) in y.iter_mut().enumerate() {
                    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                    let mut acc = sign * xn;
                    for (i, &xi) in x.iter().enumerate().take(n - 1) {
                        acc += 2.0
                            * xi
                            * (PI * ((i + 1) as f64) * (2.0 * (k as f64) + 1.0) / (2.0 * nf)).sin();
                    }
                    *out = if ortho { acc / (2.0 * nf).sqrt() } else { acc };
                }
            }

            DstType::Type4 => {
                for (k, out) in y.iter_mut().enumerate() {
                    let mut acc = 0.0;
                    for (i, &xi) in x.iter().enumerate() {
                        acc += 2.0
                            * xi
                            * (PI * (2.0 * (k as f64) + 1.0) * (2.0 * (i as f64) + 1.0)
                                / (4.0 * nf))
                                .sin();
                    }
                    *out = if ortho { acc / (2.0 * nf).sqrt() } else { acc };
                }
            }
        }

        y
    };

    for &n in &[1usize, 2, 3, 4, 5, 7, 8, 12, 15, 16, 17, 32, 33] {
        let x: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.67 + 0.2).sin() * 2.1 - ((i as f64) * 1.13).cos())
            .collect();

        for norm in [DctNorm::Unnormalized, DctNorm::Ortho] {
            let ortho = norm == DctNorm::Ortho;

            for ty in [
                DctType::Type1,
                DctType::Type2,
                DctType::Type3,
                DctType::Type4,
            ] {
                if ty == DctType::Type1 && n < 2 {
                    continue;
                }

                let plan = DctPlan::<f64>::new(n, ty, norm).unwrap();
                let got = plan.process(&x).unwrap();
                let mut got_ip = x.clone();
                plan.process_in_place(&mut got_ip).unwrap();

                let want = naive_dct(&x, ty, ortho);
                let max_err = got
                    .iter()
                    .zip(want.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);

                assert!(
                    max_err < 1e-11,
                    "DCT {ty:?} n={n} norm={norm:?}: max_err={max_err:e}"
                );
                assert_eq!(got, got_ip, "DCT in-place mismatch {ty:?} n={n}");
            }

            for ty in [
                DstType::Type1,
                DstType::Type2,
                DstType::Type3,
                DstType::Type4,
            ] {
                let plan = DstPlan::<f64>::new(n, ty, norm).unwrap();
                let got = plan.process(&x).unwrap();
                let mut got_ip = x.clone();
                plan.process_in_place(&mut got_ip).unwrap();

                let want = naive_dst(&x, ty, ortho);
                let max_err = got
                    .iter()
                    .zip(want.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);

                assert!(
                    max_err < 1e-11,
                    "DST {ty:?} n={n} norm={norm:?}: max_err={max_err:e}"
                );
                assert_eq!(got, got_ip, "DST in-place mismatch {ty:?} n={n}");
            }
        }

        // Orthogonality & involution checks
        let dct2 = DctPlan::<f64>::new(n, DctType::Type2, DctNorm::Ortho).unwrap();
        let dct3 = DctPlan::<f64>::new(n, DctType::Type3, DctNorm::Ortho).unwrap();
        let back_c2 = dct3.process(&dct2.process(&x).unwrap()).unwrap();
        for (a, b) in back_c2.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1e-12, "DCT-II/III ortho roundtrip n={n}");
        }

        let dst2 = DstPlan::<f64>::new(n, DstType::Type2, DctNorm::Ortho).unwrap();
        let dst3 = DstPlan::<f64>::new(n, DstType::Type3, DctNorm::Ortho).unwrap();
        let back_s2 = dst3.process(&dst2.process(&x).unwrap()).unwrap();
        for (a, b) in back_s2.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1e-12, "DST-II/III ortho roundtrip n={n}");
        }

        for ty in [DctType::Type1, DctType::Type4] {
            if ty == DctType::Type1 && n < 2 {
                continue;
            }

            let p = DctPlan::<f64>::new(n, ty, DctNorm::Ortho).unwrap();
            let back = p.process(&p.process(&x).unwrap()).unwrap();
            for (a, b) in back.iter().zip(x.iter()) {
                assert!((a - b).abs() < 1e-12, "DCT {ty:?} involution n={n}");
            }
        }

        for ty in [DstType::Type1, DstType::Type4] {
            let p = DstPlan::<f64>::new(n, ty, DctNorm::Ortho).unwrap();
            let back = p.process(&p.process(&x).unwrap()).unwrap();
            for (a, b) in back.iter().zip(x.iter()) {
                assert!((a - b).abs() < 1e-12, "DST {ty:?} involution n={n}");
            }
        }
    }

    // 2D DCT and 2D DST separable oracle & ortho round-trip
    for &(rows, cols) in &[(4usize, 6usize), (7, 5), (8, 8)] {
        let grid: Vec<f64> = (0..rows * cols)
            .map(|i| ((i as f64) * 0.43 + 0.1).sin() - 0.5 * ((i as f64) * 0.91).cos())
            .collect();

        for ty in [
            DctType::Type1,
            DctType::Type2,
            DctType::Type3,
            DctType::Type4,
        ] {
            let p2d = DctPlan2D::<f64>::new(rows, cols, ty, DctNorm::Ortho).unwrap();
            let got = p2d.process(&grid).unwrap();

            let pr = DctPlan::<f64>::new(cols, ty, DctNorm::Ortho).unwrap();
            let pc = DctPlan::<f64>::new(rows, ty, DctNorm::Ortho).unwrap();
            let mut expected = vec![0.0; rows * cols];

            for r in 0..rows {
                let row_out = pr.process(&grid[r * cols..(r + 1) * cols]).unwrap();
                expected[r * cols..(r + 1) * cols].copy_from_slice(&row_out);
            }

            for c in 0..cols {
                let col: Vec<f64> = (0..rows).map(|r| expected[r * cols + c]).collect();
                let col_out = pc.process(&col).unwrap();
                for r in 0..rows {
                    expected[r * cols + c] = col_out[r];
                }
            }

            let max_err = got
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_err < 1e-11,
                "2D DCT {ty:?} ({rows}x{cols}): {max_err:e}"
            );
        }

        let dct2_2d = DctPlan2D::<f64>::new(rows, cols, DctType::Type2, DctNorm::Ortho).unwrap();
        let dct3_2d = DctPlan2D::<f64>::new(rows, cols, DctType::Type3, DctNorm::Ortho).unwrap();
        let mut buf = grid.clone();
        dct2_2d.process_in_place(&mut buf).unwrap();
        dct3_2d.process_in_place(&mut buf).unwrap();

        for (a, b) in buf.iter().zip(grid.iter()) {
            assert!(
                (a - b).abs() < 1e-11,
                "2D DCT-II/III roundtrip ({rows}x{cols})"
            );
        }

        let dst2_2d = DstPlan2D::<f64>::new(rows, cols, DstType::Type2, DctNorm::Ortho).unwrap();
        let dst3_2d = DstPlan2D::<f64>::new(rows, cols, DstType::Type3, DctNorm::Ortho).unwrap();
        let mut sbuf = grid.clone();
        dst2_2d.process_in_place(&mut sbuf).unwrap();
        dst3_2d.process_in_place(&mut sbuf).unwrap();

        for (a, b) in sbuf.iter().zip(grid.iter()) {
            assert!(
                (a - b).abs() < 1e-11,
                "2D DST-II/III roundtrip ({rows}x{cols})"
            );
        }
    }
}

#[test]
fn czt_and_zoom_fft_match_exact_oracles_and_fft() {
    use furrier_core::{CztPlan, FftWorkspace, czt, zoom_fft, zoom_fft_freqs, zoom_fft_real};

    // 1. Full unit-circle zoom_fft reproduces standard forward DFT identically
    for &n in &[1usize, 7, 16, 37, 64, 100] {
        let input: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new(((i as f64) * 0.37).sin(), ((i as f64) * 0.61).cos()))
            .collect();

        let ref_fft = FftPlan::<f64>::new(n).unwrap().forward(&input).unwrap();
        let zoom_plan = CztPlan::<f64>::zoom_fft(n, n, 0.0, 1.0, false).unwrap();
        let got = zoom_plan.process(&input).unwrap();

        let max_err = got
            .iter()
            .zip(ref_fft.iter())
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-11, "CZT full-circle vs FFT N={n}: {max_err:e}");
    }

    // 2. Narrowband zoom_fft_hz (complex & real, endpoint true/false) vs exact DTFT oracle
    let n = 131usize;
    let m = 47usize;
    let fs = 4096.0_f64;
    let f_lo = 610.5_f64;
    let f_hi = 742.25_f64;

    let real_sig: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / fs;
            1.2 * (std::f64::consts::TAU * 671.3 * t).cos()
                - 0.45 * (std::f64::consts::TAU * 703.8 * t + 0.3).sin()
        })
        .collect();
    let complex_sig: Vec<Complex64> = real_sig
        .iter()
        .enumerate()
        .map(|(i, &r)| Complex64::new(r, 0.3 * ((i as f64) * 0.19).sin()))
        .collect();

    let mut ws = FftWorkspace::new();
    for endpoint in [false, true] {
        let freqs = zoom_fft_freqs(m, f_lo, f_hi, endpoint).unwrap();
        assert_eq!(freqs.len(), m);
        assert!((freqs[0] - f_lo).abs() < 1e-12);
        if endpoint {
            assert!((freqs[m - 1] - f_hi).abs() < 1e-12);
        }

        let plan = CztPlan::<f64>::zoom_fft_hz(n, m, f_lo, f_hi, fs, endpoint).unwrap();
        let mut got_c = vec![Complex64::new(0.0, 0.0); m];
        let mut got_r = vec![Complex64::new(0.0, 0.0); m];
        plan.process_with(&complex_sig, &mut got_c, &mut ws)
            .unwrap();
        plan.process_real_with(&real_sig, &mut got_r, &mut ws)
            .unwrap();

        let oneshot_c = zoom_fft(&complex_sig, m, f_lo, f_hi, fs, endpoint).unwrap();
        let oneshot_r = zoom_fft_real(&real_sig, m, f_lo, f_hi, fs, endpoint).unwrap();

        for (k, &fk) in freqs.iter().enumerate() {
            let mut oracle_c = Complex64::new(0.0, 0.0);
            let mut oracle_r = Complex64::new(0.0, 0.0);

            for j in 0..n {
                let ang = -std::f64::consts::TAU * fk * (j as f64) / fs;
                let e = Complex64::new(ang.cos(), ang.sin());
                oracle_c += complex_sig[j] * e;
                oracle_r += e * real_sig[j];
            }

            assert!(
                (got_c[k] - oracle_c).norm() < 1e-10,
                "zoom_fft complex k={k} endpoint={endpoint}"
            );
            assert!(
                (got_r[k] - oracle_r).norm() < 1e-10,
                "zoom_fft real k={k} endpoint={endpoint}"
            );
            assert!((oneshot_c[k] - got_c[k]).norm() < 1e-12);
            assert!((oneshot_r[k] - got_r[k]).norm() < 1e-12);
        }
    }

    // 3. General off-unit-circle spiral CZT (both decaying and growing spirals, M < N and M > N)
    for &(in_n, out_m, r_a, th_a, r_w, th_w) in &[
        (23usize, 31usize, 0.98_f64, 0.25_f64, 1.015_f64, -0.17_f64),
        (35, 19, 1.02, -0.4, 0.99, 0.13),
    ] {
        let a = Complex64::new(r_a * th_a.cos(), r_a * th_a.sin());
        let w = Complex64::new(r_w * th_w.cos(), r_w * th_w.sin());
        let x: Vec<Complex64> = (0..in_n)
            .map(|i| Complex64::new(((i as f64) * 0.5).cos(), ((i as f64) * 0.23).sin()))
            .collect();

        let got = czt(&x, out_m, w, a).unwrap();

        let a_inv = Complex64::new(1.0, 0.0) / a;
        for (k, &got_k) in got.iter().enumerate() {
            let mut oracle = Complex64::new(0.0, 0.0);
            let mut a_pow = Complex64::new(1.0, 0.0);
            let mut wk = Complex64::new(1.0, 0.0);
            for _ in 0..k {
                wk *= w;
            }
            let mut w_nk = Complex64::new(1.0, 0.0);

            for &xn in &x {
                oracle += xn * a_pow * w_nk;
                a_pow *= a_inv;
                w_nk *= wk;
            }

            let rel = (got_k - oracle).norm() / oracle.norm().max(1.0);
            assert!(
                rel < 1e-11,
                "spiral CZT ({in_n}->{out_m}) k={k}: rel={rel:e}"
            );
        }
    }

    // 4. f32 smoke + validation error cases
    let plan32 = CztPlan::<f32>::zoom_fft_hz(64, 32, 10.0, 50.0, 256.0, false).unwrap();
    let out32 = plan32.process_real(&[1.0_f32; 64]).unwrap();
    assert_eq!(out32.len(), 32);
    assert!(plan32.estimated_bytes() > 0);
    assert!(plan32.fft_len() >= 95);

    assert_eq!(
        CztPlan::<f64>::new(0, 8, Complex64::ONE, Complex64::ONE).unwrap_err(),
        FftError::ZeroLength
    );
    assert_eq!(
        CztPlan::<f64>::new(8, 0, Complex64::ONE, Complex64::ONE).unwrap_err(),
        FftError::ZeroLength
    );
    assert!(matches!(
        CztPlan::<f64>::new(8, 8, Complex64::ZERO, Complex64::ONE),
        Err(FftError::InvalidParameter { .. })
    ));
    assert!(matches!(
        CztPlan::<f64>::new(200, 200, Complex64::new(2.0, 0.0), Complex64::ONE),
        Err(FftError::InvalidParameter { .. })
    ));
    assert!(matches!(
        CztPlan::<f64>::zoom_fft_hz(16, 8, 0.0, 10.0, 0.0, false),
        Err(FftError::InvalidParameter { .. })
    ));
}

#[test]
fn nd_fft_rfft_and_axis_selective_match_separable_oracles() {
    use furrier_core::{FftPlan3D, FftPlanNd, FftWorkspace, RfftPlanNd};

    let mut ws = FftWorkspace::new();

    // 1. 2D and 3D FftPlanNd match FftPlan2D and FftPlan3D bit-closely
    let data2d: Vec<Complex64> = (0..6 * 9)
        .map(|i| Complex64::new(((i as f64) * 0.29).sin(), ((i as f64) * 0.71).cos()))
        .collect();
    let ref2d = FftPlan2D::<f64>::new(6, 9)
        .unwrap()
        .forward(&data2d)
        .unwrap();
    let nd2d = FftPlanNd::<f64>::new(&[6, 9]).unwrap();
    let got2d = nd2d.forward(&data2d).unwrap();
    for (a, b) in got2d.iter().zip(ref2d.iter()) {
        assert!((*a - *b).norm() < 1e-12);
    }

    let data3d: Vec<Complex64> = (0..4 * 5 * 7)
        .map(|i| Complex64::new(((i as f64) * 0.17).cos(), ((i as f64) * 0.53).sin()))
        .collect();
    let ref3d = FftPlan3D::<f64>::new(4, 5, 7)
        .unwrap()
        .forward(&data3d)
        .unwrap();
    let nd3d = FftPlanNd::<f64>::new(&[4, 5, 7]).unwrap();
    let got3d = nd3d.forward(&data3d).unwrap();
    for (a, b) in got3d.iter().zip(ref3d.iter()) {
        assert!((*a - *b).norm() < 1e-12);
    }

    // 2. 4D complex FFT vs separable 1D-per-axis oracle + normalized round-trip
    let shape4 = [2usize, 3, 5, 4];
    let n4: usize = shape4.iter().product();
    let orig4: Vec<Complex64> = (0..n4)
        .map(|i| Complex64::new(((i as f64) * 0.41).sin(), ((i as f64) * 0.83).cos()))
        .collect();

    let plan4 = FftPlanNd::<f64>::new(&shape4).unwrap();
    assert_eq!(plan4.shape(), &shape4);
    assert_eq!(plan4.rank(), 4);
    assert_eq!(plan4.len(), n4);
    assert_eq!(plan4.transform_len(), n4);

    let mut got4 = orig4.clone();
    plan4.forward_with(&mut got4, &mut ws).unwrap();

    // Direct 4D DFT check at two arbitrary frequency indices
    for &(k0, k1, k2, k3) in &[(1usize, 2usize, 3usize, 1usize), (0, 1, 4, 3)] {
        let mut exact = Complex64::ZERO;
        for a0 in 0..shape4[0] {
            for a1 in 0..shape4[1] {
                for a2 in 0..shape4[2] {
                    for a3 in 0..shape4[3] {
                        let idx = ((a0 * shape4[1] + a1) * shape4[2] + a2) * shape4[3] + a3;
                        let phase = -std::f64::consts::TAU
                            * ((k0 * a0) as f64 / shape4[0] as f64
                                + (k1 * a1) as f64 / shape4[1] as f64
                                + (k2 * a2) as f64 / shape4[2] as f64
                                + (k3 * a3) as f64 / shape4[3] as f64);
                        exact += orig4[idx] * Complex64::new(phase.cos(), phase.sin());
                    }
                }
            }
        }
        let got_idx = ((k0 * shape4[1] + k1) * shape4[2] + k2) * shape4[3] + k3;
        assert!((got4[got_idx] - exact).norm() < 1e-11);
    }

    plan4.inverse_normalized_with(&mut got4, &mut ws).unwrap();
    for (g, o) in got4.iter().zip(orig4.iter()) {
        assert!((*g - *o).norm() < 1e-12);
    }

    // 3. Axis-selective N-D FFT (transform axes [0, 2] of a 3D [4, 5, 6] tensor)
    let ax_shape = [4usize, 5, 6];
    let ax_orig: Vec<Complex64> = (0..120)
        .map(|i| Complex64::new(((i as f64) * 0.31).sin(), ((i as f64) * 0.47).cos()))
        .collect();
    let ax_plan = FftPlanNd::<f64>::new_axes(&ax_shape, &[0, 2]).unwrap();
    assert_eq!(ax_plan.transform_len(), 24);

    let mut ax_got = ax_orig.clone();
    ax_plan.forward_with(&mut ax_got, &mut ws).unwrap();

    // Each fixed axis-1 slice (4 x 6) must equal a standalone 2D FFT
    let p2 = FftPlan2D::<f64>::new(4, 6).unwrap();
    for j in 0..5 {
        let mut slice = Vec::with_capacity(24);
        for i in 0..4 {
            for k in 0..6 {
                slice.push(ax_orig[(i * 5 + j) * 6 + k]);
            }
        }
        p2.forward_in_place(&mut slice).unwrap();
        for i in 0..4 {
            for k in 0..6 {
                let got_v = ax_got[(i * 5 + j) * 6 + k];
                let want_v = slice[i * 6 + k];
                assert!((got_v - want_v).norm() < 1e-12);
            }
        }
    }

    ax_plan
        .inverse_normalized_with(&mut ax_got, &mut ws)
        .unwrap();
    for (g, o) in ax_got.iter().zip(ax_orig.iter()) {
        assert!((*g - *o).norm() < 1e-12);
    }

    // 4. 4D RfftPlanNd (even and odd last axis) vs full FftPlanNd + normalized round-trip
    for &shape in &[&[2usize, 3, 4, 6][..], &[2, 3, 5, 7][..], &[11][..]] {
        let rplan = RfftPlanNd::<f64>::new(shape).unwrap();
        let cplan = FftPlanNd::<f64>::new(shape).unwrap();
        let real_in: Vec<f64> = (0..rplan.input_len())
            .map(|i| ((i as f64) * 0.27 + 0.1).sin() - 0.3 * ((i as f64) * 0.63).cos())
            .collect();

        let mut spec = vec![Complex64::ZERO; rplan.spectrum_len()];
        let mut back = vec![0.0_f64; rplan.input_len()];
        rplan.forward_with(&real_in, &mut spec, &mut ws).unwrap();
        rplan
            .inverse_normalized_with(&spec, &mut back, &mut ws)
            .unwrap();

        for (g, w) in back.iter().zip(real_in.iter()) {
            assert!((g - w).abs() < 1e-12, "RfftPlanNd roundtrip {shape:?}");
        }

        let complex_in: Vec<Complex64> = real_in.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        let full = cplan.forward(&complex_in).unwrap();
        let last_in = *shape.last().unwrap();
        let last_spec = *rplan.spectrum_shape().last().unwrap();
        let outer = rplan.input_len() / last_in;

        for o in 0..outer {
            for k in 0..last_spec {
                let g = spec[o * last_spec + k];
                let w = full[o * last_in + k];
                assert!((g - w).norm() < 1e-11, "RfftPlanNd vs C2C {shape:?}");
            }
        }
    }

    // 5. Validation errors
    assert_eq!(
        FftPlanNd::<f64>::new(&[]).unwrap_err(),
        FftError::ZeroLength
    );
    assert_eq!(
        FftPlanNd::<f64>::new(&[4, 0, 3]).unwrap_err(),
        FftError::ZeroLength
    );
    assert!(matches!(
        FftPlanNd::<f64>::new_axes(&[4, 5], &[0, 0]),
        Err(FftError::InvalidParameter { .. })
    ));
    assert!(matches!(
        FftPlanNd::<f64>::new_axes(&[4, 5], &[2]),
        Err(FftError::InvalidParameter { .. })
    ));

    #[cfg(feature = "std")]
    {
        use furrier_core::Planner;
        use std::sync::Arc;

        let planner = Planner::<f64>::new();
        let a = planner.plan_fft_nd(&[2, 3, 4]).unwrap();
        let b = planner.plan_fft_nd(&[2, 3, 4]).unwrap();
        assert!(Arc::ptr_eq(&a, &b));

        let ra = planner.plan_rfft_nd(&[2, 3, 4]).unwrap();
        let rb = planner.plan_rfft_nd(&[2, 3, 4]).unwrap();
        assert!(Arc::ptr_eq(&ra, &rb));
        assert!(planner.estimated_cached_bytes() > 0);
        planner.clear();
        assert_eq!(planner.estimated_cached_bytes(), 0);
    }
}

#[test]
fn dct_nd_and_dst_nd_match_separable_oracles_and_orthogonality() {
    use furrier_core::FftWorkspace;

    // Separable reference applying a 1D transform along each axis in `axes`.
    fn apply_separable_nd<P>(
        data: &[f64],
        shape: &[usize],
        axes: &[usize],
        mut run_1d: P,
    ) -> Vec<f64>
    where
        P: FnMut(&[f64]) -> Vec<f64>,
    {
        let mut cur = data.to_vec();

        for &ax in axes {
            let dim = shape[ax];
            let inner: usize = shape[ax + 1..].iter().product();
            let slab = dim * inner;
            let mut fiber = vec![0.0_f64; dim];

            for slab_slice in cur.chunks_exact_mut(slab) {
                for j in 0..inner {
                    for d in 0..dim {
                        fiber[d] = slab_slice[d * inner + j];
                    }

                    let out = run_1d(&fiber);

                    for d in 0..dim {
                        slab_slice[d * inner + j] = out[d];
                    }
                }
            }
        }

        cur
    }

    let shapes: &[&[usize]] = &[&[7], &[5, 6], &[2, 3, 4], &[3, 5, 4], &[2, 3, 2, 4]];
    let mut ws = FftWorkspace::new();

    for &shape in shapes {
        let total: usize = shape.iter().product();
        let input: Vec<f64> = (0..total)
            .map(|i| ((i as f64) * 0.618).sin() - 0.35 * ((i as f64) * 1.27).cos())
            .collect();
        let all_axes: Vec<usize> = (0..shape.len()).collect();

        for norm in [DctNorm::Unnormalized, DctNorm::Ortho] {
            for dct_type in [
                DctType::Type1,
                DctType::Type2,
                DctType::Type3,
                DctType::Type4,
            ] {
                let plan = DctPlanNd::<f64>::new(shape, dct_type, norm).unwrap();
                assert_eq!(plan.shape(), shape);
                assert_eq!(plan.rank(), shape.len());
                assert_eq!(plan.len(), total);
                assert!(!plan.is_empty());
                assert_eq!(plan.dct_type(), dct_type);
                assert_eq!(plan.norm(), norm);
                assert_eq!(plan.is_ortho(), norm == DctNorm::Ortho);
                assert!(plan.estimated_bytes() > 0);

                let expected = apply_separable_nd(&input, shape, &all_axes, |fiber| {
                    DctPlan::<f64>::new(fiber.len(), dct_type, norm)
                        .unwrap()
                        .process(fiber)
                        .unwrap()
                });

                let mut out_ws = vec![0.0_f64; total];
                plan.process_with(&input, &mut out_ws, &mut ws).unwrap();

                let mut in_place = input.clone();
                let mut exact_mem = MemBuffer::new(plan.scratch_req());
                plan.process_in_place_with_stack(&mut in_place, MemStack::new(&mut exact_mem))
                    .unwrap();

                let alloc_out = plan.process(&input).unwrap();

                for i in 0..total {
                    assert!(
                        (out_ws[i] - expected[i]).abs() < 1e-11,
                        "DctPlanNd {shape:?} {dct_type:?} {norm:?} idx={i}"
                    );
                    assert!((in_place[i] - expected[i]).abs() < 1e-11);
                    assert!((alloc_out[i] - expected[i]).abs() < 1e-11);
                }

                // Exact orthogonality / involution for Ortho mode
                if norm == DctNorm::Ortho {
                    let inv_type = match dct_type {
                        DctType::Type1 => DctType::Type1,
                        DctType::Type2 => DctType::Type3,
                        DctType::Type3 => DctType::Type2,
                        DctType::Type4 => DctType::Type4,
                    };
                    let inv_plan = DctPlanNd::<f64>::new(shape, inv_type, DctNorm::Ortho).unwrap();
                    let back = inv_plan.process(&out_ws).unwrap();

                    for (g, w) in back.iter().zip(input.iter()) {
                        assert!(
                            (g - w).abs() < 1e-12,
                            "DctPlanNd ortho roundtrip {shape:?} {dct_type:?}"
                        );
                    }
                }
            }

            for dst_type in [
                DstType::Type1,
                DstType::Type2,
                DstType::Type3,
                DstType::Type4,
            ] {
                let plan = DstPlanNd::<f64>::new(shape, dst_type, norm).unwrap();
                assert_eq!(plan.shape(), shape);
                assert_eq!(plan.dst_type(), dst_type);
                assert_eq!(plan.norm(), norm);
                assert_eq!(plan.is_ortho(), norm == DctNorm::Ortho);
                assert!(plan.estimated_bytes() > 0);

                let expected = apply_separable_nd(&input, shape, &all_axes, |fiber| {
                    DstPlan::<f64>::new(fiber.len(), dst_type, norm)
                        .unwrap()
                        .process(fiber)
                        .unwrap()
                });

                let mut out_ws = vec![0.0_f64; total];
                plan.process_with(&input, &mut out_ws, &mut ws).unwrap();

                let mut in_place = input.clone();
                plan.process_in_place_with(&mut in_place, &mut ws).unwrap();

                for i in 0..total {
                    assert!(
                        (out_ws[i] - expected[i]).abs() < 1e-11,
                        "DstPlanNd {shape:?} {dst_type:?} {norm:?} idx={i}"
                    );
                    assert!((in_place[i] - expected[i]).abs() < 1e-11);
                }

                if norm == DctNorm::Ortho {
                    let inv_type = match dst_type {
                        DstType::Type1 => DstType::Type1,
                        DstType::Type2 => DstType::Type3,
                        DstType::Type3 => DstType::Type2,
                        DstType::Type4 => DstType::Type4,
                    };
                    let inv_plan = DstPlanNd::<f64>::new(shape, inv_type, DctNorm::Ortho).unwrap();
                    let back = inv_plan.process(&out_ws).unwrap();

                    for (g, w) in back.iter().zip(input.iter()) {
                        assert!(
                            (g - w).abs() < 1e-12,
                            "DstPlanNd ortho roundtrip {shape:?} {dst_type:?}"
                        );
                    }
                }
            }
        }
    }

    // Axis-selective transforms (including non-innermost axes, empty axes, and dim == 1 scaling!)
    let shape_sel = [1usize, 3, 4, 2];
    let input_sel: Vec<f64> = (0..24).map(|i| (i as f64) * 0.3 - 2.1).collect();

    // DCT-I on axes [1, 2] while axis 0 has length 1 (must succeed!)
    let dct1_sel =
        DctPlanNd::<f64>::new_axes(&shape_sel, &[1, 2], DctType::Type1, DctNorm::Ortho).unwrap();
    let mut got_sel = dct1_sel.process(&input_sel).unwrap();
    dct1_sel.process_in_place(&mut got_sel).unwrap();
    for (g, w) in got_sel.iter().zip(input_sel.iter()) {
        assert!((g - w).abs() < 1e-12);
    }

    // Unnormalized DCT-II on axis 0 of length 1 must scale by 2.0 (not skip dim == 1!)
    let dct2_dim1 =
        DctPlanNd::<f64>::new_axes(&shape_sel, &[0], DctType::Type2, DctNorm::Unnormalized)
            .unwrap();
    let got_dim1 = dct2_dim1.process(&input_sel).unwrap();
    for (g, w) in got_dim1.iter().zip(input_sel.iter()) {
        assert!((g - 2.0 * w).abs() < 1e-12);
    }

    // Empty axes acts as identity
    let empty_ax =
        DstPlanNd::<f64>::new_axes(&shape_sel, &[], DstType::Type2, DctNorm::Ortho).unwrap();
    assert_eq!(empty_ax.process(&input_sel).unwrap(), input_sel);

    // f32 parity
    let input32: Vec<f32> = input_sel.iter().map(|&v| v as f32).collect();
    let fwd32 = DctPlanNd::<f32>::new(&[2, 3, 4], DctType::Type2, DctNorm::Ortho).unwrap();
    let inv32 = DctPlanNd::<f32>::new(&[2, 3, 4], DctType::Type3, DctNorm::Ortho).unwrap();
    let freq32 = fwd32.process(&input32).unwrap();
    let back32 = inv32.process(&freq32).unwrap();
    for (g, w) in back32.iter().zip(input32.iter()) {
        assert!((g - w).abs() < 1e-5);
    }

    // Validation errors
    assert_eq!(
        DctPlanNd::<f64>::new(&[], DctType::Type2, DctNorm::Ortho).unwrap_err(),
        FftError::ZeroLength
    );
    assert_eq!(
        DstPlanNd::<f64>::new(&[2, 0, 3], DstType::Type2, DctNorm::Ortho).unwrap_err(),
        FftError::ZeroLength
    );
    assert!(matches!(
        DctPlanNd::<f64>::new(&[1, 4], DctType::Type1, DctNorm::Ortho),
        Err(FftError::LengthTooSmall { min: 2, actual: 1 })
    ));
    assert!(matches!(
        DctPlanNd::<f64>::new_axes(&[2, 3], &[0, 0], DctType::Type2, DctNorm::Ortho),
        Err(FftError::InvalidParameter { .. })
    ));
    assert!(matches!(
        DstPlanNd::<f64>::new_axes(&[2, 3], &[2], DstType::Type2, DctNorm::Ortho),
        Err(FftError::InvalidParameter { .. })
    ));

    #[cfg(feature = "std")]
    {
        use furrier_core::Planner;
        use std::sync::Arc;

        let planner = Planner::<f64>::new();
        let da = planner
            .plan_dct_nd(&[2, 3, 4], DctType::Type2, DctNorm::Ortho)
            .unwrap();
        let db = planner
            .plan_dct_nd(&[2, 3, 4], DctType::Type2, DctNorm::Ortho)
            .unwrap();
        assert!(Arc::ptr_eq(&da, &db));

        let sa = planner
            .plan_dst_nd(&[2, 3, 4], DstType::Type4, DctNorm::Ortho)
            .unwrap();
        let sb = planner
            .plan_dst_nd(&[2, 3, 4], DstType::Type4, DctNorm::Ortho)
            .unwrap();
        assert!(Arc::ptr_eq(&sa, &sb));
    }
}
