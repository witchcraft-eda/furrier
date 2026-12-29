//! Integration tests for Apple Silicon Metal GPU 1D/2D/3D FFT, RFFT, DCT/DST, and convolution.

use broomstick_complex::{Complex32, Complex64};
use furrier_core::{Direction, FftPlan, FftPlan2D, Normalization, RfftPlan, RfftPlan2D};
use furrier_metal::{
    MetalContext, MetalFftPlan, MetalFftPlan2D, MetalRfftPlan, MetalRfftPlan2D, MetalWorkspace,
    ds_to_f64, f64_to_ds,
};

fn require_or_skip_metal() -> Option<&'static MetalContext> {
    match MetalContext::global() {
        Some(ctx) => Some(ctx),
        None => {
            if std::env::var_os("FURRIER_REQUIRE_METAL").is_some() {
                panic!("FURRIER_REQUIRE_METAL is set, but MetalContext::global() is unavailable");
            }

            None
        }
    }
}

fn rel_err_c32(a: &[Complex32], b: &[Complex32]) -> f64 {
    let norm = b
        .iter()
        .map(|z| f64::from(z.re).powi(2) + f64::from(z.im).powi(2))
        .sum::<f64>()
        .sqrt()
        .max(1.0);

    let err = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let dr = f64::from(x.re) - f64::from(y.re);
            let di = f64::from(x.im) - f64::from(y.im);
            dr * dr + di * di
        })
        .sum::<f64>()
        .sqrt();

    err / norm
}

fn rel_err_c64(a: &[Complex64], b: &[Complex64]) -> f64 {
    let norm = b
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

    err / norm
}

#[test]
fn metal_f32_1d_batched_matches_cpu_across_sram_stockham_four_step_and_bluestein() {
    if require_or_skip_metal().is_none() {
        return;
    }

    // Covers:
    // - Trivial (1)
    // - Padded SRAM radix-2 pow2 (2, 16, 256, 1024)
    // - Single-pass mixed-radix SRAM 7-smooth (7, 12, 14, 49, 60, 100, 343, 360, 729, 1000)
    // - Global Stockham with radix-8 (2048, 4096, 1500)
    // - GPU 4-step composites (22, 33, 77, 143, 1100)
    // - GPU Bluestein primes (13, 97, 257)
    let sizes = [
        1, 2, 7, 12, 13, 14, 16, 22, 33, 49, 60, 77, 97, 100, 143, 256, 257, 343, 360, 729, 1000,
        1024, 1100, 1500, 2048, 4096,
    ];
    let batch = 4;
    let mut ws = MetalWorkspace::new().unwrap();

    // Verify single-pass SRAM plans require zero global GPU scratch.
    for &sram_n in &[16usize, 49, 100, 343, 360, 729, 1000, 1024] {
        let p = MetalFftPlan::<f32>::new(sram_n).unwrap();
        assert_eq!(
            p.scratch_bytes(batch),
            0,
            "expected zero global scratch for f32 SRAM N={sram_n}"
        );
    }

    for &n in &sizes {
        let gpu = MetalFftPlan::<f32>::new(n).unwrap();
        let cpu = FftPlan::<f32>::new(n).unwrap();

        let orig: Vec<Complex32> = (0..batch * n)
            .map(|i| {
                let t = (i as f64) + 0.5;
                Complex32::new((t * 0.43).sin() as f32, (t * 0.79).cos() as f32)
            })
            .collect();

        let mut cpu_fwd = orig.clone();
        for chunk in cpu_fwd.chunks_exact_mut(n) {
            cpu.forward_in_place(chunk).unwrap();
        }

        let mut gpu_fwd = orig.clone();
        gpu.process_batch_with(
            &mut gpu_fwd,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut ws,
        )
        .unwrap();
        let err = rel_err_c32(&gpu_fwd, &cpu_fwd);
        assert!(err < 5e-5, "Metal f32 fwd n={n}: rel_err={err:e}");

        gpu.process_batch_with(
            &mut gpu_fwd,
            Direction::Inverse,
            Normalization::Normalized,
            &mut ws,
        )
        .unwrap();
        let err_rt = rel_err_c32(&gpu_fwd, &orig);
        assert!(
            err_rt < 5e-5,
            "Metal f32 roundtrip n={n}: rel_err={err_rt:e}"
        );
    }

    assert!(ws.capacity_bytes() > 0);
}

#[test]
fn metal_f32_rfft_and_2d_match_cpu() {
    if require_or_skip_metal().is_none() {
        return;
    }

    let mut ws = MetalWorkspace::new().unwrap();

    for &n in &[1, 2, 7, 14, 16, 49, 60, 77, 97, 256, 2048] {
        let gpu = MetalRfftPlan::<f32>::new(n).unwrap();
        let cpu = RfftPlan::<f32>::new(n).unwrap();
        let real: Vec<f32> = (0..n)
            .map(|i| ((i as f64) * 0.37).sin() as f32 - 0.3 * ((i as f64) * 1.13).cos() as f32)
            .collect();

        let cpu_spec = cpu.forward(&real).unwrap();
        let mut gpu_spec = vec![Complex32::new(0.0, 0.0); gpu.spectrum_len()];
        gpu.forward_batch_with(&real, &mut gpu_spec, &mut ws)
            .unwrap();
        let err = rel_err_c32(&gpu_spec, &cpu_spec);
        assert!(err < 5e-5, "Metal rfft fwd n={n}: rel_err={err:e}");

        let mut back = vec![0.0_f32; n];
        gpu.inverse_batch_with(&gpu_spec, &mut back, Normalization::Normalized, &mut ws)
            .unwrap();

        for (i, (&g, &w)) in back.iter().zip(real.iter()).enumerate() {
            assert!((g - w).abs() < 5e-4, "Metal irfft n={n} i={i}: {g} vs {w}");
        }
    }

    for &(rows, cols) in &[(1, 16), (16, 1), (17, 23), (24, 30), (32, 64)] {
        let gpu2d = MetalFftPlan2D::<f32>::new(rows, cols).unwrap();
        let cpu2d = FftPlan2D::<f32>::new(rows, cols).unwrap();
        let orig: Vec<Complex32> = (0..rows * cols)
            .map(|i| {
                let t = (i as f64) + 0.25;
                Complex32::new((t * 0.29).sin() as f32, (t * 0.61).cos() as f32)
            })
            .collect();

        let mut cpu_out = orig.clone();
        cpu2d.forward_in_place(&mut cpu_out).unwrap();

        let mut gpu_out = orig.clone();
        gpu2d.forward_in_place_with(&mut gpu_out, &mut ws).unwrap();
        let err = rel_err_c32(&gpu_out, &cpu_out);
        assert!(err < 5e-5, "Metal 2D fwd ({rows}x{cols}): err={err:e}");

        gpu2d
            .inverse_normalized_in_place_with(&mut gpu_out, &mut ws)
            .unwrap();
        let err_rt = rel_err_c32(&gpu_out, &orig);
        assert!(err_rt < 5e-5, "Metal 2D rt ({rows}x{cols}): err={err_rt:e}");

        let gpur = MetalRfftPlan2D::<f32>::new(rows, cols).unwrap();
        let cpur = RfftPlan2D::<f32>::new(rows, cols).unwrap();
        let real: Vec<f32> = orig.iter().map(|z| z.re).collect();

        let cpu_rspec = cpur.forward(&real).unwrap();
        let gpu_rspec = gpur.forward(&real).unwrap();
        let err_r = rel_err_c32(&gpu_rspec, &cpu_rspec);
        assert!(err_r < 5e-5, "Metal 2D rfft ({rows}x{cols}): err={err_r:e}");

        let back = gpur.inverse_normalized(&gpu_rspec).unwrap();
        for (i, (&g, &w)) in back.iter().zip(real.iter()).enumerate() {
            assert!((g - w).abs() < 5e-4, "Metal 2D irfft ({rows}x{cols}) i={i}");
        }
    }
}

#[test]
fn metal_double_single_1d_rfft_and_2d_achieve_high_precision_against_cpu_f64() {
    if require_or_skip_metal().is_none() {
        return;
    }

    let mut ws = MetalWorkspace::new().unwrap();

    // Verify DS single-pass SRAM sizes require zero global scratch (pow2 <= 1024, 7-smooth <= 512).
    for &sram_n in &[16usize, 49, 100, 343, 360, 512, 1024] {
        let p = MetalFftPlan::<f64>::new(sram_n).unwrap();
        assert_eq!(
            p.scratch_bytes(2),
            0,
            "expected zero global scratch for f64(ds) SRAM N={sram_n}"
        );
    }

    // 1D DS across trivial, padded SRAM pow2, mixed-radix SRAM (49, 100, 343, 360),
    // Stockham radix-8 (2048, 4096), 4-step composites (22, 77, 143, 1100), and Bluestein primes.
    for &n in &[
        1, 2, 7, 8, 13, 14, 22, 30, 49, 64, 77, 97, 100, 143, 256, 343, 360, 512, 521, 1024, 1100,
        2048, 4096,
    ] {
        let gpu = MetalFftPlan::<f64>::new(n).unwrap();
        let cpu = FftPlan::<f64>::new(n).unwrap();

        let orig: Vec<Complex64> = (0..n)
            .map(|i| {
                let t = (i as f64) + 0.5;
                Complex64::new((t * 0.713).sin(), (t * 1.197).cos())
            })
            .collect();

        let mut cpu_fwd = orig.clone();
        cpu.forward_in_place(&mut cpu_fwd).unwrap();

        let mut gpu_fwd = orig.clone();
        gpu.forward_in_place_with(&mut gpu_fwd, &mut ws).unwrap();
        let err_fwd = rel_err_c64(&gpu_fwd, &cpu_fwd);
        assert!(
            err_fwd < 1e-11,
            "Metal DS fwd n={n}: rel_err={err_fwd:e} (expected < 1e-11)"
        );

        gpu.inverse_normalized_in_place_with(&mut gpu_fwd, &mut ws)
            .unwrap();
        let err_rt = rel_err_c64(&gpu_fwd, &orig);
        assert!(
            err_rt < 1e-11,
            "Metal DS roundtrip n={n}: rel_err={err_rt:e} (expected < 1e-11)"
        );
    }

    // 1D DS RFFT (even, odd, 7-smooth, 4-step composite, prime)
    for &n in &[1, 2, 7, 14, 30, 64, 77, 97, 256] {
        let gpu = MetalRfftPlan::<f64>::new(n).unwrap();
        let cpu = RfftPlan::<f64>::new(n).unwrap();
        let real: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.41).sin() - 0.35 * ((i as f64) * 1.17).cos())
            .collect();

        let cpu_spec = cpu.forward(&real).unwrap();
        let gpu_spec = gpu.forward(&real).unwrap();
        assert!(
            rel_err_c64(&gpu_spec, &cpu_spec) < 1e-11,
            "Metal DS rfft n={n}"
        );

        let back = gpu.inverse_normalized(&gpu_spec).unwrap();
        for (i, (&g, &w)) in back.iter().zip(real.iter()).enumerate() {
            assert!((g - w).abs() < 1e-10, "Metal DS irfft n={n} i={i}");
        }
    }

    // 2D DS complex FFT AND 2D DS RFFT (newly enabled via unified MetalScalar!)
    for &(rows, cols) in &[(1, 16), (16, 1), (17, 21), (24, 35)] {
        let gpu2d = MetalFftPlan2D::<f64>::new(rows, cols).unwrap();
        let cpu2d = FftPlan2D::<f64>::new(rows, cols).unwrap();
        let orig: Vec<Complex64> = (0..rows * cols)
            .map(|i| {
                let t = (i as f64) + 0.25;
                Complex64::new((t * 0.29).sin(), (t * 0.61).cos())
            })
            .collect();

        let cpu_out = cpu2d.forward(&orig).unwrap();
        let gpu_out = gpu2d.forward(&orig).unwrap();
        assert!(
            rel_err_c64(&gpu_out, &cpu_out) < 1e-11,
            "Metal DS 2D fwd ({rows}x{cols})"
        );

        let back = gpu2d.inverse_normalized(&gpu_out).unwrap();
        assert!(
            rel_err_c64(&back, &orig) < 1e-11,
            "Metal DS 2D rt ({rows}x{cols})"
        );

        let gpur = MetalRfftPlan2D::<f64>::new(rows, cols).unwrap();
        let cpur = RfftPlan2D::<f64>::new(rows, cols).unwrap();
        let real: Vec<f64> = orig.iter().map(|z| z.re).collect();

        let cpu_rspec = cpur.forward(&real).unwrap();
        let gpu_rspec = gpur.forward(&real).unwrap();
        assert!(
            rel_err_c64(&gpu_rspec, &cpu_rspec) < 1e-11,
            "Metal DS 2D rfft ({rows}x{cols})"
        );

        let back_r = gpur.inverse_normalized(&gpu_rspec).unwrap();
        for (i, (&g, &w)) in back_r.iter().zip(real.iter()).enumerate() {
            assert!(
                (g - w).abs() < 1e-10,
                "Metal DS 2D irfft ({rows}x{cols}) i={i}: {g} vs {w}"
            );
        }
    }
}

#[test]
fn metal_zero_copy_shared_buffer_path_matches_host_path() {
    let Some(ctx) = require_or_skip_metal() else {
        return;
    };

    let n = 512;
    let plan = MetalFftPlan::<f32>::new(n).unwrap();
    let orig: Vec<Complex32> = (0..n)
        .map(|i| Complex32::new(((i as f64) * 0.13).sin() as f32, 0.0))
        .collect();
    let expected = plan.forward(&orig).unwrap();

    let mut shared = ctx.alloc_shared::<[f32; 2]>(n).unwrap();
    for (dst, src) in shared
        .as_mut_slice::<[f32; 2]>(n)
        .iter_mut()
        .zip(orig.iter())
    {
        *dst = [src.re, src.im];
    }

    let sb = plan.scratch_bytes(1);
    let mut scratch = (sb > 0).then(|| ctx.alloc_shared_bytes(sb).unwrap());
    plan.process_shared(
        &mut shared,
        scratch.as_mut(),
        1,
        Direction::Forward,
        Normalization::Unnormalized,
    )
    .unwrap();

    let got: Vec<Complex32> = shared
        .as_slice::<[f32; 2]>(n)
        .iter()
        .map(|v| Complex32::new(v[0], v[1]))
        .collect();
    assert!(rel_err_c32(&got, &expected) < 1e-6);

    // Zero-copy MetalFftPlan<f64>::process_shared (using padded SRAM N = 1024 with zero scratch!)
    let ds_plan = MetalFftPlan::<f64>::new(1024).unwrap();
    assert_eq!(ds_plan.scratch_bytes(2), 0);

    let ds_orig: Vec<Complex64> = (0..2 * 1024)
        .map(|i| Complex64::new(((i as f64) * 0.17).sin(), ((i as f64) * 0.31).cos()))
        .collect();
    let mut ds_expected = ds_orig.clone();
    ds_plan
        .process_batch(
            &mut ds_expected,
            Direction::Forward,
            Normalization::Unnormalized,
        )
        .unwrap();

    let mut ds_shared = ctx.alloc_shared::<[f32; 4]>(2 * 1024).unwrap();
    for (dst, src) in ds_shared
        .as_mut_slice::<[f32; 4]>(2 * 1024)
        .iter_mut()
        .zip(ds_orig.iter())
    {
        let r = f64_to_ds(src.re);
        let im = f64_to_ds(src.im);
        *dst = [r[0], r[1], im[0], im[1]];
    }

    ds_plan
        .process_shared(
            &mut ds_shared,
            None,
            2,
            Direction::Forward,
            Normalization::Unnormalized,
        )
        .unwrap();

    let ds_got: Vec<Complex64> = ds_shared
        .as_slice::<[f32; 4]>(2 * 1024)
        .iter()
        .map(|&v| Complex64::new(ds_to_f64([v[0], v[1]]), ds_to_f64([v[2], v[3]])))
        .collect();
    assert!(rel_err_c64(&ds_got, &ds_expected) < 1e-13);

    // Zero-copy MetalFftPlan2D, MetalRfftPlan, MetalRfftPlan2D
    let p2d = MetalFftPlan2D::<f32>::new(32, 48).unwrap();
    let grid: Vec<Complex32> = (0..32 * 48)
        .map(|i| {
            Complex32::new(
                ((i as f64) * 0.23).sin() as f32,
                ((i as f64) * 0.41).cos() as f32,
            )
        })
        .collect();
    let grid_expected = p2d.forward(&grid).unwrap();

    let mut grid_shared = ctx.alloc_shared::<[f32; 2]>(32 * 48).unwrap();
    for (dst, src) in grid_shared
        .as_mut_slice::<[f32; 2]>(32 * 48)
        .iter_mut()
        .zip(grid.iter())
    {
        *dst = [src.re, src.im];
    }

    let mut p2d_scratch = ctx.alloc_shared_bytes(p2d.scratch_bytes(1)).unwrap();
    p2d.process_shared(
        &mut grid_shared,
        Some(&mut p2d_scratch),
        1,
        Direction::Forward,
        Normalization::Unnormalized,
    )
    .unwrap();

    let grid_got: Vec<Complex32> = grid_shared
        .as_slice::<[f32; 2]>(32 * 48)
        .iter()
        .map(|v| Complex32::new(v[0], v[1]))
        .collect();
    assert!(rel_err_c32(&grid_got, &grid_expected) < 1e-6);

    let r1d = MetalRfftPlan::<f32>::new(256).unwrap();
    let r_in: Vec<f32> = (0..256).map(|i| ((i as f64) * 0.29).sin() as f32).collect();
    let r_exp = r1d.forward(&r_in).unwrap();

    let mut r_work = ctx.alloc_shared::<f32>(256).unwrap();
    r_work.as_mut_slice::<f32>(256).copy_from_slice(&r_in);
    let mut r_spec = ctx.alloc_shared::<[f32; 2]>(r1d.spectrum_len()).unwrap();
    let r_sb = r1d.scratch_bytes(1);
    let mut r_scratch = (r_sb > 0).then(|| ctx.alloc_shared_bytes(r_sb).unwrap());

    r1d.forward_shared(&mut r_work, &mut r_spec, r_scratch.as_mut(), 1)
        .unwrap();

    let r_got: Vec<Complex32> = r_spec
        .as_slice::<[f32; 2]>(r1d.spectrum_len())
        .iter()
        .map(|v| Complex32::new(v[0], v[1]))
        .collect();
    assert!(rel_err_c32(&r_got, &r_exp) < 1e-6);

    let mut r_back = ctx.alloc_shared::<f32>(256).unwrap();
    r1d.inverse_shared(
        &r_spec,
        &mut r_back,
        r_scratch.as_mut(),
        1,
        Normalization::Normalized,
    )
    .unwrap();

    for (g, w) in r_back.as_slice::<f32>(256).iter().zip(r_in.iter()) {
        assert!((g - w).abs() < 1e-4);
    }

    let r2d = MetalRfftPlan2D::<f32>::new(24, 32).unwrap();
    let r2_in: Vec<f32> = (0..24 * 32)
        .map(|i| ((i as f64) * 0.19).cos() as f32)
        .collect();
    let r2_exp = r2d.forward(&r2_in).unwrap();

    let (_, sc2) = r2d.spectrum_shape();
    let mut r2_work = ctx.alloc_shared::<f32>(24 * 32).unwrap();
    r2_work.as_mut_slice::<f32>(24 * 32).copy_from_slice(&r2_in);
    let mut r2_spec = ctx.alloc_shared::<[f32; 2]>(24 * sc2).unwrap();
    let mut r2_scratch = ctx.alloc_shared_bytes(r2d.scratch_bytes(1)).unwrap();

    r2d.forward_shared(&mut r2_work, &mut r2_spec, Some(&mut r2_scratch), 1)
        .unwrap();

    let r2_got: Vec<Complex32> = r2_spec
        .as_slice::<[f32; 2]>(24 * sc2)
        .iter()
        .map(|v| Complex32::new(v[0], v[1]))
        .collect();
    assert!(rel_err_c32(&r2_got, &r2_exp) < 1e-6);

    let mut r2_back = ctx.alloc_shared::<f32>(24 * 32).unwrap();
    r2d.inverse_shared(
        &mut r2_spec,
        &mut r2_back,
        Some(&mut r2_scratch),
        1,
        Normalization::Normalized,
    )
    .unwrap();

    for (g, w) in r2_back.as_slice::<f32>(24 * 32).iter().zip(r2_in.iter()) {
        assert!((g - w).abs() < 1e-4);
    }
}

#[test]
fn metal_3d_dct_dst_and_convolver_match_cpu_in_f32_and_ds() {
    use furrier_core::{DctNorm, DctPlan, DctType, DstPlan, DstType, FftPlan3D, RfftPlan3D};
    use furrier_metal::{
        MetalConvolver, MetalDctPlan, MetalDstPlan, MetalFftPlan3D, MetalRfftPlan3D,
    };

    if require_or_skip_metal().is_none() {
        return;
    }

    let mut ws = MetalWorkspace::new().unwrap();

    // 1. 3D Complex & Real FFT in FP32 and Double-Single (pow2, mixed-radix, odd, degenerate)
    for &(d0, d1, d2) in &[(1usize, 8usize, 12usize), (4, 6, 8), (5, 7, 9), (6, 8, 15)] {
        let total = d0 * d1 * d2;
        let in_f64: Vec<Complex64> = (0..total)
            .map(|i| {
                let t = (i as f64) + 0.3;
                Complex64::new((t * 0.19).sin(), (t * 0.43).cos())
            })
            .collect();
        let in_f32: Vec<Complex32> = in_f64
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();

        let cpu3 = FftPlan3D::<f64>::new(d0, d1, d2).unwrap();
        let cpu3_fwd = cpu3.forward(&in_f64).unwrap();

        let gpu3_ds = MetalFftPlan3D::<f64>::new(d0, d1, d2).unwrap();
        let mut ds_buf = in_f64.clone();
        gpu3_ds
            .process_batch_with(
                &mut ds_buf,
                Direction::Forward,
                Normalization::Unnormalized,
                &mut ws,
            )
            .unwrap();
        assert!(
            rel_err_c64(&ds_buf, &cpu3_fwd) < 1e-11,
            "Metal DS 3D fwd ({d0}x{d1}x{d2})"
        );

        gpu3_ds
            .process_batch_with(
                &mut ds_buf,
                Direction::Inverse,
                Normalization::Normalized,
                &mut ws,
            )
            .unwrap();
        assert!(
            rel_err_c64(&ds_buf, &in_f64) < 1e-11,
            "Metal DS 3D rt ({d0}x{d1}x{d2})"
        );

        let gpu3_f32 = MetalFftPlan3D::<f32>::new(d0, d1, d2).unwrap();
        let cpu3_f32_fwd: Vec<Complex32> = cpu3_fwd
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        let f32_fwd = gpu3_f32.forward(&in_f32).unwrap();
        assert!(
            rel_err_c32(&f32_fwd, &cpu3_f32_fwd) < 1e-4,
            "Metal f32 3D fwd ({d0}x{d1}x{d2})"
        );

        let f32_rt = gpu3_f32.inverse_normalized(&f32_fwd).unwrap();
        assert!(
            rel_err_c32(&f32_rt, &in_f32) < 1e-4,
            "Metal f32 3D rt ({d0}x{d1}x{d2})"
        );

        // 3D RFFT / IRFFT (DS & f32)
        let real_f64: Vec<f64> = in_f64.iter().map(|z| z.re).collect();
        let real_f32: Vec<f32> = real_f64.iter().map(|&v| v as f32).collect();

        let cpur3 = RfftPlan3D::<f64>::new(d0, d1, d2).unwrap();
        let cpur3_fwd = cpur3.forward(&real_f64).unwrap();

        let gpur3_ds = MetalRfftPlan3D::<f64>::new(d0, d1, d2).unwrap();
        let gpur3_ds_fwd = gpur3_ds.forward(&real_f64).unwrap();
        assert!(
            rel_err_c64(&gpur3_ds_fwd, &cpur3_fwd) < 1e-11,
            "Metal DS 3D rfft ({d0}x{d1}x{d2})"
        );

        let gpur3_ds_rt = gpur3_ds.inverse_normalized(&gpur3_ds_fwd).unwrap();
        for (&g, &w) in gpur3_ds_rt.iter().zip(real_f64.iter()) {
            assert!((g - w).abs() < 1e-10, "Metal DS 3D irfft ({d0}x{d1}x{d2})");
        }

        let gpur3_f32 = MetalRfftPlan3D::<f32>::new(d0, d1, d2).unwrap();
        let gpur3_f32_fwd = gpur3_f32.forward(&real_f32).unwrap();
        let gpur3_f32_rt = gpur3_f32.inverse_normalized(&gpur3_f32_fwd).unwrap();
        for (&g, &w) in gpur3_f32_rt.iter().zip(real_f32.iter()) {
            assert!((g - w).abs() < 1e-4, "Metal f32 3D irfft ({d0}x{d1}x{d2})");
        }
    }

    // 2. GPU DCT-II / DCT-III & DST-II / DST-III (even, odd, prime, N=1; Unnormalized & Ortho; batched)
    for &n in &[1usize, 7, 16, 25, 64] {
        let batch = 4usize;
        let inp_f64: Vec<f64> = (0..batch * n)
            .map(|i| ((i as f64) * 0.27).sin() - 0.4 * ((i as f64) * 0.63).cos())
            .collect();
        let inp_f32: Vec<f32> = inp_f64.iter().map(|&v| v as f32).collect();

        for norm in [DctNorm::Unnormalized, DctNorm::Ortho] {
            for ty in [DctType::Type2, DctType::Type3] {
                let cpu = DctPlan::<f64>::new(n, ty, norm).unwrap();
                let mut cpu_out = vec![0.0_f64; batch * n];
                for (i, o) in inp_f64.chunks_exact(n).zip(cpu_out.chunks_exact_mut(n)) {
                    let y = cpu.process(i).unwrap();
                    o.copy_from_slice(&y);
                }

                let gpu_ds = MetalDctPlan::<f64>::new(n, ty, norm).unwrap();
                let mut ds_out = vec![0.0_f64; batch * n];
                gpu_ds
                    .process_batch_with(&inp_f64, &mut ds_out, &mut ws)
                    .unwrap();

                let max_ref = cpu_out.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs()));
                for (&g, &w) in ds_out.iter().zip(cpu_out.iter()) {
                    assert!(
                        (g - w).abs() <= 1e-10 * max_ref,
                        "Metal DS DCT {ty:?} {norm:?} n={n}: got={g}, want={w}"
                    );
                }

                let gpu_f32 = MetalDctPlan::<f32>::new(n, ty, norm).unwrap();
                let mut f32_out = vec![0.0_f32; batch * n];
                gpu_f32
                    .process_batch_with(&inp_f32, &mut f32_out, &mut ws)
                    .unwrap();
                for (&g, &w) in f32_out.iter().zip(cpu_out.iter()) {
                    assert!(
                        ((g as f64) - w).abs() <= 2e-4 * max_ref,
                        "Metal f32 DCT {ty:?} {norm:?} n={n}: got={g}, want={w}"
                    );
                }
            }

            for ty in [DstType::Type2, DstType::Type3] {
                let cpu = DstPlan::<f64>::new(n, ty, norm).unwrap();
                let mut cpu_out = vec![0.0_f64; batch * n];
                for (i, o) in inp_f64.chunks_exact(n).zip(cpu_out.chunks_exact_mut(n)) {
                    let y = cpu.process(i).unwrap();
                    o.copy_from_slice(&y);
                }

                let gpu_ds = MetalDstPlan::<f64>::new(n, ty, norm).unwrap();
                let mut ds_out = vec![0.0_f64; batch * n];
                gpu_ds
                    .process_batch_with(&inp_f64, &mut ds_out, &mut ws)
                    .unwrap();

                let max_ref = cpu_out.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs()));
                for (&g, &w) in ds_out.iter().zip(cpu_out.iter()) {
                    assert!(
                        (g - w).abs() <= 1e-10 * max_ref,
                        "Metal DS DST {ty:?} {norm:?} n={n}: got={g}, want={w}"
                    );
                }

                let gpu_f32 = MetalDstPlan::<f32>::new(n, ty, norm).unwrap();
                let mut f32_out = vec![0.0_f32; batch * n];
                gpu_f32
                    .process_batch_with(&inp_f32, &mut f32_out, &mut ws)
                    .unwrap();
                for (&g, &w) in f32_out.iter().zip(cpu_out.iter()) {
                    assert!(
                        ((g as f64) - w).abs() <= 2e-4 * max_ref,
                        "Metal f32 DST {ty:?} {norm:?} n={n}: got={g}, want={w}"
                    );
                }
            }
        }
    }

    // 3. GPU Batched Convolver & Correlator (DS & f32) against exact direct sum oracles
    let sig_len = 53usize;
    let ker_len = 19usize;
    let out_len = sig_len + ker_len - 1;
    let batch = 5usize;

    let ker_f64: Vec<f64> = (0..ker_len)
        .map(|i| (-0.12 * (i as f64)).exp() * ((i as f64) * 0.5).cos())
        .collect();
    let ker_f32: Vec<f32> = ker_f64.iter().map(|&v| v as f32).collect();
    let sigs_f64: Vec<f64> = (0..batch * sig_len)
        .map(|i| ((i as f64) * 0.21).sin() + 0.5 * ((i as f64) * 0.57).cos())
        .collect();
    let sigs_f32: Vec<f32> = sigs_f64.iter().map(|&v| v as f32).collect();

    let conv_ds = MetalConvolver::<f64>::new(sig_len, &ker_f64).unwrap();
    let mut ds_conv = vec![0.0_f64; batch * out_len];
    conv_ds
        .convolve_batch_with(&sigs_f64, &mut ds_conv, &mut ws)
        .unwrap();

    let mut ds_corr = vec![0.0_f64; batch * out_len];
    conv_ds
        .correlate_batch_with(&sigs_f64, &mut ds_corr, &mut ws)
        .unwrap();

    let conv_f32 = MetalConvolver::<f32>::new(sig_len, &ker_f32).unwrap();
    let mut f32_conv = vec![0.0_f32; batch * out_len];
    conv_f32
        .convolve_batch_with(&sigs_f32, &mut f32_conv, &mut ws)
        .unwrap();

    for b in 0..batch {
        let s = &sigs_f64[b * sig_len..(b + 1) * sig_len];
        for n in 0..out_len {
            let mut exact_conv = 0.0_f64;
            let mut exact_corr = 0.0_f64;
            for k in 0..ker_len {
                if n >= k && n - k < sig_len {
                    exact_conv += s[n - k] * ker_f64[k];
                    exact_corr += s[n - k] * ker_f64[ker_len - 1 - k];
                }
            }

            assert!((ds_conv[b * out_len + n] - exact_conv).abs() < 1e-10);
            assert!((ds_corr[b * out_len + n] - exact_corr).abs() < 1e-10);
            assert!(((f32_conv[b * out_len + n] as f64) - exact_conv).abs() < 1e-4);
        }
    }

    // 4. Zero-copy `SharedMetalBuffer` paths on `MetalDctPlan` (Type2/Type3) and `MetalConvolver`
    let ctx = conv_f32.context();
    let dct_s = MetalDctPlan::<f32>::new(32, DctType::Type2, DctNorm::Ortho).unwrap();
    let idct_s = MetalDctPlan::<f32>::new(32, DctType::Type3, DctNorm::Ortho).unwrap();
    let dct_in: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.31).sin()).collect();

    let mut d_in = ctx.alloc_shared::<f32>(64).unwrap();
    d_in.as_mut_slice::<f32>(64).copy_from_slice(&dct_in);
    let mut d_mid = ctx.alloc_shared::<f32>(64).unwrap();
    let mut d_out = ctx.alloc_shared::<f32>(64).unwrap();
    let mut d_scr = ctx
        .alloc_shared_bytes(dct_s.scratch_bytes(2).max(idct_s.scratch_bytes(2)))
        .unwrap();

    dct_s
        .process_shared(&d_in, &mut d_mid, &mut d_scr, 2)
        .unwrap();
    idct_s
        .process_shared(&d_mid, &mut d_out, &mut d_scr, 2)
        .unwrap();

    for (&g, &w) in d_out.as_slice::<f32>(64).iter().zip(dct_in.iter()) {
        assert!((g - w).abs() < 1e-4, "MetalDctPlan shared rt: {g} vs {w}");
    }

    let nfft = conv_f32.nfft();
    let mut c_io = ctx.alloc_shared::<f32>(batch * nfft).unwrap();
    {
        let dst = c_io.as_mut_slice::<f32>(batch * nfft);
        dst.fill(0.0);
        for b in 0..batch {
            dst[b * nfft..b * nfft + sig_len]
                .copy_from_slice(&sigs_f32[b * sig_len..(b + 1) * sig_len]);
        }
    }
    let mut c_scr = ctx
        .alloc_shared_bytes(conv_f32.scratch_bytes(batch).max(16))
        .unwrap();
    conv_f32
        .convolve_shared(&mut c_io, &mut c_scr, batch)
        .unwrap();
    let c_got = c_io.as_slice::<f32>(batch * nfft);
    for b in 0..batch {
        for n in 0..out_len {
            assert!((c_got[b * nfft + n] - f32_conv[b * out_len + n]).abs() < 1e-5);
        }
    }
}

#[test]
fn metal_dct_dst_all_types_2d_and_spectral_match_cpu() {
    use furrier_core::{
        DctNorm, DctPlan, DctPlan2D, DctType, DstPlan, DstPlan2D, DstType, RfftPlan,
    };
    use furrier_metal::{
        MetalDctPlan, MetalDctPlan2D, MetalDstPlan, MetalDstPlan2D, MetalStftPlan, MetalWelchPlan,
    };

    let Some(ctx) = require_or_skip_metal() else {
        return;
    };

    let mut ws = MetalWorkspace::with_context(ctx);

    // 1. 1D DCT & DST Types I–IV (even, odd, and N=1 where valid) in DS and FP32
    for &n in &[2usize, 15, 16, 33, 64] {
        let batch = 3usize;
        let inp_f64: Vec<f64> = (0..batch * n)
            .map(|i| ((i as f64) * 0.27).sin() - 0.35 * ((i as f64) * 0.61).cos())
            .collect();
        let inp_f32: Vec<f32> = inp_f64.iter().map(|&v| v as f32).collect();

        for &ty in &[
            DctType::Type1,
            DctType::Type2,
            DctType::Type3,
            DctType::Type4,
        ] {
            for &norm in &[DctNorm::Unnormalized, DctNorm::Ortho] {
                let cpu = DctPlan::<f64>::new(n, ty, norm).unwrap();
                let mut cpu_out = Vec::with_capacity(batch * n);
                for chunk in inp_f64.chunks_exact(n) {
                    cpu_out.extend(cpu.process(chunk).unwrap());
                }

                let gpu_ds = MetalDctPlan::<f64>::new(n, ty, norm).unwrap();
                let mut ds_out = vec![0.0_f64; batch * n];
                gpu_ds
                    .process_batch_with(&inp_f64, &mut ds_out, &mut ws)
                    .unwrap();

                let max_ref = cpu_out.iter().fold(1.0_f64, |a, &v| a.max(v.abs()));
                for (&g, &w) in ds_out.iter().zip(cpu_out.iter()) {
                    assert!(
                        (g - w).abs() <= 1e-10 * max_ref,
                        "Metal DS DCT {ty:?} {norm:?} n={n}: got={g}, want={w}"
                    );
                }

                let gpu_f32 = MetalDctPlan::<f32>::new(n, ty, norm).unwrap();
                let mut f32_out = vec![0.0_f32; batch * n];
                gpu_f32
                    .process_batch_with(&inp_f32, &mut f32_out, &mut ws)
                    .unwrap();

                for (&g, &w) in f32_out.iter().zip(cpu_out.iter()) {
                    assert!(
                        ((g as f64) - w).abs() <= 3e-4 * max_ref,
                        "Metal f32 DCT {ty:?} {norm:?} n={n}: got={g}, want={w}"
                    );
                }
            }
        }

        for &ty in &[
            DstType::Type1,
            DstType::Type2,
            DstType::Type3,
            DstType::Type4,
        ] {
            for &norm in &[DctNorm::Unnormalized, DctNorm::Ortho] {
                let cpu = DstPlan::<f64>::new(n, ty, norm).unwrap();
                let mut cpu_out = Vec::with_capacity(batch * n);
                for chunk in inp_f64.chunks_exact(n) {
                    cpu_out.extend(cpu.process(chunk).unwrap());
                }

                let gpu_ds = MetalDstPlan::<f64>::new(n, ty, norm).unwrap();
                let mut ds_out = vec![0.0_f64; batch * n];
                gpu_ds
                    .process_batch_with(&inp_f64, &mut ds_out, &mut ws)
                    .unwrap();

                let max_ref = cpu_out.iter().fold(1.0_f64, |a, &v| a.max(v.abs()));
                for (&g, &w) in ds_out.iter().zip(cpu_out.iter()) {
                    assert!(
                        (g - w).abs() <= 1e-10 * max_ref,
                        "Metal DS DST {ty:?} {norm:?} n={n}: got={g}, want={w}"
                    );
                }

                let gpu_f32 = MetalDstPlan::<f32>::new(n, ty, norm).unwrap();
                let mut f32_out = vec![0.0_f32; batch * n];
                gpu_f32
                    .process_batch_with(&inp_f32, &mut f32_out, &mut ws)
                    .unwrap();

                for (&g, &w) in f32_out.iter().zip(cpu_out.iter()) {
                    assert!(
                        ((g as f64) - w).abs() <= 3e-4 * max_ref,
                        "Metal f32 DST {ty:?} {norm:?} n={n}: got={g}, want={w}"
                    );
                }
            }
        }
    }

    // Also verify N=1 for DST-I and DCT/DST-IV
    for &norm in &[DctNorm::Unnormalized, DctNorm::Ortho] {
        let cpu_dct4 = DctPlan::<f64>::new(1, DctType::Type4, norm).unwrap();
        let gpu_dct4 = MetalDctPlan::<f64>::new(1, DctType::Type4, norm).unwrap();
        assert!(
            (gpu_dct4.process(&[2.5]).unwrap()[0] - cpu_dct4.process(&[2.5]).unwrap()[0]).abs()
                < 1e-11
        );

        let cpu_dst1 = DstPlan::<f64>::new(1, DstType::Type1, norm).unwrap();
        let gpu_dst1 = MetalDstPlan::<f64>::new(1, DstType::Type1, norm).unwrap();
        assert!(
            (gpu_dst1.process(&[2.5]).unwrap()[0] - cpu_dst1.process(&[2.5]).unwrap()[0]).abs()
                < 1e-11
        );
    }

    // 2. 2D DCT & DST (Types I–IV, rectangular grids, batched & zero-copy shared)
    for &(rows, cols) in &[(15usize, 17usize), (24, 32)] {
        let grid_len = rows * cols;
        let batch = 2usize;
        let inp_f64: Vec<f64> = (0..batch * grid_len)
            .map(|i| ((i as f64) * 0.19).cos() + 0.4 * ((i as f64) * 0.47).sin())
            .collect();
        let inp_f32: Vec<f32> = inp_f64.iter().map(|&v| v as f32).collect();

        for &ty in &[
            DctType::Type1,
            DctType::Type2,
            DctType::Type3,
            DctType::Type4,
        ] {
            let cpu = DctPlan2D::<f64>::new(rows, cols, ty, DctNorm::Ortho).unwrap();
            let mut cpu_out = Vec::with_capacity(batch * grid_len);
            for chunk in inp_f64.chunks_exact(grid_len) {
                cpu_out.extend(cpu.process(chunk).unwrap());
            }

            let gpu_ds = MetalDctPlan2D::<f64>::new(rows, cols, ty, DctNorm::Ortho).unwrap();
            let mut ds_out = vec![0.0_f64; batch * grid_len];
            gpu_ds
                .process_batch_with(&inp_f64, &mut ds_out, &mut ws)
                .unwrap();

            let max_ref = cpu_out.iter().fold(1.0_f64, |a, &v| a.max(v.abs()));
            for (&g, &w) in ds_out.iter().zip(cpu_out.iter()) {
                assert!(
                    (g - w).abs() <= 1e-10 * max_ref,
                    "Metal DS 2D DCT {ty:?} ({rows}x{cols}): got={g}, want={w}"
                );
            }

            let gpu_f32 = MetalDctPlan2D::<f32>::new(rows, cols, ty, DctNorm::Ortho).unwrap();
            let mut s_in = ctx.alloc_shared::<f32>(batch * grid_len).unwrap();
            s_in.as_mut_slice::<f32>(batch * grid_len)
                .copy_from_slice(&inp_f32);
            let mut s_out = ctx.alloc_shared::<f32>(batch * grid_len).unwrap();
            let mut s_scr = ctx
                .alloc_shared_bytes(gpu_f32.scratch_bytes(batch))
                .unwrap();
            gpu_f32
                .process_shared(&s_in, &mut s_out, &mut s_scr, batch)
                .unwrap();

            for (&g, &w) in s_out
                .as_slice::<f32>(batch * grid_len)
                .iter()
                .zip(cpu_out.iter())
            {
                assert!(
                    ((g as f64) - w).abs() <= 4e-4 * max_ref,
                    "Metal f32 shared 2D DCT {ty:?} ({rows}x{cols}): got={g}, want={w}"
                );
            }
        }

        for &ty in &[DstType::Type1, DstType::Type4] {
            let cpu = DstPlan2D::<f64>::new(rows, cols, ty, DctNorm::Ortho).unwrap();
            let cpu_out = cpu.process(&inp_f64[..grid_len]).unwrap();
            let gpu_ds = MetalDstPlan2D::<f64>::new(rows, cols, ty, DctNorm::Ortho).unwrap();
            let ds_out = gpu_ds.process(&inp_f64[..grid_len]).unwrap();

            let max_ref = cpu_out.iter().fold(1.0_f64, |a, &v| a.max(v.abs()));
            for (&g, &w) in ds_out.iter().zip(cpu_out.iter()) {
                assert!(
                    (g - w).abs() <= 1e-10 * max_ref,
                    "Metal DS 2D DST {ty:?} ({rows}x{cols}): got={g}, want={w}"
                );
            }
        }
    }

    // 3. GPU Batched STFT (centered + zero-padded + uncentered) in DS & FP32
    let win_len = 48usize;
    let hop = 16usize;
    let nfft = 64usize;
    let sig_len = 200usize;
    let batch = 2usize;

    let win_f64: Vec<f64> = (0..win_len)
        .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * (i as f64) / (win_len as f64)).cos())
        .collect();
    let win_f32: Vec<f32> = win_f64.iter().map(|&v| v as f32).collect();
    let sigs_f64: Vec<f64> = (0..batch * sig_len)
        .map(|i| ((i as f64) * 0.23).sin() + 0.6 * ((i as f64) * 0.71).cos())
        .collect();
    let sigs_f32: Vec<f32> = sigs_f64.iter().map(|&v| v as f32).collect();

    let cpu_rfft = RfftPlan::<f64>::new(nfft).unwrap();

    for center in [true, false] {
        let stft_ds = MetalStftPlan::<f64>::new(&win_f64, hop, nfft, center).unwrap();
        let stft_f32 = MetalStftPlan::<f32>::new(&win_f32, hop, nfft, center).unwrap();
        let nf = stft_ds.frame_count(sig_len);
        let fb = stft_ds.freq_bins();
        let pad = if center { win_len / 2 } else { 0 };

        let mut ds_frames = vec![Complex64::new(0.0, 0.0); batch * nf * fb];
        stft_ds
            .stft_batch_with(&sigs_f64, &mut ds_frames, sig_len, &mut ws)
            .unwrap();

        let mut f32_frames = vec![Complex32::new(0.0, 0.0); batch * nf * fb];
        stft_f32
            .stft_batch_with(&sigs_f32, &mut f32_frames, sig_len, &mut ws)
            .unwrap();

        for b in 0..batch {
            let s = &sigs_f64[b * sig_len..(b + 1) * sig_len];
            for f in 0..nf {
                let mut frame = vec![0.0_f64; nfft];
                for i in 0..win_len {
                    let p_idx = f * hop + i;
                    if p_idx >= pad && (p_idx - pad) < sig_len {
                        frame[i] = s[p_idx - pad] * win_f64[i];
                    }
                }
                let want = cpu_rfft.forward(&frame).unwrap();
                let off = (b * nf + f) * fb;
                assert!(
                    rel_err_c64(&ds_frames[off..off + fb], &want) < 1e-11,
                    "Metal DS STFT center={center} b={b} f={f}"
                );
                let want_f32: Vec<Complex32> = want
                    .iter()
                    .map(|z| Complex32::new(z.re as f32, z.im as f32))
                    .collect();
                assert!(
                    rel_err_c32(&f32_frames[off..off + fb], &want_f32) < 1e-4,
                    "Metal f32 STFT center={center} b={b} f={f}"
                );
            }
        }
    }

    // 4. GPU Batched Welch PSD (detrend_mean, one-sided/two-sided, density/power) + shared path
    let fs = 1024.0_f64;
    let w_seg = 64usize;
    let w_ov = 32usize;
    let w_nfft = 128usize;
    let w_win_f64: Vec<f64> = (0..w_seg)
        .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * (i as f64) / (w_seg as f64)).cos())
        .collect();
    let w_win_f32: Vec<f32> = w_win_f64.iter().map(|&v| v as f32).collect();
    let w_sig_f64: Vec<f64> = (0..batch * 512)
        .map(|i| 2.5 + 1.4 * (std::f64::consts::TAU * 64.0 * (i as f64) / fs).cos())
        .collect();
    let w_sig_f32: Vec<f32> = w_sig_f64.iter().map(|&v| v as f32).collect();

    for detrend_mean in [false, true] {
        for one_sided in [true, false] {
            let welch_ds =
                MetalWelchPlan::<f64>::new(&w_win_f64, w_ov, w_nfft, detrend_mean, one_sided)
                    .unwrap();
            let welch_f32 =
                MetalWelchPlan::<f32>::new(&w_win_f32, w_ov, w_nfft, detrend_mean, one_sided)
                    .unwrap();
            let bins = welch_ds.bins();

            let mut ds_psd = vec![0.0_f64; batch * bins];
            welch_ds
                .psd_batch_with(&w_sig_f64, &mut ds_psd, 512, fs, true, &mut ws)
                .unwrap();

            // Shared zero-copy FP32 Welch check
            let mut s_sig = ctx.alloc_shared::<f32>(batch * 512).unwrap();
            s_sig
                .as_mut_slice::<f32>(batch * 512)
                .copy_from_slice(&w_sig_f32);
            let mut s_out = ctx.alloc_shared::<f32>(batch * bins).unwrap();
            let mut s_scr = ctx
                .alloc_shared_bytes(welch_f32.scratch_bytes(512, batch))
                .unwrap();
            welch_f32
                .psd_shared(&s_sig, &mut s_out, &mut s_scr, 512, batch, fs as f32, true)
                .unwrap();

            // Exact CPU Welch reference
            let cpu_w_rfft = RfftPlan::<f64>::new(w_nfft).unwrap();
            let n_segs = welch_ds.segment_count(512);
            let step = w_seg - w_ov;
            let norm = fs * welch_ds.window_power_sum() * (n_segs as f64);

            for b in 0..batch {
                let s = &w_sig_f64[b * 512..(b + 1) * 512];
                let mut ref_bins = vec![0.0_f64; bins];
                for seg in 0..n_segs {
                    let slice = &s[seg * step..seg * step + w_seg];
                    let mean = if detrend_mean {
                        slice.iter().sum::<f64>() / (w_seg as f64)
                    } else {
                        0.0
                    };
                    let mut buf = vec![0.0_f64; w_nfft];
                    for i in 0..w_seg {
                        buf[i] = (slice[i] - mean) * w_win_f64[i];
                    }
                    let spec = cpu_w_rfft.forward(&buf).unwrap();
                    for (k, bin_slot) in ref_bins.iter_mut().enumerate() {
                        let sk = if k < spec.len() { k } else { w_nfft - k };
                        let p = spec[sk].re * spec[sk].re + spec[sk].im * spec[sk].im;
                        let factor = if one_sided && k > 0 && k < spec.len() - 1 {
                            2.0
                        } else {
                            1.0
                        };
                        *bin_slot += p * factor / norm;
                    }
                }

                let max_ref = ref_bins.iter().fold(1.0_f64, |a, &v| a.max(v));
                let got_f32 = &s_out.as_slice::<f32>(batch * bins)[b * bins..(b + 1) * bins];
                for k in 0..bins {
                    assert!(
                        (ds_psd[b * bins + k] - ref_bins[k]).abs() <= 1e-10 * max_ref,
                        "Metal DS Welch detrend={detrend_mean} one_sided={one_sided} b={b} k={k}"
                    );
                    assert!(
                        ((got_f32[k] as f64) - ref_bins[k]).abs() <= 2e-4 * max_ref,
                        "Metal f32 shared Welch detrend={detrend_mean} one_sided={one_sided} b={b} k={k}"
                    );
                }
            }
        }
    }
}

#[test]
fn metal_radix16_sram_f32_parity_sub_1e6_c2c_and_rfft() {
    if require_or_skip_metal().is_none() {
        return;
    }

    let mut ws = MetalWorkspace::new().unwrap();
    let batch = 4usize;

    // C2C radix-16 SRAM lengths (`256 = 16^2`, `1024 = 16^2*4`, `2048 = 16^2*8`, `4096 = 16^3`).
    for &n in &[256usize, 1024, 2048, 4096] {
        let gpu = MetalFftPlan::<f32>::new(n).unwrap();
        assert_eq!(gpu.scratch_bytes(batch), 0);

        let cpu64 = FftPlan::<f64>::new(n).unwrap();
        let input_f32: Vec<Complex32> = (0..batch * n)
            .map(|i| {
                let t = (i as f64) * 0.013 + 0.5;
                Complex32::new(
                    (t.sin() + 0.35 * (2.3 * t).cos()) as f32,
                    (0.7 * (1.7 * t).cos() - 0.25 * (3.1 * t).sin()) as f32,
                )
            })
            .collect();

        let mut fwd = input_f32.clone();
        gpu.process_batch_with(
            &mut fwd,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut ws,
        )
        .unwrap();

        let mut cpu_fwd: Vec<Complex32> = Vec::with_capacity(batch * n);
        for b in 0..batch {
            let mut row: Vec<Complex64> = input_f32[b * n..(b + 1) * n]
                .iter()
                .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
                .collect();
            cpu64.forward_in_place(&mut row).unwrap();
            cpu_fwd.extend(
                row.into_iter()
                    .map(|z| Complex32::new(z.re as f32, z.im as f32)),
            );
        }

        let err_fwd = rel_err_c32(&fwd, &cpu_fwd);
        assert!(
            err_fwd < 1e-6,
            "Metal radix-16 C2C forward parity n={n}: rel_err={err_fwd:e}"
        );

        let mut back = fwd.clone();
        gpu.process_batch_with(
            &mut back,
            Direction::Inverse,
            Normalization::Normalized,
            &mut ws,
        )
        .unwrap();
        let err_rt = rel_err_c32(&back, &input_f32);
        assert!(
            err_rt < 1e-6,
            "Metal radix-16 C2C roundtrip parity n={n}: rel_err={err_rt:e}"
        );
    }

    // Fused RFFT/IRFFT using radix-16 half-length SRAM stages (`half = 256, 1024, 2048, 4096`).
    for &n in &[512usize, 2048, 4096, 8192] {
        let gpu = MetalRfftPlan::<f32>::new(n).unwrap();
        assert_eq!(gpu.scratch_bytes(batch), 0);

        let cpu64 = RfftPlan::<f64>::new(n).unwrap();
        let input_f32: Vec<f32> = (0..batch * n)
            .map(|i| {
                let t = (i as f64) * 0.017 + 0.3;
                (t.sin() - 0.4 * (2.7 * t).cos()) as f32
            })
            .collect();

        let spec_len = gpu.spectrum_len();
        let mut spec = vec![Complex32::new(0.0, 0.0); batch * spec_len];
        gpu.forward_batch_with(&input_f32, &mut spec, &mut ws)
            .unwrap();

        let mut cpu_spec = Vec::with_capacity(batch * spec_len);
        for b in 0..batch {
            let row: Vec<f64> = input_f32[b * n..(b + 1) * n]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let s64 = cpu64.forward(&row).unwrap();
            cpu_spec.extend(
                s64.into_iter()
                    .map(|z| Complex32::new(z.re as f32, z.im as f32)),
            );
        }

        let err_fwd = rel_err_c32(&spec, &cpu_spec);
        assert!(
            err_fwd < 1e-6,
            "Metal radix-16 RFFT forward parity n={n}: rel_err={err_fwd:e}"
        );

        let mut back = vec![0.0_f32; batch * n];
        gpu.inverse_batch_with(&spec, &mut back, Normalization::Normalized, &mut ws)
            .unwrap();
        let norm_in = input_f32
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt()
            .max(1.0);
        let err_rt = back
            .iter()
            .zip(input_f32.iter())
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum::<f64>()
            .sqrt()
            / norm_in;
        assert!(
            err_rt < 1e-6,
            "Metal radix-16 IRFFT roundtrip parity n={n}: rel_err={err_rt:e}"
        );
    }
}
