//! Live AMD HIP GPU (`gfx1201`) and `CAULDRUN_DISABLE_HIP=1` verification suite for `furrier-hip`.
//!
//! Validates Ergün FFT accuracy, 1D/2D/3D complex & real transforms (`FP32`, ~48-bit `ds_float2`,
//! and native `FP64`), `HipConvolver`, `HipStftPlan`, `HipWelchPlan`, `HipTorusPlan`/`Nd`,
//! `HipApftPlan`, and `HipNufftPlan1D/2D/3D` against exact CPU reference oracles.

use std::sync::RwLock;

use broomstick_complex::{Complex32, Complex64};
use furrier_core::{
    DctNorm, DctPlan, DctPlan2D, DctType, Direction, DstPlan, DstPlan2D, DstType, FftPlan,
    FftPlan2D, FftPlan3D, Normalization, RfftPlan, RfftPlan2D, RfftPlan3D, nufft3d1, nufft3d2,
};
use furrier_hip::{
    HipApftPlan, HipContext, HipConvolver, HipDctPlan, HipDctPlan2D, HipDstPlan, HipDstPlan2D,
    HipError, HipFftError, HipFftGraph, HipFftPlan, HipFftPlan2D, HipFftPlan3D, HipFftPlanF16,
    HipFftPrecision, HipGraphScratch, HipNufftPlan1D, HipNufftPlan2D, HipNufftPlan3D, HipRfftPlan,
    HipRfftPlan2D, HipRfftPlan3D, HipStftPlan, HipTorusPlan, HipTorusPlanNd, HipWelchPlan,
    HipWorkspace, complex32_to_f16_bits, f16_bits_to_complex32, f16_bits_to_f32, f32_to_f16_bits,
    hip_disabled_by_env,
};
use furrier_spectral::{
    ConvolveMode, Detrend, FftConvolver, RealTorusPlan, RealTorusPlanNd, SpectrumScaling,
    SpectrumSides, StftOptions, StftPlan, TorusConfig, TorusConfigNd, TorusTruncation,
    WelchOptions, WelchPlan, Window,
};

fn deterministic_complex64(n: usize, seed: u64) -> Vec<Complex64> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let a = (((s >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0;
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let b = (((s >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0;
            Complex64::new(a, b)
        })
        .collect()
}

fn deterministic_real64(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (((s >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
        })
        .collect()
}

fn rel_l2_c64(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let dr = x.re - y.re;
        let di = x.im - y.im;
        num += dr * dr + di * di;
        den += y.re * y.re + y.im * y.im;
    }
    (num / den.max(1e-30)).sqrt()
}

fn rel_l2_c32(a: &[Complex32], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let dr = (x.re as f64) - y.re;
        let di = (x.im as f64) - y.im;
        num += dr * dr + di * di;
        den += y.re * y.re + y.im * y.im;
    }
    (num / den.max(1e-30)).sqrt()
}

fn rel_l2_f64(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        num += d * d;
        den += y * y;
    }
    (num / den.max(1e-30)).sqrt()
}

/// Serializes HIP stream graph capture against concurrent test-thread `hipMemset` zero-init.
static GPU_CAPTURE_RW: RwLock<()> = RwLock::new(());

fn require_hip() -> Option<&'static HipContext> {
    if hip_disabled_by_env() {
        assert!(HipContext::global().is_none());
        assert!(matches!(
            HipFftPlan::<f64>::new(16),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        return None;
    }
    HipContext::global()
}

#[test]
fn hip_1d_fft_accuracy_all_strategies_and_precisions() {
    let _g = GPU_CAPTURE_RW.read().unwrap();
    let Some(ctx) = require_hip() else {
        return;
    };
    let mut ws = HipWorkspace::with_context(ctx).expect("workspace");

    // Covers Trivial, LDS mixed-radix, Stockham (pow2 & 7-smooth), 4-step composite, and Bluestein primes.
    let lengths = [
        1, 2, 7, 11, 12, 16, 22, 30, 37, 64, 66, 105, 127, 143, 256, 257, 720, 1024, 2048, 3600,
        4096, 16384,
    ];

    for &n in &lengths {
        let input = deterministic_complex64(n, n as u64 + 17);
        let cpu = FftPlan::<f64>::new(n).expect("cpu plan");
        let mut cpu_fwd = input.clone();
        cpu.forward_in_place(&mut cpu_fwd).expect("cpu fwd");

        // 1. f32 (FP32)
        let plan_f32 = HipFftPlan::<f32>::new(n).expect("hip f32 plan");
        let mut gpu_f32: Vec<Complex32> = input
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        plan_f32
            .forward_with(&mut gpu_f32, &mut ws)
            .expect("f32 fwd");
        let err_f32 = rel_l2_c32(&gpu_f32, &cpu_fwd);
        assert!(err_f32 < 2e-5, "f32 1D FFT len={n}: rel_l2={err_f32:.3e}");
        plan_f32
            .inverse_normalized_with(&mut gpu_f32, &mut ws)
            .expect("f32 inv");
        let rt_f32 = rel_l2_c32(&gpu_f32, &input);
        assert!(
            rt_f32 < 2e-5,
            "f32 1D round-trip len={n}: rel_l2={rt_f32:.3e}"
        );

        // 2. f64 Auto (ds_float2 on RDNA 4, native FP64 on CDNA)
        let plan_ds = HipFftPlan::<f64>::new(n).expect("hip ds plan");
        if !ctx.prefers_native_fp64() {
            assert!(plan_ds.uses_double_single());
        }
        let mut gpu_ds = input.clone();
        plan_ds.forward_with(&mut gpu_ds, &mut ws).expect("ds fwd");
        let err_ds = rel_l2_c64(&gpu_ds, &cpu_fwd);
        assert!(
            err_ds < 1e-11,
            "ds_float2 1D FFT len={n}: rel_l2={err_ds:.3e}"
        );
        plan_ds
            .inverse_normalized_with(&mut gpu_ds, &mut ws)
            .expect("ds inv");
        let rt_ds = rel_l2_c64(&gpu_ds, &input);
        assert!(
            rt_ds < 1e-11,
            "ds_float2 1D round-trip len={n}: rel_l2={rt_ds:.3e}"
        );

        // 3. Explicit NativeFp64 on selected lengths covering every code path.
        if matches!(n, 16 | 37 | 66 | 256 | 2048 | 4096) {
            let plan_f64 = HipFftPlan::<f64>::with_precision(n, HipFftPrecision::NativeFp64)
                .expect("f64 plan");
            assert!(plan_f64.uses_native_fp64());
            let mut gpu_f64 = input.clone();
            plan_f64
                .forward_with(&mut gpu_f64, &mut ws)
                .expect("f64 fwd");
            let err_f64 = rel_l2_c64(&gpu_f64, &cpu_fwd);
            assert!(
                err_f64 < 1e-13,
                "native f64 1D FFT len={n}: rel_l2={err_f64:.3e}"
            );
        }
    }
}

#[test]
fn hip_1d_ergun_identities_and_batched_fft() {
    let _g = GPU_CAPTURE_RW.read().unwrap();
    let Some(ctx) = require_hip() else {
        return;
    };
    let mut ws = HipWorkspace::with_context(ctx).expect("workspace");

    // Ergün checks: linearity, impulse -> constant 1, circular shift -> phase ramp.
    for &n in &[128usize, 375, 509, 2048] {
        let plan = HipFftPlan::<f64>::new(n).expect("plan");
        let x = deterministic_complex64(n, 101 + n as u64);
        let y = deterministic_complex64(n, 202 + n as u64);
        let alpha = Complex64::new(0.73, -0.41);
        let beta = Complex64::new(-0.29, 0.88);

        let mut fx = x.clone();
        let mut fy = y.clone();
        let mut fxy: Vec<Complex64> = x
            .iter()
            .zip(y.iter())
            .map(|(&a, &b)| alpha * a + beta * b)
            .collect();
        plan.forward_with(&mut fx, &mut ws).unwrap();
        plan.forward_with(&mut fy, &mut ws).unwrap();
        plan.forward_with(&mut fxy, &mut ws).unwrap();

        let expected_lin: Vec<Complex64> = fx
            .iter()
            .zip(fy.iter())
            .map(|(&a, &b)| alpha * a + beta * b)
            .collect();
        let lin_err = rel_l2_c64(&fxy, &expected_lin);
        assert!(lin_err < 1e-11, "Ergün linearity len={n}: {lin_err:.3e}");

        // Impulse
        let mut imp = vec![Complex64::new(0.0, 0.0); n];
        imp[0] = Complex64::new(1.0, 0.0);
        plan.forward_with(&mut imp, &mut ws).unwrap();
        let ones = vec![Complex64::new(1.0, 0.0); n];
        assert!(rel_l2_c64(&imp, &ones) < 1e-12);

        // Shift by 1: F(shift(x))[k] == exp(-i 2pi k / n) * F(x)[k]
        let mut shifted = vec![Complex64::new(0.0, 0.0); n];
        for i in 0..n {
            shifted[(i + 1) % n] = x[i];
        }
        plan.forward_with(&mut shifted, &mut ws).unwrap();
        let expected_shift: Vec<Complex64> = fx
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                let ang = -std::f64::consts::TAU * (k as f64) / (n as f64);
                let (s, c) = ang.sin_cos();
                v * Complex64::new(c, s)
            })
            .collect();
        let shift_err = rel_l2_c64(&shifted, &expected_shift);
        assert!(shift_err < 1e-11, "Ergün shift len={n}: {shift_err:.3e}");
    }

    // Batched 1D FFT parity
    let batch = 16;
    let n = 512;
    let plan = HipFftPlan::<f64>::new(n).unwrap();
    let cpu = FftPlan::<f64>::new(n).unwrap();
    let mut batch_gpu = deterministic_complex64(batch * n, 999);
    let mut batch_cpu = batch_gpu.clone();
    plan.forward_batch_with(&mut batch_gpu, &mut ws).unwrap();
    for b in 0..batch {
        cpu.forward_in_place(&mut batch_cpu[b * n..(b + 1) * n])
            .unwrap();
    }
    assert!(rel_l2_c64(&batch_gpu, &batch_cpu) < 1e-11);
}

#[test]
fn hip_rfft_1d_2d_3d_and_complex_2d_3d_parity() {
    let _g = GPU_CAPTURE_RW.read().unwrap();
    let Some(ctx) = require_hip() else {
        return;
    };
    let mut ws = HipWorkspace::with_context(ctx).expect("workspace");

    // 1D RFFT even, odd, prime, large
    for &n in &[1usize, 2, 15, 16, 37, 64, 105, 1024, 4096] {
        let input = deterministic_real64(n, 300 + n as u64);
        let cpu = RfftPlan::<f64>::new(n).unwrap();
        let cpu_spec = cpu.forward(&input).unwrap();
        let gpu = HipRfftPlan::<f64>::new(n).unwrap();
        let mut gpu_spec = vec![Complex64::new(0.0, 0.0); gpu.spectrum_len()];
        gpu.forward_with(&input, &mut gpu_spec, &mut ws).unwrap();
        let err = rel_l2_c64(&gpu_spec, &cpu_spec);
        assert!(err < 1e-11, "1D RFFT len={n}: rel_l2={err:.3e}");

        let mut rt = vec![0.0_f64; n];
        gpu.inverse_normalized_with(&gpu_spec, &mut rt, &mut ws)
            .unwrap();
        let rt_err = rel_l2_f64(&rt, &input);
        assert!(rt_err < 1e-11, "1D IRFFT round-trip len={n}: {rt_err:.3e}");
    }

    // 2D Complex FFT & RFFT
    for &(r, c) in &[(16usize, 32usize), (24, 15), (37, 29), (64, 48)] {
        let data = deterministic_complex64(r * c, (r * 97 + c) as u64);
        let cpu2d = FftPlan2D::<f64>::new(r, c).unwrap();
        let mut cpu_out = data.clone();
        cpu2d.forward_in_place(&mut cpu_out).unwrap();
        let gpu2d = HipFftPlan2D::<f64>::new(r, c).unwrap();
        let mut gpu_out = data.clone();
        gpu2d.forward_with(&mut gpu_out, &mut ws).unwrap();
        let err = rel_l2_c64(&gpu_out, &cpu_out);
        assert!(err < 1e-11, "2D FFT ({r}x{c}): {err:.3e}");
        gpu2d
            .inverse_normalized_with(&mut gpu_out, &mut ws)
            .unwrap();
        assert!(rel_l2_c64(&gpu_out, &data) < 1e-11);

        let rdata = deterministic_real64(r * c, (r * 131 + c) as u64);
        let cpu_r2d = RfftPlan2D::<f64>::new(r, c).unwrap();
        let cpu_rspec = cpu_r2d.forward(&rdata).unwrap();
        let gpu_r2d = HipRfftPlan2D::<f64>::new(r, c).unwrap();
        let mut gpu_rspec = vec![Complex64::new(0.0, 0.0); gpu_r2d.spectrum_len()];
        gpu_r2d
            .forward_with(&rdata, &mut gpu_rspec, &mut ws)
            .unwrap();
        let rerr = rel_l2_c64(&gpu_rspec, &cpu_rspec);
        assert!(rerr < 1e-11, "2D RFFT ({r}x{c}): {rerr:.3e}");
        let mut rrt = vec![0.0_f64; r * c];
        gpu_r2d
            .inverse_normalized_with(&gpu_rspec, &mut rrt, &mut ws)
            .unwrap();
        assert!(rel_l2_f64(&rrt, &rdata) < 1e-11);
    }

    // 3D Complex FFT & RFFT
    for &(nx, ny, nz) in &[(8usize, 12usize, 16usize), (9, 10, 15)] {
        let data = deterministic_complex64(nx * ny * nz, (nx * 1000 + ny * 10 + nz) as u64);
        let cpu3d = FftPlan3D::<f64>::new(nx, ny, nz).unwrap();
        let mut cpu_out = data.clone();
        cpu3d.forward_in_place(&mut cpu_out).unwrap();
        let gpu3d = HipFftPlan3D::<f64>::new(nx, ny, nz).unwrap();
        let mut gpu_out = data.clone();
        gpu3d.forward_with(&mut gpu_out, &mut ws).unwrap();
        let err = rel_l2_c64(&gpu_out, &cpu_out);
        assert!(err < 1e-11, "3D FFT ({nx}x{ny}x{nz}): {err:.3e}");
        gpu3d
            .inverse_normalized_with(&mut gpu_out, &mut ws)
            .unwrap();
        assert!(rel_l2_c64(&gpu_out, &data) < 1e-11);

        let rdata = deterministic_real64(nx * ny * nz, (nx * 777 + ny * 31 + nz) as u64);
        let cpu_r3d = RfftPlan3D::<f64>::new(nx, ny, nz).unwrap();
        let cpu_rspec = cpu_r3d.forward(&rdata).unwrap();
        let gpu_r3d = HipRfftPlan3D::<f64>::new(nx, ny, nz).unwrap();
        let mut gpu_rspec = vec![Complex64::new(0.0, 0.0); gpu_r3d.spectrum_len()];
        gpu_r3d
            .forward_with(&rdata, &mut gpu_rspec, &mut ws)
            .unwrap();
        let rerr = rel_l2_c64(&gpu_rspec, &cpu_rspec);
        assert!(rerr < 1e-11, "3D RFFT ({nx}x{ny}x{nz}): {rerr:.3e}");
        let mut rrt = vec![0.0_f64; nx * ny * nz];
        gpu_r3d
            .inverse_normalized_with(&gpu_rspec, &mut rrt, &mut ws)
            .unwrap();
        assert!(rel_l2_f64(&rrt, &rdata) < 1e-11);
    }
}

#[test]
fn hip_convolver_stft_welch_parity() {
    let _g = GPU_CAPTURE_RW.read().unwrap();
    let Some(ctx) = require_hip() else {
        return;
    };
    let mut ws = HipWorkspace::with_context(ctx).expect("workspace");

    // 1. HipConvolver vs FftConvolver across Full, Same, Valid
    let kernel = deterministic_real64(63, 401);
    let signal = deterministic_real64(2500, 402);
    let cpu_conv = FftConvolver::<f64>::new(&kernel, Some(128)).unwrap();
    let gpu_conv = HipConvolver::<f64>::new(&kernel, Some(128)).unwrap();
    for mode in [ConvolveMode::Full, ConvolveMode::Same, ConvolveMode::Valid] {
        let c_out = cpu_conv.convolve(&signal, mode).unwrap();
        let g_out = gpu_conv.convolve_with(&signal, mode, &mut ws).unwrap();
        let err = rel_l2_f64(&g_out, &c_out);
        assert!(
            err < 1e-11,
            "HipConvolver mode={mode:?}: {err:.3e} c={:?} g={:?}",
            &c_out[..5],
            &g_out[..5]
        );
    }

    // 2. HipStftPlan vs StftPlan (centered & uncentered + ISTFT round-trip)
    let fs = 48_000.0_f64;
    for center in [true, false] {
        let opts = StftOptions::new(256, 64)
            .with_nfft(512)
            .with_window(Window::Hann)
            .with_center(center);
        let cpu_stft = StftPlan::<f64>::new(opts).unwrap();
        let gpu_stft = HipStftPlan::<f64>::new(opts).unwrap();
        assert!(gpu_stft.check_cola());
        assert!(gpu_stft.check_nola());
        let c_rep = cpu_stft.stft(&signal, fs).unwrap();
        let g_rep = gpu_stft.stft_with(&signal, fs, &mut ws).unwrap();
        assert_eq!(g_rep.num_frames, c_rep.num_frames);
        assert_eq!(g_rep.freq_bins, c_rep.freq_bins);
        let err = rel_l2_c64(&g_rep.frames, &c_rep.frames);
        assert!(err < 1e-11, "HipStftPlan center={center}: {err:.3e}");

        let recon = gpu_stft.istft_with(&g_rep, None, &mut ws).unwrap();
        let rt_err = rel_l2_f64(
            &recon[256..signal.len() - 256],
            &signal[256..signal.len() - 256],
        );
        assert!(
            rt_err < 1e-11,
            "HipStftPlan ISTFT center={center}: {rt_err:.3e}"
        );
    }

    // 3. HipWelchPlan vs WelchPlan across detrend, scaling, sides
    for detrend in [Detrend::None, Detrend::Constant, Detrend::Linear] {
        for sides in [SpectrumSides::OneSided, SpectrumSides::TwoSided] {
            for scaling in [SpectrumScaling::Density, SpectrumScaling::Power] {
                let opts = WelchOptions::new(256)
                    .with_overlap(128)
                    .with_nfft(512)
                    .with_window(Window::Hann)
                    .with_detrend(detrend)
                    .with_sides(sides)
                    .with_scaling(scaling);
                let cpu_w = WelchPlan::<f64>::new(opts).unwrap();
                let gpu_w = HipWelchPlan::<f64>::new(opts).unwrap();
                let c_psd = cpu_w.welch(&signal, fs).unwrap();
                let g_psd = gpu_w.welch_with(&signal, fs, &mut ws).unwrap();
                assert_eq!(g_psd.segments, c_psd.segments);
                assert_eq!(g_psd.values.len(), c_psd.values.len());
                let err = rel_l2_f64(&g_psd.values, &c_psd.values);
                assert!(
                    err < 1e-11,
                    "HipWelchPlan ({detrend:?}, {sides:?}, {scaling:?}): {err:.3e}"
                );
            }
        }
    }
}

#[test]
fn hip_torus_1d_2d_3d_4d_parity() {
    let _g = GPU_CAPTURE_RW.read().unwrap();
    let Some(ctx) = require_hip() else {
        return;
    };
    let mut ws = HipWorkspace::with_context(ctx).expect("workspace");

    // 1-tone and 2-tone (Box & Diamond)
    let configs = [
        TorusConfig::one_tone(1e9, 7),
        TorusConfig::two_tone(1e9, 5, 1.01e9, 4, TorusTruncation::Box),
        TorusConfig::two_tone(2.4e9, 6, 100e6, 5, TorusTruncation::Diamond),
    ];
    for cfg in configs {
        let cpu = RealTorusPlan::<f64>::new(cfg).unwrap();
        let gpu = HipTorusPlan::<f64>::new(cfg).unwrap();
        assert_eq!(gpu.tones(), cpu.tones());
        assert_eq!(gpu.grid_shape(), cpu.grid_shape());

        let mut spec = deterministic_complex64(cpu.num_tones(), 701);
        spec[0].im = 0.0;

        let cpu_time = cpu.ifft_real(&spec).unwrap();
        let mut gpu_time = vec![0.0_f64; gpu.num_samples()];
        gpu.ifft_real_with(&spec, &mut gpu_time, &mut ws).unwrap();
        let t_err = rel_l2_f64(&gpu_time, &cpu_time);
        assert!(t_err < 1e-11, "HipTorusPlan ifft {cfg:?}: {t_err:.3e}");

        let cpu_back = cpu.fft_real(&cpu_time).unwrap();
        let mut gpu_back = vec![Complex64::new(0.0, 0.0); gpu.num_tones()];
        gpu.fft_real_with(&gpu_time, &mut gpu_back, &mut ws)
            .unwrap();
        assert!(rel_l2_c64(&gpu_back, &cpu_back) < 1e-11);
        assert!(rel_l2_c64(&gpu_back, &spec) < 1e-11);

        // Batched torus transform (simulating multi-node Harmonic Balance)
        let batch = 8;
        let mut batch_spec = Vec::with_capacity(batch * cpu.num_tones());
        let mut cpu_batch_time = Vec::with_capacity(batch * cpu.num_samples());
        for b in 0..batch {
            let mut s = deterministic_complex64(cpu.num_tones(), 800 + b as u64);
            s[0].im = 0.0;
            cpu_batch_time.extend(cpu.ifft_real(&s).unwrap());
            batch_spec.extend(s);
        }
        let mut gpu_batch_time = vec![0.0_f64; batch * gpu.num_samples()];
        gpu.ifft_real_batch_with(&batch_spec, &mut gpu_batch_time, &mut ws)
            .unwrap();
        assert!(rel_l2_f64(&gpu_batch_time, &cpu_batch_time) < 1e-11);
        let mut gpu_batch_back = vec![Complex64::new(0.0, 0.0); batch * gpu.num_tones()];
        gpu.fft_real_batch_with(&gpu_batch_time, &mut gpu_batch_back, &mut ws)
            .unwrap();
        assert!(rel_l2_c64(&gpu_batch_back, &batch_spec) < 1e-11);
    }

    // 3-tone and 4-tone N-D torus
    for cfg in [
        TorusConfigNd::new(
            vec![1e9, 1.05e9, 10e6],
            vec![3, 2, 2],
            TorusTruncation::Diamond,
        ),
        TorusConfigNd::new(
            vec![1e9, 1.05e9, 10e6, 1e6],
            vec![2, 2, 1, 1],
            TorusTruncation::Diamond,
        ),
    ] {
        let cpu = RealTorusPlanNd::<f64>::new(cfg.clone()).unwrap();
        let gpu = HipTorusPlanNd::<f64>::new(cfg.clone()).unwrap();
        assert_eq!(gpu.num_tones(), cpu.num_tones());
        assert_eq!(gpu.grid_shape(), cpu.grid_shape());
        let mut spec = deterministic_complex64(cpu.num_tones(), 901);
        spec[0].im = 0.0;
        let cpu_t = cpu.ifft_real(&spec).unwrap();
        let mut gpu_t = vec![0.0_f64; gpu.num_samples()];
        gpu.ifft_real_with(&spec, &mut gpu_t, &mut ws).unwrap();
        assert!(
            rel_l2_f64(&gpu_t, &cpu_t) < 1e-11,
            "HipTorusPlanNd D={} ifft mismatch",
            gpu.num_dims()
        );
        let mut gpu_f = vec![Complex64::new(0.0, 0.0); gpu.num_tones()];
        gpu.fft_real_with(&gpu_t, &mut gpu_f, &mut ws).unwrap();
        assert!(
            rel_l2_c64(&gpu_f, &spec) < 1e-11,
            "HipTorusPlanNd D={} round-trip mismatch",
            gpu.num_dims()
        );
    }
}

#[test]
fn hip_nufft_1d_and_2d_exact_dft_parity() {
    let _g = GPU_CAPTURE_RW.read().unwrap();
    let Some(ctx) = require_hip() else {
        return;
    };
    let mut ws = HipWorkspace::with_context(ctx).expect("workspace");

    // 1D NUFFT Type-1 and Type-2 (both sign = -1 and sign = +1)
    let m = 48usize;
    let n_pts = 95usize;
    let x: Vec<f64> = deterministic_real64(n_pts, 1101)
        .into_iter()
        .map(|v| v * std::f64::consts::PI)
        .collect();
    let c = deterministic_complex64(n_pts, 1102);
    let modes = deterministic_complex64(m, 1103);
    let half_m = (m / 2) as isize;

    for sign in [-1, 1] {
        // Exact Type-1 oracle
        let mut ref_t1 = vec![Complex64::new(0.0, 0.0); m];
        for (idx, dst) in ref_t1.iter_mut().enumerate() {
            let k = ((idx as isize) - half_m) as f64;
            let mut acc = Complex64::new(0.0, 0.0);
            for (&xj, &cj) in x.iter().zip(c.iter()) {
                let (s, cs) = ((sign as f64) * k * xj).sin_cos();
                acc += cj * Complex64::new(cs, s);
            }
            *dst = acc;
        }
        // Exact Type-2 oracle
        let mut ref_t2 = vec![Complex64::new(0.0, 0.0); n_pts];
        for (j, dst) in ref_t2.iter_mut().enumerate() {
            let xj = x[j];
            let mut acc = Complex64::new(0.0, 0.0);
            for (idx, &fk) in modes.iter().enumerate() {
                let k = ((idx as isize) - half_m) as f64;
                let (s, cs) = ((sign as f64) * k * xj).sin_cos();
                acc += fk * Complex64::new(cs, s);
            }
            *dst = acc;
        }

        let plan_ds = HipNufftPlan1D::<f64>::new(m, sign).unwrap();
        let mut out_t1 = vec![Complex64::new(0.0, 0.0); m];
        plan_ds.type1_with(&x, &c, &mut out_t1, &mut ws).unwrap();
        let e1 = rel_l2_c64(&out_t1, &ref_t1);
        assert!(e1 < 1e-11, "1D NUFFT Type-1 ds sign={sign}: {e1:.3e}");

        let mut out_t2 = vec![Complex64::new(0.0, 0.0); n_pts];
        plan_ds
            .type2_with(&modes, &x, &mut out_t2, &mut ws)
            .unwrap();
        let e2 = rel_l2_c64(&out_t2, &ref_t2);
        assert!(e2 < 1e-11, "1D NUFFT Type-2 ds sign={sign}: {e2:.3e}");

        // f32 check
        let plan_f32 = HipNufftPlan1D::<f32>::new(m, sign).unwrap();
        let c32: Vec<Complex32> = c
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        let out32_t1 = plan_f32.type1(&x, &c32).unwrap();
        assert!(rel_l2_c32(&out32_t1, &ref_t1) < 2e-5);
        let m32: Vec<Complex32> = modes
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        let out32_t2 = plan_f32.type2(&m32, &x).unwrap();
        assert!(rel_l2_c32(&out32_t2, &ref_t2) < 2e-5);
    }

    // 2D NUFFT Type-1 and Type-2
    let (m1, m2) = (16usize, 14usize);
    let n2_pts = 60usize;
    let x1: Vec<f64> = deterministic_real64(n2_pts, 1201)
        .into_iter()
        .map(|v| v * std::f64::consts::PI)
        .collect();
    let x2: Vec<f64> = deterministic_real64(n2_pts, 1202)
        .into_iter()
        .map(|v| v * std::f64::consts::PI)
        .collect();
    let c2 = deterministic_complex64(n2_pts, 1203);
    let modes2 = deterministic_complex64(m1 * m2, 1204);
    let h1 = (m1 / 2) as isize;
    let h2 = (m2 / 2) as isize;

    for sign in [-1, 1] {
        let mut ref_t1 = vec![Complex64::new(0.0, 0.0); m1 * m2];
        for i1 in 0..m1 {
            let k1 = ((i1 as isize) - h1) as f64;
            for i2 in 0..m2 {
                let k2 = ((i2 as isize) - h2) as f64;
                let mut acc = Complex64::new(0.0, 0.0);
                for j in 0..n2_pts {
                    let (s, cs) = ((sign as f64) * (k1 * x1[j] + k2 * x2[j])).sin_cos();
                    acc += c2[j] * Complex64::new(cs, s);
                }
                ref_t1[i1 * m2 + i2] = acc;
            }
        }
        let mut ref_t2 = vec![Complex64::new(0.0, 0.0); n2_pts];
        for j in 0..n2_pts {
            let mut acc = Complex64::new(0.0, 0.0);
            for i1 in 0..m1 {
                let k1 = ((i1 as isize) - h1) as f64;
                for i2 in 0..m2 {
                    let k2 = ((i2 as isize) - h2) as f64;
                    let (s, cs) = ((sign as f64) * (k1 * x1[j] + k2 * x2[j])).sin_cos();
                    acc += modes2[i1 * m2 + i2] * Complex64::new(cs, s);
                }
            }
            ref_t2[j] = acc;
        }

        let plan2d = HipNufftPlan2D::<f64>::new(m1, m2, sign).unwrap();
        let mut out_t1 = vec![Complex64::new(0.0, 0.0); m1 * m2];
        plan2d
            .type1_with(&x1, &x2, &c2, &mut out_t1, &mut ws)
            .unwrap();
        let e1 = rel_l2_c64(&out_t1, &ref_t1);
        assert!(e1 < 1e-11, "2D NUFFT Type-1 ds sign={sign}: {e1:.3e}");

        let mut out_t2 = vec![Complex64::new(0.0, 0.0); n2_pts];
        plan2d
            .type2_with(&modes2, &x1, &x2, &mut out_t2, &mut ws)
            .unwrap();
        let e2 = rel_l2_c64(&out_t2, &ref_t2);
        assert!(e2 < 1e-11, "2D NUFFT Type-2 ds sign={sign}: {e2:.3e}");
    }
}

#[test]
fn hip_nufft_3d_exact_dft_and_cpu_parity() {
    let _g = GPU_CAPTURE_RW.read().unwrap();
    let Some(ctx) = require_hip() else {
        assert!(matches!(
            HipNufftPlan3D::<f64>::new(8, 8, 8, -1),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        return;
    };
    let mut ws = HipWorkspace::with_context(ctx).expect("workspace");

    let (m1, m2, m3) = (8usize, 6usize, 7usize);
    let n_modes = m1 * m2 * m3;
    let n_pts = 48usize;
    let x1: Vec<f64> = deterministic_real64(n_pts, 1301)
        .into_iter()
        .map(|v| v * std::f64::consts::PI)
        .collect();
    let x2: Vec<f64> = deterministic_real64(n_pts, 1302)
        .into_iter()
        .map(|v| v * std::f64::consts::PI)
        .collect();
    let x3: Vec<f64> = deterministic_real64(n_pts, 1303)
        .into_iter()
        .map(|v| v * std::f64::consts::PI)
        .collect();
    let c = deterministic_complex64(n_pts, 1304);
    let modes = deterministic_complex64(n_modes, 1305);
    let h1 = (m1 / 2) as isize;
    let h2 = (m2 / 2) as isize;
    let h3 = (m3 / 2) as isize;

    for sign in [-1, 1] {
        let mut ref_t1 = vec![Complex64::new(0.0, 0.0); n_modes];
        for i1 in 0..m1 {
            let k1 = ((i1 as isize) - h1) as f64;
            for i2 in 0..m2 {
                let k2 = ((i2 as isize) - h2) as f64;
                for i3 in 0..m3 {
                    let k3 = ((i3 as isize) - h3) as f64;
                    let mut acc = Complex64::new(0.0, 0.0);
                    for j in 0..n_pts {
                        let (s, cs) =
                            ((sign as f64) * (k1 * x1[j] + k2 * x2[j] + k3 * x3[j])).sin_cos();
                        acc += c[j] * Complex64::new(cs, s);
                    }
                    ref_t1[(i1 * m2 + i2) * m3 + i3] = acc;
                }
            }
        }
        let mut ref_t2 = vec![Complex64::new(0.0, 0.0); n_pts];
        for j in 0..n_pts {
            let mut acc = Complex64::new(0.0, 0.0);
            for i1 in 0..m1 {
                let k1 = ((i1 as isize) - h1) as f64;
                for i2 in 0..m2 {
                    let k2 = ((i2 as isize) - h2) as f64;
                    for i3 in 0..m3 {
                        let k3 = ((i3 as isize) - h3) as f64;
                        let (s, cs) =
                            ((sign as f64) * (k1 * x1[j] + k2 * x2[j] + k3 * x3[j])).sin_cos();
                        acc += modes[(i1 * m2 + i2) * m3 + i3] * Complex64::new(cs, s);
                    }
                }
            }
            ref_t2[j] = acc;
        }

        let plan3d = HipNufftPlan3D::<f64>::new(m1, m2, m3, sign).unwrap();
        let mut out_t1 = vec![Complex64::new(0.0, 0.0); n_modes];
        plan3d
            .type1_with(&x1, &x2, &x3, &c, &mut out_t1, &mut ws)
            .unwrap();
        let e1 = rel_l2_c64(&out_t1, &ref_t1);
        assert!(e1 < 1e-11, "3D NUFFT Type-1 ds sign={sign}: {e1:.3e}");

        let mut out_t2 = vec![Complex64::new(0.0, 0.0); n_pts];
        plan3d
            .type2_with(&modes, &x1, &x2, &x3, &mut out_t2, &mut ws)
            .unwrap();
        let e2 = rel_l2_c64(&out_t2, &ref_t2);
        assert!(e2 < 1e-11, "3D NUFFT Type-2 ds sign={sign}: {e2:.3e}");

        // Cross-check against furrier-core CPU 3D NUFFT as well.
        let dir = if sign < 0 {
            Direction::Forward
        } else {
            Direction::Inverse
        };
        let cpu_t1 = nufft3d1(&x1, &x2, &x3, &c, m1, m2, m3, dir, 1e-12).unwrap();
        let cpu_t2 = nufft3d2(&x1, &x2, &x3, &modes, m1, m2, m3, dir, 1e-12).unwrap();
        assert!(rel_l2_c64(&out_t1, &cpu_t1) < 1e-11);
        assert!(rel_l2_c64(&out_t2, &cpu_t2) < 1e-11);

        // Native FP32 check
        let plan3d_f32 = HipNufftPlan3D::<f32>::new(m1, m2, m3, sign).unwrap();
        let c32: Vec<Complex32> = c
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        let m32: Vec<Complex32> = modes
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        let out32_t1 = plan3d_f32.type1(&x1, &x2, &x3, &c32).unwrap();
        let out32_t2 = plan3d_f32.type2(&m32, &x1, &x2, &x3).unwrap();
        assert!(rel_l2_c32(&out32_t1, &ref_t1) < 3e-5);
        assert!(rel_l2_c32(&out32_t2, &ref_t2) < 3e-5);
    }
}

#[test]
fn hip_apft_near_orthogonal_widely_spaced_and_pipelined_parity() {
    let _g = GPU_CAPTURE_RW.read().unwrap();
    // Widely spaced 3-tone RF mixer spectrum: DC + 1 kHz baseband + 1.0001 MHz IF + 2.412 GHz LO + intermods.
    let freqs = [
        0.0_f64,
        1.0e3,
        2.0e3,
        1.000_1e6,
        1.001_1e6,
        2.411e9,
        2.412e9,
        2.412_001e9,
        2.413_000_1e9,
        4.824e9,
    ];
    let Some(ctx) = require_hip() else {
        assert!(matches!(
            HipApftPlan::<f64>::new(&freqs),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        return;
    };

    let plan = HipApftPlan::<f64>::with_context_and_precision(ctx, &freqs, HipFftPrecision::Auto)
        .expect("APFT plan");
    assert_eq!(plan.num_tones(), freqs.len());
    assert_eq!(plan.num_dof(), 2 * freqs.len() - 1);
    assert_eq!(plan.num_samples(), plan.num_dof());
    assert!(
        plan.condition_number() < 80.0,
        "APFT basis should be well-conditioned, got {}",
        plan.condition_number()
    );

    let mut ws = HipWorkspace::with_context(ctx).expect("workspace");
    let batch = 24usize;
    let k = plan.num_tones();
    let n = plan.num_samples();

    // Generate deterministic single-sided complex spectra (DC strictly real).
    let mut spec_batch = deterministic_complex64(batch * k, 1401);
    for b in 0..batch {
        spec_batch[b * k].im = 0.0;
    }

    // Exact analytic time-domain reference using cycle-reduced phase.
    let mut ref_time = vec![0.0_f64; batch * n];
    for b in 0..batch {
        for (ti, &t) in plan.sample_times().iter().enumerate() {
            let mut val = spec_batch[b * k].re;
            for (fi, &fk) in freqs.iter().enumerate().skip(1) {
                let cycles = fk * t;
                let (s, c) = (std::f64::consts::TAU * (cycles - cycles.round())).sin_cos();
                let ck = spec_batch[b * k + fi];
                val += 2.0 * (ck.re * c - ck.im * s);
            }
            ref_time[b * n + ti] = val;
        }
    }

    let mut gpu_time = vec![0.0_f64; batch * n];
    plan.inverse_real_batch_with(&spec_batch, &mut gpu_time, &mut ws)
        .unwrap();
    let inv_err = rel_l2_f64(&gpu_time, &ref_time);
    assert!(
        inv_err < 1e-13,
        "HipApftPlan ds_float2 inverse error {inv_err:.3e}"
    );

    let mut gpu_spec = vec![Complex64::new(0.0, 0.0); batch * k];
    plan.forward_real_batch_with(&gpu_time, &mut gpu_spec, &mut ws)
        .unwrap();
    let fwd_err = rel_l2_c64(&gpu_spec, &spec_batch);
    assert!(
        fwd_err < 1e-12,
        "HipApftPlan ds_float2 round-trip error {fwd_err:.3e}"
    );

    // Verify double-buffered HipFlight pinned-host pipelined paths match bit-close.
    let mut pipe_time = vec![0.0_f64; batch * n];
    plan.inverse_real_batch_pipelined(&spec_batch, &mut pipe_time, 7)
        .unwrap();
    assert!(rel_l2_f64(&pipe_time, &ref_time) < 1e-13);

    let mut pipe_spec = vec![Complex64::new(0.0, 0.0); batch * k];
    plan.forward_real_batch_pipelined(&pipe_time, &mut pipe_spec, 7)
        .unwrap();
    assert!(rel_l2_c64(&pipe_spec, &spec_batch) < 1e-12);

    // Verify oversampled least-squares APFT (`N = 2 * M`) with custom sample times.
    let mut over_times = plan.sample_times().to_vec();
    let base_len = over_times.len();
    for i in 0..base_len {
        over_times.push(over_times[i] + 1.37e-7 * ((i + 1) as f64));
    }
    let over_plan = HipApftPlan::<f64>::with_context_and_sample_times(
        ctx,
        &freqs,
        &over_times,
        HipFftPrecision::Auto,
    )
    .expect("oversampled APFT plan");
    assert_eq!(over_plan.num_samples(), 2 * base_len);
    let s0 = &spec_batch[..k];
    let t_over = over_plan.inverse_real(s0).unwrap();
    let s_back = over_plan.forward_real(&t_over).unwrap();
    assert!(rel_l2_c64(&s_back, s0) < 1e-12);

    // Native FP32 check
    let plan32 = HipApftPlan::<f32>::new(&freqs).unwrap();
    let spec32: Vec<Complex32> = s0
        .iter()
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect();
    let t32 = plan32.inverse_real(&spec32).unwrap();
    let s32_back = plan32.forward_real(&t32).unwrap();
    assert!(rel_l2_c32(&s32_back, s0) < 2e-5);
}

#[test]
fn hip_fp16_fft_accuracy_ergun_device_and_streaming() {
    let _g = GPU_CAPTURE_RW.write().unwrap();
    // Pure-Rust IEEE-754 binary16 conversion edge cases (works even with CAULDRUN_DISABLE_HIP=1).
    assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
    assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
    assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
    assert_eq!(f16_bits_to_f32(0xC000), -2.0);
    assert_eq!(f16_bits_to_f32(0x0001), 2.0_f32.powi(-24)); // min subnormal
    assert_eq!(f32_to_f16_bits(2.0_f32.powi(-24)), 0x0001);
    assert!(f16_bits_to_f32(f32_to_f16_bits(1e6)).is_infinite());
    assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    let c_bits = complex32_to_f16_bits(Complex32::new(1.5, -0.25));
    let c_rt = f16_bits_to_complex32(c_bits);
    assert_eq!(c_rt, Complex32::new(1.5, -0.25));

    let Some(ctx) = require_hip() else {
        assert!(matches!(
            HipFftPlanF16::new(1024),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        return;
    };

    // Lengths > 8192 are rejected cleanly.
    assert!(matches!(
        HipFftPlanF16::with_context(ctx, 16384),
        Err(HipFftError::Hip(HipError::InvalidArgument { .. }))
    ));

    let mut ws = HipWorkspace::with_context(ctx).expect("workspace");
    let lengths = [1usize, 2, 12, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192];

    for &n in &lengths {
        // Scale input by 1/sqrt(N) so FFT output magnitudes stay well inside FP16 finite range.
        let scale = 1.0 / (n as f64).sqrt();
        let input_raw: Vec<Complex64> = deterministic_complex64(n, 2100 + n as u64)
            .into_iter()
            .map(|z| Complex64::new(z.re * scale, z.im * scale))
            .collect();
        // Quantize input to exact FP16 values so oracle compares against identical inputs.
        let input_bits: Vec<[u16; 2]> = input_raw
            .iter()
            .map(|z| complex32_to_f16_bits(Complex32::new(z.re as f32, z.im as f32)))
            .collect();
        let input_q64: Vec<Complex64> = input_bits
            .iter()
            .map(|&b| {
                let c = f16_bits_to_complex32(b);
                Complex64::new(c.re as f64, c.im as f64)
            })
            .collect();

        let cpu = FftPlan::<f64>::new(n).unwrap();
        let mut cpu_fwd = input_q64.clone();
        cpu.forward_in_place(&mut cpu_fwd).unwrap();

        let plan = HipFftPlanF16::with_context(ctx, n).expect("fp16 plan");
        assert_eq!(plan.len(), n);

        let mut gpu_bits = input_bits.clone();
        plan.forward_bits_batch_with(&mut gpu_bits, &mut ws)
            .expect("fp16 fwd");
        let gpu_c32: Vec<Complex32> = gpu_bits.iter().map(|&b| f16_bits_to_complex32(b)).collect();
        let err = rel_l2_c32(&gpu_c32, &cpu_fwd);
        assert!(
            err < 2e-3,
            "FP16 1D FFT len={n}: rel_l2={err:.3e} (must be < 2e-3)"
        );

        plan.inverse_normalized_bits_batch_with(&mut gpu_bits, &mut ws)
            .expect("fp16 inv");
        let rt_c32: Vec<Complex32> = gpu_bits.iter().map(|&b| f16_bits_to_complex32(b)).collect();
        let rt_err = rel_l2_c32(&rt_c32, &input_q64);
        assert!(
            rt_err < 2e-3,
            "FP16 1D round-trip len={n}: rel_l2={rt_err:.3e}"
        );
    }

    // Ergün checks (linearity, impulse, circular shift) + f32 convenience + device/graph/streaming at N=8192.
    let n = 8192usize;
    let plan = HipFftPlanF16::with_context(ctx, n).unwrap();
    let s = 1.0 / (n as f64).sqrt();
    let x32: Vec<Complex32> = deterministic_complex64(n, 2501)
        .into_iter()
        .map(|z| Complex32::new((z.re * s) as f32, (z.im * s) as f32))
        .collect();
    let y32: Vec<Complex32> = deterministic_complex64(n, 2502)
        .into_iter()
        .map(|z| Complex32::new((z.re * s) as f32, (z.im * s) as f32))
        .collect();
    let alpha = Complex32::new(0.6, -0.35);
    let beta = Complex32::new(-0.25, 0.7);
    let mut fx = x32.clone();
    let mut fy = y32.clone();
    let mut fxy: Vec<Complex32> = x32
        .iter()
        .zip(y32.iter())
        .map(|(&a, &b)| alpha * a + beta * b)
        .collect();
    plan.forward_f32_batch_with(&mut fx, &mut ws).unwrap();
    plan.forward_f32_batch_with(&mut fy, &mut ws).unwrap();
    plan.forward_f32_batch_with(&mut fxy, &mut ws).unwrap();
    let expected_lin: Vec<Complex64> = fx
        .iter()
        .zip(fy.iter())
        .map(|(&a, &b)| {
            let z = alpha * a + beta * b;
            Complex64::new(z.re as f64, z.im as f64)
        })
        .collect();
    assert!(rel_l2_c32(&fxy, &expected_lin) < 2e-3);

    // Impulse -> constant 1
    let mut imp = vec![[0u16, 0u16]; n];
    imp[0] = [f32_to_f16_bits(1.0), 0];
    plan.forward_bits_batch_with(&mut imp, &mut ws).unwrap();
    let ones = vec![Complex64::new(1.0, 0.0); n];
    let imp_c32: Vec<Complex32> = imp.iter().map(|&b| f16_bits_to_complex32(b)).collect();
    assert!(rel_l2_c32(&imp_c32, &ones) < 1e-4);

    // VRAM-resident + HipCapturedPlan bit-identical replay vs direct device execution
    let batch = 16usize;
    let host_bits: Vec<[u16; 2]> = deterministic_complex64(batch * n, 2601)
        .into_iter()
        .map(|z| complex32_to_f16_bits(Complex32::new((z.re * s) as f32, (z.im * s) as f32)))
        .collect();
    let flight = ctx.create_flight().unwrap();
    let mut dev_direct = ctx.alloc_device_bytes(host_bits.len() * 4).unwrap();
    let mut dev_graph = ctx.alloc_device_bytes(host_bits.len() * 4).unwrap();
    dev_direct.copy_from_host(&host_bits).unwrap();
    dev_graph.copy_from_host(&host_bits).unwrap();

    plan.execute_f16_bits_device(
        &mut dev_direct,
        batch,
        Direction::Forward,
        Normalization::Unnormalized,
        &flight,
    )
    .unwrap();
    let cap = plan
        .capture_device_graph(
            &dev_graph,
            batch,
            Direction::Forward,
            Normalization::Unnormalized,
        )
        .unwrap();
    assert_eq!(cap.uses_graph(), ctx.supports_graphs());
    assert!(cap.node_count() >= 1);
    cap.upload(&flight).unwrap();
    // SAFETY: `plan` and `dev_graph` stay live through `launch_and_sync`.
    unsafe { cap.launch_and_sync(&flight).unwrap() };

    let mut out_direct = vec![[0u16; 2]; host_bits.len()];
    let mut out_graph = vec![[0u16; 2]; host_bits.len()];
    dev_direct.copy_to_host(&mut out_direct).unwrap();
    dev_graph.copy_to_host(&mut out_graph).unwrap();
    assert_eq!(out_direct, out_graph, "FP16 HipGraph must be bit-identical");

    // Streaming FP16 parity
    let mut stream_bits = host_bits.clone();
    let tel = plan
        .forward_bits_batch_streaming_with(&mut stream_bits, 4, &mut ws)
        .unwrap();
    assert_eq!(tel.batches, 4);
    assert!(tel.total_h2d_bytes > 0);
    assert_eq!(
        stream_bits, out_direct,
        "FP16 streaming must be bit-identical"
    );
}

#[test]
fn hip_graph_bit_identical_replay_and_vram_resident_plans() {
    let _g = GPU_CAPTURE_RW.write().unwrap();
    let Some(ctx) = require_hip() else {
        return;
    };
    let flight = ctx.create_flight().unwrap();
    let mut ws = HipWorkspace::with_context(ctx).unwrap();

    // Helper: pack/unpack Complex64 <-> raw ds_float2 bytes on device via host roundtrip.
    let c64_to_raw_u32 = |data: &[Complex64]| -> Vec<u32> {
        let mut out = Vec::with_capacity(data.len() * 4);
        for z in data {
            let [rh, rl] = cauldrun_hip::f64_to_ds(z.re);
            let [ih, il] = cauldrun_hip::f64_to_ds(z.im);
            out.extend_from_slice(&[rh.to_bits(), rl.to_bits(), ih.to_bits(), il.to_bits()]);
        }
        out
    };
    let f64_to_raw_u32 = |data: &[f64]| -> Vec<u32> {
        let mut out = Vec::with_capacity(data.len() * 2);
        for &v in data {
            let [hi, lo] = cauldrun_hip::f64_to_ds(v);
            out.extend_from_slice(&[hi.to_bits(), lo.to_bits()]);
        }
        out
    };

    // 1. Multi-pass 1D FFT (FourStepWave32 N=4096/8192/16384 and Stockham/composite N=3600)
    for &(batch, n) in &[(4usize, 4096usize), (4, 8192), (2, 16384), (4, 3600)] {
        let plan =
            HipFftPlan::<f64>::with_context_and_precision(ctx, n, HipFftPrecision::Auto).unwrap();
        let data = deterministic_complex64(batch * n, 3100 + n as u64);
        let raw_in = if plan.uses_double_single() {
            c64_to_raw_u32(&data)
        } else {
            data.iter()
                .flat_map(|z| {
                    let rb = z.re.to_bits();
                    let ib = z.im.to_bits();
                    [rb as u32, (rb >> 32) as u32, ib as u32, (ib >> 32) as u32]
                })
                .collect()
        };
        let bytes = raw_in.len() * 4;
        let sb = plan.scratch_bytes(batch);

        let mut dev_direct = ctx.alloc_device_bytes(bytes).unwrap();
        let mut scr_direct = (sb > 0).then(|| ctx.alloc_device_bytes(sb).unwrap());
        dev_direct.copy_from_host(&raw_in).unwrap();
        // Direct ungraphed enqueue_device
        // SAFETY: buffers live through `flight.synchronize()`.
        unsafe {
            plan.enqueue_device(
                &mut dev_direct,
                scr_direct.as_mut(),
                batch,
                Direction::Forward,
                Normalization::Unnormalized,
                &flight,
            )
            .unwrap();
        }
        flight.synchronize().unwrap();

        let mut dev_graph = ctx.alloc_device_bytes(bytes).unwrap();
        let scr_graph = (sb > 0).then(|| ctx.alloc_device_bytes(sb).unwrap());
        dev_graph.copy_from_host(&raw_in).unwrap();
        let cap = plan
            .capture_device_graph(
                &dev_graph,
                scr_graph.as_ref(),
                batch,
                Direction::Forward,
                Normalization::Unnormalized,
            )
            .unwrap();
        assert_eq!(cap.uses_graph(), ctx.supports_graphs());
        assert!(cap.node_count() >= 1);
        cap.upload(&flight).unwrap();
        // SAFETY: `plan`, `dev_graph`, `scr_graph` stay live through `launch_and_sync`.
        unsafe { cap.launch_and_sync(&flight).unwrap() };

        let mut out_direct = vec![0u32; raw_in.len()];
        let mut out_graph = vec![0u32; raw_in.len()];
        dev_direct.copy_to_host(&mut out_direct).unwrap();
        dev_graph.copy_to_host(&mut out_graph).unwrap();
        assert_eq!(
            out_direct, out_graph,
            "1D FFT len={n} HipGraph replay must be bit-identical to direct enqueue"
        );
    }

    // 2. RFFT 1D (fused N=4096 and multi-pass N=8192) forward & inverse graphs + device parity
    for &n in &[4096usize, 8192] {
        let batch = 4usize;
        let plan =
            HipRfftPlan::<f64>::with_context_and_precision(ctx, n, HipFftPrecision::Auto).unwrap();
        if n == 4096 {
            assert!(plan.uses_fused_lds());
        }
        let real_in = deterministic_real64(batch * n, 3200 + n as u64);
        let raw_in = if !ctx.prefers_native_fp64() {
            f64_to_raw_u32(&real_in)
        } else {
            real_in
                .iter()
                .flat_map(|v| {
                    let b = v.to_bits();
                    [b as u32, (b >> 32) as u32]
                })
                .collect()
        };
        let in_bytes = raw_in.len() * 4;
        let out_bytes = batch * plan.spectrum_len() * 16;
        let sb = plan.scratch_bytes(batch);

        let mut dev_in = ctx.alloc_device_bytes(in_bytes).unwrap();
        let mut dev_spec1 = ctx.alloc_device_bytes(out_bytes).unwrap();
        let dev_spec2 = ctx.alloc_device_bytes(out_bytes).unwrap();
        let mut dev_scr = (sb > 0).then(|| ctx.alloc_device_bytes(sb).unwrap());
        dev_in.copy_from_host(&raw_in).unwrap();

        plan.forward_device(&dev_in, &mut dev_spec1, dev_scr.as_mut(), batch, &flight)
            .unwrap();
        let cap_fwd = plan
            .capture_forward_graph(&dev_in, &dev_spec2, dev_scr.as_ref(), batch)
            .unwrap();
        assert_eq!(cap_fwd.uses_graph(), ctx.supports_graphs());
        // SAFETY: plan & buffers live through sync.
        unsafe { cap_fwd.launch_and_sync(&flight).unwrap() };

        let mut s1 = vec![0u32; out_bytes / 4];
        let mut s2 = vec![0u32; out_bytes / 4];
        dev_spec1.copy_to_host(&mut s1).unwrap();
        dev_spec2.copy_to_host(&mut s2).unwrap();
        assert_eq!(s1, s2, "RFFT len={n} graph must be bit-identical");

        let mut dev_rt1 = ctx.alloc_device_bytes(in_bytes).unwrap();
        let dev_rt2 = ctx.alloc_device_bytes(in_bytes).unwrap();
        plan.inverse_device(
            &dev_spec1,
            &mut dev_rt1,
            dev_scr.as_mut(),
            batch,
            Normalization::Normalized,
            &flight,
        )
        .unwrap();
        let cap_inv = plan
            .capture_inverse_graph(
                &dev_spec1,
                &dev_rt2,
                dev_scr.as_ref(),
                batch,
                Normalization::Normalized,
            )
            .unwrap();
        // SAFETY: plan & buffers live through sync.
        unsafe { cap_inv.launch_and_sync(&flight).unwrap() };
        let mut r1 = vec![0u32; in_bytes / 4];
        let mut r2 = vec![0u32; in_bytes / 4];
        dev_rt1.copy_to_host(&mut r1).unwrap();
        dev_rt2.copy_to_host(&mut r2).unwrap();
        assert_eq!(r1, r2, "IRFFT len={n} graph must be bit-identical");
    }

    // 3. 2D Complex FFT & RFFT + 3D Complex FFT VRAM-resident & HipGraph bit-identical
    let read_u32 = |buf: &cauldrun_hip::HipBuffer, count_u32: usize| -> Vec<u32> {
        let mut out = vec![0u32; count_u32];
        buf.copy_to_host(&mut out).unwrap();
        out
    };
    let c32_to_pairs =
        |v: &[Complex32]| -> Vec<[f32; 2]> { v.iter().map(|z| [z.re, z.im]).collect() };
    {
        let p2d = HipFftPlan2D::<f32>::new(64, 64).unwrap();
        let data: Vec<[f32; 2]> = deterministic_complex64(64 * 64, 3301)
            .into_iter()
            .map(|z| [z.re as f32, z.im as f32])
            .collect();
        let mut d1 = ctx.alloc_device_bytes(data.len() * 8).unwrap();
        let mut d2 = ctx.alloc_device_bytes(data.len() * 8).unwrap();
        let mut scr = ctx.alloc_device_bytes(p2d.scratch_bytes(1)).unwrap();
        d1.copy_from_host(&data).unwrap();
        d2.copy_from_host(&data).unwrap();
        p2d.process_device(
            &mut d1,
            &mut scr,
            1,
            Direction::Forward,
            Normalization::Unnormalized,
            &flight,
        )
        .unwrap();
        let cap = p2d
            .capture_device_graph(
                &d2,
                &scr,
                1,
                Direction::Forward,
                Normalization::Unnormalized,
            )
            .unwrap();
        assert_eq!(cap.node_count(), 1, "64x64 FP32 uses single-pass 2D LDS");
        // SAFETY: buffers live through sync.
        unsafe { cap.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d1, data.len() * 2),
            read_u32(&d2, data.len() * 2),
            "2D FFT 64x64 HipGraph must be bit-identical"
        );

        // Verify zero-transpose 2-pass (128x128) and transposed 4-pass (48x48) graphs as well.
        for &(r, c, min_nodes) in &[(128usize, 128usize, 2usize), (48, 48, 4)] {
            let p2m = HipFftPlan2D::<f32>::new(r, c).unwrap();
            let data_m: Vec<[f32; 2]> = deterministic_complex64(r * c, (3310 + r) as u64)
                .into_iter()
                .map(|z| [z.re as f32, z.im as f32])
                .collect();
            let mut dm1 = ctx.alloc_device_bytes(data_m.len() * 8).unwrap();
            let mut dm2 = ctx.alloc_device_bytes(data_m.len() * 8).unwrap();
            let mut scrm = ctx
                .alloc_device_bytes(p2m.scratch_bytes(1).max(16))
                .unwrap();
            dm1.copy_from_host(&data_m).unwrap();
            dm2.copy_from_host(&data_m).unwrap();
            p2m.process_device(
                &mut dm1,
                &mut scrm,
                1,
                Direction::Forward,
                Normalization::Unnormalized,
                &flight,
            )
            .unwrap();
            let capm = p2m
                .capture_device_graph(
                    &dm2,
                    &scrm,
                    1,
                    Direction::Forward,
                    Normalization::Unnormalized,
                )
                .unwrap();
            assert!(capm.node_count() >= min_nodes);
            // SAFETY: buffers live through sync.
            unsafe { capm.launch_and_sync(&flight).unwrap() };
            assert_eq!(
                read_u32(&dm1, data_m.len() * 2),
                read_u32(&dm2, data_m.len() * 2),
                "2D FFT {r}x{c} HipGraph must be bit-identical"
            );
        }

        let pr2d = HipRfftPlan2D::<f32>::new(32, 48).unwrap();
        let rdata: Vec<f32> = deterministic_real64(32 * 48, 3302)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let mut dr = ctx.alloc_device_bytes(rdata.len() * 4).unwrap();
        let mut ds1 = ctx.alloc_device_bytes(pr2d.spectrum_len() * 8).unwrap();
        let ds2 = ctx.alloc_device_bytes(pr2d.spectrum_len() * 8).unwrap();
        let mut sr = ctx.alloc_device_bytes(pr2d.scratch_bytes(1)).unwrap();
        dr.copy_from_host(&rdata).unwrap();
        pr2d.forward_device(&dr, &mut ds1, &mut sr, 1, &flight)
            .unwrap();
        let cap_r2 = pr2d.capture_forward_graph(&dr, &ds2, &sr, 1).unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap_r2.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&ds1, pr2d.spectrum_len() * 2),
            read_u32(&ds2, pr2d.spectrum_len() * 2),
            "2D RFFT HipGraph must be bit-identical"
        );
    }
    {
        let p3d = HipFftPlan3D::<f32>::new(16, 16, 16).unwrap();
        let data: Vec<[f32; 2]> = deterministic_complex64(16 * 16 * 16, 3303)
            .into_iter()
            .map(|z| [z.re as f32, z.im as f32])
            .collect();
        let mut d1 = ctx.alloc_device_bytes(data.len() * 8).unwrap();
        let mut d2 = ctx.alloc_device_bytes(data.len() * 8).unwrap();
        let mut scr = ctx.alloc_device_bytes(p3d.scratch_bytes(1)).unwrap();
        d1.copy_from_host(&data).unwrap();
        d2.copy_from_host(&data).unwrap();
        p3d.process_device(
            &mut d1,
            &mut scr,
            1,
            Direction::Forward,
            Normalization::Unnormalized,
            &flight,
        )
        .unwrap();
        let cap = p3d
            .capture_device_graph(
                &d2,
                &scr,
                1,
                Direction::Forward,
                Normalization::Unnormalized,
            )
            .unwrap();
        assert!(cap.node_count() >= 5);
        // SAFETY: buffers live through sync.
        unsafe { cap.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d1, data.len() * 2),
            read_u32(&d2, data.len() * 2),
            "3D FFT HipGraph must be bit-identical"
        );
    }

    // 4. Convolver, STFT, Torus 2T, TorusNd 3T, APFT, NUFFT 1D/2D VRAM-resident + HipGraph
    {
        let ker: Vec<f32> = deterministic_real64(45, 3401)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let sig: Vec<f32> = deterministic_real64(1024, 3402)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let conv = HipConvolver::<f32>::new(&ker, Some(128)).unwrap();
        let full_len = sig.len() + ker.len() - 1;
        let host_ref = conv
            .convolve_with(&sig, ConvolveMode::Full, &mut ws)
            .unwrap();
        let mut d_in = ctx.alloc_device_bytes(sig.len() * 4).unwrap();
        let mut d_out1 = ctx.alloc_device_bytes(full_len * 4).unwrap();
        let d_out2 = ctx.alloc_device_bytes(full_len * 4).unwrap();
        let mut d_scr = ctx
            .alloc_device_bytes(conv.device_scratch_bytes(sig.len()))
            .unwrap();
        d_in.copy_from_host(&sig).unwrap();
        conv.convolve_full_device(&d_in, sig.len(), &mut d_out1, &mut d_scr, &flight)
            .unwrap();
        let cap = conv
            .capture_convolve_graph(&d_in, sig.len(), &d_out2, &d_scr)
            .unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_out1, full_len),
            read_u32(&d_out2, full_len),
            "HipConvolver HipGraph must be bit-identical"
        );
        let mut o1 = vec![0.0f32; full_len];
        d_out1.copy_to_host(&mut o1).unwrap();
        assert_eq!(o1, host_ref);
    }
    {
        let opts = StftOptions::new(256, 64)
            .with_nfft(512)
            .with_window(Window::Hann);
        let stft = HipStftPlan::<f32>::new(opts).unwrap();
        let sig: Vec<f32> = deterministic_real64(1500, 3403)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let host_rep = stft.stft_with(&sig, 48_000.0, &mut ws).unwrap();
        let mut d_in = ctx.alloc_device_bytes(sig.len() * 4).unwrap();
        let mut d_out1 = ctx.alloc_device_bytes(host_rep.frames.len() * 8).unwrap();
        let d_out2 = ctx.alloc_device_bytes(host_rep.frames.len() * 8).unwrap();
        let mut d_scr = ctx
            .alloc_device_bytes(stft.stft_scratch_bytes(sig.len()))
            .unwrap();
        d_in.copy_from_host(&sig).unwrap();
        stft.stft_device(&d_in, sig.len(), &mut d_out1, &mut d_scr, &flight)
            .unwrap();
        let cap = stft
            .capture_stft_graph(&d_in, sig.len(), &d_out2, &d_scr)
            .unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_out1, host_rep.frames.len() * 2),
            read_u32(&d_out2, host_rep.frames.len() * 2),
            "HipStftPlan HipGraph must be bit-identical"
        );
        let mut o1 = vec![[0.0f32; 2]; host_rep.frames.len()];
        d_out1.copy_to_host(&mut o1).unwrap();
        assert_eq!(o1, c32_to_pairs(&host_rep.frames));

        // VRAM-resident ISTFT
        let mut d_rec = ctx.alloc_device_bytes(sig.len() * 4).unwrap();
        let mut d_iscr = ctx
            .alloc_device_bytes(stft.istft_scratch_bytes(host_rep.num_frames))
            .unwrap();
        stft.istft_device(
            &d_out1,
            host_rep.num_frames,
            &mut d_rec,
            sig.len(),
            &mut d_iscr,
            &flight,
        )
        .unwrap();
        let mut rec = vec![0.0f32; sig.len()];
        d_rec.copy_to_host(&mut rec).unwrap();
        let host_rec = stft.istft_with(&host_rep, None, &mut ws).unwrap();
        assert_eq!(rec, host_rec);
    }
    {
        // Torus 2T + TorusNd 3T VRAM-resident & HipGraph bit-identical
        let cfg = TorusConfig::two_tone(1e9, 7, 1.01e9, 5, TorusTruncation::Diamond);
        let tp = HipTorusPlan::<f32>::new(cfg).unwrap();
        let batch = 8usize;
        let mut spec: Vec<[f32; 2]> = deterministic_complex64(batch * tp.num_tones(), 3404)
            .into_iter()
            .map(|z| [z.re as f32, z.im as f32])
            .collect();
        for b in 0..batch {
            spec[b * tp.num_tones()][1] = 0.0;
        }
        let mut d_sp = ctx.alloc_device_bytes(spec.len() * 8).unwrap();
        let mut d_tm1 = ctx
            .alloc_device_bytes(batch * tp.num_samples() * 4)
            .unwrap();
        let d_tm2 = ctx
            .alloc_device_bytes(batch * tp.num_samples() * 4)
            .unwrap();
        let mut d_sc = ctx.alloc_device_bytes(tp.scratch_bytes(batch)).unwrap();
        d_sp.copy_from_host(&spec).unwrap();
        tp.ifft_real_batch_device(&d_sp, &mut d_tm1, &mut d_sc, batch, &flight)
            .unwrap();
        let cap_i = tp.capture_ifft_graph(&d_sp, &d_tm2, &d_sc, batch).unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap_i.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_tm1, batch * tp.num_samples()),
            read_u32(&d_tm2, batch * tp.num_samples()),
            "HipTorusPlan ifft HipGraph must be bit-identical"
        );

        let mut d_so1 = ctx.alloc_device_bytes(spec.len() * 8).unwrap();
        let d_so2 = ctx.alloc_device_bytes(spec.len() * 8).unwrap();
        tp.fft_real_batch_device(&d_tm1, &mut d_so1, &mut d_sc, batch, &flight)
            .unwrap();
        let cap_f = tp.capture_fft_graph(&d_tm1, &d_so2, &d_sc, batch).unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap_f.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_so1, spec.len() * 2),
            read_u32(&d_so2, spec.len() * 2),
            "HipTorusPlan fft HipGraph must be bit-identical"
        );

        // 3-tone TorusNd
        let cfg3 = TorusConfigNd::new(
            vec![1e9, 1.05e9, 10e6],
            vec![3, 2, 2],
            TorusTruncation::Diamond,
        );
        let tp3 = HipTorusPlanNd::<f32>::new(cfg3).unwrap();
        let mut spec3: Vec<[f32; 2]> = deterministic_complex64(4 * tp3.num_tones(), 3405)
            .into_iter()
            .map(|z| [z.re as f32, z.im as f32])
            .collect();
        for b in 0..4 {
            spec3[b * tp3.num_tones()][1] = 0.0;
        }
        let mut d_sp3 = ctx.alloc_device_bytes(spec3.len() * 8).unwrap();
        let mut d_tm3_1 = ctx.alloc_device_bytes(4 * tp3.num_samples() * 4).unwrap();
        let d_tm3_2 = ctx.alloc_device_bytes(4 * tp3.num_samples() * 4).unwrap();
        let mut d_sc3 = ctx.alloc_device_bytes(tp3.scratch_bytes(4)).unwrap();
        d_sp3.copy_from_host(&spec3).unwrap();
        tp3.ifft_real_batch_device(&d_sp3, &mut d_tm3_1, &mut d_sc3, 4, &flight)
            .unwrap();
        let cap3 = tp3.capture_ifft_graph(&d_sp3, &d_tm3_2, &d_sc3, 4).unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap3.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_tm3_1, 4 * tp3.num_samples()),
            read_u32(&d_tm3_2, 4 * tp3.num_samples()),
            "HipTorusPlanNd HipGraph must be bit-identical"
        );
    }
    {
        // APFT VRAM-resident + HipGraph bit-identical
        let freqs = [0.0, 1e6, 2e6, 2.4e9, 2.401e9];
        let apft = HipApftPlan::<f32>::new(&freqs).unwrap();
        let batch = 32usize;
        let mut spec: Vec<[f32; 2]> = deterministic_complex64(batch * apft.num_tones(), 3406)
            .into_iter()
            .map(|z| [z.re as f32, z.im as f32])
            .collect();
        for b in 0..batch {
            spec[b * apft.num_tones()][1] = 0.0;
        }
        let mut d_sp = ctx.alloc_device_bytes(spec.len() * 8).unwrap();
        let mut d_t1 = ctx
            .alloc_device_bytes(batch * apft.num_samples() * 4)
            .unwrap();
        let d_t2 = ctx
            .alloc_device_bytes(batch * apft.num_samples() * 4)
            .unwrap();
        d_sp.copy_from_host(&spec).unwrap();
        apft.inverse_real_batch_device(&d_sp, &mut d_t1, batch, &flight)
            .unwrap();
        let cap_i = apft.capture_inverse_graph(&d_sp, &d_t2, batch).unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap_i.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_t1, batch * apft.num_samples()),
            read_u32(&d_t2, batch * apft.num_samples()),
            "HipApftPlan inverse HipGraph must be bit-identical"
        );

        let mut d_f1 = ctx.alloc_device_bytes(spec.len() * 8).unwrap();
        let d_f2 = ctx.alloc_device_bytes(spec.len() * 8).unwrap();
        apft.forward_real_batch_device(&d_t1, &mut d_f1, batch, &flight)
            .unwrap();
        let cap_f = apft.capture_forward_graph(&d_t1, &d_f2, batch).unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap_f.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_f1, spec.len() * 2),
            read_u32(&d_f2, spec.len() * 2),
            "HipApftPlan forward HipGraph must be bit-identical"
        );
    }
    {
        // NUFFT 1D & 2D VRAM-resident + HipGraph (Type 1 & Type 2)
        let n_pts = 128usize;
        let x1: Vec<f64> = deterministic_real64(n_pts, 3501)
            .into_iter()
            .map(|v| v * std::f64::consts::PI)
            .collect();
        let x2: Vec<f64> = deterministic_real64(n_pts, 3502)
            .into_iter()
            .map(|v| v * std::f64::consts::PI)
            .collect();
        let c32: Vec<[f32; 2]> = deterministic_complex64(n_pts, 3503)
            .into_iter()
            .map(|z| [z.re as f32, z.im as f32])
            .collect();

        let p1 = HipNufftPlan1D::<f32>::new(64, -1).unwrap();
        let m1_in: Vec<[f32; 2]> = deterministic_complex64(64, 3504)
            .into_iter()
            .map(|z| [z.re as f32, z.im as f32])
            .collect();
        let mut d_x1 = ctx.alloc_device_bytes(n_pts * 8).unwrap();
        let mut d_c = ctx.alloc_device_bytes(n_pts * 8).unwrap();
        let mut d_m = ctx.alloc_device_bytes(64 * 8).unwrap();
        let mut d_o1 = ctx.alloc_device_bytes(64 * 8).unwrap();
        let d_o2 = ctx.alloc_device_bytes(64 * 8).unwrap();
        let mut d_s = ctx.alloc_device_bytes(p1.device_scratch_bytes()).unwrap();
        d_x1.copy_from_host(&x1).unwrap();
        d_c.copy_from_host(&c32).unwrap();
        d_m.copy_from_host(&m1_in).unwrap();

        p1.type1_device(&d_x1, &d_c, n_pts, &mut d_o1, &mut d_s, &flight)
            .unwrap();
        let cap1 = p1
            .capture_type1_graph(&d_x1, &d_c, n_pts, &d_o2, &d_s)
            .unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap1.launch_and_sync(&flight).unwrap() };
        let mut h1 = vec![[0.0f32; 2]; 64];
        let mut h2 = vec![[0.0f32; 2]; 64];
        d_o1.copy_to_host(&mut h1).unwrap();
        d_o2.copy_to_host(&mut h2).unwrap();
        let h1_64: Vec<Complex64> = h1
            .iter()
            .map(|&[r, i]| Complex64::new(r as f64, i as f64))
            .collect();
        let h2_32: Vec<Complex32> = h2.iter().map(|&[r, i]| Complex32::new(r, i)).collect();
        assert!(rel_l2_c32(&h2_32, &h1_64) < 1e-6);

        let mut d_t2_1 = ctx.alloc_device_bytes(n_pts * 8).unwrap();
        let d_t2_2 = ctx.alloc_device_bytes(n_pts * 8).unwrap();
        p1.type2_device(&d_m, &d_x1, n_pts, &mut d_t2_1, &mut d_s, &flight)
            .unwrap();
        let cap2 = p1
            .capture_type2_graph(&d_m, &d_x1, n_pts, &d_t2_2, &d_s)
            .unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap2.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_t2_1, n_pts * 2),
            read_u32(&d_t2_2, n_pts * 2),
            "NUFFT 1D Type-2 HipGraph must be bit-identical"
        );

        // 2D NUFFT Type-2 HipGraph bit-identical
        let p2 = HipNufftPlan2D::<f32>::new(16, 16, -1).unwrap();
        let m2_in: Vec<[f32; 2]> = deterministic_complex64(256, 3505)
            .into_iter()
            .map(|z| [z.re as f32, z.im as f32])
            .collect();
        let mut d_x2 = ctx.alloc_device_bytes(n_pts * 8).unwrap();
        let mut d_m2 = ctx.alloc_device_bytes(256 * 8).unwrap();
        let mut d_s2 = ctx.alloc_device_bytes(p2.device_scratch_bytes()).unwrap();
        d_x2.copy_from_host(&x2).unwrap();
        d_m2.copy_from_host(&m2_in).unwrap();
        p2.type2_device(&d_m2, &d_x1, &d_x2, n_pts, &mut d_t2_1, &mut d_s2, &flight)
            .unwrap();
        let cap2_2d = p2
            .capture_type2_graph(&d_m2, &d_x1, &d_x2, n_pts, &d_t2_2, &d_s2)
            .unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap2_2d.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_t2_1, n_pts * 2),
            read_u32(&d_t2_2, n_pts * 2),
            "NUFFT 2D Type-2 HipGraph must be bit-identical"
        );
    }
}

#[test]
fn hip_triple_buffered_streaming_parity() {
    let _g = GPU_CAPTURE_RW.read().unwrap();
    let Some(ctx) = require_hip() else {
        return;
    };
    let mut ws = HipWorkspace::with_context(ctx).unwrap();

    // 1. 1D FFT streaming (f32 and ds64)
    {
        let n = 1024usize;
        let batch = 32usize;
        let plan = HipFftPlan::<f64>::new(n).unwrap();
        let orig = deterministic_complex64(batch * n, 4101);
        let mut ref_out = orig.clone();
        plan.forward_batch_with(&mut ref_out, &mut ws).unwrap();

        let mut stream_out = orig.clone();
        let tel = plan
            .forward_batch_streaming_with(&mut stream_out, 8, &mut ws)
            .unwrap();
        assert_eq!(tel.batches, 4);
        assert!(tel.total_h2d_bytes > 0 && tel.total_d2h_bytes > 0);
        assert!(rel_l2_c64(&stream_out, &ref_out) < 1e-13);

        let tel_inv = plan
            .inverse_normalized_batch_streaming_with(&mut stream_out, 8, &mut ws)
            .unwrap();
        assert_eq!(tel_inv.batches, 4);
        assert!(rel_l2_c64(&stream_out, &orig) < 1e-11);
    }

    // 2. RFFT / IRFFT streaming
    {
        let n = 2048usize;
        let batch = 24usize;
        let plan = HipRfftPlan::<f64>::new(n).unwrap();
        let sig = deterministic_real64(batch * n, 4102);
        let mut ref_spec = vec![Complex64::new(0.0, 0.0); batch * plan.spectrum_len()];
        let mut stream_spec = vec![Complex64::new(0.0, 0.0); batch * plan.spectrum_len()];
        plan.forward_batch_with(&sig, &mut ref_spec, &mut ws)
            .unwrap();
        let tel = plan
            .forward_batch_streaming_with(&sig, &mut stream_spec, 6, &mut ws)
            .unwrap();
        assert_eq!(tel.batches, 4);
        assert!(rel_l2_c64(&stream_spec, &ref_spec) < 1e-13);

        let mut rt = vec![0.0_f64; batch * n];
        let tel_inv = plan
            .inverse_normalized_batch_streaming_with(&stream_spec, &mut rt, 6, &mut ws)
            .unwrap();
        assert_eq!(tel_inv.batches, 4);
        assert!(rel_l2_f64(&rt, &sig) < 1e-11);
    }

    // 3. Convolver streaming
    {
        let ker = deterministic_real64(63, 4103);
        let sig = deterministic_real64(8000, 4104);
        let conv = HipConvolver::<f64>::new(&ker, Some(128)).unwrap();
        for mode in [ConvolveMode::Full, ConvolveMode::Same, ConvolveMode::Valid] {
            let ref_out = conv.convolve_with(&sig, mode, &mut ws).unwrap();
            let (stream_out, tel) = conv
                .convolve_streaming_with(&sig, mode, 16, &mut ws)
                .unwrap();
            assert!(tel.batches >= 4);
            assert!(rel_l2_f64(&stream_out, &ref_out) < 1e-12);
        }
    }

    // 4. STFT streaming (centered and uncentered)
    {
        let sig = deterministic_real64(12_000, 4105);
        for center in [true, false] {
            let opts = StftOptions::new(256, 64)
                .with_nfft(512)
                .with_window(Window::Hann)
                .with_center(center);
            let stft = HipStftPlan::<f64>::new(opts).unwrap();
            let ref_rep = stft.stft_with(&sig, 48_000.0, &mut ws).unwrap();
            let (stream_rep, tel) = stft
                .stft_streaming_with(&sig, 48_000.0, 40, &mut ws)
                .unwrap();
            assert!(tel.batches >= 4);
            assert_eq!(stream_rep.num_frames, ref_rep.num_frames);
            assert_eq!(stream_rep.freq_bins, ref_rep.freq_bins);
            assert!(rel_l2_c64(&stream_rep.frames, &ref_rep.frames) < 1e-13);
        }
    }

    // 5. APFT streaming
    {
        let freqs = [0.0, 1e3, 1.0001e6, 2.412e9, 4.824e9];
        let apft = HipApftPlan::<f64>::new(&freqs).unwrap();
        let batch = 64usize;
        let mut spec = deterministic_complex64(batch * apft.num_tones(), 4106);
        for b in 0..batch {
            spec[b * apft.num_tones()].im = 0.0;
        }
        let mut time_ref = vec![0.0_f64; batch * apft.num_samples()];
        let mut time_stream = vec![0.0_f64; batch * apft.num_samples()];
        apft.inverse_real_batch_with(&spec, &mut time_ref, &mut ws)
            .unwrap();
        let tel_i = apft
            .inverse_real_batch_streaming_with(&spec, &mut time_stream, 16, &mut ws)
            .unwrap();
        assert_eq!(tel_i.batches, 4);
        assert!(rel_l2_f64(&time_stream, &time_ref) < 1e-13);

        let mut spec_back = vec![Complex64::new(0.0, 0.0); batch * apft.num_tones()];
        let tel_f = apft
            .forward_real_batch_streaming_with(&time_stream, &mut spec_back, 16, &mut ws)
            .unwrap();
        assert_eq!(tel_f.batches, 4);
        assert!(rel_l2_c64(&spec_back, &spec) < 1e-12);
    }
}

fn rel_l2_f32(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x as f64) - y;
        num += d * d;
        den += y * y;
    }
    (num / den.max(1e-30)).sqrt()
}

#[test]
fn hip_dct_dst_1d_and_2d_all_types_accuracy() {
    let _g = GPU_CAPTURE_RW.write().unwrap();
    let Some(ctx) = require_hip() else {
        assert!(matches!(
            HipDctPlan::<f64>::new(16, DctType::Type2, DctNorm::Ortho),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        assert!(matches!(
            HipDstPlan::<f64>::new(16, DstType::Type2, DctNorm::Ortho),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        assert!(matches!(
            HipDctPlan2D::<f64>::new(8, 8, DctType::Type2, DctNorm::Ortho),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        assert!(matches!(
            HipDstPlan2D::<f64>::new(8, 8, DstType::Type2, DctNorm::Ortho),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        return;
    };
    let mut ws = HipWorkspace::with_context(ctx).unwrap();
    let flight = ctx.create_flight().unwrap();

    // 1D DCT Types I-IV across even, odd, small, and power-of-2 sizes (f32, ds_float2, NativeFp64)
    for &dct_type in &[
        DctType::Type1,
        DctType::Type2,
        DctType::Type3,
        DctType::Type4,
    ] {
        for &norm in &[DctNorm::Unnormalized, DctNorm::Ortho] {
            for &n in &[2usize, 15, 16, 37, 64, 256] {
                let x = deterministic_real64(n, (5000 + n) as u64);
                let cpu = DctPlan::<f64>::new(n, dct_type, norm).unwrap();
                let cpu_out = cpu.process(&x).unwrap();

                // f64 Auto (ds_float2 on RDNA 4)
                let gpu_ds = HipDctPlan::<f64>::new(n, dct_type, norm).unwrap();
                let mut ds_out = vec![0.0_f64; n];
                gpu_ds.process_batch_with(&x, &mut ds_out, &mut ws).unwrap();
                let e_ds = rel_l2_f64(&ds_out, &cpu_out);
                assert!(
                    e_ds < 1e-13,
                    "HipDctPlan ds {dct_type:?} {norm:?} n={n}: rel_l2={e_ds:.3e}"
                );

                // f32
                let gpu_f32 = HipDctPlan::<f32>::new(n, dct_type, norm).unwrap();
                let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
                let mut out32 = vec![0.0_f32; n];
                gpu_f32
                    .process_batch_with(&x32, &mut out32, &mut ws)
                    .unwrap();
                let e_32 = rel_l2_f32(&out32, &cpu_out);
                assert!(
                    e_32 < 2e-6,
                    "HipDctPlan f32 {dct_type:?} {norm:?} n={n}: rel_l2={e_32:.3e}"
                );

                // Explicit NativeFp64 on selected sizes
                if matches!(n, 15 | 64) {
                    let gpu_f64 = HipDctPlan::<f64>::with_precision(
                        n,
                        dct_type,
                        norm,
                        HipFftPrecision::NativeFp64,
                    )
                    .unwrap();
                    assert!(gpu_f64.uses_native_fp64());
                    let mut out64 = vec![0.0_f64; n];
                    gpu_f64.process_batch_with(&x, &mut out64, &mut ws).unwrap();
                    let e_64 = rel_l2_f64(&out64, &cpu_out);
                    assert!(
                        e_64 < 1e-14,
                        "HipDctPlan f64 {dct_type:?} {norm:?} n={n}: rel_l2={e_64:.3e}"
                    );
                }
            }
        }
    }

    // 1D DST Types I-IV across even, odd, and power-of-2 sizes
    for &dst_type in &[
        DstType::Type1,
        DstType::Type2,
        DstType::Type3,
        DstType::Type4,
    ] {
        for &norm in &[DctNorm::Unnormalized, DctNorm::Ortho] {
            for &n in &[1usize, 15, 16, 37, 64, 256] {
                let x = deterministic_real64(n, (6000 + n) as u64);
                let cpu = DstPlan::<f64>::new(n, dst_type, norm).unwrap();
                let cpu_out = cpu.process(&x).unwrap();

                let gpu_ds = HipDstPlan::<f64>::new(n, dst_type, norm).unwrap();
                let mut ds_out = vec![0.0_f64; n];
                gpu_ds.process_batch_with(&x, &mut ds_out, &mut ws).unwrap();
                let e_ds = rel_l2_f64(&ds_out, &cpu_out);
                assert!(
                    e_ds < 1e-13,
                    "HipDstPlan ds {dst_type:?} {norm:?} n={n}: rel_l2={e_ds:.3e}"
                );

                let gpu_f32 = HipDstPlan::<f32>::new(n, dst_type, norm).unwrap();
                let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
                let mut out32 = vec![0.0_f32; n];
                gpu_f32
                    .process_batch_with(&x32, &mut out32, &mut ws)
                    .unwrap();
                let e_32 = rel_l2_f32(&out32, &cpu_out);
                assert!(
                    e_32 < 2e-6,
                    "HipDstPlan f32 {dst_type:?} {norm:?} n={n}: rel_l2={e_32:.3e}"
                );

                if matches!(n, 15 | 64) {
                    let gpu_f64 = HipDstPlan::<f64>::with_precision(
                        n,
                        dst_type,
                        norm,
                        HipFftPrecision::NativeFp64,
                    )
                    .unwrap();
                    let mut out64 = vec![0.0_f64; n];
                    gpu_f64.process_batch_with(&x, &mut out64, &mut ws).unwrap();
                    let e_64 = rel_l2_f64(&out64, &cpu_out);
                    assert!(
                        e_64 < 1e-14,
                        "HipDstPlan f64 {dst_type:?} {norm:?} n={n}: rel_l2={e_64:.3e}"
                    );
                }
            }
        }
    }

    // 2D DCT & DST Types I-IV + VRAM-resident process_device + capture_device_graph parity
    for &(r, c) in &[(16usize, 24usize), (15, 17), (32, 32)] {
        let x = deterministic_real64(r * c, (7000 + r * 31 + c) as u64);
        for &dct_type in &[
            DctType::Type1,
            DctType::Type2,
            DctType::Type3,
            DctType::Type4,
        ] {
            let cpu = DctPlan2D::<f64>::new(r, c, dct_type, DctNorm::Ortho).unwrap();
            let cpu_out = cpu.process(&x).unwrap();

            let gpu = HipDctPlan2D::<f64>::new(r, c, dct_type, DctNorm::Ortho).unwrap();
            let mut gpu_out = vec![0.0_f64; r * c];
            gpu.process_batch_with(&x, &mut gpu_out, &mut ws).unwrap();
            let e = rel_l2_f64(&gpu_out, &cpu_out);
            assert!(e < 1e-13, "HipDctPlan2D {dct_type:?} {r}x{c}: {e:.3e}");
        }
        for &dst_type in &[
            DstType::Type1,
            DstType::Type2,
            DstType::Type3,
            DstType::Type4,
        ] {
            let cpu = DstPlan2D::<f64>::new(r, c, dst_type, DctNorm::Ortho).unwrap();
            let cpu_out = cpu.process(&x).unwrap();

            let gpu = HipDstPlan2D::<f64>::new(r, c, dst_type, DctNorm::Ortho).unwrap();
            let mut gpu_out = vec![0.0_f64; r * c];
            gpu.process_batch_with(&x, &mut gpu_out, &mut ws).unwrap();
            let e = rel_l2_f64(&gpu_out, &cpu_out);
            assert!(e < 1e-13, "HipDstPlan2D {dst_type:?} {r}x{c}: {e:.3e}");
        }
    }

    // VRAM-resident HipDctPlan2D::process_device + capture_device_graph bit-identical check
    let dct2d = HipDctPlan2D::<f32>::new(32, 32, DctType::Type2, DctNorm::Ortho).unwrap();
    let x32: Vec<f32> = deterministic_real64(4 * 32 * 32, 7101)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let mut d_in = ctx.alloc_device_bytes(x32.len() * 4).unwrap();
    let mut d_o1 = ctx.alloc_device_bytes(x32.len() * 4).unwrap();
    let d_o2 = ctx.alloc_device_bytes(x32.len() * 4).unwrap();
    let mut d_sc = ctx.alloc_device_bytes(dct2d.scratch_bytes(4)).unwrap();
    d_in.copy_from_host(&x32).unwrap();
    dct2d
        .process_device(&d_in, &mut d_o1, &mut d_sc, 4, &flight)
        .unwrap();
    let cap = dct2d.capture_device_graph(&d_in, &d_o2, &d_sc, 4).unwrap();
    assert_eq!(cap.uses_graph(), ctx.supports_graphs());
    // SAFETY: buffers stay live through sync.
    unsafe { cap.launch_and_sync(&flight).unwrap() };
    let mut h1 = vec![0u32; x32.len()];
    let mut h2 = vec![0u32; x32.len()];
    d_o1.copy_to_host(&mut h1).unwrap();
    d_o2.copy_to_host(&mut h2).unwrap();
    assert_eq!(h1, h2, "HipDctPlan2D captured graph must be bit-identical");
}

#[test]
fn hip_fft_graph_liveness_aliasing_and_replay_latency() {
    let _g = GPU_CAPTURE_RW.write().unwrap();
    let Some(ctx) = require_hip() else {
        assert!(matches!(
            HipFftGraph::new(),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        return;
    };
    let flight = ctx.create_flight().unwrap();
    let mut ws = HipWorkspace::with_context(ctx).unwrap();

    // Multi-stage round-trip DAG exercising transient liveness aliasing:
    //   in_real -> [RFFT] -> t_spec -> [IRFFT norm] -> t_mid -> [DCT-II ortho] -> t_dct -> [DCT-III ortho] -> out_real
    // Because `t_spec` is dead before `t_dct` is born and auto-scratches are disjoint per step,
    // `peak_bytes < unaliased_bytes` (strict positive VRAM savings!).
    let n = 1024usize;
    let batch = 8usize;
    let rfft = HipRfftPlan::<f32>::new(n).unwrap();
    let dct_fwd = HipDctPlan::<f32>::new(n, DctType::Type2, DctNorm::Ortho).unwrap();
    let dct_inv = HipDctPlan::<f32>::new(n, DctType::Type3, DctNorm::Ortho).unwrap();

    let host_in: Vec<f32> = deterministic_real64(batch * n, 8101)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let mut dev_in = ctx.alloc_device_bytes(batch * n * 4).unwrap();
    let dev_out = ctx.alloc_device_bytes(batch * n * 4).unwrap();
    dev_in.copy_from_host(&host_in).unwrap();

    let mut graph = HipFftGraph::with_context(ctx);
    let t_spec = graph
        .alloc_transient(batch * rfft.spectrum_len() * 8)
        .unwrap();
    let t_mid = graph.alloc_transient(batch * n * 4).unwrap();
    let t_dct = graph.alloc_transient(batch * n * 4).unwrap();

    rfft.encode_forward_device(&dev_in, t_spec, HipGraphScratch::Auto, batch, &mut graph)
        .unwrap();
    rfft.encode_inverse_device(
        t_spec,
        t_mid,
        HipGraphScratch::Auto,
        batch,
        Normalization::Normalized,
        &mut graph,
    )
    .unwrap();
    dct_fwd
        .encode_device(t_mid, t_dct, HipGraphScratch::Auto, batch, &mut graph)
        .unwrap();
    dct_inv
        .encode_device(t_dct, &dev_out, HipGraphScratch::Auto, batch, &mut graph)
        .unwrap();

    let mem_plan = graph.transient_memory_plan();
    assert_eq!(graph.pass_count(), 4);
    assert!(
        mem_plan.savings_bytes() > 0 && mem_plan.peak_bytes() < mem_plan.unaliased_bytes(),
        "HipFftGraph must alias non-overlapping transients: peak={} unaliased={}",
        mem_plan.peak_bytes(),
        mem_plan.unaliased_bytes()
    );

    let arena = ctx.alloc_device_bytes(mem_plan.peak_bytes()).unwrap();
    let prepared = graph.prepare_with_arena(&arena).unwrap();
    assert_eq!(prepared.uses_graph(), ctx.supports_graphs());
    assert!(prepared.node_count() >= 8);
    prepared.upload(&flight).unwrap();

    // Warm up + verify round-trip accuracy
    // SAFETY: `graph`, `arena`, `dev_in`, `dev_out` stay live and exclusive through sync.
    unsafe { prepared.launch_and_sync(&flight).unwrap() };
    let mut host_out = vec![0.0_f32; batch * n];
    dev_out.copy_to_host(&mut host_out).unwrap();
    let ref64: Vec<f64> = host_in.iter().map(|&v| v as f64).collect();
    let err = rel_l2_f32(&host_out, &ref64);
    assert!(
        err < 2e-6,
        "HipFftGraph RFFT->IRFFT->DCT2->DCT3 round-trip error {err:.3e}"
    );

    // Also verify execute_with_workspace matches bit-identically
    // SAFETY: Exclusive borrow of workspace & buffers during execution.
    unsafe { graph.execute_with_workspace(&mut ws).unwrap() };
    let mut host_ws = vec![0.0_f32; batch * n];
    dev_out.copy_to_host(&mut host_ws).unwrap();
    assert_eq!(host_out, host_ws);

    // Measure warm host-launch replay latency across 200 pipelined replays.
    let iters = 200usize;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        // SAFETY: Buffers stay live until `flight.synchronize()`.
        unsafe { prepared.launch(&flight).unwrap() };
    }
    let submit_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    flight.synchronize().unwrap();
    let total_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    eprintln!(
        "[HipFftGraph] 4-stage ({} nodes, peak={}B vs unaliased={}B, savings={}B): host_submit={submit_us:.2} us/replay, amortized_gpu={total_us:.2} us/replay",
        prepared.node_count(),
        mem_plan.peak_bytes(),
        mem_plan.unaliased_bytes(),
        mem_plan.savings_bytes(),
    );
}

#[test]
fn hip_large_pow2_4step_3step_2d_3d_accuracy() {
    let _g = GPU_CAPTURE_RW.read().unwrap();
    let Some(ctx) = require_hip() else {
        return;
    };
    let mut ws = HipWorkspace::with_context(ctx).unwrap();

    // 1. All power-of-2 1D fast paths from Wave32Small (32..512) -> Wave32Lds (1024..4096)
    //    -> FourStepWave32 (8192..262144) -> ThreeStep (524288..4194304).
    for &n in &[
        32usize, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131_072, 262_144,
        524_288, 1_048_576, 2_097_152, 4_194_304,
    ] {
        let input = deterministic_complex64(n, 9000 + n as u64);
        let cpu = FftPlan::<f64>::new(n).unwrap();
        let mut cpu_fwd = input.clone();
        cpu.forward_in_place(&mut cpu_fwd).unwrap();

        // FP32
        let p32 = HipFftPlan::<f32>::new(n).unwrap();
        let mut g32: Vec<Complex32> = input
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        p32.forward_with(&mut g32, &mut ws).unwrap();
        let e32 = rel_l2_c32(&g32, &cpu_fwd);
        assert!(e32 < 2e-6, "FP32 1D pow2 len={n}: rel_l2={e32:.3e}");
        p32.inverse_normalized_with(&mut g32, &mut ws).unwrap();
        assert!(
            rel_l2_c32(&g32, &input) < 2e-6,
            "FP32 1D pow2 round-trip len={n}"
        );

        // ds_float2 (Auto on RDNA 4) up to 1M (keeps individual GPU test dispatches < 50ms)
        if n <= 1_048_576 {
            let p64 = HipFftPlan::<f64>::new(n).unwrap();
            let mut g64 = input.clone();
            p64.forward_with(&mut g64, &mut ws).unwrap();
            let e64 = rel_l2_c64(&g64, &cpu_fwd);
            assert!(e64 < 1e-13, "ds_float2 1D pow2 len={n}: rel_l2={e64:.3e}");
            p64.inverse_normalized_with(&mut g64, &mut ws).unwrap();
            assert!(
                rel_l2_c64(&g64, &input) < 1e-13,
                "ds_float2 1D pow2 round-trip len={n}"
            );
        }
    }

    // 2. All fused single-pass RFFT/IRFFT power-of-2 sizes (N = 64..8192)
    for &n in &[64usize, 128, 256, 512, 1024, 2048, 4096, 8192] {
        let batch = 11usize; // non-multiple of ffts_per_blk to exercise partial-block tail guards!
        let x = deterministic_real64(batch * n, 9200 + n as u64);
        let cpu = RfftPlan::<f64>::new(n).unwrap();
        let mut cpu_spec = Vec::with_capacity(batch * cpu.spectrum_len());
        for b in 0..batch {
            cpu_spec.extend(cpu.forward(&x[b * n..(b + 1) * n]).unwrap());
        }

        let r32 = HipRfftPlan::<f32>::new(n).unwrap();
        assert!(r32.uses_fused_lds(), "FP32 RFFT len={n} must be fused LDS");
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let mut s32 = vec![Complex32::new(0.0, 0.0); batch * r32.spectrum_len()];
        r32.forward_batch_with(&x32, &mut s32, &mut ws).unwrap();
        assert!(
            rel_l2_c32(&s32, &cpu_spec) < 1e-6,
            "FP32 fused RFFT len={n} batch={batch}"
        );
        let mut rt32 = vec![0.0_f32; batch * n];
        r32.inverse_normalized_batch_with(&s32, &mut rt32, &mut ws)
            .unwrap();
        assert!(
            rel_l2_f32(&rt32, &x) < 1e-6,
            "FP32 fused IRFFT len={n} batch={batch}"
        );

        let r64 = HipRfftPlan::<f64>::new(n).unwrap();
        if n <= 4096 {
            assert!(
                r64.uses_fused_lds(),
                "ds_float2 RFFT len={n} must be fused LDS"
            );
        }
        let mut s64 = vec![Complex64::new(0.0, 0.0); batch * r64.spectrum_len()];
        r64.forward_batch_with(&x, &mut s64, &mut ws).unwrap();
        assert!(
            rel_l2_c64(&s64, &cpu_spec) < 1e-13,
            "ds_float2 fused RFFT len={n} batch={batch}"
        );
        let mut rt64 = vec![0.0_f64; batch * n];
        r64.inverse_normalized_batch_with(&s64, &mut rt64, &mut ws)
            .unwrap();
        assert!(
            rel_l2_f64(&rt64, &x) < 1e-13,
            "ds_float2 fused IRFFT len={n} batch={batch}"
        );
    }

    // 3. Single-pass 2D LDS (32x32, 64x64) + zero-transpose 2D (128x128, 256x256, 512x512)
    for &(r, c) in &[
        (32usize, 32usize),
        (64, 64),
        (128, 128),
        (256, 256),
        (512, 512),
    ] {
        let data = deterministic_complex64(r * c, (9400 + r) as u64);
        let cpu2 = FftPlan2D::<f64>::new(r, c).unwrap();
        let mut cpu_out = data.clone();
        cpu2.forward_in_place(&mut cpu_out).unwrap();

        let p32 = HipFftPlan2D::<f32>::new(r, c).unwrap();
        assert_eq!(p32.scratch_bytes(1), 0, "FP32 {r}x{c} must need 0 scratch");
        let mut g32: Vec<Complex32> = data
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        p32.forward_with(&mut g32, &mut ws).unwrap();
        assert!(rel_l2_c32(&g32, &cpu_out) < 2e-6, "FP32 2D {r}x{c}");
        p32.inverse_normalized_with(&mut g32, &mut ws).unwrap();
        assert!(rel_l2_c32(&g32, &data) < 2e-6, "FP32 2D rt {r}x{c}");

        let p64 = HipFftPlan2D::<f64>::new(r, c).unwrap();
        assert_eq!(p64.scratch_bytes(1), 0, "ds {r}x{c} must need 0 scratch");
        let mut g64 = data.clone();
        p64.forward_with(&mut g64, &mut ws).unwrap();
        assert!(rel_l2_c64(&g64, &cpu_out) < 1e-13, "ds 2D {r}x{c}");

        // Zero-transpose 2D RFFT/IRFFT
        if r <= 256 {
            let rdata = deterministic_real64(r * c, (9500 + r) as u64);
            let cpu_r2 = RfftPlan2D::<f64>::new(r, c).unwrap();
            let cpu_rs = cpu_r2.forward(&rdata).unwrap();
            let gpu_r2 = HipRfftPlan2D::<f64>::new(r, c).unwrap();
            let mut gpu_rs = vec![Complex64::new(0.0, 0.0); gpu_r2.spectrum_len()];
            gpu_r2.forward_with(&rdata, &mut gpu_rs, &mut ws).unwrap();
            assert!(rel_l2_c64(&gpu_rs, &cpu_rs) < 1e-13, "ds 2D RFFT {r}x{c}");
            let mut rrt = vec![0.0_f64; r * c];
            gpu_r2
                .inverse_normalized_with(&gpu_rs, &mut rrt, &mut ws)
                .unwrap();
            assert!(rel_l2_f64(&rrt, &rdata) < 1e-13, "ds 2D IRFFT {r}x{c}");
        }
    }

    // 4. Zero-transpose 3D FFT & RFFT (32^3, 64^3)
    for &(nx, ny, nz) in &[(32usize, 32usize, 32usize), (64, 64, 64)] {
        let data = deterministic_complex64(nx * ny * nz, (9600 + nx) as u64);
        let cpu3 = FftPlan3D::<f64>::new(nx, ny, nz).unwrap();
        let mut cpu_out = data.clone();
        cpu3.forward_in_place(&mut cpu_out).unwrap();

        let p32 = HipFftPlan3D::<f32>::new(nx, ny, nz).unwrap();
        assert_eq!(p32.scratch_bytes(1), 0, "FP32 {nx}^3 must need 0 scratch");
        let mut g32: Vec<Complex32> = data
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        p32.forward_with(&mut g32, &mut ws).unwrap();
        assert!(rel_l2_c32(&g32, &cpu_out) < 2e-6, "FP32 3D {nx}^3");
        p32.inverse_normalized_with(&mut g32, &mut ws).unwrap();
        assert!(rel_l2_c32(&g32, &data) < 2e-6, "FP32 3D rt {nx}^3");

        let p64 = HipFftPlan3D::<f64>::new(nx, ny, nz).unwrap();
        assert_eq!(p64.scratch_bytes(1), 0, "ds {nx}^3 must need 0 scratch");
        let mut g64 = data.clone();
        p64.forward_with(&mut g64, &mut ws).unwrap();
        assert!(rel_l2_c64(&g64, &cpu_out) < 1e-13, "ds 3D {nx}^3");

        let rdata = deterministic_real64(nx * ny * nz, (9700 + nx) as u64);
        let cpu_r3 = RfftPlan3D::<f64>::new(nx, ny, nz).unwrap();
        let cpu_rs = cpu_r3.forward(&rdata).unwrap();
        let gpu_r3 = HipRfftPlan3D::<f64>::new(nx, ny, nz).unwrap();
        let mut gpu_rs = vec![Complex64::new(0.0, 0.0); gpu_r3.spectrum_len()];
        gpu_r3.forward_with(&rdata, &mut gpu_rs, &mut ws).unwrap();
        assert!(rel_l2_c64(&gpu_rs, &cpu_rs) < 1e-13, "ds 3D RFFT {nx}^3");
        let mut rrt = vec![0.0_f64; nx * ny * nz];
        gpu_r3
            .inverse_normalized_with(&gpu_rs, &mut rrt, &mut ws)
            .unwrap();
        assert!(rel_l2_f64(&rrt, &rdata) < 1e-13, "ds 3D IRFFT {nx}^3");
    }
}
