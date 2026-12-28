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

mod graphs_and_streaming;
