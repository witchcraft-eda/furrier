//! Integration tests for Apple Silicon Metal GPU 1D/2D/3D NUFFT (Types 1, 2, and 3 in both
//! FP32 and ~48-bit double-single) and double-buffered asynchronous `MetalFlight` streaming.

use std::f64::consts::TAU;

use furrier_core::{
    Complex, Complex32, Complex64, Direction, Normalization, NufftOptions, NufftPlan1D,
    NufftPlan2D, NufftPlan3D, nufft_mode_indices,
};
use furrier_metal::{
    MetalContext, MetalConvolver, MetalFftGraph, MetalFftPlan, MetalNufftPlan1D, MetalNufftPlan2D,
    MetalNufftPlan3D, MetalStftPlan, MetalTorusPlan, MetalTorusPlanNd, MetalTorusTruncation,
    MetalWorkspace, metal_nufft1d3, metal_nufft2d3, metal_nufft3d3,
};

fn require_metal() -> Option<&'static MetalContext> {
    let ctx = MetalContext::global();
    if ctx.is_none() && std::env::var("FURRIER_REQUIRE_METAL").as_deref() == Ok("1") {
        panic!("FURRIER_REQUIRE_METAL=1 set, but no Metal GPU device is available");
    }

    ctx
}

fn rel_l2_c64(actual: &[Complex64], expected: &[Complex64]) -> f64 {
    assert_eq!(actual.len(), expected.len());

    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;

    for (a, e) in actual.iter().zip(expected.iter()) {
        let dr = a.re - e.re;
        let di = a.im - e.im;
        err2 += dr * dr + di * di;
        ref2 += e.re * e.re + e.im * e.im;
    }

    (err2 / ref2.max(1e-30)).sqrt()
}

fn rel_l2_c32(actual: &[Complex32], expected: &[Complex64]) -> f64 {
    assert_eq!(actual.len(), expected.len());

    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;

    for (a, e) in actual.iter().zip(expected.iter()) {
        let dr = f64::from(a.re) - e.re;
        let di = f64::from(a.im) - e.im;
        err2 += dr * dr + di * di;
        ref2 += e.re * e.re + e.im * e.im;
    }

    (err2 / ref2.max(1e-30)).sqrt()
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = (*state >> 11) as f64 / ((1u64 << 53) as f64);
    2.0 * bits - 1.0
}

fn cis(angle: f64, dir: Direction) -> Complex64 {
    let (s, c) = angle.sin_cos();
    match dir {
        Direction::Forward => Complex64::new(c, -s),
        Direction::Inverse => Complex64::new(c, s),
    }
}

fn direct_nufft1d1(x: &[f64], c: &[Complex64], n: usize, dir: Direction) -> Vec<Complex64> {
    let modes = nufft_mode_indices(n);
    let mut out = vec![Complex64::new(0.0, 0.0); n];

    for (idx, &k) in modes.iter().enumerate() {
        let mut sum = Complex64::new(0.0, 0.0);
        for (&xj, &cj) in x.iter().zip(c.iter()) {
            let w = cis((k as f64) * xj, dir);
            sum += cj * w;
        }
        out[idx] = sum;
    }

    out
}

fn direct_nufft1d2(x: &[f64], modes: &[Complex64], dir: Direction) -> Vec<Complex64> {
    let ks = nufft_mode_indices(modes.len());
    let mut out = vec![Complex64::new(0.0, 0.0); x.len()];

    for (j, &xj) in x.iter().enumerate() {
        let mut sum = Complex64::new(0.0, 0.0);
        for (&fk, &k) in modes.iter().zip(ks.iter()) {
            sum += fk * cis((k as f64) * xj, dir);
        }
        out[j] = sum;
    }

    out
}

fn direct_nufft2d1(
    x: &[f64],
    y: &[f64],
    c: &[Complex64],
    n0: usize,
    n1: usize,
    dir: Direction,
) -> Vec<Complex64> {
    let k0s = nufft_mode_indices(n0);
    let k1s = nufft_mode_indices(n1);
    let mut out = vec![Complex64::new(0.0, 0.0); n0 * n1];

    for (i0, &k0) in k0s.iter().enumerate() {
        for (i1, &k1) in k1s.iter().enumerate() {
            let mut sum = Complex64::new(0.0, 0.0);
            for j in 0..x.len() {
                sum += c[j] * cis((k0 as f64) * x[j] + (k1 as f64) * y[j], dir);
            }
            out[i0 * n1 + i1] = sum;
        }
    }

    out
}

fn direct_nufft2d2(
    x: &[f64],
    y: &[f64],
    modes: &[Complex64],
    n0: usize,
    n1: usize,
    dir: Direction,
) -> Vec<Complex64> {
    let k0s = nufft_mode_indices(n0);
    let k1s = nufft_mode_indices(n1);
    let mut out = vec![Complex64::new(0.0, 0.0); x.len()];

    for j in 0..x.len() {
        let mut sum = Complex64::new(0.0, 0.0);
        for (i0, &k0) in k0s.iter().enumerate() {
            for (i1, &k1) in k1s.iter().enumerate() {
                sum += modes[i0 * n1 + i1] * cis((k0 as f64) * x[j] + (k1 as f64) * y[j], dir);
            }
        }
        out[j] = sum;
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn direct_nufft3d1(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    c: &[Complex64],
    n0: usize,
    n1: usize,
    n2: usize,
    dir: Direction,
) -> Vec<Complex64> {
    let k0s = nufft_mode_indices(n0);
    let k1s = nufft_mode_indices(n1);
    let k2s = nufft_mode_indices(n2);
    let mut out = vec![Complex64::new(0.0, 0.0); n0 * n1 * n2];

    for (i0, &k0) in k0s.iter().enumerate() {
        for (i1, &k1) in k1s.iter().enumerate() {
            for (i2, &k2) in k2s.iter().enumerate() {
                let mut sum = Complex64::new(0.0, 0.0);
                for j in 0..x.len() {
                    let phase = (k0 as f64) * x[j] + (k1 as f64) * y[j] + (k2 as f64) * z[j];
                    sum += c[j] * cis(phase, dir);
                }
                out[(i0 * n1 + i1) * n2 + i2] = sum;
            }
        }
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn direct_nufft3d2(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    modes: &[Complex64],
    n0: usize,
    n1: usize,
    n2: usize,
    dir: Direction,
) -> Vec<Complex64> {
    let k0s = nufft_mode_indices(n0);
    let k1s = nufft_mode_indices(n1);
    let k2s = nufft_mode_indices(n2);
    let mut out = vec![Complex64::new(0.0, 0.0); x.len()];

    for j in 0..x.len() {
        let mut sum = Complex64::new(0.0, 0.0);
        for (i0, &k0) in k0s.iter().enumerate() {
            for (i1, &k1) in k1s.iter().enumerate() {
                for (i2, &k2) in k2s.iter().enumerate() {
                    let phase = (k0 as f64) * x[j] + (k1 as f64) * y[j] + (k2 as f64) * z[j];
                    sum += modes[(i0 * n1 + i1) * n2 + i2] * cis(phase, dir);
                }
            }
        }
        out[j] = sum;
    }

    out
}

#[test]
fn metal_nufft_1d_types_1_2_f32_and_ds_match_exact_dft_and_adjoint() {
    if require_metal().is_none() {
        return;
    }

    let mut seed = 0x1D_9901_u64;
    let m = 257;
    let mut x64 = Vec::with_capacity(m);
    let mut c64 = Vec::with_capacity(m);

    for i in 0..m {
        // Mix wrapped negative, positive, boundary, and multi-period coordinates.
        let angle = if i == 0 {
            0.0
        } else if i == 1 {
            -TAU * 7.0
        } else if i == 2 {
            TAU * 13.5
        } else {
            lcg(&mut seed) * 20.0
        };
        x64.push(angle);
        c64.push(Complex64::new(lcg(&mut seed), lcg(&mut seed)));
    }

    let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
    let c32: Vec<Complex32> = c64
        .iter()
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect();
    let x32_as_64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();
    let c32_as_64: Vec<Complex64> = c32
        .iter()
        .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
        .collect();

    let mut ws = MetalWorkspace::new().unwrap();

    for &n in &[1usize, 16, 33, 64, 127] {
        let plan_ds = MetalNufftPlan1D::<f64>::new(n, NufftOptions::new(1e-11)).unwrap();
        let plan_f32 = MetalNufftPlan1D::<f32>::new(n, NufftOptions::new(1e-5)).unwrap();
        let cpu = NufftPlan1D::<f64>::new(n, NufftOptions::new(1e-12)).unwrap();

        for dir in [Direction::Forward, Direction::Inverse] {
            let exact1 = direct_nufft1d1(&x64, &c64, n, dir);
            let mut got1_ds = vec![Complex64::new(0.0, 0.0); n];
            plan_ds
                .type1_with(&x64, &c64, &mut got1_ds, dir, &mut ws)
                .unwrap();

            let err1_ds = rel_l2_c64(&got1_ds, &exact1);
            assert!(
                err1_ds < 5e-11,
                "1D DS Type1 N={n} {dir:?}: rel_l2={err1_ds:.3e}"
            );

            let cpu1 = cpu.type1(&x64, &c64, dir).unwrap();
            assert!(rel_l2_c64(&got1_ds, &cpu1) < 5e-11);

            let exact1_f32 = direct_nufft1d1(&x32_as_64, &c32_as_64, n, dir);
            let got1_f32 = plan_f32.type1(&x32, &c32, dir).unwrap();
            let err1_f32 = rel_l2_c32(&got1_f32, &exact1_f32);
            assert!(
                err1_f32 < 5e-5,
                "1D FP32 Type1 N={n} {dir:?}: rel_l2={err1_f32:.3e}"
            );

            let modes64: Vec<Complex64> = (0..n)
                .map(|_| Complex64::new(lcg(&mut seed), lcg(&mut seed)))
                .collect();
            let modes32: Vec<Complex32> = modes64
                .iter()
                .map(|z| Complex32::new(z.re as f32, z.im as f32))
                .collect();
            let modes32_as_64: Vec<Complex64> = modes32
                .iter()
                .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
                .collect();

            let exact2 = direct_nufft1d2(&x64, &modes64, dir);
            let mut got2_ds = vec![Complex64::new(0.0, 0.0); m];
            plan_ds
                .type2_with(&x64, &modes64, &mut got2_ds, dir, &mut ws)
                .unwrap();

            let err2_ds = rel_l2_c64(&got2_ds, &exact2);
            assert!(
                err2_ds < 5e-11,
                "1D DS Type2 N={n} {dir:?}: rel_l2={err2_ds:.3e}"
            );

            let exact2_f32 = direct_nufft1d2(&x32_as_64, &modes32_as_64, dir);
            let got2_f32 = plan_f32.type2(&x32, &modes32, dir).unwrap();
            let err2_f32 = rel_l2_c32(&got2_f32, &exact2_f32);
            assert!(
                err2_f32 < 5e-5,
                "1D FP32 Type2 N={n} {dir:?}: rel_l2={err2_f32:.3e}"
            );
        }

        // Exact discrete adjointness: <Type1(c, Fwd), f> == <c, Type2(f, Inv)>
        let f64_modes: Vec<Complex64> = (0..n)
            .map(|_| Complex64::new(lcg(&mut seed), lcg(&mut seed)))
            .collect();
        let t1 = plan_ds.type1(&x64, &c64, Direction::Forward).unwrap();
        let t2 = plan_ds.type2(&x64, &f64_modes, Direction::Inverse).unwrap();

        let lhs: Complex64 = t1
            .iter()
            .zip(f64_modes.iter())
            .fold(Complex64::new(0.0, 0.0), |acc, (&a, &b)| acc + a * b.conj());
        let rhs: Complex64 = c64
            .iter()
            .zip(t2.iter())
            .fold(Complex64::new(0.0, 0.0), |acc, (&a, &b)| acc + a * b.conj());

        let adj_err = (lhs - rhs).norm() / lhs.norm().max(1.0);
        assert!(adj_err < 1e-11, "1D adjoint error N={n}: {adj_err:.3e}");
    }

    // Empty point set returns zero modes / empty evaluations without GPU fault.
    let plan_empty = MetalNufftPlan1D::<f64>::new(16, NufftOptions::new(1e-9)).unwrap();
    let empty_t1 = plan_empty.type1(&[], &[], Direction::Forward).unwrap();
    assert!(empty_t1.iter().all(|z| z.re == 0.0 && z.im == 0.0));
    let empty_t2 = plan_empty
        .type2(&[], &empty_t1, Direction::Inverse)
        .unwrap();
    assert!(empty_t2.is_empty());
}

#[test]
fn metal_nufft_2d_types_1_2_f32_and_ds_match_exact_dft_and_cpu() {
    if require_metal().is_none() {
        return;
    }

    let mut seed = 0x2D_7722_u64;
    let m = 180;
    let x64: Vec<f64> = (0..m).map(|_| lcg(&mut seed) * TAU).collect();
    let y64: Vec<f64> = (0..m).map(|_| lcg(&mut seed) * TAU).collect();
    let c64: Vec<Complex64> = (0..m)
        .map(|_| Complex64::new(lcg(&mut seed), lcg(&mut seed)))
        .collect();

    let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
    let y32: Vec<f32> = y64.iter().map(|&v| v as f32).collect();
    let c32: Vec<Complex32> = c64
        .iter()
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect();
    let x32_64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();
    let y32_64: Vec<f64> = y32.iter().map(|&v| f64::from(v)).collect();
    let c32_64: Vec<Complex64> = c32
        .iter()
        .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
        .collect();

    for &(n0, n1) in &[(12usize, 15usize), (24, 32)] {
        let plan_ds = MetalNufftPlan2D::<f64>::new(n0, n1, NufftOptions::new(1e-11)).unwrap();
        let plan_f32 = MetalNufftPlan2D::<f32>::new(n0, n1, NufftOptions::new(1e-5)).unwrap();
        let cpu = NufftPlan2D::<f64>::new(n0, n1, NufftOptions::new(1e-12)).unwrap();

        let exact1 = direct_nufft2d1(&x64, &y64, &c64, n0, n1, Direction::Forward);
        let got1_ds = plan_ds.type1(&x64, &y64, &c64, Direction::Forward).unwrap();
        let cpu1 = cpu.type1(&x64, &y64, &c64, Direction::Forward).unwrap();

        let err1_ds = rel_l2_c64(&got1_ds, &exact1);
        assert!(
            err1_ds < 5e-11,
            "2D DS Type1 ({n0},{n1}): rel_l2={err1_ds:.3e}"
        );
        assert!(rel_l2_c64(&got1_ds, &cpu1) < 5e-11);

        let exact1_f32 = direct_nufft2d1(&x32_64, &y32_64, &c32_64, n0, n1, Direction::Forward);
        let got1_f32 = plan_f32
            .type1(&x32, &y32, &c32, Direction::Forward)
            .unwrap();
        let err1_f32 = rel_l2_c32(&got1_f32, &exact1_f32);
        assert!(
            err1_f32 < 5e-5,
            "2D FP32 Type1 ({n0},{n1}): rel_l2={err1_f32:.3e}"
        );

        let modes64: Vec<Complex64> = (0..n0 * n1)
            .map(|_| Complex64::new(lcg(&mut seed), lcg(&mut seed)))
            .collect();
        let modes32: Vec<Complex32> = modes64
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        let modes32_64: Vec<Complex64> = modes32
            .iter()
            .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
            .collect();

        let exact2 = direct_nufft2d2(&x64, &y64, &modes64, n0, n1, Direction::Inverse);
        let got2_ds = plan_ds
            .type2(&x64, &y64, &modes64, Direction::Inverse)
            .unwrap();
        let err2_ds = rel_l2_c64(&got2_ds, &exact2);
        assert!(
            err2_ds < 5e-11,
            "2D DS Type2 ({n0},{n1}): rel_l2={err2_ds:.3e}"
        );

        let exact2_f32 = direct_nufft2d2(&x32_64, &y32_64, &modes32_64, n0, n1, Direction::Inverse);
        let got2_f32 = plan_f32
            .type2(&x32, &y32, &modes32, Direction::Inverse)
            .unwrap();
        let err2_f32 = rel_l2_c32(&got2_f32, &exact2_f32);
        assert!(
            err2_f32 < 5e-5,
            "2D FP32 Type2 ({n0},{n1}): rel_l2={err2_f32:.3e}"
        );

        // Discrete adjointness check
        let lhs: Complex64 = got1_ds
            .iter()
            .zip(modes64.iter())
            .fold(Complex64::new(0.0, 0.0), |acc, (&a, &b)| acc + a * b.conj());
        let rhs: Complex64 = c64
            .iter()
            .zip(got2_ds.iter())
            .fold(Complex64::new(0.0, 0.0), |acc, (&a, &b)| acc + a * b.conj());
        let adj_err = (lhs - rhs).norm() / lhs.norm().max(1.0);
        assert!(
            adj_err < 1e-11,
            "2D adjoint error ({n0},{n1}): {adj_err:.3e}"
        );
    }
}

#[test]
fn metal_nufft_3d_types_1_2_f32_and_ds_match_exact_dft_and_cpu() {
    if require_metal().is_none() {
        return;
    }

    let mut seed = 0x3D_5533_u64;
    let m = 96;
    let x64: Vec<f64> = (0..m).map(|_| lcg(&mut seed) * TAU).collect();
    let y64: Vec<f64> = (0..m).map(|_| lcg(&mut seed) * TAU).collect();
    let z64: Vec<f64> = (0..m).map(|_| lcg(&mut seed) * TAU).collect();
    let c64: Vec<Complex64> = (0..m)
        .map(|_| Complex64::new(lcg(&mut seed), lcg(&mut seed)))
        .collect();

    let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
    let y32: Vec<f32> = y64.iter().map(|&v| v as f32).collect();
    let z32: Vec<f32> = z64.iter().map(|&v| v as f32).collect();
    let c32: Vec<Complex32> = c64
        .iter()
        .map(|v| Complex32::new(v.re as f32, v.im as f32))
        .collect();
    let x32_64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();
    let y32_64: Vec<f64> = y32.iter().map(|&v| f64::from(v)).collect();
    let z32_64: Vec<f64> = z32.iter().map(|&v| f64::from(v)).collect();
    let c32_64: Vec<Complex64> = c32
        .iter()
        .map(|v| Complex64::new(f64::from(v.re), f64::from(v.im)))
        .collect();

    let (n0, n1, n2) = (6usize, 7usize, 9usize);
    let plan_ds = MetalNufftPlan3D::<f64>::new(n0, n1, n2, NufftOptions::new(1e-11)).unwrap();
    let plan_f32 = MetalNufftPlan3D::<f32>::new(n0, n1, n2, NufftOptions::new(1e-5)).unwrap();
    let cpu = NufftPlan3D::<f64>::new(n0, n1, n2, NufftOptions::new(1e-12)).unwrap();

    let exact1 = direct_nufft3d1(&x64, &y64, &z64, &c64, n0, n1, n2, Direction::Forward);
    let got1_ds = plan_ds
        .type1(&x64, &y64, &z64, &c64, Direction::Forward)
        .unwrap();
    let cpu1 = cpu
        .type1(&x64, &y64, &z64, &c64, Direction::Forward)
        .unwrap();

    let err1_ds = rel_l2_c64(&got1_ds, &exact1);
    assert!(err1_ds < 5e-11, "3D DS Type1: rel_l2={err1_ds:.3e}");
    assert!(rel_l2_c64(&got1_ds, &cpu1) < 5e-11);

    let exact1_f32 = direct_nufft3d1(
        &x32_64,
        &y32_64,
        &z32_64,
        &c32_64,
        n0,
        n1,
        n2,
        Direction::Forward,
    );
    let got1_f32 = plan_f32
        .type1(&x32, &y32, &z32, &c32, Direction::Forward)
        .unwrap();
    let err1_f32 = rel_l2_c32(&got1_f32, &exact1_f32);
    assert!(err1_f32 < 5e-5, "3D FP32 Type1: rel_l2={err1_f32:.3e}");

    let modes64: Vec<Complex64> = (0..n0 * n1 * n2)
        .map(|_| Complex64::new(lcg(&mut seed), lcg(&mut seed)))
        .collect();
    let modes32: Vec<Complex32> = modes64
        .iter()
        .map(|v| Complex32::new(v.re as f32, v.im as f32))
        .collect();
    let modes32_64: Vec<Complex64> = modes32
        .iter()
        .map(|v| Complex64::new(f64::from(v.re), f64::from(v.im)))
        .collect();

    let exact2 = direct_nufft3d2(&x64, &y64, &z64, &modes64, n0, n1, n2, Direction::Inverse);
    let got2_ds = plan_ds
        .type2(&x64, &y64, &z64, &modes64, Direction::Inverse)
        .unwrap();
    let err2_ds = rel_l2_c64(&got2_ds, &exact2);
    assert!(err2_ds < 5e-11, "3D DS Type2: rel_l2={err2_ds:.3e}");

    let exact2_f32 = direct_nufft3d2(
        &x32_64,
        &y32_64,
        &z32_64,
        &modes32_64,
        n0,
        n1,
        n2,
        Direction::Inverse,
    );
    let got2_f32 = plan_f32
        .type2(&x32, &y32, &z32, &modes32, Direction::Inverse)
        .unwrap();
    let err2_f32 = rel_l2_c32(&got2_f32, &exact2_f32);
    assert!(err2_f32 < 5e-5, "3D FP32 Type2: rel_l2={err2_f32:.3e}");

    let lhs: Complex64 = got1_ds
        .iter()
        .zip(modes64.iter())
        .fold(Complex64::new(0.0, 0.0), |acc, (&a, &b)| acc + a * b.conj());
    let rhs: Complex64 = c64
        .iter()
        .zip(got2_ds.iter())
        .fold(Complex64::new(0.0, 0.0), |acc, (&a, &b)| acc + a * b.conj());
    let adj_err = (lhs - rhs).norm() / lhs.norm().max(1.0);
    assert!(adj_err < 1e-11, "3D adjoint error: {adj_err:.3e}");
}

#[test]
fn metal_nufft_type3_1d_2d_3d_match_exact_dft() {
    if require_metal().is_none() {
        return;
    }

    let mut seed = 0x33_1234_u64;
    let m = 48;
    let k = 37;

    let x: Vec<f64> = (0..m).map(|_| 10.0 + 1.8 * lcg(&mut seed)).collect();
    let y: Vec<f64> = (0..m).map(|_| -4.0 + 1.5 * lcg(&mut seed)).collect();
    let z: Vec<f64> = (0..m).map(|_| 2.5 + 1.2 * lcg(&mut seed)).collect();
    let c: Vec<Complex64> = (0..m)
        .map(|_| Complex64::new(lcg(&mut seed), lcg(&mut seed)))
        .collect();

    let s: Vec<f64> = (0..k).map(|_| 3.0 + 4.0 * lcg(&mut seed)).collect();
    let t: Vec<f64> = (0..k).map(|_| -2.0 + 3.5 * lcg(&mut seed)).collect();
    let u: Vec<f64> = (0..k).map(|_| 1.0 + 2.5 * lcg(&mut seed)).collect();

    // 1D Type 3 (DS + FP32)
    let exact1d: Vec<Complex64> = (0..k)
        .map(|idx| {
            (0..m).fold(Complex64::new(0.0, 0.0), |acc, j| {
                acc + c[j] * cis(s[idx] * x[j], Direction::Forward)
            })
        })
        .collect();
    let got1d = metal_nufft1d3(&x, &c, &s, Direction::Forward, 1e-10).unwrap();
    let err1d = rel_l2_c64(&got1d, &exact1d);
    assert!(err1d < 2e-10, "1D Type3 DS: rel_l2={err1d:.3e}");

    let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let s32: Vec<f32> = s.iter().map(|&v| v as f32).collect();
    let c32: Vec<Complex32> = c
        .iter()
        .map(|v| Complex32::new(v.re as f32, v.im as f32))
        .collect();
    let got1d_f32 = metal_nufft1d3(&x32, &c32, &s32, Direction::Forward, 1e-5).unwrap();
    let err1d_f32 = rel_l2_c32(&got1d_f32, &exact1d);
    assert!(err1d_f32 < 2e-4, "1D Type3 FP32: rel_l2={err1d_f32:.3e}");

    // 2D Type 3 (DS)
    let exact2d: Vec<Complex64> = (0..k)
        .map(|idx| {
            (0..m).fold(Complex64::new(0.0, 0.0), |acc, j| {
                acc + c[j] * cis(s[idx] * x[j] + t[idx] * y[j], Direction::Inverse)
            })
        })
        .collect();
    let got2d = metal_nufft2d3(&x, &y, &c, &s, &t, Direction::Inverse, 1e-10).unwrap();
    let err2d = rel_l2_c64(&got2d, &exact2d);
    assert!(err2d < 2e-10, "2D Type3 DS: rel_l2={err2d:.3e}");

    // 3D Type 3 (DS)
    let exact3d: Vec<Complex64> = (0..k)
        .map(|idx| {
            (0..m).fold(Complex64::new(0.0, 0.0), |acc, j| {
                acc + c[j]
                    * cis(
                        s[idx] * x[j] + t[idx] * y[j] + u[idx] * z[j],
                        Direction::Forward,
                    )
            })
        })
        .collect();
    let got3d = metal_nufft3d3(&x, &y, &z, &c, &s, &t, &u, Direction::Forward, 1e-10).unwrap();
    let err3d = rel_l2_c64(&got3d, &exact3d);
    assert!(err3d < 2e-10, "3D Type3 DS: rel_l2={err3d:.3e}");
}

#[test]
fn prepared_metal_graph_async_flights_and_timed_receipts() {
    let Some(ctx) = require_metal() else {
        return;
    };

    let plan = MetalFftPlan::<f64>::new(256).unwrap();

    let mut buf_a = ctx.alloc_shared::<[f32; 4]>(256).unwrap();
    let mut buf_b = ctx.alloc_shared::<[f32; 4]>(256).unwrap();
    buf_a.as_mut_slice::<[f32; 4]>(256)[0] = [1.0, 0.0, 0.0, 0.0];
    buf_b.as_mut_slice::<[f32; 4]>(256)[0] = [2.5, 0.0, -1.5, 0.0];

    let mut graph_a = MetalFftGraph::with_context(ctx);
    plan.encode_shared(
        &buf_a,
        None,
        1,
        Direction::Forward,
        Normalization::Unnormalized,
        &mut graph_a,
    )
    .unwrap();
    plan.encode_shared(
        &buf_a,
        None,
        1,
        Direction::Inverse,
        Normalization::Normalized,
        &mut graph_a,
    )
    .unwrap();

    let mut graph_b = MetalFftGraph::with_context(ctx);
    plan.encode_shared(
        &buf_b,
        None,
        1,
        Direction::Forward,
        Normalization::Unnormalized,
        &mut graph_b,
    )
    .unwrap();

    let prep_a = graph_a.prepare().unwrap();
    let prep_b = graph_b.prepare().unwrap();
    assert!(!prep_a.is_empty());
    assert!(!prep_b.is_empty());

    // Submit both prepared graphs concurrently in flight on Metal.
    // SAFETY: `buf_a` and `buf_b` are disjoint and not mutated on CPU until flights complete.
    let flight_a = unsafe { prep_a.submit_async().unwrap() };
    let flight_b = unsafe { prep_b.submit_async().unwrap() };

    let receipt_a = flight_a.wait().unwrap();
    let receipt_b = flight_b.wait().unwrap();
    let _ = (
        receipt_a.effective_elapsed_us(),
        receipt_b.effective_elapsed_us(),
    );

    drop(prep_a);
    drop(graph_a);
    drop(prep_b);
    drop(graph_b);

    let a0 = buf_a.as_slice::<[f32; 4]>(256)[0];
    assert!((a0[0] - 1.0).abs() < 1e-6 && a0[2].abs() < 1e-6);

    let b_last = buf_b.as_slice::<[f32; 4]>(256)[255];
    assert!((b_last[0] - 2.5).abs() < 1e-6 && (b_last[2] + 1.5).abs() < 1e-6);

    // Timed workspace execution on a graph with transient scratch.
    let mut ws = MetalWorkspace::with_context(ctx);
    let mut timed_graph = MetalFftGraph::with_context(ctx);
    let tmp = timed_graph.alloc_transient(256 * 16).unwrap();
    plan.encode_shared(
        tmp,
        None,
        1,
        Direction::Forward,
        Normalization::Unnormalized,
        &mut timed_graph,
    )
    .unwrap();

    // SAFETY: `tmp` is a graph-managed transient backed by `ws`.
    let receipt = unsafe { timed_graph.execute_with_workspace_timed(&mut ws).unwrap() };
    let _ = receipt.wall_elapsed_us;
}

#[test]
fn metal_flight_double_buffered_streams_match_synchronous_plans() {
    if require_metal().is_none() {
        return;
    }

    let mut seed = 0xF1_1647_u64;

    // 1. MetalStftPlan::stft_stream (varying chunk lengths across 0, 1, 2, 3, 7 chunks)
    let win: Vec<f64> = (0..64)
        .map(|i| 0.5 - 0.5 * (TAU * (i as f64) / 64.0).cos())
        .collect();
    let stft = MetalStftPlan::<f64>::new(&win, 32, 128, true).unwrap();

    let stft_sigs: Vec<Vec<f64>> = [192usize, 256, 320, 224, 288, 160, 384]
        .iter()
        .map(|&len| (0..len).map(|_| lcg(&mut seed)).collect())
        .collect();
    let stft_refs: Vec<&[f64]> = stft_sigs.iter().map(Vec::as_slice).collect();

    assert!(stft.stft_stream(&[]).unwrap().is_empty());

    for count in [1usize, 2, 3, 4, 7] {
        let streamed = stft.stft_stream(&stft_refs[..count]).unwrap();
        assert_eq!(streamed.len(), count);

        for (got, &sig) in streamed.iter().zip(stft_refs[..count].iter()) {
            let expected = stft.stft(sig).unwrap();
            assert_eq!(got, &expected, "STFT stream mismatch for count={count}");
        }
    }

    // 2. MetalConvolver::convolve_stream & correlate_stream (f32 and f64 DS)
    let kernel: Vec<f64> = (0..37).map(|_| lcg(&mut seed)).collect();
    let conv = MetalConvolver::<f64>::new(200, &kernel).unwrap();
    let conv_sigs: Vec<Vec<f64>> = (0..6)
        .map(|_| (0..200).map(|_| lcg(&mut seed)).collect())
        .collect();
    let conv_refs: Vec<&[f64]> = conv_sigs.iter().map(Vec::as_slice).collect();

    let conv_stream = conv.convolve_stream(&conv_refs).unwrap();
    let corr_stream = conv.correlate_stream(&conv_refs).unwrap();

    for (i, &sig) in conv_refs.iter().enumerate() {
        assert_eq!(conv_stream[i], conv.convolve(sig).unwrap());
        assert_eq!(corr_stream[i], conv.correlate(sig).unwrap());
    }

    // 3. MetalTorusPlan::ifft_real_stream & fft_real_stream (2-tone Diamond)
    let torus =
        MetalTorusPlan::<f64>::two_tone(1.0e9, 3, 1.15e9, 2, MetalTorusTruncation::Diamond, 2)
            .unwrap();
    let torus_specs: Vec<Vec<Complex64>> = (0..5)
        .map(|_| {
            let mut s = vec![Complex64::new(0.0, 0.0); torus.num_tones()];
            s[0] = Complex64::new(lcg(&mut seed), 0.0);
            for z in &mut s[1..] {
                *z = Complex64::new(lcg(&mut seed), lcg(&mut seed));
            }
            s
        })
        .collect();
    let spec_refs: Vec<&[Complex64]> = torus_specs.iter().map(Vec::as_slice).collect();

    let samples_stream = torus.ifft_real_stream(&spec_refs).unwrap();
    let sample_refs: Vec<&[f64]> = samples_stream.iter().map(Vec::as_slice).collect();
    let back_stream = torus.fft_real_stream(&sample_refs).unwrap();

    for (i, &spec) in spec_refs.iter().enumerate() {
        assert_eq!(samples_stream[i], torus.ifft_real(spec).unwrap());
        let err = rel_l2_c64(&back_stream[i], spec);
        assert!(
            err < 1e-11,
            "MetalTorusPlan stream round-trip err={err:.3e}"
        );
    }

    // 4. MetalTorusPlanNd::ifft_real_stream & fft_real_stream (3-tone Diamond)
    let torus3 = MetalTorusPlanNd::<f32>::new(
        &[1.0e9, 1.1e9, 1.11e9],
        &[2, 1, 1],
        MetalTorusTruncation::Diamond,
        2,
    )
    .unwrap();
    let specs3: Vec<Vec<Complex32>> = (0..5)
        .map(|_| {
            let mut s = vec![Complex::new(0.0_f32, 0.0_f32); torus3.num_tones()];
            s[0] = Complex32::new(lcg(&mut seed) as f32, 0.0);
            for z in &mut s[1..] {
                *z = Complex32::new(lcg(&mut seed) as f32, lcg(&mut seed) as f32);
            }
            s
        })
        .collect();
    let spec3_refs: Vec<&[Complex32]> = specs3.iter().map(Vec::as_slice).collect();

    let samp3_stream = torus3.ifft_real_stream(&spec3_refs).unwrap();
    let samp3_refs: Vec<&[f32]> = samp3_stream.iter().map(Vec::as_slice).collect();
    let back3_stream = torus3.fft_real_stream(&samp3_refs).unwrap();

    for (i, &spec) in spec3_refs.iter().enumerate() {
        assert_eq!(samp3_stream[i], torus3.ifft_real(spec).unwrap());
        let expected_back = torus3.fft_real(&samp3_stream[i]).unwrap();
        assert_eq!(back3_stream[i], expected_back);
    }

    // 5. Multi-window streaming (> 16 chunks) validates sliding-window wraparound cleanly.
    let long_conv_sigs: Vec<Vec<f64>> = (0..19)
        .map(|_| (0..200).map(|_| lcg(&mut seed)).collect())
        .collect();
    let long_conv_refs: Vec<&[f64]> = long_conv_sigs.iter().map(Vec::as_slice).collect();
    let long_stream = conv.convolve_stream(&long_conv_refs).unwrap();

    assert_eq!(long_stream.len(), 19);
    for (got, &sig) in long_stream.iter().zip(long_conv_refs.iter()) {
        assert_eq!(got, &conv.convolve(sig).unwrap());
    }
}

#[test]
fn metal_nufft_1d_shared_with_indexed_uma_matches_exact_dft() {
    let Some(ctx) = require_metal() else {
        return;
    };

    let mut seed = 0x5A_7123_u64;
    let m = 211usize;
    let n = 64usize;

    let x64: Vec<f64> = (0..m).map(|_| lcg(&mut seed) * TAU).collect();
    let c64: Vec<Complex64> = (0..m)
        .map(|_| Complex64::new(lcg(&mut seed), lcg(&mut seed)))
        .collect();
    let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
    let c32: Vec<Complex32> = c64
        .iter()
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect();
    let x32_64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();
    let c32_64: Vec<Complex64> = c32
        .iter()
        .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
        .collect();

    let mut ws = MetalWorkspace::with_context(ctx);
    let plan64 = MetalNufftPlan1D::<f64>::new(n, NufftOptions::new(1e-11)).unwrap();
    let plan32 = MetalNufftPlan1D::<f32>::new(n, NufftOptions::new(1e-5)).unwrap();

    let mut c64_buf = ctx.alloc_shared::<[f32; 4]>(m).unwrap();
    let mut m64_buf = ctx.alloc_shared::<[f32; 4]>(n).unwrap();
    let mut e64_buf = ctx.alloc_shared::<[f32; 4]>(m).unwrap();
    furrier_metal::upload_complex_shared::<f64>(&c64, &mut c64_buf).unwrap();

    plan64
        .type1_shared_with(&x64, &c64_buf, &mut m64_buf, Direction::Forward, &mut ws)
        .unwrap();
    plan64
        .type2_shared_with(&x64, &m64_buf, &mut e64_buf, Direction::Inverse, &mut ws)
        .unwrap();

    let mut got_m64 = vec![Complex64::ZERO; n];
    let mut got_e64 = vec![Complex64::ZERO; m];
    furrier_metal::download_complex_shared::<f64>(&m64_buf, &mut got_m64).unwrap();
    furrier_metal::download_complex_shared::<f64>(&e64_buf, &mut got_e64).unwrap();

    let exact_m64 = direct_nufft1d1(&x64, &c64, n, Direction::Forward);
    let exact_e64 = direct_nufft1d2(&x64, &exact_m64, Direction::Inverse);
    assert!(rel_l2_c64(&got_m64, &exact_m64) < 5e-11);
    assert!(rel_l2_c64(&got_e64, &exact_e64) < 5e-11);

    let mut c32_buf = ctx.alloc_shared::<[f32; 2]>(m).unwrap();
    let mut m32_buf = ctx.alloc_shared::<[f32; 2]>(n).unwrap();
    let mut e32_buf = ctx.alloc_shared::<[f32; 2]>(m).unwrap();
    furrier_metal::upload_complex_shared::<f32>(&c32, &mut c32_buf).unwrap();

    plan32
        .type1_shared_with(&x32, &c32_buf, &mut m32_buf, Direction::Forward, &mut ws)
        .unwrap();
    plan32
        .type2_shared_with(&x32, &m32_buf, &mut e32_buf, Direction::Inverse, &mut ws)
        .unwrap();

    let mut got_m32 = vec![Complex32::ZERO; n];
    let mut got_e32 = vec![Complex32::ZERO; m];
    furrier_metal::download_complex_shared::<f32>(&m32_buf, &mut got_m32).unwrap();
    furrier_metal::download_complex_shared::<f32>(&e32_buf, &mut got_e32).unwrap();

    let exact_m32 = direct_nufft1d1(&x32_64, &c32_64, n, Direction::Forward);
    let exact_e32 = direct_nufft1d2(&x32_64, &exact_m32, Direction::Inverse);
    assert!(rel_l2_c32(&got_m32, &exact_m32) < 5e-5);
    assert!(rel_l2_c32(&got_e32, &exact_e32) < 5e-5);
}
