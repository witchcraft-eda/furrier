//! Live `wasm32-unknown-unknown` (`+simd128`) verification harness for `furrier-core`.
//!
//! Exports a single `run_wasm_simd_parity()` entry point executed inside Node.js V8 with
//! native WebAssembly `v128` SIMD instructions, verifying:
//! - 1D C2C AoS & Split-Complex SoA (f64 & f32) across codelets, `Radix::R16`,
//!   `VerticalFourStep`, 7-smooth Stockham, Rader primes, and Bluestein primes via Ergün,
//! - 1D RFFT / IRFFT (even, odd, smooth, prime),
//! - 1D, 2D, and 3D NUFFT Types 1 & 2 exercising `WasmF64x2` / `WasmF32x4` ES spreading.

use std::f64::consts::TAU;
use std::vec;
use std::vec::Vec;

use furrier_core::{
    Complex32, Complex64, Direction, FftPlan, Float, MemBuffer, MemStack, NufftOptions,
    NufftPlan1D, NufftPlan2D, NufftPlan3D, RfftPlan, nufft_mode_indices,
};

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_uniform(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u - 0.5
    }

    fn next_c64(&mut self) -> Complex64 {
        Complex64::new(self.next_uniform(), self.next_uniform())
    }
}

fn rel_l2_c64(got: &[Complex64], reference: &[Complex64]) -> f64 {
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for (g, r) in got.iter().zip(reference) {
        let dr = g.re - r.re;
        let di = g.im - r.im;
        diff_sq += dr * dr + di * di;
        ref_sq += r.re * r.re + r.im * r.im;
    }

    diff_sq.sqrt() / ref_sq.sqrt().max(1e-300)
}

fn rel_l2_f64(got: &[f64], reference: &[f64]) -> f64 {
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for (&g, &r) in got.iter().zip(reference) {
        let d = g - r;
        diff_sq += d * d;
        ref_sq += r * r;
    }

    diff_sq.sqrt() / ref_sq.sqrt().max(1e-300)
}

fn ergun_max_err(n: usize, mut eval: impl FnMut(&[Complex64]) -> Vec<Complex64>) -> f64 {
    let mut rng = XorShift64::new(0x51D0_1280 ^ (n as u64));

    // 1. Impulse at m
    let m = if n > 1 { (n * 5 / 13).max(1) % n } else { 0 };
    let mut imp = vec![Complex64::ZERO; n];
    imp[m] = Complex64::ONE;
    let out_imp = eval(&imp);
    let want_imp: Vec<Complex64> = (0..n)
        .map(|k| {
            let km = ((k as u128 * m as u128) % (n as u128)) as f64;
            let (s, c) = (2.0 * km / (n as f64)).sin_cos_pi();
            Complex64::new(c, -s)
        })
        .collect();
    let e_imp = rel_l2_c64(&out_imp, &want_imp);

    // 2. Linearity + shift by 1 + Parseval
    let x: Vec<Complex64> = (0..n).map(|_| rng.next_c64()).collect();
    let y: Vec<Complex64> = (0..n).map(|_| rng.next_c64()).collect();
    let a = Complex64::new(0.67, -0.39);
    let b = Complex64::new(-0.41, 0.73);
    let combo: Vec<Complex64> = x.iter().zip(&y).map(|(&xi, &yi)| a * xi + b * yi).collect();

    let tx = eval(&x);
    let ty = eval(&y);
    let tc = eval(&combo);
    let lin_ref: Vec<Complex64> = tx
        .iter()
        .zip(&ty)
        .map(|(&xi, &yi)| a * xi + b * yi)
        .collect();
    let e_lin = rel_l2_c64(&tc, &lin_ref);

    let mut shifted = vec![Complex64::ZERO; n];
    for j in 0..n {
        shifted[(j + 1) % n] = x[j];
    }
    let ts = eval(&shifted);
    let shift_ref: Vec<Complex64> = (0..n)
        .map(|k| {
            let (s, c) = (2.0 * (k as f64) / (n as f64)).sin_cos_pi();
            tx[k] * Complex64::new(c, -s)
        })
        .collect();
    let e_shift = rel_l2_c64(&ts, &shift_ref);

    let e_in: f64 = x.iter().map(|z| z.re * z.re + z.im * z.im).sum();
    let e_out: f64 = tx.iter().map(|z| z.re * z.re + z.im * z.im).sum::<f64>() / (n as f64);
    let e_parseval = (e_out - e_in).abs() / e_in.max(1e-300);

    e_imp.max(e_lin).max(e_shift).max(e_parseval)
}

/// Returns `0` on full pass, or a positive error code identifying the failing check.
#[unsafe(no_mangle)]
pub extern "C" fn run_wasm_simd_parity() -> u32 {
    #[cfg(not(target_feature = "simd128"))]
    {
        return 999;
    }

    // 1. 1D C2C f64 AoS & Split-Complex SoA across codelets, R16, VerticalFourStep, 7-smooth, primes
    let sizes_f64 = [
        11usize, 16, 17, 29, 48, 49, 61, 64, 80, 127, 128, 147, 240, 256, 257, 343, 512, 1024,
        2048, 4096,
    ];

    for &n in &sizes_f64 {
        let Ok(plan) = FftPlan::<f64>::new(n) else {
            return 10;
        };
        let mut mem_aos = MemBuffer::new(plan.scratch_req());
        let mut mem_soa = MemBuffer::new(plan.split_scratch_req());

        let err_aos = ergun_max_err(n, |inp| {
            let mut buf = inp.to_vec();
            plan.forward_with_stack(&mut buf, MemStack::new(&mut mem_aos))
                .unwrap();
            buf
        });
        if err_aos >= 2e-12 {
            return 1000 + (n as u32);
        }

        let err_soa = ergun_max_err(n, |inp| {
            let mut re: Vec<f64> = inp.iter().map(|z| z.re).collect();
            let mut im: Vec<f64> = inp.iter().map(|z| z.im).collect();
            plan.forward_split_with_stack(&mut re, &mut im, MemStack::new(&mut mem_soa))
                .unwrap();
            re.into_iter()
                .zip(im)
                .map(|(r, i)| Complex64::new(r, i))
                .collect()
        });
        if err_soa >= 2e-12 {
            return 2000 + (n as u32);
        }
    }

    // 2. 1D C2C f32 AoS & Split-Complex SoA
    for &n in &[16usize, 48, 49, 64, 127, 256, 1024, 4096] {
        let Ok(plan) = FftPlan::<f32>::new(n) else {
            return 20;
        };
        let mut mem_aos = MemBuffer::new(plan.scratch_req());
        let mut mem_soa = MemBuffer::new(plan.split_scratch_req());

        let err_aos = ergun_max_err(n, |inp| {
            let mut buf: Vec<Complex32> = inp
                .iter()
                .map(|z| Complex32::new(z.re as f32, z.im as f32))
                .collect();
            plan.forward_with_stack(&mut buf, MemStack::new(&mut mem_aos))
                .unwrap();
            buf.into_iter()
                .map(|z| Complex64::new(z.re as f64, z.im as f64))
                .collect()
        });
        if err_aos >= 5e-5 {
            return 3000 + (n as u32);
        }

        let err_soa = ergun_max_err(n, |inp| {
            let mut re: Vec<f32> = inp.iter().map(|z| z.re as f32).collect();
            let mut im: Vec<f32> = inp.iter().map(|z| z.im as f32).collect();
            plan.forward_split_with_stack(&mut re, &mut im, MemStack::new(&mut mem_soa))
                .unwrap();
            re.into_iter()
                .zip(im)
                .map(|(r, i)| Complex64::new(r as f64, i as f64))
                .collect()
        });
        if err_soa >= 5e-5 {
            return 4000 + (n as u32);
        }
    }

    // 3. 1D RFFT / IRFFT round-trip (f64)
    let mut rng = XorShift64::new(0x52FF_7128);
    for &n in &[16usize, 49, 64, 127, 256, 1024] {
        let x: Vec<f64> = (0..n).map(|_| rng.next_uniform()).collect();
        let Ok(plan) = RfftPlan::<f64>::new(n) else {
            return 30;
        };
        let spec = plan.forward(&x).unwrap();
        let back = plan.inverse_normalized(&spec).unwrap();

        if rel_l2_f64(&back, &x) >= 1e-12 {
            return 5000 + (n as u32);
        }
    }

    // 4. 1D, 2D, and 3D NUFFT (Types 1 & 2) exercising WasmF64x2 / WasmF32x4 ES spreading
    let n1 = 32usize;
    let m1 = 41usize;
    let x1: Vec<f64> = (0..m1).map(|_| rng.next_uniform() * TAU).collect();
    let c1: Vec<Complex64> = (0..m1).map(|_| rng.next_c64()).collect();
    let modes1 = nufft_mode_indices(n1);

    let oracle1: Vec<Complex64> = modes1
        .iter()
        .map(|&k| {
            let mut acc = Complex64::ZERO;
            for (&xj, &cj) in x1.iter().zip(&c1) {
                let (s, c) = (-(k as f64) * xj / core::f64::consts::PI).sin_cos_pi();
                acc += cj * Complex64::new(c, s);
            }
            acc
        })
        .collect();

    let nu1_64 = NufftPlan1D::<f64>::new(n1, NufftOptions::new(1e-12)).unwrap();
    let got1_64 = nu1_64.type1(&x1, &c1, Direction::Forward).unwrap();
    if rel_l2_c64(&got1_64, &oracle1) >= 1e-11 {
        return 6001;
    }

    // f32 NUFFT exercises WasmF32x4 ES kernel & spreading
    let x1_32: Vec<f32> = x1.iter().map(|&v| v as f32).collect();
    let c1_32: Vec<Complex32> = c1
        .iter()
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect();
    let nu1_32 = NufftPlan1D::<f32>::new(n1, NufftOptions::new(1e-5)).unwrap();
    let got1_32: Vec<Complex64> = nu1_32
        .type1(&x1_32, &c1_32, Direction::Forward)
        .unwrap()
        .into_iter()
        .map(|z| Complex64::new(z.re as f64, z.im as f64))
        .collect();
    if rel_l2_c64(&got1_32, &oracle1) >= 5e-5 {
        return 6002;
    }

    // 2D & 3D NUFFT Type 1 / Type 2 adjointness in WASM simd128
    let m2 = 29usize;
    let x2: Vec<f64> = (0..m2).map(|_| rng.next_uniform() * TAU).collect();
    let y2: Vec<f64> = (0..m2).map(|_| rng.next_uniform() * TAU).collect();
    let c2: Vec<Complex64> = (0..m2).map(|_| rng.next_c64()).collect();
    let f2: Vec<Complex64> = (0..48).map(|_| rng.next_c64()).collect();

    let nu2 = NufftPlan2D::<f64>::new(8, 6, NufftOptions::new(1e-12)).unwrap();
    let t1_2 = nu2.type1(&x2, &y2, &c2, Direction::Forward).unwrap();
    let t2_2 = nu2.type2(&x2, &y2, &f2, Direction::Inverse).unwrap();
    let lhs2: Complex64 = t1_2
        .iter()
        .zip(&f2)
        .map(|(a, b)| *a * b.conj())
        .fold(Complex64::ZERO, |acc, z| acc + z);
    let rhs2: Complex64 = c2
        .iter()
        .zip(&t2_2)
        .map(|(a, b)| *a * b.conj())
        .fold(Complex64::ZERO, |acc, z| acc + z);
    if (lhs2 - rhs2).norm() / lhs2.norm().max(1e-30) >= 1e-11 {
        return 6003;
    }

    let m3 = 19usize;
    let x3: Vec<f64> = (0..m3).map(|_| rng.next_uniform() * TAU).collect();
    let y3: Vec<f64> = (0..m3).map(|_| rng.next_uniform() * TAU).collect();
    let z3: Vec<f64> = (0..m3).map(|_| rng.next_uniform() * TAU).collect();
    let c3: Vec<Complex64> = (0..m3).map(|_| rng.next_c64()).collect();
    let f3: Vec<Complex64> = (0..64).map(|_| rng.next_c64()).collect();

    let nu3 = NufftPlan3D::<f64>::new(4, 4, 4, NufftOptions::new(1e-12)).unwrap();
    let t1_3 = nu3.type1(&x3, &y3, &z3, &c3, Direction::Forward).unwrap();
    let t2_3 = nu3.type2(&x3, &y3, &z3, &f3, Direction::Inverse).unwrap();
    let lhs3: Complex64 = t1_3
        .iter()
        .zip(&f3)
        .map(|(a, b)| *a * b.conj())
        .fold(Complex64::ZERO, |acc, z| acc + z);
    let rhs3: Complex64 = c3
        .iter()
        .zip(&t2_3)
        .map(|(a, b)| *a * b.conj())
        .fold(Complex64::ZERO, |acc, z| acc + z);
    if (lhs3 - rhs3).norm() / lhs3.norm().max(1e-30) >= 1e-11 {
        return 6004;
    }

    0
}
