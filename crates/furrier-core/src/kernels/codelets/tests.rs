use super::*;
use crate::twiddle::twiddle;

fn sample_data<F: Float>(n: usize) -> Vec<Complex<F>> {
    (0..n)
        .map(|i| {
            let t = (i as f64) + 0.5;
            Complex::new(
                F::from_f64((t * 0.67).sin() * 2.5 - 0.3),
                F::from_f64((t * 1.13).cos() * 2.0 + 0.4),
            )
        })
        .collect()
}

#[test]
fn neon_codelets_16_32_64_match_portable_closely() {
    for inverse in [false, true] {
        // N = 16
        let mut p16_64 = sample_data::<f64>(16);
        let mut n16_64 = p16_64.clone();
        fft_16_portable(&mut p16_64, inverse);
        assert!(neon_codelets::try_fft_16(&mut n16_64, inverse));

        for (i, (a, b)) in p16_64.iter().zip(n16_64.iter()).enumerate() {
            assert!(
                (a.re - b.re).abs() < 1e-13 && (a.im - b.im).abs() < 1e-13,
                "fft16 f64 inv={inverse} i={i}"
            );
        }

        let mut p16_32 = sample_data::<f32>(16);
        let mut n16_32 = p16_32.clone();
        fft_16_portable(&mut p16_32, inverse);
        assert!(neon_codelets::try_fft_16(&mut n16_32, inverse));

        for (i, (a, b)) in p16_32.iter().zip(n16_32.iter()).enumerate() {
            assert!(
                (a.re - b.re).abs() < 1e-5 && (a.im - b.im).abs() < 1e-5,
                "fft16 f32 inv={inverse} i={i}"
            );
        }

        // N = 32 (single forward twiddle table, conjugated on inverse)
        let mut tw32_64 = [Complex::new(1.0_f64, 0.0); 24];
        let mut tw32_32 = [Complex::new(1.0_f32, 0.0); 24];
        for k1 in 1..4 {
            for n2 in 0..8 {
                tw32_64[(k1 - 1) * 8 + n2] = twiddle(k1 * n2, 32, false);
                tw32_32[(k1 - 1) * 8 + n2] = twiddle(k1 * n2, 32, false);
            }
        }

        let mut p32_64 = sample_data::<f64>(32);
        let mut n32_64 = p32_64.clone();
        fft_32_portable(&mut p32_64, &tw32_64, inverse);
        assert!(neon_codelets::try_fft_32(&mut n32_64, &tw32_64, inverse));

        for (i, (a, b)) in p32_64.iter().zip(n32_64.iter()).enumerate() {
            assert!(
                (a.re - b.re).abs() < 1e-13 && (a.im - b.im).abs() < 1e-13,
                "fft32 f64 inv={inverse} i={i}"
            );
        }

        let mut p32_32 = sample_data::<f32>(32);
        let mut n32_32 = p32_32.clone();
        fft_32_portable(&mut p32_32, &tw32_32, inverse);
        assert!(neon_codelets::try_fft_32(&mut n32_32, &tw32_32, inverse));

        for (i, (a, b)) in p32_32.iter().zip(n32_32.iter()).enumerate() {
            assert!(
                (a.re - b.re).abs() < 1e-5 && (a.im - b.im).abs() < 1e-5,
                "fft32 f32 inv={inverse} i={i}"
            );
        }

        // N = 64 (single forward twiddle table, conjugated on inverse)
        let mut tw64_64 = [Complex::new(1.0_f64, 0.0); 56];
        let mut tw64_32 = [Complex::new(1.0_f32, 0.0); 56];
        for k1 in 1..8 {
            for n2 in 0..8 {
                tw64_64[(k1 - 1) * 8 + n2] = twiddle(k1 * n2, 64, false);
                tw64_32[(k1 - 1) * 8 + n2] = twiddle(k1 * n2, 64, false);
            }
        }

        let mut p64_64 = sample_data::<f64>(64);
        let mut n64_64 = p64_64.clone();
        fft_64_portable(&mut p64_64, &tw64_64, inverse);
        assert!(neon_codelets::try_fft_64(&mut n64_64, &tw64_64, inverse));

        for (i, (a, b)) in p64_64.iter().zip(n64_64.iter()).enumerate() {
            assert!(
                (a.re - b.re).abs() < 1e-12 && (a.im - b.im).abs() < 1e-12,
                "fft64 f64 inv={inverse} i={i}"
            );
        }

        let mut p64_32 = sample_data::<f32>(64);
        let mut n64_32 = p64_32.clone();
        fft_64_portable(&mut p64_32, &tw64_32, inverse);
        assert!(neon_codelets::try_fft_64(&mut n64_32, &tw64_32, inverse));

        for (i, (a, b)) in p64_32.iter().zip(n64_32.iter()).enumerate() {
            assert!(
                (a.re - b.re).abs() < 2e-5 && (a.im - b.im).abs() < 2e-5,
                "fft64 f32 inv={inverse} i={i}"
            );
        }

        // N = 128
        let mut tw128_64 = [Complex::new(1.0_f64, 0.0); 112];
        let mut tw128_32 = [Complex::new(1.0_f32, 0.0); 112];
        for k1 in 1..8 {
            for n2 in 0..16 {
                tw128_64[(k1 - 1) * 16 + n2] = twiddle(k1 * n2, 128, false);
                tw128_32[(k1 - 1) * 16 + n2] = twiddle(k1 * n2, 128, false);
            }
        }

        let mut p128_64 = sample_data::<f64>(128);
        let mut n128_64 = p128_64.clone();
        fft_128_portable(&mut p128_64, &tw128_64, inverse);
        assert!(neon_codelets::try_fft_128(&mut n128_64, &tw128_64, inverse));

        for (i, (a, b)) in p128_64.iter().zip(n128_64.iter()).enumerate() {
            assert!(
                (a.re - b.re).abs() < 1e-12 && (a.im - b.im).abs() < 1e-12,
                "fft128 f64 inv={inverse} i={i}"
            );
        }

        let mut p128_32 = sample_data::<f32>(128);
        let mut n128_32 = p128_32.clone();
        fft_128_portable(&mut p128_32, &tw128_32, inverse);
        assert!(neon_codelets::try_fft_128(&mut n128_32, &tw128_32, inverse));

        for (i, (a, b)) in p128_32.iter().zip(n128_32.iter()).enumerate() {
            assert!(
                (a.re - b.re).abs() < 3e-5 && (a.im - b.im).abs() < 3e-5,
                "fft128 f32 inv={inverse} i={i}"
            );
        }
    }
}

#[test]
fn neon_direct_cols_match_scalar_columns() {
    let mut tw32_64 = [Complex::new(1.0_f64, 0.0); 24];
    let mut tw32_32 = [Complex::new(1.0_f32, 0.0); 24];
    for k1 in 1..4 {
        for n2 in 0..8 {
            tw32_64[(k1 - 1) * 8 + n2] = twiddle(k1 * n2, 32, false);
            tw32_32[(k1 - 1) * 8 + n2] = twiddle(k1 * n2, 32, false);
        }
    }

    let mut tw64_64 = [Complex::new(1.0_f64, 0.0); 56];
    let mut tw64_32 = [Complex::new(1.0_f32, 0.0); 56];
    for k1 in 1..8 {
        for n2 in 0..8 {
            tw64_64[(k1 - 1) * 8 + n2] = twiddle(k1 * n2, 64, false);
            tw64_32[(k1 - 1) * 8 + n2] = twiddle(k1 * n2, 64, false);
        }
    }

    for &(rows, cols) in &[
        (2usize, 5usize),
        (4, 7),
        (8, 9),
        (16, 8),
        (16, 11),
        (32, 16),
        (32, 17),
        (64, 32),
        (64, 33),
        (64, 64),
    ] {
        for inverse in [false, true] {
            for scale_on in [false, true] {
                let s64 = scale_on.then_some(1.0 / ((rows * cols) as f64));
                let mut got64 = sample_data::<f64>(rows * cols);
                let mut want64 = got64.clone();

                for c in 0..cols {
                    let mut col: Vec<Complex<f64>> =
                        (0..rows).map(|r| want64[r * cols + c]).collect();
                    match rows {
                        2 => fft_2(&mut col),
                        4 => fft_4(&mut col, inverse),
                        8 => fft_8(&mut col, inverse),
                        16 => fft_16_portable(&mut col, inverse),
                        32 => fft_32_portable(&mut col, &tw32_64, inverse),
                        64 => fft_64_portable(&mut col, &tw64_64, inverse),
                        _ => unreachable!(),
                    }
                    for r in 0..rows {
                        let z = col[r];
                        want64[r * cols + c] = match s64 {
                            Some(s) => Complex::new(z.re * s, z.im * s),
                            None => z,
                        };
                    }
                }

                assert!(neon_codelets::try_fft_cols_direct(
                    &mut got64,
                    rows,
                    cols,
                    Some(&tw32_64),
                    Some(&tw64_64),
                    inverse,
                    s64,
                ));

                for (i, (g, w)) in got64.iter().zip(want64.iter()).enumerate() {
                    assert!(
                        (g.re - w.re).abs() < 1e-12 && (g.im - w.im).abs() < 1e-12,
                        "f64 {rows}x{cols} inv={inverse} scale={scale_on} i={i}"
                    );
                }

                let s32 = scale_on.then_some(1.0 / ((rows * cols) as f32));
                let mut got32 = sample_data::<f32>(rows * cols);
                let mut want32 = got32.clone();

                for c in 0..cols {
                    let mut col: Vec<Complex<f32>> =
                        (0..rows).map(|r| want32[r * cols + c]).collect();
                    match rows {
                        2 => fft_2(&mut col),
                        4 => fft_4(&mut col, inverse),
                        8 => fft_8(&mut col, inverse),
                        16 => fft_16_portable(&mut col, inverse),
                        32 => fft_32_portable(&mut col, &tw32_32, inverse),
                        64 => fft_64_portable(&mut col, &tw64_32, inverse),
                        _ => unreachable!(),
                    }
                    for r in 0..rows {
                        let z = col[r];
                        want32[r * cols + c] = match s32 {
                            Some(s) => Complex::new(z.re * s, z.im * s),
                            None => z,
                        };
                    }
                }

                assert!(neon_codelets::try_fft_cols_direct(
                    &mut got32,
                    rows,
                    cols,
                    Some(&tw32_32),
                    Some(&tw64_32),
                    inverse,
                    s32,
                ));

                for (i, (g, w)) in got32.iter().zip(want32.iter()).enumerate() {
                    assert!(
                        (g.re - w.re).abs() < 2e-5 && (g.im - w.im).abs() < 2e-5,
                        "f32 {rows}x{cols} inv={inverse} scale={scale_on} i={i}"
                    );
                }
            }
        }
    }
}

#[test]
fn neon_small_rfft_and_irfft_match_portable() {
    use crate::twiddle::half_twiddle;

    let mut tw32_64 = [Complex::new(1.0_f64, 0.0); 24];
    let mut tw32_32 = [Complex::new(1.0_f32, 0.0); 24];
    for k1 in 1..4 {
        for n2 in 0..8 {
            tw32_64[(k1 - 1) * 8 + n2] = twiddle(k1 * n2, 32, false);
            tw32_32[(k1 - 1) * 8 + n2] = twiddle(k1 * n2, 32, false);
        }
    }

    let mut tw64_64 = [Complex::new(1.0_f64, 0.0); 56];
    let mut tw64_32 = [Complex::new(1.0_f32, 0.0); 56];
    for k1 in 1..8 {
        for n2 in 0..8 {
            tw64_64[(k1 - 1) * 8 + n2] = twiddle(k1 * n2, 64, false);
            tw64_32[(k1 - 1) * 8 + n2] = twiddle(k1 * n2, 64, false);
        }
    }

    let mut tw128_64 = [Complex::new(1.0_f64, 0.0); 112];
    let mut tw128_32 = [Complex::new(1.0_f32, 0.0); 112];
    for k1 in 1..8 {
        for n2 in 0..16 {
            tw128_64[(k1 - 1) * 16 + n2] = twiddle(k1 * n2, 128, false);
            tw128_32[(k1 - 1) * 16 + n2] = twiddle(k1 * n2, 128, false);
        }
    }

    for &n in &[16usize, 32, 64, 128, 256] {
        let half = n / 2;
        let tw_r64: Vec<Complex<f64>> = (0..half).map(|k| half_twiddle(k, half, false)).collect();
        let tw_r32: Vec<Complex<f32>> = (0..half).map(|k| half_twiddle(k, half, false)).collect();

        let inp64: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.41 + 0.2).sin() * 2.0)
            .collect();
        let inp32: Vec<f32> = inp64.iter().map(|&v| v as f32).collect();

        let mut p_spec64 = vec![Complex::new(0.0_f64, 0.0); half + 1];
        let mut n_spec64 = vec![Complex::new(0.0_f64, 0.0); half + 1];
        let mut p_spec32 = vec![Complex::new(0.0_f32, 0.0); half + 1];
        let mut n_spec32 = vec![Complex::new(0.0_f32, 0.0); half + 1];

        match n {
            16 => {
                rfft_forward_16_portable(&inp64, &mut p_spec64, &tw_r64);
                assert!(neon_codelets::try_rfft_forward_16(
                    &inp64,
                    &mut n_spec64,
                    &tw_r64
                ));
                rfft_forward_16_portable(&inp32, &mut p_spec32, &tw_r32);
                assert!(neon_codelets::try_rfft_forward_16(
                    &inp32,
                    &mut n_spec32,
                    &tw_r32
                ));
            }
            32 => {
                rfft_forward_32_portable(&inp64, &mut p_spec64, &tw_r64);
                assert!(neon_codelets::try_rfft_forward_32(
                    &inp64,
                    &mut n_spec64,
                    &tw_r64
                ));
                rfft_forward_32_portable(&inp32, &mut p_spec32, &tw_r32);
                assert!(neon_codelets::try_rfft_forward_32(
                    &inp32,
                    &mut n_spec32,
                    &tw_r32
                ));
            }
            64 => {
                rfft_forward_64_portable(&inp64, &mut p_spec64, &tw32_64, &tw_r64);
                assert!(neon_codelets::try_rfft_forward_64(
                    &inp64,
                    &mut n_spec64,
                    &tw32_64,
                    &tw_r64
                ));
                rfft_forward_64_portable(&inp32, &mut p_spec32, &tw32_32, &tw_r32);
                assert!(neon_codelets::try_rfft_forward_64(
                    &inp32,
                    &mut n_spec32,
                    &tw32_32,
                    &tw_r32
                ));
            }
            128 => {
                rfft_forward_128_portable(&inp64, &mut p_spec64, &tw64_64, &tw_r64);
                assert!(neon_codelets::try_rfft_forward_128(
                    &inp64,
                    &mut n_spec64,
                    &tw64_64,
                    &tw_r64
                ));
                rfft_forward_128_portable(&inp32, &mut p_spec32, &tw64_32, &tw_r32);
                assert!(neon_codelets::try_rfft_forward_128(
                    &inp32,
                    &mut n_spec32,
                    &tw64_32,
                    &tw_r32
                ));
            }
            256 => {
                rfft_forward_256_portable(&inp64, &mut p_spec64, &tw128_64, &tw_r64);
                assert!(neon_codelets::try_rfft_forward_256(
                    &inp64,
                    &mut n_spec64,
                    &tw128_64,
                    &tw_r64
                ));
                rfft_forward_256_portable(&inp32, &mut p_spec32, &tw128_32, &tw_r32);
                assert!(neon_codelets::try_rfft_forward_256(
                    &inp32,
                    &mut n_spec32,
                    &tw128_32,
                    &tw_r32
                ));
            }
            _ => unreachable!(),
        }

        for (i, (a, b)) in p_spec64.iter().zip(n_spec64.iter()).enumerate() {
            assert!(
                (a.re - b.re).abs() < 1e-12 && (a.im - b.im).abs() < 1e-12,
                "rfft f64 n={n} i={i}: p={a:?} n={b:?}"
            );
        }

        for (i, (a, b)) in p_spec32.iter().zip(n_spec32.iter()).enumerate() {
            let tol = 1e-6 * a.re.abs().max(a.im.abs()).max(30.0);
            assert!(
                (a.re - b.re).abs() < tol && (a.im - b.im).abs() < tol,
                "rfft f32 n={n} i={i}: p={a:?} n={b:?}"
            );
        }

        for scaled in [false, true] {
            let s64 = scaled.then_some(1.0 / (n as f64));
            let s32 = scaled.then_some(1.0 / (n as f32));
            let mut p_out64 = vec![0.0_f64; n];
            let mut n_out64 = vec![0.0_f64; n];
            let mut p_out32 = vec![0.0_f32; n];
            let mut n_out32 = vec![0.0_f32; n];

            match n {
                16 => {
                    irfft_inverse_16_portable(&p_spec64, &mut p_out64, &tw_r64, s64);
                    assert!(neon_codelets::try_irfft_inverse_16(
                        &p_spec64,
                        &mut n_out64,
                        &tw_r64,
                        s64
                    ));
                    irfft_inverse_16_portable(&p_spec32, &mut p_out32, &tw_r32, s32);
                    assert!(neon_codelets::try_irfft_inverse_16(
                        &p_spec32,
                        &mut n_out32,
                        &tw_r32,
                        s32
                    ));
                }
                32 => {
                    irfft_inverse_32_portable(&p_spec64, &mut p_out64, &tw_r64, s64);
                    assert!(neon_codelets::try_irfft_inverse_32(
                        &p_spec64,
                        &mut n_out64,
                        &tw_r64,
                        s64
                    ));
                    irfft_inverse_32_portable(&p_spec32, &mut p_out32, &tw_r32, s32);
                    assert!(neon_codelets::try_irfft_inverse_32(
                        &p_spec32,
                        &mut n_out32,
                        &tw_r32,
                        s32
                    ));
                }
                64 => {
                    irfft_inverse_64_portable(&p_spec64, &mut p_out64, &tw32_64, &tw_r64, s64);
                    assert!(neon_codelets::try_irfft_inverse_64(
                        &p_spec64,
                        &mut n_out64,
                        &tw32_64,
                        &tw_r64,
                        s64
                    ));
                    irfft_inverse_64_portable(&p_spec32, &mut p_out32, &tw32_32, &tw_r32, s32);
                    assert!(neon_codelets::try_irfft_inverse_64(
                        &p_spec32,
                        &mut n_out32,
                        &tw32_32,
                        &tw_r32,
                        s32
                    ));
                }
                128 => {
                    irfft_inverse_128_portable(&p_spec64, &mut p_out64, &tw64_64, &tw_r64, s64);
                    assert!(neon_codelets::try_irfft_inverse_128(
                        &p_spec64,
                        &mut n_out64,
                        &tw64_64,
                        &tw_r64,
                        s64
                    ));
                    irfft_inverse_128_portable(&p_spec32, &mut p_out32, &tw64_32, &tw_r32, s32);
                    assert!(neon_codelets::try_irfft_inverse_128(
                        &p_spec32,
                        &mut n_out32,
                        &tw64_32,
                        &tw_r32,
                        s32
                    ));
                }
                256 => {
                    irfft_inverse_256_portable(&p_spec64, &mut p_out64, &tw128_64, &tw_r64, s64);
                    assert!(neon_codelets::try_irfft_inverse_256(
                        &p_spec64,
                        &mut n_out64,
                        &tw128_64,
                        &tw_r64,
                        s64
                    ));
                    irfft_inverse_256_portable(&p_spec32, &mut p_out32, &tw128_32, &tw_r32, s32);
                    assert!(neon_codelets::try_irfft_inverse_256(
                        &p_spec32,
                        &mut n_out32,
                        &tw128_32,
                        &tw_r32,
                        s32
                    ));
                }
                _ => unreachable!(),
            }

            let tol64 = if scaled { 1e-12 } else { 1e-10 };
            let tol32 = if scaled { 3e-5 } else { 3e-3 };

            for (i, (&a, &b)) in p_out64.iter().zip(n_out64.iter()).enumerate() {
                assert!(
                    (a - b).abs() < tol64,
                    "irfft f64 n={n} scaled={scaled} i={i}: p={a} n={b}"
                );
            }

            for (i, (&a, &b)) in p_out32.iter().zip(n_out32.iter()).enumerate() {
                assert!(
                    (a - b).abs() < tol32,
                    "irfft f32 n={n} scaled={scaled} i={i}: p={a} n={b}"
                );
            }
        }
    }
}

#[test]
fn neon_dif_split_interleave_rfft_unpack_matches_portable_even_and_odd_m() {
    use core::mem::MaybeUninit;

    use crate::kernels::portable;
    use crate::twiddle::half_twiddle;

    for &radix in &[4usize, 8] {
        for &m in &[2usize, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64] {
            let half = radix * m;
            let stride = m + 8;

            let tw64: Vec<Complex<f64>> = (0..half).map(|k| half_twiddle(k, half, false)).collect();
            let tw32: Vec<Complex<f32>> = (0..half).map(|k| half_twiddle(k, half, false)).collect();

            let mut src64 = vec![MaybeUninit::<Complex<f64>>::uninit(); radix * stride];
            let mut src32 = vec![MaybeUninit::<Complex<f32>>::uninit(); radix * stride];
            let mut ref64 = vec![Complex::new(0.0_f64, 0.0_f64); half + 1];
            let mut ref32 = vec![Complex::new(0.0_f32, 0.0_f32); half + 1];

            for p in 0..radix {
                for q in 0..m {
                    let idx = radix * q + p;
                    let re = ((idx as f64) * 0.173 + 0.25).sin();
                    let im = ((idx as f64) * 0.291 - 0.5).cos();
                    let z64 = Complex::new(re, im);
                    let z32 = Complex::new(re as f32, im as f32);

                    src64[p * stride + q].write(z64);
                    src32[p * stride + q].write(z32);
                    ref64[idx] = z64;
                    ref32[idx] = z32;
                }
            }

            portable::rfft_unpack_even_in_place(&mut ref64, &tw64);
            portable::rfft_unpack_even_in_place(&mut ref32, &tw32);

            let mut got64 = vec![Complex::new(0.0_f64, 0.0_f64); half + 1];
            let mut got32 = vec![Complex::new(0.0_f32, 0.0_f32); half + 1];

            // SAFETY: all `p in 0..radix, q in 0..m` entries were written above.
            unsafe {
                assert!(neon_codelets::try_dif_split_interleave_rfft_unpack(
                    &src64, stride, radix, m, &tw64, &mut got64,
                ));
                assert!(neon_codelets::try_dif_split_interleave_rfft_unpack(
                    &src32, stride, radix, m, &tw32, &mut got32,
                ));
            }

            for (k, (&a, &b)) in ref64.iter().zip(got64.iter()).enumerate() {
                assert!(
                    (a - b).norm() < 1e-14,
                    "dif_fuse f64 radix={radix} m={m} k={k}: ref={a:?} got={b:?}"
                );
            }

            for (k, (&a, &b)) in ref32.iter().zip(got32.iter()).enumerate() {
                assert!(
                    (a - b).norm() < 1e-6,
                    "dif_fuse f32 radix={radix} m={m} k={k}: ref={a:?} got={b:?}"
                );
            }
        }
    }
}

#[test]
fn neon_dif_split_radix4_and_radix8_match_portable() {
    use core::mem::MaybeUninit;

    use crate::kernels::portable;
    use crate::twiddle::twiddle;

    for &radix in &[4usize, 8] {
        for &m in &[8usize, 9, 10, 15, 16, 17, 23, 24, 65, 128] {
            let len = radix * m;
            let stride = m + 8;

            let src: Vec<Complex<f64>> = (0..len)
                .map(|i| Complex::new(((i as f64) * 0.137).sin(), ((i as f64) * 0.251).cos()))
                .collect();

            let mut tw = Vec::with_capacity((radix - 1) * m);
            for p in 1..radix {
                for j in 0..m {
                    tw.push(twiddle(p * j, len, false));
                }
            }

            for &inverse in &[false, true] {
                let mut ref_dst = vec![MaybeUninit::<Complex<f64>>::uninit(); radix * stride];
                let mut got_dst = vec![MaybeUninit::<Complex<f64>>::uninit(); radix * stride];

                if radix == 4 {
                    portable::dif_split_radix4(&src, &mut ref_dst, m, stride, &tw, inverse);
                    neon_codelets::dif_split_radix4_f64(
                        &src,
                        &mut got_dst,
                        m,
                        stride,
                        &tw,
                        inverse,
                    );
                } else {
                    portable::dif_split_radix8(&src, &mut ref_dst, m, stride, &tw, inverse);
                    neon_codelets::dif_split_radix8_f64(
                        &src,
                        &mut got_dst,
                        m,
                        stride,
                        &tw,
                        inverse,
                    );
                }

                for p in 0..radix {
                    for q in 0..m {
                        // SAFETY: both kernels initialize every `(p, q)` in `0..radix x 0..m`.
                        let a = unsafe { ref_dst[p * stride + q].assume_init() };
                        let b = unsafe { got_dst[p * stride + q].assume_init() };

                        assert!(
                            (a - b).norm() < 1e-13,
                            "dif_split f64 radix={radix} m={m} inv={inverse} p={p} q={q}: ref={a:?} got={b:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn neon_v4s_and_large_rfft_even_and_odd_m_accuracy() {
    use crate::{Direction, FftPlan, RfftPlan};
    use dyn_stack::{MemBuffer, MemStack};

    // 1. V4S 32x32 (1024), V4S 64x64 (4096), and large DifSplit C2C AoS + SoA round-trips
    for &n in &[1024usize, 4096, 8192, 16_384, 32_768, 65_536] {
        let plan = FftPlan::<f64>::new(n).unwrap();
        let input: Vec<Complex<f64>> = (0..n)
            .map(|i| Complex::new(((i as f64) * 0.113).sin(), ((i as f64) * 0.271).cos()))
            .collect();

        let mut out_oop = vec![Complex::new(0.0, 0.0); n];
        let mut mem = MemBuffer::new(plan.scratch_req());
        plan.process_out_of_place_with_stack(
            &input,
            &mut out_oop,
            Direction::Forward,
            MemStack::new(&mut mem),
        )
        .unwrap();

        let mut out_ip = input.clone();
        plan.forward_with_stack(&mut out_ip, MemStack::new(&mut mem))
            .unwrap();

        let mut re: Vec<f64> = input.iter().map(|z| z.re).collect();
        let mut im: Vec<f64> = input.iter().map(|z| z.im).collect();
        let mut split_mem = MemBuffer::new(plan.split_scratch_req());
        plan.forward_split_with_stack(&mut re, &mut im, MemStack::new(&mut split_mem))
            .unwrap();

        let max_mag = out_oop.iter().map(|z| z.norm()).fold(1.0_f64, f64::max);

        for k in 0..n {
            assert!(
                (out_oop[k] - out_ip[k]).norm() / max_mag < 1e-14,
                "oop vs ip mismatch n={n} k={k}"
            );
            assert!(
                (out_oop[k] - Complex::new(re[k], im[k])).norm() / max_mag < 1e-14,
                "aos vs soa mismatch n={n} k={k}"
            );
        }

        plan.inverse_normalized_with_stack(&mut out_ip, MemStack::new(&mut mem))
            .unwrap();
        plan.inverse_normalized_split_with_stack(&mut re, &mut im, MemStack::new(&mut split_mem))
            .unwrap();

        for k in 0..n {
            assert!((out_ip[k] - input[k]).norm() < 1e-14, "rt aos n={n} k={k}");
            assert!(
                (Complex::new(re[k], im[k]) - input[k]).norm() < 1e-14,
                "rt soa n={n} k={k}"
            );
        }
    }

    // 2. Large RFFT with fused DifSplit interleave+unpack across both even and odd `m` (`f64` & `f32`)
    for &n in &[8232usize, 8400, 16_384, 16_464, 32_768, 65_536] {
        let rplan64 = RfftPlan::<f64>::new(n).unwrap();
        let cplan64 = FftPlan::<f64>::new(n).unwrap();

        let x64: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.193 + 0.3).sin()).collect();
        let xc64: Vec<Complex<f64>> = x64.iter().map(|&v| Complex::new(v, 0.0)).collect();

        let rspec64 = rplan64.forward(&x64).unwrap();
        let cspec64 = cplan64.forward(&xc64).unwrap();
        let max_mag64 = cspec64[..=n / 2]
            .iter()
            .map(|z| z.norm())
            .fold(1.0_f64, f64::max);

        for k in 0..=n / 2 {
            assert!(
                (rspec64[k] - cspec64[k]).norm() / max_mag64 < 1e-14,
                "rfft f64 n={n} k={k}"
            );
        }

        let rplan32 = RfftPlan::<f32>::new(n).unwrap();
        let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
        let rspec32 = rplan32.forward(&x32).unwrap();

        for k in 0..=n / 2 {
            let ref32 = Complex::new(cspec64[k].re as f32, cspec64[k].im as f32);
            assert!(
                (rspec32[k] - ref32).norm() / (max_mag64 as f32) < 1e-5,
                "rfft f32 n={n} k={k}"
            );
        }
    }
}
