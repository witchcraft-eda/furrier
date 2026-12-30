//! Live Apple Silicon SME2 `ZA`-tile `MOVA` transpose, `FMOPA` small-DFT, fused 4-step / 2D,
//! `Sme2StreamingRegion`, and AVX-512 odd-radix / `N = 256` algorithmic parity tests.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use broomstick_complex::{Complex32, Complex64};

use crate::kernels::codelets::ext_tables::{
    fft_9_ct3x3_reference, fft_12_pfa_reference, fft_15_pfa_reference, fft_256_radix16x16_reference,
};
use crate::{Direction, FftPlan, FftPlan2D, FftWorkspace};

fn naive_dft_f64(input: &[Complex64], inverse: bool) -> Vec<Complex64> {
    let n = input.len();
    let sign = if inverse { 1.0_f64 } else { -1.0_f64 };
    let mut out = vec![Complex64::new(0.0, 0.0); n];

    for (k, slot) in out.iter_mut().enumerate() {
        let mut acc = Complex64::new(0.0, 0.0);

        for (j, &x) in input.iter().enumerate() {
            let angle = sign * TAU * (((k * j) % n) as f64) / (n as f64);
            let (s, c) = angle.sin_cos();
            acc += x * Complex64::new(c, s);
        }

        *slot = acc;
    }

    out
}

fn naive_dft_2d_f64(
    input: &[Complex64],
    rows: usize,
    cols: usize,
    inverse: bool,
) -> Vec<Complex64> {
    let mut tmp = input.to_vec();

    for r in 0..rows {
        let row = naive_dft_f64(&tmp[r * cols..(r + 1) * cols], inverse);
        tmp[r * cols..(r + 1) * cols].copy_from_slice(&row);
    }

    let mut out = tmp.clone();

    for c in 0..cols {
        let col_in: Vec<Complex64> = (0..rows).map(|r| tmp[r * cols + c]).collect();
        let col_out = naive_dft_f64(&col_in, inverse);

        for r in 0..rows {
            out[r * cols + c] = col_out[r];
        }
    }

    out
}

#[test]
fn avx512_odd_radix_and_n256_algorithms_match_exact_dft() {
    for &n in &[9usize, 12, 15] {
        let input64: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new(((i as f64) * 0.37 + 0.1).sin(), ((i as f64) * 0.53).cos()))
            .collect();
        let input32: Vec<Complex32> = input64
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();

        for inverse in [false, true] {
            let expected = naive_dft_f64(&input64, inverse);

            let mut got64 = input64.clone();
            let mut got32 = input32.clone();

            match n {
                9 => {
                    fft_9_ct3x3_reference(&mut got64, inverse);
                    fft_9_ct3x3_reference(&mut got32, inverse);
                }
                12 => {
                    fft_12_pfa_reference(&mut got64, inverse);
                    fft_12_pfa_reference(&mut got32, inverse);
                }
                15 => {
                    fft_15_pfa_reference(&mut got64, inverse);
                    fft_15_pfa_reference(&mut got32, inverse);
                }
                _ => unreachable!(),
            }

            let err64 = got64
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (*a - *b).norm())
                .fold(0.0_f64, f64::max);
            let err32 = got32
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (Complex64::new(a.re as f64, a.im as f64) - *b).norm())
                .fold(0.0_f64, f64::max);

            assert!(err64 < 1e-13, "N={n} inv={inverse} f64 err={err64:e}");
            assert!(err32 < 1e-5, "N={n} inv={inverse} f32 err={err32:e}");
        }
    }

    // Verify 16x16 N = 256 Cooley-Tukey twiddle layout & scaling against exact DFT.
    let n = 256usize;
    let input64: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new(((i as f64) * 0.13).sin(), ((i as f64) * 0.29).cos()))
        .collect();
    let mut tw_re = vec![0.0_f64; 256];
    let mut tw_im = vec![0.0_f64; 256];

    for k1 in 0..16usize {
        for n2 in 0..16usize {
            let (s, c) = (-TAU * ((k1 * n2) as f64) / 256.0).sin_cos();
            tw_re[k1 * 16 + n2] = c;
            tw_im[k1 * 16 + n2] = s;
        }
    }

    for inverse in [false, true] {
        let scale = inverse.then_some(1.0 / 256.0);
        let expected = naive_dft_f64(&input64, inverse);
        let mut got = input64.clone();

        fft_256_radix16x16_reference(&mut got, &tw_re, &tw_im, inverse, scale);

        let err = got
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| {
                let target = if let Some(s) = scale {
                    Complex64::new(b.re * s, b.im * s)
                } else {
                    *b
                };
                (*a - target).norm()
            })
            .fold(0.0_f64, f64::max);

        assert!(err < 1e-12, "N=256 inv={inverse} err={err:e}");
    }
}

#[cfg(all(feature = "simd", feature = "std", target_arch = "aarch64"))]
#[test]
fn sme2_mova_transposes_exact_across_full_and_partial_tiles() {
    use super::{
        sme2_available, try_transpose_complex_f32, try_transpose_complex_f64,
        try_transpose_real_f32, try_transpose_real_f64, try_transpose_square_complex_f32,
        try_transpose_square_complex_f64, try_transpose_square_real_f32,
        try_transpose_square_real_f64,
    };

    if !sme2_available() {
        return;
    }

    assert_eq!(super::sme2_svl_bytes(), 64);

    // Out-of-place strided transposes (including padded strides & odd/partial tile remainders).
    for &(rows, cols, src_pad, dst_pad) in &[
        (16usize, 16usize, 0usize, 0usize),
        (17, 19, 3, 5),
        (32, 48, 8, 4),
        (35, 67, 5, 7),
        (64, 64, 0, 8),
        (9, 13, 2, 3),
    ] {
        let ss = cols + src_pad;
        let ds = rows + dst_pad;

        // Real f32
        if rows * cols >= 256 {
            let src: Vec<f32> = (0..rows * ss).map(|i| (i as f32) * 0.25 - 10.0).collect();
            let mut dst = vec![-999.0_f32; cols * ds];

            // SAFETY: slices sized to `rows * ss` and `cols * ds`.
            let ok = unsafe {
                try_transpose_real_f32(src.as_ptr(), ss, dst.as_mut_ptr(), ds, rows, cols)
            };
            assert!(ok, "SME2 real f32 transpose declined for {rows}x{cols}");

            for r in 0..rows {
                for c in 0..cols {
                    assert_eq!(dst[c * ds + r], src[r * ss + c]);
                }
            }
        }

        // Complex f32
        if rows * cols >= 256 {
            let src: Vec<Complex32> = (0..rows * ss)
                .map(|i| Complex32::new(i as f32, -(i as f32) * 0.5))
                .collect();
            let mut dst = vec![Complex32::new(-1.0, -1.0); cols * ds];

            // SAFETY: slices sized to `rows * ss` and `cols * ds`.
            let ok = unsafe {
                try_transpose_complex_f32(src.as_ptr(), ss, dst.as_mut_ptr(), ds, rows, cols)
            };
            assert!(ok, "SME2 complex f32 transpose declined for {rows}x{cols}");

            for r in 0..rows {
                for c in 0..cols {
                    assert_eq!(dst[c * ds + r], src[r * ss + c]);
                }
            }
        }

        // Real f64
        if rows * cols >= 64 {
            let src: Vec<f64> = (0..rows * ss).map(|i| (i as f64) * 0.125 + 1.0).collect();
            let mut dst = vec![-999.0_f64; cols * ds];

            // SAFETY: slices sized to `rows * ss` and `cols * ds`.
            let ok = unsafe {
                try_transpose_real_f64(src.as_ptr(), ss, dst.as_mut_ptr(), ds, rows, cols)
            };
            assert!(ok, "SME2 real f64 transpose declined for {rows}x{cols}");

            for r in 0..rows {
                for c in 0..cols {
                    assert_eq!(dst[c * ds + r], src[r * ss + c]);
                }
            }
        }

        // Complex f64
        if rows * cols >= 64 {
            let src: Vec<Complex64> = (0..rows * ss)
                .map(|i| Complex64::new(i as f64, -(i as f64) * 0.75))
                .collect();
            let mut dst = vec![Complex64::new(-1.0, -1.0); cols * ds];

            // SAFETY: slices sized to `rows * ss` and `cols * ds`.
            let ok = unsafe {
                try_transpose_complex_f64(src.as_ptr(), ss, dst.as_mut_ptr(), ds, rows, cols)
            };
            assert!(ok, "SME2 complex f64 transpose declined for {rows}x{cols}");

            for r in 0..rows {
                for c in 0..cols {
                    assert_eq!(dst[c * ds + r], src[r * ss + c]);
                }
            }
        }
    }

    // In-place square transposes across exact multiples and prime/odd edge sizes.
    for &n in &[8usize, 13, 16, 17, 25, 32, 37, 64] {
        if n >= 16 {
            let orig: Vec<f32> = (0..n * n).map(|i| i as f32).collect();
            let mut buf = orig.clone();
            assert!(try_transpose_square_real_f32(&mut buf, n));
            for r in 0..n {
                for c in 0..n {
                    assert_eq!(buf[c * n + r], orig[r * n + c]);
                }
            }

            let orig_c: Vec<Complex32> = (0..n * n)
                .map(|i| Complex32::new(i as f32, -(i as f32) * 0.25))
                .collect();
            let mut buf_c = orig_c.clone();
            assert!(try_transpose_square_complex_f32(&mut buf_c, n));
            for r in 0..n {
                for c in 0..n {
                    assert_eq!(buf_c[c * n + r], orig_c[r * n + c]);
                }
            }
        }

        let orig64: Vec<f64> = (0..n * n).map(|i| i as f64).collect();
        let mut buf64 = orig64.clone();
        assert!(try_transpose_square_real_f64(&mut buf64, n));
        for r in 0..n {
            for c in 0..n {
                assert_eq!(buf64[c * n + r], orig64[r * n + c]);
            }
        }

        let orig_c64: Vec<Complex64> = (0..n * n)
            .map(|i| Complex64::new(i as f64, -(i as f64) * 0.5))
            .collect();
        let mut buf_c64 = orig_c64.clone();
        assert!(try_transpose_square_complex_f64(&mut buf_c64, n));
        for r in 0..n {
            for c in 0..n {
                assert_eq!(buf_c64[c * n + r], orig_c64[r * n + c]);
            }
        }
    }
}

#[cfg(all(feature = "simd", feature = "std", target_arch = "aarch64"))]
#[test]
fn sme2_fmopa_small_dft_batch_cols_4step_and_2d_match_exact_dft() {
    use super::{
        sme2_available, sme2_f64_available, try_enter_region, try_fft_256_fused,
        try_fft_batch_strided, try_fft_cols_direct, try_fft2d_fused,
    };

    if !sme2_available() {
        return;
    }

    // Verify Sme2StreamingRegion nesting & active state.
    {
        let outer = try_enter_region().expect("SME2 streaming region should acquire on M-series");
        assert!(outer.is_outermost());
        assert!(cauldrun_scheduler::is_sme2_streaming_active());

        let inner = try_enter_region().expect("nested SME2 streaming region should succeed");
        assert!(!inner.is_outermost());
        assert_eq!(inner.nesting_depth(), 2);

        drop(inner);
        assert!(cauldrun_scheduler::is_sme2_streaming_active());
    }
    assert!(!cauldrun_scheduler::is_sme2_streaming_active());

    // 1. Batched FMOPA f32 (N = 16, 32) across full & non-multiple batches and strided rows.
    for &(n, batch, pad) in &[
        (16usize, 16usize, 0usize),
        (16, 23, 4),
        (32, 16, 0),
        (32, 21, 5),
    ] {
        let stride = n + pad;

        for inverse in [false, true] {
            let scale = inverse.then_some(1.0_f32 / (n as f32));
            let mut data: Vec<Complex32> = (0..batch * stride)
                .map(|i| Complex32::new(((i as f32) * 0.13).sin(), ((i as f32) * 0.29).cos()))
                .collect();
            let orig = data.clone();

            assert!(try_fft_batch_strided(
                &mut data, n, stride, batch, inverse, scale
            ));

            let mut max_err = 0.0_f64;

            for b in 0..batch {
                let inp: Vec<Complex64> = orig[b * stride..b * stride + n]
                    .iter()
                    .map(|z| Complex64::new(z.re as f64, z.im as f64))
                    .collect();
                let exp = naive_dft_f64(&inp, inverse);
                let s = scale.map_or(1.0_f64, f64::from);

                for k in 0..n {
                    let got = Complex64::new(
                        data[b * stride + k].re as f64,
                        data[b * stride + k].im as f64,
                    );
                    let target = Complex64::new(exp[k].re * s, exp[k].im * s);
                    max_err = max_err.max((got - target).norm());
                }
            }

            assert!(
                max_err < 1e-4,
                "SME2 FMOPA batch f32 N={n} B={batch} inv={inverse} err={max_err:e}"
            );
        }
    }

    // 2. Batched FMOPA f64 (N = 8, 16): verify < 1e-14 parity!
    if sme2_f64_available() {
        for &(n, batch, pad) in &[
            (8usize, 8usize, 0usize),
            (8, 13, 3),
            (16, 8, 0),
            (16, 19, 2),
        ] {
            let stride = n + pad;

            for inverse in [false, true] {
                let scale = inverse.then_some(1.0_f64 / (n as f64));
                let mut data: Vec<Complex64> = (0..batch * stride)
                    .map(|i| Complex64::new(((i as f64) * 0.17).sin(), ((i as f64) * 0.31).cos()))
                    .collect();
                let orig = data.clone();

                assert!(try_fft_batch_strided(
                    &mut data, n, stride, batch, inverse, scale
                ));

                let mut max_err = 0.0_f64;

                for b in 0..batch {
                    let exp = naive_dft_f64(&orig[b * stride..b * stride + n], inverse);
                    let s = scale.unwrap_or(1.0);

                    for k in 0..n {
                        let target = Complex64::new(exp[k].re * s, exp[k].im * s);
                        max_err = max_err.max((data[b * stride + k] - target).norm());
                    }
                }

                assert!(
                    max_err < 1e-14,
                    "SME2 FMOPA batch f64 N={n} B={batch} inv={inverse} err={max_err:e}"
                );
            }
        }
    }

    // 3. Direct zero-transpose FMOPA column DFT (with & without twiddles/scaling).
    for &(rows, cols) in &[(16usize, 16usize), (16, 23), (32, 19)] {
        let mut data: Vec<Complex32> = (0..rows * cols)
            .map(|i| Complex32::new(((i as f32) * 0.11).sin(), ((i as f32) * 0.23).cos()))
            .collect();
        let orig = data.clone();
        let mut tw_re = vec![0.0_f32; rows * cols];
        let mut tw_im = vec![0.0_f32; rows * cols];

        for r in 0..rows {
            for c in 0..cols {
                let (s, cs) = (-TAU * ((r * c) as f64) / ((rows * cols) as f64)).sin_cos();
                tw_re[r * cols + c] = cs as f32;
                tw_im[r * cols + c] = s as f32;
            }
        }

        assert!(try_fft_cols_direct(
            &mut data,
            rows,
            cols,
            cols,
            Some(&tw_re),
            Some(&tw_im),
            cols,
            false,
            None,
        ));

        let mut max_err = 0.0_f64;

        for c in 0..cols {
            let col: Vec<Complex64> = (0..rows)
                .map(|r| Complex64::new(orig[r * cols + c].re as f64, orig[r * cols + c].im as f64))
                .collect();
            let exp = naive_dft_f64(&col, false);

            for r in 0..rows {
                let tw = Complex64::new(tw_re[r * cols + c] as f64, tw_im[r * cols + c] as f64);
                let target = exp[r] * tw;
                let got =
                    Complex64::new(data[r * cols + c].re as f64, data[r * cols + c].im as f64);
                max_err = max_err.max((got - target).norm());
            }
        }

        assert!(
            max_err < 1e-4,
            "SME2 cols f32 {rows}x{cols} err={max_err:e}"
        );
    }

    if sme2_f64_available() {
        for &(rows, cols) in &[(8usize, 13usize), (16, 11)] {
            let mut data: Vec<Complex64> = (0..rows * cols)
                .map(|i| Complex64::new(((i as f64) * 0.19).sin(), ((i as f64) * 0.37).cos()))
                .collect();
            let orig = data.clone();
            let s = 1.0 / (rows as f64);

            assert!(try_fft_cols_direct(
                &mut data,
                rows,
                cols,
                cols,
                None,
                None,
                0,
                true,
                Some(s),
            ));

            let mut max_err = 0.0_f64;

            for c in 0..cols {
                let col: Vec<Complex64> = (0..rows).map(|r| orig[r * cols + c]).collect();
                let exp = naive_dft_f64(&col, true);

                for r in 0..rows {
                    let target = Complex64::new(exp[r].re * s, exp[r].im * s);
                    max_err = max_err.max((data[r * cols + c] - target).norm());
                }
            }

            assert!(
                max_err < 1e-14,
                "SME2 cols f64 {rows}x{cols} err={max_err:e}"
            );
        }
    }

    // 4. Single-smstart/smstop in-ZA fused N=256 f32 Bailey 4-step FFT (in-place & out-of-place).
    {
        let input64: Vec<Complex64> = (0..256)
            .map(|i| Complex64::new(((i as f64) * 0.07).sin(), ((i as f64) * 0.19).cos()))
            .collect();
        let input32: Vec<Complex32> = input64
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();

        for inverse in [false, true] {
            let scale = inverse.then_some(1.0_f32 / 256.0);
            let exp = naive_dft_f64(&input64, inverse);
            let s = scale.map_or(1.0_f64, f64::from);

            let mut in_place = input32.clone();
            assert!(try_fft_256_fused(None, &mut in_place, inverse, scale));

            let mut out_of_place = vec![Complex32::new(0.0, 0.0); 256];
            assert!(try_fft_256_fused(
                Some(&input32),
                &mut out_of_place,
                inverse,
                scale
            ));

            for k in 0..256usize {
                assert_eq!(in_place[k], out_of_place[k]);
                let got = Complex64::new(in_place[k].re as f64, in_place[k].im as f64);
                let target = Complex64::new(exp[k].re * s, exp[k].im * s);
                assert!(
                    (got - target).norm() < 5e-4,
                    "SME2 fused N=256 inv={inverse} bin {k} err={:e}",
                    (got - target).norm()
                );
            }
        }
    }

    // 5. Fused in-ZA 2D FFTs (16x16 f32 & 8x8 f64) and integrated FftPlan / FftPlan2D paths.
    {
        let input64: Vec<Complex64> = (0..256)
            .map(|i| Complex64::new(((i as f64) * 0.13).sin(), ((i as f64) * 0.23).cos()))
            .collect();
        let mut buf32: Vec<Complex32> = input64
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        let exp = naive_dft_2d_f64(&input64, 16, 16, false);

        assert!(try_fft2d_fused(&mut buf32, 16, 16, false, None));

        let err = buf32
            .iter()
            .zip(exp.iter())
            .map(|(a, b)| (Complex64::new(a.re as f64, a.im as f64) - *b).norm())
            .fold(0.0_f64, f64::max);
        assert!(err < 5e-4, "SME2 fused 2D 16x16 f32 err={err:e}");
    }

    if sme2_f64_available() {
        let input64: Vec<Complex64> = (0..64)
            .map(|i| Complex64::new(((i as f64) * 0.21).sin(), ((i as f64) * 0.31).cos()))
            .collect();
        let mut buf64 = input64.clone();
        let exp = naive_dft_2d_f64(&input64, 8, 8, true);
        let s = 1.0 / 64.0;

        assert!(try_fft2d_fused(&mut buf64, 8, 8, true, Some(s)));

        let err = buf64
            .iter()
            .zip(exp.iter())
            .map(|(a, b)| (*a - Complex64::new(b.re * s, b.im * s)).norm())
            .fold(0.0_f64, f64::max);
        assert!(err < 1e-14, "SME2 fused 2D 8x8 f64 err={err:e}");
    }

    // 6. End-to-end FftPlan batched & FftPlan2D roundtrips exercising SME2 dispatch.
    let mut ws = FftWorkspace::new();

    for &(r, c) in &[(8usize, 8usize), (16, 16), (16, 32), (32, 16), (64, 64)] {
        let p2d = FftPlan2D::<f64>::new(r, c).unwrap();
        let orig: Vec<Complex64> = (0..r * c)
            .map(|i| Complex64::new(((i as f64) * 0.11).sin(), ((i as f64) * 0.17).cos()))
            .collect();
        let mut grid = orig.clone();

        p2d.forward_with(&mut grid, &mut ws).unwrap();
        p2d.inverse_normalized_with(&mut grid, &mut ws).unwrap();

        let err = grid
            .iter()
            .zip(orig.iter())
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0_f64, f64::max);
        assert!(err < 1e-14, "FftPlan2D<f64> {r}x{c} roundtrip err={err:e}");
    }

    for &(n, batch) in &[(8usize, 24usize), (16, 32)] {
        let p1d = FftPlan::<f64>::new(n).unwrap();
        let orig: Vec<Complex64> = (0..n * batch)
            .map(|i| Complex64::new(((i as f64) * 0.09).sin(), ((i as f64) * 0.19).cos()))
            .collect();
        let mut buf = orig.clone();

        p1d.process_batch_with(&mut buf, Direction::Forward, &mut ws)
            .unwrap();
        p1d.inverse_normalized_batch_with(&mut buf, &mut ws)
            .unwrap();

        let err = buf
            .iter()
            .zip(orig.iter())
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0_f64, f64::max);
        assert!(err < 1e-14, "FftPlan<f64> batch {batch}x{n} err={err:e}");
    }
}

#[cfg(all(feature = "simd", feature = "std", target_arch = "aarch64"))]
#[test]
#[ignore = "manual release benchmark comparing Apple SME2 ZA-tile MOVA/FMOPA vs NEON"]
fn bench_sme2_vs_neon() {
    extern crate std;
    use std::hint::black_box;
    use std::println;
    use std::time::Instant;

    use super::{
        bench_fmopa_batch, bench_fmopa_fft256_f32, bench_transpose_complex_f32,
        bench_transpose_complex_f64, sme2_available, sme2_f64_available, try_fft2d_fused,
    };
    use crate::kernels::codelets::{fft_8, fft_16, fft_32};
    use crate::plan2d::neon_transpose::{
        transpose_strided_complex_f32 as neon_t_c32, transpose_strided_complex_f64 as neon_t_c64,
    };

    if !sme2_available() {
        println!("SME2 unavailable on this host");
        return;
    }

    println!(
        "=== FR28b Apple SME2 (SVL={}B, f64={}) vs NEON ===",
        super::sme2_svl_bytes(),
        sme2_f64_available()
    );

    // 1. Complex transpose: SME2 ZA-tile MOVA vs NEON 4x4
    for &(r, c, iters) in &[
        (64usize, 64usize, 4000usize),
        (256, 256, 400),
        (512, 512, 100),
    ] {
        let src64: Vec<Complex64> = (0..r * c)
            .map(|i| Complex64::new(i as f64, -(i as f64)))
            .collect();
        let mut dst64 = vec![Complex64::new(0.0, 0.0); r * c];

        let _ = bench_transpose_complex_f64(&src64, &mut dst64, r, c);
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(bench_transpose_complex_f64(
                black_box(&src64),
                black_box(&mut dst64),
                r,
                c,
            ));
        }
        let sme_us64 = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        // SAFETY: buffers sized to `r * c`.
        unsafe { neon_t_c64(src64.as_ptr(), c, dst64.as_mut_ptr(), r, r, c) };
        let t1 = Instant::now();
        for _ in 0..iters {
            // SAFETY: buffers sized to `r * c`.
            unsafe {
                neon_t_c64(
                    black_box(src64.as_ptr()),
                    c,
                    black_box(dst64.as_mut_ptr()),
                    r,
                    r,
                    c,
                );
            }
        }
        let neon_us64 = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let src32: Vec<Complex32> = (0..r * c)
            .map(|i| Complex32::new(i as f32, -(i as f32)))
            .collect();
        let mut dst32 = vec![Complex32::new(0.0, 0.0); r * c];

        let _ = bench_transpose_complex_f32(&src32, &mut dst32, r, c);
        let t2 = Instant::now();
        for _ in 0..iters {
            black_box(bench_transpose_complex_f32(
                black_box(&src32),
                black_box(&mut dst32),
                r,
                c,
            ));
        }
        let sme_us32 = t2.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        // SAFETY: buffers sized to `r * c`.
        unsafe { neon_t_c32(src32.as_ptr(), c, dst32.as_mut_ptr(), r, r, c) };
        let t3 = Instant::now();
        for _ in 0..iters {
            // SAFETY: buffers sized to `r * c`.
            unsafe {
                neon_t_c32(
                    black_box(src32.as_ptr()),
                    c,
                    black_box(dst32.as_mut_ptr()),
                    r,
                    r,
                    c,
                );
            }
        }
        let neon_us32 = t3.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        println!(
            "Transpose {r}x{c:<4} | c64 SME2={sme_us64:6.2} us NEON={neon_us64:6.2} us ({:.2}x) | c32 SME2={sme_us32:6.2} us NEON={neon_us32:6.2} us ({:.2}x)",
            neon_us64 / sme_us64,
            neon_us32 / sme_us32
        );
    }

    // 2. Batched FMOPA small-DFT vs NEON codelet loop
    for &(n, batch, iters) in &[(16usize, 256usize, 2000usize), (32, 256, 1500)] {
        let mut buf: Vec<Complex32> = (0..n * batch)
            .map(|i| Complex32::new(((i as f32) * 0.1).sin(), ((i as f32) * 0.2).cos()))
            .collect();
        let p32 = FftPlan::<f32>::new(n).unwrap();
        let tw32 = p32.fixed_32_twiddles();

        let _ = bench_fmopa_batch(&mut buf, n, batch, false, None);
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(bench_fmopa_batch(
                black_box(&mut buf),
                n,
                batch,
                false,
                None,
            ));
        }
        let sme_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t1 = Instant::now();
        for _ in 0..iters {
            for chunk in black_box(&mut buf).chunks_exact_mut(n) {
                if n == 16 {
                    fft_16(chunk, false);
                } else {
                    fft_32(chunk, tw32.unwrap(), false);
                }
            }
        }
        let neon_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        println!(
            "Batch f32 {batch}x{n:<2} | SME2 FMOPA={sme_us:6.2} us | NEON={neon_us:6.2} us ({:.2}x)",
            neon_us / sme_us
        );
    }

    if sme2_f64_available() {
        for &(n, batch, iters) in &[(8usize, 256usize, 2000usize), (16, 256, 2000)] {
            let mut buf: Vec<Complex64> = (0..n * batch)
                .map(|i| Complex64::new(((i as f64) * 0.1).sin(), ((i as f64) * 0.2).cos()))
                .collect();

            let _ = bench_fmopa_batch(&mut buf, n, batch, false, None);
            let t0 = Instant::now();
            for _ in 0..iters {
                black_box(bench_fmopa_batch(
                    black_box(&mut buf),
                    n,
                    batch,
                    false,
                    None,
                ));
            }
            let sme_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            let t1 = Instant::now();
            for _ in 0..iters {
                for chunk in black_box(&mut buf).chunks_exact_mut(n) {
                    if n == 8 {
                        fft_8(chunk, false);
                    } else {
                        fft_16(chunk, false);
                    }
                }
            }
            let neon_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            println!(
                "Batch f64 {batch}x{n:<2} | SME2 FMOPA={sme_us:6.2} us | NEON={neon_us:6.2} us ({:.2}x)",
                neon_us / sme_us
            );
        }
    }

    // 3. Fused N=256 f32 & Fused 2D 16x16 f32 / 8x8 f64
    {
        let iters = 50_000usize;
        let mut buf: Vec<Complex32> = (0..256)
            .map(|i| Complex32::new(((i as f32) * 0.1).sin(), 0.0))
            .collect();
        let _ = bench_fmopa_fft256_f32(&mut buf, false, None);
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(bench_fmopa_fft256_f32(black_box(&mut buf), false, None));
        }
        let sme256_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let _ = try_fft2d_fused(&mut buf, 16, 16, false, None);
        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(try_fft2d_fused(black_box(&mut buf), 16, 16, false, None));
        }
        let sme2d16_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let mut buf64: Vec<Complex64> = (0..64)
            .map(|i| Complex64::new(((i as f64) * 0.1).sin(), 0.0))
            .collect();
        let _ = try_fft2d_fused(&mut buf64, 8, 8, false, None);
        let t2 = Instant::now();
        for _ in 0..iters {
            black_box(try_fft2d_fused(black_box(&mut buf64), 8, 8, false, None));
        }
        let sme2d8_us = t2.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        println!(
            "Fused in-ZA SME2 | N=256 f32={sme256_us:.3} us | 2D 16x16 f32={sme2d16_us:.3} us | 2D 8x8 f64={sme2d8_us:.3} us"
        );
    }
}
