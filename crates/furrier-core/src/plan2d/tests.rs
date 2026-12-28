use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::*;

fn sample_matrix<F: Float>(rows: usize, stride: usize) -> Vec<Complex<F>> {
    (0..rows * stride)
        .map(|i| {
            let t = (i as f64) + 1.0;
            Complex::new(F::from_f64((t * 0.37).sin()), F::from_f64((t * 0.71).cos()))
        })
        .collect()
}

#[test]
fn complex_strided_transpose_matches_scalar_bit_for_bit() {
    let shapes = [
        (1usize, 1usize, 1usize, 1usize),
        (3, 5, 5, 3),
        (4, 4, 4, 4),
        (5, 7, 9, 8),
        (8, 8, 8, 8),
        (9, 13, 15, 11),
        (12, 16, 16, 16),
        (17, 23, 25, 19),
        (32, 32, 32, 40),
        (64, 65, 65, 72),
    ];

    for &(rows, cols, src_stride, dst_stride) in &shapes {
        let src64 = sample_matrix::<f64>(rows, src_stride);
        let mut ref64 = vec![MaybeUninit::uninit(); cols * dst_stride];
        let mut got64 = vec![MaybeUninit::uninit(); cols * dst_stride];

        transpose_strided_uninit(&src64, src_stride, &mut ref64, dst_stride, rows, cols);
        transpose_complex_strided_uninit(&src64, src_stride, &mut got64, dst_stride, rows, cols);

        for c in 0..cols {
            for r in 0..rows {
                let a = unsafe { ref64[c * dst_stride + r].assume_init() };
                let b = unsafe { got64[c * dst_stride + r].assume_init() };
                assert_eq!(
                    (a.re.to_bits(), a.im.to_bits()),
                    (b.re.to_bits(), b.im.to_bits()),
                    "f64 strided ({rows}x{cols}) at ({c},{r})"
                );
            }
        }

        let src32 = sample_matrix::<f32>(rows, src_stride);
        let mut ref32 = vec![MaybeUninit::uninit(); cols * dst_stride];
        let mut got32 = vec![MaybeUninit::uninit(); cols * dst_stride];

        transpose_strided_uninit(&src32, src_stride, &mut ref32, dst_stride, rows, cols);
        transpose_complex_strided_uninit(&src32, src_stride, &mut got32, dst_stride, rows, cols);

        for c in 0..cols {
            for r in 0..rows {
                let a = unsafe { ref32[c * dst_stride + r].assume_init() };
                let b = unsafe { got32[c * dst_stride + r].assume_init() };
                assert_eq!(
                    (a.re.to_bits(), a.im.to_bits()),
                    (b.re.to_bits(), b.im.to_bits()),
                    "f32 strided ({rows}x{cols}) at ({c},{r})"
                );
            }
        }
    }
}

#[test]
fn complex_square_in_place_transpose_matches_scalar_bit_for_bit() {
    for &n in &[
        1usize, 2, 3, 4, 5, 7, 8, 9, 11, 12, 15, 16, 17, 20, 23, 32, 64, 65,
    ] {
        let orig64 = sample_matrix::<f64>(n, n);
        let mut ref64 = orig64.clone();
        let mut got64 = orig64;

        transpose_square_in_place(&mut ref64, n);
        transpose_complex_square_in_place(&mut got64, n);

        for (i, (a, b)) in ref64.iter().zip(got64.iter()).enumerate() {
            assert_eq!(
                (a.re.to_bits(), a.im.to_bits()),
                (b.re.to_bits(), b.im.to_bits()),
                "f64 square n={n} i={i}"
            );
        }

        let orig32 = sample_matrix::<f32>(n, n);
        let mut ref32 = orig32.clone();
        let mut got32 = orig32;

        transpose_square_in_place(&mut ref32, n);
        transpose_complex_square_in_place(&mut got32, n);

        for (i, (a, b)) in ref32.iter().zip(got32.iter()).enumerate() {
            assert_eq!(
                (a.re.to_bits(), a.im.to_bits()),
                (b.re.to_bits(), b.im.to_bits()),
                "f32 square n={n} i={i}"
            );
        }
    }
}

#[test]
fn real_plane_transposes_match_scalar_bit_for_bit() {
    for &(rows, cols, src_pad, dst_pad) in &[
        (1usize, 1usize, 0usize, 0usize),
        (4, 4, 0, 0),
        (7, 9, 3, 2),
        (16, 16, 0, 8),
        (31, 19, 5, 4),
        (64, 64, 0, 8),
    ] {
        let src_stride = cols + src_pad;
        let dst_stride = rows + dst_pad;

        let src64: Vec<f64> = (0..rows * src_stride)
            .map(|i| ((i as f64) * 0.37).sin())
            .collect();
        let mut ref64 = vec![MaybeUninit::uninit(); cols * dst_stride];
        let mut got64 = vec![MaybeUninit::uninit(); cols * dst_stride];

        transpose_strided_uninit(&src64, src_stride, &mut ref64, dst_stride, rows, cols);
        transpose_real_strided_uninit(&src64, src_stride, &mut got64, dst_stride, rows, cols);

        for c in 0..cols {
            for r in 0..rows {
                let a = unsafe { ref64[c * dst_stride + r].assume_init() };
                let b = unsafe { got64[c * dst_stride + r].assume_init() };
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }

        let src32: Vec<f32> = src64.iter().map(|&v| v as f32).collect();
        let mut ref32 = vec![MaybeUninit::uninit(); cols * dst_stride];
        let mut got32 = vec![MaybeUninit::uninit(); cols * dst_stride];

        transpose_strided_uninit(&src32, src_stride, &mut ref32, dst_stride, rows, cols);
        transpose_real_strided_uninit(&src32, src_stride, &mut got32, dst_stride, rows, cols);

        for c in 0..cols {
            for r in 0..rows {
                let a = unsafe { ref32[c * dst_stride + r].assume_init() };
                let b = unsafe { got32[c * dst_stride + r].assume_init() };
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    for &n in &[1usize, 3, 4, 7, 8, 12, 17, 32, 64] {
        let orig64: Vec<f64> = (0..n * n).map(|i| ((i as f64) * 0.23).cos()).collect();
        let mut ref64 = orig64.clone();
        let mut got64 = orig64;
        transpose_square_in_place(&mut ref64, n);
        transpose_real_square_in_place(&mut got64, n);
        for (a, b) in ref64.iter().zip(got64.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let orig32: Vec<f32> = ref64.iter().map(|&v| v as f32).collect();
        let mut ref32 = orig32.clone();
        let mut got32 = orig32;
        transpose_square_in_place(&mut ref32, n);
        transpose_real_square_in_place(&mut got32, n);
        for (a, b) in ref32.iter().zip(got32.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
