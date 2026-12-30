//! Portable Good–Thomas PFA index maps, radix-9 (`3x3`) constants, and radix-16x16 (`N = 256`)
//! twiddle helpers shared between AVX-512F ZMM codelets and cross-platform parity tests.

#![cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), allow(dead_code))]

#[cfg(test)]
use broomstick_complex::Complex;
#[cfg(test)]
use broomstick_core::Float;

/// Good–Thomas PFA `N = 12` (`3 x 4`, zero-twiddle) input permutation `in_idx(r, c) = (4r + 3c) % 12`.
pub(crate) const PFA12_IN: [[usize; 4]; 3] = [[0, 3, 6, 9], [4, 7, 10, 1], [8, 11, 2, 5]];

/// Good–Thomas PFA `N = 12` (`3 x 4`, zero-twiddle) output permutation `out_idx(k1, k2) = (4k1 + 9k2) % 12`.
pub(crate) const PFA12_OUT: [[usize; 4]; 3] = [[0, 9, 6, 3], [4, 1, 10, 7], [8, 5, 2, 11]];

/// Good–Thomas PFA `N = 15` (`3 x 5`, zero-twiddle) input permutation `in_idx(r, c) = (5r + 3c) % 15`.
pub(crate) const PFA15_IN: [[usize; 5]; 3] =
    [[0, 3, 6, 9, 12], [5, 8, 11, 14, 2], [10, 13, 1, 4, 7]];

/// Good–Thomas PFA `N = 15` (`3 x 5`, zero-twiddle) output permutation `out_idx(k1, k2) = (10k1 + 6k2) % 15`.
pub(crate) const PFA15_OUT: [[usize; 5]; 3] =
    [[0, 6, 12, 3, 9], [10, 1, 7, 13, 4], [5, 11, 2, 8, 14]];

/// `cos(2*pi/9)` for `N = 9` (`3x3`) Cooley–Tukey inter-stage twiddles.
pub(crate) const W9_C1: f64 = 0.766_044_443_118_978;
/// `sin(2*pi/9)` for `N = 9` (`3x3`) Cooley–Tukey inter-stage twiddles.
pub(crate) const W9_S1: f64 = 0.642_787_609_686_539_3;
/// `cos(4*pi/9)` for `N = 9` (`3x3`) Cooley–Tukey inter-stage twiddles.
pub(crate) const W9_C2: f64 = 0.173_648_177_666_930_41;
/// `sin(4*pi/9)` for `N = 9` (`3x3`) Cooley–Tukey inter-stage twiddles.
pub(crate) const W9_S2: f64 = 0.984_807_753_012_208;
/// `cos(8*pi/9)` for `N = 9` (`3x3`) Cooley–Tukey inter-stage twiddles.
pub(crate) const W9_C4: f64 = -0.939_692_620_785_908_3;
/// `sin(8*pi/9)` for `N = 9` (`3x3`) Cooley–Tukey inter-stage twiddles.
pub(crate) const W9_S4: f64 = 0.342_020_143_325_668_8;

/// Portable reference implementation of the `N = 9` (`3x3`) Cooley–Tukey algorithm mirrored by
/// AVX-512F `fft_9_{f64,f32}_raw`.
#[cfg(test)]
pub(crate) fn fft_9_ct3x3_reference<F: Float>(buf: &mut [Complex<F>], inverse: bool) {
    use super::fft_3;
    use crate::kernels::portable::cmul_dir;

    let w1 = Complex::new(F::from_f64(W9_C1), F::from_f64(-W9_S1));
    let w2 = Complex::new(F::from_f64(W9_C2), F::from_f64(-W9_S2));
    let w4 = Complex::new(F::from_f64(W9_C4), F::from_f64(-W9_S4));

    let mut rows = [[Complex::new(F::ZERO, F::ZERO); 3]; 3];

    for n2 in 0..3usize {
        let mut col = [buf[n2], buf[3 + n2], buf[6 + n2]];
        fft_3(&mut col, inverse);
        rows[0][n2] = col[0];
        rows[1][n2] = col[1];
        rows[2][n2] = col[2];
    }

    rows[1][1] = cmul_dir(rows[1][1], w1, inverse);
    rows[1][2] = cmul_dir(rows[1][2], w2, inverse);
    rows[2][1] = cmul_dir(rows[2][1], w2, inverse);
    rows[2][2] = cmul_dir(rows[2][2], w4, inverse);

    for (k1, row) in rows.iter_mut().enumerate() {
        fft_3(row, inverse);

        for (k2, &val) in row.iter().enumerate() {
            buf[k1 + 3 * k2] = val;
        }
    }
}

/// Portable reference implementation of the zero-twiddle `N = 12` (`3x4`) Good–Thomas PFA
/// algorithm mirrored by AVX-512F `fft_12_{f64,f32}_raw`.
#[cfg(test)]
pub(crate) fn fft_12_pfa_reference<F: Float>(buf: &mut [Complex<F>], inverse: bool) {
    use super::{fft_3, fft_4};

    let mut grid = [[Complex::new(F::ZERO, F::ZERO); 4]; 3];

    for r in 0..3usize {
        for c in 0..4usize {
            grid[r][c] = buf[PFA12_IN[r][c]];
        }
    }

    for c in 0..4usize {
        let mut col = [grid[0][c], grid[1][c], grid[2][c]];
        fft_3(&mut col, inverse);
        grid[0][c] = col[0];
        grid[1][c] = col[1];
        grid[2][c] = col[2];
    }

    for k1 in 0..3usize {
        fft_4(&mut grid[k1], inverse);

        for k2 in 0..4usize {
            buf[PFA12_OUT[k1][k2]] = grid[k1][k2];
        }
    }
}

/// Portable reference implementation of the zero-twiddle `N = 15` (`3x5`) Good–Thomas PFA
/// algorithm mirrored by AVX-512F `fft_15_{f64,f32}_raw`.
#[cfg(test)]
pub(crate) fn fft_15_pfa_reference<F: Float>(buf: &mut [Complex<F>], inverse: bool) {
    use super::{fft_3, fft_5};

    let mut grid = [[Complex::new(F::ZERO, F::ZERO); 5]; 3];

    for r in 0..3usize {
        for c in 0..5usize {
            grid[r][c] = buf[PFA15_IN[r][c]];
        }
    }

    for c in 0..5usize {
        let mut col = [grid[0][c], grid[1][c], grid[2][c]];
        fft_3(&mut col, inverse);
        grid[0][c] = col[0];
        grid[1][c] = col[1];
        grid[2][c] = col[2];
    }

    for k1 in 0..3usize {
        fft_5(&mut grid[k1], inverse);

        for k2 in 0..5usize {
            buf[PFA15_OUT[k1][k2]] = grid[k1][k2];
        }
    }
}

/// Portable reference implementation of the two-stage `16x16` (`N = 256`) Cooley–Tukey algorithm
/// mirrored by AVX-512F `fft_256_{f64,f32}_raw`.
#[cfg(test)]
pub(crate) fn fft_256_radix16x16_reference<F: Float>(
    buf: &mut [Complex<F>],
    tw_re: &[F],
    tw_im: &[F],
    inverse: bool,
    scale: Option<F>,
) {
    use super::fft_16;
    use crate::kernels::portable::cmul_dir;

    let mut mid = [[Complex::new(F::ZERO, F::ZERO); 16]; 16];

    for n2 in 0..16usize {
        let mut col = [Complex::new(F::ZERO, F::ZERO); 16];

        for n1 in 0..16usize {
            col[n1] = buf[16 * n1 + n2];
        }

        fft_16(&mut col, inverse);
        mid[0][n2] = col[0];

        for k1 in 1..16usize {
            let tw = Complex::new(tw_re[k1 * 16 + n2], tw_im[k1 * 16 + n2]);
            mid[k1][n2] = cmul_dir(col[k1], tw, inverse);
        }
    }

    for (k1, row) in mid.iter_mut().enumerate() {
        fft_16(row, inverse);

        if let Some(sc) = scale {
            for (k2, &val) in row.iter().enumerate() {
                buf[16 * k2 + k1] = Complex::new(val.re * sc, val.im * sc);
            }
        } else {
            for (k2, &val) in row.iter().enumerate() {
                buf[16 * k2 + k1] = val;
            }
        }
    }
}
