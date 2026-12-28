//! Direct transpose-free 2D column FFTs (`rows in {2, 4, 8, 16, 32, 64}`) for AVX-512F.

use core::any::TypeId;

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::super::simd::avx512f_available;
use super::vec::{Avx512C32x8, Avx512C64x4, Avx512ComplexVec};
use super::{backend_aos_f32, backend_aos_f64};

macro_rules! define_direct_cols {
    ($mod_name:ident, $backend:ident, $vec:ident, $scalar:ty) => {
        mod $mod_name {
            use broomstick_complex::Complex;
            use broomstick_core::{Float, One, Zero};

            use super::$vec as V;
            use super::{Avx512ComplexVec, $backend};

            type S = $scalar;

            #[inline]
            #[target_feature(enable = "avx512f")]
            unsafe fn store_scaled(ptr: *mut Complex<S>, v: V, sv: Option<V>) {
                // SAFETY: caller guarantees `ptr` is valid for `V::CLANES` elements.
                unsafe {
                    let out = match sv {
                        Some(s) => v.mul(s),
                        None => v,
                    };
                    V::store(ptr.cast(), out);
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn fft_cols_2(
                data: &mut [Complex<S>],
                cols: usize,
                simd_cols: usize,
                scale: Option<S>,
            ) {
                let ptr = data.as_mut_ptr();
                let l = V::CLANES;
                // SAFETY: caller ensures `data.len() >= 2 * cols` and `simd_cols <= cols`.
                unsafe {
                    let sv = scale.map(|s| V::splat_real(s));
                    let mut c = 0;
                    while c < simd_cols {
                        let p = ptr.add(c);
                        let a = V::load(p);
                        let b = V::load(p.add(cols));
                        store_scaled(p, a.add(b), sv);
                        store_scaled(p.add(cols), a.sub(b), sv);
                        c += l;
                    }
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn fft_cols_4(
                data: &mut [Complex<S>],
                cols: usize,
                simd_cols: usize,
                inverse: bool,
                scale: Option<S>,
            ) {
                let ptr = data.as_mut_ptr();
                let l = V::CLANES;
                // SAFETY: caller ensures `data.len() >= 4 * cols` and `simd_cols <= cols`.
                unsafe {
                    let one = V::splat_real(S::ONE);
                    let sv = scale.map(|s| V::splat_real(s));
                    let mut c = 0;
                    while c < simd_cols {
                        let p = ptr.add(c);
                        let y = $backend::bfly4_c(
                            V::load(p),
                            V::load(p.add(cols)),
                            V::load(p.add(2 * cols)),
                            V::load(p.add(3 * cols)),
                            one,
                            inverse,
                        );
                        for (r, &yr) in y.iter().enumerate() {
                            store_scaled(p.add(r * cols), yr, sv);
                        }
                        c += l;
                    }
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn fft_cols_8(
                data: &mut [Complex<S>],
                cols: usize,
                simd_cols: usize,
                inverse: bool,
                scale: Option<S>,
            ) {
                let ptr = data.as_mut_ptr();
                let l = V::CLANES;
                let c_s = S::from_f64(core::f64::consts::FRAC_1_SQRT_2);
                // SAFETY: caller ensures `data.len() >= 8 * cols` and `simd_cols <= cols`.
                unsafe {
                    let one = V::splat_real(S::ONE);
                    let cv = V::splat_real(c_s);
                    let c_alt = if inverse {
                        V::splat_pair(-c_s, c_s)
                    } else {
                        V::splat_pair(c_s, -c_s)
                    };
                    let sv = scale.map(|s| V::splat_real(s));
                    let mut c = 0;
                    while c < simd_cols {
                        let p = ptr.add(c);
                        let v = [
                            V::load(p),
                            V::load(p.add(cols)),
                            V::load(p.add(2 * cols)),
                            V::load(p.add(3 * cols)),
                            V::load(p.add(4 * cols)),
                            V::load(p.add(5 * cols)),
                            V::load(p.add(6 * cols)),
                            V::load(p.add(7 * cols)),
                        ];
                        let y = $backend::bfly8_c(v, cv, c_alt, one, inverse);
                        for (r, &yr) in y.iter().enumerate() {
                            store_scaled(p.add(r * cols), yr, sv);
                        }
                        c += l;
                    }
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn fft_cols_16(
                data: &mut [Complex<S>],
                cols: usize,
                simd_cols: usize,
                inverse: bool,
                scale: Option<S>,
            ) {
                let ptr = data.as_mut_ptr();
                let l = V::CLANES;
                // SAFETY: caller ensures `data.len() >= 16 * cols` and `simd_cols <= cols`.
                unsafe {
                    let one = V::splat_real(S::ONE);
                    let sv = scale.map(|s| V::splat_real(s));
                    let zero = V::splat_real(S::ZERO);
                    let mut c = 0;
                    while c < simd_cols {
                        let p = ptr.add(c);
                        let mut x = [zero; 16];
                        for (r, slot) in x.iter_mut().enumerate() {
                            *slot = V::load(p.add(r * cols));
                        }
                        let y = $backend::bfly16_c(x, one, inverse);
                        for (r, &yr) in y.iter().enumerate() {
                            store_scaled(p.add(r * cols), yr, sv);
                        }
                        c += l;
                    }
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn fft_cols_32(
                data: &mut [Complex<S>],
                cols: usize,
                simd_cols: usize,
                twiddles: &[Complex<S>; 24],
                inverse: bool,
                scale: Option<S>,
            ) {
                let ptr = data.as_mut_ptr();
                let l = V::CLANES;
                let c_s = S::from_f64(core::f64::consts::FRAC_1_SQRT_2);
                // SAFETY: caller ensures `data.len() >= 32 * cols` and `simd_cols <= cols`.
                unsafe {
                    let one = V::splat_real(S::ONE);
                    let cv = V::splat_real(c_s);
                    let c_alt = if inverse {
                        V::splat_pair(-c_s, c_s)
                    } else {
                        V::splat_pair(c_s, -c_s)
                    };
                    let sv = scale.map(|s| V::splat_real(s));
                    let zero = V::splat_real(S::ZERO);
                    let mut tmp = [[zero; 8]; 4];
                    let mut c = 0;

                    while c < simd_cols {
                        let p = ptr.add(c);
                        for n2 in 0..8usize {
                            let y = $backend::bfly4_c(
                                V::load(p.add(n2 * cols)),
                                V::load(p.add((8 + n2) * cols)),
                                V::load(p.add((16 + n2) * cols)),
                                V::load(p.add((24 + n2) * cols)),
                                one,
                                inverse,
                            );
                            tmp[0][n2] = y[0];
                            if n2 == 0 {
                                tmp[1][0] = y[1];
                                tmp[2][0] = y[2];
                                tmp[3][0] = y[3];
                            } else {
                                for k1 in 1..4usize {
                                    let tw = V::splat_complex(twiddles[(k1 - 1) * 8 + n2]);
                                    tmp[k1][n2] = $backend::cmul_c(y[k1], tw, inverse);
                                }
                            }
                        }

                        for (k1, row) in tmp.iter().enumerate() {
                            let out = $backend::bfly8_c(*row, cv, c_alt, one, inverse);
                            for (k2, &v) in out.iter().enumerate() {
                                store_scaled(p.add((k1 + 4 * k2) * cols), v, sv);
                            }
                        }
                        c += l;
                    }
                }
            }

            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn fft_cols_64(
                data: &mut [Complex<S>],
                cols: usize,
                simd_cols: usize,
                twiddles: &[Complex<S>; 56],
                inverse: bool,
                scale: Option<S>,
            ) {
                let ptr = data.as_mut_ptr();
                let l = V::CLANES;
                let c_s = S::from_f64(core::f64::consts::FRAC_1_SQRT_2);
                // SAFETY: caller ensures `data.len() >= 64 * cols` and `simd_cols <= cols`.
                unsafe {
                    let one = V::splat_real(S::ONE);
                    let cv = V::splat_real(c_s);
                    let c_alt = if inverse {
                        V::splat_pair(-c_s, c_s)
                    } else {
                        V::splat_pair(c_s, -c_s)
                    };
                    let sv = scale.map(|s| V::splat_real(s));
                    let zero = V::splat_real(S::ZERO);
                    let mut tmp = [[zero; 8]; 8];
                    let mut c = 0;

                    while c < simd_cols {
                        let p = ptr.add(c);
                        for n2 in 0..8usize {
                            let mut x = [zero; 8];
                            for (n1, slot) in x.iter_mut().enumerate() {
                                *slot = V::load(p.add((8 * n1 + n2) * cols));
                            }
                            let y = $backend::bfly8_c(x, cv, c_alt, one, inverse);
                            tmp[0][n2] = y[0];
                            if n2 == 0 {
                                for k1 in 1..8usize {
                                    tmp[k1][0] = y[k1];
                                }
                            } else {
                                for k1 in 1..8usize {
                                    let tw = V::splat_complex(twiddles[(k1 - 1) * 8 + n2]);
                                    tmp[k1][n2] = $backend::cmul_c(y[k1], tw, inverse);
                                }
                            }
                        }

                        for (k1, row) in tmp.iter().enumerate() {
                            let out = $backend::bfly8_c(*row, cv, c_alt, one, inverse);
                            for (k2, &v) in out.iter().enumerate() {
                                store_scaled(p.add((k1 + 8 * k2) * cols), v, sv);
                            }
                        }
                        c += l;
                    }
                }
            }
        }
    };
}

define_direct_cols!(cols_f64, backend_aos_f64, Avx512C64x4, f64);
define_direct_cols!(cols_f32, backend_aos_f32, Avx512C32x8, f32);

#[inline]
pub(crate) fn supports_direct_cols<F: Float>(rows: usize, cols: usize) -> bool {
    if !avx512f_available() {
        return false;
    }

    let min_cols = if TypeId::of::<F>() == TypeId::of::<f64>() {
        4
    } else if TypeId::of::<F>() == TypeId::of::<f32>() {
        8
    } else {
        return false;
    };

    if cols < min_cols {
        return false;
    }

    let elem_bytes = core::mem::size_of::<Complex<F>>();
    let total_bytes = rows.saturating_mul(cols).saturating_mul(elem_bytes);
    let row_bytes = cols.saturating_mul(elem_bytes);

    match rows {
        2 | 4 | 8 | 16 => total_bytes <= 65_536,
        32 | 64 => total_bytes <= 65_536 && row_bytes <= 1024,
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn try_fft_cols_direct<F: Float>(
    data: &mut [Complex<F>],
    rows: usize,
    cols: usize,
    tw32: Option<&[Complex<F>; 24]>,
    tw64: Option<&[Complex<F>; 56]>,
    inverse: bool,
    scale: Option<F>,
) -> bool {
    if !supports_direct_cols::<F>(rows, cols) {
        return false;
    }

    assert!(data.len() >= rows * cols);

    let simd_cols = if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, `data.len() >= rows * cols`.
        let s = unsafe {
            core::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<Complex<f64>>(), rows * cols)
        };
        let sc = scale.map(Float::to_f64);
        let done = cols & !3;

        // SAFETY: `avx512f` verified via `supports_direct_cols`.
        unsafe {
            match rows {
                2 => cols_f64::fft_cols_2(s, cols, done, sc),
                4 => cols_f64::fft_cols_4(s, cols, done, inverse, sc),
                8 => cols_f64::fft_cols_8(s, cols, done, inverse, sc),
                16 => cols_f64::fft_cols_16(s, cols, done, inverse, sc),
                32 => {
                    let Some(tw) = tw32 else { return false };
                    let tw = &*(tw.as_ptr().cast::<[Complex<f64>; 24]>());
                    cols_f64::fft_cols_32(s, cols, done, tw, inverse, sc);
                }
                64 => {
                    let Some(tw) = tw64 else { return false };
                    let tw = &*(tw.as_ptr().cast::<[Complex<f64>; 56]>());
                    cols_f64::fft_cols_64(s, cols, done, tw, inverse, sc);
                }
                _ => return false,
            }
        }
        done
    } else if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified, `data.len() >= rows * cols`.
        let s = unsafe {
            core::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<Complex<f32>>(), rows * cols)
        };
        let sc = scale.map(|v| v.to_f64() as f32);
        let done = cols & !7;

        // SAFETY: `avx512f` verified via `supports_direct_cols`.
        unsafe {
            match rows {
                2 => cols_f32::fft_cols_2(s, cols, done, sc),
                4 => cols_f32::fft_cols_4(s, cols, done, inverse, sc),
                8 => cols_f32::fft_cols_8(s, cols, done, inverse, sc),
                16 => cols_f32::fft_cols_16(s, cols, done, inverse, sc),
                32 => {
                    let Some(tw) = tw32 else { return false };
                    let tw = &*(tw.as_ptr().cast::<[Complex<f32>; 24]>());
                    cols_f32::fft_cols_32(s, cols, done, tw, inverse, sc);
                }
                64 => {
                    let Some(tw) = tw64 else { return false };
                    let tw = &*(tw.as_ptr().cast::<[Complex<f32>; 56]>());
                    cols_f32::fft_cols_64(s, cols, done, tw, inverse, sc);
                }
                _ => return false,
            }
        }
        done
    } else {
        return false;
    };

    if simd_cols < cols {
        let mut col_buf = [Complex::new(F::ZERO, F::ZERO); 64];
        let col = &mut col_buf[..rows];

        for c in simd_cols..cols {
            for (r, slot) in col.iter_mut().enumerate() {
                *slot = data[r * cols + c];
            }

            match rows {
                2 => crate::kernels::codelets::fft_2(col),
                4 => crate::kernels::codelets::fft_4(col, inverse),
                8 => crate::kernels::codelets::fft_8(col, inverse),
                16 => crate::kernels::codelets::fft_16(col, inverse),
                32 => crate::kernels::codelets::fft_32(col, tw32.unwrap(), inverse),
                64 => crate::kernels::codelets::fft_64(col, tw64.unwrap(), inverse),
                _ => unreachable!(),
            }

            if let Some(s) = scale {
                for (r, &val) in col.iter().enumerate() {
                    data[r * cols + c] = Complex::new(val.re * s, val.im * s);
                }
            } else {
                for (r, &val) in col.iter().enumerate() {
                    data[r * cols + c] = val;
                }
            }
        }
    }

    true
}
