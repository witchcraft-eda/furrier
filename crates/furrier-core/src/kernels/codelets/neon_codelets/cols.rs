//! AArch64 NEON direct strided column-FFT codelets for small 2D grids.

#![deny(unsafe_op_in_unsafe_fn)]

use super::*;

#[inline]
pub(crate) fn supports_direct_cols<F: Float>(rows: usize, cols: usize) -> bool {
    if cols < 2 {
        return false;
    }

    let is_supported_float =
        TypeId::of::<F>() == TypeId::of::<f64>() || TypeId::of::<F>() == TypeId::of::<f32>();
    if !is_supported_float {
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
        // SAFETY: `TypeId` check proves `F == f64` and `assert!(data.len() >= rows * cols)` above.
        let s = unsafe {
            core::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<Complex<f64>>(), rows * cols)
        };
        let sc = scale.map(Float::to_f64);
        let done = cols & !1;

        match rows {
            2 => fft_cols_2_f64(s, cols, done, sc),
            4 => fft_cols_4_f64(s, cols, done, inverse, sc),
            8 => fft_cols_8_f64(s, cols, done, inverse, sc),
            16 => fft_cols_16_f64(s, cols, done, inverse, sc),
            32 => {
                let Some(tw) = tw32 else {
                    return false;
                };
                // SAFETY: `F == f64` and `tw` is `&[Complex<F>; 24]`.
                let tw = unsafe { &*(tw.as_ptr().cast::<[Complex<f64>; 24]>()) };
                fft_cols_32_f64(s, cols, done, tw, inverse, sc);
            }
            64 => {
                let Some(tw) = tw64 else {
                    return false;
                };
                // SAFETY: `F == f64` and `tw` is `&[Complex<F>; 56]`.
                let tw = unsafe { &*(tw.as_ptr().cast::<[Complex<f64>; 56]>()) };
                fft_cols_64_f64(s, cols, done, tw, inverse, sc);
            }
            _ => return false,
        }

        done
    } else if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` check proves `F == f32` and `assert!(data.len() >= rows * cols)` above.
        let s = unsafe {
            core::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<Complex<f32>>(), rows * cols)
        };
        let sc = scale.map(|v| v.to_f64() as f32);
        let done = cols & !3;

        match rows {
            2 => fft_cols_2_f32(s, cols, done, sc),
            4 => fft_cols_4_f32(s, cols, done, inverse, sc),
            8 => fft_cols_8_f32(s, cols, done, inverse, sc),
            16 => fft_cols_16_f32(s, cols, done, inverse, sc),
            32 => {
                let Some(tw) = tw32 else {
                    return false;
                };
                // SAFETY: `F == f32` and `tw` is `&[Complex<F>; 24]`.
                let tw = unsafe { &*(tw.as_ptr().cast::<[Complex<f32>; 24]>()) };
                fft_cols_32_f32(s, cols, done, tw, inverse, sc);
            }
            64 => {
                let Some(tw) = tw64 else {
                    return false;
                };
                // SAFETY: `F == f32` and `tw` is `&[Complex<F>; 56]`.
                let tw = unsafe { &*(tw.as_ptr().cast::<[Complex<f32>; 56]>()) };
                fft_cols_64_f32(s, cols, done, tw, inverse, sc);
            }
            _ => return false,
        }

        done
    } else {
        return false;
    };

    // Handle any trailing 1 (`f64`) or 1..3 (`f32`) remainder columns via stack codelets.
    if simd_cols < cols {
        let mut col_buf = [Complex::new(F::ZERO, F::ZERO); 64];
        let col = &mut col_buf[..rows];

        for c in simd_cols..cols {
            for (r, slot) in col.iter_mut().enumerate() {
                *slot = data[r * cols + c];
            }

            match rows {
                2 => super::super::fft_2(col),
                4 => super::super::fft_4(col, inverse),
                8 => super::super::fft_8(col, inverse),
                16 => super::super::fft_16(col, inverse),
                32 => super::super::fft_32(col, tw32.unwrap(), inverse),
                64 => super::super::fft_64(col, tw64.unwrap(), inverse),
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

#[inline(always)]
unsafe fn store_scaled_f64x2(
    ptr: *mut f64,
    r: float64x2_t,
    i: float64x2_t,
    sv: Option<float64x2_t>,
) {
    unsafe {
        if let Some(s) = sv {
            vst2q_f64(ptr, float64x2x2_t(vmulq_f64(r, s), vmulq_f64(i, s)));
        } else {
            vst2q_f64(ptr, float64x2x2_t(r, i));
        }
    }
}

#[inline(always)]
unsafe fn store_scaled_f32x4(
    ptr: *mut f32,
    r: float32x4_t,
    i: float32x4_t,
    sv: Option<float32x4_t>,
) {
    unsafe {
        if let Some(s) = sv {
            vst2q_f32(ptr, float32x4x2_t(vmulq_f32(r, s), vmulq_f32(i, s)));
        } else {
            vst2q_f32(ptr, float32x4x2_t(r, i));
        }
    }
}

fn fft_cols_2_f64(data: &mut [Complex<f64>], cols: usize, simd_cols: usize, scale: Option<f64>) {
    let ptr = data.as_mut_ptr().cast::<f64>();
    let stride = 2 * cols;

    unsafe {
        let sv = scale.map(|s| vdupq_n_f64(s));
        let mut c = 0;

        while c < simd_cols {
            let p = ptr.add(2 * c);
            let a = vld2q_f64(p);
            let b = vld2q_f64(p.add(stride));

            store_scaled_f64x2(p, vaddq_f64(a.0, b.0), vaddq_f64(a.1, b.1), sv);
            store_scaled_f64x2(p.add(stride), vsubq_f64(a.0, b.0), vsubq_f64(a.1, b.1), sv);
            c += 2;
        }
    }
}

fn fft_cols_2_f32(data: &mut [Complex<f32>], cols: usize, simd_cols: usize, scale: Option<f32>) {
    let ptr = data.as_mut_ptr().cast::<f32>();
    let stride = 2 * cols;

    unsafe {
        let sv = scale.map(|s| vdupq_n_f32(s));
        let mut c = 0;

        while c < simd_cols {
            let p = ptr.add(2 * c);
            let a = vld2q_f32(p);
            let b = vld2q_f32(p.add(stride));

            store_scaled_f32x4(p, vaddq_f32(a.0, b.0), vaddq_f32(a.1, b.1), sv);
            store_scaled_f32x4(p.add(stride), vsubq_f32(a.0, b.0), vsubq_f32(a.1, b.1), sv);
            c += 4;
        }
    }
}

fn fft_cols_4_f64(
    data: &mut [Complex<f64>],
    cols: usize,
    simd_cols: usize,
    inverse: bool,
    scale: Option<f64>,
) {
    let ptr = data.as_mut_ptr().cast::<f64>();
    let stride = 2 * cols;

    unsafe {
        let sv = scale.map(|s| vdupq_n_f64(s));
        let mut c = 0;

        while c < simd_cols {
            let p = ptr.add(2 * c);
            let a0 = vld2q_f64(p);
            let a1 = vld2q_f64(p.add(stride));
            let a2 = vld2q_f64(p.add(2 * stride));
            let a3 = vld2q_f64(p.add(3 * stride));

            let y = bfly4_f64x2(a0.0, a0.1, a1.0, a1.1, a2.0, a2.1, a3.0, a3.1, inverse);

            store_scaled_f64x2(p, y[0].0, y[0].1, sv);
            store_scaled_f64x2(p.add(stride), y[1].0, y[1].1, sv);
            store_scaled_f64x2(p.add(2 * stride), y[2].0, y[2].1, sv);
            store_scaled_f64x2(p.add(3 * stride), y[3].0, y[3].1, sv);
            c += 2;
        }
    }
}

fn fft_cols_4_f32(
    data: &mut [Complex<f32>],
    cols: usize,
    simd_cols: usize,
    inverse: bool,
    scale: Option<f32>,
) {
    let ptr = data.as_mut_ptr().cast::<f32>();
    let stride = 2 * cols;

    unsafe {
        let sv = scale.map(|s| vdupq_n_f32(s));
        let mut c = 0;

        while c < simd_cols {
            let p = ptr.add(2 * c);
            let a0 = vld2q_f32(p);
            let a1 = vld2q_f32(p.add(stride));
            let a2 = vld2q_f32(p.add(2 * stride));
            let a3 = vld2q_f32(p.add(3 * stride));

            let y = bfly4_f32x4(a0.0, a0.1, a1.0, a1.1, a2.0, a2.1, a3.0, a3.1, inverse);

            store_scaled_f32x4(p, y[0].0, y[0].1, sv);
            store_scaled_f32x4(p.add(stride), y[1].0, y[1].1, sv);
            store_scaled_f32x4(p.add(2 * stride), y[2].0, y[2].1, sv);
            store_scaled_f32x4(p.add(3 * stride), y[3].0, y[3].1, sv);
            c += 4;
        }
    }
}

fn fft_cols_8_f64(
    data: &mut [Complex<f64>],
    cols: usize,
    simd_cols: usize,
    inverse: bool,
    scale: Option<f64>,
) {
    let ptr = data.as_mut_ptr().cast::<f64>();
    let stride = 2 * cols;

    unsafe {
        let sv = scale.map(|s| vdupq_n_f64(s));
        let zero = vdupq_n_f64(0.0);
        let mut c = 0;

        while c < simd_cols {
            let p = ptr.add(2 * c);
            let mut x = [(zero, zero); 8];

            for (r, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f64(p.add(r * stride));
                *slot = (v.0, v.1);
            }

            let y = bfly8_f64x2(x, inverse);

            for (r, &(yr, yi)) in y.iter().enumerate() {
                store_scaled_f64x2(p.add(r * stride), yr, yi, sv);
            }

            c += 2;
        }
    }
}

fn fft_cols_8_f32(
    data: &mut [Complex<f32>],
    cols: usize,
    simd_cols: usize,
    inverse: bool,
    scale: Option<f32>,
) {
    let ptr = data.as_mut_ptr().cast::<f32>();
    let stride = 2 * cols;

    unsafe {
        let sv = scale.map(|s| vdupq_n_f32(s));
        let zero = vdupq_n_f32(0.0);
        let mut c = 0;

        while c < simd_cols {
            let p = ptr.add(2 * c);
            let mut x = [(zero, zero); 8];

            for (r, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f32(p.add(r * stride));
                *slot = (v.0, v.1);
            }

            let y = bfly8_f32x4(x, inverse);

            for (r, &(yr, yi)) in y.iter().enumerate() {
                store_scaled_f32x4(p.add(r * stride), yr, yi, sv);
            }

            c += 4;
        }
    }
}

fn fft_cols_16_f64(
    data: &mut [Complex<f64>],
    cols: usize,
    simd_cols: usize,
    inverse: bool,
    scale: Option<f64>,
) {
    let ptr = data.as_mut_ptr().cast::<f64>();
    let stride = 2 * cols;

    unsafe {
        let sv = scale.map(|s| vdupq_n_f64(s));
        let zero = vdupq_n_f64(0.0);
        let mut c = 0;

        while c < simd_cols {
            let p = ptr.add(2 * c);
            let mut x = [(zero, zero); 16];

            for (r, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f64(p.add(r * stride));
                *slot = (v.0, v.1);
            }

            let y = bfly16_f64x2(x, inverse);

            for (r, &(yr, yi)) in y.iter().enumerate() {
                store_scaled_f64x2(p.add(r * stride), yr, yi, sv);
            }

            c += 2;
        }
    }
}

fn fft_cols_16_f32(
    data: &mut [Complex<f32>],
    cols: usize,
    simd_cols: usize,
    inverse: bool,
    scale: Option<f32>,
) {
    let ptr = data.as_mut_ptr().cast::<f32>();
    let stride = 2 * cols;

    unsafe {
        let sv = scale.map(|s| vdupq_n_f32(s));
        let zero = vdupq_n_f32(0.0);
        let mut c = 0;

        while c < simd_cols {
            let p = ptr.add(2 * c);
            let mut x = [(zero, zero); 16];

            for (r, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f32(p.add(r * stride));
                *slot = (v.0, v.1);
            }

            let y = bfly16_f32x4(x, inverse);

            for (r, &(yr, yi)) in y.iter().enumerate() {
                store_scaled_f32x4(p.add(r * stride), yr, yi, sv);
            }

            c += 4;
        }
    }
}

fn fft_cols_32_f64(
    data: &mut [Complex<f64>],
    cols: usize,
    simd_cols: usize,
    twiddles: &[Complex<f64>; 24],
    inverse: bool,
    scale: Option<f64>,
) {
    let ptr = data.as_mut_ptr().cast::<f64>();
    let stride = 2 * cols;

    unsafe {
        let sv = scale.map(|s| vdupq_n_f64(s));
        let zero = vdupq_n_f64(0.0);
        let mut tmp = [[(zero, zero); 8]; 4];
        let mut c = 0;

        while c < simd_cols {
            let p = ptr.add(2 * c);

            for n2 in 0..8usize {
                let a0 = vld2q_f64(p.add(n2 * stride));
                let a1 = vld2q_f64(p.add((8 + n2) * stride));
                let a2 = vld2q_f64(p.add((16 + n2) * stride));
                let a3 = vld2q_f64(p.add((24 + n2) * stride));

                let y = bfly4_f64x2(a0.0, a0.1, a1.0, a1.1, a2.0, a2.1, a3.0, a3.1, inverse);

                tmp[0][n2] = y[0];

                if n2 == 0 {
                    tmp[1][0] = y[1];
                    tmp[2][0] = y[2];
                    tmp[3][0] = y[3];
                } else {
                    for k1 in 1..4usize {
                        let tw = twiddles[(k1 - 1) * 8 + n2];
                        tmp[k1][n2] = cmul_dir_f64x2(
                            y[k1].0,
                            y[k1].1,
                            vdupq_n_f64(tw.re),
                            vdupq_n_f64(tw.im),
                            inverse,
                        );
                    }
                }
            }

            for (k1, row) in tmp.iter().enumerate() {
                let out = bfly8_f64x2(*row, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    store_scaled_f64x2(p.add((k1 + 4 * k2) * stride), or, oi, sv);
                }
            }

            c += 2;
        }
    }
}

fn fft_cols_32_f32(
    data: &mut [Complex<f32>],
    cols: usize,
    simd_cols: usize,
    twiddles: &[Complex<f32>; 24],
    inverse: bool,
    scale: Option<f32>,
) {
    let ptr = data.as_mut_ptr().cast::<f32>();
    let stride = 2 * cols;

    unsafe {
        let sv = scale.map(|s| vdupq_n_f32(s));
        let zero = vdupq_n_f32(0.0);
        let mut tmp = [[(zero, zero); 8]; 4];
        let mut c = 0;

        while c < simd_cols {
            let p = ptr.add(2 * c);

            for n2 in 0..8usize {
                let a0 = vld2q_f32(p.add(n2 * stride));
                let a1 = vld2q_f32(p.add((8 + n2) * stride));
                let a2 = vld2q_f32(p.add((16 + n2) * stride));
                let a3 = vld2q_f32(p.add((24 + n2) * stride));

                let y = bfly4_f32x4(a0.0, a0.1, a1.0, a1.1, a2.0, a2.1, a3.0, a3.1, inverse);

                tmp[0][n2] = y[0];

                if n2 == 0 {
                    tmp[1][0] = y[1];
                    tmp[2][0] = y[2];
                    tmp[3][0] = y[3];
                } else {
                    for k1 in 1..4usize {
                        let tw = twiddles[(k1 - 1) * 8 + n2];
                        tmp[k1][n2] = cmul_dir_f32x4(
                            y[k1].0,
                            y[k1].1,
                            vdupq_n_f32(tw.re),
                            vdupq_n_f32(tw.im),
                            inverse,
                        );
                    }
                }
            }

            for (k1, row) in tmp.iter().enumerate() {
                let out = bfly8_f32x4(*row, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    store_scaled_f32x4(p.add((k1 + 4 * k2) * stride), or, oi, sv);
                }
            }

            c += 4;
        }
    }
}

fn fft_cols_64_f64(
    data: &mut [Complex<f64>],
    cols: usize,
    simd_cols: usize,
    twiddles: &[Complex<f64>; 56],
    inverse: bool,
    scale: Option<f64>,
) {
    let ptr = data.as_mut_ptr().cast::<f64>();
    let stride = 2 * cols;

    unsafe {
        let sv = scale.map(|s| vdupq_n_f64(s));
        let zero = vdupq_n_f64(0.0);
        let mut tmp = [[(zero, zero); 8]; 8];
        let mut c = 0;

        while c < simd_cols {
            let p = ptr.add(2 * c);

            for n2 in 0..8usize {
                let mut x = [(zero, zero); 8];

                for (n1, slot) in x.iter_mut().enumerate() {
                    let v = vld2q_f64(p.add((8 * n1 + n2) * stride));
                    *slot = (v.0, v.1);
                }

                let y = bfly8_f64x2(x, inverse);

                tmp[0][n2] = y[0];

                if n2 == 0 {
                    for k1 in 1..8usize {
                        tmp[k1][0] = y[k1];
                    }
                } else {
                    for k1 in 1..8usize {
                        let tw = twiddles[(k1 - 1) * 8 + n2];
                        tmp[k1][n2] = cmul_dir_f64x2(
                            y[k1].0,
                            y[k1].1,
                            vdupq_n_f64(tw.re),
                            vdupq_n_f64(tw.im),
                            inverse,
                        );
                    }
                }
            }

            for (k1, row) in tmp.iter().enumerate() {
                let out = bfly8_f64x2(*row, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    store_scaled_f64x2(p.add((k1 + 8 * k2) * stride), or, oi, sv);
                }
            }

            c += 2;
        }
    }
}

fn fft_cols_64_f32(
    data: &mut [Complex<f32>],
    cols: usize,
    simd_cols: usize,
    twiddles: &[Complex<f32>; 56],
    inverse: bool,
    scale: Option<f32>,
) {
    let ptr = data.as_mut_ptr().cast::<f32>();
    let stride = 2 * cols;

    unsafe {
        let sv = scale.map(|s| vdupq_n_f32(s));
        let zero = vdupq_n_f32(0.0);
        let mut tmp = [[(zero, zero); 8]; 8];
        let mut c = 0;

        while c < simd_cols {
            let p = ptr.add(2 * c);

            for n2 in 0..8usize {
                let mut x = [(zero, zero); 8];

                for (n1, slot) in x.iter_mut().enumerate() {
                    let v = vld2q_f32(p.add((8 * n1 + n2) * stride));
                    *slot = (v.0, v.1);
                }

                let y = bfly8_f32x4(x, inverse);

                tmp[0][n2] = y[0];

                if n2 == 0 {
                    for k1 in 1..8usize {
                        tmp[k1][0] = y[k1];
                    }
                } else {
                    for k1 in 1..8usize {
                        let tw = twiddles[(k1 - 1) * 8 + n2];
                        tmp[k1][n2] = cmul_dir_f32x4(
                            y[k1].0,
                            y[k1].1,
                            vdupq_n_f32(tw.re),
                            vdupq_n_f32(tw.im),
                            inverse,
                        );
                    }
                }
            }

            for (k1, row) in tmp.iter().enumerate() {
                let out = bfly8_f32x4(*row, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    store_scaled_f32x4(p.add((k1 + 8 * k2) * stride), or, oi, sv);
                }
            }

            c += 4;
        }
    }
}
