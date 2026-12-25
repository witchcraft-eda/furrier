//! Zero-scratch unrolled small-N FFT codelets (`N = 2, 3, 4, 5, 7, 8, 16, 32, 64, 128`).
//!
//! All codelets operate strictly in-place with `StackReq::EMPTY`, avoiding `MemStack`
//! zero-initialization and dynamic stage-dispatch overhead on small 1D transforms and
//! small-to-medium 2D grids.

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::portable::{cmul, cmul_dir, radix7_butterfly};

#[inline(always)]
pub(crate) fn fft_2<F: Float>(buf: &mut [Complex<F>]) {
    let a = buf[0];
    let b = buf[1];
    buf[0] = a + b;
    buf[1] = a - b;
}

#[inline(always)]
pub(crate) fn fft_3<F: Float>(buf: &mut [Complex<F>], inverse: bool) {
    let neg_half = F::from_f64(-0.5);
    let sqrt3_2 = F::from_f64(0.866_025_403_784_438_6);
    let s = if inverse { sqrt3_2 } else { -sqrt3_2 };

    let v0 = buf[0];
    let v1 = buf[1];
    let v2 = buf[2];

    let t1 = v1 + v2;
    let t2 = v1 - v2;
    let m1 = Complex::new(
        neg_half.mul_add(t1.re, v0.re),
        neg_half.mul_add(t1.im, v0.im),
    );
    let m2 = Complex::new((-s) * t2.im, s * t2.re);

    buf[0] = v0 + t1;
    buf[1] = m1 + m2;
    buf[2] = m1 - m2;
}

#[inline(always)]
fn bfly4<F: Float>(
    v0: Complex<F>,
    v1: Complex<F>,
    v2: Complex<F>,
    v3: Complex<F>,
    inverse: bool,
) -> [Complex<F>; 4] {
    let t0 = v0 + v2;
    let t1 = v0 - v2;
    let t2 = v1 + v3;
    let t3 = v1 - v3;

    let rot = if inverse {
        Complex::new(-t3.im, t3.re)
    } else {
        Complex::new(t3.im, -t3.re)
    };

    [t0 + t2, t1 + rot, t0 - t2, t1 - rot]
}

#[inline(always)]
pub(crate) fn fft_4<F: Float>(buf: &mut [Complex<F>], inverse: bool) {
    let [y0, y1, y2, y3] = bfly4(buf[0], buf[1], buf[2], buf[3], inverse);

    buf[0] = y0;
    buf[1] = y1;
    buf[2] = y2;
    buf[3] = y3;
}

#[inline(always)]
pub(crate) fn fft_5<F: Float>(buf: &mut [Complex<F>], inverse: bool) {
    let c1 = F::from_f64(0.309_016_994_374_947_45);
    let c2 = F::from_f64(-0.809_016_994_374_947_5);
    let s1_abs = F::from_f64(0.951_056_516_295_153_5);
    let s2_abs = F::from_f64(0.587_785_252_292_473_1);
    let (s1, s2) = if inverse {
        (s1_abs, s2_abs)
    } else {
        (-s1_abs, -s2_abs)
    };

    let v0 = buf[0];
    let v1 = buf[1];
    let v2 = buf[2];
    let v3 = buf[3];
    let v4 = buf[4];

    let t1 = v1 + v4;
    let t2 = v2 + v3;
    let t3 = v1 - v4;
    let t4 = v2 - v3;

    let r1 = Complex::new(
        c2.mul_add(t2.re, c1.mul_add(t1.re, v0.re)),
        c2.mul_add(t2.im, c1.mul_add(t1.im, v0.im)),
    );
    let r2 = Complex::new(
        c1.mul_add(t2.re, c2.mul_add(t1.re, v0.re)),
        c1.mul_add(t2.im, c2.mul_add(t1.im, v0.im)),
    );

    let u1_re = s2.mul_add(t4.re, s1 * t3.re);
    let u1_im = s2.mul_add(t4.im, s1 * t3.im);
    let i1 = Complex::new(-u1_im, u1_re);

    let neg_s1 = -s1;
    let u2_re = neg_s1.mul_add(t4.re, s2 * t3.re);
    let u2_im = neg_s1.mul_add(t4.im, s2 * t3.im);
    let i2 = Complex::new(-u2_im, u2_re);

    buf[0] = v0 + (t1 + t2);
    buf[1] = r1 + i1;
    buf[2] = r2 + i2;
    buf[3] = r2 - i2;
    buf[4] = r1 - i1;
}

#[inline(always)]
pub(crate) fn fft_7<F: Float>(buf: &mut [Complex<F>], inverse: bool) {
    let c1 = F::from_f64(6.234_898_018_587_336e-1);
    let c2 = F::from_f64(-2.225_209_339_563_143_4e-1);
    let c3 = F::from_f64(-9.009_688_679_024_19e-1);
    let s1_abs = F::from_f64(7.818_314_824_680_298e-1);
    let s2_abs = F::from_f64(9.749_279_121_818_236e-1);
    let s3_abs = F::from_f64(4.338_837_391_175_582_3e-1);
    let (s1, s2, s3) = if inverse {
        (s1_abs, s2_abs, s3_abs)
    } else {
        (-s1_abs, -s2_abs, -s3_abs)
    };

    let y = radix7_butterfly(
        buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], c1, c2, c3, s1, s2, s3,
    );

    buf[..7].copy_from_slice(&y);
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn bfly8<F: Float>(
    x0: Complex<F>,
    x1: Complex<F>,
    x2: Complex<F>,
    x3: Complex<F>,
    x4: Complex<F>,
    x5: Complex<F>,
    x6: Complex<F>,
    x7: Complex<F>,
    inverse: bool,
) -> [Complex<F>; 8] {
    let [e0, e1, e2, e3] = bfly4(x0, x2, x4, x6, inverse);
    let [o0, o1, o2, o3] = bfly4(x1, x3, x5, x7, inverse);
    let c = F::from_f64(core::f64::consts::FRAC_1_SQRT_2);

    let (t1, t2, t3) = if inverse {
        (
            Complex::new(c * (o1.re - o1.im), c * (o1.re + o1.im)),
            Complex::new(-o2.im, o2.re),
            Complex::new(-c * (o3.re + o3.im), c * (o3.re - o3.im)),
        )
    } else {
        (
            Complex::new(c * (o1.re + o1.im), c * (o1.im - o1.re)),
            Complex::new(o2.im, -o2.re),
            Complex::new(c * (o3.im - o3.re), -c * (o3.re + o3.im)),
        )
    };

    [
        e0 + o0,
        e1 + t1,
        e2 + t2,
        e3 + t3,
        e0 - o0,
        e1 - t1,
        e2 - t2,
        e3 - t3,
    ]
}

#[inline(always)]
pub(crate) fn fft_8<F: Float>(buf: &mut [Complex<F>], inverse: bool) {
    let y = bfly8(
        buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7], inverse,
    );
    buf[..8].copy_from_slice(&y);
}

#[inline]
pub(crate) fn fft_16<F: Float>(buf: &mut [Complex<F>], inverse: bool) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_codelets::try_fft_16(buf, inverse) {
            return;
        }
    }

    fft_16_portable(buf, inverse);
}

fn fft_16_portable<F: Float>(buf: &mut [Complex<F>], inverse: bool) {
    // 4x4 Cooley-Tukey: n = 4*n1 + n2, k = k1 + 4*k2
    let c8 = F::from_f64(0.923_879_532_511_286_7); // cos(pi/8)
    let s8 = F::from_f64(0.382_683_432_365_089_8); // sin(pi/8)
    let sq = F::from_f64(core::f64::consts::FRAC_1_SQRT_2);

    let (w1, w2, w3) = if inverse {
        (
            Complex::new(c8, s8),
            Complex::new(sq, sq),
            Complex::new(s8, c8),
        )
    } else {
        (
            Complex::new(c8, -s8),
            Complex::new(sq, -sq),
            Complex::new(s8, -c8),
        )
    };
    let (w6, w9) = if inverse {
        (Complex::new(-sq, sq), Complex::new(-c8, -s8))
    } else {
        (Complex::new(-sq, -sq), Complex::new(-c8, s8))
    };

    // Column radix-4s
    let c0 = bfly4(buf[0], buf[4], buf[8], buf[12], inverse);
    let c1 = bfly4(buf[1], buf[5], buf[9], buf[13], inverse);
    let c2 = bfly4(buf[2], buf[6], buf[10], buf[14], inverse);
    let c3 = bfly4(buf[3], buf[7], buf[11], buf[15], inverse);

    // Apply W_16^(k1 * n2) and run row radix-4s along n2 -> output X[k1 + 4*k2]
    let r0 = bfly4(c0[0], c1[0], c2[0], c3[0], inverse);

    let r1 = bfly4(
        c0[1],
        cmul(c1[1], w1),
        cmul(c2[1], w2),
        cmul(c3[1], w3),
        inverse,
    );

    let r2 = bfly4(
        c0[2],
        cmul(c1[2], w2),
        if inverse {
            Complex::new(-c2[2].im, c2[2].re)
        } else {
            Complex::new(c2[2].im, -c2[2].re)
        },
        cmul(c3[2], w6),
        inverse,
    );

    let r3 = bfly4(
        c0[3],
        cmul(c1[3], w3),
        cmul(c2[3], w6),
        cmul(c3[3], w9),
        inverse,
    );

    buf[0] = r0[0];
    buf[1] = r1[0];
    buf[2] = r2[0];
    buf[3] = r3[0];

    buf[4] = r0[1];
    buf[5] = r1[1];
    buf[6] = r2[1];
    buf[7] = r3[1];

    buf[8] = r0[2];
    buf[9] = r1[2];
    buf[10] = r2[2];
    buf[11] = r3[2];

    buf[12] = r0[3];
    buf[13] = r1[3];
    buf[14] = r2[3];
    buf[15] = r3[3];
}

/// Zero-scratch 32-point FFT (`4x8` Cooley–Tukey: `n = 8*n1 + n2`, `k = k1 + 4*k2`).
///
/// `twiddles` stores `W_32^(k1 * n2)` for `k1 in 1..4, n2 in 0..8` (24 entries).
#[inline]
pub(crate) fn fft_32<F: Float>(buf: &mut [Complex<F>], twiddles: &[Complex<F>; 24], inverse: bool) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_codelets::try_fft_32(buf, twiddles, inverse) {
            return;
        }
    }

    fft_32_portable(buf, twiddles, inverse);
}

fn fft_32_portable<F: Float>(buf: &mut [Complex<F>], twiddles: &[Complex<F>; 24], inverse: bool) {
    let mut rows = [[Complex::new(F::ZERO, F::ZERO); 8]; 4];

    for n2 in 0..8 {
        let [y0, y1, y2, y3] = bfly4(buf[n2], buf[8 + n2], buf[16 + n2], buf[24 + n2], inverse);

        rows[0][n2] = y0;
        rows[1][n2] = if n2 == 0 {
            y1
        } else {
            cmul_dir(y1, twiddles[n2], inverse)
        };
        rows[2][n2] = if n2 == 0 {
            y2
        } else {
            cmul_dir(y2, twiddles[8 + n2], inverse)
        };
        rows[3][n2] = if n2 == 0 {
            y3
        } else {
            cmul_dir(y3, twiddles[16 + n2], inverse)
        };
    }

    for (k1, row) in rows.iter_mut().enumerate() {
        fft_8(row, inverse);

        for (k2, &val) in row.iter().enumerate() {
            buf[k1 + 4 * k2] = val;
        }
    }
}

/// Zero-scratch 64-point FFT (`8x8` Cooley–Tukey: `n = 8*n1 + n2`, `k = k1 + 8*k2`).
///
/// `twiddles` stores forward `W_64^(k1 * n2)` for `k1 in 1..8, n2 in 0..8` (56 entries),
/// conjugated on the fly when `inverse == true`.
#[inline]
pub(crate) fn fft_64<F: Float>(buf: &mut [Complex<F>], twiddles: &[Complex<F>; 56], inverse: bool) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_codelets::try_fft_64(buf, twiddles, inverse) {
            return;
        }
    }

    fft_64_portable(buf, twiddles, inverse);
}

fn fft_64_portable<F: Float>(buf: &mut [Complex<F>], twiddles: &[Complex<F>; 56], inverse: bool) {
    let mut rows = [[Complex::new(F::ZERO, F::ZERO); 8]; 8];

    for n2 in 0..8 {
        let y = bfly8(
            buf[n2],
            buf[8 + n2],
            buf[16 + n2],
            buf[24 + n2],
            buf[32 + n2],
            buf[40 + n2],
            buf[48 + n2],
            buf[56 + n2],
            inverse,
        );

        rows[0][n2] = y[0];

        for k1 in 1..8 {
            rows[k1][n2] = if n2 == 0 {
                y[k1]
            } else {
                cmul_dir(y[k1], twiddles[(k1 - 1) * 8 + n2], inverse)
            };
        }
    }

    for (k1, row) in rows.iter_mut().enumerate() {
        fft_8(row, inverse);

        for (k2, &val) in row.iter().enumerate() {
            buf[k1 + 8 * k2] = val;
        }
    }
}

/// Zero-scratch 128-point FFT (`8x16` Cooley–Tukey: `n = 16*n1 + n2`, `k = k1 + 8*k2`).
///
/// `twiddles` stores forward `W_128^(k1 * n2)` for `k1 in 1..8, n2 in 0..16` (112 entries),
/// conjugated on the fly when `inverse == true`.
#[inline]
pub(crate) fn fft_128<F: Float>(
    buf: &mut [Complex<F>],
    twiddles: &[Complex<F>; 112],
    inverse: bool,
) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_codelets::try_fft_128(buf, twiddles, inverse) {
            return;
        }
    }

    fft_128_portable(buf, twiddles, inverse);
}

fn fft_128_portable<F: Float>(buf: &mut [Complex<F>], twiddles: &[Complex<F>; 112], inverse: bool) {
    let mut rows = [[Complex::new(F::ZERO, F::ZERO); 16]; 8];

    for n2 in 0..16 {
        let y = bfly8(
            buf[n2],
            buf[16 + n2],
            buf[32 + n2],
            buf[48 + n2],
            buf[64 + n2],
            buf[80 + n2],
            buf[96 + n2],
            buf[112 + n2],
            inverse,
        );

        rows[0][n2] = y[0];

        for k1 in 1..8 {
            rows[k1][n2] = if n2 == 0 {
                y[k1]
            } else {
                cmul_dir(y[k1], twiddles[(k1 - 1) * 16 + n2], inverse)
            };
        }
    }

    for (k1, row) in rows.iter_mut().enumerate() {
        fft_16_portable(row, inverse);

        for (k2, &val) in row.iter().enumerate() {
            buf[k1 + 8 * k2] = val;
        }
    }
}

/// Returns `true` when [`try_fft_cols_direct`] handles the vertical column pass for a
/// contiguous row-major `rows x cols` grid directly in place without transposing.
#[allow(clippy::extra_unused_type_parameters)]
#[inline]
pub(crate) fn supports_direct_cols<F: Float>(rows: usize, cols: usize) -> bool {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        neon_codelets::supports_direct_cols::<F>(rows, cols)
    }

    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        let _ = (rows, cols);
        false
    }
}

/// Execute vertical 1D FFTs along every column of a row-major `rows x cols` slice directly
/// in place (avoiding both 2D matrix transposes) when supported on the current target.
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
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        neon_codelets::try_fft_cols_direct(data, rows, cols, tw32, tw64, inverse, scale)
    }

    #[cfg(not(all(feature = "simd", target_arch = "aarch64")))]
    {
        let _ = (data, rows, cols, tw32, tw64, inverse, scale);
        false
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod neon_codelets {
    #![deny(unsafe_op_in_unsafe_fn)]

    use core::any::TypeId;
    use core::arch::aarch64::{
        float32x4_t, float32x4x2_t, float64x2_t, float64x2x2_t, vaddq_f32, vaddq_f64, vdupq_n_f32,
        vdupq_n_f64, vfmaq_f32, vfmaq_f64, vld1q_f32, vld2q_f32, vld2q_f64, vmulq_f32, vmulq_f64,
        vnegq_f32, vnegq_f64, vreinterpretq_f32_f64, vreinterpretq_f64_f32, vst2q_f32, vst2q_f64,
        vsubq_f32, vsubq_f64, vtrn1q_f32, vtrn1q_f64, vtrn2q_f32, vtrn2q_f64, vzip1q_f64,
        vzip2q_f64,
    };

    use broomstick_complex::Complex;
    use broomstick_core::Float;

    #[inline(always)]
    unsafe fn cmul_dir_f64x2(
        ar: float64x2_t,
        ai: float64x2_t,
        br: float64x2_t,
        bi: float64x2_t,
        inverse: bool,
    ) -> (float64x2_t, float64x2_t) {
        unsafe {
            if inverse {
                (
                    vfmaq_f64(vmulq_f64(ai, bi), ar, br),
                    vfmaq_f64(vnegq_f64(vmulq_f64(ar, bi)), ai, br),
                )
            } else {
                (
                    vfmaq_f64(vnegq_f64(vmulq_f64(ai, bi)), ar, br),
                    vfmaq_f64(vmulq_f64(ai, br), ar, bi),
                )
            }
        }
    }

    #[inline(always)]
    unsafe fn cmul_dir_f32x4(
        ar: float32x4_t,
        ai: float32x4_t,
        br: float32x4_t,
        bi: float32x4_t,
        inverse: bool,
    ) -> (float32x4_t, float32x4_t) {
        unsafe {
            if inverse {
                (
                    vfmaq_f32(vmulq_f32(ai, bi), ar, br),
                    vfmaq_f32(vnegq_f32(vmulq_f32(ar, bi)), ai, br),
                )
            } else {
                (
                    vfmaq_f32(vnegq_f32(vmulq_f32(ai, bi)), ar, br),
                    vfmaq_f32(vmulq_f32(ai, br), ar, bi),
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn bfly4_f64x2(
        v0r: float64x2_t,
        v0i: float64x2_t,
        v1r: float64x2_t,
        v1i: float64x2_t,
        v2r: float64x2_t,
        v2i: float64x2_t,
        v3r: float64x2_t,
        v3i: float64x2_t,
        inverse: bool,
    ) -> [(float64x2_t, float64x2_t); 4] {
        unsafe {
            let t0r = vaddq_f64(v0r, v2r);
            let t0i = vaddq_f64(v0i, v2i);
            let t1r = vsubq_f64(v0r, v2r);
            let t1i = vsubq_f64(v0i, v2i);
            let t2r = vaddq_f64(v1r, v3r);
            let t2i = vaddq_f64(v1i, v3i);
            let t3r = vsubq_f64(v1r, v3r);
            let t3i = vsubq_f64(v1i, v3i);

            let (rr, ri) = if inverse {
                (vnegq_f64(t3i), t3r)
            } else {
                (t3i, vnegq_f64(t3r))
            };

            [
                (vaddq_f64(t0r, t2r), vaddq_f64(t0i, t2i)),
                (vaddq_f64(t1r, rr), vaddq_f64(t1i, ri)),
                (vsubq_f64(t0r, t2r), vsubq_f64(t0i, t2i)),
                (vsubq_f64(t1r, rr), vsubq_f64(t1i, ri)),
            ]
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn bfly4_f32x4(
        v0r: float32x4_t,
        v0i: float32x4_t,
        v1r: float32x4_t,
        v1i: float32x4_t,
        v2r: float32x4_t,
        v2i: float32x4_t,
        v3r: float32x4_t,
        v3i: float32x4_t,
        inverse: bool,
    ) -> [(float32x4_t, float32x4_t); 4] {
        unsafe {
            let t0r = vaddq_f32(v0r, v2r);
            let t0i = vaddq_f32(v0i, v2i);
            let t1r = vsubq_f32(v0r, v2r);
            let t1i = vsubq_f32(v0i, v2i);
            let t2r = vaddq_f32(v1r, v3r);
            let t2i = vaddq_f32(v1i, v3i);
            let t3r = vsubq_f32(v1r, v3r);
            let t3i = vsubq_f32(v1i, v3i);

            let (rr, ri) = if inverse {
                (vnegq_f32(t3i), t3r)
            } else {
                (t3i, vnegq_f32(t3r))
            };

            [
                (vaddq_f32(t0r, t2r), vaddq_f32(t0i, t2i)),
                (vaddq_f32(t1r, rr), vaddq_f32(t1i, ri)),
                (vsubq_f32(t0r, t2r), vsubq_f32(t0i, t2i)),
                (vsubq_f32(t1r, rr), vsubq_f32(t1i, ri)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn bfly8_f64x2(
        x: [(float64x2_t, float64x2_t); 8],
        inverse: bool,
    ) -> [(float64x2_t, float64x2_t); 8] {
        unsafe {
            let e = bfly4_f64x2(
                x[0].0, x[0].1, x[2].0, x[2].1, x[4].0, x[4].1, x[6].0, x[6].1, inverse,
            );
            let o = bfly4_f64x2(
                x[1].0, x[1].1, x[3].0, x[3].1, x[5].0, x[5].1, x[7].0, x[7].1, inverse,
            );

            let c = vdupq_n_f64(core::f64::consts::FRAC_1_SQRT_2);
            let (t1, t2, t3) = if inverse {
                (
                    (
                        vmulq_f64(c, vsubq_f64(o[1].0, o[1].1)),
                        vmulq_f64(c, vaddq_f64(o[1].0, o[1].1)),
                    ),
                    (vnegq_f64(o[2].1), o[2].0),
                    (
                        vnegq_f64(vmulq_f64(c, vaddq_f64(o[3].0, o[3].1))),
                        vmulq_f64(c, vsubq_f64(o[3].0, o[3].1)),
                    ),
                )
            } else {
                (
                    (
                        vmulq_f64(c, vaddq_f64(o[1].0, o[1].1)),
                        vmulq_f64(c, vsubq_f64(o[1].1, o[1].0)),
                    ),
                    (o[2].1, vnegq_f64(o[2].0)),
                    (
                        vmulq_f64(c, vsubq_f64(o[3].1, o[3].0)),
                        vnegq_f64(vmulq_f64(c, vaddq_f64(o[3].0, o[3].1))),
                    ),
                )
            };

            let t = [o[0], t1, t2, t3];
            [
                (vaddq_f64(e[0].0, t[0].0), vaddq_f64(e[0].1, t[0].1)),
                (vaddq_f64(e[1].0, t[1].0), vaddq_f64(e[1].1, t[1].1)),
                (vaddq_f64(e[2].0, t[2].0), vaddq_f64(e[2].1, t[2].1)),
                (vaddq_f64(e[3].0, t[3].0), vaddq_f64(e[3].1, t[3].1)),
                (vsubq_f64(e[0].0, t[0].0), vsubq_f64(e[0].1, t[0].1)),
                (vsubq_f64(e[1].0, t[1].0), vsubq_f64(e[1].1, t[1].1)),
                (vsubq_f64(e[2].0, t[2].0), vsubq_f64(e[2].1, t[2].1)),
                (vsubq_f64(e[3].0, t[3].0), vsubq_f64(e[3].1, t[3].1)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn bfly8_f32x4(
        x: [(float32x4_t, float32x4_t); 8],
        inverse: bool,
    ) -> [(float32x4_t, float32x4_t); 8] {
        unsafe {
            let e = bfly4_f32x4(
                x[0].0, x[0].1, x[2].0, x[2].1, x[4].0, x[4].1, x[6].0, x[6].1, inverse,
            );
            let o = bfly4_f32x4(
                x[1].0, x[1].1, x[3].0, x[3].1, x[5].0, x[5].1, x[7].0, x[7].1, inverse,
            );

            let c = vdupq_n_f32(core::f64::consts::FRAC_1_SQRT_2 as f32);
            let (t1, t2, t3) = if inverse {
                (
                    (
                        vmulq_f32(c, vsubq_f32(o[1].0, o[1].1)),
                        vmulq_f32(c, vaddq_f32(o[1].0, o[1].1)),
                    ),
                    (vnegq_f32(o[2].1), o[2].0),
                    (
                        vnegq_f32(vmulq_f32(c, vaddq_f32(o[3].0, o[3].1))),
                        vmulq_f32(c, vsubq_f32(o[3].0, o[3].1)),
                    ),
                )
            } else {
                (
                    (
                        vmulq_f32(c, vaddq_f32(o[1].0, o[1].1)),
                        vmulq_f32(c, vsubq_f32(o[1].1, o[1].0)),
                    ),
                    (o[2].1, vnegq_f32(o[2].0)),
                    (
                        vmulq_f32(c, vsubq_f32(o[3].1, o[3].0)),
                        vnegq_f32(vmulq_f32(c, vaddq_f32(o[3].0, o[3].1))),
                    ),
                )
            };

            let t = [o[0], t1, t2, t3];
            [
                (vaddq_f32(e[0].0, t[0].0), vaddq_f32(e[0].1, t[0].1)),
                (vaddq_f32(e[1].0, t[1].0), vaddq_f32(e[1].1, t[1].1)),
                (vaddq_f32(e[2].0, t[2].0), vaddq_f32(e[2].1, t[2].1)),
                (vaddq_f32(e[3].0, t[3].0), vaddq_f32(e[3].1, t[3].1)),
                (vsubq_f32(e[0].0, t[0].0), vsubq_f32(e[0].1, t[0].1)),
                (vsubq_f32(e[1].0, t[1].0), vsubq_f32(e[1].1, t[1].1)),
                (vsubq_f32(e[2].0, t[2].0), vsubq_f32(e[2].1, t[2].1)),
                (vsubq_f32(e[3].0, t[3].0), vsubq_f32(e[3].1, t[3].1)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn transpose_4x4_f32(
        r0: float32x4_t,
        r1: float32x4_t,
        r2: float32x4_t,
        r3: float32x4_t,
    ) -> [float32x4_t; 4] {
        unsafe {
            let t0 = vreinterpretq_f64_f32(vtrn1q_f32(r0, r1));
            let t1 = vreinterpretq_f64_f32(vtrn2q_f32(r0, r1));
            let t2 = vreinterpretq_f64_f32(vtrn1q_f32(r2, r3));
            let t3 = vreinterpretq_f64_f32(vtrn2q_f32(r2, r3));

            [
                vreinterpretq_f32_f64(vzip1q_f64(t0, t2)),
                vreinterpretq_f32_f64(vzip1q_f64(t1, t3)),
                vreinterpretq_f32_f64(vzip2q_f64(t0, t2)),
                vreinterpretq_f32_f64(vzip2q_f64(t1, t3)),
            ]
        }
    }

    #[inline]
    pub(crate) fn try_fft_16<F: Float>(buf: &mut [Complex<F>], inverse: bool) -> bool {
        assert!(buf.len() >= 16);

        if TypeId::of::<F>() == TypeId::of::<f64>() {
            unsafe {
                let s =
                    core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<Complex<f64>>(), 16);
                fft_16_f64(s, inverse);
            }
            return true;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            unsafe {
                let s =
                    core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<Complex<f32>>(), 16);
                fft_16_f32(s, inverse);
            }
            return true;
        }

        false
    }

    /// In-register NEON 16-point `f64` FFT (4x4 Cooley–Tukey, 2x `f64x2` column passes).
    fn fft_16_f64(buf: &mut [Complex<f64>], inverse: bool) {
        let ptr = buf.as_mut_ptr().cast::<f64>();
        let c8 = 0.923_879_532_511_286_7_f64;
        let s8 = 0.382_683_432_365_089_8_f64;
        let sq = core::f64::consts::FRAC_1_SQRT_2;
        let sgn = if inverse { 1.0_f64 } else { -1.0_f64 };

        // SAFETY: `buf.len() == 16`, NEON is mandatory on `aarch64`.
        unsafe {
            // Pass 1: 4 column radix-4s as two 2-wide halves (cols 0..2 and cols 2..4)
            let a0 = vld2q_f64(ptr);
            let a1 = vld2q_f64(ptr.add(8));
            let a2 = vld2q_f64(ptr.add(16));
            let a3 = vld2q_f64(ptr.add(24));

            let b0 = vld2q_f64(ptr.add(4));
            let b1 = vld2q_f64(ptr.add(12));
            let b2 = vld2q_f64(ptr.add(20));
            let b3 = vld2q_f64(ptr.add(28));

            let mut ya = bfly4_f64x2(a0.0, a0.1, a1.0, a1.1, a2.0, a2.1, a3.0, a3.1, inverse);
            let mut yb = bfly4_f64x2(b0.0, b0.1, b1.0, b1.1, b2.0, b2.1, b3.0, b3.1, inverse);

            // Apply W_16^(k1 * n2) for k1 = 1, 2, 3
            let w1a_r = [1.0, c8];
            let w1a_i = [0.0, sgn * s8];
            let w1b_r = [sq, s8];
            let w1b_i = [sgn * sq, sgn * c8];

            let w2a_r = [1.0, sq];
            let w2a_i = [0.0, sgn * sq];
            let w2b_r = [0.0, -sq];
            let w2b_i = [sgn, sgn * sq];

            let w3a_r = [1.0, s8];
            let w3a_i = [0.0, sgn * c8];
            let w3b_r = [-sq, -c8];
            let w3b_i = [sgn * sq, -sgn * s8];

            ya[1] = cmul_dir_f64x2(
                ya[1].0,
                ya[1].1,
                core::arch::aarch64::vld1q_f64(w1a_r.as_ptr()),
                core::arch::aarch64::vld1q_f64(w1a_i.as_ptr()),
                false,
            );
            yb[1] = cmul_dir_f64x2(
                yb[1].0,
                yb[1].1,
                core::arch::aarch64::vld1q_f64(w1b_r.as_ptr()),
                core::arch::aarch64::vld1q_f64(w1b_i.as_ptr()),
                false,
            );

            ya[2] = cmul_dir_f64x2(
                ya[2].0,
                ya[2].1,
                core::arch::aarch64::vld1q_f64(w2a_r.as_ptr()),
                core::arch::aarch64::vld1q_f64(w2a_i.as_ptr()),
                false,
            );
            yb[2] = cmul_dir_f64x2(
                yb[2].0,
                yb[2].1,
                core::arch::aarch64::vld1q_f64(w2b_r.as_ptr()),
                core::arch::aarch64::vld1q_f64(w2b_i.as_ptr()),
                false,
            );

            ya[3] = cmul_dir_f64x2(
                ya[3].0,
                ya[3].1,
                core::arch::aarch64::vld1q_f64(w3a_r.as_ptr()),
                core::arch::aarch64::vld1q_f64(w3a_i.as_ptr()),
                false,
            );
            yb[3] = cmul_dir_f64x2(
                yb[3].0,
                yb[3].1,
                core::arch::aarch64::vld1q_f64(w3b_r.as_ptr()),
                core::arch::aarch64::vld1q_f64(w3b_i.as_ptr()),
                false,
            );

            // Transpose 4x4 in registers: T[n2, k1]
            // Left half (k1 in 0..2): rows n2 = 0,1,2,3
            let t0_lo_r = vtrn1q_f64(ya[0].0, ya[1].0);
            let t0_lo_i = vtrn1q_f64(ya[0].1, ya[1].1);
            let t1_lo_r = vtrn2q_f64(ya[0].0, ya[1].0);
            let t1_lo_i = vtrn2q_f64(ya[0].1, ya[1].1);
            let t2_lo_r = vtrn1q_f64(yb[0].0, yb[1].0);
            let t2_lo_i = vtrn1q_f64(yb[0].1, yb[1].1);
            let t3_lo_r = vtrn2q_f64(yb[0].0, yb[1].0);
            let t3_lo_i = vtrn2q_f64(yb[0].1, yb[1].1);

            // Right half (k1 in 2..4): rows n2 = 0,1,2,3
            let t0_hi_r = vtrn1q_f64(ya[2].0, ya[3].0);
            let t0_hi_i = vtrn1q_f64(ya[2].1, ya[3].1);
            let t1_hi_r = vtrn2q_f64(ya[2].0, ya[3].0);
            let t1_hi_i = vtrn2q_f64(ya[2].1, ya[3].1);
            let t2_hi_r = vtrn1q_f64(yb[2].0, yb[3].0);
            let t2_hi_i = vtrn1q_f64(yb[2].1, yb[3].1);
            let t3_hi_r = vtrn2q_f64(yb[2].0, yb[3].0);
            let t3_hi_i = vtrn2q_f64(yb[2].1, yb[3].1);

            // Pass 2: column radix-4s along n2 -> directly writes X[k1 + 4*k2]
            let oa = bfly4_f64x2(
                t0_lo_r, t0_lo_i, t1_lo_r, t1_lo_i, t2_lo_r, t2_lo_i, t3_lo_r, t3_lo_i, inverse,
            );
            let ob = bfly4_f64x2(
                t0_hi_r, t0_hi_i, t1_hi_r, t1_hi_i, t2_hi_r, t2_hi_i, t3_hi_r, t3_hi_i, inverse,
            );

            vst2q_f64(ptr, float64x2x2_t(oa[0].0, oa[0].1));
            vst2q_f64(ptr.add(4), float64x2x2_t(ob[0].0, ob[0].1));
            vst2q_f64(ptr.add(8), float64x2x2_t(oa[1].0, oa[1].1));
            vst2q_f64(ptr.add(12), float64x2x2_t(ob[1].0, ob[1].1));
            vst2q_f64(ptr.add(16), float64x2x2_t(oa[2].0, oa[2].1));
            vst2q_f64(ptr.add(20), float64x2x2_t(ob[2].0, ob[2].1));
            vst2q_f64(ptr.add(24), float64x2x2_t(oa[3].0, oa[3].1));
            vst2q_f64(ptr.add(28), float64x2x2_t(ob[3].0, ob[3].1));
        }
    }

    /// In-register NEON 16-point `f32` FFT (entire 4x4 grid fits in 8 `float32x4_t` registers).
    fn fft_16_f32(buf: &mut [Complex<f32>], inverse: bool) {
        let ptr = buf.as_mut_ptr().cast::<f32>();
        let c8 = 0.923_879_532_511_286_7_f64 as f32;
        let s8 = 0.382_683_432_365_089_8_f64 as f32;
        let sq = core::f64::consts::FRAC_1_SQRT_2 as f32;
        let sgn = if inverse { 1.0_f32 } else { -1.0_f32 };

        // SAFETY: `buf.len() == 16`, NEON is mandatory on `aarch64`.
        unsafe {
            let r0 = vld2q_f32(ptr);
            let r1 = vld2q_f32(ptr.add(8));
            let r2 = vld2q_f32(ptr.add(16));
            let r3 = vld2q_f32(ptr.add(24));

            let mut y = bfly4_f32x4(r0.0, r0.1, r1.0, r1.1, r2.0, r2.1, r3.0, r3.1, inverse);

            let w1r = [1.0_f32, c8, sq, s8];
            let w1i = [0.0_f32, sgn * s8, sgn * sq, sgn * c8];
            let w2r = [1.0_f32, sq, 0.0, -sq];
            let w2i = [0.0_f32, sgn * sq, sgn, sgn * sq];
            let w3r = [1.0_f32, s8, -sq, -c8];
            let w3i = [0.0_f32, sgn * c8, sgn * sq, -sgn * s8];

            y[1] = cmul_dir_f32x4(
                y[1].0,
                y[1].1,
                vld1q_f32(w1r.as_ptr()),
                vld1q_f32(w1i.as_ptr()),
                false,
            );

            y[2] = cmul_dir_f32x4(
                y[2].0,
                y[2].1,
                vld1q_f32(w2r.as_ptr()),
                vld1q_f32(w2i.as_ptr()),
                false,
            );

            y[3] = cmul_dir_f32x4(
                y[3].0,
                y[3].1,
                vld1q_f32(w3r.as_ptr()),
                vld1q_f32(w3i.as_ptr()),
                false,
            );

            let tr = transpose_4x4_f32(y[0].0, y[1].0, y[2].0, y[3].0);
            let ti = transpose_4x4_f32(y[0].1, y[1].1, y[2].1, y[3].1);

            let out = bfly4_f32x4(
                tr[0], ti[0], tr[1], ti[1], tr[2], ti[2], tr[3], ti[3], inverse,
            );

            vst2q_f32(ptr, float32x4x2_t(out[0].0, out[0].1));
            vst2q_f32(ptr.add(8), float32x4x2_t(out[1].0, out[1].1));
            vst2q_f32(ptr.add(16), float32x4x2_t(out[2].0, out[2].1));
            vst2q_f32(ptr.add(24), float32x4x2_t(out[3].0, out[3].1));
        }
    }

    #[inline]
    pub(crate) fn try_fft_32<F: Float>(
        buf: &mut [Complex<F>],
        twiddles: &[Complex<F>; 24],
        inverse: bool,
    ) -> bool {
        assert!(buf.len() >= 32);

        if TypeId::of::<F>() == TypeId::of::<f64>() {
            unsafe {
                let s =
                    core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<Complex<f64>>(), 32);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 24]>());
                fft_32_f64(s, tw, inverse);
            }
            return true;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            unsafe {
                let s =
                    core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<Complex<f32>>(), 32);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 24]>());
                fft_32_f32(s, tw, inverse);
            }
            return true;
        }

        false
    }

    fn fft_32_f64(buf: &mut [Complex<f64>], twiddles: &[Complex<f64>; 24], inverse: bool) {
        let mut tmp = [Complex::new(0.0_f64, 0.0); 32];
        let src_ptr = buf.as_ptr().cast::<f64>();
        let tw_ptr = twiddles.as_ptr().cast::<f64>();
        let tmp_ptr = tmp.as_mut_ptr().cast::<f64>();
        let dst_ptr = buf.as_mut_ptr().cast::<f64>();

        // SAFETY: `buf.len() == 32`, `tmp.len() == 32`, `twiddles.len() == 24`.
        unsafe {
            // Pass 1: 4x8 vertical radix-4 across 8 cols in 4x2-wide chunks -> twiddle -> write transposed 8x4 into `tmp`
            for c_pair in 0..4usize {
                let col = 2 * c_pair;
                let s0 = vld2q_f64(src_ptr.add(2 * col));
                let s1 = vld2q_f64(src_ptr.add(2 * (8 + col)));
                let s2 = vld2q_f64(src_ptr.add(2 * (16 + col)));
                let s3 = vld2q_f64(src_ptr.add(2 * (24 + col)));
                let mut y = bfly4_f64x2(s0.0, s0.1, s1.0, s1.1, s2.0, s2.1, s3.0, s3.1, inverse);

                let w1 = vld2q_f64(tw_ptr.add(2 * col));
                let w2 = vld2q_f64(tw_ptr.add(2 * (8 + col)));
                let w3 = vld2q_f64(tw_ptr.add(2 * (16 + col)));
                y[1] = cmul_dir_f64x2(y[1].0, y[1].1, w1.0, w1.1, inverse);
                y[2] = cmul_dir_f64x2(y[2].0, y[2].1, w2.0, w2.1, inverse);
                y[3] = cmul_dir_f64x2(y[3].0, y[3].1, w3.0, w3.1, inverse);

                // Write rows `col` and `col + 1` of 8x4 `tmp` (row = n2, col = k1)
                let r0_lo = float64x2x2_t(vtrn1q_f64(y[0].0, y[1].0), vtrn1q_f64(y[0].1, y[1].1));
                let r0_hi = float64x2x2_t(vtrn1q_f64(y[2].0, y[3].0), vtrn1q_f64(y[2].1, y[3].1));
                let r1_lo = float64x2x2_t(vtrn2q_f64(y[0].0, y[1].0), vtrn2q_f64(y[0].1, y[1].1));
                let r1_hi = float64x2x2_t(vtrn2q_f64(y[2].0, y[3].0), vtrn2q_f64(y[2].1, y[3].1));

                vst2q_f64(tmp_ptr.add(2 * (4 * col)), r0_lo);
                vst2q_f64(tmp_ptr.add(2 * (4 * col + 2)), r0_hi);
                vst2q_f64(tmp_ptr.add(2 * (4 * (col + 1))), r1_lo);
                vst2q_f64(tmp_ptr.add(2 * (4 * (col + 1) + 2)), r1_hi);
            }

            // Pass 2: vertical radix-8 across 4 cols (`k1 in 0..4`) -> directly lands at `buf[4*k2 + k1]`
            for k_pair in 0..2usize {
                let k_off = 2 * k_pair;
                let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 8];
                for (n2, slot) in x.iter_mut().enumerate() {
                    let v = vld2q_f64(tmp_ptr.add(2 * (4 * n2 + k_off)));
                    *slot = (v.0, v.1);
                }

                let out = bfly8_f64x2(x, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    vst2q_f64(dst_ptr.add(2 * (4 * k2 + k_off)), float64x2x2_t(or, oi));
                }
            }
        }
    }

    fn fft_32_f32(buf: &mut [Complex<f32>], twiddles: &[Complex<f32>; 24], inverse: bool) {
        let mut tmp = [Complex::new(0.0_f32, 0.0); 32];
        let src_ptr = buf.as_ptr().cast::<f32>();
        let tw_ptr = twiddles.as_ptr().cast::<f32>();
        let tmp_ptr = tmp.as_mut_ptr().cast::<f32>();
        let dst_ptr = buf.as_mut_ptr().cast::<f32>();

        // SAFETY: `buf.len() == 32`, `tmp.len() == 32`, `twiddles.len() == 24`.
        unsafe {
            // Pass 1: 4x8 vertical radix-4 in 2x4-wide chunks -> twiddle -> transpose 4x4 into 8x4 `tmp`
            for half in 0..2usize {
                let col = 4 * half;
                let s0 = vld2q_f32(src_ptr.add(2 * col));
                let s1 = vld2q_f32(src_ptr.add(2 * (8 + col)));
                let s2 = vld2q_f32(src_ptr.add(2 * (16 + col)));
                let s3 = vld2q_f32(src_ptr.add(2 * (24 + col)));
                let mut y = bfly4_f32x4(s0.0, s0.1, s1.0, s1.1, s2.0, s2.1, s3.0, s3.1, inverse);

                let w1 = vld2q_f32(tw_ptr.add(2 * col));
                let w2 = vld2q_f32(tw_ptr.add(2 * (8 + col)));
                let w3 = vld2q_f32(tw_ptr.add(2 * (16 + col)));
                y[1] = cmul_dir_f32x4(y[1].0, y[1].1, w1.0, w1.1, inverse);
                y[2] = cmul_dir_f32x4(y[2].0, y[2].1, w2.0, w2.1, inverse);
                y[3] = cmul_dir_f32x4(y[3].0, y[3].1, w3.0, w3.1, inverse);

                let tr = transpose_4x4_f32(y[0].0, y[1].0, y[2].0, y[3].0);
                let ti = transpose_4x4_f32(y[0].1, y[1].1, y[2].1, y[3].1);

                for r in 0..4 {
                    vst2q_f32(
                        tmp_ptr.add(2 * (4 * (col + r))),
                        float32x4x2_t(tr[r], ti[r]),
                    );
                }
            }

            // Pass 2: single 4-wide vertical radix-8 across all 4 columns!
            let mut x = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 8];
            for (n2, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f32(tmp_ptr.add(2 * (4 * n2)));
                *slot = (v.0, v.1);
            }

            let out = bfly8_f32x4(x, inverse);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst2q_f32(dst_ptr.add(2 * (4 * k2)), float32x4x2_t(or, oi));
            }
        }
    }

    #[inline]
    pub(crate) fn try_fft_64<F: Float>(
        buf: &mut [Complex<F>],
        twiddles: &[Complex<F>; 56],
        inverse: bool,
    ) -> bool {
        assert!(buf.len() >= 64);

        if TypeId::of::<F>() == TypeId::of::<f64>() {
            unsafe {
                let s =
                    core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<Complex<f64>>(), 64);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 56]>());
                fft_64_f64(s, tw, inverse);
            }
            return true;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            unsafe {
                let s =
                    core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<Complex<f32>>(), 64);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 56]>());
                fft_64_f32(s, tw, inverse);
            }
            return true;
        }

        false
    }

    fn fft_64_f64(buf: &mut [Complex<f64>], twiddles: &[Complex<f64>; 56], inverse: bool) {
        let mut tmp = [Complex::new(0.0_f64, 0.0); 64];
        let src_ptr = buf.as_ptr().cast::<f64>();
        let tw_ptr = twiddles.as_ptr().cast::<f64>();
        let tmp_ptr = tmp.as_mut_ptr().cast::<f64>();
        let dst_ptr = buf.as_mut_ptr().cast::<f64>();

        // SAFETY: `buf.len() == 64`, `tmp.len() == 64`, `twiddles.len() == 56`.
        unsafe {
            // Pass 1: vertical radix-8 across 8 cols in 4x2-wide passes -> twiddle -> write transposed into `tmp`
            for c_pair in 0..4usize {
                let col = 2 * c_pair;
                let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 8];
                for (n1, slot) in x.iter_mut().enumerate() {
                    let v = vld2q_f64(src_ptr.add(2 * (8 * n1 + col)));
                    *slot = (v.0, v.1);
                }

                let mut y = bfly8_f64x2(x, inverse);

                for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                    let w = vld2q_f64(tw_ptr.add(2 * ((k1 - 1) * 8 + col)));
                    *slot = cmul_dir_f64x2(slot.0, slot.1, w.0, w.1, inverse);
                }

                // Write rows `col` and `col + 1` of 8x8 `tmp` (row = n2, col = k1)
                for k_pair in 0..4usize {
                    let k0 = 2 * k_pair;
                    let r0 = float64x2x2_t(
                        vtrn1q_f64(y[k0].0, y[k0 + 1].0),
                        vtrn1q_f64(y[k0].1, y[k0 + 1].1),
                    );
                    let r1 = float64x2x2_t(
                        vtrn2q_f64(y[k0].0, y[k0 + 1].0),
                        vtrn2q_f64(y[k0].1, y[k0 + 1].1),
                    );

                    vst2q_f64(tmp_ptr.add(2 * (8 * col + k0)), r0);
                    vst2q_f64(tmp_ptr.add(2 * (8 * (col + 1) + k0)), r1);
                }
            }

            // Pass 2: vertical radix-8 across 8 cols of `tmp` -> directly lands at `buf[8*k2 + k1]`
            for k_pair in 0..4usize {
                let k_off = 2 * k_pair;
                let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 8];
                for (n2, slot) in x.iter_mut().enumerate() {
                    let v = vld2q_f64(tmp_ptr.add(2 * (8 * n2 + k_off)));
                    *slot = (v.0, v.1);
                }

                let out = bfly8_f64x2(x, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    vst2q_f64(dst_ptr.add(2 * (8 * k2 + k_off)), float64x2x2_t(or, oi));
                }
            }
        }
    }

    fn fft_64_f32(buf: &mut [Complex<f32>], twiddles: &[Complex<f32>; 56], inverse: bool) {
        let mut tmp = [Complex::new(0.0_f32, 0.0); 64];
        let src_ptr = buf.as_ptr().cast::<f32>();
        let tw_ptr = twiddles.as_ptr().cast::<f32>();
        let tmp_ptr = tmp.as_mut_ptr().cast::<f32>();
        let dst_ptr = buf.as_mut_ptr().cast::<f32>();

        // SAFETY: `buf.len() == 64`, `tmp.len() == 64`, `twiddles.len() == 56`.
        unsafe {
            // Pass 1: vertical radix-8 across 8 cols in 2x4-wide passes -> twiddle -> 4x4 transposed into `tmp`
            for half in 0..2usize {
                let col = 4 * half;
                let mut x = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 8];
                for (n1, slot) in x.iter_mut().enumerate() {
                    let v = vld2q_f32(src_ptr.add(2 * (8 * n1 + col)));
                    *slot = (v.0, v.1);
                }

                let mut y = bfly8_f32x4(x, inverse);

                for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                    let w = vld2q_f32(tw_ptr.add(2 * ((k1 - 1) * 8 + col)));
                    *slot = cmul_dir_f32x4(slot.0, slot.1, w.0, w.1, inverse);
                }

                let tr0 = transpose_4x4_f32(y[0].0, y[1].0, y[2].0, y[3].0);
                let ti0 = transpose_4x4_f32(y[0].1, y[1].1, y[2].1, y[3].1);
                let tr1 = transpose_4x4_f32(y[4].0, y[5].0, y[6].0, y[7].0);
                let ti1 = transpose_4x4_f32(y[4].1, y[5].1, y[6].1, y[7].1);

                for r in 0..4 {
                    vst2q_f32(
                        tmp_ptr.add(2 * (8 * (col + r))),
                        float32x4x2_t(tr0[r], ti0[r]),
                    );
                    vst2q_f32(
                        tmp_ptr.add(2 * (8 * (col + r) + 4)),
                        float32x4x2_t(tr1[r], ti1[r]),
                    );
                }
            }

            // Pass 2: vertical radix-8 across 8 cols of `tmp` in 2x4-wide passes
            for half in 0..2usize {
                let k_off = 4 * half;
                let mut x = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 8];
                for (n2, slot) in x.iter_mut().enumerate() {
                    let v = vld2q_f32(tmp_ptr.add(2 * (8 * n2 + k_off)));
                    *slot = (v.0, v.1);
                }

                let out = bfly8_f32x4(x, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    vst2q_f32(dst_ptr.add(2 * (8 * k2 + k_off)), float32x4x2_t(or, oi));
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn bfly16_f64x2(
        v: [(float64x2_t, float64x2_t); 16],
        inverse: bool,
    ) -> [(float64x2_t, float64x2_t); 16] {
        unsafe {
            let c8 = vdupq_n_f64(0.923_879_532_511_286_7);
            let s8 = vdupq_n_f64(0.382_683_432_365_089_8);
            let sq = vdupq_n_f64(core::f64::consts::FRAC_1_SQRT_2);

            let c0 = bfly4_f64x2(
                v[0].0, v[0].1, v[4].0, v[4].1, v[8].0, v[8].1, v[12].0, v[12].1, inverse,
            );
            let c1 = bfly4_f64x2(
                v[1].0, v[1].1, v[5].0, v[5].1, v[9].0, v[9].1, v[13].0, v[13].1, inverse,
            );
            let c2 = bfly4_f64x2(
                v[2].0, v[2].1, v[6].0, v[6].1, v[10].0, v[10].1, v[14].0, v[14].1, inverse,
            );
            let c3 = bfly4_f64x2(
                v[3].0, v[3].1, v[7].0, v[7].1, v[11].0, v[11].1, v[15].0, v[15].1, inverse,
            );

            let (w1i, w2i, w3i, w6i, w9i) = if inverse {
                (s8, sq, c8, sq, vnegq_f64(s8))
            } else {
                (
                    vnegq_f64(s8),
                    vnegq_f64(sq),
                    vnegq_f64(c8),
                    vnegq_f64(sq),
                    s8,
                )
            };
            let neg_sq = vnegq_f64(sq);
            let neg_c8 = vnegq_f64(c8);

            let m11 = cmul_dir_f64x2(c1[1].0, c1[1].1, c8, w1i, false);
            let m21 = cmul_dir_f64x2(c2[1].0, c2[1].1, sq, w2i, false);
            let m31 = cmul_dir_f64x2(c3[1].0, c3[1].1, s8, w3i, false);

            let m12 = cmul_dir_f64x2(c1[2].0, c1[2].1, sq, w2i, false);
            let m22 = if inverse {
                (vnegq_f64(c2[2].1), c2[2].0)
            } else {
                (c2[2].1, vnegq_f64(c2[2].0))
            };
            let m32 = cmul_dir_f64x2(c3[2].0, c3[2].1, neg_sq, w6i, false);

            let m13 = cmul_dir_f64x2(c1[3].0, c1[3].1, s8, w3i, false);
            let m23 = cmul_dir_f64x2(c2[3].0, c2[3].1, neg_sq, w6i, false);
            let m33 = cmul_dir_f64x2(c3[3].0, c3[3].1, neg_c8, w9i, false);

            let r0 = bfly4_f64x2(
                c0[0].0, c0[0].1, c1[0].0, c1[0].1, c2[0].0, c2[0].1, c3[0].0, c3[0].1, inverse,
            );
            let r1 = bfly4_f64x2(
                c0[1].0, c0[1].1, m11.0, m11.1, m21.0, m21.1, m31.0, m31.1, inverse,
            );
            let r2 = bfly4_f64x2(
                c0[2].0, c0[2].1, m12.0, m12.1, m22.0, m22.1, m32.0, m32.1, inverse,
            );
            let r3 = bfly4_f64x2(
                c0[3].0, c0[3].1, m13.0, m13.1, m23.0, m23.1, m33.0, m33.1, inverse,
            );

            [
                r0[0], r1[0], r2[0], r3[0], r0[1], r1[1], r2[1], r3[1], r0[2], r1[2], r2[2], r3[2],
                r0[3], r1[3], r2[3], r3[3],
            ]
        }
    }

    #[inline(always)]
    unsafe fn bfly16_f32x4(
        v: [(float32x4_t, float32x4_t); 16],
        inverse: bool,
    ) -> [(float32x4_t, float32x4_t); 16] {
        unsafe {
            let c8 = vdupq_n_f32(0.923_879_5_f32);
            let s8 = vdupq_n_f32(0.382_683_43_f32);
            let sq = vdupq_n_f32(core::f64::consts::FRAC_1_SQRT_2 as f32);

            let c0 = bfly4_f32x4(
                v[0].0, v[0].1, v[4].0, v[4].1, v[8].0, v[8].1, v[12].0, v[12].1, inverse,
            );
            let c1 = bfly4_f32x4(
                v[1].0, v[1].1, v[5].0, v[5].1, v[9].0, v[9].1, v[13].0, v[13].1, inverse,
            );
            let c2 = bfly4_f32x4(
                v[2].0, v[2].1, v[6].0, v[6].1, v[10].0, v[10].1, v[14].0, v[14].1, inverse,
            );
            let c3 = bfly4_f32x4(
                v[3].0, v[3].1, v[7].0, v[7].1, v[11].0, v[11].1, v[15].0, v[15].1, inverse,
            );

            let (w1i, w2i, w3i, w6i, w9i) = if inverse {
                (s8, sq, c8, sq, vnegq_f32(s8))
            } else {
                (
                    vnegq_f32(s8),
                    vnegq_f32(sq),
                    vnegq_f32(c8),
                    vnegq_f32(sq),
                    s8,
                )
            };
            let neg_sq = vnegq_f32(sq);
            let neg_c8 = vnegq_f32(c8);

            let m11 = cmul_dir_f32x4(c1[1].0, c1[1].1, c8, w1i, false);
            let m21 = cmul_dir_f32x4(c2[1].0, c2[1].1, sq, w2i, false);
            let m31 = cmul_dir_f32x4(c3[1].0, c3[1].1, s8, w3i, false);

            let m12 = cmul_dir_f32x4(c1[2].0, c1[2].1, sq, w2i, false);
            let m22 = if inverse {
                (vnegq_f32(c2[2].1), c2[2].0)
            } else {
                (c2[2].1, vnegq_f32(c2[2].0))
            };
            let m32 = cmul_dir_f32x4(c3[2].0, c3[2].1, neg_sq, w6i, false);

            let m13 = cmul_dir_f32x4(c1[3].0, c1[3].1, s8, w3i, false);
            let m23 = cmul_dir_f32x4(c2[3].0, c2[3].1, neg_sq, w6i, false);
            let m33 = cmul_dir_f32x4(c3[3].0, c3[3].1, neg_c8, w9i, false);

            let r0 = bfly4_f32x4(
                c0[0].0, c0[0].1, c1[0].0, c1[0].1, c2[0].0, c2[0].1, c3[0].0, c3[0].1, inverse,
            );
            let r1 = bfly4_f32x4(
                c0[1].0, c0[1].1, m11.0, m11.1, m21.0, m21.1, m31.0, m31.1, inverse,
            );
            let r2 = bfly4_f32x4(
                c0[2].0, c0[2].1, m12.0, m12.1, m22.0, m22.1, m32.0, m32.1, inverse,
            );
            let r3 = bfly4_f32x4(
                c0[3].0, c0[3].1, m13.0, m13.1, m23.0, m23.1, m33.0, m33.1, inverse,
            );

            [
                r0[0], r1[0], r2[0], r3[0], r0[1], r1[1], r2[1], r3[1], r0[2], r1[2], r2[2], r3[2],
                r0[3], r1[3], r2[3], r3[3],
            ]
        }
    }

    #[inline]
    pub(crate) fn try_fft_128<F: Float>(
        buf: &mut [Complex<F>],
        twiddles: &[Complex<F>; 112],
        inverse: bool,
    ) -> bool {
        assert!(buf.len() >= 128);

        if TypeId::of::<F>() == TypeId::of::<f64>() {
            unsafe {
                let s =
                    core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<Complex<f64>>(), 128);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 112]>());
                fft_128_f64(s, tw, inverse);
            }
            return true;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            unsafe {
                let s =
                    core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<Complex<f32>>(), 128);
                let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 112]>());
                fft_128_f32(s, tw, inverse);
            }
            return true;
        }

        false
    }

    fn fft_128_f64(buf: &mut [Complex<f64>], twiddles: &[Complex<f64>; 112], inverse: bool) {
        let mut tmp = [Complex::new(0.0_f64, 0.0); 128];
        let src_ptr = buf.as_ptr().cast::<f64>();
        let tw_ptr = twiddles.as_ptr().cast::<f64>();
        let tmp_ptr = tmp.as_mut_ptr().cast::<f64>();
        let dst_ptr = buf.as_mut_ptr().cast::<f64>();

        // SAFETY: `buf.len() == 128`, `tmp.len() == 128`, `twiddles.len() == 112`.
        unsafe {
            // Pass 1: 8x16 vertical radix-8 in 8x2-wide passes -> twiddle -> write transposed 16x8 into `tmp`
            for c_pair in 0..8usize {
                let col = 2 * c_pair;
                let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 8];

                for (n1, slot) in x.iter_mut().enumerate() {
                    let v = vld2q_f64(src_ptr.add(2 * (16 * n1 + col)));
                    *slot = (v.0, v.1);
                }

                let mut y = bfly8_f64x2(x, inverse);

                for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                    let w = vld2q_f64(tw_ptr.add(2 * ((k1 - 1) * 16 + col)));
                    *slot = cmul_dir_f64x2(slot.0, slot.1, w.0, w.1, inverse);
                }

                for k_pair in 0..4usize {
                    let k0 = 2 * k_pair;
                    let r0 = float64x2x2_t(
                        vtrn1q_f64(y[k0].0, y[k0 + 1].0),
                        vtrn1q_f64(y[k0].1, y[k0 + 1].1),
                    );
                    let r1 = float64x2x2_t(
                        vtrn2q_f64(y[k0].0, y[k0 + 1].0),
                        vtrn2q_f64(y[k0].1, y[k0 + 1].1),
                    );

                    vst2q_f64(tmp_ptr.add(2 * (8 * col + k0)), r0);
                    vst2q_f64(tmp_ptr.add(2 * (8 * (col + 1) + k0)), r1);
                }
            }

            // Pass 2: vertical radix-16 across 8 cols of `tmp` -> directly lands at `buf[8*k2 + k1]`
            for k_pair in 0..4usize {
                let k_off = 2 * k_pair;
                let mut x = [(vdupq_n_f64(0.0), vdupq_n_f64(0.0)); 16];

                for (n2, slot) in x.iter_mut().enumerate() {
                    let v = vld2q_f64(tmp_ptr.add(2 * (8 * n2 + k_off)));
                    *slot = (v.0, v.1);
                }

                let out = bfly16_f64x2(x, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    vst2q_f64(dst_ptr.add(2 * (8 * k2 + k_off)), float64x2x2_t(or, oi));
                }
            }
        }
    }

    fn fft_128_f32(buf: &mut [Complex<f32>], twiddles: &[Complex<f32>; 112], inverse: bool) {
        let mut tmp = [Complex::new(0.0_f32, 0.0); 128];
        let src_ptr = buf.as_ptr().cast::<f32>();
        let tw_ptr = twiddles.as_ptr().cast::<f32>();
        let tmp_ptr = tmp.as_mut_ptr().cast::<f32>();
        let dst_ptr = buf.as_mut_ptr().cast::<f32>();

        // SAFETY: `buf.len() == 128`, `tmp.len() == 128`, `twiddles.len() == 112`.
        unsafe {
            // Pass 1: 8x16 vertical radix-8 in 4x4-wide passes -> twiddle -> 4x4 transposed into `tmp`
            for quarter in 0..4usize {
                let col = 4 * quarter;
                let mut x = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 8];

                for (n1, slot) in x.iter_mut().enumerate() {
                    let v = vld2q_f32(src_ptr.add(2 * (16 * n1 + col)));
                    *slot = (v.0, v.1);
                }

                let mut y = bfly8_f32x4(x, inverse);

                for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                    let w = vld2q_f32(tw_ptr.add(2 * ((k1 - 1) * 16 + col)));
                    *slot = cmul_dir_f32x4(slot.0, slot.1, w.0, w.1, inverse);
                }

                let tr0 = transpose_4x4_f32(y[0].0, y[1].0, y[2].0, y[3].0);
                let ti0 = transpose_4x4_f32(y[0].1, y[1].1, y[2].1, y[3].1);
                let tr1 = transpose_4x4_f32(y[4].0, y[5].0, y[6].0, y[7].0);
                let ti1 = transpose_4x4_f32(y[4].1, y[5].1, y[6].1, y[7].1);

                for r in 0..4 {
                    vst2q_f32(
                        tmp_ptr.add(2 * (8 * (col + r))),
                        float32x4x2_t(tr0[r], ti0[r]),
                    );
                    vst2q_f32(
                        tmp_ptr.add(2 * (8 * (col + r) + 4)),
                        float32x4x2_t(tr1[r], ti1[r]),
                    );
                }
            }

            // Pass 2: vertical radix-16 across 8 cols of `tmp` in 2x4-wide passes
            for half in 0..2usize {
                let k_off = 4 * half;
                let mut x = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 16];

                for (n2, slot) in x.iter_mut().enumerate() {
                    let v = vld2q_f32(tmp_ptr.add(2 * (8 * n2 + k_off)));
                    *slot = (v.0, v.1);
                }

                let out = bfly16_f32x4(x, inverse);

                for (k2, &(or, oi)) in out.iter().enumerate() {
                    vst2q_f32(dst_ptr.add(2 * (8 * k2 + k_off)), float32x4x2_t(or, oi));
                }
            }
        }
    }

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
            let s = unsafe {
                core::slice::from_raw_parts_mut(
                    data.as_mut_ptr().cast::<Complex<f64>>(),
                    rows * cols,
                )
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
                    let tw = unsafe { &*(tw.as_ptr().cast::<[Complex<f64>; 24]>()) };
                    fft_cols_32_f64(s, cols, done, tw, inverse, sc);
                }
                64 => {
                    let Some(tw) = tw64 else {
                        return false;
                    };
                    let tw = unsafe { &*(tw.as_ptr().cast::<[Complex<f64>; 56]>()) };
                    fft_cols_64_f64(s, cols, done, tw, inverse, sc);
                }
                _ => return false,
            }

            done
        } else if TypeId::of::<F>() == TypeId::of::<f32>() {
            let s = unsafe {
                core::slice::from_raw_parts_mut(
                    data.as_mut_ptr().cast::<Complex<f32>>(),
                    rows * cols,
                )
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
                    let tw = unsafe { &*(tw.as_ptr().cast::<[Complex<f32>; 24]>()) };
                    fft_cols_32_f32(s, cols, done, tw, inverse, sc);
                }
                64 => {
                    let Some(tw) = tw64 else {
                        return false;
                    };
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
                    2 => super::fft_2(col),
                    4 => super::fft_4(col, inverse),
                    8 => super::fft_8(col, inverse),
                    16 => super::fft_16(col, inverse),
                    32 => super::fft_32(col, tw32.unwrap(), inverse),
                    64 => super::fft_64(col, tw64.unwrap(), inverse),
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

    fn fft_cols_2_f64(
        data: &mut [Complex<f64>],
        cols: usize,
        simd_cols: usize,
        scale: Option<f64>,
    ) {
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

    fn fft_cols_2_f32(
        data: &mut [Complex<f32>],
        cols: usize,
        simd_cols: usize,
        scale: Option<f32>,
    ) {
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
}

#[cfg(all(test, feature = "simd", target_arch = "aarch64"))]
mod tests {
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
}
