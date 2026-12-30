//! Zero-scratch unrolled small-N FFT codelets (`N = 2, 3, 4, 5, 7, 8, 16, 32, 64, 128`).
//!
//! All codelets operate strictly in-place with `StackReq::EMPTY`, avoiding `MemStack`
//! zero-initialization and dynamic stage-dispatch overhead on small 1D transforms and
//! small-to-medium 2D grids.

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::portable::{cmul, cmul_conj, cmul_dir, radix7_butterfly};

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

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if super::avx512_aos::try_fft_16(buf, inverse) {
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

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if super::avx512_aos::try_fft_32(buf, twiddles, inverse) {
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

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if super::avx512_aos::try_fft_64(buf, twiddles, inverse) {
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

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if super::avx512_aos::try_fft_128(buf, twiddles, inverse) {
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

/// Portable fused unpack from half-length complex FFT output `z[0..half]` into `output[0..=half]`.
#[inline]
fn rfft_unpack_from_slice<F: Float>(
    z: &[Complex<F>],
    output: &mut [Complex<F>],
    twiddles_fwd: &[Complex<F>],
) {
    let half = z.len();
    debug_assert_eq!(output.len(), half + 1);
    debug_assert!(twiddles_fwd.len() >= half);

    let z0 = z[0];
    output[0] = Complex::new(z0.re + z0.im, F::ZERO);
    output[half] = Complex::new(z0.re - z0.im, F::ZERO);

    let half_f = F::from_f64(0.5);
    let pairs = (half - 1) / 2;

    for k in 1..=pairs {
        let mk = half - k;
        let a = z[k];
        let b = z[mk];

        let even = Complex::new((a.re + b.re) * half_f, (a.im - b.im) * half_f);
        let odd = Complex::new((a.im + b.im) * half_f, (b.re - a.re) * half_f);
        let tw_odd = cmul(odd, twiddles_fwd[k]);

        output[k] = Complex::new(even.re + tw_odd.re, even.im + tw_odd.im);
        output[mk] = Complex::new(even.re - tw_odd.re, tw_odd.im - even.im);
    }

    if half.is_multiple_of(2) {
        let mid = half / 2;
        let a = z[mid];
        output[mid] = Complex::new(a.re, -a.im);
    }
}

/// Portable fused pack from Hermitian `spectrum[0..=half]` into stack buffer `z[0..half]`.
#[inline]
fn rfft_pack_into_slice<F: Float>(
    spectrum: &[Complex<F>],
    twiddles_fwd: &[Complex<F>],
    z: &mut [Complex<F>],
    scale: Option<F>,
) {
    let half = z.len();
    debug_assert_eq!(spectrum.len(), half + 1);
    debug_assert!(twiddles_fwd.len() >= half);

    let dc = spectrum[0].re;
    let nyq = spectrum[half].re;
    let pairs = (half - 1) / 2;

    if let Some(s) = scale {
        z[0] = Complex::new((dc + nyq) * s, (dc - nyq) * s);

        for k in 1..=pairs {
            let mk = half - k;
            let a = spectrum[k];
            let b = spectrum[mk];

            let sum = Complex::new(a.re + b.re, a.im - b.im);
            let diff = Complex::new(a.re - b.re, a.im + b.im);
            let rot = cmul_conj(diff, twiddles_fwd[k]);

            z[k] = Complex::new((sum.re - rot.im) * s, (sum.im + rot.re) * s);
            z[mk] = Complex::new((sum.re + rot.im) * s, (rot.re - sum.im) * s);
        }

        if half.is_multiple_of(2) {
            let mid = half / 2;
            let a = spectrum[mid];
            z[mid] = Complex::new((a.re + a.re) * s, -(a.im + a.im) * s);
        }
    } else {
        z[0] = Complex::new(dc + nyq, dc - nyq);

        for k in 1..=pairs {
            let mk = half - k;
            let a = spectrum[k];
            let b = spectrum[mk];

            let sum = Complex::new(a.re + b.re, a.im - b.im);
            let diff = Complex::new(a.re - b.re, a.im + b.im);
            let rot = cmul_conj(diff, twiddles_fwd[k]);

            z[k] = Complex::new(sum.re - rot.im, sum.im + rot.re);
            z[mk] = Complex::new(sum.re + rot.im, rot.re - sum.im);
        }

        if half.is_multiple_of(2) {
            let mid = half / 2;
            let a = spectrum[mid];
            z[mid] = Complex::new(a.re + a.re, -(a.im + a.im));
        }
    }
}

/// Fused out-of-place 16-point real-to-complex FFT (`input[0..16]` -> `output[0..9]`).
#[inline]
pub(crate) fn rfft_forward_16<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    twiddles_fwd: &[Complex<F>],
) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_codelets::try_rfft_forward_16(input, output, twiddles_fwd) {
            return;
        }
    }

    rfft_forward_16_portable(input, output, twiddles_fwd);
}

fn rfft_forward_16_portable<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    twiddles_fwd: &[Complex<F>],
) {
    let z = bfly8(
        Complex::new(input[0], input[1]),
        Complex::new(input[2], input[3]),
        Complex::new(input[4], input[5]),
        Complex::new(input[6], input[7]),
        Complex::new(input[8], input[9]),
        Complex::new(input[10], input[11]),
        Complex::new(input[12], input[13]),
        Complex::new(input[14], input[15]),
        false,
    );

    rfft_unpack_from_slice(&z, output, twiddles_fwd);
}

/// Fused out-of-place 16-point complex-to-real IFFT (`spectrum[0..9]` -> `output[0..16]`).
#[inline]
pub(crate) fn irfft_inverse_16<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_codelets::try_irfft_inverse_16(spectrum, output, twiddles_fwd, scale) {
            return;
        }
    }

    irfft_inverse_16_portable(spectrum, output, twiddles_fwd, scale);
}

fn irfft_inverse_16_portable<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) {
    let mut z = [Complex::new(F::ZERO, F::ZERO); 8];
    rfft_pack_into_slice(spectrum, twiddles_fwd, &mut z, scale);

    let y = bfly8(z[0], z[1], z[2], z[3], z[4], z[5], z[6], z[7], true);

    for (i, val) in y.iter().enumerate() {
        output[2 * i] = val.re;
        output[2 * i + 1] = val.im;
    }
}

/// Fused out-of-place 32-point real-to-complex FFT (`input[0..32]` -> `output[0..17]`).
#[inline]
pub(crate) fn rfft_forward_32<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    twiddles_fwd: &[Complex<F>],
) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_codelets::try_rfft_forward_32(input, output, twiddles_fwd) {
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if super::avx512_aos::try_rfft_forward_32(input, output, twiddles_fwd) {
            return;
        }
    }

    rfft_forward_32_portable(input, output, twiddles_fwd);
}

fn rfft_forward_32_portable<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    twiddles_fwd: &[Complex<F>],
) {
    let mut z = [Complex::new(F::ZERO, F::ZERO); 16];

    for (i, slot) in z.iter_mut().enumerate() {
        *slot = Complex::new(input[2 * i], input[2 * i + 1]);
    }

    fft_16_portable(&mut z, false);
    rfft_unpack_from_slice(&z, output, twiddles_fwd);
}

/// Fused out-of-place 32-point complex-to-real IFFT (`spectrum[0..17]` -> `output[0..32]`).
#[inline]
pub(crate) fn irfft_inverse_32<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_codelets::try_irfft_inverse_32(spectrum, output, twiddles_fwd, scale) {
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if super::avx512_aos::try_irfft_inverse_32(spectrum, output, twiddles_fwd, scale) {
            return;
        }
    }

    irfft_inverse_32_portable(spectrum, output, twiddles_fwd, scale);
}

fn irfft_inverse_32_portable<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) {
    let mut z = [Complex::new(F::ZERO, F::ZERO); 16];
    rfft_pack_into_slice(spectrum, twiddles_fwd, &mut z, scale);

    fft_16_portable(&mut z, true);

    for (i, val) in z.iter().enumerate() {
        output[2 * i] = val.re;
        output[2 * i + 1] = val.im;
    }
}

/// Fused out-of-place 64-point real-to-complex FFT (`input[0..64]` -> `output[0..33]`).
#[inline]
pub(crate) fn rfft_forward_64<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    tw32: &[Complex<F>; 24],
    twiddles_fwd: &[Complex<F>],
) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_codelets::try_rfft_forward_64(input, output, tw32, twiddles_fwd) {
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if super::avx512_aos::try_rfft_forward_64(input, output, tw32, twiddles_fwd) {
            return;
        }
    }

    rfft_forward_64_portable(input, output, tw32, twiddles_fwd);
}

fn rfft_forward_64_portable<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    tw32: &[Complex<F>; 24],
    twiddles_fwd: &[Complex<F>],
) {
    let mut rows = [[Complex::new(F::ZERO, F::ZERO); 8]; 4];

    for n2 in 0..8 {
        let v0 = Complex::new(input[2 * n2], input[2 * n2 + 1]);
        let v1 = Complex::new(input[2 * (8 + n2)], input[2 * (8 + n2) + 1]);
        let v2 = Complex::new(input[2 * (16 + n2)], input[2 * (16 + n2) + 1]);
        let v3 = Complex::new(input[2 * (24 + n2)], input[2 * (24 + n2) + 1]);
        let [y0, y1, y2, y3] = bfly4(v0, v1, v2, v3, false);

        rows[0][n2] = y0;
        rows[1][n2] = if n2 == 0 { y1 } else { cmul(y1, tw32[n2]) };
        rows[2][n2] = if n2 == 0 { y2 } else { cmul(y2, tw32[8 + n2]) };
        rows[3][n2] = if n2 == 0 { y3 } else { cmul(y3, tw32[16 + n2]) };
    }

    let mut z = [Complex::new(F::ZERO, F::ZERO); 32];
    for (k1, row) in rows.iter_mut().enumerate() {
        fft_8(row, false);
        for (k2, &val) in row.iter().enumerate() {
            z[k1 + 4 * k2] = val;
        }
    }

    rfft_unpack_from_slice(&z, output, twiddles_fwd);
}

/// Fused out-of-place 64-point complex-to-real IFFT (`spectrum[0..33]` -> `output[0..64]`).
#[inline]
pub(crate) fn irfft_inverse_64<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    tw32: &[Complex<F>; 24],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_codelets::try_irfft_inverse_64(spectrum, output, tw32, twiddles_fwd, scale) {
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if super::avx512_aos::try_irfft_inverse_64(spectrum, output, tw32, twiddles_fwd, scale) {
            return;
        }
    }

    irfft_inverse_64_portable(spectrum, output, tw32, twiddles_fwd, scale);
}

fn irfft_inverse_64_portable<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    tw32: &[Complex<F>; 24],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) {
    let mut z = [Complex::new(F::ZERO, F::ZERO); 32];
    rfft_pack_into_slice(spectrum, twiddles_fwd, &mut z, scale);

    fft_32_portable(&mut z, tw32, true);

    for (i, val) in z.iter().enumerate() {
        output[2 * i] = val.re;
        output[2 * i + 1] = val.im;
    }
}

/// Fused out-of-place 128-point real-to-complex FFT (`input[0..128]` -> `output[0..65]`).
#[inline]
pub(crate) fn rfft_forward_128<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    tw64: &[Complex<F>; 56],
    twiddles_fwd: &[Complex<F>],
) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_codelets::try_rfft_forward_128(input, output, tw64, twiddles_fwd) {
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if super::avx512_aos::try_rfft_forward_128(input, output, tw64, twiddles_fwd) {
            return;
        }
    }

    rfft_forward_128_portable(input, output, tw64, twiddles_fwd);
}

fn rfft_forward_128_portable<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    tw64: &[Complex<F>; 56],
    twiddles_fwd: &[Complex<F>],
) {
    let mut rows = [[Complex::new(F::ZERO, F::ZERO); 8]; 8];

    for n2 in 0..8 {
        let y = bfly8(
            Complex::new(input[2 * n2], input[2 * n2 + 1]),
            Complex::new(input[2 * (8 + n2)], input[2 * (8 + n2) + 1]),
            Complex::new(input[2 * (16 + n2)], input[2 * (16 + n2) + 1]),
            Complex::new(input[2 * (24 + n2)], input[2 * (24 + n2) + 1]),
            Complex::new(input[2 * (32 + n2)], input[2 * (32 + n2) + 1]),
            Complex::new(input[2 * (40 + n2)], input[2 * (40 + n2) + 1]),
            Complex::new(input[2 * (48 + n2)], input[2 * (48 + n2) + 1]),
            Complex::new(input[2 * (56 + n2)], input[2 * (56 + n2) + 1]),
            false,
        );

        rows[0][n2] = y[0];
        for k1 in 1..8 {
            rows[k1][n2] = if n2 == 0 {
                y[k1]
            } else {
                cmul(y[k1], tw64[(k1 - 1) * 8 + n2])
            };
        }
    }

    let mut z = [Complex::new(F::ZERO, F::ZERO); 64];
    for (k1, row) in rows.iter_mut().enumerate() {
        fft_8(row, false);
        for (k2, &val) in row.iter().enumerate() {
            z[k1 + 8 * k2] = val;
        }
    }

    rfft_unpack_from_slice(&z, output, twiddles_fwd);
}

/// Fused out-of-place 128-point complex-to-real IFFT (`spectrum[0..65]` -> `output[0..128]`).
#[inline]
pub(crate) fn irfft_inverse_128<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    tw64: &[Complex<F>; 56],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_codelets::try_irfft_inverse_128(spectrum, output, tw64, twiddles_fwd, scale) {
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if super::avx512_aos::try_irfft_inverse_128(spectrum, output, tw64, twiddles_fwd, scale) {
            return;
        }
    }

    irfft_inverse_128_portable(spectrum, output, tw64, twiddles_fwd, scale);
}

fn irfft_inverse_128_portable<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    tw64: &[Complex<F>; 56],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) {
    let mut z = [Complex::new(F::ZERO, F::ZERO); 64];
    rfft_pack_into_slice(spectrum, twiddles_fwd, &mut z, scale);

    fft_64_portable(&mut z, tw64, true);

    for (i, val) in z.iter().enumerate() {
        output[2 * i] = val.re;
        output[2 * i + 1] = val.im;
    }
}

/// Fused out-of-place 256-point real-to-complex FFT (`input[0..256]` -> `output[0..129]`).
#[inline]
pub(crate) fn rfft_forward_256<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    tw128: &[Complex<F>; 112],
    twiddles_fwd: &[Complex<F>],
) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_codelets::try_rfft_forward_256(input, output, tw128, twiddles_fwd) {
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if super::avx512_aos::try_rfft_forward_256(input, output, tw128, twiddles_fwd) {
            return;
        }
    }

    rfft_forward_256_portable(input, output, tw128, twiddles_fwd);
}

fn rfft_forward_256_portable<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    tw128: &[Complex<F>; 112],
    twiddles_fwd: &[Complex<F>],
) {
    let mut rows = [[Complex::new(F::ZERO, F::ZERO); 16]; 8];

    for n2 in 0..16 {
        let y = bfly8(
            Complex::new(input[2 * n2], input[2 * n2 + 1]),
            Complex::new(input[2 * (16 + n2)], input[2 * (16 + n2) + 1]),
            Complex::new(input[2 * (32 + n2)], input[2 * (32 + n2) + 1]),
            Complex::new(input[2 * (48 + n2)], input[2 * (48 + n2) + 1]),
            Complex::new(input[2 * (64 + n2)], input[2 * (64 + n2) + 1]),
            Complex::new(input[2 * (80 + n2)], input[2 * (80 + n2) + 1]),
            Complex::new(input[2 * (96 + n2)], input[2 * (96 + n2) + 1]),
            Complex::new(input[2 * (112 + n2)], input[2 * (112 + n2) + 1]),
            false,
        );

        rows[0][n2] = y[0];
        for k1 in 1..8 {
            rows[k1][n2] = if n2 == 0 {
                y[k1]
            } else {
                cmul(y[k1], tw128[(k1 - 1) * 16 + n2])
            };
        }
    }

    let mut z = [Complex::new(F::ZERO, F::ZERO); 128];
    for (k1, row) in rows.iter_mut().enumerate() {
        fft_16_portable(row, false);
        for (k2, &val) in row.iter().enumerate() {
            z[k1 + 8 * k2] = val;
        }
    }

    rfft_unpack_from_slice(&z, output, twiddles_fwd);
}

/// Fused out-of-place 256-point complex-to-real IFFT (`spectrum[0..129]` -> `output[0..256]`).
#[inline]
pub(crate) fn irfft_inverse_256<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    tw128: &[Complex<F>; 112],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if neon_codelets::try_irfft_inverse_256(spectrum, output, tw128, twiddles_fwd, scale) {
            return;
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if super::avx512_aos::try_irfft_inverse_256(spectrum, output, tw128, twiddles_fwd, scale) {
            return;
        }
    }

    irfft_inverse_256_portable(spectrum, output, tw128, twiddles_fwd, scale);
}

fn irfft_inverse_256_portable<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    tw128: &[Complex<F>; 112],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) {
    let mut z = [Complex::new(F::ZERO, F::ZERO); 128];
    rfft_pack_into_slice(spectrum, twiddles_fwd, &mut z, scale);

    fft_128_portable(&mut z, tw128, true);

    for (i, val) in z.iter().enumerate() {
        output[2 * i] = val.re;
        output[2 * i + 1] = val.im;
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

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        super::avx512_aos::supports_direct_cols::<F>(rows, cols)
    }

    #[cfg(not(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64"))))]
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

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        super::avx512_aos::try_fft_cols_direct(data, rows, cols, tw32, tw64, inverse, scale)
    }

    #[cfg(not(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64"))))]
    {
        let _ = (data, rows, cols, tw32, tw64, inverse, scale);
        false
    }
}

pub(crate) mod ext_tables;

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub(crate) mod neon_codelets;

#[cfg(all(test, feature = "simd", target_arch = "aarch64"))]
mod tests;
