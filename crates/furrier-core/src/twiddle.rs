//! Exact trigonometric twiddle factor helpers built on `Float::sin_cos_pi`.

use broomstick_complex::Complex;
use broomstick_core::Float;

/// Compute `exp(sign * i * 2 * pi * k / m)` with exact quarter-turn symmetries.
///
/// Pass `inverse = false` for `-2*pi*k/m` and `inverse = true` for `+2*pi*k/m`.
#[inline]
pub(crate) fn twiddle<F: Float>(k: usize, m: usize, inverse: bool) -> Complex<F> {
    let k_mod = k % m;
    let angle_pi = (2.0 * (k_mod as f64)) / (m as f64);
    let (s, c) = angle_pi.sin_cos_pi();
    let im = if inverse { s } else { -s };

    Complex::new(F::from_f64(c), F::from_f64(im))
}

/// Compute the Bluestein chirp factor `exp(-i * pi * (n^2 mod 2N) / N)` with
/// exact integer modular reduction before converting to floating point.
#[inline]
pub(crate) fn bluestein_chirp<F: Float>(n: usize, len: usize) -> Complex<F> {
    let two_n = 2u128 * (len as u128);
    let sq_mod = ((n as u128) * (n as u128)) % two_n;
    let angle_pi = (sq_mod as f64) / (len as f64);
    let (s, c) = angle_pi.sin_cos_pi();

    Complex::new(F::from_f64(c), F::from_f64(-s))
}

/// Compute `exp(-i * pi * k / m)` for real-to-complex half-size packing (`N = 2*m`).
#[inline]
pub(crate) fn half_twiddle<F: Float>(k: usize, m: usize, inverse: bool) -> Complex<F> {
    let angle_pi = (k as f64) / (m as f64);
    let (s, c) = angle_pi.sin_cos_pi();
    let im = if inverse { s } else { -s };

    Complex::new(F::from_f64(c), F::from_f64(im))
}
