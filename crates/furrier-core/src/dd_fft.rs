//! ~106-bit [`DoubleDouble`] complex FFT for ultra-high-dynamic-range (`> 200 dB` SFDR) spectral
//! analysis and exact reference oracle generation (`no_std + alloc`, `#![forbid(unsafe_code)]`-clean).
//!
//! Uses `broomstick-core`'s compensated `DoubleDouble` arithmetic (~31 decimal digits) with
//! octant-reduced 106-bit twiddle factors, mixed-radix Cooley–Tukey factorization, and ~106-bit
//! Bluestein chirp-Z convolution for arbitrary lengths `N >= 1`.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use broomstick_complex::Complex64;
use broomstick_core::{DoubleDouble, One, Zero};

use crate::{Direction, FftError, Normalization};

/// Exact ~106-bit `π`.
const DD_PI: DoubleDouble = DoubleDouble::new(core::f64::consts::PI, 1.224_646_799_147_353_2e-16);

/// Exact ~106-bit `2π`.
const DD_TAU: DoubleDouble = DoubleDouble::new(core::f64::consts::TAU, 2.449_293_598_294_706_4e-16);

/// Complex number with ~106-bit [`DoubleDouble`] real and imaginary components.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ComplexDd {
    /// Real part (~106-bit precision).
    pub re: DoubleDouble,
    /// Imaginary part (~106-bit precision).
    pub im: DoubleDouble,
}

impl ComplexDd {
    /// Additive identity `0 + 0i`.
    pub const ZERO: Self = Self {
        re: DoubleDouble::ZERO,
        im: DoubleDouble::ZERO,
    };

    /// Multiplicative identity `1 + 0i`.
    pub const ONE: Self = Self {
        re: DoubleDouble::ONE,
        im: DoubleDouble::ZERO,
    };

    /// Construct a `ComplexDd` from `DoubleDouble` real and imaginary parts.
    #[must_use]
    #[inline]
    pub const fn new(re: DoubleDouble, im: DoubleDouble) -> Self {
        Self { re, im }
    }

    /// Construct a `ComplexDd` from exact `f64` real and imaginary parts.
    #[must_use]
    #[inline]
    pub const fn from_f64(re: f64, im: f64) -> Self {
        Self {
            re: DoubleDouble::new(re, 0.0),
            im: DoubleDouble::new(im, 0.0),
        }
    }

    /// Promote a standard `Complex64` without rounding error.
    #[must_use]
    #[inline]
    pub const fn from_complex64(z: Complex64) -> Self {
        Self::from_f64(z.re, z.im)
    }

    /// Round both components to IEEE-754 `Complex64`.
    #[inline]
    pub const fn to_complex64(self) -> Complex64 {
        Complex64::new(self.re.rounded(), self.im.rounded())
    }

    /// Complex conjugate `re - i * im`.
    #[must_use]
    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Squared Euclidean norm `re^2 + im^2` in ~106-bit precision.
    #[inline]
    pub fn norm_sqr(self) -> DoubleDouble {
        DoubleDouble::product_sum(self.re, self.re, self.im, self.im)
    }

    /// Euclidean norm `sqrt(re^2 + im^2)` in ~106-bit precision.
    #[inline]
    pub fn norm(self) -> DoubleDouble {
        self.re.hypot(self.im)
    }

    /// Scale both components by a real `DoubleDouble`.
    #[must_use]
    #[inline]
    pub fn scale(self, s: DoubleDouble) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }
}

impl Add for ComplexDd {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl AddAssign for ComplexDd {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl Sub for ComplexDd {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl SubAssign for ComplexDd {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl Neg for ComplexDd {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl Mul for ComplexDd {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: DoubleDouble::product_sum(self.re, rhs.re, -self.im, rhs.im),
            im: DoubleDouble::product_sum(self.re, rhs.im, self.im, rhs.re),
        }
    }
}

/// Compute `exp(i * σ * 2π * k / n)` to ~106-bit precision using exact octant reduction.
///
/// Exact cardinal points (`0, π/2, π, 3π/2`) return exact `±1, ±i` with zero rounding error.
pub(crate) fn dd_twiddle(k: u128, n: u128, direction: Direction) -> ComplexDd {
    let km = k % n;
    if km == 0 {
        return ComplexDd::ONE;
    }

    // Reduce 8 * km / n into octants 0..8 so the remaining angle lies in [0, π/4].
    let k8 = km * 8;
    let octant = (k8 / n) as u8;
    let rem8 = k8 % n;

    // Exact cardinal points on the unit circle.
    let (c, s) = if rem8 == 0 && octant.is_multiple_of(2) {
        match octant {
            0 => (DoubleDouble::ONE, DoubleDouble::ZERO),
            2 => (DoubleDouble::ZERO, DoubleDouble::ONE),
            4 => (-DoubleDouble::ONE, DoubleDouble::ZERO),
            6 => (DoubleDouble::ZERO, -DoubleDouble::ONE),
            _ => unreachable!(),
        }
    } else {
        // Compute angle in [0, π/4] measured from the nearest even octant boundary.
        let (q, num_over_8n) = match octant {
            0 => (0u8, rem8),
            1 => (1u8, n - rem8),
            2 => (2u8, rem8),
            3 => (3u8, n - rem8),
            4 => (4u8, rem8),
            5 => (5u8, n - rem8),
            6 => (6u8, rem8),
            _ => (7u8, n - rem8),
        };

        let frac = dd_from_u128(num_over_8n) / dd_from_u128(8 * n);
        let theta = DD_TAU * frac;
        let (su, cu) = theta.sin_cos();

        match q {
            0 => (cu, su),
            1 => (su, cu),
            2 => (-su, cu),
            3 => (-cu, su),
            4 => (-cu, -su),
            5 => (-su, -cu),
            6 => (su, -cu),
            _ => (cu, -su),
        }
    };

    match direction {
        Direction::Forward => ComplexDd::new(c, -s),
        Direction::Inverse => ComplexDd::new(c, s),
    }
}

/// Exact conversion of a 128-bit integer (used for `n <= 2^52` numerators/denominators) to `DoubleDouble`.
#[inline]
fn dd_from_u128(v: u128) -> DoubleDouble {
    const TWO_52: f64 = 4_503_599_627_370_496.0;

    if v < (1u128 << 53) {
        return DoubleDouble::from(v as f64);
    }

    let lo = (v & ((1u128 << 52) - 1)) as f64;
    let mid = ((v >> 52) & ((1u128 << 52) - 1)) as f64;
    let hi = (v >> 104) as f64;

    (DoubleDouble::from(hi) * DoubleDouble::from(TWO_52) + DoubleDouble::from(mid))
        * DoubleDouble::from(TWO_52)
        + DoubleDouble::from(lo)
}

/// Compute Bluestein chirp `exp(i * σ * π * (k^2 mod 2N) / N)` to ~106-bit precision.
#[inline]
fn dd_bluestein_chirp(k: usize, n: usize, direction: Direction) -> ComplexDd {
    let n128 = n as u128;
    let sq_mod = ((k as u128) * (k as u128)) % (2 * n128);
    // π * sq_mod / N == 2π * sq_mod / (2N)
    dd_twiddle(sq_mod, 2 * n128, direction)
}

/// Iterative in-place radix-2 Cooley–Tukey FFT in ~106-bit `DoubleDouble` precision (`N` power of 2).
fn dd_fft_pow2(buf: &mut [ComplexDd], direction: Direction) {
    let n = buf.len();
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let mut half = 1usize;
    while half < n {
        let step = half << 1;

        // Precompute stage twiddles for this butterfly span.
        let tw: Vec<ComplexDd> = (0..half)
            .map(|k| dd_twiddle(k as u128, step as u128, direction))
            .collect();

        for chunk in buf.chunks_exact_mut(step) {
            for (k, &w) in tw.iter().enumerate() {
                let u = chunk[k];
                let v = chunk[k + half] * w;
                chunk[k] = u + v;
                chunk[k + half] = u - v;
            }
        }

        half = step;
    }
}

/// Direct $O(N^2)$ ~106-bit DFT for small prime lengths (`N <= 16`).
fn dd_dft_direct(buf: &mut [ComplexDd], direction: Direction) {
    let n = buf.len();
    let src = buf.to_vec();
    let n128 = n as u128;

    for (k, dst) in buf.iter_mut().enumerate() {
        let mut acc = ComplexDd::ZERO;
        let k128 = k as u128;

        for (j, &x) in src.iter().enumerate() {
            acc += x * dd_twiddle(k128 * (j as u128), n128, direction);
        }

        *dst = acc;
    }
}

/// Bluestein ~106-bit FFT for arbitrary prime lengths `N > 16` via power-of-two convolution.
fn dd_fft_bluestein(buf: &mut [ComplexDd], direction: Direction) {
    let n = buf.len();
    let m = (2 * n - 1).next_power_of_two();

    let mut chirp = Vec::with_capacity(n);
    for k in 0..n {
        chirp.push(dd_bluestein_chirp(k, n, direction));
    }

    let mut a = vec![ComplexDd::ZERO; m];
    for k in 0..n {
        a[k] = buf[k] * chirp[k];
    }

    let mut b = vec![ComplexDd::ZERO; m];
    b[0] = ComplexDd::ONE;
    for k in 1..n {
        let c_conj = chirp[k].conj();
        b[k] = c_conj;
        b[m - k] = c_conj;
    }

    dd_fft_pow2(&mut a, Direction::Forward);
    dd_fft_pow2(&mut b, Direction::Forward);

    for (ai, &bi) in a.iter_mut().zip(b.iter()) {
        *ai = *ai * bi;
    }

    dd_fft_pow2(&mut a, Direction::Inverse);

    let inv_m = DoubleDouble::ONE / DoubleDouble::from(m as f64);
    for k in 0..n {
        buf[k] = (a[k] * chirp[k]).scale(inv_m);
    }
}

/// Find the smallest divisor `> 1` of `n` (returns `n` if prime).
fn smallest_factor(n: usize) -> usize {
    for p in [2usize, 3, 5, 7, 11, 13] {
        if n.is_multiple_of(p) {
            return p;
        }
    }

    let mut d = 17usize;
    while d * d <= n {
        if n.is_multiple_of(d) {
            return d;
        }
        d += 2;
    }

    n
}

/// General arbitrary-length ~106-bit Cooley–Tukey / Bluestein FFT in place.
fn dd_fft_recursive(buf: &mut [ComplexDd], direction: Direction) {
    let n = buf.len();
    if n <= 1 {
        return;
    }

    if n.is_power_of_two() {
        dd_fft_pow2(buf, direction);
        return;
    }

    let r = smallest_factor(n);
    if r == n {
        if n <= 16 {
            dd_dft_direct(buf, direction);
        } else {
            dd_fft_bluestein(buf, direction);
        }
        return;
    }

    // Cooley–Tukey split `n = r * m`:
    //   1. `r` sub-FFTs of length `m` over strided slices `buf[q + r * j]`
    //   2. Multiply by inter-factor twiddles `W_n^{q * k}`
    //   3. Combine `r` outputs per frequency `k` with a radix-`r` DFT.
    let m = n / r;
    let mut sub = vec![ComplexDd::ZERO; m];
    let mut cols = vec![ComplexDd::ZERO; n];

    for q in 0..r {
        for j in 0..m {
            sub[j] = buf[j * r + q];
        }

        dd_fft_recursive(&mut sub, direction);

        for k in 0..m {
            let tw = dd_twiddle((q as u128) * (k as u128), n as u128, direction);
            cols[q * m + k] = sub[k] * tw;
        }
    }

    let mut col_tmp = vec![ComplexDd::ZERO; r];
    for k in 0..m {
        for q in 0..r {
            col_tmp[q] = cols[q * m + k];
        }

        dd_fft_recursive(&mut col_tmp, direction);

        for p in 0..r {
            buf[p * m + k] = col_tmp[p];
        }
    }
}

/// Reusable ~106-bit [`DoubleDouble`] 1D complex FFT plan for any length `N >= 1`.
///
/// Delivers `< 1e-30` relative $L_2$ accuracy and `> 220 dB` dynamic range (SFDR), suitable for
/// certifying 200 dB RF/ADC distortion spectra and generating exact reference FFT oracles.
///
/// ```rust
/// use furrier_core::{ComplexDd, DoubleDoubleFftPlan};
///
/// let plan = DoubleDoubleFftPlan::new(16).unwrap();
/// let mut data = vec![ComplexDd::from_f64(1.0, 0.0); 16];
/// plan.forward_in_place(&mut data).unwrap();
/// assert!((data[0].re.rounded() - 16.0).abs() < 1e-15);
/// ```
#[derive(Clone, Debug)]
pub struct DoubleDoubleFftPlan {
    len: usize,
    inv_len: DoubleDouble,
}

impl DoubleDoubleFftPlan {
    /// Construct a ~106-bit `DoubleDouble` FFT plan for transform length `len >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `len == 0`.
    pub fn new(len: usize) -> Result<Self, FftError> {
        if len == 0 {
            return Err(FftError::ZeroLength);
        }

        let inv_len = DoubleDouble::ONE / dd_from_u128(len as u128);

        Ok(Self { len, inv_len })
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Exact ~106-bit `π` constant used internally.
    #[inline]
    pub const fn pi() -> DoubleDouble {
        DD_PI
    }

    /// Execute an in-place ~106-bit complex FFT with explicit direction and normalization.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn process_in_place(
        &self,
        data: &mut [ComplexDd],
        direction: Direction,
        normalization: Normalization,
    ) -> Result<(), FftError> {
        if data.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: data.len(),
            });
        }

        dd_fft_recursive(data, direction);

        if direction == Direction::Inverse && normalization == Normalization::Normalized {
            for z in data.iter_mut() {
                *z = z.scale(self.inv_len);
            }
        }

        Ok(())
    }

    /// Execute an in-place forward ~106-bit complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn forward_in_place(&self, data: &mut [ComplexDd]) -> Result<(), FftError> {
        self.process_in_place(data, Direction::Forward, Normalization::Unnormalized)
    }

    /// Execute an in-place unnormalized inverse ~106-bit complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn inverse_in_place(&self, data: &mut [ComplexDd]) -> Result<(), FftError> {
        self.process_in_place(data, Direction::Inverse, Normalization::Unnormalized)
    }

    /// Execute an in-place `1 / N`-normalized inverse ~106-bit complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn inverse_normalized_in_place(&self, data: &mut [ComplexDd]) -> Result<(), FftError> {
        self.process_in_place(data, Direction::Inverse, Normalization::Normalized)
    }

    /// Allocating forward ~106-bit complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward(&self, input: &[ComplexDd]) -> Result<Vec<ComplexDd>, FftError> {
        let mut out = input.to_vec();
        self.forward_in_place(&mut out)?;
        Ok(out)
    }

    /// Allocating unnormalized inverse ~106-bit complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn inverse(&self, input: &[ComplexDd]) -> Result<Vec<ComplexDd>, FftError> {
        let mut out = input.to_vec();
        self.inverse_in_place(&mut out)?;
        Ok(out)
    }

    /// Allocating `1 / N`-normalized inverse ~106-bit complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn inverse_normalized(&self, input: &[ComplexDd]) -> Result<Vec<ComplexDd>, FftError> {
        let mut out = input.to_vec();
        self.inverse_normalized_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience forward ~106-bit FFT of an IEEE-754 `Complex64` slice (promoted losslessly).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward_complex64(&self, input: &[Complex64]) -> Result<Vec<ComplexDd>, FftError> {
        let mut buf: Vec<ComplexDd> = input
            .iter()
            .map(|&z| ComplexDd::from_complex64(z))
            .collect();
        self.forward_in_place(&mut buf)?;
        Ok(buf)
    }

    /// Convenience forward ~106-bit FFT of a real `f64` slice (promoted losslessly).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward_real_f64(&self, input: &[f64]) -> Result<Vec<ComplexDd>, FftError> {
        let mut buf: Vec<ComplexDd> = input.iter().map(|&x| ComplexDd::from_f64(x, 0.0)).collect();
        self.forward_in_place(&mut buf)?;
        Ok(buf)
    }
}
