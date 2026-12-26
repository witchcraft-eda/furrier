//! ~106-bit [`DoubleDouble`] complex FFT for ultra-high-dynamic-range (`> 200 dB` SFDR) spectral
//! analysis and exact reference oracle generation (`no_std + alloc`, `#![forbid(unsafe_code)]`-clean).
//!
//! Uses `broomstick-core`'s compensated `DoubleDouble` arithmetic (~31 decimal digits) with
//! octant-reduced 106-bit twiddle factors, mixed-radix Cooley–Tukey factorization, and ~106-bit
//! Bluestein chirp-Z convolution for arbitrary lengths `N >= 1`.

use alloc::boxed::Box;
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

/// Precomputed ~106-bit FFT kernel tree cached inside [`DoubleDoubleFftPlan`] so repeated
/// transforms avoid recomputing ~106-bit trigonometric twiddles and Bluestein kernel FFTs.
#[derive(Clone, Debug)]
enum DdKernel {
    Trivial,
    Pow2 {
        /// Forward stage twiddles flattened by stage: stage `s` (`half = 1 << s`) has `half`
        /// entries; inverse takes `.conj()` on the fly.
        stages: Vec<Vec<ComplexDd>>,
    },
    Direct {
        /// Row-major `n x n` forward DFT matrix `W_n^{k * j}`; inverse takes `.conj()`.
        table: Vec<ComplexDd>,
    },
    Bluestein {
        m: usize,
        chirp_fwd: Vec<ComplexDd>,
        b_hat_fwd: Vec<ComplexDd>,
        b_hat_inv: Vec<ComplexDd>,
        inv_m: DoubleDouble,
        pow2: Box<DdKernel>,
    },
    Composite {
        r: usize,
        m: usize,
        /// Inter-factor forward twiddles `W_n^{q * k}` indexed as `q * m + k`; inverse takes `.conj()`.
        twiddles_fwd: Vec<ComplexDd>,
        sub_m: Box<DdKernel>,
        sub_r: Box<DdKernel>,
    },
}

impl DdKernel {
    fn build(n: usize) -> Self {
        if n <= 1 {
            return Self::Trivial;
        }

        if n.is_power_of_two() {
            let mut stages = Vec::new();
            let mut half = 1usize;

            while half < n {
                let step = half << 1;
                let tw: Vec<ComplexDd> = (0..half)
                    .map(|k| dd_twiddle(k as u128, step as u128, Direction::Forward))
                    .collect();
                stages.push(tw);
                half = step;
            }

            return Self::Pow2 { stages };
        }

        let r = smallest_factor(n);
        if r == n {
            if n <= 16 {
                let n128 = n as u128;
                let mut table = Vec::with_capacity(n * n);
                for k in 0..n {
                    let k128 = k as u128;
                    for j in 0..n {
                        table.push(dd_twiddle(k128 * (j as u128), n128, Direction::Forward));
                    }
                }
                return Self::Direct { table };
            }

            let m = (2 * n - 1).next_power_of_two();
            let pow2 = Self::build(m);

            let chirp_fwd: Vec<ComplexDd> = (0..n)
                .map(|k| dd_bluestein_chirp(k, n, Direction::Forward))
                .collect();

            let mut b_hat_fwd = vec![ComplexDd::ZERO; m];
            b_hat_fwd[0] = ComplexDd::ONE;
            for k in 1..n {
                let c_conj = chirp_fwd[k].conj();
                b_hat_fwd[k] = c_conj;
                b_hat_fwd[m - k] = c_conj;
            }
            pow2.execute(&mut b_hat_fwd, Direction::Forward);

            let mut b_hat_inv = vec![ComplexDd::ZERO; m];
            b_hat_inv[0] = ComplexDd::ONE;
            for k in 1..n {
                let c_fwd = chirp_fwd[k];
                b_hat_inv[k] = c_fwd;
                b_hat_inv[m - k] = c_fwd;
            }
            pow2.execute(&mut b_hat_inv, Direction::Forward);

            let inv_m = DoubleDouble::ONE / dd_from_u128(m as u128);

            return Self::Bluestein {
                m,
                chirp_fwd,
                b_hat_fwd,
                b_hat_inv,
                inv_m,
                pow2: Box::new(pow2),
            };
        }

        let m = n / r;
        let n128 = n as u128;
        let mut twiddles_fwd = Vec::with_capacity(n);
        for q in 0..r {
            let q128 = q as u128;
            for k in 0..m {
                twiddles_fwd.push(dd_twiddle(q128 * (k as u128), n128, Direction::Forward));
            }
        }

        Self::Composite {
            r,
            m,
            twiddles_fwd,
            sub_m: Box::new(Self::build(m)),
            sub_r: Box::new(Self::build(r)),
        }
    }

    fn execute(&self, buf: &mut [ComplexDd], direction: Direction) {
        let is_inv = direction == Direction::Inverse;

        match self {
            Self::Trivial => {}
            Self::Pow2 { stages } => {
                let n = buf.len();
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

                for tw in stages {
                    let half = tw.len();
                    let step = half << 1;

                    for chunk in buf.chunks_exact_mut(step) {
                        for (k, &w_fwd) in tw.iter().enumerate() {
                            let w = if is_inv { w_fwd.conj() } else { w_fwd };
                            let u = chunk[k];
                            let v = chunk[k + half] * w;
                            chunk[k] = u + v;
                            chunk[k + half] = u - v;
                        }
                    }
                }
            }
            Self::Direct { table } => {
                let n = buf.len();
                let src = buf.to_vec();

                for (k, dst) in buf.iter_mut().enumerate() {
                    let row = &table[k * n..(k + 1) * n];
                    let mut acc = ComplexDd::ZERO;

                    for (&x, &w_fwd) in src.iter().zip(row.iter()) {
                        let w = if is_inv { w_fwd.conj() } else { w_fwd };
                        acc += x * w;
                    }

                    *dst = acc;
                }
            }
            Self::Bluestein {
                m,
                chirp_fwd,
                b_hat_fwd,
                b_hat_inv,
                inv_m,
                pow2,
            } => {
                let n = buf.len();
                let b_hat = if is_inv { b_hat_inv } else { b_hat_fwd };
                let mut a = vec![ComplexDd::ZERO; *m];

                for k in 0..n {
                    let c = if is_inv {
                        chirp_fwd[k].conj()
                    } else {
                        chirp_fwd[k]
                    };
                    a[k] = buf[k] * c;
                }

                pow2.execute(&mut a, Direction::Forward);

                for (ai, &bi) in a.iter_mut().zip(b_hat.iter()) {
                    *ai = *ai * bi;
                }

                pow2.execute(&mut a, Direction::Inverse);

                for k in 0..n {
                    let c = if is_inv {
                        chirp_fwd[k].conj()
                    } else {
                        chirp_fwd[k]
                    };
                    buf[k] = (a[k] * c).scale(*inv_m);
                }
            }
            Self::Composite {
                r,
                m,
                twiddles_fwd,
                sub_m,
                sub_r,
            } => {
                let r = *r;
                let m = *m;
                let n = r * m;
                let mut sub = vec![ComplexDd::ZERO; m];
                let mut cols = vec![ComplexDd::ZERO; n];

                for q in 0..r {
                    for j in 0..m {
                        sub[j] = buf[j * r + q];
                    }

                    sub_m.execute(&mut sub, direction);

                    let tw_row = &twiddles_fwd[q * m..(q + 1) * m];
                    for k in 0..m {
                        let tw = if is_inv { tw_row[k].conj() } else { tw_row[k] };
                        cols[q * m + k] = sub[k] * tw;
                    }
                }

                let mut col_tmp = vec![ComplexDd::ZERO; r];
                for k in 0..m {
                    for q in 0..r {
                        col_tmp[q] = cols[q * m + k];
                    }

                    sub_r.execute(&mut col_tmp, direction);

                    for p in 0..r {
                        buf[p * m + k] = col_tmp[p];
                    }
                }
            }
        }
    }
}

/// Reusable ~106-bit [`DoubleDouble`] 1D complex FFT plan for any length `N >= 1`.
///
/// Delivers `< 1e-30` relative $L_2$ accuracy and `> 220 dB` dynamic range (SFDR), suitable for
/// certifying 200 dB RF/ADC distortion spectra and generating exact reference FFT oracles.
/// All trigonometric twiddles and Bluestein convolution kernels are precomputed at plan creation.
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
    inv_sqrt_len: DoubleDouble,
    kernel: DdKernel,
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

        let n_dd = dd_from_u128(len as u128);
        let inv_len = DoubleDouble::ONE / n_dd;
        // 106-bit inverse square root via 2 Newton iterations from f64 initial guess.
        let mut y = DoubleDouble::new(1.0 / broomstick_core::Elementary::sqrt(len as f64), 0.0);
        let half = DoubleDouble::new(0.5, 0.0);
        let three = DoubleDouble::new(3.0, 0.0);
        for _ in 0..2 {
            y = y * (three - n_dd * y * y) * half;
        }
        let inv_sqrt_len = y;
        let kernel = DdKernel::build(len);

        Ok(Self {
            len,
            inv_len,
            inv_sqrt_len,
            kernel,
        })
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

        self.kernel.execute(data, direction);

        match (direction, normalization) {
            (Direction::Inverse, Normalization::Normalized) => {
                for z in data.iter_mut() {
                    *z = z.scale(self.inv_len);
                }
            }
            (_, Normalization::Ortho) => {
                for z in data.iter_mut() {
                    *z = z.scale(self.inv_sqrt_len);
                }
            }
            _ => {}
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
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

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
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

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
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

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
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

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
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        let mut buf: Vec<ComplexDd> = input.iter().map(|&x| ComplexDd::from_f64(x, 0.0)).collect();
        self.forward_in_place(&mut buf)?;
        Ok(buf)
    }
}
