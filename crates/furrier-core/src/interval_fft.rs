//! Certified outward-rounded Interval FFT over `broomstick-interval` (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`-clean).
//!
//! Every output frequency bin is a complex interval box [`IntervalComplex`] guaranteed by
//! IEEE-1788 outward-rounded arithmetic and exact interval trigonometry to enclose the true
//! mathematical DFT of every signal contained in the input boxes.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use broomstick_complex::Complex;
use broomstick_interval::{EnclosureError, EnclosureScalar, Interval};

use crate::{Direction, FftError, Normalization};

/// Certified 1-ulp enclosure of `2π` in `f64`:
/// `TAU_LO = f64::consts::TAU < 2π < next_up(TAU_LO) = TAU_HI`.
const TAU_LO_F64: f64 = core::f64::consts::TAU;
const TAU_HI_F64: f64 = f64::from_bits(core::f64::consts::TAU.to_bits() + 1);

mod sealed {
    use super::*;

    pub trait SealedIntervalScalar: EnclosureScalar {
        /// Convert an exact `f64` enclosure into an outward-rounded `Interval<Self>`.
        fn from_f64_enclosure(enc: Interval<f64>) -> Interval<Self>;

        /// Construct an exact singleton enclosure of a `usize` integer (or tight outward box if > 2^24 in f32).
        fn from_usize_enclosure(n: usize) -> Interval<Self>;

        /// Return `max(a, b)` for non-negative finite widths/radii.
        fn max_nonneg(a: Self, b: Self) -> Self;
    }

    impl SealedIntervalScalar for f64 {
        #[inline]
        fn from_f64_enclosure(enc: Interval<f64>) -> Interval<Self> {
            enc
        }

        #[inline]
        fn from_usize_enclosure(n: usize) -> Interval<Self> {
            let nf = n as f64;
            if (n as u128) <= (1u128 << 53) {
                Interval::point(nf).expect("finite integer")
            } else {
                let lo = f64::from_bits(nf.to_bits().saturating_sub(1));
                let hi = f64::from_bits(nf.to_bits().saturating_add(1));
                Interval::from_bounds(lo, hi).expect("ordered finite bounds")
            }
        }

        #[inline]
        fn max_nonneg(a: Self, b: Self) -> Self {
            a.max(b)
        }
    }

    impl SealedIntervalScalar for f32 {
        #[inline]
        fn from_f64_enclosure(enc: Interval<f64>) -> Interval<Self> {
            let Some((lo64, hi64)) = enc.bounds() else {
                return Interval::empty();
            };

            let mut lo32 = lo64 as f32;
            if f64::from(lo32) > lo64 {
                lo32 = lo32.next_down();
            }

            let mut hi32 = hi64 as f32;
            if f64::from(hi32) < hi64 {
                hi32 = hi32.next_up();
            }

            Interval::from_bounds(lo32, hi32).expect("outward f32 bounds are ordered")
        }

        #[inline]
        fn from_usize_enclosure(n: usize) -> Interval<Self> {
            Self::from_f64_enclosure(f64::from_usize_enclosure(n))
        }

        #[inline]
        fn max_nonneg(a: Self, b: Self) -> Self {
            a.max(b)
        }
    }
}

/// Scalar endpoint type supported by [`IntervalFftPlan`] (`f64` and `f32`).
pub trait IntervalScalar: EnclosureScalar + sealed::SealedIntervalScalar {}

impl IntervalScalar for f64 {}
impl IntervalScalar for f32 {}

/// Certified rectangular complex interval enclosure `re + i * im`.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IntervalComplex<F: EnclosureScalar> {
    /// Closed real-part interval enclosure.
    pub re: Interval<F>,
    /// Closed imaginary-part interval enclosure.
    pub im: Interval<F>,
}

impl<F: EnclosureScalar> PartialEq for IntervalComplex<F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.re == other.re && self.im == other.im
    }
}

impl<F: EnclosureScalar> Eq for IntervalComplex<F> {}

impl<F: EnclosureScalar> core::hash::Hash for IntervalComplex<F> {
    #[inline]
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.re.hash(state);
        self.im.hash(state);
    }
}

impl<F: EnclosureScalar> IntervalComplex<F> {
    /// Exact singleton zero enclosure `[0, 0] + i [0, 0]`.
    pub const ZERO: Self = Self {
        re: Interval::ZERO,
        im: Interval::ZERO,
    };

    /// Exact singleton one enclosure `[1, 1] + i [0, 0]`.
    pub const ONE: Self = Self {
        re: Interval::ONE,
        im: Interval::ZERO,
    };

    /// Construct from explicit real and imaginary intervals.
    #[must_use]
    #[inline]
    pub const fn new(re: Interval<F>, im: Interval<F>) -> Self {
        Self { re, im }
    }

    /// Construct a singleton complex enclosure from finite real and imaginary coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError`] if `re` or `im` is `NaN` or infinite.
    #[inline]
    pub fn point(re: F, im: F) -> Result<Self, EnclosureError> {
        Ok(Self {
            re: Interval::point(re)?,
            im: Interval::point(im)?,
        })
    }

    /// Construct a singleton complex enclosure from a [`Complex`] value.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError`] if either component is `NaN` or infinite.
    #[inline]
    pub fn from_complex(z: Complex<F>) -> Result<Self, EnclosureError> {
        Self::point(z.re, z.im)
    }

    /// Construct a rectangular complex enclosure from component bounds.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError`] if either bound pair is invalid, `NaN`, or reversed.
    #[inline]
    pub fn from_bounds(re_lo: F, re_hi: F, im_lo: F, im_hi: F) -> Result<Self, EnclosureError> {
        Ok(Self {
            re: Interval::from_bounds(re_lo, re_hi)?,
            im: Interval::from_bounds(im_lo, im_hi)?,
        })
    }

    /// Return `true` if `z` lies inside this complex interval box (`re.contains(z.re) && im.contains(z.im)`).
    #[must_use]
    #[inline]
    pub fn contains_complex(self, z: Complex<F>) -> bool {
        self.re.contains(z.re) && self.im.contains(z.im)
    }

    /// Complex conjugate enclosure `re - i * im`.
    #[must_use]
    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Certified enclosure of `|z|^2 = re^2 + im^2` (always `>= 0`).
    #[inline]
    pub fn norm_sqr(self) -> Interval<F> {
        self.re.square() + self.im.square()
    }

    /// Certified enclosure of `|z| = hypot(re, im)`.
    #[inline]
    pub fn norm(self) -> Interval<F> {
        self.re.hypot(self.im)
    }

    /// Approximate complex midpoint, or `None` if empty or unbounded.
    #[must_use]
    #[inline]
    pub fn midpoint(self) -> Option<Complex<F>> {
        Some(Complex::new(self.re.midpoint()?, self.im.midpoint()?))
    }

    /// Scale both components by a real interval `s`.
    #[must_use]
    #[inline]
    pub fn scale(self, s: Interval<F>) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }
}

impl<F: IntervalScalar> IntervalComplex<F> {
    /// Maximum of the upward-rounded real and imaginary widths, or `None` if empty.
    #[must_use]
    #[inline]
    pub fn max_width(self) -> Option<F> {
        Some(F::max_nonneg(self.re.width()?, self.im.width()?))
    }

    /// Maximum of the upward-rounded real and imaginary radii, or `None` if empty.
    #[must_use]
    #[inline]
    pub fn max_radius(self) -> Option<F> {
        Some(F::max_nonneg(self.re.radius()?, self.im.radius()?))
    }
}

#[cfg(feature = "double-double")]
impl IntervalComplex<f64> {
    /// Return `true` if the ~106-bit [`crate::ComplexDd`] value `z` lies mathematically inside
    /// this `IntervalComplex<f64>` box (evaluating `lo <= hi_word + lo_word <= hi` exactly).
    #[must_use]
    pub fn contains_dd(self, z: crate::ComplexDd) -> bool {
        let (Some((r_lo, r_hi)), Some((i_lo, i_hi))) = (self.re.bounds(), self.im.bounds()) else {
            return false;
        };

        let re_ok = broomstick_core::DoubleDouble::from(r_lo) <= z.re
            && z.re <= broomstick_core::DoubleDouble::from(r_hi);
        let im_ok = broomstick_core::DoubleDouble::from(i_lo) <= z.im
            && z.im <= broomstick_core::DoubleDouble::from(i_hi);

        re_ok && im_ok
    }
}

impl<F: EnclosureScalar> Add for IntervalComplex<F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl<F: EnclosureScalar> AddAssign for IntervalComplex<F> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl<F: EnclosureScalar> Sub for IntervalComplex<F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl<F: EnclosureScalar> SubAssign for IntervalComplex<F> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl<F: EnclosureScalar> Neg for IntervalComplex<F> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl<F: EnclosureScalar> Mul for IntervalComplex<F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

/// Convert a 128-bit non-negative integer into a guaranteed outward-rounded `Interval<f64>`.
fn interval_from_u128_f64(v: u128) -> Interval<f64> {
    if v <= (1u128 << 53) {
        return Interval::point(v as f64).expect("exact integer in f64");
    }

    let vf = v as f64;
    let lo = f64::from_bits(vf.to_bits().saturating_sub(1));
    let hi = f64::from_bits(vf.to_bits().saturating_add(1));

    Interval::from_bounds(lo, hi).expect("ordered f64 integer enclosure")
}

/// Certified outward-rounded `(cos(theta), sin(theta))` for `theta ⊆ [0, π/4]` via degree-16/17
/// Horner Taylor series with exact factorial interval enclosures (`17! < 2^53`) and rigorous
/// Lagrange remainder `|R| <= (π/4)^18 / 18! < 2.1e-18 < 1e-17`.
fn certified_cos_sin_octant(theta: Interval<f64>) -> (Interval<f64>, Interval<f64>) {
    const FACT: [f64; 18] = [
        1.0,
        1.0,
        2.0,
        6.0,
        24.0,
        120.0,
        720.0,
        5_040.0,
        40_320.0,
        362_880.0,
        3_628_800.0,
        39_916_800.0,
        479_001_600.0,
        6_227_020_800.0,
        87_178_291_200.0,
        1_307_674_368_000.0,
        20_922_789_888_000.0,
        355_687_428_096_000.0,
    ];

    let inv_fact = |m: usize| -> Interval<f64> {
        Interval::ONE
            .checked_div(Interval::point(FACT[m]).expect("exact factorial <= 17! < 2^53"))
            .expect("positive factorial")
    };

    let t2 = theta.square();
    let rem = Interval::from_bounds(-1.0e-17, 1.0e-17).expect("valid remainder enclosure");
    let unit = Interval::from_bounds(0.0, 1.0).expect("valid unit interval");

    // cos(theta) = sum_{k=0}^8 (-1)^k theta^(2k) / (2k)! + R_c, |R_c| <= (pi/4)^18 / 18! < 2.1e-18
    let mut c = inv_fact(16);
    for k in (0..8).rev() {
        let term = inv_fact(2 * k);
        c = if k % 2 == 0 {
            term + t2 * c
        } else {
            -term + t2 * c
        };
    }
    let cos_enc = (c + rem).intersection(unit);

    // sin(theta) = theta * sum_{k=0}^8 (-1)^k theta^(2k) / (2k+1)! + R_s, |R_s| < 8.4e-20
    let mut s = inv_fact(17);
    for k in (0..8).rev() {
        let term = inv_fact(2 * k + 1);
        s = if k % 2 == 0 {
            term + t2 * s
        } else {
            -term + t2 * s
        };
    }
    let sin_enc = (theta * s + rem).intersection(unit);

    (cos_enc, sin_enc)
}

/// Compute a certified outward-rounded enclosure of `exp(i * σ * 2π * k / n)` using octant
/// symmetry and certified Lagrange-bounded Taylor enclosures on `[0, π/4]`.
fn interval_twiddle<F: IntervalScalar>(
    k: u128,
    n: u128,
    direction: Direction,
) -> IntervalComplex<F> {
    let km = k % n;
    if km == 0 {
        return IntervalComplex::ONE;
    }

    let k8 = km * 8;
    let octant = (k8 / n) as u8;
    let rem8 = k8 % n;

    let (c64, s64) = if rem8 == 0 && octant.is_multiple_of(2) {
        match octant {
            0 => (Interval::ONE, Interval::ZERO),
            2 => (Interval::ZERO, Interval::ONE),
            4 => (-Interval::ONE, Interval::ZERO),
            6 => (Interval::ZERO, -Interval::ONE),
            _ => unreachable!(),
        }
    } else {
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

        let tau_enc = Interval::from_bounds(TAU_LO_F64, TAU_HI_F64).expect("valid 2pi enclosure");
        let num_enc = interval_from_u128_f64(num_over_8n);
        let den_enc = interval_from_u128_f64(8 * n);
        let theta = (tau_enc * num_enc)
            .checked_div(den_enc)
            .expect("positive denominator");

        let (cu, su) = certified_cos_sin_octant(theta);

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

    let c = F::from_f64_enclosure(c64);
    let s = F::from_f64_enclosure(s64);

    match direction {
        Direction::Forward => IntervalComplex::new(c, -s),
        Direction::Inverse => IntervalComplex::new(c, s),
    }
}

/// Certified Bluestein chirp `exp(i * σ * π * (k^2 mod 2N) / N)`.
#[inline]
fn interval_bluestein_chirp<F: IntervalScalar>(
    k: usize,
    n: usize,
    direction: Direction,
) -> IntervalComplex<F> {
    let n128 = n as u128;
    let sq_mod = ((k as u128) * (k as u128)) % (2 * n128);
    interval_twiddle(sq_mod, 2 * n128, direction)
}

/// Multiply by a certified twiddle, bypassing interval inflation for exact cardinal roots `±1, ±i`.
#[inline]
fn mul_twiddle<F: IntervalScalar>(
    z: IntervalComplex<F>,
    w: IntervalComplex<F>,
) -> IntervalComplex<F> {
    if w == IntervalComplex::ONE {
        return z;
    }

    if w.re == -Interval::ONE && w.im == Interval::ZERO {
        return -z;
    }

    if w.re == Interval::ZERO && w.im == Interval::ONE {
        return IntervalComplex::new(-z.im, z.re);
    }

    if w.re == Interval::ZERO && w.im == -Interval::ONE {
        return IntervalComplex::new(z.im, -z.re);
    }

    z * w
}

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

/// Precomputed certified interval FFT kernel tree cached inside [`IntervalFftPlan`] so repeated
/// calls avoid recomputing interval trigonometric enclosures and Bluestein kernel transforms.
#[derive(Clone, Debug)]
enum IntervalKernel<F: IntervalScalar> {
    Trivial,
    Pow2 {
        stages: Vec<Vec<IntervalComplex<F>>>,
    },
    Direct {
        table: Vec<IntervalComplex<F>>,
    },
    Bluestein {
        m: usize,
        chirp_fwd: Vec<IntervalComplex<F>>,
        b_hat_fwd: Vec<IntervalComplex<F>>,
        b_hat_inv: Vec<IntervalComplex<F>>,
        inv_m: Interval<F>,
        pow2: Box<IntervalKernel<F>>,
    },
    Composite {
        r: usize,
        m: usize,
        twiddles_fwd: Vec<IntervalComplex<F>>,
        sub_m: Box<IntervalKernel<F>>,
        sub_r: Box<IntervalKernel<F>>,
    },
}

impl<F: IntervalScalar> IntervalKernel<F> {
    fn build(n: usize) -> Self {
        if n <= 1 {
            return Self::Trivial;
        }

        if n.is_power_of_two() {
            let mut stages = Vec::new();
            let mut half = 1usize;

            while half < n {
                let step = half << 1;
                let tw: Vec<IntervalComplex<F>> = (0..half)
                    .map(|k| interval_twiddle(k as u128, step as u128, Direction::Forward))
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
                        table.push(interval_twiddle(
                            k128 * (j as u128),
                            n128,
                            Direction::Forward,
                        ));
                    }
                }
                return Self::Direct { table };
            }

            let m = (2 * n - 1).next_power_of_two();
            let pow2 = Self::build(m);

            let chirp_fwd: Vec<IntervalComplex<F>> = (0..n)
                .map(|k| interval_bluestein_chirp(k, n, Direction::Forward))
                .collect();

            let mut b_hat_fwd = vec![IntervalComplex::ZERO; m];
            b_hat_fwd[0] = IntervalComplex::ONE;
            for k in 1..n {
                let c_conj = chirp_fwd[k].conj();
                b_hat_fwd[k] = c_conj;
                b_hat_fwd[m - k] = c_conj;
            }
            pow2.execute(&mut b_hat_fwd, Direction::Forward);

            let mut b_hat_inv = vec![IntervalComplex::ZERO; m];
            b_hat_inv[0] = IntervalComplex::ONE;
            for k in 1..n {
                let c_fwd = chirp_fwd[k];
                b_hat_inv[k] = c_fwd;
                b_hat_inv[m - k] = c_fwd;
            }
            pow2.execute(&mut b_hat_inv, Direction::Forward);

            let inv_m = Interval::ONE
                .checked_div(F::from_usize_enclosure(m))
                .expect("m >= 2");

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
                twiddles_fwd.push(interval_twiddle(
                    q128 * (k as u128),
                    n128,
                    Direction::Forward,
                ));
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

    fn execute(&self, buf: &mut [IntervalComplex<F>], direction: Direction) {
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
                            let v = mul_twiddle(chunk[k + half], w);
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
                    let mut acc = IntervalComplex::ZERO;

                    for (&x, &w_fwd) in src.iter().zip(row.iter()) {
                        let w = if is_inv { w_fwd.conj() } else { w_fwd };
                        acc += mul_twiddle(x, w);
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
                let mut a = vec![IntervalComplex::ZERO; *m];

                for k in 0..n {
                    let c = if is_inv {
                        chirp_fwd[k].conj()
                    } else {
                        chirp_fwd[k]
                    };
                    a[k] = mul_twiddle(buf[k], c);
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
                    buf[k] = mul_twiddle(a[k], c).scale(*inv_m);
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
                let mut sub = vec![IntervalComplex::ZERO; m];
                let mut cols = vec![IntervalComplex::ZERO; n];

                for q in 0..r {
                    for j in 0..m {
                        sub[j] = buf[j * r + q];
                    }

                    sub_m.execute(&mut sub, direction);

                    let tw_row = &twiddles_fwd[q * m..(q + 1) * m];
                    for k in 0..m {
                        let tw = if is_inv { tw_row[k].conj() } else { tw_row[k] };
                        cols[q * m + k] = mul_twiddle(sub[k], tw);
                    }
                }

                let mut col_tmp = vec![IntervalComplex::ZERO; r];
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

/// Reusable certified outward-rounded 1D Interval FFT plan for any length `N >= 1`.
///
/// Generic over [`IntervalScalar`] (`f64` or `f32`). Produces mathematically rigorous complex
/// interval enclosures [`IntervalComplex`] guaranteed to contain the exact real-number DFT of
/// every signal contained in the input intervals. All interval trigonometric twiddles and
/// Bluestein convolution kernels are precomputed at plan construction.
///
/// ```rust
/// use furrier_core::{Complex64, IntervalFftPlan};
///
/// let plan = IntervalFftPlan::<f64>::new(8).unwrap();
/// let signal = [Complex64::new(1.0, 0.0); 8];
/// let spec = plan.forward_points(&signal).unwrap();
/// assert!(spec[0].contains_complex(Complex64::new(8.0, 0.0)));
/// assert!(spec[1].contains_complex(Complex64::new(0.0, 0.0)));
/// ```
#[derive(Clone, Debug)]
pub struct IntervalFftPlan<F: IntervalScalar> {
    len: usize,
    inv_len: Interval<F>,
    inv_sqrt_len: Interval<F>,
    kernel: IntervalKernel<F>,
}

impl<F: IntervalScalar> IntervalFftPlan<F> {
    /// Construct a certified Interval FFT plan for length `len >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `len == 0`.
    pub fn new(len: usize) -> Result<Self, FftError> {
        if len == 0 {
            return Err(FftError::ZeroLength);
        }

        let len_enc = F::from_usize_enclosure(len);
        let inv_len = Interval::ONE.checked_div(len_enc).expect("len >= 1");

        // Certified outward enclosure of `1 / sqrt(len)` in `f64` -> `F`:
        // `s_f64 = sqrt(len as f64)` is IEEE-754 within 0.5 ulp, so `[prev_down, next_up]`
        // strictly encloses `sqrt(len)` for exact `len <= 2^53`; widen by 1 ulp on `len` too.
        let s = broomstick_core::Elementary::sqrt(len as f64);
        let s_lo = if s > 0.0 {
            f64::from_bits(s.to_bits().saturating_sub(2))
        } else {
            0.0
        };
        let s_hi = f64::from_bits(s.to_bits().saturating_add(2));
        let sqrt_enc = F::from_f64_enclosure(
            Interval::from_bounds(s_lo.max(1.0), s_hi.max(1.0)).expect("ordered finite bounds"),
        );
        let inv_sqrt_len = Interval::ONE.checked_div(sqrt_enc).expect("sqrt >= 1");

        let kernel = IntervalKernel::build(len);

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

    /// Execute an in-place certified Interval FFT with explicit direction and normalization.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn process_in_place(
        &self,
        data: &mut [IntervalComplex<F>],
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

    /// Execute an in-place forward certified Interval FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn forward_in_place(&self, data: &mut [IntervalComplex<F>]) -> Result<(), FftError> {
        self.process_in_place(data, Direction::Forward, Normalization::Unnormalized)
    }

    /// Execute an in-place unnormalized inverse certified Interval FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn inverse_in_place(&self, data: &mut [IntervalComplex<F>]) -> Result<(), FftError> {
        self.process_in_place(data, Direction::Inverse, Normalization::Unnormalized)
    }

    /// Execute an in-place `1 / N`-normalized inverse certified Interval FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn inverse_normalized_in_place(
        &self,
        data: &mut [IntervalComplex<F>],
    ) -> Result<(), FftError> {
        self.process_in_place(data, Direction::Inverse, Normalization::Normalized)
    }

    /// Allocating forward certified Interval FFT over complex interval inputs.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward(
        &self,
        input: &[IntervalComplex<F>],
    ) -> Result<Vec<IntervalComplex<F>>, FftError> {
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

    /// Allocating unnormalized inverse certified Interval FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn inverse(
        &self,
        input: &[IntervalComplex<F>],
    ) -> Result<Vec<IntervalComplex<F>>, FftError> {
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

    /// Allocating `1 / N`-normalized inverse certified Interval FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn inverse_normalized(
        &self,
        input: &[IntervalComplex<F>],
    ) -> Result<Vec<IntervalComplex<F>>, FftError> {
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

    /// Convenience forward certified Interval FFT over exact finite point samples.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`, or
    /// [`FftError::InvalidParameter`] if any sample contains `NaN` or infinity.
    pub fn forward_points(
        &self,
        input: &[Complex<F>],
    ) -> Result<Vec<IntervalComplex<F>>, FftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        let mut buf = Vec::with_capacity(self.len);
        for &z in input {
            let ic = IntervalComplex::from_complex(z).map_err(|_| FftError::InvalidParameter {
                message: "IntervalFftPlan point inputs must be finite".into(),
            })?;
            buf.push(ic);
        }

        self.process_in_place(&mut buf, Direction::Forward, Normalization::Unnormalized)?;
        Ok(buf)
    }
}
