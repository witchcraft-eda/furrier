//! 106-bit double-double exact DFT oracle, deterministic input generators, and `benchfft` error metrics.

use furrier::{Complex32, Complex64, Direction, Float};

#[derive(Clone, Copy, Debug, Default)]
struct Dd {
    hi: f64,
    lo: f64,
}

impl Dd {
    const ZERO: Self = Self { hi: 0.0, lo: 0.0 };
    const ONE: Self = Self { hi: 1.0, lo: 0.0 };
    const PI: Self = Self {
        hi: std::f64::consts::PI,
        lo: 1.224_646_799_147_353_2e-16,
    };

    #[inline]
    fn from_f64(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    #[inline]
    fn from_u64(x: u64) -> Self {
        let hi = x as f64;
        let lo = (x as i128 - hi as i128) as f64;
        Self { hi, lo }
    }

    #[inline]
    fn quick_two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        Self {
            hi: s,
            lo: b - (s - a),
        }
    }

    #[inline]
    fn two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let v = s - a;
        Self {
            hi: s,
            lo: (a - (s - v)) + (b - v),
        }
    }

    #[inline]
    fn two_prod(a: f64, b: f64) -> Self {
        let p = a * b;
        Self {
            hi: p,
            lo: a.mul_add(b, -p),
        }
    }

    #[inline]
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        let s = Self::two_sum(self.hi, rhs.hi);
        let t = Self::two_sum(self.lo, rhs.lo);
        let c = Self::quick_two_sum(s.hi, s.lo + t.hi);
        Self::quick_two_sum(c.hi, c.lo + t.lo)
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let p = Self::two_prod(self.hi, rhs.hi);
        let lo = p.lo + self.hi * rhs.lo + self.lo * rhs.hi;
        Self::quick_two_sum(p.hi, lo)
    }

    #[inline]
    fn div(self, rhs: Self) -> Self {
        let q1 = self.hi / rhs.hi;
        let r = self.sub(rhs.mul(Self::from_f64(q1)));
        let q2 = r.hi / rhs.hi;
        let r2 = r.sub(rhs.mul(Self::from_f64(q2)));
        let q3 = r2.hi / rhs.hi;
        Self::quick_two_sum(q1, q2).add(Self::from_f64(q3))
    }

    #[inline]
    fn to_f64(self) -> f64 {
        self.hi + self.lo
    }
}

fn dd_sin_cos_pi(x: Dd) -> (Dd, Dd) {
    let k2 = (x.hi * 0.5).round();
    let xr = x.sub(Dd::from_f64(2.0 * k2));
    let q = (xr.hi * 2.0).round();
    let r = xr.sub(Dd::from_f64(0.5 * q));
    let theta = r.mul(Dd::PI);
    let t2 = theta.mul(theta);

    let mut s_term = theta;
    let mut s_sum = theta;
    let mut c_term = Dd::ONE;
    let mut c_sum = Dd::ONE;

    for k in 1..=14u64 {
        let d_cos = Dd::from_u64((2 * k - 1) * (2 * k));
        c_term = c_term.mul(t2).div(d_cos).neg();
        c_sum = c_sum.add(c_term);

        let d_sin = Dd::from_u64((2 * k) * (2 * k + 1));
        s_term = s_term.mul(t2).div(d_sin).neg();
        s_sum = s_sum.add(s_term);
    }

    match (q as i64).rem_euclid(4) {
        0 => (s_sum, c_sum),
        1 => (c_sum, s_sum.neg()),
        2 => (s_sum.neg(), c_sum.neg()),
        3 => (c_sum.neg(), s_sum),
        _ => unreachable!(),
    }
}

/// 106-bit double-double exact O(N^2) DFT reference oracle.
pub fn dd_reference_dft(input: &[Complex64], direction: Direction) -> Vec<Complex64> {
    let n = input.len();
    let sign = match direction {
        Direction::Forward => -1.0_f64,
        Direction::Inverse => 1.0_f64,
    };
    let n_dd = Dd::from_u64(n as u64);
    let mut out = Vec::with_capacity(n);

    for k in 0..n {
        let mut acc_re = Dd::ZERO;
        let mut acc_im = Dd::ZERO;
        for (j, x) in input.iter().enumerate() {
            let kn = ((k as u128 * j as u128) % (n as u128)) as u64;
            let arg = Dd::from_u64(2 * kn).div(n_dd);
            let (s_raw, c) = dd_sin_cos_pi(arg);
            let s = if sign < 0.0 { s_raw.neg() } else { s_raw };
            let xr = Dd::from_f64(x.re);
            let xi = Dd::from_f64(x.im);
            acc_re = acc_re.add(xr.mul(c).sub(xi.mul(s)));
            acc_im = acc_im.add(xr.mul(s).add(xi.mul(c)));
        }
        out.push(Complex64::new(acc_re.to_f64(), acc_im.to_f64()));
    }
    out
}

pub struct XorShift64(u64);

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn next_uniform(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u - 0.5
    }
}

pub fn rand_complex64(n: usize, seed: u64) -> Vec<Complex64> {
    let mut rng = XorShift64::new(seed);
    (0..n)
        .map(|_| Complex64::new(rng.next_uniform(), rng.next_uniform()))
        .collect()
}

pub fn rand_real64(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = XorShift64::new(seed);
    (0..n).map(|_| rng.next_uniform()).collect()
}

pub fn c64_to_c32(src: &[Complex64]) -> Vec<Complex32> {
    src.iter()
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect()
}

pub fn c32_to_c64(src: &[Complex32]) -> Vec<Complex64> {
    src.iter()
        .map(|z| Complex64::new(z.re as f64, z.im as f64))
        .collect()
}

/// Relative `(l2, linf)` error normalized by `||reference||_2` (`benchfft` convention).
pub fn rel_errors_c64(got: &[Complex64], reference: &[Complex64]) -> (f64, f64) {
    assert_eq!(got.len(), reference.len());
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    let mut max_diff = 0.0_f64;
    for (g, r) in got.iter().zip(reference.iter()) {
        let dr = g.re - r.re;
        let di = g.im - r.im;
        let d2 = dr * dr + di * di;
        diff_sq += d2;
        max_diff = max_diff.max(d2.sqrt());
        ref_sq += r.re * r.re + r.im * r.im;
    }
    let ref_norm = ref_sq.sqrt().max(1e-300);
    (diff_sq.sqrt() / ref_norm, max_diff / ref_norm)
}

/// Ergün circular time-shift residual `||T(shift_1(x)) - W * T(x)||_2 / ||T(x)||_2`.
pub fn ergun_shift_err_1d(
    input: &[Complex64],
    mut eval: impl FnMut(&[Complex64]) -> Vec<Complex64>,
) -> f64 {
    let n = input.len();
    let tx = eval(input);
    let mut shifted = vec![Complex64::ZERO; n];
    for j in 0..n {
        shifted[(j + 1) % n] = input[j];
    }
    let tshift = eval(&shifted);
    let expected: Vec<Complex64> = (0..n)
        .map(|k| {
            let (s, c) = (2.0 * (k as f64) / (n as f64)).sin_cos_pi();
            tx[k] * Complex64::new(c, -s)
        })
        .collect();
    rel_errors_c64(&tshift, &expected).0
}
