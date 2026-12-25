//! Self-contained FFT accuracy verification suite inspired by FFTW's `libbench2` / Ergün's
//! $O(N \log N)$ verification algorithm plus a 106-bit double-double (`Dd`) reference DFT oracle.
//!
//! Covers:
//! - Ergün's theorem (linearity + unit impulse + circular time-shift + frequency-shift + Parseval)
//!   across 1D C2C, 1D R2C/C2R, 2D C2C, 2D R2C/C2R, `parallel` CPU, and Apple `metal`
//!   (both FP32 and ~48-bit double-single).
//! - Exact 106-bit double-double reference DFT oracle measuring true `f64` and `f32` relative
//!   $L_2$ and $L_\infty$ error across all $N \in [1, 128]$, smooth 2-3-5 sizes, and primes.
//! - Pathological & RF/EDA stress signals (120 dB dynamic-range two-tone IMD3, alternating
//!   Nyquist, linear chirps, and extreme scaling).

use furrier::Float;
use furrier::prelude::*;

// ============================================================================
// 1. 106-bit Double-Double Arithmetic & Exact Reference DFT Oracle
// ============================================================================

/// Double-double floating-point number `hi + lo` with ~106 bits (~31 decimal digits) of mantissa.
#[derive(Clone, Copy, Debug, Default)]
struct Dd {
    hi: f64,
    lo: f64,
}

impl Dd {
    const ZERO: Self = Self { hi: 0.0, lo: 0.0 };
    const ONE: Self = Self { hi: 1.0, lo: 0.0 };
    /// `pi = PI_HI + PI_LO` to >105 bits.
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
        let e = b - (s - a);
        Self { hi: s, lo: e }
    }

    #[inline]
    fn two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let v = s - a;
        let e = (a - (s - v)) + (b - v);
        Self { hi: s, lo: e }
    }

    #[inline]
    fn two_prod(a: f64, b: f64) -> Self {
        let p = a * b;
        let e = a.mul_add(b, -p);
        Self { hi: p, lo: e }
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
        let q12 = Self::quick_two_sum(q1, q2);
        q12.add(Self::from_f64(q3))
    }

    #[inline]
    fn to_f64(self) -> f64 {
        self.hi + self.lo
    }
}

/// Evaluate `(sin(pi * x), cos(pi * x))` to ~106-bit accuracy using exact quadrant reduction
/// and a 14-term Taylor series on `|theta| <= pi / 4`.
fn dd_sin_cos_pi(x: Dd) -> (Dd, Dd) {
    // Reduce x mod 2 by subtracting round(x / 2) * 2
    let k2 = (x.hi * 0.5).round();
    let xr = x.sub(Dd::from_f64(2.0 * k2));

    // Quadrant q in {-2, -1, 0, 1, 2} where xr = q/2 + r, |r| <= 0.25
    let q = (xr.hi * 2.0).round();
    let r = xr.sub(Dd::from_f64(0.5 * q));
    let theta = r.mul(Dd::PI);
    let t2 = theta.mul(theta);

    // sin(theta) = theta * sum_{k=0}^{13} (-1)^k * theta^(2k) / (2k+1)!
    let mut s_term = theta;
    let mut s_sum = theta;

    // cos(theta) = sum_{k=0}^{13} (-1)^k * theta^(2k) / (2k)!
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

    let qi = (q as i64).rem_euclid(4);
    match qi {
        0 => (s_sum, c_sum),
        1 => (c_sum, s_sum.neg()),
        2 => (s_sum.neg(), c_sum.neg()),
        3 => (c_sum.neg(), s_sum),
        _ => unreachable!(),
    }
}

/// 106-bit double-double exact O(N^2) DFT reference oracle for `f64` inputs.
fn dd_reference_dft(input: &[Complex64], direction: Direction) -> Vec<Complex64> {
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

            // (xr + i*xi) * (c + i*s) = (xr*c - xi*s) + i*(xr*s + xi*c)
            acc_re = acc_re.add(xr.mul(c).sub(xi.mul(s)));
            acc_im = acc_im.add(xr.mul(s).add(xi.mul(c)));
        }

        out.push(Complex64::new(acc_re.to_f64(), acc_im.to_f64()));
    }

    out
}

/// 106-bit double-double exact O(N^2) unnormalized DCT I–IV reference oracle (FFTW3 / SciPy scaling).
fn dd_reference_dct(input: &[f64], ty: DctType) -> Vec<f64> {
    let n = input.len();
    let two = Dd::from_f64(2.0);
    let mut out = vec![0.0_f64; n];

    match ty {
        DctType::Type1 => {
            let m_dd = Dd::from_u64((n - 1) as u64);
            let x0 = Dd::from_f64(input[0]);
            let xn = Dd::from_f64(input[n - 1]);

            for (k, slot) in out.iter_mut().enumerate() {
                let mut acc = if k % 2 == 0 { x0.add(xn) } else { x0.sub(xn) };
                for (i, &xi) in input.iter().enumerate().take(n - 1).skip(1) {
                    let arg = Dd::from_u64((k * i) as u64).div(m_dd);
                    let (_, c) = dd_sin_cos_pi(arg);
                    acc = acc.add(two.mul(Dd::from_f64(xi)).mul(c));
                }
                *slot = acc.to_f64();
            }
        }

        DctType::Type2 => {
            let denom = Dd::from_u64((2 * n) as u64);

            for (k, slot) in out.iter_mut().enumerate() {
                let mut acc = Dd::ZERO;
                for (i, &xi) in input.iter().enumerate() {
                    let arg = Dd::from_u64((k * (2 * i + 1)) as u64).div(denom);
                    let (_, c) = dd_sin_cos_pi(arg);
                    acc = acc.add(two.mul(Dd::from_f64(xi)).mul(c));
                }
                *slot = acc.to_f64();
            }
        }

        DctType::Type3 => {
            let denom = Dd::from_u64((2 * n) as u64);
            let x0 = Dd::from_f64(input[0]);

            for (k, slot) in out.iter_mut().enumerate() {
                let mut acc = x0;
                for (i, &xi) in input.iter().enumerate().skip(1) {
                    let arg = Dd::from_u64((i * (2 * k + 1)) as u64).div(denom);
                    let (_, c) = dd_sin_cos_pi(arg);
                    acc = acc.add(two.mul(Dd::from_f64(xi)).mul(c));
                }
                *slot = acc.to_f64();
            }
        }

        DctType::Type4 => {
            let denom = Dd::from_u64((4 * n) as u64);

            for (k, slot) in out.iter_mut().enumerate() {
                let mut acc = Dd::ZERO;
                for (i, &xi) in input.iter().enumerate() {
                    let arg = Dd::from_u64(((2 * k + 1) * (2 * i + 1)) as u64).div(denom);
                    let (_, c) = dd_sin_cos_pi(arg);
                    acc = acc.add(two.mul(Dd::from_f64(xi)).mul(c));
                }
                *slot = acc.to_f64();
            }
        }
    }

    out
}

/// 106-bit double-double exact O(N^2) unnormalized DST I–IV reference oracle (FFTW3 / SciPy scaling).
fn dd_reference_dst(input: &[f64], ty: DstType) -> Vec<f64> {
    let n = input.len();
    let two = Dd::from_f64(2.0);
    let mut out = vec![0.0_f64; n];

    match ty {
        DstType::Type1 => {
            let denom = Dd::from_u64((n + 1) as u64);

            for (k, slot) in out.iter_mut().enumerate() {
                let mut acc = Dd::ZERO;
                for (i, &xi) in input.iter().enumerate() {
                    let arg = Dd::from_u64(((k + 1) * (i + 1)) as u64).div(denom);
                    let (s, _) = dd_sin_cos_pi(arg);
                    acc = acc.add(two.mul(Dd::from_f64(xi)).mul(s));
                }
                *slot = acc.to_f64();
            }
        }

        DstType::Type2 => {
            let denom = Dd::from_u64((2 * n) as u64);

            for (k, slot) in out.iter_mut().enumerate() {
                let mut acc = Dd::ZERO;
                for (i, &xi) in input.iter().enumerate() {
                    let arg = Dd::from_u64(((k + 1) * (2 * i + 1)) as u64).div(denom);
                    let (s, _) = dd_sin_cos_pi(arg);
                    acc = acc.add(two.mul(Dd::from_f64(xi)).mul(s));
                }
                *slot = acc.to_f64();
            }
        }

        DstType::Type3 => {
            let denom = Dd::from_u64((2 * n) as u64);
            let xn = Dd::from_f64(input[n - 1]);

            for (k, slot) in out.iter_mut().enumerate() {
                let mut acc = if k % 2 == 0 { xn } else { xn.neg() };
                for (i, &xi) in input.iter().enumerate().take(n - 1) {
                    let arg = Dd::from_u64(((i + 1) * (2 * k + 1)) as u64).div(denom);
                    let (s, _) = dd_sin_cos_pi(arg);
                    acc = acc.add(two.mul(Dd::from_f64(xi)).mul(s));
                }
                *slot = acc.to_f64();
            }
        }

        DstType::Type4 => {
            let denom = Dd::from_u64((4 * n) as u64);

            for (k, slot) in out.iter_mut().enumerate() {
                let mut acc = Dd::ZERO;
                for (i, &xi) in input.iter().enumerate() {
                    let arg = Dd::from_u64(((2 * k + 1) * (2 * i + 1)) as u64).div(denom);
                    let (s, _) = dd_sin_cos_pi(arg);
                    acc = acc.add(two.mul(Dd::from_f64(xi)).mul(s));
                }
                *slot = acc.to_f64();
            }
        }
    }

    out
}

/// Relative `(l2, linf)` error for real slices.
fn rel_errors_f64(got: &[f64], reference: &[f64]) -> (f64, f64) {
    assert_eq!(got.len(), reference.len());

    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    let mut max_diff = 0.0_f64;

    for (&g, &r) in got.iter().zip(reference.iter()) {
        let d = (g - r).abs();
        diff_sq += d * d;
        max_diff = max_diff.max(d);
        ref_sq += r * r;
    }

    let ref_norm = ref_sq.sqrt().max(1e-300);
    (diff_sq.sqrt() / ref_norm, max_diff / ref_norm)
}

// ============================================================================
// 2. Deterministic PRNG & Error Metrics (`benchfft` L2 / Linf)
// ============================================================================

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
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

    /// Uniform in `[-0.5, 0.5]` (matching FFTW `libbench2` default test vectors).
    fn next_uniform(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u - 0.5
    }

    fn next_complex64(&mut self) -> Complex64 {
        Complex64::new(self.next_uniform(), self.next_uniform())
    }
}

fn rand_complex64(n: usize, seed: u64) -> Vec<Complex64> {
    let mut rng = XorShift64::new(seed);
    (0..n).map(|_| rng.next_complex64()).collect()
}

fn rand_real64(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = XorShift64::new(seed);
    (0..n).map(|_| rng.next_uniform()).collect()
}

/// Relative `(l2, linf)` error normalized by `||reference||_2` (FFTW `benchfft` convention).
fn rel_errors_c64(got: &[Complex64], reference: &[Complex64]) -> (f64, f64) {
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

fn rel_errors_c32_vs_c64(got: &[Complex32], reference: &[Complex64]) -> (f64, f64) {
    let lifted: Vec<Complex64> = got
        .iter()
        .map(|z| Complex64::new(z.re as f64, z.im as f64))
        .collect();
    rel_errors_c64(&lifted, reference)
}

// ============================================================================
// 3. Ergün's O(N log N) Verification Harness (1D C2C, 1D R2C, 2D C2C)
// ============================================================================

#[derive(Debug)]
struct ErgunReport {
    impulse_l2: f64,
    linearity_l2: f64,
    time_shift_l2: f64,
    freq_shift_l2: f64,
    parseval_rel: f64,
}

impl ErgunReport {
    fn max_err(&self) -> f64 {
        self.impulse_l2
            .max(self.linearity_l2)
            .max(self.time_shift_l2)
            .max(self.freq_shift_l2)
            .max(self.parseval_rel)
    }
}

/// Verify an arbitrary 1D complex transform `eval` against Ergün's theorem in O(N log N).
fn verify_ergun_1d(
    n: usize,
    direction: Direction,
    mut eval: impl FnMut(&[Complex64]) -> Vec<Complex64>,
) -> ErgunReport {
    let sign = match direction {
        Direction::Forward => -1.0_f64,
        Direction::Inverse => 1.0_f64,
    };

    // 1. Unit impulse at 0 and at m = (n * 5 / 13) % n
    let mut imp0 = vec![Complex64::ZERO; n];
    imp0[0] = Complex64::ONE;
    let out0 = eval(&imp0);
    let want0 = vec![Complex64::ONE; n];
    let (err_imp0, _) = rel_errors_c64(&out0, &want0);

    let m = if n > 1 { (n * 5 / 13).max(1) % n } else { 0 };
    let mut impm = vec![Complex64::ZERO; n];
    impm[m] = Complex64::ONE;
    let outm = eval(&impm);
    let wantm: Vec<Complex64> = (0..n)
        .map(|k| {
            let kn = ((k as u128 * m as u128) % (n as u128)) as f64;
            let (s, c) = (2.0 * kn / (n as f64)).sin_cos_pi();
            Complex64::new(c, sign * s)
        })
        .collect();
    let (err_impm, _) = rel_errors_c64(&outm, &wantm);
    let impulse_l2 = err_imp0.max(err_impm);

    // 2. Linearity: T(a*x + b*y) == a*T(x) + b*T(y)
    let x = rand_complex64(n, 0x9E37_79B9_7F4A_7C15 ^ (n as u64));
    let y = rand_complex64(n, 0xBF58_476D_1CE4_E5B9 ^ (n as u64));
    let a = Complex64::new(0.73, -0.41);
    let b = Complex64::new(-0.29, 0.87);
    let combo: Vec<Complex64> = x.iter().zip(&y).map(|(&xi, &yi)| a * xi + b * yi).collect();

    let tx = eval(&x);
    let ty = eval(&y);
    let tcombo = eval(&combo);

    let lin_ref: Vec<Complex64> = tx
        .iter()
        .zip(&ty)
        .map(|(&txi, &tyi)| a * txi + b * tyi)
        .collect();
    let (linearity_l2, _) = rel_errors_c64(&tcombo, &lin_ref);

    // 3. Circular time-shift by r = 1 (sufficient for Ergün's induction) and r = (n/3).max(1)
    let mut time_shift_l2 = 0.0_f64;
    for r in [1usize % n, ((n / 3).max(1)) % n] {
        let mut shifted = vec![Complex64::ZERO; n];
        for j in 0..n {
            shifted[(j + r) % n] = x[j];
        }

        let tshift = eval(&shifted);
        let shift_ref: Vec<Complex64> = (0..n)
            .map(|k| {
                let kr = ((k as u128 * r as u128) % (n as u128)) as f64;
                let (s, c) = (2.0 * kr / (n as f64)).sin_cos_pi();
                tx[k] * Complex64::new(c, sign * s)
            })
            .collect();

        let (e, _) = rel_errors_c64(&tshift, &shift_ref);
        time_shift_l2 = time_shift_l2.max(e);
    }

    // 4. Circular frequency-shift (modulation by exp(-i * sign * 2*pi * j / N))
    let modulated: Vec<Complex64> = (0..n)
        .map(|j| {
            let (s, c) = (2.0 * (j as f64) / (n as f64)).sin_cos_pi();
            x[j] * Complex64::new(c, -sign * s)
        })
        .collect();
    let tmod = eval(&modulated);
    let mod_ref: Vec<Complex64> = (0..n).map(|k| tx[(k + n - 1) % n]).collect();
    let (freq_shift_l2, _) = rel_errors_c64(&tmod, &mod_ref);

    // 5. Parseval energy conservation: ||T(x)||_2^2 / N == ||x||_2^2
    let e_in: f64 = x.iter().map(|z| z.re * z.re + z.im * z.im).sum();
    let e_out: f64 = tx.iter().map(|z| z.re * z.re + z.im * z.im).sum::<f64>() / (n as f64);
    let parseval_rel = (e_out - e_in).abs() / e_in.max(1e-300);

    ErgunReport {
        impulse_l2,
        linearity_l2,
        time_shift_l2,
        freq_shift_l2,
        parseval_rel,
    }
}

/// Verify an arbitrary 2D complex transform `(rows, cols)` via 2D Ergün's theorem.
fn verify_ergun_2d(
    rows: usize,
    cols: usize,
    direction: Direction,
    mut eval: impl FnMut(&[Complex64]) -> Vec<Complex64>,
) -> ErgunReport {
    let total = rows * cols;
    let sign = match direction {
        Direction::Forward => -1.0_f64,
        Direction::Inverse => 1.0_f64,
    };

    // 1. Impulse at (r0, c0)
    let r0 = if rows > 1 {
        (rows * 3 / 7).max(1) % rows
    } else {
        0
    };
    let c0 = if cols > 1 {
        (cols * 5 / 11).max(1) % cols
    } else {
        0
    };
    let mut imp = vec![Complex64::ZERO; total];
    imp[r0 * cols + c0] = Complex64::ONE;
    let out_imp = eval(&imp);

    let mut want_imp = Vec::with_capacity(total);
    for kr in 0..rows {
        let (sr, cr) = (2.0 * ((kr * r0) % rows) as f64 / (rows as f64)).sin_cos_pi();
        let wr = Complex64::new(cr, sign * sr);

        for kc in 0..cols {
            let (sc, cc) = (2.0 * ((kc * c0) % cols) as f64 / (cols as f64)).sin_cos_pi();
            let wc = Complex64::new(cc, sign * sc);
            want_imp.push(wr * wc);
        }
    }
    let (impulse_l2, _) = rel_errors_c64(&out_imp, &want_imp);

    // 2. Linearity
    let x = rand_complex64(total, 0xA24B_AED4_963E_E407 ^ (total as u64));
    let y = rand_complex64(total, 0x9FB2_1C65_1E98_DF25 ^ (total as u64));
    let a = Complex64::new(0.61, 0.37);
    let b = Complex64::new(-0.53, 0.44);
    let combo: Vec<Complex64> = x.iter().zip(&y).map(|(&xi, &yi)| a * xi + b * yi).collect();

    let tx = eval(&x);
    let ty = eval(&y);
    let tcombo = eval(&combo);

    let lin_ref: Vec<Complex64> = tx
        .iter()
        .zip(&ty)
        .map(|(&txi, &tyi)| a * txi + b * tyi)
        .collect();
    let (linearity_l2, _) = rel_errors_c64(&tcombo, &lin_ref);

    // 3. Row shift by 1 and column shift by 1
    let mut row_shifted = vec![Complex64::ZERO; total];
    for r in 0..rows {
        let dst_r = (r + 1) % rows;
        for c in 0..cols {
            row_shifted[dst_r * cols + c] = x[r * cols + c];
        }
    }
    let t_rshift = eval(&row_shifted);

    let mut rshift_ref = Vec::with_capacity(total);
    for kr in 0..rows {
        let (s, c) = (2.0 * (kr as f64) / (rows as f64)).sin_cos_pi();
        let w = Complex64::new(c, sign * s);
        for kc in 0..cols {
            rshift_ref.push(tx[kr * cols + kc] * w);
        }
    }
    let (e_row, _) = rel_errors_c64(&t_rshift, &rshift_ref);

    let mut col_shifted = vec![Complex64::ZERO; total];
    for r in 0..rows {
        for c in 0..cols {
            let dst_c = (c + 1) % cols;
            col_shifted[r * cols + dst_c] = x[r * cols + c];
        }
    }
    let t_cshift = eval(&col_shifted);

    let mut cshift_ref = Vec::with_capacity(total);
    for kr in 0..rows {
        for kc in 0..cols {
            let (s, c) = (2.0 * (kc as f64) / (cols as f64)).sin_cos_pi();
            let w = Complex64::new(c, sign * s);
            cshift_ref.push(tx[kr * cols + kc] * w);
        }
    }
    let (e_col, _) = rel_errors_c64(&t_cshift, &cshift_ref);

    // 4. Parseval
    let e_in: f64 = x.iter().map(|z| z.re * z.re + z.im * z.im).sum();
    let e_out: f64 = tx.iter().map(|z| z.re * z.re + z.im * z.im).sum::<f64>() / (total as f64);
    let parseval_rel = (e_out - e_in).abs() / e_in.max(1e-300);

    ErgunReport {
        impulse_l2,
        linearity_l2,
        time_shift_l2: e_row.max(e_col),
        freq_shift_l2: 0.0,
        parseval_rel,
    }
}

/// Verify an arbitrary 3D complex transform `(d0, d1, d2)` via 3D Ergün's theorem.
fn verify_ergun_3d(
    d0: usize,
    d1: usize,
    d2: usize,
    direction: Direction,
    mut eval: impl FnMut(&[Complex64]) -> Vec<Complex64>,
) -> ErgunReport {
    let total = d0 * d1 * d2;
    let sign = match direction {
        Direction::Forward => -1.0_f64,
        Direction::Inverse => 1.0_f64,
    };

    // 1. Unit impulse at (i0, i1, i2)
    let i0 = if d0 > 1 { (d0 * 2 / 5).max(1) % d0 } else { 0 };
    let i1 = if d1 > 1 { (d1 * 3 / 7).max(1) % d1 } else { 0 };
    let i2 = if d2 > 1 { (d2 * 5 / 11).max(1) % d2 } else { 0 };
    let mut imp = vec![Complex64::ZERO; total];
    imp[(i0 * d1 + i1) * d2 + i2] = Complex64::ONE;
    let out_imp = eval(&imp);

    let mut want_imp = Vec::with_capacity(total);
    for k0 in 0..d0 {
        let (s0, c0) = (2.0 * ((k0 * i0) % d0) as f64 / (d0 as f64)).sin_cos_pi();
        let w0 = Complex64::new(c0, sign * s0);

        for k1 in 0..d1 {
            let (s1, c1) = (2.0 * ((k1 * i1) % d1) as f64 / (d1 as f64)).sin_cos_pi();
            let w01 = w0 * Complex64::new(c1, sign * s1);

            for k2 in 0..d2 {
                let (s2, c2) = (2.0 * ((k2 * i2) % d2) as f64 / (d2 as f64)).sin_cos_pi();
                want_imp.push(w01 * Complex64::new(c2, sign * s2));
            }
        }
    }
    let (impulse_l2, _) = rel_errors_c64(&out_imp, &want_imp);

    // 2. Linearity
    let x = rand_complex64(total, 0x1122_3344_5566_7788 ^ (total as u64));
    let y = rand_complex64(total, 0x8877_6655_4433_2211 ^ (total as u64));
    let a = Complex64::new(0.47, -0.63);
    let b = Complex64::new(-0.31, 0.79);
    let combo: Vec<Complex64> = x.iter().zip(&y).map(|(&xi, &yi)| a * xi + b * yi).collect();

    let tx = eval(&x);
    let ty = eval(&y);
    let tcombo = eval(&combo);

    let lin_ref: Vec<Complex64> = tx
        .iter()
        .zip(&ty)
        .map(|(&txi, &tyi)| a * txi + b * tyi)
        .collect();
    let (linearity_l2, _) = rel_errors_c64(&tcombo, &lin_ref);

    // 3. Circular shifts by 1 along axis 0, axis 1, and axis 2
    let mut time_shift_l2 = 0.0_f64;
    for axis in 0..3 {
        let mut shifted = vec![Complex64::ZERO; total];
        for a0 in 0..d0 {
            for a1 in 0..d1 {
                for a2 in 0..d2 {
                    let (b0, b1, b2) = match axis {
                        0 => ((a0 + 1) % d0, a1, a2),
                        1 => (a0, (a1 + 1) % d1, a2),
                        _ => (a0, a1, (a2 + 1) % d2),
                    };
                    shifted[(b0 * d1 + b1) * d2 + b2] = x[(a0 * d1 + a1) * d2 + a2];
                }
            }
        }

        let tshift = eval(&shifted);

        let mut shift_ref = Vec::with_capacity(total);
        for k0 in 0..d0 {
            for k1 in 0..d1 {
                for k2 in 0..d2 {
                    let (k_ax, d_ax) = match axis {
                        0 => (k0, d0),
                        1 => (k1, d1),
                        _ => (k2, d2),
                    };
                    let (s, c) = (2.0 * (k_ax as f64) / (d_ax as f64)).sin_cos_pi();
                    shift_ref.push(tx[(k0 * d1 + k1) * d2 + k2] * Complex64::new(c, sign * s));
                }
            }
        }

        let (e, _) = rel_errors_c64(&tshift, &shift_ref);
        time_shift_l2 = time_shift_l2.max(e);
    }

    // 4. Parseval
    let e_in: f64 = x.iter().map(|z| z.re * z.re + z.im * z.im).sum();
    let e_out: f64 = tx.iter().map(|z| z.re * z.re + z.im * z.im).sum::<f64>() / (total as f64);
    let parseval_rel = (e_out - e_in).abs() / e_in.max(1e-300);

    ErgunReport {
        impulse_l2,
        linearity_l2,
        time_shift_l2,
        freq_shift_l2: 0.0,
        parseval_rel,
    }
}

// ============================================================================
// 4. Tests: 106-bit Double-Double Oracle
// ============================================================================

#[test]
fn dd_oracle_exhaustive_all_lengths_1_to_128_f64_and_f32() {
    for n in 1..=128 {
        let input64 = rand_complex64(n, 0x1234_5678_u64 + n as u64);
        let plan64 = FftPlan::<f64>::new(n).unwrap();
        let plan32 = FftPlan::<f32>::new(n).unwrap();

        for dir in [Direction::Forward, Direction::Inverse] {
            let oracle = dd_reference_dft(&input64, dir);

            let mut buf64 = input64.clone();
            plan64
                .process_with_stack(
                    &mut buf64,
                    dir,
                    MemStack::new(&mut MemBuffer::new(plan64.scratch_req())),
                )
                .unwrap();
            let (l2_64, linf_64) = rel_errors_c64(&buf64, &oracle);
            assert!(
                l2_64 < 5e-14 && linf_64 < 5e-14,
                "f64 N={n} {dir:?}: l2={l2_64:.3e}, linf={linf_64:.3e}"
            );

            let mut buf32: Vec<Complex32> = input64
                .iter()
                .map(|z| Complex32::new(z.re as f32, z.im as f32))
                .collect();
            plan32
                .process_with_stack(
                    &mut buf32,
                    dir,
                    MemStack::new(&mut MemBuffer::new(plan32.scratch_req())),
                )
                .unwrap();
            let (l2_32, linf_32) = rel_errors_c32_vs_c64(&buf32, &oracle);
            assert!(
                l2_32 < 2e-5 && linf_32 < 2e-5,
                "f32 N={n} {dir:?}: l2={l2_32:.3e}, linf={linf_32:.3e}"
            );
        }
    }
}

#[test]
fn dd_oracle_canonical_smooth_and_prime_sizes() {
    // Representative benchfft smooth (2-3-5-7), four-step MixedFactor composites, and prime sizes
    let sizes = [
        7usize, 14, 21, 22, 33, 49, 77, 135, 143, 144, 180, 192, 200, 240, 251, 256, 257, 300, 343,
        360, 384, 509, 512,
    ];

    for &n in &sizes {
        let input = rand_complex64(n, 0xCAFE_BABE_u64 + n as u64);
        let oracle = dd_reference_dft(&input, Direction::Forward);

        let plan = FftPlan::<f64>::new(n).unwrap();
        let mut buf = input;
        plan.forward_in_place(&mut buf).unwrap();

        let (l2, linf) = rel_errors_c64(&buf, &oracle);
        assert!(
            l2 < 1e-13 && linf < 1e-13,
            "dd oracle N={n}: l2={l2:.3e}, linf={linf:.3e}"
        );
    }
}

#[test]
fn dd_oracle_dct_and_dst_types_1_to_4_and_2d() {
    let sizes = [4usize, 7, 8, 15, 16, 21, 32];
    for &n in &sizes {
        let input = rand_real64(n, 0xD0C7_5157_u64 ^ (n as u64));
        let in_energy: f64 = input.iter().map(|v| v * v).sum();

        for ty in [
            DctType::Type1,
            DctType::Type2,
            DctType::Type3,
            DctType::Type4,
        ] {
            let oracle = dd_reference_dct(&input, ty);
            let plan_unnorm = DctPlan::<f64>::new(n, ty, DctNorm::Unnormalized).unwrap();
            let got = plan_unnorm.process(&input).unwrap();

            let (l2, linf) = rel_errors_f64(&got, &oracle);
            assert!(
                l2 < 1e-13 && linf < 1e-13,
                "DCT {ty:?} N={n}: l2={l2:.3e}, linf={linf:.3e}"
            );

            // Orthonormal DCT preserves L2 energy and inverts exactly via dual type
            let plan_ortho = DctPlan::<f64>::new(n, ty, DctNorm::Ortho).unwrap();
            let y = plan_ortho.process(&input).unwrap();
            let out_energy: f64 = y.iter().map(|v| v * v).sum();
            assert!(
                (out_energy - in_energy).abs() / in_energy.max(1e-30) < 1e-13,
                "DCT ortho Parseval failed {ty:?} N={n}"
            );

            let inv_ty = match ty {
                DctType::Type1 => DctType::Type1,
                DctType::Type2 => DctType::Type3,
                DctType::Type3 => DctType::Type2,
                DctType::Type4 => DctType::Type4,
            };
            let inv_plan = DctPlan::<f64>::new(n, inv_ty, DctNorm::Ortho).unwrap();
            let rt = inv_plan.process(&y).unwrap();
            let (rt_l2, _) = rel_errors_f64(&rt, &input);
            assert!(
                rt_l2 < 1e-13,
                "DCT ortho round-trip {ty:?} N={n}: {rt_l2:.3e}"
            );
        }

        for ty in [
            DstType::Type1,
            DstType::Type2,
            DstType::Type3,
            DstType::Type4,
        ] {
            let oracle = dd_reference_dst(&input, ty);
            let plan_unnorm = DstPlan::<f64>::new(n, ty, DctNorm::Unnormalized).unwrap();
            let got = plan_unnorm.process(&input).unwrap();

            let (l2, linf) = rel_errors_f64(&got, &oracle);
            assert!(
                l2 < 1e-13 && linf < 1e-13,
                "DST {ty:?} N={n}: l2={l2:.3e}, linf={linf:.3e}"
            );

            let plan_ortho = DstPlan::<f64>::new(n, ty, DctNorm::Ortho).unwrap();
            let y = plan_ortho.process(&input).unwrap();
            let out_energy: f64 = y.iter().map(|v| v * v).sum();
            assert!(
                (out_energy - in_energy).abs() / in_energy.max(1e-30) < 1e-13,
                "DST ortho Parseval failed {ty:?} N={n}"
            );

            let inv_ty = match ty {
                DstType::Type1 => DstType::Type1,
                DstType::Type2 => DstType::Type3,
                DstType::Type3 => DstType::Type2,
                DstType::Type4 => DstType::Type4,
            };
            let inv_plan = DstPlan::<f64>::new(n, inv_ty, DctNorm::Ortho).unwrap();
            let rt = inv_plan.process(&y).unwrap();
            let (rt_l2, _) = rel_errors_f64(&rt, &input);
            assert!(
                rt_l2 < 1e-13,
                "DST ortho round-trip {ty:?} N={n}: {rt_l2:.3e}"
            );
        }
    }

    // 2D orthonormal DCT-II / DST-II Parseval & exact round-trip (radix-7 x 3*5)
    let (rows, cols) = (14usize, 15usize);
    let mat = rand_real64(rows * cols, 0x2D2D_C0DE);
    let e_in: f64 = mat.iter().map(|v| v * v).sum();

    let dct2_fwd = DctPlan2D::<f64>::new(rows, cols, DctType::Type2, DctNorm::Ortho).unwrap();
    let dct2_inv = DctPlan2D::<f64>::new(rows, cols, DctType::Type3, DctNorm::Ortho).unwrap();
    let y_dct = dct2_fwd.process(&mat).unwrap();
    let e_dct: f64 = y_dct.iter().map(|v| v * v).sum();
    assert!((e_dct - e_in).abs() / e_in < 1e-13);
    let rt_dct = dct2_inv.process(&y_dct).unwrap();
    assert!(rel_errors_f64(&rt_dct, &mat).0 < 1e-13);

    let dst2_fwd = DstPlan2D::<f64>::new(rows, cols, DstType::Type2, DctNorm::Ortho).unwrap();
    let dst2_inv = DstPlan2D::<f64>::new(rows, cols, DstType::Type3, DctNorm::Ortho).unwrap();
    let y_dst = dst2_fwd.process(&mat).unwrap();
    let e_dst: f64 = y_dst.iter().map(|v| v * v).sum();
    assert!((e_dst - e_in).abs() / e_in < 1e-13);
    let rt_dst = dst2_inv.process(&y_dst).unwrap();
    assert!(rel_errors_f64(&rt_dst, &mat).0 < 1e-13);
}

// ============================================================================
// 5. Tests: Ergün O(N log N) Verification Across Large benchfft Sizes
// ============================================================================

#[test]
fn ergun_1d_benchfft_powers_smooth_and_primes_f64() {
    let sizes = [
        // Powers of 2
        16usize, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
        // 2-3-5 smooth benchfft sizes
        12, 24, 36, 48, 60, 72, 96, 100, 120, 144, 180, 240, 360, 480, 600, 720, 960, 1000, 1200,
        1440, 2000, 3600, 4800, 6000, 10000, 12000, // Prime & Bluestein sizes
        7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 127,
        251, 509, 1021, 2039, 4093, 8191,
    ];

    for &n in &sizes {
        let plan = FftPlan::<f64>::new(n).unwrap();
        let mut mem = MemBuffer::new(plan.scratch_req());

        for dir in [Direction::Forward, Direction::Inverse] {
            let report = verify_ergun_1d(n, dir, |inp| {
                let mut buf = inp.to_vec();
                plan.process_with_stack(&mut buf, dir, MemStack::new(&mut mem))
                    .unwrap();
                buf
            });

            assert!(
                report.max_err() < 2e-12,
                "Ergün 1D f64 failed N={n} {dir:?}: {report:?}"
            );
        }
    }
}

#[test]
fn ergun_1d_f32_powers_smooth_and_primes() {
    let sizes = [
        16usize, 64, 256, 1024, 4096, 16384, 60, 120, 360, 1000, 1200, 17, 127, 509, 1021,
    ];

    for &n in &sizes {
        let plan = FftPlan::<f32>::new(n).unwrap();
        let mut mem = MemBuffer::new(plan.scratch_req());

        let report = verify_ergun_1d(n, Direction::Forward, |inp| {
            let mut buf: Vec<Complex32> = inp
                .iter()
                .map(|z| Complex32::new(z.re as f32, z.im as f32))
                .collect();
            plan.forward_with_stack(&mut buf, MemStack::new(&mut mem))
                .unwrap();
            buf.into_iter()
                .map(|z| Complex64::new(z.re as f64, z.im as f64))
                .collect()
        });

        assert!(
            report.max_err() < 5e-5,
            "Ergün 1D f32 failed N={n}: {report:?}"
        );
    }
}

#[test]
fn ergun_rfft_even_and_odd_sizes() {
    let sizes = [
        1usize, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 32, 60, 64, 100, 127, 128, 256, 509, 1000,
        1024, 4096, 8192,
    ];

    for &n in &sizes {
        let plan = RfftPlan::<f64>::new(n).unwrap();
        let half = plan.spectrum_len();
        let x = rand_real64(n, 0x517C_C1B7_2722_0A95 ^ (n as u64));
        let y = rand_real64(n, 0x2545_F491_4F6C_DD1D ^ (n as u64));

        // 1. Linearity
        let a = 0.71_f64;
        let b = -0.37_f64;
        let combo: Vec<f64> = x.iter().zip(&y).map(|(&xi, &yi)| a * xi + b * yi).collect();

        let fx = plan.forward(&x).unwrap();
        let fy = plan.forward(&y).unwrap();
        let fcombo = plan.forward(&combo).unwrap();

        let lin_ref: Vec<Complex64> = fx
            .iter()
            .zip(&fy)
            .map(|(&fxi, &fyi)| fxi * a + fyi * b)
            .collect();
        let (lin_err, _) = rel_errors_c64(&fcombo, &lin_ref);
        assert!(lin_err < 1e-13, "RFFT linearity N={n}: {lin_err:.3e}");

        // 2. DC (and Nyquist for even N) must be strictly real
        assert!(fx[0].im.abs() < 1e-13, "RFFT DC imag N={n}: {}", fx[0].im);
        if n % 2 == 0 {
            assert!(
                fx[half - 1].im.abs() < 1e-13,
                "RFFT Nyquist imag N={n}: {}",
                fx[half - 1].im
            );
        }

        // 3. Impulse at m
        let m = if n > 1 { (n * 3 / 7).max(1) % n } else { 0 };
        let mut imp = vec![0.0_f64; n];
        imp[m] = 1.0;

        let fimp = plan.forward(&imp).unwrap();
        let want_imp: Vec<Complex64> = (0..half)
            .map(|k| {
                let km = ((k as u128 * m as u128) % (n as u128)) as f64;
                let (s, c) = (2.0 * km / (n as f64)).sin_cos_pi();
                Complex64::new(c, -s)
            })
            .collect();
        let (imp_err, _) = rel_errors_c64(&fimp, &want_imp);
        assert!(imp_err < 1e-12, "RFFT impulse N={n}: {imp_err:.3e}");

        // 4. Circular time-shift by 1
        let mut shifted = vec![0.0_f64; n];
        for j in 0..n {
            shifted[(j + 1) % n] = x[j];
        }

        let fshift = plan.forward(&shifted).unwrap();
        let shift_ref: Vec<Complex64> = (0..half)
            .map(|k| {
                let (s, c) = (2.0 * (k as f64) / (n as f64)).sin_cos_pi();
                fx[k] * Complex64::new(c, -s)
            })
            .collect();
        let (shift_err, _) = rel_errors_c64(&fshift, &shift_ref);
        assert!(shift_err < 1e-12, "RFFT shift N={n}: {shift_err:.3e}");

        // 5. Round-trip IRFFT
        let back = plan.inverse_normalized(&fx).unwrap();
        let mut max_rt = 0.0_f64;
        for (&orig, &got) in x.iter().zip(&back) {
            max_rt = max_rt.max((orig - got).abs());
        }
        assert!(max_rt < 1e-12, "RFFT round-trip N={n}: {max_rt:.3e}");
    }
}

#[test]
fn ergun_2d_square_rectangular_and_hb_torus_grids() {
    let shapes = [
        (16usize, 1usize),
        (1, 16),
        (16, 8),
        (32, 16),
        (64, 32),
        (64, 64),
        (128, 128),
        (15, 25),
        (12, 18),
        (17, 13),
        (100, 60),
    ];

    for &(rows, cols) in &shapes {
        let plan = FftPlan2D::<f64>::new(rows, cols).unwrap();
        let mut mem = MemBuffer::new(plan.scratch_req());

        for dir in [Direction::Forward, Direction::Inverse] {
            let report = verify_ergun_2d(rows, cols, dir, |inp| {
                let mut buf = inp.to_vec();
                plan.process_with_stack(&mut buf, dir, MemStack::new(&mut mem))
                    .unwrap();
                buf
            });

            assert!(
                report.max_err() < 2e-12,
                "Ergün 2D failed {rows}x{cols} {dir:?}: {report:?}"
            );
        }
    }
}

#[test]
fn ergun_3d_c2c_and_r2c() {
    for &(d0, d1, d2) in &[(8usize, 12usize, 14usize), (5, 7, 9)] {
        let plan = FftPlan3D::<f64>::new(d0, d1, d2).unwrap();
        let mut mem = MemBuffer::new(plan.scratch_req());

        for dir in [Direction::Forward, Direction::Inverse] {
            let report = verify_ergun_3d(d0, d1, d2, dir, |inp| {
                let mut buf = inp.to_vec();
                plan.process_with_stack(&mut buf, dir, MemStack::new(&mut mem))
                    .unwrap();
                buf
            });

            assert!(
                report.max_err() < 2e-12,
                "Ergün 3D C2C failed {d0}x{d1}x{d2} {dir:?}: {report:?}"
            );
        }

        // 3D R2C/C2R round-trip & linearity vs 3D C2C slice
        let rplan = RfftPlan3D::<f64>::new(d0, d1, d2).unwrap();
        let total = d0 * d1 * d2;
        let x = rand_real64(total, 0x3D3D_0001 ^ (total as u64));

        let spec = rplan.forward(&x).unwrap();
        let back = rplan.inverse_normalized(&spec).unwrap();
        let (rt_l2, _) = rel_errors_f64(&back, &x);
        assert!(
            rt_l2 < 1e-12,
            "3D RFFT round-trip {d0}x{d1}x{d2}: {rt_l2:.3e}"
        );

        let mut full: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        plan.forward_in_place(&mut full).unwrap();
        let s2 = d2 / 2 + 1;

        for a0 in 0..d0 {
            for a1 in 0..d1 {
                for k2 in 0..s2 {
                    let g = spec[(a0 * d1 + a1) * s2 + k2];
                    let w = full[(a0 * d1 + a1) * d2 + k2];
                    assert!(
                        (g - w).norm() < 1e-11,
                        "3D RFFT vs C2C mismatch at ({a0},{a1},{k2})"
                    );
                }
            }
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn ergun_parallel_2d_3d_and_batched() {
    let sched = WorkScheduler::global();
    let opts = DispatchOptions::interactive();

    // Parallel 1D 4-step (smooth square, non-square, composite) & Bluestein Ergün verification
    let mut ws = FftWorkspace::new();
    for &n in &[16_384usize, 24_576, 17_000] {
        let plan1d = FftPlan::<f64>::new(n).unwrap();
        let report1d = verify_ergun_1d(n, Direction::Forward, |inp| {
            let mut buf = inp.to_vec();
            par_fft_1d_with(
                sched,
                &plan1d,
                &mut buf,
                Direction::Forward,
                &mut ws,
                opts.clone(),
            )
            .unwrap();
            buf
        });

        assert!(
            report1d.max_err() < 2e-12,
            "Ergün parallel 1D failed N={n}: {report1d:?}"
        );
    }

    let (rows, cols) = (128, 64);
    let plan = FftPlan2D::<f64>::new(rows, cols).unwrap();
    let report = verify_ergun_2d(rows, cols, Direction::Forward, |inp| {
        let mut buf = inp.to_vec();
        par_fft_2d(sched, &plan, &mut buf, Direction::Forward, opts.clone()).unwrap();
        buf
    });
    assert!(
        report.max_err() < 1e-12,
        "Ergün parallel 2D failed: {report:?}"
    );

    // Parallel 3D C2C (Ergün verified) and 3D RFFT round-trip
    let (d0, d1, d2) = (8usize, 14usize, 12usize);
    let plan3d = FftPlan3D::<f64>::new(d0, d1, d2).unwrap();
    let report3d = verify_ergun_3d(d0, d1, d2, Direction::Forward, |inp| {
        let mut buf = inp.to_vec();
        par_fft_3d(sched, &plan3d, &mut buf, Direction::Forward, opts.clone()).unwrap();
        buf
    });
    assert!(
        report3d.max_err() < 1e-12,
        "Ergün parallel 3D failed: {report3d:?}"
    );

    let rplan3d = RfftPlan3D::<f64>::new(d0, d1, d2).unwrap();
    let real = rand_real64(d0 * d1 * d2, 0x5C4E_D3D0);
    let mut spec = vec![Complex64::ZERO; d0 * d1 * (d2 / 2 + 1)];
    par_rfft_3d(sched, &rplan3d, &real, &mut spec, opts.clone()).unwrap();

    let mut back = vec![0.0_f64; d0 * d1 * d2];
    par_irfft_3d(
        sched,
        &rplan3d,
        &spec,
        &mut back,
        Normalization::Normalized,
        opts.clone(),
    )
    .unwrap();

    let (rt_l2, _) = rel_errors_f64(&back, &real);
    assert!(rt_l2 < 1e-12, "parallel 3D RFFT round-trip: {rt_l2:.3e}");

    // Parallel NUFFT 1D / 2D / 3D Types 1 & 2 vs serial NUFFT
    let opts_nu = NufftOptions::new(1e-12);

    let x1 = rand_real64(97, 0x1D00_AA01)
        .into_iter()
        .map(|v| v * std::f64::consts::TAU)
        .collect::<Vec<_>>();
    let c1 = rand_complex64(97, 0x1D00_AA02);
    let nu1 = NufftPlan1D::<f64>::new(48, opts_nu).unwrap();

    let s1_t1 = nu1.type1(&x1, &c1, Direction::Forward).unwrap();
    let mut p1_t1 = vec![Complex64::ZERO; 48];
    par_nufft_1d_type1(
        sched,
        &nu1,
        &x1,
        &c1,
        &mut p1_t1,
        Direction::Forward,
        opts.clone(),
    )
    .unwrap();
    assert!(rel_errors_c64(&p1_t1, &s1_t1).0 < 1e-13);

    let s1_t2 = nu1.type2(&x1, &s1_t1, Direction::Inverse).unwrap();
    let mut p1_t2 = vec![Complex64::ZERO; 97];
    par_nufft_1d_type2(
        sched,
        &nu1,
        &x1,
        &s1_t1,
        &mut p1_t2,
        Direction::Inverse,
        opts.clone(),
    )
    .unwrap();
    assert!(rel_errors_c64(&p1_t2, &s1_t2).0 < 1e-13);

    let x2 = rand_real64(64, 0x2D00_AA01)
        .into_iter()
        .map(|v| v * std::f64::consts::TAU)
        .collect::<Vec<_>>();
    let y2 = rand_real64(64, 0x2D00_AA02)
        .into_iter()
        .map(|v| v * std::f64::consts::TAU)
        .collect::<Vec<_>>();
    let c2 = rand_complex64(64, 0x2D00_AA03);
    let nu2 = NufftPlan2D::<f64>::new(16, 12, opts_nu).unwrap();

    let s2_t1 = nu2.type1(&x2, &y2, &c2, Direction::Forward).unwrap();
    let mut p2_t1 = vec![Complex64::ZERO; 16 * 12];
    par_nufft_2d_type1(
        sched,
        &nu2,
        &x2,
        &y2,
        &c2,
        &mut p2_t1,
        Direction::Forward,
        opts.clone(),
    )
    .unwrap();
    assert!(rel_errors_c64(&p2_t1, &s2_t1).0 < 1e-13);

    let s2_t2 = nu2.type2(&x2, &y2, &s2_t1, Direction::Inverse).unwrap();
    let mut p2_t2 = vec![Complex64::ZERO; 64];
    par_nufft_2d_type2(
        sched,
        &nu2,
        &x2,
        &y2,
        &s2_t1,
        &mut p2_t2,
        Direction::Inverse,
        opts.clone(),
    )
    .unwrap();
    assert!(rel_errors_c64(&p2_t2, &s2_t2).0 < 1e-13);

    let x3 = rand_real64(48, 0x3D00_AA01)
        .into_iter()
        .map(|v| v * std::f64::consts::TAU)
        .collect::<Vec<_>>();
    let y3 = rand_real64(48, 0x3D00_AA02)
        .into_iter()
        .map(|v| v * std::f64::consts::TAU)
        .collect::<Vec<_>>();
    let z3 = rand_real64(48, 0x3D00_AA03)
        .into_iter()
        .map(|v| v * std::f64::consts::TAU)
        .collect::<Vec<_>>();
    let c3 = rand_complex64(48, 0x3D00_AA04);
    let nu3 = NufftPlan3D::<f64>::new(6, 5, 4, opts_nu).unwrap();

    let s3_t1 = nu3.type1(&x3, &y3, &z3, &c3, Direction::Forward).unwrap();
    let mut p3_t1 = vec![Complex64::ZERO; 6 * 5 * 4];
    par_nufft_3d_type1(
        sched,
        &nu3,
        &x3,
        &y3,
        &z3,
        &c3,
        &mut p3_t1,
        Direction::Forward,
        opts.clone(),
    )
    .unwrap();
    assert!(rel_errors_c64(&p3_t1, &s3_t1).0 < 1e-13);

    let s3_t2 = nu3
        .type2(&x3, &y3, &z3, &s3_t1, Direction::Inverse)
        .unwrap();
    let mut p3_t2 = vec![Complex64::ZERO; 48];
    par_nufft_3d_type2(
        sched,
        &nu3,
        &x3,
        &y3,
        &z3,
        &s3_t1,
        &mut p3_t2,
        Direction::Inverse,
        opts.clone(),
    )
    .unwrap();
    assert!(rel_errors_c64(&p3_t2, &s3_t2).0 < 1e-13);

    // Parallel batched CZT vs serial CztPlan
    let czt_plan = CztPlan::<f64>::zoom_fft_hz(64, 40, 50.0, 180.0, 1024.0, true).unwrap();
    let batch = 8usize;
    let czt_in = rand_complex64(batch * 64, 0xC27B_A7C4);
    let mut czt_par = vec![Complex64::ZERO; batch * 40];

    par_czt_batch(sched, &czt_plan, &czt_in, &mut czt_par, opts.clone()).unwrap();

    for b in 0..batch {
        let serial = czt_plan.process(&czt_in[b * 64..(b + 1) * 64]).unwrap();
        assert!(rel_errors_c64(&czt_par[b * 40..(b + 1) * 40], &serial).0 < 1e-13);
    }

    // Parallel 2D convolution vs serial convolve_fft_2d
    #[cfg(feature = "spectral")]
    {
        let a2 = rand_real64(19 * 23, 0x2DC0_4001);
        let b2 = rand_real64(7 * 9, 0x2DC0_4002);

        let (ser, ser_shape) =
            convolve_fft_2d(&a2, (19, 23), &b2, (7, 9), ConvolveMode::Full).unwrap();
        let (par, par_shape) =
            par_convolve_fft_2d(sched, &a2, (19, 23), &b2, (7, 9), ConvolveMode::Full, opts)
                .unwrap();

        assert_eq!(par_shape, ser_shape);
        assert!(rel_errors_f64(&par, &ser).0 < 1e-13);
    }
}

#[test]
fn ergun_split_complex_soa_vertical_four_step_and_radix16() {
    // Exercise every 1D execution path via both Ergün self-check AND AoS-vs-SoA parity:
    // codelets (2..128), Radix::R16, VerticalFourStep (256..4096/8192), DifSplit (8192..32768),
    // FourStep (65536), 7-smooth Stockham, Rader small primes (11..61), and Bluestein primes.
    let sizes_f64 = [
        2usize, 3, 4, 5, 7, 8, 9, 11, 13, 15, 16, 17, 19, 23, 24, 29, 31, 32, 37, 41, 43, 47, 48,
        49, 53, 59, 61, 64, 80, 96, 127, 128, 147, 240, 256, 257, 343, 512, 1021, 1024, 1050, 2048,
        4093, 4096, 8192, 16384, 32768, 65536,
    ];

    for &n in &sizes_f64 {
        let plan = FftPlan::<f64>::new(n).unwrap();
        let mut mem_aos = MemBuffer::new(plan.scratch_req());
        let mut mem_soa = MemBuffer::new(plan.split_scratch_req());

        for dir in [Direction::Forward, Direction::Inverse] {
            let report = verify_ergun_1d(n, dir, |inp| {
                let mut re: Vec<f64> = inp.iter().map(|z| z.re).collect();
                let mut im: Vec<f64> = inp.iter().map(|z| z.im).collect();

                plan.process_split_with_stack(&mut re, &mut im, dir, MemStack::new(&mut mem_soa))
                    .unwrap();

                re.into_iter()
                    .zip(im)
                    .map(|(r, i)| Complex64::new(r, i))
                    .collect()
            });

            assert!(
                report.max_err() < 2e-12,
                "Ergün SoA f64 failed N={n} {dir:?}: {report:?}"
            );

            // Direct AoS-vs-SoA parity check on the same pseudo-random input.
            let x = rand_complex64(n, 0x50A0_F640_u64 ^ (n as u64));
            let mut aos = x.clone();
            plan.process_with_stack(&mut aos, dir, MemStack::new(&mut mem_aos))
                .unwrap();

            let mut re: Vec<f64> = x.iter().map(|z| z.re).collect();
            let mut im: Vec<f64> = x.iter().map(|z| z.im).collect();
            plan.process_split_with_stack(&mut re, &mut im, dir, MemStack::new(&mut mem_soa))
                .unwrap();

            let soa: Vec<Complex64> = re
                .into_iter()
                .zip(im)
                .map(|(r, i)| Complex64::new(r, i))
                .collect();
            let (l2, linf) = rel_errors_c64(&soa, &aos);

            assert!(
                l2 < 1e-13 && linf < 1e-13,
                "AoS vs SoA f64 mismatch N={n} {dir:?}: l2={l2:.3e}, linf={linf:.3e}"
            );
        }
    }

    // f32 SoA Ergün & AoS parity across codelets, VerticalFourStep (up to 8192), R16, and primes.
    let sizes_f32 = [
        16usize, 48, 64, 80, 127, 128, 240, 256, 512, 1024, 2048, 4096, 8192, 16384,
    ];

    for &n in &sizes_f32 {
        let plan = FftPlan::<f32>::new(n).unwrap();
        let mut mem_aos = MemBuffer::new(plan.scratch_req());
        let mut mem_soa = MemBuffer::new(plan.split_scratch_req());

        let report = verify_ergun_1d(n, Direction::Forward, |inp| {
            let mut re: Vec<f32> = inp.iter().map(|z| z.re as f32).collect();
            let mut im: Vec<f32> = inp.iter().map(|z| z.im as f32).collect();

            plan.forward_split_with_stack(&mut re, &mut im, MemStack::new(&mut mem_soa))
                .unwrap();

            re.into_iter()
                .zip(im)
                .map(|(r, i)| Complex64::new(r as f64, i as f64))
                .collect()
        });

        assert!(
            report.max_err() < 5e-5,
            "Ergün SoA f32 failed N={n}: {report:?}"
        );

        let x = rand_complex64(n, 0x50A0_F320_u64 ^ (n as u64));
        let mut aos: Vec<Complex32> = x
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        plan.forward_with_stack(&mut aos, MemStack::new(&mut mem_aos))
            .unwrap();

        let mut re: Vec<f32> = x.iter().map(|z| z.re as f32).collect();
        let mut im: Vec<f32> = x.iter().map(|z| z.im as f32).collect();
        plan.forward_split_with_stack(&mut re, &mut im, MemStack::new(&mut mem_soa))
            .unwrap();

        let aos64: Vec<Complex64> = aos
            .iter()
            .map(|z| Complex64::new(z.re as f64, z.im as f64))
            .collect();
        let soa64: Vec<Complex64> = re
            .into_iter()
            .zip(im)
            .map(|(r, i)| Complex64::new(r as f64, i as f64))
            .collect();
        let (l2, _) = rel_errors_c64(&soa64, &aos64);

        assert!(l2 < 5e-6, "AoS vs SoA f32 mismatch N={n}: l2={l2:.3e}");
    }
}

/// Apply a 1D complex transform along a chosen `axis` of a row-major ND tensor (for DD oracle).
fn apply_1d_along_axis_c64(
    data: &[Complex64],
    shape: &[usize],
    axis: usize,
    f: impl Fn(&[Complex64]) -> Vec<Complex64>,
) -> Vec<Complex64> {
    let n = shape[axis];
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis + 1..].iter().product();
    let mut out = vec![Complex64::ZERO; data.len()];
    let mut line = vec![Complex64::ZERO; n];

    for o in 0..outer {
        for i in 0..inner {
            let base = o * n * inner + i;
            for k in 0..n {
                line[k] = data[base + k * inner];
            }

            let y = f(&line);

            for k in 0..n {
                out[base + k * inner] = y[k];
            }
        }
    }

    out
}

/// Apply a 1D real transform along a chosen `axis` of a row-major ND tensor (for DD oracle).
fn apply_1d_along_axis_f64(
    data: &[f64],
    shape: &[usize],
    axis: usize,
    f: impl Fn(&[f64]) -> Vec<f64>,
) -> Vec<f64> {
    let n = shape[axis];
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis + 1..].iter().product();
    let mut out = vec![0.0_f64; data.len()];
    let mut line = vec![0.0_f64; n];

    for o in 0..outer {
        for i in 0..inner {
            let base = o * n * inner + i;
            for k in 0..n {
                line[k] = data[base + k * inner];
            }

            let y = f(&line);

            for k in 0..n {
                out[base + k * inner] = y[k];
            }
        }
    }

    out
}

/// Evaluate `exp(i * theta)` using 106-bit double-double quadrant reduction (`dd_sin_cos_pi`).
fn dd_cis(theta: Dd) -> (Dd, Dd) {
    let arg = theta.div(Dd::PI);
    let (s, c) = dd_sin_cos_pi(arg);
    (c, s)
}

#[test]
fn ergun_nd_fft_dct_dst_czt_and_nufft_1d_2d_3d() {
    // 1. 4D FftPlanNd & axis-selective FftPlanNd vs separable 106-bit DD DFT oracle
    let shape4 = [2usize, 3, 4, 5];
    let total4: usize = shape4.iter().product();
    let x4 = rand_complex64(total4, 0x4D00_0001);

    let mut oracle4 = x4.clone();
    for axis in 0..shape4.len() {
        oracle4 = apply_1d_along_axis_c64(&oracle4, &shape4, axis, |line| {
            dd_reference_dft(line, Direction::Forward)
        });
    }

    let nd_plan = FftPlanNd::<f64>::new(&shape4).unwrap();
    let mut got4 = x4.clone();
    nd_plan.forward_in_place(&mut got4).unwrap();
    assert!(rel_errors_c64(&got4, &oracle4).0 < 1e-13);

    nd_plan.inverse_normalized_in_place(&mut got4).unwrap();
    assert!(rel_errors_c64(&got4, &x4).0 < 1e-13);

    // Axis-selective ND FFT on axes [0, 2] of [3, 4, 5]
    let shape3_sel = [3usize, 4, 5];
    let x3_sel = rand_complex64(60, 0x4D00_0002);
    let mut oracle_sel = x3_sel.clone();
    for &axis in &[0usize, 2] {
        oracle_sel = apply_1d_along_axis_c64(&oracle_sel, &shape3_sel, axis, |line| {
            dd_reference_dft(line, Direction::Forward)
        });
    }

    let sel_plan = FftPlanNd::<f64>::new_axes(&shape3_sel, &[0, 2]).unwrap();
    let mut got_sel = x3_sel;
    sel_plan.forward_in_place(&mut got_sel).unwrap();
    assert!(rel_errors_c64(&got_sel, &oracle_sel).0 < 1e-13);

    // 4D RfftPlanNd vs 4D FftPlanNd + round-trip
    let rshape4 = [2usize, 3, 4, 6];
    let rtotal4: usize = rshape4.iter().product();
    let rx4 = rand_real64(rtotal4, 0x4D00_0003);
    let rplan4 = RfftPlanNd::<f64>::new(&rshape4).unwrap();
    let rspec4 = rplan4.forward(&rx4).unwrap();
    let rback4 = rplan4.inverse_normalized(&rspec4).unwrap();
    assert!(rel_errors_f64(&rback4, &rx4).0 < 1e-13);

    let mut cfull4: Vec<Complex64> = rx4.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    FftPlanNd::<f64>::new(&rshape4)
        .unwrap()
        .forward_in_place(&mut cfull4)
        .unwrap();
    let last_r = rshape4[3];
    let last_spec = last_r / 2 + 1;
    let outer_r = rtotal4 / last_r;

    for o in 0..outer_r {
        for k in 0..last_spec {
            let diff = (rspec4[o * last_spec + k] - cfull4[o * last_r + k]).norm();
            assert!(
                diff < 1e-12,
                "4D RfftPlanNd mismatch at ({o}, {k}): {diff:.3e}"
            );
        }
    }

    // 2. 3D DctPlanNd & DstPlanNd (Types I-IV, Unnormalized vs DD oracle + Ortho round-trip)
    let dshape = [4usize, 5, 6];
    let dtotal: usize = dshape.iter().product();
    let dx = rand_real64(dtotal, 0xDC7D_5700);
    let dx_energy: f64 = dx.iter().map(|v| v * v).sum();

    for ty in [
        DctType::Type1,
        DctType::Type2,
        DctType::Type3,
        DctType::Type4,
    ] {
        let mut oracle = dx.clone();
        for axis in 0..dshape.len() {
            oracle =
                apply_1d_along_axis_f64(&oracle, &dshape, axis, |line| dd_reference_dct(line, ty));
        }

        let plan_u = DctPlanNd::<f64>::new(&dshape, ty, DctNorm::Unnormalized).unwrap();
        let got_u = plan_u.process(&dx).unwrap();
        assert!(
            rel_errors_f64(&got_u, &oracle).0 < 1e-12,
            "DctPlanNd {ty:?} unnormalized mismatch"
        );

        let plan_o = DctPlanNd::<f64>::new(&dshape, ty, DctNorm::Ortho).unwrap();
        let y = plan_o.process(&dx).unwrap();
        let y_energy: f64 = y.iter().map(|v| v * v).sum();
        assert!((y_energy - dx_energy).abs() / dx_energy < 1e-12);

        let inv_ty = match ty {
            DctType::Type1 => DctType::Type1,
            DctType::Type2 => DctType::Type3,
            DctType::Type3 => DctType::Type2,
            DctType::Type4 => DctType::Type4,
        };
        let rt = DctPlanNd::<f64>::new(&dshape, inv_ty, DctNorm::Ortho)
            .unwrap()
            .process(&y)
            .unwrap();
        assert!(rel_errors_f64(&rt, &dx).0 < 1e-12);
    }

    for ty in [
        DstType::Type1,
        DstType::Type2,
        DstType::Type3,
        DstType::Type4,
    ] {
        let mut oracle = dx.clone();
        for axis in 0..dshape.len() {
            oracle =
                apply_1d_along_axis_f64(&oracle, &dshape, axis, |line| dd_reference_dst(line, ty));
        }

        let plan_u = DstPlanNd::<f64>::new(&dshape, ty, DctNorm::Unnormalized).unwrap();
        let got_u = plan_u.process(&dx).unwrap();
        assert!(
            rel_errors_f64(&got_u, &oracle).0 < 1e-12,
            "DstPlanNd {ty:?} unnormalized mismatch"
        );

        let plan_o = DstPlanNd::<f64>::new(&dshape, ty, DctNorm::Ortho).unwrap();
        let y = plan_o.process(&dx).unwrap();
        let y_energy: f64 = y.iter().map(|v| v * v).sum();
        assert!((y_energy - dx_energy).abs() / dx_energy < 1e-12);

        let inv_ty = match ty {
            DstType::Type1 => DstType::Type1,
            DstType::Type2 => DstType::Type3,
            DstType::Type3 => DstType::Type2,
            DstType::Type4 => DstType::Type4,
        };
        let rt = DstPlanNd::<f64>::new(&dshape, inv_ty, DctNorm::Ortho)
            .unwrap()
            .process(&y)
            .unwrap();
        assert!(rel_errors_f64(&rt, &dx).0 < 1e-12);
    }

    // Axis-selective DctPlanNd::new_axes & DstPlanNd::new_axes
    let mut oracle_dct_sel = dx.clone();
    for &axis in &[0usize, 2] {
        oracle_dct_sel = apply_1d_along_axis_f64(&oracle_dct_sel, &dshape, axis, |line| {
            dd_reference_dct(line, DctType::Type2)
        });
    }
    let got_dct_sel =
        DctPlanNd::<f64>::new_axes(&dshape, &[0, 2], DctType::Type2, DctNorm::Unnormalized)
            .unwrap()
            .process(&dx)
            .unwrap();
    assert!(rel_errors_f64(&got_dct_sel, &oracle_dct_sel).0 < 1e-12);

    // 3. CZT: unit-circle Ergün verification + off-unit-circle spiral vs 106-bit DD oracle
    for &n in &[16usize, 49, 127, 256] {
        let (s, c) = (2.0 / (n as f64)).sin_cos_pi();
        let w = Complex64::new(c, -s);
        let czt_plan = CztPlan::<f64>::new(n, n, w, Complex64::ONE).unwrap();

        let report = verify_ergun_1d(n, Direction::Forward, |inp| czt_plan.process(inp).unwrap());
        assert!(
            report.max_err() < 2e-12,
            "Ergün CZT unit-circle failed N={n}: {report:?}"
        );
    }

    // General off-unit-circle spiral: X[k] = sum_n x[n] * a^{-n} * w^{n * k}
    for &(n, m) in &[(23usize, 19usize), (37, 41)] {
        let x = rand_complex64(n, 0xC275_912A ^ ((n * 100 + m) as u64));
        let a = Complex64::new(0.98 * 0.3_f64.cos(), 0.98 * 0.3_f64.sin());
        let w = Complex64::new(0.992 * (-0.17_f64).cos(), 0.992 * (-0.17_f64).sin());

        let got = CztPlan::<f64>::new(n, m, w, a)
            .unwrap()
            .process(&x)
            .unwrap();

        // Direct 106-bit DD evaluation of sum_{j=0}^{n-1} x[j] * a^{-j} * w^{j*k}
        let a_re = Dd::from_f64(a.re);
        let a_im = Dd::from_f64(a.im);
        let a_norm2 = a_re.mul(a_re).add(a_im.mul(a_im));
        let a_inv_re = a_re.div(a_norm2);
        let a_inv_im = a_im.neg().div(a_norm2);
        let w_re = Dd::from_f64(w.re);
        let w_im = Dd::from_f64(w.im);

        let mut oracle = Vec::with_capacity(m);
        let mut wk_re = Dd::ONE;
        let mut wk_im = Dd::ZERO;

        for _k in 0..m {
            let mut acc_re = Dd::ZERO;
            let mut acc_im = Dd::ZERO;
            let mut step_re = a_inv_re.mul(wk_re).sub(a_inv_im.mul(wk_im));
            let mut step_im = a_inv_re.mul(wk_im).add(a_inv_im.mul(wk_re));
            let mut pow_re = Dd::ONE;
            let mut pow_im = Dd::ZERO;

            for xj in &x {
                let xr = Dd::from_f64(xj.re);
                let xi = Dd::from_f64(xj.im);
                acc_re = acc_re.add(xr.mul(pow_re).sub(xi.mul(pow_im)));
                acc_im = acc_im.add(xr.mul(pow_im).add(xi.mul(pow_re)));

                let nr = pow_re.mul(step_re).sub(pow_im.mul(step_im));
                let ni = pow_re.mul(step_im).add(pow_im.mul(step_re));
                pow_re = nr;
                pow_im = ni;
            }

            let _ = (&mut step_re, &mut step_im);
            oracle.push(Complex64::new(acc_re.to_f64(), acc_im.to_f64()));

            let nwk_re = wk_re.mul(w_re).sub(wk_im.mul(w_im));
            let nwk_im = wk_re.mul(w_im).add(wk_im.mul(w_re));
            wk_re = nwk_re;
            wk_im = nwk_im;
        }

        let (l2, linf) = rel_errors_c64(&got, &oracle);
        assert!(
            l2 < 1e-12 && linf < 1e-12,
            "CZT spiral ({n}->{m}) vs DD oracle: l2={l2:.3e}, linf={linf:.3e}"
        );
    }

    // 4. 1D, 2D, and 3D NUFFT Types 1, 2, & 3 vs exact 106-bit DD non-uniform DFT oracles
    //    across tol in {1e-3, 1e-6, 1e-9, 1e-12} and oversample in {1.25, 2.0}.
    let n1 = 32usize;
    let m1 = 47usize;
    let x1: Vec<f64> = rand_real64(m1, 0x10FF_0001)
        .into_iter()
        .map(|v| v * std::f64::consts::TAU)
        .collect();
    let c1 = rand_complex64(m1, 0x10FF_0002);
    let f1_in = rand_complex64(n1, 0x10FF_0003);
    let modes1 = nufft_mode_indices(n1);

    let oracle_1d_t1: Vec<Complex64> = modes1
        .iter()
        .map(|&k| {
            let mut ar = Dd::ZERO;
            let mut ai = Dd::ZERO;
            let k_dd = Dd::from_f64(k as f64);

            for (&xj, cj) in x1.iter().zip(&c1) {
                let (c, s) = dd_cis(k_dd.mul(Dd::from_f64(xj)).neg());
                let cr = Dd::from_f64(cj.re);
                let ci = Dd::from_f64(cj.im);
                ar = ar.add(cr.mul(c).sub(ci.mul(s)));
                ai = ai.add(cr.mul(s).add(ci.mul(c)));
            }

            Complex64::new(ar.to_f64(), ai.to_f64())
        })
        .collect();

    let oracle_1d_t2: Vec<Complex64> = x1
        .iter()
        .map(|&xj| {
            let mut ar = Dd::ZERO;
            let mut ai = Dd::ZERO;
            let x_dd = Dd::from_f64(xj);

            for (&k, fk) in modes1.iter().zip(&f1_in) {
                let (c, s) = dd_cis(Dd::from_f64(k as f64).mul(x_dd));
                let fr = Dd::from_f64(fk.re);
                let fi = Dd::from_f64(fk.im);
                ar = ar.add(fr.mul(c).sub(fi.mul(s)));
                ai = ai.add(fr.mul(s).add(fi.mul(c)));
            }

            Complex64::new(ar.to_f64(), ai.to_f64())
        })
        .collect();

    for &os in &[1.25_f64, 2.0_f64] {
        for &tol in &[1e-3_f64, 1e-6, 1e-9, 1e-12] {
            let opts = NufftOptions::new(tol).with_oversample(os);
            let plan = NufftPlan1D::<f64>::new(n1, opts).unwrap();

            let got_t1 = plan.type1(&x1, &c1, Direction::Forward).unwrap();
            let (e1, _) = rel_errors_c64(&got_t1, &oracle_1d_t1);
            assert!(
                e1 < 10.0 * tol,
                "1D NUFFT T1 os={os} tol={tol:e}: err={e1:.3e}"
            );

            let got_t2 = plan.type2(&x1, &f1_in, Direction::Inverse).unwrap();
            let (e2, _) = rel_errors_c64(&got_t2, &oracle_1d_t2);
            assert!(
                e2 < 10.0 * tol,
                "1D NUFFT T2 os={os} tol={tol:e}: err={e2:.3e}"
            );

            // Adjointness: <Type1_fwd(c), f> == <c, Type2_inv(f)>
            let lhs: Complex64 = got_t1
                .iter()
                .zip(&f1_in)
                .map(|(a, b)| *a * b.conj())
                .fold(Complex64::ZERO, |acc, z| acc + z);
            let rhs: Complex64 = c1
                .iter()
                .zip(&got_t2)
                .map(|(a, b)| *a * b.conj())
                .fold(Complex64::ZERO, |acc, z| acc + z);
            let adj_err = (lhs - rhs).norm() / lhs.norm().max(1e-30);
            assert!(
                adj_err < 10.0 * tol,
                "1D NUFFT adjointness os={os} tol={tol:e}: err={adj_err:.3e}"
            );
        }
    }

    // 1D Type 3 vs 106-bit DD oracle
    let s1: Vec<f64> = rand_real64(25, 0x10FF_0004)
        .into_iter()
        .map(|v| v * 14.0)
        .collect();
    let oracle_1d_t3: Vec<Complex64> = s1
        .iter()
        .map(|&sk| {
            let mut ar = Dd::ZERO;
            let mut ai = Dd::ZERO;
            let s_dd = Dd::from_f64(sk);

            for (&xj, cj) in x1.iter().zip(&c1) {
                let (c, s) = dd_cis(s_dd.mul(Dd::from_f64(xj)).neg());
                let cr = Dd::from_f64(cj.re);
                let ci = Dd::from_f64(cj.im);
                ar = ar.add(cr.mul(c).sub(ci.mul(s)));
                ai = ai.add(cr.mul(s).add(ci.mul(c)));
            }

            Complex64::new(ar.to_f64(), ai.to_f64())
        })
        .collect();
    let got_1d_t3 = nufft1d3(&x1, &c1, &s1, Direction::Forward, 1e-12).unwrap();
    assert!(rel_errors_c64(&got_1d_t3, &oracle_1d_t3).0 < 1e-11);

    // 2D NUFFT Types 1, 2, & 3 vs 106-bit DD oracle
    let (n2_0, n2_1, m2) = (10usize, 8usize, 31usize);
    let x2: Vec<f64> = rand_real64(m2, 0x20FF_0001)
        .into_iter()
        .map(|v| v * std::f64::consts::TAU)
        .collect();
    let y2: Vec<f64> = rand_real64(m2, 0x20FF_0002)
        .into_iter()
        .map(|v| v * std::f64::consts::TAU)
        .collect();
    let c2 = rand_complex64(m2, 0x20FF_0003);
    let f2_in = rand_complex64(n2_0 * n2_1, 0x20FF_0004);
    let m2_0 = nufft_mode_indices(n2_0);
    let m2_1 = nufft_mode_indices(n2_1);

    let mut oracle_2d_t1 = Vec::with_capacity(n2_0 * n2_1);
    for &k0 in &m2_0 {
        for &k1 in &m2_1 {
            let mut ar = Dd::ZERO;
            let mut ai = Dd::ZERO;
            let k0d = Dd::from_f64(k0 as f64);
            let k1d = Dd::from_f64(k1 as f64);

            for j in 0..m2 {
                let phase = k0d
                    .mul(Dd::from_f64(x2[j]))
                    .add(k1d.mul(Dd::from_f64(y2[j])))
                    .neg();
                let (c, s) = dd_cis(phase);
                let cr = Dd::from_f64(c2[j].re);
                let ci = Dd::from_f64(c2[j].im);
                ar = ar.add(cr.mul(c).sub(ci.mul(s)));
                ai = ai.add(cr.mul(s).add(ci.mul(c)));
            }

            oracle_2d_t1.push(Complex64::new(ar.to_f64(), ai.to_f64()));
        }
    }

    let plan2 = NufftPlan2D::<f64>::new(n2_0, n2_1, NufftOptions::new(1e-12)).unwrap();
    let got_2d_t1 = plan2.type1(&x2, &y2, &c2, Direction::Forward).unwrap();
    assert!(rel_errors_c64(&got_2d_t1, &oracle_2d_t1).0 < 1e-11);

    let got_2d_t2 = plan2.type2(&x2, &y2, &f2_in, Direction::Inverse).unwrap();
    let lhs2: Complex64 = got_2d_t1
        .iter()
        .zip(&f2_in)
        .map(|(a, b)| *a * b.conj())
        .fold(Complex64::ZERO, |acc, z| acc + z);
    let rhs2: Complex64 = c2
        .iter()
        .zip(&got_2d_t2)
        .map(|(a, b)| *a * b.conj())
        .fold(Complex64::ZERO, |acc, z| acc + z);
    assert!((lhs2 - rhs2).norm() / lhs2.norm().max(1e-30) < 1e-11);

    let s2: Vec<f64> = rand_real64(15, 0x20FF_0005)
        .into_iter()
        .map(|v| v * 8.0)
        .collect();
    let t2: Vec<f64> = rand_real64(15, 0x20FF_0006)
        .into_iter()
        .map(|v| v * 8.0)
        .collect();
    let oracle_2d_t3: Vec<Complex64> = (0..15)
        .map(|k| {
            let mut ar = Dd::ZERO;
            let mut ai = Dd::ZERO;
            let sd = Dd::from_f64(s2[k]);
            let td = Dd::from_f64(t2[k]);

            for j in 0..m2 {
                let phase = sd
                    .mul(Dd::from_f64(x2[j]))
                    .add(td.mul(Dd::from_f64(y2[j])))
                    .neg();
                let (c, s) = dd_cis(phase);
                let cr = Dd::from_f64(c2[j].re);
                let ci = Dd::from_f64(c2[j].im);
                ar = ar.add(cr.mul(c).sub(ci.mul(s)));
                ai = ai.add(cr.mul(s).add(ci.mul(c)));
            }

            Complex64::new(ar.to_f64(), ai.to_f64())
        })
        .collect();
    let got_2d_t3 = nufft2d3(&x2, &y2, &c2, &s2, &t2, Direction::Forward, 1e-12).unwrap();
    assert!(rel_errors_c64(&got_2d_t3, &oracle_2d_t3).0 < 1e-11);

    // 3D NUFFT Types 1, 2, & 3 vs 106-bit DD oracle
    let (n3_0, n3_1, n3_2, m3) = (6usize, 5usize, 4usize, 23usize);
    let x3: Vec<f64> = rand_real64(m3, 0x30FF_0001)
        .into_iter()
        .map(|v| v * std::f64::consts::TAU)
        .collect();
    let y3: Vec<f64> = rand_real64(m3, 0x30FF_0002)
        .into_iter()
        .map(|v| v * std::f64::consts::TAU)
        .collect();
    let z3: Vec<f64> = rand_real64(m3, 0x30FF_0003)
        .into_iter()
        .map(|v| v * std::f64::consts::TAU)
        .collect();
    let c3 = rand_complex64(m3, 0x30FF_0004);
    let f3_in = rand_complex64(n3_0 * n3_1 * n3_2, 0x30FF_0005);
    let m3_0 = nufft_mode_indices(n3_0);
    let m3_1 = nufft_mode_indices(n3_1);
    let m3_2 = nufft_mode_indices(n3_2);

    let mut oracle_3d_t1 = Vec::with_capacity(n3_0 * n3_1 * n3_2);
    for &k0 in &m3_0 {
        for &k1 in &m3_1 {
            for &k2 in &m3_2 {
                let mut ar = Dd::ZERO;
                let mut ai = Dd::ZERO;
                let k0d = Dd::from_f64(k0 as f64);
                let k1d = Dd::from_f64(k1 as f64);
                let k2d = Dd::from_f64(k2 as f64);

                for j in 0..m3 {
                    let phase = k0d
                        .mul(Dd::from_f64(x3[j]))
                        .add(k1d.mul(Dd::from_f64(y3[j])))
                        .add(k2d.mul(Dd::from_f64(z3[j])))
                        .neg();
                    let (c, s) = dd_cis(phase);
                    let cr = Dd::from_f64(c3[j].re);
                    let ci = Dd::from_f64(c3[j].im);
                    ar = ar.add(cr.mul(c).sub(ci.mul(s)));
                    ai = ai.add(cr.mul(s).add(ci.mul(c)));
                }

                oracle_3d_t1.push(Complex64::new(ar.to_f64(), ai.to_f64()));
            }
        }
    }

    let plan3 = NufftPlan3D::<f64>::new(n3_0, n3_1, n3_2, NufftOptions::new(1e-12)).unwrap();
    let got_3d_t1 = plan3.type1(&x3, &y3, &z3, &c3, Direction::Forward).unwrap();
    assert!(rel_errors_c64(&got_3d_t1, &oracle_3d_t1).0 < 1e-11);

    let got_3d_t2 = plan3
        .type2(&x3, &y3, &z3, &f3_in, Direction::Inverse)
        .unwrap();
    let lhs3: Complex64 = got_3d_t1
        .iter()
        .zip(&f3_in)
        .map(|(a, b)| *a * b.conj())
        .fold(Complex64::ZERO, |acc, z| acc + z);
    let rhs3: Complex64 = c3
        .iter()
        .zip(&got_3d_t2)
        .map(|(a, b)| *a * b.conj())
        .fold(Complex64::ZERO, |acc, z| acc + z);
    assert!((lhs3 - rhs3).norm() / lhs3.norm().max(1e-30) < 1e-11);

    let s3: Vec<f64> = rand_real64(11, 0x30FF_0006)
        .into_iter()
        .map(|v| v * 5.0)
        .collect();
    let t3: Vec<f64> = rand_real64(11, 0x30FF_0007)
        .into_iter()
        .map(|v| v * 5.0)
        .collect();
    let u3: Vec<f64> = rand_real64(11, 0x30FF_0008)
        .into_iter()
        .map(|v| v * 5.0)
        .collect();
    let oracle_3d_t3: Vec<Complex64> = (0..11)
        .map(|k| {
            let mut ar = Dd::ZERO;
            let mut ai = Dd::ZERO;
            let sd = Dd::from_f64(s3[k]);
            let td = Dd::from_f64(t3[k]);
            let ud = Dd::from_f64(u3[k]);

            for j in 0..m3 {
                let phase = sd
                    .mul(Dd::from_f64(x3[j]))
                    .add(td.mul(Dd::from_f64(y3[j])))
                    .add(ud.mul(Dd::from_f64(z3[j])))
                    .neg();
                let (c, s) = dd_cis(phase);
                let cr = Dd::from_f64(c3[j].re);
                let ci = Dd::from_f64(c3[j].im);
                ar = ar.add(cr.mul(c).sub(ci.mul(s)));
                ai = ai.add(cr.mul(s).add(ci.mul(c)));
            }

            Complex64::new(ar.to_f64(), ai.to_f64())
        })
        .collect();
    let got_3d_t3 = nufft3d3(&x3, &y3, &z3, &c3, &s3, &t3, &u3, Direction::Forward, 1e-12).unwrap();
    assert!(rel_errors_c64(&got_3d_t3, &oracle_3d_t3).0 < 1e-11);
}

#[cfg(feature = "metal")]
#[test]
fn ergun_metal_fp32_and_double_single() {
    let require_metal = std::env::var("FURRIER_REQUIRE_METAL").ok().as_deref() == Some("1");
    if MetalContext::global().is_none() {
        assert!(
            !require_metal,
            "FURRIER_REQUIRE_METAL=1 is set, but MetalContext::global() is unavailable"
        );
        return;
    }

    let mut ws = MetalWorkspace::new().unwrap();

    // 1. Metal FP32 across mixed-radix SRAM (49, 343, 1000), XOR-swizzled radix-4/8 SRAM
    //    (64, 512, 1024, 2048, 4096), multi-stage Stockham (8192), GPU 4-step composites
    //    (77, 143), and Bluestein prime (127).
    for &n in &[
        49usize, 64, 77, 127, 143, 343, 512, 1000, 1024, 2048, 4096, 8192,
    ] {
        let plan = MetalFftPlan::<f32>::new(n).unwrap();

        for dir in [Direction::Forward, Direction::Inverse] {
            let report = verify_ergun_1d(n, dir, |inp| {
                let mut buf: Vec<Complex32> = inp
                    .iter()
                    .map(|z| Complex32::new(z.re as f32, z.im as f32))
                    .collect();
                match dir {
                    Direction::Forward => plan.forward_in_place_with(&mut buf, &mut ws).unwrap(),
                    Direction::Inverse => plan.inverse_in_place_with(&mut buf, &mut ws).unwrap(),
                }
                buf.into_iter()
                    .map(|z| Complex64::new(z.re as f64, z.im as f64))
                    .collect()
            });

            assert!(
                report.max_err() < 5e-4,
                "Ergün Metal FP32 failed N={n} {dir:?}: {report:?}"
            );
        }
    }

    // 2. Metal Double-Single (~48-bit precision) — XOR-swizzled SRAM (up to 2048), Stockham
    //    (4096, 8192), radix-7/8, 4-step composites, and Bluestein!
    for &n in &[49usize, 64, 77, 127, 143, 256, 343, 1024, 2048, 4096, 8192] {
        let plan = MetalFftPlan::<f64>::new(n).unwrap();

        for dir in [Direction::Forward, Direction::Inverse] {
            let report = verify_ergun_1d(n, dir, |inp| {
                let mut buf = inp.to_vec();
                match dir {
                    Direction::Forward => plan.forward_in_place_with(&mut buf, &mut ws).unwrap(),
                    Direction::Inverse => plan.inverse_in_place_with(&mut buf, &mut ws).unwrap(),
                }
                buf
            });

            assert!(
                report.max_err() < 1e-10,
                "Ergün Metal DS failed N={n} {dir:?}: {report:?}"
            );
        }
    }

    // 3. Metal 2D FP32 & Double-Single (complex + real-to-complex, including radix-7 shape)
    for &(rows, cols) in &[(64usize, 32usize), (49, 14)] {
        let plan2d = MetalFftPlan2D::<f32>::new(rows, cols).unwrap();
        let report2d = verify_ergun_2d(rows, cols, Direction::Forward, |inp| {
            let mut buf: Vec<Complex32> = inp
                .iter()
                .map(|z| Complex32::new(z.re as f32, z.im as f32))
                .collect();
            plan2d.forward_in_place_with(&mut buf, &mut ws).unwrap();
            buf.into_iter()
                .map(|z| Complex64::new(z.re as f64, z.im as f64))
                .collect()
        });
        assert!(
            report2d.max_err() < 5e-4,
            "Ergün Metal 2D FP32 failed {rows}x{cols}: {report2d:?}"
        );

        let plan2d_ds = MetalFftPlan2D::<f64>::new(rows, cols).unwrap();
        let report2d_ds = verify_ergun_2d(rows, cols, Direction::Forward, |inp| {
            let mut buf = inp.to_vec();
            plan2d_ds.forward_in_place_with(&mut buf, &mut ws).unwrap();
            buf
        });
        assert!(
            report2d_ds.max_err() < 1e-10,
            "Ergün Metal 2D DS failed {rows}x{cols}: {report2d_ds:?}"
        );

        // 2D Double-Single RFFT vs CPU f64 + round-trip
        let r2d_gpu = MetalRfftPlan2D::<f64>::new(rows, cols).unwrap();
        let r2d_cpu = RfftPlan2D::<f64>::new(rows, cols).unwrap();
        let x2 = rand_real64(rows * cols, 0x2D64_0001 ^ ((rows * cols) as u64));

        let gpu_spec = r2d_gpu.forward(&x2).unwrap();
        let cpu_spec = r2d_cpu.forward(&x2).unwrap();
        let (l2, _) = rel_errors_c64(&gpu_spec, &cpu_spec);
        assert!(
            l2 < 1e-11,
            "MetalRfftPlan2D<f64> fwd {rows}x{cols}: {l2:.3e}"
        );

        let back = r2d_gpu.inverse_normalized(&gpu_spec).unwrap();
        let (rt_l2, _) = rel_errors_f64(&back, &x2);
        assert!(
            rt_l2 < 1e-11,
            "MetalRfftPlan2D<f64> rt {rows}x{cols}: {rt_l2:.3e}"
        );
    }

    // 4. Metal FP32 & Double-Single RFFT (including fused SRAM 2048/4096 and Stockham 8192)
    for &n in &[64usize, 1024, 2048, 4096, 8192] {
        let gpu32 = MetalRfftPlan::<f32>::new(n).unwrap();
        let cpu64 = RfftPlan::<f64>::new(n).unwrap();
        let x64 = rand_real64(n, 0xA991_E32C ^ (n as u64));
        let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();

        let gpu_spec = gpu32.forward(&x32).unwrap();
        let cpu_spec = cpu64.forward(&x64).unwrap();
        let (l2, _) = rel_errors_c32_vs_c64(&gpu_spec, &cpu_spec);
        assert!(l2 < 5e-5, "MetalRfftPlan<f32> fwd N={n}: {l2:.3e}");

        let back = gpu32.inverse_normalized(&gpu_spec).unwrap();
        let back64: Vec<f64> = back.iter().map(|&v| v as f64).collect();
        let (rt_l2, _) = rel_errors_f64(&back64, &x64);
        assert!(
            rt_l2 < 5e-5,
            "MetalRfftPlan<f32> round-trip N={n}: {rt_l2:.3e}"
        );
    }

    for &n in &[49usize, 64, 77, 127, 1024, 2048, 4096] {
        let gpu = MetalRfftPlan::<f64>::new(n).unwrap();
        let cpu = RfftPlan::<f64>::new(n).unwrap();
        let x = rand_real64(n, 0xA991_E51C ^ (n as u64));

        let gpu_spec = gpu.forward(&x).unwrap();
        let cpu_spec = cpu.forward(&x).unwrap();
        let (l2, _) = rel_errors_c64(&gpu_spec, &cpu_spec);
        assert!(l2 < 1e-11, "MetalRfftPlan<f64> fwd N={n}: {l2:.3e}");

        let back = gpu.inverse_normalized(&gpu_spec).unwrap();
        let (rt_l2, _) = rel_errors_f64(&back, &x);
        assert!(
            rt_l2 < 1e-11,
            "MetalRfftPlan<f64> round-trip N={n}: {rt_l2:.3e}"
        );
    }

    // 5. Metal 3D C2C (FP32 & DS Ergün) + 3D RFFT (DS vs CPU)
    let (d0, d1, d2) = (8usize, 12usize, 16usize);
    let plan3d_32 = MetalFftPlan3D::<f32>::new(d0, d1, d2).unwrap();
    let report3d_32 = verify_ergun_3d(d0, d1, d2, Direction::Forward, |inp| {
        let mut buf: Vec<Complex32> = inp
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        plan3d_32
            .process_batch_with(
                &mut buf,
                Direction::Forward,
                Normalization::Unnormalized,
                &mut ws,
            )
            .unwrap();
        buf.into_iter()
            .map(|z| Complex64::new(z.re as f64, z.im as f64))
            .collect()
    });
    assert!(
        report3d_32.max_err() < 5e-4,
        "Ergün Metal 3D FP32 failed: {report3d_32:?}"
    );

    let plan3d_64 = MetalFftPlan3D::<f64>::new(d0, d1, d2).unwrap();
    let report3d_64 = verify_ergun_3d(d0, d1, d2, Direction::Forward, |inp| {
        let mut buf = inp.to_vec();
        plan3d_64
            .process_batch_with(
                &mut buf,
                Direction::Forward,
                Normalization::Unnormalized,
                &mut ws,
            )
            .unwrap();
        buf
    });
    assert!(
        report3d_64.max_err() < 1e-10,
        "Ergün Metal 3D DS failed: {report3d_64:?}"
    );

    let r3d_gpu = MetalRfftPlan3D::<f64>::new(d0, d1, d2).unwrap();
    let r3d_cpu = RfftPlan3D::<f64>::new(d0, d1, d2).unwrap();
    let rx3 = rand_real64(d0 * d1 * d2, 0x3D64_0001);
    let r3d_spec = r3d_gpu.forward(&rx3).unwrap();
    let r3d_ref = r3d_cpu.forward(&rx3).unwrap();
    assert!(rel_errors_c64(&r3d_spec, &r3d_ref).0 < 1e-11);

    let r3d_back = r3d_gpu.inverse_normalized(&r3d_spec).unwrap();
    assert!(rel_errors_f64(&r3d_back, &rx3).0 < 1e-11);

    // 6. Metal DCT/DST Types I-IV (DS) vs 106-bit DD oracle
    for &n in &[16usize, 21] {
        let x = rand_real64(n, 0xDC70_6400 ^ (n as u64));

        for ty in [
            DctType::Type1,
            DctType::Type2,
            DctType::Type3,
            DctType::Type4,
        ] {
            let oracle = dd_reference_dct(&x, ty);
            let got = MetalDctPlan::<f64>::new(n, ty, DctNorm::Unnormalized)
                .unwrap()
                .process(&x)
                .unwrap();
            assert!(
                rel_errors_f64(&got, &oracle).0 < 1e-11,
                "MetalDctPlan<f64> {ty:?} N={n} mismatch"
            );
        }

        for ty in [
            DstType::Type1,
            DstType::Type2,
            DstType::Type3,
            DstType::Type4,
        ] {
            let oracle = dd_reference_dst(&x, ty);
            let got = MetalDstPlan::<f64>::new(n, ty, DctNorm::Unnormalized)
                .unwrap()
                .process(&x)
                .unwrap();
            assert!(
                rel_errors_f64(&got, &oracle).0 < 1e-11,
                "MetalDstPlan<f64> {ty:?} N={n} mismatch"
            );
        }
    }

    // 7. MetalFftGraph with automatic liveness-interval transient aliasing (FP32 8192 & DS 4096)
    let ctx = MetalContext::global().unwrap();

    let n_g32 = 8192usize;
    let plan_g32 = MetalFftPlan::<f32>::new(n_g32).unwrap();
    let mut buf_a = ctx.alloc_shared::<[f32; 2]>(n_g32).unwrap();
    let mut buf_b = ctx.alloc_shared::<[f32; 2]>(n_g32).unwrap();

    let report_graph = verify_ergun_1d(n_g32, Direction::Forward, |inp| {
        {
            let slice = buf_a.as_mut_slice::<[f32; 2]>(n_g32);
            for (dst, z) in slice.iter_mut().zip(inp) {
                *dst = [z.re as f32, z.im as f32];
            }
            buf_b.as_mut_slice::<[f32; 2]>(n_g32).fill([0.0, 0.0]);
        }

        let mut graph_alias = MetalFftGraph::new().unwrap();
        plan_g32
            .encode_shared(
                &buf_a,
                GraphScratch::Auto,
                1,
                Direction::Forward,
                Normalization::Unnormalized,
                &mut graph_alias,
            )
            .unwrap();
        plan_g32
            .encode_shared(
                &buf_b,
                GraphScratch::Auto,
                1,
                Direction::Forward,
                Normalization::Unnormalized,
                &mut graph_alias,
            )
            .unwrap();

        let mem_plan = graph_alias.transient_memory_plan();
        assert!(
            mem_plan.savings_bytes() > 0,
            "Expected MetalFftGraph to alias non-overlapping Stockham scratch buffers"
        );

        // SAFETY: CPU slices are dropped above before executing the GPU graph.
        unsafe { graph_alias.execute_with_workspace(&mut ws).unwrap() };

        buf_a
            .as_slice::<[f32; 2]>(n_g32)
            .iter()
            .map(|&[r, i]| Complex64::new(r as f64, i as f64))
            .collect()
    });
    assert!(
        report_graph.max_err() < 5e-4,
        "Ergün MetalFftGraph FP32 aliased failed: {report_graph:?}"
    );
}

// ============================================================================
// 6. Pathological & RF/EDA Stress Signals
// ============================================================================

#[test]
fn stress_rf_120db_dynamic_range_two_tone_and_extreme_scales() {
    // 1. 120 dB dynamic range two-tone (1.0 V carrier + 1e-6 V spur): exact recovery in f64
    let n = 4096usize;
    let k_big = 73usize;
    let k_small = 211usize;
    let a_big = 1.0_f64;
    let a_small = 1e-6_f64;

    let sig: Vec<f64> = (0..n)
        .map(|j| {
            let p1 = 2.0 * ((k_big * j) % n) as f64 / (n as f64);
            let p2 = 2.0 * ((k_small * j) % n) as f64 / (n as f64);
            a_big * p1.sin_cos_pi().1 + a_small * p2.sin_cos_pi().1
        })
        .collect();

    let rfft = RfftPlan::<f64>::new(n).unwrap();
    let spec = rfft.forward(&sig).unwrap();
    let mag_big = 2.0 * spec[k_big].norm() / (n as f64);
    let mag_small = 2.0 * spec[k_small].norm() / (n as f64);

    assert!((mag_big - a_big).abs() < 1e-13);
    assert!(
        (mag_small - a_small).abs() / a_small < 1e-7,
        "120 dB spur corrupted: got {mag_small:.6e}, expected {a_small:.6e}"
    );

    // Noise floor outside the two tones must remain < -260 dBc
    let max_floor = spec
        .iter()
        .enumerate()
        .filter(|&(k, _)| k != k_big && k != k_small)
        .map(|(_, z)| 2.0 * z.norm() / (n as f64))
        .fold(0.0_f64, f64::max);
    assert!(
        max_floor < 1e-13,
        "spurious floor too high: {max_floor:.3e}"
    );

    // 2. Extreme scaling (1e-100 and 1e+100) must not underflow/overflow or lose relative accuracy
    let base = rand_complex64(512, 0xDEAD_BEEF);
    let plan = FftPlan::<f64>::new(512).unwrap();
    let mut ref_out = base.clone();
    plan.forward_in_place(&mut ref_out).unwrap();

    for &scale in &[1e-100_f64, 1e100_f64] {
        let mut scaled: Vec<Complex64> = base.iter().map(|z| *z * scale).collect();
        plan.forward_in_place(&mut scaled).unwrap();

        let unscaled: Vec<Complex64> = scaled.iter().map(|z| *z / scale).collect();
        let (l2, _) = rel_errors_c64(&unscaled, &ref_out);
        assert!(l2 < 1e-14, "scale {scale:e} relative error: {l2:.3e}");
    }

    // 3. Alternating Nyquist (-1)^n -> delta at N/2
    let nyq: Vec<Complex64> = (0..1024)
        .map(|j| Complex64::new(if j % 2 == 0 { 1.0 } else { -1.0 }, 0.0))
        .collect();
    let plan1024 = FftPlan::<f64>::new(1024).unwrap();
    let mut nyq_out = nyq;
    plan1024.forward_in_place(&mut nyq_out).unwrap();

    assert!((nyq_out[512].re - 1024.0).abs() < 1e-11);
    for (k, z) in nyq_out.iter().enumerate() {
        if k != 512 {
            assert!(z.norm() < 1e-11, "Nyquist leakage at bin {k}: {}", z.norm());
        }
    }
}

/// Large-N Ergün stress test (`N = 1_048_576` and `16381` prime) — run in release mode:
/// `cargo test --release --test ergun_accuracy -- --ignored`
#[test]
#[ignore]
fn ergun_large_n_1m_and_prime_16381() {
    for &n in &[16_381usize, 262_144, 1_048_576] {
        let plan = FftPlan::<f64>::new(n).unwrap();
        let mut mem = MemBuffer::new(plan.scratch_req());

        let report = verify_ergun_1d(n, Direction::Forward, |inp| {
            let mut buf = inp.to_vec();
            plan.forward_with_stack(&mut buf, MemStack::new(&mut mem))
                .unwrap();
            buf
        });

        assert!(
            report.max_err() < 5e-12,
            "Large-N Ergün failed N={n}: {report:?}"
        );
    }
}

// ============================================================================
// 7. Adversarial IEEE-754, Extreme Parameters, and Algebraic Spectral Identities
// ============================================================================

#[test]
fn adversarial_ieee754_and_boundary_cases() {
    // 1. N = 1 across 1D/2D/3D C2C and R2C
    assert_eq!(
        fft(&[Complex64::new(3.5, -2.25)]).unwrap(),
        vec![Complex64::new(3.5, -2.25)]
    );
    assert_eq!(rfft(&[3.5_f64]).unwrap(), vec![Complex64::new(3.5, 0.0)]);

    let mut one2d = [Complex64::new(-1.25, 4.0)];
    FftPlan2D::<f64>::new(1, 1)
        .unwrap()
        .forward_in_place(&mut one2d)
        .unwrap();
    assert_eq!(one2d[0], Complex64::new(-1.25, 4.0));

    let mut one3d = [Complex64::new(2.0, -7.0)];
    FftPlan3D::<f64>::new(1, 1, 1)
        .unwrap()
        .forward_in_place(&mut one3d)
        .unwrap();
    assert_eq!(one3d[0], Complex64::new(2.0, -7.0));

    // 2. All zeros and signed -0.0 stay strictly finite and zero
    for &n in &[7usize, 16, 49, 64, 127] {
        let zeros = vec![Complex64::new(-0.0, -0.0); n];
        let out = fft(&zeros).unwrap();
        assert!(out.iter().all(|z| z.re == 0.0 && z.im == 0.0));

        let r_out = rfft(&vec![-0.0_f64; n]).unwrap();
        assert!(r_out.iter().all(|z| z.re == 0.0 && z.im == 0.0));
    }

    // 3. Subnormal numbers preserve linearity without NaN
    for &n in &[7usize, 64] {
        let sub = f64::MIN_POSITIVE * 1e-6;
        let inp: Vec<Complex64> = (0..n)
            .map(|k| Complex64::new(if k % 2 == 0 { sub } else { -sub }, 0.0))
            .collect();

        let out = fft(&inp).unwrap();
        assert!(out.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    }

    // 4. NaN and +/-Inf inputs propagate cleanly without panics (including NEON N=64 path)
    for &n in &[7usize, 16, 64, 127] {
        for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut buf = vec![Complex64::ONE; n];
            buf[n / 2] = Complex64::new(bad, 0.0);

            FftPlan::<f64>::new(n)
                .unwrap()
                .forward_in_place(&mut buf)
                .unwrap();

            assert!(buf.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()));
        }
    }

    // 5. Validation error paths
    assert_eq!(FftPlan::<f64>::new(0).unwrap_err(), FftError::ZeroLength);
    assert!(fftfreq_hz::<f64>(16, 0.0).is_err());
    assert!(fftfreq_hz::<f64>(16, -1.0).is_err());
    assert!(rfftfreq_hz::<f64>(16, f64::NAN).is_err());

    #[cfg(feature = "spectral")]
    {
        // 6. Extreme Kaiser beta (would overflow naive I0(beta) > f64::MAX for beta > 709!)
        for &beta in &[100.0_f64, 750.0, 1000.0] {
            let win = WindowCoefficients::<f64>::generate(
                Window::Kaiser(beta),
                128,
                WindowSymmetry::Symmetric,
            )
            .unwrap();

            assert!(
                win.as_slice()
                    .iter()
                    .all(|&w| w.is_finite() && (0.0..=1.000_000_1).contains(&w)),
                "Kaiser({beta}) produced non-finite or out-of-range sample"
            );
            assert!(win.as_slice()[63] > 0.9);
        }

        // 7. Extreme Dolph-Chebyshev attenuation stays finite and normalized
        let cheb = WindowCoefficients::<f64>::generate(
            Window::DolphChebyshev(200.0),
            65,
            WindowSymmetry::Symmetric,
        )
        .unwrap();

        assert!(cheb.as_slice().iter().all(|&w| w.is_finite()));
        let peak = cheb.as_slice().iter().copied().fold(0.0_f64, f64::max);
        assert!((peak - 1.0).abs() < 1e-12);

        // 8. Reinsch Goertzel accuracy near DC and near Nyquist vs 106-bit double-double DFT
        let n = 2048usize;
        let x = rand_real64(n, 0x60E7_2E10);
        let n_dd = Dd::from_u64(n as u64);

        for &bin in &[1e-4_f64, (n as f64) * 0.5 - 1e-4] {
            let got = goertzel(&x, bin).unwrap();
            let bin_dd = Dd::from_f64(bin);
            let mut acc_re = Dd::ZERO;
            let mut acc_im = Dd::ZERO;

            for (j, &xj) in x.iter().enumerate() {
                let arg = Dd::from_u64(2 * j as u64).mul(bin_dd).div(n_dd);
                let (s, c) = dd_sin_cos_pi(arg);
                let xdd = Dd::from_f64(xj);
                acc_re = acc_re.add(xdd.mul(c));
                acc_im = acc_im.sub(xdd.mul(s));
            }

            let exact = Complex64::new(acc_re.to_f64(), acc_im.to_f64());
            let rel = (got - exact).norm() / exact.norm().max(1e-30);
            assert!(
                rel < 1e-10,
                "Reinsch Goertzel lost precision at bin={bin}: rel={rel:.3e}"
            );
        }

        // 9. Non-monotonic timestamps rejected in Filon quadrature and resampling
        assert!(fourier_tone(&[0.0, 2.0, 1.0], &[1.0, 2.0, 3.0], 1.0, true).is_err());
        assert!(FilonHarmonicPlan::new(&[0.0, 1.0, 0.5], 1.0, 3).is_err());
        assert!(resample_uniform(&[0.0, 2.0, 1.0], &[1.0, 2.0, 3.0], 0.0, 2.0, 4).is_err());
    }
}

#[cfg(feature = "spectral")]
#[test]
fn algebraic_spectral_identities() {
    // 1. 1D & 2D Convolution theorem & FftConvolver
    let a = rand_real64(53, 0xC040_1D01);
    let b = rand_real64(29, 0xC040_1D02);

    let mut naive = vec![0.0_f64; a.len() + b.len() - 1];
    for (i, &ai) in a.iter().enumerate() {
        for (j, &bj) in b.iter().enumerate() {
            naive[i + j] += ai * bj;
        }
    }

    let got_fft = convolve_fft(&a, &b, ConvolveMode::Full).unwrap();
    assert!(rel_errors_f64(&got_fft, &naive).0 < 1e-13);

    let conv = FftConvolver::<f64>::new(&b, None).unwrap();
    let got_plan = conv.convolve(&a, ConvolveMode::Full).unwrap();
    assert!(rel_errors_f64(&got_plan, &naive).0 < 1e-13);

    // 2D full convolution vs naive O(N^4)
    let (ar, ac) = (7usize, 9usize);
    let (br, bc) = (4usize, 5usize);
    let a2 = rand_real64(ar * ac, 0xC040_2D01);
    let b2 = rand_real64(br * bc, 0xC040_2D02);
    let (or, oc) = (ar + br - 1, ac + bc - 1);

    let mut naive2 = vec![0.0_f64; or * oc];
    for r in 0..ar {
        for c in 0..ac {
            for kr in 0..br {
                for kc in 0..bc {
                    naive2[(r + kr) * oc + (c + kc)] += a2[r * ac + c] * b2[kr * bc + kc];
                }
            }
        }
    }

    let (got2, (gr, gc)) =
        convolve_fft_2d(&a2, (ar, ac), &b2, (br, bc), ConvolveMode::Full).unwrap();
    assert_eq!((gr, gc), (or, oc));
    assert!(rel_errors_f64(&got2, &naive2).0 < 1e-13);

    // 2. Parseval identity on periodogram & Welch PSD
    let n = 1024usize;
    let fs = 4096.0_f64;
    let sig: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / fs;
            1.4 * (2.0 * std::f64::consts::PI * 256.0 * t).sin()
                + 0.6 * (2.0 * std::f64::consts::PI * 800.0 * t).cos()
        })
        .collect();
    let expected_ms: f64 = sig.iter().map(|v| v * v).sum::<f64>() / (n as f64);

    let psd = periodogram(
        &sig,
        fs,
        Window::Rectangular,
        Detrend::None,
        SpectrumScaling::Density,
        SpectrumSides::OneSided,
    )
    .unwrap();

    let integrated = psd.band_power(0.0, 0.5 * fs).unwrap();
    assert!(
        (integrated - expected_ms).abs() / expected_ms < 1e-12,
        "Periodogram Parseval mismatch: got={integrated}, expected={expected_ms}"
    );

    // Exact DC + Nyquist + interior Parseval across Density & Power, OneSided & TwoSided
    let dc_nyq_sig: Vec<f64> = (0..n)
        .map(|i| {
            let nyq = if i % 2 == 0 { 0.8 } else { -0.8 };
            1.5 + nyq + 0.5 * (2.0 * std::f64::consts::PI * 64.0 * (i as f64) / (n as f64)).cos()
        })
        .collect();
    let dc_nyq_ms: f64 = dc_nyq_sig.iter().map(|v| v * v).sum::<f64>() / (n as f64);

    for scaling in [SpectrumScaling::Density, SpectrumScaling::Power] {
        for sides in [SpectrumSides::OneSided, SpectrumSides::TwoSided] {
            let rep = periodogram(
                &dc_nyq_sig,
                fs,
                Window::Rectangular,
                Detrend::None,
                scaling,
                sides,
            )
            .unwrap();

            let (lo, hi) = match sides {
                SpectrumSides::OneSided => (0.0, 0.5 * fs),
                SpectrumSides::TwoSided => (-0.5 * fs, 0.5 * fs),
            };
            let bp = rep.band_power(lo, hi).unwrap();
            assert!(
                (bp - dc_nyq_ms).abs() / dc_nyq_ms < 1e-12,
                "DC+Nyquist Parseval mismatch ({scaling:?}, {sides:?}): got={bp}, expected={dc_nyq_ms}"
            );
        }
    }

    // 3. STFT COLA/NOLA and perfect ISTFT reconstruction
    let stft_opts = StftOptions::new(128, 64)
        .with_window(Window::Hann)
        .with_center(true);
    let stft_plan = StftPlan::<f64>::new(stft_opts).unwrap();
    assert!(stft_plan.check_cola());
    assert!(stft_plan.check_nola());

    let frames = stft_plan.stft(&sig, fs).unwrap();
    let view = frames.as_matrix_view();
    assert_eq!(
        (view.nrows(), view.ncols()),
        (frames.num_frames, frames.freq_bins)
    );

    let recon = stft_plan.istft(&frames, Some(sig.len())).unwrap();
    assert!(rel_errors_f64(&recon, &sig).0 < 1e-13);

    // 4. Hilbert transform algebraic identities
    // Signal with zero DC and zero Nyquist so H(H(x)) == -x holds identically
    let h_sig: Vec<f64> = (0..256)
        .map(|i| {
            let ph = 2.0 * std::f64::consts::PI * (i as f64) / 256.0;
            1.2 * (5.0 * ph).cos() - 0.7 * (19.0 * ph + 0.4).sin() + 0.3 * (43.0 * ph).cos()
        })
        .collect();

    let analytic = hilbert(&h_sig).unwrap();
    let re_part: Vec<f64> = analytic.iter().map(|z| z.re).collect();
    let im_part: Vec<f64> = analytic.iter().map(|z| z.im).collect();
    assert!(rel_errors_f64(&re_part, &h_sig).0 < 1e-13);

    let inner: f64 = h_sig.iter().zip(&im_part).map(|(x, y)| x * y).sum();
    assert!(
        inner.abs() < 1e-11,
        "Hilbert orthogonality violated: {inner}"
    );

    let double_h: Vec<f64> = hilbert(&im_part).unwrap().iter().map(|z| z.im).collect();
    let neg_sig: Vec<f64> = h_sig.iter().map(|&v| -v).collect();
    assert!(rel_errors_f64(&double_h, &neg_sig).0 < 1e-12);

    // 5. Filon piecewise-linear exactness on an irregular non-uniform grid
    let period = 1.0_f64;
    let mut times = vec![0.0_f64];
    let mut rng = XorShift64::new(0xF110_4001);
    let mut acc_t = 0.0;

    for _ in 0..37 {
        acc_t += 0.005 + 0.04 * (rng.next_uniform() + 0.5);
        if acc_t < period {
            times.push(acc_t);
        }
    }
    times.push(period);

    let vals: Vec<f64> = (0..times.len()).map(|_| rng.next_uniform() * 2.0).collect();

    // Exact analytic integral of piecewise-linear y(t) against exp(-i * 2*pi*h*t / T)
    let plan = FilonHarmonicPlan::new(&times, period, 5).unwrap();
    let got_series = plan.eval(&vals).unwrap();

    for (h, &got_h) in got_series.iter().enumerate().take(6).skip(1) {
        let w = 2.0 * std::f64::consts::PI * (h as f64) / period;
        let mut exact = Complex64::ZERO;

        for i in 0..(times.len() - 1) {
            let t0 = times[i];
            let t1 = times[i + 1];
            let dt = t1 - t0;
            let y0 = vals[i];
            let y1 = vals[i + 1];
            let slope = (y1 - y0) / dt;

            // Integrate (y0 + slope*(t - t0)) * exp(-i*w*t) dt by parts:
            // [ ((y0 + slope*(t-t0)) / (-i*w) - slope / (-i*w)^2) * exp(-i*w*t) ]_{t0}^{t1}
            let e0 = Complex64::new((w * t0).cos(), -(w * t0).sin());
            let e1 = Complex64::new((w * t1).cos(), -(w * t1).sin());
            let iw = Complex64::new(0.0, -w);
            let iw2 = iw * iw;
            let f1 = (Complex64::new(y1, 0.0) / iw - Complex64::new(slope, 0.0) / iw2) * e1;
            let f0 = (Complex64::new(y0, 0.0) / iw - Complex64::new(slope, 0.0) / iw2) * e0;
            exact += (f1 - f0) / period;
        }

        assert!(
            (got_h - exact).norm() < 1e-13,
            "Filon harmonic h={h} mismatch: got={:?}, exact={:?}",
            got_h,
            exact
        );
    }

    // 6. RealTorusPlan 1-tone and 2-tone (Box & Diamond) round-trip + Parseval energy
    let configs = [
        TorusConfig::one_tone(1e9, 7),
        TorusConfig::two_tone(1e9, 5, 1.1e9, 3, TorusTruncation::Box),
        TorusConfig::two_tone(1e9, 5, 1.1e9, 3, TorusTruncation::Diamond),
    ];

    for cfg in configs {
        let torus = RealTorusPlan::<f64>::new(cfg).unwrap();
        let nh = torus.num_tones();
        let mut coeffs = vec![Complex64::ZERO; nh];
        let mut r = XorShift64::new(0x7050_5000 ^ (nh as u64));

        coeffs[0] = Complex64::new(r.next_uniform(), 0.0);
        for c in coeffs.iter_mut().skip(1) {
            *c = r.next_complex64();
        }

        let samples = torus.ifft_real(&coeffs).unwrap();
        let back = torus.fft_real(&samples).unwrap();
        let (l2, _) = rel_errors_c64(&back, &coeffs);
        assert!(
            l2 < 1e-13,
            "RealTorusPlan round-trip failed for {cfg:?}: {l2:.3e}"
        );

        // Parseval: mean(x(t)^2) == |c_0|^2 + 2 * sum_{k >= 1} |c_k|^2
        let e_time: f64 = samples.iter().map(|v| v * v).sum::<f64>() / (samples.len() as f64);
        let e_freq: f64 =
            coeffs[0].norm_sqr() + 2.0 * coeffs.iter().skip(1).map(|z| z.norm_sqr()).sum::<f64>();
        assert!(
            (e_time - e_freq).abs() / e_time.max(1e-30) < 1e-13,
            "RealTorusPlan Parseval failed for {cfg:?}: e_time={e_time}, e_freq={e_freq}"
        );
    }
}
