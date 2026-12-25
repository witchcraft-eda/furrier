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
        opts,
    )
    .unwrap();

    let (rt_l2, _) = rel_errors_f64(&back, &real);
    assert!(rt_l2 < 1e-12, "parallel 3D RFFT round-trip: {rt_l2:.3e}");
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

    // 1. Metal FP32 across mixed-radix SRAM (49, 343, 1000), padded pow2 SRAM (64, 512, 1024),
    //    radix-8 Stockham (4096), GPU 4-step composites (77, 143), and Bluestein prime (127).
    for &n in &[49usize, 64, 77, 127, 143, 343, 512, 1000, 1024, 4096] {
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

    // 2. Metal Double-Single (~48-bit precision) — SRAM, radix-7/8, 4-step composites, Bluestein!
    for &n in &[49usize, 64, 77, 127, 143, 256, 343, 1024, 4096] {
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

    // 4. Metal Double-Single RFFT (even, odd, composite) vs CPU f64 RFFT + round-trip
    for &n in &[49usize, 64, 77, 127, 1024] {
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
