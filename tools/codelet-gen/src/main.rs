//! Offline pure-Rust codelet generator for `furrier-core/src/kernels/generated.rs`.
//!
//! Generates verified straight-line, zero-scratch (`StackReq::EMPTY`), `no_std`-clean AoS
//! and Split-Complex SoA FFT codelets for:
//! - Small primes `p in {11, 13, 17, 19, 23}` via exact Hermitian-folded trigonometric sums
//!   (pairing `(x[j] + x[p - j])` against `cos(2*pi*k*j/p)` and `(x[j] - x[p - j])` against
//!   `sin(2*pi*k*j/p)`, halving real multiplications and eliminating all heap/scratch overhead),
//! - Small smooth composites `N in {6, 9, 10, 12, 14, 15, 18, 20, 24, 30, 36, 48, 60}` via
//!   zero-twiddle Good–Thomas Prime-Factor Algorithm (PFA) when factors are coprime and
//!   unrolled Cooley–Tukey for `9 = 3*3` and `18 = 2*9`.
//!
//! Run from the repository root:
//! ```bash
//! cargo run --manifest-path tools/codelet-gen/Cargo.toml -- \
//!     crates/furrier-core/src/kernels/generated.rs
//! ```

use std::env;
use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

/// Small primes emitted with Hermitian-folded zero-scratch straight-line codelets.
const PRIMES: &[usize] = &[11, 13, 17, 19, 23];

/// Exact `(sin(2*pi*m/n), cos(2*pi*m/n))` using quadrant reduction on `2*m/n mod 2`.
fn exact_sin_cos(m: usize, n: usize) -> (f64, f64) {
    let k = m % n;
    if k == 0 {
        return (0.0, 1.0);
    }
    if 2 * k == n {
        return (0.0, -1.0);
    }
    if 4 * k == n {
        return (1.0, 0.0);
    }
    if 4 * k == 3 * n {
        return (-1.0, 0.0);
    }

    let angle = 2.0 * PI * (k as f64) / (n as f64);
    (angle.sin(), angle.cos())
}

fn fmt_f64(v: f64) -> String {
    let mut s = format!("{v:.17e}");
    // Ensure valid Rust float literal
    if !s.contains('.') && !s.contains('e') {
        s.push_str(".0");
    }
    s
}

/// Emit a Hermitian-folded zero-scratch AoS + SoA codelet for odd prime `p`.
///
/// Exploits `X[0] = x[0] + sum_{j=1}^h (x[j] + x[p-j])`,
/// and for `k = 1..=h` (`h = (p - 1) / 2`):
///   `C_k = x[0] + sum_{j=1}^h cos(2*pi*k*j/p) * (x[j] + x[p-j])`
///   `S_k = sum_{j=1}^h sin(2*pi*k*j/p) * (x[j] - x[p-j])`
///   `X[k]     = C_k + i * sign * S_k`
///   `X[p - k] = C_k - i * sign * S_k`
/// where `sign = -1` (forward) or `+1` (inverse).
fn emit_prime_codelet(out: &mut String, p: usize) {
    let h = (p - 1) / 2;

    // 1. Precomputed cosine / sine constants for angles 1..=h.
    writeln!(
        out,
        "// ---- Generated prime-{p} zero-scratch Hermitian-folded codelets ----\n"
    )
    .unwrap();

    // ---- AoS version ----
    writeln!(out, "#[inline]").unwrap();
    writeln!(
        out,
        "pub(crate) fn fft_{p}_aos<F: Float>(data: &mut [Complex<F>], inverse: bool) {{"
    )
    .unwrap();
    writeln!(out, "    debug_assert_eq!(data.len(), {p});\n").unwrap();

    for m in 1..=h {
        let (s, c) = exact_sin_cos(m, p);
        writeln!(out, "    let c{m} = F::from_f64({});", fmt_f64(c)).unwrap();
        writeln!(out, "    let s{m} = F::from_f64({});", fmt_f64(s)).unwrap();
    }
    writeln!(
        out,
        "    let sign = if inverse {{ F::ONE }} else {{ -F::ONE }};\n"
    )
    .unwrap();

    writeln!(out, "    let x0r = data[0].re;").unwrap();
    writeln!(out, "    let x0i = data[0].im;").unwrap();

    for j in 1..=h {
        let pj = p - j;
        writeln!(
            out,
            "    let ar{j} = data[{j}].re + data[{pj}].re; let ai{j} = data[{j}].im + data[{pj}].im;"
        )
        .unwrap();
        writeln!(
            out,
            "    let br{j} = data[{j}].re - data[{pj}].re; let bi{j} = data[{j}].im - data[{pj}].im;"
        )
        .unwrap();
    }
    writeln!(out).unwrap();

    // DC bin
    write!(out, "    data[0] = Complex::new(x0r").unwrap();
    for j in 1..=h {
        write!(out, " + ar{j}").unwrap();
    }
    write!(out, ", x0i").unwrap();
    for j in 1..=h {
        write!(out, " + ai{j}").unwrap();
    }
    writeln!(out, ");\n").unwrap();

    // Conjugate-paired frequency bins k and p - k
    for k in 1..=h {
        let pk = p - k;
        writeln!(out, "    let mut cr = x0r;").unwrap();
        writeln!(out, "    let mut ci = x0i;").unwrap();
        writeln!(out, "    let mut sr = F::ZERO;").unwrap();
        writeln!(out, "    let mut si = F::ZERO;").unwrap();

        for j in 1..=h {
            let kj = (k * j) % p;
            let (m, sin_neg) = if kj <= h { (kj, false) } else { (p - kj, true) };
            writeln!(out, "    cr = c{m}.mul_add(ar{j}, cr);").unwrap();
            writeln!(out, "    ci = c{m}.mul_add(ai{j}, ci);").unwrap();
            if sin_neg {
                writeln!(out, "    sr = (-s{m}).mul_add(br{j}, sr);").unwrap();
                writeln!(out, "    si = (-s{m}).mul_add(bi{j}, si);").unwrap();
            } else {
                writeln!(out, "    sr = s{m}.mul_add(br{j}, sr);").unwrap();
                writeln!(out, "    si = s{m}.mul_add(bi{j}, si);").unwrap();
            }
        }

        // X[k] = (cr - sign * si) + i*(ci + sign * sr)
        // X[p-k] = (cr + sign * si) + i*(ci - sign * sr)
        writeln!(out, "    let s_sr = sign * sr;").unwrap();
        writeln!(out, "    let s_si = sign * si;").unwrap();
        writeln!(out, "    data[{k}] = Complex::new(cr - s_si, ci + s_sr);").unwrap();
        writeln!(
            out,
            "    data[{pk}] = Complex::new(cr + s_si, ci - s_sr);\n"
        )
        .unwrap();
    }

    writeln!(out, "}}\n").unwrap();

    // ---- Split-Complex SoA version ----
    writeln!(out, "#[inline]").unwrap();
    writeln!(
        out,
        "pub(crate) fn fft_{p}_soa<F: Float>(re: &mut [F], im: &mut [F], inverse: bool) {{"
    )
    .unwrap();
    writeln!(out, "    debug_assert_eq!(re.len(), {p});").unwrap();
    writeln!(out, "    debug_assert_eq!(im.len(), {p});\n").unwrap();

    for m in 1..=h {
        let (s, c) = exact_sin_cos(m, p);
        writeln!(out, "    let c{m} = F::from_f64({});", fmt_f64(c)).unwrap();
        writeln!(out, "    let s{m} = F::from_f64({});", fmt_f64(s)).unwrap();
    }
    writeln!(
        out,
        "    let sign = if inverse {{ F::ONE }} else {{ -F::ONE }};\n"
    )
    .unwrap();

    writeln!(out, "    let x0r = re[0];").unwrap();
    writeln!(out, "    let x0i = im[0];").unwrap();

    for j in 1..=h {
        let pj = p - j;
        writeln!(
            out,
            "    let ar{j} = re[{j}] + re[{pj}]; let ai{j} = im[{j}] + im[{pj}];"
        )
        .unwrap();
        writeln!(
            out,
            "    let br{j} = re[{j}] - re[{pj}]; let bi{j} = im[{j}] - im[{pj}];"
        )
        .unwrap();
    }
    writeln!(out).unwrap();

    write!(out, "    re[0] = x0r").unwrap();
    for j in 1..=h {
        write!(out, " + ar{j}").unwrap();
    }
    writeln!(out, ";").unwrap();

    write!(out, "    im[0] = x0i").unwrap();
    for j in 1..=h {
        write!(out, " + ai{j}").unwrap();
    }
    writeln!(out, ";\n").unwrap();

    for k in 1..=h {
        let pk = p - k;
        writeln!(out, "    let mut cr = x0r;").unwrap();
        writeln!(out, "    let mut ci = x0i;").unwrap();
        writeln!(out, "    let mut sr = F::ZERO;").unwrap();
        writeln!(out, "    let mut si = F::ZERO;").unwrap();

        for j in 1..=h {
            let kj = (k * j) % p;
            let (m, sin_neg) = if kj <= h { (kj, false) } else { (p - kj, true) };
            writeln!(out, "    cr = c{m}.mul_add(ar{j}, cr);").unwrap();
            writeln!(out, "    ci = c{m}.mul_add(ai{j}, ci);").unwrap();
            if sin_neg {
                writeln!(out, "    sr = (-s{m}).mul_add(br{j}, sr);").unwrap();
                writeln!(out, "    si = (-s{m}).mul_add(bi{j}, si);").unwrap();
            } else {
                writeln!(out, "    sr = s{m}.mul_add(br{j}, sr);").unwrap();
                writeln!(out, "    si = s{m}.mul_add(bi{j}, si);").unwrap();
            }
        }

        writeln!(out, "    let s_sr = sign * sr;").unwrap();
        writeln!(out, "    let s_si = sign * si;").unwrap();
        writeln!(out, "    re[{k}] = cr - s_si;").unwrap();
        writeln!(out, "    im[{k}] = ci + s_sr;").unwrap();
        writeln!(out, "    re[{pk}] = cr + s_si;").unwrap();
        writeln!(out, "    im[{pk}] = ci - s_sr;\n").unwrap();
    }

    writeln!(out, "}}\n").unwrap();
}

/// Extended GCD returning `(g, x, y)` with `a*x + b*y = g`.
fn egcd(a: isize, b: isize) -> (isize, isize, isize) {
    if b == 0 {
        (a, 1, 0)
    } else {
        let (g, x, y) = egcd(b, a % b);
        (g, y, x - (a / b) * y)
    }
}

/// Multiplicative inverse of `a` mod `m` (`gcd(a, m) == 1`).
fn mod_inv(a: usize, m: usize) -> usize {
    let (g, x, _) = egcd(a as isize, m as isize);
    assert_eq!(g, 1);
    x.rem_euclid(m as isize) as usize
}

/// Emit a zero-twiddle Good–Thomas Prime-Factor Algorithm (PFA) codelet for `n = n1 * n2`
/// with `gcd(n1, n2) == 1`, calling small inline sub-codelets `sub1` and `sub2`.
///
/// Input index map (Ruritanian): `n_idx(i1, i2) = (i1 * n2 + i2 * n1) % n`.
/// Output index map (CRT):       `k_idx(k1, k2) = (k1 * n2 * inv(n2, n1) + k2 * n1 * inv(n1, n2)) % n`.
/// Since `n_idx * k_idx ≡ i1*k1*n2 + i2*k2*n1 (mod n)`, the 1D DFT separates into pure
/// `n1`-point and `n2`-point sub-DFTs with **ZERO inter-factor twiddle multiplications**!
fn emit_pfa_codelet(out: &mut String, n1: usize, n2: usize, sub1: &str, sub2: &str) {
    let n = n1 * n2;
    let inv_n2_mod_n1 = mod_inv(n2 % n1, n1);
    let inv_n1_mod_n2 = mod_inv(n1 % n2, n2);

    // Precompute input and output permutations
    let mut in_map = vec![0usize; n];
    let mut out_map = vec![0usize; n];

    for i1 in 0..n1 {
        for i2 in 0..n2 {
            in_map[i1 * n2 + i2] = (i1 * n2 + i2 * n1) % n;
            out_map[i1 * n2 + i2] = (i1 * n2 * inv_n2_mod_n1 + i2 * n1 * inv_n1_mod_n2) % n;
        }
    }

    writeln!(
        out,
        "// ---- Generated PFA-{n} ({n1} x {n2}, zero-twiddle, zero-scratch) codelets ----\n"
    )
    .unwrap();

    // AoS version
    writeln!(out, "#[inline]").unwrap();
    writeln!(
        out,
        "pub(crate) fn fft_{n}_aos<F: Float>(data: &mut [Complex<F>], inverse: bool) {{"
    )
    .unwrap();
    writeln!(out, "    debug_assert_eq!(data.len(), {n});\n").unwrap();
    writeln!(
        out,
        "    let mut work = [Complex::new(F::ZERO, F::ZERO); {n}];"
    )
    .unwrap();

    // Gather into row-major `[n1, n2]`
    for i1 in 0..n1 {
        for i2 in 0..n2 {
            let idx = i1 * n2 + i2;
            writeln!(out, "    work[{idx}] = data[{}];", in_map[idx]).unwrap();
        }
    }
    writeln!(out).unwrap();

    // Transform `n1` rows of length `n2`
    for i1 in 0..n1 {
        let base = i1 * n2;
        writeln!(
            out,
            "    {sub2}_aos(&mut work[{base}..{}], inverse);",
            base + n2
        )
        .unwrap();
    }
    writeln!(out).unwrap();

    // Transform `n2` columns of length `n1` and scatter directly to `data` via CRT map
    writeln!(
        out,
        "    let mut col = [Complex::new(F::ZERO, F::ZERO); {n1}];"
    )
    .unwrap();
    for i2 in 0..n2 {
        for i1 in 0..n1 {
            writeln!(out, "    col[{i1}] = work[{}];", i1 * n2 + i2).unwrap();
        }
        writeln!(out, "    {sub1}_aos(&mut col, inverse);").unwrap();
        for i1 in 0..n1 {
            writeln!(out, "    data[{}] = col[{i1}];", out_map[i1 * n2 + i2]).unwrap();
        }
    }

    writeln!(out, "}}\n").unwrap();

    // SoA version
    writeln!(out, "#[inline]").unwrap();
    writeln!(
        out,
        "pub(crate) fn fft_{n}_soa<F: Float>(re: &mut [F], im: &mut [F], inverse: bool) {{"
    )
    .unwrap();
    writeln!(out, "    debug_assert_eq!(re.len(), {n});").unwrap();
    writeln!(out, "    debug_assert_eq!(im.len(), {n});\n").unwrap();
    writeln!(out, "    let mut wr = [F::ZERO; {n}];").unwrap();
    writeln!(out, "    let mut wi = [F::ZERO; {n}];").unwrap();

    for i1 in 0..n1 {
        for i2 in 0..n2 {
            let idx = i1 * n2 + i2;
            let src = in_map[idx];
            writeln!(out, "    wr[{idx}] = re[{src}]; wi[{idx}] = im[{src}];").unwrap();
        }
    }
    writeln!(out).unwrap();

    for i1 in 0..n1 {
        let base = i1 * n2;
        let end = base + n2;
        writeln!(
            out,
            "    {sub2}_soa(&mut wr[{base}..{end}], &mut wi[{base}..{end}], inverse);"
        )
        .unwrap();
    }
    writeln!(out).unwrap();

    writeln!(out, "    let mut cr = [F::ZERO; {n1}];").unwrap();
    writeln!(out, "    let mut ci = [F::ZERO; {n1}];").unwrap();
    for i2 in 0..n2 {
        for i1 in 0..n1 {
            let src = i1 * n2 + i2;
            writeln!(out, "    cr[{i1}] = wr[{src}]; ci[{i1}] = wi[{src}];").unwrap();
        }
        writeln!(out, "    {sub1}_soa(&mut cr, &mut ci, inverse);").unwrap();
        for i1 in 0..n1 {
            let dst = out_map[i1 * n2 + i2];
            writeln!(out, "    re[{dst}] = cr[{i1}]; im[{dst}] = ci[{i1}];").unwrap();
        }
    }

    writeln!(out, "}}\n").unwrap();
}

/// Emit a zero-scratch Cooley–Tukey `n1 x n2` codelet (used for `9 = 3*3`).
fn emit_ct_codelet(out: &mut String, n1: usize, n2: usize, sub1: &str, sub2: &str) {
    let n = n1 * n2;

    writeln!(
        out,
        "// ---- Generated CT-{n} ({n1} x {n2}, zero-scratch) codelets ----\n"
    )
    .unwrap();

    // AoS version
    writeln!(out, "#[inline]").unwrap();
    writeln!(
        out,
        "pub(crate) fn fft_{n}_aos<F: Float>(data: &mut [Complex<F>], inverse: bool) {{"
    )
    .unwrap();
    writeln!(out, "    debug_assert_eq!(data.len(), {n});\n").unwrap();
    writeln!(
        out,
        "    let sign = if inverse {{ F::ONE }} else {{ -F::ONE }};"
    )
    .unwrap();
    writeln!(
        out,
        "    let mut work = [Complex::new(F::ZERO, F::ZERO); {n}];"
    )
    .unwrap();

    // Step 1: n2 column transforms of length n1 (stride n2)
    writeln!(
        out,
        "    let mut col = [Complex::new(F::ZERO, F::ZERO); {n1}];"
    )
    .unwrap();
    for i2 in 0..n2 {
        for i1 in 0..n1 {
            writeln!(out, "    col[{i1}] = data[{}];", i1 * n2 + i2).unwrap();
        }
        writeln!(out, "    {sub1}_aos(&mut col, inverse);").unwrap();
        for k1 in 0..n1 {
            let tw_k = (k1 * i2) % n;
            if tw_k == 0 {
                writeln!(out, "    work[{}] = col[{k1}];", k1 * n2 + i2).unwrap();
            } else {
                let (s, c) = exact_sin_cos(tw_k, n);
                writeln!(
                    out,
                    "    let w = Complex::new(F::from_f64({}), sign * F::from_f64({}));",
                    fmt_f64(c),
                    fmt_f64(s)
                )
                .unwrap();
                writeln!(
                    out,
                    "    work[{}] = Complex::new(col[{k1}].re * w.re - col[{k1}].im * w.im, col[{k1}].re * w.im + col[{k1}].im * w.re);",
                    k1 * n2 + i2
                )
                .unwrap();
            }
        }
    }
    writeln!(out).unwrap();

    // Step 2: n1 row transforms of length n2 + transpose scatter `data[k1 + n1 * k2]`
    for k1 in 0..n1 {
        let base = k1 * n2;
        writeln!(
            out,
            "    {sub2}_aos(&mut work[{base}..{}], inverse);",
            base + n2
        )
        .unwrap();
        for k2 in 0..n2 {
            writeln!(out, "    data[{}] = work[{}];", k1 + n1 * k2, base + k2).unwrap();
        }
    }

    writeln!(out, "}}\n").unwrap();

    // SoA version
    writeln!(out, "#[inline]").unwrap();
    writeln!(
        out,
        "pub(crate) fn fft_{n}_soa<F: Float>(re: &mut [F], im: &mut [F], inverse: bool) {{"
    )
    .unwrap();
    writeln!(out, "    debug_assert_eq!(re.len(), {n});").unwrap();
    writeln!(out, "    debug_assert_eq!(im.len(), {n});\n").unwrap();
    writeln!(
        out,
        "    let sign = if inverse {{ F::ONE }} else {{ -F::ONE }};"
    )
    .unwrap();
    writeln!(out, "    let mut wr = [F::ZERO; {n}];").unwrap();
    writeln!(out, "    let mut wi = [F::ZERO; {n}];").unwrap();
    writeln!(out, "    let mut cr = [F::ZERO; {n1}];").unwrap();
    writeln!(out, "    let mut ci = [F::ZERO; {n1}];").unwrap();

    for i2 in 0..n2 {
        for i1 in 0..n1 {
            let src = i1 * n2 + i2;
            writeln!(out, "    cr[{i1}] = re[{src}]; ci[{i1}] = im[{src}];").unwrap();
        }
        writeln!(out, "    {sub1}_soa(&mut cr, &mut ci, inverse);").unwrap();
        for k1 in 0..n1 {
            let tw_k = (k1 * i2) % n;
            let dst = k1 * n2 + i2;
            if tw_k == 0 {
                writeln!(out, "    wr[{dst}] = cr[{k1}]; wi[{dst}] = ci[{k1}];").unwrap();
            } else {
                let (s, c) = exact_sin_cos(tw_k, n);
                writeln!(
                    out,
                    "    let w_re = F::from_f64({}); let w_im = sign * F::from_f64({});",
                    fmt_f64(c),
                    fmt_f64(s)
                )
                .unwrap();
                writeln!(
                    out,
                    "    wr[{dst}] = cr[{k1}] * w_re - ci[{k1}] * w_im; wi[{dst}] = cr[{k1}] * w_im + ci[{k1}] * w_re;"
                )
                .unwrap();
            }
        }
    }
    writeln!(out).unwrap();

    for k1 in 0..n1 {
        let base = k1 * n2;
        let end = base + n2;
        writeln!(
            out,
            "    {sub2}_soa(&mut wr[{base}..{end}], &mut wi[{base}..{end}], inverse);"
        )
        .unwrap();
        for k2 in 0..n2 {
            let dst = k1 + n1 * k2;
            let src = base + k2;
            writeln!(out, "    re[{dst}] = wr[{src}]; im[{dst}] = wi[{src}];").unwrap();
        }
    }

    writeln!(out, "}}\n").unwrap();
}

fn generate_source() -> String {
    let mut out = String::with_capacity(64 * 1024);

    out.push_str(
        "//! @generated by `tools/codelet-gen` — do not edit by hand.\n\
         //!\n\
         //! Straight-line, zero-scratch (`StackReq::EMPTY`), `no_std`-clean AoS and\n\
         //! Split-Complex SoA FFT codelets for small primes (`11, 13, 17, 19, 23`) and\n\
         //! zero-twiddle Good–Thomas PFA / Cooley–Tukey smooth composites\n\
         //! (`6, 9, 10, 12, 14, 15, 18, 20, 24, 30, 36, 48, 60`).\n\n\
         #![allow(clippy::excessive_precision)]\n\n\
         use broomstick_complex::Complex;\n\
         use broomstick_core::Float;\n\n\
         use super::codelets::{fft_2 as base_2_aos, fft_3 as base_3_aos, fft_4 as base_4_aos, fft_5 as base_5_aos, fft_7 as base_7_aos, fft_8 as base_8_aos, fft_16 as base_16_aos};\n\
         use super::split::{fft_2 as base_2_soa, fft_3 as base_3_soa, fft_4 as base_4_soa, fft_5 as base_5_soa, fft_7 as base_7_soa, fft_8 as base_8_soa, fft_16 as base_16_soa};\n\n\
         #[inline(always)]\n\
         fn sub_2_aos<F: Float>(d: &mut [Complex<F>], _inv: bool) {\n\
             base_2_aos(d);\n\
         }\n\n\
         #[inline(always)]\n\
         fn sub_2_soa<F: Float>(r: &mut [F], i: &mut [F], _inv: bool) {\n\
             base_2_soa(r, i);\n\
         }\n\n\
         #[inline(always)]\n\
         fn sub_3_aos<F: Float>(d: &mut [Complex<F>], inv: bool) {\n\
             base_3_aos(d, inv);\n\
         }\n\n\
         #[inline(always)]\n\
         fn sub_3_soa<F: Float>(r: &mut [F], i: &mut [F], inv: bool) {\n\
             base_3_soa(r, i, inv);\n\
         }\n\n\
         #[inline(always)]\n\
         fn sub_4_aos<F: Float>(d: &mut [Complex<F>], inv: bool) {\n\
             base_4_aos(d, inv);\n\
         }\n\n\
         #[inline(always)]\n\
         fn sub_4_soa<F: Float>(r: &mut [F], i: &mut [F], inv: bool) {\n\
             base_4_soa(r, i, inv);\n\
         }\n\n\
         #[inline(always)]\n\
         fn sub_5_aos<F: Float>(d: &mut [Complex<F>], inv: bool) {\n\
             base_5_aos(d, inv);\n\
         }\n\n\
         #[inline(always)]\n\
         fn sub_5_soa<F: Float>(r: &mut [F], i: &mut [F], inv: bool) {\n\
             base_5_soa(r, i, inv);\n\
         }\n\n\
         #[inline(always)]\n\
         fn sub_7_aos<F: Float>(d: &mut [Complex<F>], inv: bool) {\n\
             base_7_aos(d, inv);\n\
         }\n\n\
         #[inline(always)]\n\
         fn sub_7_soa<F: Float>(r: &mut [F], i: &mut [F], inv: bool) {\n\
             base_7_soa(r, i, inv);\n\
         }\n\n\
         #[inline(always)]\n\
         fn sub_8_aos<F: Float>(d: &mut [Complex<F>], inv: bool) {\n\
             base_8_aos(d, inv);\n\
         }\n\n\
         #[inline(always)]\n\
         fn sub_8_soa<F: Float>(r: &mut [F], i: &mut [F], inv: bool) {\n\
             base_8_soa(r, i, inv);\n\
         }\n\n\
         #[inline(always)]\n\
         fn sub_16_aos<F: Float>(d: &mut [Complex<F>], inv: bool) {\n\
             base_16_aos(d, inv);\n\
         }\n\n\
         #[inline(always)]\n\
         fn sub_16_soa<F: Float>(r: &mut [F], i: &mut [F], inv: bool) {\n\
             base_16_soa(r, i, inv);\n\
         }\n\n",
    );

    // Emit small prime codelets: 11, 13, 17, 19, 23
    for &p in PRIMES {
        emit_prime_codelet(&mut out, p);
    }

    // Emit zero-scratch smooth composite codelets in dependency order
    emit_pfa_codelet(&mut out, 2, 3, "sub_2", "sub_3"); // 6
    emit_ct_codelet(&mut out, 3, 3, "sub_3", "sub_3"); // 9
    emit_pfa_codelet(&mut out, 2, 5, "sub_2", "sub_5"); // 10
    emit_pfa_codelet(&mut out, 3, 4, "sub_3", "sub_4"); // 12
    emit_pfa_codelet(&mut out, 2, 7, "sub_2", "sub_7"); // 14
    emit_pfa_codelet(&mut out, 3, 5, "sub_3", "sub_5"); // 15
    emit_pfa_codelet(&mut out, 2, 9, "sub_2", "fft_9"); // 18
    emit_pfa_codelet(&mut out, 4, 5, "sub_4", "sub_5"); // 20
    emit_pfa_codelet(&mut out, 3, 8, "sub_3", "sub_8"); // 24
    emit_pfa_codelet(&mut out, 2, 15, "sub_2", "fft_15"); // 30
    emit_pfa_codelet(&mut out, 4, 9, "sub_4", "fft_9"); // 36
    emit_pfa_codelet(&mut out, 3, 16, "sub_3", "sub_16"); // 48
    emit_pfa_codelet(&mut out, 4, 15, "sub_4", "fft_15"); // 60

    // Dispatcher helpers
    out.push_str(
        "/// Returns `true` if `len` has a generated zero-scratch straight-line codelet.\n\
         #[must_use]\n\
         #[inline]\n\
         pub(crate) const fn supports_generated_codelet(len: usize) -> bool {\n\
             matches!(\n\
                 len,\n\
                 6 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 17 | 18 | 19 | 20 | 23 | 24 | 30 | 36 | 48 | 60\n\
             )\n\
         }\n\n\
         /// Execute a generated zero-scratch AoS codelet in place.\n\
         #[inline]\n\
         pub(crate) fn exec_generated_aos<F: Float>(data: &mut [Complex<F>], inverse: bool) {\n\
             match data.len() {\n\
                 6 => fft_6_aos(data, inverse),\n\
                 9 => fft_9_aos(data, inverse),\n\
                 10 => fft_10_aos(data, inverse),\n\
                 11 => fft_11_aos(data, inverse),\n\
                 12 => fft_12_aos(data, inverse),\n\
                 13 => fft_13_aos(data, inverse),\n\
                 14 => fft_14_aos(data, inverse),\n\
                 15 => fft_15_aos(data, inverse),\n\
                 17 => fft_17_aos(data, inverse),\n\
                 18 => fft_18_aos(data, inverse),\n\
                 19 => fft_19_aos(data, inverse),\n\
                 20 => fft_20_aos(data, inverse),\n\
                 23 => fft_23_aos(data, inverse),\n\
                 24 => fft_24_aos(data, inverse),\n\
                 30 => fft_30_aos(data, inverse),\n\
                 36 => fft_36_aos(data, inverse),\n\
                 48 => fft_48_aos(data, inverse),\n\
                 60 => fft_60_aos(data, inverse),\n\
                 _ => unreachable!(\"unsupported generated codelet length\"),\n\
             }\n\
         }\n\n\
         /// Execute a generated zero-scratch Split-Complex SoA codelet in place.\n\
         #[inline]\n\
         pub(crate) fn exec_generated_soa<F: Float>(re: &mut [F], im: &mut [F], inverse: bool) {\n\
             debug_assert_eq!(re.len(), im.len());\n\n\
             match re.len() {\n\
                 6 => fft_6_soa(re, im, inverse),\n\
                 9 => fft_9_soa(re, im, inverse),\n\
                 10 => fft_10_soa(re, im, inverse),\n\
                 11 => fft_11_soa(re, im, inverse),\n\
                 12 => fft_12_soa(re, im, inverse),\n\
                 13 => fft_13_soa(re, im, inverse),\n\
                 14 => fft_14_soa(re, im, inverse),\n\
                 15 => fft_15_soa(re, im, inverse),\n\
                 17 => fft_17_soa(re, im, inverse),\n\
                 18 => fft_18_soa(re, im, inverse),\n\
                 19 => fft_19_soa(re, im, inverse),\n\
                 20 => fft_20_soa(re, im, inverse),\n\
                 23 => fft_23_soa(re, im, inverse),\n\
                 24 => fft_24_soa(re, im, inverse),\n\
                 30 => fft_30_soa(re, im, inverse),\n\
                 36 => fft_36_soa(re, im, inverse),\n\
                 48 => fft_48_soa(re, im, inverse),\n\
                 60 => fft_60_soa(re, im, inverse),\n\
                 _ => unreachable!(\"unsupported generated codelet length\"),\n\
             }\n\
         }\n",
    );

    out
}

fn main() {
    let out_path = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("crates/furrier-core/src/kernels/generated.rs"));

    let src = generate_source();
    fs::write(&out_path, src).expect("failed to write generated codelets");
    println!("Generated {}", out_path.display());
}
