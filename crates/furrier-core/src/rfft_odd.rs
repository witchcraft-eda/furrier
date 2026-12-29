//! Native odd-length real-to-complex (`RFFT`) and complex-to-real (`IRFFT`) plans.
//!
//! Eliminates the `2x` complex-FFT fallback for odd lengths `N >= 3` across:
//! - Tiny odd codelets (`N = 3, 5, 7`, zero scratch).
//! - Real-valued mixed-radix Stockham (`OddRadix::{R3, R5, R7, R9}`) for odd 7-smooth lengths
//!   `N = 3^a * 5^b * 7^c` (half memory, half FLOPs, zero warm-loop heap allocations).
//! - Real-valued Rader (direct when `p - 1` is 7-smooth, zero-padded real circular convolution
//!   otherwise) via even-length [`RfftPlan`] for odd primes `p >= 11` (~2x faster than complex).
//! - Real-valued odd Cooley-Tukey composite splitting for general odd composites and large
//!   L1-exceeding odd 7-smooth lengths.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::{MaybeUninit, align_of, offset_of, size_of};

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};

use crate::kernels::{self, assume_init_slice_mut, portable};
use crate::planner::next_fast_len;
use crate::twiddle::twiddle;
use crate::{Direction, FftError, FftPlan, FftWisdom, RfftPlan};

// ---- Exact trigonometric constants ----

const SQRT3_2: f64 = 0.866_025_403_784_438_6;
const SQRT3: f64 = 1.732_050_807_568_877_2;

const C5_1: f64 = 0.309_016_994_374_947_45;
const C5_2: f64 = -0.809_016_994_374_947_5;
const S5_1: f64 = 0.951_056_516_295_153_5;
const S5_2: f64 = 0.587_785_252_292_473_1;

const C7_1: f64 = 6.234_898_018_587_336e-1;
const C7_2: f64 = -2.225_209_339_563_143_4e-1;
const C7_3: f64 = -9.009_688_679_024_19e-1;
const S7_1: f64 = 7.818_314_824_680_298e-1;
const S7_2: f64 = 9.749_279_121_818_236e-1;
const S7_3: f64 = 4.338_837_391_175_582_3e-1;

// W_9^k = exp(-i * 2*pi*k / 9) for k = 1, 2, 4
const W9_1_RE: f64 = 0.766_044_443_118_978; // cos(2*pi/9)
const W9_1_IM: f64 = -0.642_787_609_686_539_3; // -sin(2*pi/9)
const W9_2_RE: f64 = 0.173_648_177_666_930_41; // cos(4*pi/9)
const W9_2_IM: f64 = -0.984_807_753_012_208; // -sin(4*pi/9)
const W9_4_RE: f64 = -0.939_692_620_785_908_3; // cos(8*pi/9)
const W9_4_IM: f64 = -0.342_020_143_325_668_8; // -sin(8*pi/9)

/// Threshold above which odd 7-smooth lengths switch from flat real Stockham to cache-blocked
/// odd composite splitting (`N > 6561`).
const ODD_COMPOSITE_SMOOTH_THRESHOLD: usize = 6561;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OddRadix {
    R3,
    R5,
    R7,
    R9,
}

impl OddRadix {
    #[inline]
    const fn factor(self) -> usize {
        match self {
            Self::R3 => 3,
            Self::R5 => 5,
            Self::R7 => 7,
            Self::R9 => 9,
        }
    }
}

#[derive(Clone, Debug)]
struct OddStockhamStage<F: Float> {
    radix: OddRadix,
    m: usize,
    q: usize,
    /// `t`-major twiddles `W_{r*m}^{p * j}` for `p in 1..r`, `j in 1..=(m - 1)/2`.
    twiddles: Vec<Complex<F>>,
}

#[derive(Clone, Debug)]
struct OddRaderData<F: Float> {
    m: usize,
    conv_len: usize,
    /// `pow_g[q] = g^q mod p` for `q in 0..m`.
    pow_g: Vec<usize>,
    /// `inv_g[r] = g^{-r} mod p` for `r in 0..m/2`.
    inv_g_half: Vec<usize>,
    /// Forward real-Rader frequency kernel (scaled by `0.5 / conv_len`).
    kernel_fwd: Vec<Complex<F>>,
    /// Inverse real-Rader frequency kernel (scaled by `1.0 / conv_len`).
    kernel_inv: Vec<Complex<F>>,
    /// Even-length `RfftPlan` of length `conv_len`.
    rfft_plan: Box<RfftPlan<F>>,
}

#[derive(Clone, Debug)]
struct OddCompositeData<F: Float> {
    n1: usize,
    n2: usize,
    rfft1: Box<RfftPlan<F>>,
    rfft2: Box<RfftPlan<F>>,
    fft2: Box<FftPlan<F>>,
    /// `twiddles[(j - 1) * (n2 - 1) + (c - 1)] = W_{n1 * n2}^{c * j}` for `j in 1..=h1, c in 1..n2`.
    twiddles: Vec<Complex<F>>,
}

/// Native odd-length real FFT strategy (`N >= 3`, odd).
#[derive(Clone, Debug)]
pub(crate) struct OddRfftPlan<F: Float> {
    kind: OddRfftKind<F>,
}

#[derive(Clone, Debug)]
enum OddRfftKind<F: Float> {
    Fixed3,
    Fixed5,
    Fixed7,
    Stockham {
        len: usize,
        stages: Vec<OddStockhamStage<F>>,
    },
    Rader(Box<OddRaderData<F>>),
    Composite(Box<OddCompositeData<F>>),
}

// ============================================================================
// Inline Real / Hermitian / Complex Odd Butterflies (r = 3, 5, 7, 9)
// ============================================================================

#[inline(always)]
fn rfft_bfly3<F: Float>(x0: F, x1: F, x2: F) -> (F, Complex<F>) {
    let neg_half = F::from_f64(-0.5);
    let neg_s = F::from_f64(-SQRT3_2);
    let t1 = x1 + x2;
    let t2 = x1 - x2;

    (x0 + t1, Complex::new(neg_half.mul_add(t1, x0), neg_s * t2))
}

#[inline(always)]
fn irfft_bfly3<F: Float>(y0: F, y1: Complex<F>) -> [F; 3] {
    let s = F::from_f64(SQRT3);
    let m1 = y0 - y1.re;
    let m2 = s * y1.im;

    [y0 + y1.re + y1.re, m1 - m2, m1 + m2]
}

#[inline(always)]
fn cbfly3<F: Float>(
    v0: Complex<F>,
    v1: Complex<F>,
    v2: Complex<F>,
    inverse: bool,
) -> [Complex<F>; 3] {
    let neg_half = F::from_f64(-0.5);
    let s = F::from_f64(if inverse { SQRT3_2 } else { -SQRT3_2 });

    let t1 = v1 + v2;
    let t2 = v1 - v2;
    let m1 = Complex::new(
        neg_half.mul_add(t1.re, v0.re),
        neg_half.mul_add(t1.im, v0.im),
    );
    let m2 = Complex::new((-s) * t2.im, s * t2.re);

    [v0 + t1, m1 + m2, m1 - m2]
}

#[inline(always)]
fn rfft_bfly5<F: Float>(x0: F, x1: F, x2: F, x3: F, x4: F) -> (F, Complex<F>, Complex<F>) {
    let c1 = F::from_f64(C5_1);
    let c2 = F::from_f64(C5_2);
    let s1 = F::from_f64(S5_1);
    let s2 = F::from_f64(S5_2);

    let t1 = x1 + x4;
    let t2 = x2 + x3;
    let t3 = x1 - x4;
    let t4 = x2 - x3;

    let r1 = c2.mul_add(t2, c1.mul_add(t1, x0));
    let r2 = c1.mul_add(t2, c2.mul_add(t1, x0));
    let i1 = -(s2.mul_add(t4, s1 * t3));
    let i2 = -(s2 * t3 - s1 * t4);

    (x0 + t1 + t2, Complex::new(r1, i1), Complex::new(r2, i2))
}

#[inline(always)]
fn irfft_bfly5<F: Float>(y0: F, y1: Complex<F>, y2: Complex<F>) -> [F; 5] {
    let c1 = F::from_f64(C5_1);
    let c2 = F::from_f64(C5_2);
    let s1 = F::from_f64(S5_1);
    let s2 = F::from_f64(S5_2);

    let r1 = y1.re + y1.re;
    let i1 = y1.im + y1.im;
    let r2 = y2.re + y2.re;
    let i2 = y2.im + y2.im;

    let m1 = c2.mul_add(r2, c1.mul_add(r1, y0));
    let m2 = c1.mul_add(r2, c2.mul_add(r1, y0));
    let u1 = s2.mul_add(i2, s1 * i1);
    let u2 = s2 * i1 - s1 * i2;

    [y0 + r1 + r2, m1 - u1, m2 - u2, m2 + u2, m1 + u1]
}

#[inline(always)]
fn cbfly5<F: Float>(v: [Complex<F>; 5], inverse: bool) -> [Complex<F>; 5] {
    let c1 = F::from_f64(C5_1);
    let c2 = F::from_f64(C5_2);
    let s1 = F::from_f64(if inverse { S5_1 } else { -S5_1 });
    let s2 = F::from_f64(if inverse { S5_2 } else { -S5_2 });

    let t1 = v[1] + v[4];
    let t2 = v[2] + v[3];
    let t3 = v[1] - v[4];
    let t4 = v[2] - v[3];

    let r1 = Complex::new(
        c2.mul_add(t2.re, c1.mul_add(t1.re, v[0].re)),
        c2.mul_add(t2.im, c1.mul_add(t1.im, v[0].im)),
    );
    let r2 = Complex::new(
        c1.mul_add(t2.re, c2.mul_add(t1.re, v[0].re)),
        c1.mul_add(t2.im, c2.mul_add(t1.im, v[0].im)),
    );

    let u1_re = s2.mul_add(t4.re, s1 * t3.re);
    let u1_im = s2.mul_add(t4.im, s1 * t3.im);
    let i1 = Complex::new(-u1_im, u1_re);

    let neg_s1 = -s1;
    let u2_re = neg_s1.mul_add(t4.re, s2 * t3.re);
    let u2_im = neg_s1.mul_add(t4.im, s2 * t3.im);
    let i2 = Complex::new(-u2_im, u2_re);

    [v[0] + t1 + t2, r1 + i1, r2 + i2, r2 - i2, r1 - i1]
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rfft_bfly7<F: Float>(
    x0: F,
    x1: F,
    x2: F,
    x3: F,
    x4: F,
    x5: F,
    x6: F,
) -> (F, Complex<F>, Complex<F>, Complex<F>) {
    let c1 = F::from_f64(C7_1);
    let c2 = F::from_f64(C7_2);
    let c3 = F::from_f64(C7_3);
    let s1 = F::from_f64(S7_1);
    let s2 = F::from_f64(S7_2);
    let s3 = F::from_f64(S7_3);

    let t1 = x1 + x6;
    let t2 = x2 + x5;
    let t3 = x3 + x4;
    let d1 = x1 - x6;
    let d2 = x2 - x5;
    let d3 = x3 - x4;

    let r1 = c3.mul_add(t3, c2.mul_add(t2, c1.mul_add(t1, x0)));
    let r2 = c1.mul_add(t3, c3.mul_add(t2, c2.mul_add(t1, x0)));
    let r3 = c2.mul_add(t3, c1.mul_add(t2, c3.mul_add(t1, x0)));

    let i1 = -(s3.mul_add(d3, s2.mul_add(d2, s1 * d1)));
    let i2 = -(s2 * d1 - s3 * d2 - s1 * d3);
    let i3 = -(s3 * d1 - s1 * d2 + s2 * d3);

    (
        x0 + t1 + t2 + t3,
        Complex::new(r1, i1),
        Complex::new(r2, i2),
        Complex::new(r3, i3),
    )
}

#[inline(always)]
fn irfft_bfly7<F: Float>(y0: F, y1: Complex<F>, y2: Complex<F>, y3: Complex<F>) -> [F; 7] {
    let c1 = F::from_f64(C7_1);
    let c2 = F::from_f64(C7_2);
    let c3 = F::from_f64(C7_3);
    let s1 = F::from_f64(S7_1);
    let s2 = F::from_f64(S7_2);
    let s3 = F::from_f64(S7_3);

    let r1 = y1.re + y1.re;
    let i1 = y1.im + y1.im;
    let r2 = y2.re + y2.re;
    let i2 = y2.im + y2.im;
    let r3 = y3.re + y3.re;
    let i3 = y3.im + y3.im;

    let m1 = c3.mul_add(r3, c2.mul_add(r2, c1.mul_add(r1, y0)));
    let m2 = c1.mul_add(r3, c3.mul_add(r2, c2.mul_add(r1, y0)));
    let m3 = c2.mul_add(r3, c1.mul_add(r2, c3.mul_add(r1, y0)));

    let u1 = s3.mul_add(i3, s2.mul_add(i2, s1 * i1));
    let u2 = s2 * i1 - s3 * i2 - s1 * i3;
    let u3 = s3 * i1 - s1 * i2 + s2 * i3;

    [
        y0 + r1 + r2 + r3,
        m1 - u1,
        m2 - u2,
        m3 - u3,
        m3 + u3,
        m2 + u2,
        m1 + u1,
    ]
}

#[inline(always)]
fn cbfly7<F: Float>(v: [Complex<F>; 7], inverse: bool) -> [Complex<F>; 7] {
    let c1 = F::from_f64(C7_1);
    let c2 = F::from_f64(C7_2);
    let c3 = F::from_f64(C7_3);
    let s1 = F::from_f64(if inverse { S7_1 } else { -S7_1 });
    let s2 = F::from_f64(if inverse { S7_2 } else { -S7_2 });
    let s3 = F::from_f64(if inverse { S7_3 } else { -S7_3 });

    portable::radix7_butterfly(
        v[0], v[1], v[2], v[3], v[4], v[5], v[6], c1, c2, c3, s1, s2, s3,
    )
}

#[inline(always)]
fn rfft_bfly9<F: Float>(x: [F; 9]) -> (F, [Complex<F>; 4]) {
    let w1 = Complex::new(F::from_f64(W9_1_RE), F::from_f64(W9_1_IM));
    let w2 = Complex::new(F::from_f64(W9_2_RE), F::from_f64(W9_2_IM));

    let (c0_0, c0_1) = rfft_bfly3(x[0], x[3], x[6]);
    let (c1_0, c1_1) = rfft_bfly3(x[1], x[4], x[7]);
    let (c2_0, c2_1) = rfft_bfly3(x[2], x[5], x[8]);

    let (y0, y3) = rfft_bfly3(c0_0, c1_0, c2_0);
    let r1 = cbfly3(
        c0_1,
        portable::cmul(c1_1, w1),
        portable::cmul(c2_1, w2),
        false,
    );

    (y0, [r1[0], r1[2].conj(), y3, r1[1]])
}

#[inline(always)]
fn irfft_bfly9<F: Float>(y0: F, y: [Complex<F>; 4]) -> [F; 9] {
    let w1 = Complex::new(F::from_f64(W9_1_RE), F::from_f64(W9_1_IM));
    let w2 = Complex::new(F::from_f64(W9_2_RE), F::from_f64(W9_2_IM));

    let u0 = irfft_bfly3(y0, y[2]);
    let r1 = cbfly3(y[0], y[3], y[1].conj(), true);

    let c0_1 = r1[0];
    let c1_1 = portable::cmul_conj(r1[1], w1);
    let c2_1 = portable::cmul_conj(r1[2], w2);

    let col0 = irfft_bfly3(u0[0], c0_1);
    let col1 = irfft_bfly3(u0[1], c1_1);
    let col2 = irfft_bfly3(u0[2], c2_1);

    [
        col0[0], col1[0], col2[0], col0[1], col1[1], col2[1], col0[2], col1[2], col2[2],
    ]
}

#[inline(always)]
fn cbfly9<F: Float>(v: [Complex<F>; 9], inverse: bool) -> [Complex<F>; 9] {
    let w1 = Complex::new(F::from_f64(W9_1_RE), F::from_f64(W9_1_IM));
    let w2 = Complex::new(F::from_f64(W9_2_RE), F::from_f64(W9_2_IM));
    let w4 = Complex::new(F::from_f64(W9_4_RE), F::from_f64(W9_4_IM));

    let c0 = cbfly3(v[0], v[3], v[6], inverse);
    let c1 = cbfly3(v[1], v[4], v[7], inverse);
    let c2 = cbfly3(v[2], v[5], v[8], inverse);

    let r0 = cbfly3(c0[0], c1[0], c2[0], inverse);
    let r1 = cbfly3(
        c0[1],
        portable::cmul_dir(c1[1], w1, inverse),
        portable::cmul_dir(c2[1], w2, inverse),
        inverse,
    );
    let r2 = cbfly3(
        c0[2],
        portable::cmul_dir(c1[2], w2, inverse),
        portable::cmul_dir(c2[2], w4, inverse),
        inverse,
    );

    [
        r0[0], r1[0], r2[0], r0[1], r1[1], r2[1], r0[2], r1[2], r2[2],
    ]
}

// ============================================================================
// Half-Complex Buffer Read / Write Helpers
// ============================================================================

#[inline(always)]
fn read_hc<F: Float>(buf: &[F], base: usize, k: usize) -> Complex<F> {
    let off = base + 2 * k - 1;
    Complex::new(buf[off], buf[off + 1])
}

#[inline(always)]
fn write_hc_uninit<F: Float>(buf: &mut [MaybeUninit<F>], base: usize, k: usize, z: Complex<F>) {
    let off = base + 2 * k - 1;
    buf[off].write(z.re);
    buf[off + 1].write(z.im);
}

/// View `2 * count` contiguous reals starting at `buf[offset..offset + 2 * count]` as `&[Complex<F>]`.
#[inline(always)]
fn hc_complex_slice<F: Float>(buf: &[F], offset: usize, count: usize) -> &[Complex<F>] {
    const {
        assert!(size_of::<Complex<F>>() == 2 * size_of::<F>());
        assert!(align_of::<Complex<F>>() == align_of::<F>());
        assert!(offset_of!(Complex<F>, re) == 0);
        assert!(offset_of!(Complex<F>, im) == size_of::<F>());
    }

    let sub = &buf[offset..offset + 2 * count];

    // SAFETY: `Complex<F>` is `#[repr(C)] { re: F, im: F }` with identical alignment to `F`
    // and `sub` has exact length `2 * count`.
    unsafe { core::slice::from_raw_parts(sub.as_ptr().cast::<Complex<F>>(), count) }
}

/// View `2 * count` contiguous `MaybeUninit<F>` starting at `buf[offset..offset + 2 * count]`
/// as `&mut [MaybeUninit<Complex<F>>]`.
#[inline(always)]
fn hc_complex_slice_uninit_mut<F: Float>(
    buf: &mut [MaybeUninit<F>],
    offset: usize,
    count: usize,
) -> &mut [MaybeUninit<Complex<F>>] {
    const {
        assert!(size_of::<Complex<F>>() == 2 * size_of::<F>());
        assert!(align_of::<Complex<F>>() == align_of::<F>());
        assert!(offset_of!(Complex<F>, re) == 0);
        assert!(offset_of!(Complex<F>, im) == size_of::<F>());
    }

    let sub = &mut buf[offset..offset + 2 * count];

    // SAFETY: `MaybeUninit<Complex<F>>` has identical size and alignment to `[MaybeUninit<F>; 2]`,
    // and `sub` has exact length `2 * count`.
    unsafe {
        core::slice::from_raw_parts_mut(sub.as_mut_ptr().cast::<MaybeUninit<Complex<F>>>(), count)
    }
}

// ============================================================================
// Factorization & Plan Construction
// ============================================================================

fn factor_odd_7_smooth(mut n: usize) -> Option<Vec<OddRadix>> {
    let mut radices = Vec::new();

    while n.is_multiple_of(9) {
        radices.push(OddRadix::R9);
        n /= 9;
    }

    while n.is_multiple_of(7) {
        radices.push(OddRadix::R7);
        n /= 7;
    }

    while n.is_multiple_of(5) {
        radices.push(OddRadix::R5);
        n /= 5;
    }

    while n.is_multiple_of(3) {
        radices.push(OddRadix::R3);
        n /= 3;
    }

    (n == 1 && !radices.is_empty()).then_some(radices)
}

/// Split an odd composite `n` into `(n1, n2)` (`n1 > 1, n2 > 1, n1 * n2 == n`).
///
/// Places any non-7-smooth factor in `n1` (so it runs through native real RFFT/Rader) and
/// any 7-smooth factor in `n2` (so complex rows hit SIMD-accelerated `FftPlan`).
fn split_odd_composite(n: usize) -> Option<(usize, usize)> {
    let mut smooth = 1usize;
    let mut rem = n;

    for f in [3usize, 5, 7] {
        while rem.is_multiple_of(f) {
            smooth *= f;
            rem /= f;
        }
    }

    if smooth > 1 && rem > 1 {
        return Some((rem, smooth));
    }

    // Pure odd 7-smooth: find balanced `(n1, n2)` near `sqrt(n)` for cache-blocked large sizes.
    if rem == 1 {
        let mut c3 = 0u32;
        let mut c5 = 0u32;
        let mut c7 = 0u32;
        let mut t = n;

        while t.is_multiple_of(3) {
            c3 += 1;
            t /= 3;
        }
        while t.is_multiple_of(5) {
            c5 += 1;
            t /= 5;
        }
        while t.is_multiple_of(7) {
            c7 += 1;
            t /= 7;
        }

        let root = broomstick_core::Elementary::sqrt(n as f64) as usize;
        let mut best = 1usize;
        let mut p7 = 1usize;

        for _ in 0..=c7 {
            let mut p57 = p7;

            for _ in 0..=c5 {
                let mut d = p57;

                for _ in 0..=c3 {
                    if d <= root && d > best {
                        best = d;
                    }

                    if let Some(next) = d.checked_mul(3) {
                        d = next;
                    } else {
                        break;
                    }
                }

                if let Some(next) = p57.checked_mul(5) {
                    p57 = next;
                } else {
                    break;
                }
            }

            if let Some(next) = p7.checked_mul(7) {
                p7 = next;
            } else {
                break;
            }
        }

        let n2 = n / best;
        return (best > 1 && n2 > 1).then_some((best, n2));
    }

    // Non-7-smooth composite with no 3/5/7 factor: smallest odd divisor >= 11.
    let mut d = 11usize;
    while d * d <= n {
        if n.is_multiple_of(d) {
            return Some((d, n / d));
        }
        d += 2;
    }

    None
}

fn is_7_smooth(mut n: usize) -> bool {
    if n == 0 {
        return false;
    }

    for f in [2usize, 3, 5, 7] {
        while n.is_multiple_of(f) {
            n /= f;
        }
    }

    n == 1
}

fn mod_pow(base: usize, mut exp: usize, modulus: usize) -> usize {
    let m = modulus as u128;
    let mut b = (base as u128) % m;
    let mut acc = 1u128;

    while exp > 0 {
        if exp & 1 == 1 {
            acc = (acc * b) % m;
        }
        b = (b * b) % m;
        exp >>= 1;
    }

    acc as usize
}

fn primitive_root(p: usize) -> usize {
    let phi = p - 1;
    let mut factors = Vec::new();
    let mut rem = phi;
    let mut d = 2usize;

    while d * d <= rem {
        if rem.is_multiple_of(d) {
            factors.push(d);
            while rem.is_multiple_of(d) {
                rem /= d;
            }
        }
        d += 1;
    }

    if rem > 1 {
        factors.push(rem);
    }

    'cand: for g in 2..p {
        for &q in &factors {
            if mod_pow(g, phi / q, p) == 1 {
                continue 'cand;
            }
        }
        return g;
    }

    unreachable!("every odd prime p >= 3 has a primitive root");
}

fn build_odd_stockham_stages<F: Float>(
    len: usize,
    radices: &[OddRadix],
) -> Vec<OddStockhamStage<F>> {
    let mut stages = Vec::with_capacity(radices.len());
    let mut m = 1usize;

    for &radix in radices {
        let r = radix.factor();
        let rm = r * m;
        let q = len / rm;
        let u = (m - 1) / 2;
        let mut twiddles = Vec::with_capacity((r - 1) * u);

        for p in 1..r {
            for j in 1..=u {
                twiddles.push(twiddle(p * j, rm, false));
            }
        }

        stages.push(OddStockhamStage {
            radix,
            m,
            q,
            twiddles,
        });
        m = rm;
    }

    stages
}

fn build_odd_rader<F: Float>(
    p: usize,
    wisdom: Option<&FftWisdom>,
) -> Result<OddRaderData<F>, FftError> {
    let m = p - 1;
    let half_m = m / 2;
    let g = primitive_root(p);

    let mut pow_g = Vec::with_capacity(m);
    let mut cur = 1usize;
    for _ in 0..m {
        pow_g.push(cur);
        cur = (cur * g) % p;
    }

    let mut inv_g = Vec::with_capacity(m);
    for r in 0..m {
        inv_g.push(pow_g[(m - r) % m]);
    }
    let inv_g_half = inv_g[..half_m].to_vec();

    // Direct cyclic convolution when `p - 1` is 7-smooth; otherwise pad to smallest even 7-smooth >= 2*m - 1.
    let conv_len = if is_7_smooth(m) {
        m
    } else {
        let min_conv = m
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;
        let half_target = min_conv.div_ceil(2);
        let half_fast = next_fast_len(half_target);

        if half_fast < half_target || half_fast == usize::MAX {
            return Err(FftError::SizeOverflow);
        }

        half_fast.checked_mul(2).ok_or(FftError::SizeOverflow)?
    };

    // Build real forward & inverse Rader kernels in f64 at plan time for full double accuracy.
    let mut b_fwd = vec![0.0_f64; conv_len];
    let mut b_inv = vec![0.0_f64; conv_len];

    let angle_fn = |u: usize| -> (f64, f64) {
        let angle_pi = (2.0 * (u as f64)) / (p as f64);
        angle_pi.sin_cos_pi()
    };

    if conv_len == m {
        for d in 0..m {
            let (sf, cf) = angle_fn(inv_g[d]);
            b_fwd[d] = cf - sf;

            let (si, ci) = angle_fn(pow_g[d]);
            b_inv[d] = ci - si;
        }
    } else {
        let (sf0, cf0) = angle_fn(inv_g[0]);
        b_fwd[0] = cf0 - sf0;

        let (si0, ci0) = angle_fn(pow_g[0]);
        b_inv[0] = ci0 - si0;

        for d in 1..m {
            let (sf_pos, cf_pos) = angle_fn(inv_g[d]);
            b_fwd[d] = cf_pos - sf_pos;
            let (sf_neg, cf_neg) = angle_fn(inv_g[m - d]);
            b_fwd[conv_len - d] = cf_neg - sf_neg;

            let (si_pos, ci_pos) = angle_fn(pow_g[d]);
            b_inv[d] = ci_pos - si_pos;
            let (si_neg, ci_neg) = angle_fn(pow_g[m - d]);
            b_inv[conv_len - d] = ci_neg - si_neg;
        }
    }

    let rfft_f64 = RfftPlan::<f64>::new(conv_len)?;
    let kf_raw = rfft_f64.forward(&b_fwd)?;
    let ki_raw = rfft_f64.forward(&b_inv)?;

    let scale_fwd = 0.5 / (conv_len as f64);
    let scale_inv = 1.0 / (conv_len as f64);

    let kernel_fwd: Vec<Complex<F>> = kf_raw
        .into_iter()
        .map(|z| Complex::new(F::from_f64(z.re * scale_fwd), F::from_f64(z.im * scale_fwd)))
        .collect();
    let kernel_inv: Vec<Complex<F>> = ki_raw
        .into_iter()
        .map(|z| Complex::new(F::from_f64(z.re * scale_inv), F::from_f64(z.im * scale_inv)))
        .collect();

    let rfft_plan = match wisdom {
        Some(w) => RfftPlan::with_wisdom(conv_len, w)?,
        None => RfftPlan::new(conv_len)?,
    };

    Ok(OddRaderData {
        m,
        conv_len,
        pow_g,
        inv_g_half,
        kernel_fwd,
        kernel_inv,
        rfft_plan: Box::new(rfft_plan),
    })
}

fn build_odd_composite<F: Float>(
    n1: usize,
    n2: usize,
    wisdom: Option<&FftWisdom>,
) -> Result<OddCompositeData<F>, FftError> {
    let len = n1.checked_mul(n2).ok_or(FftError::SizeOverflow)?;
    let h1 = (n1 - 1) / 2;

    let (rfft1, rfft2, fft2) = match wisdom {
        Some(w) => (
            RfftPlan::with_wisdom(n1, w)?,
            RfftPlan::with_wisdom(n2, w)?,
            FftPlan::with_wisdom(n2, w)?,
        ),
        None => (RfftPlan::new(n1)?, RfftPlan::new(n2)?, FftPlan::new(n2)?),
    };

    let tw_len = h1.checked_mul(n2 - 1).ok_or(FftError::SizeOverflow)?;
    let mut twiddles = Vec::with_capacity(tw_len);

    for j in 1..=h1 {
        for c in 1..n2 {
            let prod = ((c as u128) * (j as u128)) % (len as u128);
            twiddles.push(twiddle(prod as usize, len, false));
        }
    }

    Ok(OddCompositeData {
        n1,
        n2,
        rfft1: Box::new(rfft1),
        rfft2: Box::new(rfft2),
        fft2: Box::new(fft2),
        twiddles,
    })
}

impl<F: Float> OddRfftPlan<F> {
    /// Build a native odd-length RFFT plan for odd `len >= 3`.
    pub(crate) fn new(len: usize, wisdom: Option<&FftWisdom>) -> Result<Self, FftError> {
        debug_assert!(len >= 3 && !len.is_multiple_of(2));

        let kind = match len {
            3 => OddRfftKind::Fixed3,
            5 => OddRfftKind::Fixed5,
            7 => OddRfftKind::Fixed7,
            _ => {
                if let Some(radices) = factor_odd_7_smooth(len) {
                    if len > ODD_COMPOSITE_SMOOTH_THRESHOLD
                        && let Some((n1, n2)) = split_odd_composite(len)
                    {
                        OddRfftKind::Composite(Box::new(build_odd_composite(n1, n2, wisdom)?))
                    } else {
                        let stages = build_odd_stockham_stages(len, &radices);
                        OddRfftKind::Stockham { len, stages }
                    }
                } else if let Some((n1, n2)) = split_odd_composite(len) {
                    OddRfftKind::Composite(Box::new(build_odd_composite(n1, n2, wisdom)?))
                } else {
                    OddRfftKind::Rader(Box::new(build_odd_rader(len, wisdom)?))
                }
            }
        };

        Ok(Self { kind })
    }

    pub(crate) fn forward_scratch_req(&self) -> StackReq {
        match &self.kind {
            OddRfftKind::Fixed3 | OddRfftKind::Fixed5 | OddRfftKind::Fixed7 => StackReq::EMPTY,
            OddRfftKind::Stockham { len, stages } => match stages.len() {
                0 | 1 => StackReq::EMPTY,
                2 => StackReq::new::<F>(*len),
                _ => StackReq::new::<F>(*len).and(StackReq::new::<F>(*len)),
            },
            OddRfftKind::Rader(r) => {
                let spec_len = r.conv_len / 2 + 1;
                let inner_req = r
                    .rfft_plan
                    .forward_scratch_req()
                    .or(r.rfft_plan.inverse_scratch_req());

                StackReq::new::<F>(r.conv_len)
                    .and(StackReq::new::<Complex<F>>(spec_len))
                    .and(inner_req)
            }
            OddRfftKind::Composite(c) => {
                let h1 = (c.n1 - 1) / 2;
                let h2 = (c.n2 - 1) / 2;
                let y_dc = StackReq::new::<F>(c.n2);
                let y_bins = StackReq::new::<Complex<F>>(h1 * c.n2);
                let step1 = StackReq::new::<F>(c.n1)
                    .and(StackReq::new::<Complex<F>>(h1 + 1))
                    .and(c.rfft1.forward_scratch_req());
                let step2a = StackReq::new::<Complex<F>>(h2 + 1).and(c.rfft2.forward_scratch_req());
                let step2b = c.fft2.scratch_req();

                y_dc.and(y_bins)
                    .and(StackReq::any_of(&[step1, step2a, step2b]))
            }
        }
    }

    pub(crate) fn inverse_scratch_req(&self) -> StackReq {
        match &self.kind {
            OddRfftKind::Fixed3 | OddRfftKind::Fixed5 | OddRfftKind::Fixed7 => StackReq::EMPTY,
            OddRfftKind::Stockham { len, stages } => match stages.len() {
                0 | 1 => StackReq::EMPTY,
                2 => StackReq::new::<F>(*len),
                _ => StackReq::new::<F>(*len).and(StackReq::new::<F>(*len)),
            },
            OddRfftKind::Rader(r) => {
                let spec_len = r.conv_len / 2 + 1;
                let inner_req = r
                    .rfft_plan
                    .forward_scratch_req()
                    .or(r.rfft_plan.inverse_scratch_req());

                StackReq::new::<F>(r.conv_len)
                    .and(StackReq::new::<Complex<F>>(spec_len))
                    .and(inner_req)
            }
            OddRfftKind::Composite(c) => {
                let h1 = (c.n1 - 1) / 2;
                let h2 = (c.n2 - 1) / 2;
                let y_dc = StackReq::new::<F>(c.n2);
                let y_bins = StackReq::new::<Complex<F>>(h1 * c.n2);
                let step1a = StackReq::new::<Complex<F>>(h2 + 1).and(c.rfft2.inverse_scratch_req());
                let step1b = c.fft2.scratch_req();
                let step2 = StackReq::new::<Complex<F>>(h1 + 1)
                    .and(StackReq::new::<F>(c.n1))
                    .and(c.rfft1.inverse_scratch_req());

                y_dc.and(y_bins)
                    .and(StackReq::any_of(&[step1a, step1b, step2]))
            }
        }
    }

    pub(crate) fn estimated_bytes(&self) -> usize {
        match &self.kind {
            OddRfftKind::Fixed3 | OddRfftKind::Fixed5 | OddRfftKind::Fixed7 => 0,
            OddRfftKind::Stockham { stages, .. } => stages
                .iter()
                .map(|s| {
                    size_of::<OddStockhamStage<F>>() + s.twiddles.len() * size_of::<Complex<F>>()
                })
                .sum(),
            OddRfftKind::Rader(r) => {
                size_of::<OddRaderData<F>>()
                    + (r.pow_g.len() + r.inv_g_half.len()) * size_of::<usize>()
                    + (r.kernel_fwd.len() + r.kernel_inv.len()) * size_of::<Complex<F>>()
                    + r.rfft_plan.estimated_bytes()
            }
            OddRfftKind::Composite(c) => {
                size_of::<OddCompositeData<F>>()
                    + c.twiddles.len() * size_of::<Complex<F>>()
                    + c.rfft1.estimated_bytes()
                    + c.rfft2.estimated_bytes()
                    + c.fft2.estimated_bytes()
            }
        }
    }

    pub(crate) fn forward_unchecked(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) {
        match &self.kind {
            OddRfftKind::Fixed3 => {
                let (y0, y1) = rfft_bfly3(input[0], input[1], input[2]);
                output[0] = Complex::new(y0, F::ZERO);
                output[1] = y1;
            }
            OddRfftKind::Fixed5 => {
                let (y0, y1, y2) = rfft_bfly5(input[0], input[1], input[2], input[3], input[4]);
                output[0] = Complex::new(y0, F::ZERO);
                output[1] = y1;
                output[2] = y2;
            }
            OddRfftKind::Fixed7 => {
                let (y0, y1, y2, y3) = rfft_bfly7(
                    input[0], input[1], input[2], input[3], input[4], input[5], input[6],
                );
                output[0] = Complex::new(y0, F::ZERO);
                output[1] = y1;
                output[2] = y2;
                output[3] = y3;
            }
            OddRfftKind::Stockham { len, stages } => {
                exec_stockham_forward(*len, stages, input, output, stack);
            }
            OddRfftKind::Rader(r) => {
                exec_rader_forward(r, input, output, stack);
            }
            OddRfftKind::Composite(c) => {
                exec_composite_forward(c, input, output, stack);
            }
        }
    }

    pub(crate) fn inverse_scaled_unchecked(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        scale: Option<F>,
        stack: &mut MemStack,
    ) {
        match &self.kind {
            OddRfftKind::Fixed3 => {
                let vals = irfft_bfly3(spectrum[0].re, spectrum[1]);
                write_scaled_array(output, &vals, scale);
            }
            OddRfftKind::Fixed5 => {
                let vals = irfft_bfly5(spectrum[0].re, spectrum[1], spectrum[2]);
                write_scaled_array(output, &vals, scale);
            }
            OddRfftKind::Fixed7 => {
                let vals = irfft_bfly7(spectrum[0].re, spectrum[1], spectrum[2], spectrum[3]);
                write_scaled_array(output, &vals, scale);
            }
            OddRfftKind::Stockham { len, stages } => {
                exec_stockham_inverse(*len, stages, spectrum, output, scale, stack);
            }
            OddRfftKind::Rader(r) => {
                exec_rader_inverse(r, spectrum, output, scale, stack);
            }
            OddRfftKind::Composite(c) => {
                exec_composite_inverse(c, spectrum, output, scale, stack);
            }
        }
    }
}

#[inline(always)]
fn write_scaled_array<F: Float, const R: usize>(dst: &mut [F], vals: &[F; R], scale: Option<F>) {
    if let Some(s) = scale {
        for (d, &v) in dst[..R].iter_mut().zip(vals.iter()) {
            *d = v * s;
        }
    } else {
        dst[..R].copy_from_slice(vals);
    }
}

// ============================================================================
// Native Real-Valued Odd Stockham Execution (Forward DIT & Inverse DIF)
// ============================================================================

fn exec_stockham_forward<F: Float>(
    len: usize,
    stages: &[OddStockhamStage<F>],
    input: &[F],
    output: &mut [Complex<F>],
    stack: &mut MemStack,
) {
    match stages.len() {
        0 => {}
        1 => {
            // Single-stage (`N = 9`, `m = 1, q = 1`): direct input -> output.
            stockham_fwd_final_stage(&stages[0], input, output);
        }
        2 => {
            let (buf_a_uninit, _) = stack.make_uninit::<F>(len);
            stockham_fwd_hc_stage(&stages[0], input, buf_a_uninit);

            // SAFETY: stage 0 initialized every index `0..len` of `buf_a_uninit`.
            let buf_a = unsafe { assume_init_slice_mut(buf_a_uninit) };
            stockham_fwd_final_stage(&stages[1], buf_a, output);
        }
        n_stages => {
            let (buf_a_uninit, rest) = stack.make_uninit::<F>(len);
            let (buf_b_uninit, _) = rest.make_uninit::<F>(len);

            stockham_fwd_hc_stage(&stages[0], input, buf_a_uninit);

            // SAFETY: stage 0 initialized all `len` entries of `buf_a_uninit`.
            let mut src_a_init = true;
            let mut initialized_b = false;

            for stage in &stages[1..n_stages - 1] {
                if src_a_init {
                    // SAFETY: `buf_a_uninit` is initialized from the previous stage.
                    let src = unsafe { assume_init_slice_mut(buf_a_uninit) };
                    stockham_fwd_hc_stage(stage, src, buf_b_uninit);
                    initialized_b = true;
                } else {
                    debug_assert!(initialized_b);
                    // SAFETY: `buf_b_uninit` is initialized from the previous stage.
                    let src = unsafe { assume_init_slice_mut(buf_b_uninit) };
                    stockham_fwd_hc_stage(stage, src, buf_a_uninit);
                }

                src_a_init = !src_a_init;
            }

            let last = &stages[n_stages - 1];
            if src_a_init {
                // SAFETY: `buf_a_uninit` holds the output of stage `n_stages - 2`.
                let src = unsafe { assume_init_slice_mut(buf_a_uninit) };
                stockham_fwd_final_stage(last, src, output);
            } else {
                debug_assert!(initialized_b);
                // SAFETY: `buf_b_uninit` holds the output of stage `n_stages - 2`.
                let src = unsafe { assume_init_slice_mut(buf_b_uninit) };
                stockham_fwd_final_stage(last, src, output);
            }
        }
    }
}

fn exec_stockham_inverse<F: Float>(
    len: usize,
    stages: &[OddStockhamStage<F>],
    spectrum: &[Complex<F>],
    output: &mut [F],
    scale: Option<F>,
    stack: &mut MemStack,
) {
    match stages.len() {
        0 => {}
        1 => {
            // Single-stage (`N = 9`, `m = 1, q = 1`): direct spectrum -> real output.
            debug_assert_eq!(stages[0].radix, OddRadix::R9);
            let vals = irfft_bfly9(
                spectrum[0].re,
                [spectrum[1], spectrum[2], spectrum[3], spectrum[4]],
            );
            write_scaled_array(output, &vals, scale);
        }
        2 => {
            let (buf_a_uninit, _) = stack.make_uninit::<F>(len);
            stockham_inv_first_stage(&stages[1], spectrum, buf_a_uninit);

            // SAFETY: first inverse stage wrote all `len` entries of `buf_a_uninit`.
            let buf_a = unsafe { assume_init_slice_mut(buf_a_uninit) };
            stockham_inv_final_stage(&stages[0], buf_a, output, scale);
        }
        n_stages => {
            let (buf_a_uninit, rest) = stack.make_uninit::<F>(len);
            let (buf_b_uninit, _) = rest.make_uninit::<F>(len);

            stockham_inv_first_stage(&stages[n_stages - 1], spectrum, buf_a_uninit);

            let mut src_a_init = true;
            let mut initialized_b = false;

            for stage in stages[1..n_stages - 1].iter().rev() {
                if src_a_init {
                    // SAFETY: `buf_a_uninit` is initialized from the previous stage.
                    let src = unsafe { assume_init_slice_mut(buf_a_uninit) };
                    stockham_inv_hc_stage(stage, src, buf_b_uninit);
                    initialized_b = true;
                } else {
                    debug_assert!(initialized_b);
                    // SAFETY: `buf_b_uninit` is initialized from the previous stage.
                    let src = unsafe { assume_init_slice_mut(buf_b_uninit) };
                    stockham_inv_hc_stage(stage, src, buf_a_uninit);
                }

                src_a_init = !src_a_init;
            }

            if src_a_init {
                // SAFETY: `buf_a_uninit` holds the output of stage `1`.
                let src = unsafe { assume_init_slice_mut(buf_a_uninit) };
                stockham_inv_final_stage(&stages[0], src, output, scale);
            } else {
                debug_assert!(initialized_b);
                // SAFETY: `buf_b_uninit` holds the output of stage `1`.
                let src = unsafe { assume_init_slice_mut(buf_b_uninit) };
                stockham_inv_final_stage(&stages[0], src, output, scale);
            }
        }
    }
}

/// Forward DIT stage writing into a half-complex scratch slice `dst` (`q > 1`).
fn stockham_fwd_hc_stage<F: Float>(
    stage: &OddStockhamStage<F>,
    src: &[F],
    dst: &mut [MaybeUninit<F>],
) {
    let m = stage.m;
    let q = stage.q;
    let r = stage.radix.factor();
    let rm = r * m;
    let u = (m - 1) / 2;
    let tw = &stage.twiddles;

    // Stage 0 (`m == 1`): purely real-input butterflies, zero twiddles.
    if m == 1 {
        match stage.radix {
            OddRadix::R3 => {
                for lane in 0..q {
                    let (y0, y1) = rfft_bfly3(src[lane], src[q + lane], src[2 * q + lane]);
                    let d = lane * 3;
                    dst[d].write(y0);
                    dst[d + 1].write(y1.re);
                    dst[d + 2].write(y1.im);
                }
            }
            OddRadix::R5 => {
                for lane in 0..q {
                    let (y0, y1, y2) = rfft_bfly5(
                        src[lane],
                        src[q + lane],
                        src[2 * q + lane],
                        src[3 * q + lane],
                        src[4 * q + lane],
                    );
                    let d = lane * 5;
                    dst[d].write(y0);
                    dst[d + 1].write(y1.re);
                    dst[d + 2].write(y1.im);
                    dst[d + 3].write(y2.re);
                    dst[d + 4].write(y2.im);
                }
            }
            OddRadix::R7 => {
                for lane in 0..q {
                    let (y0, y1, y2, y3) = rfft_bfly7(
                        src[lane],
                        src[q + lane],
                        src[2 * q + lane],
                        src[3 * q + lane],
                        src[4 * q + lane],
                        src[5 * q + lane],
                        src[6 * q + lane],
                    );
                    let d = lane * 7;
                    dst[d].write(y0);
                    dst[d + 1].write(y1.re);
                    dst[d + 2].write(y1.im);
                    dst[d + 3].write(y2.re);
                    dst[d + 4].write(y2.im);
                    dst[d + 5].write(y3.re);
                    dst[d + 6].write(y3.im);
                }
            }
            OddRadix::R9 => {
                for lane in 0..q {
                    let (y0, y) = rfft_bfly9([
                        src[lane],
                        src[q + lane],
                        src[2 * q + lane],
                        src[3 * q + lane],
                        src[4 * q + lane],
                        src[5 * q + lane],
                        src[6 * q + lane],
                        src[7 * q + lane],
                        src[8 * q + lane],
                    ]);
                    let d = lane * 9;
                    dst[d].write(y0);
                    for a in 0..4 {
                        dst[d + 2 * a + 1].write(y[a].re);
                        dst[d + 2 * a + 2].write(y[a].im);
                    }
                }
            }
        }

        return;
    }

    // `m > 1`: DC (`j = 0`) real-input pass across all lanes.
    let qm = q * m;
    for lane in 0..q {
        let s0 = lane * m;
        let d0 = lane * rm;

        match stage.radix {
            OddRadix::R3 => {
                let (y0, y1) = rfft_bfly3(src[s0], src[s0 + qm], src[s0 + 2 * qm]);
                dst[d0].write(y0);
                write_hc_uninit(dst, d0, m, y1);
            }
            OddRadix::R5 => {
                let (y0, y1, y2) = rfft_bfly5(
                    src[s0],
                    src[s0 + qm],
                    src[s0 + 2 * qm],
                    src[s0 + 3 * qm],
                    src[s0 + 4 * qm],
                );
                dst[d0].write(y0);
                write_hc_uninit(dst, d0, m, y1);
                write_hc_uninit(dst, d0, 2 * m, y2);
            }
            OddRadix::R7 => {
                let (y0, y1, y2, y3) = rfft_bfly7(
                    src[s0],
                    src[s0 + qm],
                    src[s0 + 2 * qm],
                    src[s0 + 3 * qm],
                    src[s0 + 4 * qm],
                    src[s0 + 5 * qm],
                    src[s0 + 6 * qm],
                );
                dst[d0].write(y0);
                write_hc_uninit(dst, d0, m, y1);
                write_hc_uninit(dst, d0, 2 * m, y2);
                write_hc_uninit(dst, d0, 3 * m, y3);
            }
            OddRadix::R9 => {
                let (y0, y) = rfft_bfly9([
                    src[s0],
                    src[s0 + qm],
                    src[s0 + 2 * qm],
                    src[s0 + 3 * qm],
                    src[s0 + 4 * qm],
                    src[s0 + 5 * qm],
                    src[s0 + 6 * qm],
                    src[s0 + 7 * qm],
                    src[s0 + 8 * qm],
                ]);
                dst[d0].write(y0);
                write_hc_uninit(dst, d0, m, y[0]);
                write_hc_uninit(dst, d0, 2 * m, y[1]);
                write_hc_uninit(dst, d0, 3 * m, y[2]);
                write_hc_uninit(dst, d0, 4 * m, y[3]);
            }
        }
    }

    // Complex frequency bins `j in 1..=u`: choose loop order to hoist twiddles when `u < q`
    // and stream contiguous `Complex<F>` slices without bounds checks when `u >= q`.
    match stage.radix {
        OddRadix::R3 => {
            if u < q {
                for j in 1..=u {
                    let w1 = tw[j - 1];
                    let w2 = tw[u + j - 1];

                    for lane in 0..q {
                        let s0 = lane * m;
                        let d0 = lane * rm;
                        let out = cbfly3(
                            read_hc(src, s0, j),
                            portable::cmul(read_hc(src, s0 + qm, j), w1),
                            portable::cmul(read_hc(src, s0 + 2 * qm, j), w2),
                            false,
                        );
                        write_hc_uninit(dst, d0, j, out[0]);
                        write_hc_uninit(dst, d0, m + j, out[1]);
                        write_hc_uninit(dst, d0, m - j, out[2].conj());
                    }
                }
            } else {
                let tw1 = &tw[..u];
                let tw2 = &tw[u..2 * u];

                for lane in 0..q {
                    let s0 = lane * m;
                    let d0 = lane * rm;
                    let x0s = hc_complex_slice(src, s0 + 1, u);
                    let x1s = hc_complex_slice(src, s0 + qm + 1, u);
                    let x2s = hc_complex_slice(src, s0 + 2 * qm + 1, u);
                    let dc = hc_complex_slice_uninit_mut(dst, d0 + 1, (rm - 1) / 2);

                    for idx in 0..u {
                        let out = cbfly3(
                            x0s[idx],
                            portable::cmul(x1s[idx], tw1[idx]),
                            portable::cmul(x2s[idx], tw2[idx]),
                            false,
                        );
                        dc[idx].write(out[0]);
                        dc[m + idx].write(out[1]);
                        dc[m - 2 - idx].write(out[2].conj());
                    }
                }
            }
        }
        OddRadix::R5 => {
            if u < q {
                for j in 1..=u {
                    let w1 = tw[j - 1];
                    let w2 = tw[u + j - 1];
                    let w3 = tw[2 * u + j - 1];
                    let w4 = tw[3 * u + j - 1];

                    for lane in 0..q {
                        let s0 = lane * m;
                        let d0 = lane * rm;
                        let out = cbfly5(
                            [
                                read_hc(src, s0, j),
                                portable::cmul(read_hc(src, s0 + qm, j), w1),
                                portable::cmul(read_hc(src, s0 + 2 * qm, j), w2),
                                portable::cmul(read_hc(src, s0 + 3 * qm, j), w3),
                                portable::cmul(read_hc(src, s0 + 4 * qm, j), w4),
                            ],
                            false,
                        );
                        write_hc_uninit(dst, d0, j, out[0]);
                        write_hc_uninit(dst, d0, m + j, out[1]);
                        write_hc_uninit(dst, d0, 2 * m + j, out[2]);
                        write_hc_uninit(dst, d0, 2 * m - j, out[3].conj());
                        write_hc_uninit(dst, d0, m - j, out[4].conj());
                    }
                }
            } else {
                let tw1 = &tw[..u];
                let tw2 = &tw[u..2 * u];
                let tw3 = &tw[2 * u..3 * u];
                let tw4 = &tw[3 * u..4 * u];

                for lane in 0..q {
                    let s0 = lane * m;
                    let d0 = lane * rm;
                    let x0s = hc_complex_slice(src, s0 + 1, u);
                    let x1s = hc_complex_slice(src, s0 + qm + 1, u);
                    let x2s = hc_complex_slice(src, s0 + 2 * qm + 1, u);
                    let x3s = hc_complex_slice(src, s0 + 3 * qm + 1, u);
                    let x4s = hc_complex_slice(src, s0 + 4 * qm + 1, u);
                    let dc = hc_complex_slice_uninit_mut(dst, d0 + 1, (rm - 1) / 2);

                    for idx in 0..u {
                        let out = cbfly5(
                            [
                                x0s[idx],
                                portable::cmul(x1s[idx], tw1[idx]),
                                portable::cmul(x2s[idx], tw2[idx]),
                                portable::cmul(x3s[idx], tw3[idx]),
                                portable::cmul(x4s[idx], tw4[idx]),
                            ],
                            false,
                        );
                        dc[idx].write(out[0]);
                        dc[m + idx].write(out[1]);
                        dc[2 * m + idx].write(out[2]);
                        dc[2 * m - 2 - idx].write(out[3].conj());
                        dc[m - 2 - idx].write(out[4].conj());
                    }
                }
            }
        }
        OddRadix::R7 => {
            if u < q {
                for j in 1..=u {
                    let w = [
                        tw[j - 1],
                        tw[u + j - 1],
                        tw[2 * u + j - 1],
                        tw[3 * u + j - 1],
                        tw[4 * u + j - 1],
                        tw[5 * u + j - 1],
                    ];

                    for lane in 0..q {
                        let s0 = lane * m;
                        let d0 = lane * rm;
                        let out = cbfly7(
                            [
                                read_hc(src, s0, j),
                                portable::cmul(read_hc(src, s0 + qm, j), w[0]),
                                portable::cmul(read_hc(src, s0 + 2 * qm, j), w[1]),
                                portable::cmul(read_hc(src, s0 + 3 * qm, j), w[2]),
                                portable::cmul(read_hc(src, s0 + 4 * qm, j), w[3]),
                                portable::cmul(read_hc(src, s0 + 5 * qm, j), w[4]),
                                portable::cmul(read_hc(src, s0 + 6 * qm, j), w[5]),
                            ],
                            false,
                        );
                        write_hc_uninit(dst, d0, j, out[0]);
                        write_hc_uninit(dst, d0, m + j, out[1]);
                        write_hc_uninit(dst, d0, 2 * m + j, out[2]);
                        write_hc_uninit(dst, d0, 3 * m + j, out[3]);
                        write_hc_uninit(dst, d0, 3 * m - j, out[4].conj());
                        write_hc_uninit(dst, d0, 2 * m - j, out[5].conj());
                        write_hc_uninit(dst, d0, m - j, out[6].conj());
                    }
                }
            } else {
                let tw1 = &tw[..u];
                let tw2 = &tw[u..2 * u];
                let tw3 = &tw[2 * u..3 * u];
                let tw4 = &tw[3 * u..4 * u];
                let tw5 = &tw[4 * u..5 * u];
                let tw6 = &tw[5 * u..6 * u];

                for lane in 0..q {
                    let s0 = lane * m;
                    let d0 = lane * rm;
                    let x0s = hc_complex_slice(src, s0 + 1, u);
                    let x1s = hc_complex_slice(src, s0 + qm + 1, u);
                    let x2s = hc_complex_slice(src, s0 + 2 * qm + 1, u);
                    let x3s = hc_complex_slice(src, s0 + 3 * qm + 1, u);
                    let x4s = hc_complex_slice(src, s0 + 4 * qm + 1, u);
                    let x5s = hc_complex_slice(src, s0 + 5 * qm + 1, u);
                    let x6s = hc_complex_slice(src, s0 + 6 * qm + 1, u);
                    let dc = hc_complex_slice_uninit_mut(dst, d0 + 1, (rm - 1) / 2);

                    for idx in 0..u {
                        let out = cbfly7(
                            [
                                x0s[idx],
                                portable::cmul(x1s[idx], tw1[idx]),
                                portable::cmul(x2s[idx], tw2[idx]),
                                portable::cmul(x3s[idx], tw3[idx]),
                                portable::cmul(x4s[idx], tw4[idx]),
                                portable::cmul(x5s[idx], tw5[idx]),
                                portable::cmul(x6s[idx], tw6[idx]),
                            ],
                            false,
                        );
                        dc[idx].write(out[0]);
                        dc[m + idx].write(out[1]);
                        dc[2 * m + idx].write(out[2]);
                        dc[3 * m + idx].write(out[3]);
                        dc[3 * m - 2 - idx].write(out[4].conj());
                        dc[2 * m - 2 - idx].write(out[5].conj());
                        dc[m - 2 - idx].write(out[6].conj());
                    }
                }
            }
        }
        OddRadix::R9 => {
            if u < q {
                for j in 1..=u {
                    let w = [
                        tw[j - 1],
                        tw[u + j - 1],
                        tw[2 * u + j - 1],
                        tw[3 * u + j - 1],
                        tw[4 * u + j - 1],
                        tw[5 * u + j - 1],
                        tw[6 * u + j - 1],
                        tw[7 * u + j - 1],
                    ];

                    for lane in 0..q {
                        let s0 = lane * m;
                        let d0 = lane * rm;
                        let out = cbfly9(
                            [
                                read_hc(src, s0, j),
                                portable::cmul(read_hc(src, s0 + qm, j), w[0]),
                                portable::cmul(read_hc(src, s0 + 2 * qm, j), w[1]),
                                portable::cmul(read_hc(src, s0 + 3 * qm, j), w[2]),
                                portable::cmul(read_hc(src, s0 + 4 * qm, j), w[3]),
                                portable::cmul(read_hc(src, s0 + 5 * qm, j), w[4]),
                                portable::cmul(read_hc(src, s0 + 6 * qm, j), w[5]),
                                portable::cmul(read_hc(src, s0 + 7 * qm, j), w[6]),
                                portable::cmul(read_hc(src, s0 + 8 * qm, j), w[7]),
                            ],
                            false,
                        );
                        write_hc_uninit(dst, d0, j, out[0]);
                        write_hc_uninit(dst, d0, m + j, out[1]);
                        write_hc_uninit(dst, d0, 2 * m + j, out[2]);
                        write_hc_uninit(dst, d0, 3 * m + j, out[3]);
                        write_hc_uninit(dst, d0, 4 * m + j, out[4]);
                        write_hc_uninit(dst, d0, 4 * m - j, out[5].conj());
                        write_hc_uninit(dst, d0, 3 * m - j, out[6].conj());
                        write_hc_uninit(dst, d0, 2 * m - j, out[7].conj());
                        write_hc_uninit(dst, d0, m - j, out[8].conj());
                    }
                }
            } else {
                let tw1 = &tw[..u];
                let tw2 = &tw[u..2 * u];
                let tw3 = &tw[2 * u..3 * u];
                let tw4 = &tw[3 * u..4 * u];
                let tw5 = &tw[4 * u..5 * u];
                let tw6 = &tw[5 * u..6 * u];
                let tw7 = &tw[6 * u..7 * u];
                let tw8 = &tw[7 * u..8 * u];

                for lane in 0..q {
                    let s0 = lane * m;
                    let d0 = lane * rm;
                    let x0s = hc_complex_slice(src, s0 + 1, u);
                    let x1s = hc_complex_slice(src, s0 + qm + 1, u);
                    let x2s = hc_complex_slice(src, s0 + 2 * qm + 1, u);
                    let x3s = hc_complex_slice(src, s0 + 3 * qm + 1, u);
                    let x4s = hc_complex_slice(src, s0 + 4 * qm + 1, u);
                    let x5s = hc_complex_slice(src, s0 + 5 * qm + 1, u);
                    let x6s = hc_complex_slice(src, s0 + 6 * qm + 1, u);
                    let x7s = hc_complex_slice(src, s0 + 7 * qm + 1, u);
                    let x8s = hc_complex_slice(src, s0 + 8 * qm + 1, u);
                    let dc = hc_complex_slice_uninit_mut(dst, d0 + 1, (rm - 1) / 2);

                    for idx in 0..u {
                        let out = cbfly9(
                            [
                                x0s[idx],
                                portable::cmul(x1s[idx], tw1[idx]),
                                portable::cmul(x2s[idx], tw2[idx]),
                                portable::cmul(x3s[idx], tw3[idx]),
                                portable::cmul(x4s[idx], tw4[idx]),
                                portable::cmul(x5s[idx], tw5[idx]),
                                portable::cmul(x6s[idx], tw6[idx]),
                                portable::cmul(x7s[idx], tw7[idx]),
                                portable::cmul(x8s[idx], tw8[idx]),
                            ],
                            false,
                        );
                        dc[idx].write(out[0]);
                        dc[m + idx].write(out[1]);
                        dc[2 * m + idx].write(out[2]);
                        dc[3 * m + idx].write(out[3]);
                        dc[4 * m + idx].write(out[4]);
                        dc[4 * m - 2 - idx].write(out[5].conj());
                        dc[3 * m - 2 - idx].write(out[6].conj());
                        dc[2 * m - 2 - idx].write(out[7].conj());
                        dc[m - 2 - idx].write(out[8].conj());
                    }
                }
            }
        }
    }
}

/// Final forward DIT stage (`q == 1`), writing directly into Hermitian `output: &mut [Complex<F>]`.
fn stockham_fwd_final_stage<F: Float>(
    stage: &OddStockhamStage<F>,
    src: &[F],
    output: &mut [Complex<F>],
) {
    debug_assert_eq!(stage.q, 1);

    let m = stage.m;
    let u = (m - 1) / 2;
    let tw = &stage.twiddles;

    match stage.radix {
        OddRadix::R3 => {
            let (y0, y1) = rfft_bfly3(src[0], src[m], src[2 * m]);
            output[0] = Complex::new(y0, F::ZERO);
            output[m] = y1;

            if u > 0 {
                let x0s = hc_complex_slice(src, 1, u);
                let x1s = hc_complex_slice(src, m + 1, u);
                let x2s = hc_complex_slice(src, 2 * m + 1, u);
                let tw1 = &tw[..u];
                let tw2 = &tw[u..2 * u];

                for idx in 0..u {
                    let out = cbfly3(
                        x0s[idx],
                        portable::cmul(x1s[idx], tw1[idx]),
                        portable::cmul(x2s[idx], tw2[idx]),
                        false,
                    );
                    let j = idx + 1;
                    output[j] = out[0];
                    output[m + j] = out[1];
                    output[m - j] = out[2].conj();
                }
            }
        }
        OddRadix::R5 => {
            let (y0, y1, y2) = rfft_bfly5(src[0], src[m], src[2 * m], src[3 * m], src[4 * m]);
            output[0] = Complex::new(y0, F::ZERO);
            output[m] = y1;
            output[2 * m] = y2;

            if u > 0 {
                let x0s = hc_complex_slice(src, 1, u);
                let x1s = hc_complex_slice(src, m + 1, u);
                let x2s = hc_complex_slice(src, 2 * m + 1, u);
                let x3s = hc_complex_slice(src, 3 * m + 1, u);
                let x4s = hc_complex_slice(src, 4 * m + 1, u);
                let tw1 = &tw[..u];
                let tw2 = &tw[u..2 * u];
                let tw3 = &tw[2 * u..3 * u];
                let tw4 = &tw[3 * u..4 * u];

                for idx in 0..u {
                    let out = cbfly5(
                        [
                            x0s[idx],
                            portable::cmul(x1s[idx], tw1[idx]),
                            portable::cmul(x2s[idx], tw2[idx]),
                            portable::cmul(x3s[idx], tw3[idx]),
                            portable::cmul(x4s[idx], tw4[idx]),
                        ],
                        false,
                    );
                    let j = idx + 1;
                    output[j] = out[0];
                    output[m + j] = out[1];
                    output[2 * m + j] = out[2];
                    output[2 * m - j] = out[3].conj();
                    output[m - j] = out[4].conj();
                }
            }
        }
        OddRadix::R7 => {
            let (y0, y1, y2, y3) = rfft_bfly7(
                src[0],
                src[m],
                src[2 * m],
                src[3 * m],
                src[4 * m],
                src[5 * m],
                src[6 * m],
            );
            output[0] = Complex::new(y0, F::ZERO);
            output[m] = y1;
            output[2 * m] = y2;
            output[3 * m] = y3;

            if u > 0 {
                let x0s = hc_complex_slice(src, 1, u);
                let x1s = hc_complex_slice(src, m + 1, u);
                let x2s = hc_complex_slice(src, 2 * m + 1, u);
                let x3s = hc_complex_slice(src, 3 * m + 1, u);
                let x4s = hc_complex_slice(src, 4 * m + 1, u);
                let x5s = hc_complex_slice(src, 5 * m + 1, u);
                let x6s = hc_complex_slice(src, 6 * m + 1, u);
                let tw1 = &tw[..u];
                let tw2 = &tw[u..2 * u];
                let tw3 = &tw[2 * u..3 * u];
                let tw4 = &tw[3 * u..4 * u];
                let tw5 = &tw[4 * u..5 * u];
                let tw6 = &tw[5 * u..6 * u];

                for idx in 0..u {
                    let out = cbfly7(
                        [
                            x0s[idx],
                            portable::cmul(x1s[idx], tw1[idx]),
                            portable::cmul(x2s[idx], tw2[idx]),
                            portable::cmul(x3s[idx], tw3[idx]),
                            portable::cmul(x4s[idx], tw4[idx]),
                            portable::cmul(x5s[idx], tw5[idx]),
                            portable::cmul(x6s[idx], tw6[idx]),
                        ],
                        false,
                    );
                    let j = idx + 1;
                    output[j] = out[0];
                    output[m + j] = out[1];
                    output[2 * m + j] = out[2];
                    output[3 * m + j] = out[3];
                    output[3 * m - j] = out[4].conj();
                    output[2 * m - j] = out[5].conj();
                    output[m - j] = out[6].conj();
                }
            }
        }
        OddRadix::R9 => {
            let (y0, y) = rfft_bfly9([
                src[0],
                src[m],
                src[2 * m],
                src[3 * m],
                src[4 * m],
                src[5 * m],
                src[6 * m],
                src[7 * m],
                src[8 * m],
            ]);
            output[0] = Complex::new(y0, F::ZERO);
            output[m] = y[0];
            output[2 * m] = y[1];
            output[3 * m] = y[2];
            output[4 * m] = y[3];

            if u > 0 {
                let x0s = hc_complex_slice(src, 1, u);
                let x1s = hc_complex_slice(src, m + 1, u);
                let x2s = hc_complex_slice(src, 2 * m + 1, u);
                let x3s = hc_complex_slice(src, 3 * m + 1, u);
                let x4s = hc_complex_slice(src, 4 * m + 1, u);
                let x5s = hc_complex_slice(src, 5 * m + 1, u);
                let x6s = hc_complex_slice(src, 6 * m + 1, u);
                let x7s = hc_complex_slice(src, 7 * m + 1, u);
                let x8s = hc_complex_slice(src, 8 * m + 1, u);
                let tw1 = &tw[..u];
                let tw2 = &tw[u..2 * u];
                let tw3 = &tw[2 * u..3 * u];
                let tw4 = &tw[3 * u..4 * u];
                let tw5 = &tw[4 * u..5 * u];
                let tw6 = &tw[5 * u..6 * u];
                let tw7 = &tw[6 * u..7 * u];
                let tw8 = &tw[7 * u..8 * u];

                for idx in 0..u {
                    let out = cbfly9(
                        [
                            x0s[idx],
                            portable::cmul(x1s[idx], tw1[idx]),
                            portable::cmul(x2s[idx], tw2[idx]),
                            portable::cmul(x3s[idx], tw3[idx]),
                            portable::cmul(x4s[idx], tw4[idx]),
                            portable::cmul(x5s[idx], tw5[idx]),
                            portable::cmul(x6s[idx], tw6[idx]),
                            portable::cmul(x7s[idx], tw7[idx]),
                            portable::cmul(x8s[idx], tw8[idx]),
                        ],
                        false,
                    );
                    let j = idx + 1;
                    output[j] = out[0];
                    output[m + j] = out[1];
                    output[2 * m + j] = out[2];
                    output[3 * m + j] = out[3];
                    output[4 * m + j] = out[4];
                    output[4 * m - j] = out[5].conj();
                    output[3 * m - j] = out[6].conj();
                    output[2 * m - j] = out[7].conj();
                    output[m - j] = out[8].conj();
                }
            }
        }
    }
}

/// First inverse DIF stage (`q == 1`, `m > 1`), reading directly from Hermitian `spectrum`.
fn stockham_inv_first_stage<F: Float>(
    stage: &OddStockhamStage<F>,
    spectrum: &[Complex<F>],
    dst: &mut [MaybeUninit<F>],
) {
    debug_assert_eq!(stage.q, 1);

    let m = stage.m;
    let u = (m - 1) / 2;
    let tw = &stage.twiddles;

    match stage.radix {
        OddRadix::R3 => {
            let dc = irfft_bfly3(spectrum[0].re, spectrum[m]);
            for (p, &v) in dc.iter().enumerate() {
                dst[p * m].write(v);
            }

            if u > 0 {
                let (d0_rest, rest) = dst.split_at_mut(m);
                let (d1_rest, d2_rest) = rest.split_at_mut(m);
                let y0 = hc_complex_slice_uninit_mut(d0_rest, 1, u);
                let y1 = hc_complex_slice_uninit_mut(d1_rest, 1, u);
                let y2 = hc_complex_slice_uninit_mut(d2_rest, 1, u);
                let tw1 = &tw[..u];
                let tw2 = &tw[u..2 * u];

                for idx in 0..u {
                    let j = idx + 1;
                    let out = cbfly3(spectrum[j], spectrum[m + j], spectrum[m - j].conj(), true);
                    y0[idx].write(out[0]);
                    y1[idx].write(portable::cmul_conj(out[1], tw1[idx]));
                    y2[idx].write(portable::cmul_conj(out[2], tw2[idx]));
                }
            }
        }
        OddRadix::R5 => {
            let dc = irfft_bfly5(spectrum[0].re, spectrum[m], spectrum[2 * m]);
            for (p, &v) in dc.iter().enumerate() {
                dst[p * m].write(v);
            }

            if u > 0 {
                let (d0_rest, r1) = dst.split_at_mut(m);
                let (d1_rest, r2) = r1.split_at_mut(m);
                let (d2_rest, r3) = r2.split_at_mut(m);
                let (d3_rest, d4_rest) = r3.split_at_mut(m);
                let y0 = hc_complex_slice_uninit_mut(d0_rest, 1, u);
                let y1 = hc_complex_slice_uninit_mut(d1_rest, 1, u);
                let y2 = hc_complex_slice_uninit_mut(d2_rest, 1, u);
                let y3 = hc_complex_slice_uninit_mut(d3_rest, 1, u);
                let y4 = hc_complex_slice_uninit_mut(d4_rest, 1, u);
                let tw1 = &tw[..u];
                let tw2 = &tw[u..2 * u];
                let tw3 = &tw[2 * u..3 * u];
                let tw4 = &tw[3 * u..4 * u];

                for idx in 0..u {
                    let j = idx + 1;
                    let out = cbfly5(
                        [
                            spectrum[j],
                            spectrum[m + j],
                            spectrum[2 * m + j],
                            spectrum[2 * m - j].conj(),
                            spectrum[m - j].conj(),
                        ],
                        true,
                    );
                    y0[idx].write(out[0]);
                    y1[idx].write(portable::cmul_conj(out[1], tw1[idx]));
                    y2[idx].write(portable::cmul_conj(out[2], tw2[idx]));
                    y3[idx].write(portable::cmul_conj(out[3], tw3[idx]));
                    y4[idx].write(portable::cmul_conj(out[4], tw4[idx]));
                }
            }
        }
        OddRadix::R7 => {
            let dc = irfft_bfly7(
                spectrum[0].re,
                spectrum[m],
                spectrum[2 * m],
                spectrum[3 * m],
            );
            for (p, &v) in dc.iter().enumerate() {
                dst[p * m].write(v);
            }

            if u > 0 {
                let (d0_rest, r1) = dst.split_at_mut(m);
                let (d1_rest, r2) = r1.split_at_mut(m);
                let (d2_rest, r3) = r2.split_at_mut(m);
                let (d3_rest, r4) = r3.split_at_mut(m);
                let (d4_rest, r5) = r4.split_at_mut(m);
                let (d5_rest, d6_rest) = r5.split_at_mut(m);
                let y0 = hc_complex_slice_uninit_mut(d0_rest, 1, u);
                let y1 = hc_complex_slice_uninit_mut(d1_rest, 1, u);
                let y2 = hc_complex_slice_uninit_mut(d2_rest, 1, u);
                let y3 = hc_complex_slice_uninit_mut(d3_rest, 1, u);
                let y4 = hc_complex_slice_uninit_mut(d4_rest, 1, u);
                let y5 = hc_complex_slice_uninit_mut(d5_rest, 1, u);
                let y6 = hc_complex_slice_uninit_mut(d6_rest, 1, u);
                let tw1 = &tw[..u];
                let tw2 = &tw[u..2 * u];
                let tw3 = &tw[2 * u..3 * u];
                let tw4 = &tw[3 * u..4 * u];
                let tw5 = &tw[4 * u..5 * u];
                let tw6 = &tw[5 * u..6 * u];

                for idx in 0..u {
                    let j = idx + 1;
                    let out = cbfly7(
                        [
                            spectrum[j],
                            spectrum[m + j],
                            spectrum[2 * m + j],
                            spectrum[3 * m + j],
                            spectrum[3 * m - j].conj(),
                            spectrum[2 * m - j].conj(),
                            spectrum[m - j].conj(),
                        ],
                        true,
                    );
                    y0[idx].write(out[0]);
                    y1[idx].write(portable::cmul_conj(out[1], tw1[idx]));
                    y2[idx].write(portable::cmul_conj(out[2], tw2[idx]));
                    y3[idx].write(portable::cmul_conj(out[3], tw3[idx]));
                    y4[idx].write(portable::cmul_conj(out[4], tw4[idx]));
                    y5[idx].write(portable::cmul_conj(out[5], tw5[idx]));
                    y6[idx].write(portable::cmul_conj(out[6], tw6[idx]));
                }
            }
        }
        OddRadix::R9 => {
            let dc = irfft_bfly9(
                spectrum[0].re,
                [
                    spectrum[m],
                    spectrum[2 * m],
                    spectrum[3 * m],
                    spectrum[4 * m],
                ],
            );
            for (p, &v) in dc.iter().enumerate() {
                dst[p * m].write(v);
            }

            if u > 0 {
                let (d0_rest, r1) = dst.split_at_mut(m);
                let (d1_rest, r2) = r1.split_at_mut(m);
                let (d2_rest, r3) = r2.split_at_mut(m);
                let (d3_rest, r4) = r3.split_at_mut(m);
                let (d4_rest, r5) = r4.split_at_mut(m);
                let (d5_rest, r6) = r5.split_at_mut(m);
                let (d6_rest, r7) = r6.split_at_mut(m);
                let (d7_rest, d8_rest) = r7.split_at_mut(m);
                let y0 = hc_complex_slice_uninit_mut(d0_rest, 1, u);
                let y1 = hc_complex_slice_uninit_mut(d1_rest, 1, u);
                let y2 = hc_complex_slice_uninit_mut(d2_rest, 1, u);
                let y3 = hc_complex_slice_uninit_mut(d3_rest, 1, u);
                let y4 = hc_complex_slice_uninit_mut(d4_rest, 1, u);
                let y5 = hc_complex_slice_uninit_mut(d5_rest, 1, u);
                let y6 = hc_complex_slice_uninit_mut(d6_rest, 1, u);
                let y7 = hc_complex_slice_uninit_mut(d7_rest, 1, u);
                let y8 = hc_complex_slice_uninit_mut(d8_rest, 1, u);
                let tw1 = &tw[..u];
                let tw2 = &tw[u..2 * u];
                let tw3 = &tw[2 * u..3 * u];
                let tw4 = &tw[3 * u..4 * u];
                let tw5 = &tw[4 * u..5 * u];
                let tw6 = &tw[5 * u..6 * u];
                let tw7 = &tw[6 * u..7 * u];
                let tw8 = &tw[7 * u..8 * u];

                for idx in 0..u {
                    let j = idx + 1;
                    let out = cbfly9(
                        [
                            spectrum[j],
                            spectrum[m + j],
                            spectrum[2 * m + j],
                            spectrum[3 * m + j],
                            spectrum[4 * m + j],
                            spectrum[4 * m - j].conj(),
                            spectrum[3 * m - j].conj(),
                            spectrum[2 * m - j].conj(),
                            spectrum[m - j].conj(),
                        ],
                        true,
                    );
                    y0[idx].write(out[0]);
                    y1[idx].write(portable::cmul_conj(out[1], tw1[idx]));
                    y2[idx].write(portable::cmul_conj(out[2], tw2[idx]));
                    y3[idx].write(portable::cmul_conj(out[3], tw3[idx]));
                    y4[idx].write(portable::cmul_conj(out[4], tw4[idx]));
                    y5[idx].write(portable::cmul_conj(out[5], tw5[idx]));
                    y6[idx].write(portable::cmul_conj(out[6], tw6[idx]));
                    y7[idx].write(portable::cmul_conj(out[7], tw7[idx]));
                    y8[idx].write(portable::cmul_conj(out[8], tw8[idx]));
                }
            }
        }
    }
}

/// Intermediate inverse DIF stage (`q > 1, m > 1`), operating half-complex `src -> dst`.
fn stockham_inv_hc_stage<F: Float>(
    stage: &OddStockhamStage<F>,
    src: &[F],
    dst: &mut [MaybeUninit<F>],
) {
    let m = stage.m;
    let q = stage.q;
    let r = stage.radix.factor();
    let rm = r * m;
    let qm = q * m;
    let u = (m - 1) / 2;
    let tw = &stage.twiddles;

    // DC (`j = 0`) Hermitian-to-real pass across all lanes.
    for lane in 0..q {
        let s0 = lane * rm;
        let d0 = lane * m;

        match stage.radix {
            OddRadix::R3 => {
                let dc = irfft_bfly3(src[s0], read_hc(src, s0, m));
                dst[d0].write(dc[0]);
                dst[d0 + qm].write(dc[1]);
                dst[d0 + 2 * qm].write(dc[2]);
            }
            OddRadix::R5 => {
                let dc = irfft_bfly5(src[s0], read_hc(src, s0, m), read_hc(src, s0, 2 * m));
                for (p, &v) in dc.iter().enumerate() {
                    dst[d0 + p * qm].write(v);
                }
            }
            OddRadix::R7 => {
                let dc = irfft_bfly7(
                    src[s0],
                    read_hc(src, s0, m),
                    read_hc(src, s0, 2 * m),
                    read_hc(src, s0, 3 * m),
                );
                for (p, &v) in dc.iter().enumerate() {
                    dst[d0 + p * qm].write(v);
                }
            }
            OddRadix::R9 => {
                let dc = irfft_bfly9(
                    src[s0],
                    [
                        read_hc(src, s0, m),
                        read_hc(src, s0, 2 * m),
                        read_hc(src, s0, 3 * m),
                        read_hc(src, s0, 4 * m),
                    ],
                );
                for (p, &v) in dc.iter().enumerate() {
                    dst[d0 + p * qm].write(v);
                }
            }
        }
    }

    match stage.radix {
        OddRadix::R3 => {
            if u < q {
                for j in 1..=u {
                    let w1 = tw[j - 1];
                    let w2 = tw[u + j - 1];

                    for lane in 0..q {
                        let s0 = lane * rm;
                        let d0 = lane * m;
                        let out = cbfly3(
                            read_hc(src, s0, j),
                            read_hc(src, s0, m + j),
                            read_hc(src, s0, m - j).conj(),
                            true,
                        );
                        write_hc_uninit(dst, d0, j, out[0]);
                        write_hc_uninit(dst, d0 + qm, j, portable::cmul_conj(out[1], w1));
                        write_hc_uninit(dst, d0 + 2 * qm, j, portable::cmul_conj(out[2], w2));
                    }
                }
            } else {
                for lane in 0..q {
                    let s0 = lane * rm;
                    let d0 = lane * m;

                    for j in 1..=u {
                        let out = cbfly3(
                            read_hc(src, s0, j),
                            read_hc(src, s0, m + j),
                            read_hc(src, s0, m - j).conj(),
                            true,
                        );
                        write_hc_uninit(dst, d0, j, out[0]);
                        write_hc_uninit(dst, d0 + qm, j, portable::cmul_conj(out[1], tw[j - 1]));
                        write_hc_uninit(
                            dst,
                            d0 + 2 * qm,
                            j,
                            portable::cmul_conj(out[2], tw[u + j - 1]),
                        );
                    }
                }
            }
        }
        OddRadix::R5 => {
            if u < q {
                for j in 1..=u {
                    let w1 = tw[j - 1];
                    let w2 = tw[u + j - 1];
                    let w3 = tw[2 * u + j - 1];
                    let w4 = tw[3 * u + j - 1];

                    for lane in 0..q {
                        let s0 = lane * rm;
                        let d0 = lane * m;
                        let out = cbfly5(
                            [
                                read_hc(src, s0, j),
                                read_hc(src, s0, m + j),
                                read_hc(src, s0, 2 * m + j),
                                read_hc(src, s0, 2 * m - j).conj(),
                                read_hc(src, s0, m - j).conj(),
                            ],
                            true,
                        );
                        write_hc_uninit(dst, d0, j, out[0]);
                        write_hc_uninit(dst, d0 + qm, j, portable::cmul_conj(out[1], w1));
                        write_hc_uninit(dst, d0 + 2 * qm, j, portable::cmul_conj(out[2], w2));
                        write_hc_uninit(dst, d0 + 3 * qm, j, portable::cmul_conj(out[3], w3));
                        write_hc_uninit(dst, d0 + 4 * qm, j, portable::cmul_conj(out[4], w4));
                    }
                }
            } else {
                for lane in 0..q {
                    let s0 = lane * rm;
                    let d0 = lane * m;

                    for j in 1..=u {
                        let out = cbfly5(
                            [
                                read_hc(src, s0, j),
                                read_hc(src, s0, m + j),
                                read_hc(src, s0, 2 * m + j),
                                read_hc(src, s0, 2 * m - j).conj(),
                                read_hc(src, s0, m - j).conj(),
                            ],
                            true,
                        );
                        write_hc_uninit(dst, d0, j, out[0]);
                        write_hc_uninit(dst, d0 + qm, j, portable::cmul_conj(out[1], tw[j - 1]));
                        write_hc_uninit(
                            dst,
                            d0 + 2 * qm,
                            j,
                            portable::cmul_conj(out[2], tw[u + j - 1]),
                        );
                        write_hc_uninit(
                            dst,
                            d0 + 3 * qm,
                            j,
                            portable::cmul_conj(out[3], tw[2 * u + j - 1]),
                        );
                        write_hc_uninit(
                            dst,
                            d0 + 4 * qm,
                            j,
                            portable::cmul_conj(out[4], tw[3 * u + j - 1]),
                        );
                    }
                }
            }
        }
        OddRadix::R7 => {
            if u < q {
                for j in 1..=u {
                    let w = [
                        tw[j - 1],
                        tw[u + j - 1],
                        tw[2 * u + j - 1],
                        tw[3 * u + j - 1],
                        tw[4 * u + j - 1],
                        tw[5 * u + j - 1],
                    ];

                    for lane in 0..q {
                        let s0 = lane * rm;
                        let d0 = lane * m;
                        let out = cbfly7(
                            [
                                read_hc(src, s0, j),
                                read_hc(src, s0, m + j),
                                read_hc(src, s0, 2 * m + j),
                                read_hc(src, s0, 3 * m + j),
                                read_hc(src, s0, 3 * m - j).conj(),
                                read_hc(src, s0, 2 * m - j).conj(),
                                read_hc(src, s0, m - j).conj(),
                            ],
                            true,
                        );
                        write_hc_uninit(dst, d0, j, out[0]);
                        write_hc_uninit(dst, d0 + qm, j, portable::cmul_conj(out[1], w[0]));
                        write_hc_uninit(dst, d0 + 2 * qm, j, portable::cmul_conj(out[2], w[1]));
                        write_hc_uninit(dst, d0 + 3 * qm, j, portable::cmul_conj(out[3], w[2]));
                        write_hc_uninit(dst, d0 + 4 * qm, j, portable::cmul_conj(out[4], w[3]));
                        write_hc_uninit(dst, d0 + 5 * qm, j, portable::cmul_conj(out[5], w[4]));
                        write_hc_uninit(dst, d0 + 6 * qm, j, portable::cmul_conj(out[6], w[5]));
                    }
                }
            } else {
                for lane in 0..q {
                    let s0 = lane * rm;
                    let d0 = lane * m;

                    for j in 1..=u {
                        let out = cbfly7(
                            [
                                read_hc(src, s0, j),
                                read_hc(src, s0, m + j),
                                read_hc(src, s0, 2 * m + j),
                                read_hc(src, s0, 3 * m + j),
                                read_hc(src, s0, 3 * m - j).conj(),
                                read_hc(src, s0, 2 * m - j).conj(),
                                read_hc(src, s0, m - j).conj(),
                            ],
                            true,
                        );
                        write_hc_uninit(dst, d0, j, out[0]);
                        write_hc_uninit(dst, d0 + qm, j, portable::cmul_conj(out[1], tw[j - 1]));
                        write_hc_uninit(
                            dst,
                            d0 + 2 * qm,
                            j,
                            portable::cmul_conj(out[2], tw[u + j - 1]),
                        );
                        write_hc_uninit(
                            dst,
                            d0 + 3 * qm,
                            j,
                            portable::cmul_conj(out[3], tw[2 * u + j - 1]),
                        );
                        write_hc_uninit(
                            dst,
                            d0 + 4 * qm,
                            j,
                            portable::cmul_conj(out[4], tw[3 * u + j - 1]),
                        );
                        write_hc_uninit(
                            dst,
                            d0 + 5 * qm,
                            j,
                            portable::cmul_conj(out[5], tw[4 * u + j - 1]),
                        );
                        write_hc_uninit(
                            dst,
                            d0 + 6 * qm,
                            j,
                            portable::cmul_conj(out[6], tw[5 * u + j - 1]),
                        );
                    }
                }
            }
        }
        OddRadix::R9 => {
            if u < q {
                for j in 1..=u {
                    let w = [
                        tw[j - 1],
                        tw[u + j - 1],
                        tw[2 * u + j - 1],
                        tw[3 * u + j - 1],
                        tw[4 * u + j - 1],
                        tw[5 * u + j - 1],
                        tw[6 * u + j - 1],
                        tw[7 * u + j - 1],
                    ];

                    for lane in 0..q {
                        let s0 = lane * rm;
                        let d0 = lane * m;
                        let out = cbfly9(
                            [
                                read_hc(src, s0, j),
                                read_hc(src, s0, m + j),
                                read_hc(src, s0, 2 * m + j),
                                read_hc(src, s0, 3 * m + j),
                                read_hc(src, s0, 4 * m + j),
                                read_hc(src, s0, 4 * m - j).conj(),
                                read_hc(src, s0, 3 * m - j).conj(),
                                read_hc(src, s0, 2 * m - j).conj(),
                                read_hc(src, s0, m - j).conj(),
                            ],
                            true,
                        );
                        write_hc_uninit(dst, d0, j, out[0]);
                        write_hc_uninit(dst, d0 + qm, j, portable::cmul_conj(out[1], w[0]));
                        write_hc_uninit(dst, d0 + 2 * qm, j, portable::cmul_conj(out[2], w[1]));
                        write_hc_uninit(dst, d0 + 3 * qm, j, portable::cmul_conj(out[3], w[2]));
                        write_hc_uninit(dst, d0 + 4 * qm, j, portable::cmul_conj(out[4], w[3]));
                        write_hc_uninit(dst, d0 + 5 * qm, j, portable::cmul_conj(out[5], w[4]));
                        write_hc_uninit(dst, d0 + 6 * qm, j, portable::cmul_conj(out[6], w[5]));
                        write_hc_uninit(dst, d0 + 7 * qm, j, portable::cmul_conj(out[7], w[6]));
                        write_hc_uninit(dst, d0 + 8 * qm, j, portable::cmul_conj(out[8], w[7]));
                    }
                }
            } else {
                for lane in 0..q {
                    let s0 = lane * rm;
                    let d0 = lane * m;

                    for j in 1..=u {
                        let out = cbfly9(
                            [
                                read_hc(src, s0, j),
                                read_hc(src, s0, m + j),
                                read_hc(src, s0, 2 * m + j),
                                read_hc(src, s0, 3 * m + j),
                                read_hc(src, s0, 4 * m + j),
                                read_hc(src, s0, 4 * m - j).conj(),
                                read_hc(src, s0, 3 * m - j).conj(),
                                read_hc(src, s0, 2 * m - j).conj(),
                                read_hc(src, s0, m - j).conj(),
                            ],
                            true,
                        );
                        write_hc_uninit(dst, d0, j, out[0]);
                        write_hc_uninit(dst, d0 + qm, j, portable::cmul_conj(out[1], tw[j - 1]));
                        write_hc_uninit(
                            dst,
                            d0 + 2 * qm,
                            j,
                            portable::cmul_conj(out[2], tw[u + j - 1]),
                        );
                        write_hc_uninit(
                            dst,
                            d0 + 3 * qm,
                            j,
                            portable::cmul_conj(out[3], tw[2 * u + j - 1]),
                        );
                        write_hc_uninit(
                            dst,
                            d0 + 4 * qm,
                            j,
                            portable::cmul_conj(out[4], tw[3 * u + j - 1]),
                        );
                        write_hc_uninit(
                            dst,
                            d0 + 5 * qm,
                            j,
                            portable::cmul_conj(out[5], tw[4 * u + j - 1]),
                        );
                        write_hc_uninit(
                            dst,
                            d0 + 6 * qm,
                            j,
                            portable::cmul_conj(out[6], tw[5 * u + j - 1]),
                        );
                        write_hc_uninit(
                            dst,
                            d0 + 7 * qm,
                            j,
                            portable::cmul_conj(out[7], tw[6 * u + j - 1]),
                        );
                        write_hc_uninit(
                            dst,
                            d0 + 8 * qm,
                            j,
                            portable::cmul_conj(out[8], tw[7 * u + j - 1]),
                        );
                    }
                }
            }
        }
    }
}

/// Final inverse DIF stage (`m == 1, q > 1`), writing directly into real `output` with fused scale.
fn stockham_inv_final_stage<F: Float>(
    stage: &OddStockhamStage<F>,
    src: &[F],
    output: &mut [F],
    scale: Option<F>,
) {
    debug_assert_eq!(stage.m, 1);

    let q = stage.q;

    match stage.radix {
        OddRadix::R3 => {
            if let Some(s) = scale {
                for lane in 0..q {
                    let s0 = lane * 3;
                    let vals = irfft_bfly3(src[s0], Complex::new(src[s0 + 1], src[s0 + 2]));
                    output[lane] = vals[0] * s;
                    output[q + lane] = vals[1] * s;
                    output[2 * q + lane] = vals[2] * s;
                }
            } else {
                for lane in 0..q {
                    let s0 = lane * 3;
                    let vals = irfft_bfly3(src[s0], Complex::new(src[s0 + 1], src[s0 + 2]));
                    output[lane] = vals[0];
                    output[q + lane] = vals[1];
                    output[2 * q + lane] = vals[2];
                }
            }
        }
        OddRadix::R5 => {
            if let Some(s) = scale {
                for lane in 0..q {
                    let s0 = lane * 5;
                    let vals = irfft_bfly5(
                        src[s0],
                        Complex::new(src[s0 + 1], src[s0 + 2]),
                        Complex::new(src[s0 + 3], src[s0 + 4]),
                    );
                    for (p, &v) in vals.iter().enumerate() {
                        output[p * q + lane] = v * s;
                    }
                }
            } else {
                for lane in 0..q {
                    let s0 = lane * 5;
                    let vals = irfft_bfly5(
                        src[s0],
                        Complex::new(src[s0 + 1], src[s0 + 2]),
                        Complex::new(src[s0 + 3], src[s0 + 4]),
                    );
                    for (p, &v) in vals.iter().enumerate() {
                        output[p * q + lane] = v;
                    }
                }
            }
        }
        OddRadix::R7 => {
            if let Some(s) = scale {
                for lane in 0..q {
                    let s0 = lane * 7;
                    let vals = irfft_bfly7(
                        src[s0],
                        Complex::new(src[s0 + 1], src[s0 + 2]),
                        Complex::new(src[s0 + 3], src[s0 + 4]),
                        Complex::new(src[s0 + 5], src[s0 + 6]),
                    );
                    for (p, &v) in vals.iter().enumerate() {
                        output[p * q + lane] = v * s;
                    }
                }
            } else {
                for lane in 0..q {
                    let s0 = lane * 7;
                    let vals = irfft_bfly7(
                        src[s0],
                        Complex::new(src[s0 + 1], src[s0 + 2]),
                        Complex::new(src[s0 + 3], src[s0 + 4]),
                        Complex::new(src[s0 + 5], src[s0 + 6]),
                    );
                    for (p, &v) in vals.iter().enumerate() {
                        output[p * q + lane] = v;
                    }
                }
            }
        }
        OddRadix::R9 => {
            if let Some(s) = scale {
                for lane in 0..q {
                    let s0 = lane * 9;
                    let vals = irfft_bfly9(
                        src[s0],
                        [
                            Complex::new(src[s0 + 1], src[s0 + 2]),
                            Complex::new(src[s0 + 3], src[s0 + 4]),
                            Complex::new(src[s0 + 5], src[s0 + 6]),
                            Complex::new(src[s0 + 7], src[s0 + 8]),
                        ],
                    );
                    for (p, &v) in vals.iter().enumerate() {
                        output[p * q + lane] = v * s;
                    }
                }
            } else {
                for lane in 0..q {
                    let s0 = lane * 9;
                    let vals = irfft_bfly9(
                        src[s0],
                        [
                            Complex::new(src[s0 + 1], src[s0 + 2]),
                            Complex::new(src[s0 + 3], src[s0 + 4]),
                            Complex::new(src[s0 + 5], src[s0 + 6]),
                            Complex::new(src[s0 + 7], src[s0 + 8]),
                        ],
                    );
                    for (p, &v) in vals.iter().enumerate() {
                        output[p * q + lane] = v;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Real-Valued Rader Execution for Odd Primes p >= 11
// ============================================================================

fn exec_rader_forward<F: Float>(
    r: &OddRaderData<F>,
    input: &[F],
    output: &mut [Complex<F>],
    stack: &mut MemStack,
) {
    let p = r.m + 1;
    let half_m = r.m / 2;
    let spec_len = r.conv_len / 2 + 1;

    let (real_uninit, rest) = stack.make_uninit::<F>(r.conv_len);
    let (mut spec_buf, inner_stack) = rest.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));

    let x0 = input[0];
    let mut sum = x0;

    for (q, &src_idx) in r.pow_g.iter().enumerate() {
        let v = input[src_idx];
        sum += v;
        real_uninit[q].write(v);
    }

    for slot in &mut real_uninit[r.m..r.conv_len] {
        slot.write(F::ZERO);
    }

    // SAFETY: `0..r.m` and `r.m..r.conv_len` cover all elements of `real_uninit`.
    let real_buf = unsafe { assume_init_slice_mut(real_uninit) };

    let _ = r
        .rfft_plan
        .forward_with_stack(real_buf, &mut spec_buf, inner_stack);
    kernels::cmul_slice_dir(&mut spec_buf, &r.kernel_fwd, false);
    let _ = r
        .rfft_plan
        .inverse_with_stack(&spec_buf, real_buf, inner_stack);

    output[0] = Complex::new(sum, F::ZERO);

    for (idx_r, &bin) in r.inv_g_half.iter().enumerate() {
        let c_lo = real_buf[idx_r];
        let c_hi = real_buf[idx_r + half_m];
        let re = x0 + (c_lo + c_hi);
        let im = c_lo - c_hi;

        if bin <= half_m {
            output[bin] = Complex::new(re, im);
        } else {
            output[p - bin] = Complex::new(re, -im);
        }
    }
}

fn exec_rader_inverse<F: Float>(
    r: &OddRaderData<F>,
    spectrum: &[Complex<F>],
    output: &mut [F],
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let p = r.m + 1;
    let half_m = r.m / 2;
    let spec_len = r.conv_len / 2 + 1;

    let (real_uninit, rest) = stack.make_uninit::<F>(r.conv_len);
    let (mut spec_buf, inner_stack) = rest.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));

    let x0_dc = spectrum[0].re;
    let mut sum_re = F::ZERO;

    for (idx_r, &bin) in r.inv_g_half.iter().enumerate() {
        let z = if bin <= half_m {
            spectrum[bin]
        } else {
            spectrum[p - bin].conj()
        };

        sum_re += z.re;
        real_uninit[idx_r].write(z.re + z.im);
        real_uninit[idx_r + half_m].write(z.re - z.im);
    }

    for slot in &mut real_uninit[r.m..r.conv_len] {
        slot.write(F::ZERO);
    }

    // SAFETY: `0..half_m`, `half_m..r.m`, and `r.m..r.conv_len` initialize all of `real_uninit`.
    let real_buf = unsafe { assume_init_slice_mut(real_uninit) };

    let _ = r
        .rfft_plan
        .forward_with_stack(real_buf, &mut spec_buf, inner_stack);
    kernels::cmul_slice_dir(&mut spec_buf, &r.kernel_inv, false);
    let _ = r
        .rfft_plan
        .inverse_with_stack(&spec_buf, real_buf, inner_stack);

    if let Some(s) = scale {
        output[0] = (x0_dc + sum_re + sum_re) * s;

        for (q, &dst_idx) in r.pow_g.iter().enumerate() {
            output[dst_idx] = (x0_dc + real_buf[q]) * s;
        }
    } else {
        output[0] = x0_dc + sum_re + sum_re;

        for (q, &dst_idx) in r.pow_g.iter().enumerate() {
            output[dst_idx] = x0_dc + real_buf[q];
        }
    }
}

// ============================================================================
// Real-Valued Odd Composite Execution (N = n1 * n2, both odd)
// ============================================================================

fn exec_composite_forward<F: Float>(
    c: &OddCompositeData<F>,
    input: &[F],
    output: &mut [Complex<F>],
    stack: &mut MemStack,
) {
    let (n1, n2) = (c.n1, c.n2);
    let h1 = (n1 - 1) / 2;
    let h2 = (n2 - 1) / 2;

    let (y_dc_uninit, rest) = stack.make_uninit::<F>(n2);
    let (y_bins_uninit, step_stack) = rest.make_uninit::<Complex<F>>(h1 * n2);

    // Step 1: `n2` independent real FFTs of length `n1` along columns.
    {
        let (mut col_in, r1) = step_stack.make_with(n1, |_| F::ZERO);
        let (mut col_spec, r2) = r1.make_with(h1 + 1, |_| Complex::new(F::ZERO, F::ZERO));

        for col in 0..n2 {
            for row in 0..n1 {
                col_in[row] = input[row * n2 + col];
            }

            let _ = c.rfft1.forward_with_stack(&col_in, &mut col_spec, r2);
            y_dc_uninit[col].write(col_spec[0].re);

            for j in 1..=h1 {
                y_bins_uninit[(j - 1) * n2 + col].write(col_spec[j]);
            }
        }
    }

    // SAFETY: Step 1 initialized all `n2` elements of `y_dc` and all `h1 * n2` elements of `y_bins`.
    let y_dc = unsafe { assume_init_slice_mut(y_dc_uninit) };
    let y_bins = unsafe { assume_init_slice_mut(y_bins_uninit) };

    // Step 2a (`j = 0`): 1 real FFT of length `n2` on DC column.
    {
        let (mut dc_spec, r2) = step_stack.make_with(h2 + 1, |_| Complex::new(F::ZERO, F::ZERO));

        let _ = c.rfft2.forward_with_stack(y_dc, &mut dc_spec, r2);
        output[0] = dc_spec[0];

        for a in 1..=h2 {
            output[a * n1] = dc_spec[a];
        }
    }

    // Step 2b (`j in 1..=h1`): twiddle + SIMD complex FFT of length `n2` + Hermitian scatter.
    let tw_stride = n2 - 1;
    for j in 1..=h1 {
        let row = &mut y_bins[(j - 1) * n2..j * n2];
        let tw_row = &c.twiddles[(j - 1) * tw_stride..j * tw_stride];

        kernels::cmul_slice_dir(&mut row[1..n2], tw_row, false);
        c.fft2
            .process_unchecked(row, Direction::Forward, step_stack);

        for a in 0..=h2 {
            output[a * n1 + j] = row[a];
        }

        for a in (h2 + 1)..n2 {
            output[(n2 - a) * n1 - j] = row[a].conj();
        }
    }
}

fn exec_composite_inverse<F: Float>(
    c: &OddCompositeData<F>,
    spectrum: &[Complex<F>],
    output: &mut [F],
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let (n1, n2) = (c.n1, c.n2);
    let h1 = (n1 - 1) / 2;
    let h2 = (n2 - 1) / 2;

    let (mut y_dc, rest) = stack.make_with(n2, |_| F::ZERO);
    let (y_bins_uninit, step_stack) = rest.make_uninit::<Complex<F>>(h1 * n2);

    // Step 1a (`j = 0`): 1 inverse real FFT of length `n2` on DC bins.
    {
        let (dc_spec_uninit, r2) = step_stack.make_uninit::<Complex<F>>(h2 + 1);
        dc_spec_uninit[0].write(Complex::new(spectrum[0].re, F::ZERO));
        for a in 1..=h2 {
            dc_spec_uninit[a].write(spectrum[a * n1]);
        }

        // SAFETY: all `h2 + 1` elements of `dc_spec_uninit` were written above.
        let dc_spec = unsafe { assume_init_slice_mut(dc_spec_uninit) };
        let _ = c.rfft2.inverse_with_stack(dc_spec, &mut y_dc, r2);
    }

    // Step 1b (`j in 1..=h1`): gather Hermitian bins -> SIMD inverse FFT of length `n2` -> inv twiddle.
    let tw_stride = n2 - 1;
    for j in 1..=h1 {
        let row_uninit = &mut y_bins_uninit[(j - 1) * n2..j * n2];

        for a in 0..=h2 {
            row_uninit[a].write(spectrum[a * n1 + j]);
        }

        for a in (h2 + 1)..n2 {
            row_uninit[a].write(spectrum[(n2 - a) * n1 - j].conj());
        }

        // SAFETY: all `n2` slots of `row_uninit` were written above.
        let row = unsafe { assume_init_slice_mut(row_uninit) };
        c.fft2
            .process_unchecked(row, Direction::Inverse, step_stack);

        let tw_row = &c.twiddles[(j - 1) * tw_stride..j * tw_stride];
        kernels::cmul_slice_dir(&mut row[1..n2], tw_row, true);
    }

    // SAFETY: all `h1 * n2` elements of `y_bins_uninit` were initialized in Step 1b.
    let y_bins = unsafe { assume_init_slice_mut(y_bins_uninit) };

    // Step 2: `n2` independent inverse real FFTs of length `n1` along columns (fusing `scale`).
    {
        let (mut col_spec, r1) = step_stack.make_with(h1 + 1, |_| Complex::new(F::ZERO, F::ZERO));
        let (mut col_out, r2) = r1.make_with(n1, |_| F::ZERO);

        for col in 0..n2 {
            col_spec[0] = Complex::new(y_dc[col], F::ZERO);
            for j in 1..=h1 {
                col_spec[j] = y_bins[(j - 1) * n2 + col];
            }

            let _ = c
                .rfft1
                .inverse_scaled_with_stack(&col_spec, &mut col_out, scale, r2);

            for row in 0..n1 {
                output[row * n2 + col] = col_out[row];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::sync::Arc;
    use alloc::vec;
    use alloc::vec::Vec;

    use broomstick_complex::Complex64;
    use broomstick_core::Float;
    use dyn_stack::{MemBuffer, MemStack};

    use crate::{FftPlan, RfftPlan};

    fn reference_real_dft(x: &[f64]) -> Vec<Complex64> {
        let n = x.len();
        let spec_len = n / 2 + 1;

        (0..spec_len)
            .map(|k| {
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;

                for (m, &val) in x.iter().enumerate() {
                    let km = (k * m) % n;
                    let angle_pi = (2.0 * (km as f64)) / (n as f64);
                    let (s, c) = angle_pi.sin_cos_pi();
                    re += val * c;
                    im -= val * s;
                }

                Complex64::new(re, im)
            })
            .collect()
    }

    fn rel_err_c64(a: &[Complex64], b: &[Complex64]) -> f64 {
        let norm = b
            .iter()
            .map(|z| z.re * z.re + z.im * z.im)
            .sum::<f64>()
            .sqrt()
            .max(1.0);
        let err = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| {
                let dr = x.re - y.re;
                let di = x.im - y.im;
                dr * dr + di * di
            })
            .sum::<f64>()
            .sqrt();

        err / norm
    }

    fn rel_err_f64(a: &[f64], b: &[f64]) -> f64 {
        let norm = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
        let err = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt();

        err / norm
    }

    #[test]
    fn native_odd_rfft_matches_exact_dft_and_roundtrips_sub_1e14() {
        let exact_sizes = [
            3usize, 5, 7, 9, 11, 13, 15, 17, 21, 23, 25, 27, 33, 35, 45, 49, 63, 75, 81, 105, 121,
            127, 143, 225, 243, 257, 315, 343, 509,
        ];

        for &n in &exact_sizes {
            let input: Vec<f64> = (0..n)
                .map(|i| {
                    let t = (i as f64) + 1.0;
                    (t * 0.731).sin() + 0.35 * (t * 1.414).cos() - 0.17 * (t * 0.271).sin()
                })
                .collect();

            let plan = RfftPlan::<f64>::new(n).unwrap();
            let ref_spec = reference_real_dft(&input);

            let spec = plan.forward(&input).unwrap();
            let err_fwd = rel_err_c64(&spec, &ref_spec);
            assert!(
                err_fwd <= 1e-14,
                "native odd RFFT f64 forward parity failed for n={n}: rel_err={err_fwd:e}"
            );

            let back = plan.inverse_normalized(&spec).unwrap();
            let err_inv = rel_err_f64(&back, &input);
            assert!(
                err_inv <= 1e-14,
                "native odd IRFFT f64 roundtrip failed for n={n}: rel_err={err_inv:e}"
            );
        }

        // Larger odd smooth, composite, and prime lengths checked against complex FFT oracle.
        for &n in &[729usize, 945, 1009, 1023, 2187, 3375, 6561, 15625] {
            let input: Vec<f64> = (0..n)
                .map(|i| {
                    let t = (i as f64) + 1.0;
                    (t * 0.513).sin() + 0.42 * (t * 1.173).cos()
                })
                .collect();

            let native = RfftPlan::<f64>::new(n).unwrap();
            let complex_fallback =
                RfftPlan::from_odd_complex_plan(n, Arc::new(FftPlan::<f64>::new(n).unwrap()))
                    .unwrap();

            let spec_native = native.forward(&input).unwrap();
            let spec_ref = complex_fallback.forward(&input).unwrap();
            let err_fwd = rel_err_c64(&spec_native, &spec_ref);
            assert!(
                err_fwd <= 1e-14,
                "native odd RFFT large n={n} forward err={err_fwd:e}"
            );

            let back = native.inverse_normalized(&spec_native).unwrap();
            let err_inv = rel_err_f64(&back, &input);
            assert!(
                err_inv <= 1e-14,
                "native odd IRFFT large n={n} roundtrip err={err_inv:e}"
            );
        }
    }

    #[cfg(feature = "std")]
    #[test]
    #[ignore = "manual release benchmark comparing native odd RFFT vs complex fallback"]
    fn bench_native_odd_rfft_vs_complex_fallback() {
        use core::hint::black_box;
        use std::time::Instant;

        fn measure(iters: usize, mut f: impl FnMut()) -> f64 {
            let mut samples = [0.0_f64; 5];
            for s in &mut samples {
                let t0 = Instant::now();
                for _ in 0..iters {
                    f();
                }
                *s = t0.elapsed().as_nanos() as f64 / (iters as f64);
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            samples[2]
        }

        for &n in &[
            27usize, 75, 127, 243, 315, 509, 729, 945, 1009, 2187, 3375, 6561, 15625,
        ] {
            let input: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.137).sin()).collect();
            let native = RfftPlan::<f64>::new(n).unwrap();
            let fallback =
                RfftPlan::from_odd_complex_plan(n, Arc::new(FftPlan::<f64>::new(n).unwrap()))
                    .unwrap();

            let mut out = vec![Complex64::new(0.0, 0.0); native.spectrum_len()];
            let mut back = vec![0.0_f64; n];
            let mut mem_n = MemBuffer::new(
                native
                    .forward_scratch_req()
                    .or(native.inverse_scratch_req()),
            );
            let mut mem_f = MemBuffer::new(
                fallback
                    .forward_scratch_req()
                    .or(fallback.inverse_scratch_req()),
            );

            let iters = (400_000 / n).max(50);

            for _ in 0..10 {
                native
                    .forward_with_stack(&input, &mut out, MemStack::new(&mut mem_n))
                    .unwrap();
                fallback
                    .forward_with_stack(&input, &mut out, MemStack::new(&mut mem_f))
                    .unwrap();
            }

            let fwd_native_ns = measure(iters, || {
                native
                    .forward_with_stack(
                        black_box(&input),
                        black_box(&mut out),
                        MemStack::new(&mut mem_n),
                    )
                    .unwrap();
            });

            let fwd_fallback_ns = measure(iters, || {
                fallback
                    .forward_with_stack(
                        black_box(&input),
                        black_box(&mut out),
                        MemStack::new(&mut mem_f),
                    )
                    .unwrap();
            });

            let inv_native_ns = measure(iters, || {
                native
                    .inverse_normalized_with_stack(
                        black_box(&out),
                        black_box(&mut back),
                        MemStack::new(&mut mem_n),
                    )
                    .unwrap();
            });

            let inv_fallback_ns = measure(iters, || {
                fallback
                    .inverse_normalized_with_stack(
                        black_box(&out),
                        black_box(&mut back),
                        MemStack::new(&mut mem_f),
                    )
                    .unwrap();
            });

            std::eprintln!(
                "odd N={n:<6} | fwd: native={fwd_native_ns:8.1}ns fallback={fwd_fallback_ns:8.1}ns ({:.2}x) | inv: native={inv_native_ns:8.1}ns fallback={inv_fallback_ns:8.1}ns ({:.2}x)",
                fwd_fallback_ns / fwd_native_ns,
                inv_fallback_ns / inv_native_ns
            );
        }
    }
}
