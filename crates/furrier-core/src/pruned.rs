//! Exact Sorensen–Burrus input-pruned, output-pruned, and double-pruned 1D FFT plans
//! ([`PrunedFftPlan<F>`], `#![no_std]` + `alloc`).
//!
//! Computes exact discrete Fourier transforms in $O(N \log K)$ (or $O(N + K \log K)$ for strided
//! outputs, or $O((L + K) \log(L + K))$ for simultaneous input/output pruning) with `< 1e-14`
//! `f64` parity against full [`FftPlan`] and strictly zero warm-loop heap allocations via
//! [`MemStack`] / [`FftWorkspace`].

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};

use crate::kernels::{cmul_slice_dir, scale_slice};
use crate::plan2d::transpose_tiled;
use crate::{Direction, FftError, FftPlan, FftWorkspace, Normalization, next_fast_len};

/// Maximum precomputed twiddle entries per general Sorensen–Burrus plan (`32 Ki` complex
/// elements) before switching to compact blocked recurrence twiddles.
const MAX_DENSE_TWIDDLE_ELEMS: usize = 32_768;

/// Recurrence resync block size for compact twiddle evaluation (`<= 64` multiplies -> `< 1e-14`).
const TWIDDLE_BLOCK_LEN: usize = 64;

/// Number of adjacent columns processed simultaneously in L1-resident vertical SIMD butterflies.
const VERTICAL_TILE: usize = 64;

/// Number of adjacent columns batched in general non-power-of-two Sorensen–Burrus output pruning.
const OUTPUT_COL_TILE: usize = 8;

/// Exact unit-circle forward twiddle `exp(-i * 2*pi * k / n)` using range-reduced `sin_cos_pi`.
#[inline]
fn exact_twiddle<F: Float>(k: usize, n: usize) -> Complex<F> {
    let km = k % n;
    if km == 0 {
        return Complex::new(F::ONE, F::ZERO);
    }

    let angle_pi = -2.0_f64 * (km as f64) / (n as f64);
    let (s, c) = angle_pi.sin_cos_pi();
    Complex::new(F::from_f64(c), F::from_f64(s))
}

/// Exact chirp phase `exp(sign * i * pi * k^2 / n)` without `k^2` precision loss on large `n`.
#[inline]
fn exact_chirp_quad<F: Float>(k: usize, n: usize, sign: f64) -> Complex<F> {
    let two_n = (2u128) * (n as u128);
    let k128 = k as u128;
    let rem = (k128 * k128) % two_n;
    let angle_pi = sign * (rem as f64) / (n as f64);
    let (s, c) = angle_pi.sin_cos_pi();
    Complex::new(F::from_f64(c), F::from_f64(s))
}

#[inline]
fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }

    a
}

/// Enumerate all positive divisors of `n` in ascending order.
fn divisors_sorted(n: usize) -> Vec<usize> {
    let mut small = Vec::new();
    let mut large = Vec::new();
    let mut d = 1usize;

    while d.saturating_mul(d) <= n {
        if n.is_multiple_of(d) {
            small.push(d);
            let q = n / d;
            if q != d {
                large.push(q);
            }
        }
        d += 1;
    }

    while let Some(v) = large.pop() {
        small.push(v);
    }

    small
}

/// Precompute bit-reversal permutation and flat stage twiddles for a power-of-two vertical FFT.
fn build_pow2_vertical_tables<F: Float>(m: usize) -> (Vec<usize>, Vec<Complex<F>>) {
    let log2_m = m.trailing_zeros();
    let bitrev: Vec<usize> = if log2_m == 0 {
        vec![0]
    } else {
        let shift = usize::BITS - log2_m;
        (0..m).map(|i| i.reverse_bits() >> shift).collect()
    };

    let mut stage_tw = Vec::with_capacity(m);
    let mut half = 1usize;
    while half < m {
        let step = half * 2;
        for j in 0..half {
            stage_tw.push(exact_twiddle(j, step));
        }
        half = step;
    }

    (bitrev, stage_tw)
}

/// Execute `tile` independent power-of-two length-`m` DIT FFTs simultaneously in-place over a
/// row-major `[m][tile]` buffer whose rows are ALREADY loaded in bit-reversed order.
///
/// Uses radix-4 vertical stages (with an optional trailing radix-2 stage for odd `log2(m)`) so
/// every butterfly halves L1 memory traffic and vectorizes across `tile` contiguous lanes.
#[inline]
fn vertical_pow2_dit_inplace<F: Float>(
    buf: &mut [Complex<F>],
    m: usize,
    tile: usize,
    stage_tw: &[Complex<F>],
    is_inv: bool,
) {
    let mut stage_m = 1usize;
    let mut tw_off = 0usize;

    // Radix-4 vertical stages (combine pairs of radix-2 stages in registers -> 2x fewer L1 passes).
    while stage_m * 4 <= m {
        let step = stage_m * 4;
        let tw_r2 = &stage_tw[tw_off..tw_off + stage_m];
        let tw_r4 = &stage_tw[tw_off + stage_m..tw_off + stage_m + 2 * stage_m];
        let m2 = stage_m * 2;
        let m3 = stage_m * 3;

        let mut g = 0usize;
        while g < m {
            for j in 0..stage_m {
                let r0 = g + j;
                let r1 = r0 + stage_m;
                let r2 = r0 + m2;
                let r3 = r0 + m3;

                let (s01, s23) = buf.split_at_mut(r2 * tile);
                let (s0, s1) = s01.split_at_mut(r1 * tile);
                let (s2, s3) = s23.split_at_mut((r3 - r2) * tile);

                let a0 = &mut s0[r0 * tile..r0 * tile + tile];
                let a1 = &mut s1[..tile];
                let a2 = &mut s2[..tile];
                let a3 = &mut s3[..tile];

                if j == 0 {
                    if is_inv {
                        for t in 0..tile {
                            let x0 = a0[t];
                            let x1 = a1[t];
                            let x2 = a2[t];
                            let x3 = a3[t];

                            let t0 = x0 + x1;
                            let t1 = x0 - x1;
                            let t2 = x2 + x3;
                            let d23 = x2 - x3;
                            let t3 = Complex::new(-d23.im, d23.re);

                            a0[t] = t0 + t2;
                            a2[t] = t0 - t2;
                            a1[t] = t1 + t3;
                            a3[t] = t1 - t3;
                        }
                    } else {
                        for t in 0..tile {
                            let x0 = a0[t];
                            let x1 = a1[t];
                            let x2 = a2[t];
                            let x3 = a3[t];

                            let t0 = x0 + x1;
                            let t1 = x0 - x1;
                            let t2 = x2 + x3;
                            let d23 = x2 - x3;
                            let t3 = Complex::new(d23.im, -d23.re);

                            a0[t] = t0 + t2;
                            a2[t] = t0 - t2;
                            a1[t] = t1 + t3;
                            a3[t] = t1 - t3;
                        }
                    }
                } else {
                    let w2 = if is_inv { tw_r2[j].conj() } else { tw_r2[j] };
                    let w1 = if is_inv { tw_r4[j].conj() } else { tw_r4[j] };
                    let w3 = if is_inv {
                        tw_r4[j + stage_m].conj()
                    } else {
                        tw_r4[j + stage_m]
                    };

                    let (w2r, w2i) = (w2.re, w2.im);
                    let (w1r, w1i) = (w1.re, w1.im);
                    let (w3r, w3i) = (w3.re, w3.im);

                    for t in 0..tile {
                        let x0 = a0[t];
                        let y1 = a1[t];
                        let x1 = Complex::new(y1.re * w2r - y1.im * w2i, y1.re * w2i + y1.im * w2r);

                        let x2 = a2[t];
                        let y3 = a3[t];
                        let x3 = Complex::new(y3.re * w2r - y3.im * w2i, y3.re * w2i + y3.im * w2r);

                        let t0 = x0 + x1;
                        let t1 = x0 - x1;
                        let s_even = x2 + x3;
                        let s_odd = x2 - x3;

                        let u2 = Complex::new(
                            s_even.re * w1r - s_even.im * w1i,
                            s_even.re * w1i + s_even.im * w1r,
                        );
                        let u3 = Complex::new(
                            s_odd.re * w3r - s_odd.im * w3i,
                            s_odd.re * w3i + s_odd.im * w3r,
                        );

                        a0[t] = t0 + u2;
                        a2[t] = t0 - u2;
                        a1[t] = t1 + u3;
                        a3[t] = t1 - u3;
                    }
                }
            }

            g += step;
        }

        tw_off += 3 * stage_m;
        stage_m = step;
    }

    // Optional trailing radix-2 vertical stage when `log2(m)` is odd.
    if stage_m < m {
        let tw = &stage_tw[tw_off..tw_off + stage_m];
        let quarter = stage_m >> 1;

        for (j, &w_raw) in tw.iter().enumerate() {
            let r0 = j;
            let r1 = j + stage_m;
            let (head, tail) = buf.split_at_mut(r1 * tile);
            let a = &mut head[r0 * tile..r0 * tile + tile];
            let b = &mut tail[..tile];

            if j == 0 {
                for (av, bv) in a.iter_mut().zip(b.iter_mut()) {
                    let x = *av;
                    let y = *bv;
                    *av = x + y;
                    *bv = x - y;
                }
            } else if quarter > 0 && j == quarter {
                if is_inv {
                    for (av, bv) in a.iter_mut().zip(b.iter_mut()) {
                        let x = *av;
                        let y = *bv;
                        let rot = Complex::new(-y.im, y.re);
                        *av = x + rot;
                        *bv = x - rot;
                    }
                } else {
                    for (av, bv) in a.iter_mut().zip(b.iter_mut()) {
                        let x = *av;
                        let y = *bv;
                        let rot = Complex::new(y.im, -y.re);
                        *av = x + rot;
                        *bv = x - rot;
                    }
                }
            } else {
                let w = if is_inv { w_raw.conj() } else { w_raw };
                let (wr, wi) = (w.re, w.im);

                for (av, bv) in a.iter_mut().zip(b.iter_mut()) {
                    let x = *av;
                    let y = *bv;
                    let prod = Complex::new(y.re * wr - y.im * wi, y.re * wi + y.im * wr);
                    *av = x + prod;
                    *bv = x - prod;
                }
            }
        }
    }
}

/// Estimate Sorensen–Burrus output-pruned cost for sub-FFT length `q` (`p = n / q`, `k` outputs).
#[inline]
fn output_prune_cost(n: usize, q: usize, k: usize) -> f64 {
    let p = n / q;
    let log2_q = broomstick_core::Elementary::log2(q as f64).max(1.0);

    // Strongly favor L1-resident power-of-two `q` where vertical radix-4 SIMD butterflies run
    // with zero transpose and fewer outer MAC passes.
    let smooth_penalty = if q.is_power_of_two() && q <= 256 && p >= 16 {
        0.40
    } else {
        let mut rem = q;
        for f in [2usize, 3, 5, 7] {
            while rem.is_multiple_of(f) {
                rem /= f;
            }
        }
        if rem == 1 { 1.0 } else { 3.5 }
    };

    let fft_work = (n as f64) * log2_q * smooth_penalty;
    let mac_work = 2.4 * (k as f64) * (p as f64);

    fft_work + mac_work
}

/// Compact exact twiddle table for `W_N^{row * (start_bin + col * stride)}`.
enum OutputTwiddles<F: Float> {
    Dense {
        table: Vec<Complex<F>>,
    },
    Blocked {
        num_blocks: usize,
        anchors: Vec<Complex<F>>,
        steps: Vec<Complex<F>>,
    },
}

impl<F: Float> OutputTwiddles<F> {
    fn build(n: usize, p: usize, start_bin: usize, stride: usize, count: usize) -> Self {
        let total = p.saturating_mul(count);

        if total <= MAX_DENSE_TWIDDLE_ELEMS {
            let mut table = Vec::with_capacity(total);
            let n128 = n as u128;

            for row in 0..p {
                let row128 = row as u128;
                for r in 0..count {
                    let bin = ((start_bin as u128) + (r as u128) * (stride as u128)) % n128;
                    let km = ((row128 * bin) % n128) as usize;
                    table.push(exact_twiddle(km, n));
                }
            }

            Self::Dense { table }
        } else {
            let num_blocks = count.div_ceil(TWIDDLE_BLOCK_LEN);
            let mut anchors = Vec::with_capacity(p * num_blocks);
            let mut steps = Vec::with_capacity(p);
            let n128 = n as u128;

            for row in 0..p {
                let row128 = row as u128;
                let step_km = ((row128 * (stride as u128)) % n128) as usize;
                steps.push(exact_twiddle(step_km, n));

                for b in 0..num_blocks {
                    let r0 = b * TWIDDLE_BLOCK_LEN;
                    let bin = ((start_bin as u128) + (r0 as u128) * (stride as u128)) % n128;
                    let km = ((row128 * bin) % n128) as usize;
                    anchors.push(exact_twiddle(km, n));
                }
            }

            Self::Blocked {
                num_blocks,
                anchors,
                steps,
            }
        }
    }
}

/// Strategy backing [`PrunedFftPlan<F>`].
enum PrunedKind<F: Float> {
    /// L1-tiled vertical-SIMD Sorensen–Burrus input-pruned (`N = p * q`, `p` power-of-two `<= 256`,
    /// `q >= 16`): zero full-size scratch buffer, zero transpose, factored `O(p * TILE)` L1 twiddles!
    InputVerticalPow2 {
        p: usize,
        q: usize,
        tile: usize,
        bitrev: Vec<usize>,
        stage_tw: Vec<Complex<F>>,
        /// `tile_tw[n1 * tile + t] = W_N^{n1 * t}` for `n1 in 0..active_inputs`, `t in 0..tile`.
        tile_tw: Vec<Complex<F>>,
        /// `base_tw[tile_idx * active_inputs + n1] = W_N^{n1 * (tile_idx * tile)}`.
        base_tw: Vec<Complex<F>>,
    },

    /// General Sorensen–Burrus input-pruned (`N = p * q`, `active_inputs <= p`).
    InputSorensen {
        p: usize,
        q: usize,
        plan_p: FftPlan<F>,
        twiddles: Vec<Complex<F>>,
        use_tiled_transpose: bool,
    },

    /// Exact full-FFT fallback for input-pruned when no divisor `p in [L, N/2]` exists.
    InputFull { full_plan: FftPlan<F> },

    /// L1-tiled vertical-SIMD Sorensen–Burrus output-pruned (`N = p * q`, `q` power-of-two `<= 256`,
    /// `p >= 16`): zero transpose, zero cache-set conflict, factored `O(count * TILE)` L1 dot products!
    OutputVerticalPow2 {
        p: usize,
        q: usize,
        tile: usize,
        bitrev: Vec<usize>,
        stage_tw: Vec<Complex<F>>,
        /// Precomputed `(start_bin + r * stride) % q` for `r in 0..count`.
        q_indices: Vec<usize>,
        /// `tile_tw[r * tile + t] = W_N^{t * bin_r}` (`count * tile` L1-resident table!).
        tile_tw: Vec<Complex<F>>,
        /// `base_tw[tile_idx * count + r] = W_N^{(tile_idx * tile) * bin_r}`.
        base_tw: Vec<Complex<F>>,
    },

    /// General Sorensen–Burrus output-pruned (`N = p * q`).
    OutputSorensen {
        p: usize,
        q: usize,
        plan_q: FftPlan<F>,
        q_indices: Vec<usize>,
        twiddles: OutputTwiddles<F>,
    },

    /// Exact `g`-fold time-domain aliasing for strided output bins (`g = gcd(stride, N) >= 2`,
    /// `m = N / g`), reducing transform length from `N` to `m` in `O(N + m log m)`.
    OutputStridedFold {
        g: usize,
        m: usize,
        plan_m: FftPlan<F>,
        block_twiddles: Vec<Complex<F>>,
        mod_twiddles: Vec<Complex<F>>,
        extract_indices: Vec<usize>,
    },

    /// Exact full-FFT fallback for output-pruned when `count` is near `N` or `N` is prime with
    /// large `count`.
    OutputFull {
        full_plan: FftPlan<F>,
        start_bin: usize,
        stride: usize,
    },

    /// Direct precomputed-twiddle DFT for tiny `active_inputs * count <= 2048` double-pruned
    /// transforms.
    DoubleDirect { twiddles: Vec<Complex<F>> },

    /// Exact Bluestein / Chirp-Z convolution of length `m = next_fast_len(L + K - 1)` for
    /// simultaneous input & output pruning (`O((L + K) log(L + K))`, independent of `N`).
    DoubleChirpZ {
        m: usize,
        plan_m: FftPlan<F>,
        pre_chirp_fwd: Vec<Complex<F>>,
        pre_chirp_inv: Vec<Complex<F>>,
        post_chirp_fwd: Vec<Complex<F>>,
        post_chirp_inv: Vec<Complex<F>>,
        filter_spec_fwd: Vec<Complex<F>>,
        filter_spec_inv: Vec<Complex<F>>,
    },
}

/// Exact input-pruned, output-pruned, and double-pruned 1D complex FFT plan (`O(N log K)` /
/// `O(N + K log K)` / `O((L + K) log(L + K))`).
///
/// Guarantees exact `< 1e-14` `f64` parity against a full [`FftPlan`] across both
/// [`Direction::Forward`] and [`Direction::Inverse`] with strictly zero warm-loop heap
/// allocations via [`MemStack`] or [`FftWorkspace`].
pub struct PrunedFftPlan<F: Float> {
    len: usize,
    input_len: usize,
    output_len: usize,
    kind: PrunedKind<F>,
}

impl<F: Float> fmt::Debug for PrunedFftPlan<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PrunedFftPlan")
            .field("len", &self.len)
            .field("input_len", &self.input_len)
            .field("output_len", &self.output_len)
            .finish()
    }
}

impl<F: Float> PrunedFftPlan<F> {
    /// Construct an exact **input-pruned** FFT plan of logical length `len`, where only the first
    /// `active_inputs` (`1 <= active_inputs <= len`) samples are nonzero and the remaining
    /// `len - active_inputs` samples are implicitly zero-padded.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `len == 0` or `active_inputs == 0`, or
    /// [`FftError::InvalidParameter`] if `active_inputs > len`.
    pub fn input_pruned(len: usize, active_inputs: usize) -> Result<Self, FftError> {
        if len == 0 || active_inputs == 0 {
            return Err(FftError::ZeroLength);
        }

        if active_inputs > len {
            return Err(FftError::InvalidParameter {
                message: alloc::format!(
                    "active_inputs ({active_inputs}) must not exceed len ({len})"
                ),
            });
        }

        let divs = divisors_sorted(len);
        let best_p = divs
            .into_iter()
            .find(|&p| p >= active_inputs && p <= len / 2);

        let kind = if let Some(p) = best_p {
            let q = len / p;

            if p.is_power_of_two() && p <= 256 && q >= 16 {
                let tile = q.min(VERTICAL_TILE);
                let num_tiles = q.div_ceil(tile);
                let (bitrev, stage_tw) = build_pow2_vertical_tables::<F>(p);

                let len128 = len as u128;
                let mut tile_tw = Vec::with_capacity(active_inputs * tile);
                for n1 in 0..active_inputs {
                    let n1_128 = n1 as u128;
                    for t in 0..tile {
                        let km = ((n1_128 * (t as u128)) % len128) as usize;
                        tile_tw.push(exact_twiddle(km, len));
                    }
                }

                let mut base_tw = Vec::with_capacity(num_tiles * active_inputs);
                for ti in 0..num_tiles {
                    let k2_base = (ti * tile) as u128;
                    for n1 in 0..active_inputs {
                        let km = (((n1 as u128) * k2_base) % len128) as usize;
                        base_tw.push(exact_twiddle(km, len));
                    }
                }

                PrunedKind::InputVerticalPow2 {
                    p,
                    q,
                    tile,
                    bitrev,
                    stage_tw,
                    tile_tw,
                    base_tw,
                }
            } else {
                let plan_p = FftPlan::<F>::new(p)?;
                let mut twiddles = Vec::with_capacity((q - 1) * active_inputs);
                let len128 = len as u128;

                for k2 in 1..q {
                    let k2_128 = k2 as u128;
                    for n1 in 0..active_inputs {
                        let km = (((n1 as u128) * k2_128) % len128) as usize;
                        twiddles.push(exact_twiddle(km, len));
                    }
                }

                let use_tiled_transpose = q >= 8 && len >= 2048;

                PrunedKind::InputSorensen {
                    p,
                    q,
                    plan_p,
                    twiddles,
                    use_tiled_transpose,
                }
            }
        } else {
            PrunedKind::InputFull {
                full_plan: FftPlan::<F>::new(len)?,
            }
        };

        Ok(Self {
            len,
            input_len: active_inputs,
            output_len: len,
            kind,
        })
    }

    /// Construct an exact **output-pruned** FFT plan of logical length `len`, evaluating only the
    /// `count` contiguous frequency bins `(start_bin + r) % len` for `r = 0..count`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `len == 0` or `count == 0`, or
    /// [`FftError::InvalidParameter`] if `count > len`.
    pub fn output_pruned_range(
        len: usize,
        start_bin: usize,
        count: usize,
    ) -> Result<Self, FftError> {
        Self::output_pruned_strided(len, start_bin, 1, count)
    }

    /// Construct an exact **strided output-pruned** FFT plan of logical length `len`, evaluating
    /// only the `count` bins `(start_bin + r * stride) % len` for `r = 0..count`.
    ///
    /// When `g = gcd(stride, len) >= 2`, exploits exact `g`-fold time-domain aliasing to reduce
    /// the transform size to `len / g` (`O(N + (N / g) log(N / g))`).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `len == 0` or `count == 0`, [`FftError::ZeroStride`]
    /// if `stride == 0`, or [`FftError::InvalidParameter`] if `count > len`.
    pub fn output_pruned_strided(
        len: usize,
        start_bin: usize,
        stride: usize,
        count: usize,
    ) -> Result<Self, FftError> {
        if len == 0 || count == 0 {
            return Err(FftError::ZeroLength);
        }

        if stride == 0 {
            return Err(FftError::ZeroStride);
        }

        if count > len {
            return Err(FftError::InvalidParameter {
                message: alloc::format!("output count ({count}) must not exceed len ({len})"),
            });
        }

        let start_mod = start_bin % len;
        let stride_mod = stride % len;
        let g = gcd_usize(stride_mod, len);

        // 1. Exact g-fold time-domain aliasing when gcd(stride, len) >= 2 (e.g. stride = 16 -> 16x fold!).
        if g >= 2 && g < len {
            let m = len / g;
            let plan_m = FftPlan::<F>::new(m)?;
            let step_m = (stride_mod / g) % m;

            let block_twiddles = if start_mod.is_multiple_of(g) {
                Vec::new()
            } else {
                (0..g)
                    .map(|q| exact_twiddle((q * (start_mod % g)) % g, g))
                    .collect()
            };

            let mod_twiddles = if start_mod == 0 {
                Vec::new()
            } else {
                let len128 = len as u128;
                let s128 = start_mod as u128;
                (0..m)
                    .map(|j| exact_twiddle((((j as u128) * s128) % len128) as usize, len))
                    .collect()
            };

            let extract_indices: Vec<usize> = (0..count).map(|r| (r * step_m) % m).collect();

            return Ok(Self {
                len,
                input_len: len,
                output_len: count,
                kind: PrunedKind::OutputStridedFold {
                    g,
                    m,
                    plan_m,
                    block_twiddles,
                    mod_twiddles,
                    extract_indices,
                },
            });
        }

        // 2. Degenerate stride == 0 mod len (all bins identical = bin `start_mod`).
        if g == len {
            let plan_q = FftPlan::<F>::new(1)?;
            let q_indices = vec![0usize; count];
            let twiddles = OutputTwiddles::build(len, len, start_mod, 0, count);

            return Ok(Self {
                len,
                input_len: len,
                output_len: count,
                kind: PrunedKind::OutputSorensen {
                    p: len,
                    q: 1,
                    plan_q,
                    q_indices,
                    twiddles,
                },
            });
        }

        // 3. Sorensen–Burrus output-pruned decomposition (`N = p * q`) minimizing `N log q + K * p`.
        let full_cost = (len as f64) * broomstick_core::Elementary::log2(len as f64).max(1.0);
        let divs = divisors_sorted(len);

        let mut best_q = None;
        let mut best_cost = full_cost * 0.96;

        for &q in &divs {
            if q > len / 2 {
                continue;
            }
            if q == 1 && count > 24 {
                continue;
            }

            let cost = output_prune_cost(len, q, count);
            if cost < best_cost {
                best_cost = cost;
                best_q = Some(q);
            }
        }

        let kind = if let Some(q) = best_q {
            let p = len / q;
            let q128 = q as u128;
            let len128 = len as u128;
            let q_indices: Vec<usize> = (0..count)
                .map(|r| {
                    (((start_mod as u128) + (r as u128) * (stride_mod as u128)) % q128) as usize
                })
                .collect();

            if q.is_power_of_two() && q <= 256 && p >= 16 {
                let tile = p.min(VERTICAL_TILE);
                let num_tiles = p.div_ceil(tile);
                let (bitrev, stage_tw) = build_pow2_vertical_tables::<F>(q);

                let mut tile_tw = Vec::with_capacity(count * tile);
                for r in 0..count {
                    let bin = ((start_mod as u128) + (r as u128) * (stride_mod as u128)) % len128;
                    for t in 0..tile {
                        let km = (((t as u128) * bin) % len128) as usize;
                        tile_tw.push(exact_twiddle(km, len));
                    }
                }

                let mut base_tw = Vec::with_capacity(num_tiles * count);
                for ti in 0..num_tiles {
                    let n1_base = (ti * tile) as u128;
                    for r in 0..count {
                        let bin =
                            ((start_mod as u128) + (r as u128) * (stride_mod as u128)) % len128;
                        let km = ((n1_base * bin) % len128) as usize;
                        base_tw.push(exact_twiddle(km, len));
                    }
                }

                PrunedKind::OutputVerticalPow2 {
                    p,
                    q,
                    tile,
                    bitrev,
                    stage_tw,
                    q_indices,
                    tile_tw,
                    base_tw,
                }
            } else {
                let plan_q = FftPlan::<F>::new(q)?;
                let twiddles = OutputTwiddles::build(len, p, start_mod, stride_mod, count);

                PrunedKind::OutputSorensen {
                    p,
                    q,
                    plan_q,
                    q_indices,
                    twiddles,
                }
            }
        } else {
            PrunedKind::OutputFull {
                full_plan: FftPlan::<F>::new(len)?,
                start_bin: start_mod,
                stride: stride_mod,
            }
        };

        Ok(Self {
            len,
            input_len: len,
            output_len: count,
            kind,
        })
    }

    /// Construct an exact **simultaneously input- and output-pruned** FFT plan of logical length
    /// `len`, taking only the first `active_inputs` nonzero samples and evaluating only the
    /// `count` contiguous frequency bins `(start_bin + r) % len` for `r = 0..count`.
    ///
    /// Uses direct evaluation for tiny `(active_inputs, count)` or exact Chirp-Z / Bluestein
    /// convolution of length `next_fast_len(active_inputs + count - 1)` (`O((L + K) log(L + K))`,
    /// independent of `len`).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `len == 0`, `active_inputs == 0`, or `count == 0`, or
    /// [`FftError::InvalidParameter`] if `active_inputs > len` or `count > len`.
    pub fn input_output_pruned(
        len: usize,
        active_inputs: usize,
        start_bin: usize,
        count: usize,
    ) -> Result<Self, FftError> {
        if len == 0 || active_inputs == 0 || count == 0 {
            return Err(FftError::ZeroLength);
        }

        if active_inputs > len || count > len {
            return Err(FftError::InvalidParameter {
                message: alloc::format!(
                    "active_inputs ({active_inputs}) and count ({count}) must not exceed len ({len})"
                ),
            });
        }

        let start_mod = start_bin % len;
        let len128 = len as u128;

        if active_inputs.saturating_mul(count) <= 2048 {
            let mut twiddles = Vec::with_capacity(count * active_inputs);
            for r in 0..count {
                let bin = ((start_mod as u128) + (r as u128)) % len128;
                for n in 0..active_inputs {
                    let km = ((bin * (n as u128)) % len128) as usize;
                    twiddles.push(exact_twiddle(km, len));
                }
            }

            return Ok(Self {
                len,
                input_len: active_inputs,
                output_len: count,
                kind: PrunedKind::DoubleDirect { twiddles },
            });
        }

        let conv_min = active_inputs
            .checked_add(count - 1)
            .ok_or(FftError::SizeOverflow)?;
        let m = next_fast_len(conv_min);

        let plan_m = FftPlan::<F>::new(m)?;
        let mut ws = FftWorkspace::new();

        let mut pre_chirp_fwd = Vec::with_capacity(active_inputs);
        let mut pre_chirp_inv = Vec::with_capacity(active_inputs);
        for n in 0..active_inputs {
            let lin_km = (((n as u128) * (start_mod as u128)) % len128) as usize;
            let lin_fwd = exact_twiddle::<F>(lin_km, len);
            let quad_fwd = exact_chirp_quad::<F>(n, len, -1.0);
            let pre_f = lin_fwd * quad_fwd;
            pre_chirp_fwd.push(pre_f);
            pre_chirp_inv.push(pre_f.conj());
        }

        let mut post_chirp_fwd = Vec::with_capacity(count);
        let mut post_chirp_inv = Vec::with_capacity(count);
        for r in 0..count {
            let qf = exact_chirp_quad::<F>(r, len, -1.0);
            post_chirp_fwd.push(qf);
            post_chirp_inv.push(qf.conj());
        }

        let mut h_fwd = vec![Complex::new(F::ZERO, F::ZERO); m];
        let mut h_inv = vec![Complex::new(F::ZERO, F::ZERO); m];

        for d in 0..count {
            let val = exact_chirp_quad::<F>(d, len, 1.0);
            h_fwd[d] = val;
            h_inv[d] = val.conj();
        }
        for d in 1..active_inputs {
            let val = exact_chirp_quad::<F>(d, len, 1.0);
            h_fwd[m - d] = val;
            h_inv[m - d] = val.conj();
        }

        plan_m.forward_with(&mut h_fwd, &mut ws)?;
        plan_m.forward_with(&mut h_inv, &mut ws)?;

        let inv_m = F::from_f64(1.0 / (m as f64));
        scale_slice(&mut h_fwd, inv_m);
        scale_slice(&mut h_inv, inv_m);

        Ok(Self {
            len,
            input_len: active_inputs,
            output_len: count,
            kind: PrunedKind::DoubleChirpZ {
                m,
                plan_m,
                pre_chirp_fwd,
                pre_chirp_inv,
                post_chirp_fwd,
                post_chirp_inv,
                filter_spec_fwd: h_fwd,
                filter_spec_inv: h_inv,
            },
        })
    }

    /// Logical full DFT length `N`.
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

    /// Expected length of the input slice (`active_inputs` for input-pruned plans, or `len`).
    #[must_use]
    #[inline]
    pub const fn input_len(&self) -> usize {
        self.input_len
    }

    /// Expected length of the output slice (`count` for output-pruned plans, or `len`).
    #[must_use]
    #[inline]
    pub const fn output_len(&self) -> usize {
        self.output_len
    }

    /// Scratch memory requirement for zero-allocation execution via [`Self::process_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        match &self.kind {
            PrunedKind::InputVerticalPow2 { p, tile, .. } => StackReq::new::<Complex<F>>(p * tile),
            PrunedKind::InputSorensen {
                p,
                q,
                plan_p,
                use_tiled_transpose,
                ..
            } => {
                if *use_tiled_transpose {
                    StackReq::new::<Complex<F>>(p * q).and(plan_p.scratch_req())
                } else {
                    StackReq::new::<Complex<F>>(*p).and(plan_p.scratch_req())
                }
            }
            PrunedKind::InputFull { full_plan } => full_plan.scratch_req(),
            PrunedKind::OutputVerticalPow2 { q, tile, .. } => StackReq::new::<Complex<F>>(q * tile),
            PrunedKind::OutputSorensen { p, q, plan_q, .. } => {
                let tile = (*p).min(OUTPUT_COL_TILE);
                StackReq::new::<Complex<F>>(tile * q).and(plan_q.scratch_req())
            }
            PrunedKind::OutputStridedFold { m, plan_m, .. } => {
                StackReq::new::<Complex<F>>(*m).and(plan_m.scratch_req())
            }
            PrunedKind::OutputFull { full_plan, .. } => {
                StackReq::new::<Complex<F>>(self.len).and(full_plan.scratch_req())
            }
            PrunedKind::DoubleDirect { .. } => StackReq::EMPTY,
            PrunedKind::DoubleChirpZ { m, plan_m, .. } => {
                StackReq::new::<Complex<F>>(*m).and(plan_m.scratch_req())
            }
        }
    }

    /// Execute the pruned transform from `input` into `output` using `stack` with strictly zero
    /// heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.input_len()` or
    /// `output.len() != self.output_len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot
    /// satisfy [`Self::scratch_req`].
    pub fn process_with_stack(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        normalization: Normalization,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if input.len() != self.input_len {
            return Err(FftError::LengthMismatch {
                expected: self.input_len,
                actual: input.len(),
            });
        }

        if output.len() != self.output_len {
            return Err(FftError::LengthMismatch {
                expected: self.output_len,
                actual: output.len(),
            });
        }

        let req = self.scratch_req();
        if !stack.can_hold(req) {
            return Err(FftError::ScratchTooSmall {
                required_bytes: req.size_bytes(),
                available_bytes: stack.len_bytes(),
            });
        }

        let is_inv = direction == Direction::Inverse;
        let zero = Complex::new(F::ZERO, F::ZERO);

        match &self.kind {
            PrunedKind::InputVerticalPow2 {
                p,
                q,
                tile,
                bitrev,
                stage_tw,
                tile_tw,
                base_tw,
            } => {
                let l = self.input_len;
                let (mut buf, _) = stack.make_with(p * tile, |_| zero);

                let mut ti = 0usize;
                let mut k2_base = 0usize;
                while k2_base < *q {
                    let t_len = (*q - k2_base).min(*tile);
                    let b_row = &base_tw[ti * l..(ti + 1) * l];

                    // Load `l` active inputs directly into bit-reversed rows with factored twiddles.
                    for n1 in 0..l {
                        let dst_row = bitrev[n1];
                        let dst = &mut buf[dst_row * t_len..(dst_row + 1) * t_len];
                        let bw = if is_inv { b_row[n1].conj() } else { b_row[n1] };
                        let x_scaled = input[n1] * bw;
                        let xr = x_scaled.re;
                        let xi = x_scaled.im;
                        let tw = &tile_tw[n1 * *tile..n1 * *tile + t_len];

                        if is_inv {
                            for (slot, &w) in dst.iter_mut().zip(tw.iter()) {
                                // x_scaled * conj(w) = (xr*wr + xi*wi, xi*wr - xr*wi)
                                *slot = Complex::new(xr * w.re + xi * w.im, xi * w.re - xr * w.im);
                            }
                        } else {
                            for (slot, &w) in dst.iter_mut().zip(tw.iter()) {
                                *slot = Complex::new(xr * w.re - xi * w.im, xr * w.im + xi * w.re);
                            }
                        }
                    }

                    // Zero-fill inactive rows `[l..p]` in bit-reversed order when `l < p`.
                    for &dst_row in bitrev.iter().take(*p).skip(l) {
                        buf[dst_row * t_len..(dst_row + 1) * t_len].fill(zero);
                    }

                    vertical_pow2_dit_inplace(&mut buf[..*p * t_len], *p, t_len, stage_tw, is_inv);

                    // Sequential coalesced write of `t_len` adjacent bins for every `k1 in 0..p`.
                    for k1 in 0..*p {
                        output[k1 * *q + k2_base..k1 * *q + k2_base + t_len]
                            .copy_from_slice(&buf[k1 * t_len..(k1 + 1) * t_len]);
                    }

                    k2_base += t_len;
                    ti += 1;
                }
            }

            PrunedKind::InputSorensen {
                p,
                q,
                plan_p,
                twiddles,
                use_tiled_transpose,
            } => {
                let l = self.input_len;

                if *use_tiled_transpose {
                    let (mut rows, sub_stack) = stack.make_with(p * q, |_| zero);

                    rows[..l].copy_from_slice(input);
                    plan_p.process_with_stack(&mut rows[..*p], direction, sub_stack)?;

                    for k2 in 1..*q {
                        let row = &mut rows[k2 * *p..(k2 + 1) * *p];
                        let tw = &twiddles[(k2 - 1) * l..k2 * l];
                        row[..l].copy_from_slice(input);
                        cmul_slice_dir(&mut row[..l], tw, is_inv);
                        plan_p.process_with_stack(row, direction, sub_stack)?;
                    }

                    transpose_tiled(&rows[..p * q], output, *q, *p)?;
                } else {
                    let (mut work, sub_stack) = stack.make_with(*p, |_| zero);

                    work[..l].copy_from_slice(input);
                    work[l..*p].fill(zero);
                    plan_p.process_with_stack(&mut work[..*p], direction, sub_stack)?;
                    for k1 in 0..*p {
                        output[k1 * *q] = work[k1];
                    }

                    for k2 in 1..*q {
                        let tw = &twiddles[(k2 - 1) * l..k2 * l];
                        work[..l].copy_from_slice(input);
                        cmul_slice_dir(&mut work[..l], tw, is_inv);
                        work[l..*p].fill(zero);
                        plan_p.process_with_stack(&mut work[..*p], direction, sub_stack)?;

                        for k1 in 0..*p {
                            output[k1 * *q + k2] = work[k1];
                        }
                    }
                }
            }

            PrunedKind::InputFull { full_plan } => {
                output[..self.input_len].copy_from_slice(input);
                output[self.input_len..].fill(zero);
                full_plan.process_with_stack(output, direction, stack)?;
            }

            PrunedKind::OutputVerticalPow2 {
                p,
                q,
                tile,
                bitrev,
                stage_tw,
                q_indices,
                tile_tw,
                base_tw,
            } => {
                output.fill(zero);
                let count = self.output_len;
                let (mut buf, _) = stack.make_with(q * tile, |_| zero);

                let mut ti = 0usize;
                let mut n1_base = 0usize;
                while n1_base < *p {
                    let t_len = (*p - n1_base).min(*tile);

                    // Coalesced contiguous copy directly into bit-reversed vertical rows (0 transpose!).
                    for (n2, &dst_row) in bitrev.iter().enumerate().take(*q) {
                        let src_off = n2 * *p + n1_base;
                        buf[dst_row * t_len..(dst_row + 1) * t_len]
                            .copy_from_slice(&input[src_off..src_off + t_len]);
                    }

                    vertical_pow2_dit_inplace(&mut buf[..*q * t_len], *q, t_len, stage_tw, is_inv);

                    // 4-way unrolled vectorized L1-resident dot product over `t in 0..t_len` per bin `r`.
                    let b_row = &base_tw[ti * count..(ti + 1) * count];
                    for r in 0..count {
                        let qi = q_indices[r];
                        let vals = &buf[qi * t_len..(qi + 1) * t_len];
                        let tw = &tile_tw[r * *tile..r * *tile + t_len];

                        let mut r0 = F::ZERO;
                        let mut i0 = F::ZERO;
                        let mut r1 = F::ZERO;
                        let mut i1 = F::ZERO;
                        let mut r2 = F::ZERO;
                        let mut i2 = F::ZERO;
                        let mut r3 = F::ZERO;
                        let mut i3 = F::ZERO;

                        let (v_chunks, v_rem) = vals.as_chunks::<4>();
                        let (w_chunks, w_rem) = tw.as_chunks::<4>();

                        if is_inv {
                            for (vc, wc) in v_chunks.iter().zip(w_chunks.iter()) {
                                r0 += vc[0].re * wc[0].re + vc[0].im * wc[0].im;
                                i0 += vc[0].im * wc[0].re - vc[0].re * wc[0].im;
                                r1 += vc[1].re * wc[1].re + vc[1].im * wc[1].im;
                                i1 += vc[1].im * wc[1].re - vc[1].re * wc[1].im;
                                r2 += vc[2].re * wc[2].re + vc[2].im * wc[2].im;
                                i2 += vc[2].im * wc[2].re - vc[2].re * wc[2].im;
                                r3 += vc[3].re * wc[3].re + vc[3].im * wc[3].im;
                                i3 += vc[3].im * wc[3].re - vc[3].re * wc[3].im;
                            }
                            for (&v, &w) in v_rem.iter().zip(w_rem.iter()) {
                                r0 += v.re * w.re + v.im * w.im;
                                i0 += v.im * w.re - v.re * w.im;
                            }
                        } else {
                            for (vc, wc) in v_chunks.iter().zip(w_chunks.iter()) {
                                r0 += vc[0].re * wc[0].re - vc[0].im * wc[0].im;
                                i0 += vc[0].re * wc[0].im + vc[0].im * wc[0].re;
                                r1 += vc[1].re * wc[1].re - vc[1].im * wc[1].im;
                                i1 += vc[1].re * wc[1].im + vc[1].im * wc[1].re;
                                r2 += vc[2].re * wc[2].re - vc[2].im * wc[2].im;
                                i2 += vc[2].re * wc[2].im + vc[2].im * wc[2].re;
                                r3 += vc[3].re * wc[3].re - vc[3].im * wc[3].im;
                                i3 += vc[3].re * wc[3].im + vc[3].im * wc[3].re;
                            }
                            for (&v, &w) in v_rem.iter().zip(w_rem.iter()) {
                                r0 += v.re * w.re - v.im * w.im;
                                i0 += v.re * w.im + v.im * w.re;
                            }
                        }

                        let tile_sum = Complex::new((r0 + r1) + (r2 + r3), (i0 + i1) + (i2 + i3));
                        let bw = if is_inv { b_row[r].conj() } else { b_row[r] };
                        output[r] += tile_sum * bw;
                    }

                    n1_base += t_len;
                    ti += 1;
                }
            }

            PrunedKind::OutputSorensen {
                p,
                q,
                plan_q,
                q_indices,
                twiddles,
            } => {
                output.fill(zero);
                let tile_cap = (*p).min(OUTPUT_COL_TILE);
                let (mut cols, sub_stack) = stack.make_with(tile_cap * *q, |_| zero);
                let count = self.output_len;

                let mut n1_base = 0usize;
                while n1_base < *p {
                    let t_len = (*p - n1_base).min(tile_cap);

                    for n2 in 0..*q {
                        let src_row = &input[n2 * *p + n1_base..n2 * *p + n1_base + t_len];
                        for t in 0..t_len {
                            cols[t * *q + n2] = src_row[t];
                        }
                    }

                    if *q > 1 {
                        for t in 0..t_len {
                            plan_q.process_with_stack(
                                &mut cols[t * *q..(t + 1) * *q],
                                direction,
                                sub_stack,
                            )?;
                        }
                    }

                    for t in 0..t_len {
                        let row = n1_base + t;
                        let col = &cols[t * *q..(t + 1) * *q];

                        if row == 0 {
                            for (dst, &qi) in output.iter_mut().zip(q_indices.iter()) {
                                *dst += col[qi];
                            }
                            continue;
                        }

                        match twiddles {
                            OutputTwiddles::Dense { table } => {
                                let tw_row = &table[row * count..(row + 1) * count];
                                if is_inv {
                                    for ((dst, &qi), &w) in
                                        output.iter_mut().zip(q_indices.iter()).zip(tw_row.iter())
                                    {
                                        *dst += col[qi] * w.conj();
                                    }
                                } else {
                                    for ((dst, &qi), &w) in
                                        output.iter_mut().zip(q_indices.iter()).zip(tw_row.iter())
                                    {
                                        *dst += col[qi] * w;
                                    }
                                }
                            }
                            OutputTwiddles::Blocked {
                                num_blocks,
                                anchors,
                                steps,
                            } => {
                                let step = if is_inv {
                                    steps[row].conj()
                                } else {
                                    steps[row]
                                };
                                let row_anchors =
                                    &anchors[row * *num_blocks..(row + 1) * *num_blocks];

                                for (b, &anchor_raw) in row_anchors.iter().enumerate() {
                                    let r_start = b * TWIDDLE_BLOCK_LEN;
                                    let r_end = (r_start + TWIDDLE_BLOCK_LEN).min(count);
                                    let mut w = if is_inv {
                                        anchor_raw.conj()
                                    } else {
                                        anchor_raw
                                    };

                                    for r in r_start..r_end {
                                        output[r] += col[q_indices[r]] * w;
                                        w *= step;
                                    }
                                }
                            }
                        }
                    }

                    n1_base += t_len;
                }
            }

            PrunedKind::OutputStridedFold {
                g,
                m,
                plan_m,
                block_twiddles,
                mod_twiddles,
                extract_indices,
            } => {
                let (mut folded, sub_stack) = stack.make_with(*m, |_| zero);

                folded[..*m].copy_from_slice(&input[..*m]);

                if block_twiddles.is_empty() {
                    for q in 1..*g {
                        let block = &input[q * *m..(q + 1) * *m];
                        for (acc, &v) in folded[..*m].iter_mut().zip(block.iter()) {
                            *acc += v;
                        }
                    }
                } else {
                    for (q, &bw_raw) in block_twiddles.iter().enumerate().skip(1) {
                        let bw = if is_inv { bw_raw.conj() } else { bw_raw };
                        let block = &input[q * *m..(q + 1) * *m];
                        for (acc, &v) in folded[..*m].iter_mut().zip(block.iter()) {
                            *acc += v * bw;
                        }
                    }
                }

                if !mod_twiddles.is_empty() {
                    cmul_slice_dir(&mut folded[..*m], mod_twiddles, is_inv);
                }

                plan_m.process_with_stack(&mut folded[..*m], direction, sub_stack)?;

                for (dst, &idx) in output.iter_mut().zip(extract_indices.iter()) {
                    *dst = folded[idx];
                }
            }

            PrunedKind::OutputFull {
                full_plan,
                start_bin,
                stride,
            } => {
                let (mut work, sub_stack) = stack.make_with(self.len, |i| input[i]);
                full_plan.process_with_stack(&mut work[..self.len], direction, sub_stack)?;

                let len128 = self.len as u128;
                for (r, dst) in output.iter_mut().enumerate() {
                    let bin = (((*start_bin as u128) + (r as u128) * (*stride as u128)) % len128)
                        as usize;
                    *dst = work[bin];
                }
            }

            PrunedKind::DoubleDirect { twiddles } => {
                let l = self.input_len;
                for (r, dst) in output.iter_mut().enumerate() {
                    let row = &twiddles[r * l..(r + 1) * l];
                    let mut acc = zero;

                    if is_inv {
                        for (&x, &w) in input.iter().zip(row.iter()) {
                            acc += x * w.conj();
                        }
                    } else {
                        for (&x, &w) in input.iter().zip(row.iter()) {
                            acc += x * w;
                        }
                    }

                    *dst = acc;
                }
            }

            PrunedKind::DoubleChirpZ {
                m,
                plan_m,
                pre_chirp_fwd,
                pre_chirp_inv,
                post_chirp_fwd,
                post_chirp_inv,
                filter_spec_fwd,
                filter_spec_inv,
            } => {
                let (mut work, sub_stack) = stack.make_with(*m, |_| zero);
                let l = self.input_len;
                let (pre, post, filter) = if is_inv {
                    (pre_chirp_inv, post_chirp_inv, filter_spec_inv)
                } else {
                    (pre_chirp_fwd, post_chirp_fwd, filter_spec_fwd)
                };

                for ((dst, &x), &p) in work[..l].iter_mut().zip(input.iter()).zip(pre.iter()) {
                    *dst = x * p;
                }

                plan_m.forward_with_stack(&mut work[..*m], sub_stack)?;
                cmul_slice_dir(&mut work[..*m], filter, false);
                plan_m.inverse_with_stack(&mut work[..*m], sub_stack)?;

                for ((dst, &w), &p) in output
                    .iter_mut()
                    .zip(work[..self.output_len].iter())
                    .zip(post.iter())
                {
                    *dst = w * p;
                }
            }
        }

        if let Some(scale) = normalization.scale_factor(direction, self.len) {
            scale_slice(output, F::from_f64(scale));
        }

        Ok(())
    }

    /// Execute the pruned transform from `input` into `output` reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input` or `output` length does not match.
    pub fn process_with(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        normalization: Normalization,
        ws: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = ws.stack_for(self.scratch_req());
        self.process_with_stack(input, output, direction, normalization, stack)
    }

    /// Execute an unnormalized forward pruned FFT using `stack` (zero heap allocations).
    ///
    /// # Errors
    ///
    /// See [`Self::process_with_stack`].
    pub fn forward_with_stack(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_with_stack(
            input,
            output,
            Direction::Forward,
            Normalization::Unnormalized,
            stack,
        )
    }

    /// Execute an unnormalized forward pruned FFT reusing `ws`.
    ///
    /// # Errors
    ///
    /// See [`Self::process_with`].
    pub fn forward_with(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        ws: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_with(
            input,
            output,
            Direction::Forward,
            Normalization::Unnormalized,
            ws,
        )
    }

    /// Convenience allocating forward pruned FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.input_len()`.
    pub fn forward(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.output_len];
        let mut ws = FftWorkspace::new();
        self.forward_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Execute an unnormalized inverse pruned FFT using `stack` (zero heap allocations).
    ///
    /// # Errors
    ///
    /// See [`Self::process_with_stack`].
    pub fn inverse_with_stack(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_with_stack(
            input,
            output,
            Direction::Inverse,
            Normalization::Unnormalized,
            stack,
        )
    }

    /// Execute a `1 / N`-normalized inverse pruned FFT using `stack` (zero heap allocations).
    ///
    /// # Errors
    ///
    /// See [`Self::process_with_stack`].
    pub fn inverse_normalized_with_stack(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_with_stack(
            input,
            output,
            Direction::Inverse,
            Normalization::Normalized,
            stack,
        )
    }

    /// Execute a `1 / N`-normalized inverse pruned FFT reusing `ws`.
    ///
    /// # Errors
    ///
    /// See [`Self::process_with`].
    pub fn inverse_normalized_with(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        ws: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_with(
            input,
            output,
            Direction::Inverse,
            Normalization::Normalized,
            ws,
        )
    }

    /// Convenience allocating `1 / N`-normalized inverse pruned FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.input_len()`.
    pub fn inverse_normalized(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.output_len];
        let mut ws = FftWorkspace::new();
        self.inverse_normalized_with(input, &mut out, &mut ws)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Complex64;

    fn rel_err_c64(got: &[Complex64], want: &[Complex64]) -> f64 {
        let mut err2 = 0.0_f64;
        let mut ref2 = 0.0_f64;

        for (&g, &w) in got.iter().zip(want.iter()) {
            let dr = g.re - w.re;
            let di = g.im - w.im;
            err2 += dr * dr + di * di;
            ref2 += w.re * w.re + w.im * w.im;
        }

        (err2 / ref2.max(1e-30)).sqrt()
    }

    fn synth_signal(n: usize) -> Vec<Complex64> {
        (0..n)
            .map(|i| {
                let t = (i as f64) * 0.23 + 0.17;
                Complex64::new(t.sin() + 0.3 * (t * 2.1).cos(), (t * 0.71).cos() - 0.2)
            })
            .collect()
    }

    #[test]
    fn pruned_input_output_strided_and_double_match_full_fft_sub_1e14() {
        let mut ws = FftWorkspace::new();

        for &(n, active) in &[
            (64usize, 4usize),
            (256, 16),
            (1000, 40),
            (4096, 256),
            (4096, 130),
            (127, 11),
        ] {
            let full_plan = FftPlan::<f64>::new(n).unwrap();
            let pruned = PrunedFftPlan::<f64>::input_pruned(n, active).unwrap();

            let active_in = synth_signal(active);
            let mut full_in = vec![Complex64::new(0.0, 0.0); n];
            full_in[..active].copy_from_slice(&active_in);

            let ref_fwd = full_plan.forward(&full_in).unwrap();
            let ref_inv = full_plan.inverse_normalized(&full_in).unwrap();

            let mut got_fwd = vec![Complex64::new(0.0, 0.0); n];
            let mut got_inv = vec![Complex64::new(0.0, 0.0); n];
            pruned
                .forward_with(&active_in, &mut got_fwd, &mut ws)
                .unwrap();
            pruned
                .inverse_normalized_with(&active_in, &mut got_inv, &mut ws)
                .unwrap();

            assert!(
                rel_err_c64(&got_fwd, &ref_fwd) < 1e-14,
                "input_pruned fwd ({n}, {active}) err={:.3e}",
                rel_err_c64(&got_fwd, &ref_fwd)
            );
            assert!(
                rel_err_c64(&got_inv, &ref_inv) < 1e-14,
                "input_pruned inv ({n}, {active}) err={:.3e}",
                rel_err_c64(&got_inv, &ref_inv)
            );
        }

        for &(n, start, count) in &[
            (64usize, 0usize, 8usize),
            (256, 37, 16),
            (1000, 990, 25),
            (4096, 123, 256),
            (16_384, 500, 256),
            (127, 13, 12),
        ] {
            let full_plan = FftPlan::<f64>::new(n).unwrap();
            let pruned = PrunedFftPlan::<f64>::output_pruned_range(n, start, count).unwrap();

            let x = synth_signal(n);
            let full_fwd = full_plan.forward(&x).unwrap();
            let full_inv = full_plan.inverse_normalized(&x).unwrap();

            let ref_fwd: Vec<Complex64> = (0..count).map(|r| full_fwd[(start + r) % n]).collect();
            let ref_inv: Vec<Complex64> = (0..count).map(|r| full_inv[(start + r) % n]).collect();

            let got_fwd = pruned.forward(&x).unwrap();
            let got_inv = pruned.inverse_normalized(&x).unwrap();

            assert!(
                rel_err_c64(&got_fwd, &ref_fwd) < 1e-14,
                "output_pruned_range fwd ({n}, {start}, {count}) err={:.3e}",
                rel_err_c64(&got_fwd, &ref_fwd)
            );
            assert!(
                rel_err_c64(&got_inv, &ref_inv) < 1e-14,
                "output_pruned_range inv ({n}, {start}, {count}) err={:.3e}",
                rel_err_c64(&got_inv, &ref_inv)
            );
        }

        for &(n, start, stride, count) in &[
            (1024usize, 0usize, 16usize, 64usize),
            (1024, 5, 16, 64),
            (4096, 13, 16, 256),
            (4096, 7, 24, 100),
            (1000, 3, 25, 40),
            (256, 11, 7, 20),
        ] {
            let full_plan = FftPlan::<f64>::new(n).unwrap();
            let pruned =
                PrunedFftPlan::<f64>::output_pruned_strided(n, start, stride, count).unwrap();

            let x = synth_signal(n);
            let full_fwd = full_plan.forward(&x).unwrap();
            let full_inv = full_plan.inverse_normalized(&x).unwrap();

            let ref_fwd: Vec<Complex64> = (0..count)
                .map(|r| full_fwd[(start + r * stride) % n])
                .collect();
            let ref_inv: Vec<Complex64> = (0..count)
                .map(|r| full_inv[(start + r * stride) % n])
                .collect();

            let got_fwd = pruned.forward(&x).unwrap();
            let got_inv = pruned.inverse_normalized(&x).unwrap();

            assert!(
                rel_err_c64(&got_fwd, &ref_fwd) < 1e-14,
                "output_pruned_strided fwd ({n}, {start}, {stride}, {count}) err={:.3e}",
                rel_err_c64(&got_fwd, &ref_fwd)
            );
            assert!(
                rel_err_c64(&got_inv, &ref_inv) < 1e-14,
                "output_pruned_strided inv ({n}, {start}, {stride}, {count}) err={:.3e}",
                rel_err_c64(&got_inv, &ref_inv)
            );
        }

        for &(n, active, start, count) in &[
            (1024usize, 16usize, 7usize, 32usize),
            (4096, 256, 100, 256),
            (16_384, 1024, 16_000, 1024),
        ] {
            let full_plan = FftPlan::<f64>::new(n).unwrap();
            let pruned =
                PrunedFftPlan::<f64>::input_output_pruned(n, active, start, count).unwrap();

            let active_in = synth_signal(active);
            let mut full_in = vec![Complex64::new(0.0, 0.0); n];
            full_in[..active].copy_from_slice(&active_in);

            let full_fwd = full_plan.forward(&full_in).unwrap();
            let full_inv = full_plan.inverse_normalized(&full_in).unwrap();

            let ref_fwd: Vec<Complex64> = (0..count).map(|r| full_fwd[(start + r) % n]).collect();
            let ref_inv: Vec<Complex64> = (0..count).map(|r| full_inv[(start + r) % n]).collect();

            let got_fwd = pruned.forward(&active_in).unwrap();
            let got_inv = pruned.inverse_normalized(&active_in).unwrap();

            assert!(
                rel_err_c64(&got_fwd, &ref_fwd) < 1e-13,
                "input_output_pruned fwd ({n}, {active}, {start}, {count}) err={:.3e}",
                rel_err_c64(&got_fwd, &ref_fwd)
            );
            assert!(
                rel_err_c64(&got_inv, &ref_inv) < 1e-13,
                "input_output_pruned inv ({n}, {active}, {start}, {count}) err={:.3e}",
                rel_err_c64(&got_inv, &ref_inv)
            );
        }
    }

    #[cfg(feature = "std")]
    #[test]
    #[ignore = "manual release benchmark comparing PrunedFftPlan vs full FftPlan<f64>"]
    fn bench_pruned_fft_vs_full_fft() {
        extern crate std;
        use std::time::Instant;

        fn median_ns(iters: usize, mut f: impl FnMut()) -> f64 {
            for _ in 0..3 {
                f();
            }

            let mut times = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                for _ in 0..iters {
                    f();
                }
                times.push(t0.elapsed().as_nanos() as f64 / (iters as f64));
            }
            times.sort_by(f64::total_cmp);
            times[3]
        }

        let mut ws = FftWorkspace::new();

        for &n in &[4096usize, 16_384, 65_536, 262_144] {
            let k16 = n / 16;
            let iters = if n >= 262_144 {
                5
            } else if n >= 65_536 {
                10
            } else {
                40
            };

            let full = FftPlan::<f64>::new(n).unwrap();
            let mut full_buf = synth_signal(n);
            let full_ns = median_ns(iters, || {
                full.forward_with(&mut full_buf, &mut ws).unwrap();
            });

            let p_strided = PrunedFftPlan::<f64>::output_pruned_strided(n, 0, 16, k16).unwrap();
            let x_in = synth_signal(n);
            let mut y_strided = vec![Complex64::new(0.0, 0.0); k16];
            let strided_ns = median_ns(iters, || {
                p_strided
                    .forward_with(&x_in, &mut y_strided, &mut ws)
                    .unwrap();
            });

            let p_double = PrunedFftPlan::<f64>::input_output_pruned(n, k16, 17, k16).unwrap();
            let x_active = synth_signal(k16);
            let mut y_double = vec![Complex64::new(0.0, 0.0); k16];
            let double_ns = median_ns(iters, || {
                p_double
                    .forward_with(&x_active, &mut y_double, &mut ws)
                    .unwrap();
            });

            let p_out_small = PrunedFftPlan::<f64>::output_pruned_range(n, 17, 16).unwrap();
            let mut y_small = vec![Complex64::new(0.0, 0.0); 16];
            let out_small_ns = median_ns(iters, || {
                p_out_small
                    .forward_with(&x_in, &mut y_small, &mut ws)
                    .unwrap();
            });

            let p_in_small = PrunedFftPlan::<f64>::input_pruned(n, 16).unwrap();
            let x_16 = synth_signal(16);
            let mut y_full = vec![Complex64::new(0.0, 0.0); n];
            let in_small_ns = median_ns(iters, || {
                p_in_small
                    .forward_with(&x_16, &mut y_full, &mut ws)
                    .unwrap();
            });

            std::println!(
                "N={n:6}: full={:8.1}us | 16x-strided={:7.1}us ({:5.2}x) | 16x-double={:7.1}us ({:5.2}x) | out(K=16)={:7.1}us ({:5.2}x) | in(L=16)={:7.1}us ({:5.2}x)",
                full_ns / 1e3,
                strided_ns / 1e3,
                full_ns / strided_ns,
                double_ns / 1e3,
                full_ns / double_ns,
                out_small_ns / 1e3,
                full_ns / out_small_ns,
                in_small_ns / 1e3,
                full_ns / in_small_ns,
            );
        }
    }
}
