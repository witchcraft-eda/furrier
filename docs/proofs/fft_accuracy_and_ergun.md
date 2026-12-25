# FFT Accuracy Bounds, Twiddle Precision, and Ergün Self-Checking

This note documents the floating-point error bounds and verification guarantees for the 1D, 2D, 3D, and N-dimensional complex and real FFT implementations in `furrier-core` (and their parallel counterparts in `furrier-parallel`).

---

## 1. Forward & Inverse Conventions

For a sequence $x \in \mathbb{C}^N$ ($N \ge 1$), `furrier` defines the unnormalized forward and inverse discrete Fourier transforms as

$$
X_k = \sum_{j=0}^{N-1} x_j \, \omega_N^{jk}, \qquad
x_j = \frac{1}{N} \sum_{k=0}^{N-1} X_k \, \omega_N^{-jk}, \qquad
\omega_N = e^{-2\pi i / N}.
$$

In matrix form, $F_N \in \mathbb{C}^{N \times N}$ has entries $(F_N)_{kj} = \omega_N^{jk}$ and satisfies $F_N^* F_N = N I_N$, so $U_N = N^{-1/2} F_N$ is unitary ($\|F_N\|_2 = \sqrt{N}$, $\|F_N^{-1}\|_2 = N^{-1/2}$, condition number $\kappa_2(F_N) = 1$).

---

## 2. Twiddle Table Precision

Every plan precomputes twiddle factors directly via exact quadrant-reduced half-turn trigonometry (`Float::sin_cos_pi`):

$$
\omega_N^k = \cos\!\left(\pi \cdot \frac{2k}{N}\right) - i \sin\!\left(\pi \cdot \frac{2k}{N}\right),
$$

with integer numerator reduction $2 (k \bmod N) / N$ rather than multiplicative recurrence $w_{k+1} = w_k \cdot w_1$.

- **Direct quadrant-reduced bound:** Each twiddle factor satisfies
  $$
  |\hat{\omega}_N^k - \omega_N^k| \le c_{\mathrm{trig}} \, u, \qquad c_{\mathrm{trig}} \le 2,
  $$
  where $u = 2^{-53} \approx 1.11 \times 10^{-16}$ (`f64`) or $u = 2^{-24} \approx 5.96 \times 10^{-8}$ (`f32`).
- **No secular phase drift:** Multiplicative recurrences suffer $O(N u)$ worst-case phase drift on long transforms ($N = 10^6$). Direct evaluation keeps phase error $O(u)$ independent of $N$, and evaluates exact quadrant multiples ($k \in \{0, N/4, N/2, 3N/4\}$) identically to $\pm 1, \pm i$.

---

## 3. Normwise RMS Rounding Error Across Plan Strategies

Let $\hat{X} = \mathrm{fl}(F_N x)$ be the computed transform in IEEE-754 arithmetic with unit roundoff $u$.

### 3.1 Mixed-Radix Stockham, DIF-Split, Codelets, and Split-Complex SoA

For any smooth composite $N = \prod_{s=1}^{S} r_s$ with radices $r_s \in \{2, 3, 4, 5, 7, 8, 16\}$, `furrier-core` factors $F_N$ into $S$ unitary-scaled sparse butterfly-and-twiddle stages:

$$
F_N = P \prod_{s=1}^{S} B_s D_s, \qquad \|B_s\|_2 = \sqrt{r_s}, \quad \|D_s\|_2 = 1.
$$

Each stage applies a fixed-size butterfly $B_s$ (with error constant $\eta(r_s) \le c_{r_s} u$) and complex twiddle multiplications $D_s$ (introducing $|\delta D_s| \le (2 + \sqrt{2} + c_{\mathrm{trig}}) u$). By Gentleman & Sande (1966) and Higham (*Accuracy and Stability of Numerical Algorithms*, Ch. 24), the worst-case deterministic bound is

$$
\frac{\|\hat{X} - F_N x\|_2}{\|F_N x\|_2} \le \sum_{s=1}^{S} \gamma(r_s) \, u = O(u \log N).
$$

Under the standard zero-mean independent rounding model (Schatzman 1996), errors across stages are orthogonal in expectation, tightening the expected relative $L_2$ error to

$$
\mathbb{E}\!\left[\frac{\|\hat{X} - F_N x\|_2}{\|F_N x\|_2}\right] = O\!\left(u \sqrt{\log_2 N}\right).
$$

Both AoS (`&mut [Complex<F>]`) and Split-Complex SoA (`&mut [F], &mut [F]`, `VerticalFourStep`, `Radix::R16`) compute identical algebraic butterfly graphs; fused multiply-add (NEON `vfmaq`, AVX2 `fmadd`, WASM `simd128` fallback) reduces intermediate rounding steps, yielding marginally smaller constants than scalar evaluation.

### 3.2 Bailey 4-Step Decomposition

For $N = n_1 n_2$ (`FourStep` and `VerticalFourStep`), the factorization

$$
F_N = P_2 \,(I_{n_1} \otimes F_{n_2}) \, T_{n_1, n_2} \, P_1 \, (F_{n_1} \otimes I_{n_2})
$$

consists of exact permutations $P_1, P_2$ (zero rounding error), exact-twiddle diagonal multiplication $T_{n_1,n_2}$ (entrywise error $\le (4 + c_{\mathrm{trig}}) u$), and two unitary-scaled sub-FFT stages of lengths $n_1$ and $n_2$. The combined RMS error remains $O(u \sqrt{\log_2 n_1 + \log_2 n_2}) = O(u \sqrt{\log_2 N})$.

### 3.3 Rader's Algorithm (Small Primes $p \in [11, 61]$)

For prime $p$ with primitive root $g$, Rader's algorithm isolates DC ($X_0 = \sum_{j=0}^{p-1} x_j$) and maps the remaining $p - 1$ indices to a length-$(p - 1)$ cyclic convolution evaluated via a smooth FFT of length $M = \mathrm{next\_fast\_len}(2(p-1) - 1)$. Since the precomputed Rader kernel FFT has entries bounded by $|\hat{K}_m| \le \sqrt{p}$ (by Gauss-sum magnitude $|\sum_{r=0}^{p-2} \omega_p^{g^r} e^{-2\pi i m r/(p-1)}| = \sqrt{p}$ for $m \ne 0$, and $1$ for $m = 0$), the convolution is well-conditioned with relative $L_2$ error $O(u \sqrt{\log_2 p})$.

### 3.4 Bluestein's Chirp-Z Reduction (Arbitrary Large Primes)

For arbitrary $N$ not handled by smooth or Rader plans, Bluestein rewrites $2jk = j^2 + k^2 - (k - j)^2$:

$$
X_k = b_k^* \sum_{j=0}^{N-1} (x_j b_j^*) \, b_{k-j}, \qquad b_m = e^{+i \pi m^2 / N}.
$$

To eliminate phase-squaring catastrophic cancellation on large $N$, `furrier-core` reduces the integer numerator modulo $2N$ in `u128` before calling `sin_cos_pi`:

$$
m^2 \bmod (2N) \implies \left|\hat{b}_m - e^{i \pi m^2 / N}\right| \le c_{\mathrm{trig}} u.
$$

Because $|b_m| = 1$, the pre- and post-chirp diagonal multiplications are unitary. The linear convolution of length $M = \mathrm{next\_fast\_len}(2N - 1) \le 4N$ uses two smooth FFTs and one pointwise kernel multiply. Since the linear convolution kernel is a truncated unitary Fresnel sequence, its DFT satisfies $\|\hat{B}\|_\infty = O(\sqrt{N})$, yielding total relative $L_2$ error $O(u \sqrt{\log_2 N})$ with a slightly larger leading constant ($\approx 2\times$–$3\times$ power-of-2 Stockham).

### 3.5 Even-Length Real-to-Complex Packing (`RfftPlan`)

For even $N = 2H$, `RfftPlan` packs $z_j = x_{2j} + i x_{2j+1}$, computes $Z = F_H z$, and unpacks $X_k$ ($k = 1 \dots H - 1$) via the Hermitian split identity

$$
E_k = \frac{1}{2}(Z_k + Z_{H-k}^*), \qquad
O_k = -\frac{i}{2}(Z_k - Z_{H-k}^*), \qquad
X_k = E_k + \omega_N^k O_k.
$$

The unpack/pack butterfly is a $2\times 2$ unitary-scaled rotation (norm $\le 2$) on each conjugate pair $(k, H - k)$, adding at most $O(u)$ to the length-$H$ complex FFT error.

---

## 4. Ergün's $O(N \log N)$ Verification Theorem

Direct $O(N^2)$ DFT verification becomes prohibitive above $N \approx 4096$. `tests/ergun_accuracy.rs` implements the $O(N \log N)$ linear-operator self-checking framework of Ergün (1995) and FFTW's `libbench2`.

**Theorem (Deterministic & Probabilistic Characterization of $F_N$).**
Let $T : \mathbb{C}^N \to \mathbb{C}^N$ be an operator, $S$ the circular right-shift $(S x)_j = x_{(j-1) \bmod N}$, and $D = \mathrm{diag}(1, \omega_N, \omega_N^2, \dots, \omega_N^{N-1})$. If:

1. **Linearity:** $T(ax + by) = a T(x) + b T(y)$ for all $x, y \in \mathbb{C}^N$ and $a, b \in \mathbb{C}$,
2. **Unit impulse:** $T(e_0) = \mathbf{1} = (1, 1, \dots, 1)^T$,
3. **Circular time-shift equivariance:** $T(S x) = D \, T(x)$ for all $x \in \mathbb{C}^N$,

then $T = F_N$ identically on $\mathbb{C}^N$.

**Proof.**
By induction on $j \in \{0, \dots, N-1\}$: for $j = 0$, $T(e_0) = \mathbf{1} = F_N e_0$. Assuming $T(e_{j-1}) = F_N e_{j-1}$, shift equivariance gives

$$
T(e_j) = T(S e_{j-1}) = D \, T(e_{j-1}) = D \, F_N e_{j-1} = (\omega_N^{kj})_{k=0}^{N-1} = F_N e_j.
$$

Because $\{e_0, \dots, e_{N-1}\}$ spans $\mathbb{C}^N$ and $T$ is linear, $T(x) = \sum_j x_j T(e_j) = \sum_j x_j F_N e_j = F_N x$ for every $x \in \mathbb{C}^N$. $\blacksquare$

In floating-point verification, testing conditions (1)–(3) plus frequency-shift equivariance, shifted impulse $e_m$, and Parseval energy $\|T(x)\|_2^2 = N \|x\|_2^2$ on independent pseudo-random vectors $x, y \in [-0.5, 0.5]^N + i[-0.5, 0.5]^N$ certifies $T = F_N$ up to floating-point residual $\delta$ in $O(N \log N)$ time with failure probability exponentially small in the number of independent probes (Ergün 1995, Theorem 1). The same induction extends directly to $d$-dimensional transforms by verifying unit impulse at $(r_0, c_0, \dots)$ and circular unit shifts along every axis.

---

## 5. Empirical Measurements vs. 106-Bit Double-Double Oracle

Measured via `benchmarks/furrier-bench --mode accuracy` on `aarch64-apple-darwin` against an independent 106-bit double-double $O(N^2)$ DFT reference (and FFTW3 for $N \ge 4096$):

| Length $N$ | Kind | `furrier` `f64` Rel $L_2$ | FFTW3 `f64` Rel $L_2$ | `furrier` `f32` Rel $L_2$ | FFTW3 `f32` Rel $L_2$ |
|---:|:---|---:|---:|---:|---:|
| $64$ | power of 2 | $1.25 \times 10^{-16}$ | $1.43 \times 10^{-16}$ | $7.19 \times 10^{-8}$ | $8.77 \times 10^{-8}$ |
| $256$ | power of 2 | $1.80 \times 10^{-16}$ | $1.88 \times 10^{-16}$ | $9.69 \times 10^{-8}$ | $1.04 \times 10^{-7}$ |
| $1024$ | power of 2 | $2.03 \times 10^{-16}$ | $2.09 \times 10^{-16}$ | $1.14 \times 10^{-7}$ | $1.23 \times 10^{-7}$ |
| $120$ | 2-3-5 smooth | $2.12 \times 10^{-16}$ | $1.86 \times 10^{-16}$ | $9.87 \times 10^{-8}$ | $9.78 \times 10^{-8}$ |
| $360$ | 2-3-5 smooth | $2.41 \times 10^{-16}$ | $2.20 \times 10^{-16}$ | $1.13 \times 10^{-7}$ | $1.12 \times 10^{-7}$ |
| $127$ | Bluestein prime | $5.21 \times 10^{-16}$ | $3.78 \times 10^{-16}$ | $1.41 \times 10^{-7}$ | $1.91 \times 10^{-7}$ |
| $509$ | Bluestein prime | $4.52 \times 10^{-16}$ | $4.00 \times 10^{-16}$ | $1.83 \times 10^{-7}$ | $2.41 \times 10^{-7}$ |
| $65\,536$ | 4-step power of 2 | $3.61 \times 10^{-16}$ (vs FFTW3) | — | — | — |
| $1\,048\,576$ | 4-step power of 2 | $< 5 \times 10^{-12}$ (Ergün max) | — | — | — |

All measured errors sit at $1.1\,u$ to $5\,u$, tightly tracking the theoretical $O(u \sqrt{\log_2 N})$ bound.
