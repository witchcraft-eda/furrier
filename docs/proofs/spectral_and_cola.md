# Spectral Normalization, COLA/WOLA Reconstruction, IEEE-1241 Folding, and HB Torus Invariants

This note proves the normalization, reconstruction, aliasing, and energy-conservation identities guaranteed by `furrier-spectral` (`#![forbid(unsafe_code)]`, `no_std + alloc`).

---

## 1. Window Statistics & Double-Double Bessel $I_0$ Accuracy

Given discrete window weights $w_0, \dots, w_{L-1}$ (`WindowCoefficients`), define

$$
S_1 = \sum_{n=0}^{L-1} w_n, \qquad
S_2 = \sum_{n=0}^{L-1} w_n^2, \qquad
\mathrm{CG} = \frac{S_1}{L}, \qquad
\mathrm{ENBW}_{\mathrm{bins}} = \frac{L \, S_2}{S_1^2}.
$$

All sums use Neumaier compensated accumulation (`broomstick-sum`), eliminating summation drift on long windows.

### Kaiser Window Overflow Safety & `< 2 ULP` Bessel $I_0$

For `Window::Kaiser(beta)`, direct evaluation of $I_0(\beta \sqrt{1 - u^2}) / I_0(\beta)$ overflows IEEE-754 `f64` for $\beta > 713.986$. `furrier-spectral` instead evaluates the exponentially scaled identity

$$
\frac{I_0(\beta r)}{I_0(\beta)} = \frac{e^{-\beta r} I_0(\beta r)}{e^{-\beta} I_0(\beta)} \cdot e^{\beta(r - 1)}, \qquad r = \sqrt{1 - u^2} \in [0, 1].
$$

Because $r - 1 \le 0$, $\beta(r - 1) \le 0$ never overflows even for $\beta = 1000$. Both `bessel_i0(x)` and `bessel_i0e(x)` evaluate:
- For $|x| < 25$: the convergent Maclaurin series $\sum_{k=0}^\infty \frac{(x/2)^{2k}}{(k!)^2}$ in ~106-bit double-double arithmetic (`i0_power_series_dd`), terminating when the term is $< 10^{-22}$ of the sum (eliminating the ~4–5 ULP accumulation drift observed in plain `f64` near $x = 24.99$).
- For $|x| \ge 25$: the Hankel asymptotic expansion $\frac{1}{\sqrt{2\pi |x|}} \sum_{k=0}^{K} \frac{((2k-1)!!)^2}{k! \, (8|x|)^k}$ in double-double arithmetic (`i0e_asymptotic_dd`), where the smallest term at $|x| = 25$ occurs near $k = 25$ with magnitude $\approx 4 \times 10^{-23} \ll u_{\mathrm{f64}}$.

Unit test `bessel_i0_and_i0e_within_two_ulp_across_zero_to_700` verifies $\le 2\text{ ULP}$ agreement against 60-digit exact IEEE-754 references across $[0, 712]$.

---

## 2. Parseval Conservation & Welch / Cross-Spectral Scaling

Let $x_n$ ($n = 0, \dots, N_{\mathrm{fft}} - 1$) be a (possibly zero-padded) segment windowed by $w_n$ (length $L \le N_{\mathrm{fft}}$) with DFT $X_k = \sum_{n=0}^{L-1} w_n x_n e^{-2\pi i k n / N_{\mathrm{fft}}}$ and sample rate $f_s$ ($\Delta f = f_s / N_{\mathrm{fft}}$).

### 2.1 Density vs. Power Normalization

- **`SpectrumScaling::Density` ($\mathrm{unit}^2 / \mathrm{Hz}$):**
  $$
  P_k^{\mathrm{two}} = \frac{|X_k|^2}{f_s \, S_2}.
  $$
  By discrete Parseval's theorem, $\sum_{k=0}^{N_{\mathrm{fft}}-1} |X_k|^2 = N_{\mathrm{fft}} \sum_{n=0}^{L-1} w_n^2 |x_n|^2$. Multiplying by $\Delta f = f_s / N_{\mathrm{fft}}$ yields the exact integral over all frequencies:
  $$
  \sum_{k=0}^{N_{\mathrm{fft}}-1} P_k^{\mathrm{two}} \, \Delta f
  = \frac{1}{S_2} \sum_{n=0}^{L-1} w_n^2 |x_n|^2.
  $$
  For a rectangular window ($w_n \equiv 1$, $S_2 = L$), this equals $\frac{1}{L}\sum_{n=0}^{L-1} |x_n|^2$ **identically**, and for stationary noise with variance $\sigma^2$, $\mathbb{E}[\sum P_k^{\mathrm{two}} \Delta f] = \sigma^2$ for **any** window $w$.

- **`SpectrumScaling::Power` ($\mathrm{unit}^2$):**
  $$
  S_k^{\mathrm{two}} = \frac{|X_k|^2}{S_1^2}.
  $$
  For a coherent real sinusoid $x_n = A \cos(2\pi k_0 n / N_{\mathrm{fft}} + \phi)$ ($0 < k_0 < N_{\mathrm{fft}}/2$), $|X_{k_0}| = \frac{A}{2} S_1$, so the one-sided doubled bin gives $S_{k_0}^{\mathrm{one}} = 2 \cdot \frac{(A S_1 / 2)^2}{S_1^2} = \frac{A^2}{2}$ (exact RMS squared power), independent of window shape!

- **One-Sided Fold (`SpectrumSides::OneSided`):** For real signals, $X_{N_{\mathrm{fft}} - k} = X_k^*$. Doubling strictly interior bins ($1 \le k \le \lfloor (N_{\mathrm{fft}} - 1)/2 \rfloor$) while leaving DC ($k = 0$) and Nyquist ($k = N_{\mathrm{fft}} / 2$ when $N_{\mathrm{fft}}$ is even) un-doubled preserves Parseval sums identically:
  $$
  \sum_{k=0}^{\lfloor N_{\mathrm{fft}}/2 \rfloor} P_k^{\mathrm{one}} = \sum_{k=0}^{N_{\mathrm{fft}}-1} P_k^{\mathrm{two}}.
  $$

### 2.2 Cross-Spectral Density, Coherence, and Transfer Function

Over $K$ overlapping segments with windowed spectra $X_k^{(s)}, Y_k^{(s)}$:

$$
P_{xy}[k] = \frac{c_k}{K \, \mathcal{N}} \sum_{s=0}^{K-1} \left(X_k^{(s)}\right)^* Y_k^{(s)}, \qquad
\gamma_{xy}^2[k] = \frac{|P_{xy}[k]|^2}{P_{xx}[k] \, P_{yy}[k]}, \qquad
H_1[k] = \frac{P_{xy}[k]}{P_{xx}[k]}.
$$

By the Cauchy–Schwarz inequality on $\mathbb{C}^K$, $|P_{xy}[k]|^2 \le P_{xx}[k] \, P_{yy}[k]$, so $0 \le \gamma_{xy}^2[k] \le 1$ identically (with equality $\gamma_{xy}^2 = 1$ for noiseless linear time-invariant systems $Y = H X$).

---

## 3. STFT / ISTFT Perfect Reconstruction (COLA & WOLA/NOLA)

Let $w_0, \dots, w_{L-1}$ be a periodic analysis/synthesis window, $H \in [1, L]$ the hop length, and $x[n]$ a signal of length $N$. When `center = true`, `StftPlan` pads $P = \lfloor L / 2 \rfloor$ zeros on both sides to form $\tilde{x}$ of length $N + 2P$, and frames $m = 0, \dots, M - 1$ cover every index of $x$ via:

$$
X_m[k] = \sum_{r=0}^{L-1} w[r] \, \tilde{x}[m H + r] \, e^{-2\pi i k r / N_{\mathrm{fft}}}, \qquad N_{\mathrm{fft}} \ge L.
$$

`StftPlan::istft` applies Griffin–Lim / Weighted Overlap-Add (WOLA) synthesis:

$$
y_m[r] = \mathrm{IRFFT}_{N_{\mathrm{fft}}}(X_m)[r] = w[r] \, \tilde{x}[m H + r] \quad (0 \le r < L),
$$

$$
\hat{\tilde{x}}[t] = \frac{\sum_{m} w[t - m H] \, y_m[t - m H]}{\sum_{m} w[t - m H]^2}
= \frac{\sum_{m} w[t - m H]^2 \, \tilde{x}[t]}{\sum_{m} w[t - m H]^2}
= \tilde{x}[t].
$$

**Theorem (NOLA Perfect Reconstruction).**
Whenever the Non-zero Overlap-Add (`NOLA`) condition holds over one hop period:

$$
\min_{0 \le r < H} \sum_{j : r + j H < L} w[r + j H]^2 > 0
$$

(checked by `StftPlan::check_nola()`), and $M$ spans `[0, N + 2P)` (guaranteed by `frame_count` when `center = true`), $\hat{x}[n] = \hat{\tilde{x}}[n + P] = x[n]$ holds **identically** for every $0 \le n < N$ up to FFT rounding ($< 10^{-13}$ in `f64`).

Note that strict `COLA` ($\sum_j w[r + j H] = \text{const}$, checked by `check_cola()`) guarantees exact unweighted overlap-add, while WOLA/`NOLA` is strictly more general (even windows with non-constant linear sum reconstruct with machine-precision accuracy!).

---

## 4. IEEE-1241 Harmonic Folding & SSB Phase-Noise Jitter

### 4.1 Exact Nyquist Alias Folding (`fold_nyquist_bin`)

For a real length-$N$ record sampled at $f_s$, the $h$-th harmonic of fractional fundamental bin $k_1$ lies at continuous bin $u = h k_1$. Reducing modulo $N$ gives $r = u \bmod N \in [0, N)$, and Hermitian symmetry ($X_{N - k} = X_k^*$) folds frequencies above Nyquist ($N/2$) back into $[0, N/2]$ via the triangle-wave map:

$$
k_{\mathrm{fold}}(u, N) = \mathrm{round}\!\left(\min(r, N - r)\right), \qquad r = u - N \lfloor u / N \rfloor.
$$

In `analyze_tone_spectrum`, any harmonic whose folded bin collides with DC or the fundamental guard band is flagged in `harmonic_collided` and excluded from double-counting. From integrated fundamental power $P_1$, harmonic power $P_H$, noise power $P_N$, and worst spur $P_{\mathrm{spur}}$:

$$
\mathrm{SNR} = 10 \log_{10}\!\left(\frac{P_1}{P_N}\right), \quad
\mathrm{THD} = 10 \log_{10}\!\left(\frac{P_H}{P_1}\right), \quad
\mathrm{SINAD} = 10 \log_{10}\!\left(\frac{P_1}{P_H + P_N}\right),
$$

$$
\mathrm{ENOB} = \frac{\mathrm{SINAD} - 1.7609126}{6.0205999}, \qquad
\mathrm{SFDR} = 10 \log_{10}\!\left(\frac{P_1}{P_{\mathrm{spur}}}\right).
$$

### 4.2 Piecewise Power-Law SSB Phase-Noise Jitter Integral

Given single-sideband phase noise $L(f_i)$ in $\mathrm{dBc/Hz}$ at positive offsets $0 < f_1 < \cdots < f_K$, converting $S_i = 10^{L(f_i)/10}$ and modeling each interval $[f_i, f_{i+1}]$ as a log-log power law $S(f) = S_i (f / f_i)^{\alpha_i}$ with $\alpha_i = \frac{\ln(S_{i+1}/S_i)}{\ln(f_{i+1}/f_i)}$ yields the exact closed-form integral:

$$
\int_{f_i}^{f_{i+1}} S(f)\,df = \begin{cases}
S_i f_i \ln(f_{i+1}/f_i), & |\alpha_i + 1| < 10^{-4}, \\
\dfrac{S_{i+1} f_{i+1} - S_i f_i}{\alpha_i + 1}, & \text{otherwise.}
\end{cases}
$$

Summing across intervals with Neumaier compensation yields RMS phase jitter $\sigma_\phi = \sqrt{2 \int S(f)\,df}$ and RMS timing jitter $\sigma_t = \sigma_\phi / (2\pi f_{\mathrm{carrier}})$.

---

## 5. Multi-Tone Harmonic Balance Torus Invariants (`RealTorusPlan` / `RealTorusPlanNd`)

A real quasi-periodic waveform with $D$ incommensurate fundamental tones has Fourier expansion

$$
x(\boldsymbol{\theta}) = c_{\mathbf{0}} + 2 \operatorname{Re} \sum_{\mathbf{k} \in \mathcal{K}^+} c_{\mathbf{k}} \, e^{i \mathbf{k} \cdot \boldsymbol{\theta}},
\qquad \boldsymbol{\theta} \in [0, 2\pi)^D,
$$

where $\mathcal{K}^+$ is the lexicographically positive half-lattice (first non-zero component $> 0$) under either:
- **Box truncation:** $|k_m| \le H_m$ for all $m \in \{0, \dots, D-1\}$,
- **Diamond ($L_1$) truncation:** $\sum_{m=0}^{D-1} |k_m| / H_m \le 1$.

**Theorem (Aliasing-Free Sampling & Parseval Identity).**
Sampling each phase coordinate uniformly at $N_m \ge 2 H_m + 1$ points (choosing fast smooth lengths `next_fast_len(2 * H_m + 1)`) maps every distinct harmonic vector $\mathbf{k} \in \mathcal{K} = \{\mathbf{0}\} \cup \mathcal{K}^+ \cup (-\mathcal{K}^+)$ to a **unique** discrete index $\mathbf{k} \bmod \mathbf{N}$ on the $D$-dimensional FFT grid:

$$
k_m \neq k_m' \text{ with } |k_m|, |k_m'| \le H_m \implies |k_m - k_m'| \le 2 H_m < N_m \implies k_m \not\equiv k_m' \pmod{N_m}.
$$

Consequently, the inverse-then-forward map $\mathcal{F}_{\mathrm{torus}} \circ \mathcal{F}_{\mathrm{torus}}^{-1}$ is the exact identity on $\mathcal{K}^+ \cup \{\mathbf{0}\}$, and real-grid discrete Parseval holds identically:

$$
\frac{1}{\prod_{m=0}^{D-1} N_m} \sum_{\mathbf{n}} x[\mathbf{n}]^2 = |c_{\mathbf{0}}|^2 + 2 \sum_{\mathbf{k} \in \mathcal{K}^+} |c_{\mathbf{k}}|^2.
$$
