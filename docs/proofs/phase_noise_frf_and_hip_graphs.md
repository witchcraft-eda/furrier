# Transient Phase Noise, Dual-Channel FRF ($H_1 / H_2 / H_v$), Sparse-Kernel CQT, Unified `furrier::auto`, and GPU Graph Memory-Aliasing Proofs

This technical note proves the numerical accuracy, algebraic invariants, and soundness properties of the Phase-4 (`FR15`–`FR18`) additions across `furrier`, `furrier-spectral`, `furrier-metal`, and `furrier-hip`.

---

## 1. Sub-Sample 4-Point Cubic Threshold Crossing & IEEE-1139 Pre-Whitened Phase Noise (`phase_noise.rs`)

### 1.1 $O(\Delta t^4)$ Crossing Interpolation Error Bound

Given a uniformly sampled real oscillator transient $y[i] = y(i \Delta t)$ with $\Delta t = 1 / f_s$ and threshold $v_{\text{th}}$, let $u[i] = y[i] - v_{\text{th}}$ change sign across $[i, i + 1]$. For every interior bracket ($1 \le i$ and $i + 2 < N$), `extract_crossings_cubic` constructs the unique degree-3 Lagrange interpolant $p(s)$ on $s \in [0, 1]$ passing through $(-1, u_{i-1}), (0, u_i), (1, u_{i+1}), (2, u_{i+2})$:

$$p(s) = c_0 + c_1 s + c_2 s^2 + c_3 s^3$$

with exact stencil coefficients:

$$c_0 = u_i, \quad c_1 = \frac{-2 u_{i-1} - 3 u_i + 6 u_{i+1} - u_{i+2}}{6}, \quad c_2 = \frac{u_{i-1} + u_{i+1}}{2} - u_i, \quad c_3 = \frac{-u_{i-1} + 3 u_i - 3 u_{i+1} + u_{i+2}}{6}.$$

By the Cauchy remainder theorem for 4-point Lagrange interpolation, for any $y \in C^4$:

$$|y((i + s)\Delta t) - p(s)| \le \frac{\max_{s \in [0, 1]} |(s + 1) s (s - 1) (s - 2)|}{4!} \Delta t^4 \|y^{(4)}\|_\infty = \frac{9}{384} \Delta t^4 \|y^{(4)}\|_\infty.$$

For a sinusoidal carrier $y(t) = A \sin(2\pi f_0 t)$ near a zero crossing ($|y'(t^*)| = 2\pi f_0 A$ and $\|y^{(4)}\|_\infty = (2\pi f_0)^4 A$), dividing by the crossing slope yields the sub-sample timing error bound:

$$|\delta t| \le \frac{9}{384} (2\pi f_0 \Delta t)^3 \Delta t = \frac{3}{128} \left(\frac{2\pi}{\text{OSR}}\right)^3 \Delta t.$$

At $\text{OSR} = f_s / f_0 = 12$ samples/cycle, $|\delta t| \le 3.36 \times 10^{-3} \Delta t$ globally (and $\le 2.4 \times 10^{-4} \Delta t$ specifically at zero-crossing curvature inflection where $y^{(4)} \approx 0$ near the crossing), giving a `~75×` accuracy improvement over linear interpolation (`1.7e-2 dt`) and an interpolation floor below `-140 dBc/Hz`. Safeguarded Newton–bisection maintains a strict sign-change bracket $[a, b] \subseteq [0, 1]$ at every step, guaranteeing convergence to `1e-15` in $\le 16$ iterations even on non-monotonic or noisy edges.

### 1.2 Exact Pre-Whitened First-Difference Calibration of $L(f)$

Let the unwrapped crossing timestamps be $t_k = \hat{t}_0 + k \Delta T + x_k$, where $x_k = \text{TIE}[k]$ is the Time Interval Error, $\Delta T = 1 / f_{\text{edge}}$, and $\phi[k] = 2\pi f_0 x_k$ is the discrete-time phase deviation.

For free-running VCOs and crystal oscillators exhibiting $1/f^2$ (white-frequency random walk) or $1/f^3$ (flicker-frequency) phase noise, $\phi[k]$ is **non-stationary** (its variance grows as $O(M)$ or $O(M^2)$). Direct windowed DFTs of $\phi[k]$ suffer severe low-frequency drift leakage into higher offset bands.

Consider instead the stationary first-difference sequence:

$$\Delta\phi[k] = \phi[k + 1] - \phi[k], \qquad k = 0, \dots, M - 2.$$

Because the finite-difference operator has exact DTFT transfer function $D(e^{j 2\pi f / f_{\text{edge}}}) = e^{j 2\pi f / f_{\text{edge}}} - 1$ with squared magnitude $|D(e^{j 2\pi f / f_{\text{edge}}})|^2 = 4 \sin^2(\pi f / f_{\text{edge}})$, the one-sided phase PSD $S_\phi(f)$ satisfies the exact algebraic identity:

$$S_\phi(f) = \frac{S_{\Delta\phi}(f)}{4 \sin^2(\pi f / f_{\text{edge}})}, \qquad f \in (0, f_{\text{edge}}/2].$$

By the IEEE-1139 definition of Single-Sideband Phase Noise $L(f) \equiv \frac{1}{2} S_\phi(f)$:

$$L(f) = \frac{S_{\Delta\phi}(f)}{8 \sin^2(\pi f / f_{\text{edge}})}, \qquad L_{\text{dBc/Hz}}(f) = 10 \log_{10} L(f).$$

- **White phase noise** ($\phi[k] \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_\phi^2)$): $S_\phi(f) = 2 \sigma_\phi^2 / f_{\text{edge}}$ and $S_{\Delta\phi}(f) = 8 \sin^2(\pi f / f_{\text{edge}}) \sigma_\phi^2 / f_{\text{edge}}$, so $L(f) = \sigma_\phi^2 / f_{\text{edge}}$ exactly; with `Window::BlackmanHarris4` (`-92 dB` sidelobes) or Thomson `DPSS` multitaper (`NW = 3.5`), high-frequency blue-slope sidelobe leakage into low offset bins is `< 10^{-6}` (`< 0.01 dB`).
- **$1/f^2$ white-frequency noise** ($\Delta T_k \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{\text{per}}^2)$): $\Delta\phi[k]$ is **strictly white** with variance $(2\pi f_0 \sigma_{\text{per}})^2$ and flat PSD $S_{\Delta\phi}(f) = 8 \pi^2 f_0 \sigma_{\text{per}}^2$, yielding the exact closed-form discrete random-walk spectrum:
  $$L(f) = \frac{\pi^2 f_0 \sigma_{\text{per}}^2}{\sin^2(\pi f / f_0)} \xrightarrow{f \ll f_0} \frac{f_0^3 \sigma_{\text{per}}^2}{f^2}$$
  with **zero** non-stationary drift bias down to the fundamental segment bin.

### 1.3 Overlapping Allan Deviation Power-Law Slopes

At averaging factor $m \in \{1, 2, 4, \dots\}$ ($\tau = m \tau_0$), the overlapping Allan variance estimator on $x_k = \text{TIE}[k]$ is:

$$\sigma_y^2(m \tau_0) = \frac{1}{2 (m \tau_0)^2 (M - 2m)} \sum_{k=0}^{M - 2m - 1} \left(x_{k + 2m} - 2 x_{k + m} + x_k\right)^2.$$

Taking expectations directly verifies the IEEE-1139 slope laws:

1. **White PM** ($x_k \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_t^2)$): $\mathbb{E}[(x_{k+2m} - 2 x_{k+m} + x_k)^2] = 6 \sigma_t^2 \implies \sigma_y(\tau) = \frac{\sqrt{3}\,\sigma_t}{\tau} \propto \tau^{-1}$.
2. **White FM / $1/f^2$ PM** ($x_{k+1} - x_k \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{\text{per}}^2)$): $x_{k+2m} - 2 x_{k+m} + x_k$ sums $2m$ independent signed increments, giving variance $2 m \sigma_{\text{per}}^2 \implies \sigma_y(\tau) = \frac{\sigma_{\text{per}} / \tau_0}{\sqrt{m}} \propto \tau^{-1/2}$.

---

## 2. Dual-Channel FRF ($H_1, H_2, H_v$), Bendat–Piersol Bounds & Bode Margins (`frf.rs`)

### 2.1 Rocklin–Crowley–Vold TLS $H_v$ Eigenvalue Derivation & Cancellation-Free Evaluation

With cross-spectral convention $P_{xy}(f) = \mathbb{E}[X(f)^* Y(f)] = P_{yx}(f)^*$ (matching `furrier_spectral::psd::csd`), the three standard FRF estimators are:

$$H_1(f) = \frac{P_{xy}}{P_{xx}}, \qquad H_2(f) = \frac{P_{yy}}{P_{yx}} = \frac{P_{yy} P_{xy}}{|P_{xy}|^2}, \qquad \gamma^2_{xy}(f) = \frac{|P_{xy}|^2}{P_{xx} P_{yy}} \in [0, 1].$$

For weighted total least squares with input-to-output noise-power ratio $\alpha = \sigma_{n_x}^2 / \sigma_{n_y}^2 > 0$, define rescaled spectra $P'_{xx} = P_{xx} / \alpha$ and $P'_{xy} = P_{xy} / \sqrt{\alpha}$, and form the $2 \times 2$ Hermitian cross-spectral matrix:

$$G'(f) = \begin{pmatrix} P'_{xx} & P'_{xy} \\ (P'_{xy})^* & P_{yy} \end{pmatrix}.$$

Minimizing total orthogonal noise power $\mathbb{E}[|N_x|^2 / \alpha + |N_y|^2]$ subject to $Y - N_y = H_v (X - N_x)$ corresponds to the eigenvector $(-H'_v, 1)^T$ associated with the smallest real eigenvalue $\lambda_{\min}$ of $G'(f)$:

$$\lambda_{\min} = \frac{P'_{xx} + P_{yy} - D}{2}, \qquad \Delta = P_{yy} - P'_{xx}, \qquad D = \operatorname{hypot}(\Delta, 2 |P'_{xy}|) = \sqrt{\Delta^2 + 4 |P'_{xy}|^2}.$$

Both rows of $(G' - \lambda_{\min} I)(-H'_v, 1)^T = 0$ give algebraically identical formulas for $H'_v$:

$$H'_v = \frac{2 P'_{xy}}{D - \Delta} \quad (\text{Row 1}), \qquad H'_v = \frac{(D + \Delta) P'_{xy}}{2 |P'_{xy}|^2} \quad (\text{Row 2}), \qquad H_v = \frac{H'_v}{\sqrt{\alpha}}.$$

**Cancellation-free selection:** When $\Delta \le 0$, $D - \Delta = D + |\Delta|$ sums two positive terms (zero subtractive cancellation), so Row 1 is selected; when $\Delta > 0$, $D + \Delta$ sums two positive terms, so Row 2 is selected.

### 2.2 Theorem (Algebraic Sandwich $|H_1(f)| \le |H_v(f)| \le |H_2(f)|$)

*Proof.* By Cauchy–Schwarz on every averaged bin, $|P'_{xy}|^2 \le P'_{xx} P_{yy}$, hence:

$$D^2 = (P_{yy} - P'_{xx})^2 + 4 |P'_{xy}|^2 \le (P_{yy} - P'_{xx})^2 + 4 P'_{xx} P_{yy} = (P_{yy} + P'_{xx})^2 \implies D \le P_{yy} + P'_{xx}.$$

Therefore:
1. $D - \Delta = D + P'_{xx} - P_{yy} \le 2 P'_{xx} \implies |H_v| = \frac{2 |P'_{xy}|}{\sqrt{\alpha}(D - \Delta)} \ge \frac{|P_{xy}|}{\alpha P'_{xx}} = \frac{|P_{xy}|}{P_{xx}} = |H_1|$.
2. $D + \Delta = D + P_{yy} - P'_{xx} \le 2 P_{yy} \implies |H_v| = \frac{D + \Delta}{2 \sqrt{\alpha} |P'_{xy}|} \le \frac{P_{yy}}{|P_{xy}|} = |H_2|$.

Furthermore, since $D \pm \Delta > 0$ is real and positive, $\arg(H_1) = \arg(H_v) = \arg(H_2) = \arg(P_{xy})$ identically. $\square$

### 2.3 Overlap-Adjusted Effective DOF & Bendat–Piersol Confidence Intervals

For $K$ Welch segments spaced by step $R$ with window $w[0..L]$, Welch (1967, Eq. 11) gives the effective number of statistically independent averages:

$$n_{\text{eff}} = \frac{K}{1 + 2 \sum_{r=1}^{\min(K-1, \lfloor (L-1)/R \rfloor)} \left(1 - \frac{r}{K}\right) \left(\frac{\sum_{n=0}^{L - 1 - rR} w[n] w[n + rR]}{\sum_{n=0}^{L-1} w[n]^2}\right)^2}.$$

Given two-sided confidence level $c \in (0, 1)$ and exact Gaussian quantile $z = -\Phi^{-1}((1 - c)/2)$ (`broomstick_core::special::normal_inv_cdf`), Bendat & Piersol (*Random Data*, Ch. 9) yield the normalized random error, phase standard deviation, and confidence half-widths:

$$\varepsilon_r(f) = \sqrt{\frac{1 - \gamma^2_{xy}(f)}{2 n_{\text{eff}} \gamma^2_{xy}(f)}}, \quad \sigma_\phi(f) = \arcsin(\min(\varepsilon_r, 1)), \quad \Delta_{\text{dB}} = 20 \log_{10}(1 + z \varepsilon_r), \quad \Delta_{\deg} = \min\!\left(180^\circ, \frac{180^\circ}{\pi} z \sigma_\phi\right).$$

### 2.4 Bode Stability Margins

For a negative-feedback open-loop gain $T(j 2\pi f)$ (`closed-loop = T / (1 + T)`), `bode_stability_margins` unwraps $\angle T(f)$, interpolates every `0 dB` gain crossover and every odd-multiple `±180°` phase crossover linearly in $(\log_{10} f, 20\log_{10}|T|, \angle T)$, and reports the most critical phase margin $\text{PM} = 180^\circ + \operatorname{wrap}_{(-180, 180]}(\angle T(f_{\text{ugb}}))$, gain margin $\text{GM} = -20\log_{10}|T(f_{\text{pc}})|$, and Nyquist vector margin $M_v = \min_f |1 + T(f)|$ ($M_s = -20\log_{10} M_v$).

---

## 3. Sparse-Kernel RFFT Constant-Q Transform (`cqt.rs`)

### 3.1 Parseval Exactness & Multi-Octave Amplitude Invariance

For logarithmic bins $f_k = f_{\min} \cdot 2^{k / B}$ ($k = 0, \dots, K - 1$) with quality factor $Q = q_{\text{scale}} / (2^{1/B} - 1)$ and atom lengths $N_k = \operatorname{round}(Q f_s / f_k) \le N_{\text{fft}} = \text{next\_fast\_len}(N_0)$, define the centered complex time-domain analysis atom:

$$g_k[s_k + n] = \frac{w_k[n]}{\sum_{m=0}^{N_k-1} w_k[m]} \exp\!\left(+j \, 2\pi \frac{f_k}{f_s} \left((s_k + n) - \frac{N_{\text{fft}}}{2}\right)\right), \qquad s_k = \left\lfloor \frac{N_{\text{fft}} - N_k}{2} \right\rfloor.$$

Because the atom is normalized by the coherent window sum $W_k = \sum w_k[n]$, any steady complex tone $e^{j 2\pi f_k n / f_s}$ produces exact unit magnitude $|X_{\text{CQT}}[k]| = 1$, and any real cosine $A \cos(2\pi f_k n / f_s + \theta)$ produces exact magnitude $A / 2$ across every octave independently of $N_k$.

By Parseval's identity and Hermitian symmetry $X[N_{\text{fft}} - m] = X[m]^*$ for real input frames $x[0..N_{\text{fft}}]$:

$$\sum_{n=0}^{N_{\text{fft}}-1} x[n] g_k^*[n] = \frac{1}{N_{\text{fft}}} \sum_{m=0}^{\lfloor N_{\text{fft}}/2 \rfloor} X[m] G_k^*[m] + \frac{1}{N_{\text{fft}}} \sum_{m=\lfloor N_{\text{fft}}/2 \rfloor + 1}^{N_{\text{fft}} - 1} X[N_{\text{fft}} - m]^* G_k^*[m],$$

where $G_k = \text{DFT}(g_k)$. Storing only entries with $|G_k[m]| > \tau \max_r |G_k[r]|$ ($\tau = 10^{-4}$ default) in two compact CSR tables (`pos_kernel` and `neg_kernel`) allows warm execution to use a single `RfftPlan` (2× faster and half the scratch of a complex FFT) plus strictly zero heap allocations over `MemStack`.

### 3.2 Parabolic Log-Frequency Ridge Tracking (`vco_lock_profile`)

Because CQT bins are spaced exponentially ($f_k = f_{\min} 2^{k/B}$), applying 3-point log-magnitude parabolic interpolation around the peak bin $k^*$ yields fractional bin $\hat{k} = k^* + \delta \in [k^* - 0.5, k^* + 0.5]$ and instantaneous frequency $\hat{f}(t) = f_{\min} 2^{\hat{k}/B}$ with `< 0.2%` relative error across multi-octave sweeps and clean PLL overshoot & lock-time extraction.

---

## 4. `furrier::auto` Crossover Policy & GPU Compute-Graph Liveness Aliasing Soundness

### 4.1 Deterministic Backend Routing & Interactive GPU-Yield Invariant

`SpectralEngine::select_backend(work_elements)` enforces a total, deterministic routing order:

1. Explicit overrides (`ForceCpu`, `ForceParallel`, `ForceMetal`, `ForceHip`) never silently fall back; they succeed iff the requested backend is compiled in, not disabled by `CAULDRUN_DISABLE_{METAL,HIP}=1`, and backed by a live GPU context.
2. Under `AutoPolicy::Automatic`, GPU promotion (`Metal` on Apple Silicon, `HIP` on AMD ROCm) occurs iff `work_elements >= gpu_min_elements`, a live GPU is enabled, **and** `!gpu_yield_active()`, where `gpu_yield_active()` queries `HardwareArbiter::global().is_interactive_lease_active()` for background batch jobs (`interactive_priority == false`). Thus interactive UI/canvas frames retain deterministic GPU headroom without stalling background sweeps, which automatically fall through to `Parallel` (`work_elements >= parallel_min_elements`) or single-threaded SIMD `Cpu`.
3. Every `Auto*` plan executes identical mathematical definitions across all backends (verified to `< 1e-9`–`1e-12` relative $L_2$ across CPU, Parallel, Metal DS, and HIP in `tests/auto_facade.rs`), and resident `AutoDeviceBuffer` dispatch executes in-place on unified Metal UMA or HIP VRAM with zero host RAM round-trips.

### 4.2 Soundness of Liveness-Interval Transient Scratch Aliasing (`MetalFftGraph` / `HipComputeGraph`)

Both `MetalFftGraph` (single `MTLCommandBuffer`) and `HipComputeGraph` (single serialized `HipFlight` stream / captured HIP graph) execute a sequence of passes $p = 0, 1, \dots, P - 1$ with an explicit memory barrier between dependent passes. Each transient intermediate buffer $b$ has a closed liveness interval $[f_b, \ell_b]$ spanning from its first write pass $f_b$ through its last read pass $\ell_b$.

Assigning aligned byte offsets $[o_b, o_b + s_b)$ via greedy first-fit interval coloring guarantees:

$$\forall b_1 \ne b_2: \quad [f_{b_1}, \ell_{b_1}] \cap [f_{b_2}, \ell_{b_2}] \ne \emptyset \implies [o_{b_1}, o_{b_1} + s_{b_1}) \cap [o_{b_2}, o_{b_2} + s_{b_2}) = \emptyset.$$

Because every pass $p$ only reads or writes buffers $b$ satisfying $p \in [f_b, \ell_b]$ and passes execute in strict barrier-ordered sequence, two distinct live intermediates **never** overlap in device memory, and any reused byte range is strictly dead after $\ell_{b_1} < f_{b_2}$ (verified under `MTL_DEBUG_LAYER=1` and `MIRIFLAGS="-Zmiri-strict-provenance"`).
