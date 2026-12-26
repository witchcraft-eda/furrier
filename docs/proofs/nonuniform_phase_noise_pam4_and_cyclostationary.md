# Non-Uniform SPICE `.tran` Phase Noise, PAM-4 SerDes (`RLM`/`VEC`/`TDECQ`), Cyclostationary `PNOISE` Sideband Folding & Hardware-Calibrated `furrier::auto`

This technical note documents the mathematical foundations, exact error bounds, and stability invariants of the Phase-5 (`FR19` & `FR21`) additions across `furrier-core`, `furrier-spectral`, `furrier-metal`, and `furrier`.

---

## 1. Non-Uniform Adaptive-Timestep Crossing Extraction (`phase_noise.rs`)

Adaptive SPICE transient integrators (e.g. trapezoidal / BDF2 local truncation error control in `ginger-spice`) generate non-uniform timestamp sequences $t_0 < t_1 < \dots < t_{N-1}$ whose step sizes $h_i = t_{i+1} - t_i$ vary continuously by $4\times$–$20\times$ between fast transitions and flat regions. Resampling onto a uniform grid before threshold detection introduces resampling phase jitter that elevates the high-offset phase-noise floor.

### 1.1 Exact 4-Point Non-Uniform Lagrange Cubic ($O(h^4)$) with Fritsch–Carlson PCHIP Fallback

For any interior crossing bracket $[t_i, t_{i+1}]$ where $u_i = y_i - v_{\text{th}}$ changes sign and local step-ratio $\max(h_{i-1}, h_i, h_{i+1}) / \min(h_{i-1}, h_i, h_{i+1}) \le 16$, `extract_crossings_nonuniform` shifts the origin to $\tau = t - t_i$ ($\tau_1 = 0$, $\tau_2 = h_i > 0$, $\tau_0 = t_{i-1} - t_i < 0$, $\tau_3 = t_{i+2} - t_i > h_i$) and forms the exact Newton divided-difference cubic:

$$p(\tau) = u_1 + \tau \Big(f[\tau_1, \tau_2] + (\tau - \tau_2)\big(f[\tau_0, \tau_1, \tau_2] + (\tau - \tau_0) f[\tau_0, \tau_1, \tau_2, \tau_3]\big)\Big).$$

By the Cauchy Lagrange remainder theorem for arbitrary distinct nodes $\tau_0 < \tau_1 < \tau_2 < \tau_3$:

$$|y(t_i + \tau) - p(\tau)| \le \frac{|(\tau - \tau_0)\tau(\tau - \tau_2)(\tau - \tau_3)|}{24} \|y^{(4)}\|_\infty = O(h_{\max}^4),$$

yielding fourth-order timing accuracy $O(h_{\max}^4 / |y'(t^*)|)$ across arbitrary smooth variable-step grids (verified to `< 0.5 dB` against analytical white + $1/f^2$ oscillator theory down to `-140 dBc/Hz` with zero uniform resampling).

At boundaries ($i = 0$ or $i + 2 \ge N$) or extreme step discontinuities ($\max h / \min h > 16$), the routine automatically falls back to **Fritsch–Carlson monotone piecewise-cubic Hermite interpolation (PCHIP)** with weighted harmonic-mean interior slopes:

$$m_k = \begin{cases} 0 & \text{if } d_{k-1} d_k \le 0, \\ \dfrac{w_1 + w_2}{w_1 / d_{k-1} + w_2 / d_k} & \text{otherwise,} \end{cases} \qquad w_1 = 2 h_k + h_{k-1}, \quad w_2 = h_k + 2 h_{k-1}.$$

Because $m_k$ is guaranteed to satisfy the Fritsch–Carlson monotonicity region on every step ratio $h_k / h_{k-1} \in (0, \infty)$, the fallback never introduces spurious overshoots or double roots. Safeguarded Newton–bisection on $\tau \in [0, h_i]$ converges to machine precision (`1e-15 * h_i`) in $\le 18$ iterations.

---

## 2. PAM-4 Multi-Level SerDes Sign-Off (`RLM`, `VEC`, `TDECQ` in `serdes.rs`)

### 2.1 IEEE 802.3bs Level Linearity (`RLM`, `ES1`, `ES2`)

Given eye-center mean symbol levels $V_0 < V_1 < V_2 < V_3$, define outer Optical Modulation Amplitude $\text{OMA}_{\text{outer}} = V_3 - V_0$ and midpoint $V_{\text{mid}} = (V_0 + V_3)/2$. The IEEE 802.3bs Clause 120D inner-level symmetry ratios and Ratio of Level Mismatch are:

$$E_{S1} = \frac{V_1 - V_{\text{mid}}}{V_0 - V_{\text{mid}}}, \qquad E_{S2} = \frac{V_2 - V_{\text{mid}}}{V_3 - V_{\text{mid}}}, \qquad \text{RLM} = \min\!\big(3 E_{S1},\; 3 E_{S2},\; 2 - 3 E_{S1},\; 2 - 3 E_{S2}\big).$$

For uniformly spaced levels $V_k = V_{\text{mid}} + (2k - 3) \Delta$, $E_{S1} = E_{S2} = 1/3$ and $\text{RLM} = 1$ identically; any inner-level compression or expansion reduces $\text{RLM} < 1$ proportionally to the worst sub-eye amplitude loss.

### 2.2 Per-Sub-Eye Vertical Eye Closure (`VEC`) and IEEE 802.3bs `TDECQ`

For each stacked sub-eye $e \in \{0, 1, 2\}$ between $(\mu_e, \sigma_e)$ and $(\mu_{e+1}, \sigma_{e+1})$ with separation $A_e = \mu_{e+1} - \mu_e$ and Gaussian quantile $Q = Q(\text{BER}_{\text{target}}) = -\Phi^{-1}(\text{BER}_{\text{target}})$:

$$\text{EH}_e = \max\big(0,\; A_e - Q (\sigma_e + \sigma_{e+1})\big), \qquad \text{VEC}_e = 20 \log_{10}\!\left(\frac{A_e}{\text{EH}_e}\right)\ [\text{dB}].$$

For `TDECQ` at target pre-FEC PAM-4 symbol error rate $P_{\text{target}}$ (IEEE 802.3bs default $4.8 \times 10^{-4}$), equiprobable 4-level signaling carries 6 adjacent threshold boundaries across 4 symbols, giving total SER with added Gaussian receiver noise $\sigma_{\text{add}} = R$:

$$\text{SER}(R) = \frac{1}{4} \sum_{e=0}^{2} \left[\frac{1}{2}\operatorname{erfc}\!\left(\frac{T_e - \mu_e}{\sqrt{2(\sigma_e^2 + R^2)}}\right) + \frac{1}{2}\operatorname{erfc}\!\left(\frac{\mu_{e+1} - T_e}{\sqrt{2(\sigma_{e+1}^2 + R^2)}}\right)\right].$$

Since $\text{SER}(R)$ is strictly increasing and continuous on $R \in [0, \infty)$ whenever $\text{SER}(0) < P_{\text{target}}$, 64-step bisection locates the unique root $R$ solving $\text{SER}(R) = P_{\text{target}}$ to relative precision $< 10^{-15}$. With ideal noiseless linear PAM-4 receiver budget $\sigma_{\text{ideal}} = \text{OMA}_{\text{outer}} / (6 Q_t)$ where $Q_t = Q(\frac{2}{3} P_{\text{target}}) \approx 3.41404$:

$$\text{TDECQ}_{\text{dB}} = 10 \log_{10}\!\left(\frac{\text{OMA}_{\text{outer}}}{6 Q_t R}\right) = 10 \log_{10}\!\left(\frac{\sigma_{\text{ideal}}}{R}\right).$$

**Exact closed-form check (linear PAM-4 + AWGN $\sigma_0 < \sigma_{\text{ideal}}$):** $R = \sqrt{\sigma_{\text{ideal}}^2 - \sigma_0^2} \implies \text{TDECQ}_{\text{dB}} = -5 \log_{10}\!\left(1 - (\sigma_0 / \sigma_{\text{ideal}})^2\right)$, vanishing identically to `0.000 dB` as $\sigma_0 \to 0$.

---

## 3. Cyclostationary Sideband-Folding Noise & Carrier AM/PM Decomposition (`pnoise.rs`)

### 3.1 Phase-Aligned Overlapped Cyclic Spectral Density & PSD Sideband Covariance

For a periodically time-varying process $x[n]$ analyzed with $K$ overlapped windowed segments $x_s[r] = x[n_s + r]$ starting at offsets $n_s = s \cdot \text{step}$ ($s = 0, \dots, K - 1$), a frequency component at bin $b$ acquires a deterministic segment shift phase $e^{+j 2\pi b n_s / N_{\text{fft}}}$. Referencing every DFT coefficient back to global origin $t = 0$:

$$v_s[b] = X_s[b] \, e^{-j \, 2\pi \frac{b \, n_s}{N_{\text{fft}}}}$$

makes the overlapped estimator of the cyclic spectral density at cycle shift $\alpha_{\text{bin}}$:

$$\hat{S}_x^{\alpha_{\text{bin}}}[k] = \frac{1}{K \cdot \text{norm}} \sum_{s=0}^{K-1} X_s[(k + \alpha_{\text{bin}}) \bmod N] \, X_s^*[k] \, e^{-j \, 2\pi \frac{\alpha_{\text{bin}} \, n_s}{N_{\text{fft}}}}$$

strictly **coherent in phase across all segment overlaps**, and guarantees that the $(2M+1) \times (2M+1)$ harmonic sideband covariance matrix:

$$\hat{C}_{p, q}(f_{\text{off}}) = \frac{1}{K \cdot \text{norm}} \sum_{s=0}^{K-1} v_s[b_p] \, v_s^*[b_q], \qquad b_p = (p \cdot \text{lo\_bin} + \text{offset\_bin}) \bmod N_{\text{fft}}$$

is **Hermitian positive semi-definite** ($\hat{C} = \hat{C}^H \succeq 0$) by outer-product construction. For any LPTV system with harmonic conversion gains $H_p(f_{\text{off}})$, the folded output noise PSD is $S_{\text{out}}(f_{\text{off}}) = \operatorname{Re}\!\left(\sum_{p, q} H_p C^{\text{in}}_{p, q} H_q^*\right) \ge 0$.

### 3.2 Exact Carrier-Frame AM / PM Sideband Separation

For a narrowband-modulated real carrier $x(t) = A_c (1 + a(t)) \cos(\omega_c t + \theta_c + \phi(t))$ ($|a|, |\phi| \ll 1$, baseband bandwidth $< f_c / 2$), rotating upper and lower sideband phasors into the carrier frame ($\tilde{u} = e^{-j\theta_c} v_{+}$, $\tilde{l} = e^{-j\theta_c} v_{-}$) gives:

$$\tilde{u} = \frac{A_c}{2}\big(A(f_{\text{off}}) + j \Phi(f_{\text{off}})\big), \qquad \tilde{l}^* = \frac{A_c}{2}\big(A(f_{\text{off}}) - j \Phi(f_{\text{off}})\big).$$

Taking sum and difference isolates pure AM ($\tilde{u} + \tilde{l}^* = A_c A$) and pure PM ($\tilde{u} - \tilde{l}^* = j A_c \Phi$) identically:

$$S_{\text{AM}} = \frac{C_{++} + C_{--} + 2\operatorname{Re}\!\left(e^{-j 2\theta_c} \mathbb{E}[v_+ v_-]\right)}{A_c^2}, \qquad S_{\text{PM}} = \frac{C_{++} + C_{--} - 2\operatorname{Re}\!\left(e^{-j 2\theta_c} \mathbb{E}[v_+ v_-]\right)}{A_c^2},$$

where $\mathbb{E}[v_+ v_-] = S_x^{+2 f_c}(f_{\text{off}} - f_c)$ is directly given by the cyclic spectral density at $\alpha = +2 f_c$ (using conjugate symmetry $v_- = v(f_c - f_{\text{off}}) = v^*(f_{\text{off}} - f_c)$ for real signals). For stationary additive noise ($\mathbb{E}[v_+ v_-] = 0$, $C_{++} = C_{--} = N_0$), the formula recovers exact AM/PM equipartition $S_{\text{AM}} = S_{\text{PM}} = 2 N_0 / A_c^2 = N_0 / P_{\text{carrier}}$.

---

## 4. Hardware-Calibrated `FftWisdom` Crossovers & 2D/3D `furrier::auto`

`FftWisdom` persists an optional `GpuCrossoverHint { gpu_backend, gpu_min_elements, parallel_min_elements }` in its zero-dependency `no_std + alloc` canonical JSON format (`schema_version = 1`, backwards-compatible when omitted). `SpectralEngine::calibrate(&mut wisdom)` empirically benchmarks `Cpu`, `Parallel`, and live `Metal`/`HIP` across dyadic element counts on the active host, stores the empirical crossover thresholds in `wisdom`, and `SpectralEngine::from_wisdom(&wisdom)` restores those thresholds instantaneously on subsequent launches across all 1D, 2D, 3D, RFFT, NUFFT, Torus, APFT, Welch, and Convolver `Auto*` plans.
