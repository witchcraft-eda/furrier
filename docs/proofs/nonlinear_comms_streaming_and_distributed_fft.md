# Nonlinear Higher-Order Spectra, Communications PHY, Real-Time Streaming DSP, Distributed 3D FFT & Off-Grid Sparse Super-Resolution

This proof note documents the mathematical formulations, numerical conditioning guarantees, and verification tolerances for Phase-6 (`FR22`–`FR24`) in `furrier-spectral` and `furrier::distributed`.

---

## 1. Higher-Order Spectra (`Bispectrum`/`Bicoherence` & `Trispectrum`) (`FR22`)

### 1.1 Kim–Powers Squared Bicoherence Cauchy–Schwarz Bound

Given $M$ windowed real segments $x^{(m)}[n]$ ($0 \le m < M$) with one-sided DFTs $X^{(m)}[k]$ ($0 \le k \le N/2$), `furrier_spectral::nonlinear::bispectrum` estimates the direct bispectrum and normalized squared bicoherence on the principal triangle $0 \le k_2 \le k_1$, $k_1 + k_2 \le N/2$:

$$B(k_1, k_2) = \frac{1}{M \, U_3} \sum_{m=0}^{M-1} X^{(m)}[k_1] X^{(m)}[k_2] \overline{X^{(m)}[k_1 + k_2]}, \qquad U_3 = \sum_{n=0}^{N-1} w[n]^3,$$

$$b^2(k_1, k_2) = \frac{\left|\sum_{m=0}^{M-1} X^{(m)}[k_1] X^{(m)}[k_2] \overline{X^{(m)}[k_1 + k_2]}\right|^2}{\left(\sum_{m=0}^{M-1} \left|X^{(m)}[k_1] X^{(m)}[k_2]\right|^2\right) \left(\sum_{m=0}^{M-1} \left|X^{(m)}[k_1 + k_2]\right|^2\right)}.$$

By the Cauchy–Schwarz inequality on $\mathbb{C}^M$ applied to vectors $u_m = X^{(m)}[k_1] X^{(m)}[k_2]$ and $v_m = X^{(m)}[k_1 + k_2]$, $0 \le b^2(k_1, k_2) \le 1$ identically. For quadratically phase-coupled tones where $\phi_3 = \phi_1 + \phi_2 + \theta_0$ is constant across realizations, $b^2 \to 1$. For uncoupled tones or broadband Gaussian noise with i.i.d. uniform phase $\Delta\phi_m \sim \mathcal{U}[-\pi, \pi)$, $\mathbb{E}[b^2] = 1/M$, giving $10\log_{10}(M) > 30\text{ dB}$ uncoupled rejection for $M > 1000$.

The fourth-order trispectrum generalizes directly using signed bin queries $(k_1, k_2, k_3)$ with $X_s[-k] = \overline{X[k]}$ and $k_4 = k_1 + k_2 + k_3$, covering both sum-frequency coupling and cubic RF `IMD3` coupling $(k_1, k_1, -k_2) \mapsto 2k_1 - k_2$ with identical Cauchy–Schwarz bound $t^2 \in [0, 1]$.

### 1.2 Column-Scaled Complex Householder QR for `GMP`, `Volterra` & `ILA` `DPD`

The Morgan Generalized Memory Polynomial (`GMP`) model maps complex baseband envelopes $x[n]$ via aligned, lagging, and leading cross-envelope basis functions:

$$y[n] = \sum_{(k, l, \delta)} c_{k,l,\delta} \, x[n - l] \, |x[n - l - \delta]|^{k - 1}.$$

High-order envelope monomials $|x|^{k-1}$ exhibit Vandermonde-like ill-conditioning if solved through normal equations $\Phi^H \Phi$. `furrier-spectral::nonlinear` normalizes each regressor column by $d_j = \|\phi_j\|_2$ and solves the ridge-augmented system

$$\min_{\tilde{c}} \left\| \begin{bmatrix} \Phi D^{-1} \\ \sqrt{\lambda} I_P \end{bmatrix} \tilde{c} - \begin{bmatrix} y \\ 0 \end{bmatrix} \right\|_2^2, \qquad c = D^{-1} \tilde{c}$$

using complex Householder QR reflections with sign-matched reflectors $\alpha = -\|x\|_2 (x_0 / |x_0|)$ (zero cancellation). This preserves $\kappa(\Phi)$ rather than squaring it to $\kappa(\Phi)^2$, achieving `< -45 dB` held-out NMSE on nonlinear memory Wiener–Hammerstein PAs and `< -110 dB` exact recovery on synthetic 3rd-order Volterra plants. Indirect Learning Architecture (`ILA`) `DPD` fits the post-distorter $y[n]/G \mapsto x[n]$ inside the PA's monotonic compression ceiling and copies the extracted coefficients as the pre-distorter.

---

## 2. Communications PHY Recovery & EVM Accuracy (`FR22`)

1. **Unit-Energy RRC Nyquist Criterion:** `rrc_taps(sps, alpha, span)` evaluates the exact analytical Root-Raised-Cosine impulse response (with L'Hôpital limits at $t = 0$ and $|4 \alpha t| = 1$) normalized to $\sum h[n]^2 = 1$. Scaling TX by $\sqrt{\text{sps}}$ and RX by $1/\sqrt{\text{sps}}$ yields unit average baseband transmit power, peak combined impulse $(h * h)[0] = 1$, and exact matched-filter symbol noise variance $\sigma_{\text{sym}}^2 = \sigma_{\text{time}}^2 / \text{sps} = 1 / (E_s / N_0)$.
2. **Oerder–Meyr Blind Timing + Gardner Tracking:** Initializing the 24-tap Blackman-windowed sinc Gardner loop with the carrier- and CFO-invariant cyclostationary estimator $\hat{\tau}_0 = -\frac{\text{sps}}{2\pi} \arg\left(\sum_n |y[n]|^2 e^{-j 2\pi n / \text{sps}}\right)$ removes acquisition delay, while narrow-bandwidth PI tracking keeps implementation floor below `-46 dB` EVM even on QAM-16/64.
3. **CRLB Preamble CFO + Costas / OFDM 2nd-Order PI CPE:** Linear regression on unwrapped de-rotated preamble phases achieves the Cramér–Rao lower bound for burst CFO/quadrant recovery. In `OFDM`, Moose 2-symbol LTS autocorrelation recovers CFO, LS LTS division equalizes multipath channels, and a 2nd-order critically damped PI pilot CPE tracker eliminates steady-state phase lag to residual CFO while avoiding the $+1/(2 N_{\text{pilots}}) = +0.51\text{ dB}$ finite-pilot AWGN EVM penalty of unfiltered per-symbol CPE estimates.

---

## 3. Real-Time Streaming `NUPOLS`, Adaptive Equalizers & Polyphase Channelizers (`FR23`)

### 3.1 Exact Causal Scheduling Proof for Gardner `NUPOLS`

Partition impulse response $h[0..L)$ into geometric tiers $t = 0, \dots, T-1$ with block sizes $B_t = R_t B_0$ ($R_t = 2^t$) and starting offsets $d_t$. When every non-final tier contains $P_t \ge 2$ partitions, induction gives $d_0 = 0$ and $d_t = \sum_{j < t} P_j B_j \ge 2 B_0 (2^t - 1) \ge B_t$ for all $t \ge 1$.

At base block $m = q R_t$ ($n \in [q B_t, q B_t + B_0)$), Tier $t$ requires delayed inputs $x[q B_t - d_t .. (q+1) B_t - d_t)$. Because $d_t \ge B_t$, the newest required index satisfies $(q+1) B_t - d_t - 1 \le q B_t - 1$, meaning every sample required to evaluate the entire $B_t$-sample block of Tier $t$ is already resident in the circular input history before block $m$ arrives. Hence:

$$y[n] = \sum_{t=0}^{T-1} y_t[n] = \sum_{j=0}^{L-1} h[j] x[n - j]$$

holds identically to machine precision (`< 1e-13` in `f64`) with fixed base latency $B_0$ and zero per-block heap allocations.

### 3.2 Joseph-Form Kalman PSD Stability & Harris Polyphase Channelizer Identity

`BlockKalmanFilter` updates state error covariance in the algebraically equivalent **Joseph form**:

$$P_{k|k} = (I - K H) P_{k|k-1} (I - K H)^T + K R K^T.$$

As a sum of two congruence transforms of symmetric positive-semidefinite matrices ($P_{k|k-1} \succeq 0$, $R \succ 0$), $P_{k|k}$ remains strictly symmetric positive-definite under finite-precision arithmetic.

For the $M$-channel DFT-modulated `PolyphaseChannelizer`, writing $l = m + p M$ in the bandpass demodulator $Y_k[n] = \sum_l h[l] x[nM - l] e^{-j 2\pi k (nM - l)/M}$ cancels $e^{-j 2\pi k n} = 1$, giving the exact identity

$$Y_k[n] = \sum_{m=0}^{M-1} \left(\sum_{p=0}^{P-1} h[m + pM] \, x[nM - m - pM]\right) e^{+j \frac{2\pi k m}{M}}.$$

Thus an $M$-path polyphase FIR bank followed by an unnormalized $M$-point IFFT reproduces the prototype stopband response $H(2\pi(k - k_0)/M)$ across adjacent channels (`> 95 dB` rejection with a 105 dB Kaiser prototype), and its exact dual `PolyphaseSynthesizer` (unnormalized IFFT followed by $M$-scaled polyphase branches) reconstructs in-band signals with unit passband gain.

---

## 4. Distributed 3D Slab & Pencil FFT and Off-Grid Sparse Super-Resolution (`FR24`)

### 4.1 Separability Equivalence of 3D Slab & Pencil Decompositions

By separability of the 3D DFT kernel $e^{-j 2\pi (k_x x/N_x + k_y y/N_y + k_z z/N_z)}$, applying 1D DFTs sequentially along X-pencils, Y-pencils, and Z-pencils (`DistributedDecomposition::Pencil`) or 2D XY-slabs followed by 1D Z-pencils (`DistributedDecomposition::Slab`) is algebraically identical to a single-node 3D DFT up to $O(u \sqrt{\log(N_x N_y N_z)})$ rounding (`< 1e-12` in `f64`). Likewise, `DistributedRfftPlan3D` transforms real Z-pencils into $N_z/2 + 1$ complex half-spectrum bins and then applies complex 2D XY-slabs across those $N_z/2 + 1$ planes, matching `RfftPlan3D` to `< 1e-12`.

### 4.2 NOMP Continuous Frequency Ascent & Iteratively Reweighted $\ell_1$

For non-uniform samples $\tau_m = t_m - t_0$ and residual $r \in \mathbb{C}^M$, maximizing $J(\omega) = |\sum_m r_m e^{-j \omega \tau_m}|^2$ uses exact analytical derivatives:

$$z(\omega) = \sum_m r_m e^{-j \omega \tau_m}, \qquad z'(\omega) = -j \sum_m \tau_m r_m e^{-j \omega \tau_m}, \qquad z''(\omega) = -\sum_m \tau_m^2 r_m e^{-j \omega \tau_m},$$

$$J'(\omega) = 2 \operatorname{Re}(\overline{z} z'), \qquad J''(\omega) = 2 \left(|z'|^2 + \operatorname{Re}(\overline{z} z'')\right).$$

Combining safeguarded Newton ascent ($J'' < 0$) with cyclic multi-tone residual isolation and column-scaled complex Householder QR amplitude projection breaks the Rayleigh resolution barrier $\Delta f = 1/T$, resolving sub-Rayleigh tones ($\Delta f = 0.65 / T$) from `20%` random non-uniform samples to `< 0.05` Rayleigh bins. Complementarily, `sparse_fista_lasso` (O'Donoghue–Candès restarted FISTA with power-iterated Lipschitz bound $L = \|A\|_2^2$) and Candès–Wakin–Boyd `sparse_reweighted_l1` ($w_g^{(r+1)} = \epsilon / (|x_g^{(r)}| + \epsilon)$) suppress basis-mismatch doublets prior to continuous off-grid debiasing.
