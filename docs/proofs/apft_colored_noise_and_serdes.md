# Phase-3 Mathematical Proofs: Multi-Tone `APFT`, $1/f^\alpha$ Filterbanks, Causal `.sNp` Extraction, SerDes Dual-Dirac BER, `FP16` Metal SRAM & Bounded-RAM Streaming

This note documents the mathematical foundations, stability bounds, and verification invariants introduced across Phase-3 Sprints `FR11`–`FR14` of `furrier`.

---

## 1. Diamond & Hyperbolic-Cross Multi-Tone `APFT` (`furrier-spectral::apft`, `FR11`)

### 1.1 Harmonic Cardinality Compression

Consider $D$ incommensurate fundamental frequencies $f_1, \dots, f_D > 0$ with per-tone harmonic caps $K_1, \dots, K_D \ge 1$. Under conjugate-symmetric half-space canonicalization ($\sum_d k_d f_d \ge 0$), full box truncation enumerates

$$H_{\text{box}} = \frac{1 + \prod_{d=1}^D (2 K_d + 1)}{2}$$

tones. `ApftTruncation::Diamond` enforces the $\ell_1$-norm simplex bound

$$\sum_{d=1}^D \frac{|k_d|}{K_d} \le 1,$$

whose volume is $1 / D!$ of the circumscribing $D$-hypercube — yielding $3\times$–$20\times$ fewer harmonic degrees of freedom for $D \in \{3, 4, 5\}$ while preserving every single-tone harmonic $|k_d| \le K_d$. `ApftTruncation::HyperbolicCross` enforces $\prod_{d=1}^D (1 + |k_d| / K_d) \le 2$, further pruning high-order cross-modulation products while keeping all fundamental axes intact.

### 1.2 Constant-Norm Orthonormal Basis & Dual-Barrier Conditioning

Define the real orthonormal basis vector $v(t) \in \mathbb{R}^M$ ($M = 2 H - 1$) at collocation time $t$ by

$$v_0(t) = 1, \qquad v_{2m-1}(t) = \sqrt{2}\cos(2\pi f_m t), \qquad v_{2m}(t) = -\sqrt{2}\sin(2\pi f_m t) \quad (1 \le m < H).$$

For every $t \in \mathbb{R}$, the Euclidean norm is identically constant:

$$\|v(t)\|_2^2 = 1 + \sum_{m=1}^{H-1} 2\left(\cos^2(2\pi f_m t) + \sin^2(2\pi f_m t)\right) = M.$$

Consequently, any $N_s$-sample synthesis matrix $\Gamma \in \mathbb{R}^{N_s \times M}$ satisfies $\operatorname{tr}(\Gamma^T \Gamma) = N_s M$. `ApftPlan::new` selects $N_s = \text{oversample} \cdot M$ samples (default $\text{oversample} = 2$) from a stratified candidate pool covering $\ge 6 / \Delta f_{\min}$ via four deterministic stages:

1. **Kundert Pivoted Reorthogonalized MGS**: Selects an initial full-rank $M$-row basis maximizing residual projection norm.
2. **Goreinov–Oseledets `maxvol` Exchange**: Performs Sherman–Morrison row swaps on the $M \times M$ square base until every entry of $C = V_{\text{cand}} \Gamma_{\text{base}}^{-1}$ satisfies $|C_{ij}| \le 1.02$, maximizing $|\det(\Gamma_{\text{base}})|$.
3. **Dual-Barrier Oversampling (`G = Γ^T Γ`, `P = G^{-1}`)**: Appends $N_s - M$ candidates maximizing the dimensionless spectral isotropy score
   $$s(v) = \frac{\|P v\|_2^2}{(1 + v^T P v)\operatorname{tr}(P)} - \frac{\|G v\|_2^2}{(N_{\text{cur}} + M)\|G\|_F^2},$$
   simultaneously lifting $\sigma_{\min}(\Gamma)$ (exact A-optimal Sherman–Morrison reduction of $\operatorname{tr}(G^{-1}) = \sum_i \sigma_i^{-2}$) and suppressing $\sigma_{\max}(\Gamma)$ (exact $\operatorname{tr}(G^3)$ upper barrier).
4. **Fedorov 1-Row Exchange**: Monotonically swaps the most upper-heavy / lower-redundant selected row via exact rank-1 Sherman–Morrison downdate/update.

Empirically this cuts $\kappa(\Gamma) = \sigma_{\max}(\Gamma)/\sigma_{\min}(\Gamma)$ from the Marchenko–Pastur random baseline $(1+\sqrt{1/2})/(1-\sqrt{1/2}) \approx 5.83$ down to $\kappa(\Gamma) \in [1.3, 2.1]$ (strictly $< 2.5$ across 2-, 3-, and 4-tone RF plans).

### 1.3 ~106-Bit `DoubleDouble` Phase Reduction & Analytical Differentiation

For high RF carrier-to-beat ratios ($f_{\max} / \Delta f_{\min} \sim 10^4$–$10^{12}$, e.g. $10\text{ GHz}$ LO with $1\text{ MHz}$ beat), naive IEEE-754 `f64` evaluation of `f * t - floor(f * t)` loses up to 40 bits of phase precision. `exact_phase_cos_sin` evaluates `DoubleDouble::from(f) * DoubleDouble::from(t)` (~106-bit significand) before subtracting the integer cycle count, retaining full 53-bit phase accuracy and $< 10^{-13}$ relative $L_2$ round-trip accuracy (`-120 dBc` intermodulation recovery to $< 10^{-14}$ absolute error).

Because $x(t) = c_0 + \sum_{m=1}^{H-1} 2\operatorname{Re}(c_m e^{j\omega_m t})$, the exact $n$-th time derivative acts diagonally in frequency space as $c_m^{(n)} = (j\omega_m)^n c_m$ ($c_0^{(n)} = 0$ for $n \ge 1$) with zero finite-difference truncation error.

---

## 2. Exact $1 / f^\alpha$ Colored Noise Filterbanks (`furrier-spectral::colored_noise`, `FR12`)

### 2.1 Interleaved Pole-Zero Ripple & Precision Bounds

To synthesize $|H(j\omega)|^2 \propto \omega^{-\alpha}$ ($\alpha \in (0, 2)$) across $[f_{\min}, f_{\max}]$, consider $K$ log-spaced real analog sections in the bilinear-prewarped coordinate $c = \tan(\pi f / f_s)$:

$$H(s) = G \prod_{k=0}^{K-1} \frac{s + c_{z,k}}{s + c_{p,k}}, \qquad c_{p,k} = c_0 r^k, \qquad c_{z,k} = c_{p,k} r^{\alpha/2}.$$

Over each multiplicative period $r = 10^{1/m}$ ($m$ poles per decade), the log-magnitude drops by $\frac{\alpha}{2}\ln r$, yielding exact average PSD slope $-10\alpha\text{ dB/decade}$. The periodic log-magnitude ripple of an infinite alternating pole-zero array is bounded by its first Fourier harmonic:

$$\Delta_{\text{PSD, max}}(\text{dB}) \le \frac{40}{\ln 10} \cdot \frac{\sin(\pi \alpha / 2)}{\sinh(\pi^2 / \ln r)}.$$

For $m = 3$ poles/decade ($r = 10^{1/3}$, $\ln r \approx 0.7675$), $\sinh(\pi^2 / \ln r) \approx 1.9 \times 10^5$, guaranteeing $< 0.02\text{ dB}$ interior ripple.

Keeping each bilinear stage as an independent first-order SOS section (`b2 = a2 = 0`),

$$H_k(z) = \frac{(1 + c_z) + (c_z - 1) z^{-1}}{(1 + c_p) + (c_p - 1) z^{-1}},$$

avoids the quadratic $(1 - \varepsilon_1)(1 - \varepsilon_2) = 1 - \varepsilon_1 - \varepsilon_2 + \varepsilon_1\varepsilon_2$ coefficient underflow that occurs when pairing two ultra-low-frequency poles ($\varepsilon \sim 10^{-9}$) into a biquad. Thus `f64` retains $> 7$ significant digits even across 10 frequency decades below Nyquist.

### 2.2 Bilinear Warp Cancellation & $\alpha \to 2$ Collapse

Near $f_{\max}$, bilinear frequency warping yields $c(f) / (\pi f / f_s) = W(f) = \frac{\tan(\pi f / f_s)}{\pi f / f_s} \approx 1 + \frac{1}{3}(\pi f / f_s)^2$, which attenuates $|H(f)|^2$ by $W(f)^{-\alpha}$ (e.g. $0.29\text{ dB}$ at $f_{\max} = 0.1 f_s, \alpha = 2$). Appending a compensating upper real zero at $c_{\text{comp}} = c_{\max} / \sqrt{W(f_{\max})^\alpha - 1}$ multiplies $|H(f)|^2$ by $1 + (c / c_{\text{comp}})^2 \approx W(f)^\alpha$, restoring $< 0.05\text{ dB}$ ripple up to $f_{\max} \le 0.35 f_s$. In the exact limit $\alpha \to 2$, consecutive zeros cancel poles ($c_{z,k} = c_{p,k+1}$), collapsing the entire cascade analytically into a single warp-compensated leaky integrator `(s + z_c)/(s + p_c)`.

---

## 3. Kramers–Kronig Causal & Passive `.sNp` Extraction (`furrier-spectral::snp_causal`, `FR12`)

Let $\mathcal{C} = \{ h \in \mathbb{R}^{N_{\text{fft}}} : h[n] = 0 \text{ for } n \notin [0, N_{\text{imp}}) \}$ be the closed convex subspace of strictly causal finite-support impulses (for which $\operatorname{Re} H(e^{j\omega})$ and $\operatorname{Im} H(e^{j\omega})$ identically satisfy the discrete Kramers–Kronig / Hilbert dispersion relations), and let $\mathcal{P} = \{ h : |(\mathcal{F} h)[k]| \le 1 \; \forall k \}$ be the closed convex frequency-domain passivity ball.

1. Polar interpolation of $(|S(f)|, \arg_{\text{unwrapped}} S(f))$ onto a $4\times$ oversampled Hermitian grid preserves linear transmission-line phase without rectangular chord sag.
2. Von Neumann alternating projections $h^{(t+1)} = \Pi_{\mathcal{C}}(\Pi_{\mathcal{P}}(h^{(t)}))$ converge monotonically toward $\mathcal{C} \cap \mathcal{P} \neq \emptyset$ ($0 \in \mathcal{C} \cap \mathcal{P}$), followed by a final uniform passive scalar clamp if finite-iteration causal truncation causes $> 10^{-9}$ overshoot.
3. The resulting impulse satisfies **exact zero pre-cursor energy** ($E_{t < 0} = 0$) and **strict passivity** ($\max_f |H(f)| \le 1$), guaranteeing BIBO and passivity stability inside `PartitionedConvolver` (`UPOLS`).

---

## 4. SerDes Dual-Dirac Cumulant & Q-Scale Tail Extrapolation (`furrier-spectral::serdes`, `FR12`)

Under the IEEE 802.3 / MJSQ Dual-Dirac jitter model, the Time Interval Error (TIE) PDF is the convolution of two deterministic impulses separated by $\text{DJ}_{\delta\delta} = \mu_R - \mu_L = 2\delta$ with Gaussian random jitter $\mathcal{N}(0, \sigma^2)$:

$$f_{\text{DD}}(e) = \frac{1}{2}\phi_\sigma(e - \mu_L) + \frac{1}{2}\phi_\sigma(e - \mu_R).$$

Its central variance and 4th cumulant satisfy the exact closed-form identities:

$$\kappa_2 = \sigma^2 + \delta^2, \qquad \kappa_4 = \mathbb{E}[(e - \bar\mu)^4] - 3\kappa_2^2 = -2\delta^4 \le 0.$$

Thus $\delta_0 = (\max(0, -\kappa_4 / 2))^{1/4}$ and $\sigma_0 = \sqrt{\max(0, \kappa_2 - \delta_0^2)}$ provide an exact moment-matched initial seed for tail-weighted Q-scale CDF optimization against $\Phi^{-1}(F_{\text{DD}}(e; \mu_L, \mu_R, \sigma))$.

The one-sided Gaussian Q-factor solving $\frac{1}{2}\operatorname{erfc}(Q / \sqrt{2}) = \text{BER}$ is evaluated via Lentz continued-fraction `erfc_exact` (`< 1e-14` relative error into the deep tail $x \le 27$) and log-BER Newton refinement:

$$Q(10^{-12}) = \sqrt{2}\operatorname{erfc}^{-1}(2 \times 10^{-12}) \approx 7.03448377, \qquad \text{TJ}(\text{BER}) = \text{DJ}_{\delta\delta} + 2 Q(\text{BER}) \cdot \text{RJ}.$$

For periodic jitter (`PJ`), rising/falling DCD means are subtracted before computing `SpectrumScaling::Density` Welch PSD of the TIE sequence so Parseval integration $\sum_{k \in \text{peak}} (S[k] - S_{\text{floor}})\Delta f = A^2 / 2$ yields exact peak-to-peak amplitude $2\sqrt{2 P}$ independent of window ENBW and fractional bin offset.

---

## 5. Apple Silicon `FP16` 32 KiB SRAM Swizzle & Mixed-Precision Error (`furrier-metal::fp16`, `FR13`)

Each IEEE-754 binary16 complex pair (`half2`) occupies $4\text{ bytes} = 1$ Apple Silicon threadgroup SRAM bank (32 banks total). Defining

$$\pi_{16}(i) = i \oplus \left((i \gg 5) \mathbin{\&} \text{0x1F}\right) \oplus \left((i \gg 10) \mathbin{\&} \text{0x1F}\right)$$

preserves bits $\ge 5$ unchanged while XORing bits $0\text{–}4$ with higher bit slices. Therefore:

1. **Involutory Bijection**: $\pi_{16}(\pi_{16}(i)) = i$ on $[0, 2^k)$ for every $1 \le k \le 13$, fitting $N = 8192$ complex `half2` samples ($8192 \times 4 = 32{,}768\text{ bytes} = 32\text{ KiB}$) inside one single-pass threadgroup dispatch (and $N = 16{,}384$ real samples in fused `MetalRfftPlanF16`, where `half_n = 8192`).
2. **Conflict Freedom**: Radix-4/8 butterfly strides $2^s$ ($s \ge 5$) differ in bits $5\text{–}12$, mapping the $4$ or $8$ simultaneous threadgroup accesses onto distinct banks $\pmod{32}$.
3. **Mixed-Precision Accuracy**: Performing butterfly arithmetic in FP32 (`float2`) registers with FP32 twiddles and storing `half2` (`u_{16} = 2^{-11} \approx 4.88 \times 10^{-4}`) only between stages bounds total $N = 8192$ (5-stage) relative $L_2$ error by $\le \sqrt{5} \cdot u_{16} \approx 1.1 \times 10^{-3}$ (empirically verified $< 3 \times 10^{-3}$ across all sizes $2 \le N \le 8192$).

---

## 6. Bounded-RAM Out-of-Core Streaming & Zero-`alloc` Fixed FFT (`FR14`)

- **Out-of-Core Equivalence**: Because `OutOfCoreSpectralReader` feeds fixed `chunk_len` buffers into `StreamingWelch` (using compensated `Neumaier` accumulators), `StreamingStft`, and `PartitionedConvolver`, every segment window and FFT receives bit-identical input samples to monolithic execution (with `< 1e-13` `f64` difference solely from summation order in parallel macro-chunks). Working-set memory is strictly $O(\text{chunk\_len} + N_{\text{fft}})$ (`< 2 MiB` for `chunk_len = 65536`), remaining $< 16\text{ MiB}$ peak RSS even across $100\text{M}+$-sample traces.
- **Zero-`alloc` Embedded Fixed FFT**: `fft_fixed_inplace` and `rfft_fixed` execute exclusively on caller-owned stack arrays (using at most `[Complex<F>; 512]` stack scratch for RFFT), invoking exact zero-scratch codelets for $N \le 128$ and exact `Elementary::sin_cos` DIT stages for $N \in \{256, 512, 1024\}$, maintaining $< 10^{-14}$ (`f64`) and $< 10^{-6}$ (`f32`) relative $L_2$ error with strictly `0` heap allocations verified via a custom `GlobalAlloc`.
