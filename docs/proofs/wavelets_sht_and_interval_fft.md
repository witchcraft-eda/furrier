# Wavelets, Filterbanks, GPU NUFFT, Spherical/Hankel Transforms, and Certified Interval / Double-Double FFTs

This note documents the mathematical foundations, stability invariants, and error bounds for the Phase-2 transform families in `furrier`:

1. **Plan Wisdom & Generated Straight-Line Prime/PFA Codelets** (`furrier-core`)
2. **Orthogonal/Lifting Wavelets, MODWT, CWT, Synchrosqueezing, Digital Filters & Subspace Estimators** (`furrier-spectral`)
3. **Deterministic Bin-Sorted GPU NUFFT & `MetalFlight` Streaming** (`furrier-metal`)
4. **Fast Spherical Harmonic Transform (`SHT`) & Fast Hankel Transform (`FHT` / Ogata)** (`furrier-spectral`)
5. **Certified Outward-Rounded Interval FFT & ~106-Bit `DoubleDouble` FFT** (`furrier-core`)

---

## 1. Offline-Generated Prime & Good–Thomas PFA Codelets (`FR07`)

For coprime factorizations $N = N_1 N_2$ with $\gcd(N_1, N_2) = 1$, Good–Thomas Prime-Factor Algorithm (PFA) re-indexes the 1D DFT via the Chinese Remainder Theorem:

$$n \equiv (N_2 n_1 + N_1 n_2) \bmod N, \qquad k \equiv (N_2 \bar N_2 k_1 + N_1 \bar N_1 k_2) \bmod N$$

where $N_2 \bar N_2 \equiv 1 \pmod{N_1}$ and $N_1 \bar N_1 \equiv 1 \pmod{N_2}$. Substituting into the DFT kernel gives exact separability with **zero inter-stage twiddle multiplications**:

$$X[k] = \sum_{n_1=0}^{N_1-1} \left( \sum_{n_2=0}^{N_2-1} x[n_1, n_2]\, \omega_{N_2}^{k_2 n_2} \right) \omega_{N_1}^{k_1 n_1}$$

Offline code generation (`tools/codelet-gen/`) emits unrolled straight-line AoS and Split-Complex SoA codelets for primes $\{11, 13, 17, 19, 23\}$ (via Rader's primitive-root cyclic convolution) and composites $\{6, 9, 10, 12, 14, 15, 18, 20, 24, 30, 36, 48, 60\}$ with `StackReq::EMPTY`. Because every stage is orthogonal up to factor $\sqrt{N}$ and all constants are rounded to nearest from 64-bit exact $\cos/\sin(\pi p / q)$, the relative $L_2$ error satisfies $\| \hat X - X \|_2 / \|X\|_2 \le c \cdot u \sqrt{\log N} < 10^{-14}$ (`f64`) and $< 10^{-6}$ (`f32`).

---

## 2. Wavelets, Filters & Subspace Spectral Estimation (`FR08`)

### 2.1 Orthogonal QMF & Biorthogonal Lifting Perfect Reconstruction

For orthonormal scaling filter $h = (h_0, \dots, h_{L-1})$ (`Haar`, `Daubechies(1..=20)`, `Symlet(2..=10)`, `Coiflet(1..=5)`), the quadrature mirror filter satisfies:

$$g_k = (-1)^k h_{L - 1 - k}, \qquad \sum_{n} h_n h_{n - 2m} = \delta_{m,0}, \qquad \sum_{n} h_n = \sqrt{2}$$

With filter coefficients refined via 90-digit Gauss–Newton iteration on the exact Daubechies moment and double-shift orthogonality equations, the discrete orthogonality defect is $\max_m \left|\sum_n h_n h_{n-2m} - \delta_{m,0}\right| < 10^{-15}$, guaranteeing exact synthesis reconstruction $\| \text{IDWT}(\text{DWT}(x)) - x \|_2 / \|x\|_2 < 10^{-13}$ across `Periodic`, `Symmetric`, and `Zero` boundary extensions.

For biorthogonal Cohen–Daubechies–Feauveau `cdf9/7` (`BiorCdf97`), the Sweldens 4-step lifting factorization decomposes the polyphase matrix into unit-determinant elementary shear steps $(\alpha, \beta, \gamma, \delta)$ plus primal/dual gain $(K, 1/K)$:

$$P(z) = \begin{pmatrix} K & 0 \\ 0 & 1/K \end{pmatrix} \begin{pmatrix} 1 & \delta(1 + z^{-1}) \\ 0 & 1 \end{pmatrix} \begin{pmatrix} 1 & 0 \\ \gamma(1 + z) & 1 \end{pmatrix} \begin{pmatrix} 1 & \beta(1 + z^{-1}) \\ 0 & 1 \end{pmatrix} \begin{pmatrix} 1 & 0 \\ \alpha(1 + z) & 1 \end{pmatrix}$$

Inversion reverses the four lifting steps with negated signs and swaps $(K, 1/K)$, yielding exact algebraic cancellation up to IEEE-754 rounding ($< 10^{-14}$).

### 2.2 Undecimated MODWT Energy Conservation

Defining rescaled MODWT filters $\tilde h_\ell = h_\ell / \sqrt{2}$ and $\tilde g_\ell = g_\ell / \sqrt{2}$ dilated by $2^{j-1}$ at level $j$:

$$|\tilde H(\omega)|^2 + |\tilde G(\omega)|^2 = \frac{1}{2}\left(|H(\omega)|^2 + |G(\omega)|^2\right) = 1 \quad \forall \omega \in [0, 2\pi)$$

By Parseval's theorem, energy is conserved exactly across all decomposition levels $J$:

$$\|x\|_2^2 = \|V_J\|_2^2 + \sum_{j=1}^J \|W_j\|_2^2$$

### 2.3 IIR Bilinear SOS Stability, Remez Alternation & Subspace Resolution

- **Bilinear IIR (`SosFilter`)**: Every analog prototype pole $s_k$ (`Butterworth`, `Chebyshev1`, `Chebyshev2`, Jacobi elliptic `Elliptic`, Aberth–Ehrlich `Bessel`) lies in the open left half-plane $\text{Re}(s_k) < 0$. The bilinear map $z_k = (2 f_s + s_k) / (2 f_s - s_k)$ is a Möbius bijection mapping $\{\text{Re}(s) < 0\}$ onto $\{|z| < 1\}$, so every digital biquad section is strictly BIBO-stable. Zero-phase `filtfilt` computes exact step-response initial state $z_i = (I - A)^{-1} B$ per section to suppress edge transients.
- **Parks–McClellan (`remez_fir`)**: Solves the weighted Chebyshev approximation problem on $\mathcal{B} \subset [0, 0.5]$ via barycentric Lagrange interpolation on the $r + 2$ extremal frequencies until the equiripple alternation residual satisfies $\max |E(\omega_k)| - |\delta| < 10^{-12}$.
- **Burg / MUSIC / ESPRIT**: Burg's recursion computes reflection coefficients $k_m = -2 \langle f_{m-1}, b_{m-1} \rangle / (\|f_{m-1}\|_2^2 + \|b_{m-1}\|_2^2)$, which satisfies $|k_m| < 1$ by Cauchy–Schwarz, guaranteeing all AR poles lie strictly inside the unit circle (minimum phase). Forward-backward smoothed Hermitian covariance $R_{\text{fb}} = \frac{1}{2}(R + J R^* J)$ decouples coherent sinusoids, allowing MUSIC and rotational-invariance ESPRIT to resolve tones separated by $< 0.35 / T$ (below the Rayleigh Fourier bin width).

---

## 3. Race-Free Bin-Sorted GPU NUFFT (`FR09`)

Apple Silicon GPUs lack native 64-bit or `ds_float2` floating-point atomics. `MetalNufftPlan{1,2,3}D` eliminates all scatter write hazards by inverting Type-1 spreading into a **bin-sorted voxel-centric gather**:

1. Along each fine-grid axis of length $n_f \ge 2 w$, choose bin width $B = \max(\lceil w / 2 \rceil, B_{\text{base}})$ and bin count $n_b = \max(\lfloor n_f / B \rfloor, 1)$. Assign cell $c \in [0, n_f)$ to $\text{bin}(c) = \min(\lfloor c / B \rfloor, n_b - 1)$.
2. **Lemma (Neighbor Completeness & Uniqueness).** Every bin — including the terminal bin $n_b - 1$, whose width is $n_f - (n_b - 1) B \ge B \ge \lceil w / 2 \rceil$ — has width at least the ES kernel half-support $\lceil w / 2 \rceil$. Therefore, for any fine-grid voxel $m \in [0, n_f)$, every non-uniform point $u \in [0, n_f)$ with periodic distance $|m - u|_{\text{per}} < w / 2$ resides in one of at most $\min(n_b, 3)$ distinct periodic bins $\{b_m - 1, b_m, b_m + 1\} \bmod n_b$.
3. Each GPU thread owns one fine-grid voxel $m$, gathers strictly over those $\le 3^D$ neighbor bins in private registers (`float2` FP32 or `float4` ~48-bit DS via `cauldrun-metal`'s `ds_sqrt`/`ds_exp`), and writes `fine_grid[m]` once.
4. **Discrete Adjointness.** Both Type-1 spread (`nufft_spread_*`) and Type-2 interpolation (`nufft_interp_*`) evaluate the identical strict support condition $1 - (2 d / w)^2 > 0$ using identical `ds_sqrt`/`ds_exp` arithmetic, guaranteeing $\langle \text{Type1}(c, \text{Fwd}), f \rangle = \langle c, \text{Type2}(f, \text{Inv}) \rangle$ to $< 10^{-11}$ in ~48-bit double-single.

---

## 4. Fast Spherical Harmonic (`SHT`) & Fast Hankel (`FHT`) Transforms (`FR10`)

### 4.1 SHT Exactness & Quadrature Degrees

For real fields bandlimited to degree $L$, the expansion $f(\theta, \phi) = \sum_{\ell=0}^L \sum_{m=-\ell}^\ell a_{\ell m} Y_\ell^m(\theta, \phi)$ separates into azimuthal Fourier rings $F_m(\theta_j) = \sum_{\ell=m}^L a_{\ell m} \bar P_\ell^m(\cos \theta_j)$ evaluated via `RfftPlan` of length $N_\phi \ge 2 L + 1$.

Because $\bar P_\ell^m(x) \bar P_{\ell'}^m(x)$ is a polynomial in $x = \cos\theta$ of degree $\ell + \ell' \le 2 L$ (factoring $(1 - x^2)^m$ from both factors gives a polynomial of degree $2 m + (\ell - m) + (\ell' - m) = \ell + \ell'$):

- **Gauss–Legendre (`ShtGrid::GaussLegendre`)** with $N_\theta = L + 1$ nodes has polynomial exactness degree $2 N_\theta - 1 = 2 L + 1 \ge 2 L$.
- **Clenshaw–Curtis (`ShtGrid::Equiangular`)** with $M = \max(2 L, 2)$ even ($N_\theta = M + 1$ rings at $\theta_j = \pi j / M$) has exact positive weights:
  $$w_j = \frac{c_j}{M}\left(1 - \sum_{k=1}^{M/2} \frac{b_k}{4 k^2 - 1} \cos\!\left(\frac{2\pi j k}{M}\right)\right)$$
  and polynomial exactness degree $M + 1 = 2 L + 1 \ge 2 L$.

Hence both grids satisfy discrete orthonormality $2\pi \sum_{j=0}^{N_\theta - 1} w_j \bar P_\ell^m(x_j) \bar P_{\ell'}^m(x_j) = \delta_{\ell\ell'}$ and exact spherical Parseval $\sum_{\ell=0}^L (2\ell + 1) C_\ell = \int_{S^2} |f|^2 d\Omega$ up to floating-point rounding ($< 10^{-12}$).

To prevent IEEE-754 underflow of $\bar P_m^m(x) \propto (\sin\theta)^m$ near the poles at high degree, the diagonal seed applies Holmes–Featherstone (2002) dynamic power-of-two rescaling by $S = 2^{256}$ whenever $|\bar P_m^m| < S^{-1}$ and rescales back during the stable 3-term upward $\ell$-recurrence.

### 4.2 FFTLog Mellin Self-Inversion & Ogata Wronskian Weights

Substituting $r = e^x$, $k = e^y$ into $F(k) = \int_0^\infty f(r) J_\mu(k r)\, r\, dr$ with power-law bias $q$ ($|q| < \mu + 1$) yields an exact correlation in log-coordinates:

$$k^{1+q} F(k) = \int_{-\infty}^{\infty} \left[r^{1-q} f(r)\right] \left[(k r)^{1+q} J_\mu(k r)\right] d(\ln r)$$

Its continuous Fourier multiplier is the Mellin transform of $J_\mu$:

$$U_\mu(q, \omega) = 2^{q - i\omega} \frac{\Gamma\!\left(\frac{\mu + 1 + q - i\omega}{2}\right)}{\Gamma\!\left(\frac{\mu + 1 - q + i\omega}{2}\right)}$$

Evaluated in log-space via 9-term Lanczos $\ln\Gamma(z)$ to prevent overflow for large $|\omega|$, $U_\mu$ satisfies the exact algebraic involution $U_\mu(q, \omega) \cdot U_\mu(-q, -\omega) \equiv 1$. Choosing the Hamilton low-ringing offset $\ln(k_c r_c)$ so that $\arg U_\mu(q, \pi / \Delta) + (\pi / \Delta)\ln(k_c r_c) \equiv 0 \pmod{\pi}$ makes the Nyquist multiplier purely real, eliminating endpoint ringing and ensuring `ifht(fht(g)) == g` to $< 10^{-13}$.

For direct evaluation at arbitrary $k > 0$, `OgataHankelPlan` applies Ogata's (2005) double-exponential map $\psi(t) = t \tanh(\frac{\pi}{2}\sinh t)$ at the zeros $j_{\nu,n}$ of $J_\nu$. By the Bessel Wronskian $J_\nu(z) Y_\nu'(z) - J_\nu'(z) Y_\nu(z) = 2 / (\pi z)$ and $J_\nu'(j_{\nu,n}) = -J_{\nu+1}(j_{\nu,n})$, the quadrature weights simplify without evaluating $Y_\nu$ to:

$$w_{\nu,n} = \frac{Y_\nu(j_{\nu,n})}{J_{\nu+1}(j_{\nu,n})} = \frac{2}{\pi j_{\nu,n} \left[J_{\nu+1}(j_{\nu,n})\right]^2}$$

where $J_\nu(x)$ is computed to $< 10^{-14}$ via ~106-bit `DoubleDouble` power series for moderate $x$ (absorbing alternating-sign cancellation) and Hankel asymptotic series for large $x$.

---

## 5. Certified Interval FFT & ~106-Bit `DoubleDouble` FFT (`FR10`)

### 5.1 Rigorous Enclosure Theorem (`IntervalFftPlan`)

Let $[x]_n = [\underline{a}_n, \overline{a}_n] + i[\underline{b}_n, \overline{b}_n] \subset \mathbb{C}$ be closed rectangular complex intervals and let $X_k(x) = \sum_{n=0}^{N-1} x_n e^{i \sigma 2\pi k n / N}$ denote the exact real-number DFT of any signal $x$ with $x_n \in [x]_n$ for all $n$.

**Theorem (Inclusion Monotonicity of `IntervalFftPlan`).** For every length $N \ge 1$ and every frequency bin $k \in \{0, \dots, N - 1\}$, the output box $[X]_k$ returned by `IntervalFftPlan::process_in_place` satisfies:

$$X_k(x) \in [X]_k \qquad \forall x \in [x]_0 \times \dots \times [x]_{N-1}$$

*Proof.*
1. **Certified Twiddles:** The constant $2\pi$ is enclosed by the 1-ulp interval $[\underline{\tau}, \overline{\tau}] = [\texttt{f64::consts::TAU}, \text{next\_up}(\texttt{f64::consts::TAU})]$ ($\underline{\tau} < 2\pi < \overline{\tau}$). Exact cardinal angles $\{0, \pi/2, \pi, 3\pi/2\}$ return exact singleton boxes $\{1, i, -1, -i\}$. All other angles are octant-reduced via exact integer division to $\theta \in [0, \pi/4]$ and enclosed via outward-rounded degree-16/17 Taylor series with exact factorial bounds ($17! < 2^{53}$) and rigorous Lagrange remainder $|R| \le (\pi/4)^{18} / 18! < 2.1 \times 10^{-18} < 10^{-17}$, guaranteeing $e^{i \sigma 2\pi k / N} \in [W]_{k, N}$.
2. **Inclusion Isotony of Elementary Operations:** Every butterfly, Cooley–Tukey recursion, and Bluestein chirp-Z convolution executes exclusively IEEE-1788 outward-rounded interval `+`, `-`, `*`, and `checked_div` (`broomstick-interval`), each of which satisfies $a \in [a], b \in [b] \implies a \circ b \in [a] \circ [b]$.
3. **Algebraic Equivalence:** Every decomposition (radix-2 Cooley–Tukey, mixed-radix factorization $N = r m$, direct DFT, and Bluestein circular convolution over $M = 2^{\lceil \log_2(2N-1) \rceil}$) is algebraically identical to the exact DFT over $\mathbb{C}$. By structural induction on the computation DAG, $X_k(x) \in [X]_k$. $\square$

### 5.2 ~106-Bit `DoubleDouble` FFT Accuracy (`DoubleDoubleFftPlan`)

With `broomstick-core::DoubleDouble` unit roundoff $u_{\text{dd}} \approx 2^{-106} \approx 1.23 \times 10^{-32}$ and octant-reduced 106-bit twiddles computed via `DD_TAU` and `DoubleDouble::sin_cos`, the standard Gentleman–Sande / Cooley–Tukey / Bluestein RMS error bound yields:

$$\frac{\| \hat X_{\text{dd}} - X \|_2}{\|X\|_2} \le c \cdot u_{\text{dd}} \sqrt{\log_2 N} \lesssim 10^{-30}$$

This pushes the numeric noise floor below $-600\text{ dBc}$ (verified $> 550\text{ dB}$ SFDR on synthetic multi-tone RF signals with $-200\text{ dBc}$ and $-260\text{ dBc}$ spurs), cleanly separating ultra-low-level distortion components far beyond IEEE-754 `f64`'s limit and providing an independent high-precision verification oracle strictly enclosed by `IntervalFftPlan`.
