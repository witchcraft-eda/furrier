# Non-Uniform FFT (1D/2D/3D Types 1–3): ES Kernel Aliasing, Quadrature, and Type-3 Stability

This note documents the mathematical error bounds behind `NufftPlan1D`, `NufftPlan2D`, `NufftPlan3D`, `nufft{1,2,3}d{1,2,3}` in `furrier-core/src/nufft.rs`, the SIMD kernel evaluation in `furrier-core/src/kernels/simd.rs`, and the lock-free two-color parallel driver in `furrier-parallel/src/nufft.rs`.

---

## 1. Problem Definitions & Centered Mode Ordering

Let $\sigma = -1$ for `Direction::Forward` and $\sigma = +1$ for `Direction::Inverse`. Along an axis with $N \ge 1$ modes, integer indices follow FINUFFT centered (`fftshift`) ordering:

$$
k \in \mathcal{I}_N = \left\{ -\lfloor N / 2 \rfloor, \dots, \lfloor (N - 1) / 2 \rfloor \right\}.
$$

In $d \in \{1, 2, 3\}$ dimensions with mode box $\mathcal{I} = \mathcal{I}_{N_0} \times \cdots \times \mathcal{I}_{N_{d-1}}$:

- **Type 1 (non-uniform to uniform):** $f_{\mathbf{k}} = \sum_{j=0}^{M-1} c_j \, e^{i \sigma \mathbf{k} \cdot \mathbf{x}_j}$ ($\mathbf{x}_j \in [-\pi, \pi)^d$, $2\pi$-periodic).
- **Type 2 (uniform to non-uniform):** $c_j = \sum_{\mathbf{k} \in \mathcal{I}} f_{\mathbf{k}} \, e^{i \sigma \mathbf{k} \cdot \mathbf{x}_j}$.
- **Type 3 (non-uniform to non-uniform):** $f_m = \sum_{j=0}^{M-1} c_j \, e^{i \sigma \mathbf{s}_m \cdot \mathbf{x}_j}$ ($\mathbf{x}_j, \mathbf{s}_m \in \mathbb{R}^d$).

---

## 2. Exponential-of-Semicircle (ES) Kernel & Aliasing Bound

Following Barnett, Magland, & af Klinteberg (*SIAM J. Sci. Comput.* 41(5), C479–C504, 2019), `furrier-core` spreads each non-uniform coordinate onto an oversampled fine grid of length $n_f = \mathrm{next\_fast\_len}(\lceil \sigma_{\mathrm{os}} N \rceil)$ ($\sigma_{\mathrm{os}} \ge 1.25$, default $2.0$) using the compactly supported ES window of width $w$ fine-grid cells:

$$
\psi_\beta(z) = \begin{cases}
\exp\!\left(\beta \left(\sqrt{1 - z^2} - 1\right)\right), & |z| \le 1, \\
0, & |z| > 1,
\end{cases}
$$

evaluated on fine grid spacing $h = 2\pi / n_f$ over support half-width $W = w h / 2$ via $z = (x - m h) / W \in [-1, 1]$.

### 2.1 Continuous Fourier Transform & Spectral Decay

The continuous Fourier transform of $\psi_\beta(z)$ is real, even, and strictly positive on the passband:

$$
\hat{\psi}_\beta(\xi) = \int_{-1}^{1} \psi_\beta(z) \, e^{-i \xi z}\,dz
= 2 \int_{0}^{\pi/2} \cos\theta \, e^{\beta(\cos\theta - 1)} \cos(\xi \sin\theta)\,d\theta.
$$

By stationary-phase / steepest-descent analysis (Barnett et al. 2019, Theorem 5 / Eq. 3.11), choosing

$$
\beta = \gamma \pi w \left(1 - \frac{1}{2 \sigma_{\mathrm{os}}}\right), \qquad \gamma = 0.976,
$$

places the spectral transition knee right at the first aliased copy $|\xi_{\mathrm{alias}}| = \pi w (1 - \frac{1}{2\sigma_{\mathrm{os}}})$, yielding exponential aliasing suppression:

$$
\varepsilon_{\mathrm{alias}}(w, \sigma_{\mathrm{os}})
= \max_{|k| \le N/2} \frac{\left(\sum_{m \ne 0} \left|\hat{\psi}_\beta\!\left(W(k + m n_f)\right)\right|^2\right)^{1/2}}{\left|\hat{\psi}_\beta(W k)\right|}
\lesssim \exp\!\left(-\pi w \sqrt{1 - \frac{1}{\sigma_{\mathrm{os}}} - \frac{1}{4\sigma_{\mathrm{os}}^2}}\right)
\approx e^{-\beta}.
$$

### 2.2 Deconvolution Conditioning Cap (`MAX_ES_BETA = 36.8`)

At the passband edge $|k| = N / 2$, $\hat{\psi}_\beta(W k) / \hat{\psi}_\beta(0)$ decays like $\exp(-\beta (1 - \sqrt{1 - (1 / (2\sigma_{\mathrm{os}}))^2}))$, while the smallest kernel value at $z \to \pm 1$ is $e^{-\beta}$. Capping $\beta \le 36.8$ guarantees $e^{-\beta} \ge 1.04 \times 10^{-16} \approx u_{\mathrm{f64}}$, ensuring that deconvolution $f_k = \hat{u}_k / \phi_k$ never amplifies fine-grid FFT rounding error above target tolerance (up to $w \le 16$ at $\sigma_{\mathrm{os}} = 2.0$ and $w \le 20$ at $\sigma_{\mathrm{os}} = 1.25$).

### 2.3 Separable $d$-Dimensional Error Bound

In $d$ dimensions, the tensor-product kernel is $\Psi(\mathbf{z}) = \prod_{a=0}^{d-1} \psi_{\beta_a}(z_a)$ with Fourier transform $\hat{\Psi}(\boldsymbol{\xi}) = \prod_{a=0}^{d-1} \hat{\psi}_{\beta_a}(\xi_a)$. Writing each 1D spreading/deconvolution operator as $\tilde{E}_a = E_a + \Delta_a$ with $\|\Delta_a\| \le \varepsilon_a$:

$$
\left\| \bigotimes_{a=0}^{d-1} \tilde{E}_a - \bigotimes_{a=0}^{d-1} E_a \right\|
\le \sum_{a=0}^{d-1} \varepsilon_a + O(\varepsilon^2),
$$

so choosing per-axis tolerance $\tau_{\mathrm{1D}}$ guarantees 2D and 3D relative $L_2$ accuracy $\le d \cdot \varepsilon_{1\mathrm{D}}$, verified empirically to $< 10\,\tau$ across $\tau \in \{10^{-3}, 10^{-6}, 10^{-9}, 10^{-12}\}$ and $\sigma_{\mathrm{os}} \in \{1.25, 2.0\}$.

---

## 3. Gauss–Legendre Deconvolution Quadrature Proof

After substituting $z = \sin\theta$, the integrand

$$
g(\theta) = 2 \cos\theta \, e^{\beta(\cos\theta - 1)} \cos(\xi \sin\theta)
$$

is an **entire function** of $\theta \in \mathbb{C}$ (analytic everywhere in the complex plane!). For an entire integrand on $[0, \pi/2]$ mapped linearly to $[-1, 1]$, $n$-point Gauss–Legendre quadrature converges super-exponentially: for any Bernstein ellipse $E_\rho$ with semi-axis sum $\rho > 1$,

$$
|I(g) - Q_n(g)| \le \frac{64 M(\rho)}{15 (1 - \rho^{-2}) \rho^{2n}}, \qquad M(\rho) = \sup_{z \in E_\rho} |g(z)|.
$$

Across the entire operating regime $\beta \le 36.8$ and $|\xi| \le \pi w / (2\sigma_{\mathrm{os}}) \le 26$, setting $n = 48$ (`GL_POINTS = 48`) makes the quadrature truncation error strictly below $10^{-16}$, which is certified directly in `nufft::tests::gl_quadrature_matches_analytic_and_composite_reference` against a 2000-step compensated Simpson reference.

### Continuous-to-Discrete Normalization Identity

Spreading a unit impulse at $x_0$ onto grid nodes $m h$ with weights $w_m = \psi_\beta((x_0 - m h) / W)$ and taking the length-$n_f$ discrete Fourier transform produces (by the Poisson summation formula):

$$
\sum_{m=0}^{n_f - 1} \psi_\beta\!\left(\frac{x_0 - m h}{W}\right) e^{i \sigma k m h}
= \frac{W}{h} \sum_{r \in \mathbb{Z}} \hat{\psi}_\beta\!\left(W(k + r n_f)\right) e^{i \sigma (k + r n_f) x_0}
= \frac{w}{2} \hat{\psi}_\beta(W k) \, e^{i \sigma k x_0} + O(\varepsilon_{\mathrm{alias}}).
$$

Therefore dividing mode $k$ by $\phi_k = \frac{w}{2} \hat{\psi}_\beta(W k)$ cancels the discrete spreading window identically (verified to $< 10^{-13}$ in `nufft::tests::continuous_to_discrete_deconv_constant_is_exact`).

---

## 4. Exact Hermitian Adjointness & Lock-Free Parallelism

Let $S \in \mathbb{R}^{n_f \times M}$ be the sparse ES spreading matrix, $F_{n_f}$ the fine-grid FFT, and $D_{\mathrm{deconv}}$ the diagonal real deconvolution matrix. Then:

$$
\mathcal{T}_1^{\mathrm{fwd}}(c) = D_{\mathrm{deconv}} \, P_{\mathcal{I}} \, F_{n_f} \, S \, c, \qquad
\mathcal{T}_2^{\mathrm{inv}}(f) = S^T \, F_{n_f}^* \, P_{\mathcal{I}}^T \, D_{\mathrm{deconv}} \, f.
$$

Because $S$ and $D_{\mathrm{deconv}}$ are purely real and $F_{n_f}^*$ is the exact adjoint of $F_{n_f}$, for every $c \in \mathbb{C}^M$ and $f \in \mathbb{C}^{|\mathcal{I}|}$:

$$
\langle \mathcal{T}_1^{\mathrm{fwd}}(c), f \rangle = \langle c, \mathcal{T}_2^{\mathrm{inv}}(f) \rangle
$$

holds to **machine precision** ($\sim 10^{-15}$), even when `tol` is coarse (e.g., $10^{-3}$)! This exact discrete adjointness is vital for iterative inverse problems (MRI reconstruction, CG/L-BFGS tomographic solvers).

In `furrier-parallel/src/nufft.rs`, Type-1 spreading partitions the periodic fine grid along axis 0 into stripes of width $W_{\text{stripe}} \ge w$. Assigning points to stripes by their left-most touched index $i_0 \in [0, n_f)$ guarantees that every point in stripe $s$ writes exclusively into rows belonging to stripe $s$ and (at most) stripe $(s + 1) \bmod S$. Splitting stripes into **even** ($s \equiv 0 \pmod 2$) and **odd** ($s \equiv 1 \pmod 2$) phases makes every concurrent write slice strictly disjoint via safe `split_at_mut`, guaranteeing race-free parallelism with zero locks, zero atomics, and `#![forbid(unsafe_code)]`-equivalent aliasing safety.

---

## 5. SIMD `es_kernel_vec` Polynomial Approximation Bound

In `kernels/simd.rs`, `eval_es_weights` evaluates $\exp(t)$ for $t = \beta (\sqrt{1 - z^2} - 1) \in [-\beta, 0]$ across SIMD lanes (`NeonF64x2`, `NeonF32x4`, `Avx2F64x4`, `Avx2F32x8`, `WasmF64x2`, `WasmF32x4`) using:

1. **Cody–Waite range reduction:** $k = \mathrm{round}(t / \ln 2)$, $r = (t - k \ln 2_{\mathrm{hi}}) - k \ln 2_{\mathrm{lo}}$ with $|r| \le \frac{\ln 2}{2} \approx 0.3466$.
2. **Horner Taylor polynomial on $|r| \le \frac{\ln 2}{2}$:**
   - `f64` (degree 13): $\left|\sum_{m=14}^{\infty} \frac{r^m}{m!}\right| \le \frac{0.3466^{14}}{14!} \approx 3.8 \times 10^{-18} \ll u_{\mathrm{f64}}$.
   - `f32` (degree 7): $\left|\sum_{m=8}^{\infty} \frac{r^m}{m!}\right| \le \frac{0.3466^8}{8!} \approx 5.2 \times 10^{-9} \ll u_{\mathrm{f32}}$.
3. **Exact IEEE-754 exponent scaling:** $2^k$ synthesized via magic bias addition (`k + 1023` shifted by 52 for `f64`; `k + 127` shifted by 23 for `f32`), keeping $|t| \le 36.8 \implies k \in [-54, 0]$ strictly inside the normal exponent range (zero subnormals or overflow).

---

## 6. Type-3 Bounding-Box Scaling & Degenerate Axis Stability

For arbitrary source coordinates $x_j \in [x_0 - X, x_0 + X]$ and target frequencies $s_m \in [s_0 - S, s_0 + S]$, shifting to centered coordinates $x_j' = x_j - x_0$, $s_m' = s_m - s_0$ gives

$$
\sum_{j=0}^{M-1} c_j \, e^{i \sigma s_m x_j}
= e^{i \sigma s_m x_0} \sum_{j=0}^{M-1} \left(c_j e^{i \sigma s_0 x_j'}\right) e^{i \sigma s_m' x_j'}.
$$

Choosing scaling parameter $\gamma_a$ and fine grid size $n_{f,a}$ so that scaled source points $x_j' / \gamma_a$ lie strictly inside $[-\pi / \sigma_{\mathrm{os}}, \pi / \sigma_{\mathrm{os}}]$ and scaled targets $\gamma_a s_m'$ fit within the Type-2 passband prevents wrap-around aliasing on both stages of the Type-1 $\to$ FFT $\to$ Type-2 factorization (Lee & Greengard 2005; Barnett et al. 2019 §4). When an axis is degenerate ($X_a = 0$ or $S_a = 0$, e.g. collinear points in 2D or coplanar points in 3D), that axis contributes only a constant phase factor $e^{i \sigma s_{0,a} x_{0,a}}$ and is reduced to $n_{f,a} = 1$, avoiding division by zero and unbounded grid inflation.
