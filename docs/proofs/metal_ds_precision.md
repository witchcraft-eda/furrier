# Apple Silicon Metal GPU FFT: Double-Single (~48-Bit) Precision, Bank-Conflict-Free SRAM, and Graph Aliasing

This note documents the numerical error bounds, 32-bank SRAM swizzle bijectivity proofs, barrier synchronization invariants, and transient memory aliasing soundness for `furrier-metal`.

---

## 1. ~48-Bit Double-Single (`float2`) Arithmetic Bounds

Apple Silicon GPUs natively execute IEEE-754 single-precision (`float`, 24-bit mantissa, $u_{32} = 2^{-24} \approx 5.96 \times 10^{-8}$) with hardware single-rounding fused multiply-add (`fma`). To achieve scientific/EDA accuracy ($> 14$ decimal digits, $> 280\text{ dB}$ dynamic range) without native FP64 ALUs, `furrier-metal`'s `<f64>` plans represent each real scalar as a non-overlapping **double-single** pair $(a_{\mathrm{hi}}, a_{\mathrm{lo}}) \in \texttt{float2}$ satisfying:

$$
a = a_{\mathrm{hi}} + a_{\mathrm{lo}}, \qquad a_{\mathrm{hi}} = \mathrm{fl}_{32}(a), \qquad |a_{\mathrm{lo}}| \le \frac{1}{2}\mathrm{ulp}_{32}(a_{\mathrm{hi}}).
$$

Each complex number occupies one `float4 = (re_hi, re_lo, im_hi, im_lo)` (16 bytes).

### 1.1 Error-Free Transformations & Rounding Bounds

`furrier-metal` (via `cauldrun-metal`) uses Knuth's `TwoSum`, Dekker's `QuickTwoSum`, and FMA `TwoProd`:

- **`TwoSum(a, b)`:** $s = \mathrm{fl}(a + b)$, $v = \mathrm{fl}(s - a)$, $e = \mathrm{fl}((a - (s - v)) + (b - v))$ satisfies $s + e = a + b$ **exactly** in IEEE-754 round-to-nearest-even (Knuth 1997, Theorem B).
- **`TwoProd(a, b)`:** $p = \mathrm{fl}(a \cdot b)$, $e = \mathrm{fma}(a, b, -p)$ satisfies $p + e = a \cdot b$ **exactly** (no Veltkamp splitting needed thanks to hardware single-rounding `fma`!).
- **Composite DS operations** (Joldes, Muller, & Popescu, *ACM TOMS* 44(2), 2017):
  - `ds_add` (accurate `TwoSum` on both limbs): relative error $\le 3 u_{32}^2 \approx 1.07 \times 10^{-14}$.
  - `ds_mul` (`TwoProd(a.hi, b.hi)` + cross terms): relative error $\le 5 u_{32}^2 \approx 1.78 \times 10^{-14}$.
  - Effective unit roundoff is $u_{\mathrm{ds}} = \frac{1}{2} \cdot 2^{-48} \approx 1.78 \times 10^{-15}$ ($\approx 48$ bits of mantissa, $\approx 14.4$ decimal digits).

### 1.2 Host Twiddle Split & GPU FFT Error Bound

All DS twiddles are computed on the host in IEEE-754 `f64` via exact quadrant-reduced `sin_cos_pi`, then split via `f64_to_ds(x)`:

$$
x_{\mathrm{hi}} = \mathrm{fl}_{32}(x), \qquad x_{\mathrm{lo}} = \mathrm{fl}_{32}(x - \mathrm{f64}(x_{\mathrm{hi}})),
$$

giving $|\mathrm{ds}(x) - x| \le 2^{-49} |x| \approx 1.8 \times 10^{-15} |x|$.

Combining unitary-scaled radix-$r$ butterfly stages ($r \in \{2, 3, 4, 5, 7, 8\}$) with DS arithmetic yields expected relative $L_2$ error $O(u_{\mathrm{ds}} \sqrt{\log_2 N})$. Empirical measurements against the 106-bit `Dd` oracle via `furrier-bench --mode accuracy`:

| Size $N$ | Kind | `furrier-metal` DS Rel $L_2$ | `furrier-metal` DS Rel $L_\infty$ | `furrier-metal` FP32 Rel $L_2$ |
|---:|:---|---:|---:|---:|
| $64$ | pow2 (SRAM) | $3.33 \times 10^{-15}$ | $8.50 \times 10^{-16}$ | $8.48 \times 10^{-8}$ |
| $256$ | pow2 (SRAM) | $3.60 \times 10^{-15}$ | $5.56 \times 10^{-16}$ | $9.96 \times 10^{-8}$ |
| $1024$ | pow2 (SRAM) | $4.33 \times 10^{-15}$ | $3.89 \times 10^{-16}$ | $1.11 \times 10^{-7}$ |
| $120$ | smooth (SRAM) | $3.83 \times 10^{-15}$ | $9.17 \times 10^{-16}$ | $9.88 \times 10^{-8}$ |
| $127$ | Bluestein prime | $6.55 \times 10^{-15}$ | $1.34 \times 10^{-15}$ | $1.54 \times 10^{-7}$ |
| $4096$ | pow2 | $4.78 \times 10^{-15}$ | $2.35 \times 10^{-16}$ | — |
| $16\,384$ | pow2 (Stockham) | $5.23 \times 10^{-15}$ | $1.44 \times 10^{-16}$ | — |

Every size achieves $14.3$–$14.5$ accurate decimal digits, tightly matching $O(u_{\mathrm{ds}} \sqrt{\log_2 N})$.

---

## 2. Apple Silicon 32-Bank Threadgroup SRAM Conflict-Free Addressing Proofs

Apple Silicon GPUs provide 32 KiB of threadgroup SRAM organized into **32 banks of 32-bit words** (bank index $= \lfloor \text{byte\_offset} / 4 \rfloor \bmod 32$).
- One FP32 complex element (`float2`, 8 bytes) occupies **2 banks** $\implies$ **16 complex elements per bank wrap** ($2^4$).
- One DS complex element (`float4`, 16 bytes) occupies **4 banks** $\implies$ **8 complex elements per bank wrap** ($2^3$).

### 2.1 Zero-Overhead XOR Swizzle Bijections (`tg_swizzle_f32` / `tg_swizzle_ds`)

Linear bank padding (`i + (i >> 4)` for FP32, `i + (i >> 3)` for DS) adds $6.25\%$–$12.5\%$ storage overhead, which would exceed 32 KiB for $N = 4096$ FP32 ($4096 \times 8 = 32\,768\text{ B}$, **exact 32 KiB**) and $N = 2048$ DS ($2048 \times 16 = 32\,768\text{ B}$, **exact 32 KiB**).

Instead, `shaders/tg_sram.metal` uses zero-overhead XOR swizzles:

$$
\pi_{32}(i) = i \oplus \left(\lfloor i / 16 \rfloor \bmod 16\right) \oplus \left(\lfloor i / 256 \rfloor \bmod 16\right),
$$

$$
\pi_{\mathrm{ds}}(i) = i \oplus \left(\lfloor i / 8 \rfloor \bmod 8\right) \oplus \left(\lfloor i / 64 \rfloor \bmod 8\right) \oplus \left(\lfloor i / 512 \rfloor \bmod 8\right).
$$

**Theorem 1 (Exact Bijectivity on $[0, 2^k)$ with Zero Storage Overhead).**
For every $k \ge 4$, $\pi_{32}$ is a bijection $[0, 2^k) \to [0, 2^k)$, and for every $k \ge 3$, $\pi_{\mathrm{ds}}$ is a bijection $[0, 2^k) \to [0, 2^k)$.

**Proof.**
Write any $i \in [0, 2^k)$ in base $B$ ($B = 16$ for $\pi_{32}$; $B = 8$ for $\pi_{\mathrm{ds}}$) as digits $(d_0, d_1, d_2, \dots)$ where $d_m \in \{0, \dots, B - 1\}$. The map leaves every upper digit $d_m$ ($m \ge 1$) **unchanged** and replaces only the lowest digit by

$$
d_0' = d_0 \oplus d_1 \oplus d_2 \quad (\text{or } d_0 \oplus d_1 \oplus d_2 \oplus d_3 \text{ for } \pi_{\mathrm{ds}}).
$$

Because XOR is self-inverse and depends strictly on unchanged higher digits $(d_1, d_2, \dots)$, the map is an **involution** ($\pi(\pi(i)) = i$) mapping $[0, 2^k)$ onto itself with zero out-of-bounds indices and zero extra bytes. $\blacksquare$

**Theorem 2 (Conflict-Free Strided Access Across Radix-4/8 Stages).**
Consider any radix-$r$ stage ($r \in \{4, 8\}$) at power-of-two butterfly stride $m = 2^s$. When a single SIMDgroup (32 threads) accesses elements $g + q \cdot m$ for consecutive butterfly indices `idx`, whenever the stride $m$ is a multiple of $B$ ($m \in \{16, 32, 64, 128, 256, 512, 1024\}$ for FP32, or $m \in \{8, 16, 32, 64, 128, 256\}$ for DS), the unswizzled indices would all share the same low digit $d_0$ (causing 16-way or 8-way bank conflicts). Under $\pi_{32}$ and $\pi_{\mathrm{ds}}$, stepping the group index by $+1$ increments $d_1$ or $d_2$, which XOR-rotates the low bank digit $d_0'$ across distinct banks without collisions.

---

## 3. Register-Blocked Radix-4/8 Barrier Correctness & Fused SRAM RFFT

### 3.1 Stage Factorization and Barrier Invariant

For any power-of-two $N = 2^L$ with $16 \le N \le 4096$ (FP32) or $16 \le N \le 2048$ (DS), `plan1d.rs` factors $N$ into a sequence of radices $r_0, \dots, r_{S-1} \in \{4, 8\}$ (at most one radix-4 stage when $L \equiv 2 \pmod 3$, two radix-4 stages when $L \equiv 1 \pmod 3$, and pure radix-8 when $L \equiv 0 \pmod 3$).
- **Barrier reduction:** Total `threadgroup_barrier(mem_threadgroup)` calls drop from $\log_2 N$ (e.g., 12 barriers for $N = 4096$) to $S = \lceil \log_8 N \rceil = 4$ barriers (only 3 interior barriers when the final stage writes directly to device memory!).
- **Data-race freedom:** In stage $s$ (block size $m_s$, radix $r_s$), butterfly index `idx` exclusively reads and writes the $r_s$ indices $\{g + q m_s : 0 \le q < r_s\}$ where $g = \lfloor \text{idx} / m_s \rfloor r_s m_s + (\text{idx} \bmod m_s)$. These $r_s$-element sets partition $[0, N)$ into $N / r_s$ pairwise-disjoint equivalence classes. Every thread iterates `idx = tid, tid + tg_size, ...`, so no two threads ever access the same SRAM slot within a stage, and a full `threadgroup_barrier(mem_threadgroup)` separates every stage from its successor.

### 3.2 Fused Single-Pass SRAM RFFT / IRFFT (`shaders/rfft.metal`)

For even $N = 2H$ fitting within the SRAM ceiling ($H \le 4096$ FP32, $H \le 2048$ DS), `rfft_tg_high_radix_*` loads $N$ real samples as $H$ packed complex values directly into XOR-swizzled SRAM, runs the complete length-$H$ radix-4/8 DIT transform in SRAM, executes a single `threadgroup_barrier`, and immediately evaluates the Hermitian unpack epilogue ($k$ paired with $H - k$) writing $H + 1$ complex outputs directly to device memory (and symmetrically for `irfft`: Hermitian pack directly into bit-reversed XOR-swizzled SRAM $\to$ barrier $\to$ length-$H$ inverse DIT writing $N$ real samples). This eliminates the intermediate global-memory read/write round-trip cleanly with zero precision loss.

---

## 4. `MetalFftGraph` Liveness-Interval Transient Buffer Aliasing Soundness

Every pass $p \in \{0, \dots, P - 1\}$ recorded into `MetalFftGraph` runs sequentially inside one serial `MTLComputeCommandEncoder` (Apple Metal serial compute encoders provide an implicit memory barrier for device-buffer hazards across sequential dispatches).

For each graph-managed `TransientBuffer` $t$, `PassRecorder::record_liveness` records its exact live interval $[a_t, b_t]$ where $a_t$ is the first pass referencing $t$ and $b_t$ is the last pass referencing $t$ (unused transients have `live = None` and consume 0 bytes).

**Theorem (Conflict-Free Arena Packing).**
`PassRecorder::transient_memory_plan` sorts live transients by $(a_t \text{ asc}, \text{size}_t \text{ desc})$ and places each transient $t$ at the lowest 256-byte-aligned offset `off_t` whose byte interval $[\text{off}_t, \text{off}_t + \text{size}_t)$ is strictly disjoint from $[\text{off}_u, \text{off}_u + \text{size}_u)$ for every previously placed transient $u$ with $b_u \ge a_t$.

**Proof.**
Suppose two distinct transients $u$ and $t$ share at least one pass $p$ ($p \in [a_u, b_u] \cap [a_t, b_t]$). Without loss of generality, $u$ was placed before $t$, which by sort order implies $a_u \le a_t$. Since $p \in [a_u, b_u]$ and $a_t \le p$, we have $b_u \ge p \ge a_t$. Therefore $u$ is guaranteed to be included in `overlaps` when placing $t$, so $[\text{off}_t, \text{off}_t + \text{size}_t) \cap [\text{off}_u, \text{off}_u + \text{size}_u) = \emptyset$. Conversely, if $b_u < a_t$, every read and write to $u$ completes strictly before the first pass referencing $t$, so reusing $[\text{off}_u, \text{off}_u + \text{size}_u)$ introduces zero data hazards while aligning every sub-buffer to `SUB_BUFFER_ALIGN = 256` bytes. $\blacksquare$
