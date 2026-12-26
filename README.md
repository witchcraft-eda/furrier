# Furrier

Fast Fourier transforms, non-uniform FFTs, spectral analysis, and Apple Silicon Metal / AMD ROCm HIP GPU DFTs in Rust — *purr-fectly periodic.*

```toml
[dependencies]
furrier = "0.3"
```

Default features enable `std`, `simd`, and `spectral`. Disable default features (`default-features = false`) for `no_std + alloc` core and spectral support, or use `features = ["full"]` to enable parallel CPU execution (`parallel`), Apple Silicon Metal GPU transforms (`metal`), and AMD ROCm HIP GPU transforms (`hip`).

| Feature | What it provides |
|:--------|:-----------------|
| `std` | Thread-safe plan cache (`Planner`), host-calibrated `FftWisdom` auto-tuning (incl. **GPU/parallel `GpuCrossoverHint` persistence & `SpectralEngine::calibrate`**), **unified backend-neutral `furrier::auto` GPU/CPU facade (`SpectralEngine`, `AutoFftPlan`, `AutoFftPlan2D`, `AutoFftPlan3D`, `AutoRfftPlan`, `AutoRfftPlan2D`, `AutoNufftPlan1D`, `AutoTorusPlan`, `AutoApftPlan`, `AutoWelchPlan`, `AutoConvolver`, and zero-copy `AutoDeviceBuffer` across all GPU plans)**, and `std` error/threading integration (disable for `no_std + alloc`) |
| `simd` | Unified `SimdVec` kernels for AArch64 NEON, x86-64 AVX2+FMA / AVX-512F, and WebAssembly `simd128` (AoS, Split-Complex SoA, RFFT, transposes, and NUFFT ES spreading) |
| `spectral` | Windows (incl. `< 2 ULP` `bessel_i0`/`i0e` via `broomstick_core::special`), zero-alloc Welch/CSD/coherence/tfestimate, **single-pass zero-alloc dual-channel FRF (`H1`/`H2`/`Hv` TLS + Bendat–Piersol confidence intervals + `bode_stability_margins`)**, **uniform & non-uniform adaptive-timestep SPICE `.tran` oscillator `phase_noise` (4-point cubic + Fritsch–Carlson PCHIP crossings, `TIE`/period/cycle-to-cycle jitter, overlapping Allan deviation, pre-whitened Welch/Multitaper IEEE-1139 `L(f)` + band-integrated RMS jitter)**, **zero-alloc cyclostationary `pnoise` sideband-folding covariance, LPTV folding & carrier AM/PM decomposition**, **higher-order spectra (`Bispectrum`/`Bicoherence` & signed-query `Trispectrum`/`IMD3`), `GMP` & `Volterra` nonlinear RF PA behavioral models + `ILA` `DPD` (`nonlinear`)**, **standards-grade `QAM`/`OFDM` (`Wi-Fi 20 MHz`)/`GFSK` (`BLE 1M`) PHY toolkit with RRC, Oerder–Meyr/Gardner timing, Costas carrier recovery & spectral emission masks (`comms`)**, **lock-free ring-buffered Gardner `NUPOLS` streaming convolution (`stream`)**, **zero-alloc `LMS`/`NLMS`/`RLS`/`FFE`+`DFE` SerDes equalizers & Joseph-form scalar/block Kalman filters (`adaptive`)**, **zero-alloc DFT-modulated polyphase `DDC`/`DUC` channelizers (`channelizer`, `> 90 dB` adjacent-channel rejection)**, **off-grid compressed-sensing sparse spectral super-resolution (`NOMP`, adaptive-restart `FISTA`/`LASSO`, and iteratively reweighted $\ell_1$ in `sparse`)**, **zero-alloc sparse-kernel RFFT Constant-Q Transform (`CqtPlan`) + `vco_lock_profile`**, STFT/ISTFT (COLA/NOLA), streaming Welch/STFT/ISTFT & **bounded-RAM `100M+`-sample `OutOfCoreSpectralReader`**, UPOLS partitioned convolution, **diamond/hyperbolic-cross multi-tone `ApftPlan` (`κ < 2.5`)**, **exact `$1/f^\alpha$` colored flicker-noise SOS cascades & Verilog-A `noise_table`**, **Kramers–Kronig causal/passive `.sNp` impulse extraction**, **NRZ & PAM-4 SerDes eye/jitter (`RJ`/`DJ`/`DCD`/`PJ`/`ISI`/`TJ@BER=1e-12`, 3-eye `RLM`/`ES1`/`ES2`/`VEC`/`TDECQ` + streaming accumulators)**, **RF PA sign-off (`ACPR`/`ACLR`, `EVM`, `PAPR`/`CCDF`, `AM–AM`/`AM–PM`)**, exact & fast $O((N+M)\log M)$ Lomb–Scargle, DPSS multitaper PSD, 1D/2D DWT/IDWT/MODWT & CWT wavelets + synchrosqueezed STFT, SOS IIR (`Butterworth`/`Chebyshev1`/`2`/`Elliptic`/`Bessel` + `filtfilt`), Remez FIR & polyphase resamplers, Burg/Yule–Walker/MUSIC/ESPRIT super-resolution, Fast Spherical Harmonic (`SHT`) & Fast Hankel (`FHT` FFTLog + Ogata), cepstrum, minimum-phase, FFT resampling, IEEE-1241 tone metrics, two-tone IP3, SSB phase-noise jitter, and N-tone harmonic-balance tori (`#![forbid(unsafe_code)]`) |
| `parallel` | Multi-threaded 1D/2D/3D/ND FFT/RFFT, 2D DCT/DST, lock-free two-color 1D/2D/3D NUFFT, batched FFT/RFFT/DCT/DST/CZT, parallel 2D convolution, parallel batched HB tori, and parallel Welch/out-of-core Welch/CSD/coherence/STFT via `cauldrun-scheduler` (`FftExecutor`) |
| `metal` | Apple Silicon Metal GPU 1D/2D/3D FFT & RFFT (XOR-swizzled radix-4/8 SRAM up to `N = 8192` **`FP16` (`half2`)** / `4096` FP32 / `2048` DS, fused single-pass SRAM RFFT/IRFFT up to `N = 16384` `FP16`), **GPU batched `MetalApftPlan`**, race-free bin-sorted 1D/2D/3D GPU NUFFT (Types 1–3), 1D/2D DCT/DST I–IV, batched `MetalConvolver`, GPU `MetalStftPlan` / `MetalWelchPlan`, batched 1–3 tone Harmonic Balance `MetalTorusPlan` / `MetalTorusPlanNd`, single-command-buffer `MetalFftGraph` with liveness-interval transient aliasing, and `PreparedMetalGraph` / double-buffered `MetalFlight` async streaming in `FP16`, native FP32, and ~48-bit double-single (`f64`) |
| `hip` | AMD ROCm HIP GPU (`furrier-hip` atop `cauldrun-hip`, zero build-time `hipcc` dependency) wave32 / 64 KiB-LDS 1D/2D/3D FFT & RFFT, batched convolution, STFT/Welch, HB tori, APFT, and 1D/2D/3D NUFFT in FP32, ~48-bit double-single (RDNA), and native FP64 (CDNA) |
| `distributed` | Multi-GPU / multi-node distributed 3D Slab & 2D Pencil FFT/RFFT (`DistributedFftPlan3D`, `DistributedRfftPlan3D`, `DistributedFftWorker`) over `cauldrun-cluster` with cooperative cancellation and automatic per-node `SpectralEngine` acceleration |
| `interval` | Opt-in certified outward-rounded **Interval FFT** (`IntervalFftPlan`, `IntervalComplex`) over `broomstick-interval` (`no_std + alloc`) |
| `double-double` | Opt-in **~106-bit `DoubleDouble` FFT** (`DoubleDoubleFftPlan`, `ComplexDd`) over `broomstick-core::DoubleDouble` (`> 200 dB` SFDR, `no_std + alloc`) |
| `serde` | Serialization for window/spectral/NUFFT/SHT/wisdom configuration and report types |

## Core Transforms & Spectral Capabilities

- **Core (`furrier-core`, `no_std + alloc`, plus zero-`alloc` fixed FFTs)**: Arbitrary-length 1D/2D/3D and rank-generic N-dimensional complex (`FftPlanNd`) & real (`RfftPlanNd`) FFTs, **static zero-`alloc` stack-only fixed-size FFT/RFFT (`fft_fixed_inplace`, `rfft_fixed` for `N ∈ {2..1024}`)**, zero-scratch `N <= 128` + offline-generated prime `{11, 13, 17, 19, 23}` & zero-twiddle PFA composite codelets, fused small-`N` `RFFT`/`IRFFT` SIMD codelets, host-calibrated `FftWisdom` with `PlanEffort::{Estimate, Measure, Patient}` & JSON import/export, unified `SimdVec` Split-Complex SoA & `VerticalFourStep` / `Radix::R16` kernels, NEON/AVX2 tiled 2D/4-step transposes, 7-smooth Stockham, L1-aware Bailey 4-step, Rader small primes, Bluestein, 1D/2D/3D Non-Uniform FFT Types 1–3 (`NufftPlan1D`/`2D`/`3D`), Chirp-Z Transform & Zoom-FFT (`CztPlan`), 1D/2D/ND DCT/DST I–IV (`DctPlanNd`, `DstPlanNd`), opt-in certified `IntervalFftPlan` & ~106-bit `DoubleDoubleFftPlan`, and zero-allocation `MemStack` / `FftWorkspace` execution.
- **Spectral (`furrier-spectral`, `no_std + alloc`, `#![forbid(unsafe_code)]`)**: Zero-warm-allocation `WelchPlan`, `StftPlan`, `FftConvolver`, `PartitionedConvolver` (UPOLS), `StreamingWelch`, `StreamingStft`, `StreamingIstft`, `RealTorusPlan`/`RealTorusPlanNd`, **1D/2D DWT/IDWT, multi-level `wavedec_1d`/`waverec_1d`, undecimated `modwt_1d`/`imodwt_1d`** (`Haar`, `Daubechies(1..=20)`, `Symlet(2..=10)`, `Coiflet(1..=5)`, Sweldens lifting `BiorCdf97`), **FFT `cwt` (`Morlet`, `GeneralizedMorse`, `Paul`)**, **`synchrosqueezed_stft` & `reassigned_spectrogram`**, **zero-alloc `SosFilter` IIR + `filtfilt`**, **Parks–McClellan `remez_fir`**, **`PolyphaseResampler`**, **Burg/Yule–Walker AR + MUSIC/ESPRIT**, **Fast Spherical Harmonic Transform (`ShtPlan` on Gauss–Legendre & Clenshaw–Curtis equiangular grids)**, **Fast Hankel Transform (`FhtPlan` FFTLog + `OgataHankelPlan`)**, exact & Press–Rybicki fast Lomb–Scargle, Slepian `dpss` & adaptive Thomson `multitaper_psd`, real/complex cepstrum & minimum-phase reconstruction, bandlimited `resample_fft` / `fractional_delay`, IEEE-1241 `analyze_tone_spectrum`, two-tone IP3, and SSB phase-noise RMS jitter.

## Verification & Mathematical Proofs

Every transform family, spectral routine, parallel driver, and Metal GPU kernel is backed by automated conformance suites and written mathematical error analyses:

- **[FFT Accuracy, Twiddle Precision & Ergün Verification](docs/proofs/fft_accuracy_and_ergun.md)** — $O(u \sqrt{\log N})$ error bounds across Stockham, `Radix::R16`, `VerticalFourStep`, Bailey 4-step, Rader, Bluestein, and RFFT; formal Ergün $O(N \log N)$ self-checking theorem; 106-bit double-double oracle measurements (`1.25e-16`–`5.21e-16` relative $L_2$ in `f64`).
- **[1D/2D/3D NUFFT ES Kernel Bounds & Type-3 Stability](docs/proofs/nufft_es_bounds.md)** — Exponential-of-Semicircle aliasing bounds, 48-node Gauss–Legendre quadrature proof, exact Type-1/Type-2 Hermitian adjointness, lock-free two-color parallel stripe spreading, SIMD `es_kernel_vec` Horner accuracy, and Type-3 degenerate-axis reduction.
- **[Spectral Normalization, COLA/WOLA & HB Torus Invariants](docs/proofs/spectral_and_cola.md)** — Double-double `< 2 ULP` `bessel_i0`/`i0e`, Parseval & ENBW proofs, COLA/NOLA STFT perfect reconstruction, IEEE-1241 Nyquist harmonic folding, piecewise power-law jitter quadrature, and aliasing-free multi-tone HB torus sampling.
- **[Apple Silicon Metal Double-Single Precision & SRAM Swizzles](docs/proofs/metal_ds_precision.md)** — ~48-bit `float2` double-single error bounds (`3.3e-15`–`6.5e-15` rel $L_2$), bijectivity and conflict-freedom proofs for zero-overhead 32-bank XOR swizzles (`N = 4096` FP32 / `2048` DS), radix-4/8 barrier correctness, and `MetalFftGraph` transient buffer aliasing soundness.
- **[Wavelets, Filterbanks, GPU NUFFT, SHT/FHT & Interval / Double-Double FFTs](docs/proofs/wavelets_sht_and_interval_fft.md)** — PFA codelets, orthogonal/lifting wavelet perfect reconstruction & MODWT Parseval, IIR stability, Remez & MUSIC/ESPRIT, race-free bin-sorted GPU NUFFT completeness & adjointness, SHT quadrature exactness & Holmes–Featherstone scaling, FFTLog Mellin involution & Ogata Wronskian weights, and Interval FFT rigorous enclosure theorem + ~106-bit `DoubleDouble` error bounds.
- **[Multi-Tone `APFT`, $1/f^\alpha$ Filterbanks, Causal `.sNp`, SerDes Dual-Dirac BER, `FP16` Metal SRAM & Out-of-Core Streaming](docs/proofs/apft_colored_noise_and_serdes.md)** — Diamond/hyperbolic-cross harmonic compression, Kundert MGS + `maxvol` + dual-barrier conditioning & 106-bit `DoubleDouble` phase reduction, pre-warped bilinear $1/f^\alpha$ ripple & warp cancellation, Kramers–Kronig causal/passive `.sNp` POCS convergence, Dual-Dirac 4th-cumulant + Q-scale BER tail extrapolation, Apple Silicon `FP16` 32 KiB 32-bank XOR swizzle (`N = 8192` C2C / `16384` R2C), and bounded-RAM out-of-core + zero-`alloc` embedded FFT proofs.
- **[Transient Phase Noise, Dual-Channel FRF ($H_1/H_2/H_v$), Sparse-Kernel CQT, `furrier::auto` & GPU Graph Aliasing](docs/proofs/phase_noise_frf_and_hip_graphs.md)** — $O(\Delta t^4)$ 4-point cubic crossing error, pre-whitened first-difference IEEE-1139 $L(f)$ calibration & overlapping Allan deviation slopes, cancellation-free Rocklin–Crowley–Vold TLS $H_v$ derivation with $|H_1| \le |H_v| \le |H_2|$, Welch overlap-adjusted Bendat–Piersol CIs & Bode stability margins, Parseval-exact CSR RFFT-CQT, deterministic `SpectralEngine` routing, and liveness-interval GPU transient aliasing soundness.
- **[Non-Uniform SPICE `.tran` Phase Noise, PAM-4 SerDes (`RLM`/`VEC`/`TDECQ`), Cyclostationary `PNOISE` & GPU-Calibrated `FftWisdom`](docs/proofs/nonuniform_phase_noise_pam4_and_cyclostationary.md)** — Exact $O(h^4)$ non-uniform Newton divided-difference cubic & Fritsch–Carlson monotone PCHIP crossings, IEEE 802.3bs `RLM`/`ES1`/`ES2`/`TDECQ` & `VEC` proofs, phase-aligned cyclostationary PSD & PSD sideband covariance matrices, exact carrier-frame AM/PM decomposition, and `FftWisdom` GPU crossover persistence.
- **[Nonlinear Higher-Order Spectra, Communications PHY, Real-Time Streaming DSP, Distributed 3D FFT & Off-Grid Sparse Super-Resolution](docs/proofs/nonlinear_comms_streaming_and_distributed_fft.md)** — Kim–Powers bicoherence & signed-query trispectrum Cauchy–Schwarz bounds, column-scaled complex Householder QR for `GMP`/`Volterra`/`ILA` `DPD`, Oerder–Meyr/Gardner/Costas & OFDM 2nd-order PI CPE error budgets, causal Gardner `NUPOLS` exact identity, Joseph-form Kalman PSD stability, Harris polyphase `DDC`/`DUC` stopband proofs, 3D slab/pencil distributed FFT separability, and `NOMP` / restarted `FISTA` / reweighted-$\ell_1$ super-resolution.

Automated verification covers:
- **Ergün & 106-bit Double-Double Oracle (`tests/ergun_accuracy.rs`)**: All lengths `1..=128`, smooth/prime sizes up to `N = 1_048_576`, AoS vs. Split-Complex SoA, RFFT, 2D/3D/ND FFT/RFFT/DCT/DST, CZT, 1D/2D/3D NUFFT Types 1–3, parallel drivers, and live Metal FP32/DS + `MetalFftGraph` (with `MTL_DEBUG_LAYER=1`).
- **SciPy Reference Conformance & Phase-4 DSP (`tests/scipy_conformance.rs`, `tests/auto_facade.rs`, `crates/furrier-spectral/tests/phase4_dsp.rs`)**: Windows, Slepian DPSS, Welch/CSD/coherence/tfestimate, STFT/ISTFT + streaming, Lomb–Scargle, multitaper PSD, Hilbert, cepstrum & minimum-phase, Fourier resampling, 2D convolution, UPOLS, DCT/DST I–IV, CZT, IEEE-1241 folding, IP3, SSB jitter, transient `phase_noise` (`< 0.5 dB` white + $1/f^2$), `H1`/`H2`/`Hv` FRF + 3-pole Bode margins, sparse CQT + PLL lock tracking, and cross-backend `furrier::auto` parity.
- **Cross-Architecture Parity, Adversarial Fuzzing, Zero-Alloc & Miri**: Pure-portable vs. NEON/AVX2+FMA/AVX-512F/live Node.js `wasm32-unknown-unknown +simd128` execution (`scripts/verify_wasm_simd.mjs`), global-allocator `0`-warm-allocation spectral tests (`crates/furrier-spectral/tests/zero_alloc.rs`), adversarial fuzz-smoke + `cargo-fuzz` targets (`tests/fuzz_smoke.rs`, `fuzz/`), C-ABI `benchfft` smoke verification, and `MIRIFLAGS="-Zmiri-strict-provenance"` across `furrier-core`, `furrier-parallel`, and `furrier-metal`.

## Examples

Runnable examples live under [`examples/`](examples/):

```bash
cargo run --example basic_workspace
cargo run --example czt_and_nd
cargo run --example spectral_analysis
cargo run --example parallel_executor --features "parallel,spectral"
cargo run --example metal_gpu --features metal
```

## Apple Silicon Benchmarks

Measured on Apple Silicon (`aarch64-apple-darwin`, `--release`) via [`benchmarks/`](benchmarks/README.md) against FFTW3 (`MEASURE`), Apple Accelerate `vDSP` (native split-complex), and `pocketfft` (`mflops = 5 N log2(N) / us` for C2C; `2.5 N log2(N) / us` for R2C):

| Workload | `furrier` | FFTW3 (`MEASURE`) | `pocketfft` | `vDSP` (split) | `furrier` / FFTW3 |
|:---------|----------:|------------------:|------------:|---------------:|------------------:|
| 1D C2C `f64` `N = 64` (AoS / SoA split) | `0.07 µs` / `0.05 µs` (`36.8 Gf`) | `0.08 µs` (`22.8 Gf`) | `0.27 µs` (`7.0 Gf`) | `0.06 µs` (`29.7 Gf`) | **1.21× / 1.62×** |
| 1D C2C `f64` `N = 256` (AoS / SoA split) | `0.41 µs` / `0.31 µs` (`32.7 Gf`) | `0.42 µs` (`24.4 Gf`) | `0.81 µs` (`12.6 Gf`) | `0.35 µs` (`29.6 Gf`) | **1.02× / 1.34×** |
| 1D C2C `f64` `N = 1024` (AoS / SoA split) | `1.87 µs` / `1.71 µs` (`29.9 Gf`) | `2.32 µs` (`22.1 Gf`) | `3.68 µs` (`13.9 Gf`) | `1.50 µs` (`34.0 Gf`) | **1.24× / 1.35×** |
| 1D C2C `f64` `N = 4096` (AoS / SoA split) | `8.29 µs` (`29.6 Gf`) / `8.63 µs` | `11.33 µs` (`21.7 Gf`) | `12.77 µs` (`19.3 Gf`) | `9.32 µs` (`26.4 Gf`) | **1.37× / 1.31×** |
| 1D C2C `f64` `N = 16384` (AoS / SoA split) | `61.97 µs` / `60.44 µs` (`19.0 Gf`) | `76.02 µs` (`15.1 Gf`) | `94.34 µs` (`12.2 Gf`) | `61.86 µs` (`18.5 Gf`) | **1.23× / 1.26×** |
| 1D C2C `f64` `N = 65536` | `261.2 µs` (`20.1 Gf`) | `393.8 µs` (`13.3 Gf`) | `357.1 µs` (`14.7 Gf`) | `296.6 µs` (`17.7 Gf`) | **1.51×** |
| 1D C2C `f64` `smooth:1000` (AoS / SoA) | `1.70 µs` / `1.41 µs` (`35.4 Gf`) | `2.13 µs` (`23.4 Gf`) | `2.40 µs` (`20.7 Gf`) | — | **1.25× / 1.51×** |
| 1D C2C `f64` `prime:127` | `0.53 µs` (`8.3 Gf`) | `1.07 µs` (`4.2 Gf`) | `1.36 µs` (`3.3 Gf`) | — | **2.00×** |
| 1D C2C `f32` `N = 64` (AoS / SoA split) | `0.03 µs` / `0.03 µs` (`69.8 Gf`) | `0.07 µs` (`28.4 Gf`) | `0.23 µs` (`8.3 Gf`) | `0.03 µs` (`74.5 Gf`) | **1.99× / 2.46×** |
| 1D C2C `f32` `N = 4096` (AoS / SoA split) | `3.39 µs` / `3.20 µs` (`76.7 Gf`) | `9.62 µs` (`25.5 Gf`) | `12.71 µs` (`19.3 Gf`) | `2.04 µs` (`120.4 Gf`) | **2.84× / 3.01×** |
| 1D C2C `f32` `N = 16384` (AoS / SoA split) | `23.13 µs` / `22.37 µs` (`51.3 Gf`) | `45.36 µs` (`25.3 Gf`) | `66.03 µs` (`17.4 Gf`) | `8.46 µs` (`135.6 Gf`) | **1.96× / 2.03×** |
| 1D R2C `f64` `N = 256` / `N = 65536` | `0.16 µs` (`32.2 Gf`) / `112.1 µs` (`23.4 Gf`) | `0.18 µs` / `119.2 µs` | `0.41 µs` / `177.2 µs` | `0.17 µs` / `157.0 µs` | **1.12× / 1.06×** |
| 2D C2C `f64` `256×256` (1T / par) | `203.1 µs` / `58.0 µs` (`90.4 Gf`) | `262.2 µs` (`20.0 Gf`) | `345.7 µs` (`15.2 Gf`) | `2277 µs` (`2.3 Gf`) | **1.29× / 4.52×** |
| 2D C2C `f64` `512×512` (1T / par) | `1083 µs` / `220.3 µs` (`107.1 Gf`) | `1221 µs` (`19.3 Gf`) | `1433 µs` (`16.5 Gf`) | `10503 µs` (`2.2 Gf`) | **1.13× / 5.54×** |
| 1D NUFFT `f64` (`M = 10k, N = 1024`, `1e-6` / `1e-12`) | `202.2 µs` (`49.5 Mpts/s`) / `278.3 µs` (`35.9 Mpts/s`) | — | — | — | — |
| Batch `256×4096` (`par f64` / `Metal f32` / `Metal DS`) | `532.8 µs` (`118.1 Gf`) / `212.3 µs` (`296.3 Gf`) / `1149 µs` (`54.8 Gf`) | `2784 µs` (`22.6 Gf`, 1T) | `641.6 µs` (`98.1 Gf`, MT) | — | **5.22× (CPU par)** |
| Metal RFFT FP32 `256×4096` (fused SRAM, shared) | `135.8 µs` (`231.6 Gf`) | — | — | — | — |
| Metal 2D `512×512` / 3D `64³` FP32 (shared) | `159.3 µs` (`148.2 Gf`) / `239.6 µs` (`98.5 Gf`) | — | — | — | — |
| Metal `MetalFftGraph` 2-op `256×1024` FP32 (fused vs sep) | `130.3 µs` (`201.3 Gf`) vs `247.3 µs` (`106.0 Gf`) | — | — | — | **1.90× (graph fusion)** |
| Metal `FP16` SRAM FFT `256×8192` / fused RFFT `256×16384` (shared) | `577.9 µs` (`235.9 Gf`) / `721.2 µs` (`203.6 Gf`) | — | — | — | — |
| Metal `MetalApftPlan` 3-tone diamond `64 × 22t/86s` (FP32 / DS) | `121.9 µs` / `184.3 µs` (shared) | — | — | — | — |
| Metal HB Torus DS (`64 × 30×24` 2-tone / `64 × 24×14×14` 3-tone) | `298.9 µs` / `3.12 ms` (fused IFFT+FFT) | — | — | — | — |
| Zero-alloc `FrfPlan` (`H1`/`H2`/`Hv`, `65k` / `seg 512`) & `CqtPlan` (`32k`, 96 bins / 4 oct) | `1.00 ms` (`65.3 Ms/s`) / `4.60 ms` (`55.6 kfr/s`) | — | — | — | — |
| `OutOfCoreSpectralReader` streaming Welch (`100M` samples, `< 16 MB` RAM) | `0.68 s` (`147 Ms/s`) | — | — | — | — |

> *Note:* x86-64 Zen 5 `AVX-512F` vs. `FFTW3` and AMD Radeon RX 9070 XT `furrier-hip` vs. `rocFFT` benchmark sweeps are measured on the dedicated Windows/WSL2 Zen 5 + RDNA 4 host.

## Development

Run `cargo test --workspace --all-features` from this directory.

## License

The AGPL license is a placeholder; while we won't restrict usage further in the future we're more than willing to make it less restrictive.

## Contributing

Until the license situation is clarified, we don't accept non-trivial patches, but feel free to open a pull request so we can have that conversation together and resolve the license in the direction you would like it to go.

### User Chip Designs, Scripts & Runtime Boundary Notice

- **User Data & Design Outputs:** Running `furrier` (directly or inside downstream solvers and services) on your circuits, waveforms, spectra, or scientific datasets does **not** subject your designs, netlists, waveforms, or outputs to `AGPL-3.0-or-later`.
- **External Tools & Client Scripts:** Invoking tools backed by `furrier` over CLI, files, IPC, or external client SDKs does **not** subject external user scripts to `AGPL-3.0-or-later`.
