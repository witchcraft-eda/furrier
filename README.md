# Furrier

Fast Fourier transforms, non-uniform FFTs, spectral analysis, and Apple Silicon Metal / AMD ROCm HIP GPU DFTs in Rust — *purr-fectly periodic.*

```toml
[dependencies]
furrier = "0.3"
```

Default features enable `std`, `simd`, and `spectral`. Disable default features (`default-features = false`) for `no_std + alloc` core and spectral support, or use `features = ["full"]` to enable every optional capability (`parallel`, `metal`, `hip`, `distributed`, `interval`, `double-double`, and `serde`).

| Feature | What it provides |
|:--------|:-----------------|
| `std` | Thread-safe plan cache (`Planner`), host-calibrated `FftWisdom` auto-tuning (incl. **GPU/parallel `GpuCrossoverHint` persistence & `SpectralEngine::calibrate`**), **unified backend-neutral `furrier::auto` GPU/CPU facade (`SpectralEngine`, `AutoFftPlan`, `AutoFftPlan2D`, `AutoFftPlan3D`, `AutoRfftPlan`, `AutoRfftPlan2D`, `AutoNufftPlan1D`, `AutoTorusPlan`, `AutoApftPlan`, `AutoWelchPlan`, `AutoConvolver`, and zero-copy `AutoDeviceBuffer` across all GPU plans)**, and `std` error/threading integration (disable for `no_std + alloc`) |
| `simd` | Unified `SimdVec` kernels for AArch64 NEON, x86-64 AVX2+FMA / AVX-512F, and WebAssembly `simd128` (AoS, Split-Complex SoA, RFFT, transposes, and NUFFT ES spreading) |
| `spectral` | Windows (incl. `< 2 ULP` `bessel_i0`/`i0e` via `broomstick_core::special`), zero-alloc Welch/CSD/coherence/tfestimate, **single-pass zero-alloc dual-channel FRF (`H1`/`H2`/`Hv` TLS + Bendat–Piersol confidence intervals + `bode_stability_margins`)**, **uniform & non-uniform adaptive-timestep SPICE `.tran` oscillator `phase_noise` (4-point cubic + Fritsch–Carlson PCHIP crossings, `TIE`/period/cycle-to-cycle jitter, overlapping Allan deviation, pre-whitened Welch/Multitaper IEEE-1139 `L(f)` + band-integrated RMS jitter)**, **zero-alloc cyclostationary `pnoise` sideband-folding covariance, LPTV folding & carrier AM/PM decomposition**, **higher-order spectra (`Bispectrum`/`Bicoherence` & signed-query `Trispectrum`/`IMD3`), `GMP` & `Volterra` nonlinear RF PA behavioral models + `ILA` `DPD` (`nonlinear`)**, **standards-grade `QAM`/`OFDM` (`Wi-Fi 20 MHz`)/`GFSK` (`BLE 1M`) PHY toolkit with RRC, Oerder–Meyr/Gardner timing, Costas carrier recovery & spectral emission masks (`comms`)**, **lock-free ring-buffered Gardner `NUPOLS` streaming convolution (`stream`)**, **zero-alloc `LMS`/`NLMS`/`RLS`/`FFE`+`DFE` SerDes equalizers & Joseph-form scalar/block Kalman filters (`adaptive`)**, **zero-alloc DFT-modulated polyphase `DDC`/`DUC` channelizers (`channelizer`, `> 90 dB` adjacent-channel rejection)**, **off-grid compressed-sensing sparse spectral super-resolution (`NOMP`, adaptive-restart `FISTA`/`LASSO`, and iteratively reweighted $\ell_1$ in `sparse`)**, **zero-alloc sparse-kernel RFFT Constant-Q Transform (`CqtPlan`) + `vco_lock_profile`**, STFT/ISTFT (COLA/NOLA), streaming Welch/STFT/ISTFT & **bounded-RAM `100M+`-sample `OutOfCoreSpectralReader`**, UPOLS partitioned convolution, **diamond/hyperbolic-cross multi-tone `ApftPlan` (`κ < 2.5`)**, **exact `$1/f^\alpha$` colored flicker-noise SOS cascades & Verilog-A `noise_table`**, **Kramers–Kronig causal/passive `.sNp` impulse extraction**, **NRZ & PAM-4 SerDes eye/jitter (`RJ`/`DJ`/`DCD`/`PJ`/`ISI`/`TJ@BER=1e-12`, 3-eye `RLM`/`ES1`/`ES2`/`VEC`/`TDECQ` + streaming accumulators)**, **RF PA sign-off (`ACPR`/`ACLR`, `EVM`, `PAPR`/`CCDF`, `AM–AM`/`AM–PM`)**, exact & fast $O((N+M)\log M)$ Lomb–Scargle, DPSS multitaper PSD, 1D/2D DWT/IDWT/MODWT & CWT wavelets + synchrosqueezed STFT, SOS IIR (`Butterworth`/`Chebyshev1`/`2`/`Elliptic`/`Bessel` + `filtfilt`), Remez FIR & polyphase resamplers, Burg/Yule–Walker/MUSIC/ESPRIT super-resolution, Fast Spherical Harmonic (`SHT`) & Fast Hankel (`FHT` FFTLog + Ogata), cepstrum, minimum-phase, FFT resampling, IEEE-1241 tone metrics, two-tone IP3, SSB phase-noise jitter, and N-tone harmonic-balance tori (`#![forbid(unsafe_code)]`) |
| `parallel` | Multi-threaded 1D/2D/3D/ND FFT/RFFT, 2D DCT/DST, lock-free two-color 1D/2D/3D NUFFT, batched FFT/RFFT/DCT/DST/CZT, parallel 2D convolution, parallel batched HB tori, and parallel Welch/out-of-core Welch/CSD/coherence/STFT via `cauldrun-scheduler` (`FftExecutor`) |
| `metal` | Apple Silicon Metal GPU 1D/2D/3D FFT & RFFT (XOR-swizzled radix-4/8 SRAM up to `N = 8192` **`FP16` (`half2`)** / `4096` FP32 / `2048` DS, fused single-pass SRAM RFFT/IRFFT up to `N = 16384` `FP16`), **GPU batched `MetalApftPlan`**, race-free bin-sorted 1D/2D/3D GPU NUFFT (Types 1–3), 1D/2D DCT/DST I–IV, batched `MetalConvolver`, GPU `MetalStftPlan` / `MetalWelchPlan`, batched 1–3 tone Harmonic Balance `MetalTorusPlan` / `MetalTorusPlanNd`, single-command-buffer `MetalFftGraph` with liveness-interval transient aliasing, and `PreparedMetalGraph` / double-buffered `MetalFlight` async streaming in `FP16`, native FP32, and ~48-bit double-single (`f64`) |
| `hip` | AMD ROCm HIP GPU (`furrier-hip` atop `cauldrun-hip`, zero build-time `hipcc` dependency) wave32 / 64 KiB-LDS zero-shuffle Stockham 1D/2D/3D FFT (single-pass up to `N = 8192` `FP16`/`FP32` & `2048` `ds_float2`, 2-pass 4-step up to `262144`, 3-pass 3-step `512K..4M`, single-pass `32×32`/`64×64` & zero-transpose 2D/3D), fused single-pass RFFT/IRFFT up to `N = 8192` FP32, **1D & 2D `HipDctPlan`/`HipDstPlan` (Types I–IV, `Unnormalized`/`Ortho`)**, **composable `HipFftGraph` / `PreparedHipGraph` with liveness-interval transient VRAM aliasing (`~1.1 µs` host replay)**, batched convolution, STFT/Welch, HB tori, APFT, and 1D/2D/3D NUFFT in `FP16`, `FP32`, ~48-bit `ds_float2` (RDNA default), and native `FP64` (CDNA) |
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

Measured on Apple M6 (`aarch64-apple-darwin`, `--release`) via [`benchmarks/`](benchmarks/README.md) against FFTW3 (`MEASURE`), Apple Accelerate `vDSP` (native split-complex), and `pocketfft` (`mflops = 5 N log2(N) / us` for C2C; `2.5 N log2(N) / us` for R2C):

| Workload | `furrier` | FFTW3 (`MEASURE`) | `pocketfft` | `vDSP` (split) | `furrier` / FFTW3 |
|:---------|----------:|------------------:|------------:|---------------:|------------------:|
| 1D C2C `f64` `N = 64` (AoS / SoA split) | `0.08 µs` / `0.05 µs` (`38.0 Gf`) | `0.09 µs` (`20.3 Gf`) | `0.22 µs` (`8.6 Gf`) | `0.06 µs` (`32.2 Gf`) | **1.16× / 1.88×** |
| 1D C2C `f64` `N = 256` (AoS / SoA split) | `0.34 µs` / `0.28 µs` (`36.8 Gf`) | `0.44 µs` (`23.2 Gf`) | `0.67 µs` (`15.3 Gf`) | `0.28 µs` (`36.8 Gf`) | **1.31× / 1.58×** |
| 1D C2C `f64` `N = 1024` (AoS / SoA split) | `1.50 µs` / `1.40 µs` (`36.6 Gf`) | `2.27 µs` (`22.6 Gf`) | `2.41 µs` (`21.2 Gf`) | `1.40 µs` (`36.5 Gf`) | **1.51× / 1.62×** |
| 1D C2C `f64` `N = 4096` (AoS / SoA split) | `7.19 µs` (`34.2 Gf`) / `8.22 µs` | `10.56 µs` (`23.3 Gf`) | `11.62 µs` (`21.1 Gf`) | `7.33 µs` (`33.5 Gf`) | **1.47× / 1.28×** |
| 1D C2C `f64` `N = 16384` (AoS / SoA split) | `49.57 µs` (`23.1 Gf`) / `50.30 µs` | `49.99 µs` (`22.9 Gf`) | `86.36 µs` (`13.3 Gf`) | `59.72 µs` (`19.2 Gf`) | **1.01× / 0.99×** |
| 1D C2C `f64` `smooth:1000` (AoS / SoA) | `1.77 µs` / `1.50 µs` (`33.2 Gf`) | `2.75 µs` (`18.1 Gf`) | `2.53 µs` (`19.7 Gf`) | — | **1.56× / 1.83×** |
| 1D C2C `f64` `prime:509` | `3.81 µs` (`6.0 Gf`) | `4.99 µs` (`4.6 Gf`) | `5.43 µs` (`4.2 Gf`) | — | **1.31×** |
| 1D C2C `f32` `N = 256` (AoS / SoA split) | `0.17 µs` / `0.15 µs` (`68.2 Gf`) | `0.42 µs` (`24.6 Gf`) | `0.64 µs` (`15.9 Gf`) | `0.07 µs` (`151.7 Gf`) | **2.47× / 2.78×** |
| 1D C2C `f32` `N = 1024` (AoS / SoA split) | `0.77 µs` / `0.70 µs` (`72.8 Gf`) | `2.00 µs` (`25.6 Gf`) | `3.15 µs` (`16.2 Gf`) | `0.49 µs` (`103.5 Gf`) | **2.61× / 2.84×** |
| 1D C2C `f32` `N = 4096` (AoS / SoA split) | `4.98 µs` / `3.73 µs` (`65.8 Gf`) | `9.91 µs` (`24.8 Gf`) | `10.64 µs` (`23.1 Gf`) | `1.24 µs` (`198.2 Gf`) | **1.99× / 2.66×** |
| 1D R2C `f64` `N = 256` / `N = 4096` | `0.16 µs` (`31.8 Gf`) / `4.31 µs` (`28.5 Gf`) | `0.18 µs` / `4.76 µs` | `0.44 µs` / `7.15 µs` | `0.18 µs` / `4.09 µs` | **1.10× / 1.10×** |
| 2D C2C `f64` `256×256` (1T / par) | `201.5 µs` / `56.8 µs` (`92.3 Gf`) | `248.0 µs` (`21.1 Gf`) | `309.9 µs` (`16.9 Gf`) | `1933 µs` (`2.7 Gf`) | **1.23× / 4.37×** |
| Batch `256×1024` (`par f64` / `Metal f32` / `Metal DS`) | `120.1 µs` (`109.1 Gf`) / `194.0 µs` (`67.5 Gf`) / `386.8 µs` (`33.9 Gf`) | `543.3 µs` (`24.1 Gf`, 1T) | `210.0 µs` (`62.4 Gf`, MT) | — | **4.52× (CPU par)** |
| Metal RFFT FP32 `256×1024` (0-conflict SRAM, shared) | `146.0 µs` (`44.9 Gf`) | — | — | — | — |
| Metal 2D `256×256` / 3D `64³` FP32 (shared) | `175.9 µs` (`29.8 Gf`) / `272.0 µs` (`86.7 Gf`) | — | — | — | — |
| Metal `MetalFftGraph` 2-op `256×1024` FP32 (fused vs sep) | `172.6 µs` (`151.9 Gf`) vs `364.6 µs` (`71.9 Gf`) | — | — | — | **2.11× (graph fusion)** |
| Metal `FP16` 0-conflict SRAM FFT `256×8192` / fused RFFT `256×16384` (shared) | `592.0 µs` (`230.3 Gf`) / `350.9 µs` (`418.3 Gf`) | — | — | — | — |
| Metal `MetalApftPlan` 3-tone diamond `64 × 22t/86s` (FP32 / DS) | `102.2 µs` / `108.7 µs` (shared) | — | — | — | — |
| Metal HB Torus DS (`64 × 30×24` 2-tone / `64 × 24×14×14` 3-tone) | `311.2 µs` / `2.52 ms` (fused IFFT+FFT) | — | — | — | — |
| Zero-alloc `FrfPlan` (`H1`/`H2`/`Hv`, `65k` / `seg 512`) & `CqtPlan` (`32k`, 96 bins / 4 oct) | `770.5 µs` (`85.1 Ms/s`) / `4.45 ms` (`57.6 kfr/s`) | — | — | — | — |
| `OutOfCoreSpectralReader` streaming Welch (`16M` `f64`, `< 16 MB` RAM) | `0.066 s` (`243.8 Ms/s`, `1.95 GB/s`; `LeF64+Welch`: `230.2 Ms/s`) | — | — | — | — |

## AMD Zen 5 (AVX-512F) Benchmarks vs. FFTW3

Measured on AMD Ryzen 7 9800X3D (Zen 5, 8C/16T, native 512-bit AVX-512F + AVX2+FMA, `--release`) against `FFTW3 3.3.10` (`FFTW_MEASURE`, `mflops = 5 N log2(N) / us` for C2C; `2.5 N log2(N) / us` for R2C; all transforms verified to `< 7e-16` `f64` / `< 2.3e-7` `f32` relative $L_2$ and `0` warm-loop heap allocations):

| Workload | `furrier` | FFTW3 (`MEASURE`) | `furrier` / FFTW3 | Rel $L_2$ |
|:---------|----------:|------------------:|------------------:|----------:|
| 1D C2C `f64` `N = 64` (AoS / Split SoA) | `0.03 µs` / `0.02 µs` (`94.2 Gf`) | `0.05 µs` (`36.5 Gf`) | **1.89× / 2.58×** | `1.72e-16` |
| 1D C2C `f64` `N = 256` (AoS / Split SoA) | `0.13 µs` / `0.13 µs` (`79.9 Gf`) | `0.24 µs` (`43.1 Gf`) | **1.80× / 1.85×** | `2.04e-16` |
| 1D C2C `f64` `N = 1024` (AoS / Split SoA) | `0.61 µs` / `0.58 µs` (`87.6 Gf`) | `0.94 µs` (`54.3 Gf`) | **1.55× / 1.61×** | `2.48e-16` |
| 1D C2C `f64` `N = 4096` (AoS / Split SoA) | `4.45 µs` (`55.2 Gf`) / `4.61 µs` | `5.07 µs` (`48.4 Gf`) | **1.14× / 1.10×** | `2.95e-16` |
| 1D C2C `f64` `N = 16384` (AoS / Split SoA) | `24.68 µs` (`46.5 Gf`) / `24.88 µs` | `29.17 µs` (`39.3 Gf`) | **1.18× / 1.17×** | `3.27e-16` |
| 1D C2C `f64` `N = 65536` (AoS / Split SoA) | `145.4 µs` / `133.6 µs` (`39.3 Gf`) | `162.9 µs` (`32.2 Gf`) | **1.12× / 1.22×** | `3.60e-16` |
| 1D C2C `f64` `N = 262144` (AoS / Split SoA) | `710.9 µs` (`33.2 Gf`) / `771.8 µs` | `869.0 µs` (`27.2 Gf`) | **1.22× / 1.13×** | `3.86e-16` |
| 1D C2C `f64` `N = 1048576` (AoS / Split SoA) | `3736 µs` (`28.1 Gf`) / `4232 µs` | `7471 µs` (`14.0 Gf`) | **2.00× / 1.77×** | `4.09e-16` |
| 1D C2C `f64` `N = 2097152` (AoS / Split SoA) | `11.19 ms` (`19.7 Gf`) / `12.61 ms` | `23.92 ms` (`9.2 Gf`) | **2.14× / 1.90×** | `4.30e-16` |
| 1D C2C `f64` `N = 4194304` (AoS / Split SoA) | `30.60 ms` / `30.05 ms` (`15.4 Gf`) | `37.11 ms` (`12.4 Gf`) | **1.21× / 1.24×** | `4.44e-16` |
| 1D C2C `f64` `prime:127` / `509` / `4093` | `0.59 µs` / `1.63 µs` / `22.32 µs` | `0.77 µs` / `3.16 µs` / `34.07 µs` | **1.30× / 1.94× / 1.53×** | `≤ 6.94e-16` |
| 1D C2C `f32` `N = 64` / `1024` / `16384` | `0.02 µs` / `0.28 µs` (`185.6 Gf`) / `9.67 µs` | `0.04 µs` / `0.51 µs` / `17.15 µs` | **1.70× / 1.84× / 1.77×** | `≤ 1.77e-7` |
| 1D C2C `f32` `N = 65536` / `1048576` / `4194304` | `63.0 µs` / `1538 µs` (`68.2 Gf`) / `11.63 ms` | `86.6 µs` / `7144 µs` / `25.99 ms` | **1.37× / 4.64× / 2.23×** | `≤ 2.30e-7` |
| 1D R2C `f64` `N = 256` / `4096` / `65536` / `1M` | `0.11 µs` / `2.15 µs` / `73.7 µs` / `1810 µs` | `0.12 µs` / `2.57 µs` / `90.3 µs` / `5194 µs` | **1.10× / 1.20× / 1.22× / 2.87×** | `≤ 4.1e-16` |
| 1D R2C `f32` `N = 256` / `4096` / `1M` / `4M` | `0.06 µs` / `1.07 µs` / `905 µs` / `4909 µs` | `0.10 µs` / `2.05 µs` / `1993 µs` / `16425 µs` | **1.57× / 1.91× / 2.20× / 3.35×** | `≤ 2.3e-7` |
| 2D C2C `f64` `64×64` / `256×256` / `512×512` (1T / par) | `3.1 µs` / `125.9` (`47.4`) / `593.9` (`136.7`) µs | `5.8 µs` / `162.3 µs` / `681.9 µs` (1T) | **1.89× / 1.29× (3.42×) / 1.15× (4.99×)** | `≤ 4.0e-16` |
| 2D C2C `f64` `1024×1024` / `2048×2048` (1T / par) | `2.38 ms` (`496 µs`, `211 Gf`) / `15.73` (`8.51`) ms | `37.93 ms` / `136.41 ms` (1T) | **15.94× (76.4×) / 8.67× (16.0×)** | `≤ 4.5e-16` |
| 3D C2C `f64` `32³` / `64³` / `128³` (1T / par) | `54.8` (`36.0`) / `563.9` (`412.6`) / `7676` (`3398`) µs | `59.4` / `650.6` / `18583` µs (1T) | **1.08× (1.65×) / 1.15× (1.58×) / 2.42× (5.47×)** | `≤ 4.5e-16` |
| 1D DCT-II `f64` `N = 64` / `256` / `1024` / `4096` / `65536` | `0.06` / `0.16` / `0.78` / `3.22` / `94.7 µs` | `0.10` / `0.53` / `2.20` / `10.02` / `287.8 µs` | **1.69× / 3.37× / 2.81× / 3.12× / 3.04×** | `≤ 6.0e-16` |
| CPU NUFFT-1D T1 (`10k, 1024, 1e-12`) / APFT 3-tone / NUPOLS (`8k/256`) | `306.3 µs` (`32.7 Mpts/s`) / `0.63 µs` / `13.6 µs/blk` | — | — | `< 1e-12` |

## AMD Radeon RX 9070 XT (`gfx1201`) `furrier-hip` Benchmarks vs. `rocFFT`

Measured on AMD Radeon RX 9070 XT (RDNA 4, `gfx1201`, 64 CUs, wave32, 64 KiB LDS/CU, ROCm 7.2) with VRAM-resident plans (`GPU-event` amortized µs, zero register spills across all 4 precision modules, and `0` warm-loop heap allocations verified via counting allocator):

| Workload | `furrier-hip` | `rocFFT` | `rocFFT` / `furrier-hip` | Rel $L_2$ | Passes |
|:---------|--------------:|---------:|-------------------------:|----------:|-------:|
| 1D C2C `FP32` `16384×64` / `4096×256` / `2048×512` | `23.2` / `19.7` / `19.2 µs` (`2457 Gf`) | `22.7` / `18.0` / `18.4 µs` | **0.98× / 0.92× / 0.96×** | `≤ 1.26e-7` | `1` |
| 1D C2C `FP32` `1024×1024` / `512×2048` / `256×4096` | `21.8` / `21.1` / `23.3 µs` (`2697 Gf`) | `19.1` / `26.6` / `37.2 µs` | **0.88× / 1.26× / 1.60×** | `≤ 1.55e-7` | `1` |
| 1D C2C `FP32` `128×8192` (exact-64 KiB XOR-swizzle LDS) | `24.6 µs` (`2773 Gf`) | `41.3 µs` (`1650 Gf`) | **1.68×** | `1.71e-7` | `1` |
| 1D C2C `FP32` `32×32768` / `16×65536` / `8×131072` / `4×262144` | `43.4` / `47.5` / `47.3` / `43.9 µs` (`2148 Gf`) | `40.4` / `40.4` / `46.6` / `45.4 µs` | **0.93× / 0.85× / 0.98× / 1.03×** | `≤ 2.03e-7` | `2` |
| 1D C2C `FP32` `2×524288` / `1×1M` / `1×2M` / `1×4M` (3-step) | `77.5` / `84.1` / `152.2` / `259.4 µs` (`1779 Gf`) | `84.7` / `86.9` / `147.2` / `247.5 µs` | **1.09× / 1.03× / 0.97× / 0.95×** | `≤ 2.36e-7` | `3` |
| 1D C2C `ds_float2` (`Auto f64`) `16384×64` / `8192×128` / `512×2048` | `60.9` / `80.6` / `123.6 µs` | `74.8` / `128.8` / `209.0 µs` (`FP64`) | **1.23× / 1.60× / 1.69×** | `≤ 4.55e-15` | `1` |
| 1D C2C `ds_float2` `256×4096` / `32×32768` / `8×131072` | `134.2` / `181.7` / `240.3 µs` | `139.6` / `214.4` / `272.4 µs` (`FP64`) | **1.04× / 1.18× / 1.13×** | `≤ 5.65e-15` | `2` |
| 1D C2C `ds_float2` `2×524288` / `1×1M` / `1×2M` / `1×4M` | `250.2` / `267.7` / `576.3` / `1443 µs` | `346.4` / `355.8` / `769.9` / `1845 µs` (`FP64`) | **1.38× / 1.33× / 1.34× / 1.28×** | `≤ 6.66e-15` | `3` |
| 1D C2C `FP16` `16384×64` / `4096×256` / `1024×1024` | `15.3` / `13.6` / `15.9 µs` (`3299 Gf`) | `14.2` / `11.7` / `13.4 µs` (`half`) | **0.93× / 0.86× / 0.84×** | — | `1` |
| 1D C2C `FP16` `256×4096` / `128×8192` | `17.0 µs` (`3708 Gf`) / `20.1 µs` (`3394 Gf`) | `23.3 µs` / `34.5 µs` (`half`) | **1.37× / 1.72×** | — | `1` |
| 1D R2C `FP32` `1024×1024` / `256×4096` / `128×8192` (fused LDS) | `16.1` (`1626 Gf`) / `23.4` / `24.3 µs` | `29.8` / `26.3` / `27.7 µs` | **1.85× / 1.12× / 1.14×** | `≤ 1.67e-7` | `1` |
| 1D R2C `FP32` `16×65536` / `4×262144` / `1×1M` | `50.8` / `54.5` / `75.5 µs` | `56.6` / `64.7` / `92.1 µs` | **1.11× / 1.19× / 1.22×** | `≤ 2.29e-7` | `4–5` |
| 2D C2C `FP32` `32×32` / `64×64` (single-pass 2D LDS) | `5.4 µs` / `7.1 µs` | `5.3 µs` / `8.0 µs` | **0.99× / 1.13×** | `≤ 1.53e-7` | `1` |
| 2D C2C `FP32` `512×512` / `1024×1024` / `2048×2048` | `21.2` / `70.4` / `218.4 µs` (`2112 Gf`) | `18.5` / `65.0` / `197.2 µs` | **0.87× / 0.92× / 0.90×** | `≤ 2.17e-7` | `2–4` |
| 3D C2C `FP32` `32³` / `128³` (zero-transpose 3-pass) | `12.2 µs` / `107.9 µs` (`2042 Gf`) | `21.3 µs` / `125.5 µs` | **1.75× / 1.16×** | `≤ 2.12e-7` | `3` |
| `HipDctPlan` 1D DCT-II `1024×1024` / `256×4096` (`FP32` / `ds`) | `52.2` / `55.9 µs` (`FP32`); `135.2` / `168.6 µs` (`ds`) | — | — | `1.3e-7` / `5.4e-15` | `3` |
| `HipDctPlan2D` / `HipDstPlan2D` `256×256` (`FP32` / `ds`) | `50.2 µs` (`DCT-II FP32`) / `109.2 µs` (`DST-II ds`) | — | — | `1.7e-7` / `6.5e-15` | `4–6` |
| `HipFftGraph` 4-stage `RFFT→IRFFT→DCT2→DCT3` (8 nodes) | `1.08 µs` host submit, `51.7 µs` GPU; `131.6 KiB` peak vs `230.1 KiB` unaliased (**42.8% VRAM saved**) | — | — | `< 2e-7` | `1 graph` |
| `HipNufftPlan1D` (`100k, 4096`) / `HipApftPlan` (`ds`) / `HipConvolver` (`262k`) | `487.8 µs` (`205 Mpts/s`) / `35.9 µs` / `62.5 µs` (`4.19 Gs/s`) | — | — | `≤ 1e-6` | — |

## Development

Run `cargo test --workspace --all-features` from this directory.

## License

The AGPL license is a placeholder; while we won't restrict usage further in the future we're more than willing to make it less restrictive.

## Contributing

Until the license situation is clarified, we don't accept non-trivial patches, but feel free to open a pull request so we can have that conversation together and resolve the license in the direction you would like it to go.

### User Chip Designs, Scripts & Runtime Boundary Notice

- **User Data & Design Outputs:** Running `furrier` (directly or inside downstream solvers and services) on your circuits, waveforms, spectra, or scientific datasets does **not** subject your designs, netlists, waveforms, or outputs to `AGPL-3.0-or-later`.
- **External Tools & Client Scripts:** Invoking tools backed by `furrier` over CLI, files, IPC, or external client SDKs does **not** subject external user scripts to `AGPL-3.0-or-later`.
