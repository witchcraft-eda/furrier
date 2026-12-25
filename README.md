# Furrier

Fast Fourier transforms and spectral analysis in Rust — *purr-fectly periodic.*

This is a preview and mostly vibe-coded so don't expect this to be the numerically stable thing known to man, once the API is locked down the plan is to validate and work through the proofs.

```toml
[dependencies]
furrier = { git = "https://github.com/witchcraft-eda/furrier.git" }
```

Default features enable `std`, `simd`, and `spectral`. Disable default features (`default-features = false`) for `no_std + alloc` core and spectral support, or use `features = ["full"]` to enable parallel CPU execution (`parallel`) and Apple Silicon Metal GPU transforms (`metal`).

| Feature | What it provides |
|:--------|:-----------------|
| `std` | Thread-safe plan cache (`Planner`), `std` error/threading integration (disable for `no_std + alloc`) |
| `simd` | AArch64 NEON, x86-64 AVX2, and WebAssembly `simd128` kernels |
| `spectral` | Windows, Welch/CSD/coherence/tfestimate, STFT/ISTFT, streaming Welch/STFT, UPOLS partitioned convolution, exact & fast $O((N+M)\log M)$ Lomb–Scargle, DPSS multitaper PSD, cepstrum, minimum-phase, FFT resampling, IEEE-1241 tone metrics, SSB phase-noise jitter, and N-tone harmonic-balance tori |
| `parallel` | Multi-threaded 1D/2D/3D/ND FFT/RFFT, 2D DCT/DST, batched transforms, parallel batched HB tori, and parallel Welch/CSD/coherence/STFT via `gemmstone-scheduler` (`FftExecutor`) |
| `metal` | Apple Silicon Metal GPU 1D/2D/3D FFT & RFFT, 1D/2D DCT/DST I–IV, batched `MetalConvolver`, and GPU `MetalStftPlan` / `MetalWelchPlan` in native FP32 and ~48-bit double-single (`f64`) |
| `serde` | Serialization for window/spectral configuration and report types |

## Core Transforms & Spectral Capabilities

- **Core (`furrier-core`, `no_std + alloc`)**: Arbitrary-length 1D/2D/3D and rank-generic N-dimensional complex (`FftPlanNd`) & real (`RfftPlanNd`) FFTs (zero-scratch `N <= 128` codelets, 7-smooth Stockham, Bailey 4-step, Rader small primes, Bluestein), Chirp-Z Transform & Zoom-FFT (`CztPlan`), DCT/DST I–IV (1D & 2D), zero-allocation `MemStack` / `FftWorkspace` execution.
- **Spectral (`furrier-spectral`, `no_std + alloc`)**: Welch/periodogram PSD, CSD, coherence, transfer function, STFT/ISTFT (COLA), streaming `StreamingWelch` / `StreamingStft` / `StreamingIstft`, zero-latency UPOLS `PartitionedConvolver`, exact & Press–Rybicki fast Lomb–Scargle (`lomb_scargle`, `lomb_scargle_fast`), Slepian `dpss` & adaptive Thomson `multitaper_psd`, real/complex cepstrum & minimum-phase reconstruction, bandlimited `resample_fft` / `fractional_delay`, IEEE-1241 `analyze_tone_spectrum`, SSB phase-noise RMS jitter & flicker-corner estimation, and arbitrary-dimension harmonic-balance tori (`RealTorusPlanNd`).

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
| 1D C2C `f64` `N = 64` | `0.07 µs` (`29.5 Gf`) | `0.06 µs` (`31.4 Gf`) | `0.21 µs` (`9.0 Gf`) | `0.05 µs` (`40.6 Gf`) | **0.94×** |
| 1D C2C `f64` `N = 1024` | `1.63 µs` (`31.4 Gf`) | `1.85 µs` (`27.6 Gf`) | `2.28 µs` (`22.4 Gf`) | `1.28 µs` (`39.9 Gf`) | **1.14×** |
| 1D C2C `f64` `N = 4096` | `7.32 µs` (`33.6 Gf`) | `9.77 µs` (`25.2 Gf`) | `11.01 µs` (`22.3 Gf`) | `6.54 µs` (`37.6 Gf`) | **1.33×** |
| 1D C2C `f64` `N = 16384` | `52.10 µs` (`22.0 Gf`) | `46.87 µs` (`24.5 Gf`) | `84.21 µs` (`13.6 Gf`) | `58.43 µs` (`19.6 Gf`) | **0.90×** |
| 1D C2C `f64` `N = 65536` | `299.0 µs` (`17.5 Gf`) | `247.6 µs` (`21.2 Gf`) | `367.2 µs` (`14.3 Gf`) | `295.2 µs` (`17.8 Gf`) | **0.83×** |
| 1D C2C `f64` `smooth:1000` | `1.65 µs` (`30.2 Gf`) | `2.30 µs` (`21.7 Gf`) | `2.95 µs` (`16.9 Gf`) | — | **1.39×** |
| 1D C2C `f64` `prime:127` | `0.52 µs` (`8.5 Gf`) | `0.95 µs` (`4.7 Gf`) | `1.26 µs` (`3.5 Gf`) | — | **1.81×** |
| 1D C2C `f32` `N = 4096` | `4.04 µs` (`60.9 Gf`) | `9.02 µs` (`27.2 Gf`) | `10.01 µs` (`24.6 Gf`) | `1.19 µs` (`206.0 Gf`) | **2.23×** |
| 1D C2C `f32` `N = 16384` | `23.79 µs` (`48.2 Gf`) | `44.04 µs` (`26.0 Gf`) | `63.17 µs` (`18.2 Gf`) | `8.05 µs` (`142.4 Gf`) | **1.85×** |
| 1D R2C `f64` `N = 4096` | `4.42 µs` (`27.8 Gf`) | `4.25 µs` (`28.9 Gf`) | `6.45 µs` (`19.1 Gf`) | `3.76 µs` (`32.7 Gf`) | **0.96×** |
| 1D R2C `f64` `N = 65536` | `115.4 µs` (`22.7 Gf`) | `116.8 µs` (`22.5 Gf`) | `172.2 µs` (`15.2 Gf`) | `153.0 µs` (`17.1 Gf`) | **1.01×** |
| 2D C2C `f64` `32×16` / `64×64` | `0.62 µs` (`37.2 Gf`) / `7.01 µs` (`35.1 Gf`) | `0.68 µs` / `7.58 µs` | `1.42 µs` / `10.49 µs` | `1.20 µs` / `17.89 µs` | **1.09× / 1.08×** |
| 2D C2C `f64` `512×512` (1T / par) | `1017 µs` / `261 µs` (`90.5 Gf`) | `1082 µs` (`21.8 Gf`) | `1360 µs` (`17.4 Gf`) | `10404 µs` (`2.3 Gf`) | **1.06× / 4.15×** |
| Batch `256×4096` (`par f64` / `Metal f32` / `Metal DS`) | `516 µs` (`121.8 Gf`) / `513 µs` (`122.6 Gf`) / `1161 µs` (`54.2 Gf`) | `2659 µs` (`23.7 Gf`, 1T) | `613 µs` (`102.7 Gf`, MT) | — | **5.15× (CPU par)** |
| Metal 2D FP32 `512×512` / 3D `64³` (shared) | `188.0 µs` (`125.5 Gf`) / `400.4 µs` (`58.9 Gf`) | — | — | — | — |
| Metal STFT / Welch / Conv FP32 (shared) | `195.8 µs` (`134.0 Gf`) / `210.8 µs` (`62.1 Gf`) / `710.4 µs` (`95.3 Gf`) | — | — | — | — |

## Development

For a local checkout, place [broomstick](https://github.com/witchcraft-eda/broomstick) and [gemmstone](https://github.com/witchcraft-eda/gemmstone) beside `furrier`.

Run `cargo test --workspace --all-features` from this directory.

## License

The AGPL license is a placeholder; while we won't restrict usage further in the future we're more than willing to make it less restrictive.

## Contributing

Until the license situation is clarified, we don't accept non-trivial patches, but feel free to open a pull request so we can have that conversation together and resolve the license in the direction you would like it to go.

### User Chip Designs, Scripts & Runtime Boundary Notice

- **User Data & Design Outputs:** Running `furrier` (directly or inside downstream solvers and services) on your circuits, waveforms, spectra, or scientific datasets does **not** subject your designs, netlists, waveforms, or outputs to `AGPL-3.0-or-later`.
- **External Tools & Client Scripts:** Invoking tools backed by `furrier` over CLI, files, IPC, or external client SDKs does **not** subject external user scripts to `AGPL-3.0-or-later`.
