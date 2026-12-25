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
| `metal` | Apple Silicon Metal GPU 1D/2D/3D FFT & RFFT, 1D/2D DCT/DST I–IV, batched `MetalConvolver`, GPU `MetalStftPlan` / `MetalWelchPlan`, batched 1–3 tone Harmonic Balance `MetalTorusPlan` / `MetalTorusPlanNd`, and single-command-buffer `MetalFftGraph` fusion in native FP32 and ~48-bit double-single (`f64`) |
| `serde` | Serialization for window/spectral configuration and report types |

## Core Transforms & Spectral Capabilities

- **Core (`furrier-core`, `no_std + alloc`)**: Arbitrary-length 1D/2D/3D and rank-generic N-dimensional complex (`FftPlanNd`) & real (`RfftPlanNd`) FFTs (zero-scratch `N <= 128` codelets, fused small-`N` `RFFT`/`IRFFT` NEON codelets, native Split-Complex SoA 1D kernels, NEON tiled 2D/4-step transposes, 7-smooth Stockham, Bailey 4-step, Rader small primes, Bluestein), 1D Non-Uniform FFT Types 1, 2, & 3 (`NufftPlan1D`, `nufft1d1`/`nufft1d2`/`nufft1d3` with ES kernel & Gauss–Legendre deconvolution), Chirp-Z Transform & Zoom-FFT (`CztPlan`), DCT/DST I–IV (1D & 2D), and zero-allocation `MemStack` / `FftWorkspace` execution.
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
| 1D C2C `f64` `N = 64` (AoS / SoA split) | `0.08 µs` / `0.06 µs` (`31.7 Gf`) | `0.07 µs` (`25.8 Gf`) | `0.26 µs` (`7.5 Gf`) | `0.06 µs` (`30.4 Gf`) | **0.91× / 1.23×** |
| 1D C2C `f64` `N = 1024` (AoS / SoA split) | `1.71 µs` / `1.56 µs` (`32.9 Gf`) | `1.96 µs` (`26.2 Gf`) | `2.41 µs` (`21.2 Gf`) | `1.28 µs` (`39.9 Gf`) | **1.14× / 1.26×** |
| 1D C2C `f64` `N = 16384` (AoS / SoA split) | `58.3 µs` / `50.3 µs` (`22.8 Gf`) | `47.5 µs` (`24.1 Gf`) | `86.5 µs` (`13.3 Gf`) | `69.2 µs` (`16.6 Gf`) | **0.81× / 0.94×** |
| 1D C2C `f64` `N = 65536` | `302.9 µs` (`17.3 Gf`) | `403.9 µs` (`13.0 Gf`) | `433.3 µs` (`12.1 Gf`) | `314.2 µs` (`16.7 Gf`) | **1.33×** |
| 1D C2C `f64` `smooth:12000` (AoS / SoA) | `40.6 µs` / `33.1 µs` (`24.5 Gf`) | `47.6 µs` (`17.1 Gf`) | `42.9 µs` (`19.0 Gf`) | — | **1.17× / 1.43×** |
| 1D C2C `f64` `prime:127` | `0.53 µs` (`8.3 Gf`) | `1.08 µs` (`4.1 Gf`) | `1.40 µs` (`3.2 Gf`) | — | **2.03×** |
| 1D C2C `f32` `N = 64` (AoS / SoA split) | `0.04 µs` / `0.03 µs` (`64.1 Gf`) | `0.08 µs` (`23.2 Gf`) | `0.25 µs` (`7.8 Gf`) | `0.03 µs` (`65.5 Gf`) | **2.16× / 2.77×** |
| 1D C2C `f32` `N = 4096` (AoS / SoA split) | `5.85 µs` / `5.00 µs` (`49.2 Gf`) | `11.50 µs` (`21.4 Gf`) | `11.93 µs` (`20.6 Gf`) | `1.50 µs` (`164.2 Gf`) | **1.97× / 2.30×** |
| 1D C2C `f32` `N = 16384` (AoS / SoA split) | `29.7 µs` / `27.9 µs` (`41.1 Gf`) | `71.8 µs` (`16.0 Gf`) | `84.2 µs` (`13.6 Gf`) | `16.8 µs` (`68.5 Gf`) | **2.42× / 2.57×** |
| 1D R2C `f64` `N = 256` / `N = 65536` | `0.16 µs` (`31.5 Gf`) / `117.5 µs` (`22.3 Gf`) | `0.19 µs` / `119.8 µs` | `0.46 µs` / `177.9 µs` | `0.18 µs` / `153.2 µs` | **1.17× / 1.02×** |
| 2D C2C `f64` `64×64` / `128×128` | `9.11 µs` (`27.0 Gf`) / `65.4 µs` (`17.5 Gf`) | `9.44 µs` / `93.9 µs` | `22.1 µs` / `80.2 µs` | `30.6 µs` / `361.1 µs` | **1.04× / 1.44×** |
| 2D C2C `f64` `256×256` (1T / par) | `280.8 µs` / `83.3 µs` (`63.0 Gf`) | `293.2 µs` (`17.9 Gf`) | `361.4 µs` (`14.5 Gf`) | `2159.8 µs` (`2.4 Gf`) | **1.04× / 3.52×** |
| 1D NUFFT `f64` (`M = 10k, N = 1024`, `1e-6` / `1e-12`) | `241.7 µs` (`41.4 Mpts/s`) / `438.6 µs` (`22.8 Mpts/s`) | — | — | — | — |
| Batch `256×4096` (`par f64` / `Metal f32` / `Metal DS`) | `618.6 µs` (`101.7 Gf`) / `422.6 µs` (`148.9 Gf`) / `1258.6 µs` (`50.0 Gf`) | `2885 µs` (`21.8 Gf`, 1T) | `736 µs` (`85.5 Gf`, MT) | — | **4.66× (CPU par)** |
| Metal 2D `512×512` / 3D `64³` FP32 (shared) | `157.7 µs` (`149.7 Gf`) / `200.9 µs` (`117.5 Gf`) | — | — | — | — |
| Metal `MetalFftGraph` 2-op `256×1024` FP32 (fused vs sep) | `147.0 µs` (`178.3 Gf`) vs `241.3 µs` (`108.7 Gf`) | — | — | — | **1.64× (graph fusion)** |
| Metal HB Torus DS (`64 × 30×24` 2-tone / `64 × 24×14×14` 3-tone) | `242.7 µs` / `2.58 ms` (fused IFFT+FFT) | — | — | — | — |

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
