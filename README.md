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
| `spectral` | Windows, Welch/CSD/coherence/tfestimate, STFT/ISTFT, streaming Welch/STFT, UPOLS partitioned convolution, Lomb–Scargle, DPSS multitaper PSD, cepstrum, minimum-phase, FFT resampling, IEEE-1241 tone metrics, SSB phase-noise jitter, and N-tone harmonic-balance tori |
| `parallel` | Multi-threaded 1D/2D/3D/ND FFT/RFFT, 2D DCT/DST, batched transforms, and parallel Welch/CSD/coherence/STFT via `gemmstone-scheduler` (`FftExecutor`) |
| `metal` | Apple Silicon Metal GPU 1D/2D/3D FFT & RFFT, DCT/DST II–III, and batched `MetalConvolver` in native FP32 and ~48-bit double-single (`f64`) |
| `serde` | Serialization for window/spectral configuration and report types |

## Core Transforms & Spectral Capabilities

- **Core (`furrier-core`, `no_std + alloc`)**: Arbitrary-length 1D/2D/3D and rank-generic N-dimensional complex (`FftPlanNd`) & real (`RfftPlanNd`) FFTs (zero-scratch `N <= 128` codelets, 7-smooth Stockham, Bailey 4-step, Rader small primes, Bluestein), Chirp-Z Transform & Zoom-FFT (`CztPlan`), DCT/DST I–IV (1D & 2D), zero-allocation `MemStack` / `FftWorkspace` execution.
- **Spectral (`furrier-spectral`, `no_std + alloc`)**: Welch/periodogram PSD, CSD, coherence, transfer function, STFT/ISTFT (COLA), streaming `StreamingWelch` / `StreamingStft` / `StreamingIstft`, zero-latency UPOLS `PartitionedConvolver`, floating-mean Lomb–Scargle (`lomb_scargle`), Slepian `dpss` & adaptive Thomson `multitaper_psd`, real/complex cepstrum & minimum-phase reconstruction, bandlimited `resample_fft` / `fractional_delay`, IEEE-1241 `analyze_tone_spectrum`, SSB phase-noise RMS jitter & flicker-corner estimation, and arbitrary-dimension harmonic-balance tori (`RealTorusPlanNd`).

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
| 1D C2C `f64` `N = 64` | `0.08 µs` (`23.3 Gf`) | `0.10 µs` (`19.6 Gf`) | `0.26 µs` (`7.4 Gf`) | `0.06 µs` (`31.3 Gf`) | **1.19×** |
| 1D C2C `f64` `N = 1024` | `2.05 µs` (`25.0 Gf`) | `2.45 µs` (`20.9 Gf`) | `3.02 µs` (`17.0 Gf`) | `1.64 µs` (`31.2 Gf`) | **1.20×** |
| 1D C2C `f64` `N = 4096` | `9.91 µs` (`24.8 Gf`) | `14.08 µs` (`17.5 Gf`) | `16.23 µs` (`15.1 Gf`) | `8.70 µs` (`28.3 Gf`) | **1.42×** |
| 1D C2C `f64` `N = 16384` | `71.25 µs` (`16.1 Gf`) | `66.31 µs` (`17.3 Gf`) | `97.36 µs` (`11.8 Gf`) | `75.86 µs` (`15.1 Gf`) | **0.93×** |
| 1D C2C `f64` `N = 65536` | `389.4 µs` (`13.5 Gf`) | `388.5 µs` (`13.5 Gf`) | `422.3 µs` (`12.4 Gf`) | `350.1 µs` (`15.0 Gf`) | **1.00×** |
| 1D C2C `f64` `smooth:1000` | `2.09 µs` (`23.9 Gf`) | `2.99 µs` (`16.7 Gf`) | `3.07 µs` (`16.2 Gf`) | — | **1.43×** |
| 1D C2C `f64` `prime:127` | `0.71 µs` (`6.3 Gf`) | `1.21 µs` (`3.7 Gf`) | `1.63 µs` (`2.7 Gf`) | — | **1.71×** |
| 1D C2C `f32` `N = 4096` | `5.07 µs` (`48.4 Gf`) | `13.17 µs` (`18.7 Gf`) | `13.51 µs` (`18.2 Gf`) | `1.24 µs` (`198.7 Gf`) | **2.60×** |
| 1D R2C `f64` `N = 4096` | `5.53 µs` (`22.2 Gf`) | `5.44 µs` (`22.6 Gf`) | `7.27 µs` (`16.9 Gf`) | `4.52 µs` (`27.2 Gf`) | **0.98×** |
| 2D C2C `f64` `512×512` (1T / par) | `1184 µs` / `350 µs` (`67.3 Gf`) | `1233 µs` (`19.1 Gf`) | `1424 µs` (`16.6 Gf`) | `10612 µs` (`2.2 Gf`) | **1.04× / 3.52×** |
| Batch `256×4096` (`par f64` / `Metal f32` / `Metal DS`) | `574 µs` (`109.6 Gf`) / `513 µs` (`122.6 Gf`) / `1161 µs` (`54.2 Gf`) | `3317 µs` (`19.0 Gf`, 1T) | `800 µs` (`78.7 Gf`, MT) | — | **5.78× (CPU par)** |
| Metal 2D FP32 `512×512` (shared) | `188.0 µs` (`125.5 Gf`) | — | — | — | — |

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
