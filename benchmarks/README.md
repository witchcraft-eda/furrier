# Furrier Benchmarks & Cross-Library Verification Suite

Standalone comparison harness (excluded from the root `furrier` Cargo workspace so `furrier` itself stays pure Rust with zero C/FFTW dependencies).

## Included Baselines

| Baseline | Detection / Requirements | Covers |
| :--- | :--- | :--- |
| **FFTW3** (`libfftw3`, `libfftw3f`) | Auto-detected from `FFTW_DIR`, Homebrew (`/opt/homebrew/opt/fftw`), `/usr/local`, `/usr/lib` (`brew install fftw` on macOS). Disable with `FURRIER_BENCH_NO_FFTW=1`. | 1D C2C (`f64`/`f32`, `ESTIMATE` & `MEASURE`), 1D R2C, 2D C2C, batched 1D |
| **Apple Accelerate (`vDSP`)** | Automatically enabled on macOS (built-in `Accelerate.framework`). | 1D `vDSP_DFT` (`f64`/`f32`, powers of 2 & `f * 2^n`), 1D R2C, 2D `vDSP_fft2d` (native split-complex) |
| **`pocketfft`** (NumPy / SciPy C++ FFT) | Vendored BSD-3-Clause `third_party/pocketfft/pocketfft_hdronly.h`, compiled with `-O3 -DPOCKETFFT_CACHE_SIZE=16`. Disable with `FURRIER_BENCH_NO_POCKETFFT=1`. | 1D C2C (`f64`/`f32`), 1D R2C, 2D C2C, multi-threaded batched 1D |
| **106-bit Double-Double Oracle** | Built-in pure Rust (`src/oracle.rs`). | Exact ground-truth $L_2$ & $L_\infty$ error scoring for `f64` and `f32` across every backend |
| **Upstream `FFTW/benchfft` Adapter** | `benchfft/doit.c` + `benchfft/furrier_benchfft.h` + `libfurrier_benchfft.a`. | Drop-in integration into <https://github.com/FFTW/benchfft> |

## Running the Comparison Suite

From `furrier/benchmarks/`:

```bash
# Standard accuracy + speed report (Markdown tables)
cargo run --release --bin furrier-bench

# Quick run or full sweep, with JSON/CSV export
cargo run --release --bin furrier-bench -- --suite quick
cargo run --release --bin furrier-bench -- --suite full --json report.json --csv report.csv

# Accuracy only or benchmarks only
cargo run --release --bin furrier-bench -- --mode accuracy
cargo run --release --bin furrier-bench -- --mode bench
```

## Using the Upstream `FFTW/benchfft` C-ABI Adapter

Build the static library:

```bash
cargo build --release -p furrier-benchfft
```

Run the standalone C smoke test:

```bash
cc -O3 -Ibenchfft benchfft/smoke_test.c target/release/libfurrier_benchfft.a -lm -o /tmp/furrier_benchfft_smoke && /tmp/furrier_benchfft_smoke
```

To benchmark `furrier` inside an upstream `FFTW/benchfft` checkout:

1. Create `benchees/furrier/` in your `benchfft` clone and copy `benchfft/doit.c` and `benchfft/furrier_benchfft.h` into it.
2. Link `doit.c` with `libbench.a` and `furrier/benchmarks/target/release/libfurrier_benchfft.a` (add `-DBENCHFFT_SINGLE` for single-precision `doitf`).
3. Run `./doit --verify` to execute FFTW's official `libbench` accuracy verification, or `./doit --speed` for `mflops` timing.
