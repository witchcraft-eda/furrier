# pocketfft

Vendored single-header C++ reference implementation of `pocketfft` (used by NumPy, SciPy, and PyTorch CPU) for cross-library accuracy and performance benchmarking against `furrier`.

- **Upstream:** <https://github.com/mreineck/pocketfft> (`cpp` branch, `pocketfft_hdronly.h`)
- **License:** BSD-3-Clause (preserved verbatim at the top of `pocketfft_hdronly.h`)
- **Scope:** Used solely by the excluded `benchmarks/` comparison harness; never linked into `furrier` itself.
