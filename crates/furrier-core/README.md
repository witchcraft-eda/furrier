# furrier-core

`no_std + alloc`-compatible 1D, 2D, 3D, and arbitrary-rank N-dimensional complex (interleaved AoS
and split-complex SoA) and real-to-complex FFT plans, 1D Non-Uniform FFTs (Types 1, 2, & 3),
Chirp-Z Transform / Zoom-FFT (`CztPlan`), and 1D/2D DCT/DST (Types I–IV) for `f32` and `f64`,
featuring:

- Zero-scratch in-place codelets (`N <= 128`), fused small-`N` real FFT (`RFFT`/`IRFFT`) NEON
  codelets (`N ∈ {16, 32, 64, 128, 256}`), and Stockham mixed-radix `(8, 4, 2, 3, 5, 7)` stages
- First-class Split-Complex (SoA) 1D FFT API (`FftPlan::forward_split_with_stack`, etc.) with
  contiguous NEON `vld1q`/`vst1q` kernels
- NEON register-tiled 8×8 / 4×4 complex transposes and cache-blocked Bailey four-step decomposition
  for large 7-smooth (`N >= 65536`) and non-7-smooth composite sizes
- Rader's prime-length algorithm (`11 <= p <= 257`) and `f64`-kernel Bluestein fallback
- 1D NUFFT Types 1, 2, & 3 (`NufftPlan1D`, `nufft1d1`/`nufft1d2`/`nufft1d3`) using the FINUFFT-style
  Exponential-of-Semicircle (ES) kernel and 48-point Gauss–Legendre deconvolution
- Arbitrary-rank `FftPlanNd` (including axis-selective transforms) and `RfftPlanNd`, plus `CztPlan` Zoom-FFT
- Single forward twiddle tables (conjugated on the fly for inverse) and fused L1 normalization
- `dyn-stack` zero-allocation scratch space, ergonomic [`FftWorkspace`], `broomstick-views`
  strided 2D views, byte-budgeted LRU [`Planner`] (under `std`), one-shot helpers, and unified
  `aarch64` NEON, `x86_64` AVX2+FMA, and `wasm32` `simd128` kernels
