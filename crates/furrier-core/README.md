# furrier-core

`no_std + alloc`-compatible 1D, 2D, 3D, and arbitrary-rank N-dimensional complex and
real-to-complex FFT plans, Chirp-Z Transform / Zoom-FFT (`CztPlan`), and 1D/2D DCT/DST
(Types I–IV) for `f32` and `f64`, featuring:

- Zero-scratch in-place codelets (`N <= 128`) and Stockham mixed-radix `(8, 4, 2, 3, 5, 7)` stages
- Cache-blocked Bailey four-step decomposition for large 7-smooth (`N >= 65536`) and non-7-smooth composite sizes
- Rader's prime-length algorithm (`11 <= p <= 257`) and `f64`-kernel Bluestein fallback
- Arbitrary-rank `FftPlanNd` (including axis-selective transforms) and `RfftPlanNd`, plus `CztPlan` Zoom-FFT
- Single forward twiddle tables (conjugated on the fly for inverse) and fused L1 normalization
- `dyn-stack` zero-allocation scratch space, ergonomic [`FftWorkspace`], `broomstick-views`
  strided 2D views, byte-budgeted LRU [`Planner`] (under `std`), one-shot helpers, and unified
  `aarch64` NEON, `x86_64` AVX2+FMA, and `wasm32` `simd128` kernels
