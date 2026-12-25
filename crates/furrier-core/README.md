# furrier-core

Core 1D, 2D, and 3D complex and real-to-complex FFT plans plus 1D/2D DCT and DST
(Types I–IV) for `f32` and `f64`, featuring:

- Zero-scratch codelets (`N <= 64`) and Stockham mixed-radix `(8, 4, 2, 3, 5, 7)` stages
- Cache-blocked Bailey four-step decomposition for large 7-smooth (`N >= 16384`) and non-7-smooth composite sizes
- Rader's prime-length algorithm (`11 <= p <= 257`) and `f64`-kernel Bluestein fallback
- Single forward twiddle tables (conjugated on the fly for inverse) and fused L1 normalization
- `dyn-stack` zero-allocation scratch space, ergonomic [`FftWorkspace`], `broomstick-views`
  strided 2D views, byte-budgeted LRU [`Planner`], one-shot helpers, and unified
  `aarch64` NEON + runtime-dispatched `x86_64` AVX2+FMA SIMD kernels
