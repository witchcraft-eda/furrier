# `furrier-hip`

AMD HIP/ROCm GPU FFT and spectral DSP crate built strictly on Layer-0 `cauldrun-hip`
(zero build-time `hipcc` or ROCm SDK dependencies, zero `gemmstone*` dependencies):

- Wave32/64 KiB-LDS zero-shuffle Stockham 1D (single-pass up to `N = 8192` `FP16`/`FP32` & `2048` `ds_float2`, 2-pass 4-step up to `262144`, 3-pass 3-step `512K..4M`), batched, 2D (single-pass `32×32`/`64×64` & zero-transpose 2-pass), and 3D (zero-transpose 3-pass) FFT & fused single-pass RFFT/IRFFT in `FP16`, native `FP32`, ~48-bit `ds_float2` (default for `f64` on RDNA GPUs), and native `FP64` (auto-selected for `f64` on CDNA GPUs).
- 1D & 2D `HipDctPlan`/`HipDstPlan` & `HipDctPlan2D`/`HipDstPlan2D` (Types I–IV, `Unnormalized` & `Ortho`) and composable `HipFftGraph` / `PreparedHipGraph` with greedy liveness-interval transient VRAM aliasing (`~1.1 µs` host replay on `gfx1201`).
- Zero-warm-allocation steady-state execution and asynchronous `HipFlight` / 3-stream `HipTripleBufferedPipeline` streaming across `HipConvolver`, `HipStftPlan`, `HipWelchPlan`, `HipTorusPlan` / `HipTorusPlanNd`, `HipApftPlan`, and `HipNufftPlan1D` / `2D` / `3D`.
- Compiles cleanly on non-GPU hosts, macOS, Miri, `docs.rs`, and `CAULDRUN_DISABLE_HIP=1`
  with identical public types returning `HipFftError::Hip(HipError::Unavailable)`.
