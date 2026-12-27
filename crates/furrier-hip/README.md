# `furrier-hip`

AMD HIP/ROCm GPU FFT and spectral DSP crate built strictly on Layer-0 `cauldrun-hip`
(zero build-time `hipcc` or ROCm SDK dependencies, zero `gemmstone*` dependencies):

- RDNA 4 (`gfx1201`) native Row-DPP / `v_permlane16` / `v_permlanex16` warp-local butterflies (zero `ds_bpermute`, zero register spills across all 4 HSACO precision modules), branchless finite IEEE-754 EFT `VOPD` 2×-ILP `ds_float2` butterflies (`-mllvm -amdgpu-enable-vopd=true`, `1.64×–3.80×` vs `rocFFT 7.2 FP64` across 1D `32..4M`), and explicit `__launch_bounds__` wave occupancy tuning.
- Wave32/64 KiB-LDS zero-shuffle Stockham 1D (zero-LDS single-pass `32..512`, `swz_16x64` `1024`, exact-64 KiB `4096` `ds_float2`/FP64 & `8192` `FP16`/`FP32`, 2-pass 4-step up to `262144`, 3-pass 3-step `512K..4M`), batched, 2D (single-pass `32×32`/`64×64` & zero-transpose 2-pass), and 3D (zero-transpose 3-pass) FFT & fused single-pass RFFT/IRFFT up to `N = 8192` in `FP16`, native `FP32`, ~48-bit `ds_float2` (default for `f64` on RDNA GPUs), and native `FP64` (auto-selected for `f64` on CDNA GPUs).
- 1D & 2D `HipDctPlan`/`HipDstPlan` & `HipDctPlan2D`/`HipDstPlan2D` (Types I–IV, `Unnormalized` & `Ortho`) and composable `HipFftGraph` / `PreparedHipGraph` with greedy liveness-interval transient VRAM aliasing (`28.6 µs` GPU / `~2.1 µs` host submit replay on `gfx1201`, `42.8%` VRAM saved).
- Zero-warm-allocation steady-state execution and asynchronous `HipFlight` / 3-stream `HipTripleBufferedPipeline` streaming across `HipConvolver`, `HipStftPlan`, `HipWelchPlan`, `HipTorusPlan` / `HipTorusPlanNd`, `HipApftPlan`, and `HipNufftPlan1D` / `2D` / `3D`.
- Compiles cleanly on non-GPU hosts, macOS, Miri, `docs.rs`, and `CAULDRUN_DISABLE_HIP=1`
  with identical public types returning `HipFftError::Hip(HipError::Unavailable)`.
