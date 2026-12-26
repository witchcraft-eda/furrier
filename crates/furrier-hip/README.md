# `furrier-hip`

AMD HIP/ROCm GPU FFT and spectral DSP crate built strictly on Layer-0 `cauldrun-hip`
(zero build-time `hipcc` or ROCm SDK dependencies, zero `gemmstone*` dependencies):

- Wave32/64 KiB-LDS radix-4/8/mixed-radix 1D, batched, 2D, and 3D FFT & fused RFFT/IRFFT
  in native `FP32`, ~48-bit `ds_float2` (default for `f64` on RDNA GPUs), and native `FP64`
  (auto-selected for `f64` on CDNA GPUs).
- Asynchronous `HipFlight` pinned-host pipelining across `HipConvolver`, `HipStftPlan`,
  `HipWelchPlan`, `HipTorusPlan` / `HipTorusPlanNd`, and `HipNufftPlan1D` / `HipNufftPlan2D`.
- Compiles cleanly on non-GPU hosts, macOS, Miri, `docs.rs`, and `CAULDRUN_DISABLE_HIP=1`
  with identical public types returning `HipFftError::Hip(HipError::Unavailable)`.
