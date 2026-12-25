# furrier-metal

Apple Silicon Unified-Memory Metal GPU compute plans for 1D, batched, real-to-complex,
and 2D discrete Fourier transforms of arbitrary length `N >= 1`, unified over [`MetalScalar`]
(`f32` native FP32 and `f64` ~48-bit Knuth/Dekker double-single precision):

- Single-pass bank-conflict-padded threadgroup-SRAM radix-2 kernels for power-of-two sizes up to `1024`
- Single-pass mixed-radix 7-smooth threadgroup-SRAM kernels (`N <= 1024` FP32, `N <= 512` double-single, zero global scratch)
- Single-command-buffer Stockham mixed-radix `(8, 4, 2, 3, 5, 7)`, GPU 4-step Cooley–Tukey composites,
  and GPU Bluestein kernels for arbitrary prime lengths
- Bank-conflict-free tiled 2D transposes (`MetalFftPlan2D<S>`, `MetalRfftPlan2D<S>`) and half-size
  real-to-complex packing (`MetalRfftPlan<S>`), plus reusable [`MetalWorkspace`] buffer pooling
- Built directly on `gemmstone-metal` (honoring `HardwareArbiter` interactive GPU time-slicing)
