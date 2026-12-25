# furrier-parallel

Parallel large-1D (4-step & Bluestein), batched 1D, 2D, 3D, and arbitrary-rank ND complex/real
FFTs, batched 1D & 2D DCT/DST, batched Harmonic Balance torus transforms (`par_torus_*_batch`,
`par_torus_nd_*_batch`), and parallel spectral estimators (`par_welch`, `par_csd`,
`par_coherence`, `par_tfestimate`, `par_stft`) built on `gemmstone-scheduler::WorkScheduler`,
plus the unified [`FftExecutor`] abstraction with reusable [`furrier_core::FftWorkspace`]
support for seamless serial/parallel switching. Reuses persistent per-worker `MemStack`
scratch arenas, falls back serially below small-grid thresholds, and honors `CancelToken`
cooperative cancellation.
