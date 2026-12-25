# furrier-parallel

Parallel large-1D (4-step & Bluestein), batched 1D, 2D, and 3D complex/real FFTs,
batched DCT/DST, parallel Welch PSD (`WelchPlan`), and parallel STFT built on
`gemmstone-scheduler::WorkScheduler`, plus the unified [`FftExecutor`] abstraction
with reusable [`furrier_core::FftWorkspace`] support for seamless serial/parallel
switching. Reuses persistent per-worker `MemStack` scratch arenas, falls back
serially below small-grid thresholds, and honors `CancelToken` cooperative cancellation.
