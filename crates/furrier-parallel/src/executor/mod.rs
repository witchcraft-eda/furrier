mod dct;
mod fft_1d;
mod fft_nd;
mod nufft;
#[cfg(feature = "spectral")]
mod spectral;

use cauldrun_scheduler::{DispatchOptions, WorkScheduler};

/// Unified serial-or-parallel FFT execution strategy.
///
/// Write transform pipelines once against `&FftExecutor<'_>` and switch between single-threaded
/// execution ([`FftExecutor::Seq`]) and [`WorkScheduler`]-backed parallelism
/// ([`FftExecutor::Parallel`]) at runtime without duplicating call sites.
///
/// Use the `*_with` methods to pass a reusable [`furrier_core::FftWorkspace`] and avoid scratch
/// heap allocations in both sequential and parallel modes.
///
/// ```rust
/// use furrier_core::{Complex64, Direction, FftPlan2D, FftWorkspace};
/// use furrier_parallel::{DispatchOptions, FftExecutor};
///
/// let plan = FftPlan2D::<f64>::new(16, 16).unwrap();
/// let mut data = vec![Complex64::new(1.0, 0.0); 16 * 16];
/// let mut ws = FftWorkspace::new();
///
/// let exec = FftExecutor::global_parallel(DispatchOptions::interactive());
/// exec.fft_2d_with(&plan, &mut data, Direction::Forward, &mut ws).unwrap();
/// exec.ifft_2d_normalized_with(&plan, &mut data, &mut ws).unwrap();
/// assert!((data[0].re - 1.0).abs() < 1e-12);
/// ```
#[derive(Clone)]
pub enum FftExecutor<'a> {
    /// Execute sequentially on the calling thread.
    Seq,

    /// Dispatch across a [`WorkScheduler`] with the given [`DispatchOptions`].
    Parallel {
        /// Scheduler pool executing parallel stages.
        scheduler: &'a WorkScheduler,
        /// Dispatch priority, cancellation token, and scheduling options.
        options: DispatchOptions,
    },
}

impl<'a> FftExecutor<'a> {
    /// Create a sequential executor.
    #[must_use]
    #[inline]
    pub const fn seq() -> Self {
        Self::Seq
    }

    /// Create a parallel executor bound to `scheduler` and `options`.
    #[must_use]
    #[inline]
    pub const fn parallel(scheduler: &'a WorkScheduler, options: DispatchOptions) -> Self {
        Self::Parallel { scheduler, options }
    }

    /// Create a parallel executor bound to [`WorkScheduler::global`].
    #[must_use]
    #[inline]
    pub fn global_parallel(options: DispatchOptions) -> FftExecutor<'static> {
        FftExecutor::Parallel {
            scheduler: WorkScheduler::global(),
            options,
        }
    }

    /// Return the host's empirically calibrated [`crate::HardwareWisdom`] profile.
    #[must_use]
    #[inline]
    pub fn hardware_wisdom() -> &'static crate::HardwareWisdom {
        crate::host_hardware_wisdom()
    }

    /// Return the host's empirically derived [`crate::ParallelThresholds`] (CPU parallel
    /// thresholds, SIMD/SME2/AVX-512 preference, and UMA vs. discrete GPU crossovers).
    #[must_use]
    #[inline]
    pub fn parallel_thresholds() -> crate::ParallelThresholds {
        crate::host_parallel_thresholds()
    }
}
