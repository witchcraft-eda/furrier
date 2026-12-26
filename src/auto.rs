//! Unified backend-neutral GPU/CPU spectral execution facade (`furrier::auto`, `#![forbid(unsafe_code)]`).
//!
//! Eliminates duplicate `#[cfg(feature = "metal")]` vs. `#[cfg(feature = "hip")]` vs. CPU
//! branching in downstream solvers (`ginger-rf`, Witchcraft Studio, `thaum-series`) by exposing
//! one coherent family of plans ([`AutoFftPlan`], [`AutoRfftPlan`], [`AutoNufftPlan1D`],
//! [`AutoTorusPlan`], [`AutoApftPlan`], [`AutoWelchPlan`]) driven by [`SpectralEngine`].
//!
//! Automatically chooses between Apple Silicon Metal (`metal`), AMD ROCm HIP (`hip`), multi-core
//! CPU (`parallel`), and single-threaded SIMD CPU (`core`) based on workload size,
//! `CAULDRUN_DISABLE_{METAL,HIP}=1`, and `HardwareArbiter` interactive/GPU-yield policy, and
//! supports zero-copy resident GPU buffer execution via [`AutoDeviceBuffer`].

extern crate std;

use std::fmt;
use std::string::ToString;
use std::time::Instant;
use std::vec;
use std::vec::Vec;

use crate::core::{
    Complex, Direction, FftError, FftPlan, FftPlan2D, FftPlan3D, FftWisdom, FftWorkspace, Float,
    GpuCrossoverHint, Normalization, NufftOptions, NufftPlan1D, RfftPlan, RfftPlan2D,
};

#[cfg(feature = "spectral")]
use crate::core::Complex64;

#[cfg(feature = "spectral")]
use crate::spectral::{
    ApftConfig, ApftPlan, ConvolveMode, Detrend, FftConvolver, PsdReport, RealTorusPlanNd,
    SpectralError, TorusConfigNd, WelchOptions, WelchPlan,
};

#[cfg(all(feature = "spectral", feature = "metal"))]
use crate::spectral::{SpectrumScaling, SpectrumSides, TorusTruncation};

#[cfg(feature = "parallel")]
use crate::parallel::{
    DispatchOptions, HardwareArbiter, ParallelFftError, WorkScheduler, par_fft_2d, par_fft_3d,
    par_fft_batch, par_ifft_2d_normalized, par_ifft_3d_normalized, par_ifft_normalized_batch,
    par_irfft_2d, par_irfft_batch, par_nufft_1d_type1, par_nufft_1d_type2, par_rfft_2d,
    par_rfft_batch,
};

#[cfg(all(feature = "parallel", feature = "spectral"))]
use crate::parallel::{par_torus_nd_fft_batch, par_torus_nd_ifft_batch, par_welch};

#[cfg(feature = "metal")]
use crate::metal::{
    MetalApftPlan, MetalContext, MetalConvolver, MetalFftError, MetalFftPlan, MetalFftPlan2D,
    MetalFftPlan3D, MetalNufftPlan1D, MetalRfftPlan, MetalRfftPlan2D, MetalScalar,
    MetalTorusPlanNd, MetalTorusTruncation, MetalWelchPlan, MetalWorkspace, SharedMetalBuffer,
    metal_disabled_by_env,
};

#[cfg(feature = "hip")]
use crate::hip::{
    HipApftPlan, HipBuffer, HipContext, HipConvolver, HipFftError, HipFftPlan, HipFftPlan2D,
    HipFftPlan3D, HipFftPrecision, HipNufftPlan1D, HipRfftPlan, HipRfftPlan2D, HipScalar,
    HipTorusPlanNd, HipWelchPlan, HipWorkspace, hip_disabled_by_env,
};

// ============================================================================
// Sealed scalar trait bridging core, Metal, and HIP precision bounds
// ============================================================================

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Scalar floating-point type supported across all enabled `furrier::auto` CPU and GPU backends
/// (`f32` and `f64`).
#[cfg(all(feature = "metal", feature = "hip"))]
pub trait AutoScalar: Float + MetalScalar + HipScalar + sealed::Sealed + 'static {}

/// Scalar floating-point type supported across all enabled `furrier::auto` CPU and GPU backends
/// (`f32` and `f64`).
#[cfg(all(feature = "metal", not(feature = "hip")))]
pub trait AutoScalar: Float + MetalScalar + sealed::Sealed + 'static {}

/// Scalar floating-point type supported across all enabled `furrier::auto` CPU and GPU backends
/// (`f32` and `f64`).
#[cfg(all(not(feature = "metal"), feature = "hip"))]
pub trait AutoScalar: Float + HipScalar + sealed::Sealed + 'static {}

/// Scalar floating-point type supported across all enabled `furrier::auto` CPU and GPU backends
/// (`f32` and `f64`).
#[cfg(all(not(feature = "metal"), not(feature = "hip")))]
pub trait AutoScalar: Float + sealed::Sealed + 'static {}

impl AutoScalar for f32 {}
impl AutoScalar for f64 {}

// ============================================================================
// Backend selection types & unified error
// ============================================================================

/// Execution backend selected by [`SpectralEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AutoBackend {
    /// Single-threaded SIMD CPU execution (`furrier-core` / `furrier-spectral`).
    Cpu,
    /// Multi-threaded CPU execution via `cauldrun-scheduler` (`furrier-parallel`).
    Parallel,
    /// Apple Silicon Unified-Memory Metal GPU execution (`furrier-metal`).
    Metal,
    /// AMD ROCm HIP GPU execution (`furrier-hip`).
    Hip,
}

impl AutoBackend {
    /// Returns `true` if this backend executes on a GPU (`Metal` or `Hip`).
    #[must_use]
    #[inline]
    pub const fn is_gpu(self) -> bool {
        matches!(self, Self::Metal | Self::Hip)
    }
}

/// Backend routing policy for [`SpectralEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AutoPolicy {
    /// Select GPU (`Metal` or `HIP`) above `gpu_min_elements`, multi-core CPU above
    /// `parallel_min_elements`, and single-threaded SIMD CPU below (respecting
    /// `CAULDRUN_DISABLE_{METAL,HIP}=1` and `HardwareArbiter` GPU-yield hints).
    #[default]
    Automatic,
    /// Prefer any available GPU (`Metal` or `HIP`) regardless of workload size, falling back
    /// cleanly to `Parallel` or `Cpu` if no GPU is available.
    PreferGpu,
    /// Always execute on single-threaded SIMD CPU (`furrier-core`).
    ForceCpu,
    /// Require multi-threaded CPU (`furrier-parallel`), returning an error if disabled.
    ForceParallel,
    /// Require Apple Silicon Metal GPU (`furrier-metal`), returning an error if unavailable.
    ForceMetal,
    /// Require AMD ROCm HIP GPU (`furrier-hip`), returning an error if unavailable.
    ForceHip,
}

/// Unified error type returned by `furrier::auto` plans and [`SpectralEngine`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AutoError {
    /// Core FFT plan or shape error.
    Fft(FftError),
    /// Spectral analysis error.
    #[cfg(feature = "spectral")]
    Spectral(SpectralError),
    /// Parallel scheduler or cancellation error.
    #[cfg(feature = "parallel")]
    Parallel(ParallelFftError),
    /// Apple Metal GPU runtime or plan error.
    #[cfg(feature = "metal")]
    Metal(MetalFftError),
    /// AMD HIP GPU runtime or plan error.
    #[cfg(feature = "hip")]
    Hip(HipFftError),
    /// Requested backend or device-buffer interop combination is unavailable or incompatible.
    UnsupportedBackend {
        /// Description of the unavailable backend or mismatch.
        message: std::string::String,
    },
}

impl fmt::Display for AutoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fft(e) => write!(f, "{e}"),
            #[cfg(feature = "spectral")]
            Self::Spectral(e) => write!(f, "{e}"),
            #[cfg(feature = "parallel")]
            Self::Parallel(e) => write!(f, "{e}"),
            #[cfg(feature = "metal")]
            Self::Metal(e) => write!(f, "{e}"),
            #[cfg(feature = "hip")]
            Self::Hip(e) => write!(f, "{e}"),
            Self::UnsupportedBackend { message } => {
                write!(f, "unsupported auto backend: {message}")
            }
        }
    }
}

impl std::error::Error for AutoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Fft(e) => Some(e),
            #[cfg(feature = "spectral")]
            Self::Spectral(e) => Some(e),
            #[cfg(feature = "parallel")]
            Self::Parallel(e) => Some(e),
            #[cfg(feature = "metal")]
            Self::Metal(e) => Some(e),
            #[cfg(feature = "hip")]
            Self::Hip(e) => Some(e),
            Self::UnsupportedBackend { .. } => None,
        }
    }
}

impl From<FftError> for AutoError {
    fn from(err: FftError) -> Self {
        Self::Fft(err)
    }
}

#[cfg(feature = "spectral")]
impl From<SpectralError> for AutoError {
    fn from(err: SpectralError) -> Self {
        Self::Spectral(err)
    }
}

#[cfg(feature = "parallel")]
impl From<ParallelFftError> for AutoError {
    fn from(err: ParallelFftError) -> Self {
        Self::Parallel(err)
    }
}

#[cfg(feature = "metal")]
impl From<MetalFftError> for AutoError {
    fn from(err: MetalFftError) -> Self {
        Self::Metal(err)
    }
}

#[cfg(feature = "hip")]
impl From<HipFftError> for AutoError {
    fn from(err: HipFftError) -> Self {
        Self::Hip(err)
    }
}

// ============================================================================
// SpectralEngine: crossover & arbiter-aware backend selector
// ============================================================================

/// Backend-neutral spectral engine selecting between Apple Metal, AMD HIP, multi-core CPU,
/// and single-threaded SIMD CPU according to workload size, environment toggles, and
/// `HardwareArbiter` interactive GPU-yield state.
///
/// ```rust
/// use furrier::auto::{AutoFftPlan, AutoPolicy, SpectralEngine};
/// use furrier::Complex64;
///
/// let engine = SpectralEngine::new();
/// let plan = AutoFftPlan::<f64>::new(256, &engine).unwrap();
/// let mut data = vec![Complex64::new(1.0, 0.0); 256];
/// plan.forward_in_place(&mut data).unwrap();
/// assert!((data[0].re - 256.0).abs() < 1e-11);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpectralEngine {
    policy: AutoPolicy,
    gpu_min_elements: usize,
    gpu_min_elements_f64: usize,
    parallel_min_elements: usize,
    allow_emulated_f64: bool,
    respect_interactive_yield: bool,
    interactive_priority: bool,
}

impl Default for SpectralEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl SpectralEngine {
    /// Construct a default [`SpectralEngine`] using [`AutoPolicy::Automatic`] with empirically
    /// tuned crossover thresholds (`gpu_min_elements = 16_384`, `gpu_min_elements_f64 = 65_536`,
    /// `parallel_min_elements = 4_096`, `allow_emulated_f64 = false` so `f64` preserves full
    /// IEEE-754 53-bit precision unless emulated ~48-bit GPU double-single is explicitly enabled).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            policy: AutoPolicy::Automatic,
            gpu_min_elements: 16_384,
            gpu_min_elements_f64: 65_536,
            parallel_min_elements: 4_096,
            allow_emulated_f64: false,
            respect_interactive_yield: true,
            interactive_priority: false,
        }
    }

    /// Construct a [`SpectralEngine`] with an explicit [`AutoPolicy`].
    #[must_use]
    pub const fn with_policy(policy: AutoPolicy) -> Self {
        Self {
            policy,
            ..Self::new()
        }
    }

    /// Override the minimum element count (`len * batch`) needed before `Automatic` promotes
    /// `f32` execution to GPU (`Metal` or `HIP`).
    #[must_use]
    #[inline]
    pub const fn with_gpu_min_elements(mut self, gpu_min_elements: usize) -> Self {
        self.gpu_min_elements = gpu_min_elements;
        self
    }

    /// Override the minimum element count (`len * batch`) needed before `Automatic` promotes
    /// `f64` execution to GPU (applies when native GPU FP64 is available or when
    /// [`Self::with_allow_emulated_f64`] is enabled).
    #[must_use]
    #[inline]
    pub const fn with_gpu_min_elements_f64(mut self, gpu_min_elements_f64: usize) -> Self {
        self.gpu_min_elements_f64 = gpu_min_elements_f64;
        self
    }

    /// Opt in or out of routing `f64` workloads onto ~48-bit emulated double-single GPU backends
    /// (Apple Metal / AMD RDNA) under [`AutoPolicy::Automatic`] and [`AutoPolicy::PreferGpu`].
    ///
    /// Defaults to `false` so `f64` transforms preserve full IEEE-754 53-bit accuracy unless
    /// explicitly opted in or forced via [`AutoPolicy::ForceMetal`] / [`AutoPolicy::ForceHip`].
    #[must_use]
    #[inline]
    pub const fn with_allow_emulated_f64(mut self, allow: bool) -> Self {
        self.allow_emulated_f64 = allow;
        self
    }

    /// Override the minimum element count (`len * batch`) needed before `Automatic` promotes
    /// execution to multi-core `Parallel`.
    #[must_use]
    #[inline]
    pub const fn with_parallel_min_elements(mut self, parallel_min_elements: usize) -> Self {
        self.parallel_min_elements = parallel_min_elements;
        self
    }

    /// Control whether `Automatic` checks `HardwareArbiter` interactive GPU-yield state for
    /// background batch workloads (default `true`).
    #[must_use]
    #[inline]
    pub const fn with_respect_interactive_yield(mut self, respect: bool) -> Self {
        self.respect_interactive_yield = respect;
        self
    }

    /// Mark jobs submitted through this engine as interactive-priority (bypassing background
    /// batch GPU yield and using `DispatchOptions::interactive()`).
    #[must_use]
    #[inline]
    pub const fn with_interactive_priority(mut self, interactive: bool) -> Self {
        self.interactive_priority = interactive;
        self
    }

    /// Configured routing policy.
    #[must_use]
    #[inline]
    pub const fn policy(&self) -> AutoPolicy {
        self.policy
    }

    /// Configured minimum element count (`len * batch`) for `f32` GPU promotion under `Automatic`.
    #[must_use]
    #[inline]
    pub const fn gpu_min_elements(&self) -> usize {
        self.gpu_min_elements
    }

    /// Configured minimum element count (`len * batch`) for `f64` GPU promotion under `Automatic`.
    #[must_use]
    #[inline]
    pub const fn gpu_min_elements_f64(&self) -> usize {
        self.gpu_min_elements_f64
    }

    /// Whether `Automatic` / `PreferGpu` may route `f64` onto ~48-bit emulated double-single GPUs.
    #[must_use]
    #[inline]
    pub const fn allow_emulated_f64(&self) -> bool {
        self.allow_emulated_f64
    }

    /// Configured minimum element count for multi-core CPU `Parallel` promotion under `Automatic`.
    #[must_use]
    #[inline]
    pub const fn parallel_min_elements(&self) -> usize {
        self.parallel_min_elements
    }

    /// Return the active GPU backend label (`"metal"`, `"hip"`, or `"none"`) on this host.
    #[must_use]
    pub fn active_gpu_label() -> &'static str {
        if Self::metal_available() {
            "metal"
        } else if Self::hip_available() {
            "hip"
        } else {
            "none"
        }
    }

    /// Construct a [`SpectralEngine`] initialized from host-calibrated crossover thresholds
    /// stored inside `wisdom` (falling back to defaults if no matching hint is present).
    #[must_use]
    pub fn from_wisdom(wisdom: &FftWisdom) -> Self {
        let mut eng = Self::new();
        if let Some(hint) = wisdom.gpu_crossover()
            && hint.gpu_backend == Self::active_gpu_label()
        {
            eng.gpu_min_elements = hint.gpu_min_elements.max(1);
            eng.parallel_min_elements = hint.parallel_min_elements.max(1);
        }
        eng
    }

    /// Empirically calibrate CPU-vs-Parallel and CPU-vs-GPU crossover thresholds on the current
    /// host using representative batched 1D `f32` FFT workloads, persist the resulting
    /// [`GpuCrossoverHint`] into `wisdom`, and return the calibrated [`SpectralEngine`].
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if a benchmark plan fails to initialize or execute.
    pub fn calibrate(wisdom: &mut FftWisdom) -> Result<Self, AutoError> {
        const FFT_LEN: usize = 1024;
        const BATCHES: &[usize] = &[2, 4, 8, 16, 32, 64, 128];

        let cpu_eng = Self::with_policy(AutoPolicy::ForceCpu);
        let par_eng = Self::with_policy(AutoPolicy::ForceParallel);
        let gpu_label = Self::active_gpu_label();
        let gpu_eng = match gpu_label {
            "metal" => Some(Self::with_policy(AutoPolicy::ForceMetal)),
            "hip" => Some(Self::with_policy(AutoPolicy::ForceHip)),
            _ => None,
        };

        let cpu_plan = AutoFftPlan::<f32>::new(FFT_LEN, &cpu_eng)?;
        let par_plan = if cfg!(feature = "parallel") {
            Some(AutoFftPlan::<f32>::new(FFT_LEN, &par_eng)?)
        } else {
            None
        };
        let gpu_plan = match &gpu_eng {
            Some(eng) => Some(AutoFftPlan::<f32>::new(FFT_LEN, eng)?),
            None => None,
        };

        let time_batch = |plan: &AutoFftPlan<f32>, batch: usize| -> Result<u128, AutoError> {
            const SAMPLES: usize = 7;
            let mut buf = vec![Complex::new(0.25_f32, -0.125_f32); batch * FFT_LEN];

            // Two warm-up runs to stabilize caches and command pipelines.
            plan.forward_batch(&mut buf)?;
            plan.forward_batch(&mut buf)?;

            let mut timings = [0_u128; SAMPLES];
            for slot in &mut timings {
                let t0 = Instant::now();
                plan.forward_batch(&mut buf)?;
                *slot = t0.elapsed().as_nanos();
            }

            timings.sort_unstable();
            Ok(timings[SAMPLES / 2])
        };

        let mut parallel_min = Self::new().parallel_min_elements;
        let mut found_par = false;
        let mut gpu_min = Self::new().gpu_min_elements;
        let mut found_gpu = false;

        for &batch in BATCHES {
            let elems = batch * FFT_LEN;
            let t_cpu = time_batch(&cpu_plan, batch)?;
            let mut best_cpu = t_cpu;

            if let Some(ref pplan) = par_plan {
                let t_par = time_batch(pplan, batch)?;
                if !found_par && t_par < t_cpu {
                    parallel_min = elems;
                    found_par = true;
                }
                if t_par < best_cpu {
                    best_cpu = t_par;
                }
            }

            if let Some(ref gplan) = gpu_plan {
                let t_gpu = time_batch(gplan, batch)?;
                if !found_gpu && t_gpu < best_cpu {
                    gpu_min = elems;
                    found_gpu = true;
                }
            }
        }

        let max_elems = BATCHES[BATCHES.len() - 1] * FFT_LEN;

        if par_plan.is_some() && !found_par {
            parallel_min = max_elems;
        }

        if gpu_plan.is_some() && !found_gpu {
            gpu_min = max_elems;
        }

        wisdom.set_gpu_crossover(GpuCrossoverHint {
            gpu_backend: gpu_label.to_string(),
            gpu_min_elements: gpu_min,
            parallel_min_elements: parallel_min,
        });

        Ok(Self::new()
            .with_parallel_min_elements(parallel_min)
            .with_gpu_min_elements(gpu_min))
    }

    /// Probe all live, enabled backends available in the current process (respecting
    /// `CAULDRUN_DISABLE_METAL=1` and `CAULDRUN_DISABLE_HIP=1`).
    #[must_use]
    pub fn available_backends() -> Vec<AutoBackend> {
        let mut out = Vec::with_capacity(4);

        if Self::metal_available() {
            out.push(AutoBackend::Metal);
        }

        if Self::hip_available() {
            out.push(AutoBackend::Hip);
        }

        if cfg!(feature = "parallel") {
            out.push(AutoBackend::Parallel);
        }

        out.push(AutoBackend::Cpu);
        out
    }

    /// Returns `true` if the Apple Metal backend is compiled in, enabled by env, and live.
    #[must_use]
    pub fn metal_available() -> bool {
        #[cfg(feature = "metal")]
        {
            !metal_disabled_by_env() && MetalContext::global().is_some()
        }
        #[cfg(not(feature = "metal"))]
        {
            false
        }
    }

    /// Returns `true` if the AMD HIP backend is compiled in, enabled by env, and live.
    #[must_use]
    pub fn hip_available() -> bool {
        #[cfg(feature = "hip")]
        {
            !hip_disabled_by_env() && HipContext::global().is_some()
        }
        #[cfg(not(feature = "hip"))]
        {
            false
        }
    }

    fn gpu_yield_active(&self) -> bool {
        if !self.respect_interactive_yield || self.interactive_priority {
            return false;
        }

        #[cfg(feature = "parallel")]
        {
            HardwareArbiter::global().is_interactive_lease_active()
        }
        #[cfg(not(feature = "parallel"))]
        {
            false
        }
    }

    #[cfg(feature = "parallel")]
    fn dispatch_options(&self) -> DispatchOptions {
        if self.interactive_priority {
            DispatchOptions::interactive()
        } else {
            DispatchOptions::batch(100)
        }
    }

    fn hip_has_native_fp64() -> bool {
        #[cfg(feature = "hip")]
        {
            !hip_disabled_by_env()
                && HipContext::global().is_some_and(|c| {
                    c.fp64_preference() == crate::hip::HipFp64Preference::NativeFp64
                })
        }
        #[cfg(not(feature = "hip"))]
        {
            false
        }
    }

    /// Choose the best [`AutoBackend`] for an `f32`-precision workload touching approximately
    /// `work_elements` samples. For precision-aware selection (protecting `f64` from silent
    /// ~48-bit Metal double-single emulation unless opted in), use [`Self::select_backend_for`].
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if a `Force*` policy requests a backend that is
    /// not compiled in or has no live GPU device.
    pub fn select_backend(&self, work_elements: usize) -> Result<AutoBackend, AutoError> {
        self.select_backend_with_opts(work_elements, false, false)
    }

    /// Choose the best [`AutoBackend`] for scalar type `F` (`f32` or `f64`) touching approximately
    /// `work_elements` samples.
    ///
    /// Under [`AutoPolicy::Automatic`] and [`AutoPolicy::PreferGpu`], `f64` workloads stay on
    /// native IEEE-754 backends (CPU, Parallel, or native-FP64 HIP) unless
    /// [`Self::with_allow_emulated_f64`] is `true`. Explicit [`AutoPolicy::ForceMetal`] /
    /// [`AutoPolicy::ForceHip`] always honor the requested GPU.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if a `Force*` policy requests an unavailable
    /// backend.
    pub fn select_backend_for<F: AutoScalar>(
        &self,
        work_elements: usize,
    ) -> Result<AutoBackend, AutoError> {
        let is_f64 = core::any::TypeId::of::<F>() == core::any::TypeId::of::<f64>();
        self.select_backend_with_opts(work_elements, is_f64, false)
    }

    fn select_backend_excluding_metal<F: AutoScalar>(
        &self,
        work_elements: usize,
    ) -> Result<AutoBackend, AutoError> {
        let is_f64 = core::any::TypeId::of::<F>() == core::any::TypeId::of::<f64>();
        self.select_backend_with_opts(work_elements, is_f64, true)
    }

    fn select_backend_with_opts(
        &self,
        work_elements: usize,
        is_f64: bool,
        exclude_metal: bool,
    ) -> Result<AutoBackend, AutoError> {
        let metal_ok =
            !exclude_metal && Self::metal_available() && (!is_f64 || self.allow_emulated_f64);
        let hip_ok = Self::hip_available()
            && (!is_f64 || self.allow_emulated_f64 || Self::hip_has_native_fp64());

        match self.policy {
            AutoPolicy::ForceCpu => Ok(AutoBackend::Cpu),

            AutoPolicy::ForceParallel => {
                if cfg!(feature = "parallel") {
                    Ok(AutoBackend::Parallel)
                } else {
                    Err(AutoError::UnsupportedBackend {
                        message: "parallel feature is not enabled".into(),
                    })
                }
            }

            AutoPolicy::ForceMetal => {
                if !exclude_metal && Self::metal_available() {
                    Ok(AutoBackend::Metal)
                } else {
                    Err(AutoError::UnsupportedBackend {
                        message: "Metal GPU backend is unavailable or disabled".into(),
                    })
                }
            }

            AutoPolicy::ForceHip => {
                if Self::hip_available() {
                    Ok(AutoBackend::Hip)
                } else {
                    Err(AutoError::UnsupportedBackend {
                        message: "HIP GPU backend is unavailable or disabled".into(),
                    })
                }
            }

            AutoPolicy::PreferGpu => {
                if metal_ok {
                    Ok(AutoBackend::Metal)
                } else if hip_ok {
                    Ok(AutoBackend::Hip)
                } else if cfg!(feature = "parallel") && work_elements >= self.parallel_min_elements
                {
                    Ok(AutoBackend::Parallel)
                } else {
                    Ok(AutoBackend::Cpu)
                }
            }

            AutoPolicy::Automatic => {
                let gpu_min = if is_f64 {
                    self.gpu_min_elements_f64
                } else {
                    self.gpu_min_elements
                };
                let allow_gpu = work_elements >= gpu_min && !self.gpu_yield_active();

                if allow_gpu && metal_ok {
                    Ok(AutoBackend::Metal)
                } else if allow_gpu && hip_ok {
                    Ok(AutoBackend::Hip)
                } else if cfg!(feature = "parallel") && work_elements >= self.parallel_min_elements
                {
                    Ok(AutoBackend::Parallel)
                } else {
                    Ok(AutoBackend::Cpu)
                }
            }
        }
    }
}

// ============================================================================
// AutoDeviceBuffer: zero-copy resident buffer handle across Host / Metal / HIP
// ============================================================================

/// Resident memory buffer handle bridging host slices, Apple Silicon Unified-Memory
/// [`SharedMetalBuffer`]s, and AMD VRAM [`HipBuffer`]s for zero-copy multi-pass GPU chaining.
pub enum AutoDeviceBuffer {
    /// Host-resident raw byte buffer (used by `Cpu` and `Parallel` backends).
    Host(Vec<u8>),
    /// Apple Silicon Unified-Memory GPU buffer (zero-copy into `furrier-metal` plans).
    #[cfg(feature = "metal")]
    Metal(SharedMetalBuffer),
    /// AMD ROCm device-resident VRAM buffer (zero-copy into `furrier-hip` plans).
    #[cfg(feature = "hip")]
    Hip(HipBuffer),
}

impl fmt::Debug for AutoDeviceBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoDeviceBuffer")
            .field("backend", &self.backend())
            .field("logical_bytes", &self.logical_bytes())
            .finish()
    }
}

impl AutoDeviceBuffer {
    /// Construct a host-resident buffer initialized to zero bytes.
    #[must_use]
    pub fn new_host(bytes: usize) -> Self {
        Self::Host(vec![0u8; bytes])
    }

    /// Wrap an existing Apple Metal [`SharedMetalBuffer`] with zero copies.
    #[cfg(feature = "metal")]
    #[must_use]
    pub fn from_metal(buf: SharedMetalBuffer) -> Self {
        Self::Metal(buf)
    }

    /// Wrap an existing AMD HIP [`HipBuffer`] with zero copies.
    #[cfg(feature = "hip")]
    #[must_use]
    pub fn from_hip(buf: HipBuffer) -> Self {
        Self::Hip(buf)
    }

    /// Allocate a resident buffer sized for `count` complex elements of precision `F` on `backend`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if `backend` is unavailable, or the backend's
    /// allocation error.
    pub fn alloc_complex<F: AutoScalar>(
        backend: AutoBackend,
        count: usize,
    ) -> Result<Self, AutoError> {
        let len = count.max(1);
        match backend {
            AutoBackend::Cpu | AutoBackend::Parallel => {
                Ok(Self::Host(vec![0u8; len * size_of::<Complex<F>>()]))
            }
            #[cfg(feature = "metal")]
            AutoBackend::Metal => {
                let ctx = MetalContext::global().ok_or_else(|| AutoError::UnsupportedBackend {
                    message: "Metal device unavailable for AutoDeviceBuffer".into(),
                })?;
                let elem_bytes = if size_of::<F>() == 8 {
                    size_of::<[f32; 4]>()
                } else {
                    size_of::<[f32; 2]>()
                };
                let buf = ctx
                    .alloc_shared_bytes(len * elem_bytes)
                    .map_err(MetalFftError::from)?;
                Ok(Self::Metal(buf))
            }
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => Err(AutoError::UnsupportedBackend {
                message: "metal feature is not enabled".into(),
            }),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => {
                let ctx = HipContext::global().ok_or_else(|| AutoError::UnsupportedBackend {
                    message: "HIP device unavailable for AutoDeviceBuffer".into(),
                })?;
                let elem_bytes = size_of::<Complex<F>>().max(size_of::<[f32; 4]>());
                let buf = ctx
                    .alloc_device_bytes(len * elem_bytes)
                    .map_err(HipFftError::from)?;
                Ok(Self::Hip(buf))
            }
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => Err(AutoError::UnsupportedBackend {
                message: "hip feature is not enabled".into(),
            }),
        }
    }

    /// Allocate a resident buffer sized for `count` real elements of precision `F` on `backend`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if `backend` is unavailable, or the backend's
    /// allocation error.
    pub fn alloc_real<F: AutoScalar>(
        backend: AutoBackend,
        count: usize,
    ) -> Result<Self, AutoError> {
        let len = count.max(1);
        match backend {
            AutoBackend::Cpu | AutoBackend::Parallel => {
                Ok(Self::Host(vec![0u8; len * size_of::<F>()]))
            }
            #[cfg(feature = "metal")]
            AutoBackend::Metal => {
                let ctx = MetalContext::global().ok_or_else(|| AutoError::UnsupportedBackend {
                    message: "Metal device unavailable for AutoDeviceBuffer".into(),
                })?;
                let elem_bytes = if size_of::<F>() == 8 {
                    size_of::<[f32; 2]>()
                } else {
                    size_of::<f32>()
                };
                let buf = ctx
                    .alloc_shared_bytes(len * elem_bytes)
                    .map_err(MetalFftError::from)?;
                Ok(Self::Metal(buf))
            }
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => Err(AutoError::UnsupportedBackend {
                message: "metal feature is not enabled".into(),
            }),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => {
                let ctx = HipContext::global().ok_or_else(|| AutoError::UnsupportedBackend {
                    message: "HIP device unavailable for AutoDeviceBuffer".into(),
                })?;
                let buf = ctx
                    .alloc_device_bytes(len * size_of::<F>())
                    .map_err(HipFftError::from)?;
                Ok(Self::Hip(buf))
            }
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => Err(AutoError::UnsupportedBackend {
                message: "hip feature is not enabled".into(),
            }),
        }
    }

    /// Backend owning this buffer's storage.
    #[must_use]
    pub const fn backend(&self) -> AutoBackend {
        match self {
            Self::Host(_) => AutoBackend::Cpu,
            #[cfg(feature = "metal")]
            Self::Metal(_) => AutoBackend::Metal,
            #[cfg(feature = "hip")]
            Self::Hip(_) => AutoBackend::Hip,
        }
    }

    /// Logical capacity in bytes.
    #[must_use]
    pub fn logical_bytes(&self) -> usize {
        match self {
            Self::Host(v) => v.len(),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.logical_bytes(),
            #[cfg(feature = "hip")]
            Self::Hip(b) => b.logical_bytes(),
        }
    }

    /// Borrow the underlying [`SharedMetalBuffer`] if this buffer is Metal-resident.
    #[cfg(feature = "metal")]
    #[must_use]
    pub const fn as_metal(&self) -> Option<&SharedMetalBuffer> {
        match self {
            Self::Metal(b) => Some(b),
            _ => None,
        }
    }

    /// Mutably borrow the underlying [`SharedMetalBuffer`] if this buffer is Metal-resident.
    #[cfg(feature = "metal")]
    #[must_use]
    pub const fn as_metal_mut(&mut self) -> Option<&mut SharedMetalBuffer> {
        match self {
            Self::Metal(b) => Some(b),
            _ => None,
        }
    }

    /// Borrow the underlying [`HipBuffer`] if this buffer is HIP-resident.
    #[cfg(feature = "hip")]
    #[must_use]
    pub const fn as_hip(&self) -> Option<&HipBuffer> {
        match self {
            Self::Hip(b) => Some(b),
            _ => None,
        }
    }

    /// Mutably borrow the underlying [`HipBuffer`] if this buffer is HIP-resident.
    #[cfg(feature = "hip")]
    #[must_use]
    pub const fn as_hip_mut(&mut self) -> Option<&mut HipBuffer> {
        match self {
            Self::Hip(b) => Some(b),
            _ => None,
        }
    }
}

// ============================================================================
// AutoFftPlan<F>: Backend-neutral 1D / Batched Complex FFT
// ============================================================================

enum AutoFftInner<F: AutoScalar> {
    Cpu(FftPlan<F>),
    #[cfg(feature = "parallel")]
    Parallel(FftPlan<F>, DispatchOptions),
    #[cfg(feature = "metal")]
    Metal(MetalFftPlan<F>),
    #[cfg(feature = "hip")]
    Hip(HipFftPlan<F>),
}

/// Unified backend-neutral 1D and batched complex FFT plan routing seamlessly across Apple Metal,
/// AMD HIP, multi-core CPU (`cauldrun-scheduler`), and single-threaded SIMD CPU.
pub struct AutoFftPlan<F: AutoScalar> {
    len: usize,
    backend: AutoBackend,
    inner: AutoFftInner<F>,
}

impl<F: AutoScalar> fmt::Debug for AutoFftPlan<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoFftPlan")
            .field("len", &self.len)
            .field("backend", &self.backend)
            .finish()
    }
}

impl<F: AutoScalar> AutoFftPlan<F> {
    /// Construct a 1D complex FFT plan of length `len` using `engine` (assuming `batch_hint = 1`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `len == 0` or the selected backend fails to initialize.
    pub fn new(len: usize, engine: &SpectralEngine) -> Result<Self, AutoError> {
        Self::with_batch_hint(len, 1, engine)
    }

    /// Construct a 1D/batched complex FFT plan sized for `len * batch_hint` total elements.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `len == 0` or the selected backend fails to initialize.
    pub fn with_batch_hint(
        len: usize,
        batch_hint: usize,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        let work = len.saturating_mul(batch_hint.max(1));
        let backend = engine.select_backend_for::<F>(work)?;

        let inner = match backend {
            AutoBackend::Cpu => AutoFftInner::Cpu(FftPlan::<F>::new(len)?),
            #[cfg(feature = "parallel")]
            AutoBackend::Parallel => {
                AutoFftInner::Parallel(FftPlan::<F>::new(len)?, engine.dispatch_options())
            }
            #[cfg(not(feature = "parallel"))]
            AutoBackend::Parallel => unreachable!("validated by select_backend"),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => AutoFftInner::Metal(MetalFftPlan::<F>::new(len)?),
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => AutoFftInner::Hip(HipFftPlan::<F>::new(len)?),
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            len,
            backend,
            inner,
        })
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Active execution backend chosen for this plan.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Execute a single in-place forward 1D FFT (`data.len() == self.len()`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn forward_in_place(&self, data: &mut [Complex<F>]) -> Result<(), AutoError> {
        if data.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: data.len(),
            }
            .into());
        }
        self.forward_batch(data)
    }

    /// Execute a single in-place normalized (`1 / N`) inverse 1D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn inverse_normalized_in_place(&self, data: &mut [Complex<F>]) -> Result<(), AutoError> {
        if data.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: data.len(),
            }
            .into());
        }
        self.inverse_normalized_batch(data)
    }

    /// Execute a contiguous batch of in-place forward 1D FFTs (`data.len() % self.len() == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on batch length mismatch or backend execution failure.
    pub fn forward_batch(&self, data: &mut [Complex<F>]) -> Result<(), AutoError> {
        match &self.inner {
            AutoFftInner::Cpu(p) => {
                let mut ws = FftWorkspace::new();
                p.process_batch_with(data, Direction::Forward, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoFftInner::Parallel(p, opts) => {
                par_fft_batch(
                    WorkScheduler::global(),
                    p,
                    data,
                    Direction::Forward,
                    opts.clone(),
                )?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoFftInner::Metal(p) => {
                let mut ws = MetalWorkspace::with_context(p.context());
                p.process_batch_with(
                    data,
                    Direction::Forward,
                    Normalization::Unnormalized,
                    &mut ws,
                )?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoFftInner::Hip(p) => {
                p.forward_batch(data)?;
                Ok(())
            }
        }
    }

    /// Execute a contiguous batch of in-place normalized (`1 / N`) inverse 1D FFTs.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on batch length mismatch or backend execution failure.
    pub fn inverse_normalized_batch(&self, data: &mut [Complex<F>]) -> Result<(), AutoError> {
        match &self.inner {
            AutoFftInner::Cpu(p) => {
                let mut ws = FftWorkspace::new();
                p.inverse_normalized_batch_with(data, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoFftInner::Parallel(p, opts) => {
                par_ifft_normalized_batch(WorkScheduler::global(), p, data, opts.clone())?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoFftInner::Metal(p) => {
                let mut ws = MetalWorkspace::with_context(p.context());
                p.process_batch_with(data, Direction::Inverse, Normalization::Normalized, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoFftInner::Hip(p) => {
                p.inverse_normalized_batch(data)?;
                Ok(())
            }
        }
    }

    /// Execute `batch` transforms directly in place on a resident GPU [`AutoDeviceBuffer`]
    /// (Apple Metal UMA or AMD HIP VRAM) with **zero host RAM copies**.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if the buffer's backend does not match this
    /// plan's GPU backend, or the underlying GPU error on size mismatch / execution failure.
    pub fn process_device(
        &self,
        buf: &mut AutoDeviceBuffer,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
    ) -> Result<(), AutoError> {
        #[cfg(not(any(feature = "metal", feature = "hip")))]
        let _ = (batch, direction, normalization);

        match (&self.inner, buf) {
            #[cfg(feature = "metal")]
            (AutoFftInner::Metal(p), AutoDeviceBuffer::Metal(mbuf)) => {
                let sb = p.scratch_bytes(batch);
                let mut scratch = if sb > 0 {
                    Some(
                        p.context()
                            .alloc_shared_bytes(sb)
                            .map_err(MetalFftError::from)?,
                    )
                } else {
                    None
                };
                p.process_shared(mbuf, scratch.as_mut(), batch, direction, normalization)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            (AutoFftInner::Hip(p), AutoDeviceBuffer::Hip(hbuf)) => {
                let sb = p.scratch_bytes(batch);
                let mut scratch = if sb > 0 {
                    Some(
                        p.context()
                            .alloc_device_bytes(sb)
                            .map_err(HipFftError::from)?,
                    )
                } else {
                    None
                };
                let flight = p.context().create_flight().map_err(HipFftError::from)?;
                p.process_device(
                    hbuf,
                    scratch.as_mut(),
                    batch,
                    direction,
                    normalization,
                    &flight,
                )?;
                Ok(())
            }
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoFftPlan::process_device requires matching GPU plan ({:?}) and GPU buffer",
                    self.backend
                ),
            }),
        }
    }
}

// ============================================================================
// AutoRfftPlan<F>: Backend-neutral 1D / Batched Real-to-Complex FFT
// ============================================================================

enum AutoRfftInner<F: AutoScalar> {
    Cpu(RfftPlan<F>),
    #[cfg(feature = "parallel")]
    Parallel(RfftPlan<F>, DispatchOptions),
    #[cfg(feature = "metal")]
    Metal(MetalRfftPlan<F>),
    #[cfg(feature = "hip")]
    Hip(HipRfftPlan<F>),
}

/// Unified backend-neutral 1D and batched real-to-complex FFT plan.
pub struct AutoRfftPlan<F: AutoScalar> {
    len: usize,
    backend: AutoBackend,
    inner: AutoRfftInner<F>,
}

impl<F: AutoScalar> fmt::Debug for AutoRfftPlan<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoRfftPlan")
            .field("len", &self.len)
            .field("backend", &self.backend)
            .finish()
    }
}

impl<F: AutoScalar> AutoRfftPlan<F> {
    /// Construct a real FFT plan of length `len` using `engine` (`batch_hint = 1`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `len == 0` or the selected backend fails to initialize.
    pub fn new(len: usize, engine: &SpectralEngine) -> Result<Self, AutoError> {
        Self::with_batch_hint(len, 1, engine)
    }

    /// Construct a real FFT plan sized for `len * batch_hint` total real samples.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `len == 0` or the selected backend fails to initialize.
    pub fn with_batch_hint(
        len: usize,
        batch_hint: usize,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        let work = len.saturating_mul(batch_hint.max(1));
        let backend = engine.select_backend_for::<F>(work)?;

        let inner = match backend {
            AutoBackend::Cpu => AutoRfftInner::Cpu(RfftPlan::<F>::new(len)?),
            #[cfg(feature = "parallel")]
            AutoBackend::Parallel => {
                AutoRfftInner::Parallel(RfftPlan::<F>::new(len)?, engine.dispatch_options())
            }
            #[cfg(not(feature = "parallel"))]
            AutoBackend::Parallel => unreachable!("validated by select_backend"),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => AutoRfftInner::Metal(MetalRfftPlan::<F>::new(len)?),
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => AutoRfftInner::Hip(HipRfftPlan::<F>::new(len)?),
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            len,
            backend,
            inner,
        })
    }

    /// Real signal length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Complex Hermitian half-spectrum length `N / 2 + 1`.
    #[must_use]
    #[inline]
    pub const fn spectrum_len(&self) -> usize {
        self.len / 2 + 1
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Execute a single forward RFFT returning `N / 2 + 1` complex bins.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn forward(&self, input: &[F]) -> Result<Vec<Complex<F>>, AutoError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            }
            .into());
        }
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.spectrum_len()];
        self.forward_batch(input, &mut out)?;
        Ok(out)
    }

    /// Execute a single normalized (`1 / N`) inverse IRFFT returning `N` real samples.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn inverse_normalized(&self, spectrum: &[Complex<F>]) -> Result<Vec<F>, AutoError> {
        if spectrum.len() != self.spectrum_len() {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len(),
                actual: spectrum.len(),
            }
            .into());
        }
        let mut out = vec![F::ZERO; self.len];
        self.inverse_normalized_batch(spectrum, &mut out)?;
        Ok(out)
    }

    /// Execute a contiguous batch of forward RFFTs (`input`: `batch * N` -> `output`: `batch * (N/2 + 1)`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn forward_batch(&self, input: &[F], output: &mut [Complex<F>]) -> Result<(), AutoError> {
        match &self.inner {
            AutoRfftInner::Cpu(p) => {
                let mut ws = FftWorkspace::new();
                p.forward_batch_with(input, output, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoRfftInner::Parallel(p, opts) => {
                par_rfft_batch(WorkScheduler::global(), p, input, output, opts.clone())?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoRfftInner::Metal(p) => {
                let mut ws = MetalWorkspace::with_context(p.context());
                p.forward_batch_with(input, output, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoRfftInner::Hip(p) => {
                let mut ws = HipWorkspace::with_context(p.context())?;
                p.forward_batch_with(input, output, &mut ws)?;
                Ok(())
            }
        }
    }

    /// Execute a contiguous batch of normalized (`1 / N`) inverse IRFFTs.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn inverse_normalized_batch(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
    ) -> Result<(), AutoError> {
        match &self.inner {
            AutoRfftInner::Cpu(p) => {
                let mut ws = FftWorkspace::new();
                p.inverse_batch_with(spectrum, output, Normalization::Normalized, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoRfftInner::Parallel(p, opts) => {
                par_irfft_batch(
                    WorkScheduler::global(),
                    p,
                    spectrum,
                    output,
                    Normalization::Normalized,
                    opts.clone(),
                )?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoRfftInner::Metal(p) => {
                let mut ws = MetalWorkspace::with_context(p.context());
                p.inverse_batch_with(spectrum, output, Normalization::Normalized, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoRfftInner::Hip(p) => {
                let mut ws = HipWorkspace::with_context(p.context())?;
                p.inverse_normalized_batch_with(spectrum, output, &mut ws)?;
                Ok(())
            }
        }
    }

    /// Execute `batch` forward real-to-complex FFTs directly on resident GPU [`AutoDeviceBuffer`]s
    /// with **zero host RAM copies**.
    ///
    /// `real_work` may be overwritten in place as working storage during GPU execution.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if the buffer backends do not match this plan's
    /// GPU backend, or the underlying GPU error on size mismatch / execution failure.
    pub fn forward_device(
        &self,
        real_work: &mut AutoDeviceBuffer,
        spectrum: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "metal"))]
        let _ = batch;

        match (&self.inner, real_work, spectrum) {
            #[cfg(feature = "metal")]
            (
                AutoRfftInner::Metal(p),
                AutoDeviceBuffer::Metal(rbuf),
                AutoDeviceBuffer::Metal(sbuf),
            ) => {
                let sb = p.scratch_bytes(batch);
                let mut scratch = if sb > 0 {
                    Some(
                        p.context()
                            .alloc_shared_bytes(sb)
                            .map_err(MetalFftError::from)?,
                    )
                } else {
                    None
                };
                p.forward_shared(rbuf, sbuf, scratch.as_mut(), batch)?;
                Ok(())
            }
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoRfftPlan::forward_device requires matching GPU plan ({:?}) and GPU buffers",
                    self.backend
                ),
            }),
        }
    }

    /// Execute `batch` normalized (`1 / N`) inverse complex-to-real FFTs directly on resident GPU
    /// [`AutoDeviceBuffer`]s with **zero host RAM copies**.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if the buffer backends do not match this plan's
    /// GPU backend, or the underlying GPU error on size mismatch / execution failure.
    pub fn inverse_normalized_device(
        &self,
        spectrum: &AutoDeviceBuffer,
        real_out: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "metal"))]
        let _ = batch;

        match (&self.inner, spectrum, real_out) {
            #[cfg(feature = "metal")]
            (
                AutoRfftInner::Metal(p),
                AutoDeviceBuffer::Metal(sbuf),
                AutoDeviceBuffer::Metal(rbuf),
            ) => {
                let sb = p.scratch_bytes(batch);
                let mut scratch = if sb > 0 {
                    Some(
                        p.context()
                            .alloc_shared_bytes(sb)
                            .map_err(MetalFftError::from)?,
                    )
                } else {
                    None
                };
                p.inverse_shared(
                    sbuf,
                    rbuf,
                    scratch.as_mut(),
                    batch,
                    Normalization::Normalized,
                )?;
                Ok(())
            }
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoRfftPlan::inverse_normalized_device requires matching GPU plan ({:?}) and GPU buffers",
                    self.backend
                ),
            }),
        }
    }
}

// ============================================================================
// AutoNufftPlan1D<F>: Backend-neutral 1D Non-Uniform FFT (Types 1 & 2)
// ============================================================================

enum AutoNufftInner<F: AutoScalar> {
    Cpu(NufftPlan1D<F>),
    #[cfg(feature = "parallel")]
    Parallel(NufftPlan1D<F>, DispatchOptions),
    #[cfg(feature = "metal")]
    Metal(MetalNufftPlan1D<F>),
    #[cfg(feature = "hip")]
    Hip(HipNufftPlan1D<F>, HipNufftPlan1D<F>),
}

/// Unified backend-neutral 1D Non-Uniform FFT plan supporting Type-1 (`NU -> U`) and Type-2
/// (`U -> NU`) transforms across Apple Metal, AMD HIP, multi-core CPU, and SIMD CPU.
pub struct AutoNufftPlan1D<F: AutoScalar> {
    num_modes: usize,
    backend: AutoBackend,
    inner: AutoNufftInner<F>,
}

impl<F: AutoScalar> fmt::Debug for AutoNufftPlan1D<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoNufftPlan1D")
            .field("num_modes", &self.num_modes)
            .field("backend", &self.backend)
            .finish()
    }
}

impl<F: AutoScalar> AutoNufftPlan1D<F> {
    /// Construct a 1D NUFFT plan for `num_modes` centered modes using `engine` (`points_hint = num_modes`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `num_modes == 0`, `options` is invalid, or backend setup fails.
    pub fn new(
        num_modes: usize,
        options: NufftOptions,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        Self::with_points_hint(num_modes, num_modes, options, engine)
    }

    /// Construct a 1D NUFFT plan sized for `points_hint` non-uniform samples.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `num_modes == 0`, `options` is invalid, or backend setup fails.
    pub fn with_points_hint(
        num_modes: usize,
        points_hint: usize,
        options: NufftOptions,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        let work = num_modes.max(points_hint);
        let backend = engine.select_backend_for::<F>(work)?;

        let inner = match backend {
            AutoBackend::Cpu => AutoNufftInner::Cpu(NufftPlan1D::<F>::new(num_modes, options)?),
            #[cfg(feature = "parallel")]
            AutoBackend::Parallel => AutoNufftInner::Parallel(
                NufftPlan1D::<F>::new(num_modes, options)?,
                engine.dispatch_options(),
            ),
            #[cfg(not(feature = "parallel"))]
            AutoBackend::Parallel => unreachable!("validated by select_backend"),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => {
                AutoNufftInner::Metal(MetalNufftPlan1D::<F>::new(num_modes, options)?)
            }
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => {
                let fwd = HipNufftPlan1D::<F>::new(num_modes, -1)?;
                let inv = HipNufftPlan1D::<F>::new(num_modes, 1)?;
                AutoNufftInner::Hip(fwd, inv)
            }
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            num_modes,
            backend,
            inner,
        })
    }

    /// Number of centered uniform Fourier modes.
    #[must_use]
    #[inline]
    pub const fn num_modes(&self) -> usize {
        self.num_modes
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Execute 1D Type-1 NUFFT (non-uniform points `x` in `[-pi, pi)` -> `num_modes` uniform modes).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on mismatched lengths or backend error.
    pub fn type1(
        &self,
        x: &[F],
        strengths: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, AutoError> {
        let mut modes = vec![Complex::new(F::ZERO, F::ZERO); self.num_modes];

        match &self.inner {
            AutoNufftInner::Cpu(p) => {
                let mut ws = FftWorkspace::new();
                p.type1_with(x, strengths, &mut modes, direction, &mut ws)?;
            }
            #[cfg(feature = "parallel")]
            AutoNufftInner::Parallel(p, opts) => {
                par_nufft_1d_type1(
                    WorkScheduler::global(),
                    p,
                    x,
                    strengths,
                    &mut modes,
                    direction,
                    opts.clone(),
                )?;
            }
            #[cfg(feature = "metal")]
            AutoNufftInner::Metal(p) => {
                let mut ws = MetalWorkspace::with_context(p.context());
                p.type1_with(x, strengths, &mut modes, direction, &mut ws)?;
            }
            #[cfg(feature = "hip")]
            AutoNufftInner::Hip(fwd, inv) => {
                let x64: Vec<f64> = x.iter().map(|v| v.to_f64()).collect();
                let plan = if direction == Direction::Forward {
                    fwd
                } else {
                    inv
                };
                let mut ws = HipWorkspace::with_context(plan.context())?;
                plan.type1_with(&x64, strengths, &mut modes, &mut ws)?;
            }
        }

        Ok(modes)
    }

    /// Execute 1D Type-2 NUFFT (`num_modes` uniform modes -> non-uniform evaluation targets `x`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on mismatched lengths or backend error.
    pub fn type2(
        &self,
        x: &[F],
        modes: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, AutoError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); x.len()];

        match &self.inner {
            AutoNufftInner::Cpu(p) => {
                let mut ws = FftWorkspace::new();
                p.type2_with(x, modes, &mut out, direction, &mut ws)?;
            }
            #[cfg(feature = "parallel")]
            AutoNufftInner::Parallel(p, opts) => {
                par_nufft_1d_type2(
                    WorkScheduler::global(),
                    p,
                    x,
                    modes,
                    &mut out,
                    direction,
                    opts.clone(),
                )?;
            }
            #[cfg(feature = "metal")]
            AutoNufftInner::Metal(p) => {
                let mut ws = MetalWorkspace::with_context(p.context());
                p.type2_with(x, modes, &mut out, direction, &mut ws)?;
            }
            #[cfg(feature = "hip")]
            AutoNufftInner::Hip(fwd, inv) => {
                let x64: Vec<f64> = x.iter().map(|v| v.to_f64()).collect();
                let plan = if direction == Direction::Forward {
                    fwd
                } else {
                    inv
                };
                let mut ws = HipWorkspace::with_context(plan.context())?;
                plan.type2_with(modes, &x64, &mut out, &mut ws)?;
            }
        }

        Ok(out)
    }

    /// Execute 1D Type-1 NUFFT writing modes directly into a resident GPU [`AutoDeviceBuffer`]
    /// (`strengths` -> `modes_out`) with zero host download of spectral modes.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan and buffer backends do not match, or
    /// the underlying GPU error.
    pub fn type1_device(
        &self,
        x: &[F],
        strengths: &AutoDeviceBuffer,
        modes_out: &mut AutoDeviceBuffer,
        direction: Direction,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "metal"))]
        let _ = (x, direction);

        match (&self.inner, strengths, modes_out) {
            #[cfg(feature = "metal")]
            (
                AutoNufftInner::Metal(p),
                AutoDeviceBuffer::Metal(sbuf),
                AutoDeviceBuffer::Metal(mbuf),
            ) => {
                p.type1_shared(x, sbuf, mbuf, direction)?;
                Ok(())
            }
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoNufftPlan1D::type1_device requires matching GPU plan ({:?}) and GPU buffers",
                    self.backend
                ),
            }),
        }
    }

    /// Execute 1D Type-2 NUFFT directly between resident GPU [`AutoDeviceBuffer`]s
    /// (`modes` -> `out`) with zero host copies of spectral modes or evaluations.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan and buffer backends do not match, or
    /// the underlying GPU error.
    pub fn type2_device(
        &self,
        x: &[F],
        modes: &AutoDeviceBuffer,
        out: &mut AutoDeviceBuffer,
        direction: Direction,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "metal"))]
        let _ = (x, direction);

        match (&self.inner, modes, out) {
            #[cfg(feature = "metal")]
            (
                AutoNufftInner::Metal(p),
                AutoDeviceBuffer::Metal(mbuf),
                AutoDeviceBuffer::Metal(obuf),
            ) => {
                p.type2_shared(x, mbuf, obuf, direction)?;
                Ok(())
            }
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoNufftPlan1D::type2_device requires matching GPU plan ({:?}) and GPU buffers",
                    self.backend
                ),
            }),
        }
    }
}

// ============================================================================
// AutoTorusPlan<F>: Backend-neutral Multi-Tone Harmonic Balance Real Torus
// ============================================================================

#[cfg(feature = "spectral")]
enum AutoTorusInner<F: AutoScalar> {
    Cpu(RealTorusPlanNd<F>),
    #[cfg(feature = "parallel")]
    Parallel(RealTorusPlanNd<F>, DispatchOptions),
    #[cfg(feature = "metal")]
    Metal(MetalTorusPlanNd<F>),
    #[cfg(feature = "hip")]
    Hip(HipTorusPlanNd<F>),
}

/// Unified backend-neutral multi-tone Harmonic Balance real torus plan (`RealTorusPlanNd` /
/// `par_torus_nd_*` / `MetalTorusPlanNd` / `HipTorusPlanNd`).
#[cfg(feature = "spectral")]
pub struct AutoTorusPlan<F: AutoScalar> {
    num_tones: usize,
    num_samples: usize,
    backend: AutoBackend,
    inner: AutoTorusInner<F>,
}

#[cfg(feature = "spectral")]
impl<F: AutoScalar> fmt::Debug for AutoTorusPlan<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoTorusPlan")
            .field("num_tones", &self.num_tones)
            .field("num_samples", &self.num_samples)
            .field("backend", &self.backend)
            .finish()
    }
}

#[cfg(feature = "spectral")]
impl<F: AutoScalar> AutoTorusPlan<F> {
    /// Construct a multi-tone real torus plan using `engine` (`batch_hint = 1`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `config` is invalid or the chosen backend fails to initialize.
    pub fn new(config: TorusConfigNd, engine: &SpectralEngine) -> Result<Self, AutoError> {
        Self::with_batch_hint(config, 1, engine)
    }

    /// Construct a multi-tone real torus plan sized for `batch_hint` simultaneous HB circuit nodes.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `config` is invalid or the chosen backend fails to initialize.
    pub fn with_batch_hint(
        config: TorusConfigNd,
        batch_hint: usize,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        let est_samples: usize = config
            .harmonics
            .iter()
            .map(|&h| config.oversample.saturating_mul(2 * h + 1).max(4))
            .fold(1usize, usize::saturating_mul);
        let work = est_samples.saturating_mul(batch_hint.max(1));

        // MetalTorusPlanNd supports 1..=3 dimensions; fall back cleanly for D >= 4 unless forced.
        let mut backend = engine.select_backend_for::<F>(work)?;
        if backend == AutoBackend::Metal && config.freqs_hz.len() > 3 {
            if engine.policy() == AutoPolicy::ForceMetal {
                return Err(AutoError::UnsupportedBackend {
                    message: "MetalTorusPlanNd supports 1..=3 tones".into(),
                });
            }
            backend = engine.select_backend_excluding_metal::<F>(work)?;
        }

        match backend {
            AutoBackend::Cpu => {
                let p = RealTorusPlanNd::<F>::new(config)?;
                Ok(Self {
                    num_tones: p.num_tones(),
                    num_samples: p.num_samples(),
                    backend,
                    inner: AutoTorusInner::Cpu(p),
                })
            }
            #[cfg(feature = "parallel")]
            AutoBackend::Parallel => {
                let p = RealTorusPlanNd::<F>::new(config)?;
                Ok(Self {
                    num_tones: p.num_tones(),
                    num_samples: p.num_samples(),
                    backend,
                    inner: AutoTorusInner::Parallel(p, engine.dispatch_options()),
                })
            }
            #[cfg(not(feature = "parallel"))]
            AutoBackend::Parallel => unreachable!("validated by select_backend"),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => {
                let trunc = match config.truncation {
                    TorusTruncation::Box => MetalTorusTruncation::Box,
                    TorusTruncation::Diamond => MetalTorusTruncation::Diamond,
                };
                let p = MetalTorusPlanNd::<F>::new(
                    &config.freqs_hz,
                    &config.harmonics,
                    trunc,
                    config.oversample,
                )?;
                Ok(Self {
                    num_tones: p.num_tones(),
                    num_samples: p.num_samples(),
                    backend,
                    inner: AutoTorusInner::Metal(p),
                })
            }
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => {
                let p = HipTorusPlanNd::<F>::new(config)?;
                Ok(Self {
                    num_tones: p.num_tones(),
                    num_samples: p.num_samples(),
                    backend,
                    inner: AutoTorusInner::Hip(p),
                })
            }
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        }
    }

    /// Number of canonical non-negative complex tones.
    #[must_use]
    #[inline]
    pub const fn num_tones(&self) -> usize {
        self.num_tones
    }

    /// Total time-domain collocation sample count.
    #[must_use]
    #[inline]
    pub const fn num_samples(&self) -> usize {
        self.num_samples
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Synthesize a single real torus waveform from canonical spectrum `spec`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn ifft_real(&self, spec: &[Complex<F>]) -> Result<Vec<F>, AutoError> {
        let mut out = vec![F::ZERO; self.num_samples];
        self.ifft_real_batch(spec, &mut out)?;
        Ok(out)
    }

    /// Analyze a single real torus waveform into canonical spectrum `spec`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn fft_real(&self, samples: &[F]) -> Result<Vec<Complex<F>>, AutoError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.num_tones];
        self.fft_real_batch(samples, &mut out)?;
        Ok(out)
    }

    /// Batched torus synthesis (`specs`: `batch * num_tones` -> `samples_out`: `batch * num_samples`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on batch mismatch or backend error.
    pub fn ifft_real_batch(
        &self,
        specs: &[Complex<F>],
        samples_out: &mut [F],
    ) -> Result<(), AutoError> {
        if !specs.len().is_multiple_of(self.num_tones) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.num_tones,
                actual: specs.len(),
            }
            .into());
        }

        let batch = specs.len() / self.num_tones;
        let expected_out = batch
            .checked_mul(self.num_samples)
            .ok_or(FftError::SizeOverflow)?;

        if samples_out.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: samples_out.len(),
            }
            .into());
        }

        match &self.inner {
            AutoTorusInner::Cpu(p) => {
                let mut ws = FftWorkspace::new();
                for (s, x) in specs
                    .chunks_exact(self.num_tones)
                    .zip(samples_out.chunks_exact_mut(self.num_samples))
                {
                    p.ifft_real_with(s, x, &mut ws)?;
                }
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoTorusInner::Parallel(p, opts) => {
                par_torus_nd_ifft_batch(
                    WorkScheduler::global(),
                    p,
                    specs,
                    samples_out,
                    opts.clone(),
                )?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoTorusInner::Metal(p) => {
                let mut ws = MetalWorkspace::with_context(p.context());
                p.ifft_real_batch_with(specs, samples_out, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoTorusInner::Hip(p) => {
                let mut ws = HipWorkspace::with_context(p.context())?;
                p.ifft_real_batch_with(specs, samples_out, &mut ws)?;
                Ok(())
            }
        }
    }

    /// Batched torus analysis (`samples`: `batch * num_samples` -> `specs_out`: `batch * num_tones`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on batch mismatch or backend error.
    pub fn fft_real_batch(
        &self,
        samples: &[F],
        specs_out: &mut [Complex<F>],
    ) -> Result<(), AutoError> {
        if !samples.len().is_multiple_of(self.num_samples) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.num_samples,
                actual: samples.len(),
            }
            .into());
        }

        let batch = samples.len() / self.num_samples;
        let expected_out = batch
            .checked_mul(self.num_tones)
            .ok_or(FftError::SizeOverflow)?;

        if specs_out.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: specs_out.len(),
            }
            .into());
        }

        match &self.inner {
            AutoTorusInner::Cpu(p) => {
                let mut ws = FftWorkspace::new();
                for (x, s) in samples
                    .chunks_exact(self.num_samples)
                    .zip(specs_out.chunks_exact_mut(self.num_tones))
                {
                    p.fft_real_with(x, s, &mut ws)?;
                }
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoTorusInner::Parallel(p, opts) => {
                par_torus_nd_fft_batch(
                    WorkScheduler::global(),
                    p,
                    samples,
                    specs_out,
                    opts.clone(),
                )?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoTorusInner::Metal(p) => {
                let mut ws = MetalWorkspace::with_context(p.context());
                p.fft_real_batch_with(samples, specs_out, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoTorusInner::Hip(p) => {
                let mut ws = HipWorkspace::with_context(p.context())?;
                p.fft_real_batch_with(samples, specs_out, &mut ws)?;
                Ok(())
            }
        }
    }

    /// Execute `batch` torus syntheses (`spec -> real_out`) directly on resident GPU
    /// [`AutoDeviceBuffer`]s with **zero host RAM copies**.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan and buffer backends do not match, or
    /// the underlying GPU error on size mismatch / execution failure.
    pub fn ifft_real_device(
        &self,
        spec: &AutoDeviceBuffer,
        real_out: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "metal"))]
        let _ = batch;

        match (&self.inner, spec, real_out) {
            #[cfg(feature = "metal")]
            (
                AutoTorusInner::Metal(p),
                AutoDeviceBuffer::Metal(sbuf),
                AutoDeviceBuffer::Metal(rbuf),
            ) => {
                let sb = p.scratch_bytes(batch).max(16);
                let mut scratch = p
                    .context()
                    .alloc_shared_bytes(sb)
                    .map_err(MetalFftError::from)?;
                p.ifft_real_shared(sbuf, rbuf, &mut scratch, batch)?;
                Ok(())
            }
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoTorusPlan::ifft_real_device requires matching GPU plan ({:?}) and GPU buffers",
                    self.backend
                ),
            }),
        }
    }

    /// Execute `batch` torus analyses (`samples_work -> spec_out`) directly on resident GPU
    /// [`AutoDeviceBuffer`]s with **zero host RAM copies**.
    ///
    /// `samples_work` may be overwritten in place as working storage during GPU execution.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan and buffer backends do not match, or
    /// the underlying GPU error on size mismatch / execution failure.
    pub fn fft_real_device(
        &self,
        samples_work: &mut AutoDeviceBuffer,
        spec_out: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "metal"))]
        let _ = batch;

        match (&self.inner, samples_work, spec_out) {
            #[cfg(feature = "metal")]
            (
                AutoTorusInner::Metal(p),
                AutoDeviceBuffer::Metal(rbuf),
                AutoDeviceBuffer::Metal(sbuf),
            ) => {
                let sb = p.scratch_bytes(batch).max(16);
                let mut scratch = p
                    .context()
                    .alloc_shared_bytes(sb)
                    .map_err(MetalFftError::from)?;
                p.fft_real_shared(rbuf, sbuf, &mut scratch, batch)?;
                Ok(())
            }
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoTorusPlan::fft_real_device requires matching GPU plan ({:?}) and GPU buffers",
                    self.backend
                ),
            }),
        }
    }
}

// ============================================================================
// AutoApftPlan: Backend-neutral Diamond/HC Multi-Tone APFT
// ============================================================================

#[cfg(feature = "spectral")]
enum AutoApftBackendPlan {
    Cpu,
    #[cfg(feature = "metal")]
    Metal(MetalApftPlan<f64>),
    #[cfg(feature = "hip")]
    Hip(HipApftPlan<f64>),
}

/// Unified backend-neutral diamond / hyperbolic-cross multi-tone Almost-Periodic Fourier
/// Transform (`APFT`) plan routing across CPU [`ApftPlan`], Apple Silicon [`MetalApftPlan`],
/// and AMD ROCm [`HipApftPlan`].
#[cfg(feature = "spectral")]
pub struct AutoApftPlan {
    cpu: ApftPlan,
    backend: AutoBackend,
    gpu: AutoApftBackendPlan,
}

#[cfg(feature = "spectral")]
impl fmt::Debug for AutoApftPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoApftPlan")
            .field("num_tones", &self.cpu.num_tones())
            .field("num_samples", &self.cpu.num_samples())
            .field("condition_number", &self.cpu.condition_number())
            .field("backend", &self.backend)
            .finish()
    }
}

#[cfg(feature = "spectral")]
impl AutoApftPlan {
    /// Construct a conditioned multi-tone `AutoApftPlan` using `engine` (`batch_hint = 1`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `config` is invalid or the chosen backend fails to initialize.
    pub fn new(config: ApftConfig, engine: &SpectralEngine) -> Result<Self, AutoError> {
        Self::with_batch_hint(config, 1, engine)
    }

    /// Construct a conditioned multi-tone `AutoApftPlan` sized for `batch_hint` HB/QPSS nodes.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `config` is invalid or the chosen backend fails to initialize.
    pub fn with_batch_hint(
        config: ApftConfig,
        batch_hint: usize,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        let cpu = ApftPlan::new(config)?;
        let work = cpu
            .num_samples()
            .saturating_mul(cpu.num_real_coeffs())
            .saturating_mul(batch_hint.max(1));

        let mut backend = engine.select_backend_for::<f64>(work)?;
        if backend == AutoBackend::Parallel {
            if engine.policy() == AutoPolicy::ForceParallel {
                return Err(AutoError::UnsupportedBackend {
                    message: "AutoApftPlan does not yet implement the Parallel backend".into(),
                });
            }
            backend = AutoBackend::Cpu;
        }

        let gpu = match backend {
            AutoBackend::Cpu | AutoBackend::Parallel => AutoApftBackendPlan::Cpu,
            #[cfg(feature = "metal")]
            AutoBackend::Metal => {
                let ctx = MetalContext::global().ok_or_else(|| AutoError::UnsupportedBackend {
                    message: "Metal context unavailable for AutoApftPlan".into(),
                })?;
                let plan = MetalApftPlan::<f64>::new(
                    ctx,
                    cpu.num_tones(),
                    cpu.num_samples(),
                    cpu.inverse_matrix(),
                    cpu.forward_matrix(),
                )?;
                AutoApftBackendPlan::Metal(plan)
            }
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => {
                let plan = HipApftPlan::<f64>::from_sample_times(
                    cpu.freqs_hz(),
                    cpu.sample_times(),
                    HipFftPrecision::Auto,
                )?;
                AutoApftBackendPlan::Hip(plan)
            }
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self { cpu, backend, gpu })
    }

    /// Borrow the underlying CPU [`ApftPlan`] (for tone metadata, aliasing diagnostics, and `d/dt`).
    #[must_use]
    #[inline]
    pub const fn cpu_plan(&self) -> &ApftPlan {
        &self.cpu
    }

    /// Number of canonical non-negative complex tones `H`.
    #[must_use]
    #[inline]
    pub fn num_tones(&self) -> usize {
        self.cpu.num_tones()
    }

    /// Number of collocation time samples `N_s`.
    #[must_use]
    #[inline]
    pub fn num_samples(&self) -> usize {
        self.cpu.num_samples()
    }

    /// Spectral condition number `κ(Γ)`.
    #[must_use]
    #[inline]
    pub const fn condition_number(&self) -> f64 {
        self.cpu.condition_number()
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Synthesize a single real waveform from canonical spectrum `spec`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn freq_to_time(&self, spec: &[Complex64]) -> Result<Vec<f64>, AutoError> {
        let mut out = vec![0.0_f64; self.num_samples()];
        self.freq_to_time_batch(spec, &mut out)?;
        Ok(out)
    }

    /// Analyze a single real waveform into canonical spectrum `spec`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn time_to_freq(&self, samples: &[f64]) -> Result<Vec<Complex64>, AutoError> {
        let mut out = vec![Complex64::ZERO; self.num_tones()];
        self.time_to_freq_batch(samples, &mut out)?;
        Ok(out)
    }

    /// Execute batched APFT synthesis (`spectra`: `batch * H` -> `samples`: `batch * N_s`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on batch mismatch or backend error.
    pub fn freq_to_time_batch(
        &self,
        spectra: &[Complex64],
        samples: &mut [f64],
    ) -> Result<(), AutoError> {
        let h = self.num_tones();
        if !spectra.len().is_multiple_of(h) {
            return Err(FftError::BatchLengthMismatch {
                stride: h,
                actual: spectra.len(),
            }
            .into());
        }
        let _batch = spectra.len() / h;

        match &self.gpu {
            AutoApftBackendPlan::Cpu => {
                let mut ws = FftWorkspace::new();
                self.cpu
                    .freq_to_time_batch_with(spectra, samples, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoApftBackendPlan::Metal(p) => {
                let mut ws = MetalWorkspace::with_context(p.context());
                p.freq_to_time_batch(spectra, samples, _batch, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoApftBackendPlan::Hip(p) => {
                let mut ws = HipWorkspace::with_context(p.context())?;
                p.inverse_real_batch_with(spectra, samples, &mut ws)?;
                Ok(())
            }
        }
    }

    /// Execute batched APFT analysis (`samples`: `batch * N_s` -> `spectra`: `batch * H`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on batch mismatch or backend error.
    pub fn time_to_freq_batch(
        &self,
        samples: &[f64],
        spectra: &mut [Complex64],
    ) -> Result<(), AutoError> {
        let ns = self.num_samples();
        if !samples.len().is_multiple_of(ns) {
            return Err(FftError::BatchLengthMismatch {
                stride: ns,
                actual: samples.len(),
            }
            .into());
        }
        let _batch = samples.len() / ns;

        match &self.gpu {
            AutoApftBackendPlan::Cpu => {
                let mut ws = FftWorkspace::new();
                self.cpu
                    .time_to_freq_batch_with(samples, spectra, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoApftBackendPlan::Metal(p) => {
                let mut ws = MetalWorkspace::with_context(p.context());
                p.time_to_freq_batch(samples, spectra, _batch, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoApftBackendPlan::Hip(p) => {
                let mut ws = HipWorkspace::with_context(p.context())?;
                p.forward_real_batch_with(samples, spectra, &mut ws)?;
                Ok(())
            }
        }
    }

    /// Execute batched APFT synthesis directly on resident GPU [`AutoDeviceBuffer`]s with zero
    /// host copies.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan/buffer backends do not match, or the
    /// underlying GPU error.
    pub fn freq_to_time_device(
        &self,
        spec: &AutoDeviceBuffer,
        samples: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "metal"))]
        let _ = batch;

        match (&self.gpu, spec, samples) {
            #[cfg(feature = "metal")]
            (
                AutoApftBackendPlan::Metal(p),
                AutoDeviceBuffer::Metal(sbuf),
                AutoDeviceBuffer::Metal(xbuf),
            ) => {
                p.freq_to_time_shared(sbuf, xbuf, batch)?;
                Ok(())
            }
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoApftPlan::freq_to_time_device requires matching GPU plan ({:?}) and GPU buffers",
                    self.backend
                ),
            }),
        }
    }

    /// Execute batched APFT analysis directly on resident GPU [`AutoDeviceBuffer`]s with zero
    /// host copies.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan/buffer backends do not match, or the
    /// underlying GPU error.
    pub fn time_to_freq_device(
        &self,
        samples: &AutoDeviceBuffer,
        spec: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "metal"))]
        let _ = batch;

        match (&self.gpu, samples, spec) {
            #[cfg(feature = "metal")]
            (
                AutoApftBackendPlan::Metal(p),
                AutoDeviceBuffer::Metal(xbuf),
                AutoDeviceBuffer::Metal(sbuf),
            ) => {
                p.time_to_freq_shared(xbuf, sbuf, batch)?;
                Ok(())
            }
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoApftPlan::time_to_freq_device requires matching GPU plan ({:?}) and GPU buffers",
                    self.backend
                ),
            }),
        }
    }
}

// ============================================================================
// AutoWelchPlan<F>: Backend-neutral Welch PSD Estimator
// ============================================================================

#[cfg(feature = "spectral")]
enum AutoWelchInner<F: AutoScalar> {
    Cpu(WelchPlan<F>),
    #[cfg(feature = "parallel")]
    Parallel(WelchPlan<F>, DispatchOptions),
    #[cfg(feature = "metal")]
    Metal(MetalWelchPlan<F>, WelchPlan<F>),
    #[cfg(feature = "hip")]
    Hip(HipWelchPlan<F>),
}

/// Unified backend-neutral Welch PSD plan routing across Apple Metal, AMD HIP, multi-core CPU,
/// and single-threaded SIMD CPU.
#[cfg(feature = "spectral")]
pub struct AutoWelchPlan<F: AutoScalar> {
    backend: AutoBackend,
    inner: AutoWelchInner<F>,
}

#[cfg(feature = "spectral")]
impl<F: AutoScalar> fmt::Debug for AutoWelchPlan<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoWelchPlan")
            .field("backend", &self.backend)
            .finish()
    }
}

#[cfg(feature = "spectral")]
impl<F: AutoScalar> AutoWelchPlan<F> {
    /// Construct a Welch PSD plan using `engine` (`signal_len_hint = 4 * opts.segment_len`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `opts` is invalid or backend initialization fails.
    pub fn new(opts: WelchOptions, engine: &SpectralEngine) -> Result<Self, AutoError> {
        let hint = opts.segment_len.saturating_mul(4);
        Self::with_signal_len_hint(opts, hint, engine)
    }

    /// Construct a Welch PSD plan sized for an expected signal length `signal_len_hint`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `opts` is invalid or backend initialization fails.
    pub fn with_signal_len_hint(
        opts: WelchOptions,
        signal_len_hint: usize,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        let mut backend = engine.select_backend_for::<F>(signal_len_hint)?;

        // `MetalWelchPlan` supports `Detrend::None` and `Detrend::Constant`; fall back cleanly
        // for `Detrend::Linear` unless the caller explicitly forced Metal.
        if backend == AutoBackend::Metal && opts.detrend == Detrend::Linear {
            if engine.policy() == AutoPolicy::ForceMetal {
                return Err(AutoError::UnsupportedBackend {
                    message: "MetalWelchPlan supports Detrend::None and Detrend::Constant".into(),
                });
            }
            backend = engine.select_backend_excluding_metal::<F>(signal_len_hint)?;
        }

        let inner = match backend {
            AutoBackend::Cpu => AutoWelchInner::Cpu(WelchPlan::<F>::new(opts)?),
            #[cfg(feature = "parallel")]
            AutoBackend::Parallel => {
                AutoWelchInner::Parallel(WelchPlan::<F>::new(opts)?, engine.dispatch_options())
            }
            #[cfg(not(feature = "parallel"))]
            AutoBackend::Parallel => unreachable!("validated by select_backend"),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => {
                let cpu_plan = WelchPlan::<F>::new(opts)?;
                let nfft = opts.nfft.unwrap_or(opts.segment_len);
                let mplan = MetalWelchPlan::<F>::new(
                    cpu_plan.window().as_slice(),
                    opts.overlap,
                    nfft,
                    opts.detrend == Detrend::Constant,
                    opts.sides == SpectrumSides::OneSided,
                )?;
                AutoWelchInner::Metal(mplan, cpu_plan)
            }
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => AutoWelchInner::Hip(HipWelchPlan::<F>::new(opts)?),
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self { backend, inner })
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Number of output spectral bins per channel.
    #[must_use]
    pub fn bins(&self) -> usize {
        match &self.inner {
            AutoWelchInner::Cpu(p) => p.bins(),
            #[cfg(feature = "parallel")]
            AutoWelchInner::Parallel(p, _) => p.bins(),
            #[cfg(feature = "metal")]
            AutoWelchInner::Metal(mplan, _) => mplan.bins(),
            #[cfg(feature = "hip")]
            AutoWelchInner::Hip(p) => p.bins(),
        }
    }

    /// Execute batched GPU Welch PSD directly on resident GPU [`AutoDeviceBuffer`]s
    /// (`signal` -> `output`, length `batch * self.bins()`) with zero host copies, returning
    /// the number of segments averaged per channel.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan and buffer backends do not match, or
    /// the underlying GPU error on size mismatch / execution failure.
    pub fn psd_device(
        &self,
        signal: &AutoDeviceBuffer,
        output: &mut AutoDeviceBuffer,
        signal_len: usize,
        batch: usize,
        sample_rate_hz: F,
    ) -> Result<usize, AutoError> {
        #[cfg(not(feature = "metal"))]
        let _ = (signal_len, batch, sample_rate_hz);

        match (&self.inner, signal, output) {
            #[cfg(feature = "metal")]
            (
                AutoWelchInner::Metal(mplan, cpu_plan),
                AutoDeviceBuffer::Metal(sbuf),
                AutoDeviceBuffer::Metal(obuf),
            ) => {
                let density = cpu_plan.options().scaling == SpectrumScaling::Density;
                let sb = mplan.scratch_bytes(signal_len, batch).max(16);
                let mut scratch = mplan
                    .context()
                    .alloc_shared_bytes(sb)
                    .map_err(MetalFftError::from)?;
                mplan.psd_shared(
                    sbuf,
                    obuf,
                    &mut scratch,
                    signal_len,
                    batch,
                    sample_rate_hz,
                    density,
                )?;
                Ok(mplan.segment_count(signal_len))
            }
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoWelchPlan::psd_device requires matching GPU plan ({:?}) and GPU buffers",
                    self.backend
                ),
            }),
        }
    }

    /// Estimate the Welch PSD of `samples` at `sample_rate_hz`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `samples` is too short, `sample_rate_hz <= 0`, or backend
    /// execution fails.
    pub fn welch(&self, samples: &[F], sample_rate_hz: F) -> Result<PsdReport<F>, AutoError> {
        match &self.inner {
            AutoWelchInner::Cpu(p) => Ok(p.welch(samples, sample_rate_hz)?),
            #[cfg(feature = "parallel")]
            AutoWelchInner::Parallel(p, opts) => Ok(par_welch(
                WorkScheduler::global(),
                p,
                samples,
                sample_rate_hz,
                opts.clone(),
            )?),
            #[cfg(feature = "metal")]
            AutoWelchInner::Metal(mplan, cpu_plan) => {
                let opts = cpu_plan.options();
                let density = opts.scaling == SpectrumScaling::Density;
                let mut values = vec![F::ZERO; mplan.bins()];
                let mut ws = MetalWorkspace::with_context(mplan.context());

                mplan.psd_batch_with(
                    samples,
                    &mut values,
                    samples.len(),
                    sample_rate_hz,
                    density,
                    &mut ws,
                )?;

                let nfft = mplan.nfft();
                let fs = sample_rate_hz.to_f64();
                let freqs =
                    crate::spectral::__internal::build_psd_freqs(nfft, sample_rate_hz, opts.sides);
                let df = fs / (nfft as f64);
                let df_win = fs / (mplan.segment_len() as f64);

                Ok(PsdReport {
                    freqs,
                    values,
                    df: F::from_f64(df),
                    enbw_hz: F::from_f64(cpu_plan.window().enbw() * df_win),
                    segments: mplan.segment_count(samples.len()),
                    nfft,
                    scaling: opts.scaling,
                    sides: opts.sides,
                })
            }
            #[cfg(feature = "hip")]
            AutoWelchInner::Hip(p) => Ok(p.welch(samples, sample_rate_hz)?),
        }
    }
}

// ============================================================================
// AutoFftPlan2D<F>: Backend-neutral 2D Complex FFT
// ============================================================================

enum AutoFft2dInner<F: AutoScalar> {
    Cpu(FftPlan2D<F>),
    #[cfg(feature = "parallel")]
    Parallel(FftPlan2D<F>, DispatchOptions),
    #[cfg(feature = "metal")]
    Metal(MetalFftPlan2D<F>),
    #[cfg(feature = "hip")]
    Hip(HipFftPlan2D<F>),
}

/// Unified backend-neutral 2D complex FFT plan (`FftPlan2D` / `par_fft_2d` /
/// `MetalFftPlan2D` / `HipFftPlan2D`) with zero-copy GPU [`AutoDeviceBuffer`] execution.
pub struct AutoFftPlan2D<F: AutoScalar> {
    rows: usize,
    cols: usize,
    backend: AutoBackend,
    inner: AutoFft2dInner<F>,
}

impl<F: AutoScalar> fmt::Debug for AutoFftPlan2D<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoFftPlan2D")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("backend", &self.backend)
            .finish()
    }
}

impl<F: AutoScalar> AutoFftPlan2D<F> {
    /// Construct a 2D complex FFT plan of shape `(rows, cols)` routed by `engine`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if either dimension is zero or the selected backend fails to build.
    pub fn new(rows: usize, cols: usize, engine: &SpectralEngine) -> Result<Self, AutoError> {
        let total = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let backend = engine.select_backend_for::<F>(total)?;

        let inner = match backend {
            AutoBackend::Cpu => AutoFft2dInner::Cpu(FftPlan2D::<F>::new(rows, cols)?),
            #[cfg(feature = "parallel")]
            AutoBackend::Parallel => AutoFft2dInner::Parallel(
                FftPlan2D::<F>::new(rows, cols)?,
                engine.dispatch_options(),
            ),
            #[cfg(not(feature = "parallel"))]
            AutoBackend::Parallel => unreachable!("validated by select_backend"),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => AutoFft2dInner::Metal(MetalFftPlan2D::<F>::new(rows, cols)?),
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => AutoFft2dInner::Hip(HipFftPlan2D::<F>::with_precision(
                rows,
                cols,
                HipFftPrecision::Auto,
            )?),
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            rows,
            cols,
            backend,
            inner,
        })
    }

    /// Grid dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Execute an in-place forward 2D complex FFT on row-major `data` (`rows * cols`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn forward_in_place(&self, data: &mut [Complex<F>]) -> Result<(), AutoError> {
        match &self.inner {
            AutoFft2dInner::Cpu(p) => {
                let mut ws = FftWorkspace::new();
                p.forward_with(data, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoFft2dInner::Parallel(p, opts) => {
                par_fft_2d(
                    WorkScheduler::global(),
                    p,
                    data,
                    Direction::Forward,
                    opts.clone(),
                )?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoFft2dInner::Metal(p) => {
                let mut ws = MetalWorkspace::with_context(p.context());
                p.forward_in_place_with(data, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoFft2dInner::Hip(p) => {
                let mut ws = HipWorkspace::with_context(p.context())?;
                p.forward_with(data, &mut ws)?;
                Ok(())
            }
        }
    }

    /// Execute an in-place normalized (`1 / (rows * cols)`) inverse 2D complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn inverse_normalized_in_place(&self, data: &mut [Complex<F>]) -> Result<(), AutoError> {
        match &self.inner {
            AutoFft2dInner::Cpu(p) => {
                let mut ws = FftWorkspace::new();
                p.inverse_normalized_with(data, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoFft2dInner::Parallel(p, opts) => {
                par_ifft_2d_normalized(WorkScheduler::global(), p, data, opts.clone())?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoFft2dInner::Metal(p) => {
                let mut ws = MetalWorkspace::with_context(p.context());
                p.inverse_normalized_in_place_with(data, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoFft2dInner::Hip(p) => {
                let mut ws = HipWorkspace::with_context(p.context())?;
                p.inverse_normalized_with(data, &mut ws)?;
                Ok(())
            }
        }
    }

    /// Execute `batch` 2D complex FFTs directly in place on a resident GPU [`AutoDeviceBuffer`]
    /// with zero host copies.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan/buffer backends do not match, or the
    /// underlying GPU error.
    pub fn process_device(
        &self,
        buf: &mut AutoDeviceBuffer,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "metal"))]
        let _ = (batch, direction, normalization);

        match (&self.inner, buf) {
            #[cfg(feature = "metal")]
            (AutoFft2dInner::Metal(p), AutoDeviceBuffer::Metal(mbuf)) => {
                let sb = p.scratch_bytes(batch);
                let mut scratch = if sb > 0 {
                    Some(
                        p.context()
                            .alloc_shared_bytes(sb)
                            .map_err(MetalFftError::from)?,
                    )
                } else {
                    None
                };
                p.process_shared(mbuf, scratch.as_mut(), batch, direction, normalization)?;
                Ok(())
            }
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoFftPlan2D::process_device requires matching GPU plan ({:?}) and GPU buffer",
                    self.backend
                ),
            }),
        }
    }
}

// ============================================================================
// AutoFftPlan3D<F>: Backend-neutral 3D Complex FFT
// ============================================================================

enum AutoFft3dInner<F: AutoScalar> {
    Cpu(FftPlan3D<F>),
    #[cfg(feature = "parallel")]
    Parallel(FftPlan3D<F>, DispatchOptions),
    #[cfg(feature = "metal")]
    Metal(MetalFftPlan3D<F>),
    #[cfg(feature = "hip")]
    Hip(HipFftPlan3D<F>),
}

/// Unified backend-neutral 3D complex FFT plan (`FftPlan3D` / `par_fft_3d` /
/// `MetalFftPlan3D` / `HipFftPlan3D`) with zero-copy GPU [`AutoDeviceBuffer`] execution.
pub struct AutoFftPlan3D<F: AutoScalar> {
    shape: (usize, usize, usize),
    backend: AutoBackend,
    inner: AutoFft3dInner<F>,
}

impl<F: AutoScalar> fmt::Debug for AutoFftPlan3D<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoFftPlan3D")
            .field("shape", &self.shape)
            .field("backend", &self.backend)
            .finish()
    }
}

impl<F: AutoScalar> AutoFftPlan3D<F> {
    /// Construct a 3D complex FFT plan of shape `(d0, d1, d2)` routed by `engine`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if any dimension is zero, total elements overflow, or backend fails.
    pub fn new(
        d0: usize,
        d1: usize,
        d2: usize,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        let total = d0
            .checked_mul(d1)
            .and_then(|v| v.checked_mul(d2))
            .ok_or(FftError::SizeOverflow)?;
        let backend = engine.select_backend_for::<F>(total)?;

        let inner = match backend {
            AutoBackend::Cpu => AutoFft3dInner::Cpu(FftPlan3D::<F>::new(d0, d1, d2)?),
            #[cfg(feature = "parallel")]
            AutoBackend::Parallel => AutoFft3dInner::Parallel(
                FftPlan3D::<F>::new(d0, d1, d2)?,
                engine.dispatch_options(),
            ),
            #[cfg(not(feature = "parallel"))]
            AutoBackend::Parallel => unreachable!("validated by select_backend"),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => AutoFft3dInner::Metal(MetalFftPlan3D::<F>::new(d0, d1, d2)?),
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => AutoFft3dInner::Hip(HipFftPlan3D::<F>::with_precision(
                d0,
                d1,
                d2,
                HipFftPrecision::Auto,
            )?),
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            shape: (d0, d1, d2),
            backend,
            inner,
        })
    }

    /// 3D grid dimensions `(d0, d1, d2)`.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> (usize, usize, usize) {
        self.shape
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Execute an in-place forward 3D complex FFT on row-major `data` (`d0 * d1 * d2`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn forward_in_place(&self, data: &mut [Complex<F>]) -> Result<(), AutoError> {
        match &self.inner {
            AutoFft3dInner::Cpu(p) => {
                let mut ws = FftWorkspace::new();
                p.forward_with(data, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoFft3dInner::Parallel(p, opts) => {
                par_fft_3d(
                    WorkScheduler::global(),
                    p,
                    data,
                    Direction::Forward,
                    opts.clone(),
                )?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoFft3dInner::Metal(p) => {
                let mut ws = MetalWorkspace::with_context(p.context());
                p.process_batch_with(
                    data,
                    Direction::Forward,
                    Normalization::Unnormalized,
                    &mut ws,
                )?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoFft3dInner::Hip(p) => {
                let mut ws = HipWorkspace::with_context(p.context())?;
                p.forward_with(data, &mut ws)?;
                Ok(())
            }
        }
    }

    /// Execute an in-place normalized (`1 / (d0 * d1 * d2)`) inverse 3D complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn inverse_normalized_in_place(&self, data: &mut [Complex<F>]) -> Result<(), AutoError> {
        match &self.inner {
            AutoFft3dInner::Cpu(p) => {
                let mut ws = FftWorkspace::new();
                p.inverse_normalized_with(data, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoFft3dInner::Parallel(p, opts) => {
                par_ifft_3d_normalized(WorkScheduler::global(), p, data, opts.clone())?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoFft3dInner::Metal(p) => {
                let mut ws = MetalWorkspace::with_context(p.context());
                p.process_batch_with(data, Direction::Inverse, Normalization::Normalized, &mut ws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoFft3dInner::Hip(p) => {
                let mut ws = HipWorkspace::with_context(p.context())?;
                p.inverse_normalized_with(data, &mut ws)?;
                Ok(())
            }
        }
    }

    /// Execute `batch` 3D complex FFTs directly in place on a resident GPU [`AutoDeviceBuffer`]
    /// with zero host copies.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan/buffer backends do not match, or the
    /// underlying GPU error.
    pub fn process_device(
        &self,
        buf: &mut AutoDeviceBuffer,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "metal"))]
        let _ = (batch, direction, normalization);

        match (&self.inner, buf) {
            #[cfg(feature = "metal")]
            (AutoFft3dInner::Metal(p), AutoDeviceBuffer::Metal(mbuf)) => {
                let sb = p.scratch_bytes(batch);
                let mut scratch = if sb > 0 {
                    Some(
                        p.context()
                            .alloc_shared_bytes(sb)
                            .map_err(MetalFftError::from)?,
                    )
                } else {
                    None
                };
                p.process_shared(mbuf, scratch.as_mut(), batch, direction, normalization)?;
                Ok(())
            }
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoFftPlan3D::process_device requires matching GPU plan ({:?}) and GPU buffer",
                    self.backend
                ),
            }),
        }
    }
}

// ============================================================================
// AutoRfftPlan2D<F>: Backend-neutral 2D Real-to-Complex FFT
// ============================================================================

enum AutoRfft2dInner<F: AutoScalar> {
    Cpu(RfftPlan2D<F>),
    #[cfg(feature = "parallel")]
    Parallel(RfftPlan2D<F>, DispatchOptions),
    #[cfg(feature = "metal")]
    Metal(MetalRfftPlan2D<F>),
    #[cfg(feature = "hip")]
    Hip(HipRfftPlan2D<F>),
}

/// Unified backend-neutral 2D real-to-complex FFT plan (`RfftPlan2D` / `par_rfft_2d` /
/// `MetalRfftPlan2D` / `HipRfftPlan2D`) with zero-copy GPU [`AutoDeviceBuffer`] execution.
pub struct AutoRfftPlan2D<F: AutoScalar> {
    rows: usize,
    cols: usize,
    backend: AutoBackend,
    inner: AutoRfft2dInner<F>,
}

impl<F: AutoScalar> fmt::Debug for AutoRfftPlan2D<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoRfftPlan2D")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("backend", &self.backend)
            .finish()
    }
}

impl<F: AutoScalar> AutoRfftPlan2D<F> {
    /// Construct a 2D real-to-complex FFT plan of shape `(rows, cols)` routed by `engine`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if either dimension is zero or backend initialization fails.
    pub fn new(rows: usize, cols: usize, engine: &SpectralEngine) -> Result<Self, AutoError> {
        let total = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let backend = engine.select_backend_for::<F>(total)?;

        let inner = match backend {
            AutoBackend::Cpu => AutoRfft2dInner::Cpu(RfftPlan2D::<F>::new(rows, cols)?),
            #[cfg(feature = "parallel")]
            AutoBackend::Parallel => AutoRfft2dInner::Parallel(
                RfftPlan2D::<F>::new(rows, cols)?,
                engine.dispatch_options(),
            ),
            #[cfg(not(feature = "parallel"))]
            AutoBackend::Parallel => unreachable!("validated by select_backend"),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => AutoRfft2dInner::Metal(MetalRfftPlan2D::<F>::new(rows, cols)?),
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => AutoRfft2dInner::Hip(HipRfftPlan2D::<F>::with_precision(
                rows,
                cols,
                HipFftPrecision::Auto,
            )?),
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            rows,
            cols,
            backend,
            inner,
        })
    }

    /// Real grid dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Complex Hermitian spectrum dimensions `(rows, cols / 2 + 1)`.
    #[must_use]
    #[inline]
    pub const fn spectrum_shape(&self) -> (usize, usize) {
        (self.rows, self.cols / 2 + 1)
    }

    /// Total complex Hermitian spectrum elements (`rows * (cols / 2 + 1)`).
    #[must_use]
    #[inline]
    pub const fn spectrum_len(&self) -> usize {
        self.rows * (self.cols / 2 + 1)
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Compute the forward 2D RFFT of row-major `input` (`rows * cols`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn forward(&self, input: &[F]) -> Result<Vec<Complex<F>>, AutoError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.spectrum_len()];

        match &self.inner {
            AutoRfft2dInner::Cpu(p) => {
                let mut ws = FftWorkspace::new();
                p.forward_with(input, &mut out, &mut ws)?;
            }
            #[cfg(feature = "parallel")]
            AutoRfft2dInner::Parallel(p, opts) => {
                par_rfft_2d(WorkScheduler::global(), p, input, &mut out, opts.clone())?;
            }
            #[cfg(feature = "metal")]
            AutoRfft2dInner::Metal(p) => {
                let mut ws = MetalWorkspace::with_context(p.context());
                p.forward_batch_with(input, &mut out, &mut ws)?;
            }
            #[cfg(feature = "hip")]
            AutoRfft2dInner::Hip(p) => {
                let mut ws = HipWorkspace::with_context(p.context())?;
                p.forward_with(input, &mut out, &mut ws)?;
            }
        }

        Ok(out)
    }

    /// Compute the normalized (`1 / (rows * cols)`) inverse 2D IRFFT of `spectrum`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn inverse_normalized(&self, spectrum: &[Complex<F>]) -> Result<Vec<F>, AutoError> {
        let mut out = vec![F::ZERO; self.rows * self.cols];

        match &self.inner {
            AutoRfft2dInner::Cpu(p) => {
                let mut ws = FftWorkspace::new();
                p.inverse_normalized_with(spectrum, &mut out, &mut ws)?;
            }
            #[cfg(feature = "parallel")]
            AutoRfft2dInner::Parallel(p, opts) => {
                par_irfft_2d(
                    WorkScheduler::global(),
                    p,
                    spectrum,
                    &mut out,
                    Normalization::Normalized,
                    opts.clone(),
                )?;
            }
            #[cfg(feature = "metal")]
            AutoRfft2dInner::Metal(p) => {
                let mut ws = MetalWorkspace::with_context(p.context());
                p.inverse_batch_with(spectrum, &mut out, Normalization::Normalized, &mut ws)?;
            }
            #[cfg(feature = "hip")]
            AutoRfft2dInner::Hip(p) => {
                let mut ws = HipWorkspace::with_context(p.context())?;
                p.inverse_normalized_with(spectrum, &mut out, &mut ws)?;
            }
        }

        Ok(out)
    }

    /// Execute `batch` forward 2D RFFTs directly on resident GPU [`AutoDeviceBuffer`]s with zero
    /// host copies.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan/buffer backends do not match, or the
    /// underlying GPU error.
    pub fn forward_device(
        &self,
        real_work: &mut AutoDeviceBuffer,
        spectrum: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "metal"))]
        let _ = batch;

        match (&self.inner, real_work, spectrum) {
            #[cfg(feature = "metal")]
            (
                AutoRfft2dInner::Metal(p),
                AutoDeviceBuffer::Metal(rbuf),
                AutoDeviceBuffer::Metal(sbuf),
            ) => {
                let sb = p.scratch_bytes(batch);
                let mut scratch = if sb > 0 {
                    Some(
                        p.context()
                            .alloc_shared_bytes(sb)
                            .map_err(MetalFftError::from)?,
                    )
                } else {
                    None
                };
                p.forward_shared(rbuf, sbuf, scratch.as_mut(), batch)?;
                Ok(())
            }
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoRfftPlan2D::forward_device requires matching GPU plan ({:?}) and GPU buffers",
                    self.backend
                ),
            }),
        }
    }

    /// Execute `batch` normalized inverse 2D IRFFTs directly on resident GPU [`AutoDeviceBuffer`]s
    /// with zero host copies.
    ///
    /// `spectrum_work` may be overwritten in place as working storage during GPU execution.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan/buffer backends do not match, or the
    /// underlying GPU error.
    pub fn inverse_normalized_device(
        &self,
        spectrum_work: &mut AutoDeviceBuffer,
        real_out: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "metal"))]
        let _ = batch;

        match (&self.inner, spectrum_work, real_out) {
            #[cfg(feature = "metal")]
            (
                AutoRfft2dInner::Metal(p),
                AutoDeviceBuffer::Metal(sbuf),
                AutoDeviceBuffer::Metal(rbuf),
            ) => {
                let sb = p.scratch_bytes(batch);
                let mut scratch = if sb > 0 {
                    Some(
                        p.context()
                            .alloc_shared_bytes(sb)
                            .map_err(MetalFftError::from)?,
                    )
                } else {
                    None
                };
                p.inverse_shared(
                    sbuf,
                    rbuf,
                    scratch.as_mut(),
                    batch,
                    Normalization::Normalized,
                )?;
                Ok(())
            }
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoRfftPlan2D::inverse_normalized_device requires matching GPU plan ({:?}) and GPU buffers",
                    self.backend
                ),
            }),
        }
    }
}

// ============================================================================
// AutoConvolver<F>: Backend-neutral 1D Real Linear FIR Convolver
// ============================================================================

#[cfg(feature = "spectral")]
enum AutoConvolverInner<F: AutoScalar> {
    Cpu(FftConvolver<F>),
    #[cfg(feature = "metal")]
    Metal(MetalConvolver<F>),
    #[cfg(feature = "hip")]
    Hip(HipConvolver<F>),
}

/// Unified backend-neutral 1D real linear FIR convolver (`FftConvolver` / `MetalConvolver` /
/// `HipConvolver`) with zero-copy GPU [`AutoDeviceBuffer`] execution.
#[cfg(feature = "spectral")]
pub struct AutoConvolver<F: AutoScalar> {
    signal_len: usize,
    kernel_len: usize,
    backend: AutoBackend,
    inner: AutoConvolverInner<F>,
}

#[cfg(feature = "spectral")]
impl<F: AutoScalar> fmt::Debug for AutoConvolver<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoConvolver")
            .field("signal_len", &self.signal_len)
            .field("kernel_len", &self.kernel_len)
            .field("backend", &self.backend)
            .finish()
    }
}

#[cfg(feature = "spectral")]
impl<F: AutoScalar> AutoConvolver<F> {
    /// Construct a backend-neutral linear convolver for `signal_len` inputs and FIR `kernel`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `signal_len == 0`, `kernel` is empty, or backend creation fails.
    pub fn new(
        signal_len: usize,
        kernel: &[F],
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        if signal_len == 0 || kernel.is_empty() {
            return Err(FftError::ZeroLength.into());
        }

        let work = signal_len
            .checked_add(kernel.len())
            .ok_or(FftError::SizeOverflow)?;
        let mut backend = engine.select_backend_for::<F>(work)?;
        if backend == AutoBackend::Parallel {
            if engine.policy() == AutoPolicy::ForceParallel {
                return Err(AutoError::UnsupportedBackend {
                    message: "AutoConvolver does not yet implement the Parallel backend".into(),
                });
            }
            backend = AutoBackend::Cpu;
        }

        let inner = match backend {
            AutoBackend::Cpu | AutoBackend::Parallel => {
                AutoConvolverInner::Cpu(FftConvolver::<F>::new(kernel, None)?)
            }
            #[cfg(feature = "metal")]
            AutoBackend::Metal => {
                AutoConvolverInner::Metal(MetalConvolver::<F>::new(signal_len, kernel)?)
            }
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => AutoConvolverInner::Hip(HipConvolver::<F>::with_precision(
                kernel,
                None,
                HipFftPrecision::Auto,
            )?),
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            signal_len,
            kernel_len: kernel.len(),
            backend,
            inner,
        })
    }

    /// Configured input signal length.
    #[must_use]
    #[inline]
    pub const fn signal_len(&self) -> usize {
        self.signal_len
    }

    /// Configured FIR kernel length.
    #[must_use]
    #[inline]
    pub const fn kernel_len(&self) -> usize {
        self.kernel_len
    }

    /// Full linear convolution output length (`signal_len + kernel_len - 1`).
    #[must_use]
    #[inline]
    pub const fn full_len(&self) -> usize {
        self.signal_len + self.kernel_len - 1
    }

    /// Zero-padded FFT length used for in-place GPU [`Self::convolve_device`] buffers (equals
    /// `MetalConvolver::nfft()` when GPU-backed, or `full_len()` on CPU).
    #[must_use]
    pub fn device_fft_len(&self) -> usize {
        match &self.inner {
            AutoConvolverInner::Cpu(_) => self.full_len(),
            #[cfg(feature = "metal")]
            AutoConvolverInner::Metal(p) => p.nfft(),
            #[cfg(feature = "hip")]
            AutoConvolverInner::Hip(_) => self.full_len(),
        }
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Convolve real `signal` (length `self.signal_len()`) with the precomputed FIR kernel under
    /// `mode` (`Full`, `Same`, or `Valid`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on signal length mismatch or backend error.
    pub fn convolve(&self, signal: &[F], mode: ConvolveMode) -> Result<Vec<F>, AutoError> {
        if signal.len() != self.signal_len {
            return Err(FftError::LengthMismatch {
                expected: self.signal_len,
                actual: signal.len(),
            }
            .into());
        }

        match &self.inner {
            AutoConvolverInner::Cpu(p) => Ok(p.convolve(signal, mode)?),
            #[cfg(feature = "metal")]
            AutoConvolverInner::Metal(p) => {
                let full = p.convolve(signal)?;
                Ok(slice_convolve_mode(
                    &full,
                    self.signal_len,
                    self.kernel_len,
                    mode,
                ))
            }
            #[cfg(feature = "hip")]
            AutoConvolverInner::Hip(p) => Ok(p.convolve(signal, mode)?),
        }
    }

    /// Execute `batch` linear convolutions directly in place on a resident GPU
    /// [`AutoDeviceBuffer`] (`padded_io`, stride `self.device_fft_len()` real elements per batch
    /// lane, zero-padded past `signal_len`) with zero host copies.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan/buffer backends do not match, or the
    /// underlying GPU error.
    pub fn convolve_device(
        &self,
        padded_io: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "metal"))]
        let _ = batch;

        match (&self.inner, padded_io) {
            #[cfg(feature = "metal")]
            (AutoConvolverInner::Metal(p), AutoDeviceBuffer::Metal(buf)) => {
                let sb = p.scratch_bytes(batch).max(16);
                let mut scratch = p
                    .context()
                    .alloc_shared_bytes(sb)
                    .map_err(MetalFftError::from)?;
                p.convolve_shared(buf, &mut scratch, batch)?;
                Ok(())
            }
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoConvolver::convolve_device requires matching GPU plan ({:?}) and GPU buffer",
                    self.backend
                ),
            }),
        }
    }
}

#[cfg(all(feature = "spectral", feature = "metal"))]
fn slice_convolve_mode<F: Copy>(full: &[F], na: usize, nb: usize, mode: ConvolveMode) -> Vec<F> {
    match mode {
        ConvolveMode::Full => full.to_vec(),
        ConvolveMode::Same => {
            let start = (nb - 1) / 2;
            full[start..start + na].to_vec()
        }
        ConvolveMode::Valid => {
            let min_len = na.min(nb);
            let max_len = na.max(nb);
            let start = min_len - 1;
            let len = max_len - min_len + 1;
            full[start..start + len].to_vec()
        }
    }
}
