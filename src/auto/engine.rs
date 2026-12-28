use std::time::Instant;
use std::vec;
use std::vec::Vec;

use crate::core::{Complex, FftWisdom, GpuCrossoverHint};

#[cfg(feature = "parallel")]
use crate::parallel::{DispatchOptions, HardwareArbiter};

#[cfg(feature = "metal")]
use crate::metal::{MetalContext, metal_disabled_by_env};

#[cfg(feature = "hip")]
use crate::hip::{HipContext, hip_disabled_by_env};

use super::{AutoBackend, AutoError, AutoFftPlan, AutoPolicy, AutoScalar};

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
    pub(super) fn dispatch_options(&self) -> DispatchOptions {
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

    #[cfg(feature = "spectral")]
    pub(super) fn select_backend_excluding_metal<F: AutoScalar>(
        &self,
        work_elements: usize,
    ) -> Result<AutoBackend, AutoError> {
        let is_f64 = core::any::TypeId::of::<F>() == core::any::TypeId::of::<f64>();
        self.select_backend_with_opts(work_elements, is_f64, true)
    }

    pub(super) fn select_backend_with_opts(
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
