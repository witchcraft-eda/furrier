use std::fmt;

use crate::core::{Bf16FftPlan, ComplexBf16, Direction, FftError, Normalization};

#[cfg(feature = "metal")]
use crate::metal::MetalBf16FftPlan;

use super::{AutoBackend, AutoError, AutoPolicy, AutoWorkspace, SpectralEngine};

// ============================================================================
// AutoBf16FftPlan: Backend-neutral BF16-Storage / FP32-Compute 1D & Batched FFT
// ============================================================================

enum AutoBf16Inner {
    Cpu(Bf16FftPlan),
    #[cfg(feature = "metal")]
    Metal(MetalBf16FftPlan),
}

/// Unified backend-neutral `BF16` (IEEE-754 `bfloat16`) storage + `FP32` compute 1D & batched
/// complex FFT plan routing automatically between [`Bf16FftPlan`] (CPU SIMD) and
/// [`crate::metal::MetalBf16FftPlan`] (Apple Silicon Metal 32 KiB SRAM / GPU).
///
/// Preserves the full IEEE-754 `f32` exponent range (`~1e±38`), avoiding `FP16`'s `65504`
/// overflow ceiling on high-dynamic-range spectra (`1e±30`).
pub struct AutoBf16FftPlan {
    len: usize,
    backend: AutoBackend,
    inner: AutoBf16Inner,
}

impl fmt::Debug for AutoBf16FftPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoBf16FftPlan")
            .field("len", &self.len)
            .field("backend", &self.backend)
            .finish()
    }
}

impl AutoBf16FftPlan {
    /// Construct a backend-neutral `BF16`-storage / `FP32`-compute FFT plan for `len >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `len == 0` or the forced backend in `engine` is unavailable.
    pub fn new(len: usize, engine: &SpectralEngine) -> Result<Self, AutoError> {
        if len == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let mut backend = engine.select_backend_for::<f32>(len)?;
        if matches!(backend, AutoBackend::Parallel | AutoBackend::Hip) {
            if matches!(
                engine.policy(),
                AutoPolicy::ForceParallel | AutoPolicy::ForceHip
            ) {
                return Err(AutoError::UnsupportedBackend {
                    message: std::format!(
                        "AutoBf16FftPlan does not yet implement the {backend:?} backend"
                    ),
                });
            }

            backend = AutoBackend::Cpu;
        }

        let inner = match backend {
            AutoBackend::Cpu | AutoBackend::Parallel | AutoBackend::Hip => {
                AutoBf16Inner::Cpu(Bf16FftPlan::new(len)?)
            }
            #[cfg(feature = "metal")]
            AutoBackend::Metal => AutoBf16Inner::Metal(MetalBf16FftPlan::new(len)?),
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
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

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Execute a batched in-place `BF16`-storage / `FP32`-compute FFT (`data.len()` must be a
    /// multiple of `self.len()`) reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `data.len()` is not a multiple of `self.len()` or backend
    /// execution fails.
    pub fn process_batch_with(
        &self,
        data: &mut [ComplexBf16],
        direction: Direction,
        normalization: Normalization,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if !data.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: data.len(),
            }
            .into());
        }

        let batch = data.len() / self.len;
        if batch == 0 {
            return Ok(());
        }

        match &self.inner {
            AutoBf16Inner::Cpu(plan) => {
                plan.process_batch_with(data, direction, normalization, ws.cpu_mut())?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoBf16Inner::Metal(plan) => {
                let mws = ws.metal_mut(plan.context());
                plan.transform_batch_bf16(data, batch, direction, normalization, mws)?;
                Ok(())
            }
        }
    }

    /// Execute an in-place forward 1D `BF16` FFT reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `buf.len() != self.len()` or backend execution fails.
    pub fn forward_with(
        &self,
        buf: &mut [ComplexBf16],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if buf.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buf.len(),
            }
            .into());
        }

        self.process_batch_with(buf, Direction::Forward, Normalization::Unnormalized, ws)
    }

    /// Execute an in-place `1 / N`-normalized inverse 1D `BF16` FFT reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `buf.len() != self.len()` or backend execution fails.
    pub fn inverse_normalized_with(
        &self,
        buf: &mut [ComplexBf16],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if buf.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buf.len(),
            }
            .into());
        }

        self.process_batch_with(buf, Direction::Inverse, Normalization::Normalized, ws)
    }
}
