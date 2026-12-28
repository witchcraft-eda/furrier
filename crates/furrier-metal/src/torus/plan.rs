//! Apple Silicon Metal GPU batched 1-tone and 2-tone real Harmonic Balance torus FFT plan.

use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::Complex;
use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use furrier_core::FftError;

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph, PreparedMetalGraph};
use crate::msl::MetalFftKernels;
use crate::plan1d::{PlanIcbCache, to_u32};
use crate::plan2d::MetalRfftPlan2D;
use crate::rfft::MetalRfftPlan;
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

use super::engine::TorusCore;
use super::mapping::{
    MAP_CONJUGATED, MAP_DC_COL, MAP_DC0, MAP_DIRECT, MetalTorusTruncation, TorusRfftBackend,
    alloc_dense_scatter_table, alloc_mapping_table, compute_torus_dim,
};

/// Apple Silicon Metal GPU batched 1-tone and 2-tone real Harmonic Balance torus FFT plan.
///
/// Generic over [`MetalScalar`] (`f32` native FP32 or `f64` ~48-bit double-single).
/// Maps canonical nonnegative Fourier series coefficients `spec[0..num_tones]` to real torus
/// collocation samples `samples[0..num_samples]` (`ifft_real`) and back (`fft_real`) inside a
/// single `MTLCommandBuffer`.
///
/// ```rust
/// use furrier_core::Complex64;
/// use furrier_metal::{MetalContext, MetalTorusPlan};
///
/// if MetalContext::global().is_some() {
///     let plan = MetalTorusPlan::<f64>::one_tone(1.0e9, 5, 2).unwrap();
///     let mut spec = vec![Complex64::new(0.0, 0.0); plan.num_tones()];
///     spec[0] = Complex64::new(0.5, 0.0);
///     spec[1] = Complex64::new(1.0, -0.25);
///     let samples = plan.ifft_real(&spec).unwrap();
///     let back = plan.fft_real(&samples).unwrap();
///     assert!((back[1].re - 1.0).abs() < 1e-11);
///     assert!((back[1].im + 0.25).abs() < 1e-11);
/// }
/// ```
pub struct MetalTorusPlan<S: MetalScalar> {
    tones: Vec<(i32, i32)>,
    freqs_hz: Vec<f64>,
    omegas: Vec<f64>,
    s1: usize,
    s2: usize,
    core: TorusCore<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalTorusPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalTorusPlan")
            .field("scalar", &S::LABEL)
            .field("num_tones", &self.tones.len())
            .field("grid_shape", &(self.s1, self.s2))
            .finish()
    }
}

impl<S: MetalScalar> MetalTorusPlan<S> {
    /// Construct a 1-tone GPU Harmonic Balance torus plan for fundamental `f1_hz`, harmonic order
    /// `h1 >= 1`, and anti-aliasing factor `oversample >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `f1_hz` is non-finite or non-positive, `h1 == 0`,
    /// `oversample == 0`, `h1` exceeds `i32::MAX`, or grid size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if derived FFT dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if the Metal device, compute pipelines, or GPU buffers are
    /// unavailable or fail to initialize.
    pub fn one_tone(f1_hz: f64, h1: usize, oversample: usize) -> Result<Self, MetalFftError> {
        if !f1_hz.is_finite() || f1_hz <= 0.0 {
            return Err(FftError::InvalidParameter {
                message: "f1_hz must be positive and finite".into(),
            }
            .into());
        }

        if h1 == 0 {
            return Err(FftError::InvalidParameter {
                message: "h1 must be at least 1".into(),
            }
            .into());
        }

        if oversample == 0 {
            return Err(FftError::InvalidParameter {
                message: "oversample must be at least 1".into(),
            }
            .into());
        }

        let h1_i32 = i32::try_from(h1).map_err(|_| FftError::InvalidParameter {
            message: "h1 exceeds i32 range".into(),
        })?;

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_extra(kernels)?;

        let mut tones = Vec::with_capacity(1 + h1);
        let mut freqs_hz = Vec::with_capacity(1 + h1);
        let mut omegas = Vec::with_capacity(1 + h1);

        tones.push((0, 0));
        freqs_hz.push(0.0);
        omegas.push(0.0);

        for k1 in 1..=h1_i32 {
            let f = (k1 as f64) * f1_hz;
            tones.push((k1, 0));
            freqs_hz.push(f);
            omegas.push(core::f64::consts::TAU * f);
        }

        let s1 = compute_torus_dim(h1, oversample)?;
        let rfft1d = MetalRfftPlan::<S>::new(s1)?;
        let spec_buf_len = rfft1d.spectrum_len();

        let mut map_entries = Vec::with_capacity(tones.len());
        map_entries.push([MAP_DC0, 0, 0, 0]);

        for &(k1, _) in &tones[1..] {
            map_entries.push([MAP_DIRECT, to_u32(k1 as usize)?, 0, 0]);
        }

        let mapping_buf = alloc_mapping_table(ctx, &map_entries)?;
        let dense_scatter_buf = alloc_dense_scatter_table(ctx, spec_buf_len, &map_entries)?;
        let num_tones = tones.len();

        let core = TorusCore {
            icb_cache: PlanIcbCache::new(),
            ctx,
            kernels,
            num_tones,
            s_total: s1,
            inv_s_scale: S::scale_from_f64(1.0 / (s1 as f64)),
            spec_buf_len,
            mapping_buf,
            dense_scatter_buf,
            backend: TorusRfftBackend::Dim1(rfft1d),
            _scalar: PhantomData,
        };

        Ok(Self {
            tones,
            freqs_hz,
            omegas,
            s1,
            s2: 1,
            core,
        })
    }

    /// Construct a 2-tone GPU Harmonic Balance torus plan for fundamentals `f1_hz`, `f2_hz`,
    /// harmonic orders `h1 >= 1`, `h2 >= 1`, `truncation` (`Box` or `Diamond`), and anti-aliasing
    /// factor `oversample >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `f1_hz` or `f2_hz` is non-finite or non-positive,
    /// `h1 == 0`, `h2 == 0`, `oversample == 0`, `h1` or `h2` exceeds `i32::MAX`, or grid size
    /// calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if derived FFT dimensions or
    /// spectrum sizes exceed `u32::MAX`, or [`MetalFftError::Metal`] if the Metal device, compute
    /// pipelines, or GPU buffers are unavailable or fail to initialize.
    pub fn two_tone(
        f1_hz: f64,
        h1: usize,
        f2_hz: f64,
        h2: usize,
        truncation: MetalTorusTruncation,
        oversample: usize,
    ) -> Result<Self, MetalFftError> {
        if !f1_hz.is_finite() || f1_hz <= 0.0 {
            return Err(FftError::InvalidParameter {
                message: "f1_hz must be positive and finite".into(),
            }
            .into());
        }

        if !f2_hz.is_finite() || f2_hz <= 0.0 {
            return Err(FftError::InvalidParameter {
                message: "f2_hz must be positive and finite".into(),
            }
            .into());
        }

        if h1 == 0 || h2 == 0 {
            return Err(FftError::InvalidParameter {
                message: "h1 and h2 must be at least 1".into(),
            }
            .into());
        }

        if oversample == 0 {
            return Err(FftError::InvalidParameter {
                message: "oversample must be at least 1".into(),
            }
            .into());
        }

        let h1_i32 = i32::try_from(h1).map_err(|_| FftError::InvalidParameter {
            message: "h1 exceeds i32 range".into(),
        })?;
        let h2_i32 = i32::try_from(h2).map_err(|_| FftError::InvalidParameter {
            message: "h2 exceeds i32 range".into(),
        })?;

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_extra(kernels)?;

        let f_scale = f1_hz.max(f2_hz);
        let eps = 1e-12 * f_scale;
        let mut raw_tones: Vec<(f64, i32, i32)> = Vec::new();

        for k1 in -h1_i32..=h1_i32 {
            for k2 in -h2_i32..=h2_i32 {
                if k1 == 0 && k2 == 0 {
                    continue;
                }

                if truncation == MetalTorusTruncation::Diamond
                    && (i64::from(k1.abs()) * i64::from(h2_i32)
                        + i64::from(k2.abs()) * i64::from(h1_i32))
                        > i64::from(h1_i32) * i64::from(h2_i32)
                {
                    continue;
                }

                let f = (k1 as f64) * f1_hz + (k2 as f64) * f2_hz;
                let keep = if f > eps {
                    true
                } else if f < -eps {
                    false
                } else {
                    k1 > 0 || (k1 == 0 && k2 > 0)
                };

                if keep {
                    raw_tones.push((f.max(0.0), k1, k2));
                }
            }
        }

        raw_tones.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

        let mut tones = Vec::with_capacity(1 + raw_tones.len());
        let mut freqs_hz = Vec::with_capacity(1 + raw_tones.len());
        let mut omegas = Vec::with_capacity(1 + raw_tones.len());

        tones.push((0, 0));
        freqs_hz.push(0.0);
        omegas.push(0.0);

        for (f, k1, k2) in raw_tones {
            tones.push((k1, k2));
            freqs_hz.push(f);
            omegas.push(core::f64::consts::TAU * f);
        }

        let s1 = compute_torus_dim(h1, oversample)?;
        let s2 = compute_torus_dim(h2, oversample)?;
        let s_total = s1.checked_mul(s2).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(s_total)?;

        let rfft2d = MetalRfftPlan2D::<S>::new(s1, s2)?;
        let (sr, sc) = rfft2d.spectrum_shape();
        let spec_buf_len = sr * sc;
        let _ = to_u32(spec_buf_len)?;

        let mut map_entries = Vec::with_capacity(tones.len());
        map_entries.push([MAP_DC0, 0, 0, 0]);

        for &(k1, k2) in &tones[1..] {
            let m1 = k1.rem_euclid(s1 as i32) as usize;
            let c1 = (-k1).rem_euclid(s1 as i32) as usize;

            if k2 == 0 {
                map_entries.push([MAP_DC_COL, to_u32(m1 * sc)?, to_u32(c1 * sc)?, 0]);
            } else if k2 > 0 {
                map_entries.push([MAP_DIRECT, to_u32(m1 * sc + (k2 as usize))?, 0, 0]);
            } else {
                map_entries.push([MAP_CONJUGATED, to_u32(c1 * sc + ((-k2) as usize))?, 0, 0]);
            }
        }

        let mapping_buf = alloc_mapping_table(ctx, &map_entries)?;
        let dense_scatter_buf = alloc_dense_scatter_table(ctx, spec_buf_len, &map_entries)?;
        let num_tones = tones.len();

        let core = TorusCore {
            icb_cache: PlanIcbCache::new(),
            ctx,
            kernels,
            num_tones,
            s_total,
            inv_s_scale: S::scale_from_f64(1.0 / (s_total as f64)),
            spec_buf_len,
            mapping_buf,
            dense_scatter_buf,
            backend: TorusRfftBackend::Dim2(rfft2d),
            _scalar: PhantomData,
        };

        Ok(Self {
            tones,
            freqs_hz,
            omegas,
            s1,
            s2,
            core,
        })
    }

    /// Canonical nonnegative tone index pairs `(k1, k2)`, with `tones()[0] == (0, 0)`.
    #[must_use]
    #[inline]
    pub fn tones(&self) -> &[(i32, i32)] {
        &self.tones
    }

    /// Physical frequencies `k1 * f1 + k2 * f2 >= 0` in Hz.
    #[must_use]
    #[inline]
    pub fn freqs_hz(&self) -> &[f64] {
        &self.freqs_hz
    }

    /// Angular frequencies `2 * pi * (k1 * f1 + k2 * f2)` in rad/s.
    #[must_use]
    #[inline]
    pub fn omegas(&self) -> &[f64] {
        &self.omegas
    }

    /// Number of canonical tones including DC.
    #[must_use]
    #[inline]
    pub fn num_tones(&self) -> usize {
        self.tones.len()
    }

    /// Time/torus collocation grid dimensions `(s1, s2)` (`s2 == 1` for 1-tone plans).
    #[must_use]
    #[inline]
    pub fn grid_shape(&self) -> (usize, usize) {
        (self.s1, self.s2)
    }

    /// Total time/torus sample count `s1 * s2`.
    #[must_use]
    #[inline]
    pub fn num_samples(&self) -> usize {
        self.core.s_total
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.core.ctx
    }

    /// Returns `true` when this torus plan replays via a hardware Metal Indirect Command Buffer.
    #[must_use]
    #[inline]
    pub fn uses_indirect_command_buffer(&self) -> bool {
        self.core.uses_indirect_command_buffer()
    }

    /// Required scratch buffer size in bytes for [`Self::ifft_real_shared`],
    /// [`Self::fft_real_shared`], [`Self::encode_ifft_shared`], and [`Self::encode_fft_shared`].
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Record batched real torus synthesis (`spec -> real_out`) into `graph`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers are too small, `scratch` aliases `spec` or
    /// `real_out`, a buffer belongs to a different graph, or required scratch is missing.
    pub fn encode_ifft_shared<'b>(
        &'b self,
        spec: impl Into<GraphBuffer<'b>>,
        real_out: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.core
            .encode_ifft_shared(spec.into(), real_out.into(), scratch.into(), batch, graph)
    }

    /// Record batched real torus analysis (`samples_work -> spec_out`) into `graph`.
    ///
    /// `samples_work` may be overwritten in place as working storage during the forward real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers are too small, `scratch` aliases `samples_work` or
    /// `spec_out`, a buffer belongs to a different graph, or required scratch is missing.
    pub fn encode_fft_shared<'b>(
        &'b self,
        samples_work: impl Into<GraphBuffer<'b>>,
        spec_out: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.core.encode_fft_shared(
            samples_work.into(),
            spec_out.into(),
            scratch.into(),
            batch,
            graph,
        )
    }

    /// Pre-encode batched real torus synthesis (`spec -> real_out`) into a lifetime-checked
    /// [`PreparedMetalGraph`] backed by a hardware `MTLIndirectCommandBuffer` for `< 5 µs`
    /// zero-allocation repeated replay.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal ICB encoding fails.
    pub fn prepare_ifft_real_shared<'b>(
        &'b self,
        spec: &'b SharedMetalBuffer,
        real_out: &'b SharedMetalBuffer,
        scratch: &'b SharedMetalBuffer,
        batch: usize,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        self.core
            .prepare_ifft_real_shared(spec, real_out, scratch, batch)
    }

    /// Pre-encode batched real torus analysis (`samples_work -> spec_out`) into a lifetime-checked
    /// [`PreparedMetalGraph`] backed by a hardware `MTLIndirectCommandBuffer` for `< 5 µs`
    /// zero-allocation repeated replay.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal ICB encoding fails.
    pub fn prepare_fft_real_shared<'b>(
        &'b self,
        samples_work: &'b SharedMetalBuffer,
        spec_out: &'b SharedMetalBuffer,
        scratch: &'b SharedMetalBuffer,
        batch: usize,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        self.core
            .prepare_fft_real_shared(samples_work, spec_out, scratch, batch)
    }

    /// Execute batched real torus synthesis directly on Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal command-buffer execution fails.
    pub fn ifft_real_shared(
        &self,
        spec: &SharedMetalBuffer,
        real_out: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        self.core.ifft_real_shared(spec, real_out, scratch, batch)
    }

    /// Execute batched real torus analysis directly on Unified-Memory [`SharedMetalBuffer`]s.
    ///
    /// `samples_work` may be overwritten in place as working storage during the forward real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small or Metal command-buffer execution fails.
    pub fn fft_real_shared(
        &self,
        samples_work: &mut SharedMetalBuffer,
        spec_out: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        self.core
            .fft_real_shared(samples_work, spec_out, scratch, batch)
    }

    /// Execute batched real torus synthesis reusing pooled Unified-Memory buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `specs.len()` is not a multiple of `self.num_tones()`,
    /// `out_samples.len()` does not match `batch * self.num_samples()`, or size calculations
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn ifft_real_batch_with(
        &self,
        specs: &[Complex<S>],
        out_samples: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.core
            .ifft_real_batch_with(specs, out_samples, workspace)
    }

    /// Execute batched real torus analysis reusing pooled Unified-Memory buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `samples.len()` is not a multiple of
    /// `self.num_samples()`, `spec_out.len()` does not match `batch * self.num_tones()`, or size
    /// calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed
    /// `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn fft_real_batch_with(
        &self,
        samples: &[S],
        spec_out: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.core.fft_real_batch_with(samples, spec_out, workspace)
    }

    /// Execute batched real torus synthesis (`specs.len() == batch * num_tones`,
    /// `out_samples.len() == batch * num_samples`).
    ///
    /// Replays a plan-cached hardware `MTLIndirectCommandBuffer` backed by heap-pinned Unified
    /// Memory staging buffers for zero steady-state GPU or host heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `specs` or `out_samples` lengths are mismatched or
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn ifft_real_batch(
        &self,
        specs: &[Complex<S>],
        out_samples: &mut [S],
    ) -> Result<(), MetalFftError> {
        self.core.ifft_real_batch(specs, out_samples)
    }

    /// Execute batched real torus analysis (`samples.len() == batch * num_samples`,
    /// `spec_out.len() == batch * num_tones`).
    ///
    /// Replays a plan-cached hardware `MTLIndirectCommandBuffer` backed by heap-pinned Unified
    /// Memory staging buffers for zero steady-state GPU or host heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `samples` or `spec_out` lengths are mismatched or
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn fft_real_batch(
        &self,
        samples: &[S],
        spec_out: &mut [Complex<S>],
    ) -> Result<(), MetalFftError> {
        self.core.fft_real_batch(samples, spec_out)
    }

    /// Convenience single real torus synthesis (`spec -> real samples`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `spec.len() != self.num_tones()` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn ifft_real(&self, spec: &[Complex<S>]) -> Result<Vec<S>, MetalFftError> {
        if spec.len() != self.num_tones() {
            return Err(FftError::LengthMismatch {
                expected: self.num_tones(),
                actual: spec.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; self.num_samples()];
        self.ifft_real_batch(spec, &mut out)?;
        Ok(out)
    }

    /// Convenience single real torus analysis (`real samples -> canonical tones`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `samples.len() != self.num_samples()` or on size
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed
    /// `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn fft_real(&self, samples: &[S]) -> Result<Vec<Complex<S>>, MetalFftError> {
        if samples.len() != self.num_samples() {
            return Err(FftError::LengthMismatch {
                expected: self.num_samples(),
                actual: samples.len(),
            }
            .into());
        }

        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.num_tones()];
        self.fft_real_batch(samples, &mut out)?;
        Ok(out)
    }

    /// Stream multiple real torus syntheses into caller-owned slices with double-buffered
    /// asynchronous [`cauldrun_metal::MetalFlight`] CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if slice counts or lengths mismatch, or
    /// [`MetalFftError::Metal`] if GPU allocation or asynchronous execution fails.
    pub fn ifft_real_stream_into(
        &self,
        specs: &[&[Complex<S>]],
        outputs: &mut [&mut [S]],
    ) -> Result<(), MetalFftError> {
        self.core.ifft_real_stream_into(specs, outputs)
    }

    /// Stream multiple real torus syntheses with double-buffered asynchronous
    /// [`cauldrun_metal::MetalFlight`] CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// See [`Self::ifft_real_stream_into`].
    pub fn ifft_real_stream(&self, specs: &[&[Complex<S>]]) -> Result<Vec<Vec<S>>, MetalFftError> {
        let mut outs = vec![vec![S::ZERO; self.num_samples()]; specs.len()];
        let mut slices: Vec<&mut [S]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
        self.ifft_real_stream_into(specs, &mut slices)?;
        Ok(outs)
    }

    /// Stream multiple real torus analyses into caller-owned slices with double-buffered
    /// asynchronous [`cauldrun_metal::MetalFlight`] CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if slice counts or lengths mismatch, or
    /// [`MetalFftError::Metal`] if GPU allocation or asynchronous execution fails.
    pub fn fft_real_stream_into(
        &self,
        samples: &[&[S]],
        outputs: &mut [&mut [Complex<S>]],
    ) -> Result<(), MetalFftError> {
        self.core.fft_real_stream_into(samples, outputs)
    }

    /// Stream multiple real torus analyses with double-buffered asynchronous
    /// [`cauldrun_metal::MetalFlight`] CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// See [`Self::fft_real_stream_into`].
    pub fn fft_real_stream(&self, samples: &[&[S]]) -> Result<Vec<Vec<Complex<S>>>, MetalFftError> {
        let mut outs = vec![vec![Complex::new(S::ZERO, S::ZERO); self.num_tones()]; samples.len()];
        let mut slices: Vec<&mut [Complex<S>]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
        self.fft_real_stream_into(samples, &mut slices)?;
        Ok(outs)
    }
}
