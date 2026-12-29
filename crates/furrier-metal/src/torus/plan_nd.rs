//! Apple Silicon Metal GPU batched multi-tone (`1 <= D <= 3`) real Harmonic Balance torus FFT plan.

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
use crate::plan3d::MetalRfftPlan3D;
use crate::rfft::MetalRfftPlan;
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

use super::engine::TorusCore;
use super::mapping::{
    MAP_CONJUGATED, MAP_DC_COL, MAP_DC0, MAP_DIRECT, MetalTorusTruncation, TorusRfftBackend,
    alloc_dense_scatter_table, alloc_mapping_table, compute_torus_dim,
};

#[derive(Clone, Copy)]
struct ToneEnumCfg<'a> {
    freqs_hz: &'a [f64],
    harmonics: &'a [i32],
    truncation: MetalTorusTruncation,
    eps: f64,
}

/// Recursively enumerate canonical N-D harmonic index vectors under `Box` or `Diamond` truncation.
fn enumerate_nd_tones(
    dim: usize,
    cfg: ToneEnumCfg<'_>,
    diamond_acc: f64,
    current: &mut Vec<i32>,
    out: &mut Vec<(f64, Vec<i32>)>,
) {
    let ToneEnumCfg {
        freqs_hz,
        harmonics,
        truncation,
        eps,
    } = cfg;
    let d_total = freqs_hz.len();
    if dim == d_total {
        if current.iter().all(|&k| k == 0) {
            return;
        }

        let f: f64 = current
            .iter()
            .zip(freqs_hz.iter())
            .map(|(&k, &f_i)| (k as f64) * f_i)
            .sum();

        let keep = if f > eps {
            true
        } else if f < -eps {
            false
        } else {
            current.iter().find(|&&k| k != 0).is_some_and(|&k| k > 0)
        };

        if keep {
            out.push((f.max(0.0), current.clone()));
        }

        return;
    }

    let h = harmonics[dim];
    let inv_h = 1.0 / (h as f64);

    for k in -h..=h {
        let next_acc = diamond_acc + (k.abs() as f64) * inv_h;
        if truncation == MetalTorusTruncation::Diamond && next_acc > 1.0 + 1e-12 {
            continue;
        }

        current.push(k);
        enumerate_nd_tones(dim + 1, cfg, next_acc, current, out);
        current.pop();
    }
}

/// Apple Silicon Metal GPU batched multi-tone (`1 <= D <= 3`) real Harmonic Balance torus FFT plan.
///
/// Backed by [`MetalRfftPlan`] (`D = 1`), [`MetalRfftPlan2D`] (`D = 2`), or [`MetalRfftPlan3D`]
/// (`D = 3`, e.g., LO + two RF tones for nonlinear RF mixers), running scatter/gather and
/// multidimensional real FFTs inside a single `MTLCommandBuffer`.
///
/// ```rust
/// use furrier_core::Complex64;
/// use furrier_metal::{MetalContext, MetalTorusPlanNd, MetalTorusTruncation};
///
/// if MetalContext::global().is_some() {
///     let plan = MetalTorusPlanNd::<f64>::new(
///         &[1.0e9, 1.1e9, 1.11e9],
///         &[2, 1, 1],
///         MetalTorusTruncation::Diamond,
///         2,
///     )
///     .unwrap();
///     let mut spec = vec![Complex64::new(0.0, 0.0); plan.num_tones()];
///     spec[0] = Complex64::new(0.25, 0.0);
///     spec[1] = Complex64::new(0.5, 0.25);
///     let samples = plan.ifft_real(&spec).unwrap();
///     let back = plan.fft_real(&samples).unwrap();
///     assert!((back[1].re - 0.5).abs() < 1e-11);
/// }
/// ```
pub struct MetalTorusPlanNd<S: MetalScalar> {
    num_dims: usize,
    base_freqs_hz: Vec<f64>,
    tones_flat: Vec<i32>,
    freqs_hz: Vec<f64>,
    omegas: Vec<f64>,
    grid_shape: Vec<usize>,
    core: TorusCore<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalTorusPlanNd<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalTorusPlanNd")
            .field("scalar", &S::LABEL)
            .field("num_dims", &self.num_dims)
            .field("num_tones", &self.freqs_hz.len())
            .field("grid_shape", &self.grid_shape)
            .finish()
    }
}

impl<S: MetalScalar> MetalTorusPlanNd<S> {
    /// Construct a GPU multi-tone Harmonic Balance torus plan for `1 <= freqs_hz.len() <= 3`
    /// fundamental frequencies, per-tone harmonic orders `harmonics`, `truncation` (`Box` or
    /// `Diamond`), and anti-aliasing factor `oversample >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::UnsupportedTransform`] when `freqs_hz.len() > 3`, or
    /// [`FftError::InvalidParameter`] / [`FftError::LengthMismatch`] on invalid configuration.
    pub fn new(
        freqs_hz: &[f64],
        harmonics: &[usize],
        truncation: MetalTorusTruncation,
        oversample: usize,
    ) -> Result<Self, MetalFftError> {
        let num_dims = freqs_hz.len();
        if num_dims == 0 {
            return Err(FftError::InvalidParameter {
                message: "MetalTorusPlanNd requires at least 1 fundamental frequency".into(),
            }
            .into());
        }

        if harmonics.len() != num_dims {
            return Err(FftError::LengthMismatch {
                expected: num_dims,
                actual: harmonics.len(),
            }
            .into());
        }

        if num_dims > 3 {
            return Err(MetalFftError::UnsupportedTransform {
                message: format!(
                    "MetalTorusPlanNd supports 1 to 3 fundamental tones on GPU (got {num_dims})"
                ),
            });
        }

        if oversample == 0 {
            return Err(FftError::InvalidParameter {
                message: "oversample must be at least 1".into(),
            }
            .into());
        }

        let mut harms_i32 = Vec::with_capacity(num_dims);
        let mut f_scale = 0.0_f64;

        for (&f_hz, &h) in freqs_hz.iter().zip(harmonics.iter()) {
            if !f_hz.is_finite() || f_hz <= 0.0 {
                return Err(FftError::InvalidParameter {
                    message: "all torus fundamental frequencies must be positive and finite".into(),
                }
                .into());
            }

            if h == 0 {
                return Err(FftError::InvalidParameter {
                    message: "all torus harmonic orders must be at least 1".into(),
                }
                .into());
            }

            let hi = i32::try_from(h).map_err(|_| FftError::InvalidParameter {
                message: "harmonic order exceeds i32 range".into(),
            })?;

            harms_i32.push(hi);
            f_scale = f_scale.max(f_hz);
        }

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_extra(kernels)?;

        let mut raw_tones = Vec::new();
        let mut scratch_k = Vec::with_capacity(num_dims);
        enumerate_nd_tones(
            0,
            ToneEnumCfg {
                freqs_hz,
                harmonics: &harms_i32,
                truncation,
                eps: 1e-12 * f_scale,
            },
            0.0,
            &mut scratch_k,
            &mut raw_tones,
        );

        raw_tones.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let num_tones = 1 + raw_tones.len();
        let mut tones_flat = Vec::with_capacity(num_tones * num_dims);
        let mut out_freqs_hz = Vec::with_capacity(num_tones);
        let mut omegas = Vec::with_capacity(num_tones);

        tones_flat.resize(num_dims, 0);
        out_freqs_hz.push(0.0);
        omegas.push(0.0);

        for (f, kvec) in &raw_tones {
            tones_flat.extend_from_slice(kvec);
            out_freqs_hz.push(*f);
            omegas.push(core::f64::consts::TAU * *f);
        }

        let mut grid_shape = Vec::with_capacity(num_dims);
        let mut s_total = 1usize;

        for &h in harmonics {
            let s = compute_torus_dim(h, oversample)?;
            s_total = s_total.checked_mul(s).ok_or(FftError::SizeOverflow)?;
            grid_shape.push(s);
        }

        let _ = to_u32(s_total)?;

        let (backend, sc, spec_buf_len) = match num_dims {
            1 => {
                let p = MetalRfftPlan::<S>::new(grid_shape[0])?;
                let sc = p.spectrum_len();
                (TorusRfftBackend::Dim1(p), sc, sc)
            }
            2 => {
                let p = MetalRfftPlan2D::<S>::new(grid_shape[0], grid_shape[1])?;
                let (sr, sc) = p.spectrum_shape();
                (TorusRfftBackend::Dim2(p), sc, sr * sc)
            }
            3 => {
                let p = MetalRfftPlan3D::<S>::new(grid_shape[0], grid_shape[1], grid_shape[2])?;
                let (sd0, sd1, sc) = p.spectrum_shape();
                (TorusRfftBackend::Dim3(p), sc, sd0 * sd1 * sc)
            }
            _ => unreachable!("num_dims validated in 1..=3"),
        };

        let _ = to_u32(spec_buf_len)?;

        let mut map_entries = Vec::with_capacity(num_tones);
        map_entries.push([MAP_DC0, 0, 0, 0]);

        for t in 1..num_tones {
            let kvec = &tones_flat[t * num_dims..(t + 1) * num_dims];
            let mut pos_row = 0usize;
            let mut conj_row = 0usize;

            for d in 0..(num_dims - 1) {
                let sd = grid_shape[d];
                let md = kvec[d].rem_euclid(sd as i32) as usize;
                let cd = (-kvec[d]).rem_euclid(sd as i32) as usize;
                pos_row = pos_row * sd + md;
                conj_row = conj_row * sd + cd;
            }

            let k_last = kvec[num_dims - 1];
            if k_last == 0 {
                map_entries.push([MAP_DC_COL, to_u32(pos_row * sc)?, to_u32(conj_row * sc)?, 0]);
            } else if k_last > 0 {
                map_entries.push([MAP_DIRECT, to_u32(pos_row * sc + (k_last as usize))?, 0, 0]);
            } else {
                map_entries.push([
                    MAP_CONJUGATED,
                    to_u32(conj_row * sc + ((-k_last) as usize))?,
                    0,
                    0,
                ]);
            }
        }

        let mapping_buf = alloc_mapping_table(ctx, &map_entries)?;
        let dense_scatter_buf = alloc_dense_scatter_table(ctx, spec_buf_len, &map_entries)?;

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
            backend,
            _scalar: PhantomData,
        };

        Ok(Self {
            num_dims,
            base_freqs_hz: freqs_hz.to_vec(),
            tones_flat,
            freqs_hz: out_freqs_hz,
            omegas,
            grid_shape,
            core,
        })
    }

    /// Number of fundamental tones (dimensions `D`).
    #[must_use]
    #[inline]
    pub fn num_dims(&self) -> usize {
        self.num_dims
    }

    /// Number of canonical nonnegative tones including DC.
    #[must_use]
    #[inline]
    pub fn num_tones(&self) -> usize {
        self.freqs_hz.len()
    }

    /// Borrow the integer harmonic index vector `[k_0, ..., k_{D-1}]` for tone `index`.
    #[must_use]
    #[inline]
    pub fn tone_indices(&self, index: usize) -> &[i32] {
        &self.tones_flat[index * self.num_dims..(index + 1) * self.num_dims]
    }

    /// Physical frequencies `sum_d k_d * f_d >= 0` in Hz.
    #[must_use]
    #[inline]
    pub fn freqs_hz(&self) -> &[f64] {
        &self.freqs_hz
    }

    /// Angular frequencies `2 * pi * freqs_hz` in rad/s.
    #[must_use]
    #[inline]
    pub fn omegas(&self) -> &[f64] {
        &self.omegas
    }

    /// Update the primary fundamental frequency `f1_hz` in place, rescaling `freqs_hz` and
    /// `omegas` without reallocating Metal FFT plans or GPU buffers.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::InvalidParameter`] if `f1_hz` is not positive and finite.
    pub fn update_f1(&mut self, f1_hz: f64) -> Result<(), MetalFftError> {
        if !f1_hz.is_finite() || f1_hz <= 0.0 {
            return Err(FftError::InvalidParameter {
                message: "f1_hz must be positive and finite".into(),
            }
            .into());
        }

        self.base_freqs_hz[0] = f1_hz;
        let d = self.num_dims;
        for t in 0..self.freqs_hz.len() {
            let kvec = &self.tones_flat[t * d..(t + 1) * d];
            let f: f64 = kvec
                .iter()
                .zip(self.base_freqs_hz.iter())
                .map(|(&k, &fb)| (k as f64) * fb)
                .sum::<f64>()
                .max(0.0);
            self.freqs_hz[t] = f;
            self.omegas[t] = std::f64::consts::TAU * f;
        }

        Ok(())
    }

    /// Time/torus collocation grid dimensions `[s_0, ..., s_{D-1}]`.
    #[must_use]
    #[inline]
    pub fn grid_shape(&self) -> &[usize] {
        &self.grid_shape
    }

    /// Total time/torus sample count `prod(grid_shape)`.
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

    /// Record batched real N-D torus synthesis (`spec -> real_out`) into `graph`.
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

    /// Record batched real N-D torus analysis (`samples_work -> spec_out`) into `graph`.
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

    /// Pre-encode batched real N-D torus synthesis (`spec -> real_out`) into a lifetime-checked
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

    /// Pre-encode batched real N-D torus analysis (`samples_work -> spec_out`) into a
    /// lifetime-checked [`PreparedMetalGraph`] backed by a hardware `MTLIndirectCommandBuffer`
    /// for `< 5 µs` zero-allocation repeated replay.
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

    /// Execute batched real N-D torus synthesis directly on Unified-Memory [`SharedMetalBuffer`]s.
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

    /// Execute batched real N-D torus analysis directly on Unified-Memory [`SharedMetalBuffer`]s.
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

    /// Execute batched real N-D torus synthesis reusing pooled Unified-Memory buffers in `workspace`.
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

    /// Execute batched real N-D torus analysis reusing pooled Unified-Memory buffers in `workspace`.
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

    /// Execute batched real N-D torus synthesis (`specs.len() == batch * num_tones`,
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

    /// Execute batched real N-D torus analysis (`samples.len() == batch * num_samples`,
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

    /// Convenience single real N-D torus synthesis (`spec -> real samples`).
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

    /// Convenience single real N-D torus analysis (`real samples -> canonical tones`).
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

    /// Stream multiple real N-D torus syntheses into caller-owned slices with double-buffered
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

    /// Stream multiple real N-D torus syntheses with double-buffered asynchronous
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

    /// Stream multiple real N-D torus analyses into caller-owned slices with double-buffered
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

    /// Stream multiple real N-D torus analyses with double-buffered asynchronous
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
