//! Unified backend-neutral IEEE-754 binary16 (`FP16`) 1D complex FFT, 1D real-to-complex RFFT,
//! 2D complex FFT, and 3D complex FFT plans ([`AutoFftPlanF16`], [`AutoRfftPlanF16`],
//! [`AutoFftPlan2dF16`], [`AutoFftPlan3dF16`]).
//!
//! Automatically routes across Apple Silicon Metal `half2` SRAM kernels (`metal`), AMD ROCm HIP
//! `half2` LDS kernels (`hip`), and CPU `f32` + IEEE-754 binary16 conversion fallback (`core`)
//! with zero `unsafe` code.

use std::fmt;
use std::vec;
use std::vec::Vec;

use crate::core::{
    Complex32, Direction, FftError, FftPlan, FftPlan2D, FftPlan3D, Normalization, RfftPlan,
    complex32_to_f16_bits, f16_bits_to_complex32, f16_bits_to_f32, f32_to_f16_bits,
};

#[cfg(feature = "metal")]
use crate::metal::{
    ComplexF16, MetalFftPlan2dF16, MetalFftPlan3dF16, MetalFftPlanF16, MetalRfftPlanF16,
};

#[cfg(feature = "hip")]
use crate::hip::{HipFftPlan2dF16, HipFftPlan3dF16, HipFftPlanF16, HipRfftPlanF16};

use super::{AutoBackend, AutoError, AutoPolicy, AutoWorkspace, SpectralEngine};

#[inline]
fn select_fp16_backend(
    work: usize,
    engine: &SpectralEngine,
    label: &str,
) -> Result<AutoBackend, AutoError> {
    let mut backend = engine.select_backend_for::<f32>(work)?;

    if backend == AutoBackend::Parallel {
        if engine.policy() == AutoPolicy::ForceParallel {
            return Err(AutoError::UnsupportedBackend {
                message: std::format!("{label} does not implement the Parallel backend"),
            });
        }

        backend = AutoBackend::Cpu;
    }

    Ok(backend)
}

#[cfg(any(feature = "metal", feature = "hip"))]
#[inline]
fn is_forced_gpu(policy: AutoPolicy) -> bool {
    matches!(policy, AutoPolicy::ForceMetal | AutoPolicy::ForceHip)
}

#[inline]
fn apply_cpu_norm_c32(lane: &mut [Complex32], direction: Direction, normalization: Normalization) {
    if let Some(scale) = normalization.scale_factor(direction, lane.len()) {
        let s = scale as f32;
        for z in lane.iter_mut() {
            *z = Complex32::new(z.re * s, z.im * s);
        }
    }
}

#[cfg(feature = "metal")]
#[inline]
fn bits_to_metal_f16(src: &[[u16; 2]]) -> Vec<ComplexF16> {
    src.iter().map(|&[re, im]| ComplexF16 { re, im }).collect()
}

#[cfg(feature = "metal")]
#[inline]
fn metal_f16_to_bits(src: &[ComplexF16], dst: &mut [[u16; 2]]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = [s.re, s.im];
    }
}

// ============================================================================
// AutoFftPlanF16: 1D & Batched FP16 Complex FFT
// ============================================================================

enum AutoFftF16Inner {
    Cpu(FftPlan<f32>),
    #[cfg(feature = "metal")]
    Metal(MetalFftPlanF16),
    #[cfg(feature = "hip")]
    Hip(HipFftPlanF16),
}

/// Unified backend-neutral `FP16` (IEEE-754 binary16) storage + `FP32` compute 1D & batched
/// complex FFT plan routing across `MetalFftPlanF16`, `HipFftPlanF16`, and CPU
/// [`FftPlan<f32>`] + IEEE-754 binary16 conversion.
pub struct AutoFftPlanF16 {
    len: usize,
    backend: AutoBackend,
    inner: AutoFftF16Inner,
}

impl fmt::Debug for AutoFftPlanF16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoFftPlanF16")
            .field("len", &self.len)
            .field("backend", &self.backend)
            .finish()
    }
}

impl AutoFftPlanF16 {
    /// Construct a backend-neutral `FP16` 1D complex FFT plan for `len >= 1`.
    ///
    /// Falls back cleanly to CPU when `engine` uses `Automatic` or `PreferGpu` and `len` is
    /// outside the GPU backend's native SRAM/LDS `FP16` range.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `len == 0` or the forced backend cannot execute `len`.
    pub fn new(len: usize, engine: &SpectralEngine) -> Result<Self, AutoError> {
        if len == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let requested = select_fp16_backend(len, engine, "AutoFftPlanF16")?;
        #[cfg(any(feature = "metal", feature = "hip"))]
        let forced = is_forced_gpu(engine.policy());

        let (backend, inner) = match requested {
            AutoBackend::Cpu | AutoBackend::Parallel => (
                AutoBackend::Cpu,
                AutoFftF16Inner::Cpu(FftPlan::<f32>::new(len)?),
            ),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => match MetalFftPlanF16::new(len) {
                Ok(p) => (AutoBackend::Metal, AutoFftF16Inner::Metal(p)),
                Err(e) if forced => return Err(e.into()),
                Err(_) => (
                    AutoBackend::Cpu,
                    AutoFftF16Inner::Cpu(FftPlan::<f32>::new(len)?),
                ),
            },
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => match HipFftPlanF16::new(len) {
                Ok(p) => (AutoBackend::Hip, AutoFftF16Inner::Hip(p)),
                Err(e) if forced => return Err(e.into()),
                Err(_) => (
                    AutoBackend::Cpu,
                    AutoFftF16Inner::Cpu(FftPlan::<f32>::new(len)?),
                ),
            },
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

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Execute a batched in-place `FP16` complex FFT on packed binary16 `[u16; 2]` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `data.len()` is not a multiple of `self.len()` or execution fails.
    pub fn process_bits_batch_with(
        &self,
        data: &mut [[u16; 2]],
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
            AutoFftF16Inner::Cpu(plan) => {
                let mut tmp: Vec<Complex32> =
                    data.iter().map(|&b| f16_bits_to_complex32(b)).collect();
                let cws = ws.cpu_mut();

                for lane in tmp.chunks_exact_mut(self.len) {
                    plan.process_with(lane, direction, cws)?;
                    apply_cpu_norm_c32(lane, direction, normalization);
                }

                for (d, &z) in data.iter_mut().zip(tmp.iter()) {
                    *d = complex32_to_f16_bits(z);
                }

                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoFftF16Inner::Metal(plan) => {
                let mut buf = bits_to_metal_f16(data);
                let mws = ws.metal_mut(plan.context());
                plan.transform_batch_f16(&mut buf, batch, direction, normalization, mws)?;
                metal_f16_to_bits(&buf, data);
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoFftF16Inner::Hip(plan) => {
                let hws = ws.hip_mut(plan.context())?;

                match (direction, normalization) {
                    (Direction::Forward, Normalization::Unnormalized) => {
                        plan.forward_bits_batch_with(data, hws)?;
                    }
                    (Direction::Inverse, Normalization::Normalized) => {
                        plan.inverse_normalized_bits_batch_with(data, hws)?;
                    }
                    _ => {
                        let mut tmp: Vec<Complex32> =
                            data.iter().map(|&b| f16_bits_to_complex32(b)).collect();
                        let cpu = FftPlan::<f32>::new(self.len)?;
                        for lane in tmp.chunks_exact_mut(self.len) {
                            cpu.process_with(lane, direction, ws.cpu_mut())?;
                            apply_cpu_norm_c32(lane, direction, normalization);
                        }
                        for (d, &z) in data.iter_mut().zip(tmp.iter()) {
                            *d = complex32_to_f16_bits(z);
                        }
                    }
                }

                Ok(())
            }
        }
    }

    /// Execute a batched in-place `FP16` complex FFT converting [`Complex32`] to/from binary16.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `data.len()` is not a multiple of `self.len()` or execution fails.
    pub fn process_f32_batch_with(
        &self,
        data: &mut [Complex32],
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
            AutoFftF16Inner::Cpu(plan) => {
                for z in data.iter_mut() {
                    *z = f16_bits_to_complex32(complex32_to_f16_bits(*z));
                }

                let cws = ws.cpu_mut();
                for lane in data.chunks_exact_mut(self.len) {
                    plan.process_with(lane, direction, cws)?;
                    apply_cpu_norm_c32(lane, direction, normalization);
                }

                for z in data.iter_mut() {
                    *z = f16_bits_to_complex32(complex32_to_f16_bits(*z));
                }

                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoFftF16Inner::Metal(plan) => {
                let mws = ws.metal_mut(plan.context());
                plan.transform_batch_f32(data, batch, direction, normalization, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoFftF16Inner::Hip(plan) => {
                let hws = ws.hip_mut(plan.context())?;

                match (direction, normalization) {
                    (Direction::Forward, Normalization::Unnormalized) => {
                        plan.forward_f32_batch_with(data, hws)?;
                    }
                    (Direction::Inverse, Normalization::Normalized) => {
                        plan.inverse_normalized_f32_batch_with(data, hws)?;
                    }
                    _ => {
                        for z in data.iter_mut() {
                            *z = f16_bits_to_complex32(complex32_to_f16_bits(*z));
                        }
                        let cpu = FftPlan::<f32>::new(self.len)?;
                        for lane in data.chunks_exact_mut(self.len) {
                            cpu.process_with(lane, direction, ws.cpu_mut())?;
                            apply_cpu_norm_c32(lane, direction, normalization);
                        }
                        for z in data.iter_mut() {
                            *z = f16_bits_to_complex32(complex32_to_f16_bits(*z));
                        }
                    }
                }

                Ok(())
            }
        }
    }

    /// Execute a single in-place forward `FP16` complex FFT on [`Complex32`].
    ///
    /// # Errors
    ///
    /// See [`Self::process_f32_batch_with`].
    pub fn forward_f32_with(
        &self,
        buf: &mut [Complex32],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if buf.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buf.len(),
            }
            .into());
        }

        self.process_f32_batch_with(buf, Direction::Forward, Normalization::Unnormalized, ws)
    }

    /// Execute a single in-place `1 / N`-normalized inverse `FP16` complex FFT on [`Complex32`].
    ///
    /// # Errors
    ///
    /// See [`Self::process_f32_batch_with`].
    pub fn inverse_normalized_f32_with(
        &self,
        buf: &mut [Complex32],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if buf.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buf.len(),
            }
            .into());
        }

        self.process_f32_batch_with(buf, Direction::Inverse, Normalization::Normalized, ws)
    }
}

// ============================================================================
// AutoRfftPlanF16: 1D & Batched FP16 Real-to-Complex FFT
// ============================================================================

enum AutoRfftF16Inner {
    Cpu(RfftPlan<f32>),
    #[cfg(feature = "metal")]
    Metal(MetalRfftPlanF16),
    #[cfg(feature = "hip")]
    Hip(HipRfftPlanF16),
}

/// Unified backend-neutral `FP16` (IEEE-754 binary16) real-to-complex 1D & batched RFFT/IRFFT
/// plan routing across `MetalRfftPlanF16`, `HipRfftPlanF16`, and CPU [`RfftPlan<f32>`] +
/// binary16 conversion.
pub struct AutoRfftPlanF16 {
    len: usize,
    backend: AutoBackend,
    inner: AutoRfftF16Inner,
}

impl fmt::Debug for AutoRfftPlanF16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoRfftPlanF16")
            .field("len", &self.len)
            .field("spectrum_len", &self.spectrum_len())
            .field("backend", &self.backend)
            .finish()
    }
}

impl AutoRfftPlanF16 {
    /// Construct a backend-neutral `FP16` real-to-complex FFT plan for `len >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `len == 0` or the forced backend cannot execute `len`.
    pub fn new(len: usize, engine: &SpectralEngine) -> Result<Self, AutoError> {
        if len == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let requested = select_fp16_backend(len, engine, "AutoRfftPlanF16")?;
        #[cfg(any(feature = "metal", feature = "hip"))]
        let forced = is_forced_gpu(engine.policy());

        let (backend, inner) = match requested {
            AutoBackend::Cpu | AutoBackend::Parallel => (
                AutoBackend::Cpu,
                AutoRfftF16Inner::Cpu(RfftPlan::<f32>::new(len)?),
            ),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => match MetalRfftPlanF16::new(len) {
                Ok(p) => (AutoBackend::Metal, AutoRfftF16Inner::Metal(p)),
                Err(e) if forced => return Err(e.into()),
                Err(_) => (
                    AutoBackend::Cpu,
                    AutoRfftF16Inner::Cpu(RfftPlan::<f32>::new(len)?),
                ),
            },
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => match HipRfftPlanF16::new(len) {
                Ok(p) => (AutoBackend::Hip, AutoRfftF16Inner::Hip(p)),
                Err(e) if forced => return Err(e.into()),
                Err(_) => (
                    AutoBackend::Cpu,
                    AutoRfftF16Inner::Cpu(RfftPlan::<f32>::new(len)?),
                ),
            },
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            len,
            backend,
            inner,
        })
    }

    /// Real transform length `N`.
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

    /// Execute a batched forward `FP16` RFFT on packed binary16 slices (`input`: `batch * N`
    /// `u16` reals -> `output`: `batch * (N / 2 + 1)` `[u16; 2]` pairs).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn forward_bits_batch_with(
        &self,
        input: &[u16],
        output: &mut [[u16; 2]],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if !input.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: input.len(),
            }
            .into());
        }

        let batch = input.len() / self.len;
        let expected_out = batch
            .checked_mul(self.spectrum_len())
            .ok_or(FftError::SizeOverflow)?;

        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        match &self.inner {
            AutoRfftF16Inner::Cpu(plan) => {
                let spec_len = self.spectrum_len();
                let mut lane_in = vec![0.0_f32; self.len];
                let mut lane_out = vec![Complex32::new(0.0, 0.0); spec_len];
                let cws = ws.cpu_mut();

                for (src_lane, dst_lane) in input
                    .chunks_exact(self.len)
                    .zip(output.chunks_exact_mut(spec_len))
                {
                    for (d, &b) in lane_in.iter_mut().zip(src_lane.iter()) {
                        *d = f16_bits_to_f32(b);
                    }
                    plan.forward_with(&lane_in, &mut lane_out, cws)?;
                    for (d, &z) in dst_lane.iter_mut().zip(lane_out.iter()) {
                        *d = complex32_to_f16_bits(z);
                    }
                }

                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoRfftF16Inner::Metal(plan) => {
                let mut out_m = vec![ComplexF16::ZERO; expected_out];
                let mws = ws.metal_mut(plan.context());
                plan.forward_batch_f16(input, &mut out_m, batch, mws)?;
                metal_f16_to_bits(&out_m, output);
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoRfftF16Inner::Hip(plan) => {
                let hws = ws.hip_mut(plan.context())?;
                plan.forward_bits_batch_with(input, output, hws)?;
                Ok(())
            }
        }
    }

    /// Execute a batched normalized (`1 / N`) inverse `FP16` IRFFT on packed binary16 slices.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn inverse_normalized_bits_batch_with(
        &self,
        spectrum: &[[u16; 2]],
        output: &mut [u16],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        let spec_len = self.spectrum_len();

        if !spectrum.len().is_multiple_of(spec_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: spec_len,
                actual: spectrum.len(),
            }
            .into());
        }

        let batch = spectrum.len() / spec_len;
        let expected_out = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;

        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        match &self.inner {
            AutoRfftF16Inner::Cpu(plan) => {
                let mut lane_in = vec![Complex32::new(0.0, 0.0); spec_len];
                let mut lane_out = vec![0.0_f32; self.len];
                let cws = ws.cpu_mut();

                for (src_lane, dst_lane) in spectrum
                    .chunks_exact(spec_len)
                    .zip(output.chunks_exact_mut(self.len))
                {
                    for (d, &b) in lane_in.iter_mut().zip(src_lane.iter()) {
                        *d = f16_bits_to_complex32(b);
                    }
                    plan.inverse_normalized_with(&lane_in, &mut lane_out, cws)?;
                    for (d, &v) in dst_lane.iter_mut().zip(lane_out.iter()) {
                        *d = f32_to_f16_bits(v);
                    }
                }

                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoRfftF16Inner::Metal(plan) => {
                let spec_m = bits_to_metal_f16(spectrum);
                let mws = ws.metal_mut(plan.context());
                plan.inverse_normalized_batch_f16(&spec_m, output, batch, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoRfftF16Inner::Hip(plan) => {
                let hws = ws.hip_mut(plan.context())?;
                plan.inverse_normalized_bits_batch_with(spectrum, output, hws)?;
                Ok(())
            }
        }
    }

    /// Execute a batched forward `FP16` RFFT from `f32` inputs to [`Complex32`] spectra.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn forward_f32_batch_with(
        &self,
        input: &[f32],
        output: &mut [Complex32],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if !input.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: input.len(),
            }
            .into());
        }

        let batch = input.len() / self.len;
        let expected_out = batch
            .checked_mul(self.spectrum_len())
            .ok_or(FftError::SizeOverflow)?;

        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        match &self.inner {
            AutoRfftF16Inner::Cpu(plan) => {
                let spec_len = self.spectrum_len();
                let mut lane_in = vec![0.0_f32; self.len];
                let cws = ws.cpu_mut();

                for (src_lane, dst_lane) in input
                    .chunks_exact(self.len)
                    .zip(output.chunks_exact_mut(spec_len))
                {
                    for (d, &v) in lane_in.iter_mut().zip(src_lane.iter()) {
                        *d = f16_bits_to_f32(f32_to_f16_bits(v));
                    }
                    plan.forward_with(&lane_in, dst_lane, cws)?;
                    for z in dst_lane.iter_mut() {
                        *z = f16_bits_to_complex32(complex32_to_f16_bits(*z));
                    }
                }

                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoRfftF16Inner::Metal(plan) => {
                let mws = ws.metal_mut(plan.context());
                plan.forward_batch_f32(input, output, batch, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoRfftF16Inner::Hip(plan) => {
                let hws = ws.hip_mut(plan.context())?;
                plan.forward_f32_batch_with(input, output, hws)?;
                Ok(())
            }
        }
    }

    /// Execute a batched normalized inverse `FP16` IRFFT from [`Complex32`] spectra to `f32`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn inverse_normalized_f32_batch_with(
        &self,
        spectrum: &[Complex32],
        output: &mut [f32],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        let spec_len = self.spectrum_len();

        if !spectrum.len().is_multiple_of(spec_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: spec_len,
                actual: spectrum.len(),
            }
            .into());
        }

        let batch = spectrum.len() / spec_len;
        let expected_out = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;

        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        match &self.inner {
            AutoRfftF16Inner::Cpu(plan) => {
                let mut lane_in = vec![Complex32::new(0.0, 0.0); spec_len];
                let cws = ws.cpu_mut();

                for (src_lane, dst_lane) in spectrum
                    .chunks_exact(spec_len)
                    .zip(output.chunks_exact_mut(self.len))
                {
                    for (d, &z) in lane_in.iter_mut().zip(src_lane.iter()) {
                        *d = f16_bits_to_complex32(complex32_to_f16_bits(z));
                    }
                    plan.inverse_normalized_with(&lane_in, dst_lane, cws)?;
                    for v in dst_lane.iter_mut() {
                        *v = f16_bits_to_f32(f32_to_f16_bits(*v));
                    }
                }

                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoRfftF16Inner::Metal(plan) => {
                let mws = ws.metal_mut(plan.context());
                plan.inverse_normalized_batch_f32(spectrum, output, batch, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoRfftF16Inner::Hip(plan) => {
                let hws = ws.hip_mut(plan.context())?;
                plan.inverse_normalized_f32_batch_with(spectrum, output, hws)?;
                Ok(())
            }
        }
    }

    /// Convenience single-vector forward `FP16` RFFT from `f32` to [`Complex32`].
    ///
    /// # Errors
    ///
    /// See [`Self::forward_f32_batch_with`].
    pub fn forward_f32(&self, input: &[f32]) -> Result<Vec<Complex32>, AutoError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            }
            .into());
        }

        let mut ws = AutoWorkspace::new();
        let mut out = vec![Complex32::new(0.0, 0.0); self.spectrum_len()];
        self.forward_f32_batch_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Convenience single-vector normalized inverse `FP16` IRFFT from [`Complex32`] to `f32`.
    ///
    /// # Errors
    ///
    /// See [`Self::inverse_normalized_f32_batch_with`].
    pub fn inverse_normalized_f32(&self, spectrum: &[Complex32]) -> Result<Vec<f32>, AutoError> {
        if spectrum.len() != self.spectrum_len() {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len(),
                actual: spectrum.len(),
            }
            .into());
        }

        let mut ws = AutoWorkspace::new();
        let mut out = vec![0.0_f32; self.len];
        self.inverse_normalized_f32_batch_with(spectrum, &mut out, &mut ws)?;
        Ok(out)
    }
}

// ============================================================================
// AutoFftPlan2dF16: 2D & Batched FP16 Complex FFT
// ============================================================================

enum AutoFft2dF16Inner {
    Cpu(FftPlan2D<f32>),
    #[cfg(feature = "metal")]
    Metal(MetalFftPlan2dF16),
    #[cfg(feature = "hip")]
    Hip(HipFftPlan2dF16),
}

/// Unified backend-neutral 2D & batched `FP16` complex FFT plan routing across
/// `MetalFftPlan2dF16`, `HipFftPlan2dF16`, and CPU [`FftPlan2D<f32>`] + IEEE-754 binary16
/// conversion.
pub struct AutoFftPlan2dF16 {
    rows: usize,
    cols: usize,
    backend: AutoBackend,
    inner: AutoFft2dF16Inner,
}

impl fmt::Debug for AutoFftPlan2dF16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoFftPlan2dF16")
            .field("shape", &(self.rows, self.cols))
            .field("backend", &self.backend)
            .finish()
    }
}

impl AutoFftPlan2dF16 {
    /// Construct a backend-neutral 2D `FP16` complex FFT plan for `(rows, cols)`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if either dimension is zero or the forced backend cannot execute it.
    pub fn new(rows: usize, cols: usize, engine: &SpectralEngine) -> Result<Self, AutoError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let work = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let requested = select_fp16_backend(work, engine, "AutoFftPlan2dF16")?;
        #[cfg(any(feature = "metal", feature = "hip"))]
        let forced = is_forced_gpu(engine.policy());

        let (backend, inner) = match requested {
            AutoBackend::Cpu | AutoBackend::Parallel => (
                AutoBackend::Cpu,
                AutoFft2dF16Inner::Cpu(FftPlan2D::<f32>::new(rows, cols)?),
            ),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => match MetalFftPlan2dF16::new(rows, cols) {
                Ok(p) => (AutoBackend::Metal, AutoFft2dF16Inner::Metal(p)),
                Err(e) if forced => return Err(e.into()),
                Err(_) => (
                    AutoBackend::Cpu,
                    AutoFft2dF16Inner::Cpu(FftPlan2D::<f32>::new(rows, cols)?),
                ),
            },
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => match HipFftPlan2dF16::new(rows, cols) {
                Ok(p) => (AutoBackend::Hip, AutoFft2dF16Inner::Hip(p)),
                Err(e) if forced => return Err(e.into()),
                Err(_) => (
                    AutoBackend::Cpu,
                    AutoFft2dF16Inner::Cpu(FftPlan2D::<f32>::new(rows, cols)?),
                ),
            },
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

    /// Matrix dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Total elements per 2D plane (`rows * cols`).
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Execute a batched in-place 2D `FP16` complex FFT on packed `[u16; 2]` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `data.len()` is not a multiple of `rows * cols` or execution fails.
    pub fn process_bits_batch_with(
        &self,
        data: &mut [[u16; 2]],
        direction: Direction,
        normalization: Normalization,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        let plane = self.len();

        if !data.len().is_multiple_of(plane) {
            return Err(FftError::BatchLengthMismatch {
                stride: plane,
                actual: data.len(),
            }
            .into());
        }

        let batch = data.len() / plane;
        if batch == 0 {
            return Ok(());
        }

        match &self.inner {
            AutoFft2dF16Inner::Cpu(plan) => {
                let mut tmp: Vec<Complex32> =
                    data.iter().map(|&b| f16_bits_to_complex32(b)).collect();
                let cws = ws.cpu_mut();

                for lane in tmp.chunks_exact_mut(plane) {
                    plan.process_with(lane, direction, cws)?;
                    apply_cpu_norm_c32(lane, direction, normalization);
                }

                for (d, &z) in data.iter_mut().zip(tmp.iter()) {
                    *d = complex32_to_f16_bits(z);
                }

                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoFft2dF16Inner::Metal(plan) => {
                let mut buf = bits_to_metal_f16(data);
                let mws = ws.metal_mut(plan.context());
                plan.transform_batch_f16(&mut buf, batch, direction, normalization, mws)?;
                metal_f16_to_bits(&buf, data);
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoFft2dF16Inner::Hip(plan) => {
                let hws = ws.hip_mut(plan.context())?;
                plan.transform_bits_batch_with(data, direction, normalization, hws)?;
                Ok(())
            }
        }
    }

    /// Execute a batched in-place 2D `FP16` complex FFT converting [`Complex32`] to/from binary16.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `data.len()` is not a multiple of `rows * cols` or execution fails.
    pub fn process_f32_batch_with(
        &self,
        data: &mut [Complex32],
        direction: Direction,
        normalization: Normalization,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        let plane = self.len();

        if !data.len().is_multiple_of(plane) {
            return Err(FftError::BatchLengthMismatch {
                stride: plane,
                actual: data.len(),
            }
            .into());
        }

        let batch = data.len() / plane;
        if batch == 0 {
            return Ok(());
        }

        match &self.inner {
            AutoFft2dF16Inner::Cpu(plan) => {
                for z in data.iter_mut() {
                    *z = f16_bits_to_complex32(complex32_to_f16_bits(*z));
                }

                let cws = ws.cpu_mut();
                for lane in data.chunks_exact_mut(plane) {
                    plan.process_with(lane, direction, cws)?;
                    apply_cpu_norm_c32(lane, direction, normalization);
                }

                for z in data.iter_mut() {
                    *z = f16_bits_to_complex32(complex32_to_f16_bits(*z));
                }

                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoFft2dF16Inner::Metal(plan) => {
                let mws = ws.metal_mut(plan.context());
                plan.transform_batch_f32(data, batch, direction, normalization, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoFft2dF16Inner::Hip(plan) => {
                let hws = ws.hip_mut(plan.context())?;
                plan.transform_f32_batch_with(data, direction, normalization, hws)?;
                Ok(())
            }
        }
    }

    /// Execute a single in-place forward 2D `FP16` complex FFT on [`Complex32`].
    ///
    /// # Errors
    ///
    /// See [`Self::process_f32_batch_with`].
    pub fn forward_f32_with(
        &self,
        buf: &mut [Complex32],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if buf.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: buf.len(),
            }
            .into());
        }

        self.process_f32_batch_with(buf, Direction::Forward, Normalization::Unnormalized, ws)
    }

    /// Execute a single in-place normalized inverse 2D `FP16` complex FFT on [`Complex32`].
    ///
    /// # Errors
    ///
    /// See [`Self::process_f32_batch_with`].
    pub fn inverse_normalized_f32_with(
        &self,
        buf: &mut [Complex32],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if buf.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: buf.len(),
            }
            .into());
        }

        self.process_f32_batch_with(buf, Direction::Inverse, Normalization::Normalized, ws)
    }
}

// ============================================================================
// AutoFftPlan3dF16: 3D & Batched FP16 Complex FFT
// ============================================================================

enum AutoFft3dF16Inner {
    Cpu(FftPlan3D<f32>),
    #[cfg(feature = "metal")]
    Metal(MetalFftPlan3dF16),
    #[cfg(feature = "hip")]
    Hip(HipFftPlan3dF16),
}

/// Unified backend-neutral 3D & batched `FP16` complex FFT plan routing across
/// `MetalFftPlan3dF16`, `HipFftPlan3dF16`, and CPU [`FftPlan3D<f32>`] + IEEE-754 binary16
/// conversion.
pub struct AutoFftPlan3dF16 {
    d0: usize,
    d1: usize,
    d2: usize,
    backend: AutoBackend,
    inner: AutoFft3dF16Inner,
}

impl fmt::Debug for AutoFftPlan3dF16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoFftPlan3dF16")
            .field("shape", &(self.d0, self.d1, self.d2))
            .field("backend", &self.backend)
            .finish()
    }
}

impl AutoFftPlan3dF16 {
    /// Construct a backend-neutral 3D `FP16` complex FFT plan for `(d0, d1, d2)`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if any dimension is zero or the forced backend cannot execute it.
    pub fn new(
        d0: usize,
        d1: usize,
        d2: usize,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        if d0 == 0 || d1 == 0 || d2 == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let work = d0
            .checked_mul(d1)
            .and_then(|v| v.checked_mul(d2))
            .ok_or(FftError::SizeOverflow)?;
        let requested = select_fp16_backend(work, engine, "AutoFftPlan3dF16")?;
        #[cfg(any(feature = "metal", feature = "hip"))]
        let forced = is_forced_gpu(engine.policy());

        let (backend, inner) = match requested {
            AutoBackend::Cpu | AutoBackend::Parallel => (
                AutoBackend::Cpu,
                AutoFft3dF16Inner::Cpu(FftPlan3D::<f32>::new(d0, d1, d2)?),
            ),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => match MetalFftPlan3dF16::new(d0, d1, d2) {
                Ok(p) => (AutoBackend::Metal, AutoFft3dF16Inner::Metal(p)),
                Err(e) if forced => return Err(e.into()),
                Err(_) => (
                    AutoBackend::Cpu,
                    AutoFft3dF16Inner::Cpu(FftPlan3D::<f32>::new(d0, d1, d2)?),
                ),
            },
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => match HipFftPlan3dF16::new(d0, d1, d2) {
                Ok(p) => (AutoBackend::Hip, AutoFft3dF16Inner::Hip(p)),
                Err(e) if forced => return Err(e.into()),
                Err(_) => (
                    AutoBackend::Cpu,
                    AutoFft3dF16Inner::Cpu(FftPlan3D::<f32>::new(d0, d1, d2)?),
                ),
            },
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            d0,
            d1,
            d2,
            backend,
            inner,
        })
    }

    /// Volume dimensions `(d0, d1, d2)`.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> (usize, usize, usize) {
        (self.d0, self.d1, self.d2)
    }

    /// Total elements per 3D volume (`d0 * d1 * d2`).
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.d0 * self.d1 * self.d2
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Execute a batched in-place 3D `FP16` complex FFT on packed `[u16; 2]` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `data.len()` is not a multiple of `d0 * d1 * d2` or execution fails.
    pub fn process_bits_batch_with(
        &self,
        data: &mut [[u16; 2]],
        direction: Direction,
        normalization: Normalization,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        let vol = self.len();

        if !data.len().is_multiple_of(vol) {
            return Err(FftError::BatchLengthMismatch {
                stride: vol,
                actual: data.len(),
            }
            .into());
        }

        let batch = data.len() / vol;
        if batch == 0 {
            return Ok(());
        }

        match &self.inner {
            AutoFft3dF16Inner::Cpu(plan) => {
                let mut tmp: Vec<Complex32> =
                    data.iter().map(|&b| f16_bits_to_complex32(b)).collect();
                let cws = ws.cpu_mut();

                for lane in tmp.chunks_exact_mut(vol) {
                    plan.process_with(lane, direction, cws)?;
                    apply_cpu_norm_c32(lane, direction, normalization);
                }

                for (d, &z) in data.iter_mut().zip(tmp.iter()) {
                    *d = complex32_to_f16_bits(z);
                }

                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoFft3dF16Inner::Metal(plan) => {
                let mut buf = bits_to_metal_f16(data);
                let mws = ws.metal_mut(plan.context());
                plan.transform_batch_f16(&mut buf, batch, direction, normalization, mws)?;
                metal_f16_to_bits(&buf, data);
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoFft3dF16Inner::Hip(plan) => {
                let hws = ws.hip_mut(plan.context())?;
                plan.transform_bits_batch_with(data, direction, normalization, hws)?;
                Ok(())
            }
        }
    }

    /// Execute a batched in-place 3D `FP16` complex FFT converting [`Complex32`] to/from binary16.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `data.len()` is not a multiple of `d0 * d1 * d2` or execution fails.
    pub fn process_f32_batch_with(
        &self,
        data: &mut [Complex32],
        direction: Direction,
        normalization: Normalization,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        let vol = self.len();

        if !data.len().is_multiple_of(vol) {
            return Err(FftError::BatchLengthMismatch {
                stride: vol,
                actual: data.len(),
            }
            .into());
        }

        let batch = data.len() / vol;
        if batch == 0 {
            return Ok(());
        }

        match &self.inner {
            AutoFft3dF16Inner::Cpu(plan) => {
                for z in data.iter_mut() {
                    *z = f16_bits_to_complex32(complex32_to_f16_bits(*z));
                }

                let cws = ws.cpu_mut();
                for lane in data.chunks_exact_mut(vol) {
                    plan.process_with(lane, direction, cws)?;
                    apply_cpu_norm_c32(lane, direction, normalization);
                }

                for z in data.iter_mut() {
                    *z = f16_bits_to_complex32(complex32_to_f16_bits(*z));
                }

                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoFft3dF16Inner::Metal(plan) => {
                let mws = ws.metal_mut(plan.context());
                plan.transform_batch_f32(data, batch, direction, normalization, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoFft3dF16Inner::Hip(plan) => {
                let hws = ws.hip_mut(plan.context())?;
                plan.transform_f32_batch_with(data, direction, normalization, hws)?;
                Ok(())
            }
        }
    }

    /// Execute a single in-place forward 3D `FP16` complex FFT on [`Complex32`].
    ///
    /// # Errors
    ///
    /// See [`Self::process_f32_batch_with`].
    pub fn forward_f32_with(
        &self,
        buf: &mut [Complex32],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if buf.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: buf.len(),
            }
            .into());
        }

        self.process_f32_batch_with(buf, Direction::Forward, Normalization::Unnormalized, ws)
    }

    /// Execute a single in-place normalized inverse 3D `FP16` complex FFT on [`Complex32`].
    ///
    /// # Errors
    ///
    /// See [`Self::process_f32_batch_with`].
    pub fn inverse_normalized_f32_with(
        &self,
        buf: &mut [Complex32],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if buf.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: buf.len(),
            }
            .into());
        }

        self.process_f32_batch_with(buf, Direction::Inverse, Normalization::Normalized, ws)
    }
}
