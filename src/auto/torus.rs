use std::fmt;
use std::vec;

use crate::core::{Complex, FftError};
use crate::spectral::{RealTorusPlanNd, TorusConfigNd};

#[cfg(feature = "metal")]
use crate::spectral::TorusTruncation;

#[cfg(feature = "parallel")]
use crate::parallel::{
    DispatchOptions, WorkScheduler, par_torus_nd_fft_batch_with, par_torus_nd_ifft_batch_with,
};

#[cfg(feature = "metal")]
use crate::metal::{MetalTorusPlanNd, MetalTorusTruncation};

#[cfg(feature = "hip")]
use crate::hip::HipTorusPlanNd;

use super::workspace::host_validate_bytes;
use super::{
    AutoBackend, AutoDeviceBuffer, AutoError, AutoPolicy, AutoScalar, AutoWorkspace, SpectralEngine,
};

// ============================================================================
// AutoTorusPlan<F>: Backend-neutral Multi-Tone Harmonic Balance Real Torus
// ============================================================================

#[cfg(feature = "spectral")]
enum AutoTorusInner<F: AutoScalar> {
    Cpu(RealTorusPlanNd<F>),
    #[cfg(feature = "parallel")]
    Parallel(RealTorusPlanNd<F>, DispatchOptions),
    #[cfg(feature = "metal")]
    Metal(Box<MetalTorusPlanNd<F>>),
    #[cfg(feature = "hip")]
    Hip(Box<HipTorusPlanNd<F>>),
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
                    inner: AutoTorusInner::Metal(Box::new(p)),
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
                    inner: AutoTorusInner::Hip(Box::new(p)),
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

    /// Number of fundamental tones (torus dimensions `D`).
    #[must_use]
    #[inline]
    pub fn num_dims(&self) -> usize {
        match &self.inner {
            AutoTorusInner::Cpu(p) => p.num_dims(),
            #[cfg(feature = "parallel")]
            AutoTorusInner::Parallel(p, _) => p.num_dims(),
            #[cfg(feature = "metal")]
            AutoTorusInner::Metal(p) => p.num_dims(),
            #[cfg(feature = "hip")]
            AutoTorusInner::Hip(p) => p.num_dims(),
        }
    }

    /// Borrow the integer harmonic index vector `[k_0, ..., k_{D-1}]` for canonical tone `index`.
    #[must_use]
    #[inline]
    pub fn tone_indices(&self, index: usize) -> &[i32] {
        match &self.inner {
            AutoTorusInner::Cpu(p) => p.tone_indices(index),
            #[cfg(feature = "parallel")]
            AutoTorusInner::Parallel(p, _) => p.tone_indices(index),
            #[cfg(feature = "metal")]
            AutoTorusInner::Metal(p) => p.tone_indices(index),
            #[cfg(feature = "hip")]
            AutoTorusInner::Hip(p) => p.tone_indices(index),
        }
    }

    /// Collect all canonical harmonic index slices `[k_0, ..., k_{D-1}]` for tones `0..num_tones()`.
    #[must_use]
    pub fn tones(&self) -> Vec<&[i32]> {
        (0..self.num_tones())
            .map(|i| self.tone_indices(i))
            .collect()
    }

    /// Physical frequencies `sum_d k_d * f_d >= 0` in Hz.
    #[must_use]
    #[inline]
    pub fn freqs_hz(&self) -> &[f64] {
        match &self.inner {
            AutoTorusInner::Cpu(p) => p.freqs_hz(),
            #[cfg(feature = "parallel")]
            AutoTorusInner::Parallel(p, _) => p.freqs_hz(),
            #[cfg(feature = "metal")]
            AutoTorusInner::Metal(p) => p.freqs_hz(),
            #[cfg(feature = "hip")]
            AutoTorusInner::Hip(p) => p.freqs_hz(),
        }
    }

    /// Angular frequencies `2 * pi * freqs_hz` in rad/s.
    #[must_use]
    #[inline]
    pub fn omegas(&self) -> &[f64] {
        match &self.inner {
            AutoTorusInner::Cpu(p) => p.omegas(),
            #[cfg(feature = "parallel")]
            AutoTorusInner::Parallel(p, _) => p.omegas(),
            #[cfg(feature = "metal")]
            AutoTorusInner::Metal(p) => p.omegas(),
            #[cfg(feature = "hip")]
            AutoTorusInner::Hip(p) => p.omegas(),
        }
    }

    /// Time/torus collocation grid dimensions `[s_0, ..., s_{D-1}]`.
    #[must_use]
    #[inline]
    pub fn grid_shape(&self) -> &[usize] {
        match &self.inner {
            AutoTorusInner::Cpu(p) => p.grid_shape(),
            #[cfg(feature = "parallel")]
            AutoTorusInner::Parallel(p, _) => p.grid_shape(),
            #[cfg(feature = "metal")]
            AutoTorusInner::Metal(p) => p.grid_shape(),
            #[cfg(feature = "hip")]
            AutoTorusInner::Hip(p) => p.grid_shape(),
        }
    }

    /// Update the primary fundamental frequency `f1_hz` in place without reallocating CPU/GPU FFT
    /// plans (ideal for autonomous oscillator Harmonic Balance frequency iteration).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `f1_hz` is not positive and finite.
    pub fn update_f1(&mut self, f1_hz: f64) -> Result<(), AutoError> {
        match &mut self.inner {
            AutoTorusInner::Cpu(p) => p.update_f1(f1_hz).map_err(Into::into),
            #[cfg(feature = "parallel")]
            AutoTorusInner::Parallel(p, _) => p.update_f1(f1_hz).map_err(Into::into),
            #[cfg(feature = "metal")]
            AutoTorusInner::Metal(p) => p.update_f1(f1_hz).map_err(Into::into),
            #[cfg(feature = "hip")]
            AutoTorusInner::Hip(p) => p.update_f1(f1_hz).map_err(Into::into),
        }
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

        let mut ws = AutoWorkspace::new();
        self.ifft_real_batch_with(specs, samples_out, &mut ws)
    }

    /// Batched torus synthesis reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on batch mismatch or backend error.
    pub fn ifft_real_batch_with(
        &self,
        specs: &[Complex<F>],
        samples_out: &mut [F],
        ws: &mut AutoWorkspace,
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
                let cws = ws.cpu_mut();
                for (s, x) in specs
                    .chunks_exact(self.num_tones)
                    .zip(samples_out.chunks_exact_mut(self.num_samples))
                {
                    p.ifft_real_with(s, x, cws)?;
                }
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoTorusInner::Parallel(p, opts) => {
                par_torus_nd_ifft_batch_with(
                    WorkScheduler::global(),
                    p,
                    specs,
                    samples_out,
                    ws.cpu_mut(),
                    opts.clone(),
                )?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoTorusInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.ifft_real_batch_with(specs, samples_out, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoTorusInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.ifft_real_batch_with(specs, samples_out, hws)?;
                Ok(())
            }
        }
    }

    /// Batched torus analysis reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on batch mismatch or backend error.
    pub fn fft_real_batch_with(
        &self,
        samples: &[F],
        specs_out: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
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
                let cws = ws.cpu_mut();
                for (x, s) in samples
                    .chunks_exact(self.num_samples)
                    .zip(specs_out.chunks_exact_mut(self.num_tones))
                {
                    p.fft_real_with(x, s, cws)?;
                }
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoTorusInner::Parallel(p, opts) => {
                par_torus_nd_fft_batch_with(
                    WorkScheduler::global(),
                    p,
                    samples,
                    specs_out,
                    ws.cpu_mut(),
                    opts.clone(),
                )?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoTorusInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.fft_real_batch_with(samples, specs_out, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoTorusInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.fft_real_batch_with(samples, specs_out, hws)?;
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
        let mut ws = AutoWorkspace::new();
        self.fft_real_batch_with(samples, specs_out, &mut ws)
    }

    /// Execute `batch` torus syntheses (`spec -> real_out`) directly on resident
    /// [`AutoDeviceBuffer`]s reusing pooled scratch and streams in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan and buffer backends do not match, or
    /// the underlying backend error on size mismatch / execution failure.
    pub fn ifft_real_device_with(
        &self,
        spec: &AutoDeviceBuffer,
        real_out: &mut AutoDeviceBuffer,
        batch: usize,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match (&self.inner, spec, real_out) {
            (
                AutoTorusInner::Cpu(_),
                AutoDeviceBuffer::Host(sbytes),
                AutoDeviceBuffer::Host(rbytes),
            ) => {
                let s_elems = batch
                    .checked_mul(self.num_tones)
                    .ok_or(FftError::SizeOverflow)?;
                let r_elems = batch
                    .checked_mul(self.num_samples)
                    .ok_or(FftError::SizeOverflow)?;
                let s_need = host_validate_bytes(sbytes, s_elems, size_of::<Complex<F>>())?;
                let r_need = host_validate_bytes(rbytes, r_elems, size_of::<F>())?;
                let mut host_s = vec![Complex::new(F::ZERO, F::ZERO); s_elems];
                let mut host_r = vec![F::ZERO; r_elems];
                F::read_complex_le(&sbytes[..s_need], &mut host_s);
                self.ifft_real_batch_with(&host_s, &mut host_r, ws)?;
                F::write_real_le(&host_r, &mut rbytes[..r_need]);
                Ok(())
            }
            #[cfg(feature = "parallel")]
            (
                AutoTorusInner::Parallel(_, _),
                AutoDeviceBuffer::Host(sbytes),
                AutoDeviceBuffer::Host(rbytes),
            ) => {
                let s_elems = batch
                    .checked_mul(self.num_tones)
                    .ok_or(FftError::SizeOverflow)?;
                let r_elems = batch
                    .checked_mul(self.num_samples)
                    .ok_or(FftError::SizeOverflow)?;
                let s_need = host_validate_bytes(sbytes, s_elems, size_of::<Complex<F>>())?;
                let r_need = host_validate_bytes(rbytes, r_elems, size_of::<F>())?;
                let mut host_s = vec![Complex::new(F::ZERO, F::ZERO); s_elems];
                let mut host_r = vec![F::ZERO; r_elems];
                F::read_complex_le(&sbytes[..s_need], &mut host_s);
                self.ifft_real_batch_with(&host_s, &mut host_r, ws)?;
                F::write_real_le(&host_r, &mut rbytes[..r_need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (
                AutoTorusInner::Metal(p),
                AutoDeviceBuffer::Metal(sbuf),
                AutoDeviceBuffer::Metal(rbuf),
            ) => {
                let sb = p.scratch_bytes(batch).max(16);
                let scratch = ws.metal_mut(p.context()).scratch_buffer(sb)?;
                p.ifft_real_shared(sbuf, rbuf, scratch, batch)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            (AutoTorusInner::Hip(p), AutoDeviceBuffer::Hip(sbuf), AutoDeviceBuffer::Hip(rbuf)) => {
                let sb = p.scratch_bytes(batch).max(16);
                let hws = ws.hip_mut(p.context())?;
                let (flight, scratch) = hws.flight_and_scratch(sb)?;
                p.ifft_real_batch_device(sbuf, rbuf, scratch, batch, flight)?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoTorusPlan::ifft_real_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute `batch` torus syntheses (`spec -> real_out`) directly on resident
    /// [`AutoDeviceBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::ifft_real_device_with`].
    pub fn ifft_real_device(
        &self,
        spec: &AutoDeviceBuffer,
        real_out: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.ifft_real_device_with(spec, real_out, batch, &mut ws)
    }

    /// Execute `batch` torus analyses (`samples_work -> spec_out`) directly on resident
    /// [`AutoDeviceBuffer`]s reusing pooled scratch and streams in `ws`.
    ///
    /// `samples_work` may be overwritten in place as working storage during Metal GPU execution.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan and buffer backends do not match, or
    /// the underlying backend error on size mismatch / execution failure.
    pub fn fft_real_device_with(
        &self,
        samples_work: &mut AutoDeviceBuffer,
        spec_out: &mut AutoDeviceBuffer,
        batch: usize,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match (&self.inner, samples_work, spec_out) {
            (
                AutoTorusInner::Cpu(_),
                AutoDeviceBuffer::Host(rbytes),
                AutoDeviceBuffer::Host(sbytes),
            ) => {
                let r_elems = batch
                    .checked_mul(self.num_samples)
                    .ok_or(FftError::SizeOverflow)?;
                let s_elems = batch
                    .checked_mul(self.num_tones)
                    .ok_or(FftError::SizeOverflow)?;
                let r_need = host_validate_bytes(rbytes, r_elems, size_of::<F>())?;
                let s_need = host_validate_bytes(sbytes, s_elems, size_of::<Complex<F>>())?;
                let mut host_r = vec![F::ZERO; r_elems];
                let mut host_s = vec![Complex::new(F::ZERO, F::ZERO); s_elems];
                F::read_real_le(&rbytes[..r_need], &mut host_r);
                self.fft_real_batch_with(&host_r, &mut host_s, ws)?;
                F::write_complex_le(&host_s, &mut sbytes[..s_need]);
                Ok(())
            }
            #[cfg(feature = "parallel")]
            (
                AutoTorusInner::Parallel(_, _),
                AutoDeviceBuffer::Host(rbytes),
                AutoDeviceBuffer::Host(sbytes),
            ) => {
                let r_elems = batch
                    .checked_mul(self.num_samples)
                    .ok_or(FftError::SizeOverflow)?;
                let s_elems = batch
                    .checked_mul(self.num_tones)
                    .ok_or(FftError::SizeOverflow)?;
                let r_need = host_validate_bytes(rbytes, r_elems, size_of::<F>())?;
                let s_need = host_validate_bytes(sbytes, s_elems, size_of::<Complex<F>>())?;
                let mut host_r = vec![F::ZERO; r_elems];
                let mut host_s = vec![Complex::new(F::ZERO, F::ZERO); s_elems];
                F::read_real_le(&rbytes[..r_need], &mut host_r);
                self.fft_real_batch_with(&host_r, &mut host_s, ws)?;
                F::write_complex_le(&host_s, &mut sbytes[..s_need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (
                AutoTorusInner::Metal(p),
                AutoDeviceBuffer::Metal(rbuf),
                AutoDeviceBuffer::Metal(sbuf),
            ) => {
                let sb = p.scratch_bytes(batch).max(16);
                let scratch = ws.metal_mut(p.context()).scratch_buffer(sb)?;
                p.fft_real_shared(rbuf, sbuf, scratch, batch)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            (AutoTorusInner::Hip(p), AutoDeviceBuffer::Hip(rbuf), AutoDeviceBuffer::Hip(sbuf)) => {
                let sb = p.scratch_bytes(batch).max(16);
                let hws = ws.hip_mut(p.context())?;
                let (flight, scratch) = hws.flight_and_scratch(sb)?;
                p.fft_real_batch_device(rbuf, sbuf, scratch, batch, flight)?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoTorusPlan::fft_real_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute `batch` torus analyses (`samples_work -> spec_out`) directly on resident
    /// [`AutoDeviceBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::fft_real_device_with`].
    pub fn fft_real_device(
        &self,
        samples_work: &mut AutoDeviceBuffer,
        spec_out: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.fft_real_device_with(samples_work, spec_out, batch, &mut ws)
    }
}
