use std::fmt;
use std::vec;
use std::vec::Vec;

use crate::core::{Complex64, FftError};
use crate::spectral::{
    ApftAliasingReport, ApftConfig, ApftPlan, Detrend, PsdReport, WelchOptions, WelchPlan,
};

#[cfg(feature = "metal")]
use crate::spectral::{SpectrumScaling, SpectrumSides};

#[cfg(feature = "parallel")]
use crate::parallel::{DispatchOptions, WorkScheduler, par_welch};

#[cfg(feature = "metal")]
use crate::metal::{MetalApftPlan, MetalContext, MetalWelchPlan};

#[cfg(feature = "hip")]
use crate::hip::{HipApftPlan, HipFftPrecision, HipWelchPlan};

use super::sealed;
use super::workspace::host_validate_bytes;
use super::{
    AutoBackend, AutoDeviceBuffer, AutoError, AutoPolicy, AutoScalar, AutoWorkspace, SpectralEngine,
};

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
                let plan = MetalApftPlan::<f64>::with_context(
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
                let plan = HipApftPlan::<f64>::from_matrices(
                    cpu.freqs_hz(),
                    cpu.sample_times(),
                    cpu.inverse_matrix(),
                    cpu.forward_matrix(),
                    cpu.condition_number(),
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

    /// Borrow the integer harmonic index vector `[k_0, ..., k_{D-1}]` for canonical tone `index`.
    #[must_use]
    #[inline]
    pub fn tone_indices(&self, index: usize) -> &[i32] {
        self.cpu.tone_indices(index)
    }

    /// Physical frequencies `sum_d k_d * f_d >= 0` in Hz (`freqs_hz()[0] == 0.0`).
    #[must_use]
    #[inline]
    pub fn freqs_hz(&self) -> &[f64] {
        self.cpu.freqs_hz()
    }

    /// Angular frequencies `2 * pi * freqs_hz` in rad/s.
    #[must_use]
    #[inline]
    pub fn omegas(&self) -> &[f64] {
        self.cpu.omegas()
    }

    /// Compute conditioning, Gram-matrix orthogonality, frequency-spacing, and truncation
    /// compression diagnostics for this APFT plan.
    #[must_use]
    pub fn aliasing_report(&self) -> ApftAliasingReport {
        self.cpu.aliasing_report()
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

    /// Execute batched APFT synthesis reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on batch mismatch or backend error.
    pub fn freq_to_time_batch_with(
        &self,
        spectra: &[Complex64],
        samples: &mut [f64],
        ws: &mut AutoWorkspace,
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
                self.cpu
                    .freq_to_time_batch_with(spectra, samples, ws.cpu_mut())?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoApftBackendPlan::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.freq_to_time_batch(spectra, samples, _batch, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoApftBackendPlan::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.inverse_real_batch_with(spectra, samples, hws)?;
                Ok(())
            }
        }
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
        let mut ws = AutoWorkspace::new();
        self.freq_to_time_batch_with(spectra, samples, &mut ws)
    }

    /// Execute batched APFT analysis reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on batch mismatch or backend error.
    pub fn time_to_freq_batch_with(
        &self,
        samples: &[f64],
        spectra: &mut [Complex64],
        ws: &mut AutoWorkspace,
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
                self.cpu
                    .time_to_freq_batch_with(samples, spectra, ws.cpu_mut())?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoApftBackendPlan::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.time_to_freq_batch(samples, spectra, _batch, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoApftBackendPlan::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.forward_real_batch_with(samples, spectra, hws)?;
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
        let mut ws = AutoWorkspace::new();
        self.time_to_freq_batch_with(samples, spectra, &mut ws)
    }

    /// Execute batched APFT synthesis directly on resident [`AutoDeviceBuffer`]s reusing pooled
    /// streams in `ws` with zero host copies on GPU backends.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan/buffer backends do not match, or the
    /// underlying backend error.
    pub fn freq_to_time_device_with(
        &self,
        spec: &AutoDeviceBuffer,
        samples: &mut AutoDeviceBuffer,
        batch: usize,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match (&self.gpu, spec, samples) {
            (
                AutoApftBackendPlan::Cpu,
                AutoDeviceBuffer::Host(sbytes),
                AutoDeviceBuffer::Host(xbytes),
            ) => {
                let s_elems = batch
                    .checked_mul(self.num_tones())
                    .ok_or(FftError::SizeOverflow)?;
                let x_elems = batch
                    .checked_mul(self.num_samples())
                    .ok_or(FftError::SizeOverflow)?;
                let s_need = host_validate_bytes(sbytes, s_elems, size_of::<Complex64>())?;
                let x_need = host_validate_bytes(xbytes, x_elems, size_of::<f64>())?;
                let mut host_s = vec![Complex64::ZERO; s_elems];
                let mut host_x = vec![0.0_f64; x_elems];
                <f64 as sealed::Sealed>::read_complex_le(&sbytes[..s_need], &mut host_s);
                self.freq_to_time_batch_with(&host_s, &mut host_x, ws)?;
                <f64 as sealed::Sealed>::write_real_le(&host_x, &mut xbytes[..x_need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (
                AutoApftBackendPlan::Metal(p),
                AutoDeviceBuffer::Metal(sbuf),
                AutoDeviceBuffer::Metal(xbuf),
            ) => {
                p.freq_to_time_shared(sbuf, xbuf, batch)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            (
                AutoApftBackendPlan::Hip(p),
                AutoDeviceBuffer::Hip(sbuf),
                AutoDeviceBuffer::Hip(xbuf),
            ) => {
                let hws = ws.hip_mut(p.context())?;
                p.inverse_real_batch_device(sbuf, xbuf, batch, hws.flight())?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoApftPlan::freq_to_time_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute batched APFT synthesis directly on resident [`AutoDeviceBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::freq_to_time_device_with`].
    pub fn freq_to_time_device(
        &self,
        spec: &AutoDeviceBuffer,
        samples: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.freq_to_time_device_with(spec, samples, batch, &mut ws)
    }

    /// Execute batched APFT analysis directly on resident [`AutoDeviceBuffer`]s reusing pooled
    /// streams in `ws` with zero host copies on GPU backends.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan/buffer backends do not match, or the
    /// underlying backend error.
    pub fn time_to_freq_device_with(
        &self,
        samples: &AutoDeviceBuffer,
        spec: &mut AutoDeviceBuffer,
        batch: usize,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match (&self.gpu, samples, spec) {
            (
                AutoApftBackendPlan::Cpu,
                AutoDeviceBuffer::Host(xbytes),
                AutoDeviceBuffer::Host(sbytes),
            ) => {
                let x_elems = batch
                    .checked_mul(self.num_samples())
                    .ok_or(FftError::SizeOverflow)?;
                let s_elems = batch
                    .checked_mul(self.num_tones())
                    .ok_or(FftError::SizeOverflow)?;
                let x_need = host_validate_bytes(xbytes, x_elems, size_of::<f64>())?;
                let s_need = host_validate_bytes(sbytes, s_elems, size_of::<Complex64>())?;
                let mut host_x = vec![0.0_f64; x_elems];
                let mut host_s = vec![Complex64::ZERO; s_elems];
                <f64 as sealed::Sealed>::read_real_le(&xbytes[..x_need], &mut host_x);
                self.time_to_freq_batch_with(&host_x, &mut host_s, ws)?;
                <f64 as sealed::Sealed>::write_complex_le(&host_s, &mut sbytes[..s_need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (
                AutoApftBackendPlan::Metal(p),
                AutoDeviceBuffer::Metal(xbuf),
                AutoDeviceBuffer::Metal(sbuf),
            ) => {
                p.time_to_freq_shared(xbuf, sbuf, batch)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            (
                AutoApftBackendPlan::Hip(p),
                AutoDeviceBuffer::Hip(xbuf),
                AutoDeviceBuffer::Hip(sbuf),
            ) => {
                let hws = ws.hip_mut(p.context())?;
                p.forward_real_batch_device(xbuf, sbuf, batch, hws.flight())?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoApftPlan::time_to_freq_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute batched APFT analysis directly on resident [`AutoDeviceBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::time_to_freq_device_with`].
    pub fn time_to_freq_device(
        &self,
        samples: &AutoDeviceBuffer,
        spec: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.time_to_freq_device_with(samples, spec, batch, &mut ws)
    }
}

// ============================================================================
// AutoWelchPlan<F>: Backend-neutral Welch PSD Estimator
// ============================================================================

#[cfg(feature = "spectral")]
#[allow(clippy::large_enum_variant)]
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

    /// Execute batched Welch PSD directly on resident [`AutoDeviceBuffer`]s reusing pooled
    /// buffers in `ws`, returning the number of segments averaged per channel.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan and buffer backends do not match, or
    /// the underlying backend error on size mismatch / execution failure.
    pub fn psd_device_with(
        &self,
        signal: &AutoDeviceBuffer,
        output: &mut AutoDeviceBuffer,
        signal_len: usize,
        batch: usize,
        sample_rate_hz: F,
        ws: &mut AutoWorkspace,
    ) -> Result<usize, AutoError> {
        match (&self.inner, signal, output) {
            (
                AutoWelchInner::Cpu(_),
                AutoDeviceBuffer::Host(sbytes),
                AutoDeviceBuffer::Host(obytes),
            ) => {
                let s_elems = batch
                    .checked_mul(signal_len)
                    .ok_or(FftError::SizeOverflow)?;
                let o_elems = batch
                    .checked_mul(self.bins())
                    .ok_or(FftError::SizeOverflow)?;
                let s_need = host_validate_bytes(sbytes, s_elems, size_of::<F>())?;
                let o_need = host_validate_bytes(obytes, o_elems, size_of::<F>())?;
                let mut host_s = vec![F::ZERO; s_elems];
                let mut host_o = vec![F::ZERO; o_elems];
                F::read_real_le(&sbytes[..s_need], &mut host_s);
                let mut segs = 0usize;
                for (sig, out_bin) in host_s
                    .chunks_exact(signal_len)
                    .zip(host_o.chunks_exact_mut(self.bins()))
                {
                    let report = self.welch_with(sig, sample_rate_hz, ws)?;
                    out_bin.copy_from_slice(&report.values);
                    segs = report.segments;
                }
                F::write_real_le(&host_o, &mut obytes[..o_need]);
                Ok(segs)
            }
            #[cfg(feature = "parallel")]
            (
                AutoWelchInner::Parallel(_, _),
                AutoDeviceBuffer::Host(sbytes),
                AutoDeviceBuffer::Host(obytes),
            ) => {
                let s_elems = batch
                    .checked_mul(signal_len)
                    .ok_or(FftError::SizeOverflow)?;
                let o_elems = batch
                    .checked_mul(self.bins())
                    .ok_or(FftError::SizeOverflow)?;
                let s_need = host_validate_bytes(sbytes, s_elems, size_of::<F>())?;
                let o_need = host_validate_bytes(obytes, o_elems, size_of::<F>())?;
                let mut host_s = vec![F::ZERO; s_elems];
                let mut host_o = vec![F::ZERO; o_elems];
                F::read_real_le(&sbytes[..s_need], &mut host_s);
                let mut segs = 0usize;
                for (sig, out_bin) in host_s
                    .chunks_exact(signal_len)
                    .zip(host_o.chunks_exact_mut(self.bins()))
                {
                    let report = self.welch_with(sig, sample_rate_hz, ws)?;
                    out_bin.copy_from_slice(&report.values);
                    segs = report.segments;
                }
                F::write_real_le(&host_o, &mut obytes[..o_need]);
                Ok(segs)
            }
            #[cfg(feature = "metal")]
            (
                AutoWelchInner::Metal(mplan, cpu_plan),
                AutoDeviceBuffer::Metal(sbuf),
                AutoDeviceBuffer::Metal(obuf),
            ) => {
                let density = cpu_plan.options().scaling == SpectrumScaling::Density;
                let sb = mplan.scratch_bytes(signal_len, batch).max(16);
                let scratch = ws.metal_mut(mplan.context()).scratch_buffer(sb)?;
                mplan.psd_shared(
                    sbuf,
                    obuf,
                    scratch,
                    signal_len,
                    batch,
                    sample_rate_hz,
                    density,
                )?;
                Ok(mplan.segment_count(signal_len))
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoWelchPlan::psd_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute batched Welch PSD directly on resident [`AutoDeviceBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::psd_device_with`].
    pub fn psd_device(
        &self,
        signal: &AutoDeviceBuffer,
        output: &mut AutoDeviceBuffer,
        signal_len: usize,
        batch: usize,
        sample_rate_hz: F,
    ) -> Result<usize, AutoError> {
        let mut ws = AutoWorkspace::new();
        self.psd_device_with(signal, output, signal_len, batch, sample_rate_hz, &mut ws)
    }

    /// Estimate the Welch PSD of `samples` at `sample_rate_hz` reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `samples` is too short, `sample_rate_hz <= 0`, or backend
    /// execution fails.
    pub fn welch_with(
        &self,
        samples: &[F],
        sample_rate_hz: F,
        ws: &mut AutoWorkspace,
    ) -> Result<PsdReport<F>, AutoError> {
        match &self.inner {
            AutoWelchInner::Cpu(p) => Ok(p.welch_with(samples, sample_rate_hz, ws.cpu_mut())?),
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
                let mws = ws.metal_mut(mplan.context());

                mplan.psd_batch_with(
                    samples,
                    &mut values,
                    samples.len(),
                    sample_rate_hz,
                    density,
                    mws,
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
            AutoWelchInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                Ok(p.welch_with(samples, sample_rate_hz, hws)?)
            }
        }
    }

    /// Estimate the Welch PSD of `samples` at `sample_rate_hz`.
    ///
    /// # Errors
    ///
    /// See [`Self::welch_with`].
    pub fn welch(&self, samples: &[F], sample_rate_hz: F) -> Result<PsdReport<F>, AutoError> {
        let mut ws = AutoWorkspace::new();
        self.welch_with(samples, sample_rate_hz, &mut ws)
    }
}
