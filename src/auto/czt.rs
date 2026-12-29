use std::fmt;
use std::vec;
use std::vec::Vec;

use crate::core::{Complex, CztPlan, FftError};

#[cfg(feature = "parallel")]
use crate::parallel::{
    DispatchOptions, WorkScheduler, par_czt_batch_with, par_czt_real_batch_with,
};

#[cfg(feature = "metal")]
use crate::metal::MetalCztPlan;

#[cfg(feature = "hip")]
use crate::hip::HipCztPlan;

use super::workspace::host_validate_bytes;
use super::{AutoBackend, AutoDeviceBuffer, AutoError, AutoScalar, AutoWorkspace, SpectralEngine};

// ============================================================================
// AutoCztPlan<F>: Backend-neutral Chirp-Z Transform / Zoom-FFT
// ============================================================================

enum AutoCztInner<F: AutoScalar> {
    Cpu(CztPlan<F>),
    #[cfg(feature = "parallel")]
    Parallel(CztPlan<F>, DispatchOptions),
    #[cfg(feature = "metal")]
    Metal(MetalCztPlan<F>),
    #[cfg(feature = "hip")]
    Hip(HipCztPlan<F>),
}

/// Unified backend-neutral Chirp-Z Transform / Zoom-FFT plan routing seamlessly across Apple
/// Metal ([`crate::metal::MetalCztPlan`]), AMD HIP ([`crate::hip::HipCztPlan`]), multi-core CPU
/// (`par_czt_batch`), and single-threaded SIMD CPU ([`CztPlan`]).
pub struct AutoCztPlan<F: AutoScalar> {
    input_len: usize,
    output_len: usize,
    backend: AutoBackend,
    inner: AutoCztInner<F>,
}

impl<F: AutoScalar> fmt::Debug for AutoCztPlan<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoCztPlan")
            .field("input_len", &self.input_len)
            .field("output_len", &self.output_len)
            .field("backend", &self.backend)
            .finish()
    }
}

impl<F: AutoScalar> AutoCztPlan<F> {
    /// Construct a general backend-neutral Chirp-Z Transform plan using `engine`
    /// (`batch_hint = 1`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if lengths or spiral parameters are invalid or backend setup fails.
    pub fn new(
        input_len: usize,
        output_len: usize,
        w: Complex<F>,
        a: Complex<F>,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        Self::with_batch_hint(input_len, output_len, w, a, 1, engine)
    }

    /// Construct a general backend-neutral Chirp-Z Transform plan sized for `batch_hint`
    /// concurrent transforms.
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn with_batch_hint(
        input_len: usize,
        output_len: usize,
        w: Complex<F>,
        a: Complex<F>,
        batch_hint: usize,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        let work = input_len
            .saturating_add(output_len)
            .saturating_mul(batch_hint.max(1));
        let backend = engine.select_backend_for::<F>(work)?;

        let inner = match backend {
            AutoBackend::Cpu => AutoCztInner::Cpu(CztPlan::<F>::new(input_len, output_len, w, a)?),
            #[cfg(feature = "parallel")]
            AutoBackend::Parallel => AutoCztInner::Parallel(
                CztPlan::<F>::new(input_len, output_len, w, a)?,
                engine.dispatch_options(),
            ),
            #[cfg(not(feature = "parallel"))]
            AutoBackend::Parallel => unreachable!("validated by select_backend"),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => {
                AutoCztInner::Metal(MetalCztPlan::<F>::new(input_len, output_len, w, a)?)
            }
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => {
                AutoCztInner::Hip(HipCztPlan::<F>::new(input_len, output_len, w, a)?)
            }
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            input_len,
            output_len,
            backend,
            inner,
        })
    }

    /// Construct a unit-circle Zoom-FFT plan spanning normalized frequencies
    /// `[f_start_norm, f_end_norm]` (`batch_hint = 1`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if parameters are invalid or backend setup fails.
    pub fn zoom_fft(
        input_len: usize,
        output_len: usize,
        f_start_norm: F,
        f_end_norm: F,
        endpoint: bool,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        Self::zoom_fft_with_batch_hint(
            input_len,
            output_len,
            f_start_norm,
            f_end_norm,
            endpoint,
            1,
            engine,
        )
    }

    /// Construct a unit-circle Zoom-FFT plan sized for `batch_hint` concurrent transforms.
    ///
    /// # Errors
    ///
    /// See [`Self::zoom_fft`].
    #[allow(clippy::too_many_arguments)]
    pub fn zoom_fft_with_batch_hint(
        input_len: usize,
        output_len: usize,
        f_start_norm: F,
        f_end_norm: F,
        endpoint: bool,
        batch_hint: usize,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        let work = input_len
            .saturating_add(output_len)
            .saturating_mul(batch_hint.max(1));
        let backend = engine.select_backend_for::<F>(work)?;

        let inner = match backend {
            AutoBackend::Cpu => AutoCztInner::Cpu(CztPlan::<F>::zoom_fft(
                input_len,
                output_len,
                f_start_norm,
                f_end_norm,
                endpoint,
            )?),
            #[cfg(feature = "parallel")]
            AutoBackend::Parallel => AutoCztInner::Parallel(
                CztPlan::<F>::zoom_fft(input_len, output_len, f_start_norm, f_end_norm, endpoint)?,
                engine.dispatch_options(),
            ),
            #[cfg(not(feature = "parallel"))]
            AutoBackend::Parallel => unreachable!("validated by select_backend"),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => AutoCztInner::Metal(MetalCztPlan::<F>::zoom_fft(
                input_len,
                output_len,
                f_start_norm,
                f_end_norm,
                endpoint,
            )?),
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => AutoCztInner::Hip(HipCztPlan::<F>::zoom_fft(
                input_len,
                output_len,
                f_start_norm,
                f_end_norm,
                endpoint,
            )?),
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            input_len,
            output_len,
            backend,
            inner,
        })
    }

    /// Construct a unit-circle Zoom-FFT plan specified in Hz for sampling rate `sample_rate_hz`
    /// (`batch_hint = 1`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if parameters are invalid or backend setup fails.
    pub fn zoom_fft_hz(
        input_len: usize,
        output_len: usize,
        f_start_hz: F,
        f_end_hz: F,
        sample_rate_hz: F,
        endpoint: bool,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        Self::zoom_fft_hz_with_batch_hint(
            input_len,
            output_len,
            f_start_hz,
            f_end_hz,
            sample_rate_hz,
            endpoint,
            1,
            engine,
        )
    }

    /// Construct a unit-circle Zoom-FFT plan in Hz sized for `batch_hint` concurrent transforms.
    ///
    /// # Errors
    ///
    /// See [`Self::zoom_fft_hz`].
    #[allow(clippy::too_many_arguments)]
    pub fn zoom_fft_hz_with_batch_hint(
        input_len: usize,
        output_len: usize,
        f_start_hz: F,
        f_end_hz: F,
        sample_rate_hz: F,
        endpoint: bool,
        batch_hint: usize,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        let work = input_len
            .saturating_add(output_len)
            .saturating_mul(batch_hint.max(1));
        let backend = engine.select_backend_for::<F>(work)?;

        let inner = match backend {
            AutoBackend::Cpu => AutoCztInner::Cpu(CztPlan::<F>::zoom_fft_hz(
                input_len,
                output_len,
                f_start_hz,
                f_end_hz,
                sample_rate_hz,
                endpoint,
            )?),
            #[cfg(feature = "parallel")]
            AutoBackend::Parallel => AutoCztInner::Parallel(
                CztPlan::<F>::zoom_fft_hz(
                    input_len,
                    output_len,
                    f_start_hz,
                    f_end_hz,
                    sample_rate_hz,
                    endpoint,
                )?,
                engine.dispatch_options(),
            ),
            #[cfg(not(feature = "parallel"))]
            AutoBackend::Parallel => unreachable!("validated by select_backend"),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => AutoCztInner::Metal(MetalCztPlan::<F>::zoom_fft_hz(
                input_len,
                output_len,
                f_start_hz,
                f_end_hz,
                sample_rate_hz,
                endpoint,
            )?),
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => AutoCztInner::Hip(HipCztPlan::<F>::zoom_fft_hz(
                input_len,
                output_len,
                f_start_hz,
                f_end_hz,
                sample_rate_hz,
                endpoint,
            )?),
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            input_len,
            output_len,
            backend,
            inner,
        })
    }

    /// Expected input length `N`.
    #[must_use]
    #[inline]
    pub const fn input_len(&self) -> usize {
        self.input_len
    }

    /// Output length `M`.
    #[must_use]
    #[inline]
    pub const fn output_len(&self) -> usize {
        self.output_len
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Execute a contiguous batch of complex-input CZTs reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on mismatched lengths or backend execution failure.
    pub fn process_batch_with(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if !input.len().is_multiple_of(self.input_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.input_len,
                actual: input.len(),
            }
            .into());
        }

        let batch = input.len() / self.input_len;
        let expected_out = batch
            .checked_mul(self.output_len)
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
            AutoCztInner::Cpu(p) => {
                for (inp, out) in input
                    .chunks_exact(self.input_len)
                    .zip(output.chunks_exact_mut(self.output_len))
                {
                    p.process_with(inp, out, ws.cpu_mut())?;
                }
            }
            #[cfg(feature = "parallel")]
            AutoCztInner::Parallel(p, opts) => {
                par_czt_batch_with(
                    WorkScheduler::global(),
                    p,
                    input,
                    output,
                    ws.cpu_mut(),
                    opts.clone(),
                )?;
            }
            #[cfg(feature = "metal")]
            AutoCztInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.process_batch_with(input, output, mws)?;
            }
            #[cfg(feature = "hip")]
            AutoCztInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.process_batch_with(input, output, hws)?;
            }
        }

        Ok(())
    }

    /// Execute a single complex-input CZT reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on mismatched lengths or backend execution failure.
    pub fn process_with(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if input.len() != self.input_len {
            return Err(FftError::LengthMismatch {
                expected: self.input_len,
                actual: input.len(),
            }
            .into());
        }

        self.process_batch_with(input, output, ws)
    }

    /// Convenience allocating single complex-input CZT.
    ///
    /// # Errors
    ///
    /// See [`Self::process_with`].
    pub fn process(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, AutoError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.output_len];
        let mut ws = AutoWorkspace::new();
        self.process_with(input, &mut out, &mut ws)?;

        Ok(out)
    }

    /// Execute a contiguous batch of real-input Zoom-FFT / CZTs reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on mismatched lengths or backend execution failure.
    pub fn process_real_batch_with(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if !input.len().is_multiple_of(self.input_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.input_len,
                actual: input.len(),
            }
            .into());
        }

        let batch = input.len() / self.input_len;
        let expected_out = batch
            .checked_mul(self.output_len)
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
            AutoCztInner::Cpu(p) => {
                for (inp, out) in input
                    .chunks_exact(self.input_len)
                    .zip(output.chunks_exact_mut(self.output_len))
                {
                    p.process_real_with(inp, out, ws.cpu_mut())?;
                }
            }
            #[cfg(feature = "parallel")]
            AutoCztInner::Parallel(p, opts) => {
                par_czt_real_batch_with(
                    WorkScheduler::global(),
                    p,
                    input,
                    output,
                    ws.cpu_mut(),
                    opts.clone(),
                )?;
            }
            #[cfg(feature = "metal")]
            AutoCztInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.process_real_batch_with(input, output, mws)?;
            }
            #[cfg(feature = "hip")]
            AutoCztInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.process_real_batch_with(input, output, hws)?;
            }
        }

        Ok(())
    }

    /// Execute a single real-input Zoom-FFT / CZT reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on mismatched lengths or backend execution failure.
    pub fn process_real_with(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if input.len() != self.input_len {
            return Err(FftError::LengthMismatch {
                expected: self.input_len,
                actual: input.len(),
            }
            .into());
        }

        self.process_real_batch_with(input, output, ws)
    }

    /// Convenience allocating single real-input Zoom-FFT / CZT.
    ///
    /// # Errors
    ///
    /// See [`Self::process_real_with`].
    pub fn process_real(&self, input: &[F]) -> Result<Vec<Complex<F>>, AutoError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.output_len];
        let mut ws = AutoWorkspace::new();
        self.process_real_with(input, &mut out, &mut ws)?;

        Ok(out)
    }

    /// Execute a batched complex-input CZT directly between resident [`AutoDeviceBuffer`]s with
    /// zero host copies on GPU backends.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan and buffer backends do not match, or the
    /// underlying backend error.
    pub fn process_device_with(
        &self,
        input: &AutoDeviceBuffer,
        output: &mut AutoDeviceBuffer,
        batch: usize,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if batch == 0 {
            return Ok(());
        }

        let in_elems = batch
            .checked_mul(self.input_len)
            .ok_or(FftError::SizeOverflow)?;
        let out_elems = batch
            .checked_mul(self.output_len)
            .ok_or(FftError::SizeOverflow)?;

        match (&self.inner, input, output) {
            (AutoCztInner::Cpu(_), AutoDeviceBuffer::Host(ib), AutoDeviceBuffer::Host(ob)) => {
                let in_need = host_validate_bytes(ib, in_elems, size_of::<Complex<F>>())?;
                let out_need = host_validate_bytes(ob, out_elems, size_of::<Complex<F>>())?;
                let mut host_in = vec![Complex::new(F::ZERO, F::ZERO); in_elems];
                let mut host_out = vec![Complex::new(F::ZERO, F::ZERO); out_elems];
                F::read_complex_le(&ib[..in_need], &mut host_in);
                self.process_batch_with(&host_in, &mut host_out, ws)?;
                F::write_complex_le(&host_out, &mut ob[..out_need]);
                Ok(())
            }
            #[cfg(feature = "parallel")]
            (
                AutoCztInner::Parallel(_, _),
                AutoDeviceBuffer::Host(ib),
                AutoDeviceBuffer::Host(ob),
            ) => {
                let in_need = host_validate_bytes(ib, in_elems, size_of::<Complex<F>>())?;
                let out_need = host_validate_bytes(ob, out_elems, size_of::<Complex<F>>())?;
                let mut host_in = vec![Complex::new(F::ZERO, F::ZERO); in_elems];
                let mut host_out = vec![Complex::new(F::ZERO, F::ZERO); out_elems];
                F::read_complex_le(&ib[..in_need], &mut host_in);
                self.process_batch_with(&host_in, &mut host_out, ws)?;
                F::write_complex_le(&host_out, &mut ob[..out_need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (AutoCztInner::Metal(p), AutoDeviceBuffer::Metal(ib), AutoDeviceBuffer::Metal(ob)) => {
                let mws = ws.metal_mut(p.context());
                p.process_shared_with(ib, ob, batch, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            (AutoCztInner::Hip(p), AutoDeviceBuffer::Hip(ib), AutoDeviceBuffer::Hip(ob)) => {
                let sb = p.scratch_bytes(batch);
                let hws = ws.hip_mut(p.context())?;
                let (flight, scratch) = hws.flight_and_scratch(sb)?;
                p.process_device(ib, ob, scratch, batch, flight)?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoCztPlan::process_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute a batched complex-input CZT directly between resident [`AutoDeviceBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::process_device_with`].
    pub fn process_device(
        &self,
        input: &AutoDeviceBuffer,
        output: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.process_device_with(input, output, batch, &mut ws)
    }

    /// Execute a batched real-input Zoom-FFT / CZT directly between resident
    /// [`AutoDeviceBuffer`]s with zero host copies on GPU backends.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan and buffer backends do not match, or the
    /// underlying backend error.
    pub fn process_real_device_with(
        &self,
        input: &AutoDeviceBuffer,
        output: &mut AutoDeviceBuffer,
        batch: usize,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if batch == 0 {
            return Ok(());
        }

        let in_elems = batch
            .checked_mul(self.input_len)
            .ok_or(FftError::SizeOverflow)?;
        let out_elems = batch
            .checked_mul(self.output_len)
            .ok_or(FftError::SizeOverflow)?;

        match (&self.inner, input, output) {
            (AutoCztInner::Cpu(_), AutoDeviceBuffer::Host(ib), AutoDeviceBuffer::Host(ob)) => {
                let in_need = host_validate_bytes(ib, in_elems, size_of::<F>())?;
                let out_need = host_validate_bytes(ob, out_elems, size_of::<Complex<F>>())?;
                let mut host_in = vec![F::ZERO; in_elems];
                let mut host_out = vec![Complex::new(F::ZERO, F::ZERO); out_elems];
                F::read_real_le(&ib[..in_need], &mut host_in);
                self.process_real_batch_with(&host_in, &mut host_out, ws)?;
                F::write_complex_le(&host_out, &mut ob[..out_need]);
                Ok(())
            }
            #[cfg(feature = "parallel")]
            (
                AutoCztInner::Parallel(_, _),
                AutoDeviceBuffer::Host(ib),
                AutoDeviceBuffer::Host(ob),
            ) => {
                let in_need = host_validate_bytes(ib, in_elems, size_of::<F>())?;
                let out_need = host_validate_bytes(ob, out_elems, size_of::<Complex<F>>())?;
                let mut host_in = vec![F::ZERO; in_elems];
                let mut host_out = vec![Complex::new(F::ZERO, F::ZERO); out_elems];
                F::read_real_le(&ib[..in_need], &mut host_in);
                self.process_real_batch_with(&host_in, &mut host_out, ws)?;
                F::write_complex_le(&host_out, &mut ob[..out_need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (AutoCztInner::Metal(p), AutoDeviceBuffer::Metal(ib), AutoDeviceBuffer::Metal(ob)) => {
                let mws = ws.metal_mut(p.context());
                p.process_real_shared_with(ib, ob, batch, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            (AutoCztInner::Hip(p), AutoDeviceBuffer::Hip(ib), AutoDeviceBuffer::Hip(ob)) => {
                let sb = p.scratch_bytes(batch);
                let hws = ws.hip_mut(p.context())?;
                let (flight, scratch) = hws.flight_and_scratch(sb)?;
                p.process_real_device(ib, ob, scratch, batch, flight)?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoCztPlan::process_real_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute a batched real-input Zoom-FFT / CZT directly between resident [`AutoDeviceBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::process_real_device_with`].
    pub fn process_real_device(
        &self,
        input: &AutoDeviceBuffer,
        output: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.process_real_device_with(input, output, batch, &mut ws)
    }
}
