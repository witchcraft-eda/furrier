use std::fmt;
use std::vec;

use crate::core::{Complex, FftError, Normalization, RfftPlan, RfftPlan2D};

#[cfg(feature = "parallel")]
use crate::parallel::{
    DispatchOptions, WorkScheduler, par_irfft_2d_with, par_irfft_batch_with, par_rfft_2d_with,
    par_rfft_batch_with,
};

#[cfg(feature = "metal")]
use crate::metal::{MetalRfftPlan, MetalRfftPlan2D};

#[cfg(feature = "hip")]
use crate::hip::{HipFftPrecision, HipRfftPlan, HipRfftPlan2D};

use super::workspace::host_validate_bytes;
use super::{AutoBackend, AutoDeviceBuffer, AutoError, AutoScalar, AutoWorkspace, SpectralEngine};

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

    /// Execute a contiguous batch of forward RFFTs reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn forward_batch_with(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match &self.inner {
            AutoRfftInner::Cpu(p) => {
                p.forward_batch_with(input, output, ws.cpu_mut())?;
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoRfftInner::Parallel(p, opts) => {
                par_rfft_batch_with(
                    WorkScheduler::global(),
                    p,
                    input,
                    output,
                    ws.cpu_mut(),
                    opts.clone(),
                )?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoRfftInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.forward_batch_with(input, output, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoRfftInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.forward_batch_with(input, output, hws)?;
                Ok(())
            }
        }
    }

    /// Execute a contiguous batch of forward RFFTs (`input`: `batch * N` -> `output`: `batch * (N/2 + 1)`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn forward_batch(&self, input: &[F], output: &mut [Complex<F>]) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.forward_batch_with(input, output, &mut ws)
    }

    /// Execute a contiguous batch of inverse IRFFTs with explicit `normalization`, reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn inverse_batch_with(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        normalization: Normalization,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match &self.inner {
            AutoRfftInner::Cpu(p) => {
                p.inverse_batch_with(spectrum, output, normalization, ws.cpu_mut())?;
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoRfftInner::Parallel(p, opts) => {
                par_irfft_batch_with(
                    WorkScheduler::global(),
                    p,
                    spectrum,
                    output,
                    normalization,
                    ws.cpu_mut(),
                    opts.clone(),
                )?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoRfftInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.inverse_batch_with(spectrum, output, normalization, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoRfftInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.inverse_batch_with_norm(spectrum, output, normalization, hws)?;
                Ok(())
            }
        }
    }

    /// Execute a contiguous batch of normalized (`1 / N`) inverse IRFFTs reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn inverse_normalized_batch_with(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        self.inverse_batch_with(spectrum, output, Normalization::Normalized, ws)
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
        let mut ws = AutoWorkspace::new();
        self.inverse_normalized_batch_with(spectrum, output, &mut ws)
    }

    /// Execute `batch` forward real-to-complex FFTs directly on resident [`AutoDeviceBuffer`]s
    /// (Host, Apple Metal UMA, or AMD HIP VRAM) reusing pooled scratch and streams in `ws`.
    ///
    /// `real_work` may be overwritten in place as working storage during Metal GPU execution.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if the buffer backends do not match this plan's
    /// backend, or the underlying backend error on size mismatch / execution failure.
    pub fn forward_device_with(
        &self,
        real_work: &mut AutoDeviceBuffer,
        spectrum: &mut AutoDeviceBuffer,
        batch: usize,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match (&self.inner, real_work, spectrum) {
            (
                AutoRfftInner::Cpu(_),
                AutoDeviceBuffer::Host(rbytes),
                AutoDeviceBuffer::Host(sbytes),
            ) => {
                let r_elems = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
                let s_elems = batch
                    .checked_mul(self.spectrum_len())
                    .ok_or(FftError::SizeOverflow)?;
                let r_need = host_validate_bytes(rbytes, r_elems, size_of::<F>())?;
                let s_need = host_validate_bytes(sbytes, s_elems, size_of::<Complex<F>>())?;
                let mut host_in = vec![F::ZERO; r_elems];
                let mut host_out = vec![Complex::new(F::ZERO, F::ZERO); s_elems];
                F::read_real_le(&rbytes[..r_need], &mut host_in);
                self.forward_batch_with(&host_in, &mut host_out, ws)?;
                F::write_complex_le(&host_out, &mut sbytes[..s_need]);
                Ok(())
            }
            #[cfg(feature = "parallel")]
            (
                AutoRfftInner::Parallel(_, _),
                AutoDeviceBuffer::Host(rbytes),
                AutoDeviceBuffer::Host(sbytes),
            ) => {
                let r_elems = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
                let s_elems = batch
                    .checked_mul(self.spectrum_len())
                    .ok_or(FftError::SizeOverflow)?;
                let r_need = host_validate_bytes(rbytes, r_elems, size_of::<F>())?;
                let s_need = host_validate_bytes(sbytes, s_elems, size_of::<Complex<F>>())?;
                let mut host_in = vec![F::ZERO; r_elems];
                let mut host_out = vec![Complex::new(F::ZERO, F::ZERO); s_elems];
                F::read_real_le(&rbytes[..r_need], &mut host_in);
                self.forward_batch_with(&host_in, &mut host_out, ws)?;
                F::write_complex_le(&host_out, &mut sbytes[..s_need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (
                AutoRfftInner::Metal(p),
                AutoDeviceBuffer::Metal(rbuf),
                AutoDeviceBuffer::Metal(sbuf),
            ) => {
                let sb = p.scratch_bytes(batch);
                let scratch = if sb > 0 {
                    Some(ws.metal_mut(p.context()).scratch_buffer(sb)?)
                } else {
                    None
                };
                p.forward_shared(rbuf, sbuf, scratch, batch)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            (AutoRfftInner::Hip(p), AutoDeviceBuffer::Hip(rbuf), AutoDeviceBuffer::Hip(sbuf)) => {
                let sb = p.scratch_bytes(batch);
                let hws = ws.hip_mut(p.context())?;
                let (flight, scratch) = hws.flight_and_opt_scratch(sb)?;
                p.forward_device(rbuf, sbuf, scratch, batch, flight)?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoRfftPlan::forward_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute `batch` forward real-to-complex FFTs directly on resident [`AutoDeviceBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::forward_device_with`].
    pub fn forward_device(
        &self,
        real_work: &mut AutoDeviceBuffer,
        spectrum: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.forward_device_with(real_work, spectrum, batch, &mut ws)
    }

    /// Execute `batch` normalized (`1 / N`) inverse complex-to-real FFTs directly on resident
    /// [`AutoDeviceBuffer`]s reusing pooled scratch and streams in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if the buffer backends do not match this plan's
    /// backend, or the underlying backend error on size mismatch / execution failure.
    pub fn inverse_normalized_device_with(
        &self,
        spectrum: &AutoDeviceBuffer,
        real_out: &mut AutoDeviceBuffer,
        batch: usize,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match (&self.inner, spectrum, real_out) {
            (
                AutoRfftInner::Cpu(_),
                AutoDeviceBuffer::Host(sbytes),
                AutoDeviceBuffer::Host(rbytes),
            ) => {
                let s_elems = batch
                    .checked_mul(self.spectrum_len())
                    .ok_or(FftError::SizeOverflow)?;
                let r_elems = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
                let s_need = host_validate_bytes(sbytes, s_elems, size_of::<Complex<F>>())?;
                let r_need = host_validate_bytes(rbytes, r_elems, size_of::<F>())?;
                let mut host_in = vec![Complex::new(F::ZERO, F::ZERO); s_elems];
                let mut host_out = vec![F::ZERO; r_elems];
                F::read_complex_le(&sbytes[..s_need], &mut host_in);
                self.inverse_normalized_batch_with(&host_in, &mut host_out, ws)?;
                F::write_real_le(&host_out, &mut rbytes[..r_need]);
                Ok(())
            }
            #[cfg(feature = "parallel")]
            (
                AutoRfftInner::Parallel(_, _),
                AutoDeviceBuffer::Host(sbytes),
                AutoDeviceBuffer::Host(rbytes),
            ) => {
                let s_elems = batch
                    .checked_mul(self.spectrum_len())
                    .ok_or(FftError::SizeOverflow)?;
                let r_elems = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
                let s_need = host_validate_bytes(sbytes, s_elems, size_of::<Complex<F>>())?;
                let r_need = host_validate_bytes(rbytes, r_elems, size_of::<F>())?;
                let mut host_in = vec![Complex::new(F::ZERO, F::ZERO); s_elems];
                let mut host_out = vec![F::ZERO; r_elems];
                F::read_complex_le(&sbytes[..s_need], &mut host_in);
                self.inverse_normalized_batch_with(&host_in, &mut host_out, ws)?;
                F::write_real_le(&host_out, &mut rbytes[..r_need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (
                AutoRfftInner::Metal(p),
                AutoDeviceBuffer::Metal(sbuf),
                AutoDeviceBuffer::Metal(rbuf),
            ) => {
                let sb = p.scratch_bytes(batch);
                let scratch = if sb > 0 {
                    Some(ws.metal_mut(p.context()).scratch_buffer(sb)?)
                } else {
                    None
                };
                p.inverse_shared(sbuf, rbuf, scratch, batch, Normalization::Normalized)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            (AutoRfftInner::Hip(p), AutoDeviceBuffer::Hip(sbuf), AutoDeviceBuffer::Hip(rbuf)) => {
                let sb = p.scratch_bytes(batch);
                let hws = ws.hip_mut(p.context())?;
                let (flight, scratch) = hws.flight_and_opt_scratch(sb)?;
                p.inverse_device(
                    sbuf,
                    rbuf,
                    scratch,
                    batch,
                    Normalization::Normalized,
                    flight,
                )?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoRfftPlan::inverse_normalized_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute `batch` normalized (`1 / N`) inverse complex-to-real FFTs directly on resident
    /// [`AutoDeviceBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::inverse_normalized_device_with`].
    pub fn inverse_normalized_device(
        &self,
        spectrum: &AutoDeviceBuffer,
        real_out: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.inverse_normalized_device_with(spectrum, real_out, batch, &mut ws)
    }
}

// ============================================================================
// AutoRfftPlan2D<F>: Backend-neutral 2D Real-to-Complex FFT
// ============================================================================

#[allow(clippy::large_enum_variant)]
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

    /// Compute the forward 2D RFFT of row-major `input` into `out` reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn forward_into_with(
        &self,
        input: &[F],
        out: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match &self.inner {
            AutoRfft2dInner::Cpu(p) => {
                p.forward_with(input, out, ws.cpu_mut())?;
            }
            #[cfg(feature = "parallel")]
            AutoRfft2dInner::Parallel(p, opts) => {
                par_rfft_2d_with(
                    WorkScheduler::global(),
                    p,
                    input,
                    out,
                    ws.cpu_mut(),
                    opts.clone(),
                )?;
            }
            #[cfg(feature = "metal")]
            AutoRfft2dInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.forward_batch_with(input, out, mws)?;
            }
            #[cfg(feature = "hip")]
            AutoRfft2dInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.forward_with(input, out, hws)?;
            }
        }

        Ok(())
    }

    /// Compute the forward 2D RFFT of row-major `input` (`rows * cols`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn forward(&self, input: &[F]) -> Result<Vec<Complex<F>>, AutoError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.spectrum_len()];
        let mut ws = AutoWorkspace::new();
        self.forward_into_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Compute the normalized (`1 / (rows * cols)`) inverse 2D IRFFT into `out` reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn inverse_normalized_into_with(
        &self,
        spectrum: &[Complex<F>],
        out: &mut [F],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match &self.inner {
            AutoRfft2dInner::Cpu(p) => {
                p.inverse_normalized_with(spectrum, out, ws.cpu_mut())?;
            }
            #[cfg(feature = "parallel")]
            AutoRfft2dInner::Parallel(p, opts) => {
                par_irfft_2d_with(
                    WorkScheduler::global(),
                    p,
                    spectrum,
                    out,
                    Normalization::Normalized,
                    ws.cpu_mut(),
                    opts.clone(),
                )?;
            }
            #[cfg(feature = "metal")]
            AutoRfft2dInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.inverse_batch_with(spectrum, out, Normalization::Normalized, mws)?;
            }
            #[cfg(feature = "hip")]
            AutoRfft2dInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.inverse_normalized_with(spectrum, out, hws)?;
            }
        }

        Ok(())
    }

    /// Compute the normalized (`1 / (rows * cols)`) inverse 2D IRFFT of `spectrum`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend error.
    pub fn inverse_normalized(&self, spectrum: &[Complex<F>]) -> Result<Vec<F>, AutoError> {
        let mut out = vec![F::ZERO; self.rows * self.cols];
        let mut ws = AutoWorkspace::new();
        self.inverse_normalized_into_with(spectrum, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Execute `batch` forward 2D RFFTs directly on resident [`AutoDeviceBuffer`]s reusing pooled
    /// scratch and streams in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan/buffer backends do not match, or the
    /// underlying backend error.
    pub fn forward_device_with(
        &self,
        real_work: &mut AutoDeviceBuffer,
        spectrum: &mut AutoDeviceBuffer,
        batch: usize,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match (&self.inner, real_work, spectrum) {
            (
                AutoRfft2dInner::Cpu(_),
                AutoDeviceBuffer::Host(rbytes),
                AutoDeviceBuffer::Host(sbytes),
            ) => {
                let r_plane = self.rows * self.cols;
                let s_plane = self.spectrum_len();
                let r_elems = batch.checked_mul(r_plane).ok_or(FftError::SizeOverflow)?;
                let s_elems = batch.checked_mul(s_plane).ok_or(FftError::SizeOverflow)?;
                let r_need = host_validate_bytes(rbytes, r_elems, size_of::<F>())?;
                let s_need = host_validate_bytes(sbytes, s_elems, size_of::<Complex<F>>())?;
                let mut host_in = vec![F::ZERO; r_elems];
                let mut host_out = vec![Complex::new(F::ZERO, F::ZERO); s_elems];
                F::read_real_le(&rbytes[..r_need], &mut host_in);
                for (inp, out) in host_in
                    .chunks_exact(r_plane)
                    .zip(host_out.chunks_exact_mut(s_plane))
                {
                    self.forward_into_with(inp, out, ws)?;
                }
                F::write_complex_le(&host_out, &mut sbytes[..s_need]);
                Ok(())
            }
            #[cfg(feature = "parallel")]
            (
                AutoRfft2dInner::Parallel(_, _),
                AutoDeviceBuffer::Host(rbytes),
                AutoDeviceBuffer::Host(sbytes),
            ) => {
                let r_plane = self.rows * self.cols;
                let s_plane = self.spectrum_len();
                let r_elems = batch.checked_mul(r_plane).ok_or(FftError::SizeOverflow)?;
                let s_elems = batch.checked_mul(s_plane).ok_or(FftError::SizeOverflow)?;
                let r_need = host_validate_bytes(rbytes, r_elems, size_of::<F>())?;
                let s_need = host_validate_bytes(sbytes, s_elems, size_of::<Complex<F>>())?;
                let mut host_in = vec![F::ZERO; r_elems];
                let mut host_out = vec![Complex::new(F::ZERO, F::ZERO); s_elems];
                F::read_real_le(&rbytes[..r_need], &mut host_in);
                for (inp, out) in host_in
                    .chunks_exact(r_plane)
                    .zip(host_out.chunks_exact_mut(s_plane))
                {
                    self.forward_into_with(inp, out, ws)?;
                }
                F::write_complex_le(&host_out, &mut sbytes[..s_need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (
                AutoRfft2dInner::Metal(p),
                AutoDeviceBuffer::Metal(rbuf),
                AutoDeviceBuffer::Metal(sbuf),
            ) => {
                let sb = p.scratch_bytes(batch);
                let scratch = if sb > 0 {
                    Some(ws.metal_mut(p.context()).scratch_buffer(sb)?)
                } else {
                    None
                };
                p.forward_shared(rbuf, sbuf, scratch, batch)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            (AutoRfft2dInner::Hip(p), AutoDeviceBuffer::Hip(rbuf), AutoDeviceBuffer::Hip(sbuf)) => {
                let sb = p.scratch_bytes(batch).max(16);
                let hws = ws.hip_mut(p.context())?;
                let (flight, scratch) = hws.flight_and_scratch(sb)?;
                p.forward_device(rbuf, sbuf, scratch, batch, flight)?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoRfftPlan2D::forward_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute `batch` forward 2D RFFTs directly on resident [`AutoDeviceBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::forward_device_with`].
    pub fn forward_device(
        &self,
        real_work: &mut AutoDeviceBuffer,
        spectrum: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.forward_device_with(real_work, spectrum, batch, &mut ws)
    }

    /// Execute `batch` normalized inverse 2D IRFFTs directly on resident [`AutoDeviceBuffer`]s
    /// reusing pooled scratch and streams in `ws`.
    ///
    /// `spectrum_work` may be overwritten in place as working storage during Metal GPU execution.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan/buffer backends do not match, or the
    /// underlying backend error.
    pub fn inverse_normalized_device_with(
        &self,
        spectrum_work: &mut AutoDeviceBuffer,
        real_out: &mut AutoDeviceBuffer,
        batch: usize,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match (&self.inner, spectrum_work, real_out) {
            (
                AutoRfft2dInner::Cpu(_),
                AutoDeviceBuffer::Host(sbytes),
                AutoDeviceBuffer::Host(rbytes),
            ) => {
                let s_plane = self.spectrum_len();
                let r_plane = self.rows * self.cols;
                let s_elems = batch.checked_mul(s_plane).ok_or(FftError::SizeOverflow)?;
                let r_elems = batch.checked_mul(r_plane).ok_or(FftError::SizeOverflow)?;
                let s_need = host_validate_bytes(sbytes, s_elems, size_of::<Complex<F>>())?;
                let r_need = host_validate_bytes(rbytes, r_elems, size_of::<F>())?;
                let mut host_in = vec![Complex::new(F::ZERO, F::ZERO); s_elems];
                let mut host_out = vec![F::ZERO; r_elems];
                F::read_complex_le(&sbytes[..s_need], &mut host_in);
                for (inp, out) in host_in
                    .chunks_exact(s_plane)
                    .zip(host_out.chunks_exact_mut(r_plane))
                {
                    self.inverse_normalized_into_with(inp, out, ws)?;
                }
                F::write_real_le(&host_out, &mut rbytes[..r_need]);
                Ok(())
            }
            #[cfg(feature = "parallel")]
            (
                AutoRfft2dInner::Parallel(_, _),
                AutoDeviceBuffer::Host(sbytes),
                AutoDeviceBuffer::Host(rbytes),
            ) => {
                let s_plane = self.spectrum_len();
                let r_plane = self.rows * self.cols;
                let s_elems = batch.checked_mul(s_plane).ok_or(FftError::SizeOverflow)?;
                let r_elems = batch.checked_mul(r_plane).ok_or(FftError::SizeOverflow)?;
                let s_need = host_validate_bytes(sbytes, s_elems, size_of::<Complex<F>>())?;
                let r_need = host_validate_bytes(rbytes, r_elems, size_of::<F>())?;
                let mut host_in = vec![Complex::new(F::ZERO, F::ZERO); s_elems];
                let mut host_out = vec![F::ZERO; r_elems];
                F::read_complex_le(&sbytes[..s_need], &mut host_in);
                for (inp, out) in host_in
                    .chunks_exact(s_plane)
                    .zip(host_out.chunks_exact_mut(r_plane))
                {
                    self.inverse_normalized_into_with(inp, out, ws)?;
                }
                F::write_real_le(&host_out, &mut rbytes[..r_need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (
                AutoRfft2dInner::Metal(p),
                AutoDeviceBuffer::Metal(sbuf),
                AutoDeviceBuffer::Metal(rbuf),
            ) => {
                let sb = p.scratch_bytes(batch);
                let scratch = if sb > 0 {
                    Some(ws.metal_mut(p.context()).scratch_buffer(sb)?)
                } else {
                    None
                };
                p.inverse_shared(sbuf, rbuf, scratch, batch, Normalization::Normalized)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            (AutoRfft2dInner::Hip(p), AutoDeviceBuffer::Hip(sbuf), AutoDeviceBuffer::Hip(rbuf)) => {
                let sb = p.scratch_bytes(batch).max(16);
                let hws = ws.hip_mut(p.context())?;
                let (flight, scratch) = hws.flight_and_scratch(sb)?;
                p.inverse_device(
                    sbuf,
                    rbuf,
                    scratch,
                    batch,
                    Normalization::Normalized,
                    flight,
                )?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoRfftPlan2D::inverse_normalized_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute `batch` normalized inverse 2D IRFFTs directly on resident [`AutoDeviceBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::inverse_normalized_device_with`].
    pub fn inverse_normalized_device(
        &self,
        spectrum_work: &mut AutoDeviceBuffer,
        real_out: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.inverse_normalized_device_with(spectrum_work, real_out, batch, &mut ws)
    }
}
