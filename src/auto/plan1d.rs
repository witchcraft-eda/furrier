use std::fmt;
use std::vec;

use crate::core::{Complex, Direction, FftError, FftPlan, Normalization};

#[cfg(feature = "parallel")]
use crate::parallel::{
    DispatchOptions, WorkScheduler, par_fft_batch_with, par_ifft_normalized_batch_with,
};

#[cfg(feature = "metal")]
use crate::metal::{MetalFftPlan, MetalQueueKind};

#[cfg(feature = "hip")]
use crate::hip::HipFftPlan;

use super::workspace::host_validate_bytes;
use super::{AutoBackend, AutoDeviceBuffer, AutoError, AutoScalar, AutoWorkspace, SpectralEngine};

// ============================================================================
// AutoFftPlan<F>: Backend-neutral 1D / Batched Complex FFT
// ============================================================================

enum AutoFftInner<F: AutoScalar> {
    Cpu(FftPlan<F>),
    #[cfg(feature = "parallel")]
    Parallel(FftPlan<F>, DispatchOptions),
    #[cfg(feature = "metal")]
    Metal(MetalFftPlan<F>, MetalQueueKind),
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
            AutoBackend::Metal => {
                AutoFftInner::Metal(MetalFftPlan::<F>::new(len)?, engine.metal_queue_kind())
            }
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

    /// Execute a single in-place forward 1D FFT reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn forward_in_place_with(
        &self,
        data: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if data.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: data.len(),
            }
            .into());
        }
        self.forward_batch_with(data, ws)
    }

    /// Execute a single in-place forward 1D FFT (`data.len() == self.len()`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn forward_in_place(&self, data: &mut [Complex<F>]) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.forward_in_place_with(data, &mut ws)
    }

    /// Execute a single in-place normalized (`1 / N`) inverse 1D FFT reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn inverse_normalized_in_place_with(
        &self,
        data: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if data.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: data.len(),
            }
            .into());
        }
        self.inverse_normalized_batch_with(data, ws)
    }

    /// Execute a single in-place normalized (`1 / N`) inverse 1D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn inverse_normalized_in_place(&self, data: &mut [Complex<F>]) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.inverse_normalized_in_place_with(data, &mut ws)
    }

    /// Execute a contiguous batch of in-place forward 1D FFTs reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on batch length mismatch or backend execution failure.
    pub fn forward_batch_with(
        &self,
        data: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        self.process_batch_with(data, Direction::Forward, Normalization::Unnormalized, ws)
    }

    /// Execute a contiguous batch of in-place forward 1D FFTs (`data.len() % self.len() == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on batch length mismatch or backend execution failure.
    pub fn forward_batch(&self, data: &mut [Complex<F>]) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.forward_batch_with(data, &mut ws)
    }

    /// Execute a contiguous batch of in-place unnormalized inverse 1D FFTs reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on batch length mismatch or backend execution failure.
    pub fn inverse_batch_with(
        &self,
        data: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        self.process_batch_with(data, Direction::Inverse, Normalization::Unnormalized, ws)
    }

    /// Execute a contiguous batch of in-place normalized (`1 / N`) inverse 1D FFTs reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on batch length mismatch or backend execution failure.
    pub fn inverse_normalized_batch_with(
        &self,
        data: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        self.process_batch_with(data, Direction::Inverse, Normalization::Normalized, ws)
    }

    /// Execute a contiguous batch of in-place normalized (`1 / N`) inverse 1D FFTs.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on batch length mismatch or backend execution failure.
    pub fn inverse_normalized_batch(&self, data: &mut [Complex<F>]) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.inverse_normalized_batch_with(data, &mut ws)
    }

    /// Execute a contiguous batch of in-place 1D FFTs with explicit `direction` and
    /// `normalization` reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on batch length mismatch or backend execution failure.
    pub fn process_batch_with(
        &self,
        data: &mut [Complex<F>],
        direction: Direction,
        normalization: Normalization,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match &self.inner {
            AutoFftInner::Cpu(p) => {
                match (direction, normalization) {
                    (Direction::Inverse, Normalization::Normalized) => {
                        p.inverse_normalized_batch_with(data, ws.cpu_mut())?;
                    }
                    (_, Normalization::Ortho) => {
                        p.process_batch_with(data, direction, ws.cpu_mut())?;
                        if let Some(s) = normalization.scale_factor(direction, p.len()) {
                            let sf = F::from_f64(s);
                            for z in data.iter_mut() {
                                z.re *= sf;
                                z.im *= sf;
                            }
                        }
                    }
                    _ => {
                        p.process_batch_with(data, direction, ws.cpu_mut())?;
                    }
                }
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoFftInner::Parallel(p, opts) => {
                match (direction, normalization) {
                    (Direction::Inverse, Normalization::Normalized) => {
                        par_ifft_normalized_batch_with(
                            WorkScheduler::global(),
                            p,
                            data,
                            ws.cpu_mut(),
                            opts.clone(),
                        )?;
                    }
                    (_, Normalization::Ortho) => {
                        par_fft_batch_with(
                            WorkScheduler::global(),
                            p,
                            data,
                            direction,
                            ws.cpu_mut(),
                            opts.clone(),
                        )?;
                        if let Some(s) = normalization.scale_factor(direction, p.len()) {
                            let sf = F::from_f64(s);
                            for z in data.iter_mut() {
                                z.re *= sf;
                                z.im *= sf;
                            }
                        }
                    }
                    _ => {
                        par_fft_batch_with(
                            WorkScheduler::global(),
                            p,
                            data,
                            direction,
                            ws.cpu_mut(),
                            opts.clone(),
                        )?;
                    }
                }
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoFftInner::Metal(p, queue_kind) => {
                let mws = ws.metal_mut(p.context());
                let prev_queue = mws.queue_kind();

                if prev_queue.is_none() {
                    mws.set_queue_kind(Some(*queue_kind));
                }

                let res = p.process_batch_with(data, direction, normalization, mws);

                if prev_queue.is_none() {
                    mws.set_queue_kind(None);
                }

                res?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoFftInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.process_batch_with(data, direction, normalization, hws)?;
                Ok(())
            }
        }
    }

    /// Execute `batch` transforms directly in place on a resident [`AutoDeviceBuffer`]
    /// (Host, Apple Metal UMA, or AMD HIP VRAM) reusing pooled scratch and streams in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if the buffer's backend does not match this
    /// plan's backend, or the underlying backend error on size mismatch / execution failure.
    pub fn process_device_with(
        &self,
        buf: &mut AutoDeviceBuffer,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match (&self.inner, buf) {
            (AutoFftInner::Cpu(_), AutoDeviceBuffer::Host(bytes)) => {
                let elems = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
                let need = host_validate_bytes(bytes, elems, size_of::<Complex<F>>())?;
                let mut host = vec![Complex::new(F::ZERO, F::ZERO); elems];
                F::read_complex_le(&bytes[..need], &mut host);
                self.process_batch_with(&mut host, direction, normalization, ws)?;
                F::write_complex_le(&host, &mut bytes[..need]);
                Ok(())
            }
            #[cfg(feature = "parallel")]
            (AutoFftInner::Parallel(_, _), AutoDeviceBuffer::Host(bytes)) => {
                let elems = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
                let need = host_validate_bytes(bytes, elems, size_of::<Complex<F>>())?;
                let mut host = vec![Complex::new(F::ZERO, F::ZERO); elems];
                F::read_complex_le(&bytes[..need], &mut host);
                self.process_batch_with(&mut host, direction, normalization, ws)?;
                F::write_complex_le(&host, &mut bytes[..need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (AutoFftInner::Metal(p, queue_kind), AutoDeviceBuffer::Metal(mbuf)) => {
                let sb = p.scratch_bytes(batch);
                let mws = ws.metal_mut(p.context());
                let effective_queue = mws.queue_kind().unwrap_or(*queue_kind);
                let scratch = if sb > 0 {
                    Some(mws.scratch_buffer(sb)?)
                } else {
                    None
                };

                let _ = p.process_shared_on_queue(
                    mbuf,
                    scratch,
                    batch,
                    direction,
                    normalization,
                    effective_queue,
                )?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            (AutoFftInner::Hip(p), AutoDeviceBuffer::Hip(hbuf)) => {
                let sb = p.scratch_bytes(batch);
                let hws = ws.hip_mut(p.context())?;
                let (flight, scratch) = hws.flight_and_opt_scratch(sb)?;
                p.process_device(hbuf, scratch, batch, direction, normalization, flight)?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoFftPlan::process_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute `batch` transforms directly in place on a resident [`AutoDeviceBuffer`]
    /// (Host, Apple Metal UMA, or AMD HIP VRAM) with **zero host RAM copies** on GPU backends.
    ///
    /// # Errors
    ///
    /// See [`Self::process_device_with`].
    pub fn process_device(
        &self,
        buf: &mut AutoDeviceBuffer,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
    ) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.process_device_with(buf, batch, direction, normalization, &mut ws)
    }
}
