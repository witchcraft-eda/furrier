use std::fmt;
use std::vec;

use crate::core::{Complex, Direction, FftError, FftPlan2D, Normalization};

#[cfg(feature = "parallel")]
use crate::parallel::{
    DispatchOptions, WorkScheduler, par_fft_2d_with, par_ifft_2d_normalized_with,
};

#[cfg(feature = "metal")]
use crate::metal::MetalFftPlan2D;

#[cfg(feature = "hip")]
use crate::hip::{HipFftPlan2D, HipFftPrecision};

use super::workspace::host_validate_bytes;
use super::{AutoBackend, AutoDeviceBuffer, AutoError, AutoScalar, AutoWorkspace, SpectralEngine};

// ============================================================================
// AutoFftPlan2D<F>: Backend-neutral 2D Complex FFT
// ============================================================================

#[allow(clippy::large_enum_variant)]
enum AutoFft2dInner<F: AutoScalar> {
    Cpu(FftPlan2D<F>),
    #[cfg(feature = "parallel")]
    Parallel(FftPlan2D<F>, DispatchOptions),
    #[cfg(feature = "metal")]
    Metal(MetalFftPlan2D<F>),
    #[cfg(feature = "hip")]
    Hip(HipFftPlan2D<F>),
}

/// Unified backend-neutral 2D complex FFT plan (`FftPlan2D` / `par_fft_2d` /
/// `MetalFftPlan2D` / `HipFftPlan2D`) with zero-copy GPU [`AutoDeviceBuffer`] execution.
pub struct AutoFftPlan2D<F: AutoScalar> {
    rows: usize,
    cols: usize,
    backend: AutoBackend,
    inner: AutoFft2dInner<F>,
}

impl<F: AutoScalar> fmt::Debug for AutoFftPlan2D<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoFftPlan2D")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("backend", &self.backend)
            .finish()
    }
}

impl<F: AutoScalar> AutoFftPlan2D<F> {
    /// Construct a 2D complex FFT plan of shape `(rows, cols)` routed by `engine`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if either dimension is zero or the selected backend fails to build.
    pub fn new(rows: usize, cols: usize, engine: &SpectralEngine) -> Result<Self, AutoError> {
        let total = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let backend = engine.select_backend_for::<F>(total)?;

        let inner = match backend {
            AutoBackend::Cpu => AutoFft2dInner::Cpu(FftPlan2D::<F>::new(rows, cols)?),
            #[cfg(feature = "parallel")]
            AutoBackend::Parallel => AutoFft2dInner::Parallel(
                FftPlan2D::<F>::new(rows, cols)?,
                engine.dispatch_options(),
            ),
            #[cfg(not(feature = "parallel"))]
            AutoBackend::Parallel => unreachable!("validated by select_backend"),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => AutoFft2dInner::Metal(MetalFftPlan2D::<F>::new(rows, cols)?),
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => AutoFft2dInner::Hip(HipFftPlan2D::<F>::with_precision(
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

    /// Grid dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Execute a contiguous batch of in-place 2D complex FFTs with explicit `direction` and
    /// `normalization`, reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn process_batch_with(
        &self,
        data: &mut [Complex<F>],
        direction: Direction,
        normalization: Normalization,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        let plane = self.rows * self.cols;
        if !data.len().is_multiple_of(plane) {
            return Err(FftError::BatchLengthMismatch {
                stride: plane,
                actual: data.len(),
            }
            .into());
        }

        if data.is_empty() {
            return Ok(());
        }

        match &self.inner {
            AutoFft2dInner::Cpu(p) => {
                let cws = ws.cpu_mut();
                for slice in data.chunks_exact_mut(plane) {
                    match (direction, normalization) {
                        (Direction::Inverse, Normalization::Normalized) => {
                            p.inverse_normalized_with(slice, cws)?;
                        }
                        (_, Normalization::Ortho) => {
                            p.process_with(slice, direction, cws)?;
                            if let Some(s) = normalization.scale_factor(direction, plane) {
                                let sf = F::from_f64(s);
                                for z in slice.iter_mut() {
                                    z.re *= sf;
                                    z.im *= sf;
                                }
                            }
                        }
                        _ => {
                            p.process_with(slice, direction, cws)?;
                        }
                    }
                }
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoFft2dInner::Parallel(p, opts) => {
                let cws = ws.cpu_mut();
                for slice in data.chunks_exact_mut(plane) {
                    match (direction, normalization) {
                        (Direction::Inverse, Normalization::Normalized) => {
                            par_ifft_2d_normalized_with(
                                WorkScheduler::global(),
                                p,
                                slice,
                                cws,
                                opts.clone(),
                            )?;
                        }
                        (_, Normalization::Ortho) => {
                            par_fft_2d_with(
                                WorkScheduler::global(),
                                p,
                                slice,
                                direction,
                                cws,
                                opts.clone(),
                            )?;
                            if let Some(s) = normalization.scale_factor(direction, plane) {
                                let sf = F::from_f64(s);
                                for z in slice.iter_mut() {
                                    z.re *= sf;
                                    z.im *= sf;
                                }
                            }
                        }
                        _ => {
                            par_fft_2d_with(
                                WorkScheduler::global(),
                                p,
                                slice,
                                direction,
                                cws,
                                opts.clone(),
                            )?;
                        }
                    }
                }
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoFft2dInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.process_batch_with(data, direction, normalization, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoFft2dInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.process_batch_with(data, direction, normalization, hws)?;
                Ok(())
            }
        }
    }

    /// Execute an in-place forward 2D complex FFT reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn forward_in_place_with(
        &self,
        data: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        let plane = self.rows * self.cols;
        if data.len() != plane {
            return Err(FftError::LengthMismatch {
                expected: plane,
                actual: data.len(),
            }
            .into());
        }
        self.process_batch_with(data, Direction::Forward, Normalization::Unnormalized, ws)
    }

    /// Execute an in-place forward 2D complex FFT on row-major `data` (`rows * cols`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn forward_in_place(&self, data: &mut [Complex<F>]) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.forward_in_place_with(data, &mut ws)
    }

    /// Execute an in-place normalized (`1 / (rows * cols)`) inverse 2D complex FFT reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn inverse_normalized_in_place_with(
        &self,
        data: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        let plane = self.rows * self.cols;
        if data.len() != plane {
            return Err(FftError::LengthMismatch {
                expected: plane,
                actual: data.len(),
            }
            .into());
        }
        self.process_batch_with(data, Direction::Inverse, Normalization::Normalized, ws)
    }

    /// Execute an in-place normalized (`1 / (rows * cols)`) inverse 2D complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn inverse_normalized_in_place(&self, data: &mut [Complex<F>]) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.inverse_normalized_in_place_with(data, &mut ws)
    }

    /// Execute `batch` 2D complex FFTs directly in place on a resident [`AutoDeviceBuffer`]
    /// reusing pooled scratch and streams in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan/buffer backends do not match, or the
    /// underlying backend error.
    pub fn process_device_with(
        &self,
        buf: &mut AutoDeviceBuffer,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match (&self.inner, buf) {
            (AutoFft2dInner::Cpu(_), AutoDeviceBuffer::Host(bytes)) => {
                let elems = batch
                    .checked_mul(self.rows * self.cols)
                    .ok_or(FftError::SizeOverflow)?;
                let need = host_validate_bytes(bytes, elems, size_of::<Complex<F>>())?;
                let mut host = vec![Complex::new(F::ZERO, F::ZERO); elems];
                F::read_complex_le(&bytes[..need], &mut host);
                self.process_batch_with(&mut host, direction, normalization, ws)?;
                F::write_complex_le(&host, &mut bytes[..need]);
                Ok(())
            }
            #[cfg(feature = "parallel")]
            (AutoFft2dInner::Parallel(_, _), AutoDeviceBuffer::Host(bytes)) => {
                let elems = batch
                    .checked_mul(self.rows * self.cols)
                    .ok_or(FftError::SizeOverflow)?;
                let need = host_validate_bytes(bytes, elems, size_of::<Complex<F>>())?;
                let mut host = vec![Complex::new(F::ZERO, F::ZERO); elems];
                F::read_complex_le(&bytes[..need], &mut host);
                self.process_batch_with(&mut host, direction, normalization, ws)?;
                F::write_complex_le(&host, &mut bytes[..need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (AutoFft2dInner::Metal(p), AutoDeviceBuffer::Metal(mbuf)) => {
                let sb = p.scratch_bytes(batch);
                let scratch = if sb > 0 {
                    Some(ws.metal_mut(p.context()).scratch_buffer(sb)?)
                } else {
                    None
                };
                p.process_shared(mbuf, scratch, batch, direction, normalization)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            (AutoFft2dInner::Hip(p), AutoDeviceBuffer::Hip(hbuf)) => {
                let sb = p.scratch_bytes(batch).max(16);
                let hws = ws.hip_mut(p.context())?;
                let (flight, scratch) = hws.flight_and_scratch(sb)?;
                p.process_device(hbuf, scratch, batch, direction, normalization, flight)?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoFftPlan2D::process_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute `batch` 2D complex FFTs directly in place on a resident [`AutoDeviceBuffer`].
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
