use std::fmt;
use std::vec;

use crate::core::{Complex, Direction, FftError, FftPlan3D, Normalization};

#[cfg(feature = "parallel")]
use crate::parallel::{
    DispatchOptions, WorkScheduler, par_fft_3d_with, par_ifft_3d_normalized_with,
};

#[cfg(feature = "metal")]
use crate::metal::MetalFftPlan3D;

#[cfg(feature = "hip")]
use crate::hip::{HipFftPlan3D, HipFftPrecision};

use super::workspace::host_validate_bytes;
use super::{AutoBackend, AutoDeviceBuffer, AutoError, AutoScalar, AutoWorkspace, SpectralEngine};

// ============================================================================
// AutoFftPlan3D<F>: Backend-neutral 3D Complex FFT
// ============================================================================

#[allow(clippy::large_enum_variant)]
enum AutoFft3dInner<F: AutoScalar> {
    Cpu(FftPlan3D<F>),
    #[cfg(feature = "parallel")]
    Parallel(FftPlan3D<F>, DispatchOptions),
    #[cfg(feature = "metal")]
    Metal(MetalFftPlan3D<F>),
    #[cfg(feature = "hip")]
    Hip(HipFftPlan3D<F>),
}

/// Unified backend-neutral 3D complex FFT plan (`FftPlan3D` / `par_fft_3d` /
/// `MetalFftPlan3D` / `HipFftPlan3D`) with zero-copy GPU [`AutoDeviceBuffer`] execution.
pub struct AutoFftPlan3D<F: AutoScalar> {
    shape: (usize, usize, usize),
    backend: AutoBackend,
    inner: AutoFft3dInner<F>,
}

impl<F: AutoScalar> fmt::Debug for AutoFftPlan3D<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoFftPlan3D")
            .field("shape", &self.shape)
            .field("backend", &self.backend)
            .finish()
    }
}

impl<F: AutoScalar> AutoFftPlan3D<F> {
    /// Construct a 3D complex FFT plan of shape `(d0, d1, d2)` routed by `engine`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if any dimension is zero, total elements overflow, or backend fails.
    pub fn new(
        d0: usize,
        d1: usize,
        d2: usize,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        let total = d0
            .checked_mul(d1)
            .and_then(|v| v.checked_mul(d2))
            .ok_or(FftError::SizeOverflow)?;
        let backend = engine.select_backend_for::<F>(total)?;

        let inner = match backend {
            AutoBackend::Cpu => AutoFft3dInner::Cpu(FftPlan3D::<F>::new(d0, d1, d2)?),
            #[cfg(feature = "parallel")]
            AutoBackend::Parallel => AutoFft3dInner::Parallel(
                FftPlan3D::<F>::new(d0, d1, d2)?,
                engine.dispatch_options(),
            ),
            #[cfg(not(feature = "parallel"))]
            AutoBackend::Parallel => unreachable!("validated by select_backend"),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => AutoFft3dInner::Metal(MetalFftPlan3D::<F>::new(d0, d1, d2)?),
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => AutoFft3dInner::Hip(HipFftPlan3D::<F>::with_precision(
                d0,
                d1,
                d2,
                HipFftPrecision::Auto,
            )?),
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            shape: (d0, d1, d2),
            backend,
            inner,
        })
    }

    /// 3D grid dimensions `(d0, d1, d2)`.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> (usize, usize, usize) {
        self.shape
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Execute an in-place forward 3D complex FFT reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn forward_in_place_with(
        &self,
        data: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match &self.inner {
            AutoFft3dInner::Cpu(p) => {
                p.forward_with(data, ws.cpu_mut())?;
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoFft3dInner::Parallel(p, opts) => {
                par_fft_3d_with(
                    WorkScheduler::global(),
                    p,
                    data,
                    Direction::Forward,
                    ws.cpu_mut(),
                    opts.clone(),
                )?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoFft3dInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.process_batch_with(data, Direction::Forward, Normalization::Unnormalized, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoFft3dInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.forward_with(data, hws)?;
                Ok(())
            }
        }
    }

    /// Execute an in-place forward 3D complex FFT on row-major `data` (`d0 * d1 * d2`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn forward_in_place(&self, data: &mut [Complex<F>]) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.forward_in_place_with(data, &mut ws)
    }

    /// Execute an in-place normalized (`1 / (d0 * d1 * d2)`) inverse 3D complex FFT reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn inverse_normalized_in_place_with(
        &self,
        data: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match &self.inner {
            AutoFft3dInner::Cpu(p) => {
                p.inverse_normalized_with(data, ws.cpu_mut())?;
                Ok(())
            }
            #[cfg(feature = "parallel")]
            AutoFft3dInner::Parallel(p, opts) => {
                par_ifft_3d_normalized_with(
                    WorkScheduler::global(),
                    p,
                    data,
                    ws.cpu_mut(),
                    opts.clone(),
                )?;
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoFft3dInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.process_batch_with(data, Direction::Inverse, Normalization::Normalized, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoFft3dInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.inverse_normalized_with(data, hws)?;
                Ok(())
            }
        }
    }

    /// Execute an in-place normalized (`1 / (d0 * d1 * d2)`) inverse 3D complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on length mismatch or backend execution failure.
    pub fn inverse_normalized_in_place(&self, data: &mut [Complex<F>]) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.inverse_normalized_in_place_with(data, &mut ws)
    }

    /// Execute `batch` 3D complex FFTs directly in place on a resident [`AutoDeviceBuffer`]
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
            (AutoFft3dInner::Cpu(p), AutoDeviceBuffer::Host(bytes)) => {
                let vol = self.shape.0 * self.shape.1 * self.shape.2;
                let elems = batch.checked_mul(vol).ok_or(FftError::SizeOverflow)?;
                let need = host_validate_bytes(bytes, elems, size_of::<Complex<F>>())?;
                let mut host = vec![Complex::new(F::ZERO, F::ZERO); elems];
                F::read_complex_le(&bytes[..need], &mut host);
                let cws = ws.cpu_mut();
                for slice in host.chunks_exact_mut(vol) {
                    match (direction, normalization) {
                        (Direction::Inverse, Normalization::Normalized) => {
                            p.inverse_normalized_with(slice, cws)?;
                        }
                        (_, Normalization::Ortho) => {
                            p.process_with(slice, direction, cws)?;
                            if let Some(s) = normalization.scale_factor(direction, vol) {
                                let sf = F::from_f64(s);
                                for z in slice.iter_mut() {
                                    z.re *= sf;
                                    z.im *= sf;
                                }
                            }
                        }
                        _ => p.process_with(slice, direction, cws)?,
                    }
                }
                F::write_complex_le(&host, &mut bytes[..need]);
                Ok(())
            }
            #[cfg(feature = "parallel")]
            (AutoFft3dInner::Parallel(p, opts), AutoDeviceBuffer::Host(bytes)) => {
                let vol = self.shape.0 * self.shape.1 * self.shape.2;
                let elems = batch.checked_mul(vol).ok_or(FftError::SizeOverflow)?;
                let need = host_validate_bytes(bytes, elems, size_of::<Complex<F>>())?;
                let mut host = vec![Complex::new(F::ZERO, F::ZERO); elems];
                F::read_complex_le(&bytes[..need], &mut host);
                let cws = ws.cpu_mut();
                for slice in host.chunks_exact_mut(vol) {
                    match (direction, normalization) {
                        (Direction::Inverse, Normalization::Normalized) => {
                            par_ifft_3d_normalized_with(
                                WorkScheduler::global(),
                                p,
                                slice,
                                cws,
                                opts.clone(),
                            )?;
                        }
                        (_, Normalization::Ortho) => {
                            par_fft_3d_with(
                                WorkScheduler::global(),
                                p,
                                slice,
                                direction,
                                cws,
                                opts.clone(),
                            )?;
                            if let Some(s) = normalization.scale_factor(direction, vol) {
                                let sf = F::from_f64(s);
                                for z in slice.iter_mut() {
                                    z.re *= sf;
                                    z.im *= sf;
                                }
                            }
                        }
                        _ => {
                            par_fft_3d_with(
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
                F::write_complex_le(&host, &mut bytes[..need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (AutoFft3dInner::Metal(p), AutoDeviceBuffer::Metal(mbuf)) => {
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
            (AutoFft3dInner::Hip(p), AutoDeviceBuffer::Hip(hbuf)) => {
                let sb = p.scratch_bytes(batch).max(16);
                let hws = ws.hip_mut(p.context())?;
                let (flight, scratch) = hws.flight_and_scratch(sb)?;
                p.process_device(hbuf, scratch, batch, direction, normalization, flight)?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoFftPlan3D::process_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute `batch` 3D complex FFTs directly in place on a resident [`AutoDeviceBuffer`].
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
