use std::fmt;
use std::vec;
use std::vec::Vec;

use crate::core::{Complex, FftError, RfftPlan3D, next_fast_len};
use crate::spectral::{ConvolveMode, FftConvolver, convolve_fft_2d};

#[cfg(feature = "metal")]
use crate::metal::{
    MetalConvolve2DMode, MetalConvolve3DMode, MetalConvolver, MetalConvolver2D, MetalConvolver3D,
};

#[cfg(feature = "hip")]
use crate::hip::{HipConvolver, HipConvolver2D, HipConvolver3D, HipFftPrecision};

use super::workspace::host_validate_bytes;
use super::{
    AutoBackend, AutoDeviceBuffer, AutoError, AutoPolicy, AutoScalar, AutoWorkspace, SpectralEngine,
};

// ============================================================================
// AutoConvolver<F>: Backend-neutral 1D Real Linear FIR Convolver
// ============================================================================

#[cfg(feature = "spectral")]
#[allow(clippy::large_enum_variant)]
enum AutoConvolverInner<F: AutoScalar> {
    Cpu(FftConvolver<F>),
    #[cfg(feature = "metal")]
    Metal(MetalConvolver<F>),
    #[cfg(feature = "hip")]
    Hip(HipConvolver<F>),
}

/// Unified backend-neutral 1D real linear FIR convolver (`FftConvolver` / `MetalConvolver` /
/// `HipConvolver`) with zero-copy GPU [`AutoDeviceBuffer`] execution.
#[cfg(feature = "spectral")]
pub struct AutoConvolver<F: AutoScalar> {
    signal_len: usize,
    kernel_len: usize,
    backend: AutoBackend,
    inner: AutoConvolverInner<F>,
}

#[cfg(feature = "spectral")]
impl<F: AutoScalar> fmt::Debug for AutoConvolver<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoConvolver")
            .field("signal_len", &self.signal_len)
            .field("kernel_len", &self.kernel_len)
            .field("backend", &self.backend)
            .finish()
    }
}

#[cfg(feature = "spectral")]
impl<F: AutoScalar> AutoConvolver<F> {
    /// Construct a backend-neutral linear convolver for `signal_len` inputs and FIR `kernel`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `signal_len == 0`, `kernel` is empty, or backend creation fails.
    pub fn new(
        signal_len: usize,
        kernel: &[F],
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        if signal_len == 0 || kernel.is_empty() {
            return Err(FftError::ZeroLength.into());
        }

        let work = signal_len
            .checked_add(kernel.len())
            .ok_or(FftError::SizeOverflow)?;
        let mut backend = engine.select_backend_for::<F>(work)?;
        if backend == AutoBackend::Parallel {
            if engine.policy() == AutoPolicy::ForceParallel {
                return Err(AutoError::UnsupportedBackend {
                    message: "AutoConvolver does not yet implement the Parallel backend".into(),
                });
            }
            backend = AutoBackend::Cpu;
        }

        let inner = match backend {
            AutoBackend::Cpu | AutoBackend::Parallel => {
                AutoConvolverInner::Cpu(FftConvolver::<F>::new(kernel, None)?)
            }
            #[cfg(feature = "metal")]
            AutoBackend::Metal => {
                AutoConvolverInner::Metal(MetalConvolver::<F>::new(signal_len, kernel)?)
            }
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => AutoConvolverInner::Hip(HipConvolver::<F>::with_precision(
                kernel,
                None,
                HipFftPrecision::Auto,
            )?),
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            signal_len,
            kernel_len: kernel.len(),
            backend,
            inner,
        })
    }

    /// Configured input signal length.
    #[must_use]
    #[inline]
    pub const fn signal_len(&self) -> usize {
        self.signal_len
    }

    /// Configured FIR kernel length.
    #[must_use]
    #[inline]
    pub const fn kernel_len(&self) -> usize {
        self.kernel_len
    }

    /// Full linear convolution output length (`signal_len + kernel_len - 1`).
    #[must_use]
    #[inline]
    pub const fn full_len(&self) -> usize {
        self.signal_len + self.kernel_len - 1
    }

    /// Zero-padded FFT length used for in-place GPU [`Self::convolve_device`] buffers (equals
    /// `MetalConvolver::nfft()` when GPU-backed, or `full_len()` on CPU).
    #[must_use]
    pub fn device_fft_len(&self) -> usize {
        match &self.inner {
            AutoConvolverInner::Cpu(_) => self.full_len(),
            #[cfg(feature = "metal")]
            AutoConvolverInner::Metal(p) => p.nfft(),
            #[cfg(feature = "hip")]
            AutoConvolverInner::Hip(_) => self.full_len(),
        }
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Convolve real `signal` (length `self.signal_len()`) with the precomputed FIR kernel under
    /// `mode` (`Full`, `Same`, or `Valid`), reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on signal length mismatch or backend error.
    pub fn convolve_with(
        &self,
        signal: &[F],
        mode: ConvolveMode,
        ws: &mut AutoWorkspace,
    ) -> Result<Vec<F>, AutoError> {
        if signal.len() != self.signal_len {
            return Err(FftError::LengthMismatch {
                expected: self.signal_len,
                actual: signal.len(),
            }
            .into());
        }

        match &self.inner {
            AutoConvolverInner::Cpu(p) => {
                let mut full = vec![F::ZERO; self.full_len()];
                p.convolve_full_into_with(signal, &mut full, ws.cpu_mut())?;
                Ok(slice_convolve_mode(
                    &full,
                    self.signal_len,
                    self.kernel_len,
                    mode,
                ))
            }
            #[cfg(feature = "metal")]
            AutoConvolverInner::Metal(p) => {
                let mut full = vec![F::ZERO; self.full_len()];
                let mws = ws.metal_mut(p.context());
                p.convolve_batch_with(signal, &mut full, mws)?;
                Ok(slice_convolve_mode(
                    &full,
                    self.signal_len,
                    self.kernel_len,
                    mode,
                ))
            }
            #[cfg(feature = "hip")]
            AutoConvolverInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                Ok(p.convolve_with(signal, mode, hws)?)
            }
        }
    }

    /// Convolve real `signal` (length `self.signal_len()`) with the precomputed FIR kernel under
    /// `mode` (`Full`, `Same`, or `Valid`).
    ///
    /// # Errors
    ///
    /// See [`Self::convolve_with`].
    pub fn convolve(&self, signal: &[F], mode: ConvolveMode) -> Result<Vec<F>, AutoError> {
        let mut ws = AutoWorkspace::new();
        self.convolve_with(signal, mode, &mut ws)
    }

    /// Execute `batch` linear convolutions directly in place on a resident [`AutoDeviceBuffer`]
    /// (`padded_io`, stride `self.device_fft_len()` real elements per batch lane, zero-padded
    /// past `signal_len`), reusing pooled scratch buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan/buffer backends do not match, or the
    /// underlying backend error.
    pub fn convolve_device_with(
        &self,
        padded_io: &mut AutoDeviceBuffer,
        batch: usize,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match (&self.inner, padded_io) {
            (AutoConvolverInner::Cpu(p), AutoDeviceBuffer::Host(bytes)) => {
                let stride = self.device_fft_len();
                let elems = batch.checked_mul(stride).ok_or(FftError::SizeOverflow)?;
                let need = host_validate_bytes(bytes, elems, size_of::<F>())?;
                let mut host = vec![F::ZERO; elems];
                F::read_real_le(&bytes[..need], &mut host);
                let mut full = vec![F::ZERO; self.full_len()];
                let cws = ws.cpu_mut();
                for lane in host.chunks_exact_mut(stride) {
                    p.convolve_full_into_with(&lane[..self.signal_len], &mut full, cws)?;
                    lane[..self.full_len()].copy_from_slice(&full);
                }
                F::write_real_le(&host, &mut bytes[..need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (AutoConvolverInner::Metal(p), AutoDeviceBuffer::Metal(buf)) => {
                let sb = p.scratch_bytes(batch).max(16);
                let scratch = ws.metal_mut(p.context()).scratch_buffer(sb)?;
                p.convolve_shared(buf, scratch, batch)?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoConvolver::convolve_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute `batch` linear convolutions directly in place on a resident [`AutoDeviceBuffer`].
    ///
    /// # Errors
    ///
    /// See [`Self::convolve_device_with`].
    pub fn convolve_device(
        &self,
        padded_io: &mut AutoDeviceBuffer,
        batch: usize,
    ) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.convolve_device_with(padded_io, batch, &mut ws)
    }
}

#[cfg(feature = "spectral")]
fn slice_convolve_mode<F: Copy>(full: &[F], na: usize, nb: usize, mode: ConvolveMode) -> Vec<F> {
    match mode {
        ConvolveMode::Full => full.to_vec(),
        ConvolveMode::Same => {
            let start = (nb - 1) / 2;
            full[start..start + na].to_vec()
        }
        ConvolveMode::Valid => {
            let min_len = na.min(nb);
            let max_len = na.max(nb);
            let start = min_len - 1;
            let len = max_len - min_len + 1;
            full[start..start + len].to_vec()
        }
    }
}

// ============================================================================
// AutoConvolver2D<F>: Backend-neutral 2D Real Tiled Linear Spectral Convolver
// ============================================================================

#[cfg(feature = "spectral")]
#[allow(clippy::large_enum_variant)]
enum AutoConvolver2DInner<F: AutoScalar> {
    Cpu {
        kernel: Vec<F>,
        k_rows: usize,
        k_cols: usize,
        mode: ConvolveMode,
    },
    #[cfg(feature = "metal")]
    Metal(MetalConvolver2D<F>),
    #[cfg(feature = "hip")]
    Hip(HipConvolver2D<F>),
}

/// Unified backend-neutral 2D real linear spectral convolver routing between CPU
/// [`convolve_fft_2d`], Apple Silicon GPU tiled overlap-save `MetalConvolver2D`,
/// and AMD ROCm GPU tiled overlap-save `HipConvolver2D`.
#[cfg(feature = "spectral")]
pub struct AutoConvolver2D<F: AutoScalar> {
    in_rows: usize,
    in_cols: usize,
    out_rows: usize,
    out_cols: usize,
    backend: AutoBackend,
    inner: AutoConvolver2DInner<F>,
}

#[cfg(feature = "spectral")]
impl<F: AutoScalar> fmt::Debug for AutoConvolver2D<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoConvolver2D")
            .field("input_shape", &(self.in_rows, self.in_cols))
            .field("output_shape", &(self.out_rows, self.out_cols))
            .field("backend", &self.backend)
            .finish()
    }
}

#[cfg(feature = "spectral")]
impl<F: AutoScalar> AutoConvolver2D<F> {
    /// Construct a backend-neutral 2D linear convolver for `(in_rows, in_cols)` images and a
    /// `(k_rows, k_cols)` real kernel under `mode`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if dimensions are zero, `kernel.len() != k_rows * k_cols`,
    /// `mode == Valid` with image smaller than kernel, or the forced backend is unavailable.
    pub fn new(
        in_rows: usize,
        in_cols: usize,
        kernel: &[F],
        k_rows: usize,
        k_cols: usize,
        mode: ConvolveMode,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        if in_rows == 0 || in_cols == 0 || k_rows == 0 || k_cols == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let k_elems = k_rows.checked_mul(k_cols).ok_or(FftError::SizeOverflow)?;
        if kernel.len() != k_elems {
            return Err(FftError::LengthMismatch {
                expected: k_elems,
                actual: kernel.len(),
            }
            .into());
        }

        let (out_rows, out_cols) = match mode {
            ConvolveMode::Full => (
                in_rows
                    .checked_add(k_rows - 1)
                    .ok_or(FftError::SizeOverflow)?,
                in_cols
                    .checked_add(k_cols - 1)
                    .ok_or(FftError::SizeOverflow)?,
            ),
            ConvolveMode::Same => (in_rows, in_cols),
            ConvolveMode::Valid => {
                if in_rows < k_rows || in_cols < k_cols {
                    return Err(FftError::InvalidParameter {
                        message: std::format!(
                            "Valid 2D convolution requires input ({in_rows}x{in_cols}) >= kernel ({k_rows}x{k_cols})"
                        ),
                    }
                    .into());
                }

                (in_rows - k_rows + 1, in_cols - k_cols + 1)
            }
        };

        let work = in_rows.checked_mul(in_cols).ok_or(FftError::SizeOverflow)?;
        let mut backend = engine.select_backend_for::<F>(work)?;
        if backend == AutoBackend::Parallel {
            if engine.policy() == AutoPolicy::ForceParallel {
                return Err(AutoError::UnsupportedBackend {
                    message: "AutoConvolver2D does not yet implement the Parallel backend".into(),
                });
            }

            backend = AutoBackend::Cpu;
        }

        let inner = match backend {
            AutoBackend::Cpu | AutoBackend::Parallel => AutoConvolver2DInner::Cpu {
                kernel: kernel.to_vec(),
                k_rows,
                k_cols,
                mode,
            },
            #[cfg(feature = "metal")]
            AutoBackend::Metal => {
                let m_mode = match mode {
                    ConvolveMode::Full => MetalConvolve2DMode::Full,
                    ConvolveMode::Same => MetalConvolve2DMode::Same,
                    ConvolveMode::Valid => MetalConvolve2DMode::Valid,
                };
                AutoConvolver2DInner::Metal(MetalConvolver2D::<F>::new(
                    in_rows, in_cols, kernel, k_rows, k_cols, m_mode,
                )?)
            }
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => AutoConvolver2DInner::Hip(HipConvolver2D::<F>::with_precision(
                in_rows,
                in_cols,
                kernel,
                k_rows,
                k_cols,
                mode,
                HipFftPrecision::Auto,
            )?),
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            in_rows,
            in_cols,
            out_rows,
            out_cols,
            backend,
            inner,
        })
    }

    /// Expected input image dimensions `(in_rows, in_cols)`.
    #[must_use]
    #[inline]
    pub const fn input_shape(&self) -> (usize, usize) {
        (self.in_rows, self.in_cols)
    }

    /// Output image dimensions `(out_rows, out_cols)`.
    #[must_use]
    #[inline]
    pub const fn output_shape(&self) -> (usize, usize) {
        (self.out_rows, self.out_cols)
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Convolve a single row-major `(in_rows, in_cols)` real image into `output` (length
    /// `out_rows * out_cols`), reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on buffer length mismatch or backend error.
    pub fn convolve_into_with(
        &self,
        image: &[F],
        output: &mut [F],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        let in_elems = self.in_rows * self.in_cols;
        let out_elems = self.out_rows * self.out_cols;

        if image.len() != in_elems {
            return Err(FftError::LengthMismatch {
                expected: in_elems,
                actual: image.len(),
            }
            .into());
        }

        if output.len() != out_elems {
            return Err(FftError::LengthMismatch {
                expected: out_elems,
                actual: output.len(),
            }
            .into());
        }

        match &self.inner {
            AutoConvolver2DInner::Cpu {
                kernel,
                k_rows,
                k_cols,
                mode,
            } => {
                let _ = ws;
                let (res, _) = convolve_fft_2d(
                    image,
                    (self.in_rows, self.in_cols),
                    kernel,
                    (*k_rows, *k_cols),
                    *mode,
                )?;
                output.copy_from_slice(&res);
                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoConvolver2DInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.convolve_batch_with(image, output, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoConvolver2DInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.convolve_batch_with(image, output, hws)?;
                Ok(())
            }
        }
    }

    /// Convolve a single row-major `(in_rows, in_cols)` real image returning a newly allocated
    /// row-major `Vec` of shape [`Self::output_shape`].
    ///
    /// # Errors
    ///
    /// See [`Self::convolve_into_with`].
    pub fn convolve_with(&self, image: &[F], ws: &mut AutoWorkspace) -> Result<Vec<F>, AutoError> {
        let mut out = vec![F::ZERO; self.out_rows * self.out_cols];
        self.convolve_into_with(image, &mut out, ws)?;
        Ok(out)
    }

    /// Convolve a single row-major `(in_rows, in_cols)` real image.
    ///
    /// # Errors
    ///
    /// See [`Self::convolve_into_with`].
    pub fn convolve(&self, image: &[F]) -> Result<Vec<F>, AutoError> {
        let mut ws = AutoWorkspace::new();
        self.convolve_with(image, &mut ws)
    }
}

// ============================================================================
// AutoConvolver3D<F>: Backend-neutral 3D Real Tiled Linear Spectral Convolver
// ============================================================================

#[cfg(feature = "spectral")]
struct CpuConvolver3D<F: AutoScalar> {
    pad_shape: (usize, usize, usize),
    out_offset: (usize, usize, usize),
    rfft: RfftPlan3D<F>,
    kernel_spec: Vec<Complex<F>>,
}

#[cfg(feature = "spectral")]
#[allow(clippy::large_enum_variant)]
enum AutoConvolver3DInner<F: AutoScalar> {
    Cpu(CpuConvolver3D<F>),
    #[cfg(feature = "metal")]
    Metal(MetalConvolver3D<F>),
    #[cfg(feature = "hip")]
    Hip(HipConvolver3D<F>),
}

/// Unified backend-neutral 3D real linear spectral convolver routing between CPU 3D RFFT
/// linear convolution, Apple Silicon GPU tiled overlap-save `MetalConvolver3D`,
/// and AMD ROCm GPU tiled overlap-save `HipConvolver3D`.
#[cfg(feature = "spectral")]
pub struct AutoConvolver3D<F: AutoScalar> {
    in_shape: (usize, usize, usize),
    out_shape: (usize, usize, usize),
    backend: AutoBackend,
    inner: AutoConvolver3DInner<F>,
}

#[cfg(feature = "spectral")]
impl<F: AutoScalar> fmt::Debug for AutoConvolver3D<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoConvolver3D")
            .field("input_shape", &self.in_shape)
            .field("output_shape", &self.out_shape)
            .field("backend", &self.backend)
            .finish()
    }
}

#[cfg(feature = "spectral")]
impl<F: AutoScalar> AutoConvolver3D<F> {
    /// Construct a backend-neutral 3D linear convolver for row-major `(in_d0, in_d1, in_d2)`
    /// volumes and a `(k_d0, k_d1, k_d2)` real kernel under `mode`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if any dimension is zero, `kernel.len() != k_d0 * k_d1 * k_d2`,
    /// `mode == Valid` with volume smaller than kernel, or the forced backend is unavailable.
    pub fn new(
        input_shape: (usize, usize, usize),
        kernel: &[F],
        kernel_shape: (usize, usize, usize),
        mode: ConvolveMode,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        let (in_d0, in_d1, in_d2) = input_shape;
        let (k_d0, k_d1, k_d2) = kernel_shape;

        if in_d0 == 0 || in_d1 == 0 || in_d2 == 0 || k_d0 == 0 || k_d1 == 0 || k_d2 == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let k_elems = k_d0
            .checked_mul(k_d1)
            .and_then(|v| v.checked_mul(k_d2))
            .ok_or(FftError::SizeOverflow)?;

        if kernel.len() != k_elems {
            return Err(FftError::LengthMismatch {
                expected: k_elems,
                actual: kernel.len(),
            }
            .into());
        }

        let (out_shape, out_offset) = match mode {
            ConvolveMode::Full => (
                (
                    in_d0.checked_add(k_d0 - 1).ok_or(FftError::SizeOverflow)?,
                    in_d1.checked_add(k_d1 - 1).ok_or(FftError::SizeOverflow)?,
                    in_d2.checked_add(k_d2 - 1).ok_or(FftError::SizeOverflow)?,
                ),
                (0, 0, 0),
            ),
            ConvolveMode::Same => (
                (in_d0, in_d1, in_d2),
                ((k_d0 - 1) / 2, (k_d1 - 1) / 2, (k_d2 - 1) / 2),
            ),
            ConvolveMode::Valid => {
                if in_d0 < k_d0 || in_d1 < k_d1 || in_d2 < k_d2 {
                    return Err(FftError::InvalidParameter {
                        message: std::format!(
                            "Valid 3D convolution requires input ({in_d0}x{in_d1}x{in_d2}) >= kernel ({k_d0}x{k_d1}x{k_d2})"
                        ),
                    }
                    .into());
                }

                (
                    (in_d0 - k_d0 + 1, in_d1 - k_d1 + 1, in_d2 - k_d2 + 1),
                    (k_d0 - 1, k_d1 - 1, k_d2 - 1),
                )
            }
        };

        let work = in_d0
            .checked_mul(in_d1)
            .and_then(|v| v.checked_mul(in_d2))
            .ok_or(FftError::SizeOverflow)?;
        let mut backend = engine.select_backend_for::<F>(work)?;

        if backend == AutoBackend::Parallel {
            if engine.policy() == AutoPolicy::ForceParallel {
                return Err(AutoError::UnsupportedBackend {
                    message: "AutoConvolver3D does not yet implement the Parallel backend".into(),
                });
            }

            backend = AutoBackend::Cpu;
        }

        let inner = match backend {
            AutoBackend::Cpu | AutoBackend::Parallel => {
                let p0 = next_fast_len(in_d0.checked_add(k_d0 - 1).ok_or(FftError::SizeOverflow)?);
                let p1 = next_fast_len(in_d1.checked_add(k_d1 - 1).ok_or(FftError::SizeOverflow)?);
                let p2 = next_fast_len(in_d2.checked_add(k_d2 - 1).ok_or(FftError::SizeOverflow)?);

                let pad_elems = p0
                    .checked_mul(p1)
                    .and_then(|v| v.checked_mul(p2))
                    .ok_or(FftError::SizeOverflow)?;
                let rfft = RfftPlan3D::<F>::new(p0, p1, p2)?;

                let mut padded_k = vec![F::ZERO; pad_elems];
                for z in 0..k_d0 {
                    for y in 0..k_d1 {
                        let dst = (z * p1 + y) * p2;
                        let src = (z * k_d1 + y) * k_d2;
                        padded_k[dst..dst + k_d2].copy_from_slice(&kernel[src..src + k_d2]);
                    }
                }

                let kernel_spec = rfft.forward(&padded_k)?;

                AutoConvolver3DInner::Cpu(CpuConvolver3D {
                    pad_shape: (p0, p1, p2),
                    out_offset,
                    rfft,
                    kernel_spec,
                })
            }
            #[cfg(feature = "metal")]
            AutoBackend::Metal => {
                let m_mode = match mode {
                    ConvolveMode::Full => MetalConvolve3DMode::Full,
                    ConvolveMode::Same => MetalConvolve3DMode::Same,
                    ConvolveMode::Valid => MetalConvolve3DMode::Valid,
                };
                AutoConvolver3DInner::Metal(MetalConvolver3D::<F>::new(
                    input_shape,
                    kernel,
                    kernel_shape,
                    m_mode,
                )?)
            }
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => AutoConvolver3DInner::Hip(HipConvolver3D::<F>::with_precision(
                input_shape,
                kernel,
                kernel_shape,
                mode,
                HipFftPrecision::Auto,
            )?),
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            in_shape: input_shape,
            out_shape,
            backend,
            inner,
        })
    }

    /// Expected input volume dimensions `(in_d0, in_d1, in_d2)`.
    #[must_use]
    #[inline]
    pub const fn input_shape(&self) -> (usize, usize, usize) {
        self.in_shape
    }

    /// Output volume dimensions `(out_d0, out_d1, out_d2)`.
    #[must_use]
    #[inline]
    pub const fn output_shape(&self) -> (usize, usize, usize) {
        self.out_shape
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Convolve a single row-major `(in_d0, in_d1, in_d2)` real volume into `output` (length
    /// `out_d0 * out_d1 * out_d2`), reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on buffer length mismatch or backend error.
    pub fn convolve_into_with(
        &self,
        volume: &[F],
        output: &mut [F],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        let in_elems = self.in_shape.0 * self.in_shape.1 * self.in_shape.2;
        let out_elems = self.out_shape.0 * self.out_shape.1 * self.out_shape.2;

        if volume.len() != in_elems {
            return Err(FftError::LengthMismatch {
                expected: in_elems,
                actual: volume.len(),
            }
            .into());
        }

        if output.len() != out_elems {
            return Err(FftError::LengthMismatch {
                expected: out_elems,
                actual: output.len(),
            }
            .into());
        }

        match &self.inner {
            AutoConvolver3DInner::Cpu(cpu) => {
                let (p0, p1, p2) = cpu.pad_shape;
                let (d0, d1, d2) = self.in_shape;
                let (o0, o1, o2) = self.out_shape;
                let (z0, y0, x0) = cpu.out_offset;

                let mut pad_buf = vec![F::ZERO; p0 * p1 * p2];
                for z in 0..d0 {
                    for y in 0..d1 {
                        let dst = (z * p1 + y) * p2;
                        let src = (z * d1 + y) * d2;
                        pad_buf[dst..dst + d2].copy_from_slice(&volume[src..src + d2]);
                    }
                }

                let mut spec = vec![Complex::ZERO; cpu.kernel_spec.len()];
                cpu.rfft.forward_with(&pad_buf, &mut spec, ws.cpu_mut())?;

                for (a, &b) in spec.iter_mut().zip(cpu.kernel_spec.iter()) {
                    *a *= b;
                }

                cpu.rfft
                    .inverse_normalized_with(&spec, &mut pad_buf, ws.cpu_mut())?;

                for z in 0..o0 {
                    for y in 0..o1 {
                        let src = ((z + z0) * p1 + (y + y0)) * p2 + x0;
                        let dst = (z * o1 + y) * o2;
                        output[dst..dst + o2].copy_from_slice(&pad_buf[src..src + o2]);
                    }
                }

                Ok(())
            }
            #[cfg(feature = "metal")]
            AutoConvolver3DInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.convolve_batch_with(volume, output, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            AutoConvolver3DInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.convolve_batch_with(volume, output, hws)?;
                Ok(())
            }
        }
    }

    /// Convolve a single row-major `(in_d0, in_d1, in_d2)` real volume returning a newly
    /// allocated row-major `Vec` of shape [`Self::output_shape`].
    ///
    /// # Errors
    ///
    /// See [`Self::convolve_into_with`].
    pub fn convolve_with(&self, volume: &[F], ws: &mut AutoWorkspace) -> Result<Vec<F>, AutoError> {
        let out_elems = self.out_shape.0 * self.out_shape.1 * self.out_shape.2;
        let mut out = vec![F::ZERO; out_elems];
        self.convolve_into_with(volume, &mut out, ws)?;
        Ok(out)
    }

    /// Convolve a single row-major `(in_d0, in_d1, in_d2)` real volume.
    ///
    /// # Errors
    ///
    /// See [`Self::convolve_into_with`].
    pub fn convolve(&self, volume: &[F]) -> Result<Vec<F>, AutoError> {
        let mut ws = AutoWorkspace::new();
        self.convolve_with(volume, &mut ws)
    }
}
