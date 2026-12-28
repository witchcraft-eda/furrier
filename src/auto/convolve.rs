use std::fmt;
use std::vec;
use std::vec::Vec;

use crate::core::FftError;
use crate::spectral::{ConvolveMode, FftConvolver};

#[cfg(feature = "metal")]
use crate::metal::MetalConvolver;

#[cfg(feature = "hip")]
use crate::hip::{HipConvolver, HipFftPrecision};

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
