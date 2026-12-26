//! 3D & batched AMD HIP GPU complex FFT ([`HipFftPlan3D`]) and real-to-complex FFT
//! ([`HipRfftPlan3D`]) over row-major `(nx, ny, nz)` volumes inside a single [`cauldrun_hip::HipFlight`].
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;

use broomstick_complex::Complex;
use cauldrun_hip::{HipBuffer, HipContext, HipError, HipFlight};
use furrier_core::{Direction, FftError, Normalization};

use crate::HipFftError;
use crate::kernels::GpuPrecision;
use crate::plan1d::{HipFftPlan, SUB_BUFFER_ALIGN, checked_align_up, encode_transpose, to_u32};
use crate::rfft::HipRfftPlan;
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

/// AMD HIP GPU 3D complex FFT plan over row-major `(nx, ny, nz)` volumes (`nz` contiguous).
pub struct HipFftPlan3D<S: HipScalar> {
    nx: usize,
    ny: usize,
    nz: usize,
    plan_x: HipFftPlan<S>,
    plan_y: HipFftPlan<S>,
    plan_z: HipFftPlan<S>,
}

impl<S: HipScalar> fmt::Debug for HipFftPlan3D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipFftPlan3D")
            .field("scalar", &S::LABEL)
            .field("shape", &(self.nx, self.ny, self.nz))
            .finish()
    }
}

impl<S: HipScalar> HipFftPlan3D<S> {
    /// Construct a 3D complex GPU FFT plan for `(nx, ny, nz)` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn new(nx: usize, ny: usize, nz: usize) -> Result<Self, HipFftError> {
        Self::with_precision(nx, ny, nz, HipFftPrecision::Auto)
    }

    /// Construct a 3D complex GPU FFT plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(
        nx: usize,
        ny: usize,
        nz: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, nx, ny, nz, precision)
    }

    /// Construct a 3D complex GPU FFT plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        nx: usize,
        ny: usize,
        nz: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(FftError::ZeroLength.into());
        }
        let total = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let plan_x = HipFftPlan::<S>::with_context_and_precision(ctx, nx, precision)?;
        let plan_y = HipFftPlan::<S>::with_context_and_precision(ctx, ny, precision)?;
        let plan_z = HipFftPlan::<S>::with_context_and_precision(ctx, nz, precision)?;
        Ok(Self {
            nx,
            ny,
            nz,
            plan_x,
            plan_y,
            plan_z,
        })
    }

    /// Volume dimensions `(nx, ny, nz)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.nz)
    }

    /// Total complex elements per volume (`nx * ny * nz`).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nx == 0 || self.ny == 0 || self.nz == 0
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.plan_z.context()
    }

    #[inline]
    pub(crate) fn gpu_precision(&self) -> GpuPrecision {
        self.plan_z.gpu_precision()
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, HipFftError> {
        if batch == 0 {
            return Ok(0);
        }
        let cbytes = self.plan_z.gpu_precision().complex_bytes();
        let vol_raw = batch
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(cbytes))
            .ok_or(FftError::SizeOverflow)?;
        let vol_span = checked_align_up(vol_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let bx = batch
            .checked_mul(self.ny)
            .and_then(|v| v.checked_mul(self.nz))
            .ok_or(FftError::SizeOverflow)?;
        let by = batch
            .checked_mul(self.nx)
            .and_then(|v| v.checked_mul(self.nz))
            .ok_or(FftError::SizeOverflow)?;
        let bz = batch
            .checked_mul(self.nx)
            .and_then(|v| v.checked_mul(self.ny))
            .ok_or(FftError::SizeOverflow)?;
        let inner = self
            .plan_x
            .checked_scratch_bytes(bx)?
            .max(self.plan_y.checked_scratch_bytes(by)?)
            .max(self.plan_z.checked_scratch_bytes(bz)?);
        vol_span
            .checked_add(inner)
            .ok_or(FftError::SizeOverflow.into())
    }

    /// Encode in-place 3D FFT passes on device buffer `dev` at byte offset `dev_off` using
    /// `scratch` at `scratch_off` inside an existing [`HipFlight`].
    ///
    /// # Safety
    /// `dev` must hold `batch * self.len()` complex elements at `dev_off`, `scratch` must hold
    /// `self.checked_scratch_bytes(batch)` bytes at `scratch_off`, both disjoint and alive until
    /// `flight.synchronize()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_passes(
        &self,
        flight: &HipFlight,
        dev: &HipBuffer,
        dev_off: usize,
        scratch: &HipBuffer,
        scratch_off: usize,
        batch: usize,
        inverse: bool,
        scale: f64,
    ) -> Result<(), HipFftError> {
        let prec = self.plan_z.gpu_precision();
        let kernels = self.plan_z.kernels();
        let data_bytes = batch
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let vol_span =
            checked_align_up(data_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_off = scratch_off
            .checked_add(vol_span)
            .ok_or(FftError::SizeOverflow)?;

        let b_nx = batch.checked_mul(self.nx).ok_or(FftError::SizeOverflow)?;
        let ny_nz = self.ny.checked_mul(self.nz).ok_or(FftError::SizeOverflow)?;
        let bx = batch.checked_mul(ny_nz).ok_or(FftError::SizeOverflow)?;
        let by = b_nx.checked_mul(self.nz).ok_or(FftError::SizeOverflow)?;
        let bz = b_nx.checked_mul(self.ny).ok_or(FftError::SizeOverflow)?;

        // SAFETY: Caller guarantees `dev[dev_off..]` and `scratch[scratch_off..]` are disjoint
        // and sized for `batch` volumes + inner 1D scratch until synchronization.
        unsafe {
            self.plan_z.encode_passes(
                flight,
                dev,
                dev_off,
                Some(scratch),
                inner_off,
                bz,
                inverse,
                1.0,
            )?;
            encode_transpose(
                flight,
                kernels,
                dev,
                dev_off,
                scratch,
                scratch_off,
                self.ny,
                self.nz,
                b_nx,
            )?;
            self.plan_y.encode_passes(
                flight,
                scratch,
                scratch_off,
                Some(scratch),
                inner_off,
                by,
                inverse,
                1.0,
            )?;
            encode_transpose(
                flight,
                kernels,
                scratch,
                scratch_off,
                dev,
                dev_off,
                self.nx,
                ny_nz,
                batch,
            )?;
            self.plan_x.encode_passes(
                flight,
                dev,
                dev_off,
                Some(scratch),
                inner_off,
                bx,
                inverse,
                scale,
            )?;
            encode_transpose(
                flight,
                kernels,
                dev,
                dev_off,
                scratch,
                scratch_off,
                ny_nz,
                self.nx,
                batch,
            )?;
            encode_transpose(
                flight,
                kernels,
                scratch,
                scratch_off,
                dev,
                dev_off,
                self.nz,
                self.ny,
                b_nx,
            )?;
        }
        Ok(())
    }

    fn execute_batch_internal(
        &self,
        data: &mut [Complex<S>],
        dir: Direction,
        norm: Normalization,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if data.is_empty() {
            return Ok(());
        }
        let vol = self.len();
        if !data.len().is_multiple_of(vol) {
            return Err(FftError::BatchLengthMismatch {
                stride: vol,
                actual: data.len(),
            }
            .into());
        }
        let batch = data.len() / vol;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = match (dir, norm) {
            (Direction::Inverse, Normalization::Normalized) => 1.0 / (vol as f64),
            _ => 1.0,
        };
        let prec = self.plan_z.gpu_precision();
        let data_bytes = data
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(batch)?;

        let (flight, pin, dev, scratch) = ws.acquire_inplace(data_bytes, scratch_bytes)?;
        let scratch = scratch.expect("3D FFT always requests transpose scratch");
        S::pack_complex_pinned(prec, data, pin);

        flight.record_start()?;
        // SAFETY: `scratch` and `dev` are disjoint pooled allocations alive until synchronization.
        unsafe {
            flight.upload_async(pin, dev, data_bytes)?;
            self.encode_passes(flight, dev, 0, scratch, 0, batch, inverse, scale)?;
            flight.download_async(dev, pin, data_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(prec, pin, data);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Execute a single in-place forward 3D FFT using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_with(
        &self,
        buf: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if buf.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: buf.len(),
            }
            .into());
        }
        self.execute_batch_internal(buf, Direction::Forward, Normalization::Unnormalized, ws)
    }

    /// Execute a single in-place unnormalized inverse 3D FFT using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_with(
        &self,
        buf: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if buf.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: buf.len(),
            }
            .into());
        }
        self.execute_batch_internal(buf, Direction::Inverse, Normalization::Unnormalized, ws)
    }

    /// Execute a single in-place normalized (`1 / (nx * ny * nz)`) inverse 3D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_with(
        &self,
        buf: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if buf.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: buf.len(),
            }
            .into());
        }
        self.execute_batch_internal(buf, Direction::Inverse, Normalization::Normalized, ws)
    }

    /// Execute a single in-place forward 3D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.forward_with(buf, &mut ws)
    }

    /// Execute a single in-place normalized inverse 3D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.inverse_normalized_with(buf, &mut ws)
    }
}

/// AMD HIP GPU 3D real-to-complex (`RFFT3D`) and complex-to-real (`IRFFT3D`) plan.
///
/// Maps real `(nx, ny, nz)` volumes to Hermitian complex `(nx, ny, nz / 2 + 1)` spectra (and back).
pub struct HipRfftPlan3D<S: HipScalar> {
    nx: usize,
    ny: usize,
    nz: usize,
    plan_x: HipFftPlan<S>,
    plan_y: HipFftPlan<S>,
    rfft_z: HipRfftPlan<S>,
}

impl<S: HipScalar> fmt::Debug for HipRfftPlan3D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipRfftPlan3D")
            .field("scalar", &S::LABEL)
            .field("shape", &(self.nx, self.ny, self.nz))
            .field("spectrum_shape", &self.spectrum_shape())
            .finish()
    }
}

impl<S: HipScalar> HipRfftPlan3D<S> {
    /// Construct a 3D real-to-complex GPU FFT plan for `(nx, ny, nz)` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn new(nx: usize, ny: usize, nz: usize) -> Result<Self, HipFftError> {
        Self::with_precision(nx, ny, nz, HipFftPrecision::Auto)
    }

    /// Construct a 3D real-to-complex GPU FFT plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(
        nx: usize,
        ny: usize,
        nz: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, nx, ny, nz, precision)
    }

    /// Construct a 3D real-to-complex GPU FFT plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        nx: usize,
        ny: usize,
        nz: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(FftError::ZeroLength.into());
        }
        let total = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let plan_x = HipFftPlan::<S>::with_context_and_precision(ctx, nx, precision)?;
        let plan_y = HipFftPlan::<S>::with_context_and_precision(ctx, ny, precision)?;
        let rfft_z = HipRfftPlan::<S>::with_context_and_precision(ctx, nz, precision)?;
        Ok(Self {
            nx,
            ny,
            nz,
            plan_x,
            plan_y,
            rfft_z,
        })
    }

    /// Real volume dimensions `(nx, ny, nz)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.nz)
    }

    /// Complex half-spectrum dimensions `(nx, ny, nz / 2 + 1)`.
    #[must_use]
    #[inline]
    pub fn spectrum_shape(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.rfft_z.spectrum_len())
    }

    /// Number of real elements per volume (`nx * ny * nz`).
    #[must_use]
    #[inline]
    pub fn real_len(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    /// Number of complex elements per half-spectrum volume (`nx * ny * (nz / 2 + 1)`).
    #[must_use]
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.nx * self.ny * self.rfft_z.spectrum_len()
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.rfft_z.context()
    }

    fn checked_scratch_bytes(&self, batch: usize, inverse: bool) -> Result<usize, HipFftError> {
        if batch == 0 {
            return Ok(0);
        }
        let cbytes = self.rfft_z.gpu_precision().complex_bytes();
        let sz = self.rfft_z.spectrum_len();
        let spec_raw = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(cbytes))
            .ok_or(FftError::SizeOverflow)?;
        let spec_span =
            checked_align_up(spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let b_nx = batch.checked_mul(self.nx).ok_or(FftError::SizeOverflow)?;
        let bx = batch
            .checked_mul(self.ny)
            .and_then(|v| v.checked_mul(sz))
            .ok_or(FftError::SizeOverflow)?;
        let by = b_nx.checked_mul(sz).ok_or(FftError::SizeOverflow)?;
        let bz = b_nx.checked_mul(self.ny).ok_or(FftError::SizeOverflow)?;
        let inner = self
            .plan_x
            .checked_scratch_bytes(bx)?
            .max(self.plan_y.checked_scratch_bytes(by)?)
            .max(self.rfft_z.checked_scratch_bytes(bz)?);
        let prefix = if inverse {
            spec_span.checked_mul(2).ok_or(FftError::SizeOverflow)?
        } else {
            spec_span
        };
        prefix
            .checked_add(inner)
            .ok_or(FftError::SizeOverflow.into())
    }

    fn forward_batch_internal(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if input.is_empty() && output.is_empty() {
            return Ok(());
        }
        let r_vol = self.real_len();
        let s_vol = self.spectrum_len();
        if !input.len().is_multiple_of(r_vol) {
            return Err(FftError::BatchLengthMismatch {
                stride: r_vol,
                actual: input.len(),
            }
            .into());
        }
        let batch = input.len() / r_vol;
        let expected_out = batch.checked_mul(s_vol).ok_or(FftError::SizeOverflow)?;
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let prec = self.rfft_z.gpu_precision();
        let kernels = self.rfft_z.kernels();
        let sz = self.rfft_z.spectrum_len();
        let in_bytes = input
            .len()
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let spec_span =
            checked_align_up(out_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(batch, false)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scratch_bytes)?;
        let scratch = scratch.expect("3D RFFT requires transpose scratch");
        S::pack_real_pinned(prec, input, pin_in);

        let b_nx = batch.checked_mul(self.nx).ok_or(FftError::SizeOverflow)?;
        let sz_ny = sz.checked_mul(self.ny).ok_or(FftError::SizeOverflow)?;
        let bx = batch.checked_mul(sz_ny).ok_or(FftError::SizeOverflow)?;
        let by = b_nx.checked_mul(sz).ok_or(FftError::SizeOverflow)?;
        let bz = b_nx.checked_mul(self.ny).ok_or(FftError::SizeOverflow)?;

        flight.record_start()?;
        // SAFETY: Disjoint scratch sub-ranges and live pooled buffers across `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            self.rfft_z.encode_forward(
                flight,
                dev_in,
                0,
                dev_out,
                0,
                Some(scratch),
                spec_span,
                bz,
            )?;
            encode_transpose(flight, kernels, dev_out, 0, scratch, 0, self.ny, sz, b_nx)?;
            self.plan_y.encode_passes(
                flight,
                scratch,
                0,
                Some(scratch),
                spec_span,
                by,
                false,
                1.0,
            )?;
            encode_transpose(
                flight, kernels, scratch, 0, dev_out, 0, self.nx, sz_ny, batch,
            )?;
            self.plan_x.encode_passes(
                flight,
                dev_out,
                0,
                Some(scratch),
                spec_span,
                bx,
                false,
                1.0,
            )?;
            encode_transpose(
                flight, kernels, dev_out, 0, scratch, 0, sz_ny, self.nx, batch,
            )?;
            encode_transpose(flight, kernels, scratch, 0, dev_out, 0, sz, self.ny, b_nx)?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(prec, pin_out, output);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    fn inverse_batch_internal(
        &self,
        input: &[Complex<S>],
        output: &mut [S],
        norm: Normalization,
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if input.is_empty() && output.is_empty() {
            return Ok(());
        }
        let s_vol = self.spectrum_len();
        let r_vol = self.real_len();
        if !input.len().is_multiple_of(s_vol) {
            return Err(FftError::BatchLengthMismatch {
                stride: s_vol,
                actual: input.len(),
            }
            .into());
        }
        let batch = input.len() / s_vol;
        let expected_out = batch.checked_mul(r_vol).ok_or(FftError::SizeOverflow)?;
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let prec = self.rfft_z.gpu_precision();
        let kernels = self.rfft_z.kernels();
        let sz = self.rfft_z.spectrum_len();
        let in_bytes = input
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let spec_span =
            checked_align_up(in_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let spec_b_off = spec_span;
        let inner_off = spec_span.checked_mul(2).ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(batch, true)?;
        let scale = match norm {
            Normalization::Unnormalized => 1.0,
            Normalization::Normalized => 1.0 / (r_vol as f64),
        };

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scratch_bytes)?;
        let scratch = scratch.expect("3D IRFFT requires transpose scratch");
        S::pack_complex_pinned(prec, input, pin_in);

        let b_nx = batch.checked_mul(self.nx).ok_or(FftError::SizeOverflow)?;
        let sz_ny = sz.checked_mul(self.ny).ok_or(FftError::SizeOverflow)?;
        let bx = batch.checked_mul(sz_ny).ok_or(FftError::SizeOverflow)?;
        let by = b_nx.checked_mul(sz).ok_or(FftError::SizeOverflow)?;
        let bz = b_nx.checked_mul(self.ny).ok_or(FftError::SizeOverflow)?;

        flight.record_start()?;
        // SAFETY: Disjoint scratch sub-ranges `[0..spec_span]`, `[spec_b_off..inner_off]`, and
        // `[inner_off..]`; all buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            encode_transpose(flight, kernels, dev_in, 0, scratch, 0, self.ny, sz, b_nx)?;
            encode_transpose(
                flight, kernels, scratch, 0, scratch, spec_b_off, self.nx, sz_ny, batch,
            )?;
            self.plan_x.encode_passes(
                flight,
                scratch,
                spec_b_off,
                Some(scratch),
                inner_off,
                bx,
                true,
                1.0,
            )?;
            encode_transpose(
                flight, kernels, scratch, spec_b_off, scratch, 0, sz_ny, self.nx, batch,
            )?;
            self.plan_y.encode_passes(
                flight,
                scratch,
                0,
                Some(scratch),
                inner_off,
                by,
                true,
                1.0,
            )?;
            encode_transpose(
                flight, kernels, scratch, 0, scratch, spec_b_off, sz, self.ny, b_nx,
            )?;
            self.rfft_z.encode_inverse_scaled(
                flight,
                scratch,
                spec_b_off,
                dev_out,
                0,
                Some(scratch),
                inner_off,
                bz,
                scale,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_real_pinned(prec, pin_out, output);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Execute a single forward 3D RFFT using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if input.len() != self.real_len() {
            return Err(FftError::LengthMismatch {
                expected: self.real_len(),
                actual: input.len(),
            }
            .into());
        }
        self.forward_batch_internal(input, output, ws)
    }

    /// Execute a single allocating forward 3D RFFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward(&self, input: &[S]) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.spectrum_len()];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.forward_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Execute a single unnormalized inverse 3D IRFFT using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_with(
        &self,
        input: &[Complex<S>],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if input.len() != self.spectrum_len() {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len(),
                actual: input.len(),
            }
            .into());
        }
        self.inverse_batch_internal(input, output, Normalization::Unnormalized, ws)
    }

    /// Execute a single normalized (`1 / (nx * ny * nz)`) inverse 3D IRFFT using a [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_with(
        &self,
        input: &[Complex<S>],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if input.len() != self.spectrum_len() {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len(),
                actual: input.len(),
            }
            .into());
        }
        self.inverse_batch_internal(input, output, Normalization::Normalized, ws)
    }

    /// Execute a single allocating normalized inverse 3D IRFFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized(&self, input: &[Complex<S>]) -> Result<Vec<S>, HipFftError> {
        let mut out = vec![S::ZERO; self.real_len()];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.inverse_normalized_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Execute a contiguous batch of forward 3D RFFTs using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_batch_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.forward_batch_internal(input, output, ws)
    }

    /// Execute a contiguous batch of unnormalized inverse 3D IRFFTs using a [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_batch_with(
        &self,
        input: &[Complex<S>],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.inverse_batch_internal(input, output, Normalization::Unnormalized, ws)
    }

    /// Execute a contiguous batch of normalized inverse 3D IRFFTs using a [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_batch_with(
        &self,
        input: &[Complex<S>],
        output: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.inverse_batch_internal(input, output, Normalization::Normalized, ws)
    }
}
