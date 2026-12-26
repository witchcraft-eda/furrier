//! 2D & batched AMD HIP GPU complex FFT ([`HipFftPlan2D`]) and real-to-complex FFT
//! ([`HipRfftPlan2D`]), executing row FFT -> bank-conflict-free 16x16 LDS transpose ->
//! column FFT -> transpose inside one [`cauldrun_hip::HipFlight`].
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;

use broomstick_complex::Complex;
use cauldrun_hip::{HipBuffer, HipContext, HipError, HipFlight};
use furrier_core::{Direction, FftError, Normalization};

use crate::HipFftError;
use crate::plan1d::{HipFftPlan, SUB_BUFFER_ALIGN, checked_align_up, encode_transpose, to_u32};
use crate::rfft::HipRfftPlan;
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

/// AMD HIP GPU 2D complex FFT plan (`rows x cols` row-major, single or batched).
pub struct HipFftPlan2D<S: HipScalar> {
    rows: usize,
    cols: usize,
    row_plan: HipFftPlan<S>,
    col_plan: HipFftPlan<S>,
}

impl<S: HipScalar> fmt::Debug for HipFftPlan2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipFftPlan2D")
            .field("scalar", &S::LABEL)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .finish()
    }
}

impl<S: HipScalar> HipFftPlan2D<S> {
    /// Construct a 2D complex GPU FFT plan for `(rows, cols)` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::ZeroLength` or `SizeOverflow`),
    /// [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn new(rows: usize, cols: usize) -> Result<Self, HipFftError> {
        Self::with_precision(rows, cols, HipFftPrecision::Auto)
    }

    /// Construct a 2D complex GPU FFT plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(
        rows: usize,
        cols: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, rows, cols, precision)
    }

    /// Construct a 2D complex GPU FFT plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        rows: usize,
        cols: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength.into());
        }
        let total = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let row_plan = HipFftPlan::<S>::with_context_and_precision(ctx, cols, precision)?;
        let col_plan = HipFftPlan::<S>::with_context_and_precision(ctx, rows, precision)?;
        Ok(Self {
            rows,
            cols,
            row_plan,
            col_plan,
        })
    }

    /// Matrix dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Total elements per 2D plane (`rows * cols`).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows == 0 || self.cols == 0
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.row_plan.context()
    }

    #[inline]
    pub(crate) fn gpu_precision(&self) -> crate::kernels::GpuPrecision {
        self.row_plan.gpu_precision()
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, HipFftError> {
        if batch == 0 {
            return Ok(0);
        }
        let cbytes = self.row_plan.gpu_precision().complex_bytes();
        let trans_raw = batch
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(cbytes))
            .ok_or(FftError::SizeOverflow)?;
        let trans_span =
            checked_align_up(trans_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let b_rows = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
        let b_cols = batch.checked_mul(self.cols).ok_or(FftError::SizeOverflow)?;
        let inner = self
            .row_plan
            .checked_scratch_bytes(b_rows)?
            .max(self.col_plan.checked_scratch_bytes(b_cols)?);
        trans_span
            .checked_add(inner)
            .ok_or(FftError::SizeOverflow.into())
    }

    /// Enqueue batched 2D complex FFT passes in-place on `data_buf` onto `flight`.
    ///
    /// # Safety
    /// Buffers must be disjoint, sufficiently sized, and kept alive until `flight.synchronize()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_passes(
        &self,
        flight: &HipFlight,
        data_buf: &HipBuffer,
        data_offset: usize,
        scratch: &HipBuffer,
        scratch_offset: usize,
        batch: usize,
        inverse: bool,
        scale: f64,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let prec = self.row_plan.gpu_precision();
        let kernels = self.row_plan.kernels();
        let trans_raw = batch
            .checked_mul(self.len())
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let trans_span =
            checked_align_up(trans_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_off = scratch_offset
            .checked_add(trans_span)
            .ok_or(FftError::SizeOverflow)?;

        let b_rows = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
        let b_cols = batch.checked_mul(self.cols).ok_or(FftError::SizeOverflow)?;

        // SAFETY: `scratch[scratch_offset..inner_off]` and `scratch[inner_off..]` are disjoint
        // from each other and from `data_buf`.
        unsafe {
            self.row_plan.encode_passes(
                flight,
                data_buf,
                data_offset,
                Some(scratch),
                inner_off,
                b_rows,
                inverse,
                1.0,
            )?;
            encode_transpose(
                flight,
                kernels,
                data_buf,
                data_offset,
                scratch,
                scratch_offset,
                self.rows,
                self.cols,
                batch,
            )?;
            self.col_plan.encode_passes(
                flight,
                scratch,
                scratch_offset,
                Some(scratch),
                inner_off,
                b_cols,
                inverse,
                scale,
            )?;
            encode_transpose(
                flight,
                kernels,
                scratch,
                scratch_offset,
                data_buf,
                data_offset,
                self.cols,
                self.rows,
                batch,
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
        let plane = self.len();
        if !data.len().is_multiple_of(plane) {
            return Err(FftError::BatchLengthMismatch {
                stride: plane,
                actual: data.len(),
            }
            .into());
        }
        let batch = data.len() / plane;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = match (dir, norm) {
            (Direction::Inverse, Normalization::Normalized) => 1.0 / (plane as f64),
            _ => 1.0,
        };
        let prec = self.row_plan.gpu_precision();
        let data_bytes = data
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(batch)?;

        let (flight, pin, dev, scratch) = ws.acquire_inplace(data_bytes, scratch_bytes)?;
        let scratch = scratch.expect("2D FFT always requests transpose scratch");
        S::pack_complex_pinned(prec, data, pin);

        flight.record_start()?;
        // SAFETY: Pooled buffers remain alive until `flight.synchronize()`.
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

    /// Execute a single in-place forward 2D FFT using a reusable [`HipWorkspace`].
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

    /// Execute a single in-place unnormalized inverse 2D FFT using a reusable [`HipWorkspace`].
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

    /// Execute a single in-place normalized (`1 / (rows * cols)`) inverse 2D FFT.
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

    /// Execute a single in-place forward 2D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.forward_with(buf, &mut ws)
    }

    /// Execute a single in-place unnormalized inverse 2D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.inverse_with(buf, &mut ws)
    }

    /// Execute a single in-place normalized (`1 / (rows * cols)`) inverse 2D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.inverse_normalized_with(buf, &mut ws)
    }

    /// Execute a contiguous batch of forward 2D FFTs in-place using a [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_batch_with(
        &self,
        batch_data: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.execute_batch_internal(
            batch_data,
            Direction::Forward,
            Normalization::Unnormalized,
            ws,
        )
    }

    /// Execute a contiguous batch of normalized inverse 2D FFTs in-place using a [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_batch_with(
        &self,
        batch_data: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.execute_batch_internal(
            batch_data,
            Direction::Inverse,
            Normalization::Normalized,
            ws,
        )
    }
}

/// AMD HIP GPU 2D real-to-complex (`RFFT2D`) and complex-to-real (`IRFFT2D`) plan.
///
/// Maps `rows x cols` real matrices to `rows x (cols / 2 + 1)` Hermitian complex spectra
/// (and back), supporting both single-plane and batched execution.
pub struct HipRfftPlan2D<S: HipScalar> {
    rows: usize,
    cols: usize,
    row_rfft: HipRfftPlan<S>,
    col_fft: HipFftPlan<S>,
}

impl<S: HipScalar> fmt::Debug for HipRfftPlan2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipRfftPlan2D")
            .field("scalar", &S::LABEL)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("spectrum_shape", &self.spectrum_shape())
            .finish()
    }
}

impl<S: HipScalar> HipRfftPlan2D<S> {
    /// Construct a 2D real-to-complex GPU FFT plan for `(rows, cols)` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn new(rows: usize, cols: usize) -> Result<Self, HipFftError> {
        Self::with_precision(rows, cols, HipFftPrecision::Auto)
    }

    /// Construct a 2D real-to-complex GPU FFT plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(
        rows: usize,
        cols: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, rows, cols, precision)
    }

    /// Construct a 2D real-to-complex GPU FFT plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        rows: usize,
        cols: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if rows == 0 || cols == 0 {
            return Err(FftError::ZeroLength.into());
        }
        let total = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let row_rfft = HipRfftPlan::<S>::with_context_and_precision(ctx, cols, precision)?;
        let col_fft = HipFftPlan::<S>::with_context_and_precision(ctx, rows, precision)?;
        Ok(Self {
            rows,
            cols,
            row_rfft,
            col_fft,
        })
    }

    /// Real matrix dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Complex half-spectrum dimensions `(rows, cols / 2 + 1)`.
    #[must_use]
    #[inline]
    pub fn spectrum_shape(&self) -> (usize, usize) {
        (self.rows, self.row_rfft.spectrum_len())
    }

    /// Number of real elements per plane (`rows * cols`).
    #[must_use]
    #[inline]
    pub fn real_len(&self) -> usize {
        self.rows * self.cols
    }

    /// Number of complex elements per half-spectrum plane (`rows * (cols / 2 + 1)`).
    #[must_use]
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.rows * self.row_rfft.spectrum_len()
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.row_rfft.context()
    }

    fn checked_scratch_bytes(&self, batch: usize, inverse: bool) -> Result<usize, HipFftError> {
        if batch == 0 {
            return Ok(0);
        }
        let cbytes = self.row_rfft.gpu_precision().complex_bytes();
        let spec_raw = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(cbytes))
            .ok_or(FftError::SizeOverflow)?;
        let spec_span =
            checked_align_up(spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let b_rows = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
        let b_sc = batch
            .checked_mul(self.row_rfft.spectrum_len())
            .ok_or(FftError::SizeOverflow)?;
        let inner = self
            .row_rfft
            .checked_scratch_bytes(b_rows)?
            .max(self.col_fft.checked_scratch_bytes(b_sc)?);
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
        let r_plane = self.real_len();
        let s_plane = self.spectrum_len();
        if !input.len().is_multiple_of(r_plane) {
            return Err(FftError::BatchLengthMismatch {
                stride: r_plane,
                actual: input.len(),
            }
            .into());
        }
        let batch = input.len() / r_plane;
        let expected_out = batch.checked_mul(s_plane).ok_or(FftError::SizeOverflow)?;
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let prec = self.row_rfft.gpu_precision();
        let kernels = self.row_rfft.kernels();
        let sc = self.row_rfft.spectrum_len();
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
        let scratch = scratch.expect("2D RFFT requires transpose scratch");
        S::pack_real_pinned(prec, input, pin_in);

        let b_rows = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
        let b_sc = batch.checked_mul(sc).ok_or(FftError::SizeOverflow)?;

        flight.record_start()?;
        // SAFETY: All pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            self.row_rfft.encode_forward(
                flight,
                dev_in,
                0,
                dev_out,
                0,
                Some(scratch),
                spec_span,
                b_rows,
            )?;
            encode_transpose(
                flight, kernels, dev_out, 0, scratch, 0, self.rows, sc, batch,
            )?;
            self.col_fft.encode_passes(
                flight,
                scratch,
                0,
                Some(scratch),
                spec_span,
                b_sc,
                false,
                1.0,
            )?;
            encode_transpose(
                flight, kernels, scratch, 0, dev_out, 0, sc, self.rows, batch,
            )?;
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
        let s_plane = self.spectrum_len();
        let r_plane = self.real_len();
        if !input.len().is_multiple_of(s_plane) {
            return Err(FftError::BatchLengthMismatch {
                stride: s_plane,
                actual: input.len(),
            }
            .into());
        }
        let batch = input.len() / s_plane;
        let expected_out = batch.checked_mul(r_plane).ok_or(FftError::SizeOverflow)?;
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let prec = self.row_rfft.gpu_precision();
        let kernels = self.row_rfft.kernels();
        let sc = self.row_rfft.spectrum_len();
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
            Normalization::Normalized => 1.0 / (r_plane as f64),
        };

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scratch_bytes)?;
        let scratch = scratch.expect("2D IRFFT requires transpose scratch");
        S::pack_complex_pinned(prec, input, pin_in);

        let b_rows = batch.checked_mul(self.rows).ok_or(FftError::SizeOverflow)?;
        let b_sc = batch.checked_mul(sc).ok_or(FftError::SizeOverflow)?;

        flight.record_start()?;
        // SAFETY: Disjoint scratch sub-ranges `[0..spec_span]`, `[spec_b_off..inner_off]`, and
        // `[inner_off..]`; all buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            encode_transpose(flight, kernels, dev_in, 0, scratch, 0, self.rows, sc, batch)?;
            self.col_fft.encode_passes(
                flight,
                scratch,
                0,
                Some(scratch),
                inner_off,
                b_sc,
                true,
                1.0,
            )?;
            encode_transpose(
                flight, kernels, scratch, 0, scratch, spec_b_off, sc, self.rows, batch,
            )?;
            self.row_rfft.encode_inverse_scaled(
                flight,
                scratch,
                spec_b_off,
                dev_out,
                0,
                Some(scratch),
                inner_off,
                b_rows,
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

    /// Execute a single forward 2D RFFT using a reusable [`HipWorkspace`].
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

    /// Execute a single allocating forward 2D RFFT.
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

    /// Execute a single unnormalized inverse 2D IRFFT using a reusable [`HipWorkspace`].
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

    /// Execute a single normalized (`1 / (rows * cols)`) inverse 2D IRFFT using a [`HipWorkspace`].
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

    /// Execute a single allocating unnormalized inverse 2D IRFFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse(&self, input: &[Complex<S>]) -> Result<Vec<S>, HipFftError> {
        let mut out = vec![S::ZERO; self.real_len()];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.inverse_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Execute a single allocating normalized (`1 / (rows * cols)`) inverse 2D IRFFT.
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

    /// Execute a contiguous batch of forward 2D RFFTs using a reusable [`HipWorkspace`].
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

    /// Execute a contiguous batch of unnormalized inverse 2D IRFFTs using a [`HipWorkspace`].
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

    /// Execute a contiguous batch of normalized inverse 2D IRFFTs using a [`HipWorkspace`].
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
