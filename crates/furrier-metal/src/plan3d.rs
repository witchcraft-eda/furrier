//! Generic 3D complex-to-complex (`MetalFftPlan3D<S>`) and real-to-complex
//! (`MetalRfftPlan3D<S>`) Apple Silicon Metal GPU FFT plans for FP32 (`f32`) and
//! ~48-bit double-single (`f64`).

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::Complex;
use furrier_core::{Direction, FftError, Normalization};
use gemmstone_metal::{MetalContext, MetalError, SharedMetalBuffer};

use crate::MetalFftError;
use crate::msl::MetalFftKernels;
use crate::plan1d::{
    MetalFftPlan, PassRecorder, SUB_BUFFER_ALIGN, checked_align_up, encode_transpose, to_u32,
};
use crate::rfft::MetalRfftPlan;
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

/// Apple Silicon Metal GPU 3D complex-to-complex FFT plan over row-major `[d0, d1, d2]` volumes.
///
/// Generic over [`MetalScalar`] (`f32` native FP32 or `f64` ~48-bit double-single).
/// Runs axis-2, axis-1, and axis-0 transforms interleaved with tiled shared-memory transposes
/// inside a single `MTLCommandBuffer`.
///
/// ```rust
/// use furrier_core::Complex32;
/// use furrier_metal::{MetalContext, MetalFftPlan3D};
///
/// if MetalContext::global().is_some() {
///     let plan = MetalFftPlan3D::<f32>::new(4, 4, 8).unwrap();
///     let input = vec![Complex32::new(1.0, 0.0); 4 * 4 * 8];
///     let spec = plan.forward(&input).unwrap();
///     let back = plan.inverse_normalized(&spec).unwrap();
///     assert!((back[0].re - 1.0).abs() < 1e-5);
/// }
/// ```
pub struct MetalFftPlan3D<S: MetalScalar> {
    d0: usize,
    d1: usize,
    d2: usize,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    plan_d0: MetalFftPlan<S>,
    plan_d1: MetalFftPlan<S>,
    plan_d2: MetalFftPlan<S>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalFftPlan3D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalFftPlan3D")
            .field("scalar", &S::LABEL)
            .field("shape", &(self.d0, self.d1, self.d2))
            .finish()
    }
}

impl<S: MetalScalar> MetalFftPlan3D<S> {
    /// Construct a 3D GPU complex FFT plan for `(d0, d1, d2)` with all dimensions `>= 1`.
    pub fn new(d0: usize, d1: usize, d2: usize) -> Result<Self, MetalFftError> {
        if d0 == 0 || d1 == 0 || d2 == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let total = d0
            .checked_mul(d1)
            .and_then(|v| v.checked_mul(d2))
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let plan_d0 = MetalFftPlan::<S>::new(d0)?;
        let plan_d1 = MetalFftPlan::<S>::new(d1)?;
        let plan_d2 = MetalFftPlan::<S>::new(d2)?;

        Ok(Self {
            d0,
            d1,
            d2,
            ctx,
            kernels,
            plan_d0,
            plan_d1,
            plan_d2,
            _scalar: PhantomData,
        })
    }

    /// Volume dimensions `(d0, d1, d2)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.d0, self.d1, self.d2)
    }

    /// Total elements per volume `d0 * d1 * d2`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.d0 * self.d1 * self.d2
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    #[inline]
    fn needs_transpose(&self) -> bool {
        (self.d1 > 1 && self.d2 > 1) || (self.d0 > 1 && self.d1 * self.d2 > 1)
    }

    fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 {
            return Ok(0);
        }

        let vol = self.len();
        let total = batch.checked_mul(vol).ok_or(FftError::SizeOverflow)?;

        let trans_bytes = if self.needs_transpose() {
            let raw = total
                .checked_mul(S::COMPLEX_BYTES)
                .ok_or(FftError::SizeOverflow)?;
            checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?
        } else {
            0
        };

        let b2 = batch
            .checked_mul(self.d0 * self.d1)
            .ok_or(FftError::SizeOverflow)?;
        let b1 = batch
            .checked_mul(self.d0 * self.d2)
            .ok_or(FftError::SizeOverflow)?;
        let b0 = batch
            .checked_mul(self.d1 * self.d2)
            .ok_or(FftError::SizeOverflow)?;

        let inner = self
            .plan_d2
            .checked_scratch_bytes(b2)?
            .max(self.plan_d1.checked_scratch_bytes(b1)?)
            .max(self.plan_d0.checked_scratch_bytes(b0)?);

        trans_bytes
            .checked_add(inner)
            .ok_or(FftError::SizeOverflow.into())
    }

    /// Required scratch buffer size in bytes for [`Self::process_shared`] on `batch` volumes.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Execute a batched 3D complex FFT in place directly on Unified-Memory [`SharedMetalBuffer`]s.
    pub fn process_shared(
        &self,
        data: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let vol = self.len();
        let total = batch.checked_mul(vol).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;
        let need_data = total
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if data.logical_bytes() < need_data {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalFftPlan3D data".into(),
            }
            .into());
        }

        if vol == 1 {
            return Ok(());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_ref = if need_scratch > 0 {
            let buf = scratch.ok_or_else(|| MetalError::InvalidArgument {
                message: "MetalFftPlan3D requires a scratch SharedMetalBuffer".into(),
            })?;

            if buf.logical_bytes() < need_scratch {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalFftPlan3D scratch".into(),
                }
                .into());
            }

            Some(&*buf)
        } else {
            None
        };

        let trans_bytes = if self.needs_transpose() {
            checked_align_up(need_data, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?
        } else {
            0
        };
        let inner_buf = if need_scratch > trans_bytes {
            scratch_ref
        } else {
            None
        };

        let inverse = direction == Direction::Inverse;
        let final_scale = if inverse && normalization == Normalization::Normalized {
            S::scale_from_f64(1.0 / (vol as f64))
        } else {
            S::ONE_SCALE
        };

        let scale_d0 = if self.d0 > 1 {
            final_scale
        } else {
            S::ONE_SCALE
        };
        let scale_d1 = if self.d0 == 1 && self.d1 > 1 {
            final_scale
        } else {
            S::ONE_SCALE
        };
        let scale_d2 = if self.d0 == 1 && self.d1 == 1 {
            final_scale
        } else {
            S::ONE_SCALE
        };

        let trans_pipe = S::pipe_transpose_2d(self.kernels);
        let mut rec = PassRecorder::new();

        // 1. Axis 2 (contiguous rows of length `d2`)
        if self.d2 > 1 {
            self.plan_d2.encode_passes(
                data,
                0,
                inner_buf,
                trans_bytes,
                batch * self.d0 * self.d1,
                inverse,
                scale_d2,
                &mut rec,
            )?;
        }

        // 2. Axis 1 (length `d1` inside each `d1 x d2` plane)
        if self.d1 > 1 {
            if self.d2 > 1 {
                let scratch_buf = scratch_ref.expect("validated transpose scratch");

                encode_transpose(
                    trans_pipe,
                    data,
                    0,
                    scratch_buf,
                    0,
                    self.d1,
                    self.d2,
                    batch * self.d0,
                    &mut rec,
                )?;

                self.plan_d1.encode_passes(
                    scratch_buf,
                    0,
                    inner_buf,
                    trans_bytes,
                    batch * self.d0 * self.d2,
                    inverse,
                    scale_d1,
                    &mut rec,
                )?;

                encode_transpose(
                    trans_pipe,
                    scratch_buf,
                    0,
                    data,
                    0,
                    self.d2,
                    self.d1,
                    batch * self.d0,
                    &mut rec,
                )?;
            } else {
                self.plan_d1.encode_passes(
                    data,
                    0,
                    inner_buf,
                    trans_bytes,
                    batch * self.d0,
                    inverse,
                    scale_d1,
                    &mut rec,
                )?;
            }
        }

        // 3. Axis 0 (length `d0` across `d1 * d2` fibers per volume)
        if self.d0 > 1 {
            let plane = self.d1 * self.d2;

            if plane > 1 {
                let scratch_buf = scratch_ref.expect("validated transpose scratch");

                encode_transpose(
                    trans_pipe,
                    data,
                    0,
                    scratch_buf,
                    0,
                    self.d0,
                    plane,
                    batch,
                    &mut rec,
                )?;

                self.plan_d0.encode_passes(
                    scratch_buf,
                    0,
                    inner_buf,
                    trans_bytes,
                    batch * plane,
                    inverse,
                    scale_d0,
                    &mut rec,
                )?;

                encode_transpose(
                    trans_pipe,
                    scratch_buf,
                    0,
                    data,
                    0,
                    plane,
                    self.d0,
                    batch,
                    &mut rec,
                )?;
            } else {
                self.plan_d0.encode_passes(
                    data,
                    0,
                    inner_buf,
                    trans_bytes,
                    batch,
                    inverse,
                    scale_d0,
                    &mut rec,
                )?;
            }
        }

        // SAFETY: `data` and `scratch` are exclusively borrowed and bounds-checked above.
        unsafe { rec.execute(self.ctx)? };

        Ok(())
    }

    /// Execute a batched 3D complex FFT in place reusing pooled buffers in `workspace`.
    pub fn process_batch_with(
        &self,
        data: &mut [Complex<S>],
        direction: Direction,
        normalization: Normalization,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let vol = self.len();

        if !data.len().is_multiple_of(vol) {
            return Err(FftError::BatchLengthMismatch {
                stride: vol,
                actual: data.len(),
            }
            .into());
        }

        let batch = data.len() / vol;
        if batch == 0 {
            return Ok(());
        }

        let data_bytes = data
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let (buf, scratch) = workspace.acquire_primary_and_scratch(data_bytes, sb)?;

        S::upload_complex(data, buf);
        self.process_shared(buf, scratch, batch, direction, normalization)?;
        S::download_complex(buf, data);

        Ok(())
    }

    /// Execute a batched 3D complex FFT in place (`data.len() == batch * d0 * d1 * d2`).
    pub fn process_batch(
        &self,
        data: &mut [Complex<S>],
        direction: Direction,
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.process_batch_with(data, direction, normalization, &mut ws)
    }

    /// Execute a forward 3D complex FFT returning a newly allocated `Vec`.
    pub fn forward(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, MetalFftError> {
        if input.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: input.len(),
            }
            .into());
        }

        let mut out = input.to_vec();
        self.process_batch(&mut out, Direction::Forward, Normalization::Unnormalized)?;
        Ok(out)
    }

    /// Execute an unnormalized inverse 3D complex FFT returning a newly allocated `Vec`.
    pub fn inverse(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, MetalFftError> {
        if input.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: input.len(),
            }
            .into());
        }

        let mut out = input.to_vec();
        self.process_batch(&mut out, Direction::Inverse, Normalization::Unnormalized)?;
        Ok(out)
    }

    /// Execute a normalized (`1 / (d0 * d1 * d2)`) inverse 3D complex FFT.
    pub fn inverse_normalized(
        &self,
        input: &[Complex<S>],
    ) -> Result<Vec<Complex<S>>, MetalFftError> {
        if input.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: input.len(),
            }
            .into());
        }

        let mut out = input.to_vec();
        self.process_batch(&mut out, Direction::Inverse, Normalization::Normalized)?;
        Ok(out)
    }
}

/// Apple Silicon Metal GPU 3D real-to-complex FFT plan over row-major `[d0, d1, d2]` real volumes.
///
/// Maps `[d0, d1, d2]` real inputs to `[d0, d1, d2 / 2 + 1]` Hermitian complex spectra and back
/// inside a single `MTLCommandBuffer`.
pub struct MetalRfftPlan3D<S: MetalScalar> {
    d0: usize,
    d1: usize,
    d2: usize,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    rfft_d2: MetalRfftPlan<S>,
    plan_d1: MetalFftPlan<S>,
    plan_d0: MetalFftPlan<S>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalRfftPlan3D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalRfftPlan3D")
            .field("scalar", &S::LABEL)
            .field("shape", &(self.d0, self.d1, self.d2))
            .field("spectrum_shape", &self.spectrum_shape())
            .finish()
    }
}

impl<S: MetalScalar> MetalRfftPlan3D<S> {
    /// Construct a 3D GPU real-to-complex FFT plan for `(d0, d1, d2)` with all dimensions `>= 1`.
    pub fn new(d0: usize, d1: usize, d2: usize) -> Result<Self, MetalFftError> {
        if d0 == 0 || d1 == 0 || d2 == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let total = d0
            .checked_mul(d1)
            .and_then(|v| v.checked_mul(d2))
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let rfft_d2 = MetalRfftPlan::<S>::new(d2)?;
        let plan_d1 = MetalFftPlan::<S>::new(d1)?;
        let plan_d0 = MetalFftPlan::<S>::new(d0)?;

        Ok(Self {
            d0,
            d1,
            d2,
            ctx,
            kernels,
            rfft_d2,
            plan_d1,
            plan_d0,
            _scalar: PhantomData,
        })
    }

    /// Real volume dimensions `(d0, d1, d2)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.d0, self.d1, self.d2)
    }

    /// Half-spectrum complex dimensions `(d0, d1, d2 / 2 + 1)`.
    #[must_use]
    #[inline]
    pub fn spectrum_shape(&self) -> (usize, usize, usize) {
        (self.d0, self.d1, self.rfft_d2.spectrum_len())
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    #[inline]
    fn needs_transpose(&self) -> bool {
        let spec_d2 = self.rfft_d2.spectrum_len();
        (self.d1 > 1 && spec_d2 > 1) || (self.d0 > 1 && self.d1 * spec_d2 > 1)
    }

    fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 {
            return Ok(0);
        }

        let spec_d2 = self.rfft_d2.spectrum_len();
        let spec_vol = self.d0 * self.d1 * spec_d2;
        let total_spec = batch.checked_mul(spec_vol).ok_or(FftError::SizeOverflow)?;

        let trans_bytes = if self.needs_transpose() {
            let raw = total_spec
                .checked_mul(S::COMPLEX_BYTES)
                .ok_or(FftError::SizeOverflow)?;
            checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?
        } else {
            0
        };

        let b2 = batch
            .checked_mul(self.d0 * self.d1)
            .ok_or(FftError::SizeOverflow)?;
        let b1 = batch
            .checked_mul(self.d0 * spec_d2)
            .ok_or(FftError::SizeOverflow)?;
        let b0 = batch
            .checked_mul(self.d1 * spec_d2)
            .ok_or(FftError::SizeOverflow)?;

        let inner = self
            .rfft_d2
            .checked_scratch_bytes(b2)?
            .max(self.plan_d1.checked_scratch_bytes(b1)?)
            .max(self.plan_d0.checked_scratch_bytes(b0)?);

        trans_bytes
            .checked_add(inner)
            .ok_or(FftError::SizeOverflow.into())
    }

    /// Required scratch buffer size in bytes for [`Self::forward_shared`] and [`Self::inverse_shared`].
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Execute batched forward 3D GPU RFFT directly on Unified-Memory buffers.
    pub fn forward_shared(
        &self,
        real_work: &mut SharedMetalBuffer,
        spectrum: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let real_vol = self.d0 * self.d1 * self.d2;
        let spec_d2 = self.rfft_d2.spectrum_len();
        let spec_vol = self.d0 * self.d1 * spec_d2;
        let total_real = batch.checked_mul(real_vol).ok_or(FftError::SizeOverflow)?;
        let total_spec = batch.checked_mul(spec_vol).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_real)?;
        let _ = to_u32(total_spec)?;

        let need_real = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_spec = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if real_work.logical_bytes() < need_real {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalRfftPlan3D real input".into(),
            }
            .into());
        }

        if spectrum.logical_bytes() < need_spec {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalRfftPlan3D spectrum output".into(),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_ref = if need_scratch > 0 {
            let buf = scratch.ok_or_else(|| MetalError::InvalidArgument {
                message: "MetalRfftPlan3D requires a scratch SharedMetalBuffer".into(),
            })?;

            if buf.logical_bytes() < need_scratch {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalRfftPlan3D scratch".into(),
                }
                .into());
            }

            Some(&*buf)
        } else {
            None
        };

        let trans_bytes = if self.needs_transpose() {
            checked_align_up(need_spec, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?
        } else {
            0
        };
        let inner_buf = if need_scratch > trans_bytes {
            scratch_ref
        } else {
            None
        };

        let trans_pipe = S::pipe_transpose_2d(self.kernels);
        let mut rec = PassRecorder::new();

        // 1. Axis 2: real-to-complex FFT along contiguous rows
        self.rfft_d2.encode_forward(
            real_work,
            spectrum,
            inner_buf,
            trans_bytes,
            batch * self.d0 * self.d1,
            &mut rec,
        )?;

        // 2. Axis 1: complex FFT along `d1`
        if self.d1 > 1 {
            if spec_d2 > 1 {
                let scratch_buf = scratch_ref.expect("validated transpose scratch");

                encode_transpose(
                    trans_pipe,
                    spectrum,
                    0,
                    scratch_buf,
                    0,
                    self.d1,
                    spec_d2,
                    batch * self.d0,
                    &mut rec,
                )?;

                self.plan_d1.encode_passes(
                    scratch_buf,
                    0,
                    inner_buf,
                    trans_bytes,
                    batch * self.d0 * spec_d2,
                    false,
                    S::ONE_SCALE,
                    &mut rec,
                )?;

                encode_transpose(
                    trans_pipe,
                    scratch_buf,
                    0,
                    spectrum,
                    0,
                    spec_d2,
                    self.d1,
                    batch * self.d0,
                    &mut rec,
                )?;
            } else {
                self.plan_d1.encode_passes(
                    spectrum,
                    0,
                    inner_buf,
                    trans_bytes,
                    batch * self.d0,
                    false,
                    S::ONE_SCALE,
                    &mut rec,
                )?;
            }
        }

        // 3. Axis 0: complex FFT along `d0`
        if self.d0 > 1 {
            let spec_plane = self.d1 * spec_d2;

            if spec_plane > 1 {
                let scratch_buf = scratch_ref.expect("validated transpose scratch");

                encode_transpose(
                    trans_pipe,
                    spectrum,
                    0,
                    scratch_buf,
                    0,
                    self.d0,
                    spec_plane,
                    batch,
                    &mut rec,
                )?;

                self.plan_d0.encode_passes(
                    scratch_buf,
                    0,
                    inner_buf,
                    trans_bytes,
                    batch * spec_plane,
                    false,
                    S::ONE_SCALE,
                    &mut rec,
                )?;

                encode_transpose(
                    trans_pipe,
                    scratch_buf,
                    0,
                    spectrum,
                    0,
                    spec_plane,
                    self.d0,
                    batch,
                    &mut rec,
                )?;
            } else {
                self.plan_d0.encode_passes(
                    spectrum,
                    0,
                    inner_buf,
                    trans_bytes,
                    batch,
                    false,
                    S::ONE_SCALE,
                    &mut rec,
                )?;
            }
        }

        // SAFETY: Buffers are exclusively borrowed and bounds-checked above.
        unsafe { rec.execute(self.ctx)? };

        Ok(())
    }

    /// Execute batched inverse 3D GPU complex-to-real FFT directly on Unified-Memory buffers.
    pub fn inverse_shared(
        &self,
        spectrum_work: &mut SharedMetalBuffer,
        real_out: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let real_vol = self.d0 * self.d1 * self.d2;
        let spec_d2 = self.rfft_d2.spectrum_len();
        let spec_vol = self.d0 * self.d1 * spec_d2;
        let total_real = batch.checked_mul(real_vol).ok_or(FftError::SizeOverflow)?;
        let total_spec = batch.checked_mul(spec_vol).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_real)?;
        let _ = to_u32(total_spec)?;

        let need_spec = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_real = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if spectrum_work.logical_bytes() < need_spec {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalRfftPlan3D spectrum input".into(),
            }
            .into());
        }

        if real_out.logical_bytes() < need_real {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalRfftPlan3D real output".into(),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_ref = if need_scratch > 0 {
            let buf = scratch.ok_or_else(|| MetalError::InvalidArgument {
                message: "MetalRfftPlan3D requires a scratch SharedMetalBuffer".into(),
            })?;

            if buf.logical_bytes() < need_scratch {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalRfftPlan3D scratch".into(),
                }
                .into());
            }

            Some(&*buf)
        } else {
            None
        };

        let trans_bytes = if self.needs_transpose() {
            checked_align_up(need_spec, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?
        } else {
            0
        };
        let inner_buf = if need_scratch > trans_bytes {
            scratch_ref
        } else {
            None
        };

        let scale = match normalization {
            Normalization::Normalized => S::scale_from_f64(1.0 / (real_vol as f64)),
            Normalization::Unnormalized => S::ONE_SCALE,
        };

        let trans_pipe = S::pipe_transpose_2d(self.kernels);
        let mut rec = PassRecorder::new();

        // 1. Axis 0 inverse complex FFT
        if self.d0 > 1 {
            let spec_plane = self.d1 * spec_d2;

            if spec_plane > 1 {
                let scratch_buf = scratch_ref.expect("validated transpose scratch");

                encode_transpose(
                    trans_pipe,
                    spectrum_work,
                    0,
                    scratch_buf,
                    0,
                    self.d0,
                    spec_plane,
                    batch,
                    &mut rec,
                )?;

                self.plan_d0.encode_passes(
                    scratch_buf,
                    0,
                    inner_buf,
                    trans_bytes,
                    batch * spec_plane,
                    true,
                    S::ONE_SCALE,
                    &mut rec,
                )?;

                encode_transpose(
                    trans_pipe,
                    scratch_buf,
                    0,
                    spectrum_work,
                    0,
                    spec_plane,
                    self.d0,
                    batch,
                    &mut rec,
                )?;
            } else {
                self.plan_d0.encode_passes(
                    spectrum_work,
                    0,
                    inner_buf,
                    trans_bytes,
                    batch,
                    true,
                    S::ONE_SCALE,
                    &mut rec,
                )?;
            }
        }

        // 2. Axis 1 inverse complex FFT
        if self.d1 > 1 {
            if spec_d2 > 1 {
                let scratch_buf = scratch_ref.expect("validated transpose scratch");

                encode_transpose(
                    trans_pipe,
                    spectrum_work,
                    0,
                    scratch_buf,
                    0,
                    self.d1,
                    spec_d2,
                    batch * self.d0,
                    &mut rec,
                )?;

                self.plan_d1.encode_passes(
                    scratch_buf,
                    0,
                    inner_buf,
                    trans_bytes,
                    batch * self.d0 * spec_d2,
                    true,
                    S::ONE_SCALE,
                    &mut rec,
                )?;

                encode_transpose(
                    trans_pipe,
                    scratch_buf,
                    0,
                    spectrum_work,
                    0,
                    spec_d2,
                    self.d1,
                    batch * self.d0,
                    &mut rec,
                )?;
            } else {
                self.plan_d1.encode_passes(
                    spectrum_work,
                    0,
                    inner_buf,
                    trans_bytes,
                    batch * self.d0,
                    true,
                    S::ONE_SCALE,
                    &mut rec,
                )?;
            }
        }

        // 3. Axis 2 inverse complex-to-real FFT with fused normalization
        self.rfft_d2.encode_inverse(
            spectrum_work,
            real_out,
            inner_buf,
            trans_bytes,
            batch * self.d0 * self.d1,
            scale,
            &mut rec,
        )?;

        // SAFETY: Buffers are exclusively borrowed and bounds-checked above.
        unsafe { rec.execute(self.ctx)? };

        Ok(())
    }

    /// Batched forward 3D GPU RFFT reusing pooled Unified-Memory buffers in `workspace`.
    pub fn forward_batch_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let real_vol = self.d0 * self.d1 * self.d2;
        let spec_vol = self.d0 * self.d1 * self.rfft_d2.spectrum_len();

        if !input.len().is_multiple_of(real_vol) {
            return Err(FftError::BatchLengthMismatch {
                stride: real_vol,
                actual: input.len(),
            }
            .into());
        }

        let batch = input.len() / real_vol;
        let expected_out = batch.checked_mul(spec_vol).ok_or(FftError::SizeOverflow)?;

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

        let real_bytes = input
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes = output
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let (real_buf, spec_buf, scratch) =
            workspace.acquire_io_and_scratch(real_bytes, spec_bytes, sb)?;

        S::upload_real(input, real_buf);
        self.forward_shared(real_buf, spec_buf, scratch, batch)?;
        S::download_complex(spec_buf, output);

        Ok(())
    }

    /// Batched inverse 3D GPU complex-to-real FFT reusing pooled buffers in `workspace`.
    pub fn inverse_batch_with(
        &self,
        spectra: &[Complex<S>],
        output: &mut [S],
        normalization: Normalization,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let real_vol = self.d0 * self.d1 * self.d2;
        let spec_vol = self.d0 * self.d1 * self.rfft_d2.spectrum_len();

        if !spectra.len().is_multiple_of(spec_vol) {
            return Err(FftError::BatchLengthMismatch {
                stride: spec_vol,
                actual: spectra.len(),
            }
            .into());
        }

        let batch = spectra.len() / spec_vol;
        let expected_out = batch.checked_mul(real_vol).ok_or(FftError::SizeOverflow)?;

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

        let spec_bytes = spectra
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let real_bytes = output
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let (spec_buf, real_buf, scratch) =
            workspace.acquire_io_and_scratch(spec_bytes, real_bytes, sb)?;

        S::upload_complex(spectra, spec_buf);
        self.inverse_shared(spec_buf, real_buf, scratch, batch, normalization)?;
        S::download_real(real_buf, output);

        Ok(())
    }

    /// Batched forward 3D GPU RFFT (`input.len() == batch * d0 * d1 * d2`).
    pub fn forward_batch(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
    ) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.forward_batch_with(input, output, &mut ws)
    }

    /// Batched inverse 3D GPU complex-to-real FFT.
    pub fn inverse_batch(
        &self,
        spectra: &[Complex<S>],
        output: &mut [S],
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.inverse_batch_with(spectra, output, normalization, &mut ws)
    }

    /// Forward 3D GPU real-to-complex FFT returning a newly allocated `Vec`.
    pub fn forward(&self, input: &[S]) -> Result<Vec<Complex<S>>, MetalFftError> {
        let real_vol = self.d0 * self.d1 * self.d2;
        let spec_vol = self.d0 * self.d1 * self.rfft_d2.spectrum_len();

        if input.len() != real_vol {
            return Err(FftError::LengthMismatch {
                expected: real_vol,
                actual: input.len(),
            }
            .into());
        }

        let mut out = vec![Complex::new(S::ZERO, S::ZERO); spec_vol];
        self.forward_batch(input, &mut out)?;
        Ok(out)
    }

    /// Unnormalized inverse 3D GPU complex-to-real FFT returning a newly allocated `Vec`.
    pub fn inverse(&self, spectrum: &[Complex<S>]) -> Result<Vec<S>, MetalFftError> {
        let real_vol = self.d0 * self.d1 * self.d2;
        let spec_vol = self.d0 * self.d1 * self.rfft_d2.spectrum_len();

        if spectrum.len() != spec_vol {
            return Err(FftError::LengthMismatch {
                expected: spec_vol,
                actual: spectrum.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; real_vol];
        self.inverse_batch(spectrum, &mut out, Normalization::Unnormalized)?;
        Ok(out)
    }

    /// Normalized (`1 / (d0 * d1 * d2)`) inverse 3D GPU complex-to-real FFT.
    pub fn inverse_normalized(&self, spectrum: &[Complex<S>]) -> Result<Vec<S>, MetalFftError> {
        let real_vol = self.d0 * self.d1 * self.d2;
        let spec_vol = self.d0 * self.d1 * self.rfft_d2.spectrum_len();

        if spectrum.len() != spec_vol {
            return Err(FftError::LengthMismatch {
                expected: spec_vol,
                actual: spectrum.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; real_vol];
        self.inverse_batch(spectrum, &mut out, Normalization::Normalized)?;
        Ok(out)
    }
}
