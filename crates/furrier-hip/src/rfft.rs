//! Generic 1D & batched AMD HIP GPU real-to-complex (`RFFT`) and complex-to-real (`IRFFT`) plan.
//!
//! Even transform lengths use the zero-copy `N / 2`-complex GPU packing trick directly inside
//! one [`HipFlight`]; odd transform lengths promote to full length `N` and slice/expand on GPU.
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::Complex;
use broomstick_core::Float;
use cauldrun_hip::{HipBuffer, HipContext, HipError, HipFlight};
use furrier_core::{FftError, Normalization};

use crate::HipFftError;
use crate::kernels::{GpuPrecision, PrecisionKernels, RfftParams, launch_1d};
use crate::plan1d::{HipFftPlan, SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

enum HipRfftInner<S: HipScalar> {
    Trivial,
    Even {
        half: usize,
        half_plan: HipFftPlan<S>,
        half_twiddles: HipBuffer,
    },
    Odd {
        full_plan: HipFftPlan<S>,
    },
}

/// AMD HIP GPU 1D & batched real-to-complex (`RFFT`) and complex-to-real (`IRFFT`) plan.
///
/// Maps `batch * N` real samples to `batch * (N / 2 + 1)` Hermitian complex frequency bins
/// (and back). Generic over [`HipScalar`] (`f32` native FP32 or `f64` ~48-bit `ds_float2` /
/// auto-CDNA `FP64`).
pub struct HipRfftPlan<S: HipScalar> {
    len: usize,
    ctx: &'static HipContext,
    prec: GpuPrecision,
    kernels: &'static PrecisionKernels,
    inner: HipRfftInner<S>,
    _scalar: PhantomData<S>,
}

impl<S: HipScalar> fmt::Debug for HipRfftPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipRfftPlan")
            .field("scalar", &S::LABEL)
            .field("precision", &self.prec)
            .field("len", &self.len)
            .field("spectrum_len", &self.spectrum_len())
            .finish()
    }
}

impl<S: HipScalar> HipRfftPlan<S> {
    /// Construct a GPU real-to-complex FFT plan for length `len >= 1` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::ZeroLength`) if `len == 0`,
    /// [`HipFftError::ExceedsGpuLimit`] if `len > u32::MAX`, or [`HipFftError::Hip`].
    pub fn new(len: usize) -> Result<Self, HipFftError> {
        Self::with_precision(len, HipFftPrecision::Auto)
    }

    /// Construct a GPU real-to-complex FFT plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(len: usize, precision: HipFftPrecision) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, len, precision)
    }

    /// Construct a GPU real-to-complex FFT plan on a specific [`HipContext`] and [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        len: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if len == 0 {
            return Err(FftError::ZeroLength.into());
        }
        let _ = to_u32(len)?;
        let prec = S::resolve_precision(ctx, precision);
        let kernels = PrecisionKernels::for_precision(prec)?;

        if len == 1 {
            return Ok(Self {
                len,
                ctx,
                prec,
                kernels,
                inner: HipRfftInner::Trivial,
                _scalar: PhantomData,
            });
        }

        if len.is_multiple_of(2) {
            let half = len / 2;
            let half_plan = HipFftPlan::<S>::with_context_and_precision(ctx, half, precision)?;
            let host_tw: Vec<(f64, f64)> = (0..half)
                .map(|k| {
                    let angle_pi = (k as f64) / (half as f64);
                    let (s, c) = angle_pi.sin_cos_pi();
                    (c, -s)
                })
                .collect();
            let half_twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;
            Ok(Self {
                len,
                ctx,
                prec,
                kernels,
                inner: HipRfftInner::Even {
                    half,
                    half_plan,
                    half_twiddles,
                },
                _scalar: PhantomData,
            })
        } else {
            let full_plan = HipFftPlan::<S>::with_context_and_precision(ctx, len, precision)?;
            Ok(Self {
                len,
                ctx,
                prec,
                kernels,
                inner: HipRfftInner::Odd { full_plan },
                _scalar: PhantomData,
            })
        }
    }

    /// Real transform length `N`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of Hermitian complex frequency bins `N / 2 + 1`.
    #[must_use]
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.len / 2 + 1
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.ctx
    }

    /// Return `true` if this plan executes in ~48-bit `ds_float2` precision on the GPU.
    #[must_use]
    #[inline]
    pub fn uses_double_single(&self) -> bool {
        self.prec == GpuPrecision::DoubleSingle
    }

    /// Return `true` if this plan executes in native IEEE-754 `FP64` precision on the GPU.
    #[must_use]
    #[inline]
    pub fn uses_native_fp64(&self) -> bool {
        self.prec == GpuPrecision::Fp64
    }

    #[inline]
    pub(crate) fn gpu_precision(&self) -> GpuPrecision {
        self.prec
    }

    #[inline]
    pub(crate) fn kernels(&self) -> &'static PrecisionKernels {
        self.kernels
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, HipFftError> {
        if batch == 0 {
            return Ok(0);
        }
        let cbytes = self.prec.complex_bytes();
        match &self.inner {
            HipRfftInner::Trivial => Ok(0),
            HipRfftInner::Even {
                half, half_plan, ..
            } => {
                // We copy/pack into `scratch[0..z_span]` so `dev_in` is never mutated by forward.
                let z_raw = batch
                    .checked_mul(*half)
                    .and_then(|v| v.checked_mul(cbytes))
                    .ok_or(FftError::SizeOverflow)?;
                let z_span =
                    checked_align_up(z_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_s = half_plan.checked_scratch_bytes(batch)?;
                z_span
                    .checked_add(inner_s)
                    .ok_or(FftError::SizeOverflow.into())
            }
            HipRfftInner::Odd { full_plan } => {
                let c_raw = batch
                    .checked_mul(self.len)
                    .and_then(|v| v.checked_mul(cbytes))
                    .ok_or(FftError::SizeOverflow)?;
                let c_span =
                    checked_align_up(c_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_s = full_plan.checked_scratch_bytes(batch)?;
                c_span
                    .checked_add(inner_s)
                    .ok_or(FftError::SizeOverflow.into())
            }
        }
    }

    /// Encode forward RFFT (`dev_real` -> `dev_spec`) onto `flight` without mutating `dev_real`.
    ///
    /// # Safety
    /// Buffers must be disjoint (`dev_real`, `dev_spec`, `scratch`), in-bounds, and kept alive
    /// until `flight.synchronize()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_forward(
        &self,
        flight: &HipFlight,
        dev_real: &HipBuffer,
        real_offset: usize,
        dev_spec: &HipBuffer,
        spec_offset: usize,
        scratch: Option<&HipBuffer>,
        scratch_offset: usize,
        batch: usize,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let n_u32 = to_u32(self.len)?;
        let spec_len = self.spectrum_len();
        let spec_u32 = to_u32(spec_len)?;
        let batch_u32 = to_u32(batch)?;
        let total_real = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        let total_spec = batch.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_real)?;
        let _ = to_u32(total_spec)?;
        let cbytes = self.prec.complex_bytes();

        let params = RfftParams {
            n: n_u32,
            half_n: n_u32 / 2,
            spec_len: spec_u32,
            batch: batch_u32,
            scale_hi: 1.0,
            scale_lo: 0.0,
            scale_f64: 1.0,
        };

        match &self.inner {
            HipRfftInner::Trivial => {
                // SAFETY: Caller guarantees buffer bounds and lifetimes.
                unsafe {
                    launch_1d(
                        flight,
                        &self.kernels.real_to_complex,
                        &[(dev_real, real_offset), (dev_spec, spec_offset)],
                        &params,
                        total_real,
                    )?;
                }
                Ok(())
            }
            HipRfftInner::Even {
                half,
                half_plan,
                half_twiddles,
            } => {
                // Note: for even N, N reals have identical layout to N/2 complexes; we copy into
                // scratch[0..z_span] or run in-place when dev_real is safe to overwrite. To keep
                // `encode_forward` read-only on `dev_real` (needed by STFT/Welch/Convolver), copy
                // via `scale_copy` (scale=1.0) into `scratch[scratch_offset..]`.
                let scr = scratch.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch for even HipRfftPlan::encode_forward".into(),
                    })
                })?;
                let total_half = batch.checked_mul(*half).ok_or(FftError::SizeOverflow)?;
                let z_raw = total_half
                    .checked_mul(cbytes)
                    .ok_or(FftError::SizeOverflow)?;
                let z_span =
                    checked_align_up(z_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_off = scratch_offset
                    .checked_add(z_span)
                    .ok_or(FftError::SizeOverflow)?;

                let copy_params = crate::kernels::ScaleCopyParams {
                    count: to_u32(total_half)?,
                    _pad0: 0,
                    scale_hi: 1.0,
                    scale_lo: 0.0,
                    scale_f64: 1.0,
                };
                // SAFETY: `N` real elements match `N/2` complex elements identically for all 3 precisions.
                unsafe {
                    launch_1d(
                        flight,
                        &self.kernels.scale_copy,
                        &[(dev_real, real_offset), (scr, scratch_offset)],
                        &copy_params,
                        total_half,
                    )?;
                    half_plan.encode_passes(
                        flight,
                        scr,
                        scratch_offset,
                        Some(scr),
                        inner_off,
                        batch,
                        false,
                        1.0,
                    )?;
                    launch_1d(
                        flight,
                        &self.kernels.rfft_unpack_even,
                        &[
                            (scr, scratch_offset),
                            (dev_spec, spec_offset),
                            (half_twiddles, 0),
                        ],
                        &params,
                        total_spec,
                    )?;
                }
                Ok(())
            }
            HipRfftInner::Odd { full_plan } => {
                let scr = scratch.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch for odd HipRfftPlan::encode_forward".into(),
                    })
                })?;
                let c_raw = total_real
                    .checked_mul(cbytes)
                    .ok_or(FftError::SizeOverflow)?;
                let c_span =
                    checked_align_up(c_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_off = scratch_offset
                    .checked_add(c_span)
                    .ok_or(FftError::SizeOverflow)?;

                // SAFETY: Disjoint scratch and I/O regions with verified lengths.
                unsafe {
                    launch_1d(
                        flight,
                        &self.kernels.real_to_complex,
                        &[(dev_real, real_offset), (scr, scratch_offset)],
                        &params,
                        total_real,
                    )?;
                    full_plan.encode_passes(
                        flight,
                        scr,
                        scratch_offset,
                        Some(scr),
                        inner_off,
                        batch,
                        false,
                        1.0,
                    )?;
                    launch_1d(
                        flight,
                        &self.kernels.slice_spectrum,
                        &[(scr, scratch_offset), (dev_spec, spec_offset)],
                        &params,
                        total_spec,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Encode inverse IRFFT (`dev_spec` -> `dev_real`) onto `flight` with explicit `scale`.
    ///
    /// For unnormalized IRFFT pass `scale = 1.0`; for normalized pass `scale = 1.0 / N` (or
    /// `1.0 / (rows * cols)` when invoked as the final stage of 2D/3D IRFFT).
    ///
    /// # Safety
    /// Buffers must be disjoint, in-bounds, and kept alive until `flight.synchronize()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_inverse_scaled(
        &self,
        flight: &HipFlight,
        dev_spec: &HipBuffer,
        spec_offset: usize,
        dev_real: &HipBuffer,
        real_offset: usize,
        scratch: Option<&HipBuffer>,
        scratch_offset: usize,
        batch: usize,
        scale: f64,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let n_u32 = to_u32(self.len)?;
        let spec_len = self.spectrum_len();
        let spec_u32 = to_u32(spec_len)?;
        let batch_u32 = to_u32(batch)?;
        let total_real = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_real)?;
        let (scale_hi, scale_lo, scale_f64) = S::scale_components(scale);
        let cbytes = self.prec.complex_bytes();

        let params = RfftParams {
            n: n_u32,
            half_n: n_u32 / 2,
            spec_len: spec_u32,
            batch: batch_u32,
            scale_hi,
            scale_lo,
            scale_f64,
        };

        match &self.inner {
            HipRfftInner::Trivial => {
                // SAFETY: Caller guarantees buffer bounds and lifetimes.
                unsafe {
                    launch_1d(
                        flight,
                        &self.kernels.complex_to_real,
                        &[(dev_spec, spec_offset), (dev_real, real_offset)],
                        &params,
                        total_real,
                    )?;
                }
                Ok(())
            }
            HipRfftInner::Even {
                half,
                half_plan,
                half_twiddles,
            } => {
                // Pack directly into `dev_real` (reinterpreted as `batch * half` complexes), then
                // run `half_plan` inverse in-place with `scale` directly on `dev_real`!
                let total_half = batch.checked_mul(*half).ok_or(FftError::SizeOverflow)?;
                // Note: `half_plan` uses scratch starting at `scratch_offset` directly (we didn't
                // consume `z_span` because `dev_real` holds `z` in-place!).
                // SAFETY: `batch * half` complexes have exact byte size `batch * len` reals.
                unsafe {
                    launch_1d(
                        flight,
                        &self.kernels.irfft_pack_even,
                        &[
                            (dev_spec, spec_offset),
                            (dev_real, real_offset),
                            (half_twiddles, 0),
                        ],
                        &params,
                        total_half,
                    )?;
                    half_plan.encode_passes(
                        flight,
                        dev_real,
                        real_offset,
                        scratch,
                        scratch_offset,
                        batch,
                        true,
                        scale,
                    )?;
                }
                Ok(())
            }
            HipRfftInner::Odd { full_plan } => {
                let scr = scratch.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch for odd HipRfftPlan::encode_inverse".into(),
                    })
                })?;
                let c_raw = total_real
                    .checked_mul(cbytes)
                    .ok_or(FftError::SizeOverflow)?;
                let c_span =
                    checked_align_up(c_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_off = scratch_offset
                    .checked_add(c_span)
                    .ok_or(FftError::SizeOverflow)?;

                // SAFETY: Disjoint scratch and I/O regions with verified lengths.
                unsafe {
                    launch_1d(
                        flight,
                        &self.kernels.expand_hermitian,
                        &[(dev_spec, spec_offset), (scr, scratch_offset)],
                        &params,
                        total_real,
                    )?;
                    full_plan.encode_passes(
                        flight,
                        scr,
                        scratch_offset,
                        Some(scr),
                        inner_off,
                        batch,
                        true,
                        1.0,
                    )?;
                    launch_1d(
                        flight,
                        &self.kernels.complex_to_real,
                        &[(scr, scratch_offset), (dev_real, real_offset)],
                        &params,
                        total_real,
                    )?;
                }
                Ok(())
            }
        }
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
        if !input.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: input.len(),
            }
            .into());
        }
        let batch = input.len() / self.len;
        let expected_out = batch
            .checked_mul(self.spectrum_len())
            .ok_or(FftError::SizeOverflow)?;
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let in_bytes = input
            .len()
            .checked_mul(self.prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(self.prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(batch)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scratch_bytes)?;
        S::pack_real_pinned(self.prec, input, pin_in);

        flight.record_start()?;
        // SAFETY: All pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            self.encode_forward(flight, dev_in, 0, dev_out, 0, scratch.as_deref(), 0, batch)?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(self.prec, pin_out, output);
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
        let spec_len = self.spectrum_len();
        if !input.len().is_multiple_of(spec_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: spec_len,
                actual: input.len(),
            }
            .into());
        }
        let batch = input.len() / spec_len;
        let expected_out = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let in_bytes = input
            .len()
            .checked_mul(self.prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(self.prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(batch)?;
        let scale = match norm {
            Normalization::Unnormalized => 1.0,
            Normalization::Normalized => 1.0 / (self.len as f64),
        };

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scratch_bytes)?;
        S::pack_complex_pinned(self.prec, input, pin_in);

        flight.record_start()?;
        // SAFETY: All pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            self.encode_inverse_scaled(
                flight,
                dev_in,
                0,
                dev_out,
                0,
                scratch.as_deref(),
                0,
                batch,
                scale,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_real_pinned(self.prec, pin_out, output);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Execute a single forward RFFT into `output` using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on mismatched lengths or [`HipFftError::Hip`].
    pub fn forward_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            }
            .into());
        }
        self.forward_batch_internal(input, output, ws)
    }

    /// Execute a single allocating forward RFFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward(&self, input: &[S]) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.spectrum_len()];
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.forward_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Execute a single unnormalized inverse IRFFT into `output` using a reusable [`HipWorkspace`].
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

    /// Execute a single normalized (`1 / N`) inverse IRFFT into `output` using a [`HipWorkspace`].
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

    /// Execute a single allocating unnormalized inverse IRFFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse(&self, input: &[Complex<S>]) -> Result<Vec<S>, HipFftError> {
        let mut out = vec![S::ZERO; self.len];
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Execute a single allocating normalized (`1 / N`) inverse IRFFT.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized(&self, input: &[Complex<S>]) -> Result<Vec<S>, HipFftError> {
        let mut out = vec![S::ZERO; self.len];
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_normalized_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Execute a contiguous batch of forward RFFTs using a reusable [`HipWorkspace`].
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

    /// Execute a contiguous batch of unnormalized inverse IRFFTs using a reusable [`HipWorkspace`].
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

    /// Execute a contiguous batch of normalized (`1 / N`) inverse IRFFTs using a [`HipWorkspace`].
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
