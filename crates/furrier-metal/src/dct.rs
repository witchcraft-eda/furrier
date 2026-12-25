//! Apple Silicon Metal GPU Discrete Cosine (`MetalDctPlan<S>`) and Discrete Sine
//! (`MetalDstPlan<S>`) plans (Types II & III, unnormalized and orthonormal) for FP32 (`f32`)
//! and ~48-bit double-single (`f64`).

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use broomstick_core::Float;
use furrier_core::{DctNorm, DctType, DstType, FftError};
use gemmstone_metal::{MetalBufferBinding, MetalContext, MetalError, SharedMetalBuffer};

use crate::MetalFftError;
use crate::msl::{DctParams, MetalFftKernels};
use crate::plan1d::{ParamBox, PassRecorder, SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use crate::rfft::MetalRfftPlan;
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuTrigKind {
    Type2,
    Type3,
}

struct MetalTrigCore<S: MetalScalar> {
    len: usize,
    kind: GpuTrigKind,
    is_dst: bool,
    norm: DctNorm,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    rfft: MetalRfftPlan<S>,
    twiddles: SharedMetalBuffer,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> MetalTrigCore<S> {
    fn new(
        len: usize,
        kind: GpuTrigKind,
        is_dst: bool,
        norm: DctNorm,
    ) -> Result<Self, MetalFftError> {
        if len == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let _ = to_u32(len)?;
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let rfft = MetalRfftPlan::<S>::new(len)?;
        let spec_len = rfft.spectrum_len();

        let sign = match kind {
            GpuTrigKind::Type2 => -1.0_f64,
            GpuTrigKind::Type3 => 1.0_f64,
        };

        let host_tw: Vec<(f64, f64)> = (0..spec_len)
            .map(|k| {
                let angle_pi = sign * (k as f64) / (2.0 * (len as f64));
                let (s, c) = angle_pi.sin_cos_pi();
                (c, s)
            })
            .collect();
        let twiddles = S::alloc_complex_table(ctx, &host_tw)?;

        Ok(Self {
            len,
            kind,
            is_dst,
            norm,
            ctx,
            kernels,
            rfft,
            twiddles,
            _scalar: PhantomData,
        })
    }

    fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 {
            return Ok(0);
        }

        let spec_raw = batch
            .checked_mul(self.rfft.spectrum_len())
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes =
            checked_align_up(spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner = self.rfft.checked_scratch_bytes(batch)?;

        spec_bytes
            .checked_add(inner)
            .ok_or(FftError::SizeOverflow.into())
    }

    fn build_params(&self, batch: usize) -> Result<DctParams, MetalFftError> {
        let n_u32 = to_u32(self.len)?;
        let spec_u32 = to_u32(self.rfft.spectrum_len())?;
        let batch_u32 = to_u32(batch)?;
        let ortho = self.norm == DctNorm::Ortho;

        let mut flags = 0u32;
        if self.is_dst {
            flags |= 1;
        }
        if ortho {
            flags |= 2;
        }

        let nf = self.len as f64;
        let (s0, sc) = match self.kind {
            GpuTrigKind::Type2 => {
                if ortho {
                    (
                        S::scale_from_f64(1.0 / (4.0 * nf).sqrt()),
                        S::scale_from_f64(1.0 / (2.0 * nf).sqrt()),
                    )
                } else {
                    (S::ONE_SCALE, S::ONE_SCALE)
                }
            }
            GpuTrigKind::Type3 => {
                if self.len == 1 {
                    (S::ONE_SCALE, S::ONE_SCALE)
                } else if ortho {
                    (
                        S::scale_from_f64(std::f64::consts::SQRT_2),
                        S::scale_from_f64(1.0 / (2.0 * nf).sqrt()),
                    )
                } else {
                    (S::ONE_SCALE, S::ONE_SCALE)
                }
            }
        };

        Ok(DctParams {
            n: n_u32,
            spec_len: spec_u32,
            batch: batch_u32,
            flags,
            scale0_hi: s0[0],
            scale0_lo: s0[1],
            scale_hi: sc[0],
            scale_lo: sc[1],
        })
    }

    fn checked_shared_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 {
            return Ok(0);
        }

        let real_raw = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(S::REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let real_bytes =
            checked_align_up(real_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let spec_plus_inner = self.checked_scratch_bytes(batch)?;

        real_bytes
            .checked_add(spec_plus_inner)
            .ok_or(FftError::SizeOverflow.into())
    }

    fn process_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let total_real = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        let total_spec = batch
            .checked_mul(self.rfft.spectrum_len())
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_real)?;
        let _ = to_u32(total_spec)?;

        let real_bytes_raw = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let real_bytes =
            checked_align_up(real_bytes_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let spec_raw = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes =
            checked_align_up(spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_shared_scratch_bytes(batch)?;

        if input.logical_bytes() < real_bytes_raw || output.logical_bytes() < real_bytes_raw {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalDctPlan/MetalDstPlan IO".into(),
            }
            .into());
        }

        if scratch.logical_bytes() < need_scratch {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalDctPlan/MetalDstPlan scratch".into(),
            }
            .into());
        }

        // Layout inside `scratch`:
        // `[0..real_bytes)` = `work_buf` (reordered reals),
        // `[real_bytes..real_bytes+spec_bytes)` = `spec_buf`,
        // `[real_bytes+spec_bytes..)` = `rfft` inner scratch.
        let spec_off = real_bytes;
        let inner_off = real_bytes
            .checked_add(spec_bytes)
            .ok_or(FftError::SizeOverflow)?;
        let inner_buf = (need_scratch > inner_off).then_some(&*scratch);
        let params = self.build_params(batch)?;
        let mut rec = PassRecorder::new();

        match self.kind {
            GpuTrigKind::Type2 => {
                rec.push_1d(
                    S::pipe_dct2_reorder(self.kernels),
                    &[
                        MetalBufferBinding::new(0, input),
                        MetalBufferBinding::with_offset(1, scratch, 0),
                    ],
                    2,
                    ParamBox::Dct(params),
                    total_real,
                );

                self.rfft.encode_forward_at(
                    scratch, 0, scratch, spec_off, inner_buf, inner_off, batch, &mut rec,
                )?;

                rec.push_1d(
                    S::pipe_dct2_post(self.kernels),
                    &[
                        MetalBufferBinding::with_offset(0, scratch, spec_off),
                        MetalBufferBinding::new(1, output),
                        MetalBufferBinding::new(2, &self.twiddles),
                    ],
                    3,
                    ParamBox::Dct(params),
                    total_spec,
                );
            }

            GpuTrigKind::Type3 => {
                rec.push_1d(
                    S::pipe_dct3_pre(self.kernels),
                    &[
                        MetalBufferBinding::new(0, input),
                        MetalBufferBinding::with_offset(1, scratch, spec_off),
                        MetalBufferBinding::new(2, &self.twiddles),
                    ],
                    3,
                    ParamBox::Dct(params),
                    total_spec,
                );

                self.rfft.encode_inverse_at(
                    scratch,
                    spec_off,
                    scratch,
                    0,
                    inner_buf,
                    inner_off,
                    batch,
                    S::ONE_SCALE,
                    &mut rec,
                )?;

                rec.push_1d(
                    S::pipe_dct3_unreorder(self.kernels),
                    &[
                        MetalBufferBinding::with_offset(0, scratch, 0),
                        MetalBufferBinding::new(1, output),
                    ],
                    2,
                    ParamBox::Dct(params),
                    total_real,
                );
            }
        }

        // SAFETY: All buffers are verified large enough and exclusively borrowed for `output`/`scratch`.
        unsafe { rec.execute(self.ctx)? };
        Ok(())
    }

    fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let n = self.len;

        if !input.len().is_multiple_of(n) {
            return Err(FftError::BatchLengthMismatch {
                stride: n,
                actual: input.len(),
            }
            .into());
        }

        if output.len() != input.len() {
            return Err(FftError::LengthMismatch {
                expected: input.len(),
                actual: output.len(),
            }
            .into());
        }

        let batch = input.len() / n;
        if batch == 0 {
            return Ok(());
        }

        let total_real = input.len();
        let total_spec = batch
            .checked_mul(self.rfft.spectrum_len())
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_real)?;
        let _ = to_u32(total_spec)?;

        let real_bytes = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_raw = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes =
            checked_align_up(spec_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;

        let (work_buf, io_buf, scratch_opt) =
            workspace.acquire_io_and_scratch(real_bytes, real_bytes, sb)?;
        let scratch = scratch_opt.expect("checked_scratch_bytes > 0 for batch > 0");
        let inner_buf = (sb > spec_bytes).then_some(&*scratch);
        let params = self.build_params(batch)?;

        S::upload_real(input, io_buf);

        let mut rec = PassRecorder::new();

        match self.kind {
            GpuTrigKind::Type2 => {
                rec.push_1d(
                    S::pipe_dct2_reorder(self.kernels),
                    &[
                        MetalBufferBinding::new(0, io_buf),
                        MetalBufferBinding::new(1, work_buf),
                    ],
                    2,
                    ParamBox::Dct(params),
                    total_real,
                );

                self.rfft
                    .encode_forward(work_buf, scratch, inner_buf, spec_bytes, batch, &mut rec)?;

                rec.push_1d(
                    S::pipe_dct2_post(self.kernels),
                    &[
                        MetalBufferBinding::new(0, scratch),
                        MetalBufferBinding::new(1, io_buf),
                        MetalBufferBinding::new(2, &self.twiddles),
                    ],
                    3,
                    ParamBox::Dct(params),
                    total_spec,
                );
            }

            GpuTrigKind::Type3 => {
                rec.push_1d(
                    S::pipe_dct3_pre(self.kernels),
                    &[
                        MetalBufferBinding::new(0, io_buf),
                        MetalBufferBinding::new(1, scratch),
                        MetalBufferBinding::new(2, &self.twiddles),
                    ],
                    3,
                    ParamBox::Dct(params),
                    total_spec,
                );

                self.rfft.encode_inverse(
                    scratch,
                    work_buf,
                    inner_buf,
                    spec_bytes,
                    batch,
                    S::ONE_SCALE,
                    &mut rec,
                )?;

                rec.push_1d(
                    S::pipe_dct3_unreorder(self.kernels),
                    &[
                        MetalBufferBinding::new(0, work_buf),
                        MetalBufferBinding::new(1, io_buf),
                    ],
                    2,
                    ParamBox::Dct(params),
                    total_real,
                );
            }
        }

        // SAFETY: All buffers are exclusively owned by `workspace` and bounds-checked above.
        unsafe { rec.execute(self.ctx)? };

        S::download_real(io_buf, output);
        Ok(())
    }
}

/// Apple Silicon Metal GPU 1D & batched Discrete Cosine Transform plan (DCT-II and DCT-III).
///
/// Generic over [`MetalScalar`] (`f32` native FP32 or `f64` ~48-bit double-single).
/// Uses Makhoul's real-FFT reduction entirely on GPU inside a single `MTLCommandBuffer`,
/// matching [`furrier_core::DctPlan`] conventions for both [`DctNorm::Unnormalized`] and
/// [`DctNorm::Ortho`].
///
/// ```rust
/// use furrier_core::{DctNorm, DctType};
/// use furrier_metal::{MetalContext, MetalDctPlan};
///
/// if MetalContext::global().is_some() {
///     let dct = MetalDctPlan::<f64>::new(16, DctType::Type2, DctNorm::Ortho).unwrap();
///     let idct = MetalDctPlan::<f64>::new(16, DctType::Type3, DctNorm::Ortho).unwrap();
///     let x: Vec<f64> = (0..16).map(|i| (i as f64) * 0.25).collect();
///     let y = dct.process(&x).unwrap();
///     let rt = idct.process(&y).unwrap();
///     assert!((rt[3] - x[3]).abs() < 1e-10);
/// }
/// ```
pub struct MetalDctPlan<S: MetalScalar> {
    dct_type: DctType,
    core: MetalTrigCore<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalDctPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalDctPlan")
            .field("scalar", &S::LABEL)
            .field("len", &self.core.len)
            .field("dct_type", &self.dct_type)
            .field("norm", &self.core.norm)
            .finish()
    }
}

impl<S: MetalScalar> MetalDctPlan<S> {
    /// Construct a GPU DCT plan of length `len >= 1` for [`DctType::Type2`] or [`DctType::Type3`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::UnsupportedTransform`] if `dct_type` is `Type1` or `Type4`.
    pub fn new(len: usize, dct_type: DctType, norm: DctNorm) -> Result<Self, MetalFftError> {
        let kind = match dct_type {
            DctType::Type2 => GpuTrigKind::Type2,
            DctType::Type3 => GpuTrigKind::Type3,
            DctType::Type1 | DctType::Type4 => {
                return Err(MetalFftError::UnsupportedTransform {
                    message: format!(
                        "MetalDctPlan supports DctType::Type2 and Type3 (got {dct_type:?})"
                    ),
                });
            }
        };

        let core = MetalTrigCore::new(len, kind, false, norm)?;
        Ok(Self { dct_type, core })
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.core.len
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.core.len == 0
    }

    /// DCT variant (`Type2` or `Type3`).
    #[must_use]
    #[inline]
    pub fn dct_type(&self) -> DctType {
        self.dct_type
    }

    /// Normalization convention ([`DctNorm::Unnormalized`] or [`DctNorm::Ortho`]).
    #[must_use]
    #[inline]
    pub fn norm(&self) -> DctNorm {
        self.core.norm
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.core.ctx
    }

    /// Required scratch buffer size in bytes for [`Self::process_shared`] on `batch` vectors.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core
            .checked_shared_scratch_bytes(batch)
            .unwrap_or(usize::MAX)
    }

    /// Execute a batched GPU DCT directly on caller-owned Unified-Memory [`SharedMetalBuffer`]s.
    pub fn process_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        self.core.process_shared(input, output, scratch, batch)
    }

    /// Execute a batched GPU DCT reusing pooled buffers in `workspace`.
    pub fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.core.process_batch_with(input, output, workspace)
    }

    /// Execute a batched GPU DCT (`input.len() == batch * len`).
    pub fn process_batch(&self, input: &[S], output: &mut [S]) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.core.ctx);
        self.process_batch_with(input, output, &mut ws)
    }

    /// Execute a single GPU DCT returning a newly allocated `Vec`.
    pub fn process(&self, input: &[S]) -> Result<Vec<S>, MetalFftError> {
        if input.len() != self.core.len {
            return Err(FftError::LengthMismatch {
                expected: self.core.len,
                actual: input.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; self.core.len];
        self.process_batch(input, &mut out)?;
        Ok(out)
    }
}

/// Apple Silicon Metal GPU 1D & batched Discrete Sine Transform plan (DST-II and DST-III).
///
/// Generic over [`MetalScalar`] (`f32` native FP32 or `f64` ~48-bit double-single).
/// Matches [`furrier_core::DstPlan`] conventions for both [`DctNorm::Unnormalized`] and
/// [`DctNorm::Ortho`] inside a single `MTLCommandBuffer`.
pub struct MetalDstPlan<S: MetalScalar> {
    dst_type: DstType,
    core: MetalTrigCore<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalDstPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalDstPlan")
            .field("scalar", &S::LABEL)
            .field("len", &self.core.len)
            .field("dst_type", &self.dst_type)
            .field("norm", &self.core.norm)
            .finish()
    }
}

impl<S: MetalScalar> MetalDstPlan<S> {
    /// Construct a GPU DST plan of length `len >= 1` for [`DstType::Type2`] or [`DstType::Type3`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::UnsupportedTransform`] if `dst_type` is `Type1` or `Type4`.
    pub fn new(len: usize, dst_type: DstType, norm: DctNorm) -> Result<Self, MetalFftError> {
        let kind = match dst_type {
            DstType::Type2 => GpuTrigKind::Type2,
            DstType::Type3 => GpuTrigKind::Type3,
            DstType::Type1 | DstType::Type4 => {
                return Err(MetalFftError::UnsupportedTransform {
                    message: format!(
                        "MetalDstPlan supports DstType::Type2 and Type3 (got {dst_type:?})"
                    ),
                });
            }
        };

        let core = MetalTrigCore::new(len, kind, true, norm)?;
        Ok(Self { dst_type, core })
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.core.len
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.core.len == 0
    }

    /// DST variant (`Type2` or `Type3`).
    #[must_use]
    #[inline]
    pub fn dst_type(&self) -> DstType {
        self.dst_type
    }

    /// Normalization convention ([`DctNorm::Unnormalized`] or [`DctNorm::Ortho`]).
    #[must_use]
    #[inline]
    pub fn norm(&self) -> DctNorm {
        self.core.norm
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.core.ctx
    }

    /// Required scratch buffer size in bytes for [`Self::process_shared`] on `batch` vectors.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.core
            .checked_shared_scratch_bytes(batch)
            .unwrap_or(usize::MAX)
    }

    /// Execute a batched GPU DST directly on caller-owned Unified-Memory [`SharedMetalBuffer`]s.
    pub fn process_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        self.core.process_shared(input, output, scratch, batch)
    }

    /// Execute a batched GPU DST reusing pooled buffers in `workspace`.
    pub fn process_batch_with(
        &self,
        input: &[S],
        output: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        self.core.process_batch_with(input, output, workspace)
    }

    /// Execute a batched GPU DST (`input.len() == batch * len`).
    pub fn process_batch(&self, input: &[S], output: &mut [S]) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.core.ctx);
        self.process_batch_with(input, output, &mut ws)
    }

    /// Execute a single GPU DST returning a newly allocated `Vec`.
    pub fn process(&self, input: &[S]) -> Result<Vec<S>, MetalFftError> {
        if input.len() != self.core.len {
            return Err(FftError::LengthMismatch {
                expected: self.core.len,
                actual: input.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; self.core.len];
        self.process_batch(input, &mut out)?;
        Ok(out)
    }
}
