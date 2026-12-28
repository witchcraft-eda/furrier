//! Generic 1D & batched Apple Silicon Metal GPU real-to-complex (`RFFT`) plan:
//! `MetalRfftPlan<f32>` (FP32) and `MetalRfftPlan<f64>` (~48-bit double-single).

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::Complex;
use broomstick_core::Float;
use cauldrun_metal::{MetalContext, MetalError, MtlSize, SharedMetalBuffer};
use furrier_core::{Direction, FftError, Normalization};

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph, PreparedMetalGraph};
use crate::msl::{MAX_TG_HIGH_RADIX_STAGES, MetalFftKernels, RfftParams, TgHighRadixParams};
use crate::plan1d::{
    MetalFftPlan, OwnedIcbKey, ParamBox, PassBufferBinding, PassRecorder, PlanIcbCache,
    SUB_BUFFER_ALIGN, checked_align_up, factor_high_radix_pow2, high_radix_tg_size, norm_tag,
    to_u32, twiddle_f64,
};
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

enum MetalRfftInner<S: MetalScalar> {
    Trivial,
    /// Fused single-pass SRAM RFFT/IRFFT for even power-of-two `N = 2 * half` where
    /// `16 <= half <= S::TG_HIGH_RADIX_MAX_LEN` (`N <= 8192` FP32 / `<= 4096` DS).
    TgEven {
        half: usize,
        log2_half: u32,
        radices: [u32; MAX_TG_HIGH_RADIX_STAGES],
        num_stages: usize,
        fft_twiddles: Box<SharedMetalBuffer>,
        half_twiddles: Box<SharedMetalBuffer>,
    },
    Even {
        half: usize,
        half_plan: MetalFftPlan<S>,
        half_twiddles: Box<SharedMetalBuffer>,
    },
    Odd {
        full_plan: MetalFftPlan<S>,
    },
}

/// Apple Silicon Metal GPU 1D & batched real-to-complex FFT plan.
///
/// Generic over [`MetalScalar`] (`f32` native FP32 or `f64` ~48-bit double-single).
/// Maps `batch * N` real samples to `batch * (N / 2 + 1)` Hermitian complex bins (and back).
/// Even lengths use the `N / 2`-complex packing trick directly on GPU inside one `MTLCommandBuffer`.
pub struct MetalRfftPlan<S: MetalScalar> {
    /// Declared FIRST so cached hardware ICBs drop before plan-owned constant GPU buffers.
    icb_cache: PlanIcbCache,
    len: usize,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    inner: MetalRfftInner<S>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalRfftPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalRfftPlan")
            .field("scalar", &S::LABEL)
            .field("len", &self.len)
            .field("spectrum_len", &self.spectrum_len())
            .finish()
    }
}

impl<S: MetalScalar> MetalRfftPlan<S> {
    /// Construct a GPU real-to-complex FFT plan for length `len >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `len == 0` or internal size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `len` (or an internal padded FFT length) exceeds
    /// `u32::MAX`, or [`MetalFftError::Metal`] if the Metal device, compute pipelines, or
    /// twiddle buffers are unavailable or fail to initialize.
    pub fn new(len: usize) -> Result<Self, MetalFftError> {
        if len == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let _ = to_u32(len)?;
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_core(kernels)?;

        if len == 1 {
            return Ok(Self {
                icb_cache: PlanIcbCache::new(),
                len,
                ctx,
                kernels,
                inner: MetalRfftInner::Trivial,
                _scalar: PhantomData,
            });
        }

        if len.is_multiple_of(2) {
            let half = len / 2;

            let host_tw: Vec<(f64, f64)> = (0..half)
                .map(|k| {
                    let angle_pi = (k as f64) / (half as f64);
                    let (s, c) = angle_pi.sin_cos_pi();
                    (c, -s)
                })
                .collect();
            let half_twiddles = Box::new(S::alloc_complex_table(ctx, &host_tw)?);

            if half <= S::TG_HIGH_RADIX_MAX_LEN
                && let Some((log2_half, radices, num_stages)) = factor_high_radix_pow2(half)
            {
                let fft_tw_host: Vec<(f64, f64)> =
                    (0..half).map(|k| twiddle_f64(k, half)).collect();
                let fft_twiddles = Box::new(S::alloc_complex_table(ctx, &fft_tw_host)?);

                return Ok(Self {
                    icb_cache: PlanIcbCache::new(),
                    len,
                    ctx,
                    kernels,
                    inner: MetalRfftInner::TgEven {
                        half,
                        log2_half,
                        radices,
                        num_stages,
                        fft_twiddles,
                        half_twiddles,
                    },
                    _scalar: PhantomData,
                });
            }

            let half_plan = MetalFftPlan::<S>::new(half)?;

            Ok(Self {
                icb_cache: PlanIcbCache::new(),
                len,
                ctx,
                kernels,
                inner: MetalRfftInner::Even {
                    half,
                    half_plan,
                    half_twiddles,
                },
                _scalar: PhantomData,
            })
        } else {
            let full_plan = MetalFftPlan::<S>::new(len)?;

            Ok(Self {
                icb_cache: PlanIcbCache::new(),
                len,
                ctx,
                kernels,
                inner: MetalRfftInner::Odd { full_plan },
                _scalar: PhantomData,
            })
        }
    }

    /// Real length `N`.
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

    /// Complex spectrum length `N / 2 + 1`.
    #[must_use]
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.len / 2 + 1
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    /// Returns `true` when host-slice batch execution replays through a hardware
    /// `MTLIndirectCommandBuffer`.
    #[must_use]
    #[inline]
    pub fn uses_indirect_command_buffer(&self) -> bool {
        self.icb_cache.uses_indirect_command_buffer(self.kernels)
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 {
            return Ok(0);
        }

        match &self.inner {
            MetalRfftInner::Trivial | MetalRfftInner::TgEven { .. } => Ok(0),
            MetalRfftInner::Even { half_plan, .. } => half_plan.checked_scratch_bytes(batch),
            MetalRfftInner::Odd { full_plan } => {
                let raw = batch
                    .checked_mul(self.len)
                    .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
                    .ok_or(FftError::SizeOverflow)?;
                let work = checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_b = full_plan.checked_scratch_bytes(batch)?;

                work.checked_add(inner_b)
                    .ok_or(FftError::SizeOverflow.into())
            }
        }
    }

    /// Required scratch buffer size in bytes for executing a batch of `batch` transforms.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Encode forward RFFT passes (`real_work_buf` is overwritten in place for non-SRAM even `N`)
    /// writing `batch * spectrum_len` complex values into `spec_buf`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_forward<'b>(
        &'b self,
        real_work_buf: GraphBuffer<'b>,
        spec_buf: GraphBuffer<'b>,
        scratch_buf: Option<GraphBuffer<'b>>,
        scratch_offset: usize,
        batch: usize,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        self.encode_forward_at(
            real_work_buf,
            0,
            spec_buf,
            0,
            scratch_buf,
            scratch_offset,
            batch,
            rec,
        )
    }

    /// Encode forward RFFT passes with explicit byte offsets on `real_work_buf` and `spec_buf`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_forward_at<'b>(
        &'b self,
        real_work_buf: GraphBuffer<'b>,
        real_offset: usize,
        spec_buf: GraphBuffer<'b>,
        spec_offset: usize,
        scratch_buf: Option<GraphBuffer<'b>>,
        scratch_offset: usize,
        batch: usize,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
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

        match &self.inner {
            MetalRfftInner::Trivial => {
                rec.push_1d(
                    S::pipe_real_to_complex(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, real_work_buf, real_offset),
                        PassBufferBinding::with_offset(1, spec_buf, spec_offset),
                    ],
                    2,
                    ParamBox::Rfft(RfftParams {
                        n: 1,
                        half: 0,
                        spec_len: 1,
                        batch: batch_u32,
                        scale: 1.0,
                        scale_lo: 0.0,
                        _pad1: 0,
                        _pad2: 0,
                    }),
                    batch,
                );
            }

            MetalRfftInner::TgEven {
                half,
                log2_half,
                radices,
                num_stages,
                fft_twiddles,
                half_twiddles,
            } => {
                let pipe = S::pipe_rfft_tg_even(self.kernels);
                let shared_bytes = S::tg_high_radix_sram_bytes(*half);
                let tg_size = high_radix_tg_size(*half, pipe);

                rec.push_threadgroups(
                    pipe,
                    &[
                        PassBufferBinding::with_offset(0, real_work_buf, real_offset),
                        PassBufferBinding::with_offset(1, spec_buf, spec_offset),
                        PassBufferBinding::new(2, fft_twiddles.as_ref()),
                        PassBufferBinding::new(3, half_twiddles.as_ref()),
                    ],
                    4,
                    ParamBox::TgHighRadix(TgHighRadixParams {
                        n: to_u32(*half)?,
                        log2_n: *log2_half,
                        num_stages: *num_stages as u32,
                        inverse: 0,
                        scale_hi: 1.0,
                        scale_lo: 0.0,
                        _pad0: 0,
                        _pad1: 0,
                        radices: *radices,
                        _pad2: 0,
                        _pad3: 0,
                    }),
                    Some((0, shared_bytes)),
                    MtlSize::new_1d(batch),
                    MtlSize::new_1d(tg_size),
                );
            }

            MetalRfftInner::Even {
                half,
                half_plan,
                half_twiddles,
            } => {
                // `real_work_buf` holds `batch * 2 * half` real elements == `batch * half` GPU complex elements in place.
                half_plan.encode_passes(
                    real_work_buf,
                    real_offset,
                    scratch_buf,
                    scratch_offset,
                    batch,
                    false,
                    S::ONE_SCALE,
                    rec,
                )?;

                let half_u32 = to_u32(*half)?;
                rec.push_1d(
                    S::pipe_rfft_unpack_even(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, real_work_buf, real_offset),
                        PassBufferBinding::with_offset(1, spec_buf, spec_offset),
                        PassBufferBinding::new(2, half_twiddles.as_ref()),
                    ],
                    3,
                    ParamBox::Rfft(RfftParams {
                        n: n_u32,
                        half: half_u32,
                        spec_len: spec_u32,
                        batch: batch_u32,
                        scale: 1.0,
                        scale_lo: 0.0,
                        _pad1: 0,
                        _pad2: 0,
                    }),
                    total_spec,
                );
            }

            MetalRfftInner::Odd { full_plan } => {
                let scratch = scratch_buf.ok_or_else(|| MetalError::InvalidArgument {
                    message: "odd-length MetalRfftPlan requires scratch".into(),
                })?;

                let work_raw = total_real
                    .checked_mul(S::COMPLEX_BYTES)
                    .ok_or(FftError::SizeOverflow)?;
                let work_bytes =
                    checked_align_up(work_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_off = scratch_offset
                    .checked_add(work_bytes)
                    .ok_or(FftError::SizeOverflow)?;
                let inner_buf = (full_plan.checked_scratch_bytes(batch)? > 0).then_some(scratch);

                let params = RfftParams {
                    n: n_u32,
                    half: 0,
                    spec_len: spec_u32,
                    batch: batch_u32,
                    scale: 1.0,
                    scale_lo: 0.0,
                    _pad1: 0,
                    _pad2: 0,
                };

                rec.push_1d(
                    S::pipe_real_to_complex(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, real_work_buf, real_offset),
                        PassBufferBinding::with_offset(1, scratch, scratch_offset),
                    ],
                    2,
                    ParamBox::Rfft(params),
                    total_real,
                );

                full_plan.encode_passes(
                    scratch,
                    scratch_offset,
                    inner_buf,
                    inner_off,
                    batch,
                    false,
                    S::ONE_SCALE,
                    rec,
                )?;

                rec.push_1d(
                    S::pipe_slice_spectrum(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, scratch, scratch_offset),
                        PassBufferBinding::with_offset(1, spec_buf, spec_offset),
                    ],
                    2,
                    ParamBox::Rfft(params),
                    total_spec,
                );
            }
        }

        Ok(())
    }

    /// Encode inverse RFFT passes reading `batch * spectrum_len` complex values from `spec_buf`
    /// and writing `batch * N` real values into `real_out_buf`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_inverse<'b>(
        &'b self,
        spec_buf: GraphBuffer<'b>,
        real_out_buf: GraphBuffer<'b>,
        scratch_buf: Option<GraphBuffer<'b>>,
        scratch_offset: usize,
        batch: usize,
        scale: [f32; 2],
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        self.encode_inverse_at(
            spec_buf,
            0,
            real_out_buf,
            0,
            scratch_buf,
            scratch_offset,
            batch,
            scale,
            rec,
        )
    }

    /// Encode inverse RFFT passes with explicit byte offsets on `spec_buf` and `real_out_buf`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_inverse_at<'b>(
        &'b self,
        spec_buf: GraphBuffer<'b>,
        spec_offset: usize,
        real_out_buf: GraphBuffer<'b>,
        real_offset: usize,
        scratch_buf: Option<GraphBuffer<'b>>,
        scratch_offset: usize,
        batch: usize,
        scale: [f32; 2],
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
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

        match &self.inner {
            MetalRfftInner::Trivial => {
                rec.push_1d(
                    S::pipe_complex_to_real(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, spec_buf, spec_offset),
                        PassBufferBinding::with_offset(1, real_out_buf, real_offset),
                    ],
                    2,
                    ParamBox::Rfft(RfftParams {
                        n: 1,
                        half: 0,
                        spec_len: 1,
                        batch: batch_u32,
                        scale: scale[0],
                        scale_lo: scale[1],
                        _pad1: 0,
                        _pad2: 0,
                    }),
                    batch,
                );
            }

            MetalRfftInner::TgEven {
                half,
                log2_half,
                radices,
                num_stages,
                fft_twiddles,
                half_twiddles,
            } => {
                let pipe = S::pipe_irfft_tg_even(self.kernels);
                let shared_bytes = S::tg_high_radix_sram_bytes(*half);
                let tg_size = high_radix_tg_size(*half, pipe);

                rec.push_threadgroups(
                    pipe,
                    &[
                        PassBufferBinding::with_offset(0, spec_buf, spec_offset),
                        PassBufferBinding::with_offset(1, real_out_buf, real_offset),
                        PassBufferBinding::new(2, fft_twiddles.as_ref()),
                        PassBufferBinding::new(3, half_twiddles.as_ref()),
                    ],
                    4,
                    ParamBox::TgHighRadix(TgHighRadixParams {
                        n: to_u32(*half)?,
                        log2_n: *log2_half,
                        num_stages: *num_stages as u32,
                        inverse: 1,
                        scale_hi: scale[0],
                        scale_lo: scale[1],
                        _pad0: 0,
                        _pad1: 0,
                        radices: *radices,
                        _pad2: 0,
                        _pad3: 0,
                    }),
                    Some((0, shared_bytes)),
                    MtlSize::new_1d(batch),
                    MtlSize::new_1d(tg_size),
                );
            }

            MetalRfftInner::Even {
                half,
                half_plan,
                half_twiddles,
            } => {
                let half_u32 = to_u32(*half)?;
                rec.push_1d(
                    S::pipe_irfft_pack_even(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, spec_buf, spec_offset),
                        PassBufferBinding::with_offset(1, real_out_buf, real_offset),
                        PassBufferBinding::new(2, half_twiddles.as_ref()),
                    ],
                    3,
                    ParamBox::Rfft(RfftParams {
                        n: n_u32,
                        half: half_u32,
                        spec_len: spec_u32,
                        batch: batch_u32,
                        scale: 1.0,
                        scale_lo: 0.0,
                        _pad1: 0,
                        _pad2: 0,
                    }),
                    batch * *half,
                );

                half_plan.encode_passes(
                    real_out_buf,
                    real_offset,
                    scratch_buf,
                    scratch_offset,
                    batch,
                    true,
                    scale,
                    rec,
                )?;
            }

            MetalRfftInner::Odd { full_plan } => {
                let scratch = scratch_buf.ok_or_else(|| MetalError::InvalidArgument {
                    message: "odd-length MetalRfftPlan inverse requires scratch".into(),
                })?;

                let work_raw = total_real
                    .checked_mul(S::COMPLEX_BYTES)
                    .ok_or(FftError::SizeOverflow)?;
                let work_bytes =
                    checked_align_up(work_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_off = scratch_offset
                    .checked_add(work_bytes)
                    .ok_or(FftError::SizeOverflow)?;
                let inner_buf = (full_plan.checked_scratch_bytes(batch)? > 0).then_some(scratch);

                let params = RfftParams {
                    n: n_u32,
                    half: 0,
                    spec_len: spec_u32,
                    batch: batch_u32,
                    scale: scale[0],
                    scale_lo: scale[1],
                    _pad1: 0,
                    _pad2: 0,
                };

                rec.push_1d(
                    S::pipe_expand_hermitian(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, spec_buf, spec_offset),
                        PassBufferBinding::with_offset(1, scratch, scratch_offset),
                    ],
                    2,
                    ParamBox::Rfft(params),
                    total_real,
                );

                full_plan.encode_passes(
                    scratch,
                    scratch_offset,
                    inner_buf,
                    inner_off,
                    batch,
                    true,
                    S::ONE_SCALE,
                    rec,
                )?;

                rec.push_1d(
                    S::pipe_complex_to_real(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, scratch, scratch_offset),
                        PassBufferBinding::with_offset(1, real_out_buf, real_offset),
                    ],
                    2,
                    ParamBox::Rfft(params),
                    total_real,
                );
            }
        }

        Ok(())
    }

    /// Record a batched forward 1D GPU RFFT into `graph` for deferred single-command-buffer
    /// execution.
    ///
    /// For non-SRAM even lengths, `real_work` is overwritten in place during the half-length FFT.
    /// `real_work`, `spectrum`, and `scratch` (when required) must be distinct buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers alias, are too small, belong to a different graph,
    /// or required scratch is missing.
    pub fn encode_forward_shared<'b>(
        &'b self,
        real_work: impl Into<GraphBuffer<'b>>,
        spectrum: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let real_buf = real_work.into();
        let spec_buf = spectrum.into();

        if real_buf.same_backing(spec_buf) {
            return Err(MetalError::InvalidArgument {
                message: "MetalRfftPlan real_work and spectrum buffers must be distinct".into(),
            }
            .into());
        }

        let need_real = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(S::REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_spec = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if real_buf.logical_bytes() < need_real {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalRfftPlan real input".into(),
            }
            .into());
        }

        if spec_buf.logical_bytes() < need_spec {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalRfftPlan spectrum output".into(),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_ref = graph.resolve_scratch(
            scratch.into(),
            need_scratch,
            &[real_buf, spec_buf],
            "MetalRfftPlan",
        )?;

        self.encode_forward(
            real_buf,
            spec_buf,
            scratch_ref,
            0,
            batch,
            graph.recorder_mut(),
        )
    }

    /// Record a batched inverse 1D GPU RFFT into `graph` for deferred single-command-buffer
    /// execution.
    ///
    /// `spectrum`, `real_out`, and `scratch` (when required) must be distinct buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers alias, are too small, belong to a different graph,
    /// or required scratch is missing.
    pub fn encode_inverse_shared<'b>(
        &'b self,
        spectrum: impl Into<GraphBuffer<'b>>,
        real_out: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        normalization: Normalization,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let spec_buf = spectrum.into();
        let real_buf = real_out.into();

        if spec_buf.same_backing(real_buf) {
            return Err(MetalError::InvalidArgument {
                message: "MetalRfftPlan spectrum and real_out buffers must be distinct".into(),
            }
            .into());
        }

        let need_spec = batch
            .checked_mul(self.spectrum_len())
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let need_real = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(S::REAL_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if spec_buf.logical_bytes() < need_spec {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalRfftPlan spectrum input".into(),
            }
            .into());
        }

        if real_buf.logical_bytes() < need_real {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalRfftPlan real output".into(),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_ref = graph.resolve_scratch(
            scratch.into(),
            need_scratch,
            &[spec_buf, real_buf],
            "MetalRfftPlan",
        )?;

        let scale = normalization
            .scale_factor(Direction::Inverse, self.len)
            .map(S::scale_from_f64)
            .unwrap_or(S::ONE_SCALE);

        self.encode_inverse(
            spec_buf,
            real_buf,
            scratch_ref,
            0,
            batch,
            scale,
            graph.recorder_mut(),
        )
    }

    /// Pre-encode a batched forward GPU RFFT over caller-owned [`SharedMetalBuffer`]s into a
    /// lifetime-checked [`PreparedMetalGraph`] backed by a hardware `MTLIndirectCommandBuffer`
    /// for `< 5 µs` zero-allocation repeated replay.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// alias, are too small, required scratch is missing, or Metal ICB encoding fails.
    pub fn prepare_forward_shared<'b>(
        &'b self,
        real_work: &'b SharedMetalBuffer,
        spectrum: &'b SharedMetalBuffer,
        scratch: Option<&'b SharedMetalBuffer>,
        batch: usize,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        let mut rec = PassRecorder::new();

        if batch > 0 {
            if std::ptr::eq(real_work, spectrum) {
                return Err(MetalError::InvalidArgument {
                    message: "MetalRfftPlan real_work and spectrum buffers must be distinct".into(),
                }
                .into());
            }

            let need_real = batch
                .checked_mul(self.len)
                .and_then(|v| v.checked_mul(S::REAL_BYTES))
                .ok_or(FftError::SizeOverflow)?;
            let need_spec = batch
                .checked_mul(self.spectrum_len())
                .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
                .ok_or(FftError::SizeOverflow)?;

            if real_work.logical_bytes() < need_real {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalRfftPlan real input".into(),
                }
                .into());
            }

            if spectrum.logical_bytes() < need_spec {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalRfftPlan spectrum output".into(),
                }
                .into());
            }

            let need_scratch = self.checked_scratch_bytes(batch)?;
            let scratch_ref = if need_scratch > 0 {
                let Some(sb) = scratch else {
                    return Err(MetalError::InvalidArgument {
                        message: "MetalRfftPlan requires a scratch SharedMetalBuffer".into(),
                    }
                    .into());
                };

                if std::ptr::eq(sb, real_work) || std::ptr::eq(sb, spectrum) {
                    return Err(MetalError::InvalidArgument {
                        message: "MetalRfftPlan scratch buffer must not alias input or output"
                            .into(),
                    }
                    .into());
                }

                if sb.logical_bytes() < need_scratch {
                    return Err(MetalError::InvalidArgument {
                        message: "SharedMetalBuffer too small for MetalRfftPlan scratch".into(),
                    }
                    .into());
                }

                Some(GraphBuffer::External(sb))
            } else {
                None
            };

            self.encode_forward(
                GraphBuffer::External(real_work),
                GraphBuffer::External(spectrum),
                scratch_ref,
                0,
                batch,
                &mut rec,
            )?;
        }

        let passes = rec.prepare_with_arena(self.ctx, None)?;
        Ok(PreparedMetalGraph::from_passes(passes))
    }

    /// Pre-encode a batched inverse GPU RFFT over caller-owned [`SharedMetalBuffer`]s into a
    /// lifetime-checked [`PreparedMetalGraph`] backed by a hardware `MTLIndirectCommandBuffer`
    /// for `< 5 µs` zero-allocation repeated replay.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// alias, are too small, required scratch is missing, or Metal ICB encoding fails.
    pub fn prepare_inverse_shared<'b>(
        &'b self,
        spectrum: &'b SharedMetalBuffer,
        real_out: &'b SharedMetalBuffer,
        scratch: Option<&'b SharedMetalBuffer>,
        batch: usize,
        normalization: Normalization,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        let mut rec = PassRecorder::new();

        if batch > 0 {
            if std::ptr::eq(spectrum, real_out) {
                return Err(MetalError::InvalidArgument {
                    message: "MetalRfftPlan spectrum and real_out buffers must be distinct".into(),
                }
                .into());
            }

            let need_spec = batch
                .checked_mul(self.spectrum_len())
                .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
                .ok_or(FftError::SizeOverflow)?;
            let need_real = batch
                .checked_mul(self.len)
                .and_then(|v| v.checked_mul(S::REAL_BYTES))
                .ok_or(FftError::SizeOverflow)?;

            if spectrum.logical_bytes() < need_spec {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalRfftPlan spectrum input".into(),
                }
                .into());
            }

            if real_out.logical_bytes() < need_real {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalRfftPlan real output".into(),
                }
                .into());
            }

            let need_scratch = self.checked_scratch_bytes(batch)?;
            let scratch_ref = if need_scratch > 0 {
                let Some(sb) = scratch else {
                    return Err(MetalError::InvalidArgument {
                        message: "MetalRfftPlan requires a scratch SharedMetalBuffer".into(),
                    }
                    .into());
                };

                if std::ptr::eq(sb, spectrum) || std::ptr::eq(sb, real_out) {
                    return Err(MetalError::InvalidArgument {
                        message: "MetalRfftPlan scratch buffer must not alias input or output"
                            .into(),
                    }
                    .into());
                }

                if sb.logical_bytes() < need_scratch {
                    return Err(MetalError::InvalidArgument {
                        message: "SharedMetalBuffer too small for MetalRfftPlan scratch".into(),
                    }
                    .into());
                }

                Some(GraphBuffer::External(sb))
            } else {
                None
            };

            let scale = normalization
                .scale_factor(Direction::Inverse, self.len)
                .map(S::scale_from_f64)
                .unwrap_or(S::ONE_SCALE);

            self.encode_inverse(
                GraphBuffer::External(spectrum),
                GraphBuffer::External(real_out),
                scratch_ref,
                0,
                batch,
                scale,
                &mut rec,
            )?;
        }

        let passes = rec.prepare_with_arena(self.ctx, None)?;
        Ok(PreparedMetalGraph::from_passes(passes))
    }

    /// Execute batched forward GPU RFFT directly on caller-owned [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small, required scratch is missing, or Metal command-buffer execution fails.
    pub fn forward_shared(
        &self,
        real_work: &mut SharedMetalBuffer,
        spectrum: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_forward_shared(real_work, spectrum, scratch.as_deref(), batch, &mut graph)?;

        // SAFETY: Buffers are exclusively borrowed and verified large enough.
        unsafe { graph.execute() }
    }

    /// Execute batched inverse GPU RFFT directly on caller-owned [`SharedMetalBuffer`]s.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small, required scratch is missing, or Metal command-buffer execution fails.
    pub fn inverse_shared(
        &self,
        spectrum: &SharedMetalBuffer,
        real_out: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_inverse_shared(
            spectrum,
            real_out,
            scratch.as_deref(),
            batch,
            normalization,
            &mut graph,
        )?;

        // SAFETY: Buffers are disjoint and verified large enough.
        unsafe { graph.execute() }
    }

    /// Execute batched forward GPU RFFT reusing pooled Unified-Memory buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len()` is not a multiple of `self.len()`,
    /// `output.len()` does not match `batch * self.spectrum_len()`, or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn forward_batch_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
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

    /// Execute batched inverse GPU RFFT reusing pooled Unified-Memory buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `spectra.len()` is not a multiple of
    /// `self.spectrum_len()`, `output.len()` does not match `batch * self.len()`, or size
    /// calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed
    /// `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_batch_with(
        &self,
        spectra: &[Complex<S>],
        output: &mut [S],
        normalization: Normalization,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let spec_len = self.spectrum_len();
        if !spectra.len().is_multiple_of(spec_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: spec_len,
                actual: spectra.len(),
            }
            .into());
        }

        let batch = spectra.len() / spec_len;
        let expected_out = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;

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

    /// Execute batched forward GPU RFFT (`input.len() == batch * N`).
    ///
    /// Replays a plan-cached hardware `MTLIndirectCommandBuffer` backed by heap-pinned Unified
    /// Memory staging buffers for zero steady-state GPU or host heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input` or `output` lengths are mismatched or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn forward_batch(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
    ) -> Result<(), MetalFftError> {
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

        let key = OwnedIcbKey {
            op_tag: 0,
            batch,
            flags: 0,
        };

        // SAFETY: `self.icb_cache` is declared FIRST in `MetalRfftPlan`, and every plan-owned
        // constant buffer in `self.inner` (and any nested sub-plans) is heap-pinned in `Box`.
        unsafe {
            let mut host = (input, output);
            self.icb_cache.execute_owned(
                self.ctx,
                key,
                [real_bytes, spec_bytes, sb],
                &mut host,
                |bufs, rec| {
                    let real_buf = bufs[0].expect("allocated real buffer");
                    let spec_buf = bufs[1].expect("allocated spectrum buffer");
                    self.encode_forward(
                        GraphBuffer::External(real_buf),
                        GraphBuffer::External(spec_buf),
                        bufs[2].map(GraphBuffer::External),
                        0,
                        batch,
                        rec,
                    )
                },
                |(inp, _), bufs| {
                    S::upload_real(inp, bufs[0].as_deref_mut().expect("real buffer"));
                },
                |(_, out), bufs| {
                    S::download_complex(bufs[1].as_deref().expect("spectrum buffer"), out);
                },
            )
        }
    }

    /// Execute batched inverse GPU RFFT.
    ///
    /// Replays a plan-cached hardware `MTLIndirectCommandBuffer` backed by heap-pinned Unified
    /// Memory staging buffers for zero steady-state GPU or host heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `spectra` or `output` lengths are mismatched or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_batch(
        &self,
        spectra: &[Complex<S>],
        output: &mut [S],
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        let spec_len = self.spectrum_len();
        if !spectra.len().is_multiple_of(spec_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: spec_len,
                actual: spectra.len(),
            }
            .into());
        }

        let batch = spectra.len() / spec_len;
        let expected_out = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;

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
        let scale = normalization
            .scale_factor(Direction::Inverse, self.len)
            .map(S::scale_from_f64)
            .unwrap_or(S::ONE_SCALE);

        let key = OwnedIcbKey {
            op_tag: 1,
            batch,
            flags: norm_tag(normalization),
        };

        // SAFETY: `self.icb_cache` is declared FIRST in `MetalRfftPlan`, and every plan-owned
        // constant buffer in `self.inner` (and any nested sub-plans) is heap-pinned in `Box`.
        unsafe {
            let mut host = (spectra, output);
            self.icb_cache.execute_owned(
                self.ctx,
                key,
                [spec_bytes, real_bytes, sb],
                &mut host,
                |bufs, rec| {
                    let spec_buf = bufs[0].expect("allocated spectrum buffer");
                    let real_buf = bufs[1].expect("allocated real buffer");
                    self.encode_inverse(
                        GraphBuffer::External(spec_buf),
                        GraphBuffer::External(real_buf),
                        bufs[2].map(GraphBuffer::External),
                        0,
                        batch,
                        scale,
                        rec,
                    )
                },
                |(spec, _), bufs| {
                    S::upload_complex(spec, bufs[0].as_deref_mut().expect("spectrum buffer"));
                },
                |(_, out), bufs| {
                    S::download_real(bufs[1].as_deref().expect("real buffer"), out);
                },
            )
        }
    }

    /// Convenience single forward GPU RFFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len() != self.len()` or on size overflow, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn forward(&self, input: &[S]) -> Result<Vec<Complex<S>>, MetalFftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            }
            .into());
        }

        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.spectrum_len()];
        self.forward_batch(input, &mut out)?;
        Ok(out)
    }

    /// Convenience single unnormalized inverse GPU RFFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `spectrum.len() != self.spectrum_len()` or on size
    /// overflow, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse(&self, spectrum: &[Complex<S>]) -> Result<Vec<S>, MetalFftError> {
        if spectrum.len() != self.spectrum_len() {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len(),
                actual: spectrum.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; self.len];
        self.inverse_batch(spectrum, &mut out, Normalization::Unnormalized)?;
        Ok(out)
    }

    /// Convenience single `1 / N`-scaled inverse GPU RFFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `spectrum.len() != self.spectrum_len()` or on size
    /// overflow, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_normalized(&self, spectrum: &[Complex<S>]) -> Result<Vec<S>, MetalFftError> {
        if spectrum.len() != self.spectrum_len() {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len(),
                actual: spectrum.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; self.len];
        self.inverse_batch(spectrum, &mut out, Normalization::Normalized)?;
        Ok(out)
    }
}
