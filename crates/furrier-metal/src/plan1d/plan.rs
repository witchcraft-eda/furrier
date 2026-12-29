//! `MetalFftPlan<S>` strategy construction, scratch sizing, and GPU compute-pass encoding.

use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::Complex64;
use cauldrun_metal::{MetalContext, MetalError, MtlSize, SharedMetalBuffer};
use furrier_core::{FftError, next_fast_len};

use crate::MetalFftError;
use crate::graph::GraphBuffer;
use crate::msl::{
    BluesteinParams, FourStepTwiddleParams, MAX_TG_HIGH_RADIX_STAGES, MAX_TG_MIXED_STAGES,
    MetalFftKernels, ScaleCopyParams, StockhamParams, TgHighRadixParams, TgMixedParams,
    TgRadix2BatchedParams,
};
use crate::scalar::{MetalKernelsExt, MetalScalar};

use super::factor::{
    GpuStage, bluestein_chirp_f64, factor_7_smooth, factor_high_radix_pow2, high_radix_tg_size,
    split_composite, twiddle_f64,
};
use super::icb_cache::PlanIcbCache;
use super::params::{ParamBox, PassBufferBinding, SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use super::recorder::{PassRecorder, encode_transpose};

enum PlanKind<S: MetalScalar> {
    Trivial,

    /// Power-of-two `2 <= N <= 8`: single-pass bank-conflict-padded SRAM radix-2.
    TgRadix2 {
        log2_n: u32,
        twiddles: Box<SharedMetalBuffer>,
    },

    /// Power-of-two `16 <= N <= 4096` (`f32`) / `<= 2048` (`f64` DS): single-pass register-blocked
    /// radix-4/radix-8 XOR-swizzled SRAM FFT (zero global scratch).
    TgHighRadix {
        log2_n: u32,
        radices: [u32; MAX_TG_HIGH_RADIX_STAGES],
        num_stages: usize,
        twiddles: Box<SharedMetalBuffer>,
    },

    /// Non-power-of-two 7-smooth length fitting in threadgroup SRAM (zero global scratch).
    TgMixed {
        stages: Vec<GpuStage>,
        twiddles: Box<SharedMetalBuffer>,
    },

    /// Large 7-smooth length using multi-stage Stockham `(8, 4, 2, 3, 5, 7)`.
    Stockham {
        stages: Vec<GpuStage>,
        twiddles: Box<SharedMetalBuffer>,
    },

    /// Non-7-smooth composite length using GPU 4-step Cooley–Tukey decomposition.
    FourStep {
        n1: usize,
        n2: usize,
        plan1: Box<MetalFftPlan<S>>,
        plan2: Box<MetalFftPlan<S>>,
        twiddles: Box<SharedMetalBuffer>,
    },

    /// Prime length using GPU Bluestein over a 7-smooth inner plan.
    Bluestein {
        fft_len: usize,
        chirp: Box<SharedMetalBuffer>,
        kernel_fft_scaled: Box<SharedMetalBuffer>,
        inner: Box<MetalFftPlan<S>>,
    },
}

/// Apple Silicon Metal GPU 1D & batched complex FFT plan for any length `N >= 1`.
///
/// Generic over [`MetalScalar`]:
/// - `MetalFftPlan<f32>`: native single-precision FP32 (`Complex32`).
/// - `MetalFftPlan<f64>`: ~48-bit Knuth/Dekker double-single (`Complex64`, `< 1e-11` vs CPU `f64`).
///
/// Execution strategy (all within a single `MTLCommandBuffer`):
/// - Power-of-two `N <= 1024`: single-pass bank-conflict-padded threadgroup-SRAM radix-2.
/// - Small 7-smooth `N <= 1024` (`f32`) / `N <= 512` (`f64`): single-pass mixed-radix SRAM (zero global scratch).
/// - Large 7-smooth: Stockham mixed-radix `(8, 4, 2, 3, 5, 7)`.
/// - Non-7-smooth composites: GPU 4-step Cooley–Tukey split isolating smooth and prime factors.
/// - Primes `>= 11`: GPU Bluestein over the smallest 7-smooth length `>= 2*N - 1`.
///
/// ```rust
/// use furrier_core::Complex64;
/// use furrier_metal::{MetalContext, MetalFftPlan, MetalWorkspace};
///
/// if MetalContext::global().is_some() {
///     let plan = MetalFftPlan::<f64>::new(64).unwrap();
///     let mut ws = MetalWorkspace::new().unwrap();
///     let mut data = vec![Complex64::new(1.0, 0.0); 64];
///     plan.forward_in_place_with(&mut data, &mut ws).unwrap();
///     assert!((data[0].re - 64.0).abs() < 1e-10);
/// }
/// ```
pub struct MetalFftPlan<S: MetalScalar> {
    /// Declared FIRST so cached hardware ICBs drop before plan-owned constant GPU buffers.
    pub(super) icb_cache: PlanIcbCache,
    pub(super) len: usize,
    pub(super) ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    kind: PlanKind<S>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalFftPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let strategy = match &self.kind {
            PlanKind::Trivial => "Trivial",
            PlanKind::TgRadix2 { .. } => "TgRadix2",
            PlanKind::TgHighRadix { .. } => "TgHighRadix",
            PlanKind::TgMixed { .. } => "TgMixed",
            PlanKind::Stockham { .. } => "Stockham",
            PlanKind::FourStep { .. } => "FourStep",
            PlanKind::Bluestein { .. } => "Bluestein",
        };

        f.debug_struct("MetalFftPlan")
            .field("scalar", &S::LABEL)
            .field("len", &self.len)
            .field("strategy", &strategy)
            .finish()
    }
}

impl<S: MetalScalar> MetalFftPlan<S> {
    /// Construct a GPU FFT plan for length `len >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `len == 0` or internal size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `len` (or an internal Bluestein FFT length) exceeds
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
                kind: PlanKind::Trivial,
                _scalar: PhantomData,
            });
        }

        // Single-pass register-blocked radix-4/8 XOR-swizzled SRAM kernel for power-of-two
        // `128 <= N <= 4096` (FP32) / `<= 2048` (double-single), keeping >= 32 threads/TG
        // (full Apple Silicon SIMDgroup occupancy) with zero global scratch.
        if (128..=S::TG_HIGH_RADIX_MAX_LEN).contains(&len)
            && let Some((log2_n, radices, num_stages)) = factor_high_radix_pow2(len, !S::IS_DS)
        {
            let host_tw: Vec<(f64, f64)> = (0..len).map(|k| twiddle_f64(k, len)).collect();
            let twiddles = Box::new(S::alloc_complex_table(ctx, &host_tw)?);

            return Ok(Self {
                icb_cache: PlanIcbCache::new(),
                len,
                ctx,
                kernels,
                kind: PlanKind::TgHighRadix {
                    log2_n,
                    radices,
                    num_stages,
                    twiddles,
                },
                _scalar: PhantomData,
            });
        }

        // Fast single-pass bank-conflict-padded SRAM kernel for small power-of-two lengths (2..=64
        // batched >= 128 threads/TG, or fallback up to 1024).
        let tg_r2_pipe = S::pipe_tg_radix2(kernels);
        if len.is_power_of_two()
            && len <= 1024
            && (len / 2) <= tg_r2_pipe.max_threads_per_threadgroup()
        {
            let log2_n = len.trailing_zeros();
            let mut host_tw = vec![(1.0_f64, 0.0_f64); len];

            for stage in 0..log2_n {
                let half = 1usize << stage;
                let step = half << 1;
                for j in 0..half {
                    host_tw[half + j] = twiddle_f64(j, step);
                }
            }

            let twiddles = Box::new(S::alloc_complex_table(ctx, &host_tw)?);

            return Ok(Self {
                icb_cache: PlanIcbCache::new(),
                len,
                ctx,
                kernels,
                kind: PlanKind::TgRadix2 { log2_n, twiddles },
                _scalar: PhantomData,
            });
        }

        if let Some(radices) = factor_7_smooth(len) {
            let mut stages = Vec::with_capacity(radices.len());
            let mut host_tw: Vec<(f64, f64)> = Vec::new();
            let mut m = 1usize;

            for radix in radices {
                let r = radix.factor();
                let rm = r * m;
                let q = len / rm;
                let tw_offset = host_tw.len();

                for j in 0..m {
                    for t in 1..r {
                        host_tw.push(twiddle_f64(t * j, rm));
                    }
                }

                stages.push(GpuStage {
                    radix,
                    m,
                    q,
                    tw_offset,
                });
                m = rm;
            }

            let twiddles = Box::new(S::alloc_complex_table(ctx, &host_tw)?);
            let kind = if len <= S::TG_MIXED_MAX_LEN && stages.len() <= MAX_TG_MIXED_STAGES {
                PlanKind::TgMixed { stages, twiddles }
            } else {
                PlanKind::Stockham { stages, twiddles }
            };

            return Ok(Self {
                icb_cache: PlanIcbCache::new(),
                len,
                ctx,
                kernels,
                kind,
                _scalar: PhantomData,
            });
        }

        // Non-7-smooth composite: GPU 4-step Cooley–Tukey avoiding oversized Bluestein.
        if let Some((n1, n2)) = split_composite(len) {
            let plan1 = Box::new(Self::new(n1)?);
            let plan2 = Box::new(Self::new(n2)?);

            let mut host_tw = Vec::with_capacity(len);
            for i2 in 0..n2 {
                for k1 in 0..n1 {
                    host_tw.push(twiddle_f64(i2 * k1, len));
                }
            }

            let twiddles = Box::new(S::alloc_complex_table(ctx, &host_tw)?);

            return Ok(Self {
                icb_cache: PlanIcbCache::new(),
                len,
                ctx,
                kernels,
                kind: PlanKind::FourStep {
                    n1,
                    n2,
                    plan1,
                    plan2,
                    twiddles,
                },
                _scalar: PhantomData,
            });
        }

        // Prime >= 11: GPU Bluestein over smallest 7-smooth length >= 2*len - 1.
        let min_conv = len
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;
        let fft_len = next_fast_len(min_conv);

        if fft_len < min_conv || fft_len == usize::MAX {
            return Err(FftError::SizeOverflow.into());
        }

        let _ = to_u32(fft_len)?;
        let inner = Box::new(Self::new(fft_len)?);

        let chirp_host: Vec<(f64, f64)> = (0..len).map(|i| bluestein_chirp_f64(i, len)).collect();
        let chirp = Box::new(S::alloc_complex_table(ctx, &chirp_host)?);

        // Compute kernel FFT in f64 on CPU once at plan time for maximal accuracy.
        let cpu_inner = furrier_core::FftPlan::<f64>::new(fft_len)?;
        let mut kernel_c64 = vec![Complex64::new(0.0, 0.0); fft_len];
        kernel_c64[0] = Complex64::new(1.0, 0.0);

        for m in 1..len {
            let (re, im) = chirp_host[m];
            let c = Complex64::new(re, -im);
            kernel_c64[m] = c;
            kernel_c64[fft_len - m] = c;
        }

        cpu_inner.forward_in_place(&mut kernel_c64)?;

        let inv_m = 1.0 / (fft_len as f64);
        let kernel_host: Vec<(f64, f64)> = kernel_c64
            .iter()
            .map(|z| (z.re * inv_m, z.im * inv_m))
            .collect();
        let kernel_fft_scaled = Box::new(S::alloc_complex_table(ctx, &kernel_host)?);

        Ok(Self {
            icb_cache: PlanIcbCache::new(),
            len,
            ctx,
            kernels,
            kind: PlanKind::Bluestein {
                fft_len,
                chirp,
                kernel_fft_scaled,
                inner,
            },
            _scalar: PhantomData,
        })
    }

    /// Returns `true` when this plan executes via a hardware Metal Indirect Command Buffer
    /// (`MTLIndirectCommandBuffer`) with 256-byte-aligned uniform-slab parameter bindings.
    #[must_use]
    #[inline]
    pub fn uses_indirect_command_buffer(&self) -> bool {
        self.icb_cache.uses_indirect_command_buffer(self.kernels)
    }

    /// Transform length `N`.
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

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 {
            return Ok(0);
        }

        match &self.kind {
            PlanKind::Trivial
            | PlanKind::TgRadix2 { .. }
            | PlanKind::TgHighRadix { .. }
            | PlanKind::TgMixed { .. } => Ok(0),

            PlanKind::Stockham { .. } => {
                let raw = batch
                    .checked_mul(self.len)
                    .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
                    .ok_or(FftError::SizeOverflow)?;

                checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow.into())
            }

            PlanKind::FourStep {
                n1,
                n2,
                plan1,
                plan2,
                ..
            } => {
                let raw = batch
                    .checked_mul(self.len)
                    .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
                    .ok_or(FftError::SizeOverflow)?;
                let trans =
                    checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;

                let b1 = batch.checked_mul(*n2).ok_or(FftError::SizeOverflow)?;
                let b2 = batch.checked_mul(*n1).ok_or(FftError::SizeOverflow)?;
                let inner = plan1
                    .checked_scratch_bytes(b1)?
                    .max(plan2.checked_scratch_bytes(b2)?);

                trans
                    .checked_add(inner)
                    .ok_or(FftError::SizeOverflow.into())
            }

            PlanKind::Bluestein { fft_len, inner, .. } => {
                let raw = batch
                    .checked_mul(*fft_len)
                    .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
                    .ok_or(FftError::SizeOverflow)?;
                let padded =
                    checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_bytes = inner.checked_scratch_bytes(batch)?;

                padded
                    .checked_add(inner_bytes)
                    .ok_or(FftError::SizeOverflow.into())
            }
        }
    }

    /// Required scratch buffer size in bytes for executing a batch of `batch` transforms.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Encode this plan's passes on `data_buf` (starting at `data_offset`) using `scratch_buf`
    /// (starting at `scratch_offset`) into `rec`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_passes<'b>(
        &'b self,
        data_buf: GraphBuffer<'b>,
        data_offset: usize,
        scratch_buf: Option<GraphBuffer<'b>>,
        scratch_offset: usize,
        batch: usize,
        inverse: bool,
        scale: [f32; 2],
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let n_u32 = to_u32(self.len)?;
        let batch_u32 = to_u32(batch)?;
        let inv_u32 = u32::from(inverse);
        let total = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        let total_u32 = to_u32(total)?;
        let need_scale = !S::is_unit_scale(scale);

        match &self.kind {
            PlanKind::Trivial => {
                if need_scale {
                    rec.push_1d(
                        S::pipe_scale_copy(self.kernels),
                        &[
                            PassBufferBinding::with_offset(0, data_buf, data_offset),
                            PassBufferBinding::with_offset(1, data_buf, data_offset),
                        ],
                        2,
                        ParamBox::ScaleCopy(ScaleCopyParams {
                            count: total_u32,
                            scale_hi: scale[0],
                            scale_lo: scale[1],
                            _pad: 0,
                        }),
                        total,
                    );
                }
            }

            PlanKind::TgRadix2 { log2_n, twiddles } => {
                if self.len <= 64 {
                    let threads_per_fft = self.len / 2;
                    let ffts_per_tg = 128 / threads_per_fft;
                    let tg_size = 128usize;
                    let grid_tgs = batch.div_ceil(ffts_per_tg);
                    let shared_bytes = S::tg_radix2_batched_sram_bytes(self.len, ffts_per_tg);

                    rec.push_threadgroups(
                        S::pipe_tg_radix2_batched(self.kernels),
                        &[
                            PassBufferBinding::with_offset(0, data_buf, data_offset),
                            PassBufferBinding::new(1, twiddles.as_ref()),
                        ],
                        2,
                        ParamBox::TgRadix2Batched(TgRadix2BatchedParams {
                            n: n_u32,
                            log2_n: *log2_n,
                            inverse: inv_u32,
                            batch: batch_u32,
                            ffts_per_tg: ffts_per_tg as u32,
                            _pad0: 0,
                            scale_hi: scale[0],
                            scale_lo: scale[1],
                        }),
                        Some((0, shared_bytes)),
                        MtlSize::new_1d(grid_tgs),
                        MtlSize::new_1d(tg_size),
                    );
                } else {
                    let shared_bytes = S::tg_radix2_sram_bytes(self.len);

                    rec.push_threadgroups(
                        S::pipe_tg_radix2(self.kernels),
                        &[
                            PassBufferBinding::with_offset(0, data_buf, data_offset),
                            PassBufferBinding::new(1, twiddles.as_ref()),
                        ],
                        2,
                        S::tg_radix2_param(n_u32, *log2_n, inv_u32, scale),
                        Some((0, shared_bytes)),
                        MtlSize::new_1d(batch),
                        MtlSize::new_1d(self.len / 2),
                    );
                }
            }

            PlanKind::TgHighRadix {
                log2_n,
                radices,
                num_stages,
                twiddles,
            } => {
                let pipe = S::pipe_tg_high_radix(self.kernels);
                let shared_bytes = S::tg_high_radix_sram_bytes(self.len);
                let tg_size = high_radix_tg_size(self.len, radices, *num_stages, pipe);

                rec.push_threadgroups(
                    pipe,
                    &[
                        PassBufferBinding::with_offset(0, data_buf, data_offset),
                        PassBufferBinding::new(1, twiddles.as_ref()),
                    ],
                    2,
                    ParamBox::TgHighRadix(TgHighRadixParams {
                        n: n_u32,
                        log2_n: *log2_n,
                        num_stages: *num_stages as u32,
                        inverse: inv_u32,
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

            PlanKind::TgMixed { stages, twiddles } => {
                let mut radices = [0u32; MAX_TG_MIXED_STAGES];
                let mut ms = [0u32; MAX_TG_MIXED_STAGES];
                let mut qs = [0u32; MAX_TG_MIXED_STAGES];
                let mut tw_offsets = [0u32; MAX_TG_MIXED_STAGES];

                for (i, st) in stages.iter().enumerate() {
                    radices[i] = st.radix.factor() as u32;
                    ms[i] = to_u32(st.m)?;
                    qs[i] = to_u32(st.q)?;
                    tw_offsets[i] = to_u32(st.tw_offset)?;
                }

                if self.len <= 64 {
                    let pipe = S::pipe_tg_mixed_batched(self.kernels);
                    let ffts_per_tg = 128usize.div_ceil(self.len).max(2);
                    let tg_size = ffts_per_tg * self.len;
                    let grid_tgs = batch.div_ceil(ffts_per_tg);
                    let sram_stride = S::tg_mixed_sram_stride(self.len);
                    let shared_bytes = S::tg_mixed_batched_sram_bytes(self.len, ffts_per_tg);

                    rec.push_threadgroups(
                        pipe,
                        &[
                            PassBufferBinding::with_offset(0, data_buf, data_offset),
                            PassBufferBinding::new(1, twiddles.as_ref()),
                        ],
                        2,
                        ParamBox::TgMixed(TgMixedParams {
                            n: n_u32,
                            num_stages: stages.len() as u32,
                            inverse: inv_u32,
                            batch: batch_u32,
                            scale_hi: scale[0],
                            scale_lo: scale[1],
                            ffts_per_tg: ffts_per_tg as u32,
                            sram_stride: sram_stride as u32,
                            radices,
                            ms,
                            qs,
                            tw_offsets,
                        }),
                        Some((0, shared_bytes)),
                        MtlSize::new_1d(grid_tgs),
                        MtlSize::new_1d(tg_size),
                    );
                } else {
                    let pipe = S::pipe_tg_mixed(self.kernels);
                    let tg_size = self
                        .len
                        .min(pipe.max_threads_per_threadgroup())
                        .clamp(1, 256);
                    let shared_bytes = S::tg_mixed_sram_bytes(self.len);

                    rec.push_threadgroups(
                        pipe,
                        &[
                            PassBufferBinding::with_offset(0, data_buf, data_offset),
                            PassBufferBinding::new(1, twiddles.as_ref()),
                        ],
                        2,
                        ParamBox::TgMixed(TgMixedParams {
                            n: n_u32,
                            num_stages: stages.len() as u32,
                            inverse: inv_u32,
                            batch: batch_u32,
                            scale_hi: scale[0],
                            scale_lo: scale[1],
                            ffts_per_tg: 1,
                            sram_stride: 0,
                            radices,
                            ms,
                            qs,
                            tw_offsets,
                        }),
                        Some((0, shared_bytes)),
                        MtlSize::new_1d(batch),
                        MtlSize::new_1d(tg_size),
                    );
                }
            }

            PlanKind::Stockham { stages, twiddles } => {
                let scratch = scratch_buf.ok_or_else(|| MetalError::InvalidArgument {
                    message: "Stockham GPU FFT requires a scratch buffer".into(),
                })?;

                let mut in_data = true;
                for st in stages {
                    let (src_b, src_off, dst_b, dst_off) = if in_data {
                        (data_buf, data_offset, scratch, scratch_offset)
                    } else {
                        (scratch, scratch_offset, data_buf, data_offset)
                    };

                    let pipe = S::pipe_stockham(self.kernels, st.radix);
                    let threads = batch * (self.len / st.radix.factor());

                    rec.push_1d(
                        pipe,
                        &[
                            PassBufferBinding::with_offset(0, src_b, src_off),
                            PassBufferBinding::with_offset(1, dst_b, dst_off),
                            PassBufferBinding::new(2, twiddles.as_ref()),
                        ],
                        3,
                        ParamBox::Stockham(StockhamParams {
                            n: n_u32,
                            m: to_u32(st.m)?,
                            q: to_u32(st.q)?,
                            batch: batch_u32,
                            tw_offset: to_u32(st.tw_offset)?,
                            inverse: inv_u32,
                            _pad0: 0,
                            _pad1: 0,
                        }),
                        threads,
                    );

                    in_data = !in_data;
                }

                if !in_data || need_scale {
                    let (src_b, src_off) = if in_data {
                        (data_buf, data_offset)
                    } else {
                        (scratch, scratch_offset)
                    };

                    rec.push_1d(
                        S::pipe_scale_copy(self.kernels),
                        &[
                            PassBufferBinding::with_offset(0, src_b, src_off),
                            PassBufferBinding::with_offset(1, data_buf, data_offset),
                        ],
                        2,
                        ParamBox::ScaleCopy(ScaleCopyParams {
                            count: total_u32,
                            scale_hi: scale[0],
                            scale_lo: scale[1],
                            _pad: 0,
                        }),
                        total,
                    );
                }
            }

            PlanKind::FourStep {
                n1,
                n2,
                plan1,
                plan2,
                twiddles,
            } => {
                let scratch = scratch_buf.ok_or_else(|| MetalError::InvalidArgument {
                    message: "FourStep GPU FFT requires a scratch buffer".into(),
                })?;

                let raw = total
                    .checked_mul(S::COMPLEX_BYTES)
                    .ok_or(FftError::SizeOverflow)?;
                let trans_bytes =
                    checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_off = scratch_offset
                    .checked_add(trans_bytes)
                    .ok_or(FftError::SizeOverflow)?;
                let b1 = batch.checked_mul(*n2).ok_or(FftError::SizeOverflow)?;
                let b2 = batch.checked_mul(*n1).ok_or(FftError::SizeOverflow)?;
                let inner_need = plan1
                    .checked_scratch_bytes(b1)?
                    .max(plan2.checked_scratch_bytes(b2)?);
                let inner_buf = (inner_need > 0).then_some(scratch);
                let trans_pipe = S::pipe_transpose_2d(self.kernels);

                // 1. Transpose `n1 x n2 -> n2 x n1` into `scratch[scratch_offset..]`
                encode_transpose(
                    trans_pipe,
                    data_buf,
                    data_offset,
                    scratch,
                    scratch_offset,
                    *n1,
                    *n2,
                    batch,
                    rec,
                )?;

                // 2. Transform `batch * n2` rows of length `n1`
                plan1.encode_passes(
                    scratch,
                    scratch_offset,
                    inner_buf,
                    inner_off,
                    b1,
                    inverse,
                    S::ONE_SCALE,
                    rec,
                )?;

                // 3. Inter-factor twiddles in place on `scratch[scratch_offset..]`
                rec.push_1d(
                    S::pipe_four_step_twiddle(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, scratch, scratch_offset),
                        PassBufferBinding::new(1, twiddles.as_ref()),
                    ],
                    2,
                    ParamBox::FourStepTwiddle(FourStepTwiddleParams {
                        total: total_u32,
                        mat_len: n_u32,
                        inverse: inv_u32,
                        _pad0: 0,
                    }),
                    total,
                );

                // 4. Transpose `n2 x n1 -> n1 x n2` back into `data_buf`
                encode_transpose(
                    trans_pipe,
                    scratch,
                    scratch_offset,
                    data_buf,
                    data_offset,
                    *n2,
                    *n1,
                    batch,
                    rec,
                )?;

                // 5. Transform `batch * n1` rows of length `n2` (fusing output `scale`)
                plan2.encode_passes(
                    data_buf,
                    data_offset,
                    inner_buf,
                    inner_off,
                    b2,
                    inverse,
                    scale,
                    rec,
                )?;

                // 6. Final transpose `n1 x n2 -> n2 x n1` into `scratch` and copy back to `data_buf`
                encode_transpose(
                    trans_pipe,
                    data_buf,
                    data_offset,
                    scratch,
                    scratch_offset,
                    *n1,
                    *n2,
                    batch,
                    rec,
                )?;

                rec.push_1d(
                    S::pipe_scale_copy(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, scratch, scratch_offset),
                        PassBufferBinding::with_offset(1, data_buf, data_offset),
                    ],
                    2,
                    ParamBox::ScaleCopy(ScaleCopyParams {
                        count: total_u32,
                        scale_hi: 1.0,
                        scale_lo: 0.0,
                        _pad: 0,
                    }),
                    total,
                );
            }

            PlanKind::Bluestein {
                fft_len,
                chirp,
                kernel_fft_scaled,
                inner,
            } => {
                let scratch = scratch_buf.ok_or_else(|| MetalError::InvalidArgument {
                    message: "Bluestein GPU FFT requires a scratch buffer".into(),
                })?;

                let m_u32 = to_u32(*fft_len)?;
                let total_m = batch.checked_mul(*fft_len).ok_or(FftError::SizeOverflow)?;
                let _ = to_u32(total_m)?;
                let padded_raw = total_m
                    .checked_mul(S::COMPLEX_BYTES)
                    .ok_or(FftError::SizeOverflow)?;
                let padded_bytes =
                    checked_align_up(padded_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_scratch_offset = scratch_offset
                    .checked_add(padded_bytes)
                    .ok_or(FftError::SizeOverflow)?;
                let inner_buf = (inner.checked_scratch_bytes(batch)? > 0).then_some(scratch);

                rec.push_1d(
                    S::pipe_bluestein_prep(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, data_buf, data_offset),
                        PassBufferBinding::with_offset(1, scratch, scratch_offset),
                        PassBufferBinding::new(2, chirp.as_ref()),
                    ],
                    3,
                    ParamBox::Bluestein(BluesteinParams {
                        n: n_u32,
                        m: m_u32,
                        batch: batch_u32,
                        inverse: inv_u32,
                        scale_hi: 1.0,
                        scale_lo: 0.0,
                        _pad0: 0,
                        _pad1: 0,
                    }),
                    total_m,
                );

                inner.encode_passes(
                    scratch,
                    scratch_offset,
                    inner_buf,
                    inner_scratch_offset,
                    batch,
                    false,
                    S::ONE_SCALE,
                    rec,
                )?;

                rec.push_1d(
                    S::pipe_bluestein_mul(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, scratch, scratch_offset),
                        PassBufferBinding::new(1, kernel_fft_scaled.as_ref()),
                    ],
                    2,
                    ParamBox::Bluestein(BluesteinParams {
                        n: n_u32,
                        m: m_u32,
                        batch: batch_u32,
                        inverse: 0,
                        scale_hi: 1.0,
                        scale_lo: 0.0,
                        _pad0: 0,
                        _pad1: 0,
                    }),
                    total_m,
                );

                inner.encode_passes(
                    scratch,
                    scratch_offset,
                    inner_buf,
                    inner_scratch_offset,
                    batch,
                    true,
                    S::ONE_SCALE,
                    rec,
                )?;

                rec.push_1d(
                    S::pipe_bluestein_finish(self.kernels),
                    &[
                        PassBufferBinding::with_offset(0, scratch, scratch_offset),
                        PassBufferBinding::with_offset(1, data_buf, data_offset),
                        PassBufferBinding::new(2, chirp.as_ref()),
                    ],
                    3,
                    ParamBox::Bluestein(BluesteinParams {
                        n: n_u32,
                        m: m_u32,
                        batch: batch_u32,
                        inverse: inv_u32,
                        scale_hi: scale[0],
                        scale_lo: scale[1],
                        _pad0: 0,
                        _pad1: 0,
                    }),
                    total,
                );
            }
        }

        Ok(())
    }
}
