//! Generic 1D & batched GPU FFT plan (`MetalFftPlan<f32>` for FP32, `MetalFftPlan<f64>` for
//! ~48-bit double-single).

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;
use std::mem::MaybeUninit;

use broomstick_complex::{Complex, Complex64};
use broomstick_core::Float;
use furrier_core::{Direction, FftError, Normalization, next_fast_len};
use gemmstone_metal::{
    MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec, MetalError,
    MetalPipeline, MtlSize, SharedMetalBuffer,
};

use crate::MetalFftError;
use crate::graph::MetalFftGraph;
use crate::msl::{
    BluesteinParams, CmulBroadcastParams, DctParams, FourStepTwiddleParams, MAX_TG_MIXED_STAGES,
    MetalFftKernels, RfftParams, ScaleCopyParams, StftFrameParams, StockhamParams, TgMixedParams,
    TgRadix2DsParams, TgRadix2Params, TorusParams, TransposeParams, WelchAccumParams,
};
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

/// Metal buffer sub-slice alignment (256 bytes satisfies all Apple GPU constant/device rules).
pub(crate) const SUB_BUFFER_ALIGN: usize = 256;

#[inline]
pub(crate) fn checked_align_up(bytes: usize, align: usize) -> Option<usize> {
    bytes.checked_add(align - 1).map(|v| (v / align) * align)
}

#[inline]
pub(crate) fn to_u32(v: usize) -> Result<u32, MetalFftError> {
    u32::try_from(v).map_err(|_| MetalFftError::ExceedsGpuLimit)
}

pub(crate) enum ParamBox {
    TgRadix2(TgRadix2Params),
    TgRadix2Ds(TgRadix2DsParams),
    TgMixed(TgMixedParams),
    Stockham(StockhamParams),
    FourStepTwiddle(FourStepTwiddleParams),
    ScaleCopy(ScaleCopyParams),
    Bluestein(BluesteinParams),
    Rfft(RfftParams),
    Transpose(TransposeParams),
    Dct(DctParams),
    CmulBroadcast(CmulBroadcastParams),
    StftFrame(StftFrameParams),
    WelchAccum(WelchAccumParams),
    Torus(TorusParams),
}

/// Inline stack-stored buffer bindings (up to 4 per dispatch) eliminating per-pass `Vec` allocations.
pub(crate) struct InlineBindings<'b> {
    items: [MaybeUninit<MetalBufferBinding<'b>>; 4],
    len: usize,
}

impl<'b> InlineBindings<'b> {
    #[inline]
    pub fn from_slice(slice: &[MetalBufferBinding<'b>]) -> Self {
        assert!(slice.len() <= 4);

        let mut items = [const { MaybeUninit::uninit() }; 4];
        for (dst, &src) in items.iter_mut().zip(slice.iter()) {
            dst.write(src);
        }

        Self {
            items,
            len: slice.len(),
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[MetalBufferBinding<'b>] {
        // SAFETY: `0..self.len` were initialized in `from_slice` and `MaybeUninit<T>` matches `T`.
        unsafe { std::slice::from_raw_parts(self.items.as_ptr().cast(), self.len) }
    }
}

struct RecordedPass<'b> {
    pipeline: &'static MetalPipeline,
    buffers: InlineBindings<'b>,
    param_index: usize,
    param: ParamBox,
    tg_mem: [(usize, usize); 1],
    tg_mem_len: usize,
    dispatch_by_tg: bool,
    grid: MtlSize,
    threadgroup: MtlSize,
}

/// Collects compute passes across 1D/RFFT/2D/4-step/Bluestein stages for single-`MTLCommandBuffer` dispatch.
pub(crate) struct PassRecorder<'b> {
    passes: Vec<RecordedPass<'b>>,
}

impl<'b> PassRecorder<'b> {
    pub fn new() -> Self {
        Self {
            passes: Vec::with_capacity(16),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.passes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.passes.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.passes.clear();
    }

    pub fn push_1d(
        &mut self,
        pipeline: &'static MetalPipeline,
        buffers: &[MetalBufferBinding<'b>],
        param_index: usize,
        param: ParamBox,
        total_threads: usize,
    ) {
        if total_threads == 0 {
            return;
        }

        let tg = pipeline.recommended_1d_threadgroup(total_threads);

        self.passes.push(RecordedPass {
            pipeline,
            buffers: InlineBindings::from_slice(buffers),
            param_index,
            param,
            tg_mem: [(0, 0)],
            tg_mem_len: 0,
            dispatch_by_tg: false,
            grid: MtlSize::new_1d(total_threads),
            threadgroup: MtlSize::new_1d(tg.max(1)),
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_threadgroups(
        &mut self,
        pipeline: &'static MetalPipeline,
        buffers: &[MetalBufferBinding<'b>],
        param_index: usize,
        param: ParamBox,
        tg_mem: Option<(usize, usize)>,
        grid: MtlSize,
        threadgroup: MtlSize,
    ) {
        let (tg_arr, tg_len) = match tg_mem {
            Some(entry) => ([entry], 1),
            None => ([(0, 0)], 0),
        };

        self.passes.push(RecordedPass {
            pipeline,
            buffers: InlineBindings::from_slice(buffers),
            param_index,
            param,
            tg_mem: tg_arr,
            tg_mem_len: tg_len,
            dispatch_by_tg: true,
            grid,
            threadgroup,
        });
    }

    /// Execute all recorded passes in one Metal command buffer.
    ///
    /// # Safety
    ///
    /// Caller must ensure every recorded pass binds valid in-bounds buffers and that
    /// no live CPU slices alias GPU-written buffers during execution.
    pub unsafe fn execute(&self, ctx: &MetalContext) -> Result<(), MetalError> {
        if self.passes.is_empty() {
            return Ok(());
        }

        let bytes_list: Vec<[MetalBytesBinding<'_>; 1]> = self
            .passes
            .iter()
            .map(|pass| {
                let b = match &pass.param {
                    ParamBox::TgRadix2(p) => MetalBytesBinding::from_pod(pass.param_index, p),
                    ParamBox::TgRadix2Ds(p) => MetalBytesBinding::from_pod(pass.param_index, p),
                    ParamBox::TgMixed(p) => MetalBytesBinding::from_pod(pass.param_index, p),
                    ParamBox::Stockham(p) => MetalBytesBinding::from_pod(pass.param_index, p),
                    ParamBox::FourStepTwiddle(p) => {
                        MetalBytesBinding::from_pod(pass.param_index, p)
                    }
                    ParamBox::ScaleCopy(p) => MetalBytesBinding::from_pod(pass.param_index, p),
                    ParamBox::Bluestein(p) => MetalBytesBinding::from_pod(pass.param_index, p),
                    ParamBox::Rfft(p) => MetalBytesBinding::from_pod(pass.param_index, p),
                    ParamBox::Transpose(p) => MetalBytesBinding::from_pod(pass.param_index, p),
                    ParamBox::Dct(p) => MetalBytesBinding::from_pod(pass.param_index, p),
                    ParamBox::CmulBroadcast(p) => MetalBytesBinding::from_pod(pass.param_index, p),
                    ParamBox::StftFrame(p) => MetalBytesBinding::from_pod(pass.param_index, p),
                    ParamBox::WelchAccum(p) => MetalBytesBinding::from_pod(pass.param_index, p),
                    ParamBox::Torus(p) => MetalBytesBinding::from_pod(pass.param_index, p),
                };
                [b]
            })
            .collect();

        let specs: Vec<MetalDispatchSpec<'_>> = self
            .passes
            .iter()
            .zip(bytes_list.iter())
            .map(|(pass, bytes)| MetalDispatchSpec {
                pipeline: pass.pipeline,
                buffers: pass.buffers.as_slice(),
                bytes,
                threadgroup_mem: &pass.tg_mem[..pass.tg_mem_len],
                dispatch_by_threadgroups: pass.dispatch_by_tg,
                grid: pass.grid,
                threadgroup: pass.threadgroup,
            })
            .collect();

        // SAFETY: Upheld by caller.
        unsafe { ctx.execute_batch(&specs) }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_transpose<'b>(
    pipeline: &'static MetalPipeline,
    src: &'b SharedMetalBuffer,
    src_offset: usize,
    dst: &'b SharedMetalBuffer,
    dst_offset: usize,
    rows: usize,
    cols: usize,
    batch: usize,
    rec: &mut PassRecorder<'b>,
) -> Result<(), MetalFftError> {
    let r_u32 = to_u32(rows)?;
    let c_u32 = to_u32(cols)?;
    let b_u32 = to_u32(batch)?;
    let total = batch
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(cols))
        .ok_or(FftError::SizeOverflow)?;
    let _ = to_u32(total)?;

    let gx = cols.div_ceil(16);
    let gy = rows.div_ceil(16);

    rec.push_threadgroups(
        pipeline,
        &[
            MetalBufferBinding::with_offset(0, src, src_offset),
            MetalBufferBinding::with_offset(1, dst, dst_offset),
        ],
        2,
        ParamBox::Transpose(TransposeParams {
            rows: r_u32,
            cols: c_u32,
            batch: b_u32,
            _pad: 0,
        }),
        None,
        MtlSize {
            width: gx,
            height: gy,
            depth: batch,
        },
        MtlSize::new_2d(16, 16),
    );

    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum GpuRadix {
    R2,
    R3,
    R4,
    R5,
    R7,
    R8,
}

impl GpuRadix {
    #[inline]
    pub(crate) const fn factor(self) -> usize {
        match self {
            Self::R2 => 2,
            Self::R3 => 3,
            Self::R4 => 4,
            Self::R5 => 5,
            Self::R7 => 7,
            Self::R8 => 8,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct GpuStage {
    radix: GpuRadix,
    m: usize,
    q: usize,
    tw_offset: usize,
}

fn factor_7_smooth(mut n: usize) -> Option<Vec<GpuRadix>> {
    let mut out = Vec::new();

    while n.is_multiple_of(7) {
        out.push(GpuRadix::R7);
        n /= 7;
    }

    while n.is_multiple_of(5) {
        out.push(GpuRadix::R5);
        n /= 5;
    }

    while n.is_multiple_of(3) {
        out.push(GpuRadix::R3);
        n /= 3;
    }

    let mut pow2 = 0usize;
    while n.is_multiple_of(2) {
        pow2 += 1;
        n /= 2;
    }

    if n != 1 {
        return None;
    }

    match pow2 {
        0 => {}
        1 => out.push(GpuRadix::R2),
        2 => out.push(GpuRadix::R4),
        k => {
            let (r8_count, r4_count) = match k % 3 {
                0 => (k / 3, 0),
                1 => ((k - 4) / 3, 2),
                _ => ((k - 2) / 3, 1),
            };

            for _ in 0..r8_count {
                out.push(GpuRadix::R8);
            }

            for _ in 0..r4_count {
                out.push(GpuRadix::R4);
            }
        }
    }

    Some(out)
}

/// Split a non-7-smooth composite `n` into `(n1, n2)` (`n1 > 1`, `n2 > 1`, `n1 * n2 == n`).
/// Returns `None` if `n` is prime (or 7-smooth).
fn split_composite(n: usize) -> Option<(usize, usize)> {
    let mut smooth = 1usize;
    let mut rem = n;

    for f in [2usize, 3, 5, 7] {
        while rem.is_multiple_of(f) {
            smooth *= f;
            rem /= f;
        }
    }

    if smooth > 1 && rem > 1 {
        return Some((smooth, rem));
    }

    let mut d = 11usize;
    while d * d <= n {
        if n.is_multiple_of(d) {
            return Some((d, n / d));
        }

        d += 2;
    }

    None
}

#[inline]
fn twiddle_f64(k: usize, m: usize) -> (f64, f64) {
    let angle_pi = (2.0 * ((k % m) as f64)) / (m as f64);
    let (s, c) = angle_pi.sin_cos_pi();
    (c, -s)
}

#[inline]
fn bluestein_chirp_f64(n: usize, len: usize) -> (f64, f64) {
    let two_n = 2u128 * (len as u128);
    let sq_mod = ((n as u128) * (n as u128)) % two_n;
    let angle_pi = (sq_mod as f64) / (len as f64);
    let (s, c) = angle_pi.sin_cos_pi();
    (c, -s)
}

enum PlanKind<S: MetalScalar> {
    Trivial,

    /// Power-of-two `2 <= N <= 1024`: single-pass bank-conflict-padded SRAM radix-2.
    TgRadix2 {
        log2_n: u32,
        twiddles: SharedMetalBuffer,
    },

    /// Non-power-of-two 7-smooth length fitting in threadgroup SRAM (zero global scratch).
    TgMixed {
        stages: Vec<GpuStage>,
        twiddles: SharedMetalBuffer,
    },

    /// Large 7-smooth length using multi-stage Stockham `(8, 4, 2, 3, 5, 7)`.
    Stockham {
        stages: Vec<GpuStage>,
        twiddles: SharedMetalBuffer,
    },

    /// Non-7-smooth composite length using GPU 4-step Cooley–Tukey decomposition.
    FourStep {
        n1: usize,
        n2: usize,
        plan1: Box<MetalFftPlan<S>>,
        plan2: Box<MetalFftPlan<S>>,
        twiddles: SharedMetalBuffer,
    },

    /// Prime length using GPU Bluestein over a 7-smooth inner plan.
    Bluestein {
        fft_len: usize,
        chirp: SharedMetalBuffer,
        kernel_fft_scaled: SharedMetalBuffer,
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
    len: usize,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    kind: PlanKind<S>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalFftPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let strategy = match &self.kind {
            PlanKind::Trivial => "Trivial",
            PlanKind::TgRadix2 { .. } => "TgRadix2",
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
    pub fn new(len: usize) -> Result<Self, MetalFftError> {
        if len == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let _ = to_u32(len)?;
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;

        if len == 1 {
            return Ok(Self {
                len,
                ctx,
                kernels,
                kind: PlanKind::Trivial,
                _scalar: PhantomData,
            });
        }

        // Fast single-pass bank-conflict-padded SRAM kernel for power-of-two lengths <= 1024.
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

            let twiddles = S::alloc_complex_table(ctx, &host_tw)?;

            return Ok(Self {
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

            let twiddles = S::alloc_complex_table(ctx, &host_tw)?;
            let kind = if len <= S::TG_MIXED_MAX_LEN && stages.len() <= MAX_TG_MIXED_STAGES {
                PlanKind::TgMixed { stages, twiddles }
            } else {
                PlanKind::Stockham { stages, twiddles }
            };

            return Ok(Self {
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

            let twiddles = S::alloc_complex_table(ctx, &host_tw)?;

            return Ok(Self {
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
        let chirp = S::alloc_complex_table(ctx, &chirp_host)?;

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
        let kernel_fft_scaled = S::alloc_complex_table(ctx, &kernel_host)?;

        Ok(Self {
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
            PlanKind::Trivial | PlanKind::TgRadix2 { .. } | PlanKind::TgMixed { .. } => Ok(0),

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
        data_buf: &'b SharedMetalBuffer,
        data_offset: usize,
        scratch_buf: Option<&'b SharedMetalBuffer>,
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
                            MetalBufferBinding::with_offset(0, data_buf, data_offset),
                            MetalBufferBinding::with_offset(1, data_buf, data_offset),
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
                let shared_bytes = S::tg_radix2_sram_bytes(self.len);

                rec.push_threadgroups(
                    S::pipe_tg_radix2(self.kernels),
                    &[
                        MetalBufferBinding::with_offset(0, data_buf, data_offset),
                        MetalBufferBinding::new(1, twiddles),
                    ],
                    2,
                    S::tg_radix2_param(n_u32, *log2_n, inv_u32, scale),
                    Some((0, shared_bytes)),
                    MtlSize::new_1d(batch),
                    MtlSize::new_1d(self.len / 2),
                );
            }

            PlanKind::TgMixed { stages, twiddles } => {
                let pipe = S::pipe_tg_mixed(self.kernels);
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

                let tg_size = self
                    .len
                    .min(pipe.max_threads_per_threadgroup())
                    .clamp(1, 256);
                let shared_bytes = S::tg_mixed_sram_bytes(self.len);

                rec.push_threadgroups(
                    pipe,
                    &[
                        MetalBufferBinding::with_offset(0, data_buf, data_offset),
                        MetalBufferBinding::new(1, twiddles),
                    ],
                    2,
                    ParamBox::TgMixed(TgMixedParams {
                        n: n_u32,
                        num_stages: stages.len() as u32,
                        inverse: inv_u32,
                        _pad0: 0,
                        scale_hi: scale[0],
                        scale_lo: scale[1],
                        _pad1: 0,
                        _pad2: 0,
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
                            MetalBufferBinding::with_offset(0, src_b, src_off),
                            MetalBufferBinding::with_offset(1, dst_b, dst_off),
                            MetalBufferBinding::new(2, twiddles),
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
                            MetalBufferBinding::with_offset(0, src_b, src_off),
                            MetalBufferBinding::with_offset(1, data_buf, data_offset),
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
                        MetalBufferBinding::with_offset(0, scratch, scratch_offset),
                        MetalBufferBinding::new(1, twiddles),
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
                        MetalBufferBinding::with_offset(0, scratch, scratch_offset),
                        MetalBufferBinding::with_offset(1, data_buf, data_offset),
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
                        MetalBufferBinding::with_offset(0, data_buf, data_offset),
                        MetalBufferBinding::with_offset(1, scratch, scratch_offset),
                        MetalBufferBinding::new(2, chirp),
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
                        MetalBufferBinding::with_offset(0, scratch, scratch_offset),
                        MetalBufferBinding::new(1, kernel_fft_scaled),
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
                        MetalBufferBinding::with_offset(0, scratch, scratch_offset),
                        MetalBufferBinding::with_offset(1, data_buf, data_offset),
                        MetalBufferBinding::new(2, chirp),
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

    /// Record an in-place batched 1D GPU FFT into `graph` for deferred single-command-buffer
    /// execution.
    ///
    /// `data` must hold at least `batch * self.len()` GPU complex elements (`[f32; 2]` for `f32`,
    /// `[f32; 4]` packed `(re_hi, re_lo, im_hi, im_lo)` for `f64`).
    /// `scratch` must be distinct from `data` and hold at least `self.scratch_bytes(batch)` bytes
    /// (may be `None` when `0`).
    pub fn encode_shared<'b>(
        &'b self,
        data: &'b SharedMetalBuffer,
        scratch: Option<&'b SharedMetalBuffer>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let need_data = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if data.logical_bytes() < need_data {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalFftPlan data".into(),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_ref = match scratch {
            Some(s) => {
                if need_scratch > 0 && std::ptr::eq(data, s) {
                    return Err(MetalError::InvalidArgument {
                        message: "MetalFftPlan data and scratch buffers must be distinct".into(),
                    }
                    .into());
                }

                if s.logical_bytes() < need_scratch {
                    return Err(MetalError::InvalidArgument {
                        message: "SharedMetalBuffer too small for MetalFftPlan scratch".into(),
                    }
                    .into());
                }

                (need_scratch > 0).then_some(s)
            }
            None if need_scratch == 0 => None,
            None => {
                return Err(MetalError::InvalidArgument {
                    message: "MetalFftPlan requires a scratch SharedMetalBuffer".into(),
                }
                .into());
            }
        };

        let inverse = direction == Direction::Inverse;
        let scale = if inverse && normalization == Normalization::Normalized {
            S::scale_from_f64(1.0 / (self.len as f64))
        } else {
            S::ONE_SCALE
        };

        self.encode_passes(
            data,
            0,
            scratch_ref,
            0,
            batch,
            inverse,
            scale,
            graph.recorder_mut(),
        )
    }

    /// Execute in place directly on caller-owned Unified-Memory [`SharedMetalBuffer`]s (zero copy).
    ///
    /// `data` must hold at least `batch * self.len()` GPU complex elements (`[f32; 2]` for `f32`,
    /// `[f32; 4]` packed `(re_hi, re_lo, im_hi, im_lo)` for `f64`).
    /// `scratch` must hold at least `self.scratch_bytes(batch)` bytes (may be `None` when `0`).
    pub fn process_shared(
        &self,
        data: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
        direction: Direction,
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_shared(
            data,
            scratch.as_deref(),
            batch,
            direction,
            normalization,
            &mut graph,
        )?;

        // SAFETY: `data` and `scratch` are exclusively borrowed and bounds-checked above.
        unsafe { graph.execute() }
    }

    /// Execute a batched GPU FFT on host memory reusing pooled Unified-Memory buffers in `workspace`.
    pub fn process_batch_with(
        &self,
        data: &mut [Complex<S>],
        direction: Direction,
        normalization: Normalization,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if !data.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: data.len(),
            }
            .into());
        }

        let batch = data.len() / self.len;
        if batch == 0 {
            return Ok(());
        }

        let data_bytes = data
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let (gpu_data, scratch) = workspace.acquire_primary_and_scratch(data_bytes, sb)?;

        S::upload_complex(data, gpu_data);
        self.process_shared(gpu_data, scratch, batch, direction, normalization)?;
        S::download_complex(gpu_data, data);

        Ok(())
    }

    /// Execute a single in-place forward GPU FFT reusing `workspace`.
    pub fn forward_in_place_with(
        &self,
        data: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if data.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: data.len(),
            }
            .into());
        }

        self.process_batch_with(
            data,
            Direction::Forward,
            Normalization::Unnormalized,
            workspace,
        )
    }

    /// Execute a single unnormalized in-place inverse GPU FFT reusing `workspace`.
    pub fn inverse_in_place_with(
        &self,
        data: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if data.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: data.len(),
            }
            .into());
        }

        self.process_batch_with(
            data,
            Direction::Inverse,
            Normalization::Unnormalized,
            workspace,
        )
    }

    /// Execute a single `1 / N`-scaled in-place inverse GPU FFT reusing `workspace`.
    pub fn inverse_normalized_in_place_with(
        &self,
        data: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if data.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: data.len(),
            }
            .into());
        }

        self.process_batch_with(
            data,
            Direction::Inverse,
            Normalization::Normalized,
            workspace,
        )
    }

    /// Execute a batched GPU FFT on host memory (`data.len()` must be a multiple of `self.len()`).
    pub fn process_batch(
        &self,
        data: &mut [Complex<S>],
        direction: Direction,
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.process_batch_with(data, direction, normalization, &mut ws)
    }

    /// Execute a single in-place forward GPU FFT.
    pub fn forward_in_place(&self, data: &mut [Complex<S>]) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.forward_in_place_with(data, &mut ws)
    }

    /// Execute a single unnormalized in-place inverse GPU FFT.
    pub fn inverse_in_place(&self, data: &mut [Complex<S>]) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.inverse_in_place_with(data, &mut ws)
    }

    /// Execute a single `1 / N`-scaled in-place inverse GPU FFT.
    pub fn inverse_normalized_in_place(
        &self,
        data: &mut [Complex<S>],
    ) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.inverse_normalized_in_place_with(data, &mut ws)
    }

    /// Convenience allocating forward GPU FFT.
    pub fn forward(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = input.to_vec();
        self.forward_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience allocating unnormalized inverse GPU FFT.
    pub fn inverse(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = input.to_vec();
        self.inverse_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience allocating `1 / N`-scaled inverse GPU FFT.
    pub fn inverse_normalized(
        &self,
        input: &[Complex<S>],
    ) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = input.to_vec();
        self.inverse_normalized_in_place(&mut out)?;
        Ok(out)
    }
}
