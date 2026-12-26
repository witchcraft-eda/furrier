//! Generic 1D & batched AMD HIP GPU complex FFT plan (`HipFftPlan<f32>` for FP32,
//! `HipFftPlan<f64>` for ~48-bit `ds_float2` on RDNA or native `FP64` on CDNA).
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::{Complex, Complex64};
use broomstick_core::Float;
use cauldrun_hip::{Dim3, HipBuffer, HipContext, HipError, HipFlight};
use furrier_core::{Direction, FftError, Normalization, next_fast_len};

use crate::HipFftError;
use crate::kernels::{
    BluesteinParams, FourStepTwiddleParams, GpuPrecision, LdsMixedParams, MAX_LDS_MIXED_STAGES,
    PrecisionKernels, ScaleCopyParams, StockhamParams, TransposeParams, launch_1d, launch_explicit,
};
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

/// Sub-buffer alignment inside pooled VRAM scratch allocations.
pub(crate) const SUB_BUFFER_ALIGN: usize = 256;

#[inline]
pub(crate) fn checked_align_up(bytes: usize, align: usize) -> Option<usize> {
    bytes.checked_add(align - 1).map(|v| (v / align) * align)
}

#[inline]
pub(crate) fn to_u32(v: usize) -> Result<u32, HipFftError> {
    u32::try_from(v).map_err(|_| HipFftError::ExceedsGpuLimit)
}

#[inline]
pub(crate) fn is_unit_scale(scale: f64) -> bool {
    (scale - 1.0).abs() == 0.0
}

/// Encode a bank-conflict-free 16x16 LDS batched 2D complex transpose on `flight`.
///
/// # Safety
/// Caller must ensure `src` (at `src_offset`) and `dst` (at `dst_offset`) do not alias,
/// cover `batch * rows * cols` complex elements, and remain alive until `flight.synchronize()`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn encode_transpose(
    flight: &HipFlight,
    kernels: &PrecisionKernels,
    src: &HipBuffer,
    src_offset: usize,
    dst: &HipBuffer,
    dst_offset: usize,
    rows: usize,
    cols: usize,
    batch: usize,
) -> Result<(), HipFftError> {
    if rows == 0 || cols == 0 || batch == 0 {
        return Ok(());
    }
    let r_u32 = to_u32(rows)?;
    let c_u32 = to_u32(cols)?;
    let b_u32 = to_u32(batch)?;
    let total = batch
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(cols))
        .ok_or(FftError::SizeOverflow)?;
    let _ = to_u32(total)?;

    let gx = to_u32(cols.div_ceil(16))?;
    let gy = to_u32(rows.div_ceil(16))?;
    let params = TransposeParams {
        rows: r_u32,
        cols: c_u32,
        batch: b_u32,
        _pad: 0,
    };

    // SAFETY: Caller guarantees non-overlapping, in-bounds buffers alive across the stream.
    unsafe {
        launch_explicit(
            flight,
            &kernels.transpose_2d,
            &[(src, src_offset), (dst, dst_offset)],
            &params,
            Dim3::new_3d(gx, gy, b_u32),
            Dim3::new_3d(16, 16, 1),
            0,
        )?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum GpuRadix {
    R2,
    R3,
    R4,
    R5,
    R7,
    R8,
}

impl GpuRadix {
    #[inline]
    const fn factor(self) -> usize {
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
pub(crate) fn twiddle_f64(k: usize, m: usize) -> (f64, f64) {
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

enum PlanKind<S: HipScalar> {
    Trivial,
    LdsMixed {
        stages: Vec<GpuStage>,
        twiddles: HipBuffer,
        block_x: u32,
        smem_bytes: usize,
    },
    Stockham {
        stages: Vec<GpuStage>,
        twiddles: HipBuffer,
    },
    FourStep {
        n1: usize,
        n2: usize,
        plan1: Box<HipFftPlan<S>>,
        plan2: Box<HipFftPlan<S>>,
        twiddles: HipBuffer,
    },
    Bluestein {
        fft_len: usize,
        chirp: HipBuffer,
        kernel_fft_scaled: HipBuffer,
        inner: Box<HipFftPlan<S>>,
    },
}

/// AMD HIP GPU 1D & batched complex FFT plan for any length `N >= 1`.
///
/// Generic over [`HipScalar`]:
/// - `HipFftPlan<f32>`: native single-precision FP32 (`float2`).
/// - `HipFftPlan<f64>`: ~48-bit `ds_float2` by default on RDNA GPUs (`gfx10*`/`gfx11*`/`gfx12*`),
///   or native IEEE-754 `FP64` automatically on CDNA (`gfx9*`) GPUs (or when forced via
///   [`Self::with_precision`]).
///
/// Execution strategy (all passes enqueued asynchronously onto a single [`HipFlight`]):
/// - 7-smooth `N <= 2048` (`f32`) / `N <= 1024` (`f64`): single-pass 64 KiB LDS register-blocked
///   radix-8/4/2/3/5/7 kernel (zero global scratch).
/// - Large 7-smooth lengths: global Stockham mixed-radix `(8, 4, 2, 3, 5, 7)`.
/// - Non-7-smooth composites: GPU 4-step Cooley-Tukey decomposition.
/// - Primes `>= 11`: GPU Bluestein chirp-z convolution over the next 7-smooth length `>= 2*N - 1`.
pub struct HipFftPlan<S: HipScalar> {
    len: usize,
    ctx: &'static HipContext,
    prec: GpuPrecision,
    kernels: &'static PrecisionKernels,
    kind: PlanKind<S>,
    _scalar: PhantomData<S>,
}

impl<S: HipScalar> fmt::Debug for HipFftPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let strategy = match &self.kind {
            PlanKind::Trivial => "Trivial",
            PlanKind::LdsMixed { .. } => "LdsMixed",
            PlanKind::Stockham { .. } => "Stockham",
            PlanKind::FourStep { .. } => "FourStep",
            PlanKind::Bluestein { .. } => "Bluestein",
        };
        f.debug_struct("HipFftPlan")
            .field("scalar", &S::LABEL)
            .field("precision", &self.prec)
            .field("len", &self.len)
            .field("strategy", &strategy)
            .finish()
    }
}

impl<S: HipScalar> HipFftPlan<S> {
    /// Construct a GPU 1D complex FFT plan for length `len >= 1` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::ZeroLength`) if `len == 0`,
    /// [`HipFftError::ExceedsGpuLimit`] if `len > u32::MAX`, or [`HipFftError::Hip`] if no HIP
    /// GPU is available (`CAULDRUN_DISABLE_HIP=1` or missing runtime).
    pub fn new(len: usize) -> Result<Self, HipFftError> {
        Self::with_precision(len, HipFftPrecision::Auto)
    }

    /// Construct a GPU 1D complex FFT plan with an explicit [`HipFftPrecision`] override.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(len: usize, precision: HipFftPrecision) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, len, precision)
    }

    /// Construct a GPU 1D complex FFT plan on a specific [`HipContext`] and [`HipFftPrecision`].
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
                kind: PlanKind::Trivial,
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

            let twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;
            let smem_bytes = 2 * len * prec.complex_bytes();
            let max_smem = ctx.info().shared_mem_per_block;
            let wave = ctx.info().wavefront_size.max(32);
            let max_blk = kernels.fft_lds_mixed.max_threads_per_block().min(256) as u32;

            let kind = if len <= prec.lds_mixed_max_len()
                && stages.len() <= MAX_LDS_MIXED_STAGES
                && (max_smem == 0 || smem_bytes <= max_smem)
            {
                let max_bf = stages
                    .iter()
                    .map(|s| len / s.radix.factor())
                    .max()
                    .unwrap_or(1);
                let target = max_bf.min(max_blk as usize) as u32;
                let block_x = target.next_multiple_of(wave).clamp(wave, max_blk.max(wave));
                PlanKind::LdsMixed {
                    stages,
                    twiddles,
                    block_x,
                    smem_bytes,
                }
            } else {
                PlanKind::Stockham { stages, twiddles }
            };

            return Ok(Self {
                len,
                ctx,
                prec,
                kernels,
                kind,
                _scalar: PhantomData,
            });
        }

        if let Some((n1, n2)) = split_composite(len) {
            let plan1 = Box::new(Self::with_context_and_precision(ctx, n1, precision)?);
            let plan2 = Box::new(Self::with_context_and_precision(ctx, n2, precision)?);
            let mut host_tw = Vec::with_capacity(len);
            for i2 in 0..n2 {
                for k1 in 0..n1 {
                    host_tw.push(twiddle_f64(i2 * k1, len));
                }
            }
            let twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;
            return Ok(Self {
                len,
                ctx,
                prec,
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

        // Prime >= 11: Bluestein over smallest 7-smooth length >= 2*len - 1.
        let min_conv = len
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;
        let fft_len = next_fast_len(min_conv);
        if fft_len < min_conv || fft_len == usize::MAX {
            return Err(FftError::SizeOverflow.into());
        }
        let _ = to_u32(fft_len)?;
        let inner = Box::new(Self::with_context_and_precision(ctx, fft_len, precision)?);

        let chirp_host: Vec<(f64, f64)> = (0..len).map(|i| bluestein_chirp_f64(i, len)).collect();
        let chirp = S::upload_complex_table(ctx, prec, &chirp_host)?;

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
        let kernel_fft_scaled = S::upload_complex_table(ctx, prec, &kernel_host)?;

        Ok(Self {
            len,
            ctx,
            prec,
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
        match &self.kind {
            PlanKind::Trivial | PlanKind::LdsMixed { .. } => Ok(0),
            PlanKind::Stockham { .. } => {
                let raw = batch
                    .checked_mul(self.len)
                    .and_then(|v| v.checked_mul(cbytes))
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
                    .and_then(|v| v.checked_mul(cbytes))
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
                    .and_then(|v| v.checked_mul(cbytes))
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

    /// Required VRAM scratch buffer size in bytes for a batch of `batch` transforms.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Enqueue all GPU passes for `batch` transforms in-place on `data_buf[data_offset..]`
    /// onto `flight`.
    ///
    /// # Safety
    /// Caller must ensure `data_buf` and `scratch_buf` have sufficient capacity, do not overlap
    /// unlawfully, and remain alive until `flight.synchronize()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_passes(
        &self,
        flight: &HipFlight,
        data_buf: &HipBuffer,
        data_offset: usize,
        scratch_buf: Option<&HipBuffer>,
        scratch_offset: usize,
        batch: usize,
        inverse: bool,
        scale: f64,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let n_u32 = to_u32(self.len)?;
        let batch_u32 = to_u32(batch)?;
        let inv_u32 = u32::from(inverse);
        let total = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;
        let total_u32 = to_u32(total)?;
        let (scale_hi, scale_lo, scale_f64) = S::scale_components(scale);
        let need_scale = !is_unit_scale(scale);
        let cbytes = self.prec.complex_bytes();

        match &self.kind {
            PlanKind::Trivial => {
                if need_scale {
                    let params = ScaleCopyParams {
                        count: total_u32,
                        _pad0: 0,
                        scale_hi,
                        scale_lo,
                        scale_f64,
                    };
                    // SAFETY: Caller guarantees buffer bounds and lifetimes.
                    unsafe {
                        launch_1d(
                            flight,
                            &self.kernels.scale_copy,
                            &[(data_buf, data_offset), (data_buf, data_offset)],
                            &params,
                            total,
                        )?;
                    }
                }
                Ok(())
            }

            PlanKind::LdsMixed {
                stages,
                twiddles,
                block_x,
                smem_bytes,
            } => {
                let mut radices = [0u32; MAX_LDS_MIXED_STAGES];
                let mut ms = [0u32; MAX_LDS_MIXED_STAGES];
                let mut qs = [0u32; MAX_LDS_MIXED_STAGES];
                let mut tw_offsets = [0u32; MAX_LDS_MIXED_STAGES];
                for (i, st) in stages.iter().enumerate() {
                    radices[i] = st.radix.factor() as u32;
                    ms[i] = st.m as u32;
                    qs[i] = st.q as u32;
                    tw_offsets[i] = st.tw_offset as u32;
                }
                let params = LdsMixedParams {
                    n: n_u32,
                    num_stages: stages.len() as u32,
                    inverse: inv_u32,
                    batch: batch_u32,
                    scale_hi,
                    scale_lo,
                    scale_f64,
                    radices,
                    ms,
                    qs,
                    tw_offsets,
                };
                // SAFETY: `twiddles` lives in `self`; `data_buf` and `smem_bytes` are validated.
                unsafe {
                    launch_explicit(
                        flight,
                        &self.kernels.fft_lds_mixed,
                        &[(data_buf, data_offset), (twiddles, 0)],
                        &params,
                        Dim3::new_1d(batch_u32),
                        Dim3::new_1d(*block_x),
                        *smem_bytes,
                    )?;
                }
                Ok(())
            }

            PlanKind::Stockham { stages, twiddles } => {
                let scratch = scratch_buf.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch buffer for Stockham FFT".into(),
                    })
                })?;

                let mut src_is_data = true;
                for st in stages {
                    let pipe = match st.radix {
                        GpuRadix::R2 => &self.kernels.stockham_r2,
                        GpuRadix::R3 => &self.kernels.stockham_r3,
                        GpuRadix::R4 => &self.kernels.stockham_r4,
                        GpuRadix::R5 => &self.kernels.stockham_r5,
                        GpuRadix::R7 => &self.kernels.stockham_r7,
                        GpuRadix::R8 => &self.kernels.stockham_r8,
                    };
                    let (src_b, src_o, dst_b, dst_o) = if src_is_data {
                        (data_buf, data_offset, scratch, scratch_offset)
                    } else {
                        (scratch, scratch_offset, data_buf, data_offset)
                    };
                    let params = StockhamParams {
                        n: n_u32,
                        m: to_u32(st.m)?,
                        q: to_u32(st.q)?,
                        batch: batch_u32,
                        tw_offset: to_u32(st.tw_offset)?,
                        inverse: inv_u32,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    let threads = batch * (self.len / st.radix.factor());
                    // SAFETY: Non-overlapping ping-pong buffers; lifetimes held by caller.
                    unsafe {
                        launch_1d(
                            flight,
                            pipe,
                            &[(src_b, src_o), (dst_b, dst_o), (twiddles, 0)],
                            &params,
                            threads,
                        )?;
                    }
                    src_is_data = !src_is_data;
                }

                if !src_is_data {
                    // Result is in scratch: copy back to data (folding scale).
                    let params = ScaleCopyParams {
                        count: total_u32,
                        _pad0: 0,
                        scale_hi,
                        scale_lo,
                        scale_f64,
                    };
                    // SAFETY: Disjoint buffers covering `total` complex elements.
                    unsafe {
                        launch_1d(
                            flight,
                            &self.kernels.scale_copy,
                            &[(scratch, scratch_offset), (data_buf, data_offset)],
                            &params,
                            total,
                        )?;
                    }
                } else if need_scale {
                    let params = ScaleCopyParams {
                        count: total_u32,
                        _pad0: 0,
                        scale_hi,
                        scale_lo,
                        scale_f64,
                    };
                    // SAFETY: Elementwise in-place scale on `data_buf`.
                    unsafe {
                        launch_1d(
                            flight,
                            &self.kernels.scale_copy,
                            &[(data_buf, data_offset), (data_buf, data_offset)],
                            &params,
                            total,
                        )?;
                    }
                }
                Ok(())
            }

            PlanKind::FourStep {
                n1,
                n2,
                plan1,
                plan2,
                twiddles,
            } => {
                let scratch = scratch_buf.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch buffer for 4-step FFT".into(),
                    })
                })?;
                let raw = total.checked_mul(cbytes).ok_or(FftError::SizeOverflow)?;
                let trans_span =
                    checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_off = scratch_offset
                    .checked_add(trans_span)
                    .ok_or(FftError::SizeOverflow)?;

                // SAFETY: `scratch[scratch_offset..inner_off]` is disjoint from `data` and
                // `scratch[inner_off..]`.
                unsafe {
                    // 1. Transpose (n1, n2) -> (n2, n1): data -> scratch[0..trans_span].
                    encode_transpose(
                        flight,
                        self.kernels,
                        data_buf,
                        data_offset,
                        scratch,
                        scratch_offset,
                        *n1,
                        *n2,
                        batch,
                    )?;
                    // 2. Column FFTs of length n1 along contiguous rows (batch * n2).
                    let b1 = batch.checked_mul(*n2).ok_or(FftError::SizeOverflow)?;
                    plan1.encode_passes(
                        flight,
                        scratch,
                        scratch_offset,
                        Some(scratch),
                        inner_off,
                        b1,
                        inverse,
                        1.0,
                    )?;
                    // 3. Multiply by W_n^{t2 * k1}.
                    let tw_params = FourStepTwiddleParams {
                        total: total_u32,
                        mat_len: n_u32,
                        inverse: inv_u32,
                        _pad0: 0,
                    };
                    launch_1d(
                        flight,
                        &self.kernels.four_step_twiddle,
                        &[(scratch, scratch_offset), (twiddles, 0)],
                        &tw_params,
                        total,
                    )?;
                    // 4. Transpose (n2, n1) -> (n1, n2): scratch -> data.
                    encode_transpose(
                        flight,
                        self.kernels,
                        scratch,
                        scratch_offset,
                        data_buf,
                        data_offset,
                        *n2,
                        *n1,
                        batch,
                    )?;
                    // 5. Row FFTs of length n2 along contiguous rows (batch * n1).
                    let b2 = batch.checked_mul(*n1).ok_or(FftError::SizeOverflow)?;
                    plan2.encode_passes(
                        flight,
                        data_buf,
                        data_offset,
                        Some(scratch),
                        inner_off,
                        b2,
                        inverse,
                        1.0,
                    )?;
                    // 6. Final transpose (n1, n2) -> (n2, n1): data -> scratch.
                    encode_transpose(
                        flight,
                        self.kernels,
                        data_buf,
                        data_offset,
                        scratch,
                        scratch_offset,
                        *n1,
                        *n2,
                        batch,
                    )?;
                    // 7. Copy back to data folding scale.
                    let sc_params = ScaleCopyParams {
                        count: total_u32,
                        _pad0: 0,
                        scale_hi,
                        scale_lo,
                        scale_f64,
                    };
                    launch_1d(
                        flight,
                        &self.kernels.scale_copy,
                        &[(scratch, scratch_offset), (data_buf, data_offset)],
                        &sc_params,
                        total,
                    )?;
                }
                Ok(())
            }

            PlanKind::Bluestein {
                fft_len,
                chirp,
                kernel_fft_scaled,
                inner,
            } => {
                let scratch = scratch_buf.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "missing VRAM scratch buffer for Bluestein FFT".into(),
                    })
                })?;
                let m_u32 = to_u32(*fft_len)?;
                let total_m = batch.checked_mul(*fft_len).ok_or(FftError::SizeOverflow)?;
                let _ = to_u32(total_m)?;
                let raw_m = total_m.checked_mul(cbytes).ok_or(FftError::SizeOverflow)?;
                let padded_span =
                    checked_align_up(raw_m, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
                let inner_off = scratch_offset
                    .checked_add(padded_span)
                    .ok_or(FftError::SizeOverflow)?;

                let b_params = BluesteinParams {
                    n: n_u32,
                    m: m_u32,
                    batch: batch_u32,
                    inverse: inv_u32,
                    scale_hi,
                    scale_lo,
                    scale_f64,
                };

                // SAFETY: `scratch[scratch_offset..inner_off]` holds the padded batch of length
                // `fft_len`, disjoint from `data` and `scratch[inner_off..]`.
                unsafe {
                    launch_1d(
                        flight,
                        &self.kernels.bluestein_prep,
                        &[
                            (data_buf, data_offset),
                            (scratch, scratch_offset),
                            (chirp, 0),
                        ],
                        &b_params,
                        total_m,
                    )?;
                    inner.encode_passes(
                        flight,
                        scratch,
                        scratch_offset,
                        Some(scratch),
                        inner_off,
                        batch,
                        false,
                        1.0,
                    )?;
                    launch_1d(
                        flight,
                        &self.kernels.bluestein_mul,
                        &[(scratch, scratch_offset), (kernel_fft_scaled, 0)],
                        &b_params,
                        total_m,
                    )?;
                    inner.encode_passes(
                        flight,
                        scratch,
                        scratch_offset,
                        Some(scratch),
                        inner_off,
                        batch,
                        true,
                        1.0,
                    )?;
                    launch_1d(
                        flight,
                        &self.kernels.bluestein_finish,
                        &[
                            (scratch, scratch_offset),
                            (data_buf, data_offset),
                            (chirp, 0),
                        ],
                        &b_params,
                        total,
                    )?;
                }
                Ok(())
            }
        }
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
        if !data.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: data.len(),
            }
            .into());
        }
        let batch = data.len() / self.len;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = match (dir, norm) {
            (Direction::Inverse, Normalization::Normalized) => 1.0 / (self.len as f64),
            _ => 1.0,
        };
        let data_bytes = data
            .len()
            .checked_mul(self.prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(batch)?;

        let (flight, pin, dev, scratch) = ws.acquire_inplace(data_bytes, scratch_bytes)?;
        S::pack_complex_pinned(self.prec, data, pin);

        flight.record_start()?;
        // SAFETY: `pin`, `dev`, and `scratch` live across the synchronized flight below.
        unsafe {
            flight.upload_async(pin, dev, data_bytes)?;
            self.encode_passes(flight, dev, 0, scratch.as_deref(), 0, batch, inverse, scale)?;
            flight.download_async(dev, pin, data_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(self.prec, pin, data);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Execute a single in-place forward 1D FFT using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::LengthMismatch`) if `buf.len() != self.len()`,
    /// or [`HipFftError::Hip`] on HIP execution failure.
    pub fn forward_with(
        &self,
        buf: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if buf.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buf.len(),
            }
            .into());
        }
        self.execute_batch_internal(buf, Direction::Forward, Normalization::Unnormalized, ws)
    }

    /// Execute a single in-place unnormalized inverse 1D FFT using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `buf.len() != self.len()`, or [`HipFftError::Hip`].
    pub fn inverse_with(
        &self,
        buf: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if buf.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buf.len(),
            }
            .into());
        }
        self.execute_batch_internal(buf, Direction::Inverse, Normalization::Unnormalized, ws)
    }

    /// Execute a single in-place normalized (`1 / N`) inverse 1D FFT using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `buf.len() != self.len()`, or [`HipFftError::Hip`].
    pub fn inverse_normalized_with(
        &self,
        buf: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if buf.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buf.len(),
            }
            .into());
        }
        self.execute_batch_internal(buf, Direction::Inverse, Normalization::Normalized, ws)
    }

    /// Execute a single in-place forward 1D FFT (allocating a temporary workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.forward_with(buf, &mut ws)
    }

    /// Execute a single in-place unnormalized inverse 1D FFT (allocating a temporary workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_with(buf, &mut ws)
    }

    /// Execute a single in-place normalized (`1 / N`) inverse 1D FFT (allocating a temporary workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized(&self, buf: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_normalized_with(buf, &mut ws)
    }

    /// Execute a contiguous batch of forward 1D FFTs in-place using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::BatchLengthMismatch`) if `batch_data.len()` is
    /// not a multiple of `self.len()`, or [`HipFftError::Hip`].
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

    /// Execute a contiguous batch of unnormalized inverse 1D FFTs in-place using a [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_batch_with(
        &self,
        batch_data: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        self.execute_batch_internal(
            batch_data,
            Direction::Inverse,
            Normalization::Unnormalized,
            ws,
        )
    }

    /// Execute a contiguous batch of normalized (`1 / N`) inverse 1D FFTs in-place using a [`HipWorkspace`].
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

    /// Execute a contiguous batch of forward 1D FFTs in-place (allocating a temporary workspace).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn forward_batch(&self, batch_data: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.forward_batch_with(batch_data, &mut ws)
    }

    /// Execute a contiguous batch of unnormalized inverse 1D FFTs in-place.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_batch(&self, batch_data: &mut [Complex<S>]) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_batch_with(batch_data, &mut ws)
    }

    /// Execute a contiguous batch of normalized (`1 / N`) inverse 1D FFTs in-place.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] or [`HipFftError::Hip`].
    pub fn inverse_normalized_batch(
        &self,
        batch_data: &mut [Complex<S>],
    ) -> Result<(), HipFftError> {
        let mut ws = HipWorkspace::with_context(self.ctx)?;
        self.inverse_normalized_batch_with(batch_data, &mut ws)
    }

    /// Execute `batch` transforms directly in-place on device-resident VRAM `data` (zero PCIe DMA),
    /// synchronizing `flight` before returning and reporting GPU elapsed milliseconds when available.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] (`HipError::InvalidArgument`) if `data` or `scratch` is too
    /// small for `batch`, or if kernel launch / synchronization fails.
    pub fn process_device(
        &self,
        data: &mut HipBuffer,
        scratch: Option<&mut HipBuffer>,
        batch: usize,
        dir: Direction,
        norm: Normalization,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }
        let need_data = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(self.prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        if data.logical_bytes() < need_data {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipFftPlan::process_device data buffer too small ({} < {need_data})",
                    data.logical_bytes()
                ),
            }
            .into());
        }
        let need_scratch = self.checked_scratch_bytes(batch)?;
        if need_scratch > 0 {
            let avail = scratch.as_ref().map_or(0, |b| b.logical_bytes());
            if avail < need_scratch {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipFftPlan::process_device scratch buffer too small ({avail} < {need_scratch})"
                    ),
                }
                .into());
            }
        }
        let inverse = matches!(dir, Direction::Inverse);
        let scale = match (dir, norm) {
            (Direction::Inverse, Normalization::Normalized) => 1.0 / (self.len as f64),
            _ => 1.0,
        };
        let scratch_ref = scratch.as_deref();
        flight.record_start()?;
        // SAFETY: `&mut HipBuffer` proofs guarantee exclusivity and disjointness; buffer sizes
        // were verified above and `flight.synchronize()` completes before returning.
        unsafe {
            self.encode_passes(flight, data, 0, scratch_ref, 0, batch, inverse, scale)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }
}
