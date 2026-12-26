//! Apple Silicon Metal GPU 1D, 2D, and 3D Non-Uniform Fast Fourier Transforms (Types 1, 2, and 3)
//! for FP32 (`f32`) and ~48-bit double-single (`f64`).
//!
//! Uses Barnett et al. (2019) Exponential-of-Semicircle (ES) kernels with 48-node Gauss–Legendre
//! Fourier deconvolution and race-free bin-sorted voxel-centric gathering (zero GPU atomics,
//! 100% deterministic in both FP32 and ~48-bit double-single). Spreading/interpolation, fine-grid
//! GPU FFT, and deconvolution run inside a single `MTLCommandBuffer`.

#![deny(unsafe_op_in_unsafe_fn)]

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};
use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::Complex;
use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use furrier_core::{Direction, FftError, Normalization, NufftOptions, next_fast_len};

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph};
use crate::msl::{MetalFftKernels, NufftParams};
use crate::plan1d::{MetalFftPlan, PassBufferBinding, to_u32};
use crate::plan2d::MetalFftPlan2D;
use crate::plan3d::MetalFftPlan3D;
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

const MIN_OVERSAMPLE: f64 = 1.25;
const MIN_KERNEL_WIDTH: usize = 3;
const MAX_ES_BETA: f64 = 36.8;
const ES_BETA_SAFETY: f64 = 0.976;
const GL_POINTS: usize = 48;

const BASE_BIN_1D: usize = 16;
const BASE_BIN_2D: usize = 8;
const BASE_BIN_3D: usize = 4;

fn validate_options(options: NufftOptions) -> Result<(), FftError> {
    if !options.tol.is_finite() || options.tol <= 0.0 || options.tol >= 1.0 {
        return Err(FftError::InvalidParameter {
            message: "NUFFT tolerance must be finite and strictly inside (0, 1)".into(),
        });
    }

    if !options.oversample.is_finite() || options.oversample < MIN_OVERSAMPLE {
        return Err(FftError::InvalidParameter {
            message: "NUFFT oversample factor must be finite and at least 1.25".into(),
        });
    }

    Ok(())
}

#[inline]
fn validate_finite<S: MetalScalar>(coords: &[S], msg: &'static str) -> Result<(), FftError> {
    for &v in coords {
        if !v.is_finite() {
            return Err(FftError::InvalidParameter {
                message: msg.into(),
            });
        }
    }

    Ok(())
}

fn choose_es_params(tol: f64, oversample: f64) -> (usize, f64) {
    let beta_per_w = ES_BETA_SAFETY * PI * (1.0 - 0.5 / oversample);
    let xi0_per_w = PI / (2.0 * oversample);
    let alpha = (beta_per_w * beta_per_w - xi0_per_w * xi0_per_w).sqrt();

    let max_w = ((MAX_ES_BETA / beta_per_w).round() as usize).clamp(MIN_KERNEL_WIDTH, 20);
    let raw_w = (-tol.ln() / alpha).ceil();

    let w = if !raw_w.is_finite() || raw_w >= (max_w as f64) {
        max_w
    } else {
        ((raw_w as usize) + 1).clamp(MIN_KERNEL_WIDTH, max_w)
    };

    let beta = beta_per_w * (w as f64);

    (w, beta)
}

fn choose_grid_len(
    num_modes: usize,
    kernel_width: usize,
    oversample: f64,
) -> Result<usize, MetalFftError> {
    let scaled = oversample * (num_modes as f64);
    if !scaled.is_finite() || scaled > ((usize::MAX / 4) as f64) {
        return Err(FftError::SizeOverflow.into());
    }

    let min_nf = (scaled.ceil() as usize)
        .max(2 * kernel_width)
        .max(num_modes.saturating_add(2));

    let half_target = min_nf.div_ceil(2);
    let half_fast = next_fast_len(half_target);
    if half_fast < half_target || half_fast == usize::MAX {
        return Err(FftError::SizeOverflow.into());
    }

    let nf = half_fast.checked_mul(2).ok_or(FftError::SizeOverflow)?;
    let _ = to_u32(nf)?;

    Ok(nf)
}

#[inline]
fn choose_bin_grid(nf: usize, w: usize, base_bin: usize) -> (usize, usize) {
    let radius = w.div_ceil(2);
    let bin_size = radius.max(base_bin);
    let num_bins = (nf / bin_size).max(1);

    (bin_size, num_bins)
}

struct EsFourierQuad {
    sin_theta: [f64; GL_POINTS],
    coeff: [f64; GL_POINTS],
}

impl EsFourierQuad {
    fn new(beta: f64) -> Self {
        let mut sin_theta = [0.0_f64; GL_POINTS];
        let mut coeff = [0.0_f64; GL_POINTS];

        let n = GL_POINTS;
        let half = n / 2;
        let nf = n as f64;

        for i in 0..half {
            let mut t = (PI * ((i as f64) + 0.75) / (nf + 0.5)).cos();
            let mut dp = 0.0_f64;
            let mut converged = false;

            for _ in 0..16 {
                let mut p_prev = 1.0_f64;
                let mut p_curr = t;

                for k in 2..=n {
                    let kf = k as f64;
                    let p_next = ((2.0 * kf - 1.0) * t * p_curr - (kf - 1.0) * p_prev) / kf;
                    p_prev = p_curr;
                    p_curr = p_next;
                }

                dp = nf * (t * p_curr - p_prev) / (t * t - 1.0);
                if converged {
                    break;
                }

                let step = p_curr / dp;
                t -= step;

                if step.abs() <= 1e-15 {
                    converged = true;
                }
            }

            let weight = 2.0 / ((1.0 - t * t) * dp * dp);

            let theta_hi = FRAC_PI_4 * (1.0 + t);
            let (s_hi, c_hi) = theta_hi.sin_cos();
            sin_theta[2 * i] = s_hi;
            coeff[2 * i] = FRAC_PI_2 * weight * c_hi * (beta * (c_hi - 1.0)).exp();

            let theta_lo = FRAC_PI_4 * (1.0 - t);
            let (s_lo, c_lo) = theta_lo.sin_cos();
            sin_theta[2 * i + 1] = s_lo;
            coeff[2 * i + 1] = FRAC_PI_2 * weight * c_lo * (beta * (c_lo - 1.0)).exp();
        }

        Self { sin_theta, coeff }
    }

    #[inline]
    fn eval(&self, xi: f64) -> f64 {
        let mut sum = 0.0_f64;

        for i in 0..GL_POINTS {
            sum += self.coeff[i] * (xi * self.sin_theta[i]).cos();
        }

        sum
    }
}

fn build_deconv_table<S: MetalScalar>(
    ctx: &MetalContext,
    num_modes: usize,
    grid_len: usize,
    kernel_width: usize,
    quad: &EsFourierQuad,
) -> Result<SharedMetalBuffer, MetalFftError> {
    let half = num_modes / 2;
    let max_abs_k = half.max(num_modes - half - 1);
    let half_w = 0.5 * (kernel_width as f64);
    let xi_step = PI * (kernel_width as f64) / (grid_len as f64);

    let mut deconv_abs = Vec::with_capacity(max_abs_k + 1);
    for m in 0..=max_abs_k {
        let phi_hat = half_w * quad.eval(xi_step * (m as f64));
        deconv_abs.push(S::from_f64(1.0 / phi_hat));
    }

    let mut deconv = Vec::with_capacity(num_modes);
    for idx in 0..num_modes {
        let k_abs = (idx as isize - half as isize).unsigned_abs();
        deconv.push(deconv_abs[k_abs]);
    }

    Ok(S::alloc_real_table(ctx, &deconv)?)
}

#[inline]
fn wrap_to_tau(x: f64) -> f64 {
    const INV_TAU: f64 = 1.0 / TAU;
    const TAU_HI: f64 = 4.0 * 1.570_796_326_734_125_6;
    const TAU_MID: f64 = 4.0 * 6.077_100_506_303_966e-11;
    const TAU_LO: f64 = 4.0 * 2.022_266_248_795_950_6e-21;

    if (0.0..TAU).contains(&x) {
        return x;
    }

    if (-TAU..0.0).contains(&x) {
        let r = x + TAU;
        return if r < TAU { r } else { 0.0 };
    }

    let mut r = if x.abs() < 1_048_576.0 {
        let q = (x * INV_TAU).floor();
        ((x - q * TAU_HI) - q * TAU_MID) - q * TAU_LO
    } else {
        let (s, c) = x.sin_cos();
        let a = s.atan2(c);
        if a < 0.0 { a + TAU } else { a }
    };

    if r < 0.0 {
        r += TAU;
    }

    if r >= TAU {
        r -= TAU;
    }

    if (0.0..TAU).contains(&r) { r } else { 0.0 }
}

#[inline]
fn fold_to_grid_scalar<S: MetalScalar>(x: S, nf: usize, inv_h: f64) -> (S, usize) {
    let nf_f64 = nf as f64;
    let u_f64 = wrap_to_tau(x.to_f64()) * inv_h;
    let u_s = S::from_f64(if u_f64 < nf_f64 { u_f64 } else { 0.0 });
    let u_checked = if u_s.to_f64() < nf_f64 && u_s.to_f64() >= 0.0 {
        u_s
    } else {
        S::ZERO
    };
    let cell = (u_checked.to_f64().floor() as usize).min(nf - 1);

    (u_checked, cell)
}

#[inline]
fn cis_f64(angle: f64, direction: Direction) -> Complex<f64> {
    let (s, c) = angle.sin_cos();

    match direction {
        Direction::Forward => Complex::new(c, -s),
        Direction::Inverse => Complex::new(c, s),
    }
}

#[allow(clippy::too_many_arguments)]
fn make_nufft_params<S: MetalScalar>(
    n: [usize; 3],
    nf: [usize; 3],
    nb: [usize; 3],
    bin_size: [usize; 3],
    num_points: usize,
    kernel_width: usize,
    beta: f64,
) -> Result<NufftParams, MetalFftError> {
    let beta_ds = S::scale_from_f64(beta);
    let half_w_ds = S::scale_from_f64(0.5 * (kernel_width as f64));
    let inv_half_w_ds = S::scale_from_f64(2.0 / (kernel_width as f64));

    Ok(NufftParams {
        n0: to_u32(n[0])?,
        n1: to_u32(n[1])?,
        n2: to_u32(n[2])?,
        nf0: to_u32(nf[0])?,
        nf1: to_u32(nf[1])?,
        nf2: to_u32(nf[2])?,
        nb0: to_u32(nb[0])?,
        nb1: to_u32(nb[1])?,
        nb2: to_u32(nb[2])?,
        bin_size0: to_u32(bin_size[0])?,
        bin_size1: to_u32(bin_size[1])?,
        bin_size2: to_u32(bin_size[2])?,
        num_points: to_u32(num_points)?,
        kernel_width: to_u32(kernel_width)?,
        _pad0: 0,
        _pad1: 0,
        beta_hi: beta_ds[0],
        beta_lo: beta_ds[1],
        half_w_hi: half_w_ds[0],
        half_w_lo: half_w_ds[1],
        inv_half_w_hi: inv_half_w_ds[0],
        inv_half_w_lo: inv_half_w_ds[1],
        _pad2: 0,
        _pad3: 0,
    })
}

fn alloc_u32_buffer(ctx: &MetalContext, data: &[u32]) -> Result<SharedMetalBuffer, MetalFftError> {
    let len = data.len().max(1);
    let mut buf = ctx.alloc_shared::<u32>(len)?;

    if !data.is_empty() {
        buf.as_mut_slice::<u32>(data.len()).copy_from_slice(data);
    }

    Ok(buf)
}

fn alloc_complex_buffer<S: MetalScalar>(
    ctx: &MetalContext,
    data: &[Complex<S>],
) -> Result<SharedMetalBuffer, MetalFftError> {
    let bytes = data
        .len()
        .max(1)
        .checked_mul(S::COMPLEX_BYTES)
        .ok_or(FftError::SizeOverflow)?;
    let mut buf = ctx.alloc_shared_bytes(bytes)?;

    if !data.is_empty() {
        S::upload_complex(data, &mut buf);
    }

    Ok(buf)
}

type SortedPoints1D<S> = (Vec<S>, Vec<Complex<S>>, Vec<u32>);
type SortedIndices1D<S> = (Vec<S>, Vec<u32>, Vec<u32>);
type SortedPoints2D<S> = (Vec<S>, Vec<S>, Vec<Complex<S>>, Vec<u32>);
type SortedPoints3D<S> = (Vec<S>, Vec<S>, Vec<S>, Vec<Complex<S>>, Vec<u32>);

/// Counting-sort 1D coordinates `u0` and point permutation indices into CSR bins `0..nb0`
/// without copying strengths to CPU.
fn sort_indices_1d<S: MetalScalar>(u0: &[S], bins: &[usize], nb0: usize) -> SortedIndices1D<S> {
    let m = u0.len();
    let mut offsets = vec![0u32; nb0 + 1];

    for &b in bins {
        offsets[b + 1] += 1;
    }

    for i in 0..nb0 {
        offsets[i + 1] += offsets[i];
    }

    let mut cursor = offsets[..nb0].to_vec();
    let mut u0_sorted = vec![S::ZERO; m];
    let mut perm = vec![0u32; m];

    for j in 0..m {
        let b = bins[j];
        let pos = cursor[b] as usize;
        cursor[b] += 1;
        u0_sorted[pos] = u0[j];
        perm[pos] = j as u32;
    }

    (u0_sorted, perm, offsets)
}

#[inline]
fn upload_u32_into(data: &[u32], dst: &mut SharedMetalBuffer) {
    if !data.is_empty() {
        dst.as_mut_slice::<u32>(data.len()).copy_from_slice(data);
    }
}

/// Counting-sort 1D coordinates `u0` and strengths `c` into CSR bins `0..nb0`.
fn sort_points_1d<S: MetalScalar>(
    u0: &[S],
    c: &[Complex<S>],
    bins: &[usize],
    nb0: usize,
) -> SortedPoints1D<S> {
    let m = u0.len();
    let mut offsets = vec![0u32; nb0 + 1];

    for &b in bins {
        offsets[b + 1] += 1;
    }

    for i in 0..nb0 {
        offsets[i + 1] += offsets[i];
    }

    let mut cursor = offsets[..nb0].to_vec();
    let mut u0_sorted = vec![S::ZERO; m];
    let mut c_sorted = vec![Complex::new(S::ZERO, S::ZERO); m];

    for j in 0..m {
        let b = bins[j];
        let pos = cursor[b] as usize;
        cursor[b] += 1;
        u0_sorted[pos] = u0[j];
        c_sorted[pos] = c[j];
    }

    (u0_sorted, c_sorted, offsets)
}

/// Counting-sort 2D coordinates `(u0, u1)` and strengths `c` into CSR bins `0..(nb0 * nb1)`.
fn sort_points_2d<S: MetalScalar>(
    u0: &[S],
    u1: &[S],
    c: &[Complex<S>],
    bins: &[usize],
    total_bins: usize,
) -> SortedPoints2D<S> {
    let m = u0.len();
    let mut offsets = vec![0u32; total_bins + 1];

    for &b in bins {
        offsets[b + 1] += 1;
    }

    for i in 0..total_bins {
        offsets[i + 1] += offsets[i];
    }

    let mut cursor = offsets[..total_bins].to_vec();
    let mut u0_sorted = vec![S::ZERO; m];
    let mut u1_sorted = vec![S::ZERO; m];
    let mut c_sorted = vec![Complex::new(S::ZERO, S::ZERO); m];

    for j in 0..m {
        let b = bins[j];
        let pos = cursor[b] as usize;
        cursor[b] += 1;
        u0_sorted[pos] = u0[j];
        u1_sorted[pos] = u1[j];
        c_sorted[pos] = c[j];
    }

    (u0_sorted, u1_sorted, c_sorted, offsets)
}

/// Counting-sort 3D coordinates `(u0, u1, u2)` and strengths `c` into CSR bins `0..(nb0 * nb1 * nb2)`.
fn sort_points_3d<S: MetalScalar>(
    u0: &[S],
    u1: &[S],
    u2: &[S],
    c: &[Complex<S>],
    bins: &[usize],
    total_bins: usize,
) -> SortedPoints3D<S> {
    let m = u0.len();
    let mut offsets = vec![0u32; total_bins + 1];

    for &b in bins {
        offsets[b + 1] += 1;
    }

    for i in 0..total_bins {
        offsets[i + 1] += offsets[i];
    }

    let mut cursor = offsets[..total_bins].to_vec();
    let mut u0_sorted = vec![S::ZERO; m];
    let mut u1_sorted = vec![S::ZERO; m];
    let mut u2_sorted = vec![S::ZERO; m];
    let mut c_sorted = vec![Complex::new(S::ZERO, S::ZERO); m];

    for j in 0..m {
        let b = bins[j];
        let pos = cursor[b] as usize;
        cursor[b] += 1;
        u0_sorted[pos] = u0[j];
        u1_sorted[pos] = u1[j];
        u2_sorted[pos] = u2[j];
        c_sorted[pos] = c[j];
    }

    (u0_sorted, u1_sorted, u2_sorted, c_sorted, offsets)
}

// ============================================================================
// 1D GPU NUFFT Plan
// ============================================================================

/// Apple Silicon Metal GPU 1D Non-Uniform FFT plan (Types 1 & 2) for FP32 (`f32`) and
/// ~48-bit double-single (`f64`).
///
/// Matches [`furrier_core::NufftPlan1D`] sign conventions (`Direction::Forward` uses `-i`,
/// `Direction::Inverse` uses `+i`) and centered integer mode ordering
/// `k ∈ [-(N / 2), (N - 1) / 2]`.
///
/// ```rust
/// use furrier_core::{Complex64, Direction, NufftOptions};
/// use furrier_metal::{MetalContext, MetalNufftPlan1D};
///
/// if MetalContext::global().is_some() {
///     let plan = MetalNufftPlan1D::<f64>::new(32, NufftOptions::new(1e-10)).unwrap();
///     let x = [0.2_f64, 1.3, 4.1];
///     let c = [Complex64::new(1.0, 0.0); 3];
///     let modes = plan.type1(&x, &c, Direction::Forward).unwrap();
///     assert_eq!(modes.len(), 32);
/// }
/// ```
pub struct MetalNufftPlan1D<S: MetalScalar> {
    num_modes: usize,
    grid_len: usize,
    kernel_width: usize,
    beta: f64,
    tol: f64,
    oversample: f64,
    bin_size: usize,
    num_bins: usize,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    deconv0: SharedMetalBuffer,
    fft: MetalFftPlan<S>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalNufftPlan1D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalNufftPlan1D")
            .field("scalar", &S::LABEL)
            .field("num_modes", &self.num_modes)
            .field("grid_len", &self.grid_len)
            .field("kernel_width", &self.kernel_width)
            .field("tol", &self.tol)
            .finish()
    }
}

impl<S: MetalScalar> MetalNufftPlan1D<S> {
    /// Construct a reusable 1D GPU NUFFT plan for `num_modes >= 1` centered Fourier modes.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `num_modes == 0`, `options` is invalid, or dimensions
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if the fine grid exceeds `u32::MAX`, or
    /// [`MetalFftError::Metal`] if the Metal device, shaders, or buffers fail to initialize.
    pub fn new(num_modes: usize, options: NufftOptions) -> Result<Self, MetalFftError> {
        if num_modes == 0 {
            return Err(FftError::ZeroLength.into());
        }

        validate_options(options)?;
        let _ = to_u32(num_modes)?;

        let (kernel_width, beta) = choose_es_params(options.tol, options.oversample);
        let grid_len = choose_grid_len(num_modes, kernel_width, options.oversample)?;
        let (bin_size, num_bins) = choose_bin_grid(grid_len, kernel_width, BASE_BIN_1D);

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_extra(kernels)?;
        let fft = MetalFftPlan::<S>::new(grid_len)?;
        let quad = EsFourierQuad::new(beta);
        let deconv0 = build_deconv_table::<S>(ctx, num_modes, grid_len, kernel_width, &quad)?;

        Ok(Self {
            num_modes,
            grid_len,
            kernel_width,
            beta,
            tol: options.tol,
            oversample: options.oversample,
            bin_size,
            num_bins,
            ctx,
            kernels,
            deconv0,
            fft,
            _scalar: PhantomData,
        })
    }

    /// Number of centered integer Fourier modes `N`.
    #[must_use]
    #[inline]
    pub fn num_modes(&self) -> usize {
        self.num_modes
    }

    /// Oversampled 7-smooth fine FFT grid length `nf`.
    #[must_use]
    #[inline]
    pub fn grid_len(&self) -> usize {
        self.grid_len
    }

    /// ES spreading kernel support width `w` (in fine-grid cells).
    #[must_use]
    #[inline]
    pub fn kernel_width(&self) -> usize {
        self.kernel_width
    }

    /// Target relative error tolerance.
    #[must_use]
    #[inline]
    pub fn tol(&self) -> f64 {
        self.tol
    }

    /// Fine-grid oversampling ratio `σ_os`.
    #[must_use]
    #[inline]
    pub fn oversample(&self) -> f64 {
        self.oversample
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    /// Execute 1D Type-1 GPU NUFFT (non-uniform points `x` -> centered modes `modes_out`),
    /// reusing pooled GPU arena storage in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on mismatched lengths, non-finite coordinates, or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if point counts exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU allocation or command-buffer execution fails.
    pub fn type1_with(
        &self,
        x: &[S],
        strengths: &[Complex<S>],
        modes_out: &mut [Complex<S>],
        direction: Direction,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if x.len() != strengths.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: strengths.len(),
            }
            .into());
        }

        if modes_out.len() != self.num_modes {
            return Err(FftError::LengthMismatch {
                expected: self.num_modes,
                actual: modes_out.len(),
            }
            .into());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;

        if x.is_empty() {
            modes_out.fill(Complex::new(S::ZERO, S::ZERO));
            return Ok(());
        }

        let _ = to_u32(x.len())?;
        let inv_h = (self.grid_len as f64) / TAU;
        let mut u0 = Vec::with_capacity(x.len());
        let mut bins = Vec::with_capacity(x.len());

        for &xj in x {
            let (u, cell) = fold_to_grid_scalar(xj, self.grid_len, inv_h);
            u0.push(u);
            bins.push((cell / self.bin_size).min(self.num_bins - 1));
        }

        let (u0_sorted, c_sorted, offsets) = sort_points_1d(&u0, strengths, &bins, self.num_bins);

        let u0_bytes = x
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let c_bytes = x
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let off_bytes = offsets
            .len()
            .checked_mul(size_of::<u32>())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = self
            .num_modes
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let fine_bytes = self
            .grid_len
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let arena_bytes =
            crate::plan1d::checked_align_up(fine_bytes, crate::plan1d::SUB_BUFFER_ALIGN)
                .ok_or(FftError::SizeOverflow)?
                .checked_add(self.fft.checked_scratch_bytes(1)?)
                .ok_or(FftError::SizeOverflow)?;

        let (u0_buf, c_buf, off_buf, out_buf, arena) = workspace.acquire_nufft_staging_and_arena(
            u0_bytes,
            c_bytes,
            off_bytes,
            out_bytes,
            arena_bytes,
        )?;

        S::upload_real(&u0_sorted, u0_buf);
        S::upload_complex(&c_sorted, c_buf);
        upload_u32_into(&offsets, off_buf);

        let params = make_nufft_params::<S>(
            [self.num_modes, 1, 1],
            [self.grid_len, 1, 1],
            [self.num_bins, 1, 1],
            [self.bin_size, 1, 1],
            x.len(),
            self.kernel_width,
            self.beta,
        )?;

        let mut graph = MetalFftGraph::with_context(self.ctx);
        let fine_grid = graph.alloc_transient(fine_bytes)?;

        graph.recorder_mut().push_1d(
            S::pipe_nufft_spread_1d(self.kernels),
            &[
                PassBufferBinding::new(0, &*u0_buf),
                PassBufferBinding::new(1, &*c_buf),
                PassBufferBinding::new(2, &*off_buf),
                PassBufferBinding::new(3, fine_grid),
            ],
            4,
            crate::plan1d::ParamBox::Nufft(params),
            self.grid_len,
        );

        self.fft.encode_shared(
            fine_grid,
            GraphScratch::Auto,
            1,
            direction,
            Normalization::Unnormalized,
            &mut graph,
        )?;

        graph.recorder_mut().push_1d(
            S::pipe_nufft_deconv_extract_1d(self.kernels),
            &[
                PassBufferBinding::new(0, fine_grid),
                PassBufferBinding::new(1, &*out_buf),
                PassBufferBinding::new(2, &self.deconv0),
            ],
            3,
            crate::plan1d::ParamBox::Nufft(params),
            self.num_modes,
        );

        // SAFETY: All pooled staging buffers and arena are disjoint and exclusively borrowed here.
        unsafe { graph.execute_with_arena(arena)? };

        S::download_complex(out_buf, modes_out);
        Ok(())
    }

    /// Execute 1D Type-1 GPU NUFFT directly between caller-owned UMA [`SharedMetalBuffer`]s
    /// (`strengths` -> `modes_out`), reusing pooled scratch buffers in `workspace` with zero CPU
    /// copy of `strengths` or `modes_out`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on non-finite coordinates or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if point counts exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if buffers are undersized or GPU execution fails.
    pub fn type1_shared_with(
        &self,
        x: &[S],
        strengths: &SharedMetalBuffer,
        modes_out: &mut SharedMetalBuffer,
        direction: Direction,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        validate_finite(x, "NUFFT coordinates must be finite")?;

        let in_bytes = x
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = self
            .num_modes
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if strengths.logical_bytes() < in_bytes {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalNufftPlan1D strengths".into(),
            }
            .into());
        }

        if modes_out.logical_bytes() < out_bytes {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalNufftPlan1D modes_out".into(),
            }
            .into());
        }

        if x.is_empty() {
            let zeros = vec![Complex::new(S::ZERO, S::ZERO); self.num_modes];
            S::upload_complex(&zeros, modes_out);
            return Ok(());
        }

        let _ = to_u32(x.len())?;
        let inv_h = (self.grid_len as f64) / TAU;
        let mut u0 = Vec::with_capacity(x.len());
        let mut bins = Vec::with_capacity(x.len());

        for &xj in x {
            let (u, cell) = fold_to_grid_scalar(xj, self.grid_len, inv_h);
            u0.push(u);
            bins.push((cell / self.bin_size).min(self.num_bins - 1));
        }

        let (u0_sorted, perm, offsets) = sort_indices_1d(&u0, &bins, self.num_bins);

        let u0_bytes = x
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let perm_bytes = x
            .len()
            .checked_mul(size_of::<u32>())
            .ok_or(FftError::SizeOverflow)?;
        let off_bytes = offsets
            .len()
            .checked_mul(size_of::<u32>())
            .ok_or(FftError::SizeOverflow)?;
        let fine_bytes = self
            .grid_len
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let arena_bytes =
            crate::plan1d::checked_align_up(fine_bytes, crate::plan1d::SUB_BUFFER_ALIGN)
                .ok_or(FftError::SizeOverflow)?
                .checked_add(self.fft.checked_scratch_bytes(1)?)
                .ok_or(FftError::SizeOverflow)?;

        let (u0_buf, perm_buf, off_buf, _unused, arena) = workspace
            .acquire_nufft_staging_and_arena(u0_bytes, perm_bytes, off_bytes, 1, arena_bytes)?;

        S::upload_real(&u0_sorted, u0_buf);
        upload_u32_into(&perm, perm_buf);
        upload_u32_into(&offsets, off_buf);

        let params = make_nufft_params::<S>(
            [self.num_modes, 1, 1],
            [self.grid_len, 1, 1],
            [self.num_bins, 1, 1],
            [self.bin_size, 1, 1],
            x.len(),
            self.kernel_width,
            self.beta,
        )?;

        let mut graph = MetalFftGraph::with_context(self.ctx);
        let fine_grid = graph.alloc_transient(fine_bytes)?;

        graph.recorder_mut().push_1d(
            S::pipe_nufft_spread_1d_indexed(self.kernels),
            &[
                PassBufferBinding::new(0, &*u0_buf),
                PassBufferBinding::new(1, strengths),
                PassBufferBinding::new(2, &*perm_buf),
                PassBufferBinding::new(3, &*off_buf),
                PassBufferBinding::new(4, fine_grid),
            ],
            5,
            crate::plan1d::ParamBox::Nufft(params),
            self.grid_len,
        );

        self.fft.encode_shared(
            fine_grid,
            GraphScratch::Auto,
            1,
            direction,
            Normalization::Unnormalized,
            &mut graph,
        )?;

        graph.recorder_mut().push_1d(
            S::pipe_nufft_deconv_extract_1d(self.kernels),
            &[
                PassBufferBinding::new(0, fine_grid),
                PassBufferBinding::new(1, &*modes_out),
                PassBufferBinding::new(2, &self.deconv0),
            ],
            3,
            crate::plan1d::ParamBox::Nufft(params),
            self.num_modes,
        );

        // SAFETY: All buffers are verified large enough and exclusively borrowed for `modes_out`.
        unsafe { graph.execute_with_arena(arena)? };

        Ok(())
    }

    /// Execute 1D Type-1 GPU NUFFT writing modes directly into a caller-owned UMA
    /// [`SharedMetalBuffer`] (`modes_out`) with zero host copy of `strengths` or `modes_out`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on non-finite coordinates or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if point counts exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if buffers are undersized or GPU execution fails.
    pub fn type1_shared(
        &self,
        x: &[S],
        strengths: &SharedMetalBuffer,
        modes_out: &mut SharedMetalBuffer,
        direction: Direction,
    ) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.type1_shared_with(x, strengths, modes_out, direction, &mut ws)
    }

    /// Execute 1D Type-2 GPU NUFFT directly between caller-owned UMA [`SharedMetalBuffer`]s
    /// (`modes` -> `out`), reusing pooled coordinate/arena buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on non-finite coordinates or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if point counts exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if buffers are undersized or GPU execution fails.
    pub fn type2_shared_with(
        &self,
        x: &[S],
        modes: &SharedMetalBuffer,
        out: &mut SharedMetalBuffer,
        direction: Direction,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        validate_finite(x, "NUFFT coordinates must be finite")?;

        let mode_bytes = self
            .num_modes
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = x
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if modes.logical_bytes() < mode_bytes {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalNufftPlan1D modes".into(),
            }
            .into());
        }

        if out.logical_bytes() < out_bytes {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalNufftPlan1D output".into(),
            }
            .into());
        }

        if x.is_empty() {
            return Ok(());
        }

        let _ = to_u32(x.len())?;
        let inv_h = (self.grid_len as f64) / TAU;
        let u0: Vec<S> = x
            .iter()
            .map(|&xj| fold_to_grid_scalar(xj, self.grid_len, inv_h).0)
            .collect();

        let u0_bytes = x
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let fine_bytes = self
            .grid_len
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let arena_bytes =
            crate::plan1d::checked_align_up(fine_bytes, crate::plan1d::SUB_BUFFER_ALIGN)
                .ok_or(FftError::SizeOverflow)?
                .checked_add(self.fft.checked_scratch_bytes(1)?)
                .ok_or(FftError::SizeOverflow)?;

        let (u0_buf, _u1, _u2, _u3, arena) =
            workspace.acquire_nufft_staging_and_arena(u0_bytes, 1, 1, 1, arena_bytes)?;
        S::upload_real(&u0, u0_buf);

        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_type2_from_buf(u0_buf, modes.into(), out, x.len(), direction, &mut graph)?;

        // SAFETY: Buffers are verified large enough and exclusively borrowed for `out`.
        unsafe { graph.execute_with_arena(arena)? };

        Ok(())
    }

    /// Execute 1D Type-2 GPU NUFFT directly between caller-owned UMA [`SharedMetalBuffer`]s
    /// (`modes` -> `out`) with zero host copies of spectral modes or evaluations.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on non-finite coordinates or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if point counts exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if buffers are undersized or GPU execution fails.
    pub fn type2_shared(
        &self,
        x: &[S],
        modes: &SharedMetalBuffer,
        out: &mut SharedMetalBuffer,
        direction: Direction,
    ) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.type2_shared_with(x, modes, out, direction, &mut ws)
    }

    /// Execute 1D Type-1 GPU NUFFT returning a newly allocated mode vector.
    ///
    /// # Errors
    ///
    /// See [`Self::type1_with`].
    pub fn type1(
        &self,
        x: &[S],
        strengths: &[Complex<S>],
        direction: Direction,
    ) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.num_modes];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.type1_with(x, strengths, &mut out, direction, &mut ws)?;
        Ok(out)
    }

    fn encode_type2_from_buf<'b>(
        &'b self,
        u0_buf: &'b SharedMetalBuffer,
        modes_buf: GraphBuffer<'b>,
        out_buf: &'b SharedMetalBuffer,
        num_points: usize,
        direction: Direction,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        let fine_bytes = self
            .grid_len
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let fine_grid = graph.alloc_transient(fine_bytes)?;

        let params = make_nufft_params::<S>(
            [self.num_modes, 1, 1],
            [self.grid_len, 1, 1],
            [self.num_bins, 1, 1],
            [self.bin_size, 1, 1],
            num_points,
            self.kernel_width,
            self.beta,
        )?;

        graph.recorder_mut().push_1d(
            S::pipe_nufft_deconv_pad_1d(self.kernels),
            &[
                PassBufferBinding::new(0, modes_buf),
                PassBufferBinding::new(1, fine_grid),
                PassBufferBinding::new(2, &self.deconv0),
            ],
            3,
            crate::plan1d::ParamBox::Nufft(params),
            self.grid_len,
        );

        self.fft.encode_shared(
            fine_grid,
            GraphScratch::Auto,
            1,
            direction,
            Normalization::Unnormalized,
            graph,
        )?;

        graph.recorder_mut().push_1d(
            S::pipe_nufft_interp_1d(self.kernels),
            &[
                PassBufferBinding::new(0, u0_buf),
                PassBufferBinding::new(1, fine_grid),
                PassBufferBinding::new(2, out_buf),
            ],
            3,
            crate::plan1d::ParamBox::Nufft(params),
            num_points,
        );

        Ok(())
    }

    /// Execute 1D Type-2 GPU NUFFT (centered modes -> non-uniform target evaluations `out`),
    /// reusing pooled GPU arena storage in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on mismatched lengths, non-finite coordinates, or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if point counts exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU allocation or command-buffer execution fails.
    pub fn type2_with(
        &self,
        x: &[S],
        modes: &[Complex<S>],
        out: &mut [Complex<S>],
        direction: Direction,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if modes.len() != self.num_modes {
            return Err(FftError::LengthMismatch {
                expected: self.num_modes,
                actual: modes.len(),
            }
            .into());
        }

        if out.len() != x.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: out.len(),
            }
            .into());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;

        if x.is_empty() {
            return Ok(());
        }

        let _ = to_u32(x.len())?;
        let inv_h = (self.grid_len as f64) / TAU;
        let u0: Vec<S> = x
            .iter()
            .map(|&xj| fold_to_grid_scalar(xj, self.grid_len, inv_h).0)
            .collect();

        let u0_bytes = x
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let mode_bytes = self
            .num_modes
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = x
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let fine_bytes = self
            .grid_len
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let arena_bytes =
            crate::plan1d::checked_align_up(fine_bytes, crate::plan1d::SUB_BUFFER_ALIGN)
                .ok_or(FftError::SizeOverflow)?
                .checked_add(self.fft.checked_scratch_bytes(1)?)
                .ok_or(FftError::SizeOverflow)?;

        let (u0_buf, modes_buf, out_buf, _u3, arena) = workspace.acquire_nufft_staging_and_arena(
            u0_bytes,
            mode_bytes,
            out_bytes,
            1,
            arena_bytes,
        )?;

        S::upload_real(&u0, u0_buf);
        S::upload_complex(modes, modes_buf);

        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_type2_from_buf(
            u0_buf,
            GraphBuffer::External(&*modes_buf),
            out_buf,
            x.len(),
            direction,
            &mut graph,
        )?;

        // SAFETY: All pooled staging buffers and arena are disjoint and exclusively borrowed here.
        unsafe { graph.execute_with_arena(arena)? };

        S::download_complex(out_buf, out);
        Ok(())
    }

    /// Execute 1D Type-2 GPU NUFFT returning a newly allocated evaluation vector.
    ///
    /// # Errors
    ///
    /// See [`Self::type2_with`].
    pub fn type2(
        &self,
        x: &[S],
        modes: &[Complex<S>],
        direction: Direction,
    ) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); x.len()];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.type2_with(x, modes, &mut out, direction, &mut ws)?;
        Ok(out)
    }
}

// ============================================================================
// 2D GPU NUFFT Plan
// ============================================================================

/// Apple Silicon Metal GPU 2D Non-Uniform FFT plan (Types 1 & 2) for FP32 (`f32`) and
/// ~48-bit double-single (`f64`).
///
/// Row-major mode shape `(n0, n1)` with centered mode indices matching [`furrier_core::NufftPlan2D`].
pub struct MetalNufftPlan2D<S: MetalScalar> {
    n0: usize,
    n1: usize,
    nf0: usize,
    nf1: usize,
    kernel_width: usize,
    beta: f64,
    tol: f64,
    oversample: f64,
    bin_size0: usize,
    bin_size1: usize,
    nb0: usize,
    nb1: usize,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    deconv0: SharedMetalBuffer,
    deconv1: SharedMetalBuffer,
    fft: MetalFftPlan2D<S>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalNufftPlan2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalNufftPlan2D")
            .field("scalar", &S::LABEL)
            .field("shape", &(self.n0, self.n1))
            .field("grid_shape", &(self.nf0, self.nf1))
            .field("kernel_width", &self.kernel_width)
            .field("tol", &self.tol)
            .finish()
    }
}

impl<S: MetalScalar> MetalNufftPlan2D<S> {
    /// Construct a reusable 2D GPU NUFFT plan for `(n0, n1)` centered modes (`n0 >= 1, n1 >= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if any dimension is `0`, `options` is invalid, or sizes
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if grid totals exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if the Metal device, shaders, or buffers fail to initialize.
    pub fn new(n0: usize, n1: usize, options: NufftOptions) -> Result<Self, MetalFftError> {
        if n0 == 0 || n1 == 0 {
            return Err(FftError::ZeroLength.into());
        }

        validate_options(options)?;
        let total_modes = n0.checked_mul(n1).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_modes)?;

        let axis_tol = (options.tol * 0.5).max(f64::MIN_POSITIVE);
        let (kernel_width, beta) = choose_es_params(axis_tol, options.oversample);
        let nf0 = choose_grid_len(n0, kernel_width, options.oversample)?;
        let nf1 = choose_grid_len(n1, kernel_width, options.oversample)?;
        let total_grid = nf0.checked_mul(nf1).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_grid)?;

        let (bin_size0, nb0) = choose_bin_grid(nf0, kernel_width, BASE_BIN_2D);
        let (bin_size1, nb1) = choose_bin_grid(nf1, kernel_width, BASE_BIN_2D);

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_extra(kernels)?;
        let fft = MetalFftPlan2D::<S>::new(nf0, nf1)?;
        let quad = EsFourierQuad::new(beta);
        let deconv0 = build_deconv_table::<S>(ctx, n0, nf0, kernel_width, &quad)?;
        let deconv1 = build_deconv_table::<S>(ctx, n1, nf1, kernel_width, &quad)?;

        Ok(Self {
            n0,
            n1,
            nf0,
            nf1,
            kernel_width,
            beta,
            tol: options.tol,
            oversample: options.oversample,
            bin_size0,
            bin_size1,
            nb0,
            nb1,
            ctx,
            kernels,
            deconv0,
            deconv1,
            fft,
            _scalar: PhantomData,
        })
    }

    /// Mode grid shape `(n0, n1)` in row-major order.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.n0, self.n1)
    }

    /// Total centered modes `n0 * n1`.
    #[must_use]
    #[inline]
    pub fn num_modes(&self) -> usize {
        self.n0 * self.n1
    }

    /// Oversampled 7-smooth fine FFT grid shape `(nf0, nf1)`.
    #[must_use]
    #[inline]
    pub fn grid_shape(&self) -> (usize, usize) {
        (self.nf0, self.nf1)
    }

    /// ES spreading kernel support width `w` per axis.
    #[must_use]
    #[inline]
    pub fn kernel_width(&self) -> usize {
        self.kernel_width
    }

    /// Target relative error tolerance.
    #[must_use]
    #[inline]
    pub fn tol(&self) -> f64 {
        self.tol
    }

    /// Fine-grid oversampling ratio `σ_os`.
    #[must_use]
    #[inline]
    pub fn oversample(&self) -> f64 {
        self.oversample
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    /// Execute 2D Type-1 GPU NUFFT reusing pooled GPU arena storage in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on mismatched lengths, non-finite coordinates, or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if point counts exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU allocation or command-buffer execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn type1_with(
        &self,
        x: &[S],
        y: &[S],
        strengths: &[Complex<S>],
        modes_out: &mut [Complex<S>],
        direction: Direction,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if x.len() != y.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            }
            .into());
        }

        if x.len() != strengths.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: strengths.len(),
            }
            .into());
        }

        if modes_out.len() != self.num_modes() {
            return Err(FftError::LengthMismatch {
                expected: self.num_modes(),
                actual: modes_out.len(),
            }
            .into());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;
        validate_finite(y, "NUFFT coordinates must be finite")?;

        if x.is_empty() {
            modes_out.fill(Complex::new(S::ZERO, S::ZERO));
            return Ok(());
        }

        let _ = to_u32(x.len())?;
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;

        let mut u0 = Vec::with_capacity(x.len());
        let mut u1 = Vec::with_capacity(x.len());
        let mut bins = Vec::with_capacity(x.len());

        for j in 0..x.len() {
            let (v0, c0) = fold_to_grid_scalar(x[j], self.nf0, inv_h0);
            let (v1, c1) = fold_to_grid_scalar(y[j], self.nf1, inv_h1);
            let b0 = (c0 / self.bin_size0).min(self.nb0 - 1);
            let b1 = (c1 / self.bin_size1).min(self.nb1 - 1);

            u0.push(v0);
            u1.push(v1);
            bins.push(b0 * self.nb1 + b1);
        }

        let total_bins = self.nb0 * self.nb1;
        let (u0_sorted, u1_sorted, c_sorted, offsets) =
            sort_points_2d(&u0, &u1, strengths, &bins, total_bins);

        let u0_buf = S::alloc_real_table(self.ctx, &u0_sorted)?;
        let u1_buf = S::alloc_real_table(self.ctx, &u1_sorted)?;
        let c_buf = alloc_complex_buffer(self.ctx, &c_sorted)?;
        let off_buf = alloc_u32_buffer(self.ctx, &offsets)?;

        let out_bytes = self
            .num_modes()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_buf = self.ctx.alloc_shared_bytes(out_bytes)?;

        let fine_total = self.nf0 * self.nf1;
        let fine_bytes = fine_total
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        let params = make_nufft_params::<S>(
            [self.n0, self.n1, 1],
            [self.nf0, self.nf1, 1],
            [self.nb0, self.nb1, 1],
            [self.bin_size0, self.bin_size1, 1],
            x.len(),
            self.kernel_width,
            self.beta,
        )?;

        let mut graph = MetalFftGraph::with_context(self.ctx);
        let fine_grid = graph.alloc_transient(fine_bytes)?;

        graph.recorder_mut().push_1d(
            S::pipe_nufft_spread_2d(self.kernels),
            &[
                PassBufferBinding::new(0, &u0_buf),
                PassBufferBinding::new(1, &u1_buf),
                PassBufferBinding::new(2, &c_buf),
                PassBufferBinding::new(3, &off_buf),
                PassBufferBinding::new(4, fine_grid),
            ],
            5,
            crate::plan1d::ParamBox::Nufft(params),
            fine_total,
        );

        self.fft.encode_shared(
            fine_grid,
            GraphScratch::Auto,
            1,
            direction,
            Normalization::Unnormalized,
            &mut graph,
        )?;

        graph.recorder_mut().push_1d(
            S::pipe_nufft_deconv_extract_2d(self.kernels),
            &[
                PassBufferBinding::new(0, fine_grid),
                PassBufferBinding::new(1, &out_buf),
                PassBufferBinding::new(2, &self.deconv0),
                PassBufferBinding::new(3, &self.deconv1),
            ],
            4,
            crate::plan1d::ParamBox::Nufft(params),
            self.num_modes(),
        );

        // SAFETY: All buffers are exclusively owned for the duration of this call.
        unsafe { graph.execute_with_workspace(workspace)? };

        S::download_complex(&out_buf, modes_out);
        Ok(())
    }

    /// Execute 2D Type-1 GPU NUFFT returning a newly allocated row-major mode vector.
    ///
    /// # Errors
    ///
    /// See [`Self::type1_with`].
    pub fn type1(
        &self,
        x: &[S],
        y: &[S],
        strengths: &[Complex<S>],
        direction: Direction,
    ) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.num_modes()];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.type1_with(x, y, strengths, &mut out, direction, &mut ws)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_type2_from_buf<'b>(
        &'b self,
        u0_buf: &'b SharedMetalBuffer,
        u1_buf: &'b SharedMetalBuffer,
        modes_buf: GraphBuffer<'b>,
        out_buf: &'b SharedMetalBuffer,
        num_points: usize,
        direction: Direction,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        let fine_total = self.nf0 * self.nf1;
        let fine_bytes = fine_total
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let fine_grid = graph.alloc_transient(fine_bytes)?;

        let params = make_nufft_params::<S>(
            [self.n0, self.n1, 1],
            [self.nf0, self.nf1, 1],
            [self.nb0, self.nb1, 1],
            [self.bin_size0, self.bin_size1, 1],
            num_points,
            self.kernel_width,
            self.beta,
        )?;

        graph.recorder_mut().push_1d(
            S::pipe_nufft_deconv_pad_2d(self.kernels),
            &[
                PassBufferBinding::new(0, modes_buf),
                PassBufferBinding::new(1, fine_grid),
                PassBufferBinding::new(2, &self.deconv0),
                PassBufferBinding::new(3, &self.deconv1),
            ],
            4,
            crate::plan1d::ParamBox::Nufft(params),
            fine_total,
        );

        self.fft.encode_shared(
            fine_grid,
            GraphScratch::Auto,
            1,
            direction,
            Normalization::Unnormalized,
            graph,
        )?;

        graph.recorder_mut().push_1d(
            S::pipe_nufft_interp_2d(self.kernels),
            &[
                PassBufferBinding::new(0, u0_buf),
                PassBufferBinding::new(1, u1_buf),
                PassBufferBinding::new(2, fine_grid),
                PassBufferBinding::new(3, out_buf),
            ],
            4,
            crate::plan1d::ParamBox::Nufft(params),
            num_points,
        );

        Ok(())
    }

    /// Execute 2D Type-2 GPU NUFFT reusing pooled GPU arena storage in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on mismatched lengths, non-finite coordinates, or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if point counts exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU allocation or command-buffer execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn type2_with(
        &self,
        x: &[S],
        y: &[S],
        modes: &[Complex<S>],
        out: &mut [Complex<S>],
        direction: Direction,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if x.len() != y.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            }
            .into());
        }

        if modes.len() != self.num_modes() {
            return Err(FftError::LengthMismatch {
                expected: self.num_modes(),
                actual: modes.len(),
            }
            .into());
        }

        if out.len() != x.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: out.len(),
            }
            .into());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;
        validate_finite(y, "NUFFT coordinates must be finite")?;

        if x.is_empty() {
            return Ok(());
        }

        let _ = to_u32(x.len())?;
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;

        let u0: Vec<S> = x
            .iter()
            .map(|&xj| fold_to_grid_scalar(xj, self.nf0, inv_h0).0)
            .collect();
        let u1: Vec<S> = y
            .iter()
            .map(|&yj| fold_to_grid_scalar(yj, self.nf1, inv_h1).0)
            .collect();

        let u0_buf = S::alloc_real_table(self.ctx, &u0)?;
        let u1_buf = S::alloc_real_table(self.ctx, &u1)?;
        let modes_buf = alloc_complex_buffer(self.ctx, modes)?;
        let out_bytes = x
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_buf = self.ctx.alloc_shared_bytes(out_bytes)?;

        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_type2_from_buf(
            &u0_buf,
            &u1_buf,
            GraphBuffer::External(&modes_buf),
            &out_buf,
            x.len(),
            direction,
            &mut graph,
        )?;

        // SAFETY: All buffers are exclusively owned for the duration of this call.
        unsafe { graph.execute_with_workspace(workspace)? };

        S::download_complex(&out_buf, out);
        Ok(())
    }

    /// Execute 2D Type-2 GPU NUFFT returning a newly allocated evaluation vector.
    ///
    /// # Errors
    ///
    /// See [`Self::type2_with`].
    pub fn type2(
        &self,
        x: &[S],
        y: &[S],
        modes: &[Complex<S>],
        direction: Direction,
    ) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); x.len()];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.type2_with(x, y, modes, &mut out, direction, &mut ws)?;
        Ok(out)
    }
}

// ============================================================================
// 3D GPU NUFFT Plan
// ============================================================================

/// Apple Silicon Metal GPU 3D Non-Uniform FFT plan (Types 1 & 2) for FP32 (`f32`) and
/// ~48-bit double-single (`f64`).
///
/// Row-major mode shape `(n0, n1, n2)` with centered mode indices matching
/// [`furrier_core::NufftPlan3D`].
pub struct MetalNufftPlan3D<S: MetalScalar> {
    n0: usize,
    n1: usize,
    n2: usize,
    nf0: usize,
    nf1: usize,
    nf2: usize,
    kernel_width: usize,
    beta: f64,
    tol: f64,
    oversample: f64,
    bin_size0: usize,
    bin_size1: usize,
    bin_size2: usize,
    nb0: usize,
    nb1: usize,
    nb2: usize,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    deconv0: SharedMetalBuffer,
    deconv1: SharedMetalBuffer,
    deconv2: SharedMetalBuffer,
    fft: MetalFftPlan3D<S>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalNufftPlan3D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalNufftPlan3D")
            .field("scalar", &S::LABEL)
            .field("shape", &(self.n0, self.n1, self.n2))
            .field("grid_shape", &(self.nf0, self.nf1, self.nf2))
            .field("kernel_width", &self.kernel_width)
            .field("tol", &self.tol)
            .finish()
    }
}

impl<S: MetalScalar> MetalNufftPlan3D<S> {
    /// Construct a reusable 3D GPU NUFFT plan for `(n0, n1, n2)` centered modes (all `>= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if any dimension is `0`, `options` is invalid, or sizes
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if volume totals exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if the Metal device, shaders, or buffers fail to initialize.
    pub fn new(
        n0: usize,
        n1: usize,
        n2: usize,
        options: NufftOptions,
    ) -> Result<Self, MetalFftError> {
        if n0 == 0 || n1 == 0 || n2 == 0 {
            return Err(FftError::ZeroLength.into());
        }

        validate_options(options)?;
        let total_modes = n0
            .checked_mul(n1)
            .and_then(|v| v.checked_mul(n2))
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_modes)?;

        let axis_tol = (options.tol / 3.0).max(f64::MIN_POSITIVE);
        let (kernel_width, beta) = choose_es_params(axis_tol, options.oversample);
        let nf0 = choose_grid_len(n0, kernel_width, options.oversample)?;
        let nf1 = choose_grid_len(n1, kernel_width, options.oversample)?;
        let nf2 = choose_grid_len(n2, kernel_width, options.oversample)?;
        let total_grid = nf0
            .checked_mul(nf1)
            .and_then(|v| v.checked_mul(nf2))
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_grid)?;

        let (bin_size0, nb0) = choose_bin_grid(nf0, kernel_width, BASE_BIN_3D);
        let (bin_size1, nb1) = choose_bin_grid(nf1, kernel_width, BASE_BIN_3D);
        let (bin_size2, nb2) = choose_bin_grid(nf2, kernel_width, BASE_BIN_3D);

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_extra(kernels)?;
        let fft = MetalFftPlan3D::<S>::new(nf0, nf1, nf2)?;
        let quad = EsFourierQuad::new(beta);
        let deconv0 = build_deconv_table::<S>(ctx, n0, nf0, kernel_width, &quad)?;
        let deconv1 = build_deconv_table::<S>(ctx, n1, nf1, kernel_width, &quad)?;
        let deconv2 = build_deconv_table::<S>(ctx, n2, nf2, kernel_width, &quad)?;

        Ok(Self {
            n0,
            n1,
            n2,
            nf0,
            nf1,
            nf2,
            kernel_width,
            beta,
            tol: options.tol,
            oversample: options.oversample,
            bin_size0,
            bin_size1,
            bin_size2,
            nb0,
            nb1,
            nb2,
            ctx,
            kernels,
            deconv0,
            deconv1,
            deconv2,
            fft,
            _scalar: PhantomData,
        })
    }

    /// Mode volume shape `(n0, n1, n2)` in row-major order.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.n0, self.n1, self.n2)
    }

    /// Total centered modes `n0 * n1 * n2`.
    #[must_use]
    #[inline]
    pub fn num_modes(&self) -> usize {
        self.n0 * self.n1 * self.n2
    }

    /// Oversampled 7-smooth fine FFT grid shape `(nf0, nf1, nf2)`.
    #[must_use]
    #[inline]
    pub fn grid_shape(&self) -> (usize, usize, usize) {
        (self.nf0, self.nf1, self.nf2)
    }

    /// ES spreading kernel support width `w` per axis.
    #[must_use]
    #[inline]
    pub fn kernel_width(&self) -> usize {
        self.kernel_width
    }

    /// Target relative error tolerance.
    #[must_use]
    #[inline]
    pub fn tol(&self) -> f64 {
        self.tol
    }

    /// Fine-grid oversampling ratio `σ_os`.
    #[must_use]
    #[inline]
    pub fn oversample(&self) -> f64 {
        self.oversample
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    /// Execute 3D Type-1 GPU NUFFT reusing pooled GPU arena storage in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on mismatched lengths, non-finite coordinates, or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if point counts exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU allocation or command-buffer execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn type1_with(
        &self,
        x: &[S],
        y: &[S],
        z: &[S],
        strengths: &[Complex<S>],
        modes_out: &mut [Complex<S>],
        direction: Direction,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if x.len() != y.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            }
            .into());
        }

        if x.len() != z.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: z.len(),
            }
            .into());
        }

        if x.len() != strengths.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: strengths.len(),
            }
            .into());
        }

        if modes_out.len() != self.num_modes() {
            return Err(FftError::LengthMismatch {
                expected: self.num_modes(),
                actual: modes_out.len(),
            }
            .into());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;
        validate_finite(y, "NUFFT coordinates must be finite")?;
        validate_finite(z, "NUFFT coordinates must be finite")?;

        if x.is_empty() {
            modes_out.fill(Complex::new(S::ZERO, S::ZERO));
            return Ok(());
        }

        let _ = to_u32(x.len())?;
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;
        let inv_h2 = (self.nf2 as f64) / TAU;

        let mut u0 = Vec::with_capacity(x.len());
        let mut u1 = Vec::with_capacity(x.len());
        let mut u2 = Vec::with_capacity(x.len());
        let mut bins = Vec::with_capacity(x.len());

        for j in 0..x.len() {
            let (v0, c0) = fold_to_grid_scalar(x[j], self.nf0, inv_h0);
            let (v1, c1) = fold_to_grid_scalar(y[j], self.nf1, inv_h1);
            let (v2, c2) = fold_to_grid_scalar(z[j], self.nf2, inv_h2);
            let b0 = (c0 / self.bin_size0).min(self.nb0 - 1);
            let b1 = (c1 / self.bin_size1).min(self.nb1 - 1);
            let b2 = (c2 / self.bin_size2).min(self.nb2 - 1);

            u0.push(v0);
            u1.push(v1);
            u2.push(v2);
            bins.push((b0 * self.nb1 + b1) * self.nb2 + b2);
        }

        let total_bins = self.nb0 * self.nb1 * self.nb2;
        let (u0_sorted, u1_sorted, u2_sorted, c_sorted, offsets) =
            sort_points_3d(&u0, &u1, &u2, strengths, &bins, total_bins);

        let u0_buf = S::alloc_real_table(self.ctx, &u0_sorted)?;
        let u1_buf = S::alloc_real_table(self.ctx, &u1_sorted)?;
        let u2_buf = S::alloc_real_table(self.ctx, &u2_sorted)?;
        let c_buf = alloc_complex_buffer(self.ctx, &c_sorted)?;
        let off_buf = alloc_u32_buffer(self.ctx, &offsets)?;

        let out_bytes = self
            .num_modes()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_buf = self.ctx.alloc_shared_bytes(out_bytes)?;

        let fine_total = self.nf0 * self.nf1 * self.nf2;
        let fine_bytes = fine_total
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        let params = make_nufft_params::<S>(
            [self.n0, self.n1, self.n2],
            [self.nf0, self.nf1, self.nf2],
            [self.nb0, self.nb1, self.nb2],
            [self.bin_size0, self.bin_size1, self.bin_size2],
            x.len(),
            self.kernel_width,
            self.beta,
        )?;

        let mut graph = MetalFftGraph::with_context(self.ctx);
        let fine_grid = graph.alloc_transient(fine_bytes)?;

        graph.recorder_mut().push_1d(
            S::pipe_nufft_spread_3d(self.kernels),
            &[
                PassBufferBinding::new(0, &u0_buf),
                PassBufferBinding::new(1, &u1_buf),
                PassBufferBinding::new(2, &u2_buf),
                PassBufferBinding::new(3, &c_buf),
                PassBufferBinding::new(4, &off_buf),
                PassBufferBinding::new(5, fine_grid),
            ],
            6,
            crate::plan1d::ParamBox::Nufft(params),
            fine_total,
        );

        self.fft.encode_shared(
            fine_grid,
            GraphScratch::Auto,
            1,
            direction,
            Normalization::Unnormalized,
            &mut graph,
        )?;

        graph.recorder_mut().push_1d(
            S::pipe_nufft_deconv_extract_3d(self.kernels),
            &[
                PassBufferBinding::new(0, fine_grid),
                PassBufferBinding::new(1, &out_buf),
                PassBufferBinding::new(2, &self.deconv0),
                PassBufferBinding::new(3, &self.deconv1),
                PassBufferBinding::new(4, &self.deconv2),
            ],
            5,
            crate::plan1d::ParamBox::Nufft(params),
            self.num_modes(),
        );

        // SAFETY: All buffers are exclusively owned for the duration of this call.
        unsafe { graph.execute_with_workspace(workspace)? };

        S::download_complex(&out_buf, modes_out);
        Ok(())
    }

    /// Execute 3D Type-1 GPU NUFFT returning a newly allocated row-major mode volume.
    ///
    /// # Errors
    ///
    /// See [`Self::type1_with`].
    pub fn type1(
        &self,
        x: &[S],
        y: &[S],
        z: &[S],
        strengths: &[Complex<S>],
        direction: Direction,
    ) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.num_modes()];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.type1_with(x, y, z, strengths, &mut out, direction, &mut ws)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_type2_from_buf<'b>(
        &'b self,
        u0_buf: &'b SharedMetalBuffer,
        u1_buf: &'b SharedMetalBuffer,
        u2_buf: &'b SharedMetalBuffer,
        modes_buf: GraphBuffer<'b>,
        out_buf: &'b SharedMetalBuffer,
        num_points: usize,
        direction: Direction,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        let fine_total = self.nf0 * self.nf1 * self.nf2;
        let fine_bytes = fine_total
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let fine_grid = graph.alloc_transient(fine_bytes)?;

        let params = make_nufft_params::<S>(
            [self.n0, self.n1, self.n2],
            [self.nf0, self.nf1, self.nf2],
            [self.nb0, self.nb1, self.nb2],
            [self.bin_size0, self.bin_size1, self.bin_size2],
            num_points,
            self.kernel_width,
            self.beta,
        )?;

        graph.recorder_mut().push_1d(
            S::pipe_nufft_deconv_pad_3d(self.kernels),
            &[
                PassBufferBinding::new(0, modes_buf),
                PassBufferBinding::new(1, fine_grid),
                PassBufferBinding::new(2, &self.deconv0),
                PassBufferBinding::new(3, &self.deconv1),
                PassBufferBinding::new(4, &self.deconv2),
            ],
            5,
            crate::plan1d::ParamBox::Nufft(params),
            fine_total,
        );

        self.fft.encode_shared(
            fine_grid,
            GraphScratch::Auto,
            1,
            direction,
            Normalization::Unnormalized,
            graph,
        )?;

        graph.recorder_mut().push_1d(
            S::pipe_nufft_interp_3d(self.kernels),
            &[
                PassBufferBinding::new(0, u0_buf),
                PassBufferBinding::new(1, u1_buf),
                PassBufferBinding::new(2, u2_buf),
                PassBufferBinding::new(3, fine_grid),
                PassBufferBinding::new(4, out_buf),
            ],
            5,
            crate::plan1d::ParamBox::Nufft(params),
            num_points,
        );

        Ok(())
    }

    /// Execute 3D Type-2 GPU NUFFT reusing pooled GPU arena storage in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on mismatched lengths, non-finite coordinates, or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if point counts exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU allocation or command-buffer execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn type2_with(
        &self,
        x: &[S],
        y: &[S],
        z: &[S],
        modes: &[Complex<S>],
        out: &mut [Complex<S>],
        direction: Direction,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if x.len() != y.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            }
            .into());
        }

        if x.len() != z.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: z.len(),
            }
            .into());
        }

        if modes.len() != self.num_modes() {
            return Err(FftError::LengthMismatch {
                expected: self.num_modes(),
                actual: modes.len(),
            }
            .into());
        }

        if out.len() != x.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: out.len(),
            }
            .into());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;
        validate_finite(y, "NUFFT coordinates must be finite")?;
        validate_finite(z, "NUFFT coordinates must be finite")?;

        if x.is_empty() {
            return Ok(());
        }

        let _ = to_u32(x.len())?;
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;
        let inv_h2 = (self.nf2 as f64) / TAU;

        let u0: Vec<S> = x
            .iter()
            .map(|&xj| fold_to_grid_scalar(xj, self.nf0, inv_h0).0)
            .collect();
        let u1: Vec<S> = y
            .iter()
            .map(|&yj| fold_to_grid_scalar(yj, self.nf1, inv_h1).0)
            .collect();
        let u2: Vec<S> = z
            .iter()
            .map(|&zj| fold_to_grid_scalar(zj, self.nf2, inv_h2).0)
            .collect();

        let u0_buf = S::alloc_real_table(self.ctx, &u0)?;
        let u1_buf = S::alloc_real_table(self.ctx, &u1)?;
        let u2_buf = S::alloc_real_table(self.ctx, &u2)?;
        let modes_buf = alloc_complex_buffer(self.ctx, modes)?;
        let out_bytes = x
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_buf = self.ctx.alloc_shared_bytes(out_bytes)?;

        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_type2_from_buf(
            &u0_buf,
            &u1_buf,
            &u2_buf,
            GraphBuffer::External(&modes_buf),
            &out_buf,
            x.len(),
            direction,
            &mut graph,
        )?;

        // SAFETY: All buffers are exclusively owned for the duration of this call.
        unsafe { graph.execute_with_workspace(workspace)? };

        S::download_complex(&out_buf, out);
        Ok(())
    }

    /// Execute 3D Type-2 GPU NUFFT returning a newly allocated evaluation vector.
    ///
    /// # Errors
    ///
    /// See [`Self::type2_with`].
    pub fn type2(
        &self,
        x: &[S],
        y: &[S],
        z: &[S],
        modes: &[Complex<S>],
        direction: Direction,
    ) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); x.len()];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.type2_with(x, y, z, modes, &mut out, direction, &mut ws)?;
        Ok(out)
    }
}

// ============================================================================
// GPU Type-3 NUFFT (Lee–Greengard Recentered Single-Command-Buffer Spread + Type-2)
// ============================================================================

struct AxisSpan {
    x0: f64,
    half_x: f64,
    s0: f64,
    half_s: f64,
}

impl AxisSpan {
    fn from_slices<S: MetalScalar>(x: &[S], s: &[S]) -> Result<Self, FftError> {
        let mut x_min = x[0].to_f64();
        let mut x_max = x_min;

        for &xj in &x[1..] {
            let v = xj.to_f64();
            x_min = x_min.min(v);
            x_max = x_max.max(v);
        }

        let mut s_min = s[0].to_f64();
        let mut s_max = s_min;

        for &sk in &s[1..] {
            let v = sk.to_f64();
            s_min = s_min.min(v);
            s_max = s_max.max(v);
        }

        let x0 = f64::midpoint(x_min, x_max);
        let half_x = 0.5 * (x_max - x_min);
        let s0 = f64::midpoint(s_min, s_max);
        let half_s = 0.5 * (s_max - s_min);

        if !x0.is_finite() || !half_x.is_finite() || !s0.is_finite() || !half_s.is_finite() {
            return Err(FftError::InvalidParameter {
                message: "NUFFT Type-3 coordinate spans overflow finite f64 range".into(),
            });
        }

        Ok(Self {
            x0,
            half_x,
            s0,
            half_s,
        })
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.half_x > 0.0 && self.half_s > 0.0
    }
}

struct Type3AxisScaling {
    n_mid: usize,
    center: f64,
    x_to_grid: f64,
    s_to_target: f64,
}

impl Type3AxisScaling {
    fn build(span: &AxisSpan, w: usize, oversample: f64) -> Result<Self, MetalFftError> {
        let half_w = 0.5 * (w as f64);
        let space_bandwidth = span.half_x * span.half_s;
        let min_half = (oversample / PI) * space_bandwidth + half_w + 2.0;

        if !min_half.is_finite() || min_half > ((usize::MAX / 8) as f64) {
            return Err(FftError::SizeOverflow.into());
        }

        let half_n_mid = (min_half.ceil() as usize).max(w + 2);
        let n_mid = half_n_mid.checked_mul(2).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(n_mid)?;

        let half_grid = (half_n_mid as f64) - half_w - 2.0;
        let gamma = ((n_mid as f64) / (2.0 * (PI * oversample * half_grid).sqrt()))
            * (span.half_x.sqrt() / span.half_s.sqrt());

        if !gamma.is_finite() || gamma <= 0.0 {
            return Err(FftError::InvalidParameter {
                message: "NUFFT Type-3 rescaling parameter underflowed or overflowed".into(),
            }
            .into());
        }

        Ok(Self {
            n_mid,
            center: half_n_mid as f64,
            x_to_grid: (n_mid as f64) / (TAU * gamma),
            s_to_target: (TAU * gamma) / (n_mid as f64),
        })
    }
}

fn type3_1d_centered_gpu<S: MetalScalar>(
    x: &[S],
    span: &AxisSpan,
    c_shifted: &[Complex<S>],
    s: &[S],
    direction: Direction,
    options: NufftOptions,
    stage_tol_divisor: f64,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    let stage_tol = (options.tol / stage_tol_divisor).max(f64::MIN_POSITIVE);
    let stage_opts = NufftOptions::new(stage_tol).with_oversample(options.oversample);

    let (w, beta) = choose_es_params(stage_tol, options.oversample);
    let half_w = 0.5 * (w as f64);
    let sc = Type3AxisScaling::build(span, w, options.oversample)?;
    let (bin_size, num_bins) = choose_bin_grid(sc.n_mid, w, BASE_BIN_1D);

    let plan2 = MetalNufftPlan1D::<S>::new(sc.n_mid, stage_opts)?;
    let ctx = plan2.ctx;
    let kernels = plan2.kernels;

    let mut u_src = Vec::with_capacity(x.len());
    let mut bins = Vec::with_capacity(x.len());

    for &xj in x {
        let u = (xj.to_f64() - span.x0) * sc.x_to_grid + sc.center;
        let cell = (u.floor() as isize).clamp(0, (sc.n_mid - 1) as isize) as usize;
        u_src.push(S::from_f64(u));
        bins.push((cell / bin_size).min(num_bins - 1));
    }

    let (u_sorted, c_sorted, offsets) = sort_points_1d(&u_src, c_shifted, &bins, num_bins);
    let u_src_buf = S::alloc_real_table(ctx, &u_sorted)?;
    let c_src_buf = alloc_complex_buffer(ctx, &c_sorted)?;
    let off_buf = alloc_u32_buffer(ctx, &offsets)?;

    let inv_h2 = (plan2.grid_len as f64) / TAU;
    let u_tgt: Vec<S> = s
        .iter()
        .map(|&sk| {
            let y_k = S::from_f64((sk.to_f64() - span.s0) * sc.s_to_target);
            fold_to_grid_scalar(y_k, plan2.grid_len, inv_h2).0
        })
        .collect();
    let u_tgt_buf = S::alloc_real_table(ctx, &u_tgt)?;

    let out_bytes = s
        .len()
        .checked_mul(S::COMPLEX_BYTES)
        .ok_or(FftError::SizeOverflow)?;
    let out_buf = ctx.alloc_shared_bytes(out_bytes)?;

    let g_bytes = sc
        .n_mid
        .checked_mul(S::COMPLEX_BYTES)
        .ok_or(FftError::SizeOverflow)?;
    let spread_params = make_nufft_params::<S>(
        [sc.n_mid, 1, 1],
        [sc.n_mid, 1, 1],
        [num_bins, 1, 1],
        [bin_size, 1, 1],
        x.len(),
        w,
        beta,
    )?;

    let mut graph = MetalFftGraph::with_context(ctx);
    let g_buf = graph.alloc_transient(g_bytes)?;

    graph.recorder_mut().push_1d(
        S::pipe_nufft_spread_1d(kernels),
        &[
            PassBufferBinding::new(0, &u_src_buf),
            PassBufferBinding::new(1, &c_src_buf),
            PassBufferBinding::new(2, &off_buf),
            PassBufferBinding::new(3, g_buf),
        ],
        4,
        crate::plan1d::ParamBox::Nufft(spread_params),
        sc.n_mid,
    );

    plan2.encode_type2_from_buf(
        &u_tgt_buf,
        GraphBuffer::Transient(g_buf),
        &out_buf,
        s.len(),
        direction,
        &mut graph,
    )?;

    let mut ws = MetalWorkspace::with_context(ctx);
    // SAFETY: All buffers are exclusively owned for this call.
    unsafe { graph.execute_with_workspace(&mut ws)? };

    let mut out = vec![Complex::new(S::ZERO, S::ZERO); s.len()];
    S::download_complex(&out_buf, &mut out);

    let quad = EsFourierQuad::new(beta);
    for (dst, &sk) in out.iter_mut().zip(s.iter()) {
        let y_k = (sk.to_f64() - span.s0) * sc.s_to_target;
        let deconv = 1.0 / (half_w * quad.eval(half_w * y_k));
        *dst = Complex::new(
            S::from_f64(dst.re.to_f64() * deconv),
            S::from_f64(dst.im.to_f64() * deconv),
        );
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn type3_2d_centered_gpu<S: MetalScalar>(
    x: &[S],
    span0: &AxisSpan,
    y: &[S],
    span1: &AxisSpan,
    c_shifted: &[Complex<S>],
    s: &[S],
    t: &[S],
    direction: Direction,
    options: NufftOptions,
    stage_tol_divisor: f64,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    let spread_tol = (options.tol / stage_tol_divisor).max(f64::MIN_POSITIVE);
    let plan_tol = (options.tol * 0.5).max(f64::MIN_POSITIVE);
    let plan_opts = NufftOptions::new(plan_tol).with_oversample(options.oversample);

    let (w, beta) = choose_es_params(spread_tol, options.oversample);
    let half_w = 0.5 * (w as f64);
    let sc0 = Type3AxisScaling::build(span0, w, options.oversample)?;
    let sc1 = Type3AxisScaling::build(span1, w, options.oversample)?;
    let total_mid = sc0
        .n_mid
        .checked_mul(sc1.n_mid)
        .ok_or(FftError::SizeOverflow)?;
    let _ = to_u32(total_mid)?;

    let (bs0, nb0) = choose_bin_grid(sc0.n_mid, w, BASE_BIN_2D);
    let (bs1, nb1) = choose_bin_grid(sc1.n_mid, w, BASE_BIN_2D);

    let plan2 = MetalNufftPlan2D::<S>::new(sc0.n_mid, sc1.n_mid, plan_opts)?;
    let ctx = plan2.ctx;
    let kernels = plan2.kernels;

    let mut u0 = Vec::with_capacity(x.len());
    let mut u1 = Vec::with_capacity(x.len());
    let mut bins = Vec::with_capacity(x.len());

    for j in 0..x.len() {
        let v0 = (x[j].to_f64() - span0.x0) * sc0.x_to_grid + sc0.center;
        let v1 = (y[j].to_f64() - span1.x0) * sc1.x_to_grid + sc1.center;
        let c0 = (v0.floor() as isize).clamp(0, (sc0.n_mid - 1) as isize) as usize;
        let c1 = (v1.floor() as isize).clamp(0, (sc1.n_mid - 1) as isize) as usize;
        let b0 = (c0 / bs0).min(nb0 - 1);
        let b1 = (c1 / bs1).min(nb1 - 1);

        u0.push(S::from_f64(v0));
        u1.push(S::from_f64(v1));
        bins.push(b0 * nb1 + b1);
    }

    let (u0_s, u1_s, c_s, offsets) = sort_points_2d(&u0, &u1, c_shifted, &bins, nb0 * nb1);
    let u0_src_buf = S::alloc_real_table(ctx, &u0_s)?;
    let u1_src_buf = S::alloc_real_table(ctx, &u1_s)?;
    let c_src_buf = alloc_complex_buffer(ctx, &c_s)?;
    let off_buf = alloc_u32_buffer(ctx, &offsets)?;

    let inv_h0 = (plan2.nf0 as f64) / TAU;
    let inv_h1 = (plan2.nf1 as f64) / TAU;
    let mut u0_tgt = Vec::with_capacity(s.len());
    let mut u1_tgt = Vec::with_capacity(s.len());

    for k in 0..s.len() {
        let y0 = S::from_f64((s[k].to_f64() - span0.s0) * sc0.s_to_target);
        let y1 = S::from_f64((t[k].to_f64() - span1.s0) * sc1.s_to_target);
        u0_tgt.push(fold_to_grid_scalar(y0, plan2.nf0, inv_h0).0);
        u1_tgt.push(fold_to_grid_scalar(y1, plan2.nf1, inv_h1).0);
    }

    let u0_tgt_buf = S::alloc_real_table(ctx, &u0_tgt)?;
    let u1_tgt_buf = S::alloc_real_table(ctx, &u1_tgt)?;
    let out_bytes = s
        .len()
        .checked_mul(S::COMPLEX_BYTES)
        .ok_or(FftError::SizeOverflow)?;
    let out_buf = ctx.alloc_shared_bytes(out_bytes)?;

    let g_bytes = total_mid
        .checked_mul(S::COMPLEX_BYTES)
        .ok_or(FftError::SizeOverflow)?;
    let spread_params = make_nufft_params::<S>(
        [sc0.n_mid, sc1.n_mid, 1],
        [sc0.n_mid, sc1.n_mid, 1],
        [nb0, nb1, 1],
        [bs0, bs1, 1],
        x.len(),
        w,
        beta,
    )?;

    let mut graph = MetalFftGraph::with_context(ctx);
    let g_buf = graph.alloc_transient(g_bytes)?;

    graph.recorder_mut().push_1d(
        S::pipe_nufft_spread_2d(kernels),
        &[
            PassBufferBinding::new(0, &u0_src_buf),
            PassBufferBinding::new(1, &u1_src_buf),
            PassBufferBinding::new(2, &c_src_buf),
            PassBufferBinding::new(3, &off_buf),
            PassBufferBinding::new(4, g_buf),
        ],
        5,
        crate::plan1d::ParamBox::Nufft(spread_params),
        total_mid,
    );

    plan2.encode_type2_from_buf(
        &u0_tgt_buf,
        &u1_tgt_buf,
        GraphBuffer::Transient(g_buf),
        &out_buf,
        s.len(),
        direction,
        &mut graph,
    )?;

    let mut ws = MetalWorkspace::with_context(ctx);
    // SAFETY: All buffers are exclusively owned for this call.
    unsafe { graph.execute_with_workspace(&mut ws)? };

    let mut out = vec![Complex::new(S::ZERO, S::ZERO); s.len()];
    S::download_complex(&out_buf, &mut out);

    let quad = EsFourierQuad::new(beta);
    for k in 0..s.len() {
        let y0 = (s[k].to_f64() - span0.s0) * sc0.s_to_target;
        let y1 = (t[k].to_f64() - span1.s0) * sc1.s_to_target;
        let deconv = 1.0 / ((half_w * quad.eval(half_w * y0)) * (half_w * quad.eval(half_w * y1)));
        out[k] = Complex::new(
            S::from_f64(out[k].re.to_f64() * deconv),
            S::from_f64(out[k].im.to_f64() * deconv),
        );
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn type3_3d_centered_gpu<S: MetalScalar>(
    x: &[S],
    span0: &AxisSpan,
    y: &[S],
    span1: &AxisSpan,
    z: &[S],
    span2: &AxisSpan,
    c_shifted: &[Complex<S>],
    s: &[S],
    t: &[S],
    u: &[S],
    direction: Direction,
    options: NufftOptions,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    let spread_tol = (options.tol / 6.0).max(f64::MIN_POSITIVE);
    let plan_tol = (options.tol * 0.5).max(f64::MIN_POSITIVE);
    let plan_opts = NufftOptions::new(plan_tol).with_oversample(options.oversample);

    let (w, beta) = choose_es_params(spread_tol, options.oversample);
    let half_w = 0.5 * (w as f64);
    let sc0 = Type3AxisScaling::build(span0, w, options.oversample)?;
    let sc1 = Type3AxisScaling::build(span1, w, options.oversample)?;
    let sc2 = Type3AxisScaling::build(span2, w, options.oversample)?;
    let total_mid = sc0
        .n_mid
        .checked_mul(sc1.n_mid)
        .and_then(|v| v.checked_mul(sc2.n_mid))
        .ok_or(FftError::SizeOverflow)?;
    let _ = to_u32(total_mid)?;

    let (bs0, nb0) = choose_bin_grid(sc0.n_mid, w, BASE_BIN_3D);
    let (bs1, nb1) = choose_bin_grid(sc1.n_mid, w, BASE_BIN_3D);
    let (bs2, nb2) = choose_bin_grid(sc2.n_mid, w, BASE_BIN_3D);

    let plan2 = MetalNufftPlan3D::<S>::new(sc0.n_mid, sc1.n_mid, sc2.n_mid, plan_opts)?;
    let ctx = plan2.ctx;
    let kernels = plan2.kernels;

    let mut u0 = Vec::with_capacity(x.len());
    let mut u1 = Vec::with_capacity(x.len());
    let mut u2 = Vec::with_capacity(x.len());
    let mut bins = Vec::with_capacity(x.len());

    for j in 0..x.len() {
        let v0 = (x[j].to_f64() - span0.x0) * sc0.x_to_grid + sc0.center;
        let v1 = (y[j].to_f64() - span1.x0) * sc1.x_to_grid + sc1.center;
        let v2 = (z[j].to_f64() - span2.x0) * sc2.x_to_grid + sc2.center;
        let c0 = (v0.floor() as isize).clamp(0, (sc0.n_mid - 1) as isize) as usize;
        let c1 = (v1.floor() as isize).clamp(0, (sc1.n_mid - 1) as isize) as usize;
        let c2 = (v2.floor() as isize).clamp(0, (sc2.n_mid - 1) as isize) as usize;
        let b0 = (c0 / bs0).min(nb0 - 1);
        let b1 = (c1 / bs1).min(nb1 - 1);
        let b2 = (c2 / bs2).min(nb2 - 1);

        u0.push(S::from_f64(v0));
        u1.push(S::from_f64(v1));
        u2.push(S::from_f64(v2));
        bins.push((b0 * nb1 + b1) * nb2 + b2);
    }

    let (u0_s, u1_s, u2_s, c_s, offsets) =
        sort_points_3d(&u0, &u1, &u2, c_shifted, &bins, nb0 * nb1 * nb2);
    let u0_src_buf = S::alloc_real_table(ctx, &u0_s)?;
    let u1_src_buf = S::alloc_real_table(ctx, &u1_s)?;
    let u2_src_buf = S::alloc_real_table(ctx, &u2_s)?;
    let c_src_buf = alloc_complex_buffer(ctx, &c_s)?;
    let off_buf = alloc_u32_buffer(ctx, &offsets)?;

    let inv_h0 = (plan2.nf0 as f64) / TAU;
    let inv_h1 = (plan2.nf1 as f64) / TAU;
    let inv_h2 = (plan2.nf2 as f64) / TAU;
    let mut u0_tgt = Vec::with_capacity(s.len());
    let mut u1_tgt = Vec::with_capacity(s.len());
    let mut u2_tgt = Vec::with_capacity(s.len());

    for k in 0..s.len() {
        let y0 = S::from_f64((s[k].to_f64() - span0.s0) * sc0.s_to_target);
        let y1 = S::from_f64((t[k].to_f64() - span1.s0) * sc1.s_to_target);
        let y2 = S::from_f64((u[k].to_f64() - span2.s0) * sc2.s_to_target);
        u0_tgt.push(fold_to_grid_scalar(y0, plan2.nf0, inv_h0).0);
        u1_tgt.push(fold_to_grid_scalar(y1, plan2.nf1, inv_h1).0);
        u2_tgt.push(fold_to_grid_scalar(y2, plan2.nf2, inv_h2).0);
    }

    let u0_tgt_buf = S::alloc_real_table(ctx, &u0_tgt)?;
    let u1_tgt_buf = S::alloc_real_table(ctx, &u1_tgt)?;
    let u2_tgt_buf = S::alloc_real_table(ctx, &u2_tgt)?;
    let out_bytes = s
        .len()
        .checked_mul(S::COMPLEX_BYTES)
        .ok_or(FftError::SizeOverflow)?;
    let out_buf = ctx.alloc_shared_bytes(out_bytes)?;

    let g_bytes = total_mid
        .checked_mul(S::COMPLEX_BYTES)
        .ok_or(FftError::SizeOverflow)?;
    let spread_params = make_nufft_params::<S>(
        [sc0.n_mid, sc1.n_mid, sc2.n_mid],
        [sc0.n_mid, sc1.n_mid, sc2.n_mid],
        [nb0, nb1, nb2],
        [bs0, bs1, bs2],
        x.len(),
        w,
        beta,
    )?;

    let mut graph = MetalFftGraph::with_context(ctx);
    let g_buf = graph.alloc_transient(g_bytes)?;

    graph.recorder_mut().push_1d(
        S::pipe_nufft_spread_3d(kernels),
        &[
            PassBufferBinding::new(0, &u0_src_buf),
            PassBufferBinding::new(1, &u1_src_buf),
            PassBufferBinding::new(2, &u2_src_buf),
            PassBufferBinding::new(3, &c_src_buf),
            PassBufferBinding::new(4, &off_buf),
            PassBufferBinding::new(5, g_buf),
        ],
        6,
        crate::plan1d::ParamBox::Nufft(spread_params),
        total_mid,
    );

    plan2.encode_type2_from_buf(
        &u0_tgt_buf,
        &u1_tgt_buf,
        &u2_tgt_buf,
        GraphBuffer::Transient(g_buf),
        &out_buf,
        s.len(),
        direction,
        &mut graph,
    )?;

    let mut ws = MetalWorkspace::with_context(ctx);
    // SAFETY: All buffers are exclusively owned for this call.
    unsafe { graph.execute_with_workspace(&mut ws)? };

    let mut out = vec![Complex::new(S::ZERO, S::ZERO); s.len()];
    S::download_complex(&out_buf, &mut out);

    let quad = EsFourierQuad::new(beta);
    for k in 0..s.len() {
        let y0 = (s[k].to_f64() - span0.s0) * sc0.s_to_target;
        let y1 = (t[k].to_f64() - span1.s0) * sc1.s_to_target;
        let y2 = (u[k].to_f64() - span2.s0) * sc2.s_to_target;
        let deconv = 1.0
            / ((half_w * quad.eval(half_w * y0))
                * (half_w * quad.eval(half_w * y1))
                * (half_w * quad.eval(half_w * y2)));
        out[k] = Complex::new(
            S::from_f64(out[k].re.to_f64() * deconv),
            S::from_f64(out[k].im.to_f64() * deconv),
        );
    }

    Ok(out)
}

/// One-shot Apple Silicon Metal GPU 1D Type-3 NUFFT (non-uniform source points `x` to arbitrary
/// non-uniform target frequencies `targets`).
///
/// # Errors
///
/// Returns [`MetalFftError::Fft`] on mismatched lengths, invalid `tol`, non-finite coordinates,
/// or grid overflow, [`MetalFftError::ExceedsGpuLimit`] if derived grid sizes exceed `u32::MAX`,
/// or [`MetalFftError::Metal`] if Metal device initialization or execution fails.
pub fn metal_nufft1d3<S: MetalScalar>(
    x: &[S],
    strengths: &[Complex<S>],
    targets: &[S],
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    metal_nufft1d3_with_options(x, strengths, targets, direction, NufftOptions::new(tol))
}

/// One-shot Apple Silicon Metal GPU 1D Type-3 NUFFT with explicit [`NufftOptions`].
///
/// # Errors
///
/// See [`metal_nufft1d3`].
pub fn metal_nufft1d3_with_options<S: MetalScalar>(
    x: &[S],
    strengths: &[Complex<S>],
    targets: &[S],
    direction: Direction,
    options: NufftOptions,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    validate_options(options)?;

    if x.len() != strengths.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        }
        .into());
    }

    validate_finite(x, "NUFFT source coordinates must be finite")?;
    validate_finite(targets, "NUFFT target frequencies must be finite")?;

    if targets.is_empty() {
        return Ok(Vec::new());
    }

    if x.is_empty() {
        return Ok(vec![Complex::new(S::ZERO, S::ZERO); targets.len()]);
    }

    let span = AxisSpan::from_slices(x, targets)?;

    if !span.is_active() {
        let mut sum_re = 0.0_f64;
        let mut sum_im = 0.0_f64;

        for (&xj, &cj) in x.iter().zip(strengths.iter()) {
            let phase = cis_f64(span.s0 * (xj.to_f64() - span.x0), direction);
            let prod = Complex::new(cj.re.to_f64(), cj.im.to_f64()) * phase;
            sum_re += prod.re;
            sum_im += prod.im;
        }

        let total = Complex::new(sum_re, sum_im);
        let mut out = Vec::with_capacity(targets.len());

        for &sk in targets {
            let z = total * cis_f64(sk.to_f64() * span.x0, direction);
            out.push(Complex::new(S::from_f64(z.re), S::from_f64(z.im)));
        }

        return Ok(out);
    }

    let mut c_shifted = Vec::with_capacity(x.len());
    for (&xj, &cj) in x.iter().zip(strengths.iter()) {
        let phase = cis_f64(span.s0 * (xj.to_f64() - span.x0), direction);
        let z = Complex::new(cj.re.to_f64(), cj.im.to_f64()) * phase;
        c_shifted.push(Complex::new(S::from_f64(z.re), S::from_f64(z.im)));
    }

    let mut out = type3_1d_centered_gpu(x, &span, &c_shifted, targets, direction, options, 2.0)?;

    for (dst, &sk) in out.iter_mut().zip(targets.iter()) {
        let post = cis_f64(sk.to_f64() * span.x0, direction);
        let z = Complex::new(dst.re.to_f64(), dst.im.to_f64()) * post;
        *dst = Complex::new(S::from_f64(z.re), S::from_f64(z.im));
    }

    Ok(out)
}

/// One-shot Apple Silicon Metal GPU 2D Type-3 NUFFT (non-uniform `(x, y)` to arbitrary target
/// frequencies `(s, t)`).
///
/// # Errors
///
/// Returns [`MetalFftError::Fft`] on mismatched lengths, invalid `tol`, non-finite coordinates,
/// or grid overflow, [`MetalFftError::ExceedsGpuLimit`] if derived grid sizes exceed `u32::MAX`,
/// or [`MetalFftError::Metal`] if Metal device initialization or execution fails.
#[allow(clippy::too_many_arguments)]
pub fn metal_nufft2d3<S: MetalScalar>(
    x: &[S],
    y: &[S],
    strengths: &[Complex<S>],
    s: &[S],
    t: &[S],
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    metal_nufft2d3_with_options(x, y, strengths, s, t, direction, NufftOptions::new(tol))
}

/// One-shot Apple Silicon Metal GPU 2D Type-3 NUFFT with explicit [`NufftOptions`].
///
/// # Errors
///
/// See [`metal_nufft2d3`].
#[allow(clippy::too_many_arguments)]
pub fn metal_nufft2d3_with_options<S: MetalScalar>(
    x: &[S],
    y: &[S],
    strengths: &[Complex<S>],
    s: &[S],
    t: &[S],
    direction: Direction,
    options: NufftOptions,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    validate_options(options)?;

    if x.len() != y.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        }
        .into());
    }

    if x.len() != strengths.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        }
        .into());
    }

    if s.len() != t.len() {
        return Err(FftError::LengthMismatch {
            expected: s.len(),
            actual: t.len(),
        }
        .into());
    }

    validate_finite(x, "NUFFT source coordinates must be finite")?;
    validate_finite(y, "NUFFT source coordinates must be finite")?;
    validate_finite(s, "NUFFT target frequencies must be finite")?;
    validate_finite(t, "NUFFT target frequencies must be finite")?;

    if s.is_empty() {
        return Ok(Vec::new());
    }

    if x.is_empty() {
        return Ok(vec![Complex::new(S::ZERO, S::ZERO); s.len()]);
    }

    let span0 = AxisSpan::from_slices(x, s)?;
    let span1 = AxisSpan::from_slices(y, t)?;

    let mut c_shifted = Vec::with_capacity(x.len());
    for j in 0..x.len() {
        let angle = span0.s0 * (x[j].to_f64() - span0.x0) + span1.s0 * (y[j].to_f64() - span1.x0);
        let z = Complex::new(strengths[j].re.to_f64(), strengths[j].im.to_f64())
            * cis_f64(angle, direction);
        c_shifted.push(Complex::new(S::from_f64(z.re), S::from_f64(z.im)));
    }

    let mut out = match (span0.is_active(), span1.is_active()) {
        (false, false) => {
            let mut sum_re = 0.0_f64;
            let mut sum_im = 0.0_f64;
            for &z in &c_shifted {
                sum_re += z.re.to_f64();
                sum_im += z.im.to_f64();
            }
            vec![Complex::new(S::from_f64(sum_re), S::from_f64(sum_im)); s.len()]
        }
        (true, false) => type3_1d_centered_gpu(x, &span0, &c_shifted, s, direction, options, 2.0)?,
        (false, true) => type3_1d_centered_gpu(y, &span1, &c_shifted, t, direction, options, 2.0)?,
        (true, true) => type3_2d_centered_gpu(
            x, &span0, y, &span1, &c_shifted, s, t, direction, options, 4.0,
        )?,
    };

    for k in 0..s.len() {
        let angle = s[k].to_f64() * span0.x0 + t[k].to_f64() * span1.x0;
        let z = Complex::new(out[k].re.to_f64(), out[k].im.to_f64()) * cis_f64(angle, direction);
        out[k] = Complex::new(S::from_f64(z.re), S::from_f64(z.im));
    }

    Ok(out)
}

/// One-shot Apple Silicon Metal GPU 3D Type-3 NUFFT (non-uniform `(x, y, z)` to arbitrary target
/// frequencies `(s, t, u)`).
///
/// # Errors
///
/// Returns [`MetalFftError::Fft`] on mismatched lengths, invalid `tol`, non-finite coordinates,
/// or grid overflow, [`MetalFftError::ExceedsGpuLimit`] if derived grid sizes exceed `u32::MAX`,
/// or [`MetalFftError::Metal`] if Metal device initialization or execution fails.
#[allow(clippy::too_many_arguments)]
pub fn metal_nufft3d3<S: MetalScalar>(
    x: &[S],
    y: &[S],
    z: &[S],
    strengths: &[Complex<S>],
    s: &[S],
    t: &[S],
    u: &[S],
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    metal_nufft3d3_with_options(
        x,
        y,
        z,
        strengths,
        s,
        t,
        u,
        direction,
        NufftOptions::new(tol),
    )
}

/// One-shot Apple Silicon Metal GPU 3D Type-3 NUFFT with explicit [`NufftOptions`].
///
/// # Errors
///
/// See [`metal_nufft3d3`].
#[allow(clippy::too_many_arguments)]
pub fn metal_nufft3d3_with_options<S: MetalScalar>(
    x: &[S],
    y: &[S],
    z: &[S],
    strengths: &[Complex<S>],
    s: &[S],
    t: &[S],
    u: &[S],
    direction: Direction,
    options: NufftOptions,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    validate_options(options)?;

    if x.len() != y.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        }
        .into());
    }

    if x.len() != z.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: z.len(),
        }
        .into());
    }

    if x.len() != strengths.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        }
        .into());
    }

    if s.len() != t.len() {
        return Err(FftError::LengthMismatch {
            expected: s.len(),
            actual: t.len(),
        }
        .into());
    }

    if s.len() != u.len() {
        return Err(FftError::LengthMismatch {
            expected: s.len(),
            actual: u.len(),
        }
        .into());
    }

    validate_finite(x, "NUFFT source coordinates must be finite")?;
    validate_finite(y, "NUFFT source coordinates must be finite")?;
    validate_finite(z, "NUFFT source coordinates must be finite")?;
    validate_finite(s, "NUFFT target frequencies must be finite")?;
    validate_finite(t, "NUFFT target frequencies must be finite")?;
    validate_finite(u, "NUFFT target frequencies must be finite")?;

    if s.is_empty() {
        return Ok(Vec::new());
    }

    if x.is_empty() {
        return Ok(vec![Complex::new(S::ZERO, S::ZERO); s.len()]);
    }

    let span0 = AxisSpan::from_slices(x, s)?;
    let span1 = AxisSpan::from_slices(y, t)?;
    let span2 = AxisSpan::from_slices(z, u)?;

    let mut c_shifted = Vec::with_capacity(x.len());
    for j in 0..x.len() {
        let angle = span0.s0 * (x[j].to_f64() - span0.x0)
            + span1.s0 * (y[j].to_f64() - span1.x0)
            + span2.s0 * (z[j].to_f64() - span2.x0);
        let val = Complex::new(strengths[j].re.to_f64(), strengths[j].im.to_f64())
            * cis_f64(angle, direction);
        c_shifted.push(Complex::new(S::from_f64(val.re), S::from_f64(val.im)));
    }

    let mut out = match (span0.is_active(), span1.is_active(), span2.is_active()) {
        (false, false, false) => {
            let mut sum_re = 0.0_f64;
            let mut sum_im = 0.0_f64;
            for &val in &c_shifted {
                sum_re += val.re.to_f64();
                sum_im += val.im.to_f64();
            }
            vec![Complex::new(S::from_f64(sum_re), S::from_f64(sum_im)); s.len()]
        }
        (true, false, false) => {
            type3_1d_centered_gpu(x, &span0, &c_shifted, s, direction, options, 2.0)?
        }
        (false, true, false) => {
            type3_1d_centered_gpu(y, &span1, &c_shifted, t, direction, options, 2.0)?
        }
        (false, false, true) => {
            type3_1d_centered_gpu(z, &span2, &c_shifted, u, direction, options, 2.0)?
        }
        (true, true, false) => type3_2d_centered_gpu(
            x, &span0, y, &span1, &c_shifted, s, t, direction, options, 4.0,
        )?,
        (true, false, true) => type3_2d_centered_gpu(
            x, &span0, z, &span2, &c_shifted, s, u, direction, options, 4.0,
        )?,
        (false, true, true) => type3_2d_centered_gpu(
            y, &span1, z, &span2, &c_shifted, t, u, direction, options, 4.0,
        )?,
        (true, true, true) => type3_3d_centered_gpu(
            x, &span0, y, &span1, z, &span2, &c_shifted, s, t, u, direction, options,
        )?,
    };

    for k in 0..s.len() {
        let angle = s[k].to_f64() * span0.x0 + t[k].to_f64() * span1.x0 + u[k].to_f64() * span2.x0;
        let val = Complex::new(out[k].re.to_f64(), out[k].im.to_f64()) * cis_f64(angle, direction);
        out[k] = Complex::new(S::from_f64(val.re), S::from_f64(val.im));
    }

    Ok(out)
}
