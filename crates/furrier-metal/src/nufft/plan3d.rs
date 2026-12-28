//! Apple Silicon Metal GPU 3D Non-Uniform FFT plan (Types 1 & 2).

use std::f64::consts::TAU;
use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::Complex;
use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use furrier_core::{Direction, FftError, Normalization, NufftOptions};

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph};
use crate::msl::MetalFftKernels;
use crate::plan1d::{ParamBox, PassBufferBinding, to_u32};
use crate::plan3d::MetalFftPlan3D;
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

use super::common::{
    BASE_BIN_3D, EsFourierQuad, alloc_complex_buffer, alloc_u32_buffer, build_deconv_table,
    choose_bin_grid, choose_es_params, choose_grid_len, fold_to_grid_scalar, make_nufft_params,
    sort_points_3d, validate_finite, validate_options,
};

/// Apple Silicon Metal GPU 3D Non-Uniform FFT plan (Types 1 & 2) for FP32 (`f32`) and
/// ~48-bit double-single (`f64`).
///
/// Row-major mode shape `(n0, n1, n2)` with centered mode indices matching
/// [`furrier_core::NufftPlan3D`].
pub struct MetalNufftPlan3D<S: MetalScalar> {
    n0: usize,
    n1: usize,
    n2: usize,
    pub(super) nf0: usize,
    pub(super) nf1: usize,
    pub(super) nf2: usize,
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
    pub(super) ctx: &'static MetalContext,
    pub(super) kernels: &'static MetalFftKernels,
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
            ParamBox::Nufft(params),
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
            ParamBox::Nufft(params),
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
    pub(super) fn encode_type2_from_buf<'b>(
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
            ParamBox::Nufft(params),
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
            ParamBox::Nufft(params),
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
