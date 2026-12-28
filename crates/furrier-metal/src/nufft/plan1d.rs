//! Apple Silicon Metal GPU 1D Non-Uniform FFT plan (Types 1 & 2).

use std::f64::consts::TAU;
use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::Complex;
use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use furrier_core::{Direction, FftError, Normalization, NufftOptions};

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph};
use crate::msl::MetalFftKernels;
use crate::plan1d::{
    MetalFftPlan, ParamBox, PassBufferBinding, SUB_BUFFER_ALIGN, checked_align_up, to_u32,
};
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

use super::common::{
    BASE_BIN_1D, EsFourierQuad, build_deconv_table, choose_bin_grid, choose_es_params,
    choose_grid_len, fold_to_grid_scalar, make_nufft_params, sort_indices_1d, sort_points_1d,
    upload_u32_into, validate_finite, validate_options,
};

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
    pub(super) grid_len: usize,
    kernel_width: usize,
    beta: f64,
    tol: f64,
    oversample: f64,
    bin_size: usize,
    num_bins: usize,
    pub(super) ctx: &'static MetalContext,
    pub(super) kernels: &'static MetalFftKernels,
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
        let arena_bytes = checked_align_up(fine_bytes, SUB_BUFFER_ALIGN)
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
            ParamBox::Nufft(params),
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
            ParamBox::Nufft(params),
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
        let arena_bytes = checked_align_up(fine_bytes, SUB_BUFFER_ALIGN)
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
            ParamBox::Nufft(params),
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
            ParamBox::Nufft(params),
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
        let arena_bytes = checked_align_up(fine_bytes, SUB_BUFFER_ALIGN)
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

    pub(super) fn encode_type2_from_buf<'b>(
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
            ParamBox::Nufft(params),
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
            ParamBox::Nufft(params),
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
        let arena_bytes = checked_align_up(fine_bytes, SUB_BUFFER_ALIGN)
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
