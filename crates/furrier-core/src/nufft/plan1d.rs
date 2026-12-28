//! 1D Non-Uniform FFT plan (`NufftPlan1D`) and one-shot Type 1 / Type 2 entrypoints.

use super::*;

/// Reusable 1D Non-Uniform FFT plan supporting both Type 1 and Type 2 transforms.
///
/// The plan precomputes the oversampled 7-smooth [`FftPlan`] and exact ES kernel
/// deconvolution weights for `num_modes` centered Fourier modes, and can be executed
/// repeatedly on arbitrary non-uniform point sets `x` using caller-owned [`MemStack`]
/// or [`FftWorkspace`] scratch with zero heap allocations.
///
/// ```rust
/// use furrier_core::{Complex64, Direction, FftWorkspace, NufftOptions, NufftPlan1D};
///
/// let plan = NufftPlan1D::<f64>::new(16, NufftOptions::new(1e-10)).unwrap();
/// let mut ws = FftWorkspace::new();
///
/// let x = [0.1_f64, -1.7, 2.4, 5.1];
/// let strengths = [
///     Complex64::new(1.0, 0.2),
///     Complex64::new(-0.5, 0.8),
///     Complex64::new(0.3, -0.4),
///     Complex64::new(0.9, 0.1),
/// ];
///
/// // Type 1: non-uniform points -> 16 centered modes k ∈ {-8..=7}
/// let mut modes = vec![Complex64::new(0.0, 0.0); plan.num_modes()];
/// plan.type1_with(&x, &strengths, &mut modes, Direction::Forward, &mut ws)
///     .unwrap();
///
/// // Type 2: evaluate those modes back at non-uniform points
/// let mut evals = vec![Complex64::new(0.0, 0.0); x.len()];
/// plan.type2_with(&x, &modes, &mut evals, Direction::Inverse, &mut ws)
///     .unwrap();
/// assert_eq!(evals.len(), x.len());
/// ```
#[derive(Clone, Debug)]
pub struct NufftPlan1D<F: Float> {
    num_modes: usize,
    grid_len: usize,
    kernel_width: usize,
    half_w: f64,
    inv_half_w: f64,
    inv_h: f64,
    beta: f64,
    tol: f64,
    oversample: f64,
    poly: Option<EsPolyTable<F>>,
    deconv: Vec<F>,
    fft: FftPlan<F>,
}

impl<F: Float> NufftPlan1D<F> {
    /// Construct a reusable 1D NUFFT plan for `num_modes >= 1` centered integer modes.
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if `num_modes == 0`.
    /// - [`FftError::InvalidParameter`] if `options.tol` is outside `(0, 1)`,
    ///   `options.oversample < 1.25`, or either option is non-finite.
    /// - [`FftError::SizeOverflow`] if the oversampled FFT grid size overflows `usize`.
    pub fn new(num_modes: usize, options: NufftOptions) -> Result<Self, FftError> {
        if num_modes == 0 {
            return Err(FftError::ZeroLength);
        }

        validate_options(options)?;

        let (kernel_width, beta) = choose_es_params(options.tol, options.oversample);
        let grid_len = choose_grid_len(num_modes, kernel_width, options.oversample)?;
        let fft = FftPlan::<F>::new(grid_len)?;

        let quad = EsFourierQuad::new(beta);
        let deconv = build_deconv_1d(num_modes, grid_len, kernel_width, &quad);
        let poly = EsPolyTable::<F>::try_build(kernel_width, beta, options.tol);

        Ok(Self {
            num_modes,
            grid_len,
            kernel_width,
            half_w: 0.5 * (kernel_width as f64),
            inv_half_w: 2.0 / (kernel_width as f64),
            inv_h: (grid_len as f64) / TAU,
            beta,
            tol: options.tol,
            oversample: options.oversample,
            poly,
            deconv,
            fft,
        })
    }

    /// Number of centered Fourier modes `N`.
    #[must_use]
    #[inline]
    pub fn num_modes(&self) -> usize {
        self.num_modes
    }

    /// Oversampled 7-smooth fine FFT grid length `n_f`.
    #[must_use]
    #[inline]
    pub fn grid_len(&self) -> usize {
        self.grid_len
    }

    /// Spreading kernel support width `w` (in fine-grid cells).
    #[must_use]
    #[inline]
    pub fn kernel_width(&self) -> usize {
        self.kernel_width
    }

    /// Target relative error tolerance `tol`.
    #[must_use]
    #[inline]
    pub fn tol(&self) -> f64 {
        self.tol
    }

    /// Configured oversampling ratio `σ_os`.
    #[must_use]
    #[inline]
    pub fn oversample(&self) -> f64 {
        self.oversample
    }

    /// Integer Fourier mode index `k` corresponding to output/mode slice position `idx`.
    ///
    /// Maps `idx ∈ 0..num_modes` to `k = idx as isize - (num_modes / 2) as isize`.
    #[must_use]
    #[inline]
    pub fn mode_index(&self, idx: usize) -> isize {
        (idx as isize) - ((self.num_modes / 2) as isize)
    }

    /// Return all centered integer Fourier mode indices `k` in slice order.
    #[must_use]
    pub fn modes(&self) -> Vec<isize> {
        nufft_mode_indices(self.num_modes)
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + self.deconv.len() * size_of::<F>()
            + self.poly.as_ref().map_or(0, EsPolyTable::heap_bytes)
            + self.fft.estimated_bytes()
    }

    /// Minimum scratch memory requirement for [`Self::type1_with_stack`] and [`Self::type2_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        StackReq::new::<Complex<F>>(self.grid_len).and(self.fft.scratch_req())
    }

    /// Scratch memory requirement enabling cache-friendly fine-grid bin bucketing for large grids.
    ///
    /// Used automatically by [`Self::type1_with`], [`Self::type2_with`], [`Self::type1`], and [`Self::type2`].
    #[must_use]
    pub fn bucketed_scratch_req(&self, num_points: usize) -> StackReq {
        let num_bins = self.grid_len.div_ceil(BIN_WIDTH_1D);
        let b_req = bucket_scratch_req::<F>(num_bins, num_points, self.grid_len);
        let fold_req = if should_bucket::<F>(num_points, num_bins, self.grid_len) {
            StackReq::new::<f64>(num_points).and(b_req)
        } else {
            StackReq::EMPTY
        };
        let inner = self.fft.scratch_req().or(fold_req);

        StackReq::new::<Complex<F>>(self.grid_len).and(inner)
    }

    /// Internal fine-grid 1D FFT plan accessor for `furrier-parallel`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn fft_plan(&self) -> &FftPlan<F> {
        &self.fft
    }

    /// Internal ES shape parameter `β` for `furrier-parallel`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Internal deconvolution weights for `furrier-parallel`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn deconv_weights(&self) -> &[F] {
        &self.deconv
    }

    /// Internal wrapped start cell `0..grid_len` for finite coordinate `x` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn fold_start_cell(&self, x: F) -> usize {
        let u = fold_to_grid_finite(x.to_f64(), self.grid_len, self.inv_h);
        let i0 = Float::ceil(u - self.half_w) as isize;

        if i0 < 0 {
            (i0 + (self.grid_len as isize)) as usize
        } else {
            i0 as usize
        }
    }

    /// Internal single-point SIMD spread onto two disjoint periodic halves
    /// (`first` covering `[first_offset .. nf]` and `second` covering `[0 .. second.len()]`).
    ///
    /// Used by `furrier-parallel` for 100% safe lock-free two-color stripe spreading.
    #[doc(hidden)]
    #[inline]
    pub fn spread_point_into_pair(
        &self,
        first: &mut [Complex<F>],
        first_offset: usize,
        second: &mut [Complex<F>],
        x: F,
        c: Complex<F>,
    ) {
        let nf = self.grid_len;
        let w = self.kernel_width;

        let spec = EsKernelSpec {
            w,
            half_w: self.half_w,
            inv_half_w: self.inv_half_w,
            beta: self.beta,
            poly: self.poly.as_ref(),
        };
        let mut weights = [F::ZERO; MAX_ES_WIDTH];
        let u = fold_to_grid_finite(x.to_f64(), nf, self.inv_h);
        let start = eval_axis_support(u, nf, spec, &mut weights);

        debug_assert!(start >= first_offset);
        let local = start - first_offset;

        if local + w <= first.len() {
            spread_complex_row(&mut first[local..local + w], c, &weights[..w]);
        } else {
            let n1 = first.len() - local;
            spread_complex_row(&mut first[local..], c, &weights[..n1]);
            spread_complex_row(&mut second[..w - n1], c, &weights[n1..w]);
        }
    }

    /// Internal single-point SIMD spread onto `grid` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn spread_point_finite(&self, grid: &mut [Complex<F>], x: F, c: Complex<F>) {
        let nf = self.grid_len;
        let w = self.kernel_width;

        let spec = EsKernelSpec {
            w,
            half_w: self.half_w,
            inv_half_w: self.inv_half_w,
            beta: self.beta,
            poly: self.poly.as_ref(),
        };
        let mut weights = [F::ZERO; MAX_ES_WIDTH];
        let u = fold_to_grid_finite(x.to_f64(), nf, self.inv_h);
        let start = eval_axis_support(u, nf, spec, &mut weights);

        spread_row_periodic(grid, start, c, &weights[..w]);
    }

    /// Internal single-point SIMD interpolation from `grid` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn interp_point_finite(&self, grid: &[Complex<F>], x: F) -> Complex<F> {
        let nf = self.grid_len;
        let w = self.kernel_width;

        let spec = EsKernelSpec {
            w,
            half_w: self.half_w,
            inv_half_w: self.inv_half_w,
            beta: self.beta,
            poly: self.poly.as_ref(),
        };
        let mut weights = [F::ZERO; MAX_ES_WIDTH];
        let u = fold_to_grid_finite(x.to_f64(), nf, self.inv_h);
        let start = eval_axis_support(u, nf, spec, &mut weights);

        interp_row_periodic(grid, start, &weights[..w])
    }

    /// Internal centered mode extraction + deconvolution (for `furrier-parallel`).
    #[doc(hidden)]
    pub fn extract_deconv_modes(&self, grid: &[Complex<F>], output: &mut [Complex<F>]) {
        let nf = self.grid_len;
        let half = self.num_modes / 2;
        let pos_len = self.num_modes - half;

        for ((dst, &val), &d) in output[..half]
            .iter_mut()
            .zip(grid[nf - half..nf].iter())
            .zip(self.deconv[..half].iter())
        {
            *dst = Complex::new(val.re * d, val.im * d);
        }

        for ((dst, &val), &d) in output[half..]
            .iter_mut()
            .zip(grid[..pos_len].iter())
            .zip(self.deconv[half..].iter())
        {
            *dst = Complex::new(val.re * d, val.im * d);
        }
    }

    /// Internal centered mode deconvolution + zero-padded embedding (for `furrier-parallel`).
    #[doc(hidden)]
    pub fn embed_deconv_modes(&self, modes: &[Complex<F>], grid: &mut [Complex<F>]) {
        let nf = self.grid_len;
        let half = self.num_modes / 2;
        let pos_len = self.num_modes - half;

        for ((dst, &val), &d) in grid[nf - half..nf]
            .iter_mut()
            .zip(modes[..half].iter())
            .zip(self.deconv[..half].iter())
        {
            *dst = Complex::new(val.re * d, val.im * d);
        }

        for ((dst, &val), &d) in grid[..pos_len]
            .iter_mut()
            .zip(modes[half..].iter())
            .zip(self.deconv[half..].iter())
        {
            *dst = Complex::new(val.re * d, val.im * d);
        }
    }

    /// Execute a 1D Type-1 NUFFT (non-uniform points to uniform modes) using caller scratch.
    ///
    /// Computes `output[idx] = sum_{j=0}^{M-1} strengths[j] * exp(i * σ * k * x[j])`
    /// for `k = self.mode_index(idx)`. Empty inputs (`x.is_empty() && strengths.is_empty()`)
    /// fill `output` with zeros.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != strengths.len()` or
    ///   `output.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` is non-finite.
    /// - [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn type1_with_stack(
        &self,
        x: &[F],
        strengths: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if x.len() != strengths.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: strengths.len(),
            });
        }

        if output.len() != self.num_modes {
            return Err(FftError::LengthMismatch {
                expected: self.num_modes,
                actual: output.len(),
            });
        }

        if x.is_empty() {
            output.fill(Complex::new(F::ZERO, F::ZERO));
            return Ok(());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;
        check_stack(stack, self.scratch_req())?;

        let (mut grid, rest) = stack.make_with(self.grid_len, |_| Complex::new(F::ZERO, F::ZERO));

        let nf = self.grid_len;
        let w = self.kernel_width;
        let half_w = self.half_w;
        let inv_half_w = self.inv_half_w;
        let inv_h = self.inv_h;
        let beta = self.beta;
        let poly = self.poly.as_ref();

        // Step 1: Spread each non-uniform source onto w fine-grid cells (bucketed for large grids).
        let num_bins = nf.div_ceil(BIN_WIDTH_1D);
        let b_req = bucket_scratch_req::<F>(num_bins, x.len(), nf);
        let fold_req = StackReq::new::<f64>(x.len()).and(b_req);
        let mut weights = [F::ZERO; MAX_ES_WIDTH];

        if should_bucket::<F>(x.len(), num_bins, nf) && rest.can_hold(fold_req) {
            let (mut folded, r1) = rest.make_with(x.len(), |_| 0.0_f64);
            let (mut bins, b_stack) = r1.make_with(x.len(), |_| 0u32);

            for (j, &xj) in x.iter().enumerate() {
                let u = fold_to_grid_finite(xj.to_f64(), nf, inv_h);
                folded[j] = u;
                bins[j] = (((u as usize) / BIN_WIDTH_1D).min(num_bins - 1)) as u32;
            }

            let spec = EsKernelSpec {
                w,
                half_w,
                inv_half_w,
                beta,
                poly,
            };

            sort_by_bins(&bins, num_bins, b_stack, |order| {
                for &j in order {
                    let start = eval_axis_support(folded[j], nf, spec, &mut weights);

                    spread_row_periodic(&mut grid, start, strengths[j], &weights[..w]);
                }
            });
        } else {
            let spec = EsKernelSpec {
                w,
                half_w,
                inv_half_w,
                beta,
                poly,
            };

            for (&xj, &cj) in x.iter().zip(strengths.iter()) {
                let u = fold_to_grid_finite(xj.to_f64(), nf, inv_h);
                let start = eval_axis_support(u, nf, spec, &mut weights);

                spread_row_periodic(&mut grid, start, cj, &weights[..w]);
            }
        }

        // Step 2: Unnormalized fine-grid FFT in the requested direction.
        self.fft.process_with_stack(&mut grid, direction, rest)?;

        // Step 3: Extract centered modes and multiply by ES deconvolution weights.
        self.extract_deconv_modes(&grid, output);

        Ok(())
    }

    /// Execute a 1D Type-1 NUFFT reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != strengths.len()` or
    ///   `output.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` is non-finite.
    #[inline]
    pub fn type1_with(
        &self,
        x: &[F],
        strengths: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.bucketed_scratch_req(x.len()));
        self.type1_with_stack(x, strengths, output, direction, stack)
    }

    /// Execute a 1D Type-1 NUFFT, returning a newly allocated `Vec` of `num_modes` modes.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != strengths.len()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` is non-finite.
    pub fn type1(
        &self,
        x: &[F],
        strengths: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, FftError> {
        let mut output = vec![Complex::new(F::ZERO, F::ZERO); self.num_modes];
        let mut mem = MemBuffer::new(self.bucketed_scratch_req(x.len()));

        self.type1_with_stack(
            x,
            strengths,
            &mut output,
            direction,
            MemStack::new(&mut mem),
        )?;

        Ok(output)
    }

    /// Execute a 1D Type-2 NUFFT (uniform modes to non-uniform points) using caller scratch.
    ///
    /// Computes `output[j] = sum_{idx=0}^{N-1} modes[idx] * exp(i * σ * k * x[j])`
    /// where `k = self.mode_index(idx)`. Empty target slices (`x.is_empty() && output.is_empty()`)
    /// succeed as a no-op.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `modes.len() != self.num_modes()` or
    ///   `output.len() != x.len()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` is non-finite.
    /// - [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn type2_with_stack(
        &self,
        x: &[F],
        modes: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if modes.len() != self.num_modes {
            return Err(FftError::LengthMismatch {
                expected: self.num_modes,
                actual: modes.len(),
            });
        }

        if output.len() != x.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: output.len(),
            });
        }

        if x.is_empty() {
            return Ok(());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;
        check_stack(stack, self.scratch_req())?;

        let (mut grid, rest) = stack.make_with(self.grid_len, |_| Complex::new(F::ZERO, F::ZERO));

        // Step 1: Deconvolve centered modes and embed into the zero-padded fine grid.
        self.embed_deconv_modes(modes, &mut grid);

        // Step 2: Unnormalized fine-grid FFT in the requested direction.
        self.fft.process_with_stack(&mut grid, direction, rest)?;

        // Step 3: Interpolate from w fine-grid cells at each target coordinate.
        let nf = self.grid_len;
        let w = self.kernel_width;
        let half_w = self.half_w;
        let inv_half_w = self.inv_half_w;
        let inv_h = self.inv_h;
        let beta = self.beta;
        let poly = self.poly.as_ref();

        let num_bins = nf.div_ceil(BIN_WIDTH_1D);
        let b_req = bucket_scratch_req::<F>(num_bins, x.len(), nf);
        let fold_req = StackReq::new::<f64>(x.len()).and(b_req);
        let mut weights = [F::ZERO; MAX_ES_WIDTH];

        if should_bucket::<F>(x.len(), num_bins, nf) && rest.can_hold(fold_req) {
            let (mut folded, r1) = rest.make_with(x.len(), |_| 0.0_f64);
            let (mut bins, b_stack) = r1.make_with(x.len(), |_| 0u32);

            for (j, &xj) in x.iter().enumerate() {
                let u = fold_to_grid_finite(xj.to_f64(), nf, inv_h);
                folded[j] = u;
                bins[j] = (((u as usize) / BIN_WIDTH_1D).min(num_bins - 1)) as u32;
            }

            let spec = EsKernelSpec {
                w,
                half_w,
                inv_half_w,
                beta,
                poly,
            };

            sort_by_bins(&bins, num_bins, b_stack, |order| {
                for &j in order {
                    let start = eval_axis_support(folded[j], nf, spec, &mut weights);

                    output[j] = interp_row_periodic(&grid, start, &weights[..w]);
                }
            });
        } else {
            let spec = EsKernelSpec {
                w,
                half_w,
                inv_half_w,
                beta,
                poly,
            };

            for (&xj, out) in x.iter().zip(output.iter_mut()) {
                let u = fold_to_grid_finite(xj.to_f64(), nf, inv_h);
                let start = eval_axis_support(u, nf, spec, &mut weights);

                *out = interp_row_periodic(&grid, start, &weights[..w]);
            }
        }

        Ok(())
    }

    /// Execute a 1D Type-2 NUFFT reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `modes.len() != self.num_modes()` or
    ///   `output.len() != x.len()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` is non-finite.
    #[inline]
    pub fn type2_with(
        &self,
        x: &[F],
        modes: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.bucketed_scratch_req(x.len()));
        self.type2_with_stack(x, modes, output, direction, stack)
    }

    /// Execute a 1D Type-2 NUFFT, returning a newly allocated `Vec` of `x.len()` evaluations.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `modes.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` is non-finite.
    pub fn type2(
        &self,
        x: &[F],
        modes: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, FftError> {
        let mut output = vec![Complex::new(F::ZERO, F::ZERO); x.len()];
        let mut mem = MemBuffer::new(self.bucketed_scratch_req(x.len()));

        self.type2_with_stack(x, modes, &mut output, direction, MemStack::new(&mut mem))?;

        Ok(output)
    }
}

/// One-shot 1D Type-1 NUFFT (non-uniform points `x` with `strengths` to `num_modes` uniform modes).
///
/// Computes `f[idx] = sum_{j=0}^{M-1} strengths[j] * exp(i * σ * k * x[j])` for centered
/// integer modes `k = idx as isize - (num_modes / 2) as isize` to relative accuracy `tol`.
///
/// # Errors
///
/// Propagates validation errors from [`NufftPlan1D::new`] and [`NufftPlan1D::type1`].
pub fn nufft1d1<F: Float>(
    x: &[F],
    strengths: &[Complex<F>],
    num_modes: usize,
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    let plan = NufftPlan1D::<F>::new(num_modes, NufftOptions::new(tol))?;
    plan.type1(x, strengths, direction)
}

/// One-shot 1D Type-2 NUFFT (uniform centered `modes` evaluated at non-uniform points `x`).
///
/// Computes `c[j] = sum_{idx=0}^{N-1} modes[idx] * exp(i * σ * k * x[j])` for centered
/// integer modes `k = idx as isize - (modes.len() / 2) as isize` to relative accuracy `tol`.
///
/// # Errors
///
/// Propagates validation errors from [`NufftPlan1D::new`] and [`NufftPlan1D::type2`].
pub fn nufft1d2<F: Float>(
    x: &[F],
    modes: &[Complex<F>],
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    let plan = NufftPlan1D::<F>::new(modes.len(), NufftOptions::new(tol))?;
    plan.type2(x, modes, direction)
}
