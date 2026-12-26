//! 2D Non-Uniform FFT plan (`NufftPlan2D`) and one-shot Type 1 / Type 2 entrypoints.

use super::*;

/// Reusable 2D Non-Uniform FFT plan supporting both Type 1 and Type 2 transforms.
///
/// Modes are stored in row-major order of shape `(n0, n1)` (`modes[idx0 * n1 + idx1]`
/// corresponds to centered integer mode `(k0, k1)` where
/// `k0 = idx0 as isize - (n0 / 2) as isize` and `k1 = idx1 as isize - (n1 / 2) as isize`),
/// with axis 0 paired with `x` and axis 1 paired with `y`.
///
/// ```rust
/// use furrier_core::{Complex64, Direction, FftWorkspace, NufftOptions, NufftPlan2D};
///
/// let plan = NufftPlan2D::<f64>::new(8, 10, NufftOptions::new(1e-10)).unwrap();
/// let mut ws = FftWorkspace::new();
///
/// let x = [0.2_f64, -1.3, 2.7];
/// let y = [-0.8_f64, 1.5, 0.4];
/// let c = [
///     Complex64::new(1.0, 0.2),
///     Complex64::new(-0.4, 0.7),
///     Complex64::new(0.5, -0.3),
/// ];
///
/// let mut modes = vec![Complex64::new(0.0, 0.0); plan.num_modes()];
/// plan.type1_with(&x, &y, &c, &mut modes, Direction::Forward, &mut ws)
///     .unwrap();
///
/// let mut evals = vec![Complex64::new(0.0, 0.0); x.len()];
/// plan.type2_with(&x, &y, &modes, &mut evals, Direction::Inverse, &mut ws)
///     .unwrap();
/// assert_eq!(evals.len(), x.len());
/// ```
#[derive(Clone, Debug)]
pub struct NufftPlan2D<F: Float> {
    n0: usize,
    n1: usize,
    nf0: usize,
    nf1: usize,
    kernel_width: usize,
    beta: f64,
    tol: f64,
    oversample: f64,
    deconv0: Vec<F>,
    deconv1: Vec<F>,
    fft: FftPlan2D<F>,
}

impl<F: Float> NufftPlan2D<F> {
    /// Construct a reusable 2D NUFFT plan for `(n0, n1)` centered modes (`n0 >= 1`, `n1 >= 1`).
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if `n0 == 0` or `n1 == 0`.
    /// - [`FftError::InvalidParameter`] if `options` is invalid.
    /// - [`FftError::SizeOverflow`] if mode or fine-grid dimensions overflow `usize`.
    pub fn new(n0: usize, n1: usize, options: NufftOptions) -> Result<Self, FftError> {
        if n0 == 0 || n1 == 0 {
            return Err(FftError::ZeroLength);
        }

        validate_options(options)?;
        n0.checked_mul(n1).ok_or(FftError::SizeOverflow)?;

        // Scale per-axis tolerance so separable 2D aliasing stays strictly within `options.tol`.
        let axis_tol = (options.tol * 0.5).max(f64::MIN_POSITIVE);
        let (kernel_width, beta) = choose_es_params(axis_tol, options.oversample);

        let nf0 = choose_grid_len(n0, kernel_width, options.oversample)?;
        let nf1 = choose_grid_len(n1, kernel_width, options.oversample)?;
        nf0.checked_mul(nf1).ok_or(FftError::SizeOverflow)?;

        let fft = FftPlan2D::<F>::new(nf0, nf1)?;
        let quad = EsFourierQuad::new(beta);
        let deconv0 = build_deconv_1d(n0, nf0, kernel_width, &quad);
        let deconv1 = build_deconv_1d(n1, nf1, kernel_width, &quad);

        Ok(Self {
            n0,
            n1,
            nf0,
            nf1,
            kernel_width,
            beta,
            tol: options.tol,
            oversample: options.oversample,
            deconv0,
            deconv1,
            fft,
        })
    }

    /// Mode grid shape `(n0, n1)` in row-major order.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.n0, self.n1)
    }

    /// Total number of centered modes `n0 * n1`.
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

    /// Spreading kernel support width `w` per axis (in fine-grid cells).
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

    /// Centered integer mode index `k0` along axis 0 for `idx0 ∈ 0..n0`.
    #[must_use]
    #[inline]
    pub fn mode_index_axis0(&self, idx0: usize) -> isize {
        (idx0 as isize) - ((self.n0 / 2) as isize)
    }

    /// Centered integer mode index `k1` along axis 1 for `idx1 ∈ 0..n1`.
    #[must_use]
    #[inline]
    pub fn mode_index_axis1(&self, idx1: usize) -> isize {
        (idx1 as isize) - ((self.n1 / 2) as isize)
    }

    /// Centered integer mode indices along axis 0.
    #[must_use]
    pub fn modes_axis0(&self) -> Vec<isize> {
        nufft_mode_indices(self.n0)
    }

    /// Centered integer mode indices along axis 1.
    #[must_use]
    pub fn modes_axis1(&self) -> Vec<isize> {
        nufft_mode_indices(self.n1)
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + (self.deconv0.len() + self.deconv1.len()) * size_of::<F>()
            + self.fft.estimated_bytes()
    }

    /// Minimum scratch memory requirement for [`Self::type1_with_stack`] and [`Self::type2_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        StackReq::new::<Complex<F>>(self.nf0 * self.nf1).and(self.fft.scratch_req())
    }

    /// Scratch memory requirement enabling 2D tile bucketing for `num_points >= 4096`.
    #[must_use]
    pub fn bucketed_scratch_req(&self, num_points: usize) -> StackReq {
        let num_bins = self.nf0.div_ceil(BIN_WIDTH_2D) * self.nf1.div_ceil(BIN_WIDTH_2D);
        let inner = self
            .fft
            .scratch_req()
            .or(bucket_scratch_req(num_bins, num_points));

        StackReq::new::<Complex<F>>(self.nf0 * self.nf1).and(inner)
    }

    /// Internal fine-grid 2D FFT plan accessor for `furrier-parallel`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn fft_plan(&self) -> &FftPlan2D<F> {
        &self.fft
    }

    /// Internal wrapped start row `0..nf0` along axis 0 for finite coordinate `x` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn fold_axis0_start_cell(&self, x: F) -> usize {
        let inv_h0 = (self.nf0 as f64) / TAU;
        let half_w = 0.5 * (self.kernel_width as f64);
        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, inv_h0);
        let i0 = Float::ceil(u0 - half_w) as isize;

        if i0 < 0 {
            (i0 + (self.nf0 as isize)) as usize
        } else {
            i0 as usize
        }
    }

    /// Internal single-point 2D SIMD spread onto two disjoint row-slab halves
    /// (`first` covering rows `[first_row_offset .. first_row_offset + first_rows]` and
    /// `second` covering wrapped rows `[0 .. second_rows]`).
    #[doc(hidden)]
    #[inline]
    pub fn spread_point_into_pair(
        &self,
        first: &mut [Complex<F>],
        first_row_offset: usize,
        second: &mut [Complex<F>],
        x: F,
        y: F,
        c: Complex<F>,
    ) {
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;

        let mut w0 = [F::ZERO; MAX_ES_WIDTH];
        let mut w1 = [F::ZERO; MAX_ES_WIDTH];

        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, inv_h0);
        let u1 = fold_to_grid_finite(y.to_f64(), self.nf1, inv_h1);

        let mut r = eval_axis_support(u0, self.nf0, w, half_w, inv_half_w, self.beta, &mut w0);
        let start1 = eval_axis_support(u1, self.nf1, w, half_w, inv_half_w, self.beta, &mut w1);

        for &wt0 in &w0[..w] {
            let c_row = Complex::new(c.re * wt0, c.im * wt0);

            if r >= first_row_offset {
                let row_base = (r - first_row_offset) * self.nf1;
                spread_row_periodic(
                    &mut first[row_base..row_base + self.nf1],
                    start1,
                    c_row,
                    &w1[..w],
                );
            } else {
                let row_base = r * self.nf1;
                spread_row_periodic(
                    &mut second[row_base..row_base + self.nf1],
                    start1,
                    c_row,
                    &w1[..w],
                );
            }

            r += 1;
            if r == self.nf0 {
                r = 0;
            }
        }
    }

    /// Internal single-point 2D SIMD spread onto `grid` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn spread_point_finite(&self, grid: &mut [Complex<F>], x: F, y: F, c: Complex<F>) {
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;

        let mut w0 = [F::ZERO; MAX_ES_WIDTH];
        let mut w1 = [F::ZERO; MAX_ES_WIDTH];

        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, inv_h0);
        let u1 = fold_to_grid_finite(y.to_f64(), self.nf1, inv_h1);

        let mut r = eval_axis_support(u0, self.nf0, w, half_w, inv_half_w, self.beta, &mut w0);
        let start1 = eval_axis_support(u1, self.nf1, w, half_w, inv_half_w, self.beta, &mut w1);

        for &wt0 in &w0[..w] {
            let c_row = Complex::new(c.re * wt0, c.im * wt0);
            let row_base = r * self.nf1;

            spread_row_periodic(
                &mut grid[row_base..row_base + self.nf1],
                start1,
                c_row,
                &w1[..w],
            );

            r += 1;
            if r == self.nf0 {
                r = 0;
            }
        }
    }

    /// Internal single-point 2D SIMD interpolation from `grid` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn interp_point_finite(&self, grid: &[Complex<F>], x: F, y: F) -> Complex<F> {
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;

        let mut w0 = [F::ZERO; MAX_ES_WIDTH];
        let mut w1 = [F::ZERO; MAX_ES_WIDTH];

        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, inv_h0);
        let u1 = fold_to_grid_finite(y.to_f64(), self.nf1, inv_h1);

        let mut r = eval_axis_support(u0, self.nf0, w, half_w, inv_half_w, self.beta, &mut w0);
        let start1 = eval_axis_support(u1, self.nf1, w, half_w, inv_half_w, self.beta, &mut w1);

        let mut acc_re = F::ZERO;
        let mut acc_im = F::ZERO;

        for &wt0 in &w0[..w] {
            let row_base = r * self.nf1;
            let row_val =
                interp_row_periodic(&grid[row_base..row_base + self.nf1], start1, &w1[..w]);

            acc_re += row_val.re * wt0;
            acc_im += row_val.im * wt0;

            r += 1;
            if r == self.nf0 {
                r = 0;
            }
        }

        Complex::new(acc_re, acc_im)
    }

    /// Internal per-row centered mode extraction + separable deconvolution (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn extract_deconv_row(&self, idx0: usize, grid: &[Complex<F>], out_row: &mut [Complex<F>]) {
        let half0 = self.n0 / 2;
        let half1 = self.n1 / 2;
        let pos1 = self.n1 - half1;
        let fine_r = if idx0 < half0 {
            self.nf0 - half0 + idx0
        } else {
            idx0 - half0
        };

        let d0 = self.deconv0[idx0];
        let grid_row = &grid[fine_r * self.nf1..(fine_r + 1) * self.nf1];

        for ((dst, &val), &d1) in out_row[..half1]
            .iter_mut()
            .zip(grid_row[self.nf1 - half1..self.nf1].iter())
            .zip(self.deconv1[..half1].iter())
        {
            let d = d0 * d1;
            *dst = Complex::new(val.re * d, val.im * d);
        }

        for ((dst, &val), &d1) in out_row[half1..]
            .iter_mut()
            .zip(grid_row[..pos1].iter())
            .zip(self.deconv1[half1..].iter())
        {
            let d = d0 * d1;
            *dst = Complex::new(val.re * d, val.im * d);
        }
    }

    /// Internal centered mode separable deconvolution + fine-grid embedding (for `furrier-parallel`).
    #[doc(hidden)]
    pub fn embed_deconv_modes(&self, modes: &[Complex<F>], grid: &mut [Complex<F>]) {
        let half0 = self.n0 / 2;
        let half1 = self.n1 / 2;
        let pos1 = self.n1 - half1;

        for idx0 in 0..self.n0 {
            let fine_r = if idx0 < half0 {
                self.nf0 - half0 + idx0
            } else {
                idx0 - half0
            };

            let d0 = self.deconv0[idx0];
            let mode_row = &modes[idx0 * self.n1..(idx0 + 1) * self.n1];
            let grid_row = &mut grid[fine_r * self.nf1..(fine_r + 1) * self.nf1];

            for ((dst, &val), &d1) in grid_row[self.nf1 - half1..self.nf1]
                .iter_mut()
                .zip(mode_row[..half1].iter())
                .zip(self.deconv1[..half1].iter())
            {
                let d = d0 * d1;
                *dst = Complex::new(val.re * d, val.im * d);
            }

            for ((dst, &val), &d1) in grid_row[..pos1]
                .iter_mut()
                .zip(mode_row[half1..].iter())
                .zip(self.deconv1[half1..].iter())
            {
                let d = d0 * d1;
                *dst = Complex::new(val.re * d, val.im * d);
            }
        }
    }

    /// Execute a 2D Type-1 NUFFT (non-uniform `(x, y)` to row-major `(n0, n1)` modes) using caller scratch.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != y.len()`, `x.len() != strengths.len()`,
    ///   or `output.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` or `y` is non-finite.
    /// - [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn type1_with_stack(
        &self,
        x: &[F],
        y: &[F],
        strengths: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if x.len() != y.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            });
        }

        if x.len() != strengths.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: strengths.len(),
            });
        }

        if output.len() != self.num_modes() {
            return Err(FftError::LengthMismatch {
                expected: self.num_modes(),
                actual: output.len(),
            });
        }

        if x.is_empty() {
            output.fill(Complex::new(F::ZERO, F::ZERO));
            return Ok(());
        }

        validate_finite(x, "NUFFT coordinates must be finite")?;
        validate_finite(y, "NUFFT coordinates must be finite")?;
        check_stack(stack, self.scratch_req())?;

        let (mut grid, rest) =
            stack.make_with(self.nf0 * self.nf1, |_| Complex::new(F::ZERO, F::ZERO));

        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;
        let nb0 = self.nf0.div_ceil(BIN_WIDTH_2D);
        let nb1 = self.nf1.div_ceil(BIN_WIDTH_2D);
        let num_bins = nb0 * nb1;
        let b_req = bucket_scratch_req(num_bins, x.len());

        // Step 1: Separable 2D SIMD spreading (tile-bucketed for large M).
        if x.len() >= BUCKET_THRESHOLD && num_bins > 1 && rest.can_hold(b_req) {
            with_bucketed_order(
                x.len(),
                num_bins,
                rest,
                |j| {
                    let b0 = ((fold_to_grid_finite(x[j].to_f64(), self.nf0, inv_h0) as usize)
                        / BIN_WIDTH_2D)
                        .min(nb0 - 1);
                    let b1 = ((fold_to_grid_finite(y[j].to_f64(), self.nf1, inv_h1) as usize)
                        / BIN_WIDTH_2D)
                        .min(nb1 - 1);
                    b0 * nb1 + b1
                },
                |order| {
                    for &j in order {
                        self.spread_point_finite(&mut grid, x[j], y[j], strengths[j]);
                    }
                },
            );
        } else {
            for j in 0..x.len() {
                self.spread_point_finite(&mut grid, x[j], y[j], strengths[j]);
            }
        }

        // Step 2: Unnormalized 2D fine-grid FFT.
        self.fft.process_with_stack(&mut grid, direction, rest)?;

        // Step 3: Extract centered 2D modes and apply separable ES deconvolution.
        for (idx0, out_row) in output.chunks_exact_mut(self.n1).enumerate() {
            self.extract_deconv_row(idx0, &grid, out_row);
        }

        Ok(())
    }

    /// Execute a 2D Type-1 NUFFT reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != y.len()`, `x.len() != strengths.len()`,
    ///   or `output.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` or `y` is non-finite.
    #[inline]
    pub fn type1_with(
        &self,
        x: &[F],
        y: &[F],
        strengths: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.bucketed_scratch_req(x.len()));
        self.type1_with_stack(x, y, strengths, output, direction, stack)
    }

    /// Execute a 2D Type-1 NUFFT, returning a row-major `Vec` of length `n0 * n1`.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != y.len()` or `x.len() != strengths.len()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` or `y` is non-finite.
    pub fn type1(
        &self,
        x: &[F],
        y: &[F],
        strengths: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, FftError> {
        let mut output = vec![Complex::new(F::ZERO, F::ZERO); self.num_modes()];
        let mut mem = MemBuffer::new(self.bucketed_scratch_req(x.len()));

        self.type1_with_stack(
            x,
            y,
            strengths,
            &mut output,
            direction,
            MemStack::new(&mut mem),
        )?;

        Ok(output)
    }

    /// Execute a 2D Type-2 NUFFT (row-major `(n0, n1)` modes evaluated at `(x, y)`) using caller scratch.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != y.len()`, `modes.len() != self.num_modes()`,
    ///   or `output.len() != x.len()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` or `y` is non-finite.
    /// - [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn type2_with_stack(
        &self,
        x: &[F],
        y: &[F],
        modes: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if x.len() != y.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            });
        }

        if modes.len() != self.num_modes() {
            return Err(FftError::LengthMismatch {
                expected: self.num_modes(),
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
        validate_finite(y, "NUFFT coordinates must be finite")?;
        check_stack(stack, self.scratch_req())?;

        let (mut grid, rest) =
            stack.make_with(self.nf0 * self.nf1, |_| Complex::new(F::ZERO, F::ZERO));

        // Step 1: Deconvolve centered 2D modes and embed into fine grid.
        self.embed_deconv_modes(modes, &mut grid);

        // Step 2: Unnormalized 2D fine-grid FFT.
        self.fft.process_with_stack(&mut grid, direction, rest)?;

        // Step 3: Separable 2D SIMD interpolation (tile-bucketed for large M).
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;
        let nb0 = self.nf0.div_ceil(BIN_WIDTH_2D);
        let nb1 = self.nf1.div_ceil(BIN_WIDTH_2D);
        let num_bins = nb0 * nb1;
        let b_req = bucket_scratch_req(num_bins, x.len());

        if x.len() >= BUCKET_THRESHOLD && num_bins > 1 && rest.can_hold(b_req) {
            with_bucketed_order(
                x.len(),
                num_bins,
                rest,
                |j| {
                    let b0 = ((fold_to_grid_finite(x[j].to_f64(), self.nf0, inv_h0) as usize)
                        / BIN_WIDTH_2D)
                        .min(nb0 - 1);
                    let b1 = ((fold_to_grid_finite(y[j].to_f64(), self.nf1, inv_h1) as usize)
                        / BIN_WIDTH_2D)
                        .min(nb1 - 1);
                    b0 * nb1 + b1
                },
                |order| {
                    for &j in order {
                        output[j] = self.interp_point_finite(&grid, x[j], y[j]);
                    }
                },
            );
        } else {
            for j in 0..x.len() {
                output[j] = self.interp_point_finite(&grid, x[j], y[j]);
            }
        }

        Ok(())
    }

    /// Execute a 2D Type-2 NUFFT reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != y.len()`, `modes.len() != self.num_modes()`,
    ///   or `output.len() != x.len()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` or `y` is non-finite.
    #[inline]
    pub fn type2_with(
        &self,
        x: &[F],
        y: &[F],
        modes: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.bucketed_scratch_req(x.len()));
        self.type2_with_stack(x, y, modes, output, direction, stack)
    }

    /// Execute a 2D Type-2 NUFFT, returning a `Vec` of `x.len()` evaluations.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x.len() != y.len()` or `modes.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x` or `y` is non-finite.
    pub fn type2(
        &self,
        x: &[F],
        y: &[F],
        modes: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, FftError> {
        let mut output = vec![Complex::new(F::ZERO, F::ZERO); x.len()];
        let mut mem = MemBuffer::new(self.bucketed_scratch_req(x.len()));

        self.type2_with_stack(x, y, modes, &mut output, direction, MemStack::new(&mut mem))?;

        Ok(output)
    }
}

/// One-shot 2D Type-1 NUFFT (non-uniform `(x, y)` to row-major `(n0, n1)` centered modes).
///
/// # Errors
///
/// Propagates validation errors from [`NufftPlan2D::new`] and [`NufftPlan2D::type1`].
#[allow(clippy::too_many_arguments)]
pub fn nufft2d1<F: Float>(
    x: &[F],
    y: &[F],
    strengths: &[Complex<F>],
    n0: usize,
    n1: usize,
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    let plan = NufftPlan2D::<F>::new(n0, n1, NufftOptions::new(tol))?;
    plan.type1(x, y, strengths, direction)
}

/// One-shot 2D Type-2 NUFFT (row-major `(n0, n1)` centered modes evaluated at `(x, y)`).
///
/// # Errors
///
/// Propagates validation errors from [`NufftPlan2D::new`] and [`NufftPlan2D::type2`].
#[allow(clippy::too_many_arguments)]
pub fn nufft2d2<F: Float>(
    x: &[F],
    y: &[F],
    modes: &[Complex<F>],
    n0: usize,
    n1: usize,
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    let plan = NufftPlan2D::<F>::new(n0, n1, NufftOptions::new(tol))?;
    plan.type2(x, y, modes, direction)
}
