//! 3D Non-Uniform FFT plan (`NufftPlan3D`) and one-shot Type 1 / Type 2 entrypoints.

use super::*;

/// Reusable 3D Non-Uniform FFT plan supporting both Type 1 and Type 2 transforms.
///
/// Modes are stored in row-major order of shape `(n0, n1, n2)`
/// (`modes[(idx0 * n1 + idx1) * n2 + idx2]` corresponds to centered integer mode `(k0, k1, k2)`),
/// with axis 0 paired with `x`, axis 1 with `y`, and axis 2 with `z`.
///
/// ```rust
/// use furrier_core::{Complex64, Direction, FftWorkspace, NufftOptions, NufftPlan3D};
///
/// let plan = NufftPlan3D::<f64>::new(4, 5, 6, NufftOptions::new(1e-9)).unwrap();
/// let mut ws = FftWorkspace::new();
///
/// let x = [0.2_f64, -1.1];
/// let y = [-0.5_f64, 1.4];
/// let z = [1.2_f64, -0.7];
/// let c = [Complex64::new(1.0, 0.2), Complex64::new(-0.3, 0.6)];
///
/// let mut modes = vec![Complex64::new(0.0, 0.0); plan.num_modes()];
/// plan.type1_with(&x, &y, &z, &c, &mut modes, Direction::Forward, &mut ws)
///     .unwrap();
///
/// let mut evals = vec![Complex64::new(0.0, 0.0); x.len()];
/// plan.type2_with(&x, &y, &z, &modes, &mut evals, Direction::Inverse, &mut ws)
///     .unwrap();
/// assert_eq!(evals.len(), x.len());
/// ```
#[derive(Clone, Debug)]
pub struct NufftPlan3D<F: Float> {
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
    deconv0: Vec<F>,
    deconv1: Vec<F>,
    deconv2: Vec<F>,
    fft: FftPlan3D<F>,
}

impl<F: Float> NufftPlan3D<F> {
    /// Construct a reusable 3D NUFFT plan for `(n0, n1, n2)` centered modes (`>= 1` each).
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if any dimension is `0`.
    /// - [`FftError::InvalidParameter`] if `options` is invalid.
    /// - [`FftError::SizeOverflow`] if mode or fine-grid dimensions overflow `usize`.
    pub fn new(n0: usize, n1: usize, n2: usize, options: NufftOptions) -> Result<Self, FftError> {
        if n0 == 0 || n1 == 0 || n2 == 0 {
            return Err(FftError::ZeroLength);
        }

        validate_options(options)?;
        n0.checked_mul(n1)
            .and_then(|v| v.checked_mul(n2))
            .ok_or(FftError::SizeOverflow)?;

        // Scale per-axis tolerance so separable 3D aliasing stays strictly within `options.tol`.
        let axis_tol = (options.tol / 3.0).max(f64::MIN_POSITIVE);
        let (kernel_width, beta) = choose_es_params(axis_tol, options.oversample);

        let nf0 = choose_grid_len(n0, kernel_width, options.oversample)?;
        let nf1 = choose_grid_len(n1, kernel_width, options.oversample)?;
        let nf2 = choose_grid_len(n2, kernel_width, options.oversample)?;
        nf0.checked_mul(nf1)
            .and_then(|v| v.checked_mul(nf2))
            .ok_or(FftError::SizeOverflow)?;

        let fft = FftPlan3D::<F>::new(nf0, nf1, nf2)?;
        let quad = EsFourierQuad::new(beta);
        let deconv0 = build_deconv_1d(n0, nf0, kernel_width, &quad);
        let deconv1 = build_deconv_1d(n1, nf1, kernel_width, &quad);
        let deconv2 = build_deconv_1d(n2, nf2, kernel_width, &quad);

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
            deconv0,
            deconv1,
            deconv2,
            fft,
        })
    }

    /// Mode grid shape `(n0, n1, n2)` in row-major order.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.n0, self.n1, self.n2)
    }

    /// Total number of centered modes `n0 * n1 * n2`.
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

    /// Centered integer mode index `k2` along axis 2 for `idx2 ∈ 0..n2`.
    #[must_use]
    #[inline]
    pub fn mode_index_axis2(&self, idx2: usize) -> isize {
        (idx2 as isize) - ((self.n2 / 2) as isize)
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

    /// Centered integer mode indices along axis 2.
    #[must_use]
    pub fn modes_axis2(&self) -> Vec<isize> {
        nufft_mode_indices(self.n2)
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + (self.deconv0.len() + self.deconv1.len() + self.deconv2.len()) * size_of::<F>()
            + self.fft.estimated_bytes()
    }

    /// Minimum scratch memory requirement for [`Self::type1_with_stack`] and [`Self::type2_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        StackReq::new::<Complex<F>>(self.nf0 * self.nf1 * self.nf2).and(self.fft.scratch_req())
    }

    /// Scratch memory requirement enabling 3D tile bucketing for `num_points >= 4096`.
    #[must_use]
    pub fn bucketed_scratch_req(&self, num_points: usize) -> StackReq {
        let num_bins = self.nf0.div_ceil(BIN_WIDTH_3D)
            * self.nf1.div_ceil(BIN_WIDTH_3D)
            * self.nf2.div_ceil(BIN_WIDTH_3D);
        let inner = self
            .fft
            .scratch_req()
            .or(bucket_scratch_req(num_bins, num_points));

        StackReq::new::<Complex<F>>(self.nf0 * self.nf1 * self.nf2).and(inner)
    }

    /// Internal fine-grid 3D FFT plan accessor for `furrier-parallel`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn fft_plan(&self) -> &FftPlan3D<F> {
        &self.fft
    }

    /// Internal wrapped start plane `0..nf0` along axis 0 for finite coordinate `x` (for `furrier-parallel`).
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

    /// Internal single-point 3D SIMD spread onto two disjoint plane-slab halves
    /// (`first` covering planes `[first_plane_offset ..]` and `second` covering wrapped planes `[0 ..]`).
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn spread_point_into_pair(
        &self,
        first: &mut [Complex<F>],
        first_plane_offset: usize,
        second: &mut [Complex<F>],
        x: F,
        y: F,
        z: F,
        c: Complex<F>,
    ) {
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;
        let inv_h2 = (self.nf2 as f64) / TAU;
        let plane_stride = self.nf1 * self.nf2;

        let mut w0 = [F::ZERO; MAX_ES_WIDTH];
        let mut w1 = [F::ZERO; MAX_ES_WIDTH];
        let mut w2 = [F::ZERO; MAX_ES_WIDTH];

        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, inv_h0);
        let u1 = fold_to_grid_finite(y.to_f64(), self.nf1, inv_h1);
        let u2 = fold_to_grid_finite(z.to_f64(), self.nf2, inv_h2);

        let mut d = eval_axis_support(u0, self.nf0, w, half_w, inv_half_w, self.beta, &mut w0);
        let start1 = eval_axis_support(u1, self.nf1, w, half_w, inv_half_w, self.beta, &mut w1);
        let start2 = eval_axis_support(u2, self.nf2, w, half_w, inv_half_w, self.beta, &mut w2);

        for &wt0 in &w0[..w] {
            let c0 = Complex::new(c.re * wt0, c.im * wt0);
            let plane = if d >= first_plane_offset {
                let base = (d - first_plane_offset) * plane_stride;
                &mut first[base..base + plane_stride]
            } else {
                let base = d * plane_stride;
                &mut second[base..base + plane_stride]
            };

            let mut r = start1;
            for &wt1 in &w1[..w] {
                let c01 = Complex::new(c0.re * wt1, c0.im * wt1);
                let row_base = r * self.nf2;

                spread_row_periodic(
                    &mut plane[row_base..row_base + self.nf2],
                    start2,
                    c01,
                    &w2[..w],
                );

                r += 1;
                if r == self.nf1 {
                    r = 0;
                }
            }

            d += 1;
            if d == self.nf0 {
                d = 0;
            }
        }
    }

    /// Internal single-point 3D SIMD spread onto `grid` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn spread_point_finite(&self, grid: &mut [Complex<F>], x: F, y: F, z: F, c: Complex<F>) {
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;
        let inv_h2 = (self.nf2 as f64) / TAU;
        let plane_stride = self.nf1 * self.nf2;

        let mut w0 = [F::ZERO; MAX_ES_WIDTH];
        let mut w1 = [F::ZERO; MAX_ES_WIDTH];
        let mut w2 = [F::ZERO; MAX_ES_WIDTH];

        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, inv_h0);
        let u1 = fold_to_grid_finite(y.to_f64(), self.nf1, inv_h1);
        let u2 = fold_to_grid_finite(z.to_f64(), self.nf2, inv_h2);

        let mut d = eval_axis_support(u0, self.nf0, w, half_w, inv_half_w, self.beta, &mut w0);
        let start1 = eval_axis_support(u1, self.nf1, w, half_w, inv_half_w, self.beta, &mut w1);
        let start2 = eval_axis_support(u2, self.nf2, w, half_w, inv_half_w, self.beta, &mut w2);

        for &wt0 in &w0[..w] {
            let c0 = Complex::new(c.re * wt0, c.im * wt0);
            let plane_base = d * plane_stride;
            let mut r = start1;

            for &wt1 in &w1[..w] {
                let c01 = Complex::new(c0.re * wt1, c0.im * wt1);
                let row_base = plane_base + r * self.nf2;

                spread_row_periodic(
                    &mut grid[row_base..row_base + self.nf2],
                    start2,
                    c01,
                    &w2[..w],
                );

                r += 1;
                if r == self.nf1 {
                    r = 0;
                }
            }

            d += 1;
            if d == self.nf0 {
                d = 0;
            }
        }
    }

    /// Internal single-point 3D SIMD interpolation from `grid` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn interp_point_finite(&self, grid: &[Complex<F>], x: F, y: F, z: F) -> Complex<F> {
        let w = self.kernel_width;
        let half_w = 0.5 * (w as f64);
        let inv_half_w = 2.0 / (w as f64);
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;
        let inv_h2 = (self.nf2 as f64) / TAU;
        let plane_stride = self.nf1 * self.nf2;

        let mut w0 = [F::ZERO; MAX_ES_WIDTH];
        let mut w1 = [F::ZERO; MAX_ES_WIDTH];
        let mut w2 = [F::ZERO; MAX_ES_WIDTH];

        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, inv_h0);
        let u1 = fold_to_grid_finite(y.to_f64(), self.nf1, inv_h1);
        let u2 = fold_to_grid_finite(z.to_f64(), self.nf2, inv_h2);

        let mut d = eval_axis_support(u0, self.nf0, w, half_w, inv_half_w, self.beta, &mut w0);
        let start1 = eval_axis_support(u1, self.nf1, w, half_w, inv_half_w, self.beta, &mut w1);
        let start2 = eval_axis_support(u2, self.nf2, w, half_w, inv_half_w, self.beta, &mut w2);

        let mut acc_re = F::ZERO;
        let mut acc_im = F::ZERO;

        for &wt0 in &w0[..w] {
            let plane_base = d * plane_stride;
            let mut plane_re = F::ZERO;
            let mut plane_im = F::ZERO;
            let mut r = start1;

            for &wt1 in &w1[..w] {
                let row_base = plane_base + r * self.nf2;
                let row_val =
                    interp_row_periodic(&grid[row_base..row_base + self.nf2], start2, &w2[..w]);

                plane_re += row_val.re * wt1;
                plane_im += row_val.im * wt1;

                r += 1;
                if r == self.nf1 {
                    r = 0;
                }
            }

            acc_re += plane_re * wt0;
            acc_im += plane_im * wt0;

            d += 1;
            if d == self.nf0 {
                d = 0;
            }
        }

        Complex::new(acc_re, acc_im)
    }

    /// Internal per-plane centered mode extraction + separable deconvolution (for `furrier-parallel`).
    #[doc(hidden)]
    pub fn extract_deconv_plane(
        &self,
        idx0: usize,
        grid: &[Complex<F>],
        out_plane: &mut [Complex<F>],
    ) {
        let half0 = self.n0 / 2;
        let half1 = self.n1 / 2;
        let half2 = self.n2 / 2;
        let pos2 = self.n2 - half2;
        let fine_d = if idx0 < half0 {
            self.nf0 - half0 + idx0
        } else {
            idx0 - half0
        };

        let d0 = self.deconv0[idx0];
        let plane_base = fine_d * self.nf1 * self.nf2;

        for (idx1, out_row) in out_plane.chunks_exact_mut(self.n2).enumerate() {
            let fine_r = if idx1 < half1 {
                self.nf1 - half1 + idx1
            } else {
                idx1 - half1
            };

            let d01 = d0 * self.deconv1[idx1];
            let row_base = plane_base + fine_r * self.nf2;
            let grid_row = &grid[row_base..row_base + self.nf2];

            for ((dst, &val), &d2) in out_row[..half2]
                .iter_mut()
                .zip(grid_row[self.nf2 - half2..self.nf2].iter())
                .zip(self.deconv2[..half2].iter())
            {
                let d = d01 * d2;
                *dst = Complex::new(val.re * d, val.im * d);
            }

            for ((dst, &val), &d2) in out_row[half2..]
                .iter_mut()
                .zip(grid_row[..pos2].iter())
                .zip(self.deconv2[half2..].iter())
            {
                let d = d01 * d2;
                *dst = Complex::new(val.re * d, val.im * d);
            }
        }
    }

    /// Internal centered mode separable deconvolution + fine-grid embedding (for `furrier-parallel`).
    #[doc(hidden)]
    pub fn embed_deconv_modes(&self, modes: &[Complex<F>], grid: &mut [Complex<F>]) {
        let half0 = self.n0 / 2;
        let half1 = self.n1 / 2;
        let half2 = self.n2 / 2;
        let pos2 = self.n2 - half2;
        let mode_plane_stride = self.n1 * self.n2;
        let fine_plane_stride = self.nf1 * self.nf2;

        for idx0 in 0..self.n0 {
            let fine_d = if idx0 < half0 {
                self.nf0 - half0 + idx0
            } else {
                idx0 - half0
            };

            let d0 = self.deconv0[idx0];
            let mode_plane = &modes[idx0 * mode_plane_stride..(idx0 + 1) * mode_plane_stride];
            let grid_plane =
                &mut grid[fine_d * fine_plane_stride..(fine_d + 1) * fine_plane_stride];

            for idx1 in 0..self.n1 {
                let fine_r = if idx1 < half1 {
                    self.nf1 - half1 + idx1
                } else {
                    idx1 - half1
                };

                let d01 = d0 * self.deconv1[idx1];
                let mode_row = &mode_plane[idx1 * self.n2..(idx1 + 1) * self.n2];
                let grid_row = &mut grid_plane[fine_r * self.nf2..(fine_r + 1) * self.nf2];

                for ((dst, &val), &d2) in grid_row[self.nf2 - half2..self.nf2]
                    .iter_mut()
                    .zip(mode_row[..half2].iter())
                    .zip(self.deconv2[..half2].iter())
                {
                    let d = d01 * d2;
                    *dst = Complex::new(val.re * d, val.im * d);
                }

                for ((dst, &val), &d2) in grid_row[..pos2]
                    .iter_mut()
                    .zip(mode_row[half2..].iter())
                    .zip(self.deconv2[half2..].iter())
                {
                    let d = d01 * d2;
                    *dst = Complex::new(val.re * d, val.im * d);
                }
            }
        }
    }

    /// Execute a 3D Type-1 NUFFT (non-uniform `(x, y, z)` to row-major `(n0, n1, n2)` modes) using caller scratch.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x`, `y`, `z`, and `strengths` differ in length,
    ///   or `output.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate is non-finite.
    /// - [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    #[allow(clippy::too_many_arguments)]
    pub fn type1_with_stack(
        &self,
        x: &[F],
        y: &[F],
        z: &[F],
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

        if x.len() != z.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: z.len(),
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
        validate_finite(z, "NUFFT coordinates must be finite")?;
        check_stack(stack, self.scratch_req())?;

        let (mut grid, rest) = stack.make_with(self.nf0 * self.nf1 * self.nf2, |_| {
            Complex::new(F::ZERO, F::ZERO)
        });

        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;
        let inv_h2 = (self.nf2 as f64) / TAU;
        let nb0 = self.nf0.div_ceil(BIN_WIDTH_3D);
        let nb1 = self.nf1.div_ceil(BIN_WIDTH_3D);
        let nb2 = self.nf2.div_ceil(BIN_WIDTH_3D);
        let num_bins = nb0 * nb1 * nb2;
        let b_req = bucket_scratch_req(num_bins, x.len());

        // Step 1: Separable 3D SIMD spreading (tile-bucketed for large M).
        if x.len() >= BUCKET_THRESHOLD && num_bins > 1 && rest.can_hold(b_req) {
            with_bucketed_order(
                x.len(),
                num_bins,
                rest,
                |j| {
                    let b0 = ((fold_to_grid_finite(x[j].to_f64(), self.nf0, inv_h0) as usize)
                        / BIN_WIDTH_3D)
                        .min(nb0 - 1);
                    let b1 = ((fold_to_grid_finite(y[j].to_f64(), self.nf1, inv_h1) as usize)
                        / BIN_WIDTH_3D)
                        .min(nb1 - 1);
                    let b2 = ((fold_to_grid_finite(z[j].to_f64(), self.nf2, inv_h2) as usize)
                        / BIN_WIDTH_3D)
                        .min(nb2 - 1);
                    (b0 * nb1 + b1) * nb2 + b2
                },
                |order| {
                    for &j in order {
                        self.spread_point_finite(&mut grid, x[j], y[j], z[j], strengths[j]);
                    }
                },
            );
        } else {
            for j in 0..x.len() {
                self.spread_point_finite(&mut grid, x[j], y[j], z[j], strengths[j]);
            }
        }

        // Step 2: Unnormalized 3D fine-grid FFT.
        self.fft.process_with_stack(&mut grid, direction, rest)?;

        // Step 3: Extract centered 3D modes and apply separable ES deconvolution.
        let plane_len = self.n1 * self.n2;
        for (idx0, out_plane) in output.chunks_exact_mut(plane_len).enumerate() {
            self.extract_deconv_plane(idx0, &grid, out_plane);
        }

        Ok(())
    }

    /// Execute a 3D Type-1 NUFFT reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x`, `y`, `z`, and `strengths` differ in length,
    ///   or `output.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x`, `y`, or `z` is non-finite.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn type1_with(
        &self,
        x: &[F],
        y: &[F],
        z: &[F],
        strengths: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.bucketed_scratch_req(x.len()));
        self.type1_with_stack(x, y, z, strengths, output, direction, stack)
    }

    /// Execute a 3D Type-1 NUFFT, returning a row-major `Vec` of length `n0 * n1 * n2`.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x`, `y`, `z`, and `strengths` differ in length.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x`, `y`, or `z` is non-finite.
    pub fn type1(
        &self,
        x: &[F],
        y: &[F],
        z: &[F],
        strengths: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, FftError> {
        let mut output = vec![Complex::new(F::ZERO, F::ZERO); self.num_modes()];
        let mut mem = MemBuffer::new(self.bucketed_scratch_req(x.len()));

        self.type1_with_stack(
            x,
            y,
            z,
            strengths,
            &mut output,
            direction,
            MemStack::new(&mut mem),
        )?;

        Ok(output)
    }

    /// Execute a 3D Type-2 NUFFT (row-major `(n0, n1, n2)` modes evaluated at `(x, y, z)`) using caller scratch.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x`, `y`, `z`, and `output` differ in length,
    ///   or `modes.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate is non-finite.
    /// - [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    #[allow(clippy::too_many_arguments)]
    pub fn type2_with_stack(
        &self,
        x: &[F],
        y: &[F],
        z: &[F],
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

        if x.len() != z.len() {
            return Err(FftError::LengthMismatch {
                expected: x.len(),
                actual: z.len(),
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
        validate_finite(z, "NUFFT coordinates must be finite")?;
        check_stack(stack, self.scratch_req())?;

        let (mut grid, rest) = stack.make_with(self.nf0 * self.nf1 * self.nf2, |_| {
            Complex::new(F::ZERO, F::ZERO)
        });

        // Step 1: Deconvolve centered 3D modes and embed into fine grid.
        self.embed_deconv_modes(modes, &mut grid);

        // Step 2: Unnormalized 3D fine-grid FFT.
        self.fft.process_with_stack(&mut grid, direction, rest)?;

        // Step 3: Separable 3D SIMD interpolation (tile-bucketed for large M).
        let inv_h0 = (self.nf0 as f64) / TAU;
        let inv_h1 = (self.nf1 as f64) / TAU;
        let inv_h2 = (self.nf2 as f64) / TAU;
        let nb0 = self.nf0.div_ceil(BIN_WIDTH_3D);
        let nb1 = self.nf1.div_ceil(BIN_WIDTH_3D);
        let nb2 = self.nf2.div_ceil(BIN_WIDTH_3D);
        let num_bins = nb0 * nb1 * nb2;
        let b_req = bucket_scratch_req(num_bins, x.len());

        if x.len() >= BUCKET_THRESHOLD && num_bins > 1 && rest.can_hold(b_req) {
            with_bucketed_order(
                x.len(),
                num_bins,
                rest,
                |j| {
                    let b0 = ((fold_to_grid_finite(x[j].to_f64(), self.nf0, inv_h0) as usize)
                        / BIN_WIDTH_3D)
                        .min(nb0 - 1);
                    let b1 = ((fold_to_grid_finite(y[j].to_f64(), self.nf1, inv_h1) as usize)
                        / BIN_WIDTH_3D)
                        .min(nb1 - 1);
                    let b2 = ((fold_to_grid_finite(z[j].to_f64(), self.nf2, inv_h2) as usize)
                        / BIN_WIDTH_3D)
                        .min(nb2 - 1);
                    (b0 * nb1 + b1) * nb2 + b2
                },
                |order| {
                    for &j in order {
                        output[j] = self.interp_point_finite(&grid, x[j], y[j], z[j]);
                    }
                },
            );
        } else {
            for j in 0..x.len() {
                output[j] = self.interp_point_finite(&grid, x[j], y[j], z[j]);
            }
        }

        Ok(())
    }

    /// Execute a 3D Type-2 NUFFT reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x`, `y`, `z`, and `output` differ in length,
    ///   or `modes.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x`, `y`, or `z` is non-finite.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn type2_with(
        &self,
        x: &[F],
        y: &[F],
        z: &[F],
        modes: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.bucketed_scratch_req(x.len()));
        self.type2_with_stack(x, y, z, modes, output, direction, stack)
    }

    /// Execute a 3D Type-2 NUFFT, returning a `Vec` of `x.len()` evaluations.
    ///
    /// # Errors
    ///
    /// - [`FftError::LengthMismatch`] if `x`, `y`, and `z` differ in length, or
    ///   `modes.len() != self.num_modes()`.
    /// - [`FftError::InvalidParameter`] if any coordinate in `x`, `y`, or `z` is non-finite.
    pub fn type2(
        &self,
        x: &[F],
        y: &[F],
        z: &[F],
        modes: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, FftError> {
        let mut output = vec![Complex::new(F::ZERO, F::ZERO); x.len()];
        let mut mem = MemBuffer::new(self.bucketed_scratch_req(x.len()));

        self.type2_with_stack(
            x,
            y,
            z,
            modes,
            &mut output,
            direction,
            MemStack::new(&mut mem),
        )?;

        Ok(output)
    }
}

/// One-shot 3D Type-1 NUFFT (non-uniform `(x, y, z)` to row-major `(n0, n1, n2)` centered modes).
///
/// # Errors
///
/// Propagates validation errors from [`NufftPlan3D::new`] and [`NufftPlan3D::type1`].
#[allow(clippy::too_many_arguments)]
pub fn nufft3d1<F: Float>(
    x: &[F],
    y: &[F],
    z: &[F],
    strengths: &[Complex<F>],
    n0: usize,
    n1: usize,
    n2: usize,
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    let plan = NufftPlan3D::<F>::new(n0, n1, n2, NufftOptions::new(tol))?;
    plan.type1(x, y, z, strengths, direction)
}

/// One-shot 3D Type-2 NUFFT (row-major `(n0, n1, n2)` centered modes evaluated at `(x, y, z)`).
///
/// # Errors
///
/// Propagates validation errors from [`NufftPlan3D::new`] and [`NufftPlan3D::type2`].
#[allow(clippy::too_many_arguments)]
pub fn nufft3d2<F: Float>(
    x: &[F],
    y: &[F],
    z: &[F],
    modes: &[Complex<F>],
    n0: usize,
    n1: usize,
    n2: usize,
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    let plan = NufftPlan3D::<F>::new(n0, n1, n2, NufftOptions::new(tol))?;
    plan.type2(x, y, z, modes, direction)
}
