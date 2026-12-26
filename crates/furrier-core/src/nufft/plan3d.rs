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
    half_w: f64,
    inv_half_w: f64,
    inv_h0: f64,
    inv_h1: f64,
    inv_h2: f64,
    beta: f64,
    tol: f64,
    oversample: f64,
    poly: Option<EsPolyTable<F>>,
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
        let poly = EsPolyTable::<F>::try_build(kernel_width, beta, axis_tol);

        Ok(Self {
            n0,
            n1,
            n2,
            nf0,
            nf1,
            nf2,
            kernel_width,
            half_w: 0.5 * (kernel_width as f64),
            inv_half_w: 2.0 / (kernel_width as f64),
            inv_h0: (nf0 as f64) / TAU,
            inv_h1: (nf1 as f64) / TAU,
            inv_h2: (nf2 as f64) / TAU,
            beta,
            tol: options.tol,
            oversample: options.oversample,
            poly,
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
            + self.poly.as_ref().map_or(0, EsPolyTable::heap_bytes)
            + self.fft.estimated_bytes()
    }

    /// Minimum scratch memory requirement for [`Self::type1_with_stack`] and [`Self::type2_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        StackReq::new::<Complex<F>>(self.nf0 * self.nf1 * self.nf2).and(self.fft.scratch_req())
    }

    /// Scratch memory requirement enabling 3D tile bucketing for large grids.
    #[must_use]
    pub fn bucketed_scratch_req(&self, num_points: usize) -> StackReq {
        let grid_elems = self.nf0 * self.nf1 * self.nf2;
        let num_bins = self.nf0.div_ceil(BIN_WIDTH_3D)
            * self.nf1.div_ceil(BIN_WIDTH_3D)
            * self.nf2.div_ceil(BIN_WIDTH_3D);
        let b_req = bucket_scratch_req::<F>(num_bins, num_points, grid_elems);
        let fold_req = if should_bucket::<F>(num_points, num_bins, grid_elems) {
            StackReq::new::<f64>(num_points)
                .and(StackReq::new::<f64>(num_points))
                .and(StackReq::new::<f64>(num_points))
                .and(b_req)
        } else {
            StackReq::EMPTY
        };
        let inner = self.fft.scratch_req().or(fold_req);

        StackReq::new::<Complex<F>>(grid_elems).and(inner)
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
        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, self.inv_h0);
        let i0 = Float::ceil(u0 - self.half_w) as isize;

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
        let poly = self.poly.as_ref();
        let plane_stride = self.nf1 * self.nf2;

        let mut w0 = [F::ZERO; MAX_ES_WIDTH];
        let mut w1 = [F::ZERO; MAX_ES_WIDTH];
        let mut w2 = [F::ZERO; MAX_ES_WIDTH];

        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, self.inv_h0);
        let u1 = fold_to_grid_finite(y.to_f64(), self.nf1, self.inv_h1);
        let u2 = fold_to_grid_finite(z.to_f64(), self.nf2, self.inv_h2);

        let mut d = eval_axis_support(
            u0,
            self.nf0,
            w,
            self.half_w,
            self.inv_half_w,
            self.beta,
            poly,
            &mut w0,
        );
        let start1 = eval_axis_support(
            u1,
            self.nf1,
            w,
            self.half_w,
            self.inv_half_w,
            self.beta,
            poly,
            &mut w1,
        );
        let start2 = eval_axis_support(
            u2,
            self.nf2,
            w,
            self.half_w,
            self.inv_half_w,
            self.beta,
            poly,
            &mut w2,
        );

        let contiguous2 = start2 + w <= self.nf2;
        let first2 = self.nf2 - start2;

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
            if contiguous2 {
                for &wt1 in &w1[..w] {
                    let c01 = Complex::new(c0.re * wt1, c0.im * wt1);
                    let base = r * self.nf2 + start2;
                    spread_complex_row(&mut plane[base..base + w], c01, &w2[..w]);

                    r += 1;
                    if r == self.nf1 {
                        r = 0;
                    }
                }
            } else {
                for &wt1 in &w1[..w] {
                    let c01 = Complex::new(c0.re * wt1, c0.im * wt1);
                    let row_base = r * self.nf2;
                    spread_complex_row(
                        &mut plane[row_base + start2..row_base + self.nf2],
                        c01,
                        &w2[..first2],
                    );
                    spread_complex_row(
                        &mut plane[row_base..row_base + w - first2],
                        c01,
                        &w2[first2..w],
                    );

                    r += 1;
                    if r == self.nf1 {
                        r = 0;
                    }
                }
            }

            d += 1;
            if d == self.nf0 {
                d = 0;
            }
        }
    }

    #[inline]
    fn spread_folded_point(
        &self,
        grid: &mut [Complex<F>],
        u0: f64,
        u1: f64,
        u2: f64,
        c: Complex<F>,
    ) {
        let w = self.kernel_width;
        let poly = self.poly.as_ref();
        let plane_stride = self.nf1 * self.nf2;

        let mut w0 = [F::ZERO; MAX_ES_WIDTH];
        let mut w1 = [F::ZERO; MAX_ES_WIDTH];
        let mut w2 = [F::ZERO; MAX_ES_WIDTH];

        let mut d = eval_axis_support(
            u0,
            self.nf0,
            w,
            self.half_w,
            self.inv_half_w,
            self.beta,
            poly,
            &mut w0,
        );
        let start1 = eval_axis_support(
            u1,
            self.nf1,
            w,
            self.half_w,
            self.inv_half_w,
            self.beta,
            poly,
            &mut w1,
        );
        let start2 = eval_axis_support(
            u2,
            self.nf2,
            w,
            self.half_w,
            self.inv_half_w,
            self.beta,
            poly,
            &mut w2,
        );

        if start2 + w <= self.nf2 {
            for &wt0 in &w0[..w] {
                let c0 = Complex::new(c.re * wt0, c.im * wt0);
                let plane_base = d * plane_stride + start2;
                let mut r = start1;

                for &wt1 in &w1[..w] {
                    let c01 = Complex::new(c0.re * wt1, c0.im * wt1);
                    let base = plane_base + r * self.nf2;
                    spread_complex_row(&mut grid[base..base + w], c01, &w2[..w]);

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
        } else {
            let first2 = self.nf2 - start2;

            for &wt0 in &w0[..w] {
                let c0 = Complex::new(c.re * wt0, c.im * wt0);
                let plane_base = d * plane_stride;
                let mut r = start1;

                for &wt1 in &w1[..w] {
                    let c01 = Complex::new(c0.re * wt1, c0.im * wt1);
                    let row_base = plane_base + r * self.nf2;
                    spread_complex_row(
                        &mut grid[row_base + start2..row_base + self.nf2],
                        c01,
                        &w2[..first2],
                    );
                    spread_complex_row(
                        &mut grid[row_base..row_base + w - first2],
                        c01,
                        &w2[first2..w],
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
    }

    /// Internal single-point 3D SIMD spread onto `grid` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn spread_point_finite(&self, grid: &mut [Complex<F>], x: F, y: F, z: F, c: Complex<F>) {
        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, self.inv_h0);
        let u1 = fold_to_grid_finite(y.to_f64(), self.nf1, self.inv_h1);
        let u2 = fold_to_grid_finite(z.to_f64(), self.nf2, self.inv_h2);
        self.spread_folded_point(grid, u0, u1, u2, c);
    }

    #[inline]
    fn interp_folded_point(&self, grid: &[Complex<F>], u0: f64, u1: f64, u2: f64) -> Complex<F> {
        let w = self.kernel_width;
        let poly = self.poly.as_ref();
        let plane_stride = self.nf1 * self.nf2;

        let mut w0 = [F::ZERO; MAX_ES_WIDTH];
        let mut w1 = [F::ZERO; MAX_ES_WIDTH];
        let mut w2 = [F::ZERO; MAX_ES_WIDTH];

        let mut d = eval_axis_support(
            u0,
            self.nf0,
            w,
            self.half_w,
            self.inv_half_w,
            self.beta,
            poly,
            &mut w0,
        );
        let start1 = eval_axis_support(
            u1,
            self.nf1,
            w,
            self.half_w,
            self.inv_half_w,
            self.beta,
            poly,
            &mut w1,
        );
        let start2 = eval_axis_support(
            u2,
            self.nf2,
            w,
            self.half_w,
            self.inv_half_w,
            self.beta,
            poly,
            &mut w2,
        );

        let mut acc_re = F::ZERO;
        let mut acc_im = F::ZERO;

        if start2 + w <= self.nf2 {
            for &wt0 in &w0[..w] {
                let plane_base = d * plane_stride + start2;
                let mut plane_re = F::ZERO;
                let mut plane_im = F::ZERO;
                let mut r = start1;

                for &wt1 in &w1[..w] {
                    let base = plane_base + r * self.nf2;
                    let row_val = interp_complex_row(&grid[base..base + w], &w2[..w]);

                    plane_re = row_val.re.mul_add(wt1, plane_re);
                    plane_im = row_val.im.mul_add(wt1, plane_im);

                    r += 1;
                    if r == self.nf1 {
                        r = 0;
                    }
                }

                acc_re = plane_re.mul_add(wt0, acc_re);
                acc_im = plane_im.mul_add(wt0, acc_im);

                d += 1;
                if d == self.nf0 {
                    d = 0;
                }
            }
        } else {
            let first2 = self.nf2 - start2;

            for &wt0 in &w0[..w] {
                let plane_base = d * plane_stride;
                let mut plane_re = F::ZERO;
                let mut plane_im = F::ZERO;
                let mut r = start1;

                for &wt1 in &w1[..w] {
                    let row_base = plane_base + r * self.nf2;
                    let a = interp_complex_row(
                        &grid[row_base + start2..row_base + self.nf2],
                        &w2[..first2],
                    );
                    let b =
                        interp_complex_row(&grid[row_base..row_base + w - first2], &w2[first2..w]);

                    plane_re = (a.re + b.re).mul_add(wt1, plane_re);
                    plane_im = (a.im + b.im).mul_add(wt1, plane_im);

                    r += 1;
                    if r == self.nf1 {
                        r = 0;
                    }
                }

                acc_re = plane_re.mul_add(wt0, acc_re);
                acc_im = plane_im.mul_add(wt0, acc_im);

                d += 1;
                if d == self.nf0 {
                    d = 0;
                }
            }
        }

        Complex::new(acc_re, acc_im)
    }

    /// Internal single-point 3D SIMD interpolation from `grid` (for `furrier-parallel`).
    #[doc(hidden)]
    #[inline]
    pub fn interp_point_finite(&self, grid: &[Complex<F>], x: F, y: F, z: F) -> Complex<F> {
        let u0 = fold_to_grid_finite(x.to_f64(), self.nf0, self.inv_h0);
        let u1 = fold_to_grid_finite(y.to_f64(), self.nf1, self.inv_h1);
        let u2 = fold_to_grid_finite(z.to_f64(), self.nf2, self.inv_h2);
        self.interp_folded_point(grid, u0, u1, u2)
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

        let grid_elems = self.nf0 * self.nf1 * self.nf2;
        let nb0 = self.nf0.div_ceil(BIN_WIDTH_3D);
        let nb1 = self.nf1.div_ceil(BIN_WIDTH_3D);
        let nb2 = self.nf2.div_ceil(BIN_WIDTH_3D);
        let num_bins = nb0 * nb1 * nb2;
        let b_req = bucket_scratch_req::<F>(num_bins, x.len(), grid_elems);
        let fold_req = StackReq::new::<f64>(x.len())
            .and(StackReq::new::<f64>(x.len()))
            .and(StackReq::new::<f64>(x.len()))
            .and(b_req);

        // Step 1: Separable 3D SIMD spreading (tile-bucketed for large grids).
        if should_bucket::<F>(x.len(), num_bins, grid_elems) && rest.can_hold(fold_req) {
            let (mut u0_buf, r1) = rest.make_with(x.len(), |_| 0.0_f64);
            let (mut u1_buf, r2) = r1.make_with(x.len(), |_| 0.0_f64);
            let (mut u2_buf, r3) = r2.make_with(x.len(), |_| 0.0_f64);
            let (mut bins, b_stack) = r3.make_with(x.len(), |_| 0u32);

            for j in 0..x.len() {
                let u0 = fold_to_grid_finite(x[j].to_f64(), self.nf0, self.inv_h0);
                let u1 = fold_to_grid_finite(y[j].to_f64(), self.nf1, self.inv_h1);
                let u2 = fold_to_grid_finite(z[j].to_f64(), self.nf2, self.inv_h2);
                u0_buf[j] = u0;
                u1_buf[j] = u1;
                u2_buf[j] = u2;

                let b0 = ((u0 as usize) / BIN_WIDTH_3D).min(nb0 - 1);
                let b1 = ((u1 as usize) / BIN_WIDTH_3D).min(nb1 - 1);
                let b2 = ((u2 as usize) / BIN_WIDTH_3D).min(nb2 - 1);
                bins[j] = ((b0 * nb1 + b1) * nb2 + b2) as u32;
            }

            sort_by_bins(&bins, num_bins, b_stack, |order| {
                for &j in order {
                    self.spread_folded_point(
                        &mut grid,
                        u0_buf[j],
                        u1_buf[j],
                        u2_buf[j],
                        strengths[j],
                    );
                }
            });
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

        // Step 3: Separable 3D SIMD interpolation (tile-bucketed for large grids).
        let grid_elems = self.nf0 * self.nf1 * self.nf2;
        let nb0 = self.nf0.div_ceil(BIN_WIDTH_3D);
        let nb1 = self.nf1.div_ceil(BIN_WIDTH_3D);
        let nb2 = self.nf2.div_ceil(BIN_WIDTH_3D);
        let num_bins = nb0 * nb1 * nb2;
        let b_req = bucket_scratch_req::<F>(num_bins, x.len(), grid_elems);
        let fold_req = StackReq::new::<f64>(x.len())
            .and(StackReq::new::<f64>(x.len()))
            .and(StackReq::new::<f64>(x.len()))
            .and(b_req);

        if should_bucket::<F>(x.len(), num_bins, grid_elems) && rest.can_hold(fold_req) {
            let (mut u0_buf, r1) = rest.make_with(x.len(), |_| 0.0_f64);
            let (mut u1_buf, r2) = r1.make_with(x.len(), |_| 0.0_f64);
            let (mut u2_buf, r3) = r2.make_with(x.len(), |_| 0.0_f64);
            let (mut bins, b_stack) = r3.make_with(x.len(), |_| 0u32);

            for j in 0..x.len() {
                let u0 = fold_to_grid_finite(x[j].to_f64(), self.nf0, self.inv_h0);
                let u1 = fold_to_grid_finite(y[j].to_f64(), self.nf1, self.inv_h1);
                let u2 = fold_to_grid_finite(z[j].to_f64(), self.nf2, self.inv_h2);
                u0_buf[j] = u0;
                u1_buf[j] = u1;
                u2_buf[j] = u2;

                let b0 = ((u0 as usize) / BIN_WIDTH_3D).min(nb0 - 1);
                let b1 = ((u1 as usize) / BIN_WIDTH_3D).min(nb1 - 1);
                let b2 = ((u2 as usize) / BIN_WIDTH_3D).min(nb2 - 1);
                bins[j] = ((b0 * nb1 + b1) * nb2 + b2) as u32;
            }

            sort_by_bins(&bins, num_bins, b_stack, |order| {
                for &j in order {
                    output[j] = self.interp_folded_point(&grid, u0_buf[j], u1_buf[j], u2_buf[j]);
                }
            });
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
