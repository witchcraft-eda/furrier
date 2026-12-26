//! AMD HIP GPU 1D, 2D, and 3D Non-Uniform Fast Fourier Transform plans
//! ([`HipNufftPlan1D`], [`HipNufftPlan2D`], [`HipNufftPlan3D`]) supporting Type-1
//! (non-uniform -> uniform) and Type-2 (uniform -> non-uniform) transforms using
//! Barnett–Magland–af Klinteberg exponential-of-semicircle (ES) spreading/interpolation kernels.
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;

use broomstick_complex::{Complex, Complex64};
use cauldrun_hip::{HipBuffer, HipContext, HipError};
use furrier_core::{FftError, next_fast_len};
use furrier_spectral::SpectralError;

use crate::HipFftError;
use crate::kernels::{
    GpuPrecision, NufftDeconv2dParams, NufftDeconv3dParams, NufftDeconvParams, NufftInterp1dParams,
    NufftInterp2dParams, NufftInterp3dParams, launch_1d,
};
use crate::plan1d::{HipFftPlan, SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use crate::plan2d::HipFftPlan2D;
use crate::plan3d::HipFftPlan3D;
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

const TWO_PI: f64 = std::f64::consts::TAU;

/// Compute `(width, beta)` for the ES kernel $\psi(z) = \exp(\beta(\sqrt{1 - z^2} - 1))$
/// at oversampling ratio $\sigma = 2$.
fn es_kernel_params(prec: GpuPrecision) -> (usize, f64) {
    let width = match prec {
        GpuPrecision::Fp32 => 8,
        GpuPrecision::DoubleSingle | GpuPrecision::Fp64 => 14,
    };
    let beta = 2.30 * (width as f64);
    (width, beta)
}

/// Evaluate exact Fourier transform $\hat{\psi}(k)$ of the continuous ES kernel via the
/// $z = \sin\theta$ spectral midpoint quadrature (`< 1e-15` error in `f64`).
fn es_hat_phi(k: i64, n_grid: usize, width: usize, beta: f64) -> f64 {
    const N_QUAD: usize = 128;
    let a = std::f64::consts::PI * (width as f64) * (k as f64) / (n_grid as f64);
    let h = std::f64::consts::FRAC_PI_2 / (N_QUAD as f64);
    let mut sum = 0.0_f64;
    for i in 0..N_QUAD {
        let theta = ((i as f64) + 0.5) * h;
        let (st, ct) = theta.sin_cos();
        let w = (beta * (ct - 1.0)).exp();
        sum += w * (a * st).cos() * ct;
    }
    (width as f64) * h * sum
}

fn build_inv_phi_table(n_modes: usize, n_grid: usize, width: usize, beta: f64) -> Vec<f64> {
    let half_m = (n_modes / 2) as i64;
    (0..n_modes)
        .map(|idx| {
            let k = (idx as i64) - half_m;
            1.0 / es_hat_phi(k, n_grid, width, beta)
        })
        .collect()
}

/// AMD HIP GPU 1D Non-Uniform FFT plan supporting Type-1 (`NU -> U`) and Type-2 (`U -> NU`).
///
/// Modes are ordered from $k = -\lfloor M/2 \rfloor$ to $k = \lfloor (M-1)/2 \rfloor$
/// (`index = k + M / 2`), matching standard FINUFFT/NFFT conventions.
pub struct HipNufftPlan1D<S: HipScalar> {
    n_modes: usize,
    n_grid: usize,
    width: usize,
    beta: f64,
    sign: i32,
    fft: HipFftPlan<S>,
    dev_inv_phi: HipBuffer,
}

impl<S: HipScalar> fmt::Debug for HipNufftPlan1D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipNufftPlan1D")
            .field("scalar", &S::LABEL)
            .field("n_modes", &self.n_modes)
            .field("n_grid", &self.n_grid)
            .field("sign", &self.sign)
            .finish()
    }
}

impl<S: HipScalar> HipNufftPlan1D<S> {
    /// Construct a 1D GPU NUFFT plan for `n_modes >= 1` uniform Fourier modes and transform
    /// exponent `sign` (`-1` for $\exp(-i k x)$, `+1` for $\exp(+i k x)$).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::Spectral`], or [`HipFftError::Hip`].
    pub fn new(n_modes: usize, sign: i32) -> Result<Self, HipFftError> {
        Self::with_precision(n_modes, sign, HipFftPrecision::Auto)
    }

    /// Construct a 1D GPU NUFFT plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::Spectral`], or [`HipFftError::Hip`].
    pub fn with_precision(
        n_modes: usize,
        sign: i32,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, n_modes, sign, precision)
    }

    /// Construct a 1D GPU NUFFT plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::Spectral`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        n_modes: usize,
        sign: i32,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if n_modes == 0 {
            return Err(FftError::ZeroLength.into());
        }
        if sign != 1 && sign != -1 {
            return Err(SpectralError::InvalidParameter {
                message: "NUFFT sign must be +1 or -1".into(),
            }
            .into());
        }
        let prec = S::resolve_precision(ctx, precision);
        let (width, beta) = es_kernel_params(prec);
        let min_grid = n_modes
            .checked_mul(2)
            .ok_or(FftError::SizeOverflow)?
            .max(width * 2);
        let n_grid = next_fast_len(min_grid);
        if n_grid < min_grid || n_grid == usize::MAX {
            return Err(FftError::SizeOverflow.into());
        }
        let fft = HipFftPlan::<S>::with_context_and_precision(ctx, n_grid, precision)?;
        let inv_phi = build_inv_phi_table(n_modes, n_grid, width, beta);
        let dev_inv_phi = S::upload_real_table(ctx, prec, &inv_phi)?;

        Ok(Self {
            n_modes,
            n_grid,
            width,
            beta,
            sign,
            fft,
            dev_inv_phi,
        })
    }

    /// Number of uniform Fourier modes `M`.
    #[must_use]
    #[inline]
    pub fn num_modes(&self) -> usize {
        self.n_modes
    }

    /// Oversampled uniform FFT grid size `G >= 2 * M`.
    #[must_use]
    #[inline]
    pub fn grid_size(&self) -> usize {
        self.n_grid
    }

    /// Exponent sign (`+1` or `-1`).
    #[must_use]
    #[inline]
    pub fn sign(&self) -> i32 {
        self.sign
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.fft.context()
    }

    /// Type-1 1D NUFFT (`non-uniform -> uniform`):
    /// $f_k = \sum_j c_j \exp(i \cdot \text{sign} \cdot k x_j)$ using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] if `x.len() != c.len()` or `out.len() != num_modes()`,
    /// or [`HipFftError::Hip`].
    pub fn type1_with(
        &self,
        x: &[f64],
        c: &[Complex<S>],
        out: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if x.len() != c.len() {
            return Err(SpectralError::LengthMismatch {
                expected: x.len(),
                actual: c.len(),
            }
            .into());
        }
        if out.len() != self.n_modes {
            return Err(SpectralError::LengthMismatch {
                expected: self.n_modes,
                actual: out.len(),
            }
            .into());
        }
        if x.is_empty() {
            out.fill(Complex::new(S::ZERO, S::ZERO));
            return Ok(());
        }

        let mut grid_c64 = vec![Complex64::new(0.0, 0.0); self.n_grid];
        let g_f = self.n_grid as f64;
        let g_i = self.n_grid as isize;
        let half_w = (self.width / 2) as isize;
        let inv_hw = 2.0 / (self.width as f64);

        for (&xj, &cj) in x.iter().zip(c.iter()) {
            let mut u = xj * (g_f / TWO_PI);
            u -= (u / g_f).floor() * g_f;
            let i0 = (u.floor() as isize) - half_w + 1;
            let cr = cj.re.to_f64();
            let ci = cj.im.to_f64();
            for t in 0..self.width {
                let gi = i0 + (t as isize);
                let z = ((gi as f64) - u) * inv_hw;
                let arg = 1.0 - z * z;
                if arg > 0.0 {
                    let w = (self.beta * (arg.sqrt() - 1.0)).exp();
                    let wrapped = gi.rem_euclid(g_i) as usize;
                    grid_c64[wrapped].re += cr * w;
                    grid_c64[wrapped].im += ci * w;
                }
            }
        }
        let grid_s: Vec<Complex<S>> = grid_c64
            .into_iter()
            .map(|z| Complex::new(S::from_f64(z.re), S::from_f64(z.im)))
            .collect();

        let prec = self.fft.gpu_precision();
        let kernels = self.fft.kernels();
        let grid_bytes = self
            .n_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = self
            .n_modes
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.fft.checked_scratch_bytes(1)?;

        let (flight, pin_in, pin_out, dev_grid, dev_modes, scratch) =
            ws.acquire_io(grid_bytes, out_bytes, grid_bytes, out_bytes, scratch_bytes)?;
        S::pack_complex_pinned(prec, &grid_s, pin_in);

        let deconv_params = NufftDeconvParams {
            n_modes: to_u32(self.n_modes)?,
            n_grid: to_u32(self.n_grid)?,
            sign_pos: u32::from(self.sign > 0),
            _pad: 0,
        };

        flight.record_start()?;
        // SAFETY: Pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_grid, grid_bytes)?;
            self.fft.encode_passes(
                flight,
                dev_grid,
                0,
                scratch.as_deref(),
                0,
                1,
                self.sign > 0,
                1.0,
            )?;
            launch_1d(
                flight,
                &kernels.nufft_deconvolve_1d,
                &[(dev_grid, 0), (&self.dev_inv_phi, 0), (dev_modes, 0)],
                &deconv_params,
                self.n_modes,
            )?;
            flight.download_async(dev_modes, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(prec, pin_out, out);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Convenience allocating Type-1 1D NUFFT (`non-uniform -> uniform`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn type1(&self, x: &[f64], c: &[Complex<S>]) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.n_modes];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.type1_with(x, c, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Type-2 1D NUFFT (`uniform -> non-uniform`):
    /// $c_j = \sum_k f_k \exp(i \cdot \text{sign} \cdot k x_j)$ executed end-to-end on GPU
    /// inside a single [`cauldrun_hip::HipFlight`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on mismatched lengths, or [`HipFftError::Hip`].
    pub fn type2_with(
        &self,
        modes: &[Complex<S>],
        x: &[f64],
        out: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if modes.len() != self.n_modes {
            return Err(SpectralError::LengthMismatch {
                expected: self.n_modes,
                actual: modes.len(),
            }
            .into());
        }
        if x.len() != out.len() {
            return Err(SpectralError::LengthMismatch {
                expected: x.len(),
                actual: out.len(),
            }
            .into());
        }
        if x.is_empty() {
            return Ok(());
        }

        let prec = self.fft.gpu_precision();
        let kernels = self.fft.kernels();
        let modes_bytes = self
            .n_modes
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = out
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let x_bytes = x
            .len()
            .checked_mul(size_of::<f64>())
            .ok_or(FftError::SizeOverflow)?;
        let grid_bytes = self
            .n_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;

        // Layout inside `dev_p` and `pin_in`:
        //   [0 .. modes_bytes] -> modes_in (and later overwritten with out[0 .. out_bytes])
        //   [x_off .. x_off + x_bytes] -> x coordinates (`f64`), disjoint from both modes and out.
        let x_off = checked_align_up(modes_bytes.max(out_bytes), SUB_BUFFER_ALIGN)
            .ok_or(FftError::SizeOverflow)?;
        let dev_p_bytes = x_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.fft.checked_scratch_bytes(1)?;

        let (flight, pin_in, pin_out, dev_p, dev_grid, scratch) = ws.acquire_io(
            dev_p_bytes,
            out_bytes,
            dev_p_bytes,
            grid_bytes,
            scratch_bytes,
        )?;
        S::pack_complex_pinned(prec, modes, pin_in);
        // SAFETY: `x_off` is 256-byte aligned (divisible by `align_of::<f64>()`) and
        // `x_off + x_bytes <= pin_in.logical_bytes()`.
        unsafe {
            let x_dst = pin_in.as_mut_ptr().add(x_off).cast::<f64>();
            std::ptr::copy_nonoverlapping(x.as_ptr(), x_dst, x.len());
        }

        let deconv_params = NufftDeconvParams {
            n_modes: to_u32(self.n_modes)?,
            n_grid: to_u32(self.n_grid)?,
            sign_pos: u32::from(self.sign > 0),
            _pad: 0,
        };
        let interp_params = NufftInterp1dParams {
            n_pts: to_u32(x.len())?,
            n_grid: to_u32(self.n_grid)?,
            width: to_u32(self.width)?,
            _pad: 0,
            beta: self.beta,
        };

        flight.record_start()?;
        // SAFETY: `dev_p[0..out_bytes]` and `dev_p[x_off..]` are strictly disjoint; `dev_p[0]`
        // is only written by `nufft_interp_1d` after `nufft_pad_deconvolve_1d` finishes reading it.
        unsafe {
            flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
            flight.zero_async(dev_grid, grid_bytes)?;
            launch_1d(
                flight,
                &kernels.nufft_pad_deconvolve_1d,
                &[(dev_p, 0), (&self.dev_inv_phi, 0), (dev_grid, 0)],
                &deconv_params,
                self.n_modes,
            )?;
            self.fft.encode_passes(
                flight,
                dev_grid,
                0,
                scratch.as_deref(),
                0,
                1,
                self.sign > 0,
                1.0,
            )?;
            launch_1d(
                flight,
                &kernels.nufft_interp_1d,
                &[(dev_grid, 0), (dev_p, x_off), (dev_p, 0)],
                &interp_params,
                x.len(),
            )?;
            flight.download_async(dev_p, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(prec, pin_out, out);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Convenience allocating Type-2 1D NUFFT (`uniform -> non-uniform`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn type2(&self, modes: &[Complex<S>], x: &[f64]) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); x.len()];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.type2_with(modes, x, &mut out, &mut ws)?;
        Ok(out)
    }
}

/// AMD HIP GPU 2D Non-Uniform FFT plan supporting Type-1 (`NU -> U`) and Type-2 (`U -> NU`).
///
/// Modes are row-major `(m1, m2)` ordered from `k1 = -floor(m1/2) .. floor((m1-1)/2)` and
/// `k2 = -floor(m2/2) .. floor((m2-1)/2)`.
pub struct HipNufftPlan2D<S: HipScalar> {
    m1: usize,
    m2: usize,
    g1: usize,
    g2: usize,
    width: usize,
    beta: f64,
    sign: i32,
    fft2d: HipFftPlan2D<S>,
    dev_inv_phi1: HipBuffer,
    dev_inv_phi2: HipBuffer,
}

impl<S: HipScalar> fmt::Debug for HipNufftPlan2D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipNufftPlan2D")
            .field("scalar", &S::LABEL)
            .field("modes_shape", &(self.m1, self.m2))
            .field("grid_shape", &(self.g1, self.g2))
            .field("sign", &self.sign)
            .finish()
    }
}

impl<S: HipScalar> HipNufftPlan2D<S> {
    /// Construct a 2D GPU NUFFT plan for `(m1, m2)` uniform modes and exponent `sign` (`+1` or `-1`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::Spectral`], or [`HipFftError::Hip`].
    pub fn new(m1: usize, m2: usize, sign: i32) -> Result<Self, HipFftError> {
        Self::with_precision(m1, m2, sign, HipFftPrecision::Auto)
    }

    /// Construct a 2D GPU NUFFT plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::Spectral`], or [`HipFftError::Hip`].
    pub fn with_precision(
        m1: usize,
        m2: usize,
        sign: i32,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, m1, m2, sign, precision)
    }

    /// Construct a 2D GPU NUFFT plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::Spectral`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        m1: usize,
        m2: usize,
        sign: i32,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if m1 == 0 || m2 == 0 {
            return Err(FftError::ZeroLength.into());
        }
        if sign != 1 && sign != -1 {
            return Err(SpectralError::InvalidParameter {
                message: "NUFFT sign must be +1 or -1".into(),
            }
            .into());
        }
        let prec = S::resolve_precision(ctx, precision);
        let (width, beta) = es_kernel_params(prec);
        let min_g1 = m1
            .checked_mul(2)
            .ok_or(FftError::SizeOverflow)?
            .max(width * 2);
        let min_g2 = m2
            .checked_mul(2)
            .ok_or(FftError::SizeOverflow)?
            .max(width * 2);
        let g1 = next_fast_len(min_g1);
        let g2 = next_fast_len(min_g2);
        if g1 < min_g1 || g1 == usize::MAX || g2 < min_g2 || g2 == usize::MAX {
            return Err(FftError::SizeOverflow.into());
        }
        let fft2d = HipFftPlan2D::<S>::with_context_and_precision(ctx, g1, g2, precision)?;
        let inv1 = build_inv_phi_table(m1, g1, width, beta);
        let inv2 = build_inv_phi_table(m2, g2, width, beta);
        let dev_inv_phi1 = S::upload_real_table(ctx, prec, &inv1)?;
        let dev_inv_phi2 = S::upload_real_table(ctx, prec, &inv2)?;

        Ok(Self {
            m1,
            m2,
            g1,
            g2,
            width,
            beta,
            sign,
            fft2d,
            dev_inv_phi1,
            dev_inv_phi2,
        })
    }

    /// Uniform mode grid shape `(m1, m2)`.
    #[must_use]
    #[inline]
    pub fn modes_shape(&self) -> (usize, usize) {
        (self.m1, self.m2)
    }

    /// Total uniform Fourier modes `m1 * m2`.
    #[must_use]
    #[inline]
    pub fn num_modes(&self) -> usize {
        self.m1 * self.m2
    }

    /// Oversampled 2D FFT grid shape `(g1, g2)`.
    #[must_use]
    #[inline]
    pub fn grid_shape(&self) -> (usize, usize) {
        (self.g1, self.g2)
    }

    /// Exponent sign (`+1` or `-1`).
    #[must_use]
    #[inline]
    pub fn sign(&self) -> i32 {
        self.sign
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.fft2d.context()
    }

    /// Type-1 2D NUFFT (`non-uniform -> uniform`):
    /// $f_{k_1, k_2} = \sum_j c_j \exp(i \cdot \text{sign} \cdot (k_1 x_{1,j} + k_2 x_{2,j}))$.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on mismatched lengths, or [`HipFftError::Hip`].
    pub fn type1_with(
        &self,
        x1: &[f64],
        x2: &[f64],
        c: &[Complex<S>],
        out: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if x1.len() != x2.len() || x1.len() != c.len() {
            return Err(SpectralError::LengthMismatch {
                expected: x1.len(),
                actual: if x1.len() != x2.len() {
                    x2.len()
                } else {
                    c.len()
                },
            }
            .into());
        }
        let n_modes = self.num_modes();
        if out.len() != n_modes {
            return Err(SpectralError::LengthMismatch {
                expected: n_modes,
                actual: out.len(),
            }
            .into());
        }
        if x1.is_empty() {
            out.fill(Complex::new(S::ZERO, S::ZERO));
            return Ok(());
        }

        let n_grid = self.g1 * self.g2;
        let mut grid_c64 = vec![Complex64::new(0.0, 0.0); n_grid];
        let g1_f = self.g1 as f64;
        let g2_f = self.g2 as f64;
        let g1_i = self.g1 as isize;
        let g2_i = self.g2 as isize;
        let half_w = (self.width / 2) as isize;
        let inv_hw = 2.0 / (self.width as f64);

        let mut w1_arr = [0.0_f64; 16];
        let mut w2_arr = [0.0_f64; 16];
        let mut idx1_arr = [0usize; 16];
        let mut idx2_arr = [0usize; 16];

        for j in 0..x1.len() {
            let mut u1 = x1[j] * (g1_f / TWO_PI);
            let mut u2 = x2[j] * (g2_f / TWO_PI);
            u1 -= (u1 / g1_f).floor() * g1_f;
            u2 -= (u2 / g2_f).floor() * g2_f;
            let i1_0 = (u1.floor() as isize) - half_w + 1;
            let i2_0 = (u2.floor() as isize) - half_w + 1;

            for t in 0..self.width {
                let g1i = i1_0 + (t as isize);
                let z1 = ((g1i as f64) - u1) * inv_hw;
                let a1 = 1.0 - z1 * z1;
                w1_arr[t] = if a1 > 0.0 {
                    (self.beta * (a1.sqrt() - 1.0)).exp()
                } else {
                    0.0
                };
                idx1_arr[t] = g1i.rem_euclid(g1_i) as usize;

                let g2i = i2_0 + (t as isize);
                let z2 = ((g2i as f64) - u2) * inv_hw;
                let a2 = 1.0 - z2 * z2;
                w2_arr[t] = if a2 > 0.0 {
                    (self.beta * (a2.sqrt() - 1.0)).exp()
                } else {
                    0.0
                };
                idx2_arr[t] = g2i.rem_euclid(g2_i) as usize;
            }

            let cr = c[j].re.to_f64();
            let ci = c[j].im.to_f64();
            for t1 in 0..self.width {
                let w1 = w1_arr[t1];
                if w1 == 0.0 {
                    continue;
                }
                let row = idx1_arr[t1] * self.g2;
                let cr1 = cr * w1;
                let ci1 = ci * w1;
                for t2 in 0..self.width {
                    let w2 = w2_arr[t2];
                    if w2 == 0.0 {
                        continue;
                    }
                    let cell = &mut grid_c64[row + idx2_arr[t2]];
                    cell.re += cr1 * w2;
                    cell.im += ci1 * w2;
                }
            }
        }

        let grid_s: Vec<Complex<S>> = grid_c64
            .into_iter()
            .map(|z| Complex::new(S::from_f64(z.re), S::from_f64(z.im)))
            .collect();

        let prec = self.gpu_precision();
        let kernels = crate::kernels::PrecisionKernels::for_precision(prec)?;

        let grid_bytes = n_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = n_modes
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.fft2d.checked_scratch_bytes(1)?;

        let (flight, pin_in, pin_out, dev_grid, dev_modes, scratch) =
            ws.acquire_io(grid_bytes, out_bytes, grid_bytes, out_bytes, scratch_bytes)?;
        let scratch = scratch.expect("2D FFT always requests transpose scratch");
        S::pack_complex_pinned(prec, &grid_s, pin_in);

        let deconv_params = NufftDeconv2dParams {
            m1: to_u32(self.m1)?,
            m2: to_u32(self.m2)?,
            g1: to_u32(self.g1)?,
            g2: to_u32(self.g2)?,
            sign_pos: u32::from(self.sign > 0),
            _pad: 0,
        };

        flight.record_start()?;
        // SAFETY: Pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_grid, grid_bytes)?;
            self.fft2d
                .encode_passes(flight, dev_grid, 0, scratch, 0, 1, self.sign > 0, 1.0)?;
            launch_1d(
                flight,
                &kernels.nufft_deconvolve_2d,
                &[
                    (dev_grid, 0),
                    (&self.dev_inv_phi1, 0),
                    (&self.dev_inv_phi2, 0),
                    (dev_modes, 0),
                ],
                &deconv_params,
                n_modes,
            )?;
            flight.download_async(dev_modes, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(prec, pin_out, out);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    fn gpu_precision(&self) -> GpuPrecision {
        self.fft2d.gpu_precision()
    }

    /// Convenience allocating Type-1 2D NUFFT (`non-uniform -> uniform`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn type1(
        &self,
        x1: &[f64],
        x2: &[f64],
        c: &[Complex<S>],
    ) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.num_modes()];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.type1_with(x1, x2, c, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Type-2 2D NUFFT (`uniform -> non-uniform`):
    /// $c_j = \sum_{k_1, k_2} f_{k_1, k_2} \exp(i \cdot \text{sign} \cdot (k_1 x_{1,j} + k_2 x_{2,j}))$.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on mismatched lengths, or [`HipFftError::Hip`].
    pub fn type2_with(
        &self,
        modes: &[Complex<S>],
        x1: &[f64],
        x2: &[f64],
        out: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        let n_modes = self.num_modes();
        if modes.len() != n_modes {
            return Err(SpectralError::LengthMismatch {
                expected: n_modes,
                actual: modes.len(),
            }
            .into());
        }
        if x1.len() != x2.len() || x1.len() != out.len() {
            return Err(SpectralError::LengthMismatch {
                expected: x1.len(),
                actual: if x1.len() != x2.len() {
                    x2.len()
                } else {
                    out.len()
                },
            }
            .into());
        }
        if x1.is_empty() {
            return Ok(());
        }

        let prec = self.gpu_precision();
        let kernels = crate::kernels::PrecisionKernels::for_precision(prec)?;
        let n_grid = self.g1 * self.g2;
        let modes_bytes = n_modes
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = out
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let x_bytes = x1
            .len()
            .checked_mul(size_of::<f64>())
            .ok_or(FftError::SizeOverflow)?;
        let x_span = checked_align_up(x_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let x1_off = checked_align_up(modes_bytes.max(out_bytes), SUB_BUFFER_ALIGN)
            .ok_or(FftError::SizeOverflow)?;
        let x2_off = x1_off.checked_add(x_span).ok_or(FftError::SizeOverflow)?;
        let dev_p_bytes = x2_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?;
        let grid_bytes = n_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.fft2d.checked_scratch_bytes(1)?;

        let (flight, pin_in, pin_out, dev_p, dev_grid, scratch) = ws.acquire_io(
            dev_p_bytes,
            out_bytes,
            dev_p_bytes,
            grid_bytes,
            scratch_bytes,
        )?;
        let scratch = scratch.expect("2D FFT always requests transpose scratch");
        S::pack_complex_pinned(prec, modes, pin_in);
        // SAFETY: `x1_off` and `x2_off` are 256-byte aligned and in-bounds of `pin_in`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                x1.as_ptr(),
                pin_in.as_mut_ptr().add(x1_off).cast::<f64>(),
                x1.len(),
            );
            std::ptr::copy_nonoverlapping(
                x2.as_ptr(),
                pin_in.as_mut_ptr().add(x2_off).cast::<f64>(),
                x2.len(),
            );
        }

        let deconv_params = NufftDeconv2dParams {
            m1: to_u32(self.m1)?,
            m2: to_u32(self.m2)?,
            g1: to_u32(self.g1)?,
            g2: to_u32(self.g2)?,
            sign_pos: u32::from(self.sign > 0),
            _pad: 0,
        };
        let interp_params = NufftInterp2dParams {
            n_pts: to_u32(x1.len())?,
            g1: to_u32(self.g1)?,
            g2: to_u32(self.g2)?,
            width: to_u32(self.width)?,
            beta: self.beta,
        };

        flight.record_start()?;
        // SAFETY: `dev_p[0..out_bytes]`, `dev_p[x1_off..]`, and `dev_p[x2_off..]` are disjoint;
        // all buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
            flight.zero_async(dev_grid, grid_bytes)?;
            launch_1d(
                flight,
                &kernels.nufft_pad_deconvolve_2d,
                &[
                    (dev_p, 0),
                    (&self.dev_inv_phi1, 0),
                    (&self.dev_inv_phi2, 0),
                    (dev_grid, 0),
                ],
                &deconv_params,
                n_modes,
            )?;
            self.fft2d
                .encode_passes(flight, dev_grid, 0, scratch, 0, 1, self.sign > 0, 1.0)?;
            launch_1d(
                flight,
                &kernels.nufft_interp_2d,
                &[(dev_grid, 0), (dev_p, x1_off), (dev_p, x2_off), (dev_p, 0)],
                &interp_params,
                x1.len(),
            )?;
            flight.download_async(dev_p, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(prec, pin_out, out);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Convenience allocating Type-2 2D NUFFT (`uniform -> non-uniform`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn type2(
        &self,
        modes: &[Complex<S>],
        x1: &[f64],
        x2: &[f64],
    ) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); x1.len()];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.type2_with(modes, x1, x2, &mut out, &mut ws)?;
        Ok(out)
    }
}

/// AMD HIP GPU 3D Non-Uniform FFT plan supporting Type-1 (`NU -> U`) and Type-2 (`U -> NU`)
/// over row-major `(m1, m2, m3)` Fourier volumes (`m3` contiguous) using [`HipFftPlan3D`] and
/// [`cauldrun_hip::HipFlight`] pinned-host pipelining.
pub struct HipNufftPlan3D<S: HipScalar> {
    m1: usize,
    m2: usize,
    m3: usize,
    g1: usize,
    g2: usize,
    g3: usize,
    width: usize,
    beta: f64,
    sign: i32,
    fft3d: HipFftPlan3D<S>,
    dev_inv_phi1: HipBuffer,
    dev_inv_phi2: HipBuffer,
    dev_inv_phi3: HipBuffer,
}

impl<S: HipScalar> fmt::Debug for HipNufftPlan3D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipNufftPlan3D")
            .field("scalar", &S::LABEL)
            .field("shape", &(self.m1, self.m2, self.m3))
            .field("grid", &(self.g1, self.g2, self.g3))
            .field("sign", &self.sign)
            .finish()
    }
}

impl<S: HipScalar> HipNufftPlan3D<S> {
    /// Construct a 3D GPU NUFFT plan for `(m1, m2, m3)` modes and exponent `sign` (`+1` or `-1`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::Spectral`], [`HipFftError::ExceedsGpuLimit`],
    /// or [`HipFftError::Hip`].
    pub fn new(m1: usize, m2: usize, m3: usize, sign: i32) -> Result<Self, HipFftError> {
        Self::with_precision(m1, m2, m3, sign, HipFftPrecision::Auto)
    }

    /// Construct a 3D GPU NUFFT plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(
        m1: usize,
        m2: usize,
        m3: usize,
        sign: i32,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, m1, m2, m3, sign, precision)
    }

    /// Construct a 3D GPU NUFFT plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::Spectral`], [`HipFftError::ExceedsGpuLimit`],
    /// or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        m1: usize,
        m2: usize,
        m3: usize,
        sign: i32,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if m1 == 0 || m2 == 0 || m3 == 0 {
            return Err(FftError::ZeroLength.into());
        }
        if sign != 1 && sign != -1 {
            return Err(SpectralError::InvalidParameter {
                message: "sign (must be +1 or -1)".into(),
            }
            .into());
        }
        let prec = S::resolve_precision(ctx, precision);
        let (width, beta) = es_kernel_params(prec);
        let g1 = next_fast_len((2 * m1).max(width + 2));
        let g2 = next_fast_len((2 * m2).max(width + 2));
        let g3 = next_fast_len((2 * m3).max(width + 2));
        let fft3d = HipFftPlan3D::<S>::with_context_and_precision(ctx, g1, g2, g3, precision)?;
        let inv_phi1 = build_inv_phi_table(m1, g1, width, beta);
        let inv_phi2 = build_inv_phi_table(m2, g2, width, beta);
        let inv_phi3 = build_inv_phi_table(m3, g3, width, beta);
        let dev_inv_phi1 = S::upload_real_table(ctx, prec, &inv_phi1)?;
        let dev_inv_phi2 = S::upload_real_table(ctx, prec, &inv_phi2)?;
        let dev_inv_phi3 = S::upload_real_table(ctx, prec, &inv_phi3)?;

        Ok(Self {
            m1,
            m2,
            m3,
            g1,
            g2,
            g3,
            width,
            beta,
            sign,
            fft3d,
            dev_inv_phi1,
            dev_inv_phi2,
            dev_inv_phi3,
        })
    }

    /// Output/input Fourier mode grid dimensions `(m1, m2, m3)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.m1, self.m2, self.m3)
    }

    /// Total uniform Fourier modes `m1 * m2 * m3`.
    #[must_use]
    #[inline]
    pub fn num_modes(&self) -> usize {
        self.m1 * self.m2 * self.m3
    }

    /// Internal oversampled 3D FFT grid dimensions `(g1, g2, g3)`.
    #[must_use]
    #[inline]
    pub fn grid_shape(&self) -> (usize, usize, usize) {
        (self.g1, self.g2, self.g3)
    }

    /// Transform exponent sign (`+1` or `-1`).
    #[must_use]
    #[inline]
    pub fn sign(&self) -> i32 {
        self.sign
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.fft3d.context()
    }

    fn gpu_precision(&self) -> GpuPrecision {
        self.fft3d.gpu_precision()
    }

    /// Type-1 3D NUFFT (`non-uniform -> uniform`):
    /// $f_{k_1, k_2, k_3} = \sum_j c_j \exp(i \cdot \text{sign} \cdot (k_1 x_{1,j} + k_2 x_{2,j} + k_3 x_{3,j}))$.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on mismatched lengths, or [`HipFftError::Hip`].
    #[allow(clippy::too_many_arguments)]
    pub fn type1_with(
        &self,
        x1: &[f64],
        x2: &[f64],
        x3: &[f64],
        c: &[Complex<S>],
        out: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        let n_modes = self.num_modes();
        if x1.len() != x2.len() || x1.len() != x3.len() || x1.len() != c.len() {
            return Err(SpectralError::LengthMismatch {
                expected: x1.len(),
                actual: if x1.len() != x2.len() {
                    x2.len()
                } else if x1.len() != x3.len() {
                    x3.len()
                } else {
                    c.len()
                },
            }
            .into());
        }
        if out.len() != n_modes {
            return Err(SpectralError::LengthMismatch {
                expected: n_modes,
                actual: out.len(),
            }
            .into());
        }
        if x1.is_empty() {
            out.fill(Complex::new(S::ZERO, S::ZERO));
            return Ok(());
        }

        let n_grid = self.g1 * self.g2 * self.g3;
        let mut grid_c64 = vec![Complex64::new(0.0, 0.0); n_grid];
        let g1_f = self.g1 as f64;
        let g2_f = self.g2 as f64;
        let g3_f = self.g3 as f64;
        let g1_i = self.g1 as isize;
        let g2_i = self.g2 as isize;
        let g3_i = self.g3 as isize;
        let half_w = (self.width / 2) as isize;
        let inv_hw = 2.0 / (self.width as f64);

        let mut w1_arr = [0.0_f64; 16];
        let mut w2_arr = [0.0_f64; 16];
        let mut w3_arr = [0.0_f64; 16];
        let mut idx1_arr = [0usize; 16];
        let mut idx2_arr = [0usize; 16];
        let mut idx3_arr = [0usize; 16];

        for j in 0..x1.len() {
            let mut u1 = x1[j] * (g1_f / TWO_PI);
            let mut u2 = x2[j] * (g2_f / TWO_PI);
            let mut u3 = x3[j] * (g3_f / TWO_PI);
            u1 -= (u1 / g1_f).floor() * g1_f;
            u2 -= (u2 / g2_f).floor() * g2_f;
            u3 -= (u3 / g3_f).floor() * g3_f;
            let i1_0 = (u1.floor() as isize) - half_w + 1;
            let i2_0 = (u2.floor() as isize) - half_w + 1;
            let i3_0 = (u3.floor() as isize) - half_w + 1;

            for t in 0..self.width {
                let g1i = i1_0 + (t as isize);
                let z1 = ((g1i as f64) - u1) * inv_hw;
                let a1 = 1.0 - z1 * z1;
                w1_arr[t] = if a1 > 0.0 {
                    (self.beta * (a1.sqrt() - 1.0)).exp()
                } else {
                    0.0
                };
                idx1_arr[t] = g1i.rem_euclid(g1_i) as usize;

                let g2i = i2_0 + (t as isize);
                let z2 = ((g2i as f64) - u2) * inv_hw;
                let a2 = 1.0 - z2 * z2;
                w2_arr[t] = if a2 > 0.0 {
                    (self.beta * (a2.sqrt() - 1.0)).exp()
                } else {
                    0.0
                };
                idx2_arr[t] = g2i.rem_euclid(g2_i) as usize;

                let g3i = i3_0 + (t as isize);
                let z3 = ((g3i as f64) - u3) * inv_hw;
                let a3 = 1.0 - z3 * z3;
                w3_arr[t] = if a3 > 0.0 {
                    (self.beta * (a3.sqrt() - 1.0)).exp()
                } else {
                    0.0
                };
                idx3_arr[t] = g3i.rem_euclid(g3_i) as usize;
            }

            let cr = c[j].re.to_f64();
            let ci = c[j].im.to_f64();
            for t1 in 0..self.width {
                let w1 = w1_arr[t1];
                if w1 == 0.0 {
                    continue;
                }
                let plane = idx1_arr[t1] * self.g2;
                let cr1 = cr * w1;
                let ci1 = ci * w1;
                for t2 in 0..self.width {
                    let w2 = w2_arr[t2];
                    if w2 == 0.0 {
                        continue;
                    }
                    let row = (plane + idx2_arr[t2]) * self.g3;
                    let cr12 = cr1 * w2;
                    let ci12 = ci1 * w2;
                    for t3 in 0..self.width {
                        let w3 = w3_arr[t3];
                        if w3 == 0.0 {
                            continue;
                        }
                        let cell = &mut grid_c64[row + idx3_arr[t3]];
                        cell.re += cr12 * w3;
                        cell.im += ci12 * w3;
                    }
                }
            }
        }

        let grid_s: Vec<Complex<S>> = grid_c64
            .into_iter()
            .map(|z| Complex::new(S::from_f64(z.re), S::from_f64(z.im)))
            .collect();

        let prec = self.gpu_precision();
        let kernels = crate::kernels::PrecisionKernels::for_precision(prec)?;

        let grid_bytes = n_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = n_modes
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.fft3d.checked_scratch_bytes(1)?;

        let (flight, pin_in, pin_out, dev_grid, dev_modes, scratch) =
            ws.acquire_io(grid_bytes, out_bytes, grid_bytes, out_bytes, scratch_bytes)?;
        let scratch = scratch.expect("3D FFT always requests transpose scratch");
        S::pack_complex_pinned(prec, &grid_s, pin_in);

        let deconv_params = NufftDeconv3dParams {
            m1: to_u32(self.m1)?,
            m2: to_u32(self.m2)?,
            m3: to_u32(self.m3)?,
            g1: to_u32(self.g1)?,
            g2: to_u32(self.g2)?,
            g3: to_u32(self.g3)?,
            sign_pos: u32::from(self.sign > 0),
            _pad: 0,
        };

        flight.record_start()?;
        // SAFETY: Pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_grid, grid_bytes)?;
            self.fft3d
                .encode_passes(flight, dev_grid, 0, scratch, 0, 1, self.sign > 0, 1.0)?;
            launch_1d(
                flight,
                &kernels.nufft_deconvolve_3d,
                &[
                    (dev_grid, 0),
                    (&self.dev_inv_phi1, 0),
                    (&self.dev_inv_phi2, 0),
                    (&self.dev_inv_phi3, 0),
                    (dev_modes, 0),
                ],
                &deconv_params,
                n_modes,
            )?;
            flight.download_async(dev_modes, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(prec, pin_out, out);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Convenience allocating Type-1 3D NUFFT (`non-uniform -> uniform`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn type1(
        &self,
        x1: &[f64],
        x2: &[f64],
        x3: &[f64],
        c: &[Complex<S>],
    ) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.num_modes()];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.type1_with(x1, x2, x3, c, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Type-2 3D NUFFT (`uniform -> non-uniform`):
    /// $c_j = \sum_{k_1, k_2, k_3} f_{k_1, k_2, k_3} \exp(i \cdot \text{sign} \cdot (k_1 x_{1,j} + k_2 x_{2,j} + k_3 x_{3,j}))$.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on mismatched lengths, or [`HipFftError::Hip`].
    #[allow(clippy::too_many_arguments)]
    pub fn type2_with(
        &self,
        modes: &[Complex<S>],
        x1: &[f64],
        x2: &[f64],
        x3: &[f64],
        out: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        let n_modes = self.num_modes();
        if modes.len() != n_modes {
            return Err(SpectralError::LengthMismatch {
                expected: n_modes,
                actual: modes.len(),
            }
            .into());
        }
        if x1.len() != x2.len() || x1.len() != x3.len() || x1.len() != out.len() {
            return Err(SpectralError::LengthMismatch {
                expected: x1.len(),
                actual: if x1.len() != x2.len() {
                    x2.len()
                } else if x1.len() != x3.len() {
                    x3.len()
                } else {
                    out.len()
                },
            }
            .into());
        }
        if x1.is_empty() {
            return Ok(());
        }

        let prec = self.gpu_precision();
        let kernels = crate::kernels::PrecisionKernels::for_precision(prec)?;
        let n_grid = self.g1 * self.g2 * self.g3;
        let modes_bytes = n_modes
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = out
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let x_bytes = x1
            .len()
            .checked_mul(size_of::<f64>())
            .ok_or(FftError::SizeOverflow)?;
        let x_span = checked_align_up(x_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let x1_off = checked_align_up(modes_bytes.max(out_bytes), SUB_BUFFER_ALIGN)
            .ok_or(FftError::SizeOverflow)?;
        let x2_off = x1_off.checked_add(x_span).ok_or(FftError::SizeOverflow)?;
        let x3_off = x2_off.checked_add(x_span).ok_or(FftError::SizeOverflow)?;
        let dev_p_bytes = x3_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?;
        let grid_bytes = n_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.fft3d.checked_scratch_bytes(1)?;

        let (flight, pin_in, pin_out, dev_p, dev_grid, scratch) = ws.acquire_io(
            dev_p_bytes,
            out_bytes,
            dev_p_bytes,
            grid_bytes,
            scratch_bytes,
        )?;
        let scratch = scratch.expect("3D FFT always requests transpose scratch");
        S::pack_complex_pinned(prec, modes, pin_in);
        // SAFETY: `x1_off`, `x2_off`, and `x3_off` are 256-byte aligned and in-bounds of `pin_in`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                x1.as_ptr(),
                pin_in.as_mut_ptr().add(x1_off).cast::<f64>(),
                x1.len(),
            );
            std::ptr::copy_nonoverlapping(
                x2.as_ptr(),
                pin_in.as_mut_ptr().add(x2_off).cast::<f64>(),
                x2.len(),
            );
            std::ptr::copy_nonoverlapping(
                x3.as_ptr(),
                pin_in.as_mut_ptr().add(x3_off).cast::<f64>(),
                x3.len(),
            );
        }

        let deconv_params = NufftDeconv3dParams {
            m1: to_u32(self.m1)?,
            m2: to_u32(self.m2)?,
            m3: to_u32(self.m3)?,
            g1: to_u32(self.g1)?,
            g2: to_u32(self.g2)?,
            g3: to_u32(self.g3)?,
            sign_pos: u32::from(self.sign > 0),
            _pad: 0,
        };
        let interp_params = NufftInterp3dParams {
            n_pts: to_u32(x1.len())?,
            g1: to_u32(self.g1)?,
            g2: to_u32(self.g2)?,
            g3: to_u32(self.g3)?,
            width: to_u32(self.width)?,
            _pad: 0,
            beta: self.beta,
        };

        flight.record_start()?;
        // SAFETY: `dev_p[0..out_bytes]` and `dev_p[x1_off/x2_off/x3_off..]` are disjoint;
        // all buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
            flight.zero_async(dev_grid, grid_bytes)?;
            launch_1d(
                flight,
                &kernels.nufft_pad_deconvolve_3d,
                &[
                    (dev_p, 0),
                    (&self.dev_inv_phi1, 0),
                    (&self.dev_inv_phi2, 0),
                    (&self.dev_inv_phi3, 0),
                    (dev_grid, 0),
                ],
                &deconv_params,
                n_modes,
            )?;
            self.fft3d
                .encode_passes(flight, dev_grid, 0, scratch, 0, 1, self.sign > 0, 1.0)?;
            launch_1d(
                flight,
                &kernels.nufft_interp_3d,
                &[
                    (dev_grid, 0),
                    (dev_p, x1_off),
                    (dev_p, x2_off),
                    (dev_p, x3_off),
                    (dev_p, 0),
                ],
                &interp_params,
                x1.len(),
            )?;
            flight.download_async(dev_p, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(prec, pin_out, out);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Convenience allocating Type-2 3D NUFFT (`uniform -> non-uniform`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn type2(
        &self,
        modes: &[Complex<S>],
        x1: &[f64],
        x2: &[f64],
        x3: &[f64],
    ) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); x1.len()];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.type2_with(modes, x1, x2, x3, &mut out, &mut ws)?;
        Ok(out)
    }
}
