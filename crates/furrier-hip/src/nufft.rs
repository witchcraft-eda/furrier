//! AMD HIP GPU 1D, 2D, and 3D Non-Uniform Fast Fourier Transform plans
//! ([`HipNufftPlan1D`], [`HipNufftPlan2D`], [`HipNufftPlan3D`]) supporting Type-1
//! (non-uniform -> uniform) and Type-2 (uniform -> non-uniform) transforms using
//! Barnett–Magland–af Klinteberg exponential-of-semicircle (ES) GPU spreading and
//! interpolation kernels, VRAM-resident execution, and [`HipCapturedPlan`] (`HipGraphExec`).
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;

use broomstick_complex::Complex;
use cauldrun_hip::{HipBuffer, HipContext, HipError, HipFlight};
use furrier_core::{FftError, next_fast_len};
use furrier_spectral::SpectralError;

use crate::HipFftError;
use crate::graph::{DispatchTarget, GraphCacheKey, HipCapturedPlan, PlanGraphCache};
use crate::kernels::{
    GpuPrecision, NufftDeconv2dParams, NufftDeconv3dParams, NufftDeconvParams, NufftInterp1dParams,
    NufftInterp2dParams, NufftInterp3dParams, PrecisionKernels, encode_zero_bytes,
};
use crate::plan1d::{HipFftPlan, SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use crate::plan2d::HipFftPlan2D;
use crate::plan3d::HipFftPlan3D;
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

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

/// AMD HIP GPU 1D Non-Uniform FFT plan supporting Type-1 (`NU -> U`) and Type-2 (`U -> NU`)
/// end-to-end on GPU (including GPU ES spreading for Type-1 and GPU interpolation for Type-2).
pub struct HipNufftPlan1D<S: HipScalar> {
    n_modes: usize,
    n_grid: usize,
    width: usize,
    beta: f64,
    sign: i32,
    fft: HipFftPlan<S>,
    dev_inv_phi: HipBuffer,
    graph_cache: PlanGraphCache,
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
            graph_cache: PlanGraphCache::new(),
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

    fn checked_device_scratch_layout(&self) -> Result<(usize, usize, usize), HipFftError> {
        let prec = self.fft.gpu_precision();
        let grid_bytes = self
            .n_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let grid_span =
            checked_align_up(grid_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let fft_scr = self.fft.checked_scratch_bytes(1)?;
        let total = grid_span
            .checked_add(fft_scr)
            .ok_or(FftError::SizeOverflow)?;
        Ok((grid_span, fft_scr, total))
    }

    /// Required VRAM scratch buffer size in bytes for [`Self::type1_device`], [`Self::type2_device`],
    /// and graph capture.
    #[must_use]
    pub fn device_scratch_bytes(&self) -> usize {
        self.checked_device_scratch_layout()
            .map_or(usize::MAX, |(_, _, total)| total)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_type1_target(
        &self,
        target: &mut DispatchTarget<'_>,
        dev_x: &HipBuffer,
        x_off: usize,
        dev_c: &HipBuffer,
        c_off: usize,
        n_pts: usize,
        dev_modes_out: &HipBuffer,
        modes_off: usize,
        dev_grid: &HipBuffer,
        grid_off: usize,
        fft_scratch: Option<&HipBuffer>,
        fft_scr_off: usize,
    ) -> Result<(), HipFftError> {
        let prec = self.fft.gpu_precision();
        let kernels = self.fft.kernels();
        let grid_bytes = self
            .n_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let spread_params = NufftInterp1dParams {
            n_pts: to_u32(n_pts)?,
            n_grid: to_u32(self.n_grid)?,
            width: to_u32(self.width)?,
            _pad: 0,
            beta: self.beta,
        };
        let deconv_params = NufftDeconvParams {
            n_modes: to_u32(self.n_modes)?,
            n_grid: to_u32(self.n_grid)?,
            sign_pos: u32::from(self.sign > 0),
            _pad: 0,
        };

        // SAFETY: Caller guarantees disjoint validated buffers alive across execution.
        unsafe {
            encode_zero_bytes(target, kernels, dev_grid, grid_off, grid_bytes)?;
            target.launch_1d(
                &kernels.nufft_spread_1d,
                &[(dev_x, x_off), (dev_c, c_off), (dev_grid, grid_off)],
                &spread_params,
                n_pts,
            )?;
            if prec == GpuPrecision::DoubleSingle {
                target.launch_1d(
                    &kernels.nufft_double2_to_ds,
                    &[(dev_grid, grid_off)],
                    &deconv_params,
                    self.n_grid,
                )?;
            }
            self.fft.encode_passes_target(
                target,
                dev_grid,
                grid_off,
                fft_scratch,
                fft_scr_off,
                1,
                self.sign > 0,
                1.0,
            )?;
            target.launch_1d(
                &kernels.nufft_deconvolve_1d,
                &[
                    (dev_grid, grid_off),
                    (&self.dev_inv_phi, 0),
                    (dev_modes_out, modes_off),
                ],
                &deconv_params,
                self.n_modes,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_type2_target(
        &self,
        target: &mut DispatchTarget<'_>,
        dev_modes: &HipBuffer,
        modes_off: usize,
        dev_x: &HipBuffer,
        x_off: usize,
        n_pts: usize,
        dev_out: &HipBuffer,
        out_off: usize,
        dev_grid: &HipBuffer,
        grid_off: usize,
        fft_scratch: Option<&HipBuffer>,
        fft_scr_off: usize,
    ) -> Result<(), HipFftError> {
        let prec = self.fft.gpu_precision();
        let kernels = self.fft.kernels();
        let grid_bytes = self
            .n_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let deconv_params = NufftDeconvParams {
            n_modes: to_u32(self.n_modes)?,
            n_grid: to_u32(self.n_grid)?,
            sign_pos: u32::from(self.sign > 0),
            _pad: 0,
        };
        let interp_params = NufftInterp1dParams {
            n_pts: to_u32(n_pts)?,
            n_grid: to_u32(self.n_grid)?,
            width: to_u32(self.width)?,
            _pad: 0,
            beta: self.beta,
        };

        // SAFETY: Caller guarantees validated buffers alive across execution.
        unsafe {
            encode_zero_bytes(target, kernels, dev_grid, grid_off, grid_bytes)?;
            target.launch_1d(
                &kernels.nufft_pad_deconvolve_1d,
                &[
                    (dev_modes, modes_off),
                    (&self.dev_inv_phi, 0),
                    (dev_grid, grid_off),
                ],
                &deconv_params,
                self.n_modes,
            )?;
            self.fft.encode_passes_target(
                target,
                dev_grid,
                grid_off,
                fft_scratch,
                fft_scr_off,
                1,
                self.sign > 0,
                1.0,
            )?;
            target.launch_1d(
                &kernels.nufft_interp_1d,
                &[(dev_grid, grid_off), (dev_x, x_off), (dev_out, out_off)],
                &interp_params,
                n_pts,
            )?;
        }
        Ok(())
    }

    /// Execute Type-1 1D NUFFT directly on VRAM-resident buffers (zero PCIe DMA),
    /// auto-caching the multi-kernel DAG in a `HipGraphExec` when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffer sizes are insufficient or execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn type1_device(
        &self,
        dev_x: &HipBuffer,
        dev_c: &HipBuffer,
        n_pts: usize,
        dev_modes_out: &mut HipBuffer,
        scratch: &mut HipBuffer,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        let prec = self.fft.gpu_precision();
        let (grid_span, fft_scr, need_scr) = self.checked_device_scratch_layout()?;
        let need_x = n_pts * size_of::<f64>();
        let need_c = n_pts * prec.complex_bytes();
        let need_m = self.n_modes * prec.complex_bytes();
        if dev_x.logical_bytes() < need_x
            || dev_c.logical_bytes() < need_c
            || dev_modes_out.logical_bytes() < need_m
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: "HipNufftPlan1D::type1_device buffer capacity too small".into(),
            }
            .into());
        }
        if n_pts == 0 {
            let kernels = self.fft.kernels();
            flight.record_start()?;
            let mut target = DispatchTarget::Flight(flight);
            // SAFETY: Buffer bounds validated above.
            unsafe {
                encode_zero_bytes(&mut target, kernels, dev_modes_out, 0, need_m)?;
            }
            flight.record_end()?;
            flight.synchronize()?;
            return Ok(flight.elapsed_ms().ok());
        }
        let inner_scr = (fft_scr > 0).then_some(&*scratch);
        let key = GraphCacheKey::from_6(
            1,
            n_pts,
            [
                dev_x.device_addr(),
                dev_c.device_addr(),
                dev_modes_out.device_addr(),
                scratch.device_addr(),
                0,
                0,
            ],
            0,
        );
        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_type1_target(
                        &mut target,
                        dev_x,
                        0,
                        dev_c,
                        0,
                        n_pts,
                        dev_modes_out,
                        0,
                        scratch,
                        0,
                        inner_scr,
                        grid_span,
                    )
                })?
        } {
            return Ok(ms);
        }

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_type1_target(
                &mut target,
                dev_x,
                0,
                dev_c,
                0,
                n_pts,
                dev_modes_out,
                0,
                scratch,
                0,
                inner_scr,
                grid_span,
            )?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Execute Type-2 1D NUFFT directly on VRAM-resident buffers (zero PCIe DMA),
    /// auto-caching the multi-kernel DAG in a `HipGraphExec` when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffer sizes are insufficient or execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn type2_device(
        &self,
        dev_modes: &HipBuffer,
        dev_x: &HipBuffer,
        n_pts: usize,
        dev_out: &mut HipBuffer,
        scratch: &mut HipBuffer,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if n_pts == 0 {
            return Ok(Some(0.0));
        }
        let prec = self.fft.gpu_precision();
        let (grid_span, fft_scr, need_scr) = self.checked_device_scratch_layout()?;
        let need_x = n_pts * size_of::<f64>();
        let need_out = n_pts * prec.complex_bytes();
        let need_m = self.n_modes * prec.complex_bytes();
        if dev_modes.logical_bytes() < need_m
            || dev_x.logical_bytes() < need_x
            || dev_out.logical_bytes() < need_out
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: "HipNufftPlan1D::type2_device buffer capacity too small".into(),
            }
            .into());
        }
        let inner_scr = (fft_scr > 0).then_some(&*scratch);
        let key = GraphCacheKey::from_6(
            2,
            n_pts,
            [
                dev_modes.device_addr(),
                dev_x.device_addr(),
                dev_out.device_addr(),
                scratch.device_addr(),
                0,
                0,
            ],
            0,
        );
        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_type2_target(
                        &mut target,
                        dev_modes,
                        0,
                        dev_x,
                        0,
                        n_pts,
                        dev_out,
                        0,
                        scratch,
                        0,
                        inner_scr,
                        grid_span,
                    )
                })?
        } {
            return Ok(ms);
        }

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_type2_target(
                &mut target,
                dev_modes,
                0,
                dev_x,
                0,
                n_pts,
                dev_out,
                0,
                scratch,
                0,
                inner_scr,
                grid_span,
            )?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Capture Type-1 1D NUFFT over persistent VRAM buffers into a [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] on insufficient buffer capacities or capture failure.
    pub fn capture_type1_graph(
        &self,
        dev_x: &HipBuffer,
        dev_c: &HipBuffer,
        n_pts: usize,
        dev_modes_out: &HipBuffer,
        scratch: &HipBuffer,
    ) -> Result<HipCapturedPlan, HipFftError> {
        let prec = self.fft.gpu_precision();
        let (grid_span, fft_scr, need_scr) = self.checked_device_scratch_layout()?;
        if dev_x.logical_bytes() < n_pts * size_of::<f64>()
            || dev_c.logical_bytes() < n_pts * prec.complex_bytes()
            || dev_modes_out.logical_bytes() < self.n_modes * prec.complex_bytes()
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: "HipNufftPlan1D::capture_type1_graph buffer capacity too small".into(),
            }
            .into());
        }
        let inner_scr = (fft_scr > 0).then_some(scratch);
        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_type1_target(
                    target,
                    dev_x,
                    0,
                    dev_c,
                    0,
                    n_pts,
                    dev_modes_out,
                    0,
                    scratch,
                    0,
                    inner_scr,
                    grid_span,
                )
            }
        })
    }

    /// Capture Type-2 1D NUFFT over persistent VRAM buffers into a [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] on insufficient buffer capacities or capture failure.
    pub fn capture_type2_graph(
        &self,
        dev_modes: &HipBuffer,
        dev_x: &HipBuffer,
        n_pts: usize,
        dev_out: &HipBuffer,
        scratch: &HipBuffer,
    ) -> Result<HipCapturedPlan, HipFftError> {
        let prec = self.fft.gpu_precision();
        let (grid_span, fft_scr, need_scr) = self.checked_device_scratch_layout()?;
        if dev_modes.logical_bytes() < self.n_modes * prec.complex_bytes()
            || dev_x.logical_bytes() < n_pts * size_of::<f64>()
            || dev_out.logical_bytes() < n_pts * prec.complex_bytes()
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: "HipNufftPlan1D::capture_type2_graph buffer capacity too small".into(),
            }
            .into());
        }
        let inner_scr = (fft_scr > 0).then_some(scratch);
        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_type2_target(
                    target, dev_modes, 0, dev_x, 0, n_pts, dev_out, 0, scratch, 0, inner_scr,
                    grid_span,
                )
            }
        })
    }

    /// Type-1 1D NUFFT (`non-uniform -> uniform`):
    /// $f_k = \sum_j c_j \exp(i \cdot \text{sign} \cdot k x_j)$ executed end-to-end on GPU
    /// (GPU ES spreading -> GPU FFT -> GPU deconvolution) using a reusable [`HipWorkspace`].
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

        let prec = self.fft.gpu_precision();
        let c_bytes = c
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let x_bytes = x
            .len()
            .checked_mul(size_of::<f64>())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = self
            .n_modes
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let x_off = checked_align_up(c_bytes.max(out_bytes), SUB_BUFFER_ALIGN)
            .ok_or(FftError::SizeOverflow)?;
        let dev_p_bytes = x_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?;
        let (grid_span, fft_scr, scr_bytes) = self.checked_device_scratch_layout()?;

        let (flight, pin_in, pin_out, dev_p, _dev_s, scratch) =
            ws.acquire_io(dev_p_bytes, out_bytes, dev_p_bytes, out_bytes, scr_bytes)?;
        let scratch = scratch.expect("NUFFT 1D grid+FFT scratch");
        S::pack_complex_pinned(prec, c, pin_in);
        // SAFETY: `x_off` is 256-byte aligned and in-bounds of `pin_in`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                x.as_ptr(),
                pin_in.as_mut_ptr().add(x_off).cast::<f64>(),
                x.len(),
            );
        }
        let inner_scr = (fft_scr > 0).then_some(&*scratch);

        flight.record_start()?;
        // SAFETY: `dev_p[0..out_bytes]` is only written by `nufft_deconvolve_1d` after
        // `nufft_spread_1d` finishes reading `dev_p[0..c_bytes]` and `dev_p[x_off..]`.
        unsafe {
            flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_type1_target(
                &mut target,
                dev_p,
                x_off,
                dev_p,
                0,
                x.len(),
                dev_p,
                0,
                scratch,
                0,
                inner_scr,
                grid_span,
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
        let x_off = checked_align_up(modes_bytes.max(out_bytes), SUB_BUFFER_ALIGN)
            .ok_or(FftError::SizeOverflow)?;
        let dev_p_bytes = x_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?;
        let (grid_span, fft_scr, scr_bytes) = self.checked_device_scratch_layout()?;

        let (flight, pin_in, pin_out, dev_p, _dev_s, scratch) =
            ws.acquire_io(dev_p_bytes, out_bytes, dev_p_bytes, out_bytes, scr_bytes)?;
        let scratch = scratch.expect("NUFFT 1D grid+FFT scratch");
        S::pack_complex_pinned(prec, modes, pin_in);
        // SAFETY: `x_off` is 256-byte aligned and in-bounds of `pin_in`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                x.as_ptr(),
                pin_in.as_mut_ptr().add(x_off).cast::<f64>(),
                x.len(),
            );
        }
        let inner_scr = (fft_scr > 0).then_some(&*scratch);

        flight.record_start()?;
        // SAFETY: `dev_p[0..out_bytes]` and `dev_p[x_off..]` are strictly disjoint.
        unsafe {
            flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_type2_target(
                &mut target,
                dev_p,
                0,
                dev_p,
                x_off,
                x.len(),
                dev_p,
                0,
                scratch,
                0,
                inner_scr,
                grid_span,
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

/// AMD HIP GPU 2D Non-Uniform FFT plan supporting Type-1 (`NU -> U`) and Type-2 (`U -> NU`)
/// end-to-end on GPU with GPU ES spreading and interpolation.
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
    graph_cache: PlanGraphCache,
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
            graph_cache: PlanGraphCache::new(),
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

    fn gpu_precision(&self) -> GpuPrecision {
        self.fft2d.gpu_precision()
    }

    fn checked_device_scratch_layout(&self) -> Result<(usize, usize), HipFftError> {
        let prec = self.gpu_precision();
        let n_grid = self.g1 * self.g2;
        let grid_bytes = n_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let grid_span =
            checked_align_up(grid_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let fft_scr = self.fft2d.checked_scratch_bytes(1)?;
        let total = grid_span
            .checked_add(fft_scr)
            .ok_or(FftError::SizeOverflow)?;
        Ok((grid_span, total))
    }

    /// Required VRAM scratch buffer size in bytes for [`Self::type1_device`], [`Self::type2_device`],
    /// and graph capture.
    #[must_use]
    pub fn device_scratch_bytes(&self) -> usize {
        self.checked_device_scratch_layout()
            .map_or(usize::MAX, |(_, total)| total)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_type1_target(
        &self,
        target: &mut DispatchTarget<'_>,
        dev_x1: &HipBuffer,
        x1_off: usize,
        dev_x2: &HipBuffer,
        x2_off: usize,
        dev_c: &HipBuffer,
        c_off: usize,
        n_pts: usize,
        dev_modes_out: &HipBuffer,
        modes_off: usize,
        scratch: &HipBuffer,
        scratch_off: usize,
    ) -> Result<(), HipFftError> {
        let prec = self.gpu_precision();
        let kernels = PrecisionKernels::for_precision(prec)?;
        let n_grid = self.g1 * self.g2;
        let grid_bytes = n_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let (grid_span, _) = self.checked_device_scratch_layout()?;
        let fft_scr_off = scratch_off
            .checked_add(grid_span)
            .ok_or(FftError::SizeOverflow)?;

        let spread_params = NufftInterp2dParams {
            n_pts: to_u32(n_pts)?,
            g1: to_u32(self.g1)?,
            g2: to_u32(self.g2)?,
            width: to_u32(self.width)?,
            beta: self.beta,
        };
        let ds_conv_params = NufftDeconvParams {
            n_modes: to_u32(self.num_modes())?,
            n_grid: to_u32(n_grid)?,
            sign_pos: u32::from(self.sign > 0),
            _pad: 0,
        };
        let deconv_params = NufftDeconv2dParams {
            m1: to_u32(self.m1)?,
            m2: to_u32(self.m2)?,
            g1: to_u32(self.g1)?,
            g2: to_u32(self.g2)?,
            sign_pos: u32::from(self.sign > 0),
            _pad: 0,
        };

        // SAFETY: Caller guarantees validated disjoint scratch and I/O buffers.
        unsafe {
            encode_zero_bytes(target, kernels, scratch, scratch_off, grid_bytes)?;
            target.launch_1d(
                &kernels.nufft_spread_2d,
                &[
                    (dev_x1, x1_off),
                    (dev_x2, x2_off),
                    (dev_c, c_off),
                    (scratch, scratch_off),
                ],
                &spread_params,
                n_pts,
            )?;
            if prec == GpuPrecision::DoubleSingle {
                target.launch_1d(
                    &kernels.nufft_double2_to_ds,
                    &[(scratch, scratch_off)],
                    &ds_conv_params,
                    n_grid,
                )?;
            }
            self.fft2d.encode_passes_target(
                target,
                scratch,
                scratch_off,
                scratch,
                fft_scr_off,
                1,
                self.sign > 0,
                1.0,
            )?;
            target.launch_1d(
                &kernels.nufft_deconvolve_2d,
                &[
                    (scratch, scratch_off),
                    (&self.dev_inv_phi1, 0),
                    (&self.dev_inv_phi2, 0),
                    (dev_modes_out, modes_off),
                ],
                &deconv_params,
                self.num_modes(),
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_type2_target(
        &self,
        target: &mut DispatchTarget<'_>,
        dev_modes: &HipBuffer,
        modes_off: usize,
        dev_x1: &HipBuffer,
        x1_off: usize,
        dev_x2: &HipBuffer,
        x2_off: usize,
        n_pts: usize,
        dev_out: &HipBuffer,
        out_off: usize,
        scratch: &HipBuffer,
        scratch_off: usize,
    ) -> Result<(), HipFftError> {
        let prec = self.gpu_precision();
        let kernels = PrecisionKernels::for_precision(prec)?;
        let n_grid = self.g1 * self.g2;
        let grid_bytes = n_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let (grid_span, _) = self.checked_device_scratch_layout()?;
        let fft_scr_off = scratch_off
            .checked_add(grid_span)
            .ok_or(FftError::SizeOverflow)?;

        let deconv_params = NufftDeconv2dParams {
            m1: to_u32(self.m1)?,
            m2: to_u32(self.m2)?,
            g1: to_u32(self.g1)?,
            g2: to_u32(self.g2)?,
            sign_pos: u32::from(self.sign > 0),
            _pad: 0,
        };
        let interp_params = NufftInterp2dParams {
            n_pts: to_u32(n_pts)?,
            g1: to_u32(self.g1)?,
            g2: to_u32(self.g2)?,
            width: to_u32(self.width)?,
            beta: self.beta,
        };

        // SAFETY: Caller guarantees validated buffers alive across execution.
        unsafe {
            encode_zero_bytes(target, kernels, scratch, scratch_off, grid_bytes)?;
            target.launch_1d(
                &kernels.nufft_pad_deconvolve_2d,
                &[
                    (dev_modes, modes_off),
                    (&self.dev_inv_phi1, 0),
                    (&self.dev_inv_phi2, 0),
                    (scratch, scratch_off),
                ],
                &deconv_params,
                self.num_modes(),
            )?;
            self.fft2d.encode_passes_target(
                target,
                scratch,
                scratch_off,
                scratch,
                fft_scr_off,
                1,
                self.sign > 0,
                1.0,
            )?;
            target.launch_1d(
                &kernels.nufft_interp_2d,
                &[
                    (scratch, scratch_off),
                    (dev_x1, x1_off),
                    (dev_x2, x2_off),
                    (dev_out, out_off),
                ],
                &interp_params,
                n_pts,
            )?;
        }
        Ok(())
    }

    /// Execute Type-1 2D NUFFT directly on VRAM-resident buffers (zero PCIe DMA),
    /// auto-caching the multi-kernel DAG in a `HipGraphExec` when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffer capacities are insufficient or execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn type1_device(
        &self,
        dev_x1: &HipBuffer,
        dev_x2: &HipBuffer,
        dev_c: &HipBuffer,
        n_pts: usize,
        dev_modes_out: &mut HipBuffer,
        scratch: &mut HipBuffer,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        let prec = self.gpu_precision();
        let (_, need_scr) = self.checked_device_scratch_layout()?;
        let need_x = n_pts * size_of::<f64>();
        let need_c = n_pts * prec.complex_bytes();
        let need_m = self.num_modes() * prec.complex_bytes();
        if dev_x1.logical_bytes() < need_x
            || dev_x2.logical_bytes() < need_x
            || dev_c.logical_bytes() < need_c
            || dev_modes_out.logical_bytes() < need_m
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: "HipNufftPlan2D::type1_device buffer capacity too small".into(),
            }
            .into());
        }
        if n_pts == 0 {
            let kernels = PrecisionKernels::for_precision(prec)?;
            flight.record_start()?;
            let mut target = DispatchTarget::Flight(flight);
            // SAFETY: Validated buffer bounds.
            unsafe { encode_zero_bytes(&mut target, kernels, dev_modes_out, 0, need_m)? };
            flight.record_end()?;
            flight.synchronize()?;
            return Ok(flight.elapsed_ms().ok());
        }
        let key = GraphCacheKey::from_6(
            1,
            n_pts,
            [
                dev_x1.device_addr(),
                dev_x2.device_addr(),
                dev_c.device_addr(),
                dev_modes_out.device_addr(),
                scratch.device_addr(),
                0,
            ],
            0,
        );
        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_type1_target(
                        &mut target,
                        dev_x1,
                        0,
                        dev_x2,
                        0,
                        dev_c,
                        0,
                        n_pts,
                        dev_modes_out,
                        0,
                        scratch,
                        0,
                    )
                })?
        } {
            return Ok(ms);
        }
        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_type1_target(
                &mut target,
                dev_x1,
                0,
                dev_x2,
                0,
                dev_c,
                0,
                n_pts,
                dev_modes_out,
                0,
                scratch,
                0,
            )?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Execute Type-2 2D NUFFT directly on VRAM-resident buffers (zero PCIe DMA),
    /// auto-caching the multi-kernel DAG in a `HipGraphExec` when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffer capacities are insufficient or execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn type2_device(
        &self,
        dev_modes: &HipBuffer,
        dev_x1: &HipBuffer,
        dev_x2: &HipBuffer,
        n_pts: usize,
        dev_out: &mut HipBuffer,
        scratch: &mut HipBuffer,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if n_pts == 0 {
            return Ok(Some(0.0));
        }
        let prec = self.gpu_precision();
        let (_, need_scr) = self.checked_device_scratch_layout()?;
        let need_x = n_pts * size_of::<f64>();
        let need_out = n_pts * prec.complex_bytes();
        let need_m = self.num_modes() * prec.complex_bytes();
        if dev_modes.logical_bytes() < need_m
            || dev_x1.logical_bytes() < need_x
            || dev_x2.logical_bytes() < need_x
            || dev_out.logical_bytes() < need_out
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: "HipNufftPlan2D::type2_device buffer capacity too small".into(),
            }
            .into());
        }
        let key = GraphCacheKey::from_6(
            2,
            n_pts,
            [
                dev_x1.device_addr(),
                dev_x2.device_addr(),
                dev_modes.device_addr(),
                dev_out.device_addr(),
                scratch.device_addr(),
                0,
            ],
            0,
        );
        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_type2_target(
                        &mut target,
                        dev_modes,
                        0,
                        dev_x1,
                        0,
                        dev_x2,
                        0,
                        n_pts,
                        dev_out,
                        0,
                        scratch,
                        0,
                    )
                })?
        } {
            return Ok(ms);
        }
        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_type2_target(
                &mut target,
                dev_modes,
                0,
                dev_x1,
                0,
                dev_x2,
                0,
                n_pts,
                dev_out,
                0,
                scratch,
                0,
            )?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Capture Type-1 2D NUFFT over persistent VRAM buffers into a [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] on insufficient buffer capacities or capture failure.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_type1_graph(
        &self,
        dev_x1: &HipBuffer,
        dev_x2: &HipBuffer,
        dev_c: &HipBuffer,
        n_pts: usize,
        dev_modes_out: &HipBuffer,
        scratch: &HipBuffer,
    ) -> Result<HipCapturedPlan, HipFftError> {
        let prec = self.gpu_precision();
        let (_, need_scr) = self.checked_device_scratch_layout()?;
        if dev_x1.logical_bytes() < n_pts * size_of::<f64>()
            || dev_x2.logical_bytes() < n_pts * size_of::<f64>()
            || dev_c.logical_bytes() < n_pts * prec.complex_bytes()
            || dev_modes_out.logical_bytes() < self.num_modes() * prec.complex_bytes()
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: "HipNufftPlan2D::capture_type1_graph buffer capacity too small".into(),
            }
            .into());
        }
        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_type1_target(
                    target,
                    dev_x1,
                    0,
                    dev_x2,
                    0,
                    dev_c,
                    0,
                    n_pts,
                    dev_modes_out,
                    0,
                    scratch,
                    0,
                )
            }
        })
    }

    /// Capture Type-2 2D NUFFT over persistent VRAM buffers into a [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] on insufficient buffer capacities or capture failure.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_type2_graph(
        &self,
        dev_modes: &HipBuffer,
        dev_x1: &HipBuffer,
        dev_x2: &HipBuffer,
        n_pts: usize,
        dev_out: &HipBuffer,
        scratch: &HipBuffer,
    ) -> Result<HipCapturedPlan, HipFftError> {
        let prec = self.gpu_precision();
        let (_, need_scr) = self.checked_device_scratch_layout()?;
        if dev_modes.logical_bytes() < self.num_modes() * prec.complex_bytes()
            || dev_x1.logical_bytes() < n_pts * size_of::<f64>()
            || dev_x2.logical_bytes() < n_pts * size_of::<f64>()
            || dev_out.logical_bytes() < n_pts * prec.complex_bytes()
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: "HipNufftPlan2D::capture_type2_graph buffer capacity too small".into(),
            }
            .into());
        }
        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_type2_target(
                    target, dev_modes, 0, dev_x1, 0, dev_x2, 0, n_pts, dev_out, 0, scratch, 0,
                )
            }
        })
    }

    /// Type-1 2D NUFFT (`non-uniform -> uniform`) executed end-to-end on GPU (GPU ES spreading ->
    /// GPU 2D FFT -> GPU deconvolution).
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

        let prec = self.gpu_precision();
        let c_bytes = c
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = n_modes
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let x_bytes = x1
            .len()
            .checked_mul(size_of::<f64>())
            .ok_or(FftError::SizeOverflow)?;
        let x_span = checked_align_up(x_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let x1_off = checked_align_up(c_bytes.max(out_bytes), SUB_BUFFER_ALIGN)
            .ok_or(FftError::SizeOverflow)?;
        let x2_off = x1_off.checked_add(x_span).ok_or(FftError::SizeOverflow)?;
        let dev_p_bytes = x2_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?;
        let (_, scr_bytes) = self.checked_device_scratch_layout()?;

        let (flight, pin_in, pin_out, dev_p, _dev_s, scratch) =
            ws.acquire_io(dev_p_bytes, out_bytes, dev_p_bytes, out_bytes, scr_bytes)?;
        let scratch = scratch.expect("NUFFT 2D scratch");
        S::pack_complex_pinned(prec, c, pin_in);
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

        flight.record_start()?;
        // SAFETY: `dev_p[0..out_bytes]` is written after spreading completes reading `dev_p`.
        unsafe {
            flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_type1_target(
                &mut target,
                dev_p,
                x1_off,
                dev_p,
                x2_off,
                dev_p,
                0,
                x1.len(),
                dev_p,
                0,
                scratch,
                0,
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

    /// Type-2 2D NUFFT (`uniform -> non-uniform`).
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
        let (_, scr_bytes) = self.checked_device_scratch_layout()?;

        let (flight, pin_in, pin_out, dev_p, _dev_s, scratch) =
            ws.acquire_io(dev_p_bytes, out_bytes, dev_p_bytes, out_bytes, scr_bytes)?;
        let scratch = scratch.expect("NUFFT 2D scratch");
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

        flight.record_start()?;
        // SAFETY: `dev_p[0..out_bytes]`, `dev_p[x1_off..]`, and `dev_p[x2_off..]` are disjoint.
        unsafe {
            flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_type2_target(
                &mut target,
                dev_p,
                0,
                dev_p,
                x1_off,
                dev_p,
                x2_off,
                x1.len(),
                dev_p,
                0,
                scratch,
                0,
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
/// over row-major `(m1, m2, m3)` Fourier volumes (`m3` contiguous) end-to-end on GPU.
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
    graph_cache: PlanGraphCache,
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
        let g1 = next_fast_len(
            m1.checked_mul(2)
                .ok_or(FftError::SizeOverflow)?
                .max(width * 2),
        );
        let g2 = next_fast_len(
            m2.checked_mul(2)
                .ok_or(FftError::SizeOverflow)?
                .max(width * 2),
        );
        let g3 = next_fast_len(
            m3.checked_mul(2)
                .ok_or(FftError::SizeOverflow)?
                .max(width * 2),
        );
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
            graph_cache: PlanGraphCache::new(),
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

    fn checked_device_scratch_layout(&self) -> Result<(usize, usize), HipFftError> {
        let prec = self.gpu_precision();
        let n_grid = self.g1 * self.g2 * self.g3;
        let grid_bytes = n_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let grid_span =
            checked_align_up(grid_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let fft_scr = self.fft3d.checked_scratch_bytes(1)?;
        let total = grid_span
            .checked_add(fft_scr)
            .ok_or(FftError::SizeOverflow)?;
        Ok((grid_span, total))
    }

    /// Required VRAM scratch buffer size in bytes for [`Self::type1_device`], [`Self::type2_device`],
    /// and graph capture.
    #[must_use]
    pub fn device_scratch_bytes(&self) -> usize {
        self.checked_device_scratch_layout()
            .map_or(usize::MAX, |(_, total)| total)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_type1_target(
        &self,
        target: &mut DispatchTarget<'_>,
        dev_x1: &HipBuffer,
        x1_off: usize,
        dev_x2: &HipBuffer,
        x2_off: usize,
        dev_x3: &HipBuffer,
        x3_off: usize,
        dev_c: &HipBuffer,
        c_off: usize,
        n_pts: usize,
        dev_modes_out: &HipBuffer,
        modes_off: usize,
        scratch: &HipBuffer,
        scratch_off: usize,
    ) -> Result<(), HipFftError> {
        let prec = self.gpu_precision();
        let kernels = PrecisionKernels::for_precision(prec)?;
        let n_grid = self.g1 * self.g2 * self.g3;
        let grid_bytes = n_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let (grid_span, _) = self.checked_device_scratch_layout()?;
        let fft_scr_off = scratch_off
            .checked_add(grid_span)
            .ok_or(FftError::SizeOverflow)?;

        let spread_params = NufftInterp3dParams {
            n_pts: to_u32(n_pts)?,
            g1: to_u32(self.g1)?,
            g2: to_u32(self.g2)?,
            g3: to_u32(self.g3)?,
            width: to_u32(self.width)?,
            _pad: 0,
            beta: self.beta,
        };
        let ds_conv_params = NufftDeconvParams {
            n_modes: to_u32(self.num_modes())?,
            n_grid: to_u32(n_grid)?,
            sign_pos: u32::from(self.sign > 0),
            _pad: 0,
        };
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

        // SAFETY: Caller guarantees validated scratch and I/O buffers alive across execution.
        unsafe {
            encode_zero_bytes(target, kernels, scratch, scratch_off, grid_bytes)?;
            target.launch_1d(
                &kernels.nufft_spread_3d,
                &[
                    (dev_x1, x1_off),
                    (dev_x2, x2_off),
                    (dev_x3, x3_off),
                    (dev_c, c_off),
                    (scratch, scratch_off),
                ],
                &spread_params,
                n_pts,
            )?;
            if prec == GpuPrecision::DoubleSingle {
                target.launch_1d(
                    &kernels.nufft_double2_to_ds,
                    &[(scratch, scratch_off)],
                    &ds_conv_params,
                    n_grid,
                )?;
            }
            self.fft3d.encode_passes_target(
                target,
                scratch,
                scratch_off,
                scratch,
                fft_scr_off,
                1,
                self.sign > 0,
                1.0,
            )?;
            target.launch_1d(
                &kernels.nufft_deconvolve_3d,
                &[
                    (scratch, scratch_off),
                    (&self.dev_inv_phi1, 0),
                    (&self.dev_inv_phi2, 0),
                    (&self.dev_inv_phi3, 0),
                    (dev_modes_out, modes_off),
                ],
                &deconv_params,
                self.num_modes(),
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_type2_target(
        &self,
        target: &mut DispatchTarget<'_>,
        dev_modes: &HipBuffer,
        modes_off: usize,
        dev_x1: &HipBuffer,
        x1_off: usize,
        dev_x2: &HipBuffer,
        x2_off: usize,
        dev_x3: &HipBuffer,
        x3_off: usize,
        n_pts: usize,
        dev_out: &HipBuffer,
        out_off: usize,
        scratch: &HipBuffer,
        scratch_off: usize,
    ) -> Result<(), HipFftError> {
        let prec = self.gpu_precision();
        let kernels = PrecisionKernels::for_precision(prec)?;
        let n_grid = self.g1 * self.g2 * self.g3;
        let grid_bytes = n_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let (grid_span, _) = self.checked_device_scratch_layout()?;
        let fft_scr_off = scratch_off
            .checked_add(grid_span)
            .ok_or(FftError::SizeOverflow)?;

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
            n_pts: to_u32(n_pts)?,
            g1: to_u32(self.g1)?,
            g2: to_u32(self.g2)?,
            g3: to_u32(self.g3)?,
            width: to_u32(self.width)?,
            _pad: 0,
            beta: self.beta,
        };

        // SAFETY: Caller guarantees validated scratch and I/O buffers alive across execution.
        unsafe {
            encode_zero_bytes(target, kernels, scratch, scratch_off, grid_bytes)?;
            target.launch_1d(
                &kernels.nufft_pad_deconvolve_3d,
                &[
                    (dev_modes, modes_off),
                    (&self.dev_inv_phi1, 0),
                    (&self.dev_inv_phi2, 0),
                    (&self.dev_inv_phi3, 0),
                    (scratch, scratch_off),
                ],
                &deconv_params,
                self.num_modes(),
            )?;
            self.fft3d.encode_passes_target(
                target,
                scratch,
                scratch_off,
                scratch,
                fft_scr_off,
                1,
                self.sign > 0,
                1.0,
            )?;
            target.launch_1d(
                &kernels.nufft_interp_3d,
                &[
                    (scratch, scratch_off),
                    (dev_x1, x1_off),
                    (dev_x2, x2_off),
                    (dev_x3, x3_off),
                    (dev_out, out_off),
                ],
                &interp_params,
                n_pts,
            )?;
        }
        Ok(())
    }

    /// Execute Type-1 3D NUFFT directly on VRAM-resident buffers (zero PCIe DMA),
    /// auto-caching the multi-kernel DAG in a `HipGraphExec` when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffer capacities are insufficient or execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn type1_device(
        &self,
        dev_x1: &HipBuffer,
        dev_x2: &HipBuffer,
        dev_x3: &HipBuffer,
        dev_c: &HipBuffer,
        n_pts: usize,
        dev_modes_out: &mut HipBuffer,
        scratch: &mut HipBuffer,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        let prec = self.gpu_precision();
        let (_, need_scr) = self.checked_device_scratch_layout()?;
        let need_x = n_pts * size_of::<f64>();
        let need_c = n_pts * prec.complex_bytes();
        let need_m = self.num_modes() * prec.complex_bytes();
        if dev_x1.logical_bytes() < need_x
            || dev_x2.logical_bytes() < need_x
            || dev_x3.logical_bytes() < need_x
            || dev_c.logical_bytes() < need_c
            || dev_modes_out.logical_bytes() < need_m
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: "HipNufftPlan3D::type1_device buffer capacity too small".into(),
            }
            .into());
        }
        if n_pts == 0 {
            let kernels = PrecisionKernels::for_precision(prec)?;
            flight.record_start()?;
            let mut target = DispatchTarget::Flight(flight);
            // SAFETY: Validated buffer bounds.
            unsafe { encode_zero_bytes(&mut target, kernels, dev_modes_out, 0, need_m)? };
            flight.record_end()?;
            flight.synchronize()?;
            return Ok(flight.elapsed_ms().ok());
        }
        let key = GraphCacheKey::from_6(
            1,
            n_pts,
            [
                dev_x1.device_addr(),
                dev_x2.device_addr(),
                dev_x3.device_addr(),
                dev_c.device_addr(),
                dev_modes_out.device_addr(),
                scratch.device_addr(),
            ],
            0,
        );
        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_type1_target(
                        &mut target,
                        dev_x1,
                        0,
                        dev_x2,
                        0,
                        dev_x3,
                        0,
                        dev_c,
                        0,
                        n_pts,
                        dev_modes_out,
                        0,
                        scratch,
                        0,
                    )
                })?
        } {
            return Ok(ms);
        }
        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_type1_target(
                &mut target,
                dev_x1,
                0,
                dev_x2,
                0,
                dev_x3,
                0,
                dev_c,
                0,
                n_pts,
                dev_modes_out,
                0,
                scratch,
                0,
            )?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Execute Type-2 3D NUFFT directly on VRAM-resident buffers (zero PCIe DMA),
    /// auto-caching the multi-kernel DAG in a `HipGraphExec` when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffer capacities are insufficient or execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn type2_device(
        &self,
        dev_modes: &HipBuffer,
        dev_x1: &HipBuffer,
        dev_x2: &HipBuffer,
        dev_x3: &HipBuffer,
        n_pts: usize,
        dev_out: &mut HipBuffer,
        scratch: &mut HipBuffer,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if n_pts == 0 {
            return Ok(Some(0.0));
        }
        let prec = self.gpu_precision();
        let (_, need_scr) = self.checked_device_scratch_layout()?;
        let need_x = n_pts * size_of::<f64>();
        let need_out = n_pts * prec.complex_bytes();
        let need_m = self.num_modes() * prec.complex_bytes();
        if dev_modes.logical_bytes() < need_m
            || dev_x1.logical_bytes() < need_x
            || dev_x2.logical_bytes() < need_x
            || dev_x3.logical_bytes() < need_x
            || dev_out.logical_bytes() < need_out
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: "HipNufftPlan3D::type2_device buffer capacity too small".into(),
            }
            .into());
        }
        let key = GraphCacheKey::from_6(
            2,
            n_pts,
            [
                dev_x1.device_addr(),
                dev_x2.device_addr(),
                dev_x3.device_addr(),
                dev_modes.device_addr(),
                dev_out.device_addr(),
                scratch.device_addr(),
            ],
            0,
        );
        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_type2_target(
                        &mut target,
                        dev_modes,
                        0,
                        dev_x1,
                        0,
                        dev_x2,
                        0,
                        dev_x3,
                        0,
                        n_pts,
                        dev_out,
                        0,
                        scratch,
                        0,
                    )
                })?
        } {
            return Ok(ms);
        }
        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_type2_target(
                &mut target,
                dev_modes,
                0,
                dev_x1,
                0,
                dev_x2,
                0,
                dev_x3,
                0,
                n_pts,
                dev_out,
                0,
                scratch,
                0,
            )?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Capture Type-1 3D NUFFT over persistent VRAM buffers into a [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] on insufficient buffer capacities or capture failure.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_type1_graph(
        &self,
        dev_x1: &HipBuffer,
        dev_x2: &HipBuffer,
        dev_x3: &HipBuffer,
        dev_c: &HipBuffer,
        n_pts: usize,
        dev_modes_out: &HipBuffer,
        scratch: &HipBuffer,
    ) -> Result<HipCapturedPlan, HipFftError> {
        let prec = self.gpu_precision();
        let (_, need_scr) = self.checked_device_scratch_layout()?;
        if dev_x1.logical_bytes() < n_pts * size_of::<f64>()
            || dev_x2.logical_bytes() < n_pts * size_of::<f64>()
            || dev_x3.logical_bytes() < n_pts * size_of::<f64>()
            || dev_c.logical_bytes() < n_pts * prec.complex_bytes()
            || dev_modes_out.logical_bytes() < self.num_modes() * prec.complex_bytes()
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: "HipNufftPlan3D::capture_type1_graph buffer capacity too small".into(),
            }
            .into());
        }
        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_type1_target(
                    target,
                    dev_x1,
                    0,
                    dev_x2,
                    0,
                    dev_x3,
                    0,
                    dev_c,
                    0,
                    n_pts,
                    dev_modes_out,
                    0,
                    scratch,
                    0,
                )
            }
        })
    }

    /// Capture Type-2 3D NUFFT over persistent VRAM buffers into a [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] on insufficient buffer capacities or capture failure.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_type2_graph(
        &self,
        dev_modes: &HipBuffer,
        dev_x1: &HipBuffer,
        dev_x2: &HipBuffer,
        dev_x3: &HipBuffer,
        n_pts: usize,
        dev_out: &HipBuffer,
        scratch: &HipBuffer,
    ) -> Result<HipCapturedPlan, HipFftError> {
        let prec = self.gpu_precision();
        let (_, need_scr) = self.checked_device_scratch_layout()?;
        if dev_modes.logical_bytes() < self.num_modes() * prec.complex_bytes()
            || dev_x1.logical_bytes() < n_pts * size_of::<f64>()
            || dev_x2.logical_bytes() < n_pts * size_of::<f64>()
            || dev_x3.logical_bytes() < n_pts * size_of::<f64>()
            || dev_out.logical_bytes() < n_pts * prec.complex_bytes()
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: "HipNufftPlan3D::capture_type2_graph buffer capacity too small".into(),
            }
            .into());
        }
        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_type2_target(
                    target, dev_modes, 0, dev_x1, 0, dev_x2, 0, dev_x3, 0, n_pts, dev_out, 0,
                    scratch, 0,
                )
            }
        })
    }

    /// Type-1 3D NUFFT (`non-uniform -> uniform`) executed end-to-end on GPU (GPU ES spreading ->
    /// GPU 3D FFT -> GPU deconvolution).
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

        let prec = self.gpu_precision();
        let c_bytes = c
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = n_modes
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let x_bytes = x1
            .len()
            .checked_mul(size_of::<f64>())
            .ok_or(FftError::SizeOverflow)?;
        let x_span = checked_align_up(x_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let x1_off = checked_align_up(c_bytes.max(out_bytes), SUB_BUFFER_ALIGN)
            .ok_or(FftError::SizeOverflow)?;
        let x2_off = x1_off.checked_add(x_span).ok_or(FftError::SizeOverflow)?;
        let x3_off = x2_off.checked_add(x_span).ok_or(FftError::SizeOverflow)?;
        let dev_p_bytes = x3_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?;
        let (_, scr_bytes) = self.checked_device_scratch_layout()?;

        let (flight, pin_in, pin_out, dev_p, _dev_s, scratch) =
            ws.acquire_io(dev_p_bytes, out_bytes, dev_p_bytes, out_bytes, scr_bytes)?;
        let scratch = scratch.expect("NUFFT 3D scratch");
        S::pack_complex_pinned(prec, c, pin_in);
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

        flight.record_start()?;
        // SAFETY: `dev_p[0..out_bytes]` is written after spreading finishes reading `dev_p`.
        unsafe {
            flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_type1_target(
                &mut target,
                dev_p,
                x1_off,
                dev_p,
                x2_off,
                dev_p,
                x3_off,
                dev_p,
                0,
                x1.len(),
                dev_p,
                0,
                scratch,
                0,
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

    /// Type-2 3D NUFFT (`uniform -> non-uniform`).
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
        let (_, scr_bytes) = self.checked_device_scratch_layout()?;

        let (flight, pin_in, pin_out, dev_p, _dev_s, scratch) =
            ws.acquire_io(dev_p_bytes, out_bytes, dev_p_bytes, out_bytes, scr_bytes)?;
        let scratch = scratch.expect("NUFFT 3D scratch");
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

        flight.record_start()?;
        // SAFETY: `dev_p[0..out_bytes]` and `dev_p[x1_off/x2_off/x3_off..]` are disjoint.
        unsafe {
            flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_type2_target(
                &mut target,
                dev_p,
                0,
                dev_p,
                x1_off,
                dev_p,
                x2_off,
                dev_p,
                x3_off,
                x1.len(),
                dev_p,
                0,
                scratch,
                0,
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
