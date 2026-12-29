//! 3D AMD HIP GPU Non-Uniform Fast Fourier Transform plan ([`HipNufftPlan3D`]).

use std::fmt;

use broomstick_complex::Complex;
use cauldrun_hip::{HipBuffer, HipContext, HipError, HipFlight};
use furrier_core::{FftError, next_fast_len};
use furrier_spectral::SpectralError;

use crate::HipFftError;
use crate::graph::{DispatchTarget, GraphCacheKey, HipCapturedPlan, PlanGraphCache};
use crate::kernels::{
    GpuPrecision, NufftDeconv3dParams, NufftDeconvParams, NufftInterp3dParams, PrecisionKernels,
    encode_zero_bytes,
};
use crate::plan1d::{SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use crate::plan3d::HipFftPlan3D;
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

use super::{NufftBuf, build_inv_phi_table, es_kernel_params};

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

    unsafe fn encode_type1_target(
        &self,
        target: &mut DispatchTarget<'_>,
        coords: [NufftBuf<'_>; 3],
        c: NufftBuf<'_>,
        n_pts: usize,
        modes_out: NufftBuf<'_>,
        scratch: NufftBuf<'_>,
    ) -> Result<(), HipFftError> {
        let [
            NufftBuf {
                buf: dev_x1,
                off: x1_off,
            },
            NufftBuf {
                buf: dev_x2,
                off: x2_off,
            },
            NufftBuf {
                buf: dev_x3,
                off: x3_off,
            },
        ] = coords;
        let NufftBuf {
            buf: dev_c,
            off: c_off,
        } = c;
        let NufftBuf {
            buf: dev_modes_out,
            off: modes_off,
        } = modes_out;
        let NufftBuf {
            buf: scratch,
            off: scratch_off,
        } = scratch;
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

    pub(super) unsafe fn encode_type2_target(
        &self,
        target: &mut DispatchTarget<'_>,
        modes: NufftBuf<'_>,
        coords: [NufftBuf<'_>; 3],
        n_pts: usize,
        out: NufftBuf<'_>,
        scratch: NufftBuf<'_>,
    ) -> Result<(), HipFftError> {
        let NufftBuf {
            buf: dev_modes,
            off: modes_off,
        } = modes;
        let [
            NufftBuf {
                buf: dev_x1,
                off: x1_off,
            },
            NufftBuf {
                buf: dev_x2,
                off: x2_off,
            },
            NufftBuf {
                buf: dev_x3,
                off: x3_off,
            },
        ] = coords;
        let NufftBuf {
            buf: dev_out,
            off: out_off,
        } = out;
        let NufftBuf {
            buf: scratch,
            off: scratch_off,
        } = scratch;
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
                        [
                            NufftBuf::zero(dev_x1),
                            NufftBuf::zero(dev_x2),
                            NufftBuf::zero(dev_x3),
                        ],
                        NufftBuf::zero(dev_c),
                        n_pts,
                        NufftBuf::zero(dev_modes_out),
                        NufftBuf::zero(scratch),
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
                [
                    NufftBuf::zero(dev_x1),
                    NufftBuf::zero(dev_x2),
                    NufftBuf::zero(dev_x3),
                ],
                NufftBuf::zero(dev_c),
                n_pts,
                NufftBuf::zero(dev_modes_out),
                NufftBuf::zero(scratch),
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
                        NufftBuf::zero(dev_modes),
                        [
                            NufftBuf::zero(dev_x1),
                            NufftBuf::zero(dev_x2),
                            NufftBuf::zero(dev_x3),
                        ],
                        n_pts,
                        NufftBuf::zero(dev_out),
                        NufftBuf::zero(scratch),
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
                NufftBuf::zero(dev_modes),
                [
                    NufftBuf::zero(dev_x1),
                    NufftBuf::zero(dev_x2),
                    NufftBuf::zero(dev_x3),
                ],
                n_pts,
                NufftBuf::zero(dev_out),
                NufftBuf::zero(scratch),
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
                    [
                        NufftBuf::zero(dev_x1),
                        NufftBuf::zero(dev_x2),
                        NufftBuf::zero(dev_x3),
                    ],
                    NufftBuf::zero(dev_c),
                    n_pts,
                    NufftBuf::zero(dev_modes_out),
                    NufftBuf::zero(scratch),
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
                    target,
                    NufftBuf::zero(dev_modes),
                    [
                        NufftBuf::zero(dev_x1),
                        NufftBuf::zero(dev_x2),
                        NufftBuf::zero(dev_x3),
                    ],
                    n_pts,
                    NufftBuf::zero(dev_out),
                    NufftBuf::zero(scratch),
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
        let x1_off = checked_align_up(c_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let x2_off = x1_off.checked_add(x_span).ok_or(FftError::SizeOverflow)?;
        let x3_off = x2_off.checked_add(x_span).ok_or(FftError::SizeOverflow)?;
        let dev_p_bytes = x3_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?;
        let (_, scr_bytes) = self.checked_device_scratch_layout()?;

        let (flight, pin_in, pin_out, dev_p, dev_s, scratch) =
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
        // SAFETY: `dev_p` (inputs) and `dev_s` (modes output) are disjoint buffers.
        unsafe {
            flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_type1_target(
                &mut target,
                [
                    NufftBuf::at(dev_p, x1_off),
                    NufftBuf::at(dev_p, x2_off),
                    NufftBuf::at(dev_p, x3_off),
                ],
                NufftBuf::zero(dev_p),
                x1.len(),
                NufftBuf::zero(dev_s),
                NufftBuf::zero(scratch),
            )?;
            flight.download_async(dev_s, pin_out, out_bytes)?;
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
        let x1_off =
            checked_align_up(modes_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let x2_off = x1_off.checked_add(x_span).ok_or(FftError::SizeOverflow)?;
        let x3_off = x2_off.checked_add(x_span).ok_or(FftError::SizeOverflow)?;
        let dev_p_bytes = x3_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?;
        let (_, scr_bytes) = self.checked_device_scratch_layout()?;

        let (flight, pin_in, pin_out, dev_p, dev_s, scratch) =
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
        // SAFETY: `dev_p` (inputs) and `dev_s` (output) are disjoint buffers.
        unsafe {
            flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_type2_target(
                &mut target,
                NufftBuf::zero(dev_p),
                [
                    NufftBuf::at(dev_p, x1_off),
                    NufftBuf::at(dev_p, x2_off),
                    NufftBuf::at(dev_p, x3_off),
                ],
                x1.len(),
                NufftBuf::zero(dev_s),
                NufftBuf::zero(scratch),
            )?;
            flight.download_async(dev_s, pin_out, out_bytes)?;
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
