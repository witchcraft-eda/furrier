//! 1D AMD HIP GPU Non-Uniform Fast Fourier Transform plan ([`HipNufftPlan1D`]).

use std::fmt;

use broomstick_complex::Complex;
use cauldrun_hip::{HipBuffer, HipContext, HipError, HipFlight};
use furrier_core::{FftError, next_fast_len};
use furrier_spectral::SpectralError;

use crate::HipFftError;
use crate::graph::{
    DispatchTarget, GraphCacheKey, HipCapturedPlan, HipFftGraph, HipGraphBuffer, HipGraphScratch,
    PlanGraphCache,
};
use crate::kernels::{
    GpuPrecision, NufftBatched1dParams, NufftDeconvBatchedParams, NufftDeconvParams,
    NufftInterp1dParams, encode_zero_bytes,
};
use crate::plan1d::{HipFftPlan, SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

use super::{NufftBuf, build_inv_phi_table, es_kernel_params};

#[derive(Clone, Copy)]
struct Nufft1dScratch<'a> {
    grid: NufftBuf<'a>,
    fft_scratch: Option<&'a HipBuffer>,
    fft_scr_off: usize,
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

    pub(super) fn checked_device_scratch_layout(
        &self,
    ) -> Result<(usize, usize, usize), HipFftError> {
        self.checked_batched_scratch_layout(1)
    }

    fn checked_batched_scratch_layout(
        &self,
        batch: usize,
    ) -> Result<(usize, usize, usize), HipFftError> {
        if batch == 0 {
            return Ok((0, 0, 0));
        }

        let prec = self.fft.gpu_precision();
        let grid_bytes = batch
            .checked_mul(self.n_grid)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let grid_span =
            checked_align_up(grid_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let fft_scr = self.fft.checked_scratch_bytes(batch)?;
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

    /// Required VRAM scratch buffer size in bytes for batched multi-channel Type-1 / Type-2 1D
    /// NUFFT over `batch` channels sharing the same coordinates.
    #[must_use]
    pub fn device_batched_scratch_bytes(&self, batch: usize) -> usize {
        self.checked_batched_scratch_layout(batch)
            .map_or(usize::MAX, |(_, _, total)| total)
    }

    unsafe fn encode_type1_target(
        &self,
        target: &mut DispatchTarget<'_>,
        x: NufftBuf<'_>,
        c: NufftBuf<'_>,
        n_pts: usize,
        modes_out: NufftBuf<'_>,
        scratch: Nufft1dScratch<'_>,
    ) -> Result<(), HipFftError> {
        let NufftBuf {
            buf: dev_x,
            off: x_off,
        } = x;
        let NufftBuf {
            buf: dev_c,
            off: c_off,
        } = c;
        let NufftBuf {
            buf: dev_modes_out,
            off: modes_off,
        } = modes_out;
        let Nufft1dScratch {
            grid:
                NufftBuf {
                    buf: dev_grid,
                    off: grid_off,
                },
            fft_scratch,
            fft_scr_off,
        } = scratch;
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

    unsafe fn encode_type2_target(
        &self,
        target: &mut DispatchTarget<'_>,
        modes: NufftBuf<'_>,
        x: NufftBuf<'_>,
        n_pts: usize,
        out: NufftBuf<'_>,
        scratch: Nufft1dScratch<'_>,
    ) -> Result<(), HipFftError> {
        let NufftBuf {
            buf: dev_modes,
            off: modes_off,
        } = modes;
        let NufftBuf {
            buf: dev_x,
            off: x_off,
        } = x;
        let NufftBuf {
            buf: dev_out,
            off: out_off,
        } = out;
        let Nufft1dScratch {
            grid:
                NufftBuf {
                    buf: dev_grid,
                    off: grid_off,
                },
            fft_scratch,
            fft_scr_off,
        } = scratch;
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
                        NufftBuf::zero(dev_x),
                        NufftBuf::zero(dev_c),
                        n_pts,
                        NufftBuf::zero(dev_modes_out),
                        Nufft1dScratch {
                            grid: NufftBuf::zero(scratch),
                            fft_scratch: inner_scr,
                            fft_scr_off: grid_span,
                        },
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
                NufftBuf::zero(dev_x),
                NufftBuf::zero(dev_c),
                n_pts,
                NufftBuf::zero(dev_modes_out),
                Nufft1dScratch {
                    grid: NufftBuf::zero(scratch),
                    fft_scratch: inner_scr,
                    fft_scr_off: grid_span,
                },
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
                        NufftBuf::zero(dev_modes),
                        NufftBuf::zero(dev_x),
                        n_pts,
                        NufftBuf::zero(dev_out),
                        Nufft1dScratch {
                            grid: NufftBuf::zero(scratch),
                            fft_scratch: inner_scr,
                            fft_scr_off: grid_span,
                        },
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
                NufftBuf::zero(dev_x),
                n_pts,
                NufftBuf::zero(dev_out),
                Nufft1dScratch {
                    grid: NufftBuf::zero(scratch),
                    fft_scratch: inner_scr,
                    fft_scr_off: grid_span,
                },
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
                    NufftBuf::zero(dev_x),
                    NufftBuf::zero(dev_c),
                    n_pts,
                    NufftBuf::zero(dev_modes_out),
                    Nufft1dScratch {
                        grid: NufftBuf::zero(scratch),
                        fft_scratch: inner_scr,
                        fft_scr_off: grid_span,
                    },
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
                    target,
                    NufftBuf::zero(dev_modes),
                    NufftBuf::zero(dev_x),
                    n_pts,
                    NufftBuf::zero(dev_out),
                    Nufft1dScratch {
                        grid: NufftBuf::zero(scratch),
                        fft_scratch: inner_scr,
                        fft_scr_off: grid_span,
                    },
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
        let x_off = checked_align_up(c_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let dev_p_bytes = x_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?;
        let (grid_span, fft_scr, scr_bytes) = self.checked_device_scratch_layout()?;

        let (flight, pin_in, pin_out, dev_p, dev_s, scratch) =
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
        // SAFETY: `dev_p` (inputs) and `dev_s` (modes output) are strictly disjoint buffers.
        unsafe {
            flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_type1_target(
                &mut target,
                NufftBuf::at(dev_p, x_off),
                NufftBuf::zero(dev_p),
                x.len(),
                NufftBuf::zero(dev_s),
                Nufft1dScratch {
                    grid: NufftBuf::zero(scratch),
                    fft_scratch: inner_scr,
                    fft_scr_off: grid_span,
                },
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
        let x_off =
            checked_align_up(modes_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let dev_p_bytes = x_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?;
        let (grid_span, fft_scr, scr_bytes) = self.checked_device_scratch_layout()?;

        let (flight, pin_in, pin_out, dev_p, dev_s, scratch) =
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
        // SAFETY: `dev_p` (inputs) and `dev_s` (output) are strictly disjoint buffers.
        unsafe {
            flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_type2_target(
                &mut target,
                NufftBuf::zero(dev_p),
                NufftBuf::at(dev_p, x_off),
                x.len(),
                NufftBuf::zero(dev_s),
                Nufft1dScratch {
                    grid: NufftBuf::zero(scratch),
                    fft_scratch: inner_scr,
                    fft_scr_off: grid_span,
                },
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

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn encode_type2_target_with_offsets(
        &self,
        target: &mut DispatchTarget<'_>,
        modes: NufftBuf<'_>,
        x: NufftBuf<'_>,
        n_pts: usize,
        out: NufftBuf<'_>,
        grid: NufftBuf<'_>,
        fft_scratch: Option<&HipBuffer>,
        fft_scr_off: usize,
    ) -> Result<(), HipFftError> {
        // SAFETY: Caller guarantees validated buffers alive through synchronization.
        unsafe {
            self.encode_type2_target(
                target,
                modes,
                x,
                n_pts,
                out,
                Nufft1dScratch {
                    grid,
                    fft_scratch,
                    fft_scr_off,
                },
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_type1_batched_target(
        &self,
        target: &mut DispatchTarget<'_>,
        x: NufftBuf<'_>,
        c: NufftBuf<'_>,
        n_pts: usize,
        batch: usize,
        modes_out: NufftBuf<'_>,
        scratch: Nufft1dScratch<'_>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }

        if batch == 1 {
            // SAFETY: Single channel delegates to specialized 1-channel target encoder.
            return unsafe { self.encode_type1_target(target, x, c, n_pts, modes_out, scratch) };
        }

        let prec = self.fft.gpu_precision();
        let kernels = self.fft.kernels();
        let total_grid = batch
            .checked_mul(self.n_grid)
            .ok_or(FftError::SizeOverflow)?;
        let total_modes = batch
            .checked_mul(self.n_modes)
            .ok_or(FftError::SizeOverflow)?;
        let grid_bytes = total_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;

        let spread_params = NufftBatched1dParams {
            n_pts: to_u32(n_pts)?,
            n_grid: to_u32(self.n_grid)?,
            width: to_u32(self.width)?,
            batch: to_u32(batch)?,
            beta: self.beta,
        };
        let deconv_params = NufftDeconvBatchedParams {
            n_modes: to_u32(self.n_modes)?,
            n_grid: to_u32(self.n_grid)?,
            batch: to_u32(batch)?,
            sign_pos: u32::from(self.sign > 0),
        };

        // SAFETY: Caller guarantees validated non-overlapping buffers alive across execution.
        unsafe {
            encode_zero_bytes(
                target,
                kernels,
                scratch.grid.buf,
                scratch.grid.off,
                grid_bytes,
            )?;
            target.launch_1d(
                &kernels.nufft_spread_1d_batched,
                &[
                    (x.buf, x.off),
                    (c.buf, c.off),
                    (scratch.grid.buf, scratch.grid.off),
                ],
                &spread_params,
                n_pts,
            )?;

            if prec == GpuPrecision::DoubleSingle {
                target.launch_1d(
                    &kernels.nufft_double2_to_ds_batched,
                    &[(scratch.grid.buf, scratch.grid.off)],
                    &deconv_params,
                    total_grid,
                )?;
            }

            self.fft.encode_passes_target(
                target,
                scratch.grid.buf,
                scratch.grid.off,
                scratch.fft_scratch,
                scratch.fft_scr_off,
                batch,
                self.sign > 0,
                1.0,
            )?;

            target.launch_1d(
                &kernels.nufft_deconvolve_1d_batched,
                &[
                    (scratch.grid.buf, scratch.grid.off),
                    (&self.dev_inv_phi, 0),
                    (modes_out.buf, modes_out.off),
                ],
                &deconv_params,
                total_modes,
            )?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_type2_batched_target(
        &self,
        target: &mut DispatchTarget<'_>,
        modes: NufftBuf<'_>,
        x: NufftBuf<'_>,
        n_pts: usize,
        batch: usize,
        out: NufftBuf<'_>,
        scratch: Nufft1dScratch<'_>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }

        if batch == 1 {
            // SAFETY: Single channel delegates to specialized 1-channel target encoder.
            return unsafe { self.encode_type2_target(target, modes, x, n_pts, out, scratch) };
        }

        let prec = self.fft.gpu_precision();
        let kernels = self.fft.kernels();
        let total_grid = batch
            .checked_mul(self.n_grid)
            .ok_or(FftError::SizeOverflow)?;
        let total_modes = batch
            .checked_mul(self.n_modes)
            .ok_or(FftError::SizeOverflow)?;
        let grid_bytes = total_grid
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;

        let deconv_params = NufftDeconvBatchedParams {
            n_modes: to_u32(self.n_modes)?,
            n_grid: to_u32(self.n_grid)?,
            batch: to_u32(batch)?,
            sign_pos: u32::from(self.sign > 0),
        };
        let interp_params = NufftBatched1dParams {
            n_pts: to_u32(n_pts)?,
            n_grid: to_u32(self.n_grid)?,
            width: to_u32(self.width)?,
            batch: to_u32(batch)?,
            beta: self.beta,
        };

        // SAFETY: Caller guarantees validated non-overlapping buffers alive across execution.
        unsafe {
            encode_zero_bytes(
                target,
                kernels,
                scratch.grid.buf,
                scratch.grid.off,
                grid_bytes,
            )?;
            target.launch_1d(
                &kernels.nufft_pad_deconvolve_1d_batched,
                &[
                    (modes.buf, modes.off),
                    (&self.dev_inv_phi, 0),
                    (scratch.grid.buf, scratch.grid.off),
                ],
                &deconv_params,
                total_modes,
            )?;

            self.fft.encode_passes_target(
                target,
                scratch.grid.buf,
                scratch.grid.off,
                scratch.fft_scratch,
                scratch.fft_scr_off,
                batch,
                self.sign > 0,
                1.0,
            )?;

            target.launch_1d(
                &kernels.nufft_interp_1d_batched,
                &[
                    (scratch.grid.buf, scratch.grid.off),
                    (x.buf, x.off),
                    (out.buf, out.off),
                ],
                &interp_params,
                n_pts,
            )?;
        }

        Ok(())
    }

    /// Execute batched multi-channel Type-1 1D NUFFT (`batch` channels sharing coordinates
    /// `dev_x`, computing ES weights once per point across all channels) directly on VRAM buffers.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on overflow or [`HipFftError::Hip`] if buffer capacities are
    /// insufficient or execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn type1_batched_device(
        &self,
        dev_x: &HipBuffer,
        dev_c: &HipBuffer,
        n_pts: usize,
        batch: usize,
        dev_modes_out: &mut HipBuffer,
        scratch: &mut HipBuffer,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }

        if batch == 1 {
            return self.type1_device(dev_x, dev_c, n_pts, dev_modes_out, scratch, flight);
        }

        let prec = self.fft.gpu_precision();
        let (grid_span, fft_scr, need_scr) = self.checked_batched_scratch_layout(batch)?;
        let need_x = n_pts
            .checked_mul(size_of::<f64>())
            .ok_or(FftError::SizeOverflow)?;
        let need_c = batch
            .checked_mul(n_pts)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_m = batch
            .checked_mul(self.n_modes)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;

        if dev_x.logical_bytes() < need_x
            || dev_c.logical_bytes() < need_c
            || dev_modes_out.logical_bytes() < need_m
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: "HipNufftPlan1D::type1_batched_device buffer capacity too small".into(),
            }
            .into());
        }

        if n_pts == 0 {
            let kernels = self.fft.kernels();
            flight.record_start()?;
            let mut target = DispatchTarget::Flight(flight);
            // SAFETY: Validated buffer bounds above.
            unsafe {
                encode_zero_bytes(&mut target, kernels, dev_modes_out, 0, need_m)?;
            }
            flight.record_end()?;
            flight.synchronize()?;
            return Ok(flight.elapsed_ms().ok());
        }

        let inner_scr = (fft_scr > 0).then_some(&*scratch);
        let key = GraphCacheKey::from_6(
            3,
            n_pts,
            [
                dev_x.device_addr(),
                dev_c.device_addr(),
                dev_modes_out.device_addr(),
                scratch.device_addr(),
                0,
                0,
            ],
            batch as u64,
        );

        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_type1_batched_target(
                        &mut target,
                        NufftBuf::zero(dev_x),
                        NufftBuf::zero(dev_c),
                        n_pts,
                        batch,
                        NufftBuf::zero(dev_modes_out),
                        Nufft1dScratch {
                            grid: NufftBuf::zero(scratch),
                            fft_scratch: inner_scr,
                            fft_scr_off: grid_span,
                        },
                    )
                })?
        } {
            return Ok(ms);
        }

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);

        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_type1_batched_target(
                &mut target,
                NufftBuf::zero(dev_x),
                NufftBuf::zero(dev_c),
                n_pts,
                batch,
                NufftBuf::zero(dev_modes_out),
                Nufft1dScratch {
                    grid: NufftBuf::zero(scratch),
                    fft_scratch: inner_scr,
                    fft_scr_off: grid_span,
                },
            )?;
        }

        flight.record_end()?;
        flight.synchronize()?;

        Ok(flight.elapsed_ms().ok())
    }

    /// Execute batched multi-channel Type-2 1D NUFFT (`batch` channels sharing coordinates
    /// `dev_x`, computing ES weights once per point across all channels) directly on VRAM buffers.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on overflow or [`HipFftError::Hip`] if buffer capacities are
    /// insufficient or execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn type2_batched_device(
        &self,
        dev_modes: &HipBuffer,
        dev_x: &HipBuffer,
        n_pts: usize,
        batch: usize,
        dev_out: &mut HipBuffer,
        scratch: &mut HipBuffer,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 || n_pts == 0 {
            return Ok(Some(0.0));
        }

        if batch == 1 {
            return self.type2_device(dev_modes, dev_x, n_pts, dev_out, scratch, flight);
        }

        let prec = self.fft.gpu_precision();
        let (grid_span, fft_scr, need_scr) = self.checked_batched_scratch_layout(batch)?;
        let need_x = n_pts
            .checked_mul(size_of::<f64>())
            .ok_or(FftError::SizeOverflow)?;
        let need_out = batch
            .checked_mul(n_pts)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_m = batch
            .checked_mul(self.n_modes)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;

        if dev_modes.logical_bytes() < need_m
            || dev_x.logical_bytes() < need_x
            || dev_out.logical_bytes() < need_out
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: "HipNufftPlan1D::type2_batched_device buffer capacity too small".into(),
            }
            .into());
        }

        let inner_scr = (fft_scr > 0).then_some(&*scratch);
        let key = GraphCacheKey::from_6(
            4,
            n_pts,
            [
                dev_modes.device_addr(),
                dev_x.device_addr(),
                dev_out.device_addr(),
                scratch.device_addr(),
                0,
                0,
            ],
            batch as u64,
        );

        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_type2_batched_target(
                        &mut target,
                        NufftBuf::zero(dev_modes),
                        NufftBuf::zero(dev_x),
                        n_pts,
                        batch,
                        NufftBuf::zero(dev_out),
                        Nufft1dScratch {
                            grid: NufftBuf::zero(scratch),
                            fft_scratch: inner_scr,
                            fft_scr_off: grid_span,
                        },
                    )
                })?
        } {
            return Ok(ms);
        }

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);

        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_type2_batched_target(
                &mut target,
                NufftBuf::zero(dev_modes),
                NufftBuf::zero(dev_x),
                n_pts,
                batch,
                NufftBuf::zero(dev_out),
                Nufft1dScratch {
                    grid: NufftBuf::zero(scratch),
                    fft_scratch: inner_scr,
                    fft_scr_off: grid_span,
                },
            )?;
        }

        flight.record_end()?;
        flight.synchronize()?;

        Ok(flight.elapsed_ms().ok())
    }

    /// Batched multi-channel Type-1 1D NUFFT on host slices (`c.len() == batch * x.len()`,
    /// `out.len() == batch * num_modes()`) reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on mismatched lengths, [`HipFftError::Fft`] on overflow,
    /// or [`HipFftError::Hip`].
    pub fn type1_batched_with(
        &self,
        x: &[f64],
        c: &[Complex<S>],
        batch: usize,
        out: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        let need_c = batch.checked_mul(x.len()).ok_or(FftError::SizeOverflow)?;
        let need_out = batch
            .checked_mul(self.n_modes)
            .ok_or(FftError::SizeOverflow)?;

        if c.len() != need_c {
            return Err(SpectralError::LengthMismatch {
                expected: need_c,
                actual: c.len(),
            }
            .into());
        }

        if out.len() != need_out {
            return Err(SpectralError::LengthMismatch {
                expected: need_out,
                actual: out.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        if x.is_empty() {
            out.fill(Complex::new(S::ZERO, S::ZERO));
            return Ok(());
        }

        if batch == 1 {
            return self.type1_with(x, c, out, ws);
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
        let out_bytes = out
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let x_off = checked_align_up(c_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let dev_p_bytes = x_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?;
        let (grid_span, fft_scr, scr_bytes) = self.checked_batched_scratch_layout(batch)?;

        let (flight, pin_in, pin_out, dev_p, dev_s, scratch) =
            ws.acquire_io(dev_p_bytes, out_bytes, dev_p_bytes, out_bytes, scr_bytes)?;
        let scratch = scratch.ok_or_else(|| HipError::InvalidArgument {
            message: "NUFFT 1D batched scratch missing".into(),
        })?;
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

        // SAFETY: Pooled buffers are disjoint and remain live through `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_type1_batched_target(
                &mut target,
                NufftBuf::at(dev_p, x_off),
                NufftBuf::zero(dev_p),
                x.len(),
                batch,
                NufftBuf::zero(dev_s),
                Nufft1dScratch {
                    grid: NufftBuf::zero(scratch),
                    fft_scratch: inner_scr,
                    fft_scr_off: grid_span,
                },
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

    /// Convenience allocating batched multi-channel Type-1 1D NUFFT.
    ///
    /// # Errors
    ///
    /// See [`Self::type1_batched_with`].
    pub fn type1_batched(
        &self,
        x: &[f64],
        c: &[Complex<S>],
        batch: usize,
    ) -> Result<Vec<Complex<S>>, HipFftError> {
        let total = batch
            .checked_mul(self.n_modes)
            .ok_or(FftError::SizeOverflow)?;
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); total];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.type1_batched_with(x, c, batch, &mut out, &mut ws)?;

        Ok(out)
    }

    /// Batched multi-channel Type-2 1D NUFFT on host slices (`modes.len() == batch * num_modes()`,
    /// `out.len() == batch * x.len()`) reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on mismatched lengths, [`HipFftError::Fft`] on overflow,
    /// or [`HipFftError::Hip`].
    pub fn type2_batched_with(
        &self,
        modes: &[Complex<S>],
        x: &[f64],
        batch: usize,
        out: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        let need_modes = batch
            .checked_mul(self.n_modes)
            .ok_or(FftError::SizeOverflow)?;
        let need_out = batch.checked_mul(x.len()).ok_or(FftError::SizeOverflow)?;

        if modes.len() != need_modes {
            return Err(SpectralError::LengthMismatch {
                expected: need_modes,
                actual: modes.len(),
            }
            .into());
        }

        if out.len() != need_out {
            return Err(SpectralError::LengthMismatch {
                expected: need_out,
                actual: out.len(),
            }
            .into());
        }

        if batch == 0 || x.is_empty() {
            return Ok(());
        }

        if batch == 1 {
            return self.type2_with(modes, x, out, ws);
        }

        let prec = self.fft.gpu_precision();
        let modes_bytes = modes
            .len()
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
        let x_off =
            checked_align_up(modes_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let dev_p_bytes = x_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?;
        let (grid_span, fft_scr, scr_bytes) = self.checked_batched_scratch_layout(batch)?;

        let (flight, pin_in, pin_out, dev_p, dev_s, scratch) =
            ws.acquire_io(dev_p_bytes, out_bytes, dev_p_bytes, out_bytes, scr_bytes)?;
        let scratch = scratch.ok_or_else(|| HipError::InvalidArgument {
            message: "NUFFT 1D batched scratch missing".into(),
        })?;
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

        // SAFETY: Pooled buffers are disjoint and remain live through `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_type2_batched_target(
                &mut target,
                NufftBuf::zero(dev_p),
                NufftBuf::at(dev_p, x_off),
                x.len(),
                batch,
                NufftBuf::zero(dev_s),
                Nufft1dScratch {
                    grid: NufftBuf::zero(scratch),
                    fft_scratch: inner_scr,
                    fft_scr_off: grid_span,
                },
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

    /// Convenience allocating batched multi-channel Type-2 1D NUFFT.
    ///
    /// # Errors
    ///
    /// See [`Self::type2_batched_with`].
    pub fn type2_batched(
        &self,
        modes: &[Complex<S>],
        x: &[f64],
        batch: usize,
    ) -> Result<Vec<Complex<S>>, HipFftError> {
        let total = batch.checked_mul(x.len()).ok_or(FftError::SizeOverflow)?;
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); total];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.type2_batched_with(modes, x, batch, &mut out, &mut ws)?;

        Ok(out)
    }

    /// Record a single-channel Type-1 1D NUFFT into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on overflow or [`HipFftError::Hip`] if buffer capacities are
    /// insufficient or operands belong to a different graph.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_type1_device<'b>(
        &'b self,
        x: impl Into<HipGraphBuffer<'b>>,
        c: impl Into<HipGraphBuffer<'b>>,
        modes_out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        n_pts: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        self.encode_type1_batched_device(x, c, modes_out, scratch, n_pts, 1, graph)
    }

    /// Record a batched multi-channel Type-1 1D NUFFT into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// See [`Self::encode_type1_device`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_type1_batched_device<'b>(
        &'b self,
        x: impl Into<HipGraphBuffer<'b>>,
        c: impl Into<HipGraphBuffer<'b>>,
        modes_out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        n_pts: usize,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }

        let x_buf = x.into();
        let c_buf = c.into();
        let out_buf = modes_out.into();
        graph.validate_buffer(x_buf)?;
        graph.validate_buffer(c_buf)?;
        graph.validate_buffer(out_buf)?;

        let prec = self.fft.gpu_precision();
        let need_x = n_pts
            .checked_mul(size_of::<f64>())
            .ok_or(FftError::SizeOverflow)?;
        let need_c = batch
            .checked_mul(n_pts)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_m = batch
            .checked_mul(self.n_modes)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;

        if x_buf.logical_bytes() < need_x
            || c_buf.logical_bytes() < need_c
            || out_buf.logical_bytes() < need_m
        {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipNufftPlan1D Type-1 IO".into(),
            }
            .into());
        }

        if n_pts == 0 {
            let kernels = self.fft.kernels();
            graph.push_step(&[out_buf], move |target, arena, offsets| {
                let (ob, oo) = out_buf.resolve(arena, offsets)?;
                // SAFETY: Validated output capacity above.
                unsafe { encode_zero_bytes(target, kernels, ob, oo, need_m)? };
                Ok(())
            });
            return Ok(());
        }

        let (grid_span, fft_scr, need_scr) = self.checked_batched_scratch_layout(batch)?;
        let scr_buf = graph
            .resolve_scratch(
                scratch.into(),
                need_scr,
                &[x_buf, c_buf, out_buf],
                "HipNufftPlan1D",
            )?
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipNufftPlan1D requires scratch buffer".into(),
            })?;

        let ops = [x_buf, c_buf, out_buf, scr_buf];
        graph.push_step(&ops, move |target, arena, offsets| {
            let (xb, xo) = x_buf.resolve(arena, offsets)?;
            let (cb, co) = c_buf.resolve(arena, offsets)?;
            let (ob, oo) = out_buf.resolve(arena, offsets)?;
            let (sb, so) = scr_buf.resolve(arena, offsets)?;
            let fft_off = so.checked_add(grid_span).ok_or(FftError::SizeOverflow)?;
            let inner_scr = (fft_scr > 0).then_some(sb);

            // SAFETY: Graph lifetime `'b` guarantees `self`, external buffers, and arena stay alive.
            unsafe {
                self.encode_type1_batched_target(
                    target,
                    NufftBuf::at(xb, xo),
                    NufftBuf::at(cb, co),
                    n_pts,
                    batch,
                    NufftBuf::at(ob, oo),
                    Nufft1dScratch {
                        grid: NufftBuf::at(sb, so),
                        fft_scratch: inner_scr,
                        fft_scr_off: fft_off,
                    },
                )
            }
        });

        Ok(())
    }

    /// Record a single-channel Type-2 1D NUFFT into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on overflow or [`HipFftError::Hip`] if buffer capacities are
    /// insufficient or operands belong to a different graph.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_type2_device<'b>(
        &'b self,
        modes: impl Into<HipGraphBuffer<'b>>,
        x: impl Into<HipGraphBuffer<'b>>,
        out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        n_pts: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        self.encode_type2_batched_device(modes, x, out, scratch, n_pts, 1, graph)
    }

    /// Record a batched multi-channel Type-2 1D NUFFT into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// See [`Self::encode_type2_device`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_type2_batched_device<'b>(
        &'b self,
        modes: impl Into<HipGraphBuffer<'b>>,
        x: impl Into<HipGraphBuffer<'b>>,
        out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        n_pts: usize,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if batch == 0 || n_pts == 0 {
            return Ok(());
        }

        let m_buf = modes.into();
        let x_buf = x.into();
        let out_buf = out.into();
        graph.validate_buffer(m_buf)?;
        graph.validate_buffer(x_buf)?;
        graph.validate_buffer(out_buf)?;

        let prec = self.fft.gpu_precision();
        let need_x = n_pts
            .checked_mul(size_of::<f64>())
            .ok_or(FftError::SizeOverflow)?;
        let need_m = batch
            .checked_mul(self.n_modes)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_out = batch
            .checked_mul(n_pts)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;

        if m_buf.logical_bytes() < need_m
            || x_buf.logical_bytes() < need_x
            || out_buf.logical_bytes() < need_out
        {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipNufftPlan1D Type-2 IO".into(),
            }
            .into());
        }

        let (grid_span, fft_scr, need_scr) = self.checked_batched_scratch_layout(batch)?;
        let scr_buf = graph
            .resolve_scratch(
                scratch.into(),
                need_scr,
                &[m_buf, x_buf, out_buf],
                "HipNufftPlan1D",
            )?
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipNufftPlan1D requires scratch buffer".into(),
            })?;

        let ops = [m_buf, x_buf, out_buf, scr_buf];
        graph.push_step(&ops, move |target, arena, offsets| {
            let (mb, mo) = m_buf.resolve(arena, offsets)?;
            let (xb, xo) = x_buf.resolve(arena, offsets)?;
            let (ob, oo) = out_buf.resolve(arena, offsets)?;
            let (sb, so) = scr_buf.resolve(arena, offsets)?;
            let fft_off = so.checked_add(grid_span).ok_or(FftError::SizeOverflow)?;
            let inner_scr = (fft_scr > 0).then_some(sb);

            // SAFETY: Graph lifetime `'b` guarantees `self`, external buffers, and arena stay alive.
            unsafe {
                self.encode_type2_batched_target(
                    target,
                    NufftBuf::at(mb, mo),
                    NufftBuf::at(xb, xo),
                    n_pts,
                    batch,
                    NufftBuf::at(ob, oo),
                    Nufft1dScratch {
                        grid: NufftBuf::at(sb, so),
                        fft_scratch: inner_scr,
                        fft_scr_off: fft_off,
                    },
                )
            }
        });

        Ok(())
    }
}
