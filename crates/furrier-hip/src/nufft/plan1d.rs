//! 1D AMD HIP GPU Non-Uniform Fast Fourier Transform plan ([`HipNufftPlan1D`]).

use std::fmt;

use broomstick_complex::Complex;
use cauldrun_hip::{HipBuffer, HipContext, HipError, HipFlight};
use furrier_core::{FftError, next_fast_len};
use furrier_spectral::SpectralError;

use crate::HipFftError;
use crate::graph::{DispatchTarget, GraphCacheKey, HipCapturedPlan, PlanGraphCache};
use crate::kernels::{GpuPrecision, NufftDeconvParams, NufftInterp1dParams, encode_zero_bytes};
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
}
