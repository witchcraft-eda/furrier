//! AMD HIP GPU Chirp-Z Transform and unit-circle Zoom-FFT ([`HipCztPlan`]).
//!
//! Executes Bluestein pre-chirp multiplication -> [`HipFftPlan`] forward FFT -> spectral kernel
//! multiply -> [`HipFftPlan`] inverse FFT -> post-chirp multiplication inside a single
//! [`HipFlight`], [`HipCapturedPlan`] (`HipGraphExec`), or composable [`HipFftGraph`], matching
//! [`furrier_core::CztPlan`] to `< 1e-5` (`f32`) and `< 1e-11` (`f64` double-single / FP64).

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::{Complex, Complex64};
use broomstick_core::Float;
use cauldrun_hip::{HipBuffer, HipContext, HipError, HipFlight};
use furrier_core::{FftError, next_fast_len};

use crate::HipFftError;
use crate::graph::{
    DispatchTarget, GraphCacheKey, HipCapturedPlan, HipFftGraph, HipGraphBuffer, HipGraphScratch,
    PlanGraphCache,
};
use crate::kernels::BluesteinParams;
use crate::plan1d::{HipFftPlan, SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

#[inline]
fn polar_pi(ln_r: f64, angle_pi: f64) -> Complex64 {
    let reduced = angle_pi.rem_euclid(2.0);
    let (s, c) = reduced.sin_cos_pi();
    let mag = if ln_r == 0.0 { 1.0 } else { ln_r.exp() };

    Complex64::new(mag * c, mag * s)
}

#[inline]
fn is_finite_complex(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

fn check_scalar_range<S: HipScalar>(z: Complex64) -> Result<(f64, f64), HipFftError> {
    if !is_finite_complex(z) {
        return Err(FftError::InvalidParameter {
            message: "CZT spiral parameters overflow finite floating-point range".into(),
        }
        .into());
    }

    let check = Complex::new(S::from_f64(z.re), S::from_f64(z.im));
    if !check.re.is_finite() || !check.im.is_finite() {
        return Err(FftError::InvalidParameter {
            message: "CZT spiral parameters overflow target scalar precision".into(),
        }
        .into());
    }

    Ok((z.re, z.im))
}

/// AMD HIP GPU Chirp-Z Transform / Zoom-FFT plan (`HipCztPlan<S>`) supporting `f32` (`FP32`) and
/// `f64` (~48-bit `ds_float2` on RDNA or native `FP64` on CDNA).
///
/// Evaluates `X[k] = sum_{n=0}^{N-1} x[n] * a^{-n} * w^{n * k}` for `k = 0..M` across arbitrary
/// batch counts inside a single [`HipFlight`], [`HipCapturedPlan`], or composable [`HipFftGraph`].
pub struct HipCztPlan<S: HipScalar> {
    input_len: usize,
    output_len: usize,
    fft_len: usize,
    pre_chirp: HipBuffer,
    post_chirp: HipBuffer,
    kernel_fft_scaled: HipBuffer,
    inner: HipFftPlan<S>,
    graph_cache: PlanGraphCache,
    _scalar: PhantomData<S>,
}

impl<S: HipScalar> fmt::Debug for HipCztPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipCztPlan")
            .field("scalar", &S::LABEL)
            .field("input_len", &self.input_len)
            .field("output_len", &self.output_len)
            .field("fft_len", &self.fft_len)
            .finish()
    }
}

impl<S: HipScalar> HipCztPlan<S> {
    /// Construct a general GPU Chirp-Z Transform plan using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on invalid lengths or spiral parameters,
    /// [`HipFftError::ExceedsGpuLimit`] if internal FFT dimensions exceed `u32::MAX`, or
    /// [`HipFftError::Hip`] if no HIP GPU is available.
    pub fn new(
        input_len: usize,
        output_len: usize,
        w: Complex<S>,
        a: Complex<S>,
    ) -> Result<Self, HipFftError> {
        Self::with_precision(input_len, output_len, w, a, HipFftPrecision::Auto)
    }

    /// Construct a general GPU Chirp-Z Transform plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn with_precision(
        input_len: usize,
        output_len: usize,
        w: Complex<S>,
        a: Complex<S>,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, input_len, output_len, w, a, precision)
    }

    /// Construct a general GPU Chirp-Z Transform plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        input_len: usize,
        output_len: usize,
        w: Complex<S>,
        a: Complex<S>,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if input_len == 0 || output_len == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let w64 = Complex64::new(w.re.to_f64(), w.im.to_f64());
        let a64 = Complex64::new(a.re.to_f64(), a.im.to_f64());

        if !is_finite_complex(w64) || !is_finite_complex(a64) {
            return Err(FftError::InvalidParameter {
                message: "CZT parameters w and a must be finite".into(),
            }
            .into());
        }

        let r_w = w64.re.hypot(w64.im);
        let r_a = a64.re.hypot(a64.im);

        if r_w == 0.0 || r_a == 0.0 {
            return Err(FftError::InvalidParameter {
                message: "CZT parameters w and a must be non-zero".into(),
            }
            .into());
        }

        let ln_r_w = if (r_w - 1.0).abs() == 0.0 {
            0.0
        } else {
            r_w.ln()
        };
        let ln_r_a = if (r_a - 1.0).abs() == 0.0 {
            0.0
        } else {
            r_a.ln()
        };

        let theta_w_pi = w64.im.atan2(w64.re) / std::f64::consts::PI;
        let theta_a_pi = a64.im.atan2(a64.re) / std::f64::consts::PI;

        Self::from_polar_pi(
            ctx, input_len, output_len, ln_r_w, theta_w_pi, ln_r_a, theta_a_pi, precision,
        )
    }

    /// Construct a unit-circle GPU Zoom-FFT plan evaluating `output_len` uniformly spaced
    /// normalized frequencies spanning `[f_start_norm, f_end_norm]` (cycles per sample).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on invalid lengths or non-finite frequency bounds, or
    /// [`HipFftError::Hip`] if no HIP GPU is available.
    pub fn zoom_fft(
        input_len: usize,
        output_len: usize,
        f_start_norm: S,
        f_end_norm: S,
        endpoint: bool,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::zoom_fft_with_precision(
            ctx,
            input_len,
            output_len,
            f_start_norm,
            f_end_norm,
            endpoint,
            HipFftPrecision::Auto,
        )
    }

    /// Construct a unit-circle GPU Zoom-FFT plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// See [`Self::zoom_fft`].
    pub fn zoom_fft_with_precision(
        ctx: &'static HipContext,
        input_len: usize,
        output_len: usize,
        f_start_norm: S,
        f_end_norm: S,
        endpoint: bool,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if input_len == 0 || output_len == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let f0 = f_start_norm.to_f64();
        let f1 = f_end_norm.to_f64();

        if !f0.is_finite() || !f1.is_finite() {
            return Err(FftError::InvalidParameter {
                message: "zoom_fft frequency bounds must be finite".into(),
            }
            .into());
        }

        let step = if endpoint && output_len > 1 {
            (f1 - f0) / ((output_len - 1) as f64)
        } else {
            (f1 - f0) / (output_len as f64)
        };

        Self::from_polar_pi(
            ctx,
            input_len,
            output_len,
            0.0,
            -2.0 * step,
            0.0,
            2.0 * f0,
            precision,
        )
    }

    /// Construct a unit-circle GPU Zoom-FFT plan specified in Hz for sampling rate
    /// `sample_rate_hz`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] if `sample_rate_hz <= 0`, lengths are zero, or frequency
    /// bounds are non-finite, or [`HipFftError::Hip`] if no HIP GPU is available.
    pub fn zoom_fft_hz(
        input_len: usize,
        output_len: usize,
        f_start_hz: S,
        f_end_hz: S,
        sample_rate_hz: S,
        endpoint: bool,
    ) -> Result<Self, HipFftError> {
        let fs = sample_rate_hz.to_f64();
        if !fs.is_finite() || fs <= 0.0 {
            return Err(FftError::InvalidParameter {
                message: "sample_rate_hz must be positive and finite".into(),
            }
            .into());
        }

        let f0 = f_start_hz.to_f64();
        let f1 = f_end_hz.to_f64();

        if !f0.is_finite() || !f1.is_finite() {
            return Err(FftError::InvalidParameter {
                message: "zoom_fft_hz frequency bounds must be finite".into(),
            }
            .into());
        }

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let step = if endpoint && output_len > 1 {
            (f1 - f0) / (fs * ((output_len - 1) as f64))
        } else {
            (f1 - f0) / (fs * (output_len as f64))
        };

        Self::from_polar_pi(
            ctx,
            input_len,
            output_len,
            0.0,
            -2.0 * step,
            0.0,
            2.0 * (f0 / fs),
            HipFftPrecision::Auto,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_polar_pi(
        ctx: &'static HipContext,
        input_len: usize,
        output_len: usize,
        ln_r_w: f64,
        theta_w_pi: f64,
        ln_r_a: f64,
        theta_a_pi: f64,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if input_len == 0 || output_len == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let min_conv = input_len
            .checked_add(output_len)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;

        let fft_len = next_fast_len(min_conv);
        if fft_len < min_conv || fft_len == usize::MAX {
            return Err(FftError::SizeOverflow.into());
        }

        let _ = to_u32(input_len)?;
        let _ = to_u32(output_len)?;
        let _ = to_u32(fft_len)?;

        let inner = HipFftPlan::<S>::with_context_and_precision(ctx, fft_len, precision)?;
        let prec = inner.gpu_precision();

        let mut pre_host = Vec::with_capacity(input_len);
        for n in 0..input_len {
            let nf = n as f64;
            let half_n2 = 0.5 * nf * nf;
            let ln_mag = -nf * ln_r_a + half_n2 * ln_r_w;
            let ang_pi = -nf * theta_a_pi + half_n2 * theta_w_pi;
            pre_host.push(check_scalar_range::<S>(polar_pi(ln_mag, ang_pi))?);
        }

        let mut post_host = Vec::with_capacity(output_len);
        for k in 0..output_len {
            let kf = k as f64;
            let half_k2 = 0.5 * kf * kf;
            let ln_mag = half_k2 * ln_r_w;
            let ang_pi = half_k2 * theta_w_pi;
            post_host.push(check_scalar_range::<S>(polar_pi(ln_mag, ang_pi))?);
        }

        let mut kernel_f64 = vec![Complex64::new(0.0, 0.0); fft_len];

        for (k, slot) in kernel_f64.iter_mut().enumerate().take(output_len) {
            let kf = k as f64;
            let half_k2 = 0.5 * kf * kf;
            let z = polar_pi(-half_k2 * ln_r_w, -half_k2 * theta_w_pi);
            if !is_finite_complex(z) {
                return Err(FftError::InvalidParameter {
                    message: "CZT convolution kernel overflows finite floating-point range".into(),
                }
                .into());
            }
            *slot = z;
        }

        for n in 1..input_len {
            let nf = n as f64;
            let half_n2 = 0.5 * nf * nf;
            let z = polar_pi(-half_n2 * ln_r_w, -half_n2 * theta_w_pi);
            if !is_finite_complex(z) {
                return Err(FftError::InvalidParameter {
                    message: "CZT convolution kernel overflows finite floating-point range".into(),
                }
                .into());
            }
            kernel_f64[fft_len - n] = z;
        }

        let cpu_inner = furrier_core::FftPlan::<f64>::new(fft_len)?;
        cpu_inner.forward_in_place(&mut kernel_f64)?;

        let inv_l = 1.0 / (fft_len as f64);
        let mut kernel_host = Vec::with_capacity(fft_len);
        for slot in kernel_f64 {
            let scaled = Complex64::new(slot.re * inv_l, slot.im * inv_l);
            kernel_host.push(check_scalar_range::<S>(scaled)?);
        }

        let pre_chirp = S::upload_complex_table(ctx, prec, &pre_host)?;
        let post_chirp = S::upload_complex_table(ctx, prec, &post_host)?;
        let kernel_fft_scaled = S::upload_complex_table(ctx, prec, &kernel_host)?;

        Ok(Self {
            input_len,
            output_len,
            fft_len,
            pre_chirp,
            post_chirp,
            kernel_fft_scaled,
            inner,
            graph_cache: PlanGraphCache::new(),
            _scalar: PhantomData,
        })
    }

    /// Expected input length `N`.
    #[must_use]
    #[inline]
    pub const fn input_len(&self) -> usize {
        self.input_len
    }

    /// Output length `M`.
    #[must_use]
    #[inline]
    pub const fn output_len(&self) -> usize {
        self.output_len
    }

    /// Internal zero-padded 7-smooth Bluestein FFT length `L >= N + M - 1`.
    #[must_use]
    #[inline]
    pub const fn fft_len(&self) -> usize {
        self.fft_len
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.inner.context()
    }

    fn checked_scratch_layout(&self, batch: usize) -> Result<(usize, usize, usize), HipFftError> {
        if batch == 0 {
            return Ok((0, 0, 0));
        }

        let prec = self.inner.gpu_precision();
        let work_raw = batch
            .checked_mul(self.fft_len)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let work_span =
            checked_align_up(work_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_scr = self.inner.checked_scratch_bytes(batch)?;
        let total = work_span
            .checked_add(inner_scr)
            .ok_or(FftError::SizeOverflow)?;

        Ok((work_span, inner_scr, total))
    }

    /// Required VRAM scratch buffer size in bytes for executing a batch of `batch` CZTs.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_layout(batch)
            .map_or(usize::MAX, |(_, _, total)| total)
    }

    unsafe fn encode_target(
        &self,
        target: &mut DispatchTarget<'_>,
        io: [(&HipBuffer, usize); 3],
        batch: usize,
        real_input: bool,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }

        let [(dev_in, in_off), (dev_out, out_off), (scratch, scratch_off)] = io;
        let (work_span, inner_scr, _) = self.checked_scratch_layout(batch)?;
        let inner_off = scratch_off
            .checked_add(work_span)
            .ok_or(FftError::SizeOverflow)?;
        let inner_buf = (inner_scr > 0).then_some(scratch);

        let total_l = batch
            .checked_mul(self.fft_len)
            .ok_or(FftError::SizeOverflow)?;
        let total_out = batch
            .checked_mul(self.output_len)
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_l)?;
        let _ = to_u32(total_out)?;

        let kernels = self.inner.kernels();
        let prep_params = BluesteinParams {
            n: to_u32(self.input_len)?,
            m: to_u32(self.fft_len)?,
            batch: to_u32(batch)?,
            inverse: 0,
            scale_hi: 1.0,
            scale_lo: 0.0,
            scale_f64: 1.0,
        };
        let finish_params = BluesteinParams {
            n: to_u32(self.output_len)?,
            m: to_u32(self.fft_len)?,
            batch: to_u32(batch)?,
            inverse: 0,
            scale_hi: 1.0,
            scale_lo: 0.0,
            scale_f64: 1.0,
        };

        let prep_pipe = if real_input {
            &kernels.czt_prep_real
        } else {
            &kernels.bluestein_prep
        };

        // SAFETY: Caller guarantees validated non-overlapping scratch and IO buffers alive across execution.
        unsafe {
            target.launch_1d(
                prep_pipe,
                &[
                    (dev_in, in_off),
                    (scratch, scratch_off),
                    (&self.pre_chirp, 0),
                ],
                &prep_params,
                total_l,
            )?;

            self.inner.encode_passes_target(
                target,
                scratch,
                scratch_off,
                inner_buf,
                inner_off,
                batch,
                false,
                1.0,
            )?;

            target.launch_1d(
                &kernels.bluestein_mul,
                &[(scratch, scratch_off), (&self.kernel_fft_scaled, 0)],
                &prep_params,
                total_l,
            )?;

            self.inner.encode_passes_target(
                target,
                scratch,
                scratch_off,
                inner_buf,
                inner_off,
                batch,
                true,
                1.0,
            )?;

            target.launch_1d(
                &kernels.bluestein_finish,
                &[
                    (scratch, scratch_off),
                    (dev_out, out_off),
                    (&self.post_chirp, 0),
                ],
                &finish_params,
                total_out,
            )?;
        }

        Ok(())
    }

    /// Record a batched complex-input GPU CZT into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on overflow, [`HipFftError::ExceedsGpuLimit`] if batch
    /// dimensions exceed `u32::MAX`, or [`HipFftError::Hip`] if buffers are undersized or belong
    /// to another graph.
    pub fn encode_device<'b>(
        &'b self,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        self.encode_graph_impl(
            input.into(),
            output.into(),
            scratch.into(),
            batch,
            false,
            graph,
        )
    }

    /// Record a batched real-input GPU Zoom-FFT / CZT into a composable [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// See [`Self::encode_device`].
    pub fn encode_real_device<'b>(
        &'b self,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        self.encode_graph_impl(
            input.into(),
            output.into(),
            scratch.into(),
            batch,
            true,
            graph,
        )
    }

    fn encode_graph_impl<'b>(
        &'b self,
        in_buf: HipGraphBuffer<'b>,
        out_buf: HipGraphBuffer<'b>,
        scratch: HipGraphScratch<'b>,
        batch: usize,
        real_input: bool,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }

        graph.validate_buffer(in_buf)?;
        graph.validate_buffer(out_buf)?;

        let prec = self.inner.gpu_precision();
        let in_elem = if real_input {
            prec.real_bytes()
        } else {
            prec.complex_bytes()
        };
        let need_in = batch
            .checked_mul(self.input_len)
            .and_then(|v| v.checked_mul(in_elem))
            .ok_or(FftError::SizeOverflow)?;
        let need_out = batch
            .checked_mul(self.output_len)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;

        if in_buf.logical_bytes() < need_in || out_buf.logical_bytes() < need_out {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for HipCztPlan IO".into(),
            }
            .into());
        }

        let (_, _, need_scr) = self.checked_scratch_layout(batch)?;
        let scr_buf = graph
            .resolve_scratch(scratch, need_scr, &[in_buf, out_buf], "HipCztPlan")?
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipCztPlan requires scratch buffer for batch > 0".into(),
            })?;

        let ops = [in_buf, out_buf, scr_buf];
        graph.push_step(&ops, move |target, arena, offsets| {
            let (ib, io) = in_buf.resolve(arena, offsets)?;
            let (ob, oo) = out_buf.resolve(arena, offsets)?;
            let (sb, so) = scr_buf.resolve(arena, offsets)?;

            // SAFETY: Graph lifetime `'b` guarantees `self`, external buffers, and arena stay alive.
            unsafe { self.encode_target(target, [(ib, io), (ob, oo), (sb, so)], batch, real_input) }
        });

        Ok(())
    }

    fn validate_device_io(
        &self,
        dev_in: &HipBuffer,
        dev_out: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
        real_input: bool,
        op: &str,
    ) -> Result<(), HipFftError> {
        let prec = self.inner.gpu_precision();
        let in_elem = if real_input {
            prec.real_bytes()
        } else {
            prec.complex_bytes()
        };
        let need_in = batch
            .checked_mul(self.input_len)
            .and_then(|v| v.checked_mul(in_elem))
            .ok_or(FftError::SizeOverflow)?;
        let need_out = batch
            .checked_mul(self.output_len)
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let (_, _, need_scr) = self.checked_scratch_layout(batch)?;

        if dev_in.logical_bytes() < need_in
            || dev_out.logical_bytes() < need_out
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: format!("HipCztPlan::{op} buffer capacity too small"),
            }
            .into());
        }

        Ok(())
    }

    /// Capture a batched complex-input GPU CZT over persistent VRAM buffers into a replayable
    /// [`HipCapturedPlan`] (`HipGraphExec` with automatic direct-flight fallback).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffer capacities are insufficient or capture fails.
    pub fn capture_device_graph(
        &self,
        dev_in: &HipBuffer,
        dev_out: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(
            dev_in,
            dev_out,
            scratch,
            batch,
            false,
            "capture_device_graph",
        )?;

        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_target(
                    target,
                    [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                    batch,
                    false,
                )
            }
        })
    }

    /// Execute a batched complex-input GPU CZT directly on VRAM-resident buffers (zero PCIe DMA),
    /// auto-caching the multi-kernel DAG in a `HipGraphExec` when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] on insufficient buffer capacities or execution failure.
    pub fn process_device(
        &self,
        dev_in: &HipBuffer,
        dev_out: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        self.process_device_impl(dev_in, dev_out, scratch, batch, false, flight)
    }

    /// Execute a batched real-input GPU Zoom-FFT / CZT directly on VRAM-resident buffers.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] on insufficient buffer capacities or execution failure.
    pub fn process_real_device(
        &self,
        dev_in: &HipBuffer,
        dev_out: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        self.process_device_impl(dev_in, dev_out, scratch, batch, true, flight)
    }

    fn process_device_impl(
        &self,
        dev_in: &HipBuffer,
        dev_out: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        real_input: bool,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }

        self.validate_device_io(
            dev_in,
            dev_out,
            scratch,
            batch,
            real_input,
            "process_device",
        )?;

        let key = GraphCacheKey::from_3(
            if real_input { 2 } else { 1 },
            batch,
            dev_in.device_addr(),
            dev_out.device_addr(),
            scratch.device_addr(),
            0,
        );

        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_target(
                        &mut target,
                        [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                        batch,
                        real_input,
                    )
                })?
        } {
            return Ok(ms);
        }

        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);

        // SAFETY: Validated buffers remain live through `flight.synchronize()`.
        unsafe {
            self.encode_target(
                &mut target,
                [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                batch,
                real_input,
            )?;
        }

        flight.record_end()?;
        flight.synchronize()?;

        Ok(flight.elapsed_ms().ok())
    }

    /// Execute a batched complex-input GPU CZT on host slices reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on mismatched lengths or overflow, or [`HipFftError::Hip`].
    pub fn process_batch_with(
        &self,
        input: &[Complex<S>],
        output: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if !input.len().is_multiple_of(self.input_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.input_len,
                actual: input.len(),
            }
            .into());
        }

        let batch = input.len() / self.input_len;
        let expected_out = batch
            .checked_mul(self.output_len)
            .ok_or(FftError::SizeOverflow)?;

        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let prec = self.inner.gpu_precision();
        let in_bytes = input
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let (_, _, scr_bytes) = self.checked_scratch_layout(batch)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scr_bytes)?;
        let scratch = scratch.ok_or_else(|| HipError::InvalidArgument {
            message: "HipCztPlan scratch missing".into(),
        })?;
        S::pack_complex_pinned(prec, input, pin_in);

        flight.record_start()?;

        // SAFETY: Disjoint pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_target(
                &mut target,
                [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                batch,
                false,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;

        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(prec, pin_out, output);
        ws.set_last_gpu_ms(elapsed);

        Ok(())
    }

    /// Execute a batched real-input GPU Zoom-FFT / CZT on host slices reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on mismatched lengths or overflow, or [`HipFftError::Hip`].
    pub fn process_real_batch_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if !input.len().is_multiple_of(self.input_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.input_len,
                actual: input.len(),
            }
            .into());
        }

        let batch = input.len() / self.input_len;
        let expected_out = batch
            .checked_mul(self.output_len)
            .ok_or(FftError::SizeOverflow)?;

        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let prec = self.inner.gpu_precision();
        let in_bytes = input
            .len()
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let (_, _, scr_bytes) = self.checked_scratch_layout(batch)?;

        let (flight, pin_in, pin_out, dev_in, dev_out, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scr_bytes)?;
        let scratch = scratch.ok_or_else(|| HipError::InvalidArgument {
            message: "HipCztPlan scratch missing".into(),
        })?;
        S::pack_real_pinned(prec, input, pin_in);

        flight.record_start()?;

        // SAFETY: Disjoint pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_in, in_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_target(
                &mut target,
                [(dev_in, 0), (dev_out, 0), (scratch, 0)],
                batch,
                true,
            )?;
            flight.download_async(dev_out, pin_out, out_bytes)?;
        }

        flight.record_end()?;
        flight.synchronize()?;

        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(prec, pin_out, output);
        ws.set_last_gpu_ms(elapsed);

        Ok(())
    }

    /// Execute a single complex-input GPU CZT reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on length mismatch or [`HipFftError::Hip`].
    pub fn process_with(
        &self,
        input: &[Complex<S>],
        output: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if input.len() != self.input_len {
            return Err(FftError::LengthMismatch {
                expected: self.input_len,
                actual: input.len(),
            }
            .into());
        }

        self.process_batch_with(input, output, ws)
    }

    /// Execute a single real-input GPU Zoom-FFT / CZT reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on length mismatch or [`HipFftError::Hip`].
    pub fn process_real_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if input.len() != self.input_len {
            return Err(FftError::LengthMismatch {
                expected: self.input_len,
                actual: input.len(),
            }
            .into());
        }

        self.process_real_batch_with(input, output, ws)
    }

    /// Convenience allocating single complex-input GPU CZT.
    ///
    /// # Errors
    ///
    /// See [`Self::process_with`].
    pub fn process(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.output_len];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.process_with(input, &mut out, &mut ws)?;

        Ok(out)
    }

    /// Convenience allocating single real-input GPU Zoom-FFT / CZT.
    ///
    /// # Errors
    ///
    /// See [`Self::process_real_with`].
    pub fn process_real(&self, input: &[S]) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.output_len];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.process_real_with(input, &mut out, &mut ws)?;

        Ok(out)
    }
}
