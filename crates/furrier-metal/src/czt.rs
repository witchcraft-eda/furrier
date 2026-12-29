//! Apple Silicon Metal GPU Chirp-Z Transform and unit-circle Zoom-FFT (`MetalCztPlan<S>`).
//!
//! Executes Bluestein pre-chirp multiplication -> Metal FFT -> spectral kernel multiply ->
//! Metal IFFT -> post-chirp multiplication inside a single `MTLCommandBuffer` or composable
//! [`MetalFftGraph`], matching [`furrier_core::CztPlan`] to `< 1e-5` (`f32`) and `< 1e-11`
//! (`f64` double-single).

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::marker::PhantomData;

use broomstick_complex::{Complex, Complex64};
use broomstick_core::Float;
use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};
use furrier_core::{FftError, next_fast_len};

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, MetalFftGraph, PreparedMetalGraph};
use crate::msl::{BluesteinParams, MetalFftKernels};
use crate::plan1d::{
    MetalFftPlan, ParamBox, PassBufferBinding, PassRecorder, SUB_BUFFER_ALIGN, checked_align_up,
    to_u32,
};
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

/// Compute `exp(ln_r + i * pi * angle_pi)` with exact quadrant reduction on `angle_pi`.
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

fn check_scalar_range<S: MetalScalar>(z: Complex64) -> Result<(f64, f64), MetalFftError> {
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

/// Apple Silicon Metal GPU Chirp-Z Transform / Zoom-FFT plan (`MetalCztPlan<S>`) for FP32 (`f32`)
/// and ~48-bit double-single (`f64`).
///
/// Evaluates `X[k] = sum_{n=0}^{N-1} x[n] * a^{-n} * w^{n * k}` for `k = 0..M` across arbitrary
/// batch counts inside a single `MTLCommandBuffer` or composable [`MetalFftGraph`].
///
/// ```rust
/// use furrier_core::Complex64;
/// use furrier_metal::{MetalContext, MetalCztPlan};
///
/// if MetalContext::global().is_some() {
///     let plan = MetalCztPlan::<f64>::zoom_fft_hz(256, 64, 100.0, 200.0, 1024.0, true).unwrap();
///     let signal = vec![1.0_f64; 256];
///     let out = plan.process_real(&signal).unwrap();
///     assert_eq!(out.len(), 64);
/// }
/// ```
pub struct MetalCztPlan<S: MetalScalar> {
    input_len: usize,
    output_len: usize,
    fft_len: usize,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    pre_chirp: Box<SharedMetalBuffer>,
    post_chirp: Box<SharedMetalBuffer>,
    kernel_fft_scaled: Box<SharedMetalBuffer>,
    inner: MetalFftPlan<S>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalCztPlan<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalCztPlan")
            .field("scalar", &S::LABEL)
            .field("input_len", &self.input_len)
            .field("output_len", &self.output_len)
            .field("fft_len", &self.fft_len)
            .finish()
    }
}

impl<S: MetalScalar> MetalCztPlan<S> {
    /// Construct a general GPU Chirp-Z Transform plan evaluating
    /// `X[k] = sum_{n=0}^{input_len-1} x[n] * a^{-n} * w^{n * k}` for `k = 0..output_len`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if lengths are zero, `w`/`a` are zero or non-finite, or
    /// spiral magnitudes overflow, [`MetalFftError::ExceedsGpuLimit`] if internal FFT length
    /// exceeds `u32::MAX`, or [`MetalFftError::Metal`] if Metal initialization fails.
    pub fn new(
        input_len: usize,
        output_len: usize,
        w: Complex<S>,
        a: Complex<S>,
    ) -> Result<Self, MetalFftError> {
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
            input_len, output_len, ln_r_w, theta_w_pi, ln_r_a, theta_a_pi,
        )
    }

    /// Construct a unit-circle GPU Zoom-FFT plan evaluating `output_len` uniformly spaced
    /// normalized frequencies spanning `[f_start_norm, f_end_norm]` (cycles per sample).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if lengths are zero or bounds are non-finite, or
    /// [`MetalFftError::Metal`] if Metal initialization fails.
    pub fn zoom_fft(
        input_len: usize,
        output_len: usize,
        f_start_norm: S,
        f_end_norm: S,
        endpoint: bool,
    ) -> Result<Self, MetalFftError> {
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

        Self::from_polar_pi(input_len, output_len, 0.0, -2.0 * step, 0.0, 2.0 * f0)
    }

    /// Construct a unit-circle GPU Zoom-FFT plan specified in Hz for sampling rate
    /// `sample_rate_hz`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `sample_rate_hz <= 0`, lengths are zero, or frequency
    /// parameters are non-finite, or [`MetalFftError::Metal`] if Metal initialization fails.
    pub fn zoom_fft_hz(
        input_len: usize,
        output_len: usize,
        f_start_hz: S,
        f_end_hz: S,
        sample_rate_hz: S,
        endpoint: bool,
    ) -> Result<Self, MetalFftError> {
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

        let step = if endpoint && output_len > 1 {
            (f1 - f0) / (fs * ((output_len - 1) as f64))
        } else {
            (f1 - f0) / (fs * (output_len as f64))
        };

        Self::from_polar_pi(
            input_len,
            output_len,
            0.0,
            -2.0 * step,
            0.0,
            2.0 * (f0 / fs),
        )
    }

    fn from_polar_pi(
        input_len: usize,
        output_len: usize,
        ln_r_w: f64,
        theta_w_pi: f64,
        ln_r_a: f64,
        theta_a_pi: f64,
    ) -> Result<Self, MetalFftError> {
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

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_core(kernels)?;
        let _ = S::ensure_extra(kernels)?;
        let inner = MetalFftPlan::<S>::new(fft_len)?;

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

        let pre_chirp = Box::new(S::alloc_complex_table(ctx, &pre_host)?);
        let post_chirp = Box::new(S::alloc_complex_table(ctx, &post_host)?);
        let kernel_fft_scaled = Box::new(S::alloc_complex_table(ctx, &kernel_host)?);

        Ok(Self {
            input_len,
            output_len,
            fft_len,
            ctx,
            kernels,
            pre_chirp,
            post_chirp,
            kernel_fft_scaled,
            inner,
            _scalar: PhantomData,
        })
    }

    /// Expected input length `N`.
    #[must_use]
    #[inline]
    pub const fn input_len(&self) -> usize {
        self.input_len
    }

    /// Output length `M` (number of evaluated z-plane / frequency points).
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

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub const fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 {
            return Ok(0);
        }

        let work_raw = batch
            .checked_mul(self.fft_len)
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;
        let work_bytes =
            checked_align_up(work_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_bytes = self.inner.checked_scratch_bytes(batch)?;

        work_bytes
            .checked_add(inner_bytes)
            .ok_or(FftError::SizeOverflow.into())
    }

    /// Required scratch buffer size in bytes for executing a batch of `batch` CZTs.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_passes<'b>(
        &'b self,
        input: GraphBuffer<'b>,
        output: GraphBuffer<'b>,
        scratch: GraphBuffer<'b>,
        batch: usize,
        real_input: bool,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let n_u32 = to_u32(self.input_len)?;
        let m_out_u32 = to_u32(self.output_len)?;
        let l_u32 = to_u32(self.fft_len)?;
        let batch_u32 = to_u32(batch)?;

        let total_l = batch
            .checked_mul(self.fft_len)
            .ok_or(FftError::SizeOverflow)?;
        let total_out = batch
            .checked_mul(self.output_len)
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_l)?;
        let _ = to_u32(total_out)?;

        let work_raw = total_l
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let work_bytes =
            checked_align_up(work_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner_sb = self.inner.checked_scratch_bytes(batch)?;
        let inner_buf = (inner_sb > 0).then_some(scratch);

        let prep_params = BluesteinParams {
            n: n_u32,
            m: l_u32,
            batch: batch_u32,
            inverse: 0,
            scale_hi: 1.0,
            scale_lo: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        let finish_params = BluesteinParams {
            n: m_out_u32,
            m: l_u32,
            batch: batch_u32,
            inverse: 0,
            scale_hi: 1.0,
            scale_lo: 0.0,
            _pad0: 0,
            _pad1: 0,
        };

        let prep_pipe = if real_input {
            S::pipe_czt_prep_real(self.kernels)
        } else {
            S::pipe_bluestein_prep(self.kernels)
        };

        rec.push_1d(
            prep_pipe,
            &[
                PassBufferBinding::new(0, input),
                PassBufferBinding::with_offset(1, scratch, 0),
                PassBufferBinding::new(2, self.pre_chirp.as_ref()),
            ],
            3,
            ParamBox::Bluestein(prep_params),
            total_l,
        );

        self.inner.encode_passes(
            scratch,
            0,
            inner_buf,
            work_bytes,
            batch,
            false,
            S::ONE_SCALE,
            rec,
        )?;

        rec.push_1d(
            S::pipe_bluestein_mul(self.kernels),
            &[
                PassBufferBinding::with_offset(0, scratch, 0),
                PassBufferBinding::new(1, self.kernel_fft_scaled.as_ref()),
            ],
            2,
            ParamBox::Bluestein(prep_params),
            total_l,
        );

        self.inner.encode_passes(
            scratch,
            0,
            inner_buf,
            work_bytes,
            batch,
            true,
            S::ONE_SCALE,
            rec,
        )?;

        rec.push_1d(
            S::pipe_bluestein_finish(self.kernels),
            &[
                PassBufferBinding::with_offset(0, scratch, 0),
                PassBufferBinding::new(1, output),
                PassBufferBinding::new(2, self.post_chirp.as_ref()),
            ],
            3,
            ParamBox::Bluestein(finish_params),
            total_out,
        );

        Ok(())
    }

    /// Record a batched complex-input GPU Chirp-Z Transform into `graph` for deferred
    /// single-command-buffer execution.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on overflow, [`MetalFftError::ExceedsGpuLimit`] if batch
    /// dimensions exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers are undersized,
    /// alias unlawfully, belong to another graph, or required scratch is missing.
    pub fn encode_shared<'b>(
        &'b self,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.encode_impl(
            input.into(),
            output.into(),
            scratch.into(),
            batch,
            false,
            graph,
        )
    }

    /// Record a batched real-input GPU Chirp-Z Transform / Zoom-FFT into `graph` for deferred
    /// single-command-buffer execution.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_shared`].
    pub fn encode_real_shared<'b>(
        &'b self,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        self.encode_impl(
            input.into(),
            output.into(),
            scratch.into(),
            batch,
            true,
            graph,
        )
    }

    fn encode_impl<'b>(
        &'b self,
        in_buf: GraphBuffer<'b>,
        out_buf: GraphBuffer<'b>,
        scratch: GraphScratch<'b>,
        batch: usize,
        real_input: bool,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let elem_in_bytes = if real_input {
            S::REAL_BYTES
        } else {
            S::COMPLEX_BYTES
        };
        let need_in = batch
            .checked_mul(self.input_len)
            .and_then(|v| v.checked_mul(elem_in_bytes))
            .ok_or(FftError::SizeOverflow)?;
        let need_out = batch
            .checked_mul(self.output_len)
            .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
            .ok_or(FftError::SizeOverflow)?;

        if in_buf.logical_bytes() < need_in || out_buf.logical_bytes() < need_out {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalCztPlan IO".into(),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_buf = graph
            .resolve_scratch(scratch, need_scratch, &[in_buf, out_buf], "MetalCztPlan")?
            .expect("MetalCztPlan requires scratch for batch > 0");

        self.encode_passes(
            in_buf,
            out_buf,
            scratch_buf,
            batch,
            real_input,
            graph.recorder_mut(),
        )
    }

    /// Pre-encode a batched complex-input GPU CZT over caller-owned [`SharedMetalBuffer`]s into a
    /// replayable hardware `MTLIndirectCommandBuffer` ([`PreparedMetalGraph`]).
    ///
    /// # Errors
    ///
    /// See [`Self::encode_shared`].
    pub fn prepare_shared<'b>(
        &'b self,
        input: &'b SharedMetalBuffer,
        output: &'b SharedMetalBuffer,
        scratch: &'b SharedMetalBuffer,
        batch: usize,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        self.prepare_impl(input, output, scratch, batch, false)
    }

    /// Pre-encode a batched real-input GPU Zoom-FFT over caller-owned [`SharedMetalBuffer`]s into
    /// a replayable [`PreparedMetalGraph`].
    ///
    /// # Errors
    ///
    /// See [`Self::encode_real_shared`].
    pub fn prepare_real_shared<'b>(
        &'b self,
        input: &'b SharedMetalBuffer,
        output: &'b SharedMetalBuffer,
        scratch: &'b SharedMetalBuffer,
        batch: usize,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        self.prepare_impl(input, output, scratch, batch, true)
    }

    fn prepare_impl<'b>(
        &'b self,
        input: &'b SharedMetalBuffer,
        output: &'b SharedMetalBuffer,
        scratch: &'b SharedMetalBuffer,
        batch: usize,
        real_input: bool,
    ) -> Result<PreparedMetalGraph<'b>, MetalFftError> {
        let mut rec = PassRecorder::new();

        if batch > 0 {
            let elem_in_bytes = if real_input {
                S::REAL_BYTES
            } else {
                S::COMPLEX_BYTES
            };
            let need_in = batch
                .checked_mul(self.input_len)
                .and_then(|v| v.checked_mul(elem_in_bytes))
                .ok_or(FftError::SizeOverflow)?;
            let need_out = batch
                .checked_mul(self.output_len)
                .and_then(|v| v.checked_mul(S::COMPLEX_BYTES))
                .ok_or(FftError::SizeOverflow)?;
            let need_scratch = self.checked_scratch_bytes(batch)?;

            if input.logical_bytes() < need_in || output.logical_bytes() < need_out {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalCztPlan IO".into(),
                }
                .into());
            }

            if std::ptr::eq(scratch, input) || std::ptr::eq(scratch, output) {
                return Err(MetalError::InvalidArgument {
                    message: "MetalCztPlan scratch buffer must be distinct from IO buffers".into(),
                }
                .into());
            }

            if scratch.logical_bytes() < need_scratch {
                return Err(MetalError::InvalidArgument {
                    message: "SharedMetalBuffer too small for MetalCztPlan scratch".into(),
                }
                .into());
            }

            self.encode_passes(
                GraphBuffer::External(input),
                GraphBuffer::External(output),
                GraphBuffer::External(scratch),
                batch,
                real_input,
                &mut rec,
            )?;
        }

        let passes = rec.prepare_with_arena(self.ctx, None)?;
        Ok(PreparedMetalGraph::from_passes(passes))
    }

    /// Execute a batched complex-input GPU CZT directly on caller-owned UMA
    /// [`SharedMetalBuffer`]s with zero host copies.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_shared`].
    pub fn process_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_shared(input, &*output, &*scratch, batch, &mut graph)?;

        // SAFETY: Buffers are validated and `output`/`scratch` are exclusively borrowed here.
        unsafe { graph.execute() }
    }

    /// Execute a batched real-input GPU Zoom-FFT directly on caller-owned UMA
    /// [`SharedMetalBuffer`]s with zero host copies.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_real_shared`].
    pub fn process_real_shared(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_real_shared(input, &*output, &*scratch, batch, &mut graph)?;

        // SAFETY: Buffers are validated and `output`/`scratch` are exclusively borrowed here.
        unsafe { graph.execute() }
    }

    /// Execute a batched complex-input GPU CZT directly on caller-owned UMA
    /// [`SharedMetalBuffer`]s using pooled scratch from `workspace`.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_shared`].
    pub fn process_shared_with(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        batch: usize,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let sb = self.checked_scratch_bytes(batch)?;
        let scratch = workspace.ensure_scratch(sb)?;
        self.process_shared(input, output, scratch, batch)
    }

    /// Execute a batched real-input GPU Zoom-FFT directly on caller-owned UMA
    /// [`SharedMetalBuffer`]s using pooled scratch from `workspace`.
    ///
    /// # Errors
    ///
    /// See [`Self::encode_real_shared`].
    pub fn process_real_shared_with(
        &self,
        input: &SharedMetalBuffer,
        output: &mut SharedMetalBuffer,
        batch: usize,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let sb = self.checked_scratch_bytes(batch)?;
        let scratch = workspace.ensure_scratch(sb)?;
        self.process_real_shared(input, output, scratch, batch)
    }

    /// Execute a batched complex-input GPU CZT on host slices reusing pooled buffers in
    /// `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on mismatched lengths or overflow, or
    /// [`MetalFftError::Metal`] if GPU allocation or execution fails.
    pub fn process_batch_with(
        &self,
        input: &[Complex<S>],
        output: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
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

        let in_bytes = input
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;

        let (in_buf, out_buf, scratch_opt) =
            workspace.acquire_io_and_scratch(in_bytes, out_bytes, sb)?;
        let scratch = scratch_opt.expect("MetalCztPlan scratch > 0 for batch > 0");

        S::upload_complex(input, in_buf);

        let mut rec = PassRecorder::new();
        self.encode_passes(
            GraphBuffer::External(in_buf),
            GraphBuffer::External(out_buf),
            GraphBuffer::External(scratch),
            batch,
            false,
            &mut rec,
        )?;

        // SAFETY: All pooled buffers are disjoint and exclusively owned by `workspace`.
        unsafe { rec.execute(self.ctx)? };

        S::download_complex(out_buf, output);
        Ok(())
    }

    /// Execute a single complex-input GPU CZT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// See [`Self::process_batch_with`].
    pub fn process_with(
        &self,
        input: &[Complex<S>],
        output: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if input.len() != self.input_len {
            return Err(FftError::LengthMismatch {
                expected: self.input_len,
                actual: input.len(),
            }
            .into());
        }

        self.process_batch_with(input, output, workspace)
    }

    /// Execute a batched real-input GPU Zoom-FFT on host slices reusing pooled buffers in
    /// `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on mismatched lengths or overflow, or
    /// [`MetalFftError::Metal`] if GPU allocation or execution fails.
    pub fn process_real_batch_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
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

        let in_bytes = input
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = output
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;

        let (in_buf, out_buf, scratch_opt) =
            workspace.acquire_io_and_scratch(in_bytes, out_bytes, sb)?;
        let scratch = scratch_opt.expect("MetalCztPlan scratch > 0 for batch > 0");

        S::upload_real(input, in_buf);

        let mut rec = PassRecorder::new();
        self.encode_passes(
            GraphBuffer::External(in_buf),
            GraphBuffer::External(out_buf),
            GraphBuffer::External(scratch),
            batch,
            true,
            &mut rec,
        )?;

        // SAFETY: All pooled buffers are disjoint and exclusively owned by `workspace`.
        unsafe { rec.execute(self.ctx)? };

        S::download_complex(out_buf, output);
        Ok(())
    }

    /// Execute a single real-input GPU Zoom-FFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// See [`Self::process_real_batch_with`].
    pub fn process_real_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if input.len() != self.input_len {
            return Err(FftError::LengthMismatch {
                expected: self.input_len,
                actual: input.len(),
            }
            .into());
        }

        self.process_real_batch_with(input, output, workspace)
    }

    /// Convenience allocating complex-input GPU CZT.
    ///
    /// # Errors
    ///
    /// See [`Self::process_with`].
    pub fn process(&self, input: &[Complex<S>]) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.output_len];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.process_with(input, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Convenience allocating real-input GPU Zoom-FFT.
    ///
    /// # Errors
    ///
    /// See [`Self::process_real_with`].
    pub fn process_real(&self, input: &[S]) -> Result<Vec<Complex<S>>, MetalFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.output_len];
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.process_real_with(input, &mut out, &mut ws)?;
        Ok(out)
    }
}
