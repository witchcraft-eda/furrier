//! Chirp-Z Transform (`CztPlan`) and unit-circle Zoom FFT built on Bluestein's convolution.
//!
//! Evaluates the z-transform of a length-`N` sequence along an arbitrary logarithmic spiral
//! `z_k = A * W^{-k}` for `k = 0..M`:
//!
//! ```text
//! X[k] = sum_{n=0}^{N-1} x[n] * A^{-n} * W^{n * k}
//! ```
//!
//! Matches the standard Rabiner–Schafer–Rader / SciPy `scipy.signal.czt` convention:
//! setting `M = N`, `A = 1`, and `W = exp(-i * 2 * pi / N)` reproduces the standard
//! forward discrete Fourier transform identically.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};

use crate::kernels;
use crate::plan1d::check_stack;
use crate::planner::next_fast_len;
use crate::workspace::alloc_scratch_buffer;
use crate::{Direction, FftError, FftPlan, FftWorkspace};

/// Precomputed Chirp-Z Transform / Zoom-FFT plan evaluating `M` z-plane points
/// from a length-`N` input sequence in `O((N + M) log (N + M))` time.
///
/// ```rust
/// use furrier_core::{Complex64, CztPlan, FftWorkspace};
///
/// // Zoom into 64 high-resolution bins between 100 Hz and 200 Hz at fs = 1024 Hz.
/// let plan = CztPlan::<f64>::zoom_fft_hz(256, 64, 100.0, 200.0, 1024.0, true).unwrap();
/// let mut ws = FftWorkspace::new();
/// let signal = vec![1.0_f64; 256];
/// let mut out = vec![Complex64::new(0.0, 0.0); 64];
/// plan.process_real_with(&signal, &mut out, &mut ws).unwrap();
/// assert_eq!(out.len(), 64);
/// ```
#[derive(Clone, Debug)]
pub struct CztPlan<F: Float> {
    input_len: usize,
    output_len: usize,
    fft_len: usize,
    pre_chirp: Vec<Complex<F>>,
    post_chirp: Vec<Complex<F>>,
    kernel_fft_scaled: Vec<Complex<F>>,
    inner: FftPlan<F>,
}

/// Compute `exp(ln_r + i * pi * angle_pi)` with exact quadrant reduction on `angle_pi`.
#[inline]
fn polar_pi(ln_r: f64, angle_pi: f64) -> Complex<f64> {
    let reduced = angle_pi.rem_euclid(2.0);
    let (s, c) = reduced.sin_cos_pi();
    let mag = if ln_r == 0.0 { 1.0 } else { ln_r.exp() };

    Complex::new(mag * c, mag * s)
}

#[inline]
fn is_finite_complex(z: Complex<f64>) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

fn cast_complex_checked<F: Float>(z: Complex<f64>) -> Result<Complex<F>, FftError> {
    if !is_finite_complex(z) {
        return Err(FftError::InvalidParameter {
            message: "CZT spiral parameters overflow finite floating-point range".into(),
        });
    }

    let out = Complex::new(F::from_f64(z.re), F::from_f64(z.im));
    if !out.re.is_finite() || !out.im.is_finite() {
        return Err(FftError::InvalidParameter {
            message: "CZT spiral parameters overflow target scalar precision".into(),
        });
    }

    Ok(out)
}

impl<F: Float> CztPlan<F> {
    /// Construct a general Chirp-Z Transform plan evaluating
    /// `X[k] = sum_{n=0}^{input_len-1} x[n] * a^{-n} * w^{n * k}` for `k = 0..output_len`.
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if `input_len == 0` or `output_len == 0`.
    /// - [`FftError::InvalidParameter`] if `w` or `a` is zero, non-finite, or causes
    ///   exponential spiral overflow across the transform length.
    /// - [`FftError::SizeOverflow`] if `input_len + output_len - 1` overflows `usize`.
    pub fn new(
        input_len: usize,
        output_len: usize,
        w: Complex<F>,
        a: Complex<F>,
    ) -> Result<Self, FftError> {
        if input_len == 0 || output_len == 0 {
            return Err(FftError::ZeroLength);
        }

        let w64 = Complex::new(w.re.to_f64(), w.im.to_f64());
        let a64 = Complex::new(a.re.to_f64(), a.im.to_f64());

        if !is_finite_complex(w64) || !is_finite_complex(a64) {
            return Err(FftError::InvalidParameter {
                message: "CZT parameters w and a must be finite".into(),
            });
        }

        let r_w = w64.re.hypot(w64.im);
        let r_a = a64.re.hypot(a64.im);

        if r_w == 0.0 || r_a == 0.0 {
            return Err(FftError::InvalidParameter {
                message: "CZT parameters w and a must be non-zero".into(),
            });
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

        let theta_w_pi = w64.im.atan2(w64.re) / core::f64::consts::PI;
        let theta_a_pi = a64.im.atan2(a64.re) / core::f64::consts::PI;

        Self::from_polar_pi(
            input_len, output_len, ln_r_w, theta_w_pi, ln_r_a, theta_a_pi,
        )
    }

    /// Construct a unit-circle Zoom-FFT plan evaluating `output_len` uniformly spaced
    /// normalized frequencies spanning `[f_start_norm, f_end_norm]` (in cycles per sample,
    /// where `1.0` equals the sampling rate `fs` and `0.5` is Nyquist).
    ///
    /// - When `endpoint == false` (matching `scipy.signal.zoom_fft` default), the step is
    ///   `(f_end_norm - f_start_norm) / output_len`, so `zoom_fft(n, n, 0.0, 1.0, false)`
    ///   reproduces the standard `n`-point forward DFT.
    /// - When `endpoint == true` and `output_len > 1`, the step is
    ///   `(f_end_norm - f_start_norm) / (output_len - 1)` so both endpoints are included.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `input_len == 0` or `output_len == 0`, or
    /// [`FftError::InvalidParameter`] if either frequency bound is non-finite.
    pub fn zoom_fft(
        input_len: usize,
        output_len: usize,
        f_start_norm: F,
        f_end_norm: F,
        endpoint: bool,
    ) -> Result<Self, FftError> {
        if input_len == 0 || output_len == 0 {
            return Err(FftError::ZeroLength);
        }

        let f0 = f_start_norm.to_f64();
        let f1 = f_end_norm.to_f64();

        if !f0.is_finite() || !f1.is_finite() {
            return Err(FftError::InvalidParameter {
                message: "zoom_fft frequency bounds must be finite".into(),
            });
        }

        let step = if endpoint && output_len > 1 {
            (f1 - f0) / ((output_len - 1) as f64)
        } else {
            (f1 - f0) / (output_len as f64)
        };

        // A = exp(+i * 2*pi * f0) => A^{-n} = exp(-i * 2*pi * f0 * n)
        // W = exp(-i * 2*pi * step) => W^{n*k} = exp(-i * 2*pi * step * n * k)
        let theta_a_pi = 2.0 * f0;
        let theta_w_pi = -2.0 * step;

        Self::from_polar_pi(input_len, output_len, 0.0, theta_w_pi, 0.0, theta_a_pi)
    }

    /// Construct a unit-circle Zoom-FFT plan specified in Hz for sampling rate `sample_rate_hz`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::InvalidParameter`] if `sample_rate_hz <= 0`, or if any frequency
    /// parameter is non-finite.
    pub fn zoom_fft_hz(
        input_len: usize,
        output_len: usize,
        f_start_hz: F,
        f_end_hz: F,
        sample_rate_hz: F,
        endpoint: bool,
    ) -> Result<Self, FftError> {
        let fs = sample_rate_hz.to_f64();
        if !fs.is_finite() || fs <= 0.0 {
            return Err(FftError::InvalidParameter {
                message: "sample_rate_hz must be positive and finite".into(),
            });
        }

        let f0 = f_start_hz.to_f64();
        let f1 = f_end_hz.to_f64();

        if !f0.is_finite() || !f1.is_finite() {
            return Err(FftError::InvalidParameter {
                message: "zoom_fft_hz frequency bounds must be finite".into(),
            });
        }

        let step = if endpoint && output_len > 1 {
            (f1 - f0) / (fs * ((output_len - 1) as f64))
        } else {
            (f1 - f0) / (fs * (output_len as f64))
        };

        let theta_a_pi = 2.0 * (f0 / fs);
        let theta_w_pi = -2.0 * step;

        Self::from_polar_pi(input_len, output_len, 0.0, theta_w_pi, 0.0, theta_a_pi)
    }

    /// Build the Bluestein chirp tables and convolution kernel directly in `f64` polar form.
    fn from_polar_pi(
        input_len: usize,
        output_len: usize,
        ln_r_w: f64,
        theta_w_pi: f64,
        ln_r_a: f64,
        theta_a_pi: f64,
    ) -> Result<Self, FftError> {
        if input_len == 0 || output_len == 0 {
            return Err(FftError::ZeroLength);
        }

        let min_conv = input_len
            .checked_add(output_len)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;

        let fft_len = next_fast_len(min_conv);
        if fft_len < min_conv || fft_len == usize::MAX {
            return Err(FftError::SizeOverflow);
        }

        let inner = FftPlan::<F>::new(fft_len)?;

        // Pre-chirp: A^{-n} * W^{n^2 / 2} for n = 0..input_len
        let mut pre_chirp = Vec::with_capacity(input_len);
        for n in 0..input_len {
            let nf = n as f64;
            let half_n2 = 0.5 * nf * nf;
            let ln_mag = -nf * ln_r_a + half_n2 * ln_r_w;
            let ang_pi = -nf * theta_a_pi + half_n2 * theta_w_pi;
            pre_chirp.push(cast_complex_checked::<F>(polar_pi(ln_mag, ang_pi))?);
        }

        // Post-chirp: W^{k^2 / 2} for k = 0..output_len
        let mut post_chirp = Vec::with_capacity(output_len);
        for k in 0..output_len {
            let kf = k as f64;
            let half_k2 = 0.5 * kf * kf;
            let ln_mag = half_k2 * ln_r_w;
            let ang_pi = half_k2 * theta_w_pi;
            post_chirp.push(cast_complex_checked::<F>(polar_pi(ln_mag, ang_pi))?);
        }

        // Convolution kernel v[j] = W^{-j^2 / 2} wrapped modulo fft_len in f64 precision
        let mut kernel_f64 = vec![Complex::new(0.0_f64, 0.0_f64); fft_len];

        for (k, slot) in kernel_f64.iter_mut().enumerate().take(output_len) {
            let kf = k as f64;
            let half_k2 = 0.5 * kf * kf;
            let z = polar_pi(-half_k2 * ln_r_w, -half_k2 * theta_w_pi);
            if !is_finite_complex(z) {
                return Err(FftError::InvalidParameter {
                    message: "CZT convolution kernel overflows finite floating-point range".into(),
                });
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
                });
            }
            kernel_f64[fft_len - n] = z;
        }

        let inner_f64 = FftPlan::<f64>::new(fft_len)?;
        inner_f64.forward_in_place(&mut kernel_f64)?;

        let inv_l = 1.0 / (fft_len as f64);
        let mut kernel_fft_scaled = Vec::with_capacity(fft_len);
        for slot in kernel_f64 {
            let scaled = Complex::new(slot.re * inv_l, slot.im * inv_l);
            kernel_fft_scaled.push(cast_complex_checked::<F>(scaled)?);
        }

        Ok(Self {
            input_len,
            output_len,
            fft_len,
            pre_chirp,
            post_chirp,
            kernel_fft_scaled,
            inner,
        })
    }

    /// Expected input length `N`.
    #[must_use]
    #[inline]
    pub fn input_len(&self) -> usize {
        self.input_len
    }

    /// Output length `M` (number of evaluated z-plane / frequency points).
    #[must_use]
    #[inline]
    pub fn output_len(&self) -> usize {
        self.output_len
    }

    /// Internal zero-padded 7-smooth Bluestein FFT length `L >= N + M - 1`.
    #[must_use]
    #[inline]
    pub fn fft_len(&self) -> usize {
        self.fft_len
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        let elem = size_of::<Complex<F>>();

        size_of::<Self>()
            + (self.pre_chirp.len() + self.post_chirp.len() + self.kernel_fft_scaled.len()) * elem
            + self.inner.estimated_bytes()
    }

    /// Scratch memory required by [`Self::process_with_stack`] and [`Self::process_real_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        StackReq::new::<Complex<F>>(self.fft_len).and(self.inner.scratch_req())
    }

    /// Execute the Chirp-Z Transform on complex `input` into `output` using caller scratch `stack`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.input_len()` or
    /// `output.len() != self.output_len()`, or [`FftError::ScratchTooSmall`] if `stack`
    /// cannot satisfy [`Self::scratch_req`].
    pub fn process_with_stack(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if input.len() != self.input_len {
            return Err(FftError::LengthMismatch {
                expected: self.input_len,
                actual: input.len(),
            });
        }

        if output.len() != self.output_len {
            return Err(FftError::LengthMismatch {
                expected: self.output_len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let (work_uninit, rest) = stack.make_uninit::<Complex<F>>(self.fft_len);
        let zero = Complex::new(F::ZERO, F::ZERO);

        for ((dst, &x), &c) in work_uninit[..self.input_len]
            .iter_mut()
            .zip(input.iter())
            .zip(self.pre_chirp.iter())
        {
            dst.write(x * c);
        }

        for dst in &mut work_uninit[self.input_len..] {
            dst.write(zero);
        }

        // SAFETY: `0..self.input_len` and `self.input_len..self.fft_len` cover all slots.
        let work = unsafe { kernels::assume_init_slice_mut(work_uninit) };

        self.inner.process_unchecked(work, Direction::Forward, rest);
        kernels::cmul_slice_dir(work, &self.kernel_fft_scaled, false);
        self.inner.process_unchecked(work, Direction::Inverse, rest);

        for ((dst, &w), &p) in output
            .iter_mut()
            .zip(work[..self.output_len].iter())
            .zip(self.post_chirp.iter())
        {
            *dst = w * p;
        }

        Ok(())
    }

    /// Execute the Chirp-Z Transform on real-valued `input` into `output` using `stack`,
    /// avoiding any intermediate complex input allocation.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.input_len()` or
    /// `output.len() != self.output_len()`, or [`FftError::ScratchTooSmall`] if `stack`
    /// cannot satisfy [`Self::scratch_req`].
    pub fn process_real_with_stack(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if input.len() != self.input_len {
            return Err(FftError::LengthMismatch {
                expected: self.input_len,
                actual: input.len(),
            });
        }

        if output.len() != self.output_len {
            return Err(FftError::LengthMismatch {
                expected: self.output_len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let (work_uninit, rest) = stack.make_uninit::<Complex<F>>(self.fft_len);
        let zero = Complex::new(F::ZERO, F::ZERO);

        for ((dst, &x), &c) in work_uninit[..self.input_len]
            .iter_mut()
            .zip(input.iter())
            .zip(self.pre_chirp.iter())
        {
            dst.write(Complex::new(x * c.re, x * c.im));
        }

        for dst in &mut work_uninit[self.input_len..] {
            dst.write(zero);
        }

        // SAFETY: `0..self.input_len` and `self.input_len..self.fft_len` cover all slots.
        let work = unsafe { kernels::assume_init_slice_mut(work_uninit) };

        self.inner.process_unchecked(work, Direction::Forward, rest);
        kernels::cmul_slice_dir(work, &self.kernel_fft_scaled, false);
        self.inner.process_unchecked(work, Direction::Inverse, rest);

        for ((dst, &w), &p) in output
            .iter_mut()
            .zip(work[..self.output_len].iter())
            .zip(self.post_chirp.iter())
        {
            *dst = w * p;
        }

        Ok(())
    }

    /// Execute the Chirp-Z Transform on complex `input` into `output` reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.input_len()` or
    /// `output.len() != self.output_len()`.
    pub fn process_with(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.process_with_stack(input, output, stack)
    }

    /// Execute the Chirp-Z Transform on real `input` into `output` reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.input_len()` or
    /// `output.len() != self.output_len()`.
    pub fn process_real_with(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.process_real_with_stack(input, output, stack)
    }

    /// Execute the Chirp-Z Transform on complex `input`, returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.input_len()`.
    pub fn process(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.output_len];
        let mut mem = alloc_scratch_buffer(self.scratch_req());

        self.process_with_stack(input, &mut out, MemStack::new(&mut mem))?;

        Ok(out)
    }

    /// Execute the Chirp-Z Transform on real `input`, returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.input_len()`.
    pub fn process_real(&self, input: &[F]) -> Result<Vec<Complex<F>>, FftError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.output_len];
        let mut mem = alloc_scratch_buffer(self.scratch_req());

        self.process_real_with_stack(input, &mut out, MemStack::new(&mut mem))?;

        Ok(out)
    }
}

/// Return the `output_len` evaluation frequencies (in Hz or normalized units) corresponding
/// to [`CztPlan::zoom_fft`] / [`CztPlan::zoom_fft_hz`].
///
/// # Errors
///
/// Returns [`FftError::InvalidParameter`] if `f_start` or `f_end` is non-finite.
pub fn zoom_fft_freqs<F: Float>(
    output_len: usize,
    f_start: F,
    f_end: F,
    endpoint: bool,
) -> Result<Vec<F>, FftError> {
    let f0 = f_start.to_f64();
    let f1 = f_end.to_f64();

    if !f0.is_finite() || !f1.is_finite() {
        return Err(FftError::InvalidParameter {
            message: "zoom_fft_freqs bounds must be finite".into(),
        });
    }

    if output_len == 0 {
        return Ok(Vec::new());
    }

    let step = if endpoint && output_len > 1 {
        (f1 - f0) / ((output_len - 1) as f64)
    } else {
        (f1 - f0) / (output_len as f64)
    };

    Ok((0..output_len)
        .map(|k| {
            if endpoint && output_len > 1 && k + 1 == output_len {
                f_end
            } else {
                F::from_f64(f0 + (k as f64) * step)
            }
        })
        .collect())
}
