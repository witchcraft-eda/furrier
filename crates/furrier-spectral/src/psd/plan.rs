//! Reusable [`WelchPlan`] for zero-allocation PSD, CSD, coherence, and transfer-function estimation.

use alloc::vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemBuffer, MemStack, StackReq};
use furrier_core::{FftWorkspace, RfftPlan};

use crate::window::{WindowCoefficients, WindowSymmetry};
use crate::{SpectralError, check_stack};

use super::segment::{
    SegmentPlan, accumulate_segment_power_soa, build_psd_freqs, knuth_two_sum,
    segment_power_scratch_req, transform_real_segment_into, validate_welch_input,
    validate_welch_opts_only,
};
use super::{
    CoherenceReport, CsdReport, PsdReport, SpectrumScaling, SpectrumSides, TransferFunctionReport,
    WelchOptions,
};

/// Reusable Welch / cross-spectral estimation plan precomputing window coefficients and
/// the underlying real-to-complex FFT plan once for repeated channel evaluations.
#[derive(Clone, Debug)]
pub struct WelchPlan<F: Float> {
    opts: WelchOptions,
    nfft: usize,
    step: usize,
    window: WindowCoefficients<F>,
    rfft: RfftPlan<F>,
}

impl<F: Float> WelchPlan<F> {
    /// Construct a reusable Welch spectral plan for `opts`.
    ///
    /// # Errors
    ///
    /// Rejects invalid segment length, overlap, zero-padded `nfft`, or window parameters.
    pub fn new(opts: WelchOptions) -> Result<Self, SpectralError> {
        let (n_seg, nfft, step) = validate_welch_opts_only(opts)?;
        let window =
            WindowCoefficients::<F>::generate(opts.window, n_seg, WindowSymmetry::Periodic)?;
        let rfft = RfftPlan::<F>::new(nfft)?;

        Ok(Self {
            opts,
            nfft,
            step,
            window,
            rfft,
        })
    }

    /// Borrow the Welch configuration.
    #[must_use]
    #[inline]
    pub fn options(&self) -> WelchOptions {
        self.opts
    }

    /// Effective FFT length (`nfft`).
    #[must_use]
    #[inline]
    pub fn nfft(&self) -> usize {
        self.nfft
    }

    /// Number of output spectral bins.
    #[must_use]
    #[inline]
    pub fn bins(&self) -> usize {
        self.segment_plan().bins()
    }

    /// Borrow the precomputed window coefficients.
    #[must_use]
    #[inline]
    pub fn window(&self) -> &WindowCoefficients<F> {
        &self.window
    }

    /// Borrow the underlying real-to-complex segment plan.
    #[must_use]
    #[inline]
    pub fn segment_plan(&self) -> SegmentPlan<'_, F> {
        SegmentPlan::new(&self.rfft, self.opts.sides)
    }

    /// Scratch requirement for [`Self::welch_into_with_stack`].
    #[must_use]
    pub fn welch_scratch_req(&self) -> StackReq {
        let seg_plan = self.segment_plan();
        let bins = seg_plan.bins();

        StackReq::new::<f64>(bins)
            .and(StackReq::new::<f64>(bins))
            .and(segment_power_scratch_req(seg_plan))
    }

    /// Scratch requirement for [`Self::csd_into_with_stack`], [`Self::coherence_into_with_stack`],
    /// and [`Self::tfestimate_into_with_stack`].
    #[must_use]
    pub fn cross_scratch_req(&self) -> StackReq {
        let spec_len = self.rfft.spectrum_len();

        StackReq::new::<Complex<F>>(spec_len)
            .and(StackReq::new::<Complex<F>>(spec_len))
            .and(StackReq::new::<f64>(spec_len))
            .and(StackReq::new::<f64>(spec_len))
            .and(StackReq::new::<f64>(spec_len))
            .and(StackReq::new::<f64>(spec_len))
            .and(StackReq::new::<f64>(spec_len))
            .and(StackReq::new::<f64>(spec_len))
            .and(StackReq::new::<f64>(spec_len))
            .and(StackReq::new::<f64>(spec_len))
            .and(StackReq::new::<F>(self.nfft))
            .and(self.rfft.forward_scratch_req())
    }

    /// Compute Welch's PSD values directly into `out_values` (length [`Self::bins`]) using
    /// caller-owned scratch with zero heap allocations, returning the number of averaged segments.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or
    /// non-finite, or `samples.len() < self.options().segment_len`; [`SpectralError::LengthMismatch`]
    /// if `out_values.len() != self.bins()`; or [`SpectralError::Fft`] if `stack` is smaller than
    /// [`Self::welch_scratch_req`] (`FftError::ScratchTooSmall`) or an underlying FFT fails.
    pub fn welch_into_with_stack(
        &self,
        samples: &[F],
        sample_rate_hz: F,
        out_values: &mut [F],
        stack: &mut MemStack,
    ) -> Result<usize, SpectralError> {
        let (n_seg, _, _, n_segments) =
            validate_welch_input(samples.len(), sample_rate_hz, self.opts)?;

        let seg_plan = self.segment_plan();
        let bins = seg_plan.bins();

        if out_values.len() != bins {
            return Err(SpectralError::LengthMismatch {
                expected: bins,
                actual: out_values.len(),
            });
        }

        check_stack(stack, self.welch_scratch_req())?;

        let spec_len = self.rfft.spectrum_len();
        let (mut accum_sum, rest) = stack.make_with(bins, |_| 0.0_f64);
        let (mut accum_comp, rest) = rest.make_with(bins, |_| 0.0_f64);
        let (mut half_spec, rest) = rest.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
        let (mut windowed, rest) = rest.make_with(self.nfft, |_| F::ZERO);

        for s in 0..n_segments {
            let start = s * self.step;
            accumulate_segment_power_soa(
                &samples[start..start + n_seg],
                &self.window,
                self.opts.detrend,
                seg_plan,
                &mut windowed,
                &mut half_spec,
                rest,
                &mut accum_sum,
                &mut accum_comp,
            )?;
        }

        let fs = sample_rate_hz.to_f64();
        let norm = match self.opts.scaling {
            SpectrumScaling::Density => fs * self.window.power_sum(),
            SpectrumScaling::Power => self.window.sum() * self.window.sum(),
        };
        let inv_scale = 1.0 / (norm * (n_segments as f64));

        for (dst, (&sum, &comp)) in out_values
            .iter_mut()
            .zip(accum_sum.iter().zip(accum_comp.iter()))
        {
            *dst = F::from_f64((sum + comp) * inv_scale);
        }

        Ok(n_segments)
    }

    /// Compute Welch's PSD values directly into `out_values` reusing a growable [`FftWorkspace`]
    /// with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or
    /// non-finite, or `samples.len() < self.options().segment_len`; [`SpectralError::LengthMismatch`]
    /// if `out_values.len() != self.bins()`; or [`SpectralError::Fft`] if an underlying FFT fails.
    #[inline]
    pub fn welch_into_with(
        &self,
        samples: &[F],
        sample_rate_hz: F,
        out_values: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<usize, SpectralError> {
        let stack = workspace.stack_for(self.welch_scratch_req());
        self.welch_into_with_stack(samples, sample_rate_hz, out_values, stack)
    }

    /// Compute Welch's averaged modified periodogram for real-valued `samples`, reusing a growable
    /// [`FftWorkspace`] to avoid per-call scratch heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or
    /// non-finite, or `samples.len() < self.options().segment_len`, or [`SpectralError::Fft`] if
    /// an underlying FFT fails.
    pub fn welch_with(
        &self,
        samples: &[F],
        sample_rate_hz: F,
        workspace: &mut FftWorkspace,
    ) -> Result<PsdReport<F>, SpectralError> {
        let bins = self.bins();
        let mut values = vec![F::ZERO; bins];
        let n_segments = self.welch_into_with(samples, sample_rate_hz, &mut values, workspace)?;

        let fs = sample_rate_hz.to_f64();
        let freqs = build_psd_freqs(self.nfft, sample_rate_hz, self.opts.sides);
        let df = fs / (self.nfft as f64);
        let df_win = fs / (self.opts.segment_len as f64);

        Ok(PsdReport {
            freqs,
            values,
            df: F::from_f64(df),
            enbw_hz: F::from_f64(self.window.enbw() * df_win),
            segments: n_segments,
            nfft: self.nfft,
            scaling: self.opts.scaling,
            sides: self.opts.sides,
        })
    }

    /// Compute Welch's averaged modified periodogram for real-valued `samples`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or
    /// non-finite, or `samples.len() < self.options().segment_len`, or [`SpectralError::Fft`] if
    /// an underlying FFT fails.
    pub fn welch(&self, samples: &[F], sample_rate_hz: F) -> Result<PsdReport<F>, SpectralError> {
        let mut ws = FftWorkspace::new();
        self.welch_with(samples, sample_rate_hz, &mut ws)
    }

    /// Segment hop step in samples (`segment_len - overlap`).
    #[inline]
    pub(crate) fn step(&self) -> usize {
        self.step
    }

    /// Hermitian RFFT spectrum length (`nfft / 2 + 1`).
    #[inline]
    pub(crate) fn rfft_spectrum_len(&self) -> usize {
        self.rfft.spectrum_len()
    }

    /// Accumulate unscaled half-spectrum `P_xx`, `P_yy`, `Re(P_xy)`, `Im(P_xy)` in branchless
    /// SoA compensated `f64` buffers on `stack` with zero heap allocations and pass the summed
    /// slices to `finish`.
    ///
    /// Note: one-sided `2.0` interior-bin scaling is deliberately NOT applied per segment; callers
    /// that output scaled power/CSD apply it once in `finish`, while ratio estimators (`H1`, `H2`,
    /// `Hv`, coherence) omit it because the constant factor cancels algebraically.
    pub(crate) fn with_cross_accum_on_stack<R>(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
        stack: &mut MemStack,
        finish: impl FnOnce(&[f64], &[f64], &[f64], &[f64], usize) -> R,
    ) -> Result<R, SpectralError> {
        if x.len() != y.len() {
            return Err(SpectralError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            });
        }

        let (n_seg, _, _, n_segments) = validate_welch_input(x.len(), sample_rate_hz, self.opts)?;
        check_stack(stack, self.cross_scratch_req())?;

        let spec_len = self.rfft.spectrum_len();
        let (mut sx, rest) = stack.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
        let (mut sy, rest) = rest.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
        let (mut pxx_s, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pxx_c, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pyy_s, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pyy_c, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pxy_re_s, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pxy_re_c, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pxy_im_s, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pxy_im_c, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut windowed, rest) = rest.make_with(self.nfft, |_| F::ZERO);

        for s in 0..n_segments {
            let start = s * self.step;
            transform_real_segment_into(
                &x[start..start + n_seg],
                &self.window,
                self.opts.detrend,
                &self.rfft,
                &mut windowed,
                rest,
                &mut sx,
            )?;
            transform_real_segment_into(
                &y[start..start + n_seg],
                &self.window,
                self.opts.detrend,
                &self.rfft,
                &mut windowed,
                rest,
                &mut sy,
            )?;

            for k in 0..spec_len {
                let xr = sx[k].re.to_f64();
                let xi = sx[k].im.to_f64();
                let yr = sy[k].re.to_f64();
                let yi = sy[k].im.to_f64();

                knuth_two_sum(&mut pxx_s[k], &mut pxx_c[k], xr * xr + xi * xi);
                knuth_two_sum(&mut pyy_s[k], &mut pyy_c[k], yr * yr + yi * yi);

                // conj(X) * Y = (xr - i*xi)(yr + i*yi) = (xr*yr + xi*yi) + i*(xr*yi - xi*yr)
                knuth_two_sum(&mut pxy_re_s[k], &mut pxy_re_c[k], xr * yr + xi * yi);
                knuth_two_sum(&mut pxy_im_s[k], &mut pxy_im_c[k], xr * yi - xi * yr);
            }
        }

        for k in 0..spec_len {
            pxx_s[k] += pxx_c[k];
            pyy_s[k] += pyy_c[k];
            pxy_re_s[k] += pxy_re_c[k];
            pxy_im_s[k] += pxy_im_c[k];
        }

        Ok(finish(&pxx_s, &pyy_s, &pxy_re_s, &pxy_im_s, n_segments))
    }

    /// Estimate cross-spectral density `P_xy(f)` directly into `out_values` (length [`Self::bins`])
    /// using caller scratch with zero heap allocations, returning the number of segments averaged.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()` or
    /// `out_values.len() != self.bins()`; [`SpectralError::InvalidParameter`] if `sample_rate_hz`
    /// is non-positive or non-finite, or `x.len() < self.options().segment_len`; or
    /// [`SpectralError::Fft`] if `stack` is smaller than [`Self::cross_scratch_req`]
    /// (`FftError::ScratchTooSmall`) or an underlying FFT fails.
    pub fn csd_into_with_stack(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
        out_values: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<usize, SpectralError> {
        let bins = self.bins();

        if out_values.len() != bins {
            return Err(SpectralError::LengthMismatch {
                expected: bins,
                actual: out_values.len(),
            });
        }

        if x.len() != y.len() {
            return Err(SpectralError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            });
        }

        let (n_seg, _, _, n_segments) = validate_welch_input(x.len(), sample_rate_hz, self.opts)?;
        check_stack(stack, self.cross_scratch_req())?;

        let spec_len = self.rfft.spectrum_len();
        let (mut sx, rest) = stack.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
        let (mut sy, rest) = rest.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
        let (mut pxy_re_s, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pxy_re_c, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pxy_im_s, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut pxy_im_c, rest) = rest.make_with(spec_len, |_| 0.0_f64);
        let (mut windowed, rest) = rest.make_with(self.nfft, |_| F::ZERO);

        for s in 0..n_segments {
            let start = s * self.step;
            transform_real_segment_into(
                &x[start..start + n_seg],
                &self.window,
                self.opts.detrend,
                &self.rfft,
                &mut windowed,
                rest,
                &mut sx,
            )?;
            transform_real_segment_into(
                &y[start..start + n_seg],
                &self.window,
                self.opts.detrend,
                &self.rfft,
                &mut windowed,
                rest,
                &mut sy,
            )?;

            for k in 0..spec_len {
                let xr = sx[k].re.to_f64();
                let xi = sx[k].im.to_f64();
                let yr = sy[k].re.to_f64();
                let yi = sy[k].im.to_f64();

                knuth_two_sum(&mut pxy_re_s[k], &mut pxy_re_c[k], xr * yr + xi * yi);
                knuth_two_sum(&mut pxy_im_s[k], &mut pxy_im_c[k], xr * yi - xi * yr);
            }
        }

        let one_sided = self.opts.sides == SpectrumSides::OneSided;
        let even = self.nfft.is_multiple_of(2);
        let fs = sample_rate_hz.to_f64();
        let norm = match self.opts.scaling {
            SpectrumScaling::Density => fs * self.window.power_sum(),
            SpectrumScaling::Power => self.window.sum() * self.window.sum(),
        };
        let inv_scale = 1.0 / (norm * (n_segments as f64));
        let interior_scale = if one_sided {
            2.0 * inv_scale
        } else {
            inv_scale
        };
        let interior_end = if one_sided && even && spec_len > 1 {
            spec_len - 1
        } else {
            spec_len
        };

        out_values[0] = Complex::new(
            F::from_f64((pxy_re_s[0] + pxy_re_c[0]) * inv_scale),
            F::from_f64((pxy_im_s[0] + pxy_im_c[0]) * inv_scale),
        );

        for k in 1..interior_end {
            out_values[k] = Complex::new(
                F::from_f64((pxy_re_s[k] + pxy_re_c[k]) * interior_scale),
                F::from_f64((pxy_im_s[k] + pxy_im_c[k]) * interior_scale),
            );
        }

        if interior_end < spec_len {
            out_values[interior_end] = Complex::new(
                F::from_f64((pxy_re_s[interior_end] + pxy_re_c[interior_end]) * inv_scale),
                F::from_f64((pxy_im_s[interior_end] + pxy_im_c[interior_end]) * inv_scale),
            );
        }

        if !one_sided {
            let mirror_end = self.nfft.div_ceil(2);
            for k in 1..mirror_end {
                let v = out_values[k];
                out_values[self.nfft - k] = Complex::new(v.re, -v.im);
            }
        }

        Ok(n_segments)
    }

    /// Estimate cross-spectral density `P_xy(f)` directly into `out_values` reusing [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()` or
    /// `out_values.len() != self.bins()`; [`SpectralError::InvalidParameter`] if `sample_rate_hz`
    /// is non-positive or non-finite, or `x.len() < self.options().segment_len`; or
    /// [`SpectralError::Fft`] if an underlying FFT fails.
    #[inline]
    pub fn csd_into_with(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
        out_values: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<usize, SpectralError> {
        let stack = workspace.stack_for(self.cross_scratch_req());
        self.csd_into_with_stack(x, y, sample_rate_hz, out_values, stack)
    }

    /// Estimate cross-spectral density `P_xy(f) = E[conj(X(f)) * Y(f)]`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()`,
    /// [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite, or
    /// `x.len() < self.options().segment_len`, or [`SpectralError::Fft`] if an underlying FFT
    /// fails.
    pub fn csd(&self, x: &[F], y: &[F], sample_rate_hz: F) -> Result<CsdReport<F>, SpectralError> {
        let mut values = vec![Complex::new(F::ZERO, F::ZERO); self.bins()];
        let mut mem = MemBuffer::new(self.cross_scratch_req());
        let n_segments =
            self.csd_into_with_stack(x, y, sample_rate_hz, &mut values, MemStack::new(&mut mem))?;

        let fs = sample_rate_hz.to_f64();
        let freqs = build_psd_freqs(self.nfft, sample_rate_hz, self.opts.sides);
        let df = fs / (self.nfft as f64);
        let df_win = fs / (self.opts.segment_len as f64);

        Ok(CsdReport {
            freqs,
            values,
            df: F::from_f64(df),
            enbw_hz: F::from_f64(self.window.enbw() * df_win),
            segments: n_segments,
        })
    }

    /// Estimate magnitude-squared coherence `C_xy(f)` directly into `out_values` (length
    /// [`Self::bins`]) using caller scratch with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()` or
    /// `out_values.len() != self.bins()`; [`SpectralError::InvalidParameter`] if `sample_rate_hz`
    /// is non-positive or non-finite, or `x.len() < self.options().segment_len`; or
    /// [`SpectralError::Fft`] if `stack` is smaller than [`Self::cross_scratch_req`]
    /// (`FftError::ScratchTooSmall`) or an underlying FFT fails.
    pub fn coherence_into_with_stack(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
        out_values: &mut [F],
        stack: &mut MemStack,
    ) -> Result<usize, SpectralError> {
        let bins = self.bins();

        if out_values.len() != bins {
            return Err(SpectralError::LengthMismatch {
                expected: bins,
                actual: out_values.len(),
            });
        }

        let spec_len = self.rfft.spectrum_len();
        let one_sided = self.opts.sides == SpectrumSides::OneSided;

        self.with_cross_accum_on_stack(
            x,
            y,
            sample_rate_hz,
            stack,
            |pxx, pyy, re, im, n_segments| {
                for k in 0..spec_len {
                    let xx = pxx[k];
                    let yy = pyy[k];
                    let r = re[k];
                    let i = im[k];
                    let denom = xx * yy;

                    out_values[k] = if denom > 0.0 {
                        F::from_f64(((r * r + i * i) / denom).clamp(0.0, 1.0))
                    } else {
                        F::ZERO
                    };
                }

                if !one_sided {
                    let mirror_end = self.nfft.div_ceil(2);
                    for k in 1..mirror_end {
                        out_values[self.nfft - k] = out_values[k];
                    }
                }

                n_segments
            },
        )
    }

    /// Estimate magnitude-squared coherence directly into `out_values` reusing [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()` or
    /// `out_values.len() != self.bins()`; [`SpectralError::InvalidParameter`] if `sample_rate_hz`
    /// is non-positive or non-finite, or `x.len() < self.options().segment_len`; or
    /// [`SpectralError::Fft`] if an underlying FFT fails.
    #[inline]
    pub fn coherence_into_with(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
        out_values: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<usize, SpectralError> {
        let stack = workspace.stack_for(self.cross_scratch_req());
        self.coherence_into_with_stack(x, y, sample_rate_hz, out_values, stack)
    }

    /// Estimate magnitude-squared coherence `C_xy(f) = |P_xy(f)|^2 / (P_xx(f) * P_yy(f))` in `[0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()`,
    /// [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite, or
    /// `x.len() < self.options().segment_len`, or [`SpectralError::Fft`] if an underlying FFT
    /// fails.
    pub fn coherence(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
    ) -> Result<CoherenceReport<F>, SpectralError> {
        let mut values = vec![F::ZERO; self.bins()];
        let mut mem = MemBuffer::new(self.cross_scratch_req());
        let n_segments = self.coherence_into_with_stack(
            x,
            y,
            sample_rate_hz,
            &mut values,
            MemStack::new(&mut mem),
        )?;

        let freqs = build_psd_freqs(self.nfft, sample_rate_hz, self.opts.sides);
        let df = sample_rate_hz.to_f64() / (self.nfft as f64);

        Ok(CoherenceReport {
            freqs,
            values,
            df: F::from_f64(df),
            segments: n_segments,
        })
    }

    /// Estimate empirical transfer function `H(f) = P_xy(f) / P_xx(f)` and coherence directly
    /// into caller-owned slices with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()`,
    /// `out_response.len() != self.bins()`, or `out_coherence.len() != self.bins()`;
    /// [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite, or
    /// `x.len() < self.options().segment_len`; or [`SpectralError::Fft`] if `stack` is smaller
    /// than [`Self::cross_scratch_req`] (`FftError::ScratchTooSmall`) or an underlying FFT fails.
    pub fn tfestimate_into_with_stack(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
        out_response: &mut [Complex<F>],
        out_coherence: &mut [F],
        stack: &mut MemStack,
    ) -> Result<usize, SpectralError> {
        let bins = self.bins();

        if out_response.len() != bins {
            return Err(SpectralError::LengthMismatch {
                expected: bins,
                actual: out_response.len(),
            });
        }

        if out_coherence.len() != bins {
            return Err(SpectralError::LengthMismatch {
                expected: bins,
                actual: out_coherence.len(),
            });
        }

        let spec_len = self.rfft.spectrum_len();
        let one_sided = self.opts.sides == SpectrumSides::OneSided;

        self.with_cross_accum_on_stack(
            x,
            y,
            sample_rate_hz,
            stack,
            |pxx, pyy, re, im, n_segments| {
                for k in 0..spec_len {
                    let xx = pxx[k];
                    let yy = pyy[k];
                    let r = re[k];
                    let i = im[k];

                    out_response[k] = if xx > 0.0 {
                        Complex::new(F::from_f64(r / xx), F::from_f64(i / xx))
                    } else {
                        Complex::new(F::ZERO, F::ZERO)
                    };

                    let denom = xx * yy;
                    out_coherence[k] = if denom > 0.0 {
                        F::from_f64(((r * r + i * i) / denom).clamp(0.0, 1.0))
                    } else {
                        F::ZERO
                    };
                }

                if !one_sided {
                    let mirror_end = self.nfft.div_ceil(2);
                    for k in 1..mirror_end {
                        let h = out_response[k];
                        out_response[self.nfft - k] = Complex::new(h.re, -h.im);
                        out_coherence[self.nfft - k] = out_coherence[k];
                    }
                }

                n_segments
            },
        )
    }

    /// Estimate empirical transfer function and coherence directly into caller slices reusing
    /// [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()`,
    /// `out_response.len() != self.bins()`, or `out_coherence.len() != self.bins()`;
    /// [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite, or
    /// `x.len() < self.options().segment_len`; or [`SpectralError::Fft`] if an underlying FFT
    /// fails.
    #[inline]
    pub fn tfestimate_into_with(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
        out_response: &mut [Complex<F>],
        out_coherence: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<usize, SpectralError> {
        let stack = workspace.stack_for(self.cross_scratch_req());
        self.tfestimate_into_with_stack(x, y, sample_rate_hz, out_response, out_coherence, stack)
    }

    /// Estimate empirical transfer function `H(f) = P_xy(f) / P_xx(f)` together with
    /// companion magnitude-squared coherence `C_xy(f)`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `x.len() != y.len()`,
    /// [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite, or
    /// `x.len() < self.options().segment_len`, or [`SpectralError::Fft`] if an underlying FFT
    /// fails.
    pub fn tfestimate(
        &self,
        x: &[F],
        y: &[F],
        sample_rate_hz: F,
    ) -> Result<TransferFunctionReport<F>, SpectralError> {
        let bins = self.bins();
        let mut response = vec![Complex::new(F::ZERO, F::ZERO); bins];
        let mut coh = vec![F::ZERO; bins];
        let mut mem = MemBuffer::new(self.cross_scratch_req());
        let n_segments = self.tfestimate_into_with_stack(
            x,
            y,
            sample_rate_hz,
            &mut response,
            &mut coh,
            MemStack::new(&mut mem),
        )?;

        let freqs = build_psd_freqs(self.nfft, sample_rate_hz, self.opts.sides);
        let df = sample_rate_hz.to_f64() / (self.nfft as f64);

        Ok(TransferFunctionReport {
            freqs,
            response,
            coherence: coh,
            df: F::from_f64(df),
            segments: n_segments,
        })
    }
}
