//! Low-level segment detrending, compensated SoA power accumulation, and frequency-grid helpers.

use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};
use dyn_stack::{MemStack, StackReq};
use furrier_core::RfftPlan;

use crate::SpectralError;
use crate::window::WindowCoefficients;

use super::{Detrend, SpectrumSides, WelchOptions};

/// Compute frequency grid for an FFT of length `nfft`.
#[must_use]
pub fn build_psd_freqs<F: Float>(nfft: usize, sample_rate_hz: F, sides: SpectrumSides) -> Vec<F> {
    let fs = sample_rate_hz.to_f64();
    let df = fs / (nfft as f64);

    match sides {
        SpectrumSides::OneSided => {
            let bins = nfft / 2 + 1;
            (0..bins).map(|k| F::from_f64((k as f64) * df)).collect()
        }
        SpectrumSides::TwoSided => {
            let pos = nfft.div_ceil(2);

            (0..nfft)
                .map(|k| {
                    let signed = if k < pos {
                        k as f64
                    } else {
                        (k as f64) - (nfft as f64)
                    };
                    F::from_f64(signed * df)
                })
                .collect()
        }
    }
}

/// Pre-built real-to-complex plan paired with [`SpectrumSides`] for zero-allocation segment
/// evaluation (both one-sided and two-sided real PSDs exploit Hermitian symmetry via [`RfftPlan`]).
#[derive(Clone, Copy, Debug)]
pub struct SegmentPlan<'a, F: Float> {
    /// Underlying real-to-complex FFT plan of length `nfft`.
    pub rfft: &'a RfftPlan<F>,
    /// Output frequency-side convention.
    pub sides: SpectrumSides,
}

impl<'a, F: Float> SegmentPlan<'a, F> {
    /// Construct a segment plan backed by `rfft` and `sides`.
    #[must_use]
    #[inline]
    pub const fn new(rfft: &'a RfftPlan<F>, sides: SpectrumSides) -> Self {
        Self { rfft, sides }
    }

    /// FFT length `nfft`.
    #[must_use]
    #[inline]
    pub fn nfft(&self) -> usize {
        self.rfft.len()
    }

    /// Number of output spectral bins (`nfft / 2 + 1` one-sided, `nfft` two-sided).
    #[must_use]
    #[inline]
    pub fn bins(&self) -> usize {
        match self.sides {
            SpectrumSides::OneSided => self.rfft.spectrum_len(),
            SpectrumSides::TwoSided => self.rfft.len(),
        }
    }
}

/// Branchless Knuth TwoSum accumulation (`sum + comp` preserves ~106 bits of precision for
/// arbitrary signed or unsigned inputs while enabling full SIMD auto-vectorization).
#[inline(always)]
pub fn knuth_two_sum(sum: &mut f64, comp: &mut f64, x: f64) {
    let s = *sum;
    let t = s + x;
    let v = t - s;
    *comp += (s - (t - v)) + (x - v);
    *sum = t;
}

#[inline]
fn neumaier_sum_4way<F: Float>(segment: &[F]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut c0 = 0.0_f64;
    let mut c1 = 0.0_f64;
    let mut c2 = 0.0_f64;
    let mut c3 = 0.0_f64;

    let (chunks, rem) = segment.as_chunks::<4>();

    for ch in chunks {
        knuth_two_sum(&mut s0, &mut c0, ch[0].to_f64());
        knuth_two_sum(&mut s1, &mut c1, ch[1].to_f64());
        knuth_two_sum(&mut s2, &mut c2, ch[2].to_f64());
        knuth_two_sum(&mut s3, &mut c3, ch[3].to_f64());
    }

    let mut total = Accumulator::<f64, Neumaier>::new();
    total.add(s0);
    total.add(c0);
    total.add(s1);
    total.add(c1);
    total.add(s2);
    total.add(c2);
    total.add(s3);
    total.add(c3);

    for &x in rem {
        total.add(x.to_f64());
    }

    total.total()
}

/// Branchless non-negative Neumaier accumulation (`sum >= 0`, `p >= 0`).
#[inline]
pub fn neumaier_add_nonneg(sum: &mut f64, comp: &mut f64, p: f64) {
    let s = *sum;
    let t = s + p;
    let c = if s >= p { (s - t) + p } else { (p - t) + s };
    *sum = t;
    *comp += c;
}

/// Compute OLS `(mean, slope, center_index)` for detrending a real segment.
#[inline]
pub(crate) fn segment_detrend_params<F: Float>(segment: &[F], detrend: Detrend) -> (f64, f64, f64) {
    let n = segment.len();

    match detrend {
        Detrend::None => (0.0, 0.0, 0.0),
        Detrend::Constant => (neumaier_sum_4way(segment) / (n as f64), 0.0, 0.0),
        Detrend::Linear => {
            let nf = n as f64;
            let mean = neumaier_sum_4way(segment) / nf;

            if n <= 1 {
                return (mean, 0.0, 0.0);
            }

            let center = 0.5 * ((n - 1) as f64);
            let sxx = nf * (nf * nf - 1.0) / 12.0;
            let mut sxy = Accumulator::<f64, Neumaier>::new();

            for (i, &x) in segment.iter().enumerate() {
                sxy.add_product((i as f64) - center, x.to_f64() - mean);
            }

            (mean, sxy.total() / sxx, center)
        }
    }
}

/// Compute OLS `(mean_re, mean_im, slope_re, slope_im, center)` for detrending a complex segment.
#[inline]
pub(super) fn complex_detrend_params<F: Float>(
    segment: &[Complex<F>],
    detrend: Detrend,
) -> (f64, f64, f64, f64, f64) {
    let n = segment.len();

    match detrend {
        Detrend::None => (0.0, 0.0, 0.0, 0.0, 0.0),
        Detrend::Constant => {
            let mut acc_re = Accumulator::<f64, Neumaier>::new();
            let mut acc_im = Accumulator::<f64, Neumaier>::new();

            for &z in segment {
                acc_re.add(z.re.to_f64());
                acc_im.add(z.im.to_f64());
            }

            let nf = n as f64;
            (acc_re.total() / nf, acc_im.total() / nf, 0.0, 0.0, 0.0)
        }
        Detrend::Linear => {
            let mut acc_re = Accumulator::<f64, Neumaier>::new();
            let mut acc_im = Accumulator::<f64, Neumaier>::new();

            for &z in segment {
                acc_re.add(z.re.to_f64());
                acc_im.add(z.im.to_f64());
            }

            let nf = n as f64;
            let mean_re = acc_re.total() / nf;
            let mean_im = acc_im.total() / nf;

            if n <= 1 {
                return (mean_re, mean_im, 0.0, 0.0, 0.0);
            }

            let center = 0.5 * ((n - 1) as f64);
            let sxx = nf * (nf * nf - 1.0) / 12.0;
            let mut sxy_re = Accumulator::<f64, Neumaier>::new();
            let mut sxy_im = Accumulator::<f64, Neumaier>::new();

            for (i, &z) in segment.iter().enumerate() {
                let dx = (i as f64) - center;
                sxy_re.add_product(dx, z.re.to_f64() - mean_re);
                sxy_im.add_product(dx, z.im.to_f64() - mean_im);
            }

            (
                mean_re,
                mean_im,
                sxy_re.total() / sxx,
                sxy_im.total() / sxx,
                center,
            )
        }
    }
}

/// Detrend, apply `win`, and optionally zero-pad `segment` into pre-allocated `windowed`
/// (length `rfft.len()`), then compute its Hermitian half-spectrum into `out_half`.
///
/// # Errors
///
/// Returns [`SpectralError::Fft`] if the underlying forward real FFT fails.
#[inline]
pub fn transform_real_segment_into<F: Float>(
    segment: &[F],
    win: &WindowCoefficients<F>,
    detrend: Detrend,
    rfft: &RfftPlan<F>,
    windowed: &mut [F],
    rest: &mut MemStack,
    out_half: &mut [Complex<F>],
) -> Result<(), SpectralError> {
    let n_seg = segment.len();
    let nfft = rfft.len();
    let w = &win.as_slice()[..n_seg];
    let seg = &segment[..n_seg];
    let dst = &mut windowed[..n_seg];

    match detrend {
        Detrend::None => {
            for (d, (&x, &wi)) in dst.iter_mut().zip(seg.iter().zip(w.iter())) {
                *d = x * wi;
            }
        }
        Detrend::Constant => {
            let (mean, _, _) = segment_detrend_params(seg, Detrend::Constant);
            for (d, (&x, &wi)) in dst.iter_mut().zip(seg.iter().zip(w.iter())) {
                *d = F::from_f64(x.to_f64() - mean) * wi;
            }
        }
        Detrend::Linear => {
            let (mean, slope, center) = segment_detrend_params(seg, Detrend::Linear);
            for (i, (d, (&x, &wi))) in dst.iter_mut().zip(seg.iter().zip(w.iter())).enumerate() {
                let trend = mean + slope * ((i as f64) - center);
                *d = F::from_f64(x.to_f64() - trend) * wi;
            }
        }
    }

    if nfft > n_seg {
        windowed[n_seg..nfft].fill(F::ZERO);
    }

    rfft.forward_with_stack(&windowed[..nfft], out_half, rest)?;

    Ok(())
}

/// Transform one detrended, windowed, and optionally zero-padded real segment into its
/// Hermitian half-spectrum `out_half` (length `nfft / 2 + 1`).
///
/// # Errors
///
/// Returns [`SpectralError::Fft`] if `out_half.len() != rfft.spectrum_len()` or the underlying
/// forward real FFT fails (including undersized scratch in `stack`).
pub fn transform_real_segment<F: Float>(
    segment: &[F],
    win: &WindowCoefficients<F>,
    detrend: Detrend,
    rfft: &RfftPlan<F>,
    stack: &mut MemStack,
    out_half: &mut [Complex<F>],
) -> Result<(), SpectralError> {
    let n_seg = segment.len();
    let nfft = rfft.len();
    let w = &win.as_slice()[..n_seg];
    let seg = &segment[..n_seg];

    if nfft == n_seg {
        match detrend {
            Detrend::None => {
                let (windowed, rest) = stack.make_with(n_seg, |i| seg[i] * w[i]);
                rfft.forward_with_stack(&windowed, out_half, rest)?;
            }
            Detrend::Constant => {
                let (mean, _, _) = segment_detrend_params(seg, Detrend::Constant);
                let (windowed, rest) =
                    stack.make_with(n_seg, |i| F::from_f64(seg[i].to_f64() - mean) * w[i]);
                rfft.forward_with_stack(&windowed, out_half, rest)?;
            }
            Detrend::Linear => {
                let (mean, slope, center) = segment_detrend_params(seg, Detrend::Linear);
                let (windowed, rest) = stack.make_with(n_seg, |i| {
                    let trend = mean + slope * ((i as f64) - center);
                    F::from_f64(seg[i].to_f64() - trend) * w[i]
                });
                rfft.forward_with_stack(&windowed, out_half, rest)?;
            }
        }

        return Ok(());
    }

    let (mut windowed, rest) = stack.make_with(nfft, |_| F::ZERO);
    transform_real_segment_into(segment, win, detrend, rfft, &mut windowed, rest, out_half)
}

/// Fused segment FFT + branchless SoA non-negative Neumaier power accumulation directly into
/// `(accum_sum, accum_comp)`, reusing caller-owned `windowed` and `half_spec` scratch with
/// zero per-segment zero-initialization overhead.
///
/// # Errors
///
/// Returns [`SpectralError::Fft`] if the underlying forward real FFT fails.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_segment_power_soa<F: Float>(
    segment: &[F],
    win: &WindowCoefficients<F>,
    detrend: Detrend,
    plan: SegmentPlan<'_, F>,
    windowed: &mut [F],
    half_spec: &mut [Complex<F>],
    fft_stack: &mut MemStack,
    accum_sum: &mut [f64],
    accum_comp: &mut [f64],
) -> Result<(), SpectralError> {
    let nfft = plan.nfft();
    let spec_len = plan.rfft.spectrum_len();

    transform_real_segment_into(
        segment,
        win,
        detrend,
        plan.rfft,
        windowed,
        fft_stack,
        &mut half_spec[..spec_len],
    )?;

    match plan.sides {
        SpectrumSides::OneSided => {
            let even = nfft.is_multiple_of(2);
            let interior_end = if even && spec_len > 1 {
                spec_len - 1
            } else {
                spec_len
            };

            // DC bin (`k = 0`): unscaled.
            let z0 = half_spec[0];
            let p0 = z0.re.to_f64() * z0.re.to_f64() + z0.im.to_f64() * z0.im.to_f64();
            neumaier_add_nonneg(&mut accum_sum[0], &mut accum_comp[0], p0);

            // Interior bins (`1..interior_end`): constant factor 2.0 (branchless auto-vectorized).
            for ((sum, comp), &z) in accum_sum[1..interior_end]
                .iter_mut()
                .zip(accum_comp[1..interior_end].iter_mut())
                .zip(half_spec[1..interior_end].iter())
            {
                let re = z.re.to_f64();
                let im = z.im.to_f64();
                let p = 2.0 * (re * re + im * im);
                neumaier_add_nonneg(sum, comp, p);
            }

            // Nyquist bin (when `nfft` is even): unscaled.
            if interior_end < spec_len {
                let zn = half_spec[interior_end];
                let pn = zn.re.to_f64() * zn.re.to_f64() + zn.im.to_f64() * zn.im.to_f64();
                neumaier_add_nonneg(
                    &mut accum_sum[interior_end],
                    &mut accum_comp[interior_end],
                    pn,
                );
            }
        }
        SpectrumSides::TwoSided => {
            for ((sum, comp), &z) in accum_sum[..spec_len]
                .iter_mut()
                .zip(accum_comp[..spec_len].iter_mut())
                .zip(half_spec[..spec_len].iter())
            {
                let re = z.re.to_f64();
                let im = z.im.to_f64();
                let p = re * re + im * im;
                neumaier_add_nonneg(sum, comp, p);
            }

            let mirror_end = nfft.div_ceil(2);
            for k in 1..mirror_end {
                let dst = nfft - k;
                accum_sum[dst] = accum_sum[k];
                accum_comp[dst] = accum_comp[k];
            }
        }
    }

    Ok(())
}

/// Compute a single real segment's scaled squared-magnitude spectrum into `out_power`,
/// overwriting every entry of `out_power`.
///
/// Supports zero-padding when `plan.nfft() >= segment.len()` and exploits Hermitian symmetry
/// via [`RfftPlan`] for both one-sided and two-sided outputs.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `out_power.len() != plan.bins()` or
/// `segment.len() != win.len()`.
pub fn compute_segment_power<F: Float>(
    segment: &[F],
    win: &WindowCoefficients<F>,
    detrend: Detrend,
    plan: SegmentPlan<'_, F>,
    stack: &mut MemStack,
    out_power: &mut [f64],
) -> Result<(), SpectralError> {
    if segment.len() != win.len() {
        return Err(SpectralError::LengthMismatch {
            expected: win.len(),
            actual: segment.len(),
        });
    }

    let bins = plan.bins();
    if out_power.len() != bins {
        return Err(SpectralError::LengthMismatch {
            expected: bins,
            actual: out_power.len(),
        });
    }

    let nfft = plan.nfft();
    let spec_len = plan.rfft.spectrum_len();
    let (mut half_spec, rest) = stack.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));
    transform_real_segment(segment, win, detrend, plan.rfft, rest, &mut half_spec)?;

    match plan.sides {
        SpectrumSides::OneSided => {
            let even = nfft.is_multiple_of(2);
            let interior_end = if even && spec_len > 1 {
                spec_len - 1
            } else {
                spec_len
            };

            let z0 = half_spec[0];
            out_power[0] = z0.re.to_f64() * z0.re.to_f64() + z0.im.to_f64() * z0.im.to_f64();

            for (dst, &z) in out_power[1..interior_end]
                .iter_mut()
                .zip(half_spec[1..interior_end].iter())
            {
                let re = z.re.to_f64();
                let im = z.im.to_f64();
                *dst = 2.0 * (re * re + im * im);
            }

            if interior_end < spec_len {
                let zn = half_spec[interior_end];
                out_power[interior_end] =
                    zn.re.to_f64() * zn.re.to_f64() + zn.im.to_f64() * zn.im.to_f64();
            }
        }
        SpectrumSides::TwoSided => {
            for (dst, &z) in out_power[..spec_len].iter_mut().zip(half_spec.iter()) {
                let re = z.re.to_f64();
                let im = z.im.to_f64();
                *dst = re * re + im * im;
            }

            let mirror_end = nfft.div_ceil(2);
            for k in 1..mirror_end {
                out_power[nfft - k] = out_power[k];
            }
        }
    }

    Ok(())
}

/// Scratch requirement for [`compute_segment_power`].
#[must_use]
pub fn segment_power_scratch_req<F: Float>(plan: SegmentPlan<'_, F>) -> StackReq {
    StackReq::new::<Complex<F>>(plan.rfft.spectrum_len())
        .and(StackReq::new::<F>(plan.nfft()))
        .and(plan.rfft.forward_scratch_req())
}

pub(super) fn validate_welch_opts_only(
    opts: WelchOptions,
) -> Result<(usize, usize, usize), SpectralError> {
    if opts.segment_len == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "segment_len must be at least 1".into(),
        });
    }

    if opts.overlap >= opts.segment_len {
        return Err(SpectralError::InvalidParameter {
            message: "overlap must be strictly less than segment_len".into(),
        });
    }

    let nfft = opts.effective_nfft();
    if nfft < opts.segment_len {
        return Err(SpectralError::InvalidParameter {
            message: "nfft must be greater than or equal to segment_len".into(),
        });
    }

    let step = opts.segment_len - opts.overlap;

    Ok((opts.segment_len, nfft, step))
}

pub(super) fn validate_welch_input<F: Float>(
    len: usize,
    sample_rate_hz: F,
    opts: WelchOptions,
) -> Result<(usize, usize, usize, usize), SpectralError> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= F::ZERO {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be positive and finite".into(),
        });
    }

    let (n_seg, nfft, step) = validate_welch_opts_only(opts)?;
    if n_seg > len {
        return Err(SpectralError::InvalidParameter {
            message: "segment_len must satisfy 1 <= segment_len <= samples.len()".into(),
        });
    }

    let n_segments = (len - opts.overlap) / step;

    Ok((n_seg, nfft, step, n_segments))
}
